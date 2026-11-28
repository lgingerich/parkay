//! Canonical Thrift compact-protocol value skipping (plain and marking).

use super::SKIP_DEPTH_MAX;
use super::errors::ThriftError;
use super::marks::{Marker, Marks, Unmarked};
use super::reader::{CompactReader, eof, invalid_type, size_exceeds_input};
use super::types::{ElementType, FieldType, wire_type};

impl CompactReader<'_> {
    /// Skips the value of a struct field. A bool field's value is in its header, so
    /// skipping it consumes nothing.
    ///
    /// # Errors
    ///
    /// Returns any error [`CompactReader::skip`] would.
    #[inline]
    pub fn skip_field(&mut self, field_type: FieldType) -> Result<(), ThriftError> {
        let Some(element_type) = field_type.element_type() else {
            return Ok(());
        };
        match element_type {
            // Most fields a decoder does not want are integers; skip them without a call.
            ElementType::I16 | ElementType::I32 | ElementType::I64 => {
                self.skip_varint(&mut Unmarked)
            }
            ElementType::Bool
            | ElementType::I8
            | ElementType::Double
            | ElementType::Binary
            | ElementType::List
            | ElementType::Set
            | ElementType::Map
            | ElementType::Struct
            | ElementType::Uuid => {
                // Skip on a local clone so taking `&mut` for the out-of-line call does
                // not spill the caller's reader to the stack on hot decoding loops.
                let mut sub = self.clone();
                sub.skip_non_scalar(element_type)?;
                self.position = sub.position;
                Ok(())
            }
        }
    }

    /// Out-of-line skip entry for [`Self::skip_field`]'s non-scalar arm so callers'
    /// hot parsing loops never inline the full container dispatch.
    #[inline(never)]
    fn skip_non_scalar(&mut self, element_type: ElementType) -> Result<(), ThriftError> {
        self.skip(element_type)
    }

    /// Skips one value of the given type.
    ///
    /// Skipping checks structure, not values. Type codes, container and binary sizes,
    /// and nesting depth are validated, because they decide where the value ends.
    /// Values that are thrown away are not: integers are not checked against their
    /// width, bool elements not checked for `0`/`1`/`2`, and field ids not computed.
    /// A value skipped here can still fail when read with the `read_*` methods.
    ///
    /// Containers are descended into at most [`SKIP_DEPTH_MAX`] levels deep.
    ///
    /// # Errors
    ///
    /// Returns an error if the input ends, a type code or size is invalid, or
    /// containers nest too deeply.
    pub fn skip(&mut self, element_type: ElementType) -> Result<(), ThriftError> {
        self.skip_value(element_type, 0, &mut Unmarked)
    }

    /// Skips one value as [`skip`](Self::skip) does, and appends to `marks` which bits
    /// of the value decided where it ends. See [`Marks`].
    ///
    /// This accepts exactly what `skip` accepts and ends where `skip` ends: it is the
    /// same code.
    ///
    /// # Errors
    ///
    /// Returns any error [`skip`](Self::skip) would, and then leaves `marks` as it was.
    pub fn skip_marking(
        &mut self,
        element_type: ElementType,
        marks: &mut Marks,
    ) -> Result<(), ThriftError> {
        let input_start = self.position;
        let (mask_start, binaries_start) = marks.snapshot();
        let result = self.skip_value(element_type, 0, marks);
        if result.is_ok() {
            debug_assert_eq!(
                marks.mask().len(),
                mask_start + (self.position - input_start)
            );
        } else {
            marks.rollback(mask_start, binaries_start);
        }
        result
    }

    fn skip_value<M: Marker>(
        &mut self,
        element_type: ElementType,
        depth: u16,
        marker: &mut M,
    ) -> Result<(), ThriftError> {
        debug_assert!(depth <= SKIP_DEPTH_MAX);
        match element_type {
            ElementType::Struct => self.skip_struct(depth, marker),
            ElementType::List | ElementType::Set => self.skip_list(depth, marker),
            ElementType::Map => self.skip_map(depth, marker),
            ElementType::Bool | ElementType::I8 => {
                self.take_array::<1>()?;
                marker.byte(Marks::CONTENT);
                Ok(())
            }
            ElementType::I16 | ElementType::I32 | ElementType::I64 => self.skip_varint(marker),
            ElementType::Double => {
                self.take_array::<8>()?;
                marker.run(8, Marks::CONTENT);
                Ok(())
            }
            ElementType::Uuid => {
                self.take_array::<16>()?;
                marker.run(16, Marks::CONTENT);
                Ok(())
            }
            ElementType::Binary => self.skip_binary(marker),
        }
    }

    fn skip_struct<M: Marker>(&mut self, depth: u16, marker: &mut M) -> Result<(), ThriftError> {
        self.check_depth(depth)?;
        // Work on a local copy so `position` stays in a register across the loop.
        let mut reader = self.clone();
        loop {
            let start = reader.position;
            let byte = reader.read_byte()?;
            let code = byte & 0x0F;
            if code == wire_type::STOP {
                marker.byte(Marks::STRUCTURE);
                self.position = reader.position;
                return Ok(());
            }
            if byte < 0x10 {
                if code > wire_type::UUID {
                    return Err(invalid_type(start, code));
                }
                marker.byte(Marks::STRUCTURE);
                reader.skip_varint(marker)?;
            } else {
                marker.byte(Marks::STRUCTURE);
            }
            match code {
                wire_type::BOOL_TRUE | wire_type::BOOL_FALSE => {}
                wire_type::I8 => {
                    reader.take_array::<1>()?;
                    marker.byte(Marks::CONTENT);
                }
                wire_type::I16 | wire_type::I32 | wire_type::I64 => {
                    reader.skip_varint(marker)?;
                }
                wire_type::DOUBLE => {
                    reader.take_array::<8>()?;
                    marker.run(8, Marks::CONTENT);
                }
                wire_type::UUID => {
                    reader.take_array::<16>()?;
                    marker.run(16, Marks::CONTENT);
                }
                wire_type::BINARY => reader.skip_binary(marker)?,
                wire_type::LIST | wire_type::SET => reader.skip_list(depth + 1, marker)?,
                wire_type::MAP => reader.skip_map(depth + 1, marker)?,
                wire_type::STRUCT => reader.skip_struct(depth + 1, marker)?,
                _ => return Err(invalid_type(start, code)),
            }
        }
    }

    fn skip_list<M: Marker>(&mut self, depth: u16, marker: &mut M) -> Result<(), ThriftError> {
        self.check_depth(depth)?;
        let header_start = self.position;
        let header = self.read_list_header()?;
        marker.run(self.position - header_start, Marks::STRUCTURE);
        let size = header.size();
        match header.element_type() {
            ElementType::Bool | ElementType::I8 => {
                let bytes = self.advance_checked(size, 1);
                marker.run(bytes, Marks::CONTENT);
            }
            ElementType::I16 | ElementType::I32 | ElementType::I64 => {
                for _ in 0..size {
                    self.skip_varint(marker)?;
                }
            }
            ElementType::Double => {
                let bytes = self.advance_checked(size, 8);
                marker.run(bytes, Marks::CONTENT);
            }
            ElementType::Uuid => {
                let bytes = self.advance_checked(size, 16);
                marker.run(bytes, Marks::CONTENT);
            }
            ElementType::Binary => {
                for _ in 0..size {
                    self.skip_binary(marker)?;
                }
            }
            ElementType::List | ElementType::Set => {
                for _ in 0..size {
                    self.skip_list(depth + 1, marker)?;
                }
            }
            ElementType::Map => {
                for _ in 0..size {
                    self.skip_map(depth + 1, marker)?;
                }
            }
            ElementType::Struct => {
                for _ in 0..size {
                    self.skip_struct(depth + 1, marker)?;
                }
            }
        }
        Ok(())
    }

    #[cold]
    #[inline(never)]
    fn skip_map<M: Marker>(&mut self, depth: u16, marker: &mut M) -> Result<(), ThriftError> {
        let header_start = self.position;
        let header = self.read_map_header(depth)?;
        marker.run(self.position - header_start, Marks::STRUCTURE);
        if let Some((size, key, value)) = header {
            for _ in 0..size {
                self.skip_value(key, depth + 1, marker)?;
                self.skip_value(value, depth + 1, marker)?;
            }
        }
        Ok(())
    }

    fn read_map_header(
        &mut self,
        depth: u16,
    ) -> Result<Option<(u32, ElementType, ElementType)>, ThriftError> {
        self.check_depth(depth)?;
        let header_start = self.position;
        let size = self.read_size(header_start)?;
        if size == 0 {
            return Ok(None);
        }
        let types_start = self.position;
        let types = self.read_byte()?;
        let key = ElementType::from_code(types >> 4, types_start)?;
        let value = ElementType::from_code(types & 0x0F, types_start)?;
        self.check_fits(
            size,
            key.encoded_len_min() + value.encoded_len_min(),
            header_start,
        )?;
        Ok(Some((size, key, value)))
    }

    #[inline(always)]
    fn skip_binary<M: Marker>(&mut self, marker: &mut M) -> Result<(), ThriftError> {
        let length_start = self.position;
        let size = self.read_size(length_start)?;
        let header_len = self.position - length_start;
        let remaining = self.input.len() - self.position;
        match usize::try_from(size) {
            Ok(len) if len <= remaining => {
                self.position += len;
                marker.binary_header(header_len);
                marker.run(len, Marks::CONTENT);
                Ok(())
            }
            _ => Err(size_exceeds_input(length_start, size, remaining)),
        }
    }

    /// Skips a varint without decoding or width-checking it: everything up to and
    /// including the first byte without the continuation bit.
    #[inline(always)]
    fn skip_varint<M: Marker>(&mut self, marker: &mut M) -> Result<(), ThriftError> {
        let start = self.position;
        let Some(&first) = self.input.get(start) else {
            return Err(eof(start, 1));
        };
        marker.byte(Marks::VARINT);
        if first < 0x80 {
            self.position = start + 1;
            return Ok(());
        }
        let mut pos = start + 1;
        while let Some(&byte) = self.input.get(pos) {
            pos += 1;
            marker.byte(Marks::VARINT);
            if byte < 0x80 {
                self.position = pos;
                return Ok(());
            }
        }
        Err(eof(self.input.len(), 1))
    }

    /// Advances past `count` fixed-width elements of `width` bytes whose total length
    /// was already checked against the remaining input by [`Self::check_fits`].
    fn advance_checked(&mut self, count: u32, width: usize) -> usize {
        let bytes = usize::try_from(count).unwrap_or(0) * width;
        debug_assert!(bytes <= self.input.len() - self.position);
        self.position += bytes;
        bytes
    }

    fn check_depth(&self, depth: u16) -> Result<(), ThriftError> {
        if depth >= SKIP_DEPTH_MAX {
            return Err(depth_exceeded(self.offset()));
        }
        Ok(())
    }
}

#[cold]
fn depth_exceeded(offset: u32) -> ThriftError {
    ThriftError::DepthExceeded {
        offset,
        limit: SKIP_DEPTH_MAX,
    }
}
