//! Zero-allocation streaming Thrift compact-protocol writer for Parquet footers, page
//! headers, page indexes, and Bloom filter headers.
//!
//! Reference: Apache Thrift `doc/specs/thrift-compact-protocol.md`.

use crate::primitives::varint::{
    write_uleb128_u32, write_zigzag_i16, write_zigzag_i32, write_zigzag_i64,
};

use super::types::{ElementType, wire_type};

/// Streaming Thrift compact-protocol encoder writing directly into a caller-owned
/// `Vec<u8>`.
#[derive(Debug)]
pub(crate) struct CompactWriter<'a> {
    out: &'a mut Vec<u8>,
}

impl<'a> CompactWriter<'a> {
    /// Creates a writer that appends compact-protocol bytes to `out`.
    #[inline]
    pub(crate) fn new(out: &'a mut Vec<u8>) -> Self {
        Self { out }
    }

    /// Writes a Thrift struct by invoking `body` with a scoped [`StructWriter`], then
    /// unconditionally appends `wire_type::STOP` (`0x00`).
    #[inline]
    pub(crate) fn write_struct<R>(
        &mut self,
        body: impl FnOnce(&mut StructWriter<'_, 'a>) -> R,
    ) -> R {
        let mut sw = StructWriter {
            writer: self,
            last_field_id: 0,
        };
        let res = body(&mut sw);
        sw.writer.out.push(wire_type::STOP);
        res
    }

    /// Writes a Thrift compact-protocol list header for `len` elements of `element_type`.
    ///
    /// `len` must fit in `i32` (`len <= i32::MAX as usize`).
    #[inline]
    pub(crate) fn write_list_header(&mut self, element_type: ElementType, len: usize) {
        debug_assert!(i32::try_from(len).is_ok());
        let type_code = element_wire_type(element_type);
        if len < 15 {
            self.out.push(((len as u8) << 4) | type_code);
        } else {
            self.out.push(0xF0 | type_code);
            write_uleb128_u32(self.out, len as u32);
        }
    }

    /// Writes one element of a `list<bool>` using Thrift Compact Protocol's canonical
    /// `BOOL_TRUE (1)` / `BOOL_FALSE (2)` encoding (never `0`).
    #[cfg(test)]
    #[inline]
    pub(crate) fn write_bool_element(&mut self, value: bool) {
        self.out.push(if value {
            wire_type::BOOL_TRUE
        } else {
            wire_type::BOOL_FALSE
        });
    }

    /// Writes a single `i8` value.
    #[inline]
    pub(crate) fn write_i8(&mut self, value: i8) {
        self.out.push(value.cast_unsigned());
    }

    /// Writes a zigzag + ULEB128 `i16` value.
    #[inline]
    pub(crate) fn write_i16(&mut self, value: i16) {
        write_zigzag_i16(self.out, value);
    }

    /// Writes a zigzag + ULEB128 `i32` value.
    #[inline]
    pub(crate) fn write_i32(&mut self, value: i32) {
        write_zigzag_i32(self.out, value);
    }

    /// Writes a zigzag + ULEB128 `i64` value.
    #[inline]
    pub(crate) fn write_i64(&mut self, value: i64) {
        write_zigzag_i64(self.out, value);
    }

    /// Writes an 8-byte little-endian IEEE 754 `f64` value.
    #[cfg(test)]
    #[inline]
    pub(crate) fn write_double(&mut self, value: f64) {
        self.out.extend_from_slice(&value.to_le_bytes());
    }

    /// Writes a length-prefixed binary or UTF-8 string value.
    ///
    /// `bytes.len()` must fit in `i32`.
    #[inline]
    pub(crate) fn write_binary(&mut self, bytes: &[u8]) {
        debug_assert!(i32::try_from(bytes.len()).is_ok());
        write_uleb128_u32(self.out, bytes.len() as u32);
        self.out.extend_from_slice(bytes);
    }

    /// Writes a UTF-8 string value (identical wire encoding to binary).
    #[inline]
    pub(crate) fn write_str(&mut self, s: &str) {
        self.write_binary(s.as_bytes());
    }
}

/// Scoped writer for one Thrift struct. Fields must be emitted in strictly ascending
/// `field_id` order; `wire_type::STOP` is appended automatically by
/// [`CompactWriter::write_struct`].
pub(crate) struct StructWriter<'w, 'buf> {
    writer: &'w mut CompactWriter<'buf>,
    last_field_id: i16,
}

impl<'buf> StructWriter<'_, 'buf> {
    /// Writes a compact-protocol field header for `field_id` and `field_wire_type`.
    #[inline]
    fn write_field_header(&mut self, field_id: i16, field_wire_type: u8) {
        debug_assert!(field_id > self.last_field_id);
        let delta = field_id - self.last_field_id;
        if (1..=15).contains(&delta) {
            self.writer
                .out
                .push(((delta.cast_unsigned() as u8) << 4) | field_wire_type);
        } else {
            self.writer.out.push(field_wire_type);
            write_zigzag_i16(self.writer.out, field_id);
        }
        self.last_field_id = field_id;
    }

    /// Writes a boolean struct field (inlined into the field header).
    #[inline]
    pub(crate) fn field_bool(&mut self, field_id: i16, value: bool) {
        let code = if value {
            wire_type::BOOL_TRUE
        } else {
            wire_type::BOOL_FALSE
        };
        self.write_field_header(field_id, code);
    }

    /// Writes an `i8` struct field.
    #[inline]
    pub(crate) fn field_i8(&mut self, field_id: i16, value: i8) {
        self.write_field_header(field_id, wire_type::I8);
        self.writer.write_i8(value);
    }

    /// Writes an `i16` struct field.
    #[inline]
    pub(crate) fn field_i16(&mut self, field_id: i16, value: i16) {
        self.write_field_header(field_id, wire_type::I16);
        self.writer.write_i16(value);
    }

    /// Writes an `i32` struct field.
    #[inline]
    pub(crate) fn field_i32(&mut self, field_id: i16, value: i32) {
        self.write_field_header(field_id, wire_type::I32);
        self.writer.write_i32(value);
    }

    /// Writes an `i64` struct field.
    #[inline]
    pub(crate) fn field_i64(&mut self, field_id: i16, value: i64) {
        self.write_field_header(field_id, wire_type::I64);
        self.writer.write_i64(value);
    }

    /// Writes a `double` (`f64`) struct field.
    #[cfg(test)]
    #[inline]
    pub(crate) fn field_double(&mut self, field_id: i16, value: f64) {
        self.write_field_header(field_id, wire_type::DOUBLE);
        self.writer.write_double(value);
    }

    /// Writes a `binary` struct field.
    #[inline]
    pub(crate) fn field_binary(&mut self, field_id: i16, bytes: &[u8]) {
        self.write_field_header(field_id, wire_type::BINARY);
        self.writer.write_binary(bytes);
    }

    /// Writes a UTF-8 `string` struct field.
    #[inline]
    pub(crate) fn field_str(&mut self, field_id: i16, value: &str) {
        self.field_binary(field_id, value.as_bytes());
    }

    /// Writes a nested struct field, automatically appending its `STOP` byte.
    #[inline]
    pub(crate) fn field_struct<R>(
        &mut self,
        field_id: i16,
        body: impl FnOnce(&mut StructWriter<'_, 'buf>) -> R,
    ) -> R {
        self.write_field_header(field_id, wire_type::STRUCT);
        self.writer.write_struct(body)
    }

    /// Writes a `list<T>` struct field with header followed by `body` writing each element.
    #[inline]
    pub(crate) fn field_list<R>(
        &mut self,
        field_id: i16,
        element_type: ElementType,
        len: usize,
        body: impl FnOnce(&mut CompactWriter<'buf>) -> R,
    ) -> R {
        self.write_field_header(field_id, wire_type::LIST);
        self.writer.write_list_header(element_type, len);
        body(self.writer)
    }
}

/// 4-bit compact-protocol element type code for list/set/map headers.
///
/// For `ElementType::Bool`, Apache Thrift Compact Protocol and `arrow-rs` emit `2`
/// (`BOOL_FALSE`) in list headers.
#[inline]
const fn element_wire_type(element_type: ElementType) -> u8 {
    match element_type {
        ElementType::Bool => wire_type::BOOL_FALSE,
        ElementType::I8 => wire_type::I8,
        ElementType::I16 => wire_type::I16,
        ElementType::I32 => wire_type::I32,
        ElementType::I64 => wire_type::I64,
        ElementType::Double => wire_type::DOUBLE,
        ElementType::Binary => wire_type::BINARY,
        ElementType::List => wire_type::LIST,
        ElementType::Set => wire_type::SET,
        ElementType::Map => wire_type::MAP,
        ElementType::Struct => wire_type::STRUCT,
        ElementType::Uuid => wire_type::UUID,
    }
}

#[cfg(test)]
mod tests {
    use proptest::prelude::*;

    use super::CompactWriter;
    use crate::thrift::{CompactReader, ElementType, FieldCursor, FieldType};

    #[test]
    fn compact_writer_roundtrips_scalars() {
        let mut buf = Vec::new();
        CompactWriter::new(&mut buf).write_struct(|s| {
            s.field_bool(1, true);
            s.field_bool(2, false);
            s.field_i8(3, -42);
            s.field_i16(4, i16::MIN);
            s.field_i32(5, i32::MAX);
            s.field_i64(6, i64::MIN);
            s.field_double(7, 1.25_f64);
            s.field_str(8, "parkay");
            s.field_binary(9, &[0, 1, 2, 255]);
        });

        let mut reader = CompactReader::new(&buf, 0);
        let mut cursor = FieldCursor::default();
        assert_eq!(
            cursor.next(&mut reader).unwrap().unwrap().field_type(),
            FieldType::Bool(true)
        );
        assert_eq!(
            cursor.next(&mut reader).unwrap().unwrap().field_type(),
            FieldType::Bool(false)
        );
        assert_eq!(
            cursor.next(&mut reader).unwrap().unwrap().field_type(),
            FieldType::I8
        );
        assert_eq!(reader.read_i8().unwrap(), -42);
        assert_eq!(
            cursor.next(&mut reader).unwrap().unwrap().field_type(),
            FieldType::I16
        );
        assert_eq!(reader.read_i16().unwrap(), i16::MIN);
        assert_eq!(
            cursor.next(&mut reader).unwrap().unwrap().field_type(),
            FieldType::I32
        );
        assert_eq!(reader.read_i32().unwrap(), i32::MAX);
        assert_eq!(
            cursor.next(&mut reader).unwrap().unwrap().field_type(),
            FieldType::I64
        );
        assert_eq!(reader.read_i64().unwrap(), i64::MIN);
        assert_eq!(
            cursor.next(&mut reader).unwrap().unwrap().field_type(),
            FieldType::Double
        );
        assert_eq!(reader.read_double().unwrap().to_bits(), 1.25_f64.to_bits());
        assert_eq!(
            cursor.next(&mut reader).unwrap().unwrap().field_type(),
            FieldType::Binary
        );
        assert_eq!(reader.read_binary().unwrap(), b"parkay");
        assert_eq!(
            cursor.next(&mut reader).unwrap().unwrap().field_type(),
            FieldType::Binary
        );
        assert_eq!(reader.read_binary().unwrap(), &[0, 1, 2, 255]);
        assert!(cursor.next(&mut reader).unwrap().is_none());
        assert_eq!(reader.position(), buf.len());
    }

    #[test]
    fn compact_writer_roundtrips_bool_list_struct_and_large_field_deltas() {
        let mut buf = Vec::new();
        CompactWriter::new(&mut buf).write_struct(|s| {
            // Delta > 15 tests the long field-id encoding.
            s.field_list(30, ElementType::Bool, 3, |w| {
                w.write_bool_element(true);
                w.write_bool_element(false);
                w.write_bool_element(true);
            });
            s.field_struct(31, |inner| {
                inner.field_i32(1, 99);
            });
        });

        let mut reader = CompactReader::new(&buf, 0);
        let mut cursor = FieldCursor::default();
        let f30 = cursor.next(&mut reader).unwrap().unwrap();
        assert_eq!((f30.id(), f30.field_type()), (30, FieldType::List));
        let lh = reader.read_list_header().unwrap();
        assert_eq!(lh.element_type(), Some(ElementType::Bool));
        assert_eq!(lh.size(), 3);
        // Verify raw wire bytes for `list<bool>` are `1` and `2`, never `0`.
        let list_start = reader.position();
        assert_eq!(&buf[list_start..list_start + 3], &[1, 2, 1]);
        assert!(reader.read_bool_element().unwrap());
        assert!(!reader.read_bool_element().unwrap());
        assert!(reader.read_bool_element().unwrap());

        let f31 = cursor.next(&mut reader).unwrap().unwrap();
        assert_eq!((f31.id(), f31.field_type()), (31, FieldType::Struct));
        let mut inner_cursor = FieldCursor::default();
        let inner_f1 = inner_cursor.next(&mut reader).unwrap().unwrap();
        assert_eq!((inner_f1.id(), inner_f1.field_type()), (1, FieldType::I32));
        assert_eq!(reader.read_i32().unwrap(), 99);
        assert!(inner_cursor.next(&mut reader).unwrap().is_none());

        assert!(cursor.next(&mut reader).unwrap().is_none());
        assert_eq!(reader.position(), buf.len());
    }

    proptest! {
        #[test]
        fn proptest_compact_writer_roundtrip(
            b in any::<bool>(),
            v8 in any::<i8>(),
            v16 in any::<i16>(),
            v32 in any::<i32>(),
            v64 in any::<i64>(),
            f in any::<f64>(),
            bytes in prop::collection::vec(any::<u8>(), 0..64),
            bools in prop::collection::vec(any::<bool>(), 0..32),
        ) {
            let mut buf = Vec::new();
            CompactWriter::new(&mut buf).write_struct(|s| {
                s.field_bool(1, b);
                s.field_i8(2, v8);
                s.field_i16(3, v16);
                s.field_i32(4, v32);
                s.field_i64(5, v64);
                s.field_double(6, f);
                s.field_binary(7, &bytes);
                s.field_list(8, ElementType::Bool, bools.len(), |w| {
                    for &elem in &bools {
                        w.write_bool_element(elem);
                    }
                });
            });

            let mut reader = CompactReader::new(&buf, 0);
            let mut cursor = FieldCursor::default();
            prop_assert_eq!(cursor.next(&mut reader).unwrap().unwrap().field_type(), FieldType::Bool(b));
            let _ = cursor.next(&mut reader).unwrap().unwrap();
            prop_assert_eq!(reader.read_i8().unwrap(), v8);
            let _ = cursor.next(&mut reader).unwrap().unwrap();
            prop_assert_eq!(reader.read_i16().unwrap(), v16);
            let _ = cursor.next(&mut reader).unwrap().unwrap();
            prop_assert_eq!(reader.read_i32().unwrap(), v32);
            let _ = cursor.next(&mut reader).unwrap().unwrap();
            prop_assert_eq!(reader.read_i64().unwrap(), v64);
            let _ = cursor.next(&mut reader).unwrap().unwrap();
            prop_assert_eq!(reader.read_double().unwrap().to_bits(), f.to_bits());
            let _ = cursor.next(&mut reader).unwrap().unwrap();
            prop_assert_eq!(reader.read_binary().unwrap(), bytes.as_slice());
            let _ = cursor.next(&mut reader).unwrap().unwrap();
            let lh = reader.read_list_header().unwrap();
            prop_assert_eq!(lh.size() as usize, bools.len());
            for &expected in &bools {
                prop_assert_eq!(reader.read_bool_element().unwrap(), expected);
            }
            prop_assert!(cursor.next(&mut reader).unwrap().is_none());
            prop_assert_eq!(reader.position(), buf.len());
        }
    }
}
