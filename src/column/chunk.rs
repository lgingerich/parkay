//! [`Chunk`]: what a reader needs to know about one column chunk before reading it.

use std::ops::Range;

use super::errors::{ChunkError, Unsupported};
use super::quirks::WriterQuirks;
use crate::metadata::{Encodings, Location, Node, PhysicalType};
use crate::page::Codec;

/// Fixed byte width of one PLAIN value for fixed-width physical types Parkay reads.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum ValueWidth {
    /// 4-byte fixed width (`INT32`, `FLOAT`).
    Four = 4,
    /// 8-byte fixed width (`INT64`, `DOUBLE`).
    Eight = 8,
}

impl ValueWidth {
    /// Width in bytes as a `u32`.
    pub(super) const fn bytes(self) -> u32 {
        self as u32
    }

    /// Width in bytes as a `usize`, for slice indexing.
    pub(super) const fn bytes_usize(self) -> usize {
        self as usize
    }

    /// Number of dense values in `byte_size` bytes.
    ///
    /// Callers must have already validated that `byte_size` is a multiple of
    /// [`bytes`](Self::bytes).
    pub(super) const fn values_in(self, byte_size: u32) -> u32 {
        debug_assert!(byte_size.is_multiple_of(self.bytes()));
        byte_size / self.bytes()
    }
}

/// Narrow unsigned integer width for dictionary codes (`u8`, `u16`, or `u32`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum CodeWidth {
    /// 1-byte unsigned code (`u8`), for dictionaries with at most 256 entries.
    One = 1,
    /// 2-byte little-endian unsigned code (`u16`), for dictionaries with up to 65,536 entries.
    Two = 2,
    /// 4-byte little-endian unsigned code (`u32`), for larger dictionaries.
    Four = 4,
}

impl CodeWidth {
    /// Narrowest code width that represents every index `0..dict_len`.
    pub(super) const fn for_dict_len(dict_len: u32) -> Self {
        if dict_len <= 256 {
            Self::One
        } else if dict_len <= 65_536 {
            Self::Two
        } else {
            Self::Four
        }
    }

    /// Width in bytes as a `u32`.
    pub(super) const fn bytes(self) -> u32 {
        self as u32
    }

    /// Width in bytes as a `usize`, for slice indexing.
    pub(super) const fn bytes_usize(self) -> usize {
        self as usize
    }
}

/// Physical value layout of a supported column chunk.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum ValueKind {
    /// Fixed-width little-endian values (`INT32`, `FLOAT`, `INT64`, `DOUBLE`).
    Fixed(ValueWidth),
    /// Variable-width byte arrays (`BYTE_ARRAY`, 4-byte length prefix per PLAIN value).
    ByteArray,
}

/// One column chunk to read: where its bytes are and what they hold.
///
/// Built from the column's schema node, the chunk's [`Location`], and the file's
/// [`WriterQuirks`], holding copies of what it needs so it borrows none of them.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Chunk {
    start: u64,
    size: u64,
    value_count: u64,
    physical_type: PhysicalType,
    value_kind: ValueKind,
    nullable: bool,
    all_dictionary: bool,
    codec: Codec,
}

impl Chunk {
    /// Describes the chunk at `location` of the column `column`, applying `quirks` from
    /// the file's metadata.
    ///
    /// `location` and `quirks` must come from the same file as `column`; with any other,
    /// reading fails or returns unrelated values.
    ///
    /// # Errors
    ///
    /// Returns an error if `column` is a group, or if the column or the chunk uses
    /// something Parkay does not read yet.
    pub fn new(
        column: Node<'_>,
        location: &Location,
        quirks: WriterQuirks,
    ) -> Result<Self, ChunkError> {
        let Some(physical_type) = column.physical_type() else {
            return Err(ChunkError::NotAColumn);
        };
        if column.repetition_level_max() > 0 || column.definition_level_max() > 1 {
            return Err(ChunkError::Unsupported(Unsupported::Nested));
        }
        let value_kind = match physical_type {
            PhysicalType::Int32 | PhysicalType::Float => ValueKind::Fixed(ValueWidth::Four),
            PhysicalType::Int64 | PhysicalType::Double => ValueKind::Fixed(ValueWidth::Eight),
            PhysicalType::ByteArray => ValueKind::ByteArray,
            PhysicalType::Boolean | PhysicalType::Int96 | PhysicalType::FixedLenByteArray => {
                return Err(ChunkError::Unsupported(Unsupported::PhysicalType(
                    physical_type,
                )));
            }
        };
        let Some(codec) = Codec::of(location.codec()) else {
            return Err(ChunkError::Unsupported(Unsupported::Codec(
                location.codec(),
            )));
        };
        let all_dictionary = location
            .data_page_encodings()
            .is_some_and(Encodings::is_all_dictionary);
        let start = location.start();
        // Extraction checked that `start + compressed_size <= file_size`, so this cannot wrap.
        let end = quirks.pad_chunk_end(start + location.compressed_size());
        Ok(Self {
            start,
            size: end - start,
            value_count: location.value_count(),
            physical_type,
            value_kind,
            nullable: column.definition_level_max() > 0,
            all_dictionary,
            codec,
        })
    }

    /// How the chunk's pages are compressed.
    pub(super) const fn codec(&self) -> Codec {
        self.codec
    }

    /// Physical layout of values in this chunk.
    pub(super) const fn value_kind(&self) -> ValueKind {
        self.value_kind
    }

    /// Whether this chunk is optional (`definition_level_max == 1`).
    pub(super) const fn nullable(&self) -> bool {
        self.nullable
    }

    /// The chunk's bytes in the file: the range a caller fetches to read it.
    ///
    /// For files written by `parquet-mr` before `1.10.0` (PARQUET-816), the end of the
    /// range includes up to 100 bytes of padding, clamped to the start of the file's
    /// footer.
    #[must_use]
    pub const fn byte_range(&self) -> Range<u64> {
        self.start..self.start + self.size
    }

    /// The number of values in the chunk, which for a flat column is its number of rows.
    #[must_use]
    pub const fn value_count(&self) -> u64 {
        self.value_count
    }

    /// The column's Parquet physical type.
    #[must_use]
    pub const fn physical_type(&self) -> PhysicalType {
        self.physical_type
    }

    /// The bytes one value takes in the output for fixed-width columns, or `None` for
    /// variable-width (`BYTE_ARRAY`) columns.
    #[must_use]
    pub const fn value_size(&self) -> Option<u32> {
        match self.value_kind {
            ValueKind::Fixed(width) => Some(width.bytes()),
            ValueKind::ByteArray => None,
        }
    }

    /// The column's maximum definition level: `0` for a required flat column, `1` for an
    /// optional (nullable) flat column.
    #[must_use]
    pub const fn definition_level_max(&self) -> u8 {
        if self.nullable { 1 } else { 0 }
    }

    /// Whether the footer's `encoding_stats` prove every data page in this chunk is
    /// dictionary-encoded.
    ///
    /// When `true`, enabling [`ReadOptions::with_dictionary_codes`](super::ReadOptions::with_dictionary_codes)
    /// lets the caller decode the dictionary once with
    /// [`ColumnReader::read_dictionary`](super::ColumnReader::read_dictionary) and read
    /// compact integer codes from [`ColumnReader::read`](super::ColumnReader::read).
    /// Requires extracting the chunk's [`Location`] with
    /// [`Request::with_data_page_encodings`](crate::metadata::Request::with_data_page_encodings).
    #[must_use]
    pub const fn is_dictionary_encoded(&self) -> bool {
        self.all_dictionary
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Limits;
    use crate::metadata::{
        ChunkFacts, ChunkSlot, Columns, CompressionCodec, Opened, Request, open,
    };
    use crate::thrift::ElementType;
    use crate::thrift::test_support::{Value, encoded};

    fn minimal_file(
        codec_code: i32,
        data_section_len: usize,
        declared_compressed_size: i64,
        created_by: Option<&[u8]>,
    ) -> Vec<u8> {
        let root = Value::Struct(vec![
            (4, Value::Binary(b"schema".to_vec())),
            (5, Value::I32(1)),
        ]);
        let leaf = Value::Struct(vec![
            (1, Value::I32(1)), // INT32
            (3, Value::I32(0)), // REQUIRED
            (4, Value::Binary(b"a".to_vec())),
        ]);
        let column_meta = Value::Struct(vec![
            (1, Value::I32(1)),
            (2, Value::List(ElementType::I32, vec![Value::I32(0)])),
            (
                3,
                Value::List(ElementType::Binary, vec![Value::Binary(b"a".to_vec())]),
            ),
            (4, Value::I32(codec_code)),
            (5, Value::I64(10)),
            (6, Value::I64(40)),
            (7, Value::I64(declared_compressed_size)),
            (9, Value::I64(4)),
        ]);
        let column_chunk = Value::Struct(vec![(2, Value::I64(0)), (3, column_meta)]);
        let row_group = Value::Struct(vec![
            (1, Value::List(ElementType::Struct, vec![column_chunk])),
            (2, Value::I64(40)),
            (3, Value::I64(10)),
        ]);
        let mut footer_fields = vec![
            (1, Value::I32(2)),
            (2, Value::List(ElementType::Struct, vec![root, leaf])),
            (3, Value::I64(10)),
            (4, Value::List(ElementType::Struct, vec![row_group])),
        ];
        if let Some(created_by) = created_by {
            footer_fields.push((6, Value::Binary(created_by.to_vec())));
        }
        let footer = encoded(&Value::Struct(footer_fields));
        let mut file = Vec::new();
        file.extend_from_slice(b"PAR1");
        file.resize(4 + data_section_len, 0);
        file.extend_from_slice(&footer);
        file.extend_from_slice(&u32::try_from(footer.len()).unwrap().to_le_bytes());
        file.extend_from_slice(b"PAR1");
        file
    }

    #[test]
    fn unsupported_codecs_and_group_nodes_are_rejected() {
        let cases = [
            (2, CompressionCodec::Gzip),
            (3, CompressionCodec::Lzo),
            (4, CompressionCodec::Brotli),
        ];
        for (code, codec) in cases {
            let file = minimal_file(code, 40, 40, None);
            let Opened::File { metadata, schema } =
                open(&file, file.len() as u64, &Limits::new(), None).unwrap()
            else {
                panic!("the whole file was given");
            };
            let schema = schema.unwrap();
            let quirks = WriterQuirks::from_metadata(&metadata).unwrap();
            let mut facts = ChunkFacts::new();
            let request = Request::new(Columns::All, 0..1).with_location();
            metadata.extract(&request, &mut facts).unwrap();
            let location = facts
                .location(ChunkSlot {
                    row_group: 0,
                    column: 0,
                })
                .unwrap();
            assert_eq!(
                Chunk::new(schema.column(0).unwrap(), location, quirks),
                Err(ChunkError::Unsupported(Unsupported::Codec(codec))),
                "{codec:?}"
            );
            assert_eq!(
                Chunk::new(schema.node(0).unwrap(), location, quirks),
                Err(ChunkError::NotAColumn)
            );
        }
    }

    fn open_single_chunk_ranges(
        data_section_len: usize,
        declared_size: i64,
        created_by: Option<&[u8]>,
    ) -> (u64, u64, Range<u64>, Range<u64>) {
        let file = minimal_file(0, data_section_len, declared_size, created_by);
        let Opened::File { metadata, schema } =
            open(&file, file.len() as u64, &Limits::new(), None).unwrap()
        else {
            panic!("the whole file was given");
        };
        let schema = schema.unwrap();
        let quirks = WriterQuirks::from_metadata(&metadata).unwrap();
        let mut facts = ChunkFacts::new();
        metadata
            .extract(
                &Request::new(Columns::All, 0..1).with_location(),
                &mut facts,
            )
            .unwrap();
        let loc = facts
            .location(ChunkSlot {
                row_group: 0,
                column: 0,
            })
            .unwrap();
        let padded = Chunk::new(schema.column(0).unwrap(), loc, quirks)
            .unwrap()
            .byte_range();
        let unpadded = Chunk::new(schema.column(0).unwrap(), loc, WriterQuirks::none())
            .unwrap()
            .byte_range();
        (
            quirks.chunk_range_padding(),
            metadata.footer_offset(),
            padded,
            unpadded,
        )
    }

    #[test]
    fn parquet_816_pads_byte_range_and_clamps_to_footer_offset() {
        // Enough space before footer for the full 100-byte pad.
        let (pad, _, padded, unpadded) = open_single_chunk_ranges(
            200,
            40,
            Some(b"parquet-mr version 1.8.1 (build 4aba4dae7bb0d4edbcf7923ae1339f28fd3f7fcf)"),
        );
        assert_eq!(pad, 100);
        assert_eq!(padded, 4..144);
        assert_eq!(unpadded, 4..44);

        // Fewer than 100 bytes before the footer: clamped to `footer_offset`.
        let (tight_pad, footer_offset, tight_range, _) =
            open_single_chunk_ranges(72, 40, Some(b"parquet-mr version 1.9.0 (build abc)"));
        assert_eq!(tight_pad, 100);
        assert_eq!(tight_range, 4..footer_offset);
        assert_eq!(tight_range, 4..76);

        // Fixed writer (`1.10.0`): no padding.
        let (fixed_pad, _, fixed_range, _) =
            open_single_chunk_ranges(200, 40, Some(b"parquet-mr version 1.10.0 (build abc)"));
        assert_eq!(fixed_pad, 0);
        assert_eq!(fixed_range, 4..44);
    }
}
