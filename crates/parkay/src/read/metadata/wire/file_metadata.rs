//! The pass over a footer that opens a file.
//!
//! Thrift has no length prefixes, so finding where anything in a footer starts means
//! passing over everything before it. This pass does that once. It decodes what belongs
//! to the file as a whole and records where each column chunk begins, without decoding
//! the chunks: that record is the footer directory.

use crate::errors::{FooterError, FooterUnsupported as Unsupported, Structure};
use crate::limits::Limits;
#[cfg(feature = "encryption")]
use crate::read::metadata::crypto::{EncryptionAlgorithmInfo, encryption_algorithm_decode};
use crate::read::metadata::template::{Templates, chunks_parse};
use crate::read::metadata::types::{KeyValue, SortingColumn};
use crate::read::metadata::utils::{
    FooterBuffer, duplicate_field, invalid_value, missing_field, read_list_len, read_str, read_u32,
    read_u64,
};
use crate::schema::{Schema, schema_decode};
use crate::thrift::{
    CompactReader, ElementType, Field, FieldCursor, FieldType, Seen, decode_struct,
};
use crate::types::ColumnOrder;

/// What the footer says about one row group as a whole.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(in crate::read::metadata) struct RowGroup {
    pub(in crate::read::metadata) row_count: u64,
    pub(in crate::read::metadata) total_byte_size: u64,
    file_offset: u64,
    total_compressed_size: u64,
    /// Where the list of sorting columns starts in the footer.
    sorting_columns: u32,
    ordinal: i16,
    flags: u8,
}

impl RowGroup {
    const HAS_FILE_OFFSET: u8 = 1 << 0;
    const HAS_TOTAL_COMPRESSED_SIZE: u8 = 1 << 1;
    const HAS_SORTING_COLUMNS: u8 = 1 << 2;
    const HAS_ORDINAL: u8 = 1 << 3;

    /// The fewest bytes a row group can take in a footer: its three required fields,
    /// each a header and a byte, and its stop marker.
    const ENCODED_SIZE_MIN: usize = 7;

    const fn has(&self, flag: u8) -> bool {
        self.flags & flag != 0
    }

    pub(in crate::read::metadata) const fn file_offset(&self) -> Option<u64> {
        if self.has(Self::HAS_FILE_OFFSET) {
            Some(self.file_offset)
        } else {
            None
        }
    }

    pub(in crate::read::metadata) const fn total_compressed_size(&self) -> Option<u64> {
        if self.has(Self::HAS_TOTAL_COMPRESSED_SIZE) {
            Some(self.total_compressed_size)
        } else {
            None
        }
    }

    pub(in crate::read::metadata) const fn ordinal(&self) -> Option<i16> {
        if self.has(Self::HAS_ORDINAL) {
            Some(self.ordinal)
        } else {
            None
        }
    }

    pub(in crate::read::metadata) const fn sorting_columns(&self) -> Option<u32> {
        if self.has(Self::HAS_SORTING_COLUMNS) {
            Some(self.sorting_columns)
        } else {
            None
        }
    }

    pub(in crate::read::metadata) fn rebase_sorting_columns(&mut self, footer: &FooterBuffer) {
        if self.has(Self::HAS_SORTING_COLUMNS) {
            self.sorting_columns = footer.relative_offset(self.sorting_columns);
        }
    }
}

// Keep `RowGroup` compact: one entry is retained per row group in `Metadata`.
const _: () = assert!(size_of::<RowGroup>() == 40);

/// What the pass found: the facts about the file as a whole, and the directory.
#[derive(Debug)]
pub(in crate::read::metadata) struct Footer {
    pub(in crate::read::metadata) version: i32,
    pub(in crate::read::metadata) row_count: u64,
    /// The schema, unless the footer began with the bytes of the one supplied.
    pub(in crate::read::metadata) schema: Option<Schema>,
    /// Leaf columns in the schema, and so column chunks in every row group.
    pub(in crate::read::metadata) column_count: u32,
    /// The directory: where each column chunk starts in the footer, row group by row
    /// group, `column_count` entries for each.
    pub(in crate::read::metadata) chunk_positions: Vec<u32>,
    pub(in crate::read::metadata) row_groups: Vec<RowGroup>,
    /// Where the writer's name starts in the footer.
    pub(in crate::read::metadata) created_by: Option<u32>,
    /// Where the list of column orders starts in the footer.
    pub(in crate::read::metadata) column_orders: Option<u32>,
    /// Where the list of key-value pairs starts in the footer.
    pub(in crate::read::metadata) key_value_metadata: Option<u32>,
    /// Length of the leading version + schema prefix that precedes all retained fields,
    /// or zero if fields did not arrive in canonical `(1, 2, ...)` order.
    pub(in crate::read::metadata) prefix_len: u32,
    /// Decoded `FileMetaData.encryption_algorithm` (field 8), when opened via
    /// `open_encrypted` on a plaintext-footer encrypted file.
    #[cfg(feature = "encryption")]
    pub(in crate::read::metadata) encryption_algorithm: Option<EncryptionAlgorithmInfo>,
    /// Decoded `FileMetaData.footer_signing_key_metadata` (field 9), when present.
    #[cfg(feature = "encryption")]
    pub(in crate::read::metadata) signing_key_metadata: Option<Box<[u8]>>,
    /// Exact byte position in `footer` immediately after the `FileMetaData` stop marker.
    #[cfg(feature = "encryption")]
    pub(in crate::read::metadata) end_position: usize,
}

/// Passes over `footer`, the Thrift bytes of a `FileMetaData`.
///
/// `schema_shared` is the schema of an earlier file. If this footer begins with the
/// same bytes that schema was decoded from, those bytes hold the same schema and are
/// not decoded again.
pub(in crate::read::metadata) fn decode(
    footer: &[u8],
    limits: Limits,
    schema_shared: Option<&Schema>,
) -> Result<Footer, FooterError> {
    decode_inner(footer, limits, schema_shared, false)
}

/// Passes over `footer` while allowing Parquet Modular Encryption fields (8 and 9).
#[cfg(feature = "encryption")]
pub(in crate::read::metadata) fn decode_allowing_encryption(
    footer: &[u8],
    limits: Limits,
    schema_shared: Option<&Schema>,
) -> Result<Footer, FooterError> {
    decode_inner(footer, limits, schema_shared, true)
}

#[inline(never)]
fn decode_inner(
    footer: &[u8],
    limits: Limits,
    schema_shared: Option<&Schema>,
    allow_encryption: bool,
) -> Result<Footer, FooterError> {
    // The footer's length is a `u32` in the file, so every position in it fits one.
    debug_assert!(u32::try_from(footer.len()).is_ok());
    let mut pass = Pass::new(footer, limits, allow_encryption);
    let mut cursor = match schema_shared {
        Some(schema) => pass.resume_after_shared_schema(schema),
        None => FieldCursor::default(),
    };
    while let Some(field) = cursor.next(&mut pass.reader)? {
        pass.field(field)?;
        pass.field_count += 1;
    }
    // Bytes after the stop marker, inside the declared footer length, are ignored, as
    // every other reader ignores them (for signed plaintext footers, `open_encrypted`
    // reads the trailing 28-byte signature starting at `end_position`).
    pass.finish(schema_shared)
}

/// The state of one pass over a footer.
struct Pass<'a> {
    footer: &'a [u8],
    reader: CompactReader<'a>,
    limits: Limits,
    seen: Seen,
    /// Top-level fields read so far, of any kind.
    field_count: u32,
    version: i32,
    row_count: u64,
    schema: Option<Schema>,
    /// Column chunks every row group must have. Set from the schema when the schema
    /// comes first, as every known writer has it, and otherwise from the first row
    /// group, to be checked against the schema at the end.
    chunk_count: Option<u32>,
    chunk_positions: Vec<u32>,
    row_groups: Vec<RowGroup>,
    /// Set when the footer has enough row groups for comparing column chunks with
    /// earlier ones to pay. Otherwise every chunk is parsed.
    templates: Option<Templates>,
    created_by: Option<u32>,
    column_orders: Option<u32>,
    key_value_metadata: Option<u32>,
    prefix_len: u32,
    #[cfg(feature = "encryption")]
    allow_encryption: bool,
    #[cfg(feature = "encryption")]
    encryption_algorithm: Option<EncryptionAlgorithmInfo>,
    #[cfg(feature = "encryption")]
    footer_signing_key_metadata: Option<Box<[u8]>>,
}

impl<'a> Pass<'a> {
    const STRUCTURE: Structure = Structure::FileMetaData;

    #[cfg_attr(
        not(feature = "encryption"),
        expect(
            unused_variables,
            reason = "only used when encryption feature is enabled"
        )
    )]
    const fn new(footer: &'a [u8], limits: Limits, allow_encryption: bool) -> Self {
        Self {
            footer,
            reader: CompactReader::new(footer, 0),
            limits,
            seen: Seen::new(),
            field_count: 0,
            version: 0,
            row_count: 0,
            schema: None,
            chunk_count: None,
            chunk_positions: Vec::new(),
            row_groups: Vec::new(),
            templates: None,
            created_by: None,
            column_orders: None,
            key_value_metadata: None,
            prefix_len: 0,
            #[cfg(feature = "encryption")]
            allow_encryption,
            #[cfg(feature = "encryption")]
            encryption_algorithm: None,
            #[cfg(feature = "encryption")]
            footer_signing_key_metadata: None,
        }
    }

    /// Starts the pass after the version and schema when this footer begins with the
    /// bytes `schema` was decoded from. Returns the cursor to read fields with.
    ///
    /// Equal leading bytes decode to the same fields and end at the same place, because
    /// decoding depends only on the bytes read so far.
    #[inline(never)]
    fn resume_after_shared_schema(&mut self, schema: &Schema) -> FieldCursor {
        // If the caller passed a tighter depth limit than the one `schema` was opened
        // under, fall through to `schema_decode` so `SchemaTooDeep` is reported at the
        // exact offending element.
        if schema.depth_max() > self.limits.schema_depth_max() {
            return FieldCursor::default();
        }
        let Some((footer_prefix, version)) = schema.footer_prefix() else {
            return FieldCursor::default();
        };
        if !self.footer.starts_with(footer_prefix) {
            return FieldCursor::default();
        }
        // A prefix is recorded only for a footer that begins with its version, field 1,
        // and then its schema, field 2.
        self.reader = CompactReader::new(self.footer, footer_prefix.len());
        self.prefix_len = self.reader.offset();
        self.seen = Seen::of(&[1, 2]);
        self.field_count = 2;
        self.version = version;
        self.chunk_count = Some(schema.column_count());
        FieldCursor::after(2)
    }

    /// Handles one top-level field of the footer.
    fn field(&mut self, field: Field) -> Result<(), FooterError> {
        const STRUCTURE: Structure = Pass::STRUCTURE;
        match (field.id(), field.field_type()) {
            (1, FieldType::I32) => {
                self.seen
                    .mark(1, &self.reader, |off| duplicate_field(STRUCTURE, 1, off))?;
                self.version = self.reader.read_i32()?;
            }
            (2, FieldType::List) => {
                self.seen
                    .mark(2, &self.reader, |off| duplicate_field(STRUCTURE, 2, off))?;
                self.schema_decode()?;
            }
            (3, FieldType::I64) => {
                self.seen
                    .mark(3, &self.reader, |off| duplicate_field(STRUCTURE, 3, off))?;
                self.row_count = read_u64(&mut self.reader, STRUCTURE, 3)?;
            }
            (4, FieldType::List) => {
                self.seen
                    .mark(4, &self.reader, |off| duplicate_field(STRUCTURE, 4, off))?;
                self.row_groups_decode()?;
            }
            (5, FieldType::List) => {
                self.seen
                    .mark(5, &self.reader, |off| duplicate_field(STRUCTURE, 5, off))?;
                self.key_value_metadata_skip()?;
            }
            (6, FieldType::Binary) => {
                self.seen
                    .mark(6, &self.reader, |off| duplicate_field(STRUCTURE, 6, off))?;
                // Note: the writer's name, the column orders, and the key-value pairs
                // are located here and decoded lazily from the retained footer bytes
                // when a caller asks (for example, `ColumnPruner` reads `created_by` and
                // `column_orders` once per file).
                self.created_by = Some(self.reader.offset());
                self.reader.skip(ElementType::Binary)?;
            }
            (7, FieldType::List) => {
                self.seen
                    .mark(7, &self.reader, |off| duplicate_field(STRUCTURE, 7, off))?;
                self.column_orders = Some(self.reader.offset());
                self.column_orders_skip()?;
            }
            // The encryption algorithm, and the key metadata that signs a plaintext
            // footer. Either means the file has encrypted columns.
            (8 | 9, _) => self.encryption_field(field)?,
            (_, field_type) => self.skip_unknown_field(field_type)?,
        }
        Ok(())
    }

    /// Handles fields 8 (`encryption_algorithm`) and 9 (`footer_signing_key_metadata`),
    /// outlined so encrypted-footer decoding stays off the plaintext `decode_inner` stack.
    #[cfg(feature = "encryption")]
    #[cold]
    #[inline(never)]
    fn encryption_field(&mut self, field: Field) -> Result<(), FooterError> {
        const STRUCTURE: Structure = Pass::STRUCTURE;
        match (field.id(), field.field_type()) {
            (8, FieldType::Struct) if self.allow_encryption => {
                self.seen
                    .mark(8, &self.reader, |off| duplicate_field(STRUCTURE, 8, off))?;
                self.encryption_algorithm = Some(encryption_algorithm_decode(&mut self.reader)?);
                return Ok(());
            }
            (9, FieldType::Binary) if self.allow_encryption => {
                self.seen
                    .mark(9, &self.reader, |off| duplicate_field(STRUCTURE, 9, off))?;
                self.footer_signing_key_metadata = Some(Box::from(self.reader.read_binary()?));
                return Ok(());
            }
            _ => {}
        }
        Err(FooterError::Unsupported {
            feature: Unsupported::Encryption,
            offset: self.reader.offset(),
        })
    }

    /// Rejects fields 8 and 9 when built without the `encryption` feature, outlined so
    /// error construction stays off the `decode_inner` hot path.
    #[cfg(not(feature = "encryption"))]
    #[cold]
    #[inline(never)]
    fn encryption_field(&self, _field: Field) -> Result<(), FooterError> {
        Err(FooterError::Unsupported {
            feature: Unsupported::Encryption,
            offset: self.reader.offset(),
        })
    }

    #[cold]
    #[inline(never)]
    fn skip_unknown_field(&mut self, field_type: FieldType) -> Result<(), FooterError> {
        self.reader.skip_field(field_type)?;
        Ok(())
    }

    #[inline(never)]
    fn key_value_metadata_skip(&mut self) -> Result<(), FooterError> {
        self.key_value_metadata = Some(self.reader.offset());
        self.reader.skip(ElementType::List)?;
        Ok(())
    }

    #[inline(never)]
    fn schema_decode(&mut self) -> Result<(), FooterError> {
        // The schema can be recognized by its bytes in a later footer only if this
        // footer began with its version and then its schema.
        let is_shareable = self.field_count == 1 && self.seen.contains(1);
        let mut schema = schema_decode(&mut self.reader, self.limits)?;
        if is_shareable {
            schema.set_footer_prefix(&self.footer[..self.reader.position()], self.version);
            self.prefix_len = self.reader.offset();
        }
        if self.chunk_count.is_none() {
            self.chunk_count = Some(schema.column_count());
        }
        self.schema = Some(schema);
        Ok(())
    }

    /// Skips field 7 (`column_orders`), fast-pathing canonical 3-byte `TypeDefined`
    /// entries (`[0x1C, 0x00, 0x00]`) and falling back to [`CompactReader::skip`] on any
    /// non-canonical entry or malformed header so error semantics remain identical.
    #[inline(never)]
    fn column_orders_skip(&mut self) -> Result<(), FooterError> {
        const TYPE_DEFINED: [u8; 3] = [0x1C, 0x00, 0x00];
        let start = self.reader.position();
        if let Ok(header) = self.reader.read_list_header()
            && header.element_type() == Some(ElementType::Struct)
        {
            let count = header.size() as usize;
            let body_start = self.reader.position();
            if let Some(byte_size) = count.checked_mul(TYPE_DEFINED.len())
                && let Some(entries) = self
                    .footer
                    .get(body_start..)
                    .and_then(|s| s.get(..byte_size))
            {
                let (chunks, remainder) = entries.as_chunks::<3>();
                debug_assert_eq!(remainder, [0_u8; 0]);
                if chunks.iter().all(|chunk| *chunk == TYPE_DEFINED) {
                    self.reader = CompactReader::new(self.footer, body_start + byte_size);
                    #[cfg(debug_assertions)]
                    debug_assert_eq!(
                        skip_list_end(self.footer, start),
                        Some(self.reader.position())
                    );
                    return Ok(());
                }
            }
        }
        self.reader = CompactReader::new(self.footer, start);
        self.reader.skip(ElementType::List)?;
        Ok(())
    }

    #[inline(never)]
    fn row_groups_decode(&mut self) -> Result<(), FooterError> {
        let count = read_list_len(&mut self.reader, ElementType::Struct, Pass::STRUCTURE, 4)?;
        let input_left = self.footer.len() - self.reader.position();
        self.templates = Templates::for_row_groups(input_left, count);
        // Each row group takes at least `ENCODED_SIZE_MIN` bytes plus 1 byte per column
        // chunk. Upfront reservations are exact for real files (where every row group
        // exceeds 16 bytes and every chunk exceeds 4 bytes), avoiding a shrink on
        // `into_boxed_slice`, while capped at `input_left` bytes so a bogus header
        // cannot amplify memory before row group 0 is decoded (`docs/perf/open.md`).
        let row_group_min =
            RowGroup::ENCODED_SIZE_MIN.saturating_add(self.chunk_count.unwrap_or(0) as usize);
        let row_groups_max = input_left / row_group_min;
        let row_group_count = (count as usize).min(row_groups_max);
        self.row_groups
            .reserve_exact(row_group_count.min(input_left / size_of::<RowGroup>()));
        if let Some(chunk_count) = self.chunk_count {
            let chunk_count_max = row_group_count.saturating_mul(chunk_count as usize);
            self.chunk_positions
                .reserve_exact(chunk_count_max.min(input_left / size_of::<u32>()));
        }
        for index in 0..count {
            self.row_group_decode(index)?;
        }
        Ok(())
    }

    fn row_group_decode(&mut self, index: u32) -> Result<(), FooterError> {
        const STRUCTURE: Structure = Structure::RowGroup;
        let mut row_group = RowGroup::default();
        let mut seen = Seen::new();
        decode_struct!(
            &mut self.reader,
            seen,
            |field, off| duplicate_field(STRUCTURE, field, off),
            {
                1: FieldType::List => self.column_chunks_locate(index)?,
                2: FieldType::I64 => row_group.total_byte_size = read_u64(&mut self.reader, STRUCTURE, 2)?,
                3: FieldType::I64 => row_group.row_count = read_u64(&mut self.reader, STRUCTURE, 3)?,
                4: FieldType::List => {
                    row_group.sorting_columns = self.reader.offset();
                    row_group.flags |= RowGroup::HAS_SORTING_COLUMNS;
                    self.reader.skip(ElementType::List)?;
                },
                5: FieldType::I64 => {
                    row_group.file_offset = read_u64(&mut self.reader, STRUCTURE, 5)?;
                    row_group.flags |= RowGroup::HAS_FILE_OFFSET;
                },
                6: FieldType::I64 => {
                    row_group.total_compressed_size = read_u64(&mut self.reader, STRUCTURE, 6)?;
                    row_group.flags |= RowGroup::HAS_TOTAL_COMPRESSED_SIZE;
                },
                7: FieldType::I16 => {
                    row_group.ordinal = self.reader.read_i16()?;
                    row_group.flags |= RowGroup::HAS_ORDINAL;
                },
            }
        );
        seen.require(&[1, 2, 3], |field| missing_field(STRUCTURE, field))?;
        self.row_groups.push(row_group);
        Ok(())
    }

    /// Records where each column chunk of one row group starts, and passes over it.
    #[inline(never)]
    fn column_chunks_locate(&mut self, row_group: u32) -> Result<(), FooterError> {
        let found = read_list_len(
            &mut self.reader,
            ElementType::Struct,
            Structure::RowGroup,
            1,
        )?;
        let expected = *self.chunk_count.get_or_insert(found);
        if found != expected {
            return Err(FooterError::ColumnCount {
                row_group,
                found,
                expected,
            });
        }
        // The list's size was checked against the input left, and a chunk is at least a
        // byte, so this grows by at most four bytes for each byte of footer.
        let first = self.chunk_positions.len();
        self.chunk_positions.resize(first + found as usize, 0);
        let chunk_positions = &mut self.chunk_positions[first..];
        let start = self.reader.position();
        let end = match &mut self.templates {
            None => chunks_parse(self.footer, start, chunk_positions)?,
            Some(templates) => {
                locate_chunks_templated(templates, self.footer, start, chunk_positions)?
            }
        };
        self.reader = CompactReader::new(self.footer, end);
        // One entry per column chunk, and every chunk took at least a byte.
        debug_assert!(self.chunk_positions.len() <= self.reader.position());
        Ok(())
    }

    /// Checks what can only be checked once the whole footer has been read.
    #[inline(never)]
    fn finish(self, schema_shared: Option<&Schema>) -> Result<Footer, FooterError> {
        const STRUCTURE: Structure = Pass::STRUCTURE;
        self.seen
            .require(&[1, 2, 3, 4], |field| missing_field(STRUCTURE, field))?;
        let column_count = match (&self.schema, schema_shared) {
            (Some(schema), _) => schema.column_count(),
            (None, Some(schema)) => {
                debug_assert!(self.seen.contains(2));
                schema.column_count()
            }
            // Field 2 was seen, so the schema was decoded or taken from the one
            // supplied.
            (None, None) => return Err(missing_field(STRUCTURE, 2)),
        };
        // Row groups that came before the schema were checked against each other.
        if let Some(found) = self.chunk_count
            && found != column_count
        {
            return Err(FooterError::ColumnCount {
                row_group: 0,
                found,
                expected: column_count,
            });
        }
        debug_assert_eq!(
            self.chunk_positions.len(),
            self.row_groups.len() * column_count as usize
        );
        #[cfg(feature = "encryption")]
        let end_position = self.reader.position();
        Ok(Footer {
            version: self.version,
            row_count: self.row_count,
            schema: self.schema,
            column_count,
            chunk_positions: self.chunk_positions,
            row_groups: self.row_groups,
            created_by: self.created_by,
            column_orders: self.column_orders,
            key_value_metadata: self.key_value_metadata,
            prefix_len: self.prefix_len,
            #[cfg(feature = "encryption")]
            encryption_algorithm: self.encryption_algorithm,
            #[cfg(feature = "encryption")]
            signing_key_metadata: self.footer_signing_key_metadata,
            #[cfg(feature = "encryption")]
            end_position,
        })
    }
}

/// Outlined wrapper around [`Templates::chunks_locate`] so SIMD template matching gets a
/// dedicated register frame instead of spilling SIMD registers across `file_metadata::decode_inner`.
#[inline(never)]
fn locate_chunks_templated(
    templates: &mut Templates,
    footer: &[u8],
    start: usize,
    chunk_positions: &mut [u32],
) -> Result<usize, FooterError> {
    templates.chunks_locate(footer, start, chunk_positions)
}

/// Where the list that starts at `start` ends, by skipping it. Used to cross-check
/// fast-path list skipping in debug and test builds.
#[cfg(debug_assertions)]
fn skip_list_end(footer: &[u8], start: usize) -> Option<usize> {
    let mut reader = CompactReader::new(footer, start);
    reader.skip(ElementType::List).ok()?;
    Some(reader.position())
}

/// Decodes a `ColumnOrder`, a union of empty structs.
pub(in crate::read::metadata) fn column_order_decode(
    reader: &mut CompactReader<'_>,
) -> Result<ColumnOrder, FooterError> {
    let union_offset = reader.offset();
    let mut cursor = FieldCursor::default();
    let Some(member) = cursor.next(reader)? else {
        // An order the writer did not state is one this reader cannot use.
        return Ok(ColumnOrder::Unrecognized);
    };
    let column_order = match (member.id(), member.field_type()) {
        (1, FieldType::Struct) => ColumnOrder::TypeDefined,
        (2, FieldType::Struct) => ColumnOrder::Ieee754Total,
        (3, FieldType::Struct) => ColumnOrder::Int96Timestamp,
        _ => ColumnOrder::Unrecognized,
    };
    reader.skip_field(member.field_type())?;
    if cursor.next(reader)?.is_some() {
        return Err(invalid_value(Structure::ColumnOrder, 1, union_offset));
    }
    Ok(column_order)
}

/// Decodes one `SortingColumn`, validating that `column_idx` is non-negative and less
/// than `column_count`.
pub(in crate::read::metadata) fn sorting_column_decode(
    reader: &mut CompactReader<'_>,
    column_count: u32,
) -> Result<SortingColumn, FooterError> {
    const STRUCTURE: Structure = Structure::SortingColumn;
    let mut column_index = 0_u32;
    let mut column_index_offset = 0_u32;
    let mut descending = false;
    let mut nulls_first = false;
    let mut seen = Seen::new();
    decode_struct!(
        reader,
        seen,
        |field, off| duplicate_field(STRUCTURE, field, off),
        {
            1: FieldType::I32 => {
                column_index_offset = reader.offset();
                column_index = read_u32(reader, STRUCTURE, 1)?;
            },
            2: FieldType::Bool(value) => descending = value,
            3: FieldType::Bool(value) => nulls_first = value,
        }
    );
    seen.require(&[1, 2, 3], |field| missing_field(STRUCTURE, field))?;
    if column_index >= column_count {
        return Err(invalid_value(STRUCTURE, 1, column_index_offset));
    }
    Ok(SortingColumn {
        column_index,
        descending,
        nulls_first,
    })
}

/// Reads the writer's name, the string field of the `FileMetaData` whose value starts
/// at `position` in `footer`.
pub(in crate::read::metadata) fn created_by_decode(
    footer: &FooterBuffer,
    position: u32,
) -> Result<&str, FooterError> {
    let mut reader = footer.reader_at(position);
    read_str(&mut reader, Structure::FileMetaData, 6).map_err(|error| footer.shift_error(error))
}

/// A list of structures the pass went over without decoding, read one element at a
/// time. The accessors one level up are built on this, so that they hold no Thrift.
#[derive(Debug, Clone)]
pub(in crate::read::metadata) struct StructList<'a> {
    footer: &'a FooterBuffer,
    reader: CompactReader<'a>,
    /// Elements not yet read. Zero once one has failed to decode.
    remaining: u32,
}

impl<'a> StructList<'a> {
    /// The list that starts at `position` in `footer` and is the value of `field` of
    /// `structure`.
    pub(in crate::read::metadata) fn open(
        footer: &'a FooterBuffer,
        position: u32,
        structure: Structure,
        field: u8,
    ) -> Result<Self, FooterError> {
        let mut reader = footer.reader_at(position);
        let remaining = read_list_len(&mut reader, ElementType::Struct, structure, field)
            .map_err(|error| footer.shift_error(error))?;
        Ok(Self {
            footer,
            reader,
            remaining,
        })
    }

    /// Elements not yet read.
    pub(in crate::read::metadata) const fn remaining(&self) -> u32 {
        self.remaining
    }

    /// Decodes the next element with `decode`. `None` once every element has been
    /// read, or after one has failed to decode: what follows it cannot be found.
    pub(in crate::read::metadata) fn decode_next<T>(
        &mut self,
        decode: impl FnOnce(&mut CompactReader<'a>) -> Result<T, FooterError>,
    ) -> Option<Result<T, FooterError>> {
        self.remaining = self.remaining.checked_sub(1)?;
        let element = decode(&mut self.reader).map_err(|error| self.footer.shift_error(error));
        if element.is_err() {
            self.remaining = 0;
        }
        Some(element)
    }
}

/// Decodes one `KeyValue` pair of a file's metadata.
pub(in crate::read::metadata) fn key_value_decode<'a>(
    reader: &mut CompactReader<'a>,
) -> Result<KeyValue<'a>, FooterError> {
    const STRUCTURE: Structure = Structure::KeyValue;
    let mut pair = KeyValue {
        key: "",
        value: None,
    };
    let mut seen = Seen::new();
    decode_struct!(
        reader,
        seen,
        |field, off| duplicate_field(STRUCTURE, field, off),
        {
            1: FieldType::Binary => pair.key = read_str(reader, STRUCTURE, 1)?,
            2: FieldType::Binary => pair.value = Some(read_str(reader, STRUCTURE, 2)?),
        }
    );
    seen.require(&[1], |field| missing_field(STRUCTURE, field))?;
    Ok(pair)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::thrift::test_support::{Value, encoded};

    #[test]
    fn shared_schema_does_not_bypass_tighter_depth_limit() {
        let elements = vec![
            Value::Struct(vec![
                (4, Value::Binary(b"root".to_vec())),
                (5, Value::I32(1)),
            ]),
            Value::Struct(vec![
                (3, Value::I32(1)),
                (4, Value::Binary(b"g1".to_vec())),
                (5, Value::I32(1)),
            ]),
            Value::Struct(vec![
                (3, Value::I32(1)),
                (4, Value::Binary(b"g2".to_vec())),
                (5, Value::I32(1)),
            ]),
            Value::Struct(vec![
                (1, Value::I32(1)),
                (3, Value::I32(1)),
                (4, Value::Binary(b"leaf".to_vec())),
            ]),
        ];
        let footer = encoded(&Value::Struct(vec![
            (1, Value::I32(1)),
            (2, Value::List(ElementType::Struct, elements)),
            (3, Value::I64(0)),
            (4, Value::List(ElementType::Struct, vec![])),
        ]));

        let loose = Limits::new().with_schema_depth_max(8);
        let decoded = decode(&footer, loose, None).unwrap();
        let shared = decoded.schema.expect("first open decodes schema");
        assert_eq!(shared.depth_max(), 3);

        // Reusing with a sufficient limit skips decoding.
        let reused = decode(
            &footer,
            Limits::new().with_schema_depth_max(3),
            Some(&shared),
        )
        .unwrap();
        assert!(reused.schema.is_none());

        // Reusing with a tighter limit still rejects the schema at the offending element.
        let tight = Limits::new().with_schema_depth_max(2);
        assert_eq!(
            decode(&footer, tight, Some(&shared)).unwrap_err(),
            FooterError::SchemaTooDeep {
                element: 3,
                limit: 2,
            }
        );
    }
}
