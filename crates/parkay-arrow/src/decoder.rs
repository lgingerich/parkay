//! Sans-I/O row-group decoder producing Apache Arrow [`RecordBatch`]es directly from
//! caller-supplied column-chunk bytes.

use std::collections::HashMap;
use std::ops::Range;
use std::sync::Arc;

use arrow_array::RecordBatch;
use arrow_buffer::MutableBuffer;
use arrow_schema::{DataType, SchemaRef};
use parkay::Limits;
use parkay::column::{Chunk, ChunkBytes, Codecs, ColumnReader, RowSelection};
use parkay::metadata::{
    ChunkFacts, ChunkSlot, Columns, Metadata, Request, Schema as ParquetSchema,
};
use parkay::pruning::OffsetIndex;

use crate::ArrowError;
use crate::array::assemble::assemble_columns;
use crate::array::dict::{
    LoadedDictionary, decode_dictionary_batch, decode_fallback_dictionary_batch, load_dictionary,
};
use crate::array::leaf::{BatchSizing, BatchWindow, DecodedLeaf, LeafInput, decode_leaf_batch};
use crate::schema::ArrowSchemaPlan;
use crate::unchecked;

/// Supplies already-fetched Parquet column chunk bytes to a [`RowGroupDecoder`].
///
/// Implement this for zero-copy in-memory buffers (`&[u8]`, `Bytes`), coalesced I/O
/// fetches, or async/object-store prefetch maps.
pub trait ChunkDataSource {
    /// Returns the fetched bytes covering `column`'s chunk range in the active row group.
    ///
    /// Returning `None` causes [`RowGroupDecoder::next_batch`] to fail with
    /// [`ArrowError::MissingBytes`].
    fn chunk_bytes(&self, column: u32) -> Option<ChunkBytes<'_>>;
}

impl ChunkDataSource for &[u8] {
    #[inline]
    fn chunk_bytes(&self, _column: u32) -> Option<ChunkBytes<'_>> {
        Some(ChunkBytes::new(self, 0))
    }
}

impl ChunkDataSource for Vec<u8> {
    #[inline]
    fn chunk_bytes(&self, _column: u32) -> Option<ChunkBytes<'_>> {
        Some(ChunkBytes::new(self.as_slice(), 0))
    }
}

/// Per-leaf dictionary decoding state inside a [`RowGroupDecoder`].
#[derive(Debug)]
enum LeafDictionary {
    /// Materialized flat values.
    Materialized,
    /// All pages in this chunk are dictionary-encoded: load once via `read_dictionary`,
    /// then read narrow integer codes on each batch.
    Preserved {
        key_type: DataType,
        loaded: Option<LoadedDictionary>,
    },
    /// Schema requires `Dictionary(key_type, V)` on a chunk whose Parquet pages fell back
    /// from dictionary encoding: decode materialized values and dictionary-encode per batch.
    Fallback,
}

/// Per-leaf runtime state inside a [`RowGroupDecoder`].
#[derive(Debug)]
struct LeafRuntime {
    column_index: u32,
    chunk: Chunk,
    reader: ColumnReader,
    dictionary: LeafDictionary,
    /// Adaptive buffer sizing hint updated after each decoded batch.
    last_sizing: Option<BatchSizing>,
    /// Reusable fixed-width decode scratch buffer for leaves whose [`LeafConversion`]
    /// allocates a separate Arrow output buffer (e.g. `INT64 -> Decimal128`).
    convert_scratch: Option<MutableBuffer>,
}

/// Validated row-group selection bitmask paired with its `u32`-checked row count.
#[derive(Debug)]
struct ValidatedSelection {
    bitmask: Vec<u8>,
    total_rows: u32,
}

/// Sans-I/O decoder for one row group of a Parquet file.
///
/// Extracts only the projected columns' chunk metadata (`O(projected)` on wide tables),
/// advertises their exact file byte ranges via [`Self::chunk_ranges`], and decodes
/// [`RecordBatch`]es directly into 64-byte-aligned Arrow buffers with zero intermediate
/// copies.
#[derive(Debug)]
pub struct RowGroupDecoder {
    plan: Arc<ArrowSchemaPlan>,
    parquet_schema: Arc<ParquetSchema>,
    leaves: Vec<LeafRuntime>,
    codecs: Codecs,
    row_group_rows: u64,
    rows_read: u64,
    selection: Option<ValidatedSelection>,
    offset_indexes: HashMap<u32, OffsetIndex>,
}

impl RowGroupDecoder {
    /// Prepares a decoder for `row_group` under `plan`.
    ///
    /// # Errors
    ///
    /// Returns an error if `row_group` is out of range, metadata extraction fails, or
    /// any projected chunk cannot be opened.
    pub fn try_new(
        plan: Arc<ArrowSchemaPlan>,
        parquet_schema: Arc<ParquetSchema>,
        metadata: &Metadata,
        row_group: u32,
        limits: &Limits,
    ) -> Result<Self, ArrowError> {
        let rg_count = metadata.row_group_count();
        let Some(row_group_rows) = metadata.row_group_row_count(row_group) else {
            return Err(ArrowError::InvalidRowGroup {
                index: row_group,
                row_group_count: rg_count,
            });
        };

        let leaf_cols = plan.leaf_columns();
        let mut facts = ChunkFacts::new();
        if !leaf_cols.is_empty() {
            let request = Request::new(Columns::Indices(leaf_cols), row_group..row_group + 1)
                .with_location()
                .with_data_page_encodings();
            metadata.extract(&request, &mut facts)?;
        }

        let mut leaves = Vec::with_capacity(plan.leaves().len());
        for leaf_plan in plan.leaves() {
            let Ok(col_pos) = leaf_cols.binary_search(&leaf_plan.column_index) else {
                return Err(ArrowError::InvalidProjection {
                    reason: format!("missing column {} in leaf_columns", leaf_plan.column_index),
                });
            };
            let slot = ChunkSlot {
                row_group: 0,
                column: col_pos as u32,
            };
            let Some(location) = facts.location(slot) else {
                return Err(ArrowError::InvalidProjection {
                    reason: format!(
                        "missing chunk location for row group {row_group}, column {}",
                        leaf_plan.column_index
                    ),
                });
            };
            let Some(col_node) = parquet_schema.column(leaf_plan.column_index) else {
                return Err(ArrowError::InvalidProjection {
                    reason: format!("missing schema node for column {}", leaf_plan.column_index),
                });
            };
            let chunk = Chunk::new(col_node, location)?;
            let (read_options, dictionary) = match &leaf_plan.data_type {
                DataType::Dictionary(key_type, _) => {
                    if chunk.is_dictionary_encoded() {
                        (
                            leaf_plan.read_options.with_dictionary_codes(true),
                            LeafDictionary::Preserved {
                                key_type: (**key_type).clone(),
                                loaded: None,
                            },
                        )
                    } else {
                        (leaf_plan.read_options, LeafDictionary::Fallback)
                    }
                }
                _ => (leaf_plan.read_options, LeafDictionary::Materialized),
            };
            let mut reader = ColumnReader::new();
            reader.begin(&chunk, limits, read_options);
            leaves.push(LeafRuntime {
                column_index: leaf_plan.column_index,
                chunk,
                reader,
                dictionary,
                last_sizing: None,
                convert_scratch: None,
            });
        }

        Ok(Self {
            plan,
            parquet_schema,
            leaves,
            codecs: Codecs::new(),
            row_group_rows,
            rows_read: 0,
            selection: None,
            offset_indexes: HashMap::new(),
        })
    }

    /// Attaches decoded [`OffsetIndex`]es keyed by Parquet leaf column index so
    /// selection-aware decoding skips all-zero pages via
    /// [`ColumnReader::read_selected_indexed`].
    #[must_use]
    pub fn with_offset_indexes(mut self, offset_indexes: HashMap<u32, OffsetIndex>) -> Self {
        self.offset_indexes = offset_indexes;
        self
    }

    /// Attaches an LSB-first row-selection bitmask covering all [`Self::row_group_rows`]
    /// rows of this row group.
    ///
    /// # Errors
    ///
    /// Returns [`ArrowError::InvalidRowSelection`] if the bitmask is too short or the
    /// row group exceeds `u32::MAX` rows.
    pub fn with_row_selection(mut self, bitmask: Vec<u8>) -> Result<Self, ArrowError> {
        let Ok(rows_u32) = u32::try_from(self.row_group_rows) else {
            return Err(ArrowError::InvalidRowSelection {
                reason: format!(
                    "row group row count {} exceeds u32::MAX",
                    self.row_group_rows
                ),
            });
        };
        let _ = RowSelection::new(&bitmask, rows_u32)?;
        self.selection = Some(ValidatedSelection {
            bitmask,
            total_rows: rows_u32,
        });
        Ok(self)
    }

    /// The resolved Arrow [`SchemaRef`] of batches emitted by this decoder.
    #[must_use]
    pub fn arrow_schema(&self) -> &SchemaRef {
        self.plan.arrow_schema()
    }

    /// Total rows in this row group.
    #[must_use]
    pub const fn row_group_rows(&self) -> u64 {
        self.row_group_rows
    }

    /// Remaining rows not yet decoded in this row group.
    #[must_use]
    pub const fn remaining_rows(&self) -> u64 {
        self.row_group_rows.saturating_sub(self.rows_read)
    }

    /// Exact file byte ranges of every projected column chunk in this row group.
    pub fn chunk_ranges(&self) -> impl Iterator<Item = (u32, Range<u64>)> + '_ {
        self.leaves
            .iter()
            .map(|leaf| (leaf.column_index, leaf.chunk.byte_range()))
    }

    /// Decodes the next [`RecordBatch`] of up to `batch_size` rows from `source`.
    ///
    /// Returns `Ok(None)` when every row in the row group has been consumed.
    ///
    /// # Errors
    ///
    /// Returns an error if `source` is missing bytes for a projected column, if Parquet
    /// decoding fails, or if Arrow batch construction fails.
    pub fn next_batch(
        &mut self,
        source: &impl ChunkDataSource,
        batch_size: usize,
    ) -> Result<Option<RecordBatch>, ArrowError> {
        let batch_cap = batch_size.max(1);
        let remaining = self.remaining_rows();
        if remaining == 0 {
            return Ok(None);
        }

        let (step_rows, output_rows, batch_selection) = if let Some(ref sel) = self.selection {
            let start_u32 = self.rows_read as u32;
            let max_selected = batch_cap.min(u32::MAX as usize) as u32;
            let (window_rows, selected_count) =
                find_selection_window(&sel.bitmask, start_u32, sel.total_rows, max_selected);
            if selected_count == 0 {
                // No more selected rows remain anywhere in this row group.
                self.rows_read = self.row_group_rows;
                return Ok(None);
            }
            let full = RowSelection::new(&sel.bitmask, sel.total_rows)?;
            let sub = full.slice(start_u32, window_rows);
            (window_rows, selected_count as usize, sub)
        } else {
            let step = remaining.min(batch_cap as u64).min(u64::from(u32::MAX)) as u32;
            (step, step as usize, None)
        };

        let mut decoded_leaves: Vec<DecodedLeaf> = Vec::with_capacity(self.leaves.len());
        for (rt, leaf_plan) in self.leaves.iter_mut().zip(self.plan.leaves()) {
            let decoded = decode_one_leaf(
                rt,
                leaf_plan,
                source,
                &mut self.codecs,
                &self.parquet_schema,
                self.offset_indexes
                    .get(&rt.column_index)
                    .map(|oi| (oi, self.row_group_rows)),
                step_rows,
                output_rows,
                batch_selection,
            )?;
            decoded_leaves.push(decoded);
        }

        self.rows_read += u64::from(step_rows);
        let columns = assemble_columns(
            self.plan.fields(),
            decoded_leaves,
            self.plan.ancestor_count(),
            output_rows,
        )?;
        let batch =
            unchecked::record_batch(Arc::clone(self.plan.arrow_schema()), columns, output_rows)?;
        Ok(Some(batch))
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "internal per-leaf decode dispatch helper borrowing disjoint decoder fields"
)]
fn decode_one_leaf(
    rt: &mut LeafRuntime,
    leaf_plan: &crate::schema::LeafPlan,
    source: &impl ChunkDataSource,
    codecs: &mut Codecs,
    parquet_schema: &ParquetSchema,
    offset_index: Option<(&OffsetIndex, u64)>,
    step_rows: u32,
    output_rows: usize,
    batch_selection: Option<RowSelection<'_>>,
) -> Result<DecodedLeaf, ArrowError> {
    let Some(bytes) = source.chunk_bytes(rt.column_index) else {
        let range = rt.chunk.byte_range();
        return Err(ArrowError::MissingBytes {
            column: rt.column_index,
            start: range.start,
            end: range.end,
        });
    };
    let sizing = rt.last_sizing.map(|prev| BatchSizing {
        slots: if rt.chunk.repetition_level_max() > 0 {
            prev.slots.max(output_rows)
        } else {
            output_rows
        },
        var_bytes: prev.var_bytes,
    });
    let window = BatchWindow {
        batch_rows: step_rows,
        selection: batch_selection,
        sizing,
    };
    let input = LeafInput {
        reader: &mut rt.reader,
        chunk: &rt.chunk,
        bytes,
        offset_index,
    };
    let decoded = match &mut rt.dictionary {
        LeafDictionary::Materialized => decode_leaf_batch(
            input,
            codecs,
            parquet_schema,
            leaf_plan,
            window,
            &mut rt.convert_scratch,
        )?,
        LeafDictionary::Preserved { key_type, loaded } => {
            let dict = if let Some(existing) = loaded {
                existing
            } else {
                let loaded_dict =
                    load_dictionary(input.reader, input.chunk, input.bytes, codecs, leaf_plan)?;
                loaded.insert(loaded_dict)
            };
            decode_dictionary_batch(
                input,
                codecs,
                parquet_schema,
                leaf_plan,
                (dict, key_type),
                window,
            )?
        }
        LeafDictionary::Fallback => decode_fallback_dictionary_batch(
            input,
            codecs,
            parquet_schema,
            leaf_plan,
            window,
            &mut rt.convert_scratch,
        )?,
    };
    if decoded.row_count != output_rows {
        return Err(ArrowError::IncompatibleSchema {
            field: format!("column {}", leaf_plan.column_index),
            arrow_type: leaf_plan.data_type.clone(),
            reason: format!(
                "column chunk ended early after {} rows (expected {output_rows})",
                decoded.row_count
            ),
        });
    }
    // Add a small 12.5% headroom so subsequent batches avoid `OutputFull` reallocs.
    let next_slots = decoded.array.len().saturating_add(decoded.array.len() / 8);
    let next_var = decoded
        .var_bytes_written
        .saturating_add(decoded.var_bytes_written / 8);
    rt.last_sizing = Some(BatchSizing {
        slots: next_slots.max(output_rows),
        var_bytes: next_var,
    });
    Ok(decoded)
}

/// Scans an LSB-first row-selection bitmask from `start_row` up to `total_rows`, returning
/// `(window_rows, selected_count)` where `selected_count <= max_selected` and `window_rows`
/// ends immediately after the `max_selected`-th set bit (or at `total_rows`).
fn find_selection_window(
    mask: &[u8],
    start_row: u32,
    total_rows: u32,
    max_selected: u32,
) -> (u32, u32) {
    let mut row = start_row;
    let mut selected = 0_u32;

    // Leading partial byte.
    let bit_in_byte = row % 8;
    if bit_in_byte != 0 && row < total_rows {
        let limit = (total_rows - row).min(8 - bit_in_byte);
        let bits = (mask[(row / 8) as usize] >> bit_in_byte) & ((1_u16 << limit) - 1) as u8;
        if let Some(done) = scan_byte_bits(
            bits,
            limit,
            start_row,
            &mut row,
            &mut selected,
            max_selected,
        ) {
            return done;
        }
    }

    // Whole aligned bytes (and u64 words when 8+ full bytes remain).
    while total_rows - row >= 64 {
        let byte_idx = (row / 8) as usize;
        let word = u64::from_le_bytes([
            mask[byte_idx],
            mask[byte_idx + 1],
            mask[byte_idx + 2],
            mask[byte_idx + 3],
            mask[byte_idx + 4],
            mask[byte_idx + 5],
            mask[byte_idx + 6],
            mask[byte_idx + 7],
        ]);
        let ones = word.count_ones();
        if ones < max_selected - selected {
            selected += ones;
            row += 64;
        } else {
            let mut rem_word = word;
            while rem_word != 0 {
                let tz = rem_word.trailing_zeros();
                selected += 1;
                if selected == max_selected {
                    return (row + tz + 1 - start_row, selected);
                }
                rem_word &= rem_word - 1;
            }
            return (row + 64 - start_row, selected);
        }
    }

    while row < total_rows {
        let limit = (total_rows - row).min(8);
        let bits = mask[(row / 8) as usize] & ((1_u16 << limit) - 1) as u8;
        if let Some(done) = scan_byte_bits(
            bits,
            limit,
            start_row,
            &mut row,
            &mut selected,
            max_selected,
        ) {
            return done;
        }
    }

    (total_rows - start_row, selected)
}

/// Scans `limit` (`<= 8`) low bits of `bits`, advancing `*row` and `*selected` or returning
/// `Some((window_rows, selected))` once `max_selected` set bits have been reached.
#[inline]
fn scan_byte_bits(
    mut bits: u8,
    limit: u32,
    start_row: u32,
    row: &mut u32,
    selected: &mut u32,
    max_selected: u32,
) -> Option<(u32, u32)> {
    let ones = bits.count_ones();
    if ones < max_selected - *selected {
        *selected += ones;
        *row += limit;
        return None;
    }
    for offset in 0..limit {
        if bits & 1 != 0 {
            *selected += 1;
            if *selected == max_selected {
                return Some((*row + offset + 1 - start_row, *selected));
            }
        }
        bits >>= 1;
    }
    Some((*row + limit - start_row, *selected))
}
