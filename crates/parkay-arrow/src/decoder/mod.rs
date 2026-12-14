//! Sans-I/O row-group decoder producing Apache Arrow [`RecordBatch`]es directly from
//! caller-supplied column-chunk bytes.

mod deferred;
mod mask;

use std::collections::HashMap;
use std::ops::Range;
use std::sync::Arc;

use arrow_array::RecordBatch;
use arrow_buffer::MutableBuffer;
use arrow_schema::{DataType, Schema, SchemaRef};
use parkay::Limits;
use parkay::column::{Chunk, ChunkBytes, Codecs, ColumnReader, RowSelection};
use parkay::metadata::{
    ChunkFacts, ChunkSlot, Columns, Metadata, Request, Schema as ParquetSchema,
};
use parkay::pruning::OffsetIndex;

use self::mask::find_selection_window;
use crate::ArrowError;
use crate::array::assemble::assemble_columns;
use crate::array::dict::{
    LoadedDictionary, decode_dictionary_batch, decode_fallback_dictionary_batch, load_dictionary,
};
use crate::array::leaf::{BatchSizing, BatchWindow, DecodedLeaf, LeafInput, decode_leaf_batch};
use crate::filter::{BatchPredicate, FilterPredicate};
use crate::schema::{ArrowSchemaPlan, FieldPlan, LeafPlan};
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

    /// Returns fetched bytes covering `offset` within `column`'s chunk.
    ///
    /// The default implementation delegates to [`Self::chunk_bytes`], which works whenever
    /// the caller fetched the column chunk as a single contiguous buffer. Override this
    /// for sparse page-range fetches obtained from [`RowGroupDecoder::required_byte_ranges`].
    #[inline]
    fn chunk_bytes_at(&self, column: u32, _offset: u64) -> Option<ChunkBytes<'_>> {
        self.chunk_bytes(column)
    }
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
pub(super) enum LeafDictionary {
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
pub(super) struct LeafRuntime {
    pub(super) column_index: u32,
    pub(super) chunk: Chunk,
    pub(super) reader: ColumnReader,
    pub(super) dictionary: LeafDictionary,
    /// Adaptive buffer sizing hint updated after each decoded batch.
    pub(super) last_sizing: Option<BatchSizing>,
    /// Reusable fixed-width decode scratch buffer for leaves whose [`LeafConversion`]
    /// allocates a separate Arrow output buffer (e.g. `INT64 -> Decimal128`).
    pub(super) convert_scratch: Option<MutableBuffer>,
    /// Rows consumed from this leaf's `ColumnReader` so far (used for lazy gap skipping
    /// during batch-synchronous deferred filtering).
    pub(super) rows_consumed: u64,
}

/// Deferred predicates evaluated batch-synchronously on an already-decoded projected leaf.
#[derive(Debug)]
pub(super) struct DeferredLeafFilter {
    pub(super) leaf_pos: usize,
    pub(super) predicates: Vec<FilterPredicate>,
}

/// Precompiled arbitrary callback predicate evaluated during late-materialization filtering.
pub(super) struct CompiledBatchPredicate {
    pub(super) leaf_positions: Vec<usize>,
    pub(super) schema: SchemaRef,
    pub(super) predicate: Arc<dyn BatchPredicate>,
}

impl std::fmt::Debug for CompiledBatchPredicate {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("CompiledBatchPredicate")
            .field("leaf_positions", &self.leaf_positions)
            .field("schema", &self.schema)
            .finish_non_exhaustive()
    }
}

/// Validated row-group selection bitmask paired with its `u32`-checked row count.
#[derive(Debug)]
pub(super) struct ValidatedSelection {
    pub(super) bitmask: Vec<u8>,
    pub(super) total_rows: u32,
}

/// Sans-I/O decoder for one row group of a Parquet file.
///
/// Extracts only the projected columns' chunk metadata (`O(projected)` on wide tables),
/// advertises their exact file byte ranges via [`Self::chunk_ranges`], and decodes
/// [`RecordBatch`]es directly into 64-byte-aligned Arrow buffers with zero intermediate
/// copies.
#[derive(Debug)]
pub struct RowGroupDecoder {
    pub(super) plan: Arc<ArrowSchemaPlan>,
    pub(super) parquet_schema: Arc<ParquetSchema>,
    pub(super) leaves: Vec<LeafRuntime>,
    pub(super) codecs: Codecs,
    pub(super) row_group_rows: u64,
    pub(super) rows_read: u64,
    pub(super) selection: Option<ValidatedSelection>,
    pub(super) offset_indexes: HashMap<u32, OffsetIndex>,
    pub(super) deferred_filters: Vec<DeferredLeafFilter>,
    pub(super) batch_predicates: Vec<CompiledBatchPredicate>,
    pub(super) filter_leaf_positions: Vec<usize>,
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
                rows_consumed: 0,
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
            deferred_filters: Vec::new(),
            batch_predicates: Vec::new(),
            filter_leaf_positions: Vec::new(),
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

    /// Attaches projected-column predicates to be evaluated batch-synchronously inside
    /// [`Self::next_batch`] on already-decoded Arrow arrays, eliminating double decompression
    /// of projected filter columns.
    pub(crate) fn with_deferred_filters(
        mut self,
        filters: Vec<(u32, Vec<FilterPredicate>)>,
    ) -> Self {
        let mut resolved = Vec::with_capacity(filters.len());
        for (col_idx, predicates) in filters {
            let leaf_pos = self.leaves.iter().position(|l| l.column_index == col_idx);
            debug_assert!(
                leaf_pos.is_some(),
                "deferred filter column {col_idx} must be projected"
            );
            if let Some(leaf_pos) = leaf_pos {
                resolved.push(DeferredLeafFilter {
                    leaf_pos,
                    predicates,
                });
            }
        }
        self.deferred_filters = resolved;
        self.rebuild_filter_leaf_positions();
        self
    }

    /// Attaches arbitrary caller-supplied [`BatchPredicate`]s evaluated batch-synchronously
    /// inside [`Self::next_batch`] during late-materialization filtering.
    ///
    /// # Errors
    ///
    /// Returns [`ArrowError::InvalidFilter`] if any predicate references no fields, an
    /// out-of-range projected field index, or a nested / repeated field.
    pub fn with_batch_predicates(
        mut self,
        predicates: Vec<Arc<dyn BatchPredicate>>,
    ) -> Result<Self, ArrowError> {
        let fields = self.plan.fields();
        let leaf_plans = self.plan.leaves();
        let mut compiled = Vec::with_capacity(predicates.len());

        for predicate in predicates {
            let indices = predicate.projected_field_indices();
            if indices.is_empty() {
                return Err(ArrowError::InvalidFilter {
                    reason: "batch predicate must reference at least one projected field"
                        .to_string(),
                });
            }
            let mut leaf_positions = Vec::with_capacity(indices.len());
            let mut schema_fields = Vec::with_capacity(indices.len());
            for &field_idx in indices {
                let Some(field_plan) = fields.get(field_idx) else {
                    return Err(ArrowError::InvalidFilter {
                        reason: format!(
                            "batch predicate field index {field_idx} out of range \
                             (projected schema has {} fields)",
                            fields.len()
                        ),
                    });
                };
                let FieldPlan::Leaf { field, leaf_id } = field_plan else {
                    return Err(ArrowError::InvalidFilter {
                        reason: format!(
                            "batch predicate field index {field_idx} is not a flat leaf column"
                        ),
                    });
                };
                let leaf_pos = *leaf_id;
                if !leaf_plans[leaf_pos].ancestors.is_empty()
                    || self.leaves[leaf_pos].chunk.repetition_level_max() > 0
                {
                    return Err(ArrowError::InvalidFilter {
                        reason: format!(
                            "batch predicate field `{}` (index {field_idx}) cannot be nested \
                             or repeated",
                            field.name()
                        ),
                    });
                }
                leaf_positions.push(leaf_pos);
                schema_fields.push(Arc::clone(field));
            }
            compiled.push(CompiledBatchPredicate {
                leaf_positions,
                schema: Arc::new(Schema::new(schema_fields)),
                predicate,
            });
        }

        self.batch_predicates = compiled;
        self.rebuild_filter_leaf_positions();
        Ok(self)
    }

    fn rebuild_filter_leaf_positions(&mut self) {
        let mut positions = Vec::new();
        for filter in &self.deferred_filters {
            if !positions.contains(&filter.leaf_pos) {
                positions.push(filter.leaf_pos);
            }
        }
        for bp in &self.batch_predicates {
            for &leaf_pos in &bp.leaf_positions {
                if !positions.contains(&leaf_pos) {
                    positions.push(leaf_pos);
                }
            }
        }
        self.filter_leaf_positions = positions;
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

    /// Exact file byte ranges needed to decode every projected column in this row group.
    ///
    /// When a row-group selection bitmask and a column's [`OffsetIndex`] are both attached,
    /// emits only the dictionary page (if present) plus surviving data pages, coalescing
    /// adjacent surviving pages into contiguous ranges. Otherwise emits the full column
    /// chunk range.
    ///
    /// # Errors
    ///
    /// Returns an error if the attached selection bitmask fails validation or an attached
    /// [`OffsetIndex`] references bytes outside the column chunk.
    pub fn required_byte_ranges(&self) -> Result<Vec<(u32, Range<u64>)>, ArrowError> {
        let full_sel = match &self.selection {
            Some(sel) => Some(RowSelection::new(&sel.bitmask, sel.total_rows)?),
            None => None,
        };
        let mut ranges = Vec::with_capacity(self.leaves.len());
        for leaf in &self.leaves {
            let col = leaf.column_index;
            let chunk_range = leaf.chunk.byte_range();
            let Some(sel) = full_sel else {
                ranges.push((col, chunk_range));
                continue;
            };
            let Some(oi) = self.offset_indexes.get(&col) else {
                ranges.push((col, chunk_range));
                continue;
            };
            let locations = oi.locations();
            if locations.is_empty() {
                ranges.push((col, chunk_range));
                continue;
            }
            // Validate OffsetIndex page bounds against `chunk_range` before emitting any range.
            let first = &locations[0];
            if first.offset() < chunk_range.start {
                return Err(ArrowError::Read(
                    parkay::errors::ReadError::OffsetIndexOutOfChunk {
                        page: 0,
                        offset: first.offset(),
                        size: first.compressed_size(),
                    },
                ));
            }
            let last_idx = locations.len() - 1;
            let last = &locations[last_idx];
            if last
                .offset()
                .checked_add(u64::from(last.compressed_size()))
                .is_none_or(|end| end > chunk_range.end)
            {
                return Err(ArrowError::Read(
                    parkay::errors::ReadError::OffsetIndexOutOfChunk {
                        page: last_idx as u32,
                        offset: last.offset(),
                        size: last.compressed_size(),
                    },
                ));
            }
            // Include the dictionary page prefix if one precedes the first data page.
            let first_data_offset = locations[0].offset();
            if chunk_range.start < first_data_offset {
                ranges.push((col, chunk_range.start..first_data_offset));
            }
            for (page_idx, loc) in locations.iter().enumerate() {
                let Some(row_range) = oi.page_row_range(page_idx as u32, self.row_group_rows)
                else {
                    continue;
                };
                let count = (row_range.end - row_range.start) as u32;
                let selected = sel
                    .slice(row_range.start as u32, count)
                    .is_some_and(|sub| sub.any_selected());
                if !selected {
                    continue;
                }
                let page_start = loc.offset();
                let page_end = page_start.saturating_add(u64::from(loc.compressed_size()));
                if let Some((prev_col, prev_range)) = ranges.last_mut()
                    && *prev_col == col
                    && prev_range.end == page_start
                {
                    prev_range.end = page_end;
                } else {
                    ranges.push((col, page_start..page_end));
                }
            }
        }
        Ok(ranges)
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
        if !self.deferred_filters.is_empty() || !self.batch_predicates.is_empty() {
            return self.next_batch_deferred(source, batch_cap);
        }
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

pub(super) fn chunk_bytes_or_err<'a>(
    rt: &LeafRuntime,
    source: &'a impl ChunkDataSource,
) -> Result<ChunkBytes<'a>, ArrowError> {
    source.chunk_bytes(rt.column_index).ok_or_else(|| {
        let range = rt.chunk.byte_range();
        ArrowError::MissingBytes {
            column: rt.column_index,
            start: range.start,
            end: range.end,
        }
    })
}

/// Ensures a preserved-dictionary leaf has loaded its dictionary page before any
/// `ColumnReader::skip` or `decode_dictionary_batch` call (required by Parquet V1
/// repeated dictionary pages when skipping).
pub(super) fn ensure_dictionary_loaded<'a, S: ChunkDataSource>(
    rt: &mut LeafRuntime,
    leaf_plan: &LeafPlan,
    bytes: ChunkBytes<'a>,
    source: &'a S,
    codecs: &mut Codecs,
) -> Result<(), ArrowError> {
    if let LeafDictionary::Preserved { loaded, .. } = &mut rt.dictionary
        && loaded.is_none()
    {
        let loaded_dict =
            load_dictionary(&mut rt.reader, &rt.chunk, bytes, source, codecs, leaf_plan)?;
        *loaded = Some(loaded_dict);
    }
    Ok(())
}

#[expect(
    clippy::too_many_arguments,
    reason = "internal per-leaf decode dispatch helper borrowing disjoint decoder fields"
)]
pub(super) fn decode_one_leaf(
    rt: &mut LeafRuntime,
    leaf_plan: &LeafPlan,
    source: &impl ChunkDataSource,
    codecs: &mut Codecs,
    parquet_schema: &ParquetSchema,
    offset_index: Option<(&OffsetIndex, u64)>,
    step_rows: u32,
    output_rows: usize,
    batch_selection: Option<RowSelection<'_>>,
) -> Result<DecodedLeaf, ArrowError> {
    let bytes = chunk_bytes_or_err(rt, source)?;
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
        source,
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
                let loaded_dict = load_dictionary(
                    input.reader,
                    input.chunk,
                    input.bytes,
                    input.source,
                    codecs,
                    leaf_plan,
                )?;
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
    if output_rows > 0 {
        // Add a small 12.5% headroom so subsequent batches avoid `OutputFull` reallocs.
        let next_slots = decoded.array.len().saturating_add(decoded.array.len() / 8);
        let next_var = decoded
            .var_bytes_written
            .saturating_add(decoded.var_bytes_written / 8);
        rt.last_sizing = Some(BatchSizing {
            slots: next_slots.max(output_rows),
            var_bytes: next_var,
        });
    }
    Ok(decoded)
}
