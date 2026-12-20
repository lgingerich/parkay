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
use bytes::Bytes;
use parkay::Limits;
use parkay::column::{Chunk, ChunkBytes, Codecs, ColumnReader, RowSelection};
use parkay::metadata::{
    ChunkFacts, ChunkSlot, Columns, Metadata, Request, Schema as ParquetSchema,
};
use parkay::pruning::OffsetIndex;

#[cfg(feature = "async")]
pub(crate) use self::deferred::DeferredSpan;
use self::mask::{find_selection_window, last_set_bit};
use crate::ArrowError;
use crate::array::assemble::{RowIndexContext, assemble_columns};
use crate::array::dict::{
    DictKeyType, LoadedDictionary, decode_dictionary_batch, decode_fallback_dictionary_batch,
    load_dictionary,
};
use crate::array::eval::CompiledLeafFilter;
use crate::array::leaf::{BatchSizing, BatchWindow, DecodedLeaf, LeafInput, decode_leaf_batch};
use crate::filter::{BatchPredicate, DeferredPredicate};
use crate::reader::{ArrowReaderMetrics, RowGroupMorsel, common};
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

    /// Returns a reference-counted [`Bytes`] slice covering `offset..offset + len` within
    /// `column`'s chunk when this source is backed by [`Bytes`], enabling zero-copy
    /// `Utf8View` / `BinaryView` decoding on uncompressed `PLAIN` pages.
    #[inline]
    fn chunk_bytes_owned_at(&self, _column: u32, _offset: u64, _len: usize) -> Option<Bytes> {
        None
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

impl ChunkDataSource for Bytes {
    #[inline]
    fn chunk_bytes(&self, _column: u32) -> Option<ChunkBytes<'_>> {
        Some(ChunkBytes::new(self.as_ref(), 0))
    }

    #[inline]
    fn chunk_bytes_owned_at(&self, _column: u32, offset: u64, len: usize) -> Option<Bytes> {
        let start = usize::try_from(offset).ok()?;
        let end = start.checked_add(len)?;
        if end > self.len() {
            return None;
        }
        Some(self.slice(start..end))
    }
}

impl ChunkDataSource for Arc<[u8]> {
    #[inline]
    fn chunk_bytes(&self, _column: u32) -> Option<ChunkBytes<'_>> {
        Some(ChunkBytes::new(self.as_ref(), 0))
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
        key_type: DictKeyType,
        loaded: Option<LoadedDictionary>,
    },
    /// Schema requires `Dictionary(key_type, V)` on a chunk whose Parquet pages fell back
    /// from dictionary encoding: decode materialized values and dictionary-encode per batch.
    Fallback { key_type: DictKeyType },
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
    pub(super) slot_idx: usize,
    pub(super) filter: CompiledLeafFilter,
}

/// Precompiled arbitrary callback predicate evaluated during late-materialization filtering.
#[derive(Clone)]
pub(crate) struct CompiledBatchPredicate {
    pub(super) leaf_positions: Vec<usize>,
    pub(super) schema: SchemaRef,
    pub(super) predicate: Arc<dyn BatchPredicate>,
}

/// A [`CompiledBatchPredicate`] bound to dense filter-leaf slot indices within one
/// [`DeferredFilterPlan`].
#[derive(Debug)]
pub(super) struct BoundBatchPredicate {
    pub(super) compiled: CompiledBatchPredicate,
    pub(super) slot_indices: Vec<usize>,
}

impl CompiledBatchPredicate {
    /// Validates `predicate` against `plan` and `parquet_schema` and compiles its projected
    /// leaf indices and mini-batch [`SchemaRef`] once for reuse across row groups.
    pub(crate) fn try_new(
        plan: &ArrowSchemaPlan,
        parquet_schema: &ParquetSchema,
        predicate: Arc<dyn BatchPredicate>,
    ) -> Result<Self, ArrowError> {
        let indices = predicate.projected_field_indices();
        if indices.is_empty() {
            return Err(ArrowError::InvalidFilter {
                reason: "batch predicate must reference at least one projected field".to_string(),
            });
        }
        let fields = plan.fields();
        let leaf_plans = plan.leaves();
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
            let is_repeated = parquet_schema
                .column(leaf_plans[leaf_pos].column_index)
                .is_none_or(|node| node.repetition_level_max() > 0);
            if !leaf_plans[leaf_pos].ancestors.is_empty() || is_repeated {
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
        Ok(Self {
            leaf_positions,
            schema: Arc::new(Schema::new(schema_fields)),
            predicate,
        })
    }
}

impl std::fmt::Debug for CompiledBatchPredicate {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("CompiledBatchPredicate")
            .field("leaf_positions", &self.leaf_positions)
            .field("schema", &self.schema)
            .finish_non_exhaustive()
    }
}

const fn is_variable_byte_type(dt: &DataType) -> bool {
    matches!(
        dt,
        DataType::Utf8
            | DataType::LargeUtf8
            | DataType::Utf8View
            | DataType::Binary
            | DataType::LargeBinary
            | DataType::BinaryView
    )
}

fn single_predicate_cost(deferred: &DeferredPredicate, is_variable: bool) -> u8 {
    use crate::filter::FilterPredicate;

    match &deferred.predicate {
        FilterPredicate::IsNull | FilterPredicate::IsNotNull => 0,
        FilterPredicate::Eq(_)
        | FilterPredicate::NotEq(_)
        | FilterPredicate::Lt(_)
        | FilterPredicate::LtEq(_)
        | FilterPredicate::Gt(_)
        | FilterPredicate::GtEq(_)
        | FilterPredicate::Between { .. } => u8::from(is_variable),
        FilterPredicate::In(list) => u8::from(is_variable || list.len() > 8),
        FilterPredicate::StartsWith { .. } | FilterPredicate::EndsWith { .. } => 1,
        FilterPredicate::Contains { .. }
        | FilterPredicate::Like { .. }
        | FilterPredicate::EqIgnoreAsciiCase(_)
        | FilterPredicate::NotEqIgnoreAsciiCase(_)
        | FilterPredicate::InIgnoreAsciiCase(_) => 2,
    }
}

fn deferred_filter_cost(predicates: &[DeferredPredicate], is_variable: bool) -> u8 {
    predicates
        .iter()
        .map(|p| single_predicate_cost(p, is_variable))
        .min()
        .unwrap_or(3)
}

/// Unified late-materialization filter plan mapping projected filter leaves to dense window
/// slot indices.
#[derive(Debug, Default)]
pub(super) struct DeferredFilterPlan {
    pub(super) deferred_filters: Vec<DeferredLeafFilter>,
    pub(super) batch_predicates: Vec<BoundBatchPredicate>,
    pub(super) filter_leaf_positions: Vec<usize>,
}

impl DeferredFilterPlan {
    pub(super) const fn is_empty(&self) -> bool {
        self.deferred_filters.is_empty() && self.batch_predicates.is_empty()
    }

    fn intern_leaf(&mut self, leaf_pos: usize) -> usize {
        if let Some(slot_idx) = self
            .filter_leaf_positions
            .iter()
            .position(|&pos| pos == leaf_pos)
        {
            slot_idx
        } else {
            let slot_idx = self.filter_leaf_positions.len();
            self.filter_leaf_positions.push(leaf_pos);
            slot_idx
        }
    }

    pub(super) fn add_deferred_filter(
        &mut self,
        leaf_pos: usize,
        predicates: Vec<DeferredPredicate>,
    ) {
        let slot_idx = self.intern_leaf(leaf_pos);
        self.deferred_filters.push(DeferredLeafFilter {
            leaf_pos,
            slot_idx,
            filter: CompiledLeafFilter::new(predicates),
        });
    }

    pub(super) fn add_batch_predicate(&mut self, compiled: CompiledBatchPredicate) {
        let slot_indices = compiled
            .leaf_positions
            .iter()
            .map(|&leaf_pos| self.intern_leaf(leaf_pos))
            .collect();
        self.batch_predicates.push(BoundBatchPredicate {
            compiled,
            slot_indices,
        });
    }
}

/// Validated row-group selection bitmask paired with its `u32`-checked row count.
#[derive(Debug)]
pub(super) struct ValidatedSelection {
    pub(super) bitmask: Vec<u8>,
    pub(super) total_rows: u32,
}

/// Reusable per-reader decode scratch (`Codecs`, per-leaf `ColumnReader`s, fixed-width
/// conversion scratch buffers, and adaptive `BatchSizing` hints) recycled across row groups
/// so Zstd/Brotli/deflate contexts and page staging buffers are allocated once per reader
/// instead of once per row group.
#[derive(Debug, Default)]
pub(crate) struct DecoderReuse {
    pub(crate) codecs: Codecs,
    readers: Vec<ColumnReader>,
    convert_scratches: Vec<Option<MutableBuffer>>,
    last_sizings: Vec<Option<BatchSizing>>,
}

impl DecoderReuse {
    pub(crate) fn new() -> Self {
        Self::default()
    }

    #[cfg(feature = "async")]
    pub(crate) fn readers_len(&self) -> usize {
        self.readers.len()
    }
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
    pub(super) row_group_index: u32,
    pub(super) file_row_offset: u64,
    pub(super) row_group_rows: u64,
    pub(super) rows_read: u64,
    pub(super) selection: Option<ValidatedSelection>,
    pub(super) offset_indexes: HashMap<u32, OffsetIndex>,
    pub(super) deferred_plan: DeferredFilterPlan,
    pub(super) metrics: Option<Arc<ArrowReaderMetrics>>,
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
        let mut facts = ChunkFacts::new();
        Self::try_new_with_reuse(
            plan,
            parquet_schema,
            metadata,
            row_group,
            limits,
            parkay::column::ReadOptions::new(),
            None,
            &mut facts,
        )
    }

    #[inline(never)]
    #[expect(
        clippy::too_many_arguments,
        reason = "internal constructor forwarding borrowed scan metadata, limits, reuse pool, and facts buffer"
    )]
    pub(crate) fn try_new_with_reuse(
        plan: Arc<ArrowSchemaPlan>,
        parquet_schema: Arc<ParquetSchema>,
        metadata: &Metadata,
        row_group: u32,
        limits: &Limits,
        runtime_read_options: parkay::column::ReadOptions,
        reuse: Option<DecoderReuse>,
        facts: &mut ChunkFacts,
    ) -> Result<Self, ArrowError> {
        let rg_count = metadata.row_group_count();
        let Some(row_group_rows) = metadata.row_group_row_count(row_group) else {
            return Err(ArrowError::InvalidRowGroup {
                index: row_group,
                row_group_count: rg_count,
            });
        };

        let leaf_cols = plan.leaf_columns();
        if !leaf_cols.is_empty() {
            let request = Request::new(Columns::Indices(leaf_cols), row_group..row_group + 1)
                .with_location()
                .with_data_page_encodings();
            metadata.extract(&request, facts)?;
        }

        let reuse = reuse.unwrap_or_default();
        let mut reused_readers = reuse.readers.into_iter();
        let mut reused_scratches = reuse.convert_scratches.into_iter();
        let mut reused_sizings = reuse.last_sizings.into_iter();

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
            let leaf_read_options = leaf_plan
                .read_options
                .with_verify_checksums(runtime_read_options.verify_checksums())
                .with_encoded_pushdown(runtime_read_options.encoded_pushdown());
            let (read_options, dictionary) = match &leaf_plan.data_type {
                DataType::Dictionary(key_type, _) => {
                    let key_type =
                        DictKeyType::try_from_data_type(key_type, leaf_plan.column_index)?;
                    if chunk.is_dictionary_encoded() {
                        (
                            leaf_read_options
                                .with_dictionary_codes(true)
                                .with_min_dictionary_code_width(key_type.min_code_width()),
                            LeafDictionary::Preserved {
                                key_type,
                                loaded: None,
                            },
                        )
                    } else {
                        (leaf_read_options, LeafDictionary::Fallback { key_type })
                    }
                }
                _ => (leaf_read_options, LeafDictionary::Materialized),
            };
            let mut reader = reused_readers.next().unwrap_or_default();
            #[cfg(feature = "encryption")]
            {
                let decryptor = metadata.column_decryptor(row_group, leaf_plan.column_index)?;
                reader.begin_encrypted(&chunk, limits, read_options, decryptor);
            }
            #[cfg(not(feature = "encryption"))]
            reader.begin(&chunk, limits, read_options);
            leaves.push(LeafRuntime {
                column_index: leaf_plan.column_index,
                chunk,
                reader,
                dictionary,
                last_sizing: reused_sizings.next().flatten(),
                convert_scratch: reused_scratches.next().flatten(),
                rows_consumed: 0,
            });
        }

        let file_row_offset = compute_file_row_offset(&plan, metadata, row_group);

        Ok(Self {
            plan,
            parquet_schema,
            leaves,
            codecs: reuse.codecs,
            row_group_index: row_group,
            file_row_offset,
            row_group_rows,
            rows_read: 0,
            selection: None,
            offset_indexes: HashMap::new(),
            deferred_plan: DeferredFilterPlan::default(),
            metrics: None,
        })
    }

    /// Reclaims reusable codec, column-reader, scratch-buffer, and sizing state from a
    /// finished row-group decoder so the next row group avoids reallocating them.
    pub(crate) fn into_reuse(self) -> DecoderReuse {
        let count = self.leaves.len();
        let mut readers = Vec::with_capacity(count);
        let mut convert_scratches = Vec::with_capacity(count);
        let mut last_sizings = Vec::with_capacity(count);
        for leaf in self.leaves {
            readers.push(leaf.reader);
            convert_scratches.push(leaf.convert_scratch);
            last_sizings.push(leaf.last_sizing);
        }
        DecoderReuse {
            codecs: self.codecs,
            readers,
            convert_scratches,
            last_sizings,
        }
    }

    /// Prepares a decoder for `morsel` (`row_group` + contiguous or multi-range row
    /// selection) under `plan`.
    ///
    /// # Errors
    ///
    /// Returns an error if `morsel.row_group()` is out of range, any row range in `morsel`
    /// is inverted, unsorted, overlapping, or exceeds the row group's row count, metadata
    /// extraction fails, or any projected chunk cannot be opened.
    pub fn try_new_morsel(
        plan: Arc<ArrowSchemaPlan>,
        parquet_schema: Arc<ParquetSchema>,
        metadata: &Metadata,
        morsel: &RowGroupMorsel,
        limits: &Limits,
    ) -> Result<Self, ArrowError> {
        let decoder = Self::try_new(plan, parquet_schema, metadata, morsel.row_group(), limits)?;
        decoder.with_row_ranges(morsel.row_ranges())
    }

    /// Attaches an [`ArrowReaderMetrics`] collector to record Stage 4b deferred pushdown
    /// row counts.
    #[must_use]
    pub fn with_metrics(mut self, metrics: Arc<ArrowReaderMetrics>) -> Self {
        self.metrics = Some(metrics);
        self
    }

    /// Attaches decoded [`OffsetIndex`]es keyed by Parquet leaf column index so
    /// selection-aware decoding skips all-zero pages via
    /// [`ColumnReader::read_selected_indexed`].
    #[must_use]
    pub fn with_offset_indexes(mut self, offset_indexes: HashMap<u32, OffsetIndex>) -> Self {
        self.offset_indexes = offset_indexes;
        self
    }

    /// Merges additional decoded [`OffsetIndex`]es keyed by Parquet leaf column index into
    /// this decoder.
    #[cfg(feature = "async")]
    pub(crate) fn extend_offset_indexes(&mut self, offset_indexes: HashMap<u32, OffsetIndex>) {
        self.offset_indexes.extend(offset_indexes);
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

    /// Restricts decoding to the contiguous half-open row range `rows` (`start..end`)
    /// within this row group.
    ///
    /// When `rows` covers the entire row group (`0..self.row_group_rows()`), this is a
    /// zero-cost no-op without allocating a selection bitmask.
    ///
    /// # Errors
    ///
    /// Returns [`ArrowError::InvalidRowSelection`] if `rows.start > rows.end`,
    /// `rows.end > self.row_group_rows()`, or the row group exceeds `u32::MAX` rows.
    pub fn with_row_range(self, rows: Range<u64>) -> Result<Self, ArrowError> {
        if rows.start > rows.end {
            return Err(ArrowError::InvalidRowSelection {
                reason: format!("row range {}..{} is inverted", rows.start, rows.end),
            });
        }
        if rows.end > self.row_group_rows {
            return Err(ArrowError::InvalidRowSelection {
                reason: format!(
                    "row range {}..{} exceeds row group row count {}",
                    rows.start, rows.end, self.row_group_rows
                ),
            });
        }
        if rows.start == 0 && rows.end == self.row_group_rows {
            return Ok(self);
        }
        let Ok(rows_u32) = u32::try_from(self.row_group_rows) else {
            return Err(ArrowError::InvalidRowSelection {
                reason: format!(
                    "row group row count {} exceeds u32::MAX",
                    self.row_group_rows
                ),
            });
        };
        let bitmask =
            common::build_range_bitmask(rows_u32, (rows.start as u32)..(rows.end as u32))?;
        self.with_row_selection(bitmask)
    }

    /// Restricts decoding to an arbitrary sorted, non-overlapping sequence of half-open row
    /// ranges within this row group.
    ///
    /// # Errors
    ///
    /// Returns [`ArrowError::InvalidRowSelection`] if any range is inverted, out of order,
    /// overlapping, exceeds [`Self::row_group_rows`], or the row group exceeds `u32::MAX` rows.
    pub fn with_row_ranges(self, ranges: &[Range<u64>]) -> Result<Self, ArrowError> {
        if let [single] = ranges {
            return self.with_row_range(single.clone());
        }
        let Ok(rows_u32) = u32::try_from(self.row_group_rows) else {
            return Err(ArrowError::InvalidRowSelection {
                reason: format!(
                    "row group row count {} exceeds u32::MAX",
                    self.row_group_rows
                ),
            });
        };
        let validated = common::validate_row_ranges_u32(ranges, self.row_group_rows)?;
        let bitmask = common::build_ranges_bitmask(rows_u32, &validated)?;
        self.with_row_selection(bitmask)
    }

    /// Attaches projected-column predicates to be evaluated batch-synchronously inside
    /// [`Self::next_batch`] on already-decoded Arrow arrays, eliminating double decompression
    /// of projected filter columns.
    pub(crate) fn with_deferred_filters(
        mut self,
        filters: Vec<(u32, Vec<DeferredPredicate>)>,
    ) -> Self {
        for (col_idx, mut predicates) in filters {
            let leaf_pos = self.leaves.iter().position(|l| l.column_index == col_idx);
            debug_assert!(
                leaf_pos.is_some(),
                "deferred filter column {col_idx} must be projected"
            );
            if let Some(leaf_pos) = leaf_pos {
                let is_variable = is_variable_byte_type(self.plan.leaves()[leaf_pos].value_type());
                if predicates.len() > 1 {
                    predicates.sort_by_key(|p| single_predicate_cost(p, is_variable));
                }
                self.deferred_plan.add_deferred_filter(leaf_pos, predicates);
            }
        }
        // Evaluate cheap fixed-width/equality filters before expensive string substring/LIKE
        // scans so selective numeric or TopK dynamic filters reject rows first.
        self.deferred_plan.deferred_filters.sort_by_key(|f| {
            let is_variable = is_variable_byte_type(self.plan.leaves()[f.leaf_pos].value_type());
            deferred_filter_cost(f.filter.predicates(), is_variable)
        });
        self
    }

    /// Attaches precompiled [`CompiledBatchPredicate`]s without re-validating or
    /// re-allocating their mini-batch schemas.
    pub(crate) fn with_compiled_batch_predicates(
        mut self,
        predicates: &[CompiledBatchPredicate],
    ) -> Self {
        for predicate in predicates {
            self.deferred_plan.add_batch_predicate(predicate.clone());
        }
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
        for predicate in predicates {
            let compiled =
                CompiledBatchPredicate::try_new(&self.plan, &self.parquet_schema, predicate)?;
            self.deferred_plan.add_batch_predicate(compiled);
        }
        Ok(self)
    }

    /// Returns `true` if any active deferred filters or non-noop [`BatchPredicate`]s are
    /// attached to this decoder (justifying two-phase lazy payload I/O).
    #[cfg(feature = "async")]
    #[must_use]
    pub(crate) fn has_deferred_filters(&self) -> bool {
        !self.deferred_plan.deferred_filters.is_empty()
            || self
                .deferred_plan
                .batch_predicates
                .iter()
                .any(|bp| !bp.compiled.predicate.is_noop())
    }

    /// Returns `true` if a row-selection bitmask is attached to this decoder.
    #[must_use]
    pub const fn has_selection(&self) -> bool {
        self.selection.is_some()
    }

    /// Returns `true` if a row-selection bitmask or any deferred / batch-level filter
    /// predicates are attached to this decoder.
    #[must_use]
    pub(crate) const fn has_selection_or_deferred(&self) -> bool {
        self.selection.is_some() || !self.deferred_plan.is_empty()
    }

    /// Returns the sorted, deduplicated Parquet leaf column indices referenced by attached
    /// deferred filters and [`BatchPredicate`]s.
    #[cfg(feature = "async")]
    #[must_use]
    pub(crate) fn filter_columns(&self) -> Vec<u32> {
        let mut cols: Vec<u32> = self
            .deferred_plan
            .filter_leaf_positions
            .iter()
            .map(|&leaf_pos| self.leaves[leaf_pos].column_index)
            .collect();
        cols.sort_unstable();
        cols.dedup();
        cols
    }

    /// Returns the sorted, deduplicated Parquet leaf column indices in this projection that
    /// are not referenced by attached deferred filters or [`BatchPredicate`]s.
    #[cfg(feature = "async")]
    #[must_use]
    pub(crate) fn payload_columns(&self) -> Vec<u32> {
        let filter_cols = self.filter_columns();
        let mut cols: Vec<u32> = self
            .leaves
            .iter()
            .map(|leaf| leaf.column_index)
            .filter(|col| filter_cols.binary_search(col).is_err())
            .collect();
        cols.sort_unstable();
        cols.dedup();
        cols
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
        self.collect_required_byte_ranges(None)
    }

    /// Exact file byte ranges needed to decode only the projected columns listed in
    /// `columns`.
    ///
    /// Applies the same [`OffsetIndex`] and row-selection page pruning as
    /// [`Self::required_byte_ranges`] to each matching projected column.
    ///
    /// # Errors
    ///
    /// Returns an error if the attached selection bitmask fails validation or an attached
    /// [`OffsetIndex`] references bytes outside the column chunk.
    pub fn required_byte_ranges_for_columns(
        &self,
        columns: &[u32],
    ) -> Result<Vec<(u32, Range<u64>)>, ArrowError> {
        if columns.is_empty() {
            return Ok(Vec::new());
        }
        let mut sorted_cols = columns.to_vec();
        sorted_cols.sort_unstable();
        self.collect_required_byte_ranges(Some(&sorted_cols))
    }

    fn collect_required_byte_ranges(
        &self,
        filter_sorted_cols: Option<&[u32]>,
    ) -> Result<Vec<(u32, Range<u64>)>, ArrowError> {
        let full_sel = match &self.selection {
            Some(sel) => Some(RowSelection::new(&sel.bitmask, sel.total_rows)?),
            None => None,
        };
        let cap = filter_sorted_cols.map_or(self.leaves.len(), <[u32]>::len);
        let mut ranges = Vec::with_capacity(cap);
        for leaf in &self.leaves {
            if let Some(cols) = filter_sorted_cols
                && cols.binary_search(&leaf.column_index).is_err()
            {
                continue;
            }
            leaf_required_byte_ranges(
                leaf,
                full_sel,
                self.offset_indexes.get(&leaf.column_index),
                self.row_group_rows,
                &mut ranges,
            )?;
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
    #[inline(never)]
    pub fn next_batch(
        &mut self,
        source: &impl ChunkDataSource,
        batch_size: usize,
    ) -> Result<Option<RecordBatch>, ArrowError> {
        let batch_cap = batch_size.max(1);
        if !self.deferred_plan.is_empty() {
            return self.next_batch_deferred(source, batch_cap);
        }
        let remaining = self.remaining_rows();
        if remaining == 0 {
            return Ok(None);
        }

        let (step_rows, output_rows, batch_selection, reached_end) =
            if let Some(ref sel) = self.selection {
                let Some(planned) = plan_selected_batch(sel, self.rows_read, batch_cap)? else {
                    // No more selected rows remain anywhere in this row group.
                    self.rows_read = self.row_group_rows;
                    return Ok(None);
                };
                planned
            } else {
                let step = remaining.min(batch_cap as u64).min(u64::from(u32::MAX)) as u32;
                (step, step as usize, None, false)
            };

        let batch_start_row = self.rows_read;
        let has_offset_indexes = !self.offset_indexes.is_empty();
        let mut decoded_leaves: Vec<DecodedLeaf> = Vec::with_capacity(self.leaves.len());
        for (rt, leaf_plan) in self.leaves.iter_mut().zip(self.plan.leaves()) {
            let offset_index = if has_offset_indexes {
                self.offset_indexes
                    .get(&rt.column_index)
                    .map(|oi| (oi, self.row_group_rows))
            } else {
                None
            };
            let decoded = decode_one_leaf(
                rt,
                leaf_plan,
                source,
                &mut self.codecs,
                &self.parquet_schema,
                offset_index,
                step_rows,
                output_rows,
                batch_selection,
            )?;
            decoded_leaves.push(decoded);
        }

        let batch = self.assemble_batch(
            decoded_leaves,
            output_rows,
            batch_start_row,
            batch_selection,
        )?;
        if reached_end {
            self.rows_read = self.row_group_rows;
        } else {
            self.rows_read += u64::from(step_rows);
        }
        Ok(Some(batch))
    }

    /// Assembles decoded leaves into a [`RecordBatch`]. Non-generic and outlined so batch
    /// assembly and Arrow `RecordBatch` construction are shared across eager and deferred
    /// paths without monomorphization per [`ChunkDataSource`].
    #[inline(never)]
    pub(super) fn assemble_batch(
        &self,
        decoded_leaves: Vec<DecodedLeaf>,
        output_rows: usize,
        batch_start_row: u64,
        batch_selection: Option<RowSelection<'_>>,
    ) -> Result<RecordBatch, ArrowError> {
        let row_ctx = RowIndexContext {
            row_group_index: self.row_group_index,
            file_row_offset: self.file_row_offset,
            batch_start_row,
            selection: batch_selection,
        };
        let columns = assemble_columns(
            self.plan.fields(),
            decoded_leaves,
            self.plan.ancestor_count(),
            output_rows,
            row_ctx,
        )?;
        Ok(unchecked::record_batch(
            Arc::clone(self.plan.arrow_schema()),
            columns,
            output_rows,
        )?)
    }
}

fn compute_file_row_offset(plan: &ArrowSchemaPlan, metadata: &Metadata, row_group: u32) -> u64 {
    if !plan.has_virtual_columns() {
        return 0;
    }
    let mut offset = 0_u64;
    for prior_rg in 0..row_group {
        offset = offset.saturating_add(metadata.row_group_row_count(prior_rg).unwrap_or(0));
    }
    offset
}

/// Computes the next selection window for eager row-selected decoding. Non-generic and
/// outlined so selection scanning stays out of the unfiltered eager [`RowGroupDecoder::next_batch`]
/// hot loop and is not monomorphized per [`ChunkDataSource`].
#[inline(never)]
fn plan_selected_batch(
    sel: &ValidatedSelection,
    rows_read: u64,
    batch_cap: usize,
) -> Result<Option<(u32, usize, Option<RowSelection<'_>>, bool)>, ArrowError> {
    let start_u32 = rows_read as u32;
    let max_selected = batch_cap.min(u32::MAX as usize) as u32;
    let (window_rows, selected_count) =
        find_selection_window(&sel.bitmask, start_u32, sel.total_rows, max_selected);
    if selected_count == 0 {
        return Ok(None);
    }
    let reached_end = start_u32 + window_rows == sel.total_rows;
    let effective_window = if reached_end {
        // Trim trailing zeros so `read_selected` (without OffsetIndex) stops
        // right after the last selected row instead of skipping the tail.
        match last_set_bit(&sel.bitmask, sel.total_rows) {
            Some(last) => {
                debug_assert!(last >= start_u32);
                last + 1 - start_u32
            }
            None => window_rows,
        }
    } else {
        window_rows
    };
    let full = RowSelection::new(&sel.bitmask, sel.total_rows)?;
    let sub = full.slice(start_u32, effective_window);
    Ok(Some((
        effective_window,
        selected_count as usize,
        sub,
        reached_end,
    )))
}

fn validate_offset_index_bounds(
    oi: &OffsetIndex,
    chunk_range: &Range<u64>,
) -> Result<(), ArrowError> {
    let locations = oi.locations();
    debug_assert_ne!(locations.len(), 0);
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
    Ok(())
}

fn push_coalesced_range(out: &mut Vec<(u32, Range<u64>)>, col: u32, range: Range<u64>) {
    if let Some((prev_col, prev_range)) = out.last_mut()
        && *prev_col == col
        && prev_range.end == range.start
    {
        prev_range.end = range.end;
    } else {
        out.push((col, range));
    }
}

/// Emits the required byte ranges for a column chunk (`col`, `chunk_range`): when an
/// [`OffsetIndex`] is present and non-empty, emits the dictionary page prefix (if any)
/// followed by coalesced ranges for data pages where `page_selected(page_rows)` returns
/// `Ok(true)`. Otherwise emits the full `chunk_range`.
pub(crate) fn collect_chunk_page_ranges(
    col: u32,
    chunk_range: Range<u64>,
    offset_index: Option<&OffsetIndex>,
    row_group_rows: u64,
    out: &mut Vec<(u32, Range<u64>)>,
    mut page_selected: impl FnMut(Range<u64>) -> Result<bool, ArrowError>,
) -> Result<(), ArrowError> {
    let Some(oi) = offset_index else {
        out.push((col, chunk_range));
        return Ok(());
    };
    let locations = oi.locations();
    if locations.is_empty() {
        out.push((col, chunk_range));
        return Ok(());
    }
    validate_offset_index_bounds(oi, &chunk_range)?;
    // Include the dictionary page prefix if one precedes the first data page.
    let first_data_offset = locations[0].offset();
    if chunk_range.start < first_data_offset {
        out.push((col, chunk_range.start..first_data_offset));
    }
    for (page_idx, loc) in locations.iter().enumerate() {
        let Some(page_rows) = oi.page_row_range(page_idx as u32, row_group_rows) else {
            continue;
        };
        if !page_selected(page_rows)? {
            continue;
        }
        let page_start = loc.offset();
        let page_end = page_start.saturating_add(u64::from(loc.compressed_size()));
        push_coalesced_range(out, col, page_start..page_end);
    }
    Ok(())
}

/// Emits the required byte ranges for `leaf` using [`collect_chunk_page_ranges`].
pub(super) fn collect_selected_page_ranges(
    leaf: &LeafRuntime,
    offset_index: Option<&OffsetIndex>,
    row_group_rows: u64,
    out: &mut Vec<(u32, Range<u64>)>,
    page_selected: impl FnMut(Range<u64>) -> Result<bool, ArrowError>,
) -> Result<(), ArrowError> {
    collect_chunk_page_ranges(
        leaf.column_index,
        leaf.chunk.byte_range(),
        offset_index,
        row_group_rows,
        out,
        page_selected,
    )
}

fn leaf_required_byte_ranges(
    leaf: &LeafRuntime,
    full_sel: Option<RowSelection<'_>>,
    offset_index: Option<&OffsetIndex>,
    row_group_rows: u64,
    out: &mut Vec<(u32, Range<u64>)>,
) -> Result<(), ArrowError> {
    let Some(sel) = full_sel else {
        out.push((leaf.column_index, leaf.chunk.byte_range()));
        return Ok(());
    };
    collect_selected_page_ranges(leaf, offset_index, row_group_rows, out, |page_rows| {
        let count = (page_rows.end - page_rows.start) as u32;
        Ok(sel
            .slice(page_rows.start as u32, count)
            .is_some_and(|sub| sub.any_selected()))
    })
}

#[cold]
#[inline(never)]
fn missing_chunk_bytes_error(rt: &LeafRuntime) -> ArrowError {
    let range = rt.chunk.byte_range();
    ArrowError::MissingBytes {
        column: rt.column_index,
        start: range.start,
        end: range.end,
    }
}

pub(super) fn chunk_bytes_or_err<'a>(
    rt: &LeafRuntime,
    source: &'a impl ChunkDataSource,
) -> Result<ChunkBytes<'a>, ArrowError> {
    source
        .chunk_bytes(rt.column_index)
        .ok_or_else(|| missing_chunk_bytes_error(rt))
}

#[cold]
#[inline(never)]
fn load_preserved_dictionary<'a, S: ChunkDataSource>(
    reader: &mut ColumnReader,
    chunk: &Chunk,
    bytes: ChunkBytes<'a>,
    source: &'a S,
    codecs: &mut Codecs,
    leaf_plan: &LeafPlan,
) -> Result<LoadedDictionary, ArrowError> {
    load_dictionary(reader, chunk, bytes, source, codecs, leaf_plan)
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
            load_preserved_dictionary(&mut rt.reader, &rt.chunk, bytes, source, codecs, leaf_plan)?;
        *loaded = Some(loaded_dict);
    }
    Ok(())
}

#[inline(never)]
fn decode_materialized_leaf<S: ChunkDataSource>(
    input: LeafInput<'_, S>,
    codecs: &mut Codecs,
    parquet_schema: &ParquetSchema,
    leaf_plan: &LeafPlan,
    window: BatchWindow<'_>,
    convert_scratch: &mut Option<MutableBuffer>,
) -> Result<DecodedLeaf, ArrowError> {
    decode_leaf_batch(
        input,
        codecs,
        parquet_schema,
        leaf_plan,
        window,
        convert_scratch,
    )
}

#[inline(never)]
fn decode_preserved_leaf<S: ChunkDataSource>(
    input: LeafInput<'_, S>,
    codecs: &mut Codecs,
    parquet_schema: &ParquetSchema,
    leaf_plan: &LeafPlan,
    key_type: DictKeyType,
    loaded: &mut Option<LoadedDictionary>,
    window: BatchWindow<'_>,
) -> Result<DecodedLeaf, ArrowError> {
    let dict = if let Some(existing) = loaded {
        existing
    } else {
        let loaded_dict = load_preserved_dictionary(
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
    )
}

#[cold]
#[inline(never)]
fn short_leaf_read_error(
    leaf_plan: &LeafPlan,
    actual_rows: usize,
    expected_rows: usize,
) -> ArrowError {
    ArrowError::IncompatibleSchema {
        field: format!("column {}", leaf_plan.column_index),
        arrow_type: leaf_plan.data_type.clone(),
        reason: format!(
            "column chunk ended early after {actual_rows} rows (expected {expected_rows})"
        ),
    }
}

#[inline(never)]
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
        LeafDictionary::Materialized => decode_materialized_leaf(
            input,
            codecs,
            parquet_schema,
            leaf_plan,
            window,
            &mut rt.convert_scratch,
        )?,
        LeafDictionary::Preserved { key_type, loaded } => decode_preserved_leaf(
            input,
            codecs,
            parquet_schema,
            leaf_plan,
            *key_type,
            loaded,
            window,
        )?,
        LeafDictionary::Fallback { key_type } => decode_fallback_dictionary_batch(
            input,
            codecs,
            parquet_schema,
            leaf_plan,
            *key_type,
            window,
            &mut rt.convert_scratch,
        )?,
    };
    if decoded.row_count != output_rows {
        return Err(short_leaf_read_error(
            leaf_plan,
            decoded.row_count,
            output_rows,
        ));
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
