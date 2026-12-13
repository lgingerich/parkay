//! Sans-I/O row-group decoder producing Apache Arrow [`RecordBatch`]es directly from
//! caller-supplied column-chunk bytes.

use std::collections::HashMap;
use std::ops::Range;
use std::sync::Arc;

use arrow_array::{Array, ArrayRef, BooleanArray, RecordBatch};
use arrow_buffer::{BooleanBuffer, Buffer, MutableBuffer};
use arrow_schema::{DataType, SchemaRef};
use parkay::Limits;
use parkay::column::{Chunk, ChunkBytes, Codecs, ColumnReader, RowSelection, Stopped};
use parkay::metadata::{
    ChunkFacts, ChunkSlot, Columns, Metadata, Request, Schema as ParquetSchema,
};
use parkay::pruning::OffsetIndex;

use crate::ArrowError;
use crate::array::assemble::assemble_columns;
use crate::array::dict::{
    LoadedDictionary, decode_dictionary_batch, decode_fallback_dictionary_batch, load_dictionary,
};
use crate::array::eval::eval_predicates_on_array;
use crate::array::leaf::{BatchSizing, BatchWindow, DecodedLeaf, LeafInput, decode_leaf_batch};
use crate::filter::FilterPredicate;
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
    /// Rows consumed from this leaf's `ColumnReader` so far (used for lazy gap skipping
    /// during batch-synchronous deferred filtering).
    rows_consumed: u64,
}

/// Deferred predicates evaluated batch-synchronously on an already-decoded projected leaf.
#[derive(Debug)]
struct DeferredLeafFilter {
    leaf_pos: usize,
    predicates: Vec<FilterPredicate>,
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
    deferred_filters: Vec<DeferredLeafFilter>,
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
            if let Some(leaf_pos) = self.leaves.iter().position(|l| l.column_index == col_idx) {
                resolved.push(DeferredLeafFilter {
                    leaf_pos,
                    predicates,
                });
            }
        }
        self.deferred_filters = resolved;
        self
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
        if !self.deferred_filters.is_empty() {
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

    /// Batch-synchronous decode + filter loop for row groups with projected filter
    /// columns: decodes each projected filter column once per window, refines the window
    /// selection mask in place, coalesces sparse windows to avoid tiny batches, lazily
    /// skips empty windows on payload columns, and decodes payload columns once per span.
    fn next_batch_deferred(
        &mut self,
        source: &impl ChunkDataSource,
        batch_cap: usize,
    ) -> Result<Option<RecordBatch>, ArrowError> {
        // Cap raw span length at 4M rows (512 KiB bitmask) on ultra-sparse filters.
        const MAX_SPAN_ROWS: u32 = 1 << 22;

        let target_min = batch_cap.div_ceil(2);
        let mut eval_buf = Vec::new();
        let mut span_start: Option<u64> = None;
        let mut span_rows: u32 = 0;
        let mut span_selected: usize = 0;
        let mut span_mask: Vec<u8> = Vec::new();
        let mut filter_chunks: Vec<Vec<ArrayRef>> = (0..self.deferred_filters.len())
            .map(|_| Vec::new())
            .collect();

        while self.remaining_rows() > 0 {
            let remaining_cap = batch_cap - span_selected;
            let Some(window) = self.eval_deferred_window(source, remaining_cap, &mut eval_buf)?
            else {
                self.rows_read = self.row_group_rows;
                break;
            };

            if window.selected == 0 {
                if span_start.is_some() {
                    append_zero_bits(&mut span_mask, span_rows, window.rows);
                    span_rows += window.rows;
                    if span_rows >= MAX_SPAN_ROWS {
                        break;
                    }
                }
                continue;
            }

            if span_start.is_none() {
                span_start = Some(window.start);
                span_mask = window.mask;
                span_rows = window.rows;
            } else {
                append_window_bits(&mut span_mask, span_rows, &window.mask, window.rows);
                span_rows += window.rows;
            }
            span_selected += window.selected;
            for (chunks, array) in filter_chunks.iter_mut().zip(window.filter_arrays) {
                chunks.push(array);
            }
            if span_selected >= target_min || span_rows >= MAX_SPAN_ROWS {
                break;
            }
        }

        let Some(start) = span_start else {
            return Ok(None);
        };
        self.finish_deferred_span(
            source,
            start,
            span_rows,
            span_selected,
            &span_mask,
            filter_chunks,
        )
        .map(Some)
    }

    fn eval_deferred_window(
        &mut self,
        source: &impl ChunkDataSource,
        window_cap: usize,
        eval_buf: &mut Vec<bool>,
    ) -> Result<Option<EvaluatedWindow>, ArrowError> {
        let window_start = self.rows_read;
        let Some((window_rows, mut current_selected, mut window_mask)) =
            self.init_deferred_window(window_cap)
        else {
            return Ok(None);
        };

        let mut decoded_filters: Vec<(ArrayRef, Option<Vec<u8>>)> =
            Vec::with_capacity(self.deferred_filters.len());

        for filter_idx in 0..self.deferred_filters.len() {
            if current_selected == 0 {
                break;
            }
            let leaf_pos = self.deferred_filters[filter_idx].leaf_pos;
            let decoded_mask = if current_selected == window_rows as usize {
                None
            } else {
                Some(window_mask.clone())
            };
            let decoded = self.decode_leaf_at_window(
                leaf_pos,
                source,
                window_start,
                window_rows,
                current_selected,
                &window_mask,
            )?;

            eval_buf.resize(decoded.array.len(), true);
            eval_predicates_on_array(
                decoded.array.as_ref(),
                &self.deferred_filters[filter_idx].predicates,
                eval_buf,
            )?;
            current_selected = apply_eval_to_window_mask(
                decoded_mask.as_deref(),
                eval_buf,
                window_rows,
                &mut window_mask,
            );
            decoded_filters.push((decoded.array, decoded_mask));
        }

        self.rows_read = window_start + u64::from(window_rows);
        if current_selected == 0 {
            return Ok(Some(EvaluatedWindow {
                start: window_start,
                rows: window_rows,
                selected: 0,
                mask: Vec::new(),
                filter_arrays: Vec::new(),
            }));
        }

        let mut filter_arrays = Vec::with_capacity(decoded_filters.len());
        for (array, decoded_mask) in decoded_filters {
            let compacted = if array.len() > current_selected {
                let rel = build_relative_filter_mask(
                    decoded_mask.as_deref(),
                    &window_mask,
                    window_rows,
                    array.len(),
                );
                arrow_select::filter::filter(array.as_ref(), &rel)?
            } else {
                array
            };
            filter_arrays.push(compacted);
        }

        Ok(Some(EvaluatedWindow {
            start: window_start,
            rows: window_rows,
            selected: current_selected,
            mask: window_mask,
            filter_arrays,
        }))
    }

    fn finish_deferred_span(
        &mut self,
        source: &impl ChunkDataSource,
        span_start: u64,
        span_rows: u32,
        span_selected: usize,
        span_mask: &[u8],
        filter_chunks: Vec<Vec<ArrayRef>>,
    ) -> Result<RecordBatch, ArrowError> {
        let mut decoded_by_leaf: Vec<Option<DecodedLeaf>> =
            (0..self.leaves.len()).map(|_| None).collect();

        for (filter_idx, mut chunks) in filter_chunks.into_iter().enumerate() {
            let leaf_pos = self.deferred_filters[filter_idx].leaf_pos;
            let array = if chunks.len() == 1 {
                chunks.remove(0)
            } else {
                let refs: Vec<&dyn Array> = chunks.iter().map(Arc::as_ref).collect();
                arrow_select::concat::concat(&refs)?
            };
            decoded_by_leaf[leaf_pos] = Some(DecodedLeaf {
                array,
                row_count: span_selected,
                ancestors: Vec::new(),
                var_bytes_written: 0,
            });
        }

        for (leaf_pos, slot) in decoded_by_leaf.iter_mut().enumerate() {
            if slot.is_some() {
                continue;
            }
            let decoded = self.decode_leaf_at_window(
                leaf_pos,
                source,
                span_start,
                span_rows,
                span_selected,
                span_mask,
            )?;
            *slot = Some(decoded);
        }

        let mut decoded_leaves = Vec::with_capacity(self.leaves.len());
        for slot in decoded_by_leaf {
            let Some(leaf) = slot else {
                unreachable!("every leaf decoded for non-empty deferred span");
            };
            decoded_leaves.push(leaf);
        }
        let columns = assemble_columns(
            self.plan.fields(),
            decoded_leaves,
            self.plan.ancestor_count(),
            span_selected,
        )?;
        Ok(unchecked::record_batch(
            Arc::clone(self.plan.arrow_schema()),
            columns,
            span_selected,
        )?)
    }

    fn init_deferred_window(&self, batch_cap: usize) -> Option<(u32, usize, Vec<u8>)> {
        if let Some(ref sel) = self.selection {
            let start_u32 = self.rows_read as u32;
            let max_selected = batch_cap.min(u32::MAX as usize) as u32;
            let (window_rows, selected_count) =
                find_selection_window(&sel.bitmask, start_u32, sel.total_rows, max_selected);
            if selected_count == 0 {
                return None;
            }
            let mask = extract_window_mask(&sel.bitmask, start_u32, window_rows);
            Some((window_rows, selected_count as usize, mask))
        } else {
            let step = self
                .remaining_rows()
                .min(batch_cap as u64)
                .min(u64::from(u32::MAX)) as u32;
            let byte_len = (step as usize).div_ceil(8);
            let mut mask = vec![0xFF_u8; byte_len];
            let rem = (step as usize) % 8;
            if rem != 0 {
                mask[byte_len - 1] = (1_u8 << rem) - 1;
            }
            Some((step, step as usize, mask))
        }
    }

    fn decode_leaf_at_window(
        &mut self,
        leaf_pos: usize,
        source: &impl ChunkDataSource,
        window_start: u64,
        window_rows: u32,
        selected_count: usize,
        window_mask: &[u8],
    ) -> Result<DecodedLeaf, ArrowError> {
        let rt = &mut self.leaves[leaf_pos];
        let leaf_plan = &self.plan.leaves()[leaf_pos];
        let gap = window_start.saturating_sub(rt.rows_consumed);
        if gap > 0 {
            skip_leaf_gap(rt, source, &mut self.codecs, gap)?;
            rt.rows_consumed = window_start;
        }
        let batch_selection = if selected_count == window_rows as usize {
            None
        } else {
            Some(RowSelection::new(window_mask, window_rows)?)
        };
        let decoded = decode_one_leaf(
            rt,
            leaf_plan,
            source,
            &mut self.codecs,
            &self.parquet_schema,
            self.offset_indexes
                .get(&rt.column_index)
                .map(|oi| (oi, self.row_group_rows)),
            window_rows,
            selected_count,
            batch_selection,
        )?;
        rt.rows_consumed = window_start + u64::from(window_rows);
        Ok(decoded)
    }
}

fn skip_leaf_gap(
    rt: &mut LeafRuntime,
    source: &impl ChunkDataSource,
    codecs: &mut Codecs,
    mut gap: u64,
) -> Result<(), ArrowError> {
    let Some(bytes) = source.chunk_bytes(rt.column_index) else {
        let range = rt.chunk.byte_range();
        return Err(ArrowError::MissingBytes {
            column: rt.column_index,
            start: range.start,
            end: range.end,
        });
    };
    while gap > 0 {
        let step = gap.min(u64::from(u32::MAX)) as u32;
        let progress = rt.reader.skip(bytes, codecs, step)?;
        if let Stopped::MissingBytes { start, end } = progress.stopped() {
            return Err(ArrowError::MissingBytes {
                column: rt.column_index,
                start,
                end,
            });
        }
        gap -= u64::from(progress.row_count());
        if progress.row_count() < step {
            break;
        }
    }
    Ok(())
}

/// Extracts `window_rows` bits starting at `start_bit` from `src` into a fresh 0-aligned
/// LSB-first bitmask.
fn extract_window_mask(src: &[u8], start_bit: u32, window_rows: u32) -> Vec<u8> {
    let rows = window_rows as usize;
    let byte_len = rows.div_ceil(8);
    let mut out = vec![0_u8; byte_len];
    let bit_off = (start_bit as usize) % 8;
    let byte_off = (start_bit as usize) / 8;
    if bit_off == 0 {
        out.copy_from_slice(&src[byte_off..byte_off + byte_len]);
    } else {
        let shift = bit_off;
        let inv = 8 - shift;
        for (i, dst) in out.iter_mut().enumerate() {
            let lo = src[byte_off + i] >> shift;
            let hi = src.get(byte_off + i + 1).copied().unwrap_or(0) << inv;
            *dst = lo | hi;
        }
    }
    let rem = rows % 8;
    if rem != 0 {
        out[byte_len - 1] &= (1_u8 << rem) - 1;
    }
    out
}

/// Clears bits in `window_mask` wherever `eval_results[k]` is `false` for the `k`-th
/// selected row of `decoded_mask` (`None` means all `window_rows` were selected), returning
/// the new surviving row count.
fn apply_eval_to_window_mask(
    decoded_mask: Option<&[u8]>,
    eval_results: &[bool],
    window_rows: u32,
    window_mask: &mut [u8],
) -> usize {
    let rows = window_rows as usize;
    let Some(orig_mask) = decoded_mask else {
        debug_assert_eq!(eval_results.len(), rows);
        let mut surviving = 0_usize;
        for (out_byte, chunk) in window_mask.iter_mut().zip(eval_results.chunks(8)) {
            let mut byte = 0_u8;
            for (bit, &keep) in chunk.iter().enumerate() {
                byte |= u8::from(keep) << bit;
            }
            *out_byte = byte;
            surviving += byte.count_ones() as usize;
        }
        return surviving;
    };

    let mut k = 0_usize;
    let mut surviving = 0_usize;
    for (byte_idx, &orig_byte) in orig_mask.iter().enumerate() {
        let mut bits = orig_byte;
        let base_row = byte_idx * 8;
        let mut out_byte = window_mask[byte_idx];
        while bits != 0 {
            let tz = bits.trailing_zeros() as usize;
            let row = base_row + tz;
            if row >= rows {
                break;
            }
            if eval_results[k] {
                surviving += 1;
            } else {
                out_byte &= !(1_u8 << tz);
            }
            k += 1;
            bits &= bits - 1;
        }
        window_mask[byte_idx] = out_byte;
    }
    debug_assert_eq!(k, eval_results.len());
    surviving
}

/// Builds the relative [`BooleanArray`] compacting a leaf decoded under `decoded_mask`
/// (`None` means all `window_rows` were decoded) down to the final `final_mask` subset.
fn build_relative_filter_mask(
    decoded_mask: Option<&[u8]>,
    final_mask: &[u8],
    window_rows: u32,
    decoded_len: usize,
) -> BooleanArray {
    let rows = window_rows as usize;
    let Some(orig_mask) = decoded_mask else {
        debug_assert_eq!(decoded_len, rows);
        let buf = BooleanBuffer::new(Buffer::from_slice_ref(final_mask), 0, rows);
        return BooleanArray::new(buf, None);
    };

    let mut packed = MutableBuffer::with_capacity(decoded_len.div_ceil(8));
    let mut out_byte = 0_u8;
    let mut bit_pos = 0_u8;
    for (byte_idx, (&orig_byte, &fin_byte)) in orig_mask.iter().zip(final_mask).enumerate() {
        let mut bits = orig_byte;
        let base_row = byte_idx * 8;
        while bits != 0 {
            let tz = bits.trailing_zeros() as usize;
            if base_row + tz >= rows {
                break;
            }
            out_byte |= ((fin_byte >> tz) & 1) << bit_pos;
            bit_pos += 1;
            if bit_pos == 8 {
                packed.push(out_byte);
                out_byte = 0;
                bit_pos = 0;
            }
            bits &= bits - 1;
        }
    }
    if bit_pos != 0 {
        packed.push(out_byte);
    }
    let buf = BooleanBuffer::new(packed.into(), 0, decoded_len);
    BooleanArray::new(buf, None)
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

struct EvaluatedWindow {
    start: u64,
    rows: u32,
    selected: usize,
    mask: Vec<u8>,
    filter_arrays: Vec<ArrayRef>,
}

/// Appends `add_bits` zero bits onto `dst` (which currently holds `cur_bits` LSB-first bits).
fn append_zero_bits(dst: &mut Vec<u8>, cur_bits: u32, add_bits: u32) {
    let total_bytes = ((cur_bits + add_bits) as usize).div_ceil(8);
    if dst.len() < total_bytes {
        dst.resize(total_bytes, 0);
    }
}

/// Appends `add_bits` LSB-first bits from `src` onto `dst` starting at bit `cur_bits`.
fn append_window_bits(dst: &mut Vec<u8>, cur_bits: u32, src: &[u8], add_bits: u32) {
    if add_bits == 0 {
        return;
    }
    let src_bytes = (add_bits as usize).div_ceil(8);
    let rem = (add_bits % 8) as usize;
    let last_mask = if rem == 0 { 0xFF_u8 } else { (1_u8 << rem) - 1 };
    let bit_offset = (cur_bits % 8) as usize;
    if bit_offset == 0 {
        dst.extend_from_slice(&src[..src_bytes]);
        if let Some(last) = dst.last_mut() {
            *last &= last_mask;
        }
        return;
    }
    let total_bytes = ((cur_bits + add_bits) as usize).div_ceil(8);
    dst.resize(total_bytes, 0);
    let start_byte = (cur_bits / 8) as usize;
    let shift_right = 8 - bit_offset;
    for (idx, &raw) in src[..src_bytes].iter().enumerate() {
        let byte = if idx + 1 == src_bytes {
            raw & last_mask
        } else {
            raw
        };
        dst[start_byte + idx] |= byte << bit_offset;
        if start_byte + idx + 1 < total_bytes {
            dst[start_byte + idx + 1] |= byte >> shift_right;
        }
    }
}
