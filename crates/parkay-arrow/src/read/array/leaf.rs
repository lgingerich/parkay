//! Zero-copy Parquet leaf decoding into Arrow arrays via `MutableBuffer`.

use std::sync::Arc;

use arrow_array::types::{
    BinaryType, BinaryViewType, Date32Type, Date64Type, Decimal32Type, Decimal64Type,
    Decimal128Type, Decimal256Type, DurationMicrosecondType, DurationMillisecondType,
    DurationNanosecondType, DurationSecondType, Float16Type, Float32Type, Float64Type, Int8Type,
    Int16Type, Int32Type, Int64Type, IntervalDayTimeType, IntervalMonthDayNanoType,
    IntervalYearMonthType, LargeBinaryType, LargeUtf8Type, StringViewType, Time32MillisecondType,
    Time32SecondType, Time64MicrosecondType, Time64NanosecondType, TimestampMicrosecondType,
    TimestampMillisecondType, TimestampNanosecondType, TimestampSecondType, UInt8Type, UInt16Type,
    UInt32Type, UInt64Type, Utf8Type,
};
use arrow_array::{
    ArrayRef, ArrowPrimitiveType, BooleanArray, FixedSizeBinaryArray, NullArray, PrimitiveArray,
};
use arrow_buffer::{BooleanBuffer, Buffer, MutableBuffer, NullBuffer, ScalarBuffer};
use arrow_schema::{DataType, IntervalUnit, TimeUnit};
use parkay::errors::ReadError;
use parkay::index::OffsetIndex;
use parkay::read::column::{
    AncestorOutput, AncestorState, Chunk, ChunkBytes, Codecs, ColumnOutput, ColumnReader,
    OutputBuffer, OutputState, RowSelection, Stopped, ValuesLayout, ViewBuffer,
};
use parkay::schema::Schema as ParquetSchema;

use super::convert::{apply_borrowed_conversion, apply_conversion};
use crate::ArrowError;
use crate::read::decoder::ChunkDataSource;
use crate::read::schema::{AncestorPlan, AncestorPlanKind, LeafConversion, LeafPlan};
use crate::read::unchecked;

/// Default initial byte capacity for variable-width data buffers (64 KiB).
const VARIABLE_DATA_INIT_BYTES: usize = 64 * 1024;

/// Minimum byte capacity for `ValuesLayout::View` data buffers (4 KiB).
///
/// Ensures `parkay`'s `decode_byte_view_slots` never receives a `< 12`-byte buffer (which
/// degrades into a 1-string-at-a-time fallback loop), even after a zero-copy batch or a
/// batch containing only inline (`<= 12` B) strings.
const VIEW_DATA_MIN_BYTES: usize = 4 * 1024;

/// Scratch byte hint carried across batches for non-zero-copy `ValuesLayout::View`
/// columns whose prior batch wrote only inline (`<= 12` B) strings (16 KiB).
///
/// Sized to fit a full 1024-string `DELTA_LENGTH_BYTE_ARRAY` or 512-string
/// `DELTA_BYTE_ARRAY` block of `<= 12`-byte inline strings without decoder rollbacks while
/// staying inside L1 cache.
const VIEW_DATA_INLINE_SCRATCH_BYTES: usize = 16 * 1024;

/// Upper bound on upfront per-batch allocation for `ValuesLayout::View` data buffers
/// (512 KiB). Keeps cold and adaptive pre-allocations well inside L2 cache instead of
/// eagerly zero-filling [`VIEW_DATA_BUFFER_BYTES`] (2 MiB) before seeing out-of-line data.
const VIEW_DATA_INIT_BYTES_MAX: usize = 512 * 1024;

/// Default per-buffer target size for `BinaryLayout::View` multi-buffer streaming (2 MiB),
/// avoiding excessive buffer fan-out while still freezing full buffers zero-copy.
const VIEW_DATA_BUFFER_BYTES: usize = 2 * 1024 * 1024;

const _: () = assert!(VIEW_DATA_MIN_BYTES >= 12);
const _: () = assert!(VIEW_DATA_MIN_BYTES <= VIEW_DATA_INLINE_SCRATCH_BYTES);
const _: () = assert!(VIEW_DATA_INLINE_SCRATCH_BYTES <= VARIABLE_DATA_INIT_BYTES);
const _: () = assert!(VARIABLE_DATA_INIT_BYTES <= VIEW_DATA_INIT_BYTES_MAX);
const _: () = assert!(VIEW_DATA_INIT_BYTES_MAX <= VIEW_DATA_BUFFER_BYTES);

/// Hard upper bound on any single non-large Arrow leaf buffer allocation (`i32::MAX`
/// bytes, ~2 GiB), preventing crafted schemas with huge `FIXED_LEN_BYTE_ARRAY` widths or
/// row counts from overflowing or OOM-aborting.
const MAX_LEAF_BUFFER_BYTES: usize = i32::MAX as usize;

/// Upper bound on upfront fixed-width allocation before reading page 0 (16 MiB).
/// Larger fixed-width batches grow progressively in [`LeafBuffers::read_window`] so
/// corrupt or limit-exceeding chunks fail on page 0 without committing huge memory first.
///
/// Also caps a single fixed-width element (`FIXED_LEN_BYTE_ARRAY`) size so a 1-row
/// crafted file cannot allocate gigabytes before page 0 is parsed. Ceiling: 16 MiB per
/// fixed-width element; upgrade path: once `ColumnReader` exposes its `Limits`, bound
/// against `reader.limits().page_size_max()` instead.
const FIXED_INIT_BYTES_MAX: usize = 16 * 1024 * 1024;

/// Upper bound on upfront fixed-width allocation before reading a dictionary page header
/// (64 KiB). Wider fixed-width types start at 0 bytes so `ColumnReader::read_dictionary`
/// validates the dictionary header and `Limits::page_size_max` before any allocation.
const DICT_INIT_FIXED_BYTES_MAX: usize = 64 * 1024;

/// Maximum single-step hint honoured from `Stopped::OutputFull { needed }` when growing
/// variable-width value buffers (64 MiB). Larger hints fall back to geometric doubling so
/// a conservative page-wide hint (for example, a long dictionary RLE run) does not
/// over-allocate gigabytes for a modest batch.
const VARIABLE_GROW_STEP_MAX: usize = 64 * 1024 * 1024;

/// One decoded ancestor buffer produced alongside a driver leaf.
#[derive(Debug)]
pub(crate) struct DecodedAncestor {
    pub(crate) buffer: Buffer,
    pub(crate) slot_count: usize,
    pub(crate) null_count: usize,
    pub(crate) kind: AncestorPlanKind,
}

/// Adaptive per-leaf initial buffer sizing hint carried across batches in a row group.
#[derive(Debug, Clone, Copy)]
pub(crate) struct BatchSizing {
    pub(crate) slots: usize,
    pub(crate) var_bytes: usize,
}

impl BatchSizing {
    pub(crate) fn for_rows(rows: usize) -> Self {
        Self {
            slots: rows.max(1),
            var_bytes: VARIABLE_DATA_INIT_BYTES,
        }
    }
}

/// Output of decoding one leaf column for a batch, including any ancestor buffers it drove.
#[derive(Debug)]
pub(crate) struct DecodedLeaf {
    pub(crate) array: ArrayRef,
    pub(crate) row_count: usize,
    pub(crate) ancestors: Vec<(usize, DecodedAncestor)>,
    pub(crate) var_bytes_written: usize,
}

/// Per-batch row budget and optional selection passed into [`decode_leaf_batch`].
#[derive(Debug, Clone, Copy)]
pub(crate) struct BatchWindow<'a> {
    pub(crate) batch_rows: u32,
    pub(crate) selection: Option<RowSelection<'a>>,
    pub(crate) sizing: Option<BatchSizing>,
}

impl BatchWindow<'_> {
    /// Returns the initial buffer sizing hint for this batch window.
    pub(crate) fn initial_sizing(&self) -> BatchSizing {
        let initial_rows = self.selection.map_or(self.batch_rows as usize, |sel| {
            sel.selected_count() as usize
        });
        self.sizing
            .unwrap_or_else(|| BatchSizing::for_rows(initial_rows))
    }
}

/// Active column reader, chunk metadata, optional `OffsetIndex`, and encoded chunk bytes
/// for one leaf decode step.
pub(crate) struct LeafInput<'a, S: ChunkDataSource> {
    pub(crate) reader: &'a mut ColumnReader,
    pub(crate) chunk: &'a Chunk,
    pub(crate) bytes: ChunkBytes<'a>,
    pub(crate) source: &'a S,
    pub(crate) offset_index: Option<(&'a OffsetIndex, u64)>,
}

/// Resolves a `Stopped::MissingBytes` pause against a sparse [`ChunkDataSource`], guarding
/// against infinite loops if the source cannot cover `(start, end)`.
pub(crate) fn resolve_missing_bytes<'a, S: ChunkDataSource>(
    source: &'a S,
    column: u32,
    start: u64,
    end: u64,
    last_missing: &mut Option<(u64, u64)>,
) -> Result<ChunkBytes<'a>, ArrowError> {
    if *last_missing == Some((start, end)) {
        return Err(ArrowError::MissingBytes { column, start, end });
    }
    *last_missing = Some((start, end));
    source
        .chunk_bytes_at(column, start)
        .ok_or(ArrowError::MissingBytes { column, start, end })
}

/// Layout-specific mutable value buffers inside [`LeafBuffers`].
enum ValuesBuffers {
    Fixed {
        values: MutableBuffer,
        value_size: u32,
    },
    Bitmap {
        values: MutableBuffer,
    },
    Variable {
        values: MutableBuffer,
        offsets: MutableBuffer,
        large: bool,
    },
    View {
        values: MutableBuffer,
        views: MutableBuffer,
        buffers: Vec<Buffer>,
        buffer_index: u32,
        borrowed_page_buffers: Vec<ViewBuffer>,
        /// Cumulative copied bytes frozen into `buffers` (excluding zero-copy borrowed
        /// page buffers) so adaptive batch sizing does not over-allocate on zero-copy reads.
        copied_var_bytes: usize,
    },
}

impl ValuesBuffers {
    fn column_output(
        &mut self,
        state: OutputState,
        attach_view_page_sink: bool,
    ) -> Result<ColumnOutput<'_, 'static>, ArrowError> {
        let output = match self {
            Self::Fixed { values, .. } | Self::Bitmap { values } => {
                ColumnOutput::new(values.as_slice_mut())
            }
            Self::Variable {
                values, offsets, ..
            } => ColumnOutput::new(values.as_slice_mut()).with_offsets(offsets.as_slice_mut()),
            Self::View {
                values,
                views,
                buffers,
                buffer_index,
                borrowed_page_buffers,
                ..
            } => {
                let mut out = ColumnOutput::new(values.as_slice_mut())
                    .with_views(views.as_slice_mut())
                    .with_view_buffer_index(*buffer_index);
                if attach_view_page_sink {
                    let base_index = u32::try_from(buffers.len())
                        .map_err(|_err| ArrowError::Read(ReadError::OffsetsBeyondLimit))?;
                    out = out.with_view_page_buffers(borrowed_page_buffers, base_index);
                }
                out
            }
        };
        Ok(output.with_state(state))
    }
}

/// Paired mutable buffer and running state for one ancestor validity/offsets column.
struct AncestorSlot {
    buffer: MutableBuffer,
    state: AncestorState,
}

/// Mutable Arrow buffers accumulated across `OutputFull` resumes for a single leaf batch.
pub(crate) struct LeafBuffers {
    values: ValuesBuffers,
    validity: Option<MutableBuffer>,
    state: OutputState,
    ancestors: Vec<AncestorSlot>,
}

impl LeafBuffers {
    /// Allocates initial 64-byte-aligned `MutableBuffer`s sized for `sizing`, reusing
    /// `reused_values` when provided for a fixed-width converting leaf so steady-state
    /// batches neither allocate nor zero-fill the temporary decode buffer.
    fn allocate_with_scratch(
        layout: ValuesLayout,
        nullable: bool,
        sizing: BatchSizing,
        ancestors: &[AncestorPlan],
        reused_values: Option<MutableBuffer>,
    ) -> Result<Self, ArrowError> {
        let initial_slots = sizing.slots.max(1);
        let var_cap = sizing.var_bytes.clamp(4096, MAX_LEAF_BUFFER_BYTES);
        let values = match layout {
            ValuesLayout::Fixed { value_size } => {
                let stride = value_size as usize;
                if stride > FIXED_INIT_BYTES_MAX {
                    return Err(ArrowError::Read(ReadError::OffsetsBeyondLimit));
                }
                let total_needed = checked_byte_len(initial_slots, stride)?;
                let init_bytes = if total_needed > FIXED_INIT_BYTES_MAX {
                    let step_slots = (FIXED_INIT_BYTES_MAX / stride.max(1)).max(1);
                    checked_byte_len(step_slots, stride)?
                } else {
                    total_needed
                };
                let buf = match reused_values {
                    Some(mut scratch) => {
                        if scratch.len() < init_bytes {
                            scratch.resize(init_bytes, 0);
                        }
                        scratch
                    }
                    None => MutableBuffer::from_len_zeroed(init_bytes),
                };
                ValuesBuffers::Fixed {
                    values: buf,
                    value_size,
                }
            }
            ValuesLayout::Bitmap => {
                let bytes = checked_byte_len(initial_slots.div_ceil(8), 1)?;
                ValuesBuffers::Bitmap {
                    values: MutableBuffer::from_len_zeroed(bytes),
                }
            }
            ValuesLayout::Variable => {
                let offsets_bytes = checked_offsets_byte_len(initial_slots, 4)?;
                ValuesBuffers::Variable {
                    values: MutableBuffer::from_len_zeroed(var_cap),
                    offsets: MutableBuffer::from_len_zeroed(offsets_bytes),
                    large: false,
                }
            }
            ValuesLayout::LargeVariable => {
                let offsets_bytes = checked_offsets_byte_len(initial_slots, 8)?;
                ValuesBuffers::Variable {
                    values: MutableBuffer::from_len_zeroed(var_cap),
                    offsets: MutableBuffer::from_len_zeroed(offsets_bytes),
                    large: true,
                }
            }
            ValuesLayout::View => {
                let views_bytes = checked_byte_len(initial_slots, 16)?;
                let view_cap = sizing
                    .var_bytes
                    .clamp(VIEW_DATA_MIN_BYTES, VIEW_DATA_INIT_BYTES_MAX);
                ValuesBuffers::View {
                    values: MutableBuffer::from_len_zeroed(view_cap),
                    views: MutableBuffer::from_len_zeroed(views_bytes),
                    buffers: vec![Buffer::from(&[][..])],
                    buffer_index: 0,
                    borrowed_page_buffers: Vec::new(),
                    copied_var_bytes: 0,
                }
            }
            other => {
                return Err(ArrowError::UnsupportedType {
                    field: String::new(),
                    reason: format!("unsupported parkay values layout {other:?}"),
                });
            }
        };
        let validity = if nullable {
            let bytes = checked_byte_len(initial_slots.div_ceil(8), 1)?;
            Some(MutableBuffer::from_len_zeroed(bytes))
        } else {
            None
        };
        let ancestors = ancestors
            .iter()
            .map(|anc| {
                let cap = match anc.kind {
                    AncestorPlanKind::Validity => checked_byte_len(initial_slots.div_ceil(8), 1)?,
                    AncestorPlanKind::Offsets32 => checked_offsets_byte_len(initial_slots, 4)?,
                    AncestorPlanKind::Offsets64 => checked_offsets_byte_len(initial_slots, 8)?,
                };
                Ok(AncestorSlot {
                    buffer: MutableBuffer::from_len_zeroed(cap),
                    state: AncestorState::default(),
                })
            })
            .collect::<Result<Vec<_>, ArrowError>>()?;
        Ok(Self {
            values,
            validity,
            state: OutputState::default(),
            ancestors,
        })
    }

    /// Allocates initial 64-byte-aligned `MutableBuffer`s sized for `sizing`.
    pub(crate) fn allocate(
        layout: ValuesLayout,
        nullable: bool,
        sizing: BatchSizing,
        ancestors: &[AncestorPlan],
    ) -> Result<Self, ArrowError> {
        Self::allocate_with_scratch(layout, nullable, sizing, ancestors, None)
    }

    /// Allocates bounded initial buffers for [`Self::read_dictionary`].
    ///
    /// For wide fixed-width types (`value_size > DICT_INIT_FIXED_BYTES_MAX`), starts with
    /// an empty values buffer so [`ColumnReader::read_dictionary`] parses and validates
    /// the dictionary page header against `Limits::page_size_max` before any large
    /// allocation occurs.
    pub(crate) fn allocate_dictionary(layout: ValuesLayout) -> Result<Self, ArrowError> {
        let ValuesLayout::Fixed { value_size } = layout else {
            return Self::allocate(layout, false, BatchSizing::for_rows(256), &[]);
        };
        let stride = value_size as usize;
        let values = if stride == 0 || stride > DICT_INIT_FIXED_BYTES_MAX {
            MutableBuffer::new(0)
        } else {
            let entries = (DICT_INIT_FIXED_BYTES_MAX / stride).clamp(1, 256);
            MutableBuffer::from_len_zeroed(entries * stride)
        };
        Ok(Self {
            values: ValuesBuffers::Fixed { values, value_size },
            validity: None,
            state: OutputState::default(),
            ancestors: Vec::new(),
        })
    }

    /// Drives `reader.read_dictionary` until all dictionary entries are decoded, resizing
    /// buffers on `OutputTooSmall` / `OffsetsTooSmall` / [`Stopped::OutputFull`].
    pub(crate) fn read_dictionary<'a, S: ChunkDataSource>(
        &mut self,
        reader: &mut ColumnReader,
        mut bytes: ChunkBytes<'a>,
        source: &'a S,
        codecs: &mut Codecs,
        column_index: u32,
    ) -> Result<(), ArrowError> {
        let mut last_missing = None;
        loop {
            let mut output = self.values.column_output(self.state, false)?;
            let progress = match reader.read_dictionary(bytes, codecs, &mut output) {
                Ok(progress) => progress,
                Err(ReadError::OutputTooSmall { needed, .. }) => {
                    let target = checked_buffer_len_u64(needed)?;
                    match &mut self.values {
                        ValuesBuffers::Fixed { values, .. }
                        | ValuesBuffers::Bitmap { values }
                        | ValuesBuffers::Variable { values, .. }
                        | ValuesBuffers::View { values, .. } => values.resize(target, 0),
                    }
                    continue;
                }
                Err(ReadError::OffsetsTooSmall { needed, .. }) => {
                    let target = checked_buffer_len_u64(needed)?;
                    match &mut self.values {
                        ValuesBuffers::Variable { offsets, .. } => offsets.resize(target, 0),
                        ValuesBuffers::View { views, .. } => views.resize(target, 0),
                        ValuesBuffers::Fixed { .. } | ValuesBuffers::Bitmap { .. } => {}
                    }
                    continue;
                }
                Err(err) => return Err(err.into()),
            };
            self.state = output.state();

            match progress.stopped() {
                Stopped::Done | Stopped::ChunkEnd => break,
                Stopped::OutputFull { buffer, needed } => self.grow(buffer, needed)?,
                Stopped::MissingBytes { start, end } => {
                    bytes =
                        resolve_missing_bytes(source, column_index, start, end, &mut last_missing)?;
                }
            }
        }
        Ok(())
    }

    /// Drives `reader.read` (or `reader.read_selected` / `reader.read_selected_indexed`)
    /// until `window` completes or the chunk ends, growing buffers on [`Stopped::OutputFull`].
    pub(crate) fn read_window<S: ChunkDataSource>(
        &mut self,
        input: LeafInput<'_, S>,
        codecs: &mut Codecs,
        parquet_schema: &ParquetSchema,
        plan: &LeafPlan,
        window: BatchWindow<'_>,
    ) -> Result<(), ArrowError> {
        let LeafInput {
            reader,
            chunk,
            mut bytes,
            source,
            offset_index,
        } = input;
        let is_flat = chunk.repetition_level_max() == 0;
        let mut selection_offset = 0_u32;
        let mut last_missing = None;
        loop {
            let Some((flat_read_step, partial_fixed_read)) = (if window.selection.is_none() {
                self.next_flat_read_step(is_flat, window.batch_rows)?
            } else {
                Some((0, false))
            }) else {
                continue;
            };

            let mut ancestor_outputs =
                build_ancestor_outputs(&plan.ancestors, &mut self.ancestors, parquet_schema)?;

            let mut output = self
                .values
                .column_output(self.state, true)?
                .with_ancestors(&mut ancestor_outputs);
            if let Some(ref mut validity) = self.validity {
                output = output.with_validity(validity.as_slice_mut());
            }

            let stopped = if let Some(sel) = window.selection {
                let Some(rem) = sel.slice(selection_offset, sel.row_count() - selection_offset)
                else {
                    break;
                };
                if rem.is_empty() {
                    Stopped::Done
                } else {
                    let progress = if let Some((oi, rg_rows)) = offset_index {
                        reader.read_selected_indexed(
                            bytes,
                            codecs,
                            oi,
                            rg_rows,
                            rem,
                            &mut output,
                        )?
                    } else {
                        reader.read_selected(bytes, codecs, rem, &mut output)?
                    };
                    selection_offset += progress.rows_consumed();
                    progress.stopped().unwrap_or(Stopped::Done)
                }
            } else if flat_read_step == 0 {
                Stopped::Done
            } else {
                let progress = reader.read(bytes, codecs, &mut output, flat_read_step)?;
                progress.stopped()
            };

            self.state = output.state();
            if !ancestor_outputs.is_empty() {
                let next_states: Vec<AncestorState> = ancestor_outputs
                    .into_iter()
                    .map(|out| out.state())
                    .collect();
                for (slot, state) in self.ancestors.iter_mut().zip(next_states) {
                    slot.state = state;
                }
            }

            match stopped {
                Stopped::Done
                    if partial_fixed_read && self.state.row_count() < window.batch_rows =>
                {
                    self.grow_fixed_for_batch(window.batch_rows)?;
                }
                Stopped::Done | Stopped::ChunkEnd => break,
                Stopped::OutputFull { buffer, needed } => {
                    self.grow_with_source(buffer, needed, Some((source, plan.column_index)))?;
                }
                Stopped::MissingBytes { start, end } => {
                    bytes = resolve_missing_bytes(
                        source,
                        plan.column_index,
                        start,
                        end,
                        &mut last_missing,
                    )?;
                }
            }
        }
        self.flush_borrowed_page_buffers(source, plan.column_index)?;
        Ok(())
    }

    /// Resolves any pending [`ViewBuffer`]s pushed during a read step into Arrow
    /// [`Buffer`]s in `self.view_buffers`, using zero-copy [`Bytes::slice`] for stored
    /// uncompressed pages when `source` supports it.
    fn flush_borrowed_page_buffers<S: ChunkDataSource>(
        &mut self,
        source: &S,
        column_index: u32,
    ) -> Result<(), ArrowError> {
        let ValuesBuffers::View {
            buffers,
            borrowed_page_buffers,
            ..
        } = &mut self.values
        else {
            return Ok(());
        };
        flush_view_page_buffers(borrowed_page_buffers, buffers, source, column_index)
    }

    /// Consumes `self` (for a fixed-width layout such as dictionary codes) and returns
    /// `(raw_values_buf, slot_count, row_count, nulls, decoded_ancestors)`.
    ///
    /// When `arrow_nullable` is `false` (for example, a required child field inside an
    /// optional `Struct`), the validity buffer required by `parkay` is discarded so the
    /// Arrow child array carries no `NullBuffer`.
    fn take_nulls(
        &mut self,
        arrow_nullable: bool,
        slot_count: usize,
        null_count: usize,
    ) -> Option<NullBuffer> {
        if arrow_nullable {
            self.validity.take().and_then(|mut buf| {
                buf.truncate(slot_count.div_ceil(8));
                unchecked::null_buffer(Buffer::from(buf), slot_count, null_count)
            })
        } else {
            None
        }
    }

    pub(crate) fn into_raw_fixed(
        mut self,
        arrow_nullable: bool,
        ancestor_plans: &[AncestorPlan],
    ) -> (
        MutableBuffer,
        usize,
        usize,
        Option<NullBuffer>,
        Vec<(usize, DecodedAncestor)>,
    ) {
        let slot_count = self.state.slot_count() as usize;
        let row_count = self.state.row_count() as usize;
        let null_count = self.state.null_count() as usize;
        let nulls = self.take_nulls(arrow_nullable, slot_count, null_count);
        let ValuesBuffers::Fixed {
            mut values,
            value_size,
        } = self.values
        else {
            unreachable!("into_raw_fixed called on non-fixed LeafBuffers");
        };
        values.truncate(slot_count * value_size as usize);
        let ancestors = finalize_ancestors(ancestor_plans, self.ancestors);
        (values, slot_count, row_count, nulls, ancestors)
    }

    /// Computes the next flat `ColumnReader::read` row step, capping non-repeated
    /// fixed-width batches whose initial buffer was capped at [`FIXED_INIT_BYTES_MAX`]
    /// so corrupt chunks fail on page 0 without committing huge memory upfront.
    ///
    /// Returns `Ok(None)` when the buffer was grown to make room and the caller should
    /// retry the loop, or `Ok(Some((step_rows, partial_fixed_read)))`.
    fn next_flat_read_step(
        &mut self,
        is_flat: bool,
        batch_rows: u32,
    ) -> Result<Option<(u32, bool)>, ArrowError> {
        let remaining = batch_rows.saturating_sub(self.state.row_count());
        if remaining > 0
            && is_flat
            && let ValuesBuffers::Fixed { values, value_size } = &self.values
        {
            let stride = (*value_size as usize).max(1);
            let room = (values.len() / stride).saturating_sub(self.state.slot_count() as usize);
            let room_u32 = u32::try_from(room).unwrap_or(u32::MAX);
            if room_u32 == 0 {
                self.grow_fixed_for_batch(batch_rows)?;
                return Ok(None);
            }
            if room_u32 < remaining {
                return Ok(Some((room_u32, true)));
            }
        }
        Ok(Some((remaining, false)))
    }

    /// Progressively doubles a fixed-width values buffer up to `batch_rows * value_size`
    /// (bounded by [`MAX_LEAF_BUFFER_BYTES`]).
    fn grow_fixed_for_batch(&mut self, batch_rows: u32) -> Result<(), ArrowError> {
        let ValuesBuffers::Fixed { values, value_size } = &mut self.values else {
            return Ok(());
        };
        let stride = (*value_size as usize).max(1);
        let batch_max = checked_byte_len(batch_rows as usize, stride)?;
        let next_slots = (self.state.slot_count() as usize)
            .checked_add(1)
            .ok_or(ArrowError::Read(ReadError::OffsetsBeyondLimit))?;
        let min_next = checked_byte_len(next_slots, stride)?;
        let target = values.len().saturating_mul(2).max(min_next).min(batch_max);
        if target <= values.len() {
            return Err(ArrowError::Read(ReadError::OffsetsBeyondLimit));
        }
        values.resize(target, 0);
        Ok(())
    }

    /// Grows (or freezes, for `BinaryLayout::View` data buffers) the buffer that hit
    /// [`Stopped::OutputFull`].
    fn grow(&mut self, buffer: OutputBuffer, needed: u32) -> Result<(), ArrowError> {
        self.grow_with_source::<&[u8]>(buffer, needed, None)
    }

    fn grow_with_source<S: ChunkDataSource>(
        &mut self,
        buffer: OutputBuffer,
        needed: u32,
        source: Option<(&S, u32)>,
    ) -> Result<(), ArrowError> {
        let extra = needed as usize;
        match buffer {
            OutputBuffer::Values => match &mut self.values {
                ValuesBuffers::View {
                    values,
                    buffers,
                    buffer_index,
                    borrowed_page_buffers,
                    copied_var_bytes,
                    ..
                } => {
                    let used = usize::try_from(self.state.values_size()).unwrap_or(0);
                    if used > 0 {
                        // Zero-copy multi-buffer streaming: freeze the filled buffer into
                        // its reserved slot, flush any borrowed page buffers so their
                        // indices stay stable, and reserve a fresh slot for the new buffer.
                        // Grow progressively up to 2 MiB so modest batches don't zero-fill 2 MiB.
                        let next_cap = values
                            .len()
                            .saturating_mul(2)
                            .min(VIEW_DATA_BUFFER_BYTES)
                            .max(extra);
                        let mut frozen =
                            std::mem::replace(values, MutableBuffer::from_len_zeroed(next_cap));
                        frozen.truncate(used);
                        *copied_var_bytes = copied_var_bytes.saturating_add(used);
                        buffers[*buffer_index as usize] = Buffer::from(frozen);
                        if let Some((src, col_idx)) = source {
                            flush_view_page_buffers(borrowed_page_buffers, buffers, src, col_idx)?;
                        } else {
                            debug_assert!(borrowed_page_buffers.is_empty());
                        }
                        *buffer_index = u32::try_from(buffers.len())
                            .map_err(|_err| ArrowError::Read(ReadError::OffsetsBeyondLimit))?;
                        buffers.push(Buffer::from(&[][..]));
                        self.state = self.state.with_values_size(0);
                    } else {
                        let grown = grown_capacity(values.len(), extra)
                            .max(VIEW_DATA_MIN_BYTES)
                            .min(VIEW_DATA_BUFFER_BYTES.max(extra));
                        values.resize(grown, 0);
                    }
                }
                ValuesBuffers::Variable {
                    values,
                    large: false,
                    ..
                } => {
                    grow_variable_32(values, self.state.values_size(), extra, i32::MAX as usize)?;
                }
                ValuesBuffers::Variable {
                    values,
                    large: true,
                    ..
                } => {
                    let grown = if extra > VARIABLE_GROW_STEP_MAX {
                        values
                            .len()
                            .saturating_mul(2)
                            .max(VARIABLE_DATA_INIT_BYTES)
                            .min(isize::MAX as usize)
                    } else {
                        checked_grown_capacity(values.len(), extra, isize::MAX as usize)?
                    };
                    if grown <= values.len() {
                        return Err(ArrowError::Read(ReadError::OffsetsBeyondLimit));
                    }
                    values.resize(grown, 0);
                }
                ValuesBuffers::Fixed { values, .. } | ValuesBuffers::Bitmap { values } => {
                    let grown = checked_grown_capacity(values.len(), extra, MAX_LEAF_BUFFER_BYTES)?;
                    values.resize(grown, 0);
                }
            },
            OutputBuffer::Offsets => match &mut self.values {
                ValuesBuffers::Variable { offsets, .. } => {
                    let grown =
                        checked_grown_capacity(offsets.len(), extra, MAX_LEAF_BUFFER_BYTES)?;
                    offsets.resize(grown, 0);
                }
                ValuesBuffers::View { views, .. } => {
                    let grown = checked_grown_capacity(views.len(), extra, MAX_LEAF_BUFFER_BYTES)?;
                    views.resize(grown, 0);
                }
                ValuesBuffers::Fixed { .. } | ValuesBuffers::Bitmap { .. } => {}
            },
            OutputBuffer::Validity => {
                if let Some(ref mut validity) = self.validity {
                    let grown =
                        checked_grown_capacity(validity.len(), extra, MAX_LEAF_BUFFER_BYTES)?;
                    validity.resize(grown, 0);
                }
            }
            OutputBuffer::Ancestor { index } => {
                if let Some(slot) = self.ancestors.get_mut(index as usize) {
                    let grown =
                        checked_grown_capacity(slot.buffer.len(), extra, MAX_LEAF_BUFFER_BYTES)?;
                    slot.buffer.resize(grown, 0);
                }
            }
        }
        Ok(())
    }

    /// Finalizes `self` into the Arrow [`ArrayRef`] plus any decoded ancestor buffers.
    ///
    /// When `arrow_nullable` is `false` (for example, a required child inside an optional
    /// `Struct`), any validity bitmap required by `parkay` is omitted from the returned
    /// Arrow child array so it satisfies Arrow's non-nullability invariant.
    pub(crate) fn finish(
        self,
        data_type: &DataType,
        conversion: LeafConversion,
        arrow_nullable: bool,
        ancestor_plans: &[AncestorPlan],
    ) -> Result<DecodedLeaf, ArrowError> {
        self.finish_with_scratch(data_type, conversion, arrow_nullable, ancestor_plans, None)
    }

    fn finish_with_scratch(
        mut self,
        data_type: &DataType,
        conversion: LeafConversion,
        arrow_nullable: bool,
        ancestor_plans: &[AncestorPlan],
        return_scratch: Option<&mut Option<MutableBuffer>>,
    ) -> Result<DecodedLeaf, ArrowError> {
        let slot_count = self.state.slot_count() as usize;
        let row_count = self.state.row_count() as usize;
        let null_count = self.state.null_count() as usize;
        let values_written = usize::try_from(self.state.values_size()).unwrap_or(0);
        let total_var_bytes = match &self.values {
            ValuesBuffers::View {
                copied_var_bytes,
                buffers,
                ..
            } => {
                let copied = copied_var_bytes.saturating_add(values_written);
                // When a non-zero-copy `View` batch wrote only inline (`<= 12` B) strings,
                // `copied == 0` and no borrowed page buffers were attached (`buffers.len() == 1`).
                // Keep a 16 KiB scratch hint so the next batch decodes in full delta length
                // blocks without rolling back or dropping into 1-string-at-a-time decoding.
                if copied == 0 && buffers.len() == 1 {
                    VIEW_DATA_INLINE_SCRATCH_BYTES
                } else {
                    copied
                }
            }
            _ => values_written,
        };

        let nulls = self.take_nulls(arrow_nullable, slot_count, null_count);

        let array = if *data_type == DataType::Null {
            Arc::new(NullArray::new(slot_count))
        } else {
            match self.values {
                ValuesBuffers::View {
                    mut values,
                    mut views,
                    mut buffers,
                    buffer_index,
                    borrowed_page_buffers,
                    ..
                } => {
                    if values_written > 0 {
                        values.truncate(values_written);
                        buffers[buffer_index as usize] = Buffer::from(values);
                    }
                    debug_assert!(borrowed_page_buffers.is_empty());
                    if values_written == 0 && buffers.len() == 1 {
                        buffers.clear();
                    }
                    views.truncate(slot_count * 16);
                    wrap_view_buffers(data_type, Buffer::from(views), buffers, slot_count, nulls)?
                }
                ValuesBuffers::Variable {
                    mut values,
                    mut offsets,
                    large,
                } => {
                    values.truncate(values_written);
                    let off_width = if large { 8 } else { 4 };
                    offsets.truncate((slot_count + 1) * off_width);
                    wrap_variable_buffers(
                        data_type,
                        Buffer::from(values),
                        Buffer::from(offsets),
                        slot_count,
                        nulls,
                    )?
                }
                ValuesBuffers::Fixed {
                    mut values,
                    value_size,
                } => {
                    let converted = if conversion.allocates_output()
                        && let Some(slot) = return_scratch
                    {
                        let buf =
                            apply_borrowed_conversion(values.as_slice(), slot_count, conversion);
                        *slot = Some(values);
                        buf
                    } else {
                        values.truncate(slot_count * value_size as usize);
                        apply_conversion(values, slot_count, conversion)
                    };
                    wrap_fixed_buffer(data_type, converted, slot_count, nulls)?
                }
                ValuesBuffers::Bitmap { mut values } => {
                    values.truncate(slot_count.div_ceil(8));
                    wrap_bitmap_buffer(data_type, Buffer::from(values), slot_count, nulls)?
                }
            }
        };

        let ancestors = finalize_ancestors(ancestor_plans, self.ancestors);

        Ok(DecodedLeaf {
            array,
            row_count,
            ancestors,
            var_bytes_written: total_var_bytes,
        })
    }
}

fn flush_view_page_buffers<S: ChunkDataSource>(
    borrowed_page_buffers: &mut Vec<ViewBuffer>,
    buffers: &mut Vec<Buffer>,
    source: &S,
    column_index: u32,
) -> Result<(), ArrowError> {
    for vb in borrowed_page_buffers.drain(..) {
        let buf = match vb {
            ViewBuffer::Owned(owned) => Buffer::from(bytes::Bytes::from_owner(owned)),
            ViewBuffer::Stored { len: 0, .. } => Buffer::from(&[][..]),
            ViewBuffer::Stored { offset, len } => {
                let size = len as usize;
                if let Some(owned) = source.chunk_bytes_owned_at(column_index, offset, size) {
                    Buffer::from(owned)
                } else if let Some(slice) = source
                    .chunk_bytes_at(column_index, offset)
                    .and_then(|chunk| chunk.slice(offset, size))
                {
                    Buffer::from_slice_ref(slice)
                } else {
                    return Err(ArrowError::MissingBytes {
                        column: column_index,
                        start: offset,
                        end: offset.saturating_add(u64::from(len)),
                    });
                }
            }
        };
        buffers.push(buf);
    }
    Ok(())
}

fn build_ancestor_outputs<'a>(
    plans: &[AncestorPlan],
    slots: &'a mut [AncestorSlot],
    parquet_schema: &ParquetSchema,
) -> Result<Vec<AncestorOutput<'a>>, ArrowError> {
    plans
        .iter()
        .zip(slots.iter_mut())
        .map(|(anc_plan, slot)| {
            let Some(node) = parquet_schema.node(anc_plan.node_index) else {
                panic!("ancestor node index {} out of bounds", anc_plan.node_index);
            };
            let slice = slot.buffer.as_slice_mut();
            let out = match anc_plan.kind {
                AncestorPlanKind::Validity => AncestorOutput::validity(node, slice),
                AncestorPlanKind::Offsets32 => AncestorOutput::offsets(node, slice)?,
                AncestorPlanKind::Offsets64 => AncestorOutput::large_offsets(node, slice)?,
            };
            Ok(out.with_state(slot.state))
        })
        .collect()
}

fn finalize_ancestors(
    ancestor_plans: &[AncestorPlan],
    ancestors: Vec<AncestorSlot>,
) -> Vec<(usize, DecodedAncestor)> {
    ancestor_plans
        .iter()
        .zip(ancestors)
        .map(|(plan, mut slot)| {
            let slots = slot.state.slot_count() as usize;
            let byte_len = match plan.kind {
                AncestorPlanKind::Validity => slots.div_ceil(8),
                AncestorPlanKind::Offsets32 => (slots + 1) * 4,
                AncestorPlanKind::Offsets64 => (slots + 1) * 8,
            };
            slot.buffer.truncate(byte_len);
            (
                plan.ancestor_id,
                DecodedAncestor {
                    buffer: Buffer::from(slot.buffer),
                    slot_count: slots,
                    null_count: slot.state.null_count() as usize,
                    kind: plan.kind,
                },
            )
        })
        .collect()
}

fn checked_byte_len(slots: usize, stride: usize) -> Result<usize, ArrowError> {
    let bytes = slots
        .checked_mul(stride)
        .ok_or(ArrowError::Read(ReadError::OffsetsBeyondLimit))?;
    if bytes > MAX_LEAF_BUFFER_BYTES {
        return Err(ArrowError::Read(ReadError::OffsetsBeyondLimit));
    }
    Ok(bytes)
}

fn checked_offsets_byte_len(slots: usize, offset_width: usize) -> Result<usize, ArrowError> {
    let count = slots
        .checked_add(1)
        .ok_or(ArrowError::Read(ReadError::OffsetsBeyondLimit))?;
    checked_byte_len(count, offset_width)
}

fn checked_buffer_len_u64(needed: u64) -> Result<usize, ArrowError> {
    let target =
        usize::try_from(needed).map_err(|_err| ArrowError::Read(ReadError::OffsetsBeyondLimit))?;
    if target > MAX_LEAF_BUFFER_BYTES {
        return Err(ArrowError::Read(ReadError::OffsetsBeyondLimit));
    }
    Ok(target)
}

fn grown_capacity(current: usize, extra: usize) -> usize {
    let needed = current.saturating_add(extra.max(1));
    needed.max(current.saturating_mul(2))
}

fn checked_grown_capacity(current: usize, extra: usize, limit: usize) -> Result<usize, ArrowError> {
    let min_needed = current
        .checked_add(extra.max(1))
        .ok_or(ArrowError::Read(ReadError::OffsetsBeyondLimit))?;
    if min_needed > limit {
        return Err(ArrowError::Read(ReadError::OffsetsBeyondLimit));
    }
    Ok(min_needed.max(current.saturating_mul(2)).min(limit))
}

/// Grows a 32-bit variable-width values buffer toward `limit` (`i32::MAX`), failing with
/// [`ReadError::OffsetsBeyondLimit`] only once the buffer or written byte count has
/// already reached `limit` and the reader still reports `OutputFull`.
///
/// `Stopped::OutputFull { needed }` is a conservative upper bound over all unread entries
/// remaining in the current page (not just the current batch), so `values_size + needed >
/// limit` must not fail while `values` still has room to grow toward `limit`.
fn grow_variable_32(
    values: &mut MutableBuffer,
    values_size: u64,
    extra: usize,
    limit: usize,
) -> Result<(), ArrowError> {
    if values.len() >= limit || values_size >= limit as u64 {
        return Err(ArrowError::Read(ReadError::OffsetsBeyondLimit));
    }
    let grown = if extra > VARIABLE_GROW_STEP_MAX {
        values
            .len()
            .saturating_mul(2)
            .max(VARIABLE_DATA_INIT_BYTES)
            .min(limit)
    } else {
        grown_capacity(values.len(), extra).min(limit)
    };
    debug_assert!(grown > values.len());
    values.resize(grown, 0);
    Ok(())
}

/// Decodes up to `batch_rows` rows from `reader` into a zero-copy Arrow [`DecodedLeaf`].
///
/// When `selection` is `Some`, uses [`ColumnReader::read_selected`] (compacting only the
/// selected rows into output buffers). Otherwise uses [`ColumnReader::read`].
pub(crate) fn decode_leaf_batch<S: ChunkDataSource>(
    input: LeafInput<'_, S>,
    codecs: &mut Codecs,
    parquet_schema: &ParquetSchema,
    plan: &LeafPlan,
    window: BatchWindow<'_>,
    convert_scratch: &mut Option<MutableBuffer>,
) -> Result<DecodedLeaf, ArrowError> {
    decode_leaf_batch_with_nulls(
        input,
        codecs,
        parquet_schema,
        plan,
        window,
        convert_scratch,
        plan.nullable,
    )
}

/// Decodes one leaf batch while explicitly controlling whether the leaf's validity bitmap
/// is preserved on the returned array (`keep_nulls`).
///
/// Used by dictionary fallback decoding to keep masked ancestor nulls during value
/// deduplication so null struct rows do not synthesize phantom `""`/`0` dictionary entries.
pub(crate) fn decode_leaf_batch_with_nulls<S: ChunkDataSource>(
    input: LeafInput<'_, S>,
    codecs: &mut Codecs,
    parquet_schema: &ParquetSchema,
    plan: &LeafPlan,
    window: BatchWindow<'_>,
    convert_scratch: &mut Option<MutableBuffer>,
    keep_nulls: bool,
) -> Result<DecodedLeaf, ArrowError> {
    let BatchWindow {
        batch_rows,
        selection,
        sizing: _,
    } = window;
    let layout = input.chunk.values_layout(plan.read_options);

    // Fast path for flat `DataType::Null` with no ancestors: skip values directly unless
    // a sparse `OffsetIndex` selection is active (in which case `read_selected_indexed`
    // must jump over unfetched pages instead of scanning them sequentially).
    if plan.conversion == LeafConversion::NullOnly
        && plan.ancestors.is_empty()
        && input.chunk.repetition_level_max() == 0
        && !(input.offset_index.is_some() && selection.is_some())
    {
        let expected_consumed = selection.map_or(batch_rows, |sel| sel.row_count());
        let mut remaining = expected_consumed;
        let mut bytes = input.bytes;
        let mut last_missing = None;
        while remaining > 0 {
            let progress = input.reader.skip(bytes, codecs, remaining)?;
            remaining -= progress.row_count();
            match progress.stopped() {
                Stopped::MissingBytes { start, end } => {
                    bytes = resolve_missing_bytes(
                        input.source,
                        plan.column_index,
                        start,
                        end,
                        &mut last_missing,
                    )?;
                }
                _ => break,
            }
        }
        let consumed = expected_consumed - remaining;
        if consumed != expected_consumed {
            return Err(ArrowError::IncompatibleSchema {
                field: format!("column {}", plan.column_index),
                arrow_type: DataType::Null,
                reason: format!(
                    "chunk ended early after {consumed} rows (expected {expected_consumed})"
                ),
            });
        }
        let rows = selection.map_or(consumed as usize, |sel| sel.selected_count() as usize);
        return Ok(DecodedLeaf {
            array: Arc::new(NullArray::new(rows)),
            row_count: rows,
            ancestors: Vec::new(),
            var_bytes_written: 0,
        });
    }

    let reused =
        if plan.conversion.allocates_output() && matches!(layout, ValuesLayout::Fixed { .. }) {
            convert_scratch.take()
        } else {
            None
        };
    let mut bufs = LeafBuffers::allocate_with_scratch(
        layout,
        input.chunk.is_leaf_nullable(),
        window.initial_sizing(),
        &plan.ancestors,
        reused,
    )?;
    bufs.read_window(input, codecs, parquet_schema, plan, window)?;

    bufs.finish_with_scratch(
        plan.value_type(),
        plan.conversion,
        keep_nulls,
        &plan.ancestors,
        Some(convert_scratch),
    )
}

fn wrap_bitmap_buffer(
    data_type: &DataType,
    buffer: Buffer,
    slot_count: usize,
    nulls: Option<NullBuffer>,
) -> Result<ArrayRef, ArrowError> {
    if *data_type != DataType::Boolean {
        return Err(ArrowError::UnsupportedType {
            field: String::new(),
            reason: format!("bitmap layout cannot construct Arrow {data_type}"),
        });
    }
    let bools = BooleanBuffer::new(buffer, 0, slot_count);
    Ok(unchecked::into_ref(BooleanArray::new(bools, nulls)))
}

fn wrap_variable_buffers(
    data_type: &DataType,
    values: Buffer,
    offsets_buf: Buffer,
    slot_count: usize,
    nulls: Option<NullBuffer>,
) -> Result<ArrayRef, ArrowError> {
    match data_type {
        DataType::Utf8 => {
            let offs = unchecked::offset_buffer::<i32>(offsets_buf, slot_count, values.len());
            Ok(unchecked::into_ref(unchecked::byte_array::<Utf8Type>(
                offs, values, nulls,
            )))
        }
        DataType::LargeUtf8 => {
            let offs = unchecked::offset_buffer::<i64>(offsets_buf, slot_count, values.len());
            Ok(unchecked::into_ref(unchecked::byte_array::<LargeUtf8Type>(
                offs, values, nulls,
            )))
        }
        DataType::Binary => {
            let offs = unchecked::offset_buffer::<i32>(offsets_buf, slot_count, values.len());
            Ok(unchecked::into_ref(unchecked::byte_array::<BinaryType>(
                offs, values, nulls,
            )))
        }
        DataType::LargeBinary => {
            let offs = unchecked::offset_buffer::<i64>(offsets_buf, slot_count, values.len());
            Ok(unchecked::into_ref(
                unchecked::byte_array::<LargeBinaryType>(offs, values, nulls),
            ))
        }
        _ => Err(ArrowError::UnsupportedType {
            field: String::new(),
            reason: format!("variable layout cannot construct Arrow {data_type}"),
        }),
    }
}

fn wrap_view_buffers(
    data_type: &DataType,
    views_buf: Buffer,
    data_buffers: Vec<Buffer>,
    slot_count: usize,
    nulls: Option<NullBuffer>,
) -> Result<ArrayRef, ArrowError> {
    let views = ScalarBuffer::<u128>::new(views_buf, 0, slot_count);
    match data_type {
        DataType::Utf8View => Ok(unchecked::into_ref(unchecked::byte_view_array::<
            StringViewType,
        >(views, data_buffers, nulls))),
        DataType::BinaryView => Ok(unchecked::into_ref(unchecked::byte_view_array::<
            BinaryViewType,
        >(views, data_buffers, nulls))),
        _ => Err(ArrowError::UnsupportedType {
            field: String::new(),
            reason: format!("view layout cannot construct Arrow {data_type}"),
        }),
    }
}

fn wrap_primitive<T: ArrowPrimitiveType>(
    buffer: Buffer,
    slot_count: usize,
    nulls: Option<NullBuffer>,
) -> PrimitiveArray<T> {
    let scalar = ScalarBuffer::<T::Native>::new(buffer, 0, slot_count);
    PrimitiveArray::<T>::new(scalar, nulls)
}

fn wrap_fixed_buffer(
    data_type: &DataType,
    buffer: Buffer,
    slot_count: usize,
    nulls: Option<NullBuffer>,
) -> Result<ArrayRef, ArrowError> {
    macro_rules! prim {
        ($ty:ty) => {
            Ok(unchecked::into_ref(wrap_primitive::<$ty>(
                buffer, slot_count, nulls,
            )))
        };
    }
    macro_rules! ts {
        ($ty:ty, $tz:expr) => {
            Ok(unchecked::into_ref(
                wrap_primitive::<$ty>(buffer, slot_count, nulls).with_timezone_opt($tz.clone()),
            ))
        };
    }
    macro_rules! dec {
        ($ty:ty, $p:expr, $s:expr) => {
            Ok(unchecked::into_ref(
                wrap_primitive::<$ty>(buffer, slot_count, nulls)
                    .with_precision_and_scale(*$p, *$s)?,
            ))
        };
    }
    match data_type {
        DataType::Null => Ok(Arc::new(NullArray::new(slot_count))),
        DataType::Int8 => prim!(Int8Type),
        DataType::Int16 => prim!(Int16Type),
        DataType::Int32 => prim!(Int32Type),
        DataType::Int64 => prim!(Int64Type),
        DataType::UInt8 => prim!(UInt8Type),
        DataType::UInt16 => prim!(UInt16Type),
        DataType::UInt32 => prim!(UInt32Type),
        DataType::UInt64 => prim!(UInt64Type),
        DataType::Float16 => prim!(Float16Type),
        DataType::Float32 => prim!(Float32Type),
        DataType::Float64 => prim!(Float64Type),
        DataType::Date32 => prim!(Date32Type),
        DataType::Date64 => prim!(Date64Type),
        DataType::Time32(TimeUnit::Second) => prim!(Time32SecondType),
        DataType::Time32(TimeUnit::Millisecond) => prim!(Time32MillisecondType),
        DataType::Time64(TimeUnit::Microsecond) => prim!(Time64MicrosecondType),
        DataType::Time64(TimeUnit::Nanosecond) => prim!(Time64NanosecondType),
        DataType::Timestamp(TimeUnit::Second, tz) => ts!(TimestampSecondType, tz),
        DataType::Timestamp(TimeUnit::Millisecond, tz) => ts!(TimestampMillisecondType, tz),
        DataType::Timestamp(TimeUnit::Microsecond, tz) => ts!(TimestampMicrosecondType, tz),
        DataType::Timestamp(TimeUnit::Nanosecond, tz) => ts!(TimestampNanosecondType, tz),
        DataType::Duration(TimeUnit::Second) => prim!(DurationSecondType),
        DataType::Duration(TimeUnit::Millisecond) => prim!(DurationMillisecondType),
        DataType::Duration(TimeUnit::Microsecond) => prim!(DurationMicrosecondType),
        DataType::Duration(TimeUnit::Nanosecond) => prim!(DurationNanosecondType),
        DataType::Interval(IntervalUnit::YearMonth) => prim!(IntervalYearMonthType),
        DataType::Interval(IntervalUnit::DayTime) => prim!(IntervalDayTimeType),
        DataType::Interval(IntervalUnit::MonthDayNano) => prim!(IntervalMonthDayNanoType),
        DataType::Decimal32(p, s) => dec!(Decimal32Type, p, s),
        DataType::Decimal64(p, s) => dec!(Decimal64Type, p, s),
        DataType::Decimal128(p, s) => dec!(Decimal128Type, p, s),
        DataType::Decimal256(p, s) => dec!(Decimal256Type, p, s),
        DataType::FixedSizeBinary(size) => Ok(unchecked::into_ref(FixedSizeBinaryArray::try_new(
            *size, buffer, nulls,
        )?)),
        _ => Err(ArrowError::UnsupportedType {
            field: String::new(),
            reason: format!("fixed layout cannot construct Arrow {data_type}"),
        }),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn allocate_rejects_unbounded_fixed_width_buffers() {
        // Bug #5b: FLBA(1 GiB) with 8192 rows (8 TiB) or 1 row (1 GiB) must fail
        // immediately without OOMing.
        let err_many = LeafBuffers::allocate(
            ValuesLayout::Fixed {
                value_size: 1_073_741_824,
            },
            false,
            BatchSizing::for_rows(8192),
            &[],
        );
        assert!(matches!(
            err_many,
            Err(ArrowError::Read(ReadError::OffsetsBeyondLimit))
        ));

        let err_one = LeafBuffers::allocate(
            ValuesLayout::Fixed {
                value_size: 1_073_741_824,
            },
            false,
            BatchSizing::for_rows(1),
            &[],
        );
        assert!(matches!(
            err_one,
            Err(ArrowError::Read(ReadError::OffsetsBeyondLimit))
        ));

        // 1 MiB * 4096 = 4 GiB > i32::MAX must also return Err instead of allocating 4 GiB.
        let err_overflow = LeafBuffers::allocate(
            ValuesLayout::Fixed {
                value_size: 1_048_576,
            },
            false,
            BatchSizing::for_rows(4096),
            &[],
        );
        assert!(matches!(
            err_overflow,
            Err(ArrowError::Read(ReadError::OffsetsBeyondLimit))
        ));
    }

    #[test]
    fn allocate_caps_initial_fixed_width_buffer_for_progressive_growth() {
        // 1 MiB * 100 = 100 MiB <= i32::MAX is valid, but initial allocation is capped at
        // FIXED_INIT_BYTES_MAX (16 MiB) so corrupt chunks fail on page 0 without committing
        // 100 MiB upfront.
        let bufs = LeafBuffers::allocate(
            ValuesLayout::Fixed {
                value_size: 1_048_576,
            },
            false,
            BatchSizing::for_rows(100),
            &[],
        )
        .unwrap();
        let ValuesBuffers::Fixed { values, .. } = bufs.values else {
            panic!("expected fixed values buffer");
        };
        assert_eq!(values.len(), FIXED_INIT_BYTES_MAX);
    }

    #[test]
    fn allocate_dictionary_starts_empty_for_wide_fixed_width() {
        // Bug #5b: wide FLBA dictionary must allocate 0 bytes before read_dictionary parses
        // and validates the dictionary header against Limits::page_size_max.
        let bufs = LeafBuffers::allocate_dictionary(ValuesLayout::Fixed {
            value_size: 1_073_741_824,
        })
        .unwrap();
        let ValuesBuffers::Fixed { values, .. } = bufs.values else {
            panic!("expected fixed values buffer");
        };
        assert_eq!(values.len(), 0);

        // Normal narrow fixed-width dictionaries keep their 256-entry fast path.
        let narrow =
            LeafBuffers::allocate_dictionary(ValuesLayout::Fixed { value_size: 8 }).unwrap();
        let ValuesBuffers::Fixed {
            values: narrow_values,
            ..
        } = narrow.values
        else {
            panic!("expected fixed values buffer");
        };
        assert_eq!(narrow_values.len(), 256 * 8);
    }

    #[test]
    fn grow_variable_32_does_not_fail_prematurely_on_conservative_needed_hint() {
        // Bug #27: a page-wide `needed = i32::MAX` hint while `values.len() = 1_000` and
        // `values_size = 500` must grow the buffer instead of failing with
        // `OffsetsBeyondLimit`.
        let mut bufs = LeafBuffers {
            values: ValuesBuffers::Variable {
                values: MutableBuffer::from_len_zeroed(1_000),
                offsets: MutableBuffer::from_len_zeroed(16),
                large: false,
            },
            validity: None,
            state: OutputState::default().with_values_size(500),
            ancestors: Vec::new(),
        };
        bufs.grow_with_source::<&[u8]>(OutputBuffer::Values, i32::MAX.cast_unsigned(), None)
            .unwrap();
        let ValuesBuffers::Variable { values, .. } = &bufs.values else {
            panic!("expected variable values buffer");
        };
        assert!(values.len() > 1_000);
        i32::try_from(values.len()).unwrap();
    }

    #[test]
    fn grow_variable_32_errors_only_at_ceiling() {
        // Simulate a small 32-bit offset ceiling (2_000 bytes) to verify both growing right
        // up to the ceiling and returning `OffsetsBeyondLimit` once the ceiling is hit.
        let mut buf = MutableBuffer::from_len_zeroed(1_000);
        grow_variable_32(&mut buf, 500, 10_000, 2_000).unwrap();
        assert_eq!(buf.len(), 2_000);

        // Now `buf.len() == limit`: another OutputFull must fail with OffsetsBeyondLimit.
        let err = grow_variable_32(&mut buf, 500, 10, 2_000);
        assert!(matches!(
            err,
            Err(ArrowError::Read(ReadError::OffsetsBeyondLimit))
        ));

        // If `values_size` itself has reached the ceiling, must also fail.
        let mut small = MutableBuffer::from_len_zeroed(1_000);
        let err_written = grow_variable_32(&mut small, 2_000, 10, 2_000);
        assert!(matches!(
            err_written,
            Err(ArrowError::Read(ReadError::OffsetsBeyondLimit))
        ));
    }

    #[test]
    fn allocate_view_enforces_min_floor_and_init_cap() {
        // Zero `var_bytes` hint must still allocate at least `VIEW_DATA_MIN_BYTES` so
        // `decode_byte_view_slots` never falls into its `< 12`-byte 1-string-at-a-time loop.
        let floor_bufs = LeafBuffers::allocate(
            ValuesLayout::View,
            false,
            BatchSizing {
                slots: 8192,
                var_bytes: 0,
            },
            &[],
        )
        .unwrap();
        let ValuesBuffers::View {
            values: floor_values,
            ..
        } = floor_bufs.values
        else {
            panic!("expected view values buffer");
        };
        assert_eq!(floor_values.len(), VIEW_DATA_MIN_BYTES);

        // Cold first batch starts at `VARIABLE_DATA_INIT_BYTES` (64 KiB).
        let cold_bufs =
            LeafBuffers::allocate(ValuesLayout::View, false, BatchSizing::for_rows(8192), &[])
                .unwrap();
        let ValuesBuffers::View {
            values: cold_values,
            ..
        } = cold_bufs.values
        else {
            panic!("expected view values buffer");
        };
        assert_eq!(cold_values.len(), VARIABLE_DATA_INIT_BYTES);

        // Adaptive hint larger than `VIEW_DATA_INIT_BYTES_MAX` is capped at 512 KiB so
        // upfront zero-filling does not evict L2 before out-of-line data is written.
        let capped_bufs = LeafBuffers::allocate(
            ValuesLayout::View,
            false,
            BatchSizing {
                slots: 8192,
                var_bytes: 4 * 1024 * 1024,
            },
            &[],
        )
        .unwrap();
        let ValuesBuffers::View {
            values: capped_values,
            ..
        } = capped_bufs.values
        else {
            panic!("expected view values buffer");
        };
        assert_eq!(capped_values.len(), VIEW_DATA_INIT_BYTES_MAX);
    }
}
