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
use parkay::column::{
    AncestorOutput, AncestorState, Chunk, ChunkBytes, Codecs, ColumnOutput, ColumnReader,
    OutputBuffer, OutputState, RowSelection, Stopped, ValuesLayout, ViewBuffer,
};
use parkay::errors::ReadError;
use parkay::metadata::Schema as ParquetSchema;
use parkay::pruning::OffsetIndex;

use super::convert::{apply_borrowed_conversion, apply_conversion};
use crate::ArrowError;
use crate::decoder::ChunkDataSource;
use crate::schema::{AncestorPlan, AncestorPlanKind, LeafConversion, LeafPlan};
use crate::unchecked;

/// Default initial byte capacity for variable-width data buffers (64 KiB).
const VARIABLE_DATA_INIT_BYTES: usize = 64 * 1024;

/// Default per-buffer target size for `BinaryLayout::View` multi-buffer streaming (2 MiB),
/// avoiding excessive buffer fan-out while still freezing full buffers zero-copy.
const VIEW_DATA_BUFFER_BYTES: usize = 2 * 1024 * 1024;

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
        let var_cap = sizing.var_bytes.max(4096);
        let values = match layout {
            ValuesLayout::Fixed { value_size } => {
                let needed = initial_slots * value_size as usize;
                let buf = match reused_values {
                    Some(mut scratch) => {
                        if scratch.len() < needed {
                            scratch.resize(needed, 0);
                        }
                        scratch
                    }
                    None => MutableBuffer::from_len_zeroed(needed),
                };
                ValuesBuffers::Fixed {
                    values: buf,
                    value_size,
                }
            }
            ValuesLayout::Bitmap => ValuesBuffers::Bitmap {
                values: MutableBuffer::from_len_zeroed(initial_slots.div_ceil(8)),
            },
            ValuesLayout::Variable => ValuesBuffers::Variable {
                values: MutableBuffer::from_len_zeroed(var_cap),
                offsets: MutableBuffer::from_len_zeroed((initial_slots + 1) * 4),
                large: false,
            },
            ValuesLayout::LargeVariable => ValuesBuffers::Variable {
                values: MutableBuffer::from_len_zeroed(var_cap),
                offsets: MutableBuffer::from_len_zeroed((initial_slots + 1) * 8),
                large: true,
            },
            ValuesLayout::View => {
                let view_values = if sizing.var_bytes == 0 {
                    MutableBuffer::new(0)
                } else {
                    MutableBuffer::from_len_zeroed(var_cap.min(VIEW_DATA_BUFFER_BYTES))
                };
                ValuesBuffers::View {
                    values: view_values,
                    views: MutableBuffer::from_len_zeroed(initial_slots * 16),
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
        let validity = nullable.then(|| MutableBuffer::from_len_zeroed(initial_slots.div_ceil(8)));
        let ancestors = ancestors
            .iter()
            .map(|anc| {
                let cap = match anc.kind {
                    AncestorPlanKind::Validity => initial_slots.div_ceil(8),
                    AncestorPlanKind::Offsets32 => (initial_slots + 1) * 4,
                    AncestorPlanKind::Offsets64 => (initial_slots + 1) * 8,
                };
                AncestorSlot {
                    buffer: MutableBuffer::from_len_zeroed(cap),
                    state: AncestorState::default(),
                }
            })
            .collect();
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
                    let target = usize::try_from(needed)
                        .map_err(|_err| ArrowError::Read(ReadError::OffsetsBeyondLimit))?;
                    match &mut self.values {
                        ValuesBuffers::Fixed { values, .. }
                        | ValuesBuffers::Bitmap { values }
                        | ValuesBuffers::Variable { values, .. }
                        | ValuesBuffers::View { values, .. } => values.resize(target, 0),
                    }
                    continue;
                }
                Err(ReadError::OffsetsTooSmall { needed, .. }) => {
                    let target = usize::try_from(needed)
                        .map_err(|_err| ArrowError::Read(ReadError::OffsetsBeyondLimit))?;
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
            mut bytes,
            source,
            offset_index,
            ..
        } = input;
        let mut selection_offset = 0_u32;
        let mut last_missing = None;
        loop {
            let mut ancestor_outputs: Vec<AncestorOutput<'_>> = plan
                .ancestors
                .iter()
                .zip(self.ancestors.iter_mut())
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
                .collect::<Result<Vec<_>, ArrowError>>()?;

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
            } else {
                let remaining = window.batch_rows.saturating_sub(self.state.row_count());
                if remaining == 0 {
                    Stopped::Done
                } else {
                    let progress = reader.read(bytes, codecs, &mut output, remaining)?;
                    progress.stopped()
                }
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
                            .max(4096)
                            .min(VIEW_DATA_BUFFER_BYTES.max(extra));
                        values.resize(grown, 0);
                    }
                }
                ValuesBuffers::Variable {
                    values,
                    large: false,
                    ..
                } => {
                    let total = self.state.values_size().saturating_add(u64::from(needed));
                    if total > i32::MAX as u64 {
                        return Err(ArrowError::Read(ReadError::OffsetsBeyondLimit));
                    }
                    let grown = grown_capacity(values.len(), extra).min(i32::MAX as usize);
                    values.resize(grown, 0);
                }
                ValuesBuffers::Variable {
                    values,
                    large: true,
                    ..
                }
                | ValuesBuffers::Fixed { values, .. }
                | ValuesBuffers::Bitmap { values } => {
                    let grown = grown_capacity(values.len(), extra);
                    values.resize(grown, 0);
                }
            },
            OutputBuffer::Offsets => match &mut self.values {
                ValuesBuffers::Variable { offsets, .. } => {
                    let grown = grown_capacity(offsets.len(), extra);
                    offsets.resize(grown, 0);
                }
                ValuesBuffers::View { views, .. } => {
                    let grown = grown_capacity(views.len(), extra);
                    views.resize(grown, 0);
                }
                ValuesBuffers::Fixed { .. } | ValuesBuffers::Bitmap { .. } => {}
            },
            OutputBuffer::Validity => {
                if let Some(ref mut validity) = self.validity {
                    let grown = grown_capacity(validity.len(), extra);
                    validity.resize(grown, 0);
                }
            }
            OutputBuffer::Ancestor { index } => {
                if let Some(slot) = self.ancestors.get_mut(index as usize) {
                    let grown = grown_capacity(slot.buffer.len(), extra);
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
        let copied_var_bytes = match &self.values {
            ValuesBuffers::View {
                copied_var_bytes, ..
            } => *copied_var_bytes,
            _ => 0,
        };
        let total_var_bytes = copied_var_bytes.saturating_add(values_written);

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

fn grown_capacity(current: usize, extra: usize) -> usize {
    let needed = current.saturating_add(extra.max(1));
    needed.max(current.saturating_mul(2))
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
    let BatchWindow {
        batch_rows,
        selection,
        sizing: _,
    } = window;
    let layout = input.chunk.values_layout_for(plan.read_options);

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
        plan.nullable,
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
