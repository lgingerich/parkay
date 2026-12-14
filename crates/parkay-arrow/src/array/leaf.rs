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

/// Mutable Arrow buffers accumulated across `OutputFull` resumes for a single leaf batch.
pub(crate) struct LeafBuffers {
    layout: ValuesLayout,
    values: MutableBuffer,
    offsets: Option<MutableBuffer>,
    validity: Option<MutableBuffer>,
    view_buffers: Vec<Buffer>,
    view_buffer_index: u32,
    borrowed_page_buffers: Vec<ViewBuffer>,
    /// Cumulative copied bytes frozen into `view_buffers` (excluding zero-copy borrowed
    /// page buffers) so adaptive batch sizing does not over-allocate on zero-copy reads.
    copied_var_bytes: usize,
    state: OutputState,
    ancestor_bufs: Vec<MutableBuffer>,
    ancestor_states: Vec<AncestorState>,
}

impl LeafBuffers {
    /// Allocates initial 64-byte-aligned `MutableBuffer`s sized for `sizing`, reusing
    /// `reused_values` when provided for a fixed-width converting leaf so steady-state
    /// batches neither allocate nor zero-fill the temporary decode buffer.
    pub(crate) fn allocate_with_scratch(
        layout: ValuesLayout,
        nullable: bool,
        sizing: BatchSizing,
        ancestors: &[AncestorPlan],
        reused_values: Option<MutableBuffer>,
    ) -> Self {
        let initial_slots = sizing.slots.max(1);
        let var_cap = sizing.var_bytes.max(4096);
        let (values, offsets) = match layout {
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
                (buf, None)
            }
            ValuesLayout::Bitmap => (
                MutableBuffer::from_len_zeroed(initial_slots.div_ceil(8)),
                None,
            ),
            ValuesLayout::Variable => (
                MutableBuffer::from_len_zeroed(var_cap),
                Some(MutableBuffer::from_len_zeroed((initial_slots + 1) * 4)),
            ),
            ValuesLayout::LargeVariable => (
                MutableBuffer::from_len_zeroed(var_cap),
                Some(MutableBuffer::from_len_zeroed((initial_slots + 1) * 8)),
            ),
            ValuesLayout::View => {
                let view_values = if sizing.var_bytes == 0 {
                    MutableBuffer::new(0)
                } else {
                    MutableBuffer::from_len_zeroed(var_cap.min(VIEW_DATA_BUFFER_BYTES))
                };
                (
                    view_values,
                    Some(MutableBuffer::from_len_zeroed(initial_slots * 16)),
                )
            }
            _ => (MutableBuffer::from_len_zeroed(0), None),
        };
        let validity = nullable.then(|| MutableBuffer::from_len_zeroed(initial_slots.div_ceil(8)));
        let ancestor_bufs = ancestors
            .iter()
            .map(|anc| {
                let cap = match anc.kind {
                    AncestorPlanKind::Validity => initial_slots.div_ceil(8),
                    AncestorPlanKind::Offsets32 => (initial_slots + 1) * 4,
                    AncestorPlanKind::Offsets64 => (initial_slots + 1) * 8,
                };
                MutableBuffer::from_len_zeroed(cap)
            })
            .collect();
        let ancestor_states = vec![AncestorState::default(); ancestors.len()];
        let view_buffers = if matches!(layout, ValuesLayout::View) {
            vec![Buffer::from(&[][..])]
        } else {
            Vec::new()
        };
        Self {
            layout,
            values,
            offsets,
            validity,
            view_buffers,
            view_buffer_index: 0,
            borrowed_page_buffers: Vec::new(),
            copied_var_bytes: 0,
            state: OutputState::default(),
            ancestor_bufs,
            ancestor_states,
        }
    }

    /// Allocates initial 64-byte-aligned `MutableBuffer`s sized for `sizing`.
    pub(crate) fn allocate(
        layout: ValuesLayout,
        nullable: bool,
        sizing: BatchSizing,
        ancestors: &[AncestorPlan],
    ) -> Self {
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
            let mut output = ColumnOutput::new(self.values.as_slice_mut())
                .with_view_buffer_index(self.view_buffer_index)
                .with_state(self.state);
            if let Some(ref mut offsets) = self.offsets {
                output = match self.layout {
                    ValuesLayout::View => output.with_views(offsets.as_slice_mut()),
                    _ => output.with_offsets(offsets.as_slice_mut()),
                };
            }
            let progress = match reader.read_dictionary(bytes, codecs, &mut output) {
                Ok(progress) => progress,
                Err(ReadError::OutputTooSmall { needed, .. }) => {
                    let target = usize::try_from(needed)
                        .map_err(|_err| ArrowError::Read(ReadError::OffsetsBeyondLimit))?;
                    self.values.resize(target, 0);
                    continue;
                }
                Err(ReadError::OffsetsTooSmall { needed, .. }) => {
                    let target = usize::try_from(needed)
                        .map_err(|_err| ArrowError::Read(ReadError::OffsetsBeyondLimit))?;
                    if let Some(ref mut offsets) = self.offsets {
                        offsets.resize(target, 0);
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
                .zip(self.ancestor_bufs.iter_mut())
                .zip(self.ancestor_states.iter())
                .map(|((anc_plan, buf), &anc_state)| {
                    let Some(node) = parquet_schema.node(anc_plan.node_index) else {
                        panic!("ancestor node index {} out of bounds", anc_plan.node_index);
                    };
                    let slice = buf.as_slice_mut();
                    let out = match anc_plan.kind {
                        AncestorPlanKind::Validity => AncestorOutput::validity(node, slice),
                        AncestorPlanKind::Offsets32 => AncestorOutput::offsets(node, slice),
                        AncestorPlanKind::Offsets64 => AncestorOutput::large_offsets(node, slice),
                    };
                    out.with_state(anc_state)
                })
                .collect();

            let mut output = ColumnOutput::new(self.values.as_slice_mut())
                .with_ancestors(&mut ancestor_outputs)
                .with_view_buffer_index(self.view_buffer_index)
                .with_state(self.state);
            if matches!(self.layout, ValuesLayout::View) {
                let base_index = u32::try_from(self.view_buffers.len())
                    .map_err(|_err| ArrowError::Read(ReadError::OffsetsBeyondLimit))?;
                output = output.with_view_page_buffers(&mut self.borrowed_page_buffers, base_index);
            }
            if let Some(ref mut offsets) = self.offsets {
                output = match self.layout {
                    ValuesLayout::View => output.with_views(offsets.as_slice_mut()),
                    _ => output.with_offsets(offsets.as_slice_mut()),
                };
            }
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
            for (saved, out) in self.ancestor_states.iter_mut().zip(ancestor_outputs) {
                *saved = out.state();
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
        for vb in self.borrowed_page_buffers.drain(..) {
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
            self.view_buffers.push(buf);
        }
        Ok(())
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
        let value_size = match self.layout {
            ValuesLayout::Fixed { value_size } => value_size as usize,
            _ => 1,
        };
        self.values.truncate(slot_count * value_size);
        let nulls = self.take_nulls(arrow_nullable, slot_count, null_count);
        let ancestors =
            finalize_ancestors(ancestor_plans, self.ancestor_bufs, self.ancestor_states);
        (self.values, slot_count, row_count, nulls, ancestors)
    }

    /// Grows (or freezes, for `BinaryLayout::View` data buffers) the buffer that hit
    /// [`Stopped::OutputFull`].
    pub(crate) fn grow(&mut self, buffer: OutputBuffer, needed: u32) -> Result<(), ArrowError> {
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
            OutputBuffer::Values => {
                if matches!(self.layout, ValuesLayout::View) {
                    let used = usize::try_from(self.state.values_size()).unwrap_or(0);
                    if used > 0 {
                        // Zero-copy multi-buffer streaming: freeze the filled buffer into
                        // its reserved slot, flush any borrowed page buffers so their
                        // indices stay stable, and reserve a fresh slot for the new buffer.
                        // Grow progressively up to 2 MiB so modest batches don't zero-fill 2 MiB.
                        let next_cap = self
                            .values
                            .len()
                            .saturating_mul(2)
                            .min(VIEW_DATA_BUFFER_BYTES)
                            .max(extra);
                        let mut frozen = std::mem::replace(
                            &mut self.values,
                            MutableBuffer::from_len_zeroed(next_cap),
                        );
                        frozen.truncate(used);
                        self.copied_var_bytes = self.copied_var_bytes.saturating_add(used);
                        self.view_buffers[self.view_buffer_index as usize] = Buffer::from(frozen);
                        if let Some((src, col_idx)) = source {
                            self.flush_borrowed_page_buffers(src, col_idx)?;
                        } else {
                            debug_assert!(self.borrowed_page_buffers.is_empty());
                        }
                        self.view_buffer_index = u32::try_from(self.view_buffers.len())
                            .map_err(|_err| ArrowError::Read(ReadError::OffsetsBeyondLimit))?;
                        self.view_buffers.push(Buffer::from(&[][..]));
                        self.state = self.state.with_values_size(0);
                        return Ok(());
                    }
                    let grown = grown_capacity(self.values.len(), extra)
                        .max(4096)
                        .min(VIEW_DATA_BUFFER_BYTES.max(extra));
                    self.values.resize(grown, 0);
                    return Ok(());
                }
                if matches!(self.layout, ValuesLayout::Variable) {
                    let total = self.state.values_size().saturating_add(u64::from(needed));
                    if total > i32::MAX as u64 {
                        return Err(ArrowError::Read(ReadError::OffsetsBeyondLimit));
                    }
                    let grown = grown_capacity(self.values.len(), extra).min(i32::MAX as usize);
                    self.values.resize(grown, 0);
                    return Ok(());
                }
                let grown = grown_capacity(self.values.len(), extra);
                self.values.resize(grown, 0);
            }
            OutputBuffer::Offsets => {
                if let Some(ref mut offsets) = self.offsets {
                    let grown = grown_capacity(offsets.len(), extra);
                    offsets.resize(grown, 0);
                }
            }
            OutputBuffer::Validity => {
                if let Some(ref mut validity) = self.validity {
                    let grown = grown_capacity(validity.len(), extra);
                    validity.resize(grown, 0);
                }
            }
            OutputBuffer::Ancestor { index } => {
                if let Some(buf) = self.ancestor_bufs.get_mut(index as usize) {
                    let grown = grown_capacity(buf.len(), extra);
                    buf.resize(grown, 0);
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

    pub(crate) fn finish_with_scratch(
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
        let total_var_bytes = self.copied_var_bytes.saturating_add(values_written);

        let nulls = self.take_nulls(arrow_nullable, slot_count, null_count);

        let array = if *data_type == DataType::Null {
            Arc::new(NullArray::new(slot_count))
        } else {
            match self.layout {
                ValuesLayout::View => {
                    if values_written > 0 {
                        self.values.truncate(values_written);
                        self.view_buffers[self.view_buffer_index as usize] =
                            Buffer::from(self.values);
                    }
                    debug_assert!(self.borrowed_page_buffers.is_empty());
                    if values_written == 0 && self.view_buffers.len() == 1 {
                        self.view_buffers.clear();
                    }
                    let mut views_buf = self
                        .offsets
                        .unwrap_or_else(|| MutableBuffer::from_len_zeroed(0));
                    views_buf.truncate(slot_count * 16);
                    wrap_view_buffers(
                        data_type,
                        Buffer::from(views_buf),
                        self.view_buffers,
                        slot_count,
                        nulls,
                    )?
                }
                ValuesLayout::Variable | ValuesLayout::LargeVariable => {
                    self.values.truncate(values_written);
                    let mut offs_buf = self
                        .offsets
                        .unwrap_or_else(|| MutableBuffer::from_len_zeroed(0));
                    let off_width = if matches!(self.layout, ValuesLayout::LargeVariable) {
                        8
                    } else {
                        4
                    };
                    offs_buf.truncate((slot_count + 1) * off_width);
                    wrap_variable_buffers(
                        data_type,
                        Buffer::from(self.values),
                        Buffer::from(offs_buf),
                        slot_count,
                        nulls,
                    )?
                }
                ValuesLayout::Fixed { value_size } => {
                    let converted = if conversion.allocates_output()
                        && let Some(slot) = return_scratch
                    {
                        let buf = apply_borrowed_conversion(
                            self.values.as_slice(),
                            slot_count,
                            conversion,
                        );
                        *slot = Some(self.values);
                        buf
                    } else {
                        self.values.truncate(slot_count * value_size as usize);
                        apply_conversion(self.values, slot_count, conversion)
                    };
                    wrap_fixed_buffer(data_type, converted, slot_count, nulls)?
                }
                ValuesLayout::Bitmap => {
                    self.values.truncate(slot_count.div_ceil(8));
                    wrap_bitmap_buffer(data_type, Buffer::from(self.values), slot_count, nulls)?
                }
                other => {
                    return Err(ArrowError::UnsupportedType {
                        field: String::new(),
                        reason: format!("unsupported parkay values layout {other:?}"),
                    });
                }
            }
        };

        let ancestors =
            finalize_ancestors(ancestor_plans, self.ancestor_bufs, self.ancestor_states);

        Ok(DecodedLeaf {
            array,
            row_count,
            ancestors,
            var_bytes_written: total_var_bytes,
        })
    }
}

fn finalize_ancestors(
    ancestor_plans: &[AncestorPlan],
    ancestor_bufs: Vec<MutableBuffer>,
    ancestor_states: Vec<AncestorState>,
) -> Vec<(usize, DecodedAncestor)> {
    ancestor_plans
        .iter()
        .zip(ancestor_bufs)
        .zip(ancestor_states)
        .map(|((plan, mut buf), state)| {
            let slots = state.slot_count() as usize;
            let byte_len = match plan.kind {
                AncestorPlanKind::Validity => slots.div_ceil(8),
                AncestorPlanKind::Offsets32 => (slots + 1) * 4,
                AncestorPlanKind::Offsets64 => (slots + 1) * 8,
            };
            buf.truncate(byte_len);
            (
                plan.ancestor_id,
                DecodedAncestor {
                    buffer: Buffer::from(buf),
                    slot_count: slots,
                    null_count: state.null_count() as usize,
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
    );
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
    match data_type {
        DataType::Null => Ok(Arc::new(NullArray::new(slot_count))),
        DataType::Int8 => Ok(unchecked::into_ref(wrap_primitive::<Int8Type>(
            buffer, slot_count, nulls,
        ))),
        DataType::Int16 => Ok(unchecked::into_ref(wrap_primitive::<Int16Type>(
            buffer, slot_count, nulls,
        ))),
        DataType::Int32 => Ok(unchecked::into_ref(wrap_primitive::<Int32Type>(
            buffer, slot_count, nulls,
        ))),
        DataType::Int64 => Ok(unchecked::into_ref(wrap_primitive::<Int64Type>(
            buffer, slot_count, nulls,
        ))),
        DataType::UInt8 => Ok(unchecked::into_ref(wrap_primitive::<UInt8Type>(
            buffer, slot_count, nulls,
        ))),
        DataType::UInt16 => Ok(unchecked::into_ref(wrap_primitive::<UInt16Type>(
            buffer, slot_count, nulls,
        ))),
        DataType::UInt32 => Ok(unchecked::into_ref(wrap_primitive::<UInt32Type>(
            buffer, slot_count, nulls,
        ))),
        DataType::UInt64 => Ok(unchecked::into_ref(wrap_primitive::<UInt64Type>(
            buffer, slot_count, nulls,
        ))),
        DataType::Float16 => Ok(unchecked::into_ref(wrap_primitive::<Float16Type>(
            buffer, slot_count, nulls,
        ))),
        DataType::Float32 => Ok(unchecked::into_ref(wrap_primitive::<Float32Type>(
            buffer, slot_count, nulls,
        ))),
        DataType::Float64 => Ok(unchecked::into_ref(wrap_primitive::<Float64Type>(
            buffer, slot_count, nulls,
        ))),
        DataType::Date32 => Ok(unchecked::into_ref(wrap_primitive::<Date32Type>(
            buffer, slot_count, nulls,
        ))),
        DataType::Date64 => Ok(unchecked::into_ref(wrap_primitive::<Date64Type>(
            buffer, slot_count, nulls,
        ))),
        DataType::FixedSizeBinary(size) => Ok(unchecked::into_ref(FixedSizeBinaryArray::try_new(
            *size, buffer, nulls,
        )?)),
        other => wrap_temporal_or_decimal(other, buffer, slot_count, nulls),
    }
}

fn wrap_temporal_or_decimal(
    data_type: &DataType,
    buffer: Buffer,
    slot_count: usize,
    nulls: Option<NullBuffer>,
) -> Result<ArrayRef, ArrowError> {
    match data_type {
        DataType::Time32(TimeUnit::Second) => {
            Ok(unchecked::into_ref(wrap_primitive::<Time32SecondType>(
                buffer, slot_count, nulls,
            )))
        }
        DataType::Time32(TimeUnit::Millisecond) => {
            Ok(unchecked::into_ref(
                wrap_primitive::<Time32MillisecondType>(buffer, slot_count, nulls),
            ))
        }
        DataType::Time64(TimeUnit::Microsecond) => {
            Ok(unchecked::into_ref(
                wrap_primitive::<Time64MicrosecondType>(buffer, slot_count, nulls),
            ))
        }
        DataType::Time64(TimeUnit::Nanosecond) => {
            Ok(unchecked::into_ref(wrap_primitive::<Time64NanosecondType>(
                buffer, slot_count, nulls,
            )))
        }
        DataType::Timestamp(TimeUnit::Second, tz) => Ok(unchecked::into_ref(
            wrap_primitive::<TimestampSecondType>(buffer, slot_count, nulls)
                .with_timezone_opt(tz.clone()),
        )),
        DataType::Timestamp(TimeUnit::Millisecond, tz) => Ok(unchecked::into_ref(
            wrap_primitive::<TimestampMillisecondType>(buffer, slot_count, nulls)
                .with_timezone_opt(tz.clone()),
        )),
        DataType::Timestamp(TimeUnit::Microsecond, tz) => Ok(unchecked::into_ref(
            wrap_primitive::<TimestampMicrosecondType>(buffer, slot_count, nulls)
                .with_timezone_opt(tz.clone()),
        )),
        DataType::Timestamp(TimeUnit::Nanosecond, tz) => Ok(unchecked::into_ref(
            wrap_primitive::<TimestampNanosecondType>(buffer, slot_count, nulls)
                .with_timezone_opt(tz.clone()),
        )),
        DataType::Duration(TimeUnit::Second) => {
            Ok(unchecked::into_ref(wrap_primitive::<DurationSecondType>(
                buffer, slot_count, nulls,
            )))
        }
        DataType::Duration(TimeUnit::Millisecond) => {
            Ok(unchecked::into_ref(
                wrap_primitive::<DurationMillisecondType>(buffer, slot_count, nulls),
            ))
        }
        DataType::Duration(TimeUnit::Microsecond) => {
            Ok(unchecked::into_ref(
                wrap_primitive::<DurationMicrosecondType>(buffer, slot_count, nulls),
            ))
        }
        DataType::Duration(TimeUnit::Nanosecond) => {
            Ok(unchecked::into_ref(
                wrap_primitive::<DurationNanosecondType>(buffer, slot_count, nulls),
            ))
        }
        DataType::Interval(IntervalUnit::YearMonth) => {
            Ok(unchecked::into_ref(
                wrap_primitive::<IntervalYearMonthType>(buffer, slot_count, nulls),
            ))
        }
        DataType::Interval(IntervalUnit::DayTime) => {
            Ok(unchecked::into_ref(wrap_primitive::<IntervalDayTimeType>(
                buffer, slot_count, nulls,
            )))
        }
        DataType::Interval(IntervalUnit::MonthDayNano) => {
            Ok(unchecked::into_ref(wrap_primitive::<
                IntervalMonthDayNanoType,
            >(buffer, slot_count, nulls)))
        }
        DataType::Decimal32(p, s) => Ok(unchecked::into_ref(
            wrap_primitive::<Decimal32Type>(buffer, slot_count, nulls)
                .with_precision_and_scale(*p, *s)?,
        )),
        DataType::Decimal64(p, s) => Ok(unchecked::into_ref(
            wrap_primitive::<Decimal64Type>(buffer, slot_count, nulls)
                .with_precision_and_scale(*p, *s)?,
        )),
        DataType::Decimal128(p, s) => Ok(unchecked::into_ref(
            wrap_primitive::<Decimal128Type>(buffer, slot_count, nulls)
                .with_precision_and_scale(*p, *s)?,
        )),
        DataType::Decimal256(p, s) => Ok(unchecked::into_ref(
            wrap_primitive::<Decimal256Type>(buffer, slot_count, nulls)
                .with_precision_and_scale(*p, *s)?,
        )),
        _ => Err(ArrowError::UnsupportedType {
            field: String::new(),
            reason: format!("fixed layout cannot construct Arrow {data_type}"),
        }),
    }
}
