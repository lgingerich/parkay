//! Page-level predicate evaluation for [`ActivePage`]: definition-level nullness
//! (`ActivePage::eval_nullness`) and unified encoding-native pushdown
//! (`ActivePage::eval_encoded`).
//!
//! All encoding-specific pushdown lives on [`ValuesState::eval_predicate`] inside
//! `column/page/values/`; this module owns only page-body resolution, definition-level
//! traversal, incoming-selection block skipping, and dense-to-row validity scattering.

use super::header::PageFormat;
use super::values::{ValuesBuffers, ValuesPage, ValuesState};
use super::{ActivePage, PageState, ReaderBuffers};
use crate::encoding::delta_binary_packed::DeltaCompareOp;
use crate::encoding::{NumericCompareOp, ScalarCompareOp, ValueWidth};
use crate::errors::{PageError, PageReadError, ReadError};
use crate::page::{V2LevelsSizes, frame_v2_body};
use crate::primitives::{BitMaskSlice, Bits, BitsMut, compact_bits, spread_bits};
use crate::read::column::chunk::ChunkPlan;
use crate::read::column::layout::SlotValidity;
use crate::read::column::levels::{LevelsTarget, PageLevels};
use crate::read::column::output::{ChunkBytes, Stopped};
use crate::read::column::predicate::{BytesPredicate, InScratch, PreparedPredicate};
use crate::read::column::selection::RowSelectionMut;

/// Rows processed per nullable predicate-evaluation block (1,024 rows = 128 bytes,
/// two cache lines — matching ALP's 1,024-element vector size and 8×
/// `DELTA_BINARY_PACKED` 128-element miniblocks).
const NULLABLE_FILTER_BLOCK_ROWS: u32 = 1_024;

/// Stack bitmask buffer size in bytes for [`NULLABLE_FILTER_BLOCK_ROWS`].
const NULLABLE_FILTER_BLOCK_BYTES: usize = (NULLABLE_FILTER_BLOCK_ROWS as usize).div_ceil(8);

const _: () = assert!(NULLABLE_FILTER_BLOCK_BYTES * 8 == NULLABLE_FILTER_BLOCK_ROWS as usize);

/// Validity classification for one [`NULLABLE_FILTER_BLOCK_ROWS`]-row nullable block,
/// decoupled from the mutable borrow of `validity_buf`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum BlockValidity {
    AllValid,
    AllNull,
    Mixed { valid_count: u32 },
}

/// Outcome of applying `IsNull` / `IsNotNull` against a page's [`PageLevels`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum NullnessOutcome {
    /// The page was uniformly `AllValid` or `AllNull`: `levels` was not advanced.
    Uniform,
    /// Mixed levels were decoded and advanced through `selection.row_count()` rows,
    /// passing `values_passed` non-null values.
    Mixed { values_passed: u32 },
}

/// Resolved, typed encoded-pushdown filter for one data page (does not borrow
/// `ReaderStorage`).
#[derive(Debug, Clone, Copy)]
pub(in crate::read::column) enum EncodedFilter<'a> {
    /// Dictionary-encoded page matching a single dictionary code (`index == code`).
    DictionarySingleCode { code: u32 },
    /// Dictionary-encoded page matching `FilterContext::dict_match_bits`.
    DictionaryBitset,
    /// `RLE` `BOOLEAN` page matching `value == target`.
    RleBoolean(bool),
    /// `ALP` `FLOAT` page evaluated against a single-precision comparison operator.
    AlpFloat {
        op: ScalarCompareOp<f32>,
        total_order: bool,
    },
    /// `ALP` `DOUBLE` page evaluated against a double-precision comparison operator.
    AlpDouble {
        op: ScalarCompareOp<f64>,
        total_order: bool,
    },
    /// Unconverted fixed-width `PLAIN` page evaluated directly on raw page bytes.
    PlainFixed(ValueWidth),
    /// `PLAIN` `BOOLEAN` page matching `bit == target`.
    PlainBits(bool),
    /// `PLAIN` or delta byte-array page evaluated directly on borrowed slices.
    Bytes(BytesPredicate<'a>),
    /// `DELTA_BINARY_PACKED` `INT32`/`UINT_32`/`INT64`/`UINT_64` page evaluated directly on
    /// miniblocks.
    Delta(DeltaCompareOp),
    /// `BYTE_STREAM_SPLIT` `FLOAT`/`DOUBLE`/`INT32`/`UINT_32`/`INT64`/`UINT_64` page
    /// evaluated directly on MSB-first byte planes.
    ByteStreamSplit(NumericCompareOp),
}

/// Shared filter plan and read-only scratch references handed to [`ActivePage::eval_encoded`].
#[derive(Clone, Copy)]
pub(in crate::read::column) struct FilterContext<'a> {
    pub(in crate::read::column) filter: EncodedFilter<'a>,
    pub(in crate::read::column) dict_match_bits: &'a [u64],
    pub(in crate::read::column) predicate: &'a PreparedPredicate<'a>,
    pub(in crate::read::column) in_scratch: &'a InScratch,
    #[cfg(feature = "frse")]
    pub(in crate::read::column) frse_in_needles: &'a [&'a [u8]],
}

/// Page-invariant encoded evaluator bundled across nullable blocks.
struct EncodedEval<'a, 'b> {
    values: &'a mut ValuesState,
    page: ValuesPage<'a>,
    buffers: &'a mut ValuesBuffers<'b>,
    context: FilterContext<'a>,
}

impl EncodedEval<'_, '_> {
    #[inline]
    fn eval(&mut self, selection: &mut RowSelectionMut<'_>) -> Result<(), PageReadError> {
        self.values
            .eval_predicate(self.page, self.buffers, self.context, selection)
    }

    #[inline]
    fn skip(&mut self, value_count: u32) -> Result<(), PageReadError> {
        self.values.skip(
            self.page.bytes,
            value_count,
            self.page.stored_form,
            self.page.entry_count,
            self.buffers.delta_byte_array,
        )
    }
}

impl ActivePage {
    /// Byte offset in the file of this page's header, for error reporting.
    pub(in crate::read::column) const fn page_offset(&self) -> u64 {
        self.pending.body.page_offset
    }

    /// Evaluates `IsNull` (`is_null == true`) or `IsNotNull` (`is_null == false`) over
    /// `selection.row_count()` (`<= entries_left`) rows of this page using only its
    /// definition levels, without decoding values.
    ///
    /// For an unprepared, unencrypted V2 page consumed through its end
    /// (`row_count == entries_left`), reads only the uncompressed definition levels
    /// directly from stored `bytes` without verifying CRC, decompressing values, or
    /// touching `scratch` or `codecs`.
    pub(in crate::read::column) fn eval_nullness(
        &mut self,
        bytes: ChunkBytes<'_>,
        plan: ChunkPlan,
        buffers: &mut ReaderBuffers<'_>,
        is_null: bool,
        selection: &mut RowSelectionMut<'_>,
        _validity_buf: &mut [u8; 32],
    ) -> Result<Option<Stopped>, ReadError> {
        let row_count = selection.row_count();
        debug_assert!(row_count > 0 && row_count <= self.entry_count_left);
        let page_offset = self.pending.body.page_offset;
        let page_entry_count = self.entry_count;
        let remaining_after = self.entry_count_left - row_count;
        if remaining_after == 0
            && matches!(self.state, PageState::Pending)
            && !self.is_encrypted()
            && let PageFormat::V2(sizes) = self.pending.format
        {
            return self.eval_v2_nullness_only(bytes, sizes, plan, is_null, selection);
        }
        let (ready, body, _, values_buffers) =
            match self.resolve_body(bytes, plan, buffers, true)? {
                Ok(resolved) => resolved,
                Err(stop) => return Ok(Some(stop)),
            };
        match apply_nullness_levels(
            &mut ready.levels,
            body.definition_levels,
            page_offset,
            is_null,
            selection,
        )? {
            NullnessOutcome::Uniform => self.skip(row_count),
            NullnessOutcome::Mixed { values_passed } => {
                if remaining_after > 0 && values_passed > 0 {
                    ready
                        .values
                        .skip(
                            body.values,
                            values_passed,
                            plan.stored_form,
                            page_entry_count,
                            values_buffers.delta_byte_array,
                        )
                        .map_err(|source| ReadError::page(page_offset, source))?;
                }
                self.entry_count_left = remaining_after;
            }
        }
        Ok(None)
    }

    /// Evaluates `IsNull` / `IsNotNull` over the remaining rows of an unprepared,
    /// unencrypted V2 page directly from its uncompressed definition levels in stored
    /// `bytes`, without verifying CRC, decompressing values, or touching `scratch` or
    /// `codecs`.
    fn eval_v2_nullness_only(
        &mut self,
        bytes: ChunkBytes<'_>,
        sizes: V2LevelsSizes,
        plan: ChunkPlan,
        is_null: bool,
        selection: &mut RowSelectionMut<'_>,
    ) -> Result<Option<Stopped>, ReadError> {
        let page_offset = self.pending.body.page_offset;
        let layout = frame_v2_body(sizes, self.pending.uncompressed_size)
            .map_err(|source| ReadError::page(page_offset, PageReadError::from(source)))?;
        let levels_end = sizes.repetition_levels_size + sizes.definition_levels_size;
        if levels_end > self.pending.body.size {
            return Err(ReadError::page(
                page_offset,
                PageReadError::from(PageError::LevelsTruncated {
                    needed: u64::from(levels_end),
                    found: self.pending.body.size,
                }),
            ));
        }
        let body_offset = self.pending.body.offset;
        let Some(level_bytes) = bytes.from(body_offset).get(..levels_end as usize) else {
            return Ok(Some(Stopped::MissingBytes {
                start: body_offset,
                end: body_offset + u64::from(levels_end),
            }));
        };
        let def_bytes = layout.definition_levels(level_bytes);
        let mut levels = match self.pending.levels.definition() {
            Some(encoding) => PageLevels::classify(
                def_bytes,
                encoding,
                plan.definition_level_max,
                self.entry_count,
            )
            .map_err(|source| ReadError::page(page_offset, source))?,
            None => PageLevels::AllValid,
        };
        if self.skip_pending > 0 {
            levels
                .skip(def_bytes, self.skip_pending)
                .map_err(|source| ReadError::page(page_offset, source))?;
        }
        apply_nullness_levels(&mut levels, def_bytes, page_offset, is_null, selection)?;
        self.entry_count_left = 0;
        self.skip_pending = 0;
        Ok(None)
    }

    /// Resolves this page's body and evaluates `filter` directly on [`ValuesState`] over
    /// `selection.row_count()` (`<= entries_left`) rows, handling `AllNull`, `AllValid`,
    /// incoming-selection block skipping, and nullable validity compaction/scattering
    /// uniformly.
    pub(in crate::read::column) fn eval_encoded(
        &mut self,
        bytes: ChunkBytes<'_>,
        plan: ChunkPlan,
        buffers: &mut ReaderBuffers<'_>,
        context: FilterContext<'_>,
        selection: &mut RowSelectionMut<'_>,
        _validity_buf: &mut [u8; 32],
    ) -> Result<Option<Stopped>, ReadError> {
        let row_count = selection.row_count();
        debug_assert!(row_count > 0 && row_count <= self.entry_count_left);
        let page_offset = self.pending.body.page_offset;
        let page_entry_count = self.entry_count;
        let remaining_after = self.entry_count_left - row_count;
        let (ready, body, _, values_buffers) =
            match self.resolve_body(bytes, plan, buffers, true)? {
                Ok(resolved) => resolved,
                Err(stop) => return Ok(Some(stop)),
            };
        let values_page = ValuesPage {
            bytes: body.values,
            stored_form: plan.stored_form,
            entry_count: page_entry_count,
        };
        #[cfg(feature = "frse")]
        let mut frse_in_buf: Vec<&[u8]> = Vec::new();
        #[cfg(feature = "frse")]
        let context = if matches!(ready.values, ValuesState::Frse(_))
            && let EncodedFilter::Bytes(bytes_pred) = context.filter
        {
            bytes_pred.collect_frse_in_needles(&mut frse_in_buf);
            FilterContext {
                frse_in_needles: &frse_in_buf,
                ..context
            }
        } else {
            context
        };
        match ready.levels {
            PageLevels::AllNull { .. } => {
                selection.fill(false);
                self.skip(row_count);
                return Ok(None);
            }
            PageLevels::AllValid => {
                ready
                    .values
                    .eval_predicate(values_page, values_buffers, context, selection)
                    .map_err(|source| ReadError::page(page_offset, source))?;
            }
            PageLevels::Flat(_) | PageLevels::Nested { .. } | PageLevels::BitPackedMsb { .. } => {
                let mut eval = EncodedEval {
                    values: &mut ready.values,
                    page: values_page,
                    buffers: values_buffers,
                    context,
                };
                eval_nullable_blocks(
                    &mut ready.levels,
                    body.definition_levels,
                    page_offset,
                    &mut eval,
                    selection,
                )?;
            }
        }
        if remaining_after == 0 {
            ready
                .values
                .check_page_end(
                    plan.stored_form,
                    body.values,
                    page_entry_count,
                    values_buffers.delta_byte_array,
                )
                .map_err(|source| ReadError::page(page_offset, source))?;
        }
        self.entry_count_left = remaining_after;
        Ok(None)
    }
}

/// Evaluates a nullable page in [`NULLABLE_FILTER_BLOCK_ROWS`]-row blocks, skipping
/// all-zero incoming selection blocks and compacting/scattering selections through a
/// stack validity bitmap via Layer 1 bitmap primitives.
fn eval_nullable_blocks(
    levels: &mut PageLevels,
    def_levels: &[u8],
    page_offset: u64,
    eval: &mut EncodedEval<'_, '_>,
    selection: &mut RowSelectionMut<'_>,
) -> Result<(), ReadError> {
    for_each_nullable_block(
        levels,
        def_levels,
        page_offset,
        selection,
        |validity, validity_buf, block_sel| {
            let block_rows = block_sel.row_count();
            let selected = block_sel.selected_count();
            if selected == 0 {
                let valid_count = match validity {
                    BlockValidity::AllNull => 0,
                    BlockValidity::AllValid => block_rows,
                    BlockValidity::Mixed { valid_count } => valid_count,
                };
                if valid_count > 0 {
                    eval.skip(valid_count)?;
                }
                return Ok(());
            }
            match validity {
                BlockValidity::AllNull => {
                    block_sel.fill(false);
                    Ok(())
                }
                BlockValidity::AllValid => eval.eval(block_sel),
                BlockValidity::Mixed { valid_count } => eval_mixed_nullable_block(
                    eval,
                    validity_buf,
                    valid_count,
                    selected == block_rows,
                    block_sel,
                ),
            }
        },
    )
}

/// Evaluates one mixed nullable block (at most [`NULLABLE_FILTER_BLOCK_ROWS`] rows) via
/// dense compaction, encoding-native evaluation, and validity scattering.
fn eval_mixed_nullable_block(
    eval: &mut EncodedEval<'_, '_>,
    validity_buf: &[u8; NULLABLE_FILTER_BLOCK_BYTES],
    valid_count: u32,
    all_selected: bool,
    block_sel: &mut RowSelectionMut<'_>,
) -> Result<(), PageReadError> {
    let block_rows = block_sel.row_count();
    let mut dense_mask = if all_selected {
        [0xFF_u8; NULLABLE_FILTER_BLOCK_BYTES]
    } else {
        let mut mask = [0_u8; NULLABLE_FILTER_BLOCK_BYTES];
        let (written, selected_valid) = compact_bits(
            block_sel.bits(),
            Bits {
                bytes: validity_buf,
                bit_offset: 0,
            },
            BitsMut {
                bytes: &mut mask,
                bit_offset: 0,
            },
            block_rows,
        );
        debug_assert_eq!(written, valid_count);
        if selected_valid == 0 {
            // Every selected row in this block is null.
            block_sel.fill(false);
            eval.skip(valid_count)?;
            return Ok(());
        }
        mask
    };
    let mut dense_sel = RowSelectionMut::new(&mut dense_mask, valid_count).unwrap_or_else(|_| {
        unreachable!("valid_count <= NULLABLE_FILTER_BLOCK_ROWS fits in 128-byte stack buffer")
    });
    eval.eval(&mut dense_sel)?;
    let mut row_mask = [0_u8; NULLABLE_FILTER_BLOCK_BYTES];
    spread_bits(
        Bits {
            bytes: &dense_mask,
            bit_offset: 0,
        },
        BitMaskSlice {
            bytes: validity_buf,
            bit_offset: 0,
            ones_count: valid_count,
        },
        BitsMut {
            bytes: &mut row_mask,
            bit_offset: 0,
        },
        block_rows as usize,
    );
    block_sel.and_range(0, &row_mask, 0, block_rows);
    Ok(())
}

/// Walks `selection.row_count()` rows of a nullable page in
/// [`NULLABLE_FILTER_BLOCK_ROWS`]-row blocks, decoding definition levels from `levels`
/// and `def_levels` into a stack validity bitmap and invoking `on_block` with each
/// block's classified validity, validity bitmap, and sliced mutable selection.
#[inline]
fn for_each_nullable_block(
    levels: &mut PageLevels,
    def_levels: &[u8],
    page_offset: u64,
    selection: &mut RowSelectionMut<'_>,
    mut on_block: impl FnMut(
        BlockValidity,
        &mut [u8; NULLABLE_FILTER_BLOCK_BYTES],
        &mut RowSelectionMut<'_>,
    ) -> Result<(), PageReadError>,
) -> Result<(), ReadError> {
    let mut validity_buf = [0_u8; NULLABLE_FILTER_BLOCK_BYTES];
    let row_count = selection.row_count();
    let mut done = 0_u32;
    while done < row_count {
        let block = (row_count - done).min(NULLABLE_FILTER_BLOCK_ROWS);
        let mut target = LevelsTarget {
            leaf: Some(&mut validity_buf[..]),
            ancestors: &mut [],
        };
        let validity = match levels
            .decode(def_levels, &mut target, 0, block)
            .map_err(|source| ReadError::page(page_offset, source))?
        {
            SlotValidity::AllValid => BlockValidity::AllValid,
            SlotValidity::AllNull => BlockValidity::AllNull,
            SlotValidity::Mixed(mask) => BlockValidity::Mixed {
                valid_count: mask.ones_count,
            },
        };
        let Some(mut block_sel) = selection.slice_mut(done, block) else {
            debug_assert!(false, "block within selection bounds");
            break;
        };
        on_block(validity, &mut validity_buf, &mut block_sel)
            .map_err(|source| ReadError::page(page_offset, source))?;
        done += block;
    }
    Ok(())
}

/// Evaluates `IsNull` (`is_null == true`) or `IsNotNull` (`is_null == false`) against
/// `levels` and `def_levels` over `selection.row_count()` rows.
fn apply_nullness_levels(
    levels: &mut PageLevels,
    def_levels: &[u8],
    page_offset: u64,
    is_null: bool,
    selection: &mut RowSelectionMut<'_>,
) -> Result<NullnessOutcome, ReadError> {
    match *levels {
        PageLevels::AllValid => {
            if is_null {
                selection.fill(false);
            }
            Ok(NullnessOutcome::Uniform)
        }
        PageLevels::AllNull { .. } => {
            if !is_null {
                selection.fill(false);
            }
            Ok(NullnessOutcome::Uniform)
        }
        PageLevels::Flat(_) | PageLevels::Nested { .. } | PageLevels::BitPackedMsb { .. } => {
            let mut values_passed = 0_u32;
            for_each_nullable_block(
                levels,
                def_levels,
                page_offset,
                selection,
                |validity, validity_buf, block_sel| {
                    let block = block_sel.row_count();
                    match validity {
                        BlockValidity::AllValid => {
                            values_passed += block;
                            if is_null {
                                block_sel.fill(false);
                            }
                        }
                        BlockValidity::AllNull => {
                            if !is_null {
                                block_sel.fill(false);
                            }
                        }
                        BlockValidity::Mixed { valid_count } => {
                            values_passed += valid_count;
                            if is_null {
                                let byte_count = (block as usize).div_ceil(8);
                                for byte in &mut validity_buf[..byte_count] {
                                    *byte = !*byte;
                                }
                            }
                            block_sel.and_range(0, validity_buf, 0, block);
                        }
                    }
                    Ok(())
                },
            )?;
            Ok(NullnessOutcome::Mixed { values_passed })
        }
    }
}
