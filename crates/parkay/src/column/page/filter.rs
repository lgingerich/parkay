//! Page-level predicate evaluation for [`ActivePage`]: definition-level nullness
//! (`ActivePage::eval_nullness`) and unified encoding-native pushdown
//! (`ActivePage::eval_encoded`).
//!
//! All encoding-specific pushdown lives on [`ValuesState::eval_predicate`] inside
//! `column/page/values/`; this module owns only page-body resolution, definition-level
//! traversal, incoming-selection block skipping, and dense-to-row validity scattering.

use super::header::PageFormat;
use super::values::{ValuesBuffers, ValuesState};
use super::{ActivePage, PageState, ReaderBuffers};
use crate::column::chunk::ChunkPlan;
use crate::column::layout::SlotValidity;
use crate::column::levels::{LevelsTarget, PageLevels};
use crate::column::output::{ChunkBytes, Stopped};
use crate::column::predicate::{PreparedPredicate, dict_match_bit};
use crate::column::selection::RowSelectionMut;
use crate::errors::{PageError, PageReadError, ReadError};
use crate::page::{V2LevelsSizes, frame_v2_body};

/// Validity classification for one 256-row nullable block, decoupled from the mutable
/// borrow of `validity_buf`.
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

/// Active dictionary match representation for a dictionary-encoded page.
#[derive(Clone, Copy)]
pub(in crate::column) enum DictionaryMatch<'a> {
    /// Non-dictionary page.
    None,
    /// Exactly one dictionary entry matches (`index == code`).
    SingleCode { code: u32 },
    /// Multiple dictionary entries match (look up each index in the bitset).
    Bitset(&'a [u64]),
}

impl DictionaryMatch<'_> {
    #[inline]
    pub(super) fn matches(self, index: u32) -> bool {
        match self {
            Self::None => false,
            Self::SingleCode { code } => index == code,
            Self::Bitset(match_bits) => dict_match_bit(match_bits, index),
        }
    }
}

/// Predicate context handed to [`ActivePage::eval_encoded`].
#[derive(Clone, Copy)]
pub(in crate::column) struct EncodedFilterContext<'a> {
    pub(in crate::column) predicate: &'a PreparedPredicate<'a>,
    pub(in crate::column) dictionary_match: DictionaryMatch<'a>,
}

impl ActivePage {
    /// Evaluates `IsNull` (`is_null == true`) or `IsNotNull` (`is_null == false`) over
    /// `selection.row_count()` (`<= entries_left`) rows of this page using only its
    /// definition levels, without decoding values.
    ///
    /// For an unprepared V2 page consumed through its end (`row_count == entries_left`),
    /// reads only the uncompressed definition levels directly from stored `bytes` without
    /// verifying CRC, decompressing values, or touching `scratch` or `codecs`.
    pub(in crate::column) fn eval_nullness(
        &mut self,
        bytes: ChunkBytes<'_>,
        plan: ChunkPlan,
        buffers: &mut ReaderBuffers<'_>,
        is_null: bool,
        selection: &mut RowSelectionMut<'_>,
        validity_buf: &mut [u8; 32],
    ) -> Result<Option<Stopped>, ReadError> {
        let row_count = selection.row_count();
        debug_assert!(row_count > 0 && row_count <= self.entry_count_left);
        let page_offset = self.pending.body.page_offset;
        let page_entry_count = self.entry_count;
        let remaining_after = self.entry_count_left - row_count;
        if remaining_after == 0
            && matches!(self.state, PageState::Pending)
            && let PageFormat::V2(sizes) = self.pending.format
        {
            return self.eval_v2_nullness_only(
                bytes,
                sizes,
                plan,
                is_null,
                selection,
                validity_buf,
            );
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
            validity_buf,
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

    /// Evaluates `IsNull` / `IsNotNull` over the remaining rows of an unprepared V2 page
    /// directly from its uncompressed definition levels in stored `bytes`, without
    /// verifying CRC, decompressing values, or touching `scratch` or `codecs`.
    fn eval_v2_nullness_only(
        &mut self,
        bytes: ChunkBytes<'_>,
        sizes: V2LevelsSizes,
        plan: ChunkPlan,
        is_null: bool,
        selection: &mut RowSelectionMut<'_>,
        validity_buf: &mut [u8; 32],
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
        let mut levels = match self.pending.definition_levels {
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
        apply_nullness_levels(
            &mut levels,
            def_bytes,
            page_offset,
            is_null,
            selection,
            validity_buf,
        )?;
        self.entry_count_left = 0;
        self.skip_pending = 0;
        Ok(None)
    }

    /// Resolves this page's body and evaluates `context` directly on [`ValuesState`] over
    /// `selection.row_count()` (`<= entries_left`) rows, handling `AllNull`, `AllValid`,
    /// incoming-selection block skipping, and nullable validity scattering uniformly.
    pub(in crate::column) fn eval_encoded(
        &mut self,
        bytes: ChunkBytes<'_>,
        plan: ChunkPlan,
        buffers: &mut ReaderBuffers<'_>,
        context: EncodedFilterContext<'_>,
        selection: &mut RowSelectionMut<'_>,
        validity_buf: &mut [u8; 32],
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
        match ready.levels {
            PageLevels::AllNull { .. } => {
                selection.fill(false);
                self.skip(row_count);
                return Ok(None);
            }
            PageLevels::AllValid => {
                if matches!(ready.values, ValuesState::Alp(_)) {
                    ready
                        .values
                        .eval_predicate(body.values, values_buffers, context, selection)
                        .map_err(|source| ReadError::page(page_offset, source))?;
                } else {
                    eval_all_valid_blocks(
                        &mut ready.values,
                        body.values,
                        plan,
                        page_entry_count,
                        values_buffers,
                        context,
                        selection,
                    )
                    .map_err(|source| ReadError::page(page_offset, source))?;
                }
            }
            PageLevels::Flat(_) | PageLevels::Nested { .. } | PageLevels::BitPackedMsb { .. } => {
                eval_nullable_blocks(
                    &mut ready.levels,
                    &mut ready.values,
                    body.definition_levels,
                    body.values,
                    page_offset,
                    plan,
                    page_entry_count,
                    values_buffers,
                    context,
                    selection,
                    validity_buf,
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

/// Evaluates an `AllValid` page slice in 256-row blocks, skipping all-zero incoming
/// selection blocks without inspecting values.
fn eval_all_valid_blocks(
    values: &mut ValuesState,
    value_bytes: &[u8],
    plan: ChunkPlan,
    page_entry_count: u32,
    buffers: &mut ValuesBuffers<'_>,
    context: EncodedFilterContext<'_>,
    selection: &mut RowSelectionMut<'_>,
) -> Result<(), PageReadError> {
    let row_count = selection.row_count();
    let mut done = 0_u32;
    while done < row_count {
        let block = (row_count - done).min(256);
        if !selection.any_selected_in(done, block) {
            values.skip(
                value_bytes,
                block,
                plan.stored_form,
                page_entry_count,
                buffers.delta_byte_array,
            )?;
            done += block;
            continue;
        }
        let Some(mut block_sel) = selection.slice_mut(done, block) else {
            debug_assert!(false, "block within selection bounds");
            break;
        };
        values.eval_predicate(value_bytes, buffers, context, &mut block_sel)?;
        done += block;
    }
    Ok(())
}

/// Evaluates a nullable page in 256-row blocks, skipping all-zero incoming selection
/// blocks and scattering dense match masks through `validity_buf`.
#[expect(
    clippy::too_many_arguments,
    reason = "page-level nullable encoded evaluator forwarding borrowed page sections"
)]
fn eval_nullable_blocks(
    levels: &mut PageLevels,
    values: &mut ValuesState,
    def_levels: &[u8],
    value_bytes: &[u8],
    page_offset: u64,
    plan: ChunkPlan,
    page_entry_count: u32,
    values_buffers: &mut ValuesBuffers<'_>,
    context: EncodedFilterContext<'_>,
    selection: &mut RowSelectionMut<'_>,
    validity_buf: &mut [u8; 32],
) -> Result<(), ReadError> {
    for_each_nullable_block(
        levels,
        def_levels,
        page_offset,
        selection,
        validity_buf,
        |validity, validity_buf, block_sel| {
            let block_rows = block_sel.row_count();
            if !block_sel.any_selected_in(0, block_rows) {
                let valid_count = match validity {
                    BlockValidity::AllNull => 0,
                    BlockValidity::AllValid => block_rows,
                    BlockValidity::Mixed { valid_count } => valid_count,
                };
                if valid_count > 0 {
                    values.skip(
                        value_bytes,
                        valid_count,
                        plan.stored_form,
                        page_entry_count,
                        values_buffers.delta_byte_array,
                    )?;
                }
                return Ok(());
            }
            match validity {
                BlockValidity::AllNull => {
                    block_sel.fill(false);
                    Ok(())
                }
                BlockValidity::AllValid => {
                    values.eval_predicate(value_bytes, values_buffers, context, block_sel)
                }
                BlockValidity::Mixed { valid_count } => {
                    let mut dense_mask = [0xFF_u8; 32];
                    let mut dense_sel = RowSelectionMut::new(&mut dense_mask, valid_count)
                        .unwrap_or_else(|_| {
                            unreachable!("valid_count <= 256 fits in 32-byte stack buffer")
                        });
                    values.eval_predicate(value_bytes, values_buffers, context, &mut dense_sel)?;
                    let row_mask = scatter_dense_mask(validity_buf, &dense_mask, block_rows);
                    block_sel.and_range(0, &row_mask, 0, block_rows);
                    Ok(())
                }
            }
        },
    )
}

/// Scatters `dense_mask` (one bit per non-null value) into row positions indicated by the
/// set bits of `validity_buf`, clearing null positions to `0`.
#[inline]
fn scatter_dense_mask(validity_buf: &[u8; 32], dense_mask: &[u8; 32], block_rows: u32) -> [u8; 32] {
    let mut row_mask = [0_u8; 32];
    let mut dense_cursor = 0_usize;
    let word_count = (block_rows as usize).div_ceil(64);
    for word_index in 0..word_count {
        let word_rows = (block_rows as usize - word_index * 64).min(64);
        let byte_pos = word_index * 8;
        let mut valid_bits = u64::from_le_bytes([
            validity_buf[byte_pos],
            validity_buf[byte_pos + 1],
            validity_buf[byte_pos + 2],
            validity_buf[byte_pos + 3],
            validity_buf[byte_pos + 4],
            validity_buf[byte_pos + 5],
            validity_buf[byte_pos + 6],
            validity_buf[byte_pos + 7],
        ]);
        if word_rows < 64 {
            valid_bits &= (1_u64 << word_rows) - 1;
        }
        let mut matched = 0_u64;
        while valid_bits != 0 {
            let bit = valid_bits.trailing_zeros();
            valid_bits &= valid_bits - 1;
            if (dense_mask[dense_cursor >> 3] >> (dense_cursor & 7)) & 1 != 0 {
                matched |= 1_u64 << bit;
            }
            dense_cursor += 1;
        }
        row_mask[byte_pos..byte_pos + 8].copy_from_slice(&matched.to_le_bytes());
    }
    row_mask
}

/// Walks `selection.row_count()` rows of a nullable page in 256-row blocks, decoding
/// definition levels from `levels` and `def_levels` into `validity_buf` and invoking
/// `on_block` with each block's classified validity, `validity_buf`, and sliced mutable
/// selection.
#[inline]
fn for_each_nullable_block(
    levels: &mut PageLevels,
    def_levels: &[u8],
    page_offset: u64,
    selection: &mut RowSelectionMut<'_>,
    validity_buf: &mut [u8; 32],
    mut on_block: impl FnMut(
        BlockValidity,
        &mut [u8; 32],
        &mut RowSelectionMut<'_>,
    ) -> Result<(), PageReadError>,
) -> Result<(), ReadError> {
    let row_count = selection.row_count();
    let mut done = 0_u32;
    while done < row_count {
        let block = (row_count - done).min(256);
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
        on_block(validity, validity_buf, &mut block_sel)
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
    validity_buf: &mut [u8; 32],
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
                validity_buf,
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
