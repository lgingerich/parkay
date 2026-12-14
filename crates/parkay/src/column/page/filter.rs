//! Page-level predicate filtering for [`ActivePage`]: nullness (`IsNull` / `IsNotNull`),
//! dictionary bitset matching, and `RLE` `BOOLEAN` equality.

use super::header::PageFormat;
use super::values::{ValuesBuffers, ValuesState, dictionary_indices};
use super::{ActivePage, PageState, ReaderBuffers};
use crate::column::chunk::ChunkPlan;
use crate::column::layout::dictionary::{INDEX_BLOCK_LEN, IndexBuf, decode_indices_into};
use crate::column::layout::{SlotValidity, ValuesTarget};
use crate::column::levels::{LevelsTarget, PageLevels};
use crate::column::output::{ChunkBytes, Stopped};
use crate::column::predicate::dict_match_bit;
use crate::column::selection::RowSelectionMut;
use crate::encoding::rle::{IntRleDecoder, RleChunk};
use crate::errors::{PageError, PageReadError, ReadError};
use crate::page::{V2LevelsSizes, frame_v2_body};

/// Validity classification for one 256-row nullable filter block, decoupled from the
/// mutable borrow of `validity_buf`.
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

/// Immutable context shared across dictionary filter calls on one page.
#[derive(Clone, Copy)]
struct DictFilter<'a> {
    indices: &'a [u8],
    dict_len: u32,
    match_bits: &'a [u64],
}

/// Per-encoding predicate kernel dispatched by [`ActivePage::filter_values`].
trait ValueFilter: Copy {
    fn filter_dense(
        self,
        values: &mut ValuesState,
        value_bytes: &[u8],
        buffers: &mut ValuesBuffers<'_>,
        selection: &mut RowSelectionMut<'_>,
    ) -> Result<(), PageReadError>;

    fn filter_mixed_block(
        self,
        values: &mut ValuesState,
        value_bytes: &[u8],
        buffers: &mut ValuesBuffers<'_>,
        validity_buf: &[u8; 32],
        valid_count: u32,
        selection: &mut RowSelectionMut<'_>,
    ) -> Result<(), PageReadError>;
}

#[derive(Clone, Copy)]
struct DictionaryFilter<'a> {
    match_bits: &'a [u64],
}

impl ValueFilter for DictionaryFilter<'_> {
    #[inline]
    fn filter_dense(
        self,
        values: &mut ValuesState,
        value_bytes: &[u8],
        buffers: &mut ValuesBuffers<'_>,
        selection: &mut RowSelectionMut<'_>,
    ) -> Result<(), PageReadError> {
        let ValuesState::Dictionary { rle, .. } = values else {
            debug_assert!(false, "filter_dictionary called on non-dictionary page");
            return Ok(());
        };
        let dict_filter = DictFilter {
            indices: dictionary_indices(value_bytes),
            dict_len: buffers.dictionary.entry_count(),
            match_bits: self.match_bits,
        };
        filter_dict_dense(rle, dict_filter, buffers.index_buf, selection)
    }

    #[inline]
    fn filter_mixed_block(
        self,
        values: &mut ValuesState,
        value_bytes: &[u8],
        buffers: &mut ValuesBuffers<'_>,
        validity_buf: &[u8; 32],
        valid_count: u32,
        selection: &mut RowSelectionMut<'_>,
    ) -> Result<(), PageReadError> {
        let ValuesState::Dictionary { rle, .. } = values else {
            debug_assert!(false, "filter_dictionary called on non-dictionary page");
            return Ok(());
        };
        let dict_filter = DictFilter {
            indices: dictionary_indices(value_bytes),
            dict_len: buffers.dictionary.entry_count(),
            match_bits: self.match_bits,
        };
        filter_dict_mixed_block(
            rle,
            dict_filter,
            buffers.index_buf,
            validity_buf,
            valid_count,
            selection,
        )
    }
}

#[derive(Clone, Copy)]
struct RleBooleanFilter {
    target: bool,
}

impl ValueFilter for RleBooleanFilter {
    #[inline]
    fn filter_dense(
        self,
        values: &mut ValuesState,
        value_bytes: &[u8],
        _buffers: &mut ValuesBuffers<'_>,
        selection: &mut RowSelectionMut<'_>,
    ) -> Result<(), PageReadError> {
        let ValuesState::RleBoolean(rle) = values else {
            debug_assert!(false, "filter_rle_boolean called on non-RLE-boolean page");
            return Ok(());
        };
        rle.filter_dense(value_bytes, self.target, selection)
    }

    #[inline]
    fn filter_mixed_block(
        self,
        values: &mut ValuesState,
        value_bytes: &[u8],
        _buffers: &mut ValuesBuffers<'_>,
        validity_buf: &[u8; 32],
        valid_count: u32,
        selection: &mut RowSelectionMut<'_>,
    ) -> Result<(), PageReadError> {
        let ValuesState::RleBoolean(rle) = values else {
            debug_assert!(false, "filter_rle_boolean called on non-RLE-boolean page");
            return Ok(());
        };
        let block = selection.row_count();
        let mut bool_buf = [0_u8; 32];
        let values_target = ValuesTarget {
            values: &mut bool_buf,
            offsets: &mut [],
            bit_offset: 0,
            base_offset: 0,
            binary_layout: crate::column::BinaryLayout::Offsets32,
            view_buffer_index: 0,
            borrowed_view_buffer_index: None,
            slot_count: block,
        };
        let slot_validity = SlotValidity::from_counts(block, valid_count, validity_buf, 0);
        rle.decode_step(value_bytes, slot_validity, values_target)?;
        let byte_count = (block as usize).div_ceil(8);
        for i in 0..byte_count {
            let matched = if self.target {
                bool_buf[i]
            } else {
                !bool_buf[i]
            };
            bool_buf[i] = validity_buf[i] & matched;
        }
        selection.and_range(0, &bool_buf, 0, block);
        Ok(())
    }
}

impl ActivePage {
    /// Evaluates `IsNull` (`is_null == true`) or `IsNotNull` (`is_null == false`) over
    /// `selection.row_count()` (`<= entries_left`) rows of this page using only its
    /// definition levels, without decoding values.
    ///
    /// For an unprepared V2 page consumed through its end (`row_count == entries_left`),
    /// reads only the uncompressed definition levels directly from stored `bytes` without
    /// verifying CRC, decompressing values, or touching `scratch` or `codecs`.
    pub(in crate::column) fn filter_nullness(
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
            return self.filter_v2_nullness_only(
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
    fn filter_v2_nullness_only(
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

    /// Evaluates a mixed-match dictionary predicate over `selection.row_count()`
    /// (`<= entries_left`) rows of this dictionary-encoded page using `dict_match_bits`,
    /// evaluating `RleChunk::Repeated` once per run and `RleChunk::Values` via bitset
    /// lookup.
    pub(in crate::column) fn filter_dictionary(
        &mut self,
        bytes: ChunkBytes<'_>,
        plan: ChunkPlan,
        buffers: &mut ReaderBuffers<'_>,
        dict_match_bits: &[u64],
        selection: &mut RowSelectionMut<'_>,
        validity_buf: &mut [u8; 32],
    ) -> Result<Option<Stopped>, ReadError> {
        debug_assert!(self.uses_dictionary());
        self.filter_values(
            bytes,
            plan,
            buffers,
            selection,
            validity_buf,
            DictionaryFilter {
                match_bits: dict_match_bits,
            },
        )
    }

    /// Evaluates a `BOOLEAN` equality predicate (`col == target`) over
    /// `selection.row_count()` (`<= entries_left`) rows of this `RLE` `BOOLEAN` page,
    /// evaluating repeated runs once per run.
    pub(in crate::column) fn filter_rle_boolean(
        &mut self,
        bytes: ChunkBytes<'_>,
        plan: ChunkPlan,
        buffers: &mut ReaderBuffers<'_>,
        target: bool,
        selection: &mut RowSelectionMut<'_>,
        validity_buf: &mut [u8; 32],
    ) -> Result<Option<Stopped>, ReadError> {
        debug_assert!(self.is_rle_boolean());
        self.filter_values(
            bytes,
            plan,
            buffers,
            selection,
            validity_buf,
            RleBooleanFilter { target },
        )
    }

    /// Resolves this page's body and evaluates `filter` over `selection.row_count()`
    /// (`<= entries_left`) rows, handling `AllNull`, `AllValid`, and nullable-block
    /// dispatch uniformly.
    #[inline]
    fn filter_values(
        &mut self,
        bytes: ChunkBytes<'_>,
        plan: ChunkPlan,
        buffers: &mut ReaderBuffers<'_>,
        selection: &mut RowSelectionMut<'_>,
        validity_buf: &mut [u8; 32],
        filter: impl ValueFilter,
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
                filter
                    .filter_dense(&mut ready.values, body.values, values_buffers, selection)
                    .map_err(|source| ReadError::page(page_offset, source))?;
            }
            PageLevels::Flat(_) | PageLevels::Nested { .. } | PageLevels::BitPackedMsb { .. } => {
                let values = &mut ready.values;
                for_each_nullable_block(
                    &mut ready.levels,
                    body.definition_levels,
                    page_offset,
                    selection,
                    validity_buf,
                    |validity, validity_buf, block_sel| match validity {
                        BlockValidity::AllNull => {
                            block_sel.fill(false);
                            Ok(())
                        }
                        BlockValidity::AllValid => {
                            filter.filter_dense(values, body.values, values_buffers, block_sel)
                        }
                        BlockValidity::Mixed { valid_count } => filter.filter_mixed_block(
                            values,
                            body.values,
                            values_buffers,
                            validity_buf,
                            valid_count,
                            block_sel,
                        ),
                    },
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
            let values_passed = filter_levels_nullness(
                levels,
                def_levels,
                page_offset,
                is_null,
                selection,
                validity_buf,
            )?;
            Ok(NullnessOutcome::Mixed { values_passed })
        }
    }
}

/// Evaluates `IsNull` (`is_null == true`) or `IsNotNull` (`is_null == false`) over
/// `selection.row_count()` rows from `levels` and `def_levels` in 256-row blocks,
/// returning the number of non-null values passed.
fn filter_levels_nullness(
    levels: &mut PageLevels,
    def_levels: &[u8],
    page_offset: u64,
    is_null: bool,
    selection: &mut RowSelectionMut<'_>,
    validity_buf: &mut [u8; 32],
) -> Result<u32, ReadError> {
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
    Ok(values_passed)
}

/// Filters one nullable mixed block (`<= 256` rows) of dictionary-encoded values against
/// `dict.match_bits`, clearing null rows and combining matching valid rows into
/// `selection`.
fn filter_dict_mixed_block(
    rle: &mut IntRleDecoder,
    dict: DictFilter<'_>,
    index_buf: &mut Option<Box<IndexBuf>>,
    validity_buf: &[u8; 32],
    valid_count: u32,
    selection: &mut RowSelectionMut<'_>,
) -> Result<(), PageReadError> {
    let block = selection.row_count();
    let buf = IndexBuf::get_or_init(index_buf);
    if let Some(repeated_idx) = decode_indices_into(
        rle,
        dict.indices,
        dict.dict_len,
        &mut buf[..valid_count as usize],
    )? {
        if dict_match_bit(dict.match_bits, repeated_idx) {
            selection.and_range(0, validity_buf, 0, block);
        } else {
            selection.fill(false);
        }
        return Ok(());
    }
    let mut match_mask = [0_u8; 32];
    let mut val_cursor = 0_usize;
    let word_count = (block as usize).div_ceil(64);
    for word_idx in 0..word_count {
        let word_rows = (block as usize - word_idx * 64).min(64);
        let byte_pos = word_idx * 8;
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
            if dict_match_bit(dict.match_bits, buf[val_cursor]) {
                matched |= 1_u64 << bit;
            }
            val_cursor += 1;
        }
        match_mask[byte_pos..byte_pos + 8].copy_from_slice(&matched.to_le_bytes());
    }
    debug_assert_eq!(val_cursor, valid_count as usize);
    selection.and_range(0, &match_mask, 0, block);
    Ok(())
}

/// Filters `selection.row_count()` dense (non-null) dictionary-encoded rows against
/// `dict.match_bits` directly from `rle`, evaluating `RleChunk::Repeated` once per run
/// and `RleChunk::Values` via bitset lookup.
fn filter_dict_dense(
    rle: &mut IntRleDecoder,
    dict: DictFilter<'_>,
    index_buf: &mut Option<Box<IndexBuf>>,
    selection: &mut RowSelectionMut<'_>,
) -> Result<(), PageReadError> {
    let count = selection.row_count();
    let buf = IndexBuf::get_or_init(index_buf);
    let mut done = 0_u32;
    while done < count {
        let remaining = count - done;
        match rle.decode_next_run(dict.indices, buf, remaining, dict.dict_len)? {
            RleChunk::Repeated { value, count: n } => {
                if !dict_match_bit(dict.match_bits, value) {
                    selection.fill_range(done, n, false);
                }
                done += n;
            }
            RleChunk::Values { count: n } => {
                let mut mask = [0_u8; INDEX_BLOCK_LEN / 8];
                let mut offset = 0_usize;
                let n_usize = n as usize;
                while offset < n_usize {
                    let take = (n_usize - offset).min(64);
                    let mut word = 0_u64;
                    for bit in 0..take {
                        if dict_match_bit(dict.match_bits, buf[offset + bit]) {
                            word |= 1_u64 << bit;
                        }
                    }
                    let byte_pos = offset >> 3;
                    mask[byte_pos..byte_pos + 8].copy_from_slice(&word.to_le_bytes());
                    offset += take;
                }
                selection.and_range(done, &mask, 0, n);
                done += n;
            }
        }
    }
    Ok(())
}
