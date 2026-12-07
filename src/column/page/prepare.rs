//! Making a data page ready to decode: its stored body fetched and checksummed
//! ([`StoredBody`]), decompressed, framed into levels and values through `crate::page`,
//! and its levels classified and held to its values' size ([`PendingPage::prepare`]).

use super::header::{PageEncoding, PageFormat, check_values_size};
use super::values::ValuesState;
use super::{ReaderBuffers, ReadyPage};
use crate::column::chunk::ChunkPlan;
use crate::column::errors::DecodeError;
use crate::column::levels::{PageLevels, RepetitionLevels};
use crate::column::output::{ChunkBytes, Stopped};
use crate::encoding::rle::bit_width_for_max;
use crate::errors::ReadError;
use crate::page::{
    Codec, LevelsEncoding, PageLayout, V1Levels, V1LevelsFormat, decompress_section,
    ensure_scratch, frame_v1_body, frame_v2_body, verify_checksum,
};

/// Where a page's stored body is in the file, and the checksum it must match.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(in crate::column) struct StoredBody {
    /// Offset in the file of the page's header, for error reporting.
    pub(in crate::column) page_offset: u64,
    /// Offset in the file of the body.
    pub(in crate::column) offset: u64,
    /// Stored byte length of the body (`header.compressed_size`).
    pub(in crate::column) size: u32,
    /// The CRC-32 the stored body must match, when the header has one and verification is
    /// on.
    pub(in crate::column) crc: Option<u32>,
}

impl StoredBody {
    /// The [`Stopped::MissingBytes`] range that holds the body.
    pub(super) const fn missing_bytes(self) -> Stopped {
        Stopped::MissingBytes {
            start: self.offset,
            end: self.offset + self.size as u64,
        }
    }

    /// The stored body, or `None` when `bytes` does not hold all of it.
    pub(super) fn fetch(self, bytes: ChunkBytes<'_>) -> Option<&[u8]> {
        bytes.from(self.offset).get(..self.size as usize)
    }

    /// The stored body with its checksum verified, or `Ok(None)` when `bytes` does not
    /// hold all of it.
    fn fetch_and_verify(self, bytes: ChunkBytes<'_>) -> Result<Option<&[u8]>, ReadError> {
        let Some(body) = self.fetch(bytes) else {
            return Ok(None);
        };
        if let Some(expected) = self.crc {
            verify_checksum(body, expected).map_err(|source| ReadError::Page {
                offset: self.page_offset,
                source,
            })?;
        }
        Ok(Some(body))
    }
}

/// What a data page's header says about its body.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(in crate::column) struct PendingPage {
    pub(super) body: StoredBody,
    /// Uncompressed byte length of the page body (`header.uncompressed_size`).
    pub(super) uncompressed_size: u32,
    /// How the page body (or V2 values section) is compressed, or `None` when it is
    /// stored as it is.
    pub(super) codec: Option<Codec>,
    /// How the page's values are encoded.
    pub(in crate::column) encoding: PageEncoding,
    /// On-disk body layout.
    pub(super) format: PageFormat,
    /// How the page's definition levels are stored, or `None` for a page that has none:
    /// a dictionary page, or a required column's.
    pub(super) definition_levels: Option<LevelsEncoding>,
    /// How the page's repetition levels are stored, or `None` for a page that has none: a
    /// dictionary page, or a column without repetition's. A page that has them has
    /// definition levels too, since a repeated field adds a definition level.
    pub(super) repetition_levels: Option<LevelsEncoding>,
}

/// Outcome of [`PendingPage::prepare`].
pub(super) enum Prepared {
    /// The page is ready to decode from.
    Ready(ReadyPage),
    /// The whole page was decompressed straight into the caller's values.
    Written,
    /// `bytes` does not hold the page's stored body.
    Missing(Stopped),
}

impl PendingPage {
    /// Fetches the body, verifies its checksum, and makes the page ready to decode:
    /// decompressed if need be, its levels classified, its sizes checked.
    ///
    /// With `direct`, a compressed PLAIN page with no nulls is decompressed straight into
    /// the caller's values instead, saving the copy out of the scratch (measured at up to
    /// 2.5x on values a codec cannot shrink; `docs/perf/column-read.md`).
    ///
    /// Kept out of line: it runs once per page, and inlining it into the per-batch
    /// read loop spills that loop's state to the stack (measured: `int32_small_pages`).
    #[inline(never)]
    pub(super) fn prepare(
        self,
        bytes: ChunkBytes<'_>,
        entry_count: u32,
        plan: ChunkPlan,
        buffers: &mut ReaderBuffers<'_>,
        direct: Option<&mut [u8]>,
    ) -> Result<Prepared, ReadError> {
        let Some(body) = self.body.fetch_and_verify(bytes)? else {
            return Ok(Prepared::Missing(self.body.missing_bytes()));
        };
        self.prepare_body(body, entry_count, plan, buffers, direct)
            .map_err(|err| err.into_read_error(self.body.page_offset))
    }

    /// Whether this is a version 2 data page (which always begins on a row boundary and
    /// stores its row count in its header).
    pub(super) const fn is_v2(&self) -> bool {
        matches!(self.format, PageFormat::V2(_))
    }

    /// [`Self::prepare`] after the body is fetched and verified: one sequence for every
    /// page version and level encoding. The body is decompressed if need be, framed into
    /// levels and values, its levels classified and its values' size checked, and its
    /// values cursor begun.
    ///
    /// Levels stored as they are (a V2 page's, or any page's when uncompressed) are framed
    /// and classified before anything is decompressed, so a compressed all-valid PLAIN
    /// page can decompress straight into `direct`, the one early exit. A compressed V1
    /// page's levels are compressed with its values, so they are framed after.
    fn prepare_body(
        self,
        body: &[u8],
        entry_count: u32,
        plan: ChunkPlan,
        buffers: &mut ReaderBuffers<'_>,
        direct: Option<&mut [u8]>,
    ) -> Result<Prepared, DecodeError> {
        // The bytes stored ahead of the compressed ones: a V2 page's levels.
        let compressed_start = match self.format {
            PageFormat::V1 => 0,
            PageFormat::V2(sizes) => sizes.repetition_levels_size + sizes.definition_levels_size,
        };
        let are_levels_compressed =
            self.codec.is_some() && compressed_start == 0 && self.definition_levels.is_some();
        let framed = if are_levels_compressed {
            None
        } else {
            Some(self.frame(body, entry_count, plan)?)
        };
        let in_scratch = if let Some(codec) = self.codec {
            let (stored_levels, compressed) = body.split_at(compressed_start as usize);
            if let Some(direct_values) = direct
                && self.encoding == PageEncoding::Plain
                && matches!(
                    framed,
                    Some((_, PageLevels::AllValid, RepetitionLevels::None))
                )
            {
                decompress_section(buffers.codecs, codec, compressed, direct_values)?;
                return Ok(Prepared::Written);
            }
            let scratch = ensure_scratch(buffers.scratch, self.uncompressed_size as usize);
            let (scratch_levels, scratch_values) = scratch.split_at_mut(compressed_start as usize);
            scratch_levels.copy_from_slice(stored_levels);
            decompress_section(buffers.codecs, codec, compressed, scratch_values)?;
            true
        } else {
            false
        };
        let buf = if in_scratch {
            &buffers.scratch[..self.uncompressed_size as usize]
        } else {
            body
        };
        let (layout, levels, repetition_levels) = match framed {
            Some(framed) => framed,
            None => self.frame(buf, entry_count, plan)?,
        };
        let values = ValuesState::begin(
            self.encoding,
            layout.slices(buf).1,
            levels.values(),
            entry_count,
            buffers.values.delta_byte_array,
        )?;
        Ok(Prepared::Ready(ReadyPage {
            in_scratch,
            layout,
            levels,
            repetition_levels,
            values,
        }))
    }

    /// Frames the page's body, of which `buf` holds at least the levels, and classifies
    /// its definition levels, checking its values' size against them.
    fn frame(
        self,
        buf: &[u8],
        entry_count: u32,
        plan: ChunkPlan,
    ) -> Result<(PageLayout, PageLevels, RepetitionLevels), DecodeError> {
        let layout = match (self.format, self.definition_levels) {
            (PageFormat::V1, Some(encoding)) => {
                let levels = V1Levels {
                    repetition_levels: self.repetition_levels.map(|rep_encoding| V1LevelsFormat {
                        encoding: rep_encoding,
                        bit_width: bit_width_for_max(plan.repetition_level_max),
                    }),
                    definition_levels: Some(V1LevelsFormat {
                        encoding,
                        bit_width: bit_width_for_max(plan.definition_level_max),
                    }),
                };
                frame_v1_body(buf, entry_count, levels)?
            }
            // A page with repetition levels has definition levels too.
            (PageFormat::V1, None) => PageLayout::values_only(self.uncompressed_size),
            (PageFormat::V2(sizes), _) => frame_v2_body(sizes, self.uncompressed_size),
        };
        let Some(encoding) = self.definition_levels else {
            return Ok((layout, PageLevels::AllValid, RepetitionLevels::None));
        };
        let levels = PageLevels::classify(
            layout.definition_levels(buf),
            encoding,
            plan.definition_level_max,
            entry_count,
        )?;
        let repetition_levels = match self.repetition_levels {
            Some(rep_encoding) => {
                let rep_bytes = layout.repetition_levels(buf);
                let repetition = RepetitionLevels::new(
                    rep_bytes,
                    rep_encoding,
                    plan.repetition_level_max,
                    entry_count,
                )?;
                if matches!(self.format, PageFormat::V2(_))
                    && !repetition.next_level_is_zero(rep_bytes, plan.repetition_level_max)?
                {
                    return Err(DecodeError::LevelsInvalid);
                }
                repetition
            }
            None => RepetitionLevels::None,
        };
        check_values_size(
            levels.values(),
            entry_count,
            plan.stored_form,
            self.encoding,
            layout.values_size(),
        )?;
        Ok((layout, levels, repetition_levels))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::column::chunk::TypeEncodings;
    use crate::column::layout::dictionary::DictionaryBuffer;
    use crate::column::layout::{PageValues, StoredForm, ValuesDecode};
    use crate::column::page::values::{DeltaByteArrayState, ValuesBuffers};
    use crate::encoding::WIDTH_FOUR;
    use crate::errors::PageError;
    use crate::page::{Codecs, V2LevelsSizes};

    /// How a page's body is laid out, and its definition levels stored.
    type Body = (PageFormat, Option<LevelsEncoding>);

    const V1_REQUIRED: Body = (PageFormat::V1, None);
    const V1_RLE: Body = (PageFormat::V1, Some(LevelsEncoding::Rle));
    const V1_BIT_PACKED: Body = (PageFormat::V1, Some(LevelsEncoding::BitPacked));

    /// Where in the file the page's header is.
    const PAGE_OFFSET: u64 = 40;
    /// Where in the file the page's body is.
    const BODY_OFFSET: u64 = 64;

    /// The reader's buffers a page is prepared with.
    struct Buffers {
        codecs: Codecs,
        scratch: Vec<u8>,
        dictionary: DictionaryBuffer,
        delta_byte_array: DeltaByteArrayState,
    }

    impl Buffers {
        fn new() -> Self {
            Self {
                codecs: Codecs::new(),
                scratch: Vec::new(),
                dictionary: DictionaryBuffer::default(),
                delta_byte_array: DeltaByteArrayState::default(),
            }
        }

        /// Prepares `page`, whose stored body `body` holds in full or in part, as a page of
        /// `entry_count` `INT32` entries of a chunk whose levels go up to
        /// `definition_level_max`.
        fn prepare(
            &mut self,
            page: PendingPage,
            body: &[u8],
            entry_count: u32,
            definition_level_max: u8,
            direct: Option<&mut [u8]>,
        ) -> Result<Prepared, ReadError> {
            let plan = ChunkPlan {
                stored_form: StoredForm::Fixed(WIDTH_FOUR),
                values_decode: ValuesDecode::Fixed(WIDTH_FOUR),
                codes: None,
                type_encodings: TypeEncodings::None,
                definition_level_max,
                repetition_level_max: 0,
                leaf_slot_definition_level: 0,
                codec: page.codec,
            };
            self.prepare_planned(page, body, entry_count, plan, direct)
        }

        /// [`Self::prepare`] in a chunk of `plan`.
        fn prepare_planned(
            &mut self,
            page: PendingPage,
            body: &[u8],
            entry_count: u32,
            plan: ChunkPlan,
            direct: Option<&mut [u8]>,
        ) -> Result<Prepared, ReadError> {
            let mut buffers = ReaderBuffers {
                codecs: &mut self.codecs,
                scratch: &mut self.scratch,
                values: ValuesBuffers {
                    dictionary: &self.dictionary,
                    delta_byte_array: &mut self.delta_byte_array,
                },
            };
            let bytes = ChunkBytes::new(body, BODY_OFFSET);
            page.prepare(bytes, entry_count, plan, &mut buffers, direct)
        }
    }

    const fn stored(size: u32, crc: Option<u32>) -> StoredBody {
        StoredBody {
            page_offset: PAGE_OFFSET,
            offset: BODY_OFFSET,
            size,
            crc,
        }
    }

    /// A page whose body of `size` bytes is stored as it is.
    const fn page(
        size: u32,
        encoding: PageEncoding,
        (format, definition_levels): Body,
    ) -> PendingPage {
        PendingPage {
            body: stored(size, None),
            uncompressed_size: size,
            codec: None,
            encoding,
            format,
            definition_levels,
            repetition_levels: None,
        }
    }

    /// `page` with its body of `plain` compressed by Snappy, and that body.
    fn compressed(page: PendingPage, plain: &[u8]) -> (PendingPage, Vec<u8>) {
        let body = snap::raw::Encoder::new().compress_vec(plain).unwrap();
        let page = PendingPage {
            body: stored(u32::try_from(body.len()).unwrap(), None),
            codec: Some(Codec::Snappy),
            ..page
        };
        (page, body)
    }

    fn int32_bytes(values: &[i32]) -> Vec<u8> {
        values
            .iter()
            .flat_map(|value| value.to_le_bytes())
            .collect()
    }

    fn ready(prepared: &Result<Prepared, ReadError>) -> ReadyPage {
        match prepared {
            Ok(Prepared::Ready(ready)) => *ready,
            Ok(Prepared::Written) => panic!("written"),
            Ok(Prepared::Missing(stop)) => panic!("missing: {stop:?}"),
            Err(error) => panic!("{error}"),
        }
    }

    fn error(prepared: &Result<Prepared, ReadError>) -> ReadError {
        match prepared {
            Err(error) => *error,
            Ok(_) => panic!("prepared"),
        }
    }

    #[test]
    fn a_stored_body_is_fetched_whole_and_checksummed() {
        let body = [1_u8, 2, 3, 4];
        let bytes = ChunkBytes::new(&body, BODY_OFFSET);
        assert_eq!(stored(4, None).fetch(bytes), Some(&body[..]));
        assert_eq!(stored(5, None).fetch(bytes), None);
        assert_eq!(
            stored(4, None).fetch(ChunkBytes::new(&body, BODY_OFFSET + 1)),
            None
        );
        assert_eq!(
            stored(4, None).missing_bytes(),
            Stopped::MissingBytes {
                start: BODY_OFFSET,
                end: BODY_OFFSET + 4,
            }
        );
        let crc = crc32fast::hash(&body);
        assert_eq!(
            stored(4, Some(crc)).fetch_and_verify(bytes),
            Ok(Some(&body[..]))
        );
        assert_eq!(
            stored(4, Some(crc ^ 1)).fetch_and_verify(bytes),
            Err(ReadError::Page {
                offset: PAGE_OFFSET,
                source: PageError::Checksum {
                    expected: crc ^ 1,
                    found: crc,
                },
            })
        );
        // A body not all there is checksummed once it is.
        assert_eq!(stored(5, Some(crc)).fetch_and_verify(bytes), Ok(None));
    }

    #[test]
    fn a_required_page_is_read_where_it_is_stored_unless_compressed() {
        let values = int32_bytes(&[1, 2, 3, 4]);
        let stored_page = page(16, PageEncoding::Plain, V1_REQUIRED);
        let mut buffers = Buffers::new();
        let layout = PageLayout::values_only(16);
        assert_eq!(
            ready(&buffers.prepare(stored_page, &values, 4, 0, None)),
            ReadyPage::plain(false, layout, PageLevels::AllValid)
        );
        assert_eq!(buffers.scratch, [0_u8; 0]);
        match buffers.prepare(stored_page, &values[..15], 4, 0, None) {
            Ok(Prepared::Missing(stop)) => assert_eq!(stop, stored_page.body.missing_bytes()),
            _ => panic!("the body is not all there"),
        }

        // A compressed page is decompressed into the scratch...
        let (compressed_page, body) = compressed(stored_page, &values);
        assert_eq!(
            ready(&buffers.prepare(compressed_page, &body, 4, 0, None)),
            ReadyPage::plain(true, layout, PageLevels::AllValid)
        );
        assert_eq!(buffers.scratch, values);

        // ...or straight into a caller values slice that takes it whole.
        let mut direct_buffers = Buffers::new();
        let mut output = [0_u8; 16];
        let prepared = direct_buffers.prepare(compressed_page, &body, 4, 0, Some(&mut output));
        assert!(matches!(prepared, Ok(Prepared::Written)));
        assert_eq!(output[..], values[..]);
        assert_eq!(direct_buffers.scratch, [0_u8; 0]);
    }

    #[test]
    fn a_v2_page_has_its_levels_classified_and_held_to_its_values() {
        // Two bytes of repetition levels, framed but never read, then one bit-packed group of
        // definition levels with rows 0 and 2 valid.
        let mut body = vec![0, 0, 0x03, 0b0000_0101];
        body.extend(int32_bytes(&[7, 9]));
        let levels_sizes = V2LevelsSizes {
            repetition_levels_size: 2,
            definition_levels_size: 2,
        };
        let format = (PageFormat::V2(levels_sizes), Some(LevelsEncoding::Rle));
        let v2_page = page(12, PageEncoding::Plain, format);
        let mut buffers = Buffers::new();
        let stored_ready = ready(&buffers.prepare(v2_page, &body, 8, 1, None));
        assert!(!stored_ready.in_scratch);
        assert_eq!(stored_ready.layout, PageLayout::new(0..2, 2..4, 4..12));
        assert_eq!(stored_ready.levels.values(), PageValues::Some);

        // A compressed page keeps its levels as stored, and decompresses its values only.
        let (stored_levels, stored_values) = body.split_at(4);
        let (values_page, compressed_values) = compressed(v2_page, stored_values);
        let mut compressed_body = stored_levels.to_vec();
        compressed_body.extend(&compressed_values);
        let compressed_page = PendingPage {
            body: stored(u32::try_from(compressed_body.len()).unwrap(), None),
            ..values_page
        };
        let compressed_ready =
            ready(&buffers.prepare(compressed_page, &compressed_body, 8, 1, None));
        assert!(compressed_ready.in_scratch);
        assert_eq!(buffers.scratch, body);

        // Values that no count of the page's entries fills are an error at the page.
        let short_page = page(11, PageEncoding::Plain, format);
        assert_eq!(
            error(&buffers.prepare(short_page, &body[..11], 8, 1, None)),
            ReadError::ValuesSize {
                offset: PAGE_OFFSET,
                values: 8,
                expected: 32,
                found: 7,
            }
        );
    }

    #[test]
    fn a_v1_page_frames_its_levels_once_decompressed() {
        let mut body = vec![2, 0, 0, 0, 0x03, 0b0000_0101];
        body.extend(int32_bytes(&[7, 9]));
        let v1_page = page(14, PageEncoding::Plain, V1_RLE);
        let layout = PageLayout::new(0..0, 4..6, 6..14);
        let mut buffers = Buffers::new();
        let stored_ready = ready(&buffers.prepare(v1_page, &body, 8, 1, None));
        assert!(!stored_ready.in_scratch);
        assert_eq!(stored_ready.layout, layout);
        assert_eq!(stored_ready.levels.values(), PageValues::Some);

        let (compressed_page, compressed_body) = compressed(v1_page, &body);
        let compressed_ready =
            ready(&buffers.prepare(compressed_page, &compressed_body, 8, 1, None));
        assert!(compressed_ready.in_scratch);
        assert_eq!(compressed_ready.layout, layout);
        assert_eq!(buffers.scratch, body);

        // A levels length past the body.
        body[0] = 11;
        assert_eq!(
            error(&buffers.prepare(v1_page, &body, 8, 1, None)),
            ReadError::Page {
                offset: PAGE_OFFSET,
                source: PageError::LevelsTruncated {
                    needed: 15,
                    found: 14,
                },
            }
        );
    }

    #[test]
    fn a_v1_page_frames_its_repetition_levels_ahead_of_its_definition_levels() {
        // Two bytes of repetition levels, then one run of 4 definition levels of 2: every
        // entry valid.
        let mut body = vec![2, 0, 0, 0, 0x08, 0x00, 2, 0, 0, 0, 0x08, 0x02];
        body.extend(int32_bytes(&[1, 2, 3, 4]));
        let repeated_page = PendingPage {
            repetition_levels: Some(LevelsEncoding::Rle),
            ..page(28, PageEncoding::Plain, V1_RLE)
        };
        let plan = ChunkPlan {
            stored_form: StoredForm::Fixed(WIDTH_FOUR),
            values_decode: ValuesDecode::Fixed(WIDTH_FOUR),
            codes: None,
            type_encodings: TypeEncodings::None,
            definition_level_max: 2,
            repetition_level_max: 1,
            leaf_slot_definition_level: 2,
            codec: None,
        };
        let mut buffers = Buffers::new();
        let prepared = buffers.prepare_planned(repeated_page, &body, 4, plan, None);
        let repeated_ready = ready(&prepared);
        assert_eq!(repeated_ready.layout, PageLayout::new(4..6, 10..12, 12..28));
        assert_eq!(repeated_ready.levels.values(), PageValues::All);

        // A repetition-level length past the body.
        body[0] = 30;
        assert_eq!(
            error(&buffers.prepare_planned(repeated_page, &body, 4, plan, None)),
            ReadError::Page {
                offset: PAGE_OFFSET,
                source: PageError::LevelsTruncated {
                    needed: 34,
                    found: 28,
                },
            }
        );
    }

    #[test]
    fn bit_packed_levels_are_read_most_significant_bit_first() {
        // Both flat (1-bit) and nested (2-bit) `BIT_PACKED` levels are read in place
        // through `BitPackedMsb` without copying uncompressed pages into scratch.
        let mut flat_body = vec![0b1010_0000];
        flat_body.extend(int32_bytes(&[7, 9]));
        let flat_page = page(9, PageEncoding::Plain, V1_BIT_PACKED);
        let mut flat_buffers = Buffers::new();
        let flat_ready = ready(&flat_buffers.prepare(flat_page, &flat_body, 8, 1, None));
        assert!(!flat_ready.in_scratch);
        assert_eq!(flat_buffers.scratch, [0_u8; 0]);
        assert_eq!(flat_ready.layout, PageLayout::new(0..0, 0..1, 1..9));
        assert_eq!(flat_ready.levels.values(), PageValues::Some);

        // Nested levels are read where they are, 2 bits an entry: levels 2, 0, 2, 1, 2,
        // 2, 0, 0, four of them valid.
        let mut nested_body = vec![0b1000_1001, 0b1010_0000];
        nested_body.extend(int32_bytes(&[1, 2, 3, 4]));
        let nested_page = page(18, PageEncoding::Plain, V1_BIT_PACKED);
        let mut nested_buffers = Buffers::new();
        let nested_ready = ready(&nested_buffers.prepare(nested_page, &nested_body, 8, 2, None));
        assert!(!nested_ready.in_scratch);
        assert_eq!(nested_buffers.scratch, [0_u8; 0]);
        assert_eq!(nested_ready.layout, PageLayout::new(0..0, 0..2, 2..18));
        assert_eq!(nested_ready.levels.values(), PageValues::SomeOrNone);
    }
}
