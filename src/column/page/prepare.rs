//! Making a data page ready to decode: its stored body fetched and checksummed
//! ([`StoredBody`]), decompressed, framed into levels and values through `crate::page`,
//! and its levels classified and held to its values' size ([`PendingPage::prepare`]).

use super::ReadyPage;
use super::header::{PageEncoding, PageFormat, check_values_size};
use super::values::DeltaByteArrayState;
use crate::column::errors::DecodeError;
use crate::column::layout::{StoredForm, Target};
use crate::column::levels::{LevelsEncoding, PageLevels};
use crate::column::output::{ChunkBytes, Stopped};
use crate::encoding::rle::bit_width_for_max;
use crate::errors::ReadError;
use crate::page::{
    Codec, Codecs, PageLayout, decompress_section, ensure_scratch, frame_v1_bit_packed_body,
    frame_v1_nullable_body, verify_checksum,
};
use crate::primitives::fill_bits;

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

/// What a chunk's pages share, and the reader's reusable buffers for preparing and
/// decoding one.
pub(in crate::column) struct PrepareContext<'a> {
    /// How the chunk's PLAIN pages store a value.
    pub(in crate::column) stored_form: StoredForm,
    /// Maximum definition level of the chunk (`0` for required or dictionary pages).
    pub(in crate::column) definition_level_max: u8,
    pub(in crate::column) codecs: &'a mut Codecs,
    pub(in crate::column) scratch: &'a mut Vec<u8>,
    /// A `DELTA_BYTE_ARRAY` page's decoder and the value before its next, which outlive
    /// a page: a page that begins sets them.
    pub(in crate::column) delta_byte_array: &'a mut DeltaByteArrayState,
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
        value_count: u32,
        context: &mut PrepareContext<'_>,
        direct: Option<&mut Target<'_, '_>>,
    ) -> Result<Prepared, ReadError> {
        let Some(body) = self.body.fetch_and_verify(bytes)? else {
            return Ok(Prepared::Missing(self.body.missing_bytes()));
        };
        self.prepare_body(body, value_count, context, direct)
            .map_err(|err| err.into_read_error(self.body.page_offset))
    }

    /// [`Self::prepare`] after the body is fetched and verified.
    fn prepare_body(
        self,
        body: &[u8],
        value_count: u32,
        context: &mut PrepareContext<'_>,
        direct: Option<&mut Target<'_, '_>>,
    ) -> Result<Prepared, DecodeError> {
        // A required page is values alone, and a V2 page stores its levels uncompressed
        // ahead of its values. A V1 nullable page compresses both together.
        // `parse_page_header` found a V2 page's levels to fit both of its sizes.
        let (levels_start, levels_size, levels) = match self.format {
            PageFormat::V1Nullable => {
                return self.prepare_v1_nullable(body, value_count, context);
            }
            PageFormat::V1BitPackedNullable => {
                return self.prepare_v1_bit_packed(body, value_count, context);
            }
            PageFormat::Required => (0, 0, PageLevels::AllValid),
            PageFormat::V2Nullable {
                rep_levels_size,
                def_levels_size,
            } => {
                let levels_size = rep_levels_size + def_levels_size;
                let levels = classify_levels(
                    &body[rep_levels_size as usize..levels_size as usize],
                    LevelsEncoding::Rle,
                    context.definition_level_max,
                    self.uncompressed_size - levels_size,
                    value_count,
                    context.stored_form,
                    self.encoding,
                )?;
                (rep_levels_size, levels_size, levels)
            }
        };
        let layout = PageLayout {
            levels_start,
            values_start: levels_size,
            values_end: self.uncompressed_size,
        };
        let Some(codec) = self.codec else {
            return ReadyPage::new(
                false,
                layout,
                levels,
                self.encoding,
                body,
                value_count,
                context.delta_byte_array,
            )
            .map(Prepared::Ready);
        };
        let (stored_levels, stored_values) = body.split_at(levels_size as usize);
        if let Some(target) = direct
            && self.encoding == PageEncoding::Plain
            && matches!(levels, PageLevels::AllValid)
        {
            decompress_section(context.codecs, codec, stored_values, target.values)?;
            if let Some(validity) = target.validity.as_deref_mut() {
                fill_bits(validity, target.bit_offset, target.row_count, true);
            }
            return Ok(Prepared::Written);
        }
        let scratch = ensure_scratch(context.scratch, self.uncompressed_size as usize);
        let (scratch_levels, scratch_values) = scratch.split_at_mut(levels_size as usize);
        scratch_levels.copy_from_slice(stored_levels);
        decompress_section(context.codecs, codec, stored_values, scratch_values)?;
        ReadyPage::new(
            true,
            layout,
            levels,
            self.encoding,
            scratch,
            value_count,
            context.delta_byte_array,
        )
        .map(Prepared::Ready)
    }

    /// Prepares a V1 nullable page with `RLE` levels, which are found only once the body
    /// is decompressed.
    fn prepare_v1_nullable(
        self,
        body: &[u8],
        value_count: u32,
        context: &mut PrepareContext<'_>,
    ) -> Result<Prepared, DecodeError> {
        let buf: &[u8] = if let Some(codec) = self.codec {
            let scratch = ensure_scratch(context.scratch, self.uncompressed_size as usize);
            decompress_section(context.codecs, codec, body, scratch)?;
            scratch
        } else {
            body
        };
        let layout = frame_v1_nullable_body(buf)?;
        let levels = classify_levels(
            layout.slices(buf).0,
            LevelsEncoding::Rle,
            context.definition_level_max,
            layout.values_bytes(),
            value_count,
            context.stored_form,
            self.encoding,
        )?;
        let in_scratch = self.codec.is_some();
        ReadyPage::new(
            in_scratch,
            layout,
            levels,
            self.encoding,
            buf,
            value_count,
            context.delta_byte_array,
        )
        .map(Prepared::Ready)
    }

    /// Prepares a V1 nullable page whose definition levels are in the deprecated
    /// `BIT_PACKED` encoding.
    ///
    /// For flat columns (`definition_level_max == 1`), the bits of each level byte are
    /// reversed in place in the scratch buffer so the levels become a standard 1-bit
    /// LSB-first bit-packed run. For nested columns (`definition_level_max >= 2`),
    /// [`BitPackedMsb`](crate::encoding::rle::BitPackedMsb) reads the MSB-first stream
    /// directly without copying uncompressed pages.
    fn prepare_v1_bit_packed(
        self,
        body: &[u8],
        value_count: u32,
        context: &mut PrepareContext<'_>,
    ) -> Result<Prepared, DecodeError> {
        let definition_level_max = context.definition_level_max;
        if definition_level_max == 1 {
            let scratch = ensure_scratch(context.scratch, self.uncompressed_size as usize);
            if let Some(codec) = self.codec {
                decompress_section(context.codecs, codec, body, scratch)?;
            } else {
                // A page stored as it is has its two sizes equal (`parse_page_header`).
                scratch.copy_from_slice(body);
            }
            let layout = frame_v1_bit_packed_body(scratch, value_count, 1)?;
            for byte in &mut scratch[..layout.values_start as usize] {
                *byte = byte.reverse_bits();
            }
            let levels = classify_levels(
                layout.slices(scratch).0,
                LevelsEncoding::BitPackedReversed,
                1,
                layout.values_bytes(),
                value_count,
                context.stored_form,
                self.encoding,
            )?;
            return ReadyPage::new(
                true,
                layout,
                levels,
                self.encoding,
                scratch,
                value_count,
                context.delta_byte_array,
            )
            .map(Prepared::Ready);
        }
        let buf: &[u8] = if let Some(codec) = self.codec {
            let scratch = ensure_scratch(context.scratch, self.uncompressed_size as usize);
            decompress_section(context.codecs, codec, body, scratch)?;
            scratch
        } else {
            body
        };
        let layout =
            frame_v1_bit_packed_body(buf, value_count, bit_width_for_max(definition_level_max))?;
        let levels = classify_levels(
            layout.slices(buf).0,
            LevelsEncoding::BitPackedMsb,
            definition_level_max,
            layout.values_bytes(),
            value_count,
            context.stored_form,
            self.encoding,
        )?;
        let in_scratch = self.codec.is_some();
        ReadyPage::new(
            in_scratch,
            layout,
            levels,
            self.encoding,
            buf,
            value_count,
            context.delta_byte_array,
        )
        .map(Prepared::Ready)
    }
}

/// Classifies a nullable page's definition levels and checks its `values_size` bytes of
/// values against them.
fn classify_levels(
    levels: &[u8],
    levels_encoding: LevelsEncoding,
    definition_level_max: u8,
    values_size: u32,
    value_count: u32,
    stored_form: StoredForm,
    encoding: PageEncoding,
) -> Result<PageLevels, DecodeError> {
    let levels = PageLevels::classify(levels, levels_encoding, definition_level_max, value_count)?;
    check_values_size(
        levels.values(),
        value_count,
        stored_form,
        encoding,
        values_size,
    )?;
    Ok(levels)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::column::layout::PageValues;
    use crate::column::layout::dictionary::DictionaryValues;
    use crate::encoding::WIDTH_FOUR;
    use crate::errors::PageError;

    /// Where in the file the page's header is.
    const PAGE_OFFSET: u64 = 40;
    /// Where in the file the page's body is.
    const BODY_OFFSET: u64 = 64;

    /// The reader's buffers a page is prepared with.
    struct Buffers {
        codecs: Codecs,
        scratch: Vec<u8>,
        delta_byte_array: DeltaByteArrayState,
    }

    impl Buffers {
        fn new() -> Self {
            Self {
                codecs: Codecs::new(),
                scratch: Vec::new(),
                delta_byte_array: DeltaByteArrayState::default(),
            }
        }

        /// Prepares `page`, whose stored body `body` holds in full or in part, as a page of
        /// `value_count` `INT32` rows of a chunk whose levels go up to
        /// `definition_level_max`.
        fn prepare(
            &mut self,
            page: PendingPage,
            body: &[u8],
            value_count: u32,
            definition_level_max: u8,
            direct: Option<&mut Target<'_, '_>>,
        ) -> Result<Prepared, ReadError> {
            let mut context = PrepareContext {
                stored_form: StoredForm::Fixed(WIDTH_FOUR),
                definition_level_max,
                codecs: &mut self.codecs,
                scratch: &mut self.scratch,
                delta_byte_array: &mut self.delta_byte_array,
            };
            let bytes = ChunkBytes::new(body, BODY_OFFSET);
            page.prepare(bytes, value_count, &mut context, direct)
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
    const fn page(size: u32, encoding: PageEncoding, format: PageFormat) -> PendingPage {
        PendingPage {
            body: stored(size, None),
            uncompressed_size: size,
            codec: None,
            encoding,
            format,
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
        let stored_page = page(16, PageEncoding::Plain, PageFormat::Required);
        let mut buffers = Buffers::new();
        let layout = PageLayout {
            levels_start: 0,
            values_start: 0,
            values_end: 16,
        };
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

        // ...or straight into a target that takes it whole, whose validity it fills.
        let mut direct_buffers = Buffers::new();
        let mut output = [0_u8; 16];
        let mut validity = [0_u8; 1];
        let mut target = Target {
            values: &mut output,
            offsets: &mut [],
            validity: Some(&mut validity),
            ancestors: &mut [],
            bit_offset: 2,
            base_offset: 0,
            row_count: 4,
        };
        let prepared = direct_buffers.prepare(compressed_page, &body, 4, 0, Some(&mut target));
        assert!(matches!(prepared, Ok(Prepared::Written)));
        assert_eq!(output[..], values[..]);
        assert_eq!(validity, [0b0011_1100]);
        assert_eq!(direct_buffers.scratch, [0_u8; 0]);
    }

    #[test]
    fn a_v2_page_has_its_levels_classified_and_held_to_its_values() {
        // Two bytes of repetition levels, passed over, then one bit-packed group of
        // definition levels with rows 0 and 2 valid.
        let mut body = vec![0, 0, 0x03, 0b0000_0101];
        body.extend(int32_bytes(&[7, 9]));
        let format = PageFormat::V2Nullable {
            rep_levels_size: 2,
            def_levels_size: 2,
        };
        let v2_page = page(12, PageEncoding::Plain, format);
        let mut buffers = Buffers::new();
        let stored_ready = ready(&buffers.prepare(v2_page, &body, 8, 1, None));
        assert!(!stored_ready.in_scratch);
        assert_eq!(
            stored_ready.layout,
            PageLayout {
                levels_start: 2,
                values_start: 4,
                values_end: 12,
            }
        );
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

        // Values that no count of the page's rows fills are an error at the page.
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
        let v1_page = page(14, PageEncoding::Plain, PageFormat::V1Nullable);
        let layout = PageLayout {
            levels_start: 4,
            values_start: 6,
            values_end: 14,
        };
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
    fn bit_packed_levels_are_read_most_significant_bit_first() {
        // Flat levels are reversed into least-significant-bit-first order in the scratch:
        // rows 0 and 2 valid.
        let mut flat_body = vec![0b1010_0000];
        flat_body.extend(int32_bytes(&[7, 9]));
        let flat_page = page(9, PageEncoding::Plain, PageFormat::V1BitPackedNullable);
        let mut flat_buffers = Buffers::new();
        let flat_ready = ready(&flat_buffers.prepare(flat_page, &flat_body, 8, 1, None));
        assert!(flat_ready.in_scratch);
        assert_eq!(flat_buffers.scratch[0], 0b0000_0101);
        assert_eq!(flat_buffers.scratch[1..], flat_body[1..]);
        assert_eq!(flat_ready.levels.values(), PageValues::Some);

        // Nested levels are read where they are, 2 bits a row: levels 2, 0, 2, 1, 2, 2,
        // 0, 0, four of them valid.
        let mut nested_body = vec![0b1000_1001, 0b1010_0000];
        nested_body.extend(int32_bytes(&[1, 2, 3, 4]));
        let nested_page = page(18, PageEncoding::Plain, PageFormat::V1BitPackedNullable);
        let mut nested_buffers = Buffers::new();
        let nested_ready = ready(&nested_buffers.prepare(nested_page, &nested_body, 8, 2, None));
        assert!(!nested_ready.in_scratch);
        assert_eq!(nested_buffers.scratch, [0_u8; 0]);
        assert_eq!(
            nested_ready.layout,
            PageLayout {
                levels_start: 0,
                values_start: 2,
                values_end: 18,
            }
        );
        assert_eq!(nested_ready.levels.values(), PageValues::SomeOrNone);
    }

    #[test]
    fn page_layout_keeps_encoding_prefixes_inside_values() {
        let mut buffers = Buffers::new();
        // A dictionary-encoded page's 1-byte bit width stays inside the raw values slice.
        let dictionary = PageEncoding::Dictionary(DictionaryValues::Fixed(WIDTH_FOUR));
        let dictionary_page = page(3, dictionary, PageFormat::Required);
        let dictionary_ready =
            ready(&buffers.prepare(dictionary_page, &[2, 0x02, 0b1110_0100], 4, 0, None));
        assert_eq!(
            dictionary_ready.layout,
            PageLayout {
                levels_start: 0,
                values_start: 0,
                values_end: 3,
            }
        );
        // An `RLE` `BOOLEAN` page's 4-byte stream length stays inside the raw values slice.
        let boolean_page = page(6, PageEncoding::RleBoolean, PageFormat::Required);
        let boolean_ready = ready(&buffers.prepare(boolean_page, &[2, 0, 0, 0, 16, 1], 8, 0, None));
        assert_eq!(
            boolean_ready.layout,
            PageLayout {
                levels_start: 0,
                values_start: 0,
                values_end: 6,
            }
        );
    }
}
