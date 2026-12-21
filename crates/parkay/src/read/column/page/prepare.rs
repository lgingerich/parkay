//! Making a data page ready to decode: its stored body fetched and checksummed
//! ([`StoredBody`]), decompressed, framed into levels and values through `crate::page`,
//! and its levels classified and held to its values' size ([`PendingPage::prepare_ready`],
//! [`PendingPage::prepare_or_direct`]).

use super::header::{PageEncoding, PageFormat, check_values_size};
use super::values::ValuesState;
use super::{BodyStorage, ReaderBuffers, ReadyPage};
#[cfg(feature = "encryption")]
use crate::crypto::{CipherMode, ColumnDecryptor, PageAad};
use crate::encoding::rle::bit_width_for_max;
#[cfg(feature = "encryption")]
use crate::errors::PageError;
use crate::errors::{PageReadError, ReadError};
use crate::page::{
    Codec, LevelsEncoding, PageLayout, V1Levels, V1LevelsFormat, decompress_section,
    ensure_scratch_arc, frame_v1_body, frame_v2_body, verify_checksum,
};
use crate::read::column::chunk::ChunkPlan;
use crate::read::column::levels::{PageLevels, RepetitionLevels};
use crate::read::column::output::{ChunkBytes, Stopped};

/// Verifies any CTR-mode CRC-32 checksum over the serialized on-disk bytes `raw` (per
/// `format/parquet.thrift`, `PageHeader.crc` covers compressed + encrypted bytes) and
/// decrypts the page body into `decrypt_buf`.
#[cfg(feature = "encryption")]
pub(super) fn decrypt_and_verify_body(
    dec: &ColumnDecryptor,
    page: PageAad,
    raw: &[u8],
    crc: Option<u32>,
    aad_buf: &mut Vec<u8>,
    decrypt_buf: &mut Vec<u8>,
) -> Result<(), PageError> {
    if dec.cipher_mode() == CipherMode::AesGcmCtrV1
        && let Some(expected) = crc
    {
        verify_checksum(raw, expected)?;
    }
    dec.decrypt_page_body(page, raw, aad_buf, decrypt_buf)
        .map_err(PageError::Crypto)
}

/// Where a page's stored body is in the file, and the checksum it must match.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(in crate::read::column) struct StoredBody {
    /// Offset in the file of the page's header, for error reporting.
    pub(in crate::read::column) page_offset: u64,
    /// Offset in the file of the body.
    pub(in crate::read::column) offset: u64,
    /// Stored byte length of the body (`header.compressed_size`).
    pub(in crate::read::column) size: u32,
    /// The CRC-32 the stored body must match, when the header has one and verification is
    /// on.
    pub(in crate::read::column) crc: Option<u32>,
    /// Parquet Modular Encryption AAD identity for this page, when encrypted.
    #[cfg(feature = "encryption")]
    pub(in crate::read::column) encryption: Option<PageAad>,
}

impl StoredBody {
    /// Whether this page's body is encrypted.
    #[cfg_attr(
        not(feature = "encryption"),
        expect(
            clippy::unused_self,
            reason = "inspects self.encryption when the encryption feature is enabled"
        )
    )]
    pub(in crate::read::column) const fn is_encrypted(&self) -> bool {
        #[cfg(feature = "encryption")]
        {
            self.encryption.is_some()
        }
        #[cfg(not(feature = "encryption"))]
        {
            false
        }
    }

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
    pub(super) fn fetch_and_verify(
        self,
        bytes: ChunkBytes<'_>,
    ) -> Result<Option<&[u8]>, ReadError> {
        let Some(body) = self.fetch(bytes) else {
            return Ok(None);
        };
        if let Some(expected) = self.crc {
            verify_checksum(body, expected)
                .map_err(|source| ReadError::page(self.page_offset, source))?;
        }
        Ok(Some(body))
    }
}

/// Which level sections a data page carries and how they are encoded.
///
/// A repeated field always adds a definition level in Parquet, so repetition levels cannot
/// exist without definition levels.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum PageLevelsEncoding {
    /// Required flat column (or dictionary page): no level sections.
    None,
    /// Nullable non-repeated column: definition levels only.
    Definition(LevelsEncoding),
    /// Repeated column: both definition and repetition levels.
    Repeated {
        definition: LevelsEncoding,
        repetition: LevelsEncoding,
    },
}

impl PageLevelsEncoding {
    #[inline]
    pub(super) const fn definition(self) -> Option<LevelsEncoding> {
        match self {
            Self::None => None,
            Self::Definition(def)
            | Self::Repeated {
                definition: def, ..
            } => Some(def),
        }
    }

    #[inline]
    pub(super) const fn repetition(self) -> Option<LevelsEncoding> {
        match self {
            Self::None | Self::Definition(_) => None,
            Self::Repeated { repetition, .. } => Some(repetition),
        }
    }

    #[inline]
    pub(super) const fn has_levels(self) -> bool {
        !matches!(self, Self::None)
    }
}

/// What a data page's header says about its body.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(in crate::read::column) struct PendingPage {
    pub(super) body: StoredBody,
    /// Uncompressed byte length of the page body (`header.uncompressed_size`).
    pub(super) uncompressed_size: u32,
    /// How the page body (or V2 values section) is compressed, or `None` when it is
    /// stored as it is.
    pub(super) codec: Option<Codec>,
    /// How the page's values are encoded.
    pub(in crate::read::column) encoding: PageEncoding,
    /// On-disk body layout.
    pub(super) format: PageFormat,
    /// Which level sections the page stores and how they are encoded.
    pub(super) levels: PageLevelsEncoding,
}

/// Outcome of [`PendingPage::prepare_or_direct`].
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
    /// decompressed into scratch if need be, its levels classified, its sizes checked.
    /// Returns `Ok(None)` when `bytes` does not hold the page's stored body.
    ///
    /// Kept out of line: it runs once per page, and inlining it into the per-batch
    /// read loop spills that loop's state to the stack (measured: `int32_small_pages`).
    #[inline(never)]
    pub(super) fn prepare_ready(
        self,
        bytes: ChunkBytes<'_>,
        entry_count: u32,
        plan: ChunkPlan,
        buffers: &mut ReaderBuffers<'_>,
        existing_repetition: Option<RepetitionLevels>,
    ) -> Result<Option<ReadyPage>, ReadError> {
        #[cfg(feature = "encryption")]
        if let (Some(dec), Some(page_aad)) = (buffers.decryptor, self.body.encryption) {
            let Some(raw) = self.body.fetch(bytes) else {
                return Ok(None);
            };
            let ready = self
                .prepare_encrypted_body(
                    raw,
                    page_aad,
                    entry_count,
                    plan,
                    buffers,
                    dec,
                    existing_repetition,
                )
                .map_err(|source| ReadError::page(self.body.page_offset, source))?;
            return Ok(Some(ready));
        }
        let Some(body) = self.body.fetch_and_verify(bytes)? else {
            return Ok(None);
        };
        let ready = self
            .prepare_ready_body(body, entry_count, plan, buffers, existing_repetition)
            .map_err(|source| ReadError::page(self.body.page_offset, source))?;
        Ok(Some(ready))
    }

    /// Like [`Self::prepare_ready`], except a compressed PLAIN page with no nulls is
    /// decompressed straight into `direct` instead of the scratch, saving the copy out
    /// of the scratch (measured at up to 2.5x on values a codec cannot shrink;
    /// `docs/perf/column-read.md`).
    ///
    /// Kept out of line for the same reason as [`Self::prepare_ready`].
    #[inline(never)]
    pub(super) fn prepare_or_direct(
        self,
        bytes: ChunkBytes<'_>,
        entry_count: u32,
        plan: ChunkPlan,
        buffers: &mut ReaderBuffers<'_>,
        direct: &mut [u8],
    ) -> Result<Prepared, ReadError> {
        #[cfg(feature = "encryption")]
        if let (Some(dec), Some(page_aad)) = (buffers.decryptor, self.body.encryption) {
            let Some(raw) = self.body.fetch(bytes) else {
                return Ok(Prepared::Missing(self.body.missing_bytes()));
            };
            return self
                .prepare_encrypted_body(raw, page_aad, entry_count, plan, buffers, dec, None)
                .map(Prepared::Ready)
                .map_err(|source| ReadError::page(self.body.page_offset, source));
        }
        let Some(body) = self.body.fetch_and_verify(bytes)? else {
            return Ok(Prepared::Missing(self.body.missing_bytes()));
        };
        self.prepare_or_direct_body(body, entry_count, plan, buffers, direct)
            .map_err(|source| ReadError::page(self.body.page_offset, source))
    }

    /// Whether this is a version 2 data page (which always begins on a row boundary and
    /// stores its row count in its header).
    pub(super) const fn is_v2(&self) -> bool {
        matches!(self.format, PageFormat::V2(_))
    }

    /// Frames uncompressed levels ahead of decompression (a V2 page's, or any page's when
    /// uncompressed), returning the byte offset where compressed data starts and the
    /// framed sections if levels were not compressed.
    fn frame_if_uncompressed_levels(
        self,
        body: &[u8],
        entry_count: u32,
        plan: ChunkPlan,
        existing_repetition: Option<RepetitionLevels>,
    ) -> Result<(u32, Option<(PageLayout, PageLevels, RepetitionLevels)>), PageReadError> {
        // The bytes stored ahead of the compressed ones: a V2 page's levels.
        let compressed_start = match self.format {
            PageFormat::V1 => 0,
            PageFormat::V2(sizes) => sizes.repetition_levels_size + sizes.definition_levels_size,
        };
        let are_levels_compressed = self.codec.is_some()
            && matches!(self.format, PageFormat::V1)
            && self.levels.has_levels();
        let framed = if are_levels_compressed {
            None
        } else {
            Some(self.frame(body, entry_count, plan, existing_repetition)?)
        };
        Ok((compressed_start, framed))
    }

    /// Decrypts an encrypted data page body into `buffers.decrypt_buf`, verifies any CTR
    /// CRC-32 checksum on the serialized on-disk bytes, and delegates framing/decompression
    /// to [`Self::finish_ready`] (always materializing into `buffers.scratch`).
    #[cfg(feature = "encryption")]
    #[expect(
        clippy::too_many_arguments,
        reason = "internal helper sharing finish_ready with prepare_ready_body"
    )]
    fn prepare_encrypted_body(
        self,
        raw: &[u8],
        page_aad: PageAad,
        entry_count: u32,
        plan: ChunkPlan,
        buffers: &mut ReaderBuffers<'_>,
        dec: &ColumnDecryptor,
        existing_repetition: Option<RepetitionLevels>,
    ) -> Result<ReadyPage, PageReadError> {
        decrypt_and_verify_body(
            dec,
            page_aad,
            raw,
            self.body.crc,
            buffers.aad_buf,
            buffers.decrypt_buf,
        )?;
        let decrypted = buffers.decrypt_buf.as_slice();
        let (compressed_start, framed) =
            self.frame_if_uncompressed_levels(decrypted, entry_count, plan, existing_repetition)?;
        self.finish_ready_from_decrypted(compressed_start, framed, entry_count, plan, buffers)
    }

    #[cfg(feature = "encryption")]
    fn finish_ready_from_decrypted(
        self,
        compressed_start: u32,
        framed: Option<(PageLayout, PageLevels, RepetitionLevels)>,
        entry_count: u32,
        plan: ChunkPlan,
        buffers: &mut ReaderBuffers<'_>,
    ) -> Result<ReadyPage, PageReadError> {
        let decrypted = buffers.decrypt_buf.as_slice();
        let scratch = ensure_scratch_arc(buffers.scratch, self.uncompressed_size as usize);
        if let Some(codec) = self.codec {
            let start = compressed_start as usize;
            if start > 0 {
                scratch[..start].copy_from_slice(&decrypted[..start]);
            }
            decompress_section(
                buffers.codecs,
                codec,
                &decrypted[start..],
                &mut scratch[start..],
            )?;
        } else {
            if decrypted.len() != self.uncompressed_size as usize {
                return Err(PageError::DecompressedSize {
                    expected: self.uncompressed_size,
                    found: decrypted.len() as u64,
                }
                .into());
            }
            scratch.copy_from_slice(decrypted);
        }
        self.finalize_ready(
            BodyStorage::ScratchWhole,
            &[],
            framed,
            entry_count,
            plan,
            buffers,
        )
    }

    /// [`Self::prepare_ready`] after the body is fetched and verified.
    fn prepare_ready_body(
        self,
        body: &[u8],
        entry_count: u32,
        plan: ChunkPlan,
        buffers: &mut ReaderBuffers<'_>,
        existing_repetition: Option<RepetitionLevels>,
    ) -> Result<ReadyPage, PageReadError> {
        let (compressed_start, framed) =
            self.frame_if_uncompressed_levels(body, entry_count, plan, existing_repetition)?;
        self.finish_ready(body, compressed_start, framed, entry_count, plan, buffers)
    }

    /// [`Self::prepare_or_direct`] after the body is fetched and verified: levels stored
    /// as they are (V2, or uncompressed) are framed first so a compressed all-valid PLAIN
    /// page can decompress straight into `direct`, the one early exit.
    fn prepare_or_direct_body(
        self,
        body: &[u8],
        entry_count: u32,
        plan: ChunkPlan,
        buffers: &mut ReaderBuffers<'_>,
        direct: &mut [u8],
    ) -> Result<Prepared, PageReadError> {
        let (compressed_start, framed) =
            self.frame_if_uncompressed_levels(body, entry_count, plan, None)?;
        if let Some(codec) = self.codec
            && self.encoding == PageEncoding::Plain
            && matches!(
                framed,
                Some((_, PageLevels::AllValid, RepetitionLevels::None))
            )
        {
            let (_, compressed) = body.split_at(compressed_start as usize);
            decompress_section(buffers.codecs, codec, compressed, direct)?;
            return Ok(Prepared::Written);
        }
        self.finish_ready(body, compressed_start, framed, entry_count, plan, buffers)
            .map(Prepared::Ready)
    }

    /// Decompresses into scratch if needed, frames compressed V1 levels if not already
    /// framed, and starts the values cursor.
    fn finish_ready(
        self,
        body: &[u8],
        compressed_start: u32,
        framed: Option<(PageLayout, PageLevels, RepetitionLevels)>,
        entry_count: u32,
        plan: ChunkPlan,
        buffers: &mut ReaderBuffers<'_>,
    ) -> Result<ReadyPage, PageReadError> {
        let storage = if let Some(codec) = self.codec {
            let compressed = &body[compressed_start as usize..];
            if compressed_start > 0 {
                let values_size = (self.uncompressed_size - compressed_start) as usize;
                let scratch_values = ensure_scratch_arc(buffers.scratch, values_size);
                decompress_section(buffers.codecs, codec, compressed, scratch_values)?;
                BodyStorage::ScratchValues
            } else {
                let scratch = ensure_scratch_arc(buffers.scratch, self.uncompressed_size as usize);
                decompress_section(buffers.codecs, codec, compressed, scratch)?;
                BodyStorage::ScratchWhole
            }
        } else {
            BodyStorage::Stored
        };
        self.finalize_ready(storage, body, framed, entry_count, plan, buffers)
    }

    fn finalize_ready(
        self,
        storage: BodyStorage,
        body: &[u8],
        framed: Option<(PageLayout, PageLevels, RepetitionLevels)>,
        entry_count: u32,
        plan: ChunkPlan,
        buffers: &mut ReaderBuffers<'_>,
    ) -> Result<ReadyPage, PageReadError> {
        let (layout, levels, repetition_levels) = if let Some(framed) = framed {
            framed
        } else {
            debug_assert_eq!(storage, BodyStorage::ScratchWhole);
            self.frame(
                &buffers.scratch[..self.uncompressed_size as usize],
                entry_count,
                plan,
                None,
            )?
        };
        let slices = storage.resolve(layout, body, buffers.scratch);
        let values = ValuesState::begin(
            self.encoding,
            slices.values,
            levels.values(),
            entry_count,
            buffers.values.delta_byte_array,
            #[cfg(feature = "frse")]
            buffers.values.frse_scratch,
        )?;
        Ok(ReadyPage {
            storage,
            layout,
            levels,
            repetition_levels,
            values,
        })
    }

    /// Frames the page's body, of which `buf` holds at least the levels, and classifies
    /// its definition levels, checking its values' size against them.
    fn frame(
        self,
        buf: &[u8],
        entry_count: u32,
        plan: ChunkPlan,
        existing_repetition: Option<RepetitionLevels>,
    ) -> Result<(PageLayout, PageLevels, RepetitionLevels), PageReadError> {
        let layout = match (self.format, self.levels) {
            (PageFormat::V1, PageLevelsEncoding::None) => {
                PageLayout::values_only(self.uncompressed_size)
            }
            (PageFormat::V1, PageLevelsEncoding::Definition(def_encoding)) => {
                let levels = V1Levels {
                    repetition_levels: None,
                    definition_levels: Some(V1LevelsFormat::new(
                        def_encoding,
                        bit_width_for_max(plan.definition_level_max),
                    )),
                };
                frame_v1_body(buf, entry_count, levels)?
            }
            (
                PageFormat::V1,
                PageLevelsEncoding::Repeated {
                    definition,
                    repetition,
                },
            ) => {
                let levels = V1Levels {
                    repetition_levels: Some(V1LevelsFormat::new(
                        repetition,
                        bit_width_for_max(plan.repetition_level_max),
                    )),
                    definition_levels: Some(V1LevelsFormat::new(
                        definition,
                        bit_width_for_max(plan.definition_level_max),
                    )),
                };
                frame_v1_body(buf, entry_count, levels)?
            }
            (PageFormat::V2(sizes), _) => frame_v2_body(sizes, self.uncompressed_size)?,
        };
        let Some(encoding) = self.levels.definition() else {
            return Ok((layout, PageLevels::AllValid, RepetitionLevels::None));
        };
        let levels = PageLevels::classify(
            layout.definition_levels(buf),
            encoding,
            plan.definition_level_max,
            entry_count,
        )?;
        let repetition_levels = if let Some(repetition) = existing_repetition {
            repetition
        } else {
            match self.levels.repetition() {
                Some(rep_encoding) => {
                    let rep_bytes = layout.repetition_levels(buf);
                    let repetition = RepetitionLevels::new(
                        rep_bytes,
                        rep_encoding,
                        plan.repetition_level_max,
                        entry_count,
                    )?;
                    if matches!(self.format, PageFormat::V2(_)) {
                        repetition.check_starts_row(rep_bytes, plan.repetition_level_max)?;
                    }
                    repetition
                }
                None => RepetitionLevels::None,
            }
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
    use std::sync::Arc;

    use super::*;
    use crate::encoding::WIDTH_FOUR;
    use crate::page::Codecs;
    use crate::read::column::chunk::TypeEncodings;
    use crate::read::column::layout::dictionary::{DictionaryBuffer, IndexBuf};
    use crate::read::column::layout::{StoredForm, ValuesDecode};
    use crate::read::column::page::values::{DeltaByteArrayState, ValuesBuffers};

    /// How a page's body is laid out, and its definition levels stored.
    type Body = (PageFormat, Option<LevelsEncoding>);

    const V1_REQUIRED: Body = (PageFormat::V1, None);

    /// Where in the file the page's header is.
    const PAGE_OFFSET: u64 = 40;
    /// Where in the file the page's body is.
    const BODY_OFFSET: u64 = 64;

    /// The reader's buffers a page is prepared with.
    struct Buffers {
        codecs: Codecs,
        scratch: Arc<Vec<u8>>,
        dictionary: DictionaryBuffer,
        delta_byte_array: DeltaByteArrayState,
        dense_staging: Vec<u8>,
        index_buf: Option<Box<IndexBuf>>,
        alp_unsorted_scratch: Vec<u32>,
        #[cfg(feature = "frse")]
        frse_scratch: crate::read::column::page::FrseScratch,
        #[cfg(feature = "frse")]
        frse_selection_scratch: crate::read::column::page::FrseSelectionScratch,
    }

    impl Buffers {
        fn new() -> Self {
            Self {
                codecs: Codecs::new(),
                scratch: Arc::new(Vec::new()),
                dictionary: DictionaryBuffer::default(),
                delta_byte_array: DeltaByteArrayState::default(),
                dense_staging: Vec::new(),
                index_buf: None,
                alp_unsorted_scratch: Vec::new(),
                #[cfg(feature = "frse")]
                frse_scratch: crate::read::column::page::FrseScratch::default(),
                #[cfg(feature = "frse")]
                frse_selection_scratch: crate::read::column::page::FrseSelectionScratch::default(),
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
                compare_order: crate::read::column::chunk::CompareOrder::SignedInt32,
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
            #[cfg(feature = "encryption")]
            let (mut decrypt_buf, mut aad_buf) = (Vec::new(), Vec::new());
            let mut buffers = ReaderBuffers {
                codecs: &mut self.codecs,
                scratch: &mut self.scratch,
                values: ValuesBuffers {
                    dictionary: &self.dictionary,
                    delta_byte_array: &mut self.delta_byte_array,
                    dense_staging: &mut self.dense_staging,
                    index_buf: &mut self.index_buf,
                    alp_unsorted_scratch: &mut self.alp_unsorted_scratch,
                    #[cfg(feature = "frse")]
                    frse_scratch: &mut self.frse_scratch,
                    #[cfg(feature = "frse")]
                    frse_selection_scratch: &mut self.frse_selection_scratch,
                },
                #[cfg(feature = "encryption")]
                decryptor: None,
                #[cfg(feature = "encryption")]
                decrypt_buf: &mut decrypt_buf,
                #[cfg(feature = "encryption")]
                aad_buf: &mut aad_buf,
            };
            let bytes = ChunkBytes::new(body, BODY_OFFSET);
            match direct {
                Some(direct) => {
                    page.prepare_or_direct(bytes, entry_count, plan, &mut buffers, direct)
                }
                None => match page.prepare_ready(bytes, entry_count, plan, &mut buffers, None)? {
                    Some(ready) => Ok(Prepared::Ready(ready)),
                    None => Ok(Prepared::Missing(page.body.missing_bytes())),
                },
            }
        }
    }

    const fn stored(size: u32, crc: Option<u32>) -> StoredBody {
        StoredBody {
            page_offset: PAGE_OFFSET,
            offset: BODY_OFFSET,
            size,
            crc,
            #[cfg(feature = "encryption")]
            encryption: None,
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
            levels: match definition_levels {
                Some(enc) => PageLevelsEncoding::Definition(enc),
                None => PageLevelsEncoding::None,
            },
        }
    }

    /// `page` with its body of `plain` compressed by Snappy, and that body.
    #[cfg(feature = "snappy")]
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

    #[test]
    fn a_required_page_is_read_where_it_is_stored_unless_compressed() {
        let values = int32_bytes(&[1, 2, 3, 4]);
        let stored_page = page(16, PageEncoding::Plain, V1_REQUIRED);
        let mut buffers = Buffers::new();
        let layout = PageLayout::values_only(16);
        assert_eq!(
            ready(&buffers.prepare(stored_page, &values, 4, 0, None)),
            ReadyPage::plain(BodyStorage::Stored, layout, PageLevels::AllValid)
        );
        assert_eq!(buffers.scratch.as_slice(), [0_u8; 0]);
        match buffers.prepare(stored_page, &values[..15], 4, 0, None) {
            Ok(Prepared::Missing(stop)) => assert_eq!(stop, stored_page.body.missing_bytes()),
            _ => panic!("the body is not all there"),
        }

        #[cfg(feature = "snappy")]
        {
            // A compressed page is decompressed into the scratch...
            let (compressed_page, body) = compressed(stored_page, &values);
            assert_eq!(
                ready(&buffers.prepare(compressed_page, &body, 4, 0, None)),
                ReadyPage::plain(BodyStorage::ScratchWhole, layout, PageLevels::AllValid)
            );
            assert_eq!(buffers.scratch.as_slice(), values.as_slice());

            // ...or straight into a caller values slice that takes it whole.
            let mut direct_buffers = Buffers::new();
            let mut output = [0_u8; 16];
            let prepared = direct_buffers.prepare(compressed_page, &body, 4, 0, Some(&mut output));
            assert!(matches!(prepared, Ok(Prepared::Written)));
            assert_eq!(output[..], values[..]);
            assert_eq!(direct_buffers.scratch.as_slice(), [0_u8; 0]);
        }
    }

    #[cfg(feature = "snappy")]
    #[test]
    fn compressed_v2_nullable_page_keeps_levels_out_of_scratch() {
        // 4 entries: [10, null, 20, 30] -> def levels bit-packed [1, 0, 1, 1] = 0b0000_1101.
        let def_levels = [0x03_u8, 0b0000_1101];
        let plain_values = int32_bytes(&[10, 20, 30]);
        let compressed_values = snap::raw::Encoder::new()
            .compress_vec(&plain_values)
            .unwrap();
        let mut body = Vec::new();
        body.extend_from_slice(&def_levels);
        body.extend_from_slice(&compressed_values);

        let uncompressed_size = u32::try_from(def_levels.len() + plain_values.len()).unwrap();
        let v2_page = PendingPage {
            body: stored(u32::try_from(body.len()).unwrap(), None),
            uncompressed_size,
            codec: Some(Codec::Snappy),
            encoding: PageEncoding::Plain,
            format: PageFormat::V2(crate::page::V2LevelsSizes {
                repetition_levels_size: 0,
                definition_levels_size: u32::try_from(def_levels.len()).unwrap(),
            }),
            levels: PageLevelsEncoding::Definition(LevelsEncoding::Rle),
        };

        let mut buffers = Buffers::new();
        let ready = ready(&buffers.prepare(v2_page, &body, 4, 1, None));
        assert_eq!(ready.storage, BodyStorage::ScratchValues);
        // Only the 12-byte values section is decompressed into scratch, never the levels.
        assert_eq!(buffers.scratch.len(), plain_values.len());
        assert!(buffers.scratch.len() < uncompressed_size as usize);
        assert_eq!(buffers.scratch.as_slice(), plain_values.as_slice());
    }

    #[cfg(feature = "snappy")]
    #[test]
    fn compressed_v2_all_null_page_does_not_grow_scratch() {
        // 4 entries, all null: RLE run of 4 zeros = [0x08, 0x00], empty values section.
        let def_levels = [0x08_u8, 0x00];
        let def_len = u32::try_from(def_levels.len()).unwrap();
        let v2_page = PendingPage {
            body: stored(def_len, None),
            uncompressed_size: def_len,
            codec: Some(Codec::Snappy),
            encoding: PageEncoding::Plain,
            format: PageFormat::V2(crate::page::V2LevelsSizes {
                repetition_levels_size: 0,
                definition_levels_size: def_len,
            }),
            levels: PageLevelsEncoding::Definition(LevelsEncoding::Rle),
        };

        let mut buffers = Buffers::new();
        let ready = ready(&buffers.prepare(v2_page, &def_levels, 4, 1, None));
        assert_eq!(ready.storage, BodyStorage::ScratchValues);
        assert_eq!(buffers.scratch.len(), 0);
    }

    #[cfg(feature = "snappy")]
    #[test]
    fn compressed_v2_repeated_page_keeps_both_levels_out_of_scratch() {
        // 4 entries across 2 rows: rep [0, 1, 0, 1], def [1, 1, 1, 1], 4 INT32 values.
        let rep_levels = [0x03_u8, 0b0000_1010];
        let def_levels = [0x08_u8, 0x01];
        let plain_values = int32_bytes(&[100, 200, 300, 400]);
        let compressed_values = snap::raw::Encoder::new()
            .compress_vec(&plain_values)
            .unwrap();
        let mut body = Vec::new();
        body.extend_from_slice(&rep_levels);
        body.extend_from_slice(&def_levels);
        body.extend_from_slice(&compressed_values);

        let uncompressed_size =
            u32::try_from(rep_levels.len() + def_levels.len() + plain_values.len()).unwrap();
        let v2_page = PendingPage {
            body: stored(u32::try_from(body.len()).unwrap(), None),
            uncompressed_size,
            codec: Some(Codec::Snappy),
            encoding: PageEncoding::Plain,
            format: PageFormat::V2(crate::page::V2LevelsSizes {
                repetition_levels_size: u32::try_from(rep_levels.len()).unwrap(),
                definition_levels_size: u32::try_from(def_levels.len()).unwrap(),
            }),
            levels: PageLevelsEncoding::Repeated {
                definition: LevelsEncoding::Rle,
                repetition: LevelsEncoding::Rle,
            },
        };
        let plan = ChunkPlan {
            stored_form: StoredForm::Fixed(WIDTH_FOUR),
            values_decode: ValuesDecode::Fixed(WIDTH_FOUR),
            codes: None,
            type_encodings: TypeEncodings::None,
            compare_order: crate::read::column::chunk::CompareOrder::SignedInt32,
            definition_level_max: 1,
            repetition_level_max: 1,
            leaf_slot_definition_level: 1,
            codec: Some(Codec::Snappy),
        };

        let mut buffers = Buffers::new();
        let ready = ready(&buffers.prepare_planned(v2_page, &body, 4, plan, None));
        assert_eq!(ready.storage, BodyStorage::ScratchValues);
        assert_eq!(buffers.scratch.len(), plain_values.len());
        assert!(buffers.scratch.len() < uncompressed_size as usize);
        assert_eq!(buffers.scratch.as_slice(), plain_values.as_slice());
    }
}
