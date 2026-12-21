//! Dictionary page state and loading ([`PendingDictionary`]).

use std::sync::Arc;

use super::ReaderBuffers;
use super::prepare::StoredBody;
#[cfg(feature = "encryption")]
use super::prepare::decrypt_and_verify_body;
use super::values::PlainCursor;
#[cfg(feature = "encryption")]
use crate::crypto::{ColumnDecryptor, PageAad};
use crate::errors::{PageReadError, ReadError};
use crate::page::{Codec, Codecs, decompress_section, ensure_scratch_arc};
use crate::read::column::chunk::{ChunkPlan, ValuesLayout};
use crate::read::column::layout::dictionary::{DictionaryBuffer, dictionary_size_max};
use crate::read::column::layout::{PageEntries, SlotValidity, Step, ValuesDecode, ValuesTarget};
use crate::read::column::output::{ChunkBytes, Stopped};

/// Where a prepared dictionary page's body lives.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum DictionaryBodyState {
    /// Body not yet fetched, checksummed, or decompressed.
    Pending,
    /// Uncompressed body read straight from the caller's stored bytes.
    Stored,
    /// Compressed body decompressed into `ColumnReader`'s `scratch[..uncompressed_size]`.
    Scratch,
}

/// A dictionary page whose header has been read and validated: always a V1 PLAIN page
/// with no levels.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(in crate::read::column) struct PendingDictionary {
    body: StoredBody,
    uncompressed_size: u32,
    entry_count: u32,
    entries_left: u32,
    cursor: PlainCursor,
    codec: Option<Codec>,
    state: DictionaryBodyState,
}

const _: () = assert!(size_of::<PendingDictionary>() <= 64);

impl PendingDictionary {
    /// A dictionary page of `entry_count` entries, none read yet.
    pub(in crate::read::column) const fn new(
        body: StoredBody,
        uncompressed_size: u32,
        codec: Option<Codec>,
        entry_count: u32,
    ) -> Self {
        let state = if codec.is_none() && body.crc.is_none() && !body.is_encrypted() {
            DictionaryBodyState::Stored
        } else {
            DictionaryBodyState::Pending
        };
        Self {
            body,
            uncompressed_size,
            entry_count,
            entries_left: entry_count,
            cursor: PlainCursor::new(),
            codec,
            state,
        }
    }

    /// Total entries in the dictionary page.
    pub(in crate::read::column) const fn entry_count(&self) -> u32 {
        self.entry_count
    }

    /// Entries not yet read out by `read_dictionary`.
    pub(in crate::read::column) const fn entries_left(&self) -> u32 {
        self.entries_left
    }

    /// Ensures the dictionary body is fetched, CRC-verified, and (if compressed)
    /// decompressed into `scratch`, and returns the uncompressed values slice.
    /// Returns `Ok(Err(stop))` when `bytes` does not hold the body.
    fn resolve_values<'a>(
        &mut self,
        bytes: ChunkBytes<'a>,
        codecs: &mut Codecs,
        scratch: &'a mut Arc<Vec<u8>>,
        #[cfg(feature = "encryption")] decryptor: Option<&ColumnDecryptor>,
        #[cfg(feature = "encryption")] decrypt_buf: &mut Vec<u8>,
        #[cfg(feature = "encryption")] aad_buf: &mut Vec<u8>,
    ) -> Result<Result<&'a [u8], Stopped>, ReadError> {
        match self.state {
            DictionaryBodyState::Pending => {
                #[cfg(feature = "encryption")]
                if let Some(dec) = decryptor
                    && self.body.is_encrypted()
                {
                    let Some(raw) = self.body.fetch(bytes) else {
                        return Ok(Err(self.body.missing_bytes()));
                    };
                    decrypt_and_verify_body(
                        dec,
                        PageAad::Dictionary,
                        raw,
                        self.body.crc,
                        aad_buf,
                        decrypt_buf,
                    )
                    .map_err(|source| ReadError::page(self.body.page_offset, source))?;
                    let target = ensure_scratch_arc(scratch, self.uncompressed_size as usize);
                    if let Some(codec) = self.codec {
                        decompress_section(codecs, codec, decrypt_buf, target)
                            .map_err(|source| ReadError::page(self.body.page_offset, source))?;
                    } else {
                        if decrypt_buf.len() != self.uncompressed_size as usize {
                            return Err(ReadError::page(
                                self.body.page_offset,
                                crate::errors::PageError::DecompressedSize {
                                    expected: self.uncompressed_size,
                                    found: decrypt_buf.len() as u64,
                                },
                            ));
                        }
                        target.copy_from_slice(decrypt_buf);
                    }
                    self.state = DictionaryBodyState::Scratch;
                    return Ok(Ok(&scratch[..self.uncompressed_size as usize]));
                }
                let Some(body) = self.body.fetch_and_verify(bytes)? else {
                    return Ok(Err(self.body.missing_bytes()));
                };
                if let Some(codec) = self.codec {
                    let target = ensure_scratch_arc(scratch, self.uncompressed_size as usize);
                    decompress_section(codecs, codec, body, target)
                        .map_err(|source| ReadError::page(self.body.page_offset, source))?;
                    self.state = DictionaryBodyState::Scratch;
                    Ok(Ok(&scratch[..self.uncompressed_size as usize]))
                } else {
                    self.state = DictionaryBodyState::Stored;
                    Ok(Ok(body))
                }
            }
            DictionaryBodyState::Stored => match self.body.fetch(bytes) {
                Some(stored) => Ok(Ok(stored)),
                None => Ok(Err(self.body.missing_bytes())),
            },
            DictionaryBodyState::Scratch => Ok(Ok(&scratch[..self.uncompressed_size as usize])),
        }
    }

    /// Decodes up to `target.slot_count` entries (`1..=entries_left`) of this dictionary
    /// page into `target`, streaming `BYTE_ARRAY` entries across `OutputFull` pauses.
    pub(in crate::read::column) fn read(
        &mut self,
        bytes: ChunkBytes<'_>,
        plan: ChunkPlan,
        buffers: &mut ReaderBuffers<'_>,
        target: ValuesTarget<'_>,
    ) -> Result<Result<Step, Stopped>, ReadError> {
        let slot_count = target.slot_count;
        debug_assert!(slot_count > 0);
        debug_assert!(slot_count <= self.entries_left);
        // Fixed-width compressed dictionary taken whole: decompress straight into `target`
        // without touching `scratch`. Encrypted dictionaries go through `resolve_values`
        // so they are decrypted first.
        if matches!(self.state, DictionaryBodyState::Pending)
            && !self.body.is_encrypted()
            && slot_count == self.entry_count
            && matches!(plan.values_decode, ValuesDecode::Fixed(_))
            && let Some(codec) = self.codec
        {
            let Some(body) = self.body.fetch_and_verify(bytes)? else {
                return Ok(Err(self.body.missing_bytes()));
            };
            decompress_section(buffers.codecs, codec, body, target.values)
                .map_err(|source| ReadError::page(self.body.page_offset, source))?;
            self.entries_left = 0;
            return Ok(Ok(Step::whole(slot_count, slot_count, target.values.len())));
        }
        let page_offset = self.body.page_offset;
        let ReaderBuffers {
            codecs,
            scratch,
            values: values_buffers,
            #[cfg(feature = "encryption")]
            decryptor,
            #[cfg(feature = "encryption")]
            decrypt_buf,
            #[cfg(feature = "encryption")]
            aad_buf,
        } = buffers;
        let values = match self.resolve_values(
            bytes,
            codecs,
            scratch,
            #[cfg(feature = "encryption")]
            *decryptor,
            #[cfg(feature = "encryption")]
            decrypt_buf,
            #[cfg(feature = "encryption")]
            aad_buf,
        )? {
            Ok(values) => values,
            Err(stop) => return Ok(Err(stop)),
        };
        let page = PageEntries {
            count: self.entry_count,
            left: self.entries_left,
            all_valid_page: true,
        };
        let step = self
            .cursor
            .decode_step(
                values,
                plan.values_decode,
                SlotValidity::AllValid,
                target,
                page,
                values_buffers.dense_staging,
            )
            .map_err(|source| ReadError::page(page_offset, source))?;
        if step.slots == self.entries_left {
            self.cursor
                .check_page_end(plan.stored_form, values, self.entry_count)
                .map_err(|source| ReadError::page(page_offset, source))?;
        }
        self.entries_left -= step.slots;
        Ok(Ok(step))
    }

    /// Fetches, authenticates, verifies checksums, and (if compressed) decompresses an
    /// empty dictionary page (`entry_count == 0`).
    ///
    /// Returns `Ok(Some(stop))` when `bytes` does not hold the page's stored body.
    pub(in crate::read::column) fn verify_empty(
        &mut self,
        bytes: ChunkBytes<'_>,
        buffers: &mut ReaderBuffers<'_>,
    ) -> Result<Option<Stopped>, ReadError> {
        debug_assert_eq!(self.entry_count, 0);
        debug_assert_eq!(self.uncompressed_size, 0);
        Ok(self.resolve_values_from_buffers(bytes, buffers)?.err())
    }

    /// Reads this dictionary page into `dictionary`, as the required PLAIN page it is.
    ///
    /// Fixed-width and converted dictionaries decode through [`Self::read`] in one step;
    /// variable-width `BYTE_ARRAY` dictionaries decode directly from the decompressed page
    /// body into `dictionary` without an intermediate offsets buffer.
    ///
    /// Returns `Ok(Some(stop))` if `bytes` does not hold the page's body. The storage holds
    /// every entry, so the read never stops for room. A compressed page decompresses
    /// through the scratch, which no page is using: a page is prepared only by a read or
    /// V1 skip, and both load the dictionary before preparing any dictionary-encoded page.
    pub(in crate::read::column) fn load_dictionary(
        mut self,
        dictionary: &mut DictionaryBuffer,
        bytes: ChunkBytes<'_>,
        plan: ChunkPlan,
        buffers: &mut ReaderBuffers<'_>,
        page_size_max: u32,
    ) -> Result<Option<Stopped>, ReadError> {
        let entry_count = self.entry_count;
        let page_offset = self.body.page_offset;
        let dict_size_max = dictionary_size_max(page_size_max);
        let value_size = match plan.values_layout() {
            ValuesLayout::Fixed { value_size } => value_size,
            ValuesLayout::Variable | ValuesLayout::LargeVariable | ValuesLayout::View => {
                let (validate_utf8, layout) = match plan.values_decode {
                    ValuesDecode::ByteArray {
                        validate_utf8,
                        layout,
                    } => (validate_utf8, layout),
                    ValuesDecode::Fixed(_) | ValuesDecode::Converted(_) | ValuesDecode::Bits => {
                        (false, crate::read::column::BinaryLayout::Offsets32)
                    }
                };
                let values = match self.resolve_values_from_buffers(bytes, buffers)? {
                    Ok(values) => values,
                    Err(stop) => return Ok(Some(stop)),
                };
                dictionary
                    .load_byte_arrays(values, entry_count, validate_utf8, layout, dict_size_max)
                    .map_err(|source| ReadError::page(page_offset, source))?;
                return Ok(None);
            }
            // `parse_page_header` turns away a dictionary page in a chunk of bits, so this
            // is not reached; it is the same error, not a panic.
            ValuesLayout::Bitmap => {
                return Err(ReadError::page(
                    page_offset,
                    PageReadError::UnexpectedDictionary,
                ));
            }
        };
        // The entry count comes from the header, so the header alone must not size an
        // allocation larger than the page it describes. Even an empty dictionary still
        // fetches, authenticates, verifies checksums, and decompresses its stored body.
        if entry_count == 0 {
            if let Some(stop) = self.verify_empty(bytes, buffers)? {
                return Ok(Some(stop));
            }
        } else {
            let stop = match plan.values_decode {
                // A converted entry can be 32 times as wide as its stored bytes (a decimal
                // stored in 1 byte), and a compressed page's stored bytes say nothing of
                // how many entries it holds. The page is prepared first, so the entries
                // are allocated only for bytes that were really decompressed.
                ValuesDecode::Converted(_) => {
                    self.resolve_values_from_buffers(bytes, buffers)?.err()
                }
                // Entries as wide as they are stored take no more than the page's
                // decompressed size, which the scratch is sized by too.
                ValuesDecode::Fixed(_) | ValuesDecode::Bits | ValuesDecode::ByteArray { .. } => {
                    match self.body.fetch(bytes) {
                        Some(_) => None,
                        None => Some(self.body.missing_bytes()),
                    }
                }
            };
            if let Some(stop) = stop {
                return Ok(Some(stop));
            }
        }
        let outcome = dictionary
            .load_fixed(entry_count, value_size, dict_size_max, |values| {
                if entry_count == 0 {
                    return Ok(());
                }
                let target = ValuesTarget {
                    values,
                    offsets: &mut [],
                    bit_offset: 0,
                    base_offset: 0,
                    binary_layout: crate::read::column::BinaryLayout::Offsets32,
                    view_buffer_index: 0,
                    borrowed_view_buffer_index: None,
                    slot_count: entry_count,
                };
                match self.read(bytes, plan, buffers, target) {
                    Ok(Ok(step)) => {
                        debug_assert_eq!(step.slots, entry_count);
                        debug_assert!(step.output_full.is_none());
                        Ok(())
                    }
                    Ok(Err(stop)) => Err(Ok(stop)),
                    Err(error) => Err(Err(error)),
                }
            })
            .map_err(|source| ReadError::page(page_offset, source))?;
        match outcome {
            Ok(()) => Ok(None),
            Err(Ok(stop)) => Ok(Some(stop)),
            Err(Err(error)) => Err(error),
        }
    }

    fn resolve_values_from_buffers<'a>(
        &mut self,
        bytes: ChunkBytes<'a>,
        buffers: &'a mut ReaderBuffers<'_>,
    ) -> Result<Result<&'a [u8], Stopped>, ReadError> {
        self.resolve_values(
            bytes,
            buffers.codecs,
            buffers.scratch,
            #[cfg(feature = "encryption")]
            buffers.decryptor,
            #[cfg(feature = "encryption")]
            buffers.decrypt_buf,
            #[cfg(feature = "encryption")]
            buffers.aad_buf,
        )
    }
}
