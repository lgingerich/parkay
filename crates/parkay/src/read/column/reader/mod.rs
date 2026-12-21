//! [`ColumnReader`]: decoding one column chunk into the caller's buffers.
//!
//! - `mod.rs`: [`ColumnReader`] core state, `begin`, `read`, `skip`, dictionary loading,
//!   page framing, and repeated-column page loops.
//! - `indexed.rs`: `OffsetIndex`-indexed page skipping and per-page row-count validation.
//! - `selected.rs`: `read_selected` and `read_selected_indexed` strategy dispatch and
//!   compaction.
//! - `filter.rs`: `filter` and `filter_indexed` single-column predicate evaluation.

mod filter;
mod indexed;
mod selected;

use std::sync::Arc;

use indexed::{IndexedPages, PageAdvance, V1RowCountCheck};

use super::batch::{BatchTarget, LeafSlotLimit};
use super::chunk::{Chunk, ChunkPlan, ValuesLayout};
use super::layout::dictionary::{DictionaryBuffer, IndexBuf};
use super::layout::{CodesDecode, DictionaryCodeWidth, Step, ValuesTarget};
use super::levels::LevelsTarget;
use super::options::ReadOptions;
use super::output::{
    AncestorKind, AncestorOutput, AncestorState, ChunkBytes, ColumnOutput, OutputBuffer, Progress,
    Stopped,
};
use super::page::{
    ActivePage, DeltaByteArrayState, PageEncoding, ParsedHeader, PendingDictionary, ReaderBuffers,
    StepTarget, StoredBody, ValuesBuffers, parse_page_header,
};
use super::predicate::InScratch;
use super::repeated::WalkStop;
#[cfg(feature = "encryption")]
use crate::crypto::{ColumnDecryptor, PageAad};
#[cfg(feature = "encryption")]
use crate::errors::CryptoError;
use crate::errors::{PageError, PageReadError, ReadError};
use crate::limits::Limits;
use crate::page::body::rotate_scratch_arc;
#[cfg(feature = "encryption")]
use crate::page::page_frame_encrypted;
use crate::page::{Codecs, page_frame};
use crate::read::pruning::FloatOrder;

/// The fewest bytes asked for when a page header is not in the bytes passed. Each
/// further request for the same header doubles what was passed.
const HEADER_FETCH_SIZE_MIN: u64 = 256;

/// Rows staged per block in [`super::selection::PageStrategy::DecodeThenCompact`]. Kept
/// small so staged values, offsets, and validity bitmaps stay hot in L1 cache.
const COMPACT_BLOCK_ROWS: u32 = 256;

/// Bytes in one staging validity bitmap for [`COMPACT_BLOCK_ROWS`] rows.
pub(super) const COMPACT_BITMAP_BYTES: usize = (COMPACT_BLOCK_ROWS as usize).div_ceil(8);

/// Maximum staging value buffer size in bytes for `DecodeThenCompact` blocks.
const COMPACT_VARIABLE_BYTES_MAX: usize = 64 * 1024;

/// High-water retention cap (in bytes) for decompressed page scratch buffers on `begin()`.
/// Buffers exceeding `2 * SCRATCH_RETENTION_CAP_BYTES` are shrunk back to this cap so an
/// oversized page does not permanently pin memory across wide tables.
const SCRATCH_RETENTION_CAP_BYTES: usize = 2 * 1024 * 1024;

/// High-water retention cap (in bytes) for per-reader staging scratch buffers on `begin()`.
const STAGING_RETENTION_CAP_BYTES: usize = 128 * 1024;

#[inline]
fn trim_vec_bytes<T>(vec: &mut Vec<T>, cap_bytes: usize) {
    let cap_elems = cap_bytes / size_of::<T>();
    if vec.capacity() > cap_elems.saturating_mul(2) {
        vec.truncate(cap_elems);
        vec.shrink_to(cap_elems);
    }
}

#[inline]
fn trim_arc_bytes(arc: &mut Arc<Vec<u8>>, cap_bytes: usize) {
    if let Some(vec) = Arc::get_mut(arc) {
        trim_vec_bytes(vec, cap_bytes);
    } else if arc.capacity() > cap_bytes.saturating_mul(2) {
        *arc = Arc::new(Vec::new());
    }
}

/// Whether a top-level row of a repeated column is open across pages or calls.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
enum RowState {
    /// No row is open: the next entry in the chunk starts a new row (`rep == 0`).
    #[default]
    Closed,
    /// A row was started by an earlier `read` (or earlier V1 page) and is not yet
    /// closed. Its partial slots are already in `ColumnOutput` and not yet counted in
    /// `row_count`.
    OpenRead,
    /// A row was started by an earlier `skip` that ended at a V1 page boundary; its
    /// continuation entries (`rep > 0`) must be skipped before any new row begins.
    OpenSkip,
}

impl RowState {
    /// Transitions an open row started by `read` into `OpenSkip` so a non-zero `skip`
    /// discards its remaining continuation entries (`rep > 0`) before counting skipped
    /// rows. Leaves `Closed` and `OpenSkip` unchanged.
    const fn abandon_open_read(&mut self) {
        if matches!(*self, Self::OpenRead) {
            *self = Self::OpenSkip;
        }
    }
}

/// Whether a page loop is about to decode values from `self.page` or only walk its
/// repetition levels for a repeated skip.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum DictionaryUse {
    /// Reading values: any dictionary-encoded data page needs the dictionary ready.
    Read,
    /// Skipping a repeated page: V2 partial skips walk uncompressed repetition levels
    /// without touching `scratch`, so only V1 dictionary-encoded pages need the
    /// dictionary ready beforehand.
    Skip,
}

/// Entries of the chunk in pages not yet started.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum RemainingEntries {
    /// Exact number of entries remaining in unread pages of the chunk.
    Exact(u64),
    /// Upper bound on entries remaining after jumping over a repeated data page via
    /// `OffsetIndex` without reading its header.
    AtMost(u64),
}

impl Default for RemainingEntries {
    fn default() -> Self {
        Self::Exact(0)
    }
}

impl RemainingEntries {
    const fn count(self) -> u64 {
        match self {
            Self::Exact(n) | Self::AtMost(n) => n,
        }
    }

    const fn is_empty(self) -> bool {
        self.count() == 0
    }

    const fn consume(&mut self, n: u64) {
        match self {
            Self::Exact(left) | Self::AtMost(left) => *left -= n,
        }
    }
}

/// Per-block sizing budget passed to [`ReaderStorage::stage_compact_block`].
#[derive(Debug, Clone, Copy)]
struct BlockBudget {
    rows: u32,
    variable_values_room: usize,
}

/// Maximum rows staged per block for `layout`, keeping fixed-width blocks within
/// [`COMPACT_VARIABLE_BYTES_MAX`] bytes.
const fn staged_block_rows(layout: ValuesLayout) -> u32 {
    staged_block_rows_capped(layout, COMPACT_VARIABLE_BYTES_MAX as u32)
}

/// Maximum rows staged per block for `layout`, keeping fixed-width blocks within
/// `byte_limit.min(COMPACT_VARIABLE_BYTES_MAX as u32)` bytes (clamped to at least 1 row).
const fn staged_block_rows_capped(layout: ValuesLayout, byte_limit: u32) -> u32 {
    match layout {
        ValuesLayout::Fixed { value_size } => {
            let max_bytes = if byte_limit < COMPACT_VARIABLE_BYTES_MAX as u32 {
                byte_limit
            } else {
                COMPACT_VARIABLE_BYTES_MAX as u32
            };
            let cap = max_bytes / value_size;
            if cap == 0 {
                1
            } else if cap < COMPACT_BLOCK_ROWS {
                cap
            } else {
                COMPACT_BLOCK_ROWS
            }
        }
        ValuesLayout::Bitmap
        | ValuesLayout::Variable
        | ValuesLayout::LargeVariable
        | ValuesLayout::View => COMPACT_BLOCK_ROWS,
    }
}

/// Active data page together with any `OffsetIndex` V1 repeated-page row-count check
/// tied to its lifetime.
#[derive(Debug)]
struct CurrentPage {
    page: ActivePage,
    v1_row_check: Option<V1RowCountCheck>,
}

impl CurrentPage {
    const fn new(page: ActivePage) -> Self {
        Self {
            page,
            v1_row_check: None,
        }
    }
}

/// Lifecycle of a materialized chunk's optional dictionary page.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum MaterializedDict {
    /// No dictionary page has been seen yet. `seen_data_page` rejects any dictionary page
    /// appearing after a data page.
    None { seen_data_page: bool },
    /// A dictionary page header was read; its body is lazily loaded on the first
    /// dictionary-encoded data page.
    Pending(PendingDictionary),
    /// The dictionary has been loaded into `ReaderStorage::page.dictionary`.
    Loaded { entry_count: u32 },
}

/// Lifecycle of a dictionary-codes chunk's required dictionary page.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum CodesDict {
    /// The dictionary page header has not been read yet.
    AwaitingHeader,
    /// The dictionary page header was read; `read_dictionary` is streaming its entries
    /// into the caller's output buffers.
    Pending(PendingDictionary),
    /// `read_dictionary` has completed; `read` emits compact codes using `CodesDecode`.
    Ready(CodesDecode),
}

/// Chunk-level dictionary mode and lifecycle state.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ChunkDictionary {
    /// Standard materialized decode (dictionary entries gathered into output values).
    Materialized(MaterializedDict),
    /// Dictionary-codes decode (`read_dictionary` followed by narrow code reads).
    Codes(CodesDict),
}

const _: () = assert!(size_of::<ChunkDictionary>() <= 64);

impl ChunkDictionary {
    const fn is_codes(self) -> bool {
        matches!(self, Self::Codes(_))
    }

    const fn entry_count(self) -> Option<u32> {
        match self {
            Self::Materialized(MaterializedDict::None { .. })
            | Self::Codes(CodesDict::AwaitingHeader) => None,
            Self::Materialized(MaterializedDict::Pending(dict))
            | Self::Codes(CodesDict::Pending(dict)) => Some(dict.entry_count()),
            Self::Materialized(MaterializedDict::Loaded { entry_count }) => Some(entry_count),
            Self::Codes(CodesDict::Ready(codes)) => Some(codes.dictionary_value_count),
        }
    }

    const fn mark_data_page_seen(&mut self) {
        if let Self::Materialized(MaterializedDict::None { seen_data_page }) = self {
            *seen_data_page = true;
        }
    }
}

/// Per-chunk Parquet Modular Encryption cursor state.
#[cfg(feature = "encryption")]
#[derive(Debug, Clone, Copy)]
struct ChunkEncryption {
    /// File offset where the first data page starts (pages before this are dictionary pages).
    data_page_offset: u64,
    /// Zero-based ordinal of the next data page to be framed (`0, 1, 2, ...`).
    next_data_page_ordinal: u32,
}

/// Per-chunk reading state, constructed fresh by [`ColumnReader::begin`].
#[derive(Debug)]
struct ActiveChunk {
    /// Byte offset in the file of the next page header.
    position: u64,
    /// Byte offset in the file of the chunk's first byte.
    chunk_start: u64,
    /// Byte offset in the file of the byte after the chunk's last.
    chunk_end: u64,
    /// Total values declared in the column chunk's footer metadata (`Chunk::value_count`).
    chunk_value_count: u64,
    /// Entries of the chunk in pages not yet started.
    remaining_entries: RemainingEntries,
    /// Decode plan recorded for the current chunk.
    chunk: ChunkPlan,
    /// Whether a top-level row is open across pages or calls (repeated columns only).
    row_state: RowState,
    /// Caller options for checksum verification and UTF-8 validation.
    options: ReadOptions,
    /// The limit a page's decompressed size is checked against.
    limits: Limits,
    /// Dictionary mode and lifecycle state for the current chunk.
    dictionary: ChunkDictionary,
    /// Current non-empty data page being read or skipped, if any, paired with any
    /// `OffsetIndex` V1 repeated-page row-count check.
    page: Option<CurrentPage>,
    /// Per-chunk encryption offset & ordinal cursor when reading an encrypted column chunk.
    #[cfg(feature = "encryption")]
    encryption: Option<ChunkEncryption>,
}

/// Per-call decode context lent to [`ActiveChunk`] methods alongside `&mut self`.
struct DecodeContext<'a> {
    bytes: ChunkBytes<'a>,
    codecs: &'a mut Codecs,
    storage: &'a mut ReaderStorage,
}

/// Reads one column, chunk after chunk, into buffers the caller owns.
///
/// Keep one per column and reuse it across column chunks and files: call
/// [`begin`](Self::begin) for each chunk, then [`read`](Self::read) or
/// [`skip`](Self::skip) until the chunk ends. When
/// [`ReadOptions::with_dictionary_codes`] is active for an all-dictionary chunk
/// ([`is_dictionary_codes`](Self::is_dictionary_codes) returns `true`), call
/// [`read_dictionary`](Self::read_dictionary) once first, then [`read`](Self::read) to
/// receive narrow unsigned integer codes (`u8`, `u16`, or `u32`). To also build validity
/// bitmaps for optional ancestor structs in the same pass over definition levels, attach
/// them with [`ColumnOutput::with_ancestors`].
///
/// A reader holds positions and counts, and no reference to the chunk's bytes, so the
/// same bytes are passed to every call. It performs no I/O, starts no threads, and shares
/// nothing: each call runs to its end on the thread that made it. It allocates only to
/// grow its scratch or dictionary storage for a page larger than any it has seen before,
/// or the buffer of a `DELTA_BYTE_ARRAY` page's previous value for a value longer than
/// any before.
#[derive(Debug, Default)]
pub struct ColumnReader {
    /// Per-chunk reading state, populated by [`begin`](Self::begin) and `None` before it
    /// is called.
    active: Option<ActiveChunk>,
    /// Floating-point predicate comparison semantics active on this reader. Initialized
    /// from [`ReadOptions::float_order`] on [`begin`](Self::begin) and overridable via
    /// [`set_float_order`](Self::set_float_order).
    float_order: FloatOrder,
    /// What outlives a page: the scratch, the dictionary, and a `DELTA_BYTE_ARRAY`
    /// page's state, lent to the page being read on each call.
    storage: ReaderStorage,
}

/// Reusable staging buffers for [`super::selection::PageStrategy::DecodeThenCompact`],
/// kept in [`ReaderStorage`] so steady-state selection reads perform zero allocations.
#[derive(Debug, Default)]
pub(super) struct CompactScratch {
    /// Staged fixed-width, bitmap, or variable-width value bytes for one block.
    pub(super) values: Vec<u8>,
    /// Staged 32-bit offsets (`(COMPACT_BLOCK_ROWS + 1) * 4` bytes) for variable-width
    /// blocks.
    pub(super) offsets: Vec<u8>,
    /// Staged leaf validity bitmap (`COMPACT_BITMAP_BYTES` bytes).
    pub(super) validity: [u8; COMPACT_BITMAP_BYTES],
    /// Staged ancestor validity bitmaps (`ancestors.len() * COMPACT_BITMAP_BYTES` bytes).
    pub(super) ancestor_bitmaps: Vec<u8>,
}

/// Reusable page-decode buffers lent to [`ActivePage`] via [`PageScratch::buffers`].
#[derive(Debug, Default)]
struct PageScratch {
    /// A decompressed page. Kept at its high-water length so pages after the first do
    /// not reallocate or zero-fill unless a live [`ViewBuffer`](super::ViewBuffer) still
    /// shares the previous page's buffer.
    scratch: Arc<Vec<u8>>,
    /// Second slot for alternating `Arc<Vec<u8>>` page-scratch reuse when a live
    /// [`ViewBuffer`](super::ViewBuffer) holds the previous page's `scratch`. Lazily
    /// populated only when `scratch` is observed with `strong_count > 1`.
    scratch_spare: Option<Arc<Vec<u8>>>,
    /// Reusable storage for the decoded entries of a materialized dictionary.
    dictionary: DictionaryBuffer,
    /// The decoder of a `DELTA_BYTE_ARRAY` page, and reusable storage for the value before
    /// its next, which a page's reads and skips carry from one call to the next.
    delta_byte_array: DeltaByteArrayState,
    /// Reusable 16 KiB staging buffer for nullable mixed fixed-width decoding, lazily
    /// grown once on first use and never cleared or re-zeroed.
    dense_staging: Vec<u8>,
    /// Reusable 2 KiB-aligned index buffer for dictionary decoding, lazily allocated once
    /// on first dictionary decode.
    index_buf: Option<Box<IndexBuf>>,
    /// Reusable scratch buffer for sorting unsorted ALP exception positions (empty unless
    /// an unsorted ALP vector is read in partial batches).
    alp_unsorted_scratch: Vec<u32>,
    /// Reusable scratch buffers for FRSE decoding and compressed-domain filtering.
    #[cfg(feature = "frse")]
    frse_scratch: crate::read::column::page::FrseScratch,
    /// Reusable Layer 3 scratch bitmaps for nullable FRSE selection compaction.
    #[cfg(feature = "frse")]
    frse_selection_scratch: crate::read::column::page::FrseSelectionScratch,
    #[cfg(feature = "encryption")]
    decryptor: Option<ColumnDecryptor>,
    #[cfg(feature = "encryption")]
    decrypt_buf: Vec<u8>,
    #[cfg(feature = "encryption")]
    aad_buf: Vec<u8>,
}

impl PageScratch {
    /// Rotates `scratch` with `scratch_spare` when a live `ViewBuffer` still shares
    /// `scratch`, so the next page reuses a uniquely-owned spare allocation in place.
    #[inline]
    fn rotate_scratch_if_shared(&mut self) {
        rotate_scratch_arc(&mut self.scratch, &mut self.scratch_spare);
    }

    /// Lends the page-decode storage, with the caller's `codecs`, to a page for one call.
    #[inline]
    fn buffers<'a>(&'a mut self, codecs: &'a mut Codecs) -> ReaderBuffers<'a> {
        ReaderBuffers {
            codecs,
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
            decryptor: self.decryptor.as_ref(),
            #[cfg(feature = "encryption")]
            decrypt_buf: &mut self.decrypt_buf,
            #[cfg(feature = "encryption")]
            aad_buf: &mut self.aad_buf,
        }
    }
}

/// The reader's reusable storage that outlives a page, kept apart from [`ActiveChunk`]
/// so a call can lend all of it to the page it reads while holding that page in `page`.
#[derive(Debug, Default)]
struct ReaderStorage {
    /// Page-decode buffers lent to the active page on each decode or skip step.
    page: PageScratch,
    /// Reusable block-staging buffers for `DecodeThenCompact` selection reads.
    compact_scratch: CompactScratch,
    /// Reusable per-entry match bitset for dictionary-encoded predicate evaluation.
    dict_match_bits: Vec<u64>,
    /// Reusable pre-decoded value sets for `Predicate::In` evaluation.
    in_scratch: InScratch,
}

/// Computes `(values_len, offsets_len, leading_zero_bytes)` for one `DecodeThenCompact`
/// staging block, guarding fixed-width byte length against `usize` overflow.
#[inline]
fn compact_staging_sizes(
    plan: ChunkPlan,
    budget: BlockBudget,
    page_offset: u64,
) -> Result<(usize, usize, usize), ReadError> {
    let block_rows = budget.rows;
    let binary_layout = plan.binary_layout();
    match plan.values_layout() {
        ValuesLayout::Fixed { value_size } => {
            let bytes_u64 = u64::from(block_rows) * u64::from(value_size);
            let Ok(len) = usize::try_from(bytes_u64) else {
                return Err(ReadError::page(
                    page_offset,
                    PageError::PageTooLarge {
                        size: bytes_u64,
                        limit: u32::MAX,
                    },
                ));
            };
            Ok((len, 0, 0))
        }
        ValuesLayout::Bitmap => Ok(((block_rows as usize).div_ceil(8), 0, 0)),
        ValuesLayout::Variable | ValuesLayout::LargeVariable | ValuesLayout::View => Ok((
            budget.variable_values_room,
            (block_rows as usize + binary_layout.leading_slots()) * binary_layout.slot_size(),
            binary_layout.leading_slots() * binary_layout.slot_size(),
        )),
    }
}

impl ReaderStorage {
    /// Resets per-chunk dictionary state and trims oversized retained buffers when starting
    /// a new chunk via [`ColumnReader::begin`].
    fn trim_on_begin(&mut self) {
        self.page.dictionary.clear();
        trim_arc_bytes(&mut self.page.scratch, SCRATCH_RETENTION_CAP_BYTES);
        if let Some(spare) = &mut self.page.scratch_spare {
            if let Some(vec) = Arc::get_mut(spare) {
                trim_vec_bytes(vec, SCRATCH_RETENTION_CAP_BYTES);
            } else if spare.capacity() > SCRATCH_RETENTION_CAP_BYTES.saturating_mul(2) {
                self.page.scratch_spare = None;
            }
        }
        self.page.rotate_scratch_if_shared();
        trim_vec_bytes(&mut self.page.dense_staging, STAGING_RETENTION_CAP_BYTES);
        trim_vec_bytes(
            &mut self.page.alp_unsorted_scratch,
            STAGING_RETENTION_CAP_BYTES,
        );
        trim_vec_bytes(
            &mut self.compact_scratch.values,
            STAGING_RETENTION_CAP_BYTES,
        );
        trim_vec_bytes(
            &mut self.compact_scratch.offsets,
            STAGING_RETENTION_CAP_BYTES,
        );
        trim_vec_bytes(
            &mut self.compact_scratch.ancestor_bitmaps,
            STAGING_RETENTION_CAP_BYTES,
        );
        trim_vec_bytes(&mut self.dict_match_bits, STAGING_RETENTION_CAP_BYTES);
        #[cfg(feature = "encryption")]
        trim_vec_bytes(&mut self.page.decrypt_buf, SCRATCH_RETENTION_CAP_BYTES);
        #[cfg(feature = "frse")]
        {
            self.page
                .frse_scratch
                .trim(SCRATCH_RETENTION_CAP_BYTES, STAGING_RETENTION_CAP_BYTES);
            self.page
                .frse_selection_scratch
                .trim(STAGING_RETENTION_CAP_BYTES);
        }
    }

    /// Decodes up to `budget.rows` entries of `page` into `self.compact_scratch`.
    ///
    /// For variable-width (`BYTE_ARRAY`) columns, the staging values slice is capped at
    /// `budget.variable_values_room` so any decoded rows fit when compacted into the
    /// caller's `ColumnOutput` (or when filtering a single oversized string).
    fn stage_compact_block(
        &mut self,
        page: &mut ActivePage,
        bytes: ChunkBytes<'_>,
        plan: ChunkPlan,
        codecs: &mut Codecs,
        ancestors: &[AncestorOutput<'_>],
        budget: BlockBudget,
    ) -> Result<Result<Step, Stopped>, ReadError> {
        let block_rows = budget.rows;
        let mut buffers = self.page.buffers(codecs);
        let compact = &mut self.compact_scratch;
        let binary_layout = plan.binary_layout();
        let (values_len, offsets_len, leading_zero_bytes) =
            compact_staging_sizes(plan, budget, page.page_offset())?;
        if compact.values.len() < values_len {
            compact.values.resize(values_len, 0);
        }
        if compact.offsets.len() < offsets_len {
            compact.offsets.resize(offsets_len, 0);
        }
        let offsets = if offsets_len > 0 {
            if leading_zero_bytes > 0 {
                compact.offsets[..leading_zero_bytes].fill(0);
            }
            &mut compact.offsets[leading_zero_bytes..offsets_len]
        } else {
            &mut [][..]
        };
        let values_target = ValuesTarget {
            values: &mut compact.values[..values_len],
            offsets,
            bit_offset: 0,
            base_offset: 0,
            binary_layout,
            view_buffer_index: 0,
            borrowed_view_buffer_index: None,
            slot_count: block_rows,
        };
        let leaf = plan.leaf_nullable().then_some(&mut compact.validity[..]);
        if ancestors.is_empty() {
            let target = StepTarget {
                levels: LevelsTarget {
                    leaf,
                    ancestors: &mut [],
                },
                values: values_target,
                view_page_sink: None,
            };
            return page.read(bytes, plan, &mut buffers, target);
        }
        let anc_bytes = ancestors.len() * COMPACT_BITMAP_BYTES;
        if compact.ancestor_bitmaps.len() < anc_bytes {
            compact.ancestor_bitmaps.resize(anc_bytes, 0);
        }
        let (anc_chunks, _) = compact
            .ancestor_bitmaps
            .as_chunks_mut::<COMPACT_BITMAP_BYTES>();
        if ancestors.len() <= 8 {
            let mut staging: [AncestorOutput<'_>; 8] = std::array::from_fn(|_| AncestorOutput {
                buffer: &mut [][..],
                kind: AncestorKind::Validity {
                    depth: 0,
                    slot_definition_level: 0,
                    threshold: 0,
                },
                state: AncestorState::default(),
            });
            for ((dst, src), buf) in staging.iter_mut().zip(ancestors).zip(anc_chunks.iter_mut()) {
                dst.buffer = buf.as_mut_slice();
                dst.kind = src.kind;
                dst.state = AncestorState::default();
            }
            let target = StepTarget {
                levels: LevelsTarget {
                    leaf,
                    ancestors: &mut staging[..ancestors.len()],
                },
                values: values_target,
                view_page_sink: None,
            };
            page.read(bytes, plan, &mut buffers, target)
        } else {
            let mut staging: Vec<AncestorOutput<'_>> = ancestors
                .iter()
                .zip(anc_chunks.iter_mut())
                .map(|(src, buf)| AncestorOutput {
                    buffer: buf.as_mut_slice(),
                    kind: src.kind,
                    state: AncestorState::default(),
                })
                .collect();
            let target = StepTarget {
                levels: LevelsTarget {
                    leaf,
                    ancestors: &mut staging,
                },
                values: values_target,
                view_page_sink: None,
            };
            page.read(bytes, plan, &mut buffers, target)
        }
    }
}

impl ColumnReader {
    /// A reader with no chunk begun. Reading from it finds the end of a chunk at once.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Starts reading `chunk`, dropping whatever was left of the chunk before it.
    pub fn begin(&mut self, chunk: &Chunk, limits: &Limits, options: ReadOptions) {
        self.begin_inner(
            chunk,
            limits,
            options,
            #[cfg(feature = "encryption")]
            None,
        );
    }

    /// Starts reading an encrypted `chunk` using `decryptor` (or plaintext if `decryptor`
    /// is `None`), dropping whatever was left of the chunk before it.
    #[cfg(feature = "encryption")]
    pub fn begin_encrypted(
        &mut self,
        chunk: &Chunk,
        limits: &Limits,
        options: ReadOptions,
        decryptor: Option<ColumnDecryptor>,
    ) {
        self.begin_inner(chunk, limits, options, decryptor);
    }

    fn begin_inner(
        &mut self,
        chunk: &Chunk,
        limits: &Limits,
        options: ReadOptions,
        #[cfg(feature = "encryption")] decryptor: Option<ColumnDecryptor>,
    ) {
        self.storage.trim_on_begin();
        let range = chunk.byte_range();
        let value_count = chunk.value_count();
        let dictionary = if options.dictionary_codes() && chunk.is_dictionary_encoded() {
            ChunkDictionary::Codes(CodesDict::AwaitingHeader)
        } else {
            ChunkDictionary::Materialized(MaterializedDict::None {
                seen_data_page: false,
            })
        };
        #[cfg(feature = "encryption")]
        let encryption = decryptor.as_ref().map(|_| ChunkEncryption {
            data_page_offset: chunk.data_page_offset(),
            next_data_page_ordinal: 0,
        });
        #[cfg(feature = "encryption")]
        {
            self.storage.page.decryptor = decryptor;
        }
        self.float_order = options.float_order();
        self.active = Some(ActiveChunk {
            position: range.start,
            chunk_start: range.start,
            chunk_end: range.end,
            chunk_value_count: value_count,
            remaining_entries: RemainingEntries::Exact(value_count),
            chunk: chunk.plan(options.validate_utf8(), options.binary_layout()),
            row_state: RowState::Closed,
            options,
            limits: *limits,
            dictionary,
            page: None,
            #[cfg(feature = "encryption")]
            encryption,
        });
    }

    /// Floating-point predicate comparison semantics active on this reader
    /// ([`FloatOrder::Sql`] by default).
    #[must_use]
    pub const fn float_order(&self) -> FloatOrder {
        self.float_order
    }

    /// Sets the floating-point predicate comparison semantics for subsequent
    /// [`filter`](Self::filter) and [`filter_indexed`](Self::filter_indexed) calls.
    ///
    /// Note that [`begin`](Self::begin) initializes this setting from
    /// [`ReadOptions::float_order`].
    pub fn set_float_order(&mut self, float_order: FloatOrder) {
        self.float_order = float_order;
        if let Some(active) = &mut self.active {
            active.options = active.options.with_float_order(float_order);
        }
    }

    /// Whether the current chunk is being read as compact dictionary codes (`true` when
    /// [`ReadOptions::dictionary_codes`] was enabled and
    /// [`Chunk::is_dictionary_encoded`] is `true`).
    #[must_use]
    pub const fn is_dictionary_codes(&self) -> bool {
        match &self.active {
            Some(active) => active.dictionary.is_codes(),
            None => false,
        }
    }

    /// Width (`U8`, `U16`, or `U32`) of each unsigned integer code written by
    /// [`read`](Self::read) in dictionary-codes mode once
    /// [`read_dictionary`](Self::read_dictionary) has completed, or `None` otherwise.
    #[must_use]
    pub const fn dictionary_code_width(&self) -> Option<DictionaryCodeWidth> {
        let Some(active) = &self.active else {
            return None;
        };
        match active.dictionary {
            ChunkDictionary::Codes(CodesDict::Ready(codes)) => Some(codes.code_width),
            _ => None,
        }
    }

    /// Number of entries in the current chunk's dictionary once its header has been read,
    /// or `None` if no dictionary has been seen yet.
    #[must_use]
    pub const fn dictionary_value_count(&self) -> Option<u32> {
        match &self.active {
            Some(active) => active.dictionary.entry_count(),
            None => None,
        }
    }

    /// Decodes the chunk's dictionary page into `output` when dictionary-codes mode is
    /// active ([`is_dictionary_codes`](Self::is_dictionary_codes)).
    ///
    /// The entries are written in the chunk's [`Chunk::values_layout`], as a read writes
    /// rows: fixed-width values in `output.values` (`INT96` and decimals converted, as
    /// rows are), or variable-width `BYTE_ARRAY` values in `output.values` +
    /// `output.offsets`. For a fixed-width layout ([`ValuesLayout::Fixed`](super::ValuesLayout::Fixed),
    /// which a `BYTE_ARRAY` decimal has too), if `output.values` is too small this
    /// returns [`ReadError::OutputTooSmall`] with the exact required byte length without
    /// consuming the dictionary body, so the caller can resize and call again. For a
    /// variable-width layout ([`ValuesLayout::Variable`](super::ValuesLayout::Variable)),
    /// `output.offsets` must hold `(entries + 1) * 4` bytes and `output.values` streams
    /// cleanly via [`Stopped::OutputFull`].
    ///
    /// Once this returns [`Stopped::Done`], [`dictionary_code_width`](Self::dictionary_code_width)
    /// reports the narrowest unsigned integer code width (`1`, `2`, or `4` bytes) and
    /// [`read`](Self::read) emits codes into `output.values`.
    ///
    /// # Errors
    ///
    /// Returns [`ReadError::DictionaryCodesNotActive`] if dictionary-codes mode is not
    /// active, buffer-sizing errors if `output` is too small,
    /// [`ReadError::InvalidAncestor`] if `output` carries ancestor buffers,
    /// [`PageReadError::InvalidUtf8`] for invalid UTF-8 when
    /// [`ReadOptions::validate_utf8`] is enabled, [`PageReadError::DecimalTooWide`] for a
    /// `BYTE_ARRAY` decimal entry too long for its integer, or page/checksum errors if
    /// the dictionary page is missing or malformed.
    pub fn read_dictionary(
        &mut self,
        bytes: ChunkBytes<'_>,
        codecs: &mut Codecs,
        output: &mut ColumnOutput<'_, '_>,
    ) -> Result<Progress, ReadError> {
        let Some(active) = &mut self.active else {
            return Err(ReadError::DictionaryCodesNotActive);
        };
        if !active.dictionary.is_codes() {
            return Err(ReadError::DictionaryCodesNotActive);
        }
        let plan = active.chunk;
        // Bounded: every pass consumes a page header or leaves. A data page ahead of the
        // dictionary is an error in a chunk read as codes, so only index pages are passed.
        let mut dict = loop {
            match active.dictionary {
                ChunkDictionary::Codes(CodesDict::AwaitingHeader) => {
                    if active.position == active.chunk_end {
                        return Err(ReadError::page(
                            active.position,
                            PageReadError::DictionaryMissing,
                        ));
                    }
                    if let Some(stop) = active.page_begin(bytes, plan, &mut self.storage.page)? {
                        return Ok(Progress::stopped_at(stop));
                    }
                }
                ChunkDictionary::Codes(CodesDict::Pending(dict)) => break dict,
                ChunkDictionary::Codes(CodesDict::Ready(_)) => {
                    return Ok(Progress::stopped_at(Stopped::ChunkEnd));
                }
                ChunkDictionary::Materialized(_) => {
                    return Err(ReadError::DictionaryCodesNotActive);
                }
            }
        };
        debug_assert!(!active.page.as_ref().is_some_and(|c| c.page.uses_scratch()));
        // A dictionary page is a required PLAIN page of the column's values, so it is
        // read out as one, converted as any PLAIN page is.
        let dictionary_plan = plan.dictionary_page();
        let entry_count = dict.entries_left();
        // A dictionary has no levels, so `BatchTarget::reserve` turns away every ancestor.
        let mut batch = BatchTarget::reserve(output, dictionary_plan, entry_count)?;
        let mut stopped = Stopped::Done;
        if entry_count == 0 {
            let mut buffers = self.storage.page.buffers(codecs);
            if let Some(stop) = dict.verify_empty(bytes, &mut buffers)? {
                stopped = stop;
            }
        } else {
            let mut buffers = self.storage.page.buffers(codecs);
            let step_stop = match dict.read(
                bytes,
                dictionary_plan,
                &mut buffers,
                batch.step(entry_count, false).values,
            )? {
                Ok(step) => {
                    batch.advance(&step);
                    step.output_full.map(|full| Stopped::OutputFull {
                        buffer: OutputBuffer::Values,
                        needed: full.needed,
                    })
                }
                Err(stop) => Some(stop),
            };
            if let Some(stop) = step_stop {
                stopped = stop;
            }
        }
        // The dictionary stays pending until its body is verified and its last entry is
        // read out. Until then no data page is prepared into `scratch`, so a compressed
        // dictionary's decompressed bytes stay in `scratch` between calls.
        active.dictionary =
            ChunkDictionary::Codes(if dict.entries_left() == 0 && stopped == Stopped::Done {
                let total_entries = dict.entry_count();
                CodesDict::Ready(CodesDecode {
                    dictionary_value_count: total_entries,
                    code_width: DictionaryCodeWidth::for_dict_len_with_min(
                        total_entries,
                        active.options.min_dictionary_code_width(),
                    ),
                })
            } else {
                CodesDict::Pending(dict)
            });
        Ok(batch.commit(stopped))
    }

    /// Decodes up to `row_count` rows into `output`, after the rows already in it,
    /// crossing from page to page as needed.
    ///
    /// `bytes` must hold the same bytes of the file on every call for one chunk. The
    /// call stops early, and says why, at the end of the chunk, when `bytes` does not
    /// hold what comes next, or (for variable-width `BYTE_ARRAY` columns) when `output`'s
    /// values buffer does not have room for the next string; the rows it wrote stay
    /// written.
    ///
    /// When [`is_dictionary_codes`](Self::is_dictionary_codes) is `true`,
    /// [`read_dictionary`](Self::read_dictionary) must finish first; `read` then writes
    /// compact unsigned integer codes (`1`, `2`, or `4` bytes per row) into
    /// `output.values` without requiring `output.offsets`.
    ///
    /// When ancestors' buffers are attached via [`ColumnOutput::with_ancestors`], every
    /// ancestor bitmap is filled in the same pass over the levels, appending at
    /// `output.row_count()` and accumulating each ancestor's
    /// [`slot_count`](super::AncestorOutput::slot_count) and
    /// [`null_count`](super::AncestorOutput::null_count). Every ancestor's levels must be
    /// within the chunk's, and every bitmap must hold `output.row_count() + row_count`
    /// bits.
    ///
    /// # Errors
    ///
    /// Returns an error if [`read_dictionary`](Self::read_dictionary) has not finished in
    /// dictionary-codes mode, if `output` lacks required offsets or validity buffers or
    /// cannot hold the rows asked for, in its buffers or past a `u32` of rows
    /// ([`ReadError::RowsBeyondLimit`]), or if a variable-width column is read into an
    /// output already holding more value bytes than an offset reaches
    /// ([`ReadError::ValuesBeyondOffsets`]) (in each case nothing is read), if an attached
    /// [`AncestorOutput`](super::AncestorOutput) has levels outside the chunk's
    /// ([`ReadError::InvalidAncestor`]) or an undersized buffer
    /// ([`ReadError::AncestorTooSmall`]), if a `BYTE_ARRAY` value contains
    /// invalid UTF-8 when [`ReadOptions::validate_utf8`] is enabled, if a `BYTE_ARRAY`
    /// decimal is too long for its integer ([`PageReadError::DecimalTooWide`]), or if a page
    /// is malformed, fails its checksum, or uses something Parkay does not read yet.
    /// After a page error the chunk cannot be read further.
    pub fn read(
        &mut self,
        bytes: ChunkBytes<'_>,
        codecs: &mut Codecs,
        output: &mut ColumnOutput<'_, '_>,
        row_count: u32,
    ) -> Result<Progress, ReadError> {
        let Some(active) = &mut self.active else {
            return Ok(empty_reader_progress(row_count));
        };
        let plan = active.read_plan()?;
        let mut batch = BatchTarget::reserve(output, plan, row_count)?;
        let mut ctx = DecodeContext {
            bytes,
            codecs,
            storage: &mut self.storage,
        };
        let stopped = if plan.repeated() {
            active.read_repeated_pages(&mut ctx, plan, &mut batch, row_count, None)?
        } else {
            active.read_pages(&mut ctx, plan, &mut batch)?
        };
        Ok(batch.commit(stopped))
    }

    /// Passes over up to `row_count` rows without decoding them.
    ///
    /// For a column without repetition, a skip
    /// reads page headers and nothing else: no page body is fetched, checksummed, or
    /// decompressed, the dictionary page is passed over, and `codecs` is not touched, so
    /// `bytes` need only hold the headers. Rows skipped partway into a page are counted,
    /// and the page's decoders catch up when a later `read` needs that page. A page that
    /// is malformed past its header, or fails its checksum, is therefore reported by that
    /// `read`, and never if the rest of the page is skipped too.
    ///
    /// A repeated column's rows end where its repetition levels say, which in a version 1
    /// page are inside the compressed body: skipping part of such a page will fetch,
    /// checksum, and decompress it with `codecs` to walk them. If a previous `read` on a
    /// repeated column paused mid-row (on [`Stopped::OutputFull`] or
    /// [`Stopped::MissingBytes`]), a non-zero `skip` discards that open row's remaining
    /// continuation entries before counting `row_count` skipped rows.
    ///
    /// # Errors
    ///
    /// Returns [`ReadError::DictionaryNotRead`] in dictionary-codes mode when skipping a
    /// version 1 repeated page before [`read_dictionary`](Self::read_dictionary) has
    /// finished, or an error if a page header or body is malformed or uses something
    /// Parkay does not read yet. After a page error the chunk cannot be read further.
    pub fn skip(
        &mut self,
        bytes: ChunkBytes<'_>,
        codecs: &mut Codecs,
        row_count: u32,
    ) -> Result<Progress, ReadError> {
        let Some(active) = &mut self.active else {
            return Ok(empty_reader_progress(row_count));
        };
        let plan = active.chunk;
        if plan.repeated() {
            let mut ctx = DecodeContext {
                bytes,
                codecs,
                storage: &mut self.storage,
            };
            return active.skip_repeated_pages(&mut ctx, plan, row_count, None);
        }
        let mut rows = 0_u32;
        // Bounded: every pass skips at least one row, starts a page, or leaves the loop.
        let stopped = loop {
            if rows == row_count {
                break Stopped::Done;
            }
            let Some(current) = &mut active.page else {
                if let Some(stop) = active.next_page(bytes, plan, &mut self.storage.page)? {
                    break stop;
                }
                continue;
            };
            let count = (row_count - rows).min(current.page.entries_left());
            if count == current.page.entries_left() {
                active.clear_page();
            } else {
                current.page.skip(count);
            }
            rows += count;
        };
        Ok(Progress {
            row_count: rows,
            null_count: 0,
            stopped,
        })
    }
}

impl ActiveChunk {
    /// Drops the active page and any V1 row-count check attached to it.
    #[inline]
    fn clear_page(&mut self) {
        self.page = None;
    }

    /// Returns the chunk's decode plan, attaching dictionary-code width when
    /// dictionary-codes mode is active and verifying that the dictionary has been read.
    #[inline]
    fn read_plan(&self) -> Result<ChunkPlan, ReadError> {
        match self.dictionary {
            ChunkDictionary::Materialized(_) => Ok(self.chunk),
            ChunkDictionary::Codes(CodesDict::Ready(codes)) => Ok(self.chunk.with_codes(codes)),
            ChunkDictionary::Codes(CodesDict::AwaitingHeader | CodesDict::Pending(_)) => {
                Err(ReadError::DictionaryNotRead)
            }
        }
    }

    /// Skips `count` entries on `self.page` without touching its body, dropping the page
    /// when all of its remaining entries are skipped.
    #[inline]
    fn skip_active_page_rows(&mut self, count: u32) {
        if let Some(current) = &mut self.page {
            if count == current.page.entries_left() {
                self.clear_page();
            } else {
                current.page.skip(count);
            }
        }
    }

    /// Opens the next data page for `read_repeated_pages`, closing any `OpenRead` row
    /// when a V2 page, indexed page, or chunk end is reached.
    fn start_repeated_read_page(
        &mut self,
        ctx: &mut DecodeContext<'_>,
        plan: ChunkPlan,
        batch: &mut BatchTarget<'_, '_>,
        offset_index: Option<&mut IndexedPages<'_>>,
        rows_owed: u32,
    ) -> Result<Option<Stopped>, ReadError> {
        let has_index = offset_index.is_some();
        match self.advance_to_page_or_skip(
            ctx.bytes,
            plan,
            &mut ctx.storage.page,
            offset_index,
            rows_owed,
            |_| false,
        )? {
            PageAdvance::Loaded => {
                if self.row_state == RowState::OpenRead
                    && (self.page.as_ref().is_some_and(|c| c.page.is_v2()) || has_index)
                {
                    self.row_state = RowState::Closed;
                    batch.add_rows(1);
                }
                Ok(None)
            }
            PageAdvance::Skipped(_) => Ok(None),
            PageAdvance::Stop(stop) => {
                if stop == Stopped::ChunkEnd && self.row_state == RowState::OpenRead {
                    self.row_state = RowState::Closed;
                    batch.add_rows(1);
                    if rows_owed == 1 {
                        return Ok(Some(Stopped::Done));
                    }
                }
                Ok(Some(stop))
            }
        }
    }

    /// Page loop for repeated columns: walks both level streams per page, tracks rows
    /// across V1/V2 page boundaries and `OutputFull`/`MissingBytes` pauses, and decodes
    /// leaf values through the same `page/values/` and `layout/` path. Stops once
    /// `row_budget` additional rows are written into `batch` or a stop condition occurs.
    fn read_repeated_pages(
        &mut self,
        ctx: &mut DecodeContext<'_>,
        plan: ChunkPlan,
        batch: &mut BatchTarget<'_, '_>,
        row_budget: u32,
        mut offset_index: Option<&mut IndexedPages<'_>>,
    ) -> Result<Stopped, ReadError> {
        let target_rows = batch.rows_written() + row_budget;
        // Bounded: every pass consumes at least one entry, closes an open row, loads the
        // dictionary or starts a page, or leaves the loop.
        loop {
            let rows_owed = target_rows - batch.rows_written();
            if rows_owed == 0 {
                return Ok(Stopped::Done);
            }
            if self.row_state == RowState::OpenSkip {
                if let Some(stop) = self.drain_open_skip(ctx, plan)? {
                    return Ok(stop);
                }
                continue;
            }
            if self.page.is_none() {
                if let Some(stop) = self.start_repeated_read_page(
                    ctx,
                    plan,
                    batch,
                    offset_index.as_deref_mut(),
                    rows_owed,
                )? {
                    return Ok(stop);
                }
                continue;
            }
            if let Some(stop) = self.ensure_dictionary_ready(ctx, plan, DictionaryUse::Read)? {
                return Ok(stop);
            }
            let Some(current) = &mut self.page else {
                continue;
            };
            let page = &mut current.page;
            let was_open = self.row_state == RowState::OpenRead;
            let row_start_budget = rows_owed - u32::from(was_open);
            if let Some(stop) = batch.check_slot_offsets_room(page.entries_left()) {
                return Ok(stop);
            }
            let slot_limit = batch.repeated_step_limit();
            let was_v2 = page.is_v2();
            let must_start_row = self.row_state == RowState::Closed && page.is_at_start();
            let mut buffers = ctx.storage.page.buffers(ctx.codecs);
            let repeated = match page.read_repeated(
                ctx.bytes,
                plan,
                &mut buffers,
                batch.step(slot_limit.slot_count(), true),
                row_start_budget,
                must_start_row,
            )? {
                Ok(repeated) => repeated,
                Err(stop) => return Ok(stop),
            };
            batch.advance(&repeated.step);
            let entries_left = page.entries_left();
            let page_finished = entries_left == 0;
            self.record_v1_repeated_rows(repeated.row_starts, page_finished)?;
            let total_open = u32::from(was_open) + repeated.row_starts;
            let closed_by_budget =
                repeated.walk_stop == WalkStop::RowBudget && repeated.step.output_full.is_none();
            let closed_by_page_end = (was_v2 || offset_index.is_some())
                && page_finished
                && repeated.step.output_full.is_none();
            if closed_by_budget || closed_by_page_end {
                batch.add_rows(total_open);
                self.row_state = RowState::Closed;
            } else if total_open > 0 {
                batch.add_rows(total_open - 1);
                self.row_state = RowState::OpenRead;
            } else {
                self.row_state = RowState::Closed;
            }
            if page_finished {
                self.clear_page();
            }
            if let Some(full) = repeated.step.output_full {
                if batch.is_variable_at_offset_limit() && self.row_state == RowState::OpenRead {
                    return Err(ReadError::OffsetsBeyondLimit);
                }
                return Ok(Stopped::OutputFull {
                    buffer: OutputBuffer::Values,
                    needed: full.needed,
                });
            }
            match (repeated.walk_stop, slot_limit) {
                (WalkStop::EntriesExhausted | WalkStop::RowBudget, _)
                | (WalkStop::LeafSlotsFull, LeafSlotLimit::StepCap(_)) => {}
                (WalkStop::LeafSlotsFull, LeafSlotLimit::Buffer { buffer, .. }) => {
                    return Ok(batch.output_full_for(buffer, entries_left));
                }
                (WalkStop::BufferFull { index }, _) => {
                    return Ok(
                        batch.output_full_for(OutputBuffer::Ancestor { index }, entries_left)
                    );
                }
                (WalkStop::OffsetsLimit { .. }, _) => return Err(ReadError::OffsetsBeyondLimit),
            }
        }
    }

    /// The one page loop of `read`, for every value kind and encoding: it finds pages and
    /// hands each the part of `batch` its slots go to. What differs between kinds is in
    /// `plan`, which the page branches on once per step.
    fn read_pages(
        &mut self,
        ctx: &mut DecodeContext<'_>,
        plan: ChunkPlan,
        batch: &mut BatchTarget<'_, '_>,
    ) -> Result<Stopped, ReadError> {
        // Bounded: every pass reads at least one entry, loads the dictionary or starts a
        // page (after which the next pass reads from it), or leaves the loop.
        loop {
            let slots_left = batch.slots_left();
            if slots_left == 0 {
                return Ok(Stopped::Done);
            }
            if self.page.is_none() {
                if let Some(stop) = self.next_page(ctx.bytes, plan, &mut ctx.storage.page)? {
                    return Ok(stop);
                }
                continue;
            }
            if let Some(stop) = self.ensure_dictionary_ready(ctx, plan, DictionaryUse::Read)? {
                return Ok(stop);
            }
            // The page is used in place: copying it out of `self.page` and back each
            // batch cost about 1% of `int32` reads.
            let Some(current) = &mut self.page else {
                continue;
            };
            let page = &mut current.page;
            // Every entry of a column without repetition fills one slot.
            let slot_count = slots_left
                .min(page.entries_left())
                .min(batch.variable_step_slot_cap());
            let mut buffers = ctx.storage.page.buffers(ctx.codecs);
            let step_stop =
                read_step(page, ctx.bytes, plan, &mut buffers, batch, slot_count, true)?;
            if page.entries_left() == 0 {
                self.clear_page();
            }
            if let Some(stop) = step_stop {
                return Ok(stop);
            }
        }
    }

    /// Passes over continuation entries (`rep > 0`) of a row left open by an earlier
    /// `skip` that ended at a V1 page boundary.
    ///
    /// Returns `Ok(Some(stop))` if `ChunkEnd` or `MissingBytes` is hit before the row
    /// closes; otherwise sets `self.row_state = RowState::Closed` and returns `Ok(None)`.
    fn drain_open_skip(
        &mut self,
        ctx: &mut DecodeContext<'_>,
        plan: ChunkPlan,
    ) -> Result<Option<Stopped>, ReadError> {
        debug_assert_eq!(self.row_state, RowState::OpenSkip);
        loop {
            if self.page.is_none() {
                if let Some(stop) = self.next_page(ctx.bytes, plan, &mut ctx.storage.page)? {
                    if stop == Stopped::ChunkEnd {
                        self.row_state = RowState::Closed;
                    }
                    return Ok(Some(stop));
                }
                if self.page.as_ref().is_some_and(|c| c.page.is_v2()) {
                    self.row_state = RowState::Closed;
                    return Ok(None);
                }
                continue;
            }
            if let Some(stop) = self.ensure_dictionary_ready(ctx, plan, DictionaryUse::Skip)? {
                return Ok(Some(stop));
            }
            let Some(current) = &mut self.page else {
                continue;
            };
            let page = &mut current.page;
            let was_v2 = page.is_v2();
            let mut buffers = ctx.storage.page.buffers(ctx.codecs);
            let skip = match page.skip_repeated(ctx.bytes, plan, &mut buffers, 0, false)? {
                Ok(res) => res,
                Err(stop) => return Ok(Some(stop)),
            };
            let page_finished = page.entries_left() == 0;
            if page_finished {
                self.clear_page();
            }
            if skip.hit_budget || (was_v2 && page_finished) {
                self.row_state = RowState::Closed;
                return Ok(None);
            }
        }
    }

    /// Skips up to `row_count` top-level rows of a repeated column. Whole untouched V2
    /// pages are skipped by their header's `row_count` without touching `codecs`; V1 and
    /// partial V2 pages walk repetition levels only.
    fn skip_repeated_pages(
        &mut self,
        ctx: &mut DecodeContext<'_>,
        plan: ChunkPlan,
        row_count: u32,
        mut offset_index: Option<&mut IndexedPages<'_>>,
    ) -> Result<Progress, ReadError> {
        if row_count == 0 {
            return Ok(Progress::stopped_at(Stopped::Done));
        }
        self.row_state.abandon_open_read();
        let mut rows_skipped = 0_u32;
        let stopped = loop {
            if rows_skipped == row_count {
                break Stopped::Done;
            }
            if self.row_state == RowState::OpenSkip {
                if let Some(stop) = self.drain_open_skip(ctx, plan)? {
                    break stop;
                }
                continue;
            }
            let rows_left = row_count - rows_skipped;
            if self.page.is_none() {
                match self.advance_to_page_or_skip(
                    ctx.bytes,
                    plan,
                    &mut ctx.storage.page,
                    offset_index.as_deref_mut(),
                    rows_left,
                    |_| true,
                )? {
                    PageAdvance::Loaded => continue,
                    PageAdvance::Skipped(rows) => {
                        rows_skipped += rows;
                        continue;
                    }
                    PageAdvance::Stop(stop) => break stop,
                }
            }
            if let Some(v2_rows) = self.page.as_ref().and_then(|c| c.page.v2_whole_row_count())
                && v2_rows <= rows_left
            {
                self.clear_page();
                rows_skipped += v2_rows;
                continue;
            }
            if let Some(stop) = self.ensure_dictionary_ready(ctx, plan, DictionaryUse::Skip)? {
                break stop;
            }
            let Some(current) = &mut self.page else {
                continue;
            };
            let page = &mut current.page;
            let was_v2 = page.is_v2();
            let must_start_row = self.row_state == RowState::Closed && page.is_at_start();
            let mut buffers = ctx.storage.page.buffers(ctx.codecs);
            let skip = match page.skip_repeated(
                ctx.bytes,
                plan,
                &mut buffers,
                rows_left,
                must_start_row,
            )? {
                Ok(res) => res,
                Err(stop) => break stop,
            };
            let page_finished = page.entries_left() == 0;
            self.record_v1_repeated_rows(skip.row_starts, page_finished)?;
            rows_skipped += skip.row_starts;
            if page_finished {
                self.clear_page();
            }
            if skip.hit_budget || (offset_index.is_some() && page_finished) {
                self.row_state = RowState::Closed;
            } else if !was_v2 && skip.row_starts > 0 {
                // Reached the end of a V1 page inside a skipped row: defer checking
                // whether the next page continues it until the next `read` or `skip`.
                self.row_state = RowState::OpenSkip;
            }
        };
        Ok(Progress {
            row_count: rows_skipped,
            null_count: 0,
            stopped,
        })
    }

    /// Ensures a pending dictionary is ready before preparing `self.page` into
    /// `ctx.storage.page.scratch` or reading dictionary-encoded values from it.
    ///
    /// In dictionary-codes mode, a pending dictionary must be read by the caller via
    /// [`ColumnReader::read_dictionary`] before any V1 page is prepared into `scratch`,
    /// or this returns [`ReadError::DictionaryNotRead`].
    #[inline]
    fn ensure_dictionary_ready(
        &mut self,
        ctx: &mut DecodeContext<'_>,
        plan: ChunkPlan,
        usage: DictionaryUse,
    ) -> Result<Option<Stopped>, ReadError> {
        let Some(current) = &self.page else {
            return Ok(None);
        };
        if usage == DictionaryUse::Skip && current.page.is_v2() && !current.page.is_encrypted() {
            return Ok(None);
        }
        match self.dictionary {
            ChunkDictionary::Codes(CodesDict::AwaitingHeader | CodesDict::Pending(_)) => {
                Err(ReadError::DictionaryNotRead)
            }
            ChunkDictionary::Materialized(MaterializedDict::Pending(dict)) => {
                if !current.page.uses_dictionary() {
                    return Ok(None);
                }
                self.load_dictionary(ctx, dict, plan)
            }
            ChunkDictionary::Materialized(
                MaterializedDict::None { .. } | MaterializedDict::Loaded { .. },
            )
            | ChunkDictionary::Codes(CodesDict::Ready(_)) => Ok(None),
        }
    }

    /// Loads the chunk's dictionary page for materialized reads.
    ///
    /// Kept out of line: it runs once per chunk, inside the per-batch loop of `read`.
    #[inline(never)]
    fn load_dictionary(
        &mut self,
        ctx: &mut DecodeContext<'_>,
        dict: PendingDictionary,
        plan: ChunkPlan,
    ) -> Result<Option<Stopped>, ReadError> {
        debug_assert!(!self.page.as_ref().is_some_and(|c| c.page.uses_scratch()));
        // The dictionary is read as a PLAIN page is, so converted entries are stored in
        // their output form and gathered as they are. It is taken out of the reader while
        // it loads, and its page, which looks nothing up, is handed the empty one left.
        let mut dictionary = std::mem::take(&mut ctx.storage.page.dictionary);
        ctx.storage.page.rotate_scratch_if_shared();
        let mut buffers = ctx.storage.page.buffers(ctx.codecs);
        let loaded = dict.load_dictionary(
            &mut dictionary,
            ctx.bytes,
            plan.dictionary_page(),
            &mut buffers,
            self.limits.page_size_max(),
        );
        ctx.storage.page.dictionary = dictionary;
        let stop = loaded?;
        if stop.is_none() {
            self.dictionary = ChunkDictionary::Materialized(MaterializedDict::Loaded {
                entry_count: dict.entry_count(),
            });
        }
        Ok(stop)
    }

    /// Starts the next non-empty data page into `self.page`, passing over empty, index,
    /// and dictionary pages, or returns why progress must stop.
    ///
    /// Kept out of line so header decoding stays out of the per-batch loops of `read`
    /// and `skip`.
    #[inline(never)]
    fn next_page(
        &mut self,
        bytes: ChunkBytes<'_>,
        plan: ChunkPlan,
        page_scratch: &mut PageScratch,
    ) -> Result<Option<Stopped>, ReadError> {
        // Bounded: every pass consumes a page header or leaves.
        while self.page.is_none() {
            if self.remaining_entries.is_empty() {
                return Ok(Some(Stopped::ChunkEnd));
            }
            if let Some(stop) = self.page_begin(bytes, plan, page_scratch)? {
                return Ok(Some(stop));
            }
        }
        Ok(None)
    }

    /// Decodes the header at `self.position` and moves past its page: a non-empty data
    /// page becomes `self.page`, a dictionary page is recorded as pending, and index and
    /// empty pages are passed over. No page body is touched.
    ///
    /// Leaves `self.position` unchanged when header bytes are missing.
    fn page_begin(
        &mut self,
        bytes: ChunkBytes<'_>,
        plan: ChunkPlan,
        page_scratch: &mut PageScratch,
    ) -> Result<Option<Stopped>, ReadError> {
        debug_assert!(self.page.is_none());
        debug_assert!(self.position <= self.chunk_end);
        let offset = self.position;
        let chunk_size_left = self.chunk_end - self.position;
        if chunk_size_left == 0 {
            return match self.remaining_entries {
                RemainingEntries::AtMost(_) => {
                    self.remaining_entries = RemainingEntries::AtMost(0);
                    Ok(Some(Stopped::ChunkEnd))
                }
                RemainingEntries::Exact(left) => Err(ReadError::ValuesMissing { left }),
            };
        }
        let input = bytes.from(self.position);
        let Some((header, body, crypto_overhead)) =
            self.read_page_frame(input, chunk_size_left, page_scratch)?
        else {
            let fetch_size = HEADER_FETCH_SIZE_MIN.max((input.len() as u64).saturating_mul(2));
            return Ok(Some(Stopped::MissingBytes {
                start: self.position,
                end: self.position + fetch_size.min(chunk_size_left),
            }));
        };
        let next_page_offset = body.offset + u64::from(body.size);
        debug_assert!(next_page_offset <= self.chunk_end);

        match parse_page_header(&header, body, plan, crypto_overhead)
            .map_err(|source| ReadError::page(offset, source))?
        {
            ParsedHeader::Index => {}
            ParsedHeader::Dictionary(dict) => match self.dictionary {
                ChunkDictionary::Materialized(MaterializedDict::None {
                    seen_data_page: false,
                }) => {
                    self.dictionary =
                        ChunkDictionary::Materialized(MaterializedDict::Pending(dict));
                }
                ChunkDictionary::Codes(CodesDict::AwaitingHeader) => {
                    self.dictionary = ChunkDictionary::Codes(CodesDict::Pending(dict));
                }
                _ => {
                    return Err(ReadError::page(offset, PageReadError::UnexpectedDictionary));
                }
            },
            ParsedHeader::Data {
                entry_count,
                v2_row_count,
                page,
            } => {
                let is_dictionary_encoded = matches!(page.encoding, PageEncoding::Dictionary(_));
                match self.dictionary {
                    ChunkDictionary::Codes(CodesDict::AwaitingHeader) => {
                        return Err(ReadError::page(offset, PageReadError::DictionaryMissing));
                    }
                    ChunkDictionary::Codes(_) if !is_dictionary_encoded => {
                        return Err(ReadError::page(offset, PageReadError::DictionaryFallback));
                    }
                    ChunkDictionary::Materialized(MaterializedDict::None { .. })
                        if is_dictionary_encoded =>
                    {
                        return Err(ReadError::page(offset, PageReadError::DictionaryMissing));
                    }
                    _ => {}
                }
                let entries_left = self.remaining_entries.count();
                if u64::from(entry_count) > entries_left {
                    return Err(ReadError::page(
                        offset,
                        PageReadError::ValueCount {
                            found: entry_count,
                            left: entries_left,
                        },
                    ));
                }
                self.dictionary.mark_data_page_seen();
                #[cfg(feature = "encryption")]
                if let Some(enc) = &mut self.encryption {
                    enc.next_data_page_ordinal = enc.next_data_page_ordinal.saturating_add(1);
                }
                self.remaining_entries.consume(u64::from(entry_count));
                if entry_count > 0 {
                    page_scratch.rotate_scratch_if_shared();
                    self.page = Some(CurrentPage::new(ActivePage::new(
                        entry_count,
                        v2_row_count,
                        page,
                    )));
                }
            }
        }
        self.position = next_page_offset;
        Ok(None)
    }

    #[cfg(feature = "encryption")]
    fn read_page_frame(
        &self,
        input: &[u8],
        chunk_size_left: u64,
        page_scratch: &mut PageScratch,
    ) -> Result<Option<(crate::page::header::PageHeader, StoredBody, u32)>, ReadError> {
        let offset = self.position;
        let (frame_opt, crypto_overhead, encryption) =
            if let (Some(enc), Some(dec)) = (self.encryption, page_scratch.decryptor.as_ref()) {
                let page_aad = if offset < enc.data_page_offset {
                    PageAad::Dictionary
                } else {
                    let ordinal = i16::try_from(enc.next_data_page_ordinal).map_err(|_err| {
                        ReadError::page(offset, PageError::Crypto(CryptoError::OrdinalOutOfRange))
                    })?;
                    PageAad::Data { ordinal }
                };
                let frame = page_frame_encrypted(
                    input,
                    chunk_size_left,
                    &self.limits,
                    dec,
                    page_aad,
                    &mut page_scratch.aad_buf,
                    &mut page_scratch.decrypt_buf,
                )
                .map_err(|source| ReadError::page(offset, source))?;
                (frame, dec.body_overhead(), Some(page_aad))
            } else {
                let frame = page_frame(input, chunk_size_left, &self.limits)
                    .map_err(|source| ReadError::page(offset, source))?;
                (frame, 0, None)
            };
        Ok(frame_opt.map(|frame| {
            let header = frame.header;
            let body = StoredBody {
                page_offset: offset,
                offset: offset + u64::from(frame.header_size),
                size: header.compressed_size,
                crc: self
                    .options
                    .verify_checksums()
                    .then_some(header.crc)
                    .flatten(),
                encryption,
            };
            (header, body, crypto_overhead)
        }))
    }

    #[cfg(not(feature = "encryption"))]
    fn read_page_frame(
        &self,
        input: &[u8],
        chunk_size_left: u64,
        _page_scratch: &mut PageScratch,
    ) -> Result<Option<(crate::page::header::PageHeader, StoredBody, u32)>, ReadError> {
        let offset = self.position;
        let frame_opt = page_frame(input, chunk_size_left, &self.limits)
            .map_err(|source| ReadError::page(offset, source))?;
        Ok(frame_opt.map(|frame| {
            let header = frame.header;
            let body = StoredBody {
                page_offset: offset,
                offset: offset + u64::from(frame.header_size),
                size: header.compressed_size,
                crc: self
                    .options
                    .verify_checksums()
                    .then_some(header.crc)
                    .flatten(),
            };
            (header, body, 0)
        }))
    }
}

/// Reads `slot_count` entries of `page` into the next slots of `batch`: the one step of
/// `read`. Returns why the call must stop, if it must: `bytes` does not hold the page's
/// body, or byte arrays filled the values buffer.
#[inline]
fn read_step(
    page: &mut ActivePage,
    bytes: ChunkBytes<'_>,
    plan: ChunkPlan,
    buffers: &mut ReaderBuffers<'_>,
    batch: &mut BatchTarget<'_, '_>,
    slot_count: u32,
    allow_borrowed_view: bool,
) -> Result<Option<Stopped>, ReadError> {
    let step = match page.read(
        bytes,
        plan,
        buffers,
        batch.step(slot_count, allow_borrowed_view),
    )? {
        Ok(step) => step,
        Err(stop) => return Ok(Some(stop)),
    };
    batch.advance(&step);
    Ok(step.output_full.map(|full| Stopped::OutputFull {
        buffer: OutputBuffer::Values,
        needed: full.needed,
    }))
}

/// Progress returned by `read` or `skip` before [`ColumnReader::begin`] has been called.
const fn empty_reader_progress(row_count: u32) -> Progress {
    Progress::stopped_at(if row_count == 0 {
        Stopped::Done
    } else {
        Stopped::ChunkEnd
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::encoding::ValueWidth;
    use crate::encoding::delta_binary_packed::DeltaValueType;
    use crate::errors::RleError;
    use crate::page::Codec;
    use crate::read::column::chunk::TypeEncodings;
    use crate::read::column::layout::{Conversion, DecimalWidth, StoredForm, ValuesDecode};
    use crate::thrift::test_support::{Value, encoded};

    struct V2HeaderSpec {
        value_count: i32,
        null_count: i32,
        def_levels_size: i32,
        encoding: i32,
        uncompressed_size: i32,
        compressed_size: i32,
        is_compressed: bool,
        crc: Option<u32>,
    }

    fn v2_page_header(
        value_count: i32,
        uncompressed_size: i32,
        compressed_size: i32,
        is_compressed: bool,
        crc: Option<u32>,
    ) -> Vec<u8> {
        v2_encoded_page_header(&V2HeaderSpec {
            value_count,
            null_count: 0,
            def_levels_size: 0,
            encoding: 0, // PLAIN
            uncompressed_size,
            compressed_size,
            is_compressed,
            crc,
        })
    }

    #[cfg(feature = "snappy")]
    fn v2_nullable_page_header(
        value_count: i32,
        null_count: i32,
        def_levels_size: i32,
        uncompressed_size: i32,
        compressed_size: i32,
        is_compressed: bool,
        crc: Option<u32>,
    ) -> Vec<u8> {
        v2_encoded_page_header(&V2HeaderSpec {
            value_count,
            null_count,
            def_levels_size,
            encoding: 0, // PLAIN
            uncompressed_size,
            compressed_size,
            is_compressed,
            crc,
        })
    }

    fn v2_encoded_page_header(spec: &V2HeaderSpec) -> Vec<u8> {
        let data_v2 = vec![
            (1, Value::I32(spec.value_count)),
            (2, Value::I32(spec.null_count)),
            (3, Value::I32(spec.value_count)),
            (4, Value::I32(spec.encoding)),
            (5, Value::I32(spec.def_levels_size)),
            (6, Value::I32(0)),
            (7, Value::Bool(spec.is_compressed)),
        ];
        let mut fields = vec![
            (1, Value::I32(3)), // DATA_PAGE_V2
            (2, Value::I32(spec.uncompressed_size)),
            (3, Value::I32(spec.compressed_size)),
        ];
        if let Some(crc) = spec.crc {
            fields.push((4, Value::I32(crc.cast_signed())));
        }
        fields.push((8, Value::Struct(data_v2)));
        encoded(&Value::Struct(fields))
    }

    fn dict_page_header(
        value_count: i32,
        uncompressed_size: i32,
        compressed_size: i32,
        encoding: i32,
        crc: Option<u32>,
    ) -> Vec<u8> {
        let dict_hdr = vec![(1, Value::I32(value_count)), (2, Value::I32(encoding))];
        let mut fields = vec![
            (1, Value::I32(2)), // DICTIONARY_PAGE
            (2, Value::I32(uncompressed_size)),
            (3, Value::I32(compressed_size)),
        ];
        if let Some(crc) = crc {
            fields.push((4, Value::I32(crc.cast_signed())));
        }
        fields.push((7, Value::Struct(dict_hdr)));
        encoded(&Value::Struct(fields))
    }

    impl ColumnReader {
        fn plan_mut(&mut self) -> &mut ChunkPlan {
            &mut self.active.as_mut().unwrap().chunk
        }

        fn set_values_decode(&mut self, values_decode: ValuesDecode) {
            let plan = self.plan_mut();
            plan.stored_form = match values_decode {
                ValuesDecode::Fixed(width) => StoredForm::Fixed(width),
                ValuesDecode::Bits => StoredForm::Bits,
                ValuesDecode::ByteArray { .. } => StoredForm::ByteArray,
                ValuesDecode::Converted(conversion) => match conversion.stored_width() {
                    Some(width) => StoredForm::Fixed(width),
                    None => StoredForm::ByteArray,
                },
            };
            plan.values_decode = values_decode;
            plan.type_encodings = match values_decode {
                ValuesDecode::ByteArray { .. }
                | ValuesDecode::Converted(
                    Conversion::DecimalFromByteArray { .. } | Conversion::DecimalFromFixed { .. },
                ) => TypeEncodings::DeltaByteArray,
                ValuesDecode::Bits
                | ValuesDecode::Fixed(_)
                | ValuesDecode::Converted(
                    Conversion::Int32ToNarrow(_) | Conversion::Int96ToNanoseconds,
                ) => TypeEncodings::None,
            };
        }
    }

    fn reader_for_raw_chunk(
        chunk_len: usize,
        value_count: u64,
        codec: Option<Codec>,
    ) -> ColumnReader {
        ColumnReader {
            float_order: FloatOrder::Sql,
            active: Some(ActiveChunk {
                position: 0,
                chunk_start: 0,
                chunk_end: chunk_len as u64,
                chunk_value_count: value_count,
                remaining_entries: RemainingEntries::Exact(value_count),
                chunk: ChunkPlan {
                    stored_form: StoredForm::Fixed(ValueWidth::new(4).unwrap()),
                    values_decode: ValuesDecode::Fixed(ValueWidth::new(4).unwrap()),
                    codes: None,
                    type_encodings: TypeEncodings::DeltaBinaryPacked(DeltaValueType::Int32),
                    compare_order: crate::read::column::chunk::CompareOrder::SignedInt32,
                    definition_level_max: 0,
                    repetition_level_max: 0,
                    leaf_slot_definition_level: 0,
                    codec,
                },
                row_state: RowState::Closed,
                options: ReadOptions::new(),
                limits: Limits::new(),
                dictionary: ChunkDictionary::Materialized(MaterializedDict::None {
                    seen_data_page: false,
                }),
                page: None,
                #[cfg(feature = "encryption")]
                encryption: None,
            }),
            storage: ReaderStorage::default(),
        }
    }

    #[cfg(feature = "snappy")]
    #[test]
    fn v2_page_with_is_compressed_false_in_snappy_chunk_is_read_in_place() {
        let values = [10_i32, -20, 30, 40];
        let body: Vec<u8> = values
            .iter()
            .flat_map(|value| value.to_le_bytes())
            .collect();
        let mut chunk = v2_page_header(4, 16, 16, false, None);
        chunk.extend_from_slice(&body);

        let mut reader = reader_for_raw_chunk(chunk.len(), 4, Some(Codec::Snappy));
        let mut codecs = Codecs::new();
        let mut batch = [0_u8; 16];
        let mut output = ColumnOutput::new(&mut batch);
        let progress = reader
            .read(ChunkBytes::new(&chunk, 0), &mut codecs, &mut output, 4)
            .unwrap();
        assert_eq!(
            (
                progress.row_count(),
                progress.null_count(),
                progress.stopped()
            ),
            (4, 0, Stopped::Done)
        );
        assert_eq!(batch, body.as_slice());
        assert_eq!(reader.storage.page.scratch.as_slice(), [0_u8; 0]);
    }

    #[test]
    fn row_count_overflowing_u32_is_rejected_without_panicking() {
        let mut reader = reader_for_raw_chunk(0, 0, None);
        let mut codecs = Codecs::new();
        let mut batch = [0_u8; 16];
        let mut output = ColumnOutput {
            values: &mut batch,
            offsets: None,
            validity: None,
            ancestors: &mut [],
            row_count: u32::MAX - 1,
            slot_count: u32::MAX - 1,
            null_count: 0,
            values_size: 0,
            view_buffer_index: 0,
            view_page_buffers: None,
            view_page_buffer_base: 0,
        };
        assert_eq!(
            reader.read(ChunkBytes::new(&[], 0), &mut codecs, &mut output, 2),
            Err(ReadError::RowsBeyondLimit {
                rows: u64::from(u32::MAX) + 1,
            })
        );
    }

    #[cfg(feature = "snappy")]
    #[test]
    fn v2_all_valid_compressed_nested_page_decompresses_direct_and_fills_ancestors() {
        let values: Vec<u8> = [11_i32, 22, 33, 44]
            .iter()
            .flat_map(|value| value.to_le_bytes())
            .collect();
        let compressed = snap::raw::Encoder::new().compress_vec(&values).unwrap();
        // Repeated run of 4 copies of definition level 3 (`definition_level_max == 3`, `bit_width == 2`).
        let def_levels = [8_u8, 3];
        let uncompressed_size = i32::try_from(def_levels.len() + values.len()).unwrap();
        let compressed_size = i32::try_from(def_levels.len() + compressed.len()).unwrap();
        let mut body = Vec::new();
        body.extend_from_slice(&def_levels);
        body.extend_from_slice(&compressed);

        let mut chunk =
            v2_nullable_page_header(4, 0, 2, uncompressed_size, compressed_size, true, None);
        chunk.extend_from_slice(&body);

        let mut reader = reader_for_raw_chunk(chunk.len(), 4, Some(Codec::Snappy));
        reader.plan_mut().definition_level_max = 3;
        let mut codecs = Codecs::new();
        let mut batch = [0_u8; 16];
        let mut validity = [0_u8; 1];
        let mut ancestor_1_bitmap = [0_u8; 1];
        let mut ancestor_2_bitmap = [0_u8; 1];
        let mut ancestors = [
            AncestorOutput::validity_at(1, &mut ancestor_1_bitmap),
            AncestorOutput::validity_at(2, &mut ancestor_2_bitmap),
        ];
        {
            let mut output = ColumnOutput::new(&mut batch)
                .with_validity(&mut validity)
                .with_ancestors(&mut ancestors);
            let progress = reader
                .read(ChunkBytes::new(&chunk, 0), &mut codecs, &mut output, 4)
                .unwrap();
            assert_eq!(
                (
                    progress.row_count(),
                    progress.null_count(),
                    progress.stopped()
                ),
                (4, 0, Stopped::Done)
            );
            assert_eq!(output.ancestors()[0].null_count(), 0);
            assert_eq!(output.ancestors()[1].null_count(), 0);
        }
        assert_eq!(ancestors[0].null_count(), 0);
        assert_eq!(ancestors[1].null_count(), 0);
        assert_eq!(batch, values.as_slice());
        assert_eq!(validity, [0b0000_1111]);
        assert_eq!(ancestor_1_bitmap, [0b0000_1111]);
        assert_eq!(ancestor_2_bitmap, [0b0000_1111]);
        assert!(
            reader.storage.page.scratch.is_empty(),
            "direct path must not grow scratch"
        );
    }

    #[test]
    fn byte_array_32_bit_offset_cap_triggers_output_full() {
        let mut body = Vec::new();
        body.extend_from_slice(&4_u32.to_le_bytes());
        body.extend_from_slice(b"abcd");
        let mut chunk = v2_page_header(1, 8, 8, false, None);
        chunk.extend_from_slice(&body);

        let mut reader = reader_for_raw_chunk(chunk.len(), 1, None);
        reader.set_values_decode(ValuesDecode::ByteArray {
            validate_utf8: false,
            layout: crate::read::column::BinaryLayout::Offsets32,
        });
        let mut codecs = Codecs::new();
        let mut values = [0_u8; 16];
        let mut offsets = [0_u8; 12];
        let mut output = ColumnOutput {
            values: &mut values,
            offsets: Some(&mut offsets),
            validity: None,
            ancestors: &mut [],
            row_count: 1,
            slot_count: 1,
            null_count: 0,
            values_size: (i32::MAX as u64) - 2,
            view_buffer_index: 0,
            view_page_buffers: None,
            view_page_buffer_base: 0,
        };
        let progress = reader
            .read(ChunkBytes::new(&chunk, 0), &mut codecs, &mut output, 1)
            .unwrap();
        assert_eq!(
            progress,
            Progress {
                row_count: 0,
                null_count: 0,
                stopped: Stopped::OutputFull {
                    buffer: OutputBuffer::Values,
                    needed: 4,
                },
            }
        );
    }

    #[cfg(feature = "snappy")]
    #[test]
    fn skipping_through_a_page_in_pieces_never_touches_its_body() {
        // A compressed page whose body is not valid Snappy and does not match its
        // checksum, followed by a good page.
        let garbage = [0xFF_u8; 6];
        let mut chunk = v2_page_header(4, 16, 6, true, Some(1));
        let header_size = chunk.len();
        chunk.extend_from_slice(&garbage);
        let good: Vec<u8> = [5_i32, 6]
            .iter()
            .flat_map(|value| value.to_le_bytes())
            .collect();
        chunk.extend_from_slice(&v2_page_header(2, 8, 8, false, None));
        chunk.extend_from_slice(&good);

        let mut codecs = Codecs::new();
        for pieces in [&[4_u32][..], &[1, 3], &[1, 1, 2], &[3, 1]] {
            let mut reader = reader_for_raw_chunk(chunk.len(), 6, Some(Codec::Snappy));
            for &count in pieces {
                // Only the header of the page being skipped is passed.
                let skipped = reader
                    .skip(
                        ChunkBytes::new(&chunk[..header_size], 0),
                        &mut codecs,
                        count,
                    )
                    .unwrap();
                assert_eq!(
                    (skipped.row_count(), skipped.stopped()),
                    (count, Stopped::Done)
                );
            }
            assert_eq!(reader.storage.page.scratch.as_slice(), [0_u8; 0]);
            let mut batch = [0_u8; 8];
            let mut output = ColumnOutput::new(&mut batch);
            let progress = reader
                .read(ChunkBytes::new(&chunk, 0), &mut codecs, &mut output, 2)
                .unwrap();
            assert_eq!(
                (progress.row_count(), progress.stopped()),
                (2, Stopped::Done)
            );
            assert_eq!(batch, good.as_slice());
        }
    }

    #[test]
    fn an_empty_dictionary_of_very_wide_values_allocates_nothing() {
        // A `FIXED_LEN_BYTE_ARRAY` whose schema says 1 MiB a value (as it could say 4 GiB),
        // with a dictionary of no entries and a page that looks one up.
        let width = 1 << 20;
        let mut chunk = dict_page_header(0, 0, 0, 0, None);
        let data_page_offset = chunk.len() as u64;
        chunk.extend_from_slice(&v2_encoded_page_header(&V2HeaderSpec {
            value_count: 1,
            null_count: 0,
            def_levels_size: 0,
            encoding: 8, // RLE_DICTIONARY
            uncompressed_size: 1,
            compressed_size: 1,
            is_compressed: false,
            crc: None,
        }));
        chunk.push(0); // An index bit width of 0: every index is 0.
        let mut reader = reader_for_raw_chunk(chunk.len(), 1, None);
        reader.set_values_decode(ValuesDecode::Fixed(ValueWidth::new(width).unwrap()));
        let mut values = vec![0_u8; width as usize];
        let mut output = ColumnOutput::new(&mut values);
        assert_eq!(
            reader.read(
                ChunkBytes::new(&chunk, 0),
                &mut Codecs::new(),
                &mut output,
                1
            ),
            Err(ReadError::page(
                data_page_offset,
                RleError::ValueOutOfRange { value: 0, max: 0 },
            ))
        );
        assert_eq!(reader.storage.page.dictionary.values_capacity(), 0);
    }

    #[cfg(feature = "snappy")]
    #[test]
    fn a_compressed_converted_dictionary_is_allocated_only_once_it_decompresses() {
        // A compressed dictionary of 1-byte decimals whose header claims a million
        // entries, 16 MiB once converted, over four stored bytes that are no Snappy
        // block: the read fails before the entries are allocated.
        let entry_count = 1 << 20;
        let mut chunk = dict_page_header(entry_count, entry_count, 4, 0, None);
        chunk.extend_from_slice(&[0xFF; 4]);
        // The dictionary is loaded when a data page is found after it.
        chunk.extend_from_slice(&v2_encoded_page_header(&V2HeaderSpec {
            value_count: 1,
            null_count: 0,
            def_levels_size: 0,
            encoding: 8, // RLE_DICTIONARY
            uncompressed_size: 4,
            compressed_size: 4,
            is_compressed: false,
            crc: None,
        }));
        chunk.extend_from_slice(&[12, 2, 5, 0]);
        let mut reader = reader_for_raw_chunk(chunk.len(), 1, Some(Codec::Snappy));
        reader.set_values_decode(ValuesDecode::Converted(Conversion::DecimalFromFixed {
            stored_width: ValueWidth::new(1).unwrap(),
            output: DecimalWidth::Sixteen,
        }));
        let mut values = [0_u8; 16];
        let mut output = ColumnOutput::new(&mut values);
        let read = reader.read(
            ChunkBytes::new(&chunk, 0),
            &mut Codecs::new(),
            &mut output,
            1,
        );
        assert!(
            matches!(read, Err(ReadError::Page { offset: 0, .. })),
            "{read:?}"
        );
        assert_eq!(reader.storage.page.dictionary.values_capacity(), 0);
    }

    #[test]
    fn a_converted_dictionary_is_allocated_only_once_its_bytes_are_at_hand() {
        // A dictionary of 1-byte decimals, each 16 bytes once converted: 4,096 entries
        // the header claims and the bytes passed do not hold.
        let entry_count = 4096;
        let header = dict_page_header(entry_count, entry_count, entry_count, 0, None);
        let mut chunk = header.clone();
        chunk.extend((0..entry_count).map(|index| u8::try_from(index % 128).unwrap()));
        chunk.extend_from_slice(&v2_encoded_page_header(&V2HeaderSpec {
            value_count: 1,
            null_count: 0,
            def_levels_size: 0,
            encoding: 8, // RLE_DICTIONARY
            uncompressed_size: 4,
            compressed_size: 4,
            is_compressed: false,
            crc: None,
        }));
        // Bit width 12, then a run of one index 5 in two bytes.
        chunk.extend_from_slice(&[12, 2, 5, 0]);
        let mut reader = reader_for_raw_chunk(chunk.len(), 1, None);
        reader.set_values_decode(ValuesDecode::Converted(Conversion::DecimalFromFixed {
            stored_width: ValueWidth::new(1).unwrap(),
            output: DecimalWidth::Sixteen,
        }));
        let mut values = [0_u8; 16];
        let mut output = ColumnOutput::new(&mut values);
        let progress = reader
            .read(
                ChunkBytes::new(&header, 0),
                &mut Codecs::new(),
                &mut output,
                1,
            )
            .unwrap();
        assert!(matches!(progress.stopped(), Stopped::MissingBytes { .. }));
        assert_eq!(reader.storage.page.dictionary.values_capacity(), 0);
        // Given the bytes, the entry is read converted: 5 sign-extended.
        let read = reader
            .read(
                ChunkBytes::new(&chunk, 0),
                &mut Codecs::new(),
                &mut output,
                1,
            )
            .unwrap();
        assert_eq!(read.row_count(), 1);
        assert_eq!(i128::from_le_bytes(values), 5);
    }

    #[cfg(feature = "snappy")]
    #[test]
    fn lazy_load_dictionary_skips_corrupt_dictionary_when_only_plain_pages_are_read() {
        // A compressed dictionary page with garbage body and invalid CRC-32, followed by a
        // dictionary-encoded page that is skipped, followed by a PLAIN fallback page that is read.
        let mut chunk = dict_page_header(4, 16, 6, 0, Some(0xDEAD_BEEF));
        chunk.extend_from_slice(&[0xFF; 6]);
        // Dictionary-encoded page of 2 rows (will be skipped).
        chunk.extend_from_slice(&v2_encoded_page_header(&V2HeaderSpec {
            value_count: 2,
            null_count: 0,
            def_levels_size: 0,
            encoding: 8, // RLE_DICTIONARY
            uncompressed_size: 3,
            compressed_size: 3,
            is_compressed: false,
            crc: None,
        }));
        chunk.extend_from_slice(&[1, 4, 0]);
        // PLAIN fallback page of 4 i32 values.
        let expected: Vec<u8> = [10_i32, 20, 30, 40]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        chunk.extend_from_slice(&v2_page_header(4, 16, 16, false, None));
        chunk.extend_from_slice(&expected);

        let mut reader = reader_for_raw_chunk(chunk.len(), 6, Some(Codec::Snappy));
        reader.active.as_mut().unwrap().options = ReadOptions::new().with_verify_checksums(true);
        let mut codecs = Codecs::new();

        // Skip the dictionary-encoded page, then read the PLAIN fallback page.
        let skipped = reader
            .skip(ChunkBytes::new(&chunk, 0), &mut codecs, 2)
            .unwrap();
        assert_eq!((skipped.row_count(), skipped.stopped()), (2, Stopped::Done));

        let mut batch = [0_u8; 16];
        let mut output = ColumnOutput::new(&mut batch);
        let progress = reader
            .read(ChunkBytes::new(&chunk, 0), &mut codecs, &mut output, 4)
            .unwrap();
        assert_eq!(
            (progress.row_count(), progress.stopped()),
            (4, Stopped::Done)
        );
        assert_eq!(batch, expected.as_slice());
        assert_eq!(reader.storage.page.dictionary.values_capacity(), 0);
        assert_eq!(reader.storage.page.scratch.as_slice(), [0_u8; 0]);
        assert!(matches!(
            reader.active.as_ref().unwrap().dictionary,
            ChunkDictionary::Materialized(MaterializedDict::Pending(_))
        ));
    }

    #[cfg(feature = "encryption")]
    mod encryption_regression_helpers {
        use aes::Aes128;
        use aes_gcm::aead::{AeadInPlace, KeyInit};
        use aes_gcm::{Aes128Gcm, Nonce};
        use ctr::cipher::{KeyIvInit, StreamCipher};

        use super::*;
        use crate::crypto::{
            AesKey, CipherMode, FileAad, ModuleType, NONCE_SIZE, SIZE_PREFIX_LEN, TAG_SIZE,
        };

        type Aes128Ctr32Be = ctr::Ctr32BE<Aes128>;

        pub(super) const TEST_KEY: [u8; 16] = *b"0123456789abcdef";

        pub(super) fn test_file_aad() -> FileAad {
            FileAad::new(Some(b"test_aad_prefix"), b"file_unique")
        }

        pub(super) fn test_decryptor(mode: CipherMode) -> ColumnDecryptor {
            ColumnDecryptor::new(
                AesKey::try_from(&TEST_KEY[..]).unwrap(),
                mode,
                test_file_aad(),
                0,
                0,
            )
        }

        pub(super) fn encrypt_gcm_framed(
            aad: &[u8],
            nonce: &[u8; 12],
            plaintext: &[u8],
        ) -> Vec<u8> {
            let mut buf = plaintext.to_vec();
            let tag = Aes128Gcm::new((&TEST_KEY).into())
                .encrypt_in_place_detached(Nonce::from_slice(nonce), aad, &mut buf)
                .unwrap();
            let frame_len = u32::try_from(NONCE_SIZE + buf.len() + TAG_SIZE).unwrap();
            let mut out = Vec::with_capacity(SIZE_PREFIX_LEN + frame_len as usize);
            out.extend_from_slice(&frame_len.to_le_bytes());
            out.extend_from_slice(nonce);
            out.extend_from_slice(&buf);
            out.extend_from_slice(tag.as_slice());
            out
        }

        pub(super) fn encrypt_ctr_framed(nonce: &[u8; 12], plaintext: &[u8]) -> Vec<u8> {
            let mut iv = [0_u8; 16];
            iv[..NONCE_SIZE].copy_from_slice(nonce);
            iv[15] = 1;
            let mut buf = plaintext.to_vec();
            Aes128Ctr32Be::new((&TEST_KEY).into(), &iv.into()).apply_keystream(&mut buf);
            let frame_len = u32::try_from(NONCE_SIZE + buf.len()).unwrap();
            let mut out = Vec::with_capacity(SIZE_PREFIX_LEN + frame_len as usize);
            out.extend_from_slice(&frame_len.to_le_bytes());
            out.extend_from_slice(nonce);
            out.extend_from_slice(&buf);
            out
        }

        pub(super) fn encrypt_header(
            module_type: ModuleType,
            data_ordinal: Option<i16>,
            nonce: &[u8; 12],
            header_bytes: &[u8],
        ) -> Vec<u8> {
            let file_aad = test_file_aad();
            let mut aad = Vec::new();
            match data_ordinal {
                Some(ordinal) => file_aad.write_data_page_aad(module_type, 0, 0, ordinal, &mut aad),
                None => file_aad.write_column_module_aad(module_type, 0, 0, &mut aad),
            }
            encrypt_gcm_framed(&aad, nonce, header_bytes)
        }

        pub(super) fn encrypt_body(
            mode: CipherMode,
            module_type: ModuleType,
            data_ordinal: Option<i16>,
            nonce: &[u8; 12],
            body_bytes: &[u8],
        ) -> Vec<u8> {
            match mode {
                CipherMode::AesGcmV1 => {
                    let file_aad = test_file_aad();
                    let mut aad = Vec::new();
                    match data_ordinal {
                        Some(ordinal) => {
                            file_aad.write_data_page_aad(module_type, 0, 0, ordinal, &mut aad);
                        }
                        None => file_aad.write_column_module_aad(module_type, 0, 0, &mut aad),
                    }
                    encrypt_gcm_framed(&aad, nonce, body_bytes)
                }
                CipherMode::AesGcmCtrV1 => encrypt_ctr_framed(nonce, body_bytes),
            }
        }

        pub(super) fn attach_encryption(
            reader: &mut ColumnReader,
            mode: CipherMode,
            data_page_offset: u64,
        ) {
            reader.storage.page.decryptor = Some(test_decryptor(mode));
            reader.active.as_mut().unwrap().encryption = Some(ChunkEncryption {
                data_page_offset,
                next_data_page_ordinal: 0,
            });
        }
    }

    #[cfg(feature = "encryption")]
    #[test]
    fn encrypted_v2_nullness_filter_decrypts_and_matches_plaintext() {
        use crate::crypto::{CipherMode, ModuleType};
        use crate::read::column::selection::RowSelectionMut;
        use crate::read::pruning::Predicate;
        use encryption_regression_helpers::{attach_encryption, encrypt_body, encrypt_header};

        // 8 nullable INT32 rows: valid at indices {0, 2, 5, 7}, null at {1, 3, 4, 6}.
        // Bit-packed RLE run (bit_width = 1): header = (1 << 1) | 1 = 3, payload = 0b1010_0101.
        let def_levels = [3_u8, 0b1010_0101];
        let expected_not_null = [0b1010_0101_u8];
        let expected_is_null = [!0b1010_0101_u8];

        let mut plain_v2_body = def_levels.to_vec();
        for value in [10_i32, 20, 30, 40] {
            plain_v2_body.extend_from_slice(&value.to_le_bytes());
        }

        for mode in [CipherMode::AesGcmV1, CipherMode::AesGcmCtrV1] {
            let enc_body = encrypt_body(
                mode,
                ModuleType::DataPage,
                Some(0),
                &[1_u8; 12],
                &plain_v2_body,
            );
            let raw_hdr = v2_encoded_page_header(&V2HeaderSpec {
                value_count: 8,
                null_count: 4,
                def_levels_size: i32::try_from(def_levels.len()).unwrap(),
                encoding: 0, // PLAIN
                uncompressed_size: i32::try_from(plain_v2_body.len()).unwrap(),
                compressed_size: i32::try_from(enc_body.len()).unwrap(),
                is_compressed: false,
                crc: None,
            });
            let mut chunk =
                encrypt_header(ModuleType::DataPageHeader, Some(0), &[2_u8; 12], &raw_hdr);
            chunk.extend_from_slice(&enc_body);

            for (predicate, expected_mask, expected_matched) in [
                (Predicate::IsNotNull, expected_not_null, 4),
                (Predicate::IsNull, expected_is_null, 4),
            ] {
                let mut reader = reader_for_raw_chunk(chunk.len(), 8, None);
                reader.plan_mut().definition_level_max = 1;
                attach_encryption(&mut reader, mode, 0);

                let mut mask = [0xFF_u8; 1];
                let mut sel = RowSelectionMut::new(&mut mask, 8).unwrap();
                let progress = reader
                    .filter(
                        ChunkBytes::new(&chunk, 0),
                        &mut Codecs::new(),
                        &predicate,
                        &mut sel,
                    )
                    .unwrap();
                assert_eq!(progress.rows_consumed, 8);
                assert_eq!(progress.rows_matched, expected_matched);
                assert_eq!(progress.stopped, None);
                assert_eq!(
                    mask, expected_mask,
                    "mode={mode:?}, predicate={predicate:?}"
                );
            }
        }
    }

    #[cfg(feature = "encryption")]
    #[test]
    fn encrypted_v2_all_true_dictionary_filter_decrypts_nullness() {
        use crate::crypto::{CipherMode, ModuleType};
        use crate::read::column::selection::RowSelectionMut;
        use crate::read::pruning::{Predicate, Value as PruningValue};
        use encryption_regression_helpers::{attach_encryption, encrypt_body, encrypt_header};

        let def_levels = [3_u8, 0b1010_0101];
        let expected_not_null = [0b1010_0101_u8];
        let dict_body: Vec<u8> = [10_i32, 20].iter().flat_map(|v| v.to_le_bytes()).collect();
        let mut dict_v2_body = def_levels.to_vec();
        // Index bit_width = 1, bit-packed run of 8 slots with low 4 bits = 0b1010.
        dict_v2_body.extend_from_slice(&[1_u8, 3_u8, 0b0000_1010]);

        for mode in [CipherMode::AesGcmV1, CipherMode::AesGcmCtrV1] {
            let enc_dict_body = encrypt_body(
                mode,
                ModuleType::DictionaryPage,
                None,
                &[3_u8; 12],
                &dict_body,
            );
            let raw_dict_hdr = dict_page_header(
                2,
                i32::try_from(dict_body.len()).unwrap(),
                i32::try_from(enc_dict_body.len()).unwrap(),
                0,
                None,
            );
            let mut dict_chunk = encrypt_header(
                ModuleType::DictionaryPageHeader,
                None,
                &[4_u8; 12],
                &raw_dict_hdr,
            );
            dict_chunk.extend_from_slice(&enc_dict_body);
            let data_page_offset = dict_chunk.len() as u64;

            let enc_data_body = encrypt_body(
                mode,
                ModuleType::DataPage,
                Some(0),
                &[5_u8; 12],
                &dict_v2_body,
            );
            let raw_data_hdr = v2_encoded_page_header(&V2HeaderSpec {
                value_count: 8,
                null_count: 4,
                def_levels_size: i32::try_from(def_levels.len()).unwrap(),
                encoding: 8, // RLE_DICTIONARY
                uncompressed_size: i32::try_from(dict_v2_body.len()).unwrap(),
                compressed_size: i32::try_from(enc_data_body.len()).unwrap(),
                is_compressed: false,
                crc: None,
            });
            dict_chunk.extend_from_slice(&encrypt_header(
                ModuleType::DataPageHeader,
                Some(0),
                &[6_u8; 12],
                &raw_data_hdr,
            ));
            dict_chunk.extend_from_slice(&enc_data_body);

            let mut reader = reader_for_raw_chunk(dict_chunk.len(), 8, None);
            reader.plan_mut().definition_level_max = 1;
            attach_encryption(&mut reader, mode, data_page_offset);

            let mut mask = [0xFF_u8; 1];
            let mut sel = RowSelectionMut::new(&mut mask, 8).unwrap();
            let progress = reader
                .filter(
                    ChunkBytes::new(&dict_chunk, 0),
                    &mut Codecs::new(),
                    &Predicate::Gt(PruningValue::Int32(0)),
                    &mut sel,
                )
                .unwrap();
            assert_eq!(progress.rows_consumed, 8);
            assert_eq!(progress.rows_matched, 4);
            assert_eq!(progress.stopped, None);
            assert_eq!(mask, expected_not_null, "mode={mode:?} AllTrue dict V2");
        }
    }

    #[cfg(feature = "encryption")]
    #[test]
    fn encrypted_v2_nullness_filter_rejects_tampered_gcm_tag_and_ciphertext() {
        use crate::crypto::{CipherMode, ModuleType};
        use crate::read::column::selection::RowSelectionMut;
        use crate::read::pruning::Predicate;
        use encryption_regression_helpers::{attach_encryption, encrypt_body, encrypt_header};

        let def_levels = [3_u8, 0b1010_0101];
        let mut plain_v2_body = def_levels.to_vec();
        for value in [10_i32, 20, 30, 40] {
            plain_v2_body.extend_from_slice(&value.to_le_bytes());
        }
        let enc_body = encrypt_body(
            CipherMode::AesGcmV1,
            ModuleType::DataPage,
            Some(0),
            &[7_u8; 12],
            &plain_v2_body,
        );
        let raw_hdr = v2_encoded_page_header(&V2HeaderSpec {
            value_count: 8,
            null_count: 4,
            def_levels_size: i32::try_from(def_levels.len()).unwrap(),
            encoding: 0, // PLAIN
            uncompressed_size: i32::try_from(plain_v2_body.len()).unwrap(),
            compressed_size: i32::try_from(enc_body.len()).unwrap(),
            is_compressed: false,
            crc: None,
        });
        let enc_hdr = encrypt_header(ModuleType::DataPageHeader, Some(0), &[8_u8; 12], &raw_hdr);
        let body_start = enc_hdr.len();

        // Tamper the GCM tag (last byte) and the ciphertext (first payload byte after 4+12).
        for tamper_index in [body_start + enc_body.len() - 1, body_start + 16] {
            let mut chunk = enc_hdr.clone();
            chunk.extend_from_slice(&enc_body);
            chunk[tamper_index] ^= 0xFF;

            let mut reader = reader_for_raw_chunk(chunk.len(), 8, None);
            reader.plan_mut().definition_level_max = 1;
            attach_encryption(&mut reader, CipherMode::AesGcmV1, 0);

            let mut mask = [0xFF_u8; 1];
            let mut sel = RowSelectionMut::new(&mut mask, 8).unwrap();
            let err = reader
                .filter(
                    ChunkBytes::new(&chunk, 0),
                    &mut Codecs::new(),
                    &Predicate::IsNotNull,
                    &mut sel,
                )
                .unwrap_err();
            assert!(
                matches!(
                    err,
                    ReadError::Page {
                        offset: 0,
                        source: PageReadError::Framing(PageError::Crypto(_)),
                    }
                ),
                "expected Crypto error for tampered byte at {tamper_index}, got {err:?}"
            );
        }
    }

    #[test]
    fn materialized_filter_enforces_page_size_max_on_oversized_fixed_width_type() {
        use crate::read::column::chunk::CompareOrder;
        use crate::read::column::selection::RowSelectionMut;
        use crate::read::pruning::Predicate;

        // 2-byte all-null V2 BYTE_STREAM_SPLIT page of OPTIONAL FIXED_LEN_BYTE_ARRAY(i32::MAX):
        // definition level repeated run of 1 zero (`header = 2, value = 0`), 0 value bytes.
        let def_levels = [2_u8, 0];
        let mut chunk = v2_encoded_page_header(&V2HeaderSpec {
            value_count: 1,
            null_count: 1,
            def_levels_size: 2,
            encoding: 9, // BYTE_STREAM_SPLIT
            uncompressed_size: 2,
            compressed_size: 2,
            is_compressed: false,
            crc: None,
        });
        chunk.extend_from_slice(&def_levels);

        let width = i32::MAX.cast_unsigned();
        let mut reader = reader_for_raw_chunk(chunk.len(), 1, None);
        reader.set_values_decode(ValuesDecode::Fixed(ValueWidth::new(width).unwrap()));
        reader.plan_mut().compare_order = CompareOrder::Bytes;
        reader.plan_mut().definition_level_max = 1;
        reader.active.as_mut().unwrap().limits = Limits::new().with_page_size_max(4096);

        let mut mask = [0b0000_0001_u8];
        let mut sel = RowSelectionMut::new(&mut mask, 1).unwrap();
        let err = reader
            .filter(
                ChunkBytes::new(&chunk, 0),
                &mut Codecs::new(),
                &Predicate::StartsWith {
                    prefix: b"a",
                    ignore_ascii_case: false,
                },
                &mut sel,
            )
            .unwrap_err();
        assert!(
            matches!(
                err,
                ReadError::Page {
                    offset: 0,
                    source: PageReadError::Framing(PageError::PageTooLarge {
                        size,
                        limit: 4096,
                    }),
                } if size == u64::from(width)
            ),
            "expected PageTooLarge, got {err:?}"
        );
        assert_eq!(reader.storage.compact_scratch.values.capacity(), 0);
    }

    #[test]
    fn materialized_filter_caps_fixed_width_staging_block_to_page_size_max() {
        use crate::read::column::chunk::CompareOrder;
        use crate::read::column::selection::RowSelectionMut;
        use crate::read::pruning::{Predicate, Value as PruningValue};

        // 8 INT64 rows (64 bytes) with page_size_max = 64 under materialized filtering.
        let values: [i64; 8] = [1, 10, 2, 20, 3, 30, 4, 40];
        let body: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
        let mut chunk = v2_page_header(8, 64, 64, false, None);
        chunk.extend_from_slice(&body);

        let mut reader = reader_for_raw_chunk(chunk.len(), 8, None);
        reader.set_values_decode(ValuesDecode::Fixed(ValueWidth::new(8).unwrap()));
        reader.plan_mut().compare_order = CompareOrder::SignedInt64;
        reader.active.as_mut().unwrap().limits = Limits::new().with_page_size_max(64);
        reader.active.as_mut().unwrap().options = ReadOptions::new().with_encoded_pushdown(false);

        let mut mask = [0xFF_u8; 1];
        let mut sel = RowSelectionMut::new(&mut mask, 8).unwrap();
        let progress = reader
            .filter(
                ChunkBytes::new(&chunk, 0),
                &mut Codecs::new(),
                &Predicate::Gt(PruningValue::Int64(5)),
                &mut sel,
            )
            .unwrap();
        assert_eq!(progress.rows_consumed, 8);
        assert_eq!(progress.rows_matched, 4);
        assert_eq!(mask, [0b1010_1010]);
        assert!(reader.storage.compact_scratch.values.len() <= 64);
    }

    fn empty_dict_reader(
        chunk_len: usize,
        codec: Option<Codec>,
        is_byte_array: bool,
        codes_mode: bool,
        verify_checksums: bool,
    ) -> ColumnReader {
        let mut reader = reader_for_raw_chunk(chunk_len, 1, codec);
        reader.plan_mut().definition_level_max = 1;
        let mut options = ReadOptions::new().with_verify_checksums(verify_checksums);
        if codes_mode {
            options = options.with_dictionary_codes(true);
            reader.active.as_mut().unwrap().dictionary =
                ChunkDictionary::Codes(CodesDict::AwaitingHeader);
        }
        reader.active.as_mut().unwrap().options = options;
        if is_byte_array {
            reader.set_values_decode(ValuesDecode::ByteArray {
                validate_utf8: false,
                layout: crate::read::column::BinaryLayout::Offsets32,
            });
        }
        reader
    }

    #[test]
    fn empty_dictionary_verifies_crc_in_materialized_and_codes_modes() {
        // Empty dictionary page (entry_count = 0, uncompressed = 0, compressed = 0) with a
        // bad CRC-32 (CRC-32 of empty slice is 0, not 0xDEAD_BEEF), followed by an all-null
        // dictionary-encoded data page.
        let mut chunk = dict_page_header(0, 0, 0, 0, Some(0xDEAD_BEEF));
        chunk.extend_from_slice(&v2_encoded_page_header(&V2HeaderSpec {
            value_count: 1,
            null_count: 1,
            def_levels_size: 2,
            encoding: 8, // RLE_DICTIONARY
            uncompressed_size: 2,
            compressed_size: 2,
            is_compressed: false,
            crc: None,
        }));
        chunk.extend_from_slice(&[2_u8, 0]);

        for is_byte_array in [false, true] {
            let mut mat_reader = empty_dict_reader(chunk.len(), None, is_byte_array, false, true);
            let mut values = [0_u8; 16];
            let mut offsets = [0_u8; 8];
            let mut validity = [0_u8; 1];
            let mut output = ColumnOutput::new(&mut values).with_validity(&mut validity);
            if is_byte_array {
                output = output.with_offsets(&mut offsets);
            }
            let mat_err = mat_reader
                .read(
                    ChunkBytes::new(&chunk, 0),
                    &mut Codecs::new(),
                    &mut output,
                    1,
                )
                .unwrap_err();
            assert!(
                matches!(
                    mat_err,
                    ReadError::Page {
                        offset: 0,
                        source: PageReadError::Framing(PageError::Checksum { .. }),
                    }
                ),
                "materialized (byte_array={is_byte_array}): expected Checksum error, got {mat_err:?}"
            );

            let mut codes_reader = empty_dict_reader(chunk.len(), None, is_byte_array, true, true);
            let mut dict_values = [0_u8; 16];
            let mut dict_offsets = [0_u8; 8];
            let mut dict_output = ColumnOutput::new(&mut dict_values);
            if is_byte_array {
                dict_output = dict_output.with_offsets(&mut dict_offsets);
            }
            let codes_err = codes_reader
                .read_dictionary(
                    ChunkBytes::new(&chunk, 0),
                    &mut Codecs::new(),
                    &mut dict_output,
                )
                .unwrap_err();
            assert!(
                matches!(
                    codes_err,
                    ReadError::Page {
                        offset: 0,
                        source: PageReadError::Framing(PageError::Checksum { .. }),
                    }
                ),
                "codes (byte_array={is_byte_array}): expected Checksum error, got {codes_err:?}"
            );
        }
    }

    #[cfg(feature = "snappy")]
    #[expect(
        clippy::too_many_lines,
        reason = "end-to-end empty dictionary resume test"
    )]
    #[test]
    fn empty_compressed_dictionary_reports_missing_bytes_and_resumes_cleanly() {
        // Snappy-compressed empty dictionary body (`[0x00]` = 0 uncompressed bytes).
        let compressed_empty = snap::raw::Encoder::new().compress_vec(&[]).unwrap();
        assert_ne!(compressed_empty, [0_u8; 0]);
        let dict_hdr = dict_page_header(
            0,
            0,
            i32::try_from(compressed_empty.len()).unwrap(),
            0,
            None,
        );
        let dict_hdr_len = dict_hdr.len();
        let mut chunk = dict_hdr;
        chunk.extend_from_slice(&compressed_empty);
        let data_page_offset = chunk.len();
        chunk.extend_from_slice(&v2_encoded_page_header(&V2HeaderSpec {
            value_count: 1,
            null_count: 1,
            def_levels_size: 2,
            encoding: 8, // RLE_DICTIONARY
            uncompressed_size: 2,
            compressed_size: 2,
            is_compressed: false,
            crc: None,
        }));
        chunk.extend_from_slice(&[2_u8, 0]);
        let expected_stop = Stopped::MissingBytes {
            start: dict_hdr_len as u64,
            end: (dict_hdr_len + compressed_empty.len()) as u64,
        };

        for is_byte_array in [false, true] {
            let mut mat_reader = empty_dict_reader(
                chunk.len(),
                Some(Codec::Snappy),
                is_byte_array,
                false,
                false,
            );
            let mut values = [0_u8; 16];
            let mut offsets = [0_u8; 8];
            let mut validity = [0_u8; 1];
            let mut output = ColumnOutput::new(&mut values).with_validity(&mut validity);
            if is_byte_array {
                output = output.with_offsets(&mut offsets);
            }
            let step1 = mat_reader
                .read(
                    ChunkBytes::new(&chunk[..dict_hdr_len], 0),
                    &mut Codecs::new(),
                    &mut output,
                    1,
                )
                .unwrap();
            assert!(matches!(step1.stopped(), Stopped::MissingBytes { .. }));
            let step2 = mat_reader
                .read(
                    ChunkBytes::new(&chunk[data_page_offset..], data_page_offset as u64),
                    &mut Codecs::new(),
                    &mut output,
                    1,
                )
                .unwrap();
            assert_eq!(step2.stopped(), expected_stop);
            let step3 = mat_reader
                .read(
                    ChunkBytes::new(&chunk, 0),
                    &mut Codecs::new(),
                    &mut output,
                    1,
                )
                .unwrap();
            assert_eq!(
                (step3.stopped(), step3.row_count(), step3.null_count()),
                (Stopped::Done, 1, 1)
            );

            let mut codes_reader =
                empty_dict_reader(chunk.len(), Some(Codec::Snappy), is_byte_array, true, false);
            let mut dict_values = [0_u8; 16];
            let mut dict_offsets = [0_u8; 8];
            let mut dict_output = ColumnOutput::new(&mut dict_values);
            if is_byte_array {
                dict_output = dict_output.with_offsets(&mut dict_offsets);
            }
            let stop = codes_reader
                .read_dictionary(
                    ChunkBytes::new(&chunk[..dict_hdr_len], 0),
                    &mut Codecs::new(),
                    &mut dict_output,
                )
                .unwrap();
            assert_eq!(stop.stopped(), expected_stop);
            assert_eq!(codes_reader.dictionary_code_width(), None);
            let done = codes_reader
                .read_dictionary(
                    ChunkBytes::new(&chunk, 0),
                    &mut Codecs::new(),
                    &mut dict_output,
                )
                .unwrap();
            assert_eq!(done.stopped(), Stopped::Done);
            assert_eq!(
                codes_reader.dictionary_code_width(),
                Some(DictionaryCodeWidth::U8)
            );
        }
    }

    #[cfg(feature = "encryption")]
    #[test]
    fn empty_encrypted_dictionary_rejects_tampered_gcm_tag() {
        use crate::crypto::{CipherMode, ModuleType};
        use encryption_regression_helpers::{attach_encryption, encrypt_body, encrypt_header};

        let mut enc_dict_body = encrypt_body(
            CipherMode::AesGcmV1,
            ModuleType::DictionaryPage,
            None,
            &[9_u8; 12],
            &[],
        );
        *enc_dict_body.last_mut().unwrap() ^= 0xFF;

        let raw_dict_hdr =
            dict_page_header(0, 0, i32::try_from(enc_dict_body.len()).unwrap(), 0, None);
        let mut chunk = encrypt_header(
            ModuleType::DictionaryPageHeader,
            None,
            &[10_u8; 12],
            &raw_dict_hdr,
        );
        chunk.extend_from_slice(&enc_dict_body);
        let data_page_offset = chunk.len() as u64;

        let enc_data_body = encrypt_body(
            CipherMode::AesGcmV1,
            ModuleType::DataPage,
            Some(0),
            &[11_u8; 12],
            &[2_u8, 0],
        );
        let raw_data_hdr = v2_encoded_page_header(&V2HeaderSpec {
            value_count: 1,
            null_count: 1,
            def_levels_size: 2,
            encoding: 8, // RLE_DICTIONARY
            uncompressed_size: 2,
            compressed_size: i32::try_from(enc_data_body.len()).unwrap(),
            is_compressed: false,
            crc: None,
        });
        chunk.extend_from_slice(&encrypt_header(
            ModuleType::DataPageHeader,
            Some(0),
            &[12_u8; 12],
            &raw_data_hdr,
        ));
        chunk.extend_from_slice(&enc_data_body);

        for is_byte_array in [false, true] {
            let mut mat_reader = empty_dict_reader(chunk.len(), None, is_byte_array, false, false);
            attach_encryption(&mut mat_reader, CipherMode::AesGcmV1, data_page_offset);
            let mut values = [0_u8; 16];
            let mut offsets = [0_u8; 8];
            let mut validity = [0_u8; 1];
            let mut output = ColumnOutput::new(&mut values).with_validity(&mut validity);
            if is_byte_array {
                output = output.with_offsets(&mut offsets);
            }
            let mat_err = mat_reader
                .read(
                    ChunkBytes::new(&chunk, 0),
                    &mut Codecs::new(),
                    &mut output,
                    1,
                )
                .unwrap_err();
            assert!(
                matches!(
                    mat_err,
                    ReadError::Page {
                        offset: 0,
                        source: PageReadError::Framing(PageError::Crypto(_)),
                    }
                ),
                "materialized (byte_array={is_byte_array}): expected Crypto error, got {mat_err:?}"
            );

            let mut codes_reader = empty_dict_reader(chunk.len(), None, is_byte_array, true, false);
            attach_encryption(&mut codes_reader, CipherMode::AesGcmV1, data_page_offset);
            let mut dict_values = [0_u8; 16];
            let mut dict_offsets = [0_u8; 8];
            let mut dict_output = ColumnOutput::new(&mut dict_values);
            if is_byte_array {
                dict_output = dict_output.with_offsets(&mut dict_offsets);
            }
            let codes_err = codes_reader
                .read_dictionary(
                    ChunkBytes::new(&chunk, 0),
                    &mut Codecs::new(),
                    &mut dict_output,
                )
                .unwrap_err();
            assert!(
                matches!(
                    codes_err,
                    ReadError::Page {
                        offset: 0,
                        source: PageReadError::Framing(PageError::Crypto(_)),
                    }
                ),
                "codes (byte_array={is_byte_array}): expected Crypto error, got {codes_err:?}"
            );
        }
    }

    #[test]
    fn trim_on_begin_caps_oversized_buffers_and_preserves_steady_state() {
        let mut storage = ReaderStorage::default();
        // Steady-state allocations within 2x cap are preserved untouched.
        Arc::get_mut(&mut storage.page.scratch)
            .unwrap()
            .resize(SCRATCH_RETENTION_CAP_BYTES, 0);
        storage
            .page
            .dense_staging
            .resize(STAGING_RETENTION_CAP_BYTES, 0);
        let steady_scratch_cap = storage.page.scratch.capacity();
        let steady_staging_cap = storage.page.dense_staging.capacity();
        storage.trim_on_begin();
        assert_eq!(storage.page.scratch.capacity(), steady_scratch_cap);
        assert_eq!(storage.page.dense_staging.capacity(), steady_staging_cap);

        // Oversized allocations (> 2x cap) are trimmed back down to the cap.
        let huge_scratch = SCRATCH_RETENTION_CAP_BYTES * 2 + 1024;
        let huge_staging = STAGING_RETENTION_CAP_BYTES * 2 + 1024;
        Arc::get_mut(&mut storage.page.scratch)
            .unwrap()
            .resize(huge_scratch, 0);
        storage.page.dense_staging.resize(huge_staging, 0);
        storage.compact_scratch.values.resize(huge_staging, 0);
        storage
            .page
            .alp_unsorted_scratch
            .resize(huge_staging / size_of::<u32>(), 0);
        storage.trim_on_begin();
        assert!(storage.page.scratch.capacity() <= SCRATCH_RETENTION_CAP_BYTES * 2);
        assert!(storage.page.dense_staging.capacity() <= STAGING_RETENTION_CAP_BYTES * 2);
        assert!(storage.compact_scratch.values.capacity() <= STAGING_RETENTION_CAP_BYTES * 2);
        assert!(
            storage.page.alp_unsorted_scratch.capacity() * size_of::<u32>()
                <= STAGING_RETENTION_CAP_BYTES * 2
        );
    }
}
