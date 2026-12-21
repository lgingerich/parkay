//! Dictionary encoder with compact type-specialized storage, geometric byte slabs,
//! adjacent-key cache, and two-stage early abandonment.
//!
//! - 4-byte fixed keys (`INT32`, `FLOAT`, `FLBA(4)`): `(u32, u32)` = 8 B table entries.
//! - 8-byte fixed keys (`INT64`, `DOUBLE`, `FLBA(8)`): `(u64, u32)` = 16 B table entries.
//! - Variable-length `BYTE_ARRAY` & other `FLBA`/`INT96`: `(u64, u32)` table entries indexing
//!   into geometric slabs (`16 KiB -> 64 KiB -> 256 KiB -> 1 MiB`) so low-cardinality wide
//!   tables never pre-allocate 1 MiB per column.
//! - Floats (`FLOAT`, `DOUBLE`, `FLOAT16`) are hashed and compared by exact bit patterns
//!   (`.to_bits()`), preventing `NaN != NaN` probe chains and preserving `-0.0` / NaN payloads.

use std::hash::BuildHasher;

use foldhash::fast::FixedState;
use hashbrown::HashTable;

use crate::encoding::plain::encode_plain_byte_array;
use crate::types::PhysicalType;

/// Checkpoint 1 value count for early abandonment on high-cardinality non-dictionary input.
pub(crate) const ABANDON_CHECKPOINT1_VALUES: u64 = 4_096;
/// Distinct threshold at Checkpoint 1 (> 97.6% unique).
pub(crate) const ABANDON_CHECKPOINT1_DISTINCT: u32 = 4_000;

/// Initial slab capacity for byte-array dictionary storage (`16 KiB`).
const SLAB_INITIAL_CAP: usize = 16 * 1024;
/// Maximum slab capacity for byte-array dictionary storage (`1 MiB`).
const SLAB_MAX_CAP: usize = 1024 * 1024;

/// Outcome of inserting one physical value into a [`DictionaryTable`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum DictInsertOutcome {
    /// Value mapped to `id` (either existing or newly inserted within limits).
    Id(u32),
    /// Inserting this new distinct value would exceed `dictionary_page_size_limit` or
    /// `dictionary_entry_count_limit`. The value was NOT inserted.
    LimitReached,
}

/// Pointer into geometric slabs for one `BYTE_ARRAY` or arbitrary-width `FLBA` dictionary entry.
#[derive(Debug, Clone, Copy)]
struct SlabRef {
    slab_idx: u32,
    offset: u32,
    len: u32,
}

/// Geometric slab arena retaining capacities across row-group resets.
#[derive(Debug, Default)]
struct ByteSlabs {
    slabs: Vec<Vec<u8>>,
    active_slab: usize,
}

impl ByteSlabs {
    fn clear(&mut self) {
        for slab in &mut self.slabs {
            slab.clear();
        }
        self.active_slab = 0;
    }

    fn release(&mut self) {
        self.slabs.clear();
        self.slabs.shrink_to_fit();
        self.active_slab = 0;
    }

    fn alloc(&mut self, bytes: &[u8]) -> SlabRef {
        let len = bytes.len();
        // Try current active slab first.
        if let Some(slab) = self.slabs.get_mut(self.active_slab)
            && slab.capacity() - slab.len() >= len
        {
            let offset = slab.len() as u32;
            slab.extend_from_slice(bytes);
            return SlabRef {
                slab_idx: self.active_slab as u32,
                offset,
                len: len as u32,
            };
        }
        // Scan subsequent pre-allocated empty slabs until one fits, else allocate next
        // geometric slab.
        while self.active_slab + 1 < self.slabs.len() {
            self.active_slab += 1;
            if self.slabs[self.active_slab].capacity() >= len {
                let slab = &mut self.slabs[self.active_slab];
                debug_assert_eq!(slab.len(), 0);
                slab.extend_from_slice(bytes);
                return SlabRef {
                    slab_idx: self.active_slab as u32,
                    offset: 0,
                    len: len as u32,
                };
            }
        }
        let next_cap = if self.slabs.is_empty() {
            SLAB_INITIAL_CAP.max(len)
        } else {
            let prev = self.slabs.last().map_or(SLAB_INITIAL_CAP, Vec::capacity);
            prev.saturating_mul(4).min(SLAB_MAX_CAP).max(len)
        };
        let mut slab = Vec::with_capacity(next_cap);
        slab.extend_from_slice(bytes);
        let idx = self.slabs.len();
        self.slabs.push(slab);
        self.active_slab = idx;
        SlabRef {
            slab_idx: idx as u32,
            offset: 0,
            len: len as u32,
        }
    }

    #[inline]
    fn get(&self, r: SlabRef) -> &[u8] {
        let start = r.offset as usize;
        &self.slabs[r.slab_idx as usize][start..start + r.len as usize]
    }
}

/// Storage backing for one column's dictionary, specialized by physical width.
#[derive(Debug)]
enum DictStorage {
    /// 4-byte fixed values (`INT32`, `FLOAT`, `FLBA(4)`).
    Fixed4 {
        table: HashTable<(u32, u32)>,
        values: Vec<u32>,
        last: Option<(u32, u32)>,
    },
    /// 8-byte fixed values (`INT64`, `DOUBLE`, `FLBA(8)`).
    Fixed8 {
        table: HashTable<(u64, u32)>,
        values: Vec<u64>,
        last: Option<(u64, u32)>,
    },
    /// Variable-length `BYTE_ARRAY` or arbitrary fixed-width (`INT96`, `FLBA(n != 4, 8)`).
    Bytes {
        table: HashTable<(u64, u32)>,
        refs: Vec<SlabRef>,
        slabs: ByteSlabs,
        is_var_len: bool,
        last_hash: u64,
        last_id: u32,
        has_last: bool,
    },
}

/// Reusable dictionary encoder for one leaf column.
#[derive(Debug)]
pub(crate) struct DictionaryTable {
    hasher: FixedState,
    storage: DictStorage,
    size_limit: u32,
    entry_limit: u32,
    /// Exact encoded PLAIN dictionary page byte size of all entries inserted so far.
    plain_bytes: u64,
    /// Total non-null values inserted into this dictionary chunk.
    values_seen: u64,
    /// Snapshot at the previous page boundary for Checkpoint 2 marginal uniqueness.
    prev_page_values: u64,
    prev_page_distinct: u32,
}

impl DictionaryTable {
    /// Creates a new dictionary table specialized for `(physical_type, type_length)`.
    #[must_use]
    pub(crate) fn new(
        physical_type: PhysicalType,
        type_length: Option<u32>,
        size_limit: u32,
        entry_limit: u32,
    ) -> Self {
        let storage = match (physical_type, type_length) {
            (PhysicalType::Int32 | PhysicalType::Float, _)
            | (PhysicalType::FixedLenByteArray, Some(4)) => DictStorage::Fixed4 {
                table: HashTable::new(),
                values: Vec::new(),
                last: None,
            },
            (PhysicalType::Int64 | PhysicalType::Double, _)
            | (PhysicalType::FixedLenByteArray, Some(8)) => DictStorage::Fixed8 {
                table: HashTable::new(),
                values: Vec::new(),
                last: None,
            },
            (PhysicalType::ByteArray, _) => DictStorage::Bytes {
                table: HashTable::new(),
                refs: Vec::new(),
                slabs: ByteSlabs::default(),
                is_var_len: true,
                last_hash: 0,
                last_id: 0,
                has_last: false,
            },
            _ => DictStorage::Bytes {
                table: HashTable::new(),
                refs: Vec::new(),
                slabs: ByteSlabs::default(),
                is_var_len: false,
                last_hash: 0,
                last_id: 0,
                has_last: false,
            },
        };
        Self {
            hasher: FixedState::with_seed(0x517C_C1B7_2722_0A95),
            storage,
            size_limit,
            entry_limit,
            plain_bytes: 0,
            values_seen: 0,
            prev_page_values: 0,
            prev_page_distinct: 0,
        }
    }

    /// Clears entries for a new chunk while retaining allocated hash-table/slab capacity.
    pub(crate) fn clear(&mut self) {
        match &mut self.storage {
            DictStorage::Fixed4 {
                table,
                values,
                last,
            } => {
                table.clear();
                values.clear();
                *last = None;
            }
            DictStorage::Fixed8 {
                table,
                values,
                last,
            } => {
                table.clear();
                values.clear();
                *last = None;
            }
            DictStorage::Bytes {
                table,
                refs,
                slabs,
                has_last,
                ..
            } => {
                table.clear();
                refs.clear();
                slabs.clear();
                *has_last = false;
            }
        }
        self.plain_bytes = 0;
        self.values_seen = 0;
        self.prev_page_values = 0;
        self.prev_page_distinct = 0;
    }

    /// Drops and frees hash table and slab allocations after early abandonment on page 0.
    pub(crate) fn release_memory(&mut self) {
        match &mut self.storage {
            DictStorage::Fixed4 {
                table,
                values,
                last,
            } => {
                *table = HashTable::new();
                values.clear();
                values.shrink_to_fit();
                *last = None;
            }
            DictStorage::Fixed8 {
                table,
                values,
                last,
            } => {
                *table = HashTable::new();
                values.clear();
                values.shrink_to_fit();
                *last = None;
            }
            DictStorage::Bytes {
                table,
                refs,
                slabs,
                has_last,
                ..
            } => {
                *table = HashTable::new();
                refs.clear();
                refs.shrink_to_fit();
                slabs.release();
                *has_last = false;
            }
        }
        self.plain_bytes = 0;
        self.values_seen = 0;
        self.prev_page_values = 0;
        self.prev_page_distinct = 0;
    }

    /// Number of distinct entries currently stored.
    #[must_use]
    #[inline]
    pub(crate) fn len(&self) -> u32 {
        match &self.storage {
            DictStorage::Fixed4 { values, .. } => values.len() as u32,
            DictStorage::Fixed8 { values, .. } => values.len() as u32,
            DictStorage::Bytes { refs, .. } => refs.len() as u32,
        }
    }

    /// Whether the dictionary has zero entries.
    #[must_use]
    #[inline]
    pub(crate) fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Exact PLAIN dictionary page byte size of all entries inserted so far.
    #[must_use]
    #[inline]
    pub(crate) const fn plain_bytes(&self) -> u64 {
        self.plain_bytes
    }

    /// Minimum bit width (`0..=32`) needed to encode all current dictionary IDs `0..self.len()`.
    #[must_use]
    #[inline]
    pub(crate) fn bit_width(&self) -> u8 {
        let count = self.len();
        if count <= 1 {
            0
        } else {
            ((count - 1).ilog2() + 1) as u8
        }
    }

    /// Checkpoint 1: returns `true` if `values_seen >= 4_096` and `distinct >= 4_000`.
    #[must_use]
    #[inline]
    pub(crate) fn should_abandon_checkpoint1(&self) -> bool {
        self.values_seen >= ABANDON_CHECKPOINT1_VALUES && self.len() >= ABANDON_CHECKPOINT1_DISTINCT
    }

    /// Checkpoint 2 (evaluated at page boundaries): returns `true` once
    /// `plain_bytes > size_limit / 4` and marginal uniqueness over the page exceeded 90%.
    pub(crate) fn check_page_boundary_abandon(&mut self) -> bool {
        let distinct = self.len();
        let delta_vals = self.values_seen.saturating_sub(self.prev_page_values);
        let delta_dist = u64::from(distinct.saturating_sub(self.prev_page_distinct));
        self.prev_page_values = self.values_seen;
        self.prev_page_distinct = distinct;
        self.plain_bytes > u64::from(self.size_limit) / 4
            && delta_vals >= 64
            && delta_dist * 10 > delta_vals * 9
    }

    /// Inserts a 4-byte physical value (little-endian `u32` bits).
    ///
    /// When `allow_soft_overflow` is `true` (mid-record on a repeated column), bypasses the
    /// soft byte/entry caps so the current record can finish before switching off dictionary
    /// encoding at the next `rep == 0` boundary.
    #[inline]
    pub(crate) fn insert_u32_with_overflow(
        &mut self,
        value: u32,
        allow_soft_overflow: bool,
    ) -> DictInsertOutcome {
        let DictStorage::Fixed4 {
            table,
            values,
            last,
        } = &mut self.storage
        else {
            unreachable!("insert_u32 called on non-Fixed4 dictionary");
        };
        if let Some((prev_val, prev_id)) = *last
            && prev_val == value
        {
            self.values_seen += 1;
            return DictInsertOutcome::Id(prev_id);
        }
        let hash = self.hasher.hash_one(value);
        if let Some(&(_, id)) = table.find(hash, |&(v, _)| v == value) {
            *last = Some((value, id));
            self.values_seen += 1;
            return DictInsertOutcome::Id(id);
        }
        let next_id = values.len() as u32;
        let next_bytes = self.plain_bytes + 4;
        if !allow_soft_overflow
            && (next_id >= self.entry_limit || next_bytes > u64::from(self.size_limit))
        {
            return DictInsertOutcome::LimitReached;
        }
        if next_bytes > i32::MAX as u64 || next_id >= i32::MAX as u32 {
            return DictInsertOutcome::LimitReached;
        }
        let hasher = &self.hasher;
        table.insert_unique(hash, (value, next_id), |&(v, _)| hasher.hash_one(v));
        values.push(value);
        self.plain_bytes = next_bytes;
        self.values_seen += 1;
        *last = Some((value, next_id));
        DictInsertOutcome::Id(next_id)
    }

    /// Inserts a 4-byte physical value (little-endian `u32` bits).
    #[inline]
    pub(crate) fn insert_u32(&mut self, value: u32) -> DictInsertOutcome {
        self.insert_u32_with_overflow(value, false)
    }

    /// Inserts an 8-byte physical value (little-endian `u64` bits) with optional mid-record
    /// soft cap bypass.
    #[inline]
    pub(crate) fn insert_u64_with_overflow(
        &mut self,
        value: u64,
        allow_soft_overflow: bool,
    ) -> DictInsertOutcome {
        let DictStorage::Fixed8 {
            table,
            values,
            last,
        } = &mut self.storage
        else {
            unreachable!("insert_u64 called on non-Fixed8 dictionary");
        };
        if let Some((prev_val, prev_id)) = *last
            && prev_val == value
        {
            self.values_seen += 1;
            return DictInsertOutcome::Id(prev_id);
        }
        let hash = self.hasher.hash_one(value);
        if let Some(&(_, id)) = table.find(hash, |&(v, _)| v == value) {
            *last = Some((value, id));
            self.values_seen += 1;
            return DictInsertOutcome::Id(id);
        }
        let next_id = values.len() as u32;
        let next_bytes = self.plain_bytes + 8;
        if !allow_soft_overflow
            && (next_id >= self.entry_limit || next_bytes > u64::from(self.size_limit))
        {
            return DictInsertOutcome::LimitReached;
        }
        if next_bytes > i32::MAX as u64 || next_id >= i32::MAX as u32 {
            return DictInsertOutcome::LimitReached;
        }
        let hasher = &self.hasher;
        table.insert_unique(hash, (value, next_id), |&(v, _)| hasher.hash_one(v));
        values.push(value);
        self.plain_bytes = next_bytes;
        self.values_seen += 1;
        *last = Some((value, next_id));
        DictInsertOutcome::Id(next_id)
    }

    /// Inserts an 8-byte physical value (little-endian `u64` bits).
    #[inline]
    pub(crate) fn insert_u64(&mut self, value: u64) -> DictInsertOutcome {
        self.insert_u64_with_overflow(value, false)
    }

    /// Inserts a variable-length `BYTE_ARRAY` or arbitrary-width `FLBA`/`INT96` slice with
    /// optional mid-record soft cap bypass.
    #[inline]
    pub(crate) fn insert_bytes_with_overflow(
        &mut self,
        bytes: &[u8],
        allow_soft_overflow: bool,
    ) -> DictInsertOutcome {
        let DictStorage::Bytes {
            table,
            refs,
            slabs,
            is_var_len,
            last_hash,
            last_id,
            has_last,
        } = &mut self.storage
        else {
            unreachable!("insert_bytes called on Fixed4/Fixed8 dictionary");
        };
        let hash = self.hasher.hash_one(bytes);
        if *has_last && *last_hash == hash && slabs.get(refs[*last_id as usize]) == bytes {
            self.values_seen += 1;
            return DictInsertOutcome::Id(*last_id);
        }
        if let Some(&(_, id)) = table.find(hash, |&(h, id)| {
            h == hash && slabs.get(refs[id as usize]) == bytes
        }) {
            *last_hash = hash;
            *last_id = id;
            *has_last = true;
            self.values_seen += 1;
            return DictInsertOutcome::Id(id);
        }
        let next_id = refs.len() as u32;
        let entry_wire_len = if *is_var_len {
            4_u64 + bytes.len() as u64
        } else {
            bytes.len() as u64
        };
        let next_bytes = self.plain_bytes.saturating_add(entry_wire_len);
        if !allow_soft_overflow
            && (next_id >= self.entry_limit || next_bytes > u64::from(self.size_limit))
        {
            return DictInsertOutcome::LimitReached;
        }
        if next_bytes > i32::MAX as u64 || next_id >= i32::MAX as u32 {
            return DictInsertOutcome::LimitReached;
        }
        let slab_ref = slabs.alloc(bytes);
        refs.push(slab_ref);
        table.insert_unique(hash, (hash, next_id), |&(h, _)| h);
        self.plain_bytes = next_bytes;
        self.values_seen += 1;
        *last_hash = hash;
        *last_id = next_id;
        *has_last = true;
        DictInsertOutcome::Id(next_id)
    }

    /// Inserts a variable-length `BYTE_ARRAY` or arbitrary-width `FLBA`/`INT96` slice.
    #[inline]
    pub(crate) fn insert_bytes(&mut self, bytes: &[u8]) -> DictInsertOutcome {
        self.insert_bytes_with_overflow(bytes, false)
    }

    /// Returns `true` if this dictionary has reached or exceeded its configured soft caps.
    #[must_use]
    #[inline]
    pub(crate) fn is_at_or_above_soft_cap(&self) -> bool {
        self.len() >= self.entry_limit || self.plain_bytes >= u64::from(self.size_limit)
    }

    /// Serializes all dictionary entries in `PLAIN` encoding into `out`.
    pub(crate) fn encode_plain_dictionary(&self, out: &mut Vec<u8>) {
        out.clear();
        out.reserve(self.plain_bytes as usize);
        match &self.storage {
            DictStorage::Fixed4 { values, .. } => {
                for &v in values {
                    out.extend_from_slice(&v.to_le_bytes());
                }
            }
            DictStorage::Fixed8 { values, .. } => {
                for &v in values {
                    out.extend_from_slice(&v.to_le_bytes());
                }
            }
            DictStorage::Bytes {
                refs,
                slabs,
                is_var_len,
                ..
            } => {
                if *is_var_len {
                    for &r in refs {
                        encode_plain_byte_array(out, slabs.get(r));
                    }
                } else {
                    for &r in refs {
                        out.extend_from_slice(slabs.get(r));
                    }
                }
            }
        }
    }

    /// Returns the raw byte payload length of dictionary entry `id`.
    #[must_use]
    #[inline]
    pub(crate) fn entry_byte_len(&self, id: u32) -> usize {
        match &self.storage {
            DictStorage::Fixed4 { .. } => 4,
            DictStorage::Fixed8 { .. } => 8,
            DictStorage::Bytes { refs, .. } => refs[id as usize].len as usize,
        }
    }

    /// Returns the raw physical bytes of dictionary entry `id` (using `scratch` for
    /// 4-byte or 8-byte fixed storage).
    #[inline]
    pub(crate) fn entry_bytes<'a>(&'a self, id: u32, scratch: &'a mut [u8; 8]) -> &'a [u8] {
        match &self.storage {
            DictStorage::Fixed4 { values, .. } => {
                scratch[..4].copy_from_slice(&values[id as usize].to_le_bytes());
                &scratch[..4]
            }
            DictStorage::Fixed8 { values, .. } => {
                scratch.copy_from_slice(&values[id as usize].to_le_bytes());
                scratch.as_slice()
            }
            DictStorage::Bytes { refs, slabs, .. } => slabs.get(refs[id as usize]),
        }
    }

    /// Invokes `f` with the raw physical bytes of every entry currently in the dictionary.
    pub(crate) fn for_each_entry(&self, mut f: impl FnMut(&[u8])) {
        match &self.storage {
            DictStorage::Fixed4 { values, .. } => {
                for &v in values {
                    f(&v.to_le_bytes());
                }
            }
            DictStorage::Fixed8 { values, .. } => {
                for &v in values {
                    f(&v.to_le_bytes());
                }
            }
            DictStorage::Bytes { refs, slabs, .. } => {
                for &r in refs {
                    f(slabs.get(r));
                }
            }
        }
    }

    /// Re-encodes a slice of dictionary IDs directly into `PLAIN` bytes (used when
    /// abandoning dictionary encoding on page 0 so zero orphan dictionaries are emitted).
    pub(crate) fn reencode_ids_as_plain(&self, ids: &[u32], out: &mut Vec<u8>) {
        match &self.storage {
            DictStorage::Fixed4 { values, .. } => {
                out.reserve(ids.len() * 4);
                for &id in ids {
                    out.extend_from_slice(&values[id as usize].to_le_bytes());
                }
            }
            DictStorage::Fixed8 { values, .. } => {
                out.reserve(ids.len() * 8);
                for &id in ids {
                    out.extend_from_slice(&values[id as usize].to_le_bytes());
                }
            }
            DictStorage::Bytes {
                refs,
                slabs,
                is_var_len,
                ..
            } => {
                if *is_var_len {
                    for &id in ids {
                        encode_plain_byte_array(out, slabs.get(refs[id as usize]));
                    }
                } else {
                    for &id in ids {
                        out.extend_from_slice(slabs.get(refs[id as usize]));
                    }
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn byte_slabs_reuses_larger_later_slabs_across_row_groups() {
        let mut slabs = ByteSlabs::default();
        let small = vec![b'a'; 12 * 1024];
        let med = vec![b'b'; 50 * 1024];
        let large = vec![b'c'; 80 * 1024];
        // Populate 3 geometric slabs: 16 KiB, 64 KiB, 256 KiB.
        let _ = slabs.alloc(&small);
        let _ = slabs.alloc(&med);
        let _ = slabs.alloc(&large);
        let initial_slab_count = slabs.slabs.len();
        assert_eq!(initial_slab_count, 3);

        // Across 10 row-group resets, allocating 80 KiB must scan past the 16 KiB and 64 KiB
        // slabs and reuse slab[2] instead of leaking a new slab per row group.
        for _ in 0..10 {
            slabs.clear();
            let r = slabs.alloc(&large);
            assert_eq!(slabs.get(r), large.as_slice());
            assert_eq!(slabs.slabs.len(), initial_slab_count);
        }
    }
}
