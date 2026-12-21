//! Dremel `(definition_level, repetition_level)` geometry, transition validation, and
//! `SizeStatistics` level-histogram accumulation for nested and repeated columns.

use crate::errors::WriteError;
use crate::schema::Node;
use crate::types::Repetition;

/// Precomputed Dremel level geometry for one leaf column in a [`crate::schema::Schema`].
#[derive(Debug, Clone)]
pub(crate) struct LevelGeometry {
    pub(crate) def_max: u8,
    pub(crate) rep_max: u8,
    /// Minimum definition level at which a leaf value slot exists in the caller's
    /// [`super::ValuesInput`] (`0` for flat/struct columns; the innermost `Repeated`
    /// ancestor's `definition_level_max` for repeated columns).
    pub(crate) leaf_slot_def_min: u8,
    /// Whether the leaf node itself has `Repetition::Optional` (needed to fold nulls inside
    /// `ValuesInput::Dictionary` into `def_max - 1`).
    pub(crate) leaf_is_optional: bool,
    /// For each repetition level `r` in `1..=rep_max`, `rep_min_def[r - 1]` is the minimum
    /// definition level required on both the previous and current entry when `rep == r`.
    rep_min_def: Vec<u8>,
}

impl LevelGeometry {
    /// Derives exact Dremel level geometry for leaf `node` by walking its ancestor chain.
    #[must_use]
    pub(crate) fn from_leaf(node: Node<'_>) -> Self {
        let def_max = node.definition_level_max();
        let rep_max = node.repetition_level_max();
        let leaf_is_optional = node.repetition() == Some(Repetition::Optional);

        // Collect repeated ancestors from leaf up to root (excluding root).
        let mut repeated_defs = Vec::with_capacity(usize::from(rep_max));
        let mut cur = Some(node);
        while let Some(n) = cur {
            if n.parent().is_none() {
                break;
            }
            if n.repetition() == Some(Repetition::Repeated) {
                repeated_defs.push(n.definition_level_max());
            }
            cur = n.parent();
        }
        // Reverse so index `r - 1` corresponds to repetition level `r` (`1..=rep_max`).
        repeated_defs.reverse();
        debug_assert_eq!(repeated_defs.len(), usize::from(rep_max));
        let leaf_slot_def_min = repeated_defs.last().copied().unwrap_or(0);

        Self {
            def_max,
            rep_max,
            leaf_slot_def_min,
            leaf_is_optional,
            rep_min_def: repeated_defs,
        }
    }

    /// Validates a nested/repeated batch's `(def_levels, rep_levels)` against this column's
    /// schema geometry and `row_count`, returning `(leaf_slot_count, physical_value_count)`.
    ///
    /// Enforces:
    /// - `rep_levels` presence iff `rep_max > 0`, and equal length with `def_levels`.
    /// - Every `def <= def_max` and `rep <= rep_max`.
    /// - Row-aligned batch start (`rep[0] == 0` when non-empty) and exact top-level row count
    ///   (`count(rep == 0) == row_count`, or `def_levels.len() == row_count` when unrepeated).
    /// - Dremel transition invariant: for every `rep > 0`, both the previous entry and the
    ///   current entry must satisfy `def >= rep_min_def[rep - 1]`.
    pub(crate) fn validate_batch(
        &self,
        def_levels: &[u8],
        rep_levels: Option<&[u8]>,
        row_count: usize,
    ) -> Result<(usize, usize), WriteError> {
        if self.rep_max == 0 {
            if rep_levels.is_some() {
                return Err(WriteError::UnexpectedLevels {
                    level_kind: "repetition",
                });
            }
            if def_levels.len() != row_count {
                return Err(WriteError::InputLengthMismatch {
                    expected: row_count,
                    found: def_levels.len(),
                });
            }
            let mut non_null = 0_usize;
            for &d in def_levels {
                if d > self.def_max {
                    return Err(WriteError::LevelOutOfRange {
                        level_kind: "definition",
                        found: d,
                        max: self.def_max,
                    });
                }
                if d == self.def_max {
                    non_null += 1;
                }
            }
            return Ok((row_count, non_null));
        }

        let Some(reps) = rep_levels else {
            return Err(WriteError::MissingLevels {
                level_kind: "repetition",
            });
        };
        if def_levels.len() != reps.len() {
            return Err(WriteError::InputLengthMismatch {
                expected: def_levels.len(),
                found: reps.len(),
            });
        }
        if def_levels.is_empty() {
            if row_count != 0 {
                return Err(WriteError::InvalidLevels {
                    detail: "empty level slices with non-zero row_count",
                });
            }
            return Ok((0, 0));
        }
        if reps[0] != 0 {
            return Err(WriteError::InvalidLevels {
                detail: "first repetition level in batch must be 0",
            });
        }

        let mut rows = 0_usize;
        let mut slot_count = 0_usize;
        let mut non_null = 0_usize;
        let mut prev_def = 0_u8;

        for (idx, (&r, &d)) in reps.iter().zip(def_levels.iter()).enumerate() {
            if r > self.rep_max {
                return Err(WriteError::LevelOutOfRange {
                    level_kind: "repetition",
                    found: r,
                    max: self.rep_max,
                });
            }
            if d > self.def_max {
                return Err(WriteError::LevelOutOfRange {
                    level_kind: "definition",
                    found: d,
                    max: self.def_max,
                });
            }
            if r == 0 {
                rows += 1;
            } else {
                let min_d = self.rep_min_def[usize::from(r - 1)];
                if idx == 0 || prev_def < min_d || d < min_d {
                    return Err(WriteError::InvalidLevels {
                        detail: "repetition level continues an ancestor that was not defined",
                    });
                }
            }
            if d >= self.leaf_slot_def_min {
                slot_count += 1;
                if d == self.def_max {
                    non_null += 1;
                }
            }
            prev_def = d;
        }

        if rows != row_count {
            return Err(WriteError::InvalidLevels {
                detail: "count of repetition_level == 0 does not match batch row_count",
            });
        }

        Ok((slot_count, non_null))
    }
}

/// Finalized chunk-level `SizeStatistics` ready for `ColumnMetaData.size_statistics` (field 16).
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct ChunkSizeStatistics {
    pub(crate) unencoded_byte_array_data_bytes: Option<u64>,
    pub(crate) repetition_level_histogram: Option<Vec<u64>>,
    pub(crate) definition_level_histogram: Option<Vec<u64>>,
}

/// Per-page and chunk-level histogram accumulator for `SizeStatistics` and `ColumnIndex`.
#[derive(Debug)]
pub(crate) struct LevelHistograms {
    track_rep: bool,
    track_def: bool,
    rep_stride: usize,
    def_stride: usize,
    page_rep: Vec<u64>,
    page_def: Vec<u64>,
    chunk_rep: Vec<u64>,
    chunk_def: Vec<u64>,
    pages_rep: Vec<u64>,
    pages_def: Vec<u64>,
}

impl LevelHistograms {
    /// Creates reusable level-histogram buffers for a leaf column.
    ///
    /// Per the Parquet specification:
    /// - Repetition histograms are emitted only when `rep_max > 0`.
    /// - Definition histograms are emitted only when `def_max > 1`.
    #[must_use]
    pub(crate) fn new(def_max: u8, rep_max: u8) -> Self {
        let track_rep = rep_max > 0;
        let track_def = def_max > 1;
        let rep_stride = if track_rep {
            usize::from(rep_max) + 1
        } else {
            0
        };
        let def_stride = if track_def {
            usize::from(def_max) + 1
        } else {
            0
        };
        Self {
            track_rep,
            track_def,
            rep_stride,
            def_stride,
            page_rep: vec![0; rep_stride],
            page_def: vec![0; def_stride],
            chunk_rep: vec![0; rep_stride],
            chunk_def: vec![0; def_stride],
            pages_rep: Vec::new(),
            pages_def: Vec::new(),
        }
    }

    /// Resets page and chunk histograms for a new row group, preserving capacities.
    pub(crate) fn reset_chunk(&mut self) {
        self.page_rep.fill(0);
        self.page_def.fill(0);
        self.chunk_rep.fill(0);
        self.chunk_def.fill(0);
        self.pages_rep.clear();
        self.pages_def.clear();
    }

    /// Records one `(rep, def)` entry into the active page's histograms.
    #[inline]
    pub(crate) fn record(&mut self, rep: u8, def: u8) {
        if self.track_rep {
            self.page_rep[usize::from(rep)] += 1;
        }
        if self.track_def {
            self.page_def[usize::from(def)] += 1;
        }
    }

    /// Bulk-records slices of repetition and definition levels into the active page's
    /// histograms without per-element branch checks.
    pub(crate) fn record_slice(&mut self, reps: Option<&[u8]>, defs: &[u8]) {
        if self.track_rep
            && let Some(rs) = reps
        {
            for &r in rs {
                self.page_rep[usize::from(r)] += 1;
            }
        }
        if self.track_def {
            for &d in defs {
                self.page_def[usize::from(d)] += 1;
            }
        }
    }

    /// Commits the open page's histograms into chunk totals and flattened `ColumnIndex`
    /// slabs, then zeroes the open-page histograms.
    pub(crate) fn finish_page(&mut self, record_page_index: bool) {
        if self.track_rep {
            for (c, &p) in self.chunk_rep.iter_mut().zip(&self.page_rep) {
                *c += p;
            }
            if record_page_index {
                self.pages_rep.extend_from_slice(&self.page_rep);
            }
            self.page_rep.fill(0);
        }
        if self.track_def {
            for (c, &p) in self.chunk_def.iter_mut().zip(&self.page_def) {
                *c += p;
            }
            if record_page_index {
                self.pages_def.extend_from_slice(&self.page_def);
            }
            self.page_def.fill(0);
        }
    }

    /// Finalizes chunk-level [`ChunkSizeStatistics`] (returning `None` if no fields apply).
    #[must_use]
    pub(crate) fn finish_size_statistics(
        &self,
        unencoded_byte_array_data_bytes: Option<u64>,
    ) -> Option<ChunkSizeStatistics> {
        let rep = self.track_rep.then(|| self.chunk_rep.clone());
        let def = self.track_def.then(|| self.chunk_def.clone());
        if unencoded_byte_array_data_bytes.is_none() && rep.is_none() && def.is_none() {
            return None;
        }
        Some(ChunkSizeStatistics {
            unencoded_byte_array_data_bytes,
            repetition_level_histogram: rep,
            definition_level_histogram: def,
        })
    }

    /// Takes flattened per-page `(repetition_level_histograms, definition_level_histograms)`
    /// for `ColumnIndex` fields 6 & 7.
    pub(crate) fn take_page_histograms(&mut self) -> (Option<Vec<u64>>, Option<Vec<u64>>) {
        let rep = (self.track_rep && !self.pages_rep.is_empty())
            .then(|| std::mem::take(&mut self.pages_rep));
        let def = (self.track_def && !self.pages_def.is_empty())
            .then(|| std::mem::take(&mut self.pages_def));
        debug_assert!(
            rep.as_ref()
                .is_none_or(|v| v.len().is_multiple_of(self.rep_stride))
        );
        debug_assert!(
            def.as_ref()
                .is_none_or(|v| v.len().is_multiple_of(self.def_stride))
        );
        (rep, def)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::schema::{GroupSpec, LeafSpec, SchemaBuilder};
    use crate::types::{LogicalType, PhysicalType};

    #[test]
    fn list_of_list_geometry_and_dremel_validation() {
        // OPTIONAL list<OPTIONAL list<OPTIONAL int32>>
        let schema = SchemaBuilder::new("root")
            .add_group(
                GroupSpec::new("outer", Repetition::Optional).with_logical_type(LogicalType::List),
                |outer| {
                    outer.add_group(GroupSpec::new("list", Repetition::Repeated), |outer_el| {
                        outer_el.add_group(
                            GroupSpec::new("element", Repetition::Optional)
                                .with_logical_type(LogicalType::List),
                            |inner| {
                                inner.add_group(
                                    GroupSpec::new("list", Repetition::Repeated),
                                    |inner_el| {
                                        inner_el.add_leaf(LeafSpec::new(
                                            "element",
                                            PhysicalType::Int32,
                                            Repetition::Optional,
                                        ));
                                    },
                                );
                            },
                        );
                    });
                },
            )
            .build()
            .unwrap();

        let leaf = schema.column(0).unwrap();
        let geom = LevelGeometry::from_leaf(leaf);
        assert_eq!(geom.def_max, 5);
        assert_eq!(geom.rep_max, 2);
        assert_eq!(geom.leaf_slot_def_min, 4);
        assert!(geom.leaf_is_optional);

        // Rows: [null, [], [null], [[]], [[null]], [[1, 2], []]]
        let reps = [0_u8, 0, 0, 0, 0, 0, 2, 1];
        let defs = [0_u8, 1, 2, 3, 4, 5, 5, 3];
        let (slots, non_null) = geom.validate_batch(&defs, Some(&reps), 6).unwrap();
        assert_eq!(slots, 3); // [null] (def=4) + 1 (def=5) + 2 (def=5)
        assert_eq!(non_null, 2);

        // Illegal continuation after null outer list: (r=0, d=0) -> (r=1, d=5)
        assert!(matches!(
            geom.validate_batch(&[0, 5], Some(&[0, 1]), 1),
            Err(WriteError::InvalidLevels { .. })
        ));
        // Illegal inner continuation after empty inner list: (r=0, d=3) -> (r=2, d=5)
        assert!(matches!(
            geom.validate_batch(&[3, 5], Some(&[0, 2]), 1),
            Err(WriteError::InvalidLevels { .. })
        ));
        // Out-of-range level
        assert!(matches!(
            geom.validate_batch(&[6], Some(&[0]), 1),
            Err(WriteError::LevelOutOfRange { .. })
        ));
    }
}
