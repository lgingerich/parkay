//! ISO WKB geospatial accumulator for `GEOMETRY` and `GEOGRAPHY` columns.

/// Maximum nesting depth permitted when parsing ISO WKB geometry collections.
const WKB_MAX_DEPTH: usize = 64;

/// Planar bounding box emitted inside `GeospatialStatistics.bbox` (field 1) for `GEOMETRY`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct GeospatialBbox {
    pub(crate) xmin: f64,
    pub(crate) xmax: f64,
    pub(crate) ymin: f64,
    pub(crate) ymax: f64,
    pub(crate) z_range: Option<(f64, f64)>,
    pub(crate) m_range: Option<(f64, f64)>,
}

/// Finalized `GeospatialStatistics` ready for `ColumnMetaData.geospatial_statistics` (field 17).
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct GeospatialStatsData {
    pub(crate) bbox: Option<GeospatialBbox>,
    pub(crate) geospatial_types: Vec<i32>,
}

/// Running `(min, max)` accumulator for one geospatial coordinate axis.
#[derive(Debug, Default)]
struct AxisRange {
    bounds: Option<(f64, f64)>,
}

impl AxisRange {
    #[inline]
    fn update(&mut self, value: f64) {
        if let Some((min_v, max_v)) = &mut self.bounds {
            if value < *min_v {
                *min_v = value;
            }
            if value > *max_v {
                *max_v = value;
            }
        } else {
            self.bounds = Some((value, value));
        }
    }

    #[inline]
    fn reset(&mut self) {
        self.bounds = None;
    }
}

/// Geospatial WKB accumulator for `GEOMETRY` and `GEOGRAPHY` columns.
#[derive(Debug, Default)]
pub(super) struct GeoAccumulator {
    malformed: bool,
    types: Vec<i32>,
    x: AxisRange,
    y: AxisRange,
    z: AxisRange,
    m: AxisRange,
}

impl GeoAccumulator {
    pub(super) fn reset(&mut self) {
        self.malformed = false;
        self.types.clear();
        self.x.reset();
        self.y.reset();
        self.z.reset();
        self.m.reset();
    }

    /// Parses one ISO WKB geometry value iteratively, updating `types` and (when
    /// `track_bbox` is `true`, i.e. planar `GEOMETRY`) bounding-box coordinates. Fails
    /// closed (`malformed = true`) on any invalid WKB payload.
    pub(super) fn update_wkb(&mut self, wkb: &[u8], track_bbox: bool) {
        if self.malformed {
            return;
        }
        if !self.parse_wkb_inner(wkb, track_bbox) {
            self.malformed = true;
        }
    }

    /// Finalizes `GeospatialStatistics` (planar bbox only when `emit_bbox` is `true`).
    pub(super) fn build(&self, emit_bbox: bool) -> Option<GeospatialStatsData> {
        if self.malformed || self.types.is_empty() {
            return None;
        }
        let mut types = self.types.clone();
        types.sort_unstable();
        types.dedup();
        // Planar bbox is sound for `GEOMETRY` only; omit for `GEOGRAPHY` (spherical/antimeridian).
        let bbox = if emit_bbox
            && let (Some((xmin, xmax)), Some((ymin, ymax))) = (self.x.bounds, self.y.bounds)
        {
            Some(GeospatialBbox {
                xmin,
                xmax,
                ymin,
                ymax,
                z_range: self.z.bounds,
                m_range: self.m.bounds,
            })
        } else {
            None
        };
        Some(GeospatialStatsData {
            bbox,
            geospatial_types: types,
        })
    }

    fn parse_wkb_inner(&mut self, wkb: &[u8], track_bbox: bool) -> bool {
        let mut cursor = WkbCursor { bytes: wkb, pos: 0 };
        let mut stack: Vec<u32> = Vec::with_capacity(8);
        stack.push(1);
        let mut saw_root = false;

        while let Some(remaining) = stack.last_mut() {
            if *remaining == 0 {
                stack.pop();
                continue;
            }
            *remaining -= 1;

            let Some(le) = cursor.read_byte_order() else {
                return false;
            };
            let Some(raw_type) = cursor.read_u32(le) else {
                return false;
            };
            let base = raw_type % 1000;
            let dims = match raw_type / 1000 {
                0 => WkbDims::Xy,
                1 => WkbDims::Xyz,
                2 => WkbDims::Xym,
                3 => WkbDims::Xyzm,
                _ => return false,
            };
            if base == 0 || base > 7 {
                return false;
            }

            if !saw_root {
                saw_root = true;
                let code = raw_type.cast_signed();
                if !self.types.contains(&code) {
                    self.types.push(code);
                }
            }

            let layout = WkbCoordLayout {
                little_endian: le,
                dims,
                track_bbox,
            };

            let ok = match base {
                1 => self.read_wkb_coords(&mut cursor, 1, layout),
                2 => cursor
                    .read_u32(le)
                    .is_some_and(|n| self.read_wkb_coords(&mut cursor, n as usize, layout)),
                3 => self.read_wkb_polygon(&mut cursor, layout),
                4..=7 => match cursor.read_u32(le) {
                    Some(n)
                        if (n as usize).saturating_mul(5) <= cursor.remaining()
                            && stack.len() < WKB_MAX_DEPTH =>
                    {
                        stack.push(n);
                        true
                    }
                    _ => false,
                },
                _ => false,
            };
            if !ok {
                return false;
            }
        }
        cursor.remaining() == 0
    }

    fn read_wkb_polygon(&mut self, cursor: &mut WkbCursor<'_>, layout: WkbCoordLayout) -> bool {
        let Some(num_rings) = cursor.read_u32(layout.little_endian) else {
            return false;
        };
        if (num_rings as usize).saturating_mul(4) > cursor.remaining() {
            return false;
        }
        for _ in 0..num_rings {
            let Some(num_pts) = cursor.read_u32(layout.little_endian) else {
                return false;
            };
            if !self.read_wkb_coords(cursor, num_pts as usize, layout) {
                return false;
            }
        }
        true
    }

    fn read_wkb_coords(
        &mut self,
        cursor: &mut WkbCursor<'_>,
        count: usize,
        layout: WkbCoordLayout,
    ) -> bool {
        let Some(needed_bytes) = count
            .checked_mul(layout.dims.coord_count())
            .and_then(|n| n.checked_mul(8))
        else {
            return false;
        };
        if needed_bytes > cursor.remaining() {
            return false;
        }
        if !layout.track_bbox {
            cursor.pos += needed_bytes;
            return true;
        }
        for _ in 0..count {
            let (Some(x), Some(y)) = (
                cursor.read_f64(layout.little_endian),
                cursor.read_f64(layout.little_endian),
            ) else {
                return false;
            };
            if !x.is_nan() && !y.is_nan() {
                self.x.update(x);
                self.y.update(y);
            }
            if layout.dims.has_z() {
                let Some(z) = cursor.read_f64(layout.little_endian) else {
                    return false;
                };
                if !z.is_nan() {
                    self.z.update(z);
                }
            }
            if layout.dims.has_m() {
                let Some(m) = cursor.read_f64(layout.little_endian) else {
                    return false;
                };
                if !m.is_nan() {
                    self.m.update(m);
                }
            }
        }
        true
    }
}

#[derive(Clone, Copy)]
enum WkbDims {
    Xy,
    Xyz,
    Xym,
    Xyzm,
}

impl WkbDims {
    const fn coord_count(self) -> usize {
        match self {
            Self::Xy => 2,
            Self::Xyz | Self::Xym => 3,
            Self::Xyzm => 4,
        }
    }

    const fn has_z(self) -> bool {
        matches!(self, Self::Xyz | Self::Xyzm)
    }

    const fn has_m(self) -> bool {
        matches!(self, Self::Xym | Self::Xyzm)
    }
}

#[derive(Clone, Copy)]
struct WkbCoordLayout {
    little_endian: bool,
    dims: WkbDims,
    track_bbox: bool,
}

struct WkbCursor<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl WkbCursor<'_> {
    #[inline]
    fn remaining(&self) -> usize {
        self.bytes.len().saturating_sub(self.pos)
    }

    #[inline]
    fn read_byte_order(&mut self) -> Option<bool> {
        let &b = self.bytes.get(self.pos)?;
        self.pos += 1;
        match b {
            0 => Some(false),
            1 => Some(true),
            _ => None,
        }
    }

    #[inline]
    fn read_u32(&mut self, le: bool) -> Option<u32> {
        let slice: [u8; 4] = self.bytes.get(self.pos..self.pos + 4)?.try_into().ok()?;
        self.pos += 4;
        Some(if le {
            u32::from_le_bytes(slice)
        } else {
            u32::from_be_bytes(slice)
        })
    }

    #[inline]
    fn read_f64(&mut self, le: bool) -> Option<f64> {
        let slice: [u8; 8] = self.bytes.get(self.pos..self.pos + 8)?.try_into().ok()?;
        self.pos += 8;
        Some(if le {
            f64::from_le_bytes(slice)
        } else {
            f64::from_be_bytes(slice)
        })
    }
}
