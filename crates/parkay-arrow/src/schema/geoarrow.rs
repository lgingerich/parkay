//! Minimal safe JSON parser for `GeoArrow` `geoarrow.wkb` extension metadata
//! (`{"crs": ..., "edges": "spherical" | "planar" | ...}`), avoiding any `serde_json`
//! dependency in `parkay-arrow`.

use parkay::types::{EdgeInterpolationAlgorithm, LogicalType};

use crate::ArrowError;

/// Parses optional `geoarrow.wkb` JSON metadata into a Parquet [`LogicalType`] and optional
/// CRS string.
pub(crate) fn parse_geoarrow_wkb_metadata(
    meta: Option<&str>,
    make_incompat: &impl Fn(String) -> ArrowError,
) -> Result<(LogicalType, Option<String>), ArrowError> {
    let Some(raw) = meta.map(str::trim).filter(|s| !s.is_empty()) else {
        return Ok((LogicalType::Geometry, None));
    };
    if !raw.starts_with('{') || !raw.ends_with('}') {
        return Err(make_incompat(format!(
            "invalid geoarrow.wkb metadata `{raw}`: expected JSON object"
        )));
    }
    let bytes = raw.as_bytes();
    let mut pos = 1_usize;
    let end = bytes.len() - 1;
    let mut crs: Option<String> = None;
    let mut edges: Option<String> = None;

    skip_ws(bytes, &mut pos, end);
    while pos < end {
        let key = parse_json_string(bytes, &mut pos, end)
            .ok_or_else(|| make_incompat("invalid JSON key in geoarrow.wkb metadata".to_owned()))?;
        skip_ws(bytes, &mut pos, end);
        if pos >= end || bytes[pos] != b':' {
            return Err(make_incompat(
                "missing ':' in geoarrow.wkb metadata".to_owned(),
            ));
        }
        pos += 1;
        skip_ws(bytes, &mut pos, end);
        let val_start = pos;
        let val_str = parse_json_value(bytes, &mut pos, end).ok_or_else(|| {
            make_incompat("invalid JSON value in geoarrow.wkb metadata".to_owned())
        })?;
        match key.as_str() {
            "crs" => {
                if val_str != "null" {
                    if bytes[val_start] == b'"' {
                        let mut p = val_start;
                        crs = parse_json_string(bytes, &mut p, pos);
                    } else {
                        crs = Some(val_str.to_owned());
                    }
                }
            }
            "edges" if val_str != "null" => {
                if bytes[val_start] != b'"' {
                    return Err(make_incompat(
                        "geoarrow.wkb `edges` field must be a string".to_owned(),
                    ));
                }
                let mut p = val_start;
                edges = parse_json_string(bytes, &mut p, pos);
            }
            _ => {}
        }
        skip_ws(bytes, &mut pos, end);
        if pos < end {
            if bytes[pos] == b',' {
                pos += 1;
                skip_ws(bytes, &mut pos, end);
            } else {
                return Err(make_incompat(
                    "expected ',' in geoarrow.wkb metadata".to_owned(),
                ));
            }
        }
    }

    let logical = match edges.as_deref() {
        None | Some("planar") => LogicalType::Geometry,
        Some("spherical") => LogicalType::Geography {
            algorithm: EdgeInterpolationAlgorithm::Spherical,
        },
        Some("vincenty") => LogicalType::Geography {
            algorithm: EdgeInterpolationAlgorithm::Vincenty,
        },
        Some("thomas") => LogicalType::Geography {
            algorithm: EdgeInterpolationAlgorithm::Thomas,
        },
        Some("andoyer") => LogicalType::Geography {
            algorithm: EdgeInterpolationAlgorithm::Andoyer,
        },
        Some("karney") => LogicalType::Geography {
            algorithm: EdgeInterpolationAlgorithm::Karney,
        },
        Some(other) => {
            return Err(make_incompat(format!(
                "unsupported geoarrow.wkb edge interpolation `{other}`"
            )));
        }
    };

    Ok((logical, crs))
}

fn skip_ws(bytes: &[u8], pos: &mut usize, end: usize) {
    while *pos < end && matches!(bytes[*pos], b' ' | b'\t' | b'\r' | b'\n') {
        *pos += 1;
    }
}

fn parse_json_string(bytes: &[u8], pos: &mut usize, end: usize) -> Option<String> {
    if *pos >= end || bytes[*pos] != b'"' {
        return None;
    }
    *pos += 1;
    let mut out = String::new();
    while *pos < end {
        let b = bytes[*pos];
        *pos += 1;
        match b {
            b'"' => return Some(out),
            b'\\' => {
                if *pos >= end {
                    return None;
                }
                let esc = bytes[*pos];
                *pos += 1;
                match esc {
                    b'"' => out.push('"'),
                    b'\\' => out.push('\\'),
                    b'/' => out.push('/'),
                    b'n' => out.push('\n'),
                    b'r' => out.push('\r'),
                    b't' => out.push('\t'),
                    b'b' => out.push('\u{0008}'),
                    b'f' => out.push('\u{000C}'),
                    b'u' => {
                        if *pos + 4 > end {
                            return None;
                        }
                        let hex = std::str::from_utf8(&bytes[*pos..*pos + 4]).ok()?;
                        let code = u32::from_str_radix(hex, 16).ok()?;
                        *pos += 4;
                        out.push(char::from_u32(code)?);
                    }
                    _ => return None,
                }
            }
            _ => {
                let start = *pos - 1;
                let rest = std::str::from_utf8(&bytes[start..end]).ok()?;
                let ch = rest.chars().next()?;
                out.push(ch);
                *pos = start + ch.len_utf8();
            }
        }
    }
    None
}

fn parse_json_value<'a>(bytes: &'a [u8], pos: &mut usize, end: usize) -> Option<&'a str> {
    if *pos >= end {
        return None;
    }
    let start = *pos;
    match bytes[*pos] {
        b'"' => {
            drop(parse_json_string(bytes, pos, end)?);
        }
        b'{' | b'[' => {
            let mut depth = 0_usize;
            let mut in_str = false;
            let mut escaped = false;
            while *pos < end {
                let b = bytes[*pos];
                *pos += 1;
                if in_str {
                    if escaped {
                        escaped = false;
                    } else if b == b'\\' {
                        escaped = true;
                    } else if b == b'"' {
                        in_str = false;
                    }
                } else {
                    match b {
                        b'"' => in_str = true,
                        b'{' | b'[' => {
                            depth += 1;
                            if depth > 64 {
                                return None;
                            }
                        }
                        b'}' | b']' => {
                            depth = depth.checked_sub(1)?;
                            if depth == 0 {
                                break;
                            }
                        }
                        _ => {}
                    }
                }
            }
            if depth != 0 {
                return None;
            }
        }
        _ => {
            while *pos < end && !matches!(bytes[*pos], b',' | b'}' | b' ' | b'\t' | b'\r' | b'\n') {
                *pos += 1;
            }
        }
    }
    std::str::from_utf8(&bytes[start..*pos]).ok()
}
