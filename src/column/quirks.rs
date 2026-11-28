//! [`WriterQuirks`]: file-level workarounds for historical Parquet writer bugs.

use crate::metadata::{FooterError, Metadata};

/// Maximum bytes added to a column chunk's range for `parquet-mr` versions affected by
/// PARQUET-816, which under-reported `ColumnMetaData.total_compressed_size`.
const PARQUET_816_PADDING: u64 = 100;

/// File-level writer quirks derived once per file from its [`Metadata`].
///
/// Pass the value to [`Chunk::new`](super::Chunk::new) for every column chunk of that
/// file. Currently tracks the PARQUET-816 chunk-length bug in `parquet-mr` versions
/// earlier than `1.10.0`, which could under-report a chunk's compressed size by up to
/// 100 bytes; [`Chunk::byte_range`](super::Chunk::byte_range) pads affected chunks by
/// up to that amount, clamped to the start of the file's footer.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct WriterQuirks {
    chunk_range_padding: u64,
    chunk_end_max: u64,
}

impl WriterQuirks {
    /// No writer quirks enabled.
    #[must_use]
    pub const fn none() -> Self {
        Self {
            chunk_range_padding: 0,
            chunk_end_max: 0,
        }
    }

    /// Identifies the writer quirks that apply to `metadata`, once per file.
    ///
    /// Inspects [`Metadata::created_by`] and clamps any chunk-range padding to
    /// [`Metadata::footer_offset`] so padded ranges never extend into the footer or
    /// past the end of the file.
    ///
    /// # Errors
    ///
    /// Returns an error if [`Metadata::created_by`] fails to decode (for example, if
    /// the footer's `created_by` bytes are not valid UTF-8).
    pub fn from_metadata(metadata: &Metadata) -> Result<Self, FooterError> {
        let padding = if has_parquet_816(metadata.created_by()?) {
            PARQUET_816_PADDING
        } else {
            0
        };
        Ok(Self {
            chunk_range_padding: padding,
            chunk_end_max: metadata.footer_offset(),
        })
    }

    /// Extra bytes allowed past a chunk's declared end for this writer (`100` for
    /// `parquet-mr` before `1.10.0`, `0` otherwise).
    #[must_use]
    pub const fn chunk_range_padding(&self) -> u64 {
        self.chunk_range_padding
    }

    /// Pads `end` by [`chunk_range_padding`](Self::chunk_range_padding), clamped to
    /// `chunk_end_max` without ever shrinking `end`.
    pub(super) const fn pad_chunk_end(self, end: u64) -> u64 {
        if self.chunk_range_padding == 0 {
            return end;
        }
        let padded = end.saturating_add(self.chunk_range_padding);
        let clamped = if padded < self.chunk_end_max {
            padded
        } else {
            self.chunk_end_max
        };
        if clamped > end { clamped } else { end }
    }
}

/// Whether `created_by` identifies a `parquet-mr` writer before `1.10.0` (PARQUET-816).
fn has_parquet_816(created_by: Option<&str>) -> bool {
    let Some(created_by) = created_by else {
        return false;
    };
    let trimmed = created_by.trim();
    if trimmed == "parquet-mr" {
        return true;
    }
    let Some(rest) = trimmed.strip_prefix("parquet-mr") else {
        return false;
    };
    let rest_trimmed = rest.trim_start();
    if rest_trimmed.len() == rest.len() {
        // Application name has a suffix (e.g. `parquet-mr-fork`), not `parquet-mr`.
        return false;
    }
    let Some(after_version) = rest_trimmed.strip_prefix("version") else {
        // Pre-1.6 parquet-mr emitted `parquet-mr (build <hash>)` with no version.
        return rest_trimmed.starts_with('(');
    };
    let version_part = after_version.trim_start();
    if version_part.len() == after_version.len() {
        return false;
    }
    let version_token = version_part.split_whitespace().next().unwrap_or("");
    version_is_before_1_10_0(version_token)
}

/// Whether a `parquet-mr` semantic version token is strictly earlier than `1.10.0`.
///
/// Handles `<major>[.<minor>[.<patch>]][<suffix>][-<prerelease>][+<build>]`.
fn version_is_before_1_10_0(version: &str) -> bool {
    let without_build = version.split('+').next().unwrap_or(version);
    let (core, has_prerelease) = match without_build.split_once('-') {
        Some((core, _)) => (core, true),
        None => (without_build, false),
    };
    let mut parts = core.split('.');
    let Some(major_str) = parts.next() else {
        return false;
    };
    let Some((major, major_rest)) = parse_leading_u32(major_str) else {
        return false;
    };
    if !major_rest.is_empty() && parts.next().is_some() {
        return false;
    }
    if major != 1 {
        return major < 1;
    }
    if !major_rest.is_empty() {
        return true;
    }
    let Some(minor_str) = parts.next() else {
        return true;
    };
    let Some((minor, minor_rest)) = parse_leading_u32(minor_str) else {
        return false;
    };
    if minor != 10 {
        return minor < 10;
    }
    if !minor_rest.is_empty() {
        return true;
    }
    let Some(patch_str) = parts.next() else {
        return has_prerelease;
    };
    let Some((patch, patch_rest)) = parse_leading_u32(patch_str) else {
        return false;
    };
    if patch > 0 {
        return false;
    }
    has_prerelease || !patch_rest.is_empty()
}

fn parse_leading_u32(s: &str) -> Option<(u32, &str)> {
    let digits_end = s
        .bytes()
        .position(|b| !b.is_ascii_digit())
        .unwrap_or(s.len());
    if digits_end == 0 {
        return None;
    }
    let value = s[..digits_end].parse::<u32>().ok()?;
    Some((value, &s[digits_end..]))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn identifies_parquet_mr_versions_affected_by_parquet_816() {
        let affected = [
            "parquet-mr",
            "  parquet-mr  ",
            "parquet-mr (build 32c46643845ea8a705c35d4ec8fc654cc8ff816d)",
            "parquet-mr version 0.9.0",
            "parquet-mr version 1",
            "parquet-mr version 1.6.0 (build 6aa21f8776626b5fa6b18059cfebe7549f2e00cb)",
            "parquet-mr version 1.8 (build abc)",
            "parquet-mr version 1.8.1 (build 4aba4dae7bb0d4edbcf7923ae1339f28fd3f7fcf)",
            "parquet-mr version 1.8.2-SNAPSHOT (build abc)",
            "parquet-mr version 1.9.0 (build 38262e2c80015d0935dad20f8e1862d6fb5b3847)",
            "parquet-mr version 1.9.1-cdh5.14.0 (build abc)",
            "parquet-mr version 1.10-SNAPSHOT",
            "parquet-mr version 1.10.0-SNAPSHOT (build abc)",
            "parquet-mr version 1.10.0-rc1",
            "parquet-mr version 1.10.0rc1 (build abc)",
        ];
        for created_by in affected {
            assert!(
                has_parquet_816(Some(created_by)),
                "expected affected: {created_by}"
            );
        }

        let unaffected = [
            None,
            Some(""),
            Some("parquet-mr version 1.10.0 (build 031a6654009e3b82020012a18434c582bd74c73a)"),
            Some("parquet-mr version 1.10.0"),
            Some("parquet-mr version 1.10.0+build123"),
            Some("parquet-mr version 1.10"),
            Some("parquet-mr version 1.10.1 (build abc)"),
            Some("parquet-mr version 1.10.1-SNAPSHOT"),
            Some("parquet-mr version 1.11.0 (build abc)"),
            Some("parquet-mr version 2.0.0"),
            Some("parquet-rs version 54.0.0"),
            Some("parquet-cpp-arrow version 15.0.0"),
            Some("impala version 2.6.0-cdh5.8.0 (build abc)"),
            Some("parquet-mr-fork version 1.8.0"),
            Some("parquet-mr something-else"),
            Some("parquet-mr version not-a-version"),
            Some("parquet-mr version 1.x.0"),
            Some("parquet-mr version 1.10.x"),
        ];
        for created_by in unaffected {
            assert!(
                !has_parquet_816(created_by),
                "expected unaffected: {created_by:?}"
            );
        }
    }

    #[test]
    fn pad_chunk_end_pads_and_clamps_without_shrinking() {
        let none = WriterQuirks::none();
        assert_eq!(none.chunk_range_padding(), 0);
        assert_eq!(none.pad_chunk_end(500), 500);

        let quirks = WriterQuirks {
            chunk_range_padding: PARQUET_816_PADDING,
            chunk_end_max: 1_000,
        };
        assert_eq!(quirks.chunk_range_padding(), 100);
        assert_eq!(quirks.pad_chunk_end(500), 600);
        assert_eq!(quirks.pad_chunk_end(900), 1_000);
        assert_eq!(quirks.pad_chunk_end(950), 1_000);
        assert_eq!(quirks.pad_chunk_end(1_000), 1_000);
        // Never shrinks if an existing chunk end is already past `chunk_end_max`.
        assert_eq!(quirks.pad_chunk_end(1_050), 1_050);
    }
}
