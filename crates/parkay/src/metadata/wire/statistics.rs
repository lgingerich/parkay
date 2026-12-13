//! Decoding a column chunk's `Statistics`.

use crate::errors::{FooterError, Structure};
use crate::metadata::types::{Bytes, Statistics};
use crate::metadata::utils::{duplicate_field, footer_u32, read_u64};
use crate::thrift::{CompactReader, FieldType, Seen, decode_struct};

/// Decodes a `Statistics`.
pub(in crate::metadata) fn statistics_decode(
    reader: &mut CompactReader<'_>,
    statistics: &mut Statistics,
) -> Result<(), FooterError> {
    const STRUCTURE: Structure = Structure::Statistics;
    // The older bounds are used only when the chunk has neither of the newer ones.
    let mut min_deprecated = Bytes::default();
    let mut max_deprecated = Bytes::default();
    let mut flags = 0_u16;
    let mut seen = Seen::new();
    decode_struct!(
        reader,
        seen,
        |field, off| duplicate_field(STRUCTURE, field, off),
        {
            1: FieldType::Binary => max_deprecated = bytes_locate(reader)?,
            2: FieldType::Binary => min_deprecated = bytes_locate(reader)?,
            3: FieldType::I64 => {
                statistics.null_count = read_u64(reader, STRUCTURE, 3)?;
                flags |= Statistics::HAS_NULL_COUNT;
            },
            4: FieldType::I64 => {
                statistics.distinct_count = read_u64(reader, STRUCTURE, 4)?;
                flags |= Statistics::HAS_DISTINCT_COUNT;
            },
            5: FieldType::Binary => {
                statistics.max = bytes_locate(reader)?;
                flags |= Statistics::HAS_MAX;
            },
            6: FieldType::Binary => {
                statistics.min = bytes_locate(reader)?;
                flags |= Statistics::HAS_MIN;
            },
            7: FieldType::Bool(is_exact) => {
                flags |= Statistics::HAS_MAX_EXACT;
                flags |= if is_exact { Statistics::MAX_EXACT } else { 0 };
            },
            8: FieldType::Bool(is_exact) => {
                flags |= Statistics::HAS_MIN_EXACT;
                flags |= if is_exact { Statistics::MIN_EXACT } else { 0 };
            },
            9: FieldType::I64 => {
                statistics.nan_count = read_u64(reader, STRUCTURE, 9)?;
                flags |= Statistics::HAS_NAN_COUNT;
            },
        }
    );
    if flags & (Statistics::HAS_MIN | Statistics::HAS_MAX) == 0 {
        if seen.contains(2) {
            statistics.min = min_deprecated;
            flags |= Statistics::HAS_MIN | Statistics::BOUNDS_DEPRECATED;
        }
        if seen.contains(1) {
            statistics.max = max_deprecated;
            flags |= Statistics::HAS_MAX | Statistics::BOUNDS_DEPRECATED;
        }
    }
    statistics.flags = flags;
    Ok(())
}

/// Reads a binary field and returns where its bytes are in the footer.
fn bytes_locate(reader: &mut CompactReader<'_>) -> Result<Bytes, FooterError> {
    let size = reader.read_binary()?.len();
    let end = reader.position();
    debug_assert!(end >= size);
    Ok(Bytes {
        offset: footer_u32(end - size),
        size: footer_u32(size),
    })
}
