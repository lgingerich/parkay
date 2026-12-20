//! Dual-bounded output-domain encoding selector for `EncodingPolicy::Auto`.
//!
//! Samples at most `min(4_096 non-null values, 64 KiB)` (`32 KiB` for Zstd/Gzip/Brotli),
//! runs O(256) pre-filters (`BYTE_STREAM_SPLIT` skipped when uncompressed, `DELTA_BYTE_ARRAY`
//! skipped below 10% shared prefix, `ALP` skipped above 10% exceptions), measures surviving
//! candidates in the actual output domain using a level-capped probe (`Zstd(min(1))`,
//! `Gzip(1)`, `Brotli(1)`), and requires decode-cost-weighted margins over `PLAIN` (`>= 10%`
//! for `DELTA_BINARY_PACKED`/`BYTE_STREAM_SPLIT`/`ALP`/`RLE`, `>= 15%` for
//! `DELTA_LENGTH_BYTE_ARRAY`/`DELTA_BYTE_ARRAY`).

use crate::encoding::alp::{
    AlpSampleCache, alp_sample_chunk_f32, alp_sample_chunk_f64, encode_alp_f32_bytes,
    encode_alp_f64_bytes,
};
use crate::encoding::byte_stream_split::encode_byte_stream_split;
use crate::encoding::delta_binary_packed::{
    encode_delta_binary_packed_i32_bytes, encode_delta_binary_packed_i64_bytes,
};
use crate::encoding::delta_byte_array::{
    common_prefix_len, encode_delta_byte_array_fixed, encode_delta_byte_array_plain,
};
use crate::encoding::delta_length_byte_array::encode_delta_length_byte_array_plain;
use crate::encoding::rle::RleEncoder;
use crate::page::{BrotliLevel, Compression, Compressors, GzipLevel, ZstdLevel};
use crate::types::{Encoding, PhysicalType};

use super::options::CompatibilityProfile;

/// Minimum non-null values required before running candidate probes (tiny pages use `PLAIN`).
const SAMPLE_MIN_VALUES: usize = 256;
/// Maximum non-null values sampled per chunk.
const SAMPLE_MAX_VALUES: usize = 4_096;
/// Byte cap for fast codecs (`Uncompressed`, `Snappy`, `Lz4`, `Lz4Raw`, `Lzo`).
const SAMPLE_MAX_BYTES_FAST: usize = 64 * 1024;
/// Byte cap for heavier codecs (`Zstd`, `Gzip`, `Brotli`).
const SAMPLE_MAX_BYTES_HEAVY: usize = 32 * 1024;
/// Values inspected by O(256) cheap pre-filters (`DELTA_BYTE_ARRAY`, `ALP`).
const PREFILTER_VALUES: usize = 256;

/// Result of `EncodingPolicy::Auto` selection for one column chunk.
#[derive(Debug, Clone, Copy)]
pub(crate) struct SelectionOutcome {
    pub(crate) encoding: Encoding,
    pub(crate) alp_cache: AlpSampleCache,
}

/// Reusable scratch buffers for encoding selection and non-PLAIN page encoding.
#[derive(Debug, Default)]
pub(crate) struct EncodingScratch {
    pub(crate) len_a: Vec<i32>,
    pub(crate) len_b: Vec<i32>,
    pub(crate) bool_rle: Option<RleEncoder>,
}

/// Returns a fast level-capped probe codec so sampling never runs `Zstd(19)` or `Brotli(11)`.
fn probe_compression(compression: Compression) -> Compression {
    match compression {
        Compression::Zstd(level) => {
            if level.get() > 1
                && let Ok(capped) = ZstdLevel::new(1)
            {
                Compression::Zstd(capped)
            } else {
                compression
            }
        }
        Compression::Gzip(_) => match GzipLevel::new(1) {
            Ok(capped) => Compression::Gzip(capped),
            Err(_) => compression,
        },
        Compression::Brotli(_) => match BrotliLevel::new(1) {
            Ok(capped) => Compression::Brotli(capped),
            Err(_) => compression,
        },
        _ => compression,
    }
}

fn sample_byte_budget(compression: Compression) -> usize {
    match compression {
        Compression::Zstd(_) | Compression::Gzip(_) | Compression::Brotli(_) => {
            SAMPLE_MAX_BYTES_HEAVY
        }
        _ => SAMPLE_MAX_BYTES_FAST,
    }
}

/// Measures the output-domain size of `encoded` under `probe_codec` (falling back to
/// `encoded.len()` if a codec probe fails or does not shrink).
fn measure_output_size(
    encoded: &[u8],
    probe_codec: Compression,
    compressors: &mut Compressors,
) -> usize {
    if probe_codec == Compression::Uncompressed || encoded.len() < 64 {
        return encoded.len();
    }
    match compressors.compress_into_scratch(probe_codec, encoded) {
        Ok(compressed_len) => compressed_len.min(encoded.len()),
        Err(_) => encoded.len(),
    }
}

/// Returns `true` if `candidate_size` beats `plain_size` by at least `margin_pct` percent.
#[inline]
const fn beats_margin(candidate_size: usize, plain_size: usize, margin_pct: usize) -> bool {
    candidate_size.saturating_mul(100) <= plain_size.saturating_mul(100 - margin_pct)
}

/// Selects the best non-dictionary encoding for a `BOOLEAN` column from packed LSB-first
/// non-null bits (`non_null_count` bits).
pub(crate) fn select_boolean_encoding(
    profile: CompatibilityProfile,
    bool_bytes: &[u8],
    non_null_count: usize,
    compression: Compression,
    compressors: &mut Compressors,
    scratch: &mut EncodingScratch,
) -> Encoding {
    if profile == CompatibilityProfile::Portable || non_null_count < SAMPLE_MIN_VALUES {
        return Encoding::Plain;
    }
    let sample_bits = non_null_count.min(SAMPLE_MAX_VALUES);
    let sample_plain_bytes = sample_bits.div_ceil(8);
    let probe = probe_compression(compression);
    let plain_size = measure_output_size(&bool_bytes[..sample_plain_bytes], probe, compressors);

    let rle = scratch.bool_rle.get_or_insert_with(|| RleEncoder::new(1));
    rle.reset(1);
    rle.push_bitmap_1bit(bool_bytes, 0, sample_bits);
    let rle_body = rle.finish();
    compressors.page_scratch.clear();
    compressors
        .page_scratch
        .extend_from_slice(&(rle_body.len() as u32).to_le_bytes());
    compressors.page_scratch.extend_from_slice(rle_body);
    let probe_buf = std::mem::take(&mut compressors.page_scratch);
    let rle_size = measure_output_size(&probe_buf, probe, compressors);
    compressors.page_scratch = probe_buf;

    if beats_margin(rle_size, plain_size, 10) {
        Encoding::Rle
    } else {
        Encoding::Plain
    }
}

/// Selects the best non-dictionary encoding for a non-`BOOLEAN` column from its open page's
/// `PLAIN`-formatted non-null bytes (`plain_values`).
#[expect(
    clippy::too_many_arguments,
    reason = "internal selector taking column schema, profile, codec, and reusable scratch"
)]
pub(crate) fn select_encoding(
    profile: CompatibilityProfile,
    physical_type: PhysicalType,
    type_length: Option<u32>,
    plain_values: &[u8],
    non_null_count: usize,
    compression: Compression,
    compressors: &mut Compressors,
    scratch: &mut EncodingScratch,
) -> SelectionOutcome {
    let default = SelectionOutcome {
        encoding: Encoding::Plain,
        alp_cache: AlpSampleCache::default(),
    };
    if profile == CompatibilityProfile::Portable || non_null_count < SAMPLE_MIN_VALUES {
        return default;
    }
    let budget = sample_byte_budget(compression);
    let probe = probe_compression(compression);

    match physical_type {
        PhysicalType::Int32 => select_int(plain_values, 4, false, budget, probe, compressors),
        PhysicalType::Int64 => select_int(plain_values, 8, true, budget, probe, compressors),
        PhysicalType::Float => {
            select_float(profile, plain_values, 4, false, budget, probe, compressors)
        }
        PhysicalType::Double => {
            select_float(profile, plain_values, 8, true, budget, probe, compressors)
        }
        PhysicalType::FixedLenByteArray => {
            let width = type_length.unwrap_or(1) as usize;
            select_flba(plain_values, width, budget, probe, compressors, scratch)
        }
        PhysicalType::ByteArray => {
            select_byte_array(plain_values, budget, probe, compressors, scratch)
        }
        PhysicalType::Boolean | PhysicalType::Int96 => default,
    }
}

fn slice_fixed_sample(plain_values: &[u8], width: usize, budget: usize) -> &[u8] {
    let max_vals = (budget / width.max(1)).clamp(1, SAMPLE_MAX_VALUES);
    let take_bytes = plain_values.len().min(max_vals * width);
    &plain_values[..take_bytes - (take_bytes % width)]
}

fn select_int(
    plain_values: &[u8],
    width: usize,
    is_i64: bool,
    budget: usize,
    probe: Compression,
    compressors: &mut Compressors,
) -> SelectionOutcome {
    let sample = slice_fixed_sample(plain_values, width, budget);
    let plain_size = measure_output_size(sample, probe, compressors);
    let mut best_enc = Encoding::Plain;
    let mut best_size = plain_size;

    // Candidate 1: DELTA_BINARY_PACKED (10% margin).
    let mut buf = std::mem::take(&mut compressors.page_scratch);
    buf.clear();
    if is_i64 {
        encode_delta_binary_packed_i64_bytes(sample, &mut buf);
    } else {
        encode_delta_binary_packed_i32_bytes(sample, &mut buf);
    }
    let delta_size = measure_output_size(&buf, probe, compressors);
    if beats_margin(delta_size, plain_size, 10) && delta_size < best_size {
        best_size = delta_size;
        best_enc = Encoding::DeltaBinaryPacked;
    }

    // Candidate 2: BYTE_STREAM_SPLIT (10% margin; skipped when uncompressed).
    if probe != Compression::Uncompressed {
        buf.clear();
        encode_byte_stream_split(sample, width, &mut buf);
        let bss_size = measure_output_size(&buf, probe, compressors);
        if beats_margin(bss_size, plain_size, 10) && bss_size < best_size {
            best_enc = Encoding::ByteStreamSplit;
        }
    }
    compressors.page_scratch = buf;

    SelectionOutcome {
        encoding: best_enc,
        alp_cache: AlpSampleCache::default(),
    }
}

fn select_float(
    profile: CompatibilityProfile,
    plain_values: &[u8],
    width: usize,
    is_f64: bool,
    budget: usize,
    probe: Compression,
    compressors: &mut Compressors,
) -> SelectionOutcome {
    let sample = slice_fixed_sample(plain_values, width, budget);
    let plain_size = measure_output_size(sample, probe, compressors);
    let mut best_enc = Encoding::Plain;
    let mut best_size = plain_size;
    let mut best_cache = AlpSampleCache::default();

    let mut buf = std::mem::take(&mut compressors.page_scratch);

    // Candidate 1: ALP (Compact profile only; O(256) pre-filter requires <= 10% exceptions).
    if profile == CompatibilityProfile::Compact {
        let (mut cache, exc_rate) = if is_f64 {
            alp_sample_chunk_f64(sample)
        } else {
            alp_sample_chunk_f32(sample)
        };
        if exc_rate <= 0.10 {
            buf.clear();
            let ok = if is_f64 {
                encode_alp_f64_bytes(sample, &mut cache, true, &mut buf)
            } else {
                encode_alp_f32_bytes(sample, &mut cache, true, &mut buf)
            };
            if ok {
                let alp_size = measure_output_size(&buf, probe, compressors);
                if beats_margin(alp_size, plain_size, 10) && alp_size < best_size {
                    best_size = alp_size;
                    best_enc = Encoding::Alp;
                    best_cache = cache;
                }
            }
        }
    }

    // Candidate 2: BYTE_STREAM_SPLIT (10% margin; skipped when uncompressed).
    if probe != Compression::Uncompressed {
        buf.clear();
        encode_byte_stream_split(sample, width, &mut buf);
        let bss_size = measure_output_size(&buf, probe, compressors);
        if beats_margin(bss_size, plain_size, 10) && bss_size < best_size {
            best_enc = Encoding::ByteStreamSplit;
            best_cache = AlpSampleCache::default();
        }
    }
    compressors.page_scratch = buf;

    SelectionOutcome {
        encoding: best_enc,
        alp_cache: best_cache,
    }
}

fn fixed_prefix_ratio_passes(sample: &[u8], width: usize) -> bool {
    let mut total_bytes = 0_usize;
    let mut shared_bytes = 0_usize;
    let mut prev: Option<&[u8]> = None;
    for item in sample.chunks_exact(width).take(PREFILTER_VALUES) {
        if let Some(p) = prev {
            shared_bytes += common_prefix_len(p, item);
            total_bytes += width;
        }
        prev = Some(item);
    }
    total_bytes > 0 && shared_bytes.saturating_mul(10) >= total_bytes
}

fn select_flba(
    plain_values: &[u8],
    width: usize,
    budget: usize,
    probe: Compression,
    compressors: &mut Compressors,
    scratch: &mut EncodingScratch,
) -> SelectionOutcome {
    let sample = slice_fixed_sample(plain_values, width, budget);
    let plain_size = measure_output_size(sample, probe, compressors);
    let mut best_enc = Encoding::Plain;
    let mut best_size = plain_size;

    let mut buf = std::mem::take(&mut compressors.page_scratch);

    if probe != Compression::Uncompressed {
        buf.clear();
        encode_byte_stream_split(sample, width, &mut buf);
        let bss_size = measure_output_size(&buf, probe, compressors);
        if beats_margin(bss_size, plain_size, 10) && bss_size < best_size {
            best_size = bss_size;
            best_enc = Encoding::ByteStreamSplit;
        }
    }

    if fixed_prefix_ratio_passes(sample, width) {
        buf.clear();
        encode_delta_byte_array_fixed(
            sample,
            width,
            &mut buf,
            &mut scratch.len_a,
            &mut scratch.len_b,
        );
        let dba_size = measure_output_size(&buf, probe, compressors);
        if beats_margin(dba_size, plain_size, 15) && dba_size < best_size {
            best_enc = Encoding::DeltaByteArray;
        }
    }
    compressors.page_scratch = buf;

    SelectionOutcome {
        encoding: best_enc,
        alp_cache: AlpSampleCache::default(),
    }
}

fn slice_byte_array_sample(plain_values: &[u8], budget: usize) -> (&[u8], bool) {
    let mut pos = 0_usize;
    let mut count = 0_usize;
    let mut shared_bytes = 0_usize;
    let mut total_bytes = 0_usize;
    let mut prev: Option<&[u8]> = None;

    while pos + 4 <= plain_values.len() && count < SAMPLE_MAX_VALUES {
        let len = u32::from_le_bytes([
            plain_values[pos],
            plain_values[pos + 1],
            plain_values[pos + 2],
            plain_values[pos + 3],
        ]) as usize;
        let next = pos + 4 + len;
        if count > 0 && next > budget {
            break;
        }
        let cur = &plain_values[pos + 4..next];
        if count < PREFILTER_VALUES {
            if let Some(p) = prev {
                shared_bytes += common_prefix_len(p, cur);
                total_bytes += len;
            }
            prev = Some(cur);
        }
        pos = next;
        count += 1;
    }
    let prefix_ok = total_bytes > 0 && shared_bytes.saturating_mul(10) >= total_bytes;
    (&plain_values[..pos], prefix_ok)
}

fn select_byte_array(
    plain_values: &[u8],
    budget: usize,
    probe: Compression,
    compressors: &mut Compressors,
    scratch: &mut EncodingScratch,
) -> SelectionOutcome {
    let (sample, prefix_ok) = slice_byte_array_sample(plain_values, budget);
    let plain_size = measure_output_size(sample, probe, compressors);
    let mut best_enc = Encoding::Plain;
    let mut best_size = plain_size;

    let mut buf = std::mem::take(&mut compressors.page_scratch);

    // Candidate 1: DELTA_LENGTH_BYTE_ARRAY (15% margin).
    buf.clear();
    encode_delta_length_byte_array_plain(sample, &mut buf, &mut scratch.len_a);
    let delta_len_size = measure_output_size(&buf, probe, compressors);
    if beats_margin(delta_len_size, plain_size, 15) && delta_len_size < best_size {
        best_size = delta_len_size;
        best_enc = Encoding::DeltaLengthByteArray;
    }

    // Candidate 2: DELTA_BYTE_ARRAY (15% margin; skipped unless >= 10% shared prefix).
    if prefix_ok {
        buf.clear();
        encode_delta_byte_array_plain(sample, &mut buf, &mut scratch.len_a, &mut scratch.len_b);
        let delta_prefix_size = measure_output_size(&buf, probe, compressors);
        if beats_margin(delta_prefix_size, plain_size, 15) && delta_prefix_size < best_size {
            best_enc = Encoding::DeltaByteArray;
        }
    }
    compressors.page_scratch = buf;

    SelectionOutcome {
        encoding: best_enc,
        alp_cache: AlpSampleCache::default(),
    }
}
