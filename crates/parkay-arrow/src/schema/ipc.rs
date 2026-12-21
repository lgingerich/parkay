//! Decoding embedded `"ARROW:schema"` key-value metadata from Parquet footers.
//!
//! Arrow writers (arrow-rs, `PyArrow`, Spark, `DuckDB`, Polars) store the original Arrow
//! [`Schema`] in the Parquet footer's `key_value_metadata` under the key `"ARROW:schema"`
//! as Base64-encoded Arrow IPC metadata bytes. Both the modern encapsulated IPC message
//! format (`0xFFFFFFFF` continuation + 4-byte LE length + `FlatBuffers` `Message`) and
//! legacy formats (length-prefixed `Message` without continuation, or raw `FlatBuffers`
//! `Schema`) are supported.

use arrow_ipc::convert::try_fb_to_schema;
use arrow_ipc::writer::{DictionaryTracker, IpcDataGenerator, IpcWriteOptions};
use arrow_schema::Schema;
use base64::Engine as _;
use base64::alphabet::STANDARD;
use base64::engine::DecodePaddingMode;
use base64::engine::general_purpose::{GeneralPurpose, GeneralPurposeConfig};

use crate::ArrowError;

/// Parquet `FileMetaData.key_value_metadata` key carrying the embedded Arrow IPC schema.
pub(crate) const ARROW_SCHEMA_KEY: &str = "ARROW:schema";

/// Upper bound on decoded `"ARROW:schema"` bytes (64 MiB) to bound allocations on
/// untrusted footers.
const ARROW_SCHEMA_BYTES_MAX: usize = 64 * 1024 * 1024;

/// Arrow IPC encapsulated-message continuation token (`0xFFFF_FFFF`).
const IPC_CONTINUATION: [u8; 4] = [0xFF, 0xFF, 0xFF, 0xFF];

/// Lenient standard Base64 decoder accepting both padded and unpadded inputs.
const BASE64_ENGINE: GeneralPurpose = GeneralPurpose::new(
    &STANDARD,
    GeneralPurposeConfig::new().with_decode_padding_mode(DecodePaddingMode::Indifferent),
);

/// Encodes an Arrow [`Schema`] as a Base64-encoded modern Arrow IPC encapsulated message
/// suitable for embedding under `"ARROW:schema"` in Parquet `key_value_metadata`.
pub(crate) fn encode_arrow_schema_base64(schema: &Schema) -> Result<String, ArrowError> {
    let generator = IpcDataGenerator::default();
    let encoded = generator.schema_to_bytes_with_dictionary_tracker(
        schema,
        &mut DictionaryTracker::new(false),
        &IpcWriteOptions::default(),
    );
    let Ok(meta_len) = u32::try_from(encoded.ipc_message.len()) else {
        return Err(ArrowError::InvalidArrowSchema {
            reason: "encoded ARROW:schema IPC message exceeds u32::MAX bytes".to_owned(),
        });
    };
    let mut raw = Vec::with_capacity(8 + encoded.ipc_message.len());
    raw.extend_from_slice(&IPC_CONTINUATION);
    raw.extend_from_slice(&meta_len.to_le_bytes());
    raw.extend_from_slice(&encoded.ipc_message);
    Ok(BASE64_ENGINE.encode(raw))
}

/// Decodes a Base64-encoded `"ARROW:schema"` value string into an Arrow [`Schema`].
///
/// Returns `Ok(None)` when `encoded` is empty. Returns `Err(ArrowError::InvalidArrowSchema)`
/// if the entry is malformed.
pub(crate) fn decode_arrow_schema_base64(encoded: &str) -> Result<Option<Schema>, ArrowError> {
    if encoded.is_empty() {
        return Ok(None);
    }
    let decoded = decode_base64(encoded)?;
    decode_ipc_schema(&decoded).map(Some)
}

/// Base64-decodes `encoded`, tolerating embedded ASCII whitespace that some legacy
/// writers emit when wrapping long lines.
fn decode_base64(encoded: &str) -> Result<Vec<u8>, ArrowError> {
    let estimated_max = (encoded.len() / 4).saturating_mul(3).saturating_add(3);
    if estimated_max > ARROW_SCHEMA_BYTES_MAX {
        return Err(ArrowError::InvalidArrowSchema {
            reason: format!(
                "encoded ARROW:schema exceeds maximum decoded size ({ARROW_SCHEMA_BYTES_MAX} bytes)"
            ),
        });
    }
    if encoded.bytes().any(|b| b.is_ascii_whitespace()) {
        let compact: Vec<u8> = encoded
            .bytes()
            .filter(|b| !b.is_ascii_whitespace())
            .collect();
        BASE64_ENGINE
            .decode(compact)
            .map_err(|err| ArrowError::InvalidArrowSchema {
                reason: format!("base64 decode failed: {err}"),
            })
    } else {
        BASE64_ENGINE
            .decode(encoded)
            .map_err(|err| ArrowError::InvalidArrowSchema {
                reason: format!("base64 decode failed: {err}"),
            })
    }
}

/// Decodes an Arrow IPC `Schema` from raw (post-Base64) bytes.
fn decode_ipc_schema(bytes: &[u8]) -> Result<Schema, ArrowError> {
    // 1. Modern Arrow IPC encapsulated message: `[0xFF; 4]` + `meta_len: u32 LE` + FlatBuffers Message.
    if let Some(rest) = bytes.strip_prefix(&IPC_CONTINUATION) {
        let Some((len_bytes, body)) = rest.split_first_chunk::<4>() else {
            return Err(ArrowError::InvalidArrowSchema {
                reason: "truncated IPC continuation header".to_owned(),
            });
        };
        let meta_len = u32::from_le_bytes(*len_bytes) as usize;
        let Some(meta) = body.get(..meta_len) else {
            return Err(ArrowError::InvalidArrowSchema {
                reason: format!(
                    "IPC schema metadata length {meta_len} exceeds remaining {} bytes",
                    body.len()
                ),
            });
        };
        return parse_ipc_message_schema(meta);
    }

    // 2. Legacy 4-byte length-prefixed IPC Message (pre-0.15 Arrow IPC without continuation).
    if let Some((len_bytes, body)) = bytes.split_first_chunk::<4>() {
        let meta_len = u32::from_le_bytes(*len_bytes) as usize;
        if meta_len > 0
            && meta_len <= body.len()
            && let Ok(schema) = parse_ipc_message_schema(&body[..meta_len])
        {
            return Ok(schema);
        }
    }

    // 3. Raw FlatBuffers Message or raw FlatBuffers Schema (older Spark / PyArrow writers).
    if let Ok(schema) = parse_ipc_message_schema(bytes) {
        return Ok(schema);
    }
    let fb_schema =
        arrow_ipc::root_as_schema(bytes).map_err(|err| ArrowError::InvalidArrowSchema {
            reason: format!("FlatBuffers schema parse failed: {err}"),
        })?;
    try_fb_to_schema(fb_schema).map_err(|err| ArrowError::InvalidArrowSchema {
        reason: format!("Arrow schema conversion failed: {err}"),
    })
}

fn parse_ipc_message_schema(bytes: &[u8]) -> Result<Schema, ArrowError> {
    let message =
        arrow_ipc::root_as_message(bytes).map_err(|err| ArrowError::InvalidArrowSchema {
            reason: format!("FlatBuffers IPC message parse failed: {err}"),
        })?;
    let Some(fb_schema) = message.header_as_schema() else {
        return Err(ArrowError::InvalidArrowSchema {
            reason: "IPC message header is not a Schema".to_owned(),
        });
    };
    try_fb_to_schema(fb_schema).map_err(|err| ArrowError::InvalidArrowSchema {
        reason: format!("Arrow schema conversion failed: {err}"),
    })
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;
    use std::sync::Arc;

    use arrow_schema::{DataType, Field, TimeUnit};

    use super::*;

    fn encode_ipc_schema_modern(schema: &Schema) -> Vec<u8> {
        let generator = IpcDataGenerator::default();
        let encoded = generator.schema_to_bytes_with_dictionary_tracker(
            schema,
            &mut DictionaryTracker::new(false),
            &IpcWriteOptions::default(),
        );
        let mut out = Vec::new();
        out.extend_from_slice(&IPC_CONTINUATION);
        let len = u32::try_from(encoded.ipc_message.len()).unwrap();
        out.extend_from_slice(&len.to_le_bytes());
        out.extend_from_slice(&encoded.ipc_message);
        out
    }

    #[test]
    fn round_trips_modern_and_legacy_ipc_schemas() {
        let mut meta = HashMap::new();
        meta.insert("custom_key".to_owned(), "custom_val".to_owned());
        let schema = Schema::new_with_metadata(
            vec![
                Field::new("id", DataType::Int64, false),
                Field::new("name", DataType::Utf8View, true),
                Field::new(
                    "ts",
                    DataType::Timestamp(TimeUnit::Microsecond, Some(Arc::from("America/New_York"))),
                    true,
                ),
            ],
            meta,
        );

        let modern = encode_ipc_schema_modern(&schema);
        assert_eq!(decode_ipc_schema(&modern).unwrap(), schema);

        // Legacy: strip the 4-byte continuation marker.
        let legacy_len_prefixed = &modern[4..];
        assert_eq!(decode_ipc_schema(legacy_len_prefixed).unwrap(), schema);

        // Legacy: raw FlatBuffers Message without length prefix.
        let raw_message = &modern[8..];
        assert_eq!(decode_ipc_schema(raw_message).unwrap(), schema);

        // Base64 with whitespace and stripped padding.
        let b64 = BASE64_ENGINE.encode(&modern);
        let unpadded = format!("  {}\n  ", b64.trim_end_matches('='));
        let decoded = decode_base64(&unpadded).unwrap();
        assert_eq!(decode_ipc_schema(&decoded).unwrap(), schema);
    }

    #[test]
    fn rejects_corrupt_ipc_and_base64() {
        assert!(matches!(
            decode_base64("!!!not-base64!!!"),
            Err(ArrowError::InvalidArrowSchema { .. })
        ));
        assert!(matches!(
            decode_ipc_schema(&[0xFF, 0xFF, 0xFF, 0xFF, 0x10, 0x00, 0x00, 0x00, 0x01]),
            Err(ArrowError::InvalidArrowSchema { .. })
        ));
        assert!(matches!(
            decode_ipc_schema(b"not a flatbuffer"),
            Err(ArrowError::InvalidArrowSchema { .. })
        ));
    }
}
