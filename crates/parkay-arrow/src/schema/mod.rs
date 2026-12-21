//! Shared Parquet ↔ Arrow schema utilities (Layer 2 Common in `parkay-arrow`).
//!
//! Holds the format-agnostic `"ARROW:schema"` IPC codec and Arrow-to-Parquet schema
//! conversion used by `read/` and `write/`.

pub(crate) mod geoarrow;
pub(crate) mod ipc;
pub(crate) mod write;

/// Arrow field metadata key carrying an explicit Parquet `SchemaElement.field_id`.
pub(crate) const PARQUET_FIELD_ID_META_KEY: &str = "PARQUET:field_id";
