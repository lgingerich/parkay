//! Shared Parquet ↔ Arrow schema utilities (Layer 2 Common in `parkay-arrow`).
//!
//! Holds the format-agnostic `"ARROW:schema"` IPC codec and Arrow-to-Parquet schema
//! conversion used by `read/` and `write/`.

pub(crate) mod ipc;
pub(crate) mod write;
