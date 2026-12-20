//! Shared Parquet ↔ Arrow schema utilities (Layer 2 Common in `parkay-arrow`).
//!
//! Holds the format-agnostic `"ARROW:schema"` IPC codec and shared metadata keys used by
//! both `read/` and `write/`.

pub(crate) mod ipc;
