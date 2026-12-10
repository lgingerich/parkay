//! Zero-allocation Thrift compact-protocol reader for Parquet footers and page headers.
//!
//! Format-agnostic and self-contained (imports nothing else from `parkay` except
//! `crate::primitives::varint`). Every returned
//! length is checked against remaining input; unknown container nesting in
//! [`CompactReader::skip`] is bounded by [`SKIP_DEPTH_MAX`]. Only
//! [`CompactReader::skip_marking`] grows caller-owned [`Marks`].
//!
//! - `types.rs`: wire types ([`ElementType`], [`FieldType`], [`Field`]) and type codes.
//! - `reader.rs` / `varint.rs`: [`CompactReader`], [`FieldCursor`], LEB128/zigzag decoding.
//! - `skip.rs` / `marks.rs`: recursive structural skipping and template bit-marking.
//! - `wire.rs`: shared struct-decoding helpers ([`Seen`], checked reads, `decode_struct!`).
//! - `errors.rs`: [`ThriftError`] and [`VarintTarget`].
//!
//! Reference: Apache Thrift `doc/specs/thrift-compact-protocol.md`.

mod errors;
mod marks;
mod reader;
mod skip;
#[cfg(test)]
pub(crate) mod test_support;
#[cfg(test)]
mod tests;
mod types;
mod varint;
mod wire;

pub(crate) use crate::primitives::varint::varint_end;
pub use errors::{ThriftError, VarintTarget};
pub use marks::Marks;
pub use reader::{CompactReader, FieldCursor};
#[cfg(feature = "internals")]
pub use types::ListHeader;
pub use types::{ElementType, Field, FieldType};
pub use wire::{Seen, read_enum, read_non_negative_i32, read_non_negative_i64};
pub(crate) use wire::{decode_struct, read_list_len};

/// Maximum container nesting that [`CompactReader::skip`] descends into.
///
/// Parquet's own structs nest only a few levels, so this bounds the recursion an
/// attacker can cause through unknown fields without rejecting real files.
pub const SKIP_DEPTH_MAX: u16 = 64;

// `skip` must be able to descend at least one level, or every container is rejected.
const _: () = assert!(SKIP_DEPTH_MAX > 0);
