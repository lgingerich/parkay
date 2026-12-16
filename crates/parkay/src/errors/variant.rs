//! Errors for Parquet binary Variant decoding, validation, and encoding.

use thiserror::Error;

/// Errors returned while decoding or validating Parquet Variant metadata or values.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Error)]
#[non_exhaustive]
pub enum VariantError {
    /// Variant metadata or value bytes ended before the required header or payload.
    #[error("truncated variant payload: expected at least {needed} bytes, found {available}")]
    Truncated {
        /// Minimum bytes required (saturated at `u32::MAX`).
        needed: u32,
        /// Bytes actually available (saturated at `u32::MAX`).
        available: u32,
    },
    /// Variant metadata declared an unsupported specification version (only version `1` is
    /// supported).
    #[error("unsupported variant specification version {version}")]
    UnsupportedVersion {
        /// The unsupported version number from the metadata header.
        version: u8,
    },
    /// Variant primitive header declared an unknown primitive type ID.
    #[error("unknown variant primitive type id {type_id}")]
    UnknownPrimitiveType {
        /// The 6-bit primitive type ID from the value header.
        type_id: u8,
    },
    /// A Variant string or metadata dictionary key was not valid UTF-8.
    #[error("invalid UTF-8 in variant string")]
    InvalidUtf8,
    /// A Variant metadata or container offset table was out of bounds or non-monotonic.
    #[error("invalid variant offset table")]
    InvalidOffsets,
    /// An object field ID was out of bounds of the Variant metadata dictionary.
    #[error("variant field id {field_id} exceeds dictionary size {dict_size}")]
    FieldIdOutOfBounds {
        /// The out-of-bounds field ID.
        field_id: u32,
        /// Number of entries in the metadata dictionary.
        dict_size: u32,
    },
    /// A decimal scale exceeded the precision ceiling of its Variant decimal representation.
    #[error("invalid variant decimal scale {scale} (max {max_scale})")]
    InvalidDecimalScale {
        /// The invalid scale value.
        scale: u8,
        /// Maximum permitted scale for this decimal width.
        max_scale: u8,
    },
    /// Nested Variant objects/arrays exceeded [`crate::variant::VARIANT_DEPTH_MAX`].
    #[error("variant nesting depth exceeded limit {limit}")]
    DepthExceeded {
        /// Maximum permitted nesting depth.
        limit: u16,
    },
    /// A shredded Variant violated a shredding invariant (e.g., conflicting `value` and
    /// `typed_value`, duplicate object key, or unsupported shredded type).
    #[error("invalid shredded variant structure")]
    InvalidShredding,
}

const _: () = assert!(size_of::<VariantError>() <= 12);
