//! Parquet binary Variant v1 decoder, validator, and canonical encoder.
//!
//! Layer 1 module (`#![deny(unsafe_code)]`, imports Layer 0 `errors::VariantError` only).
//! Provides zero-copy views over Variant metadata dictionaries ([`VariantMetadata`]) and
//! values ([`Variant`], [`VariantValue`], [`VariantObject`], [`VariantArray`]), plus
//! [`OwnedVariant`] and [`VariantBuilder`] for canonical Variant serialization and
//! shredded-Variant reconstruction.

mod builder;
mod metadata;
mod value;

pub use crate::errors::VariantError;
pub use builder::{OwnedVariant, VariantBuilder};
pub use metadata::{EMPTY_VARIANT_METADATA, VARIANT_VERSION, VariantMetadata};
pub use value::{
    DECIMAL4_MAX_SCALE, DECIMAL8_MAX_SCALE, DECIMAL16_MAX_SCALE, VARIANT_DEPTH_MAX, Variant,
    VariantArray, VariantObject, VariantValue,
};
