//! Black-box integration tests for `parkay-arrow` comparing against `arrow-rs`'s
//! `parquet` crate as a differential oracle.

#![expect(
    clippy::tests_outside_test_module,
    reason = "every module of an integration test crate is a test module"
)]
#![expect(
    clippy::unwrap_used,
    reason = "mirrors clippy.toml allow-unwrap-in-tests for workspace member integration tests"
)]

#[cfg(feature = "async")]
mod async_reader;
mod dictionary;
#[cfg(feature = "encryption")]
mod encryption;
mod filter;
mod flat;
mod geospatial;
mod nested;
mod push;
mod schema;
mod support;
mod variant;
mod writer;
