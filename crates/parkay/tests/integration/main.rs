//! Integration tests: Parkay through its public API alone, on files written by
//! arrow-rs and compared with what arrow-rs reads back, plus hand-built raw-page suites.

#![expect(
    clippy::tests_outside_test_module,
    reason = "every module of an integration test crate is a test module"
)]
#![expect(
    clippy::unwrap_used,
    clippy::expect_used,
    reason = "mirrors clippy.toml allow-{unwrap,expect}-in-tests for workspace member integration tests"
)]

use std::path::Path;

mod columns;
mod metadata;
mod pruning;
mod raw_pages;
mod variant;
mod writer;

/// Loads a fixture file from the pinned `testdata/parquet-testing/data/` submodule.
pub(crate) fn parquet_testing_file(name: &str) -> Vec<u8> {
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../testdata/parquet-testing/data")
        .join(name);
    std::fs::read(&path)
        .unwrap_or_else(|error| panic!("failed to read {}: {error}", path.display()))
}
