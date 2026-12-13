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

mod columns;
mod metadata;
mod pruning;
mod raw_pages;
