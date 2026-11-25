//! Integration tests: Parkay through its public API alone, on files written by
//! arrow-rs and compared with what arrow-rs reads back.

#![expect(
    clippy::tests_outside_test_module,
    reason = "every module of an integration test crate is a test module"
)]

mod columns;
