//! Zero-copy Apache Arrow adapter for [`parkay`].
//!
//! `parkay-arrow` builds Apache Arrow [`RecordBatch`](arrow_array::RecordBatch) values
//! directly on top of [`parkay`]'s sans-I/O column reader without copying decoded value,
//! offset, view, or validity buffers.

#![warn(
    missing_debug_implementations,
    missing_docs,
    unnameable_types,
    unreachable_pub,
    clippy::cognitive_complexity,
    clippy::print_stderr,
    clippy::print_stdout
)]

pub mod error;
#[cfg_attr(
    not(test),
    expect(
        dead_code,
        reason = "wired into array decoding and assembly in Increments 3.3-3.5"
    )
)]
pub(crate) mod unchecked;

pub use error::ArrowError;

// Keep public types Send + Sync so callers can move readers/errors freely across threads.
const _: () = {
    const fn movable_and_shareable<T: Send + Sync>() {}
    movable_and_shareable::<ArrowError>();
};
