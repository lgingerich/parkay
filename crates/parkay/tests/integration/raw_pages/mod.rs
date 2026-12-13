//! Hand-built raw-page integration tests: minimal Parquet files wrapping custom page
//! headers and encoding streams, exercised through Parkay's public API.

mod alp;
mod bit_packed_levels;
mod boolean;
mod byte_stream_split;
mod delta_binary_packed;
mod delta_byte_array;
mod delta_length_byte_array;
mod framing;
mod repetition;
mod rle_boolean;
mod support;
