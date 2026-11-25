//! The decoders of page framing: functions from a page header's Thrift bytes to
//! values, one file for each top-level structure of `format/parquet.thrift`.

pub(crate) mod page_header;
