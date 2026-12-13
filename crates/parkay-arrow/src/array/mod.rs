//! Zero-copy Arrow array decoding, conversions, dictionary preservation, and nested
//! assembly.

pub(crate) mod assemble;
pub(crate) mod convert;
pub(crate) mod dict;
pub(crate) mod eval;
pub(crate) mod leaf;
