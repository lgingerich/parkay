//! Decoding one `KeyValue` pair of a file's metadata.

use crate::errors::{FooterError, Structure};
use crate::metadata::types::KeyValue;
use crate::metadata::utils::{Seen, read_str};
use crate::thrift::{CompactReader, FieldType, decode_struct};

/// Decodes one `KeyValue`.
pub(in crate::metadata) fn key_value_decode<'a>(
    reader: &mut CompactReader<'a>,
) -> Result<KeyValue<'a>, FooterError> {
    const STRUCTURE: Structure = Structure::KeyValue;
    let mut pair = KeyValue {
        key: "",
        value: None,
    };
    let mut seen = Seen::new(STRUCTURE);
    decode_struct!(reader, seen, {
        1: FieldType::Binary => pair.key = read_str(reader, STRUCTURE, 1)?,
        2: FieldType::Binary => pair.value = Some(read_str(reader, STRUCTURE, 2)?),
    });
    seen.require(&[1])?;
    Ok(pair)
}
