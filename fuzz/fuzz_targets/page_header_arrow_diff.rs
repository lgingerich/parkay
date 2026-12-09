//! Parkay's page-header decoder and framing checks against arrow-rs's
//! `SerializedPageReader`: never panics on arbitrary bytes, incremental prefixes return
//! `Ok(None)`, and when both accept a page header they agree on its kind, header size,
//! counts, encodings, and flags.

#![no_main]

mod common;

use std::sync::{Arc, OnceLock};

use bytes::Bytes;
use libfuzzer_sys::fuzz_target;
use parkay::Limits;
use parkay::metadata::Encoding;
use parkay::page::{PageHeader, PageKind, page_frame, page_header_decode};
use parkay::thrift::{CompactReader, ElementType};
use parquet::basic::{Compression, Encoding as ArrowEncoding, Type as ArrowType};
use parquet::column::page::{Page, PageReader};
use parquet::file::metadata::ColumnChunkMetaData;
use parquet::file::properties::ReaderProperties;
use parquet::file::serialized_reader::SerializedPageReader;
use parquet::schema::types::{ColumnDescriptor, ColumnPath, Type as ArrowSchemaType};

/// Maximum synthetic page body materialized when comparing against arrow-rs.
const MAX_PAYLOAD_COMPARE: u32 = 4096;

#[expect(
    deprecated,
    reason = "PLAIN_DICTIONARY is deprecated in arrow-rs but valid in Parquet v1 pages"
)]
const fn arrow_encoding(encoding: Encoding) -> ArrowEncoding {
    match encoding {
        Encoding::Plain => ArrowEncoding::PLAIN,
        Encoding::PlainDictionary => ArrowEncoding::PLAIN_DICTIONARY,
        Encoding::Rle => ArrowEncoding::RLE,
        Encoding::BitPacked => ArrowEncoding::BIT_PACKED,
        Encoding::DeltaBinaryPacked => ArrowEncoding::DELTA_BINARY_PACKED,
        Encoding::DeltaLengthByteArray => ArrowEncoding::DELTA_LENGTH_BYTE_ARRAY,
        Encoding::DeltaByteArray => ArrowEncoding::DELTA_BYTE_ARRAY,
        Encoding::RleDictionary => ArrowEncoding::RLE_DICTIONARY,
        Encoding::ByteStreamSplit => ArrowEncoding::BYTE_STREAM_SPLIT,
        Encoding::Alp => ArrowEncoding::ALP,
        _ => unreachable!("unhandled Encoding"),
    }
}

fn dummy_column_descr() -> Arc<ColumnDescriptor> {
    static DESCR: OnceLock<Arc<ColumnDescriptor>> = OnceLock::new();
    Arc::clone(DESCR.get_or_init(|| {
        let primitive = Arc::new(
            ArrowSchemaType::primitive_type_builder("a", ArrowType::INT32)
                .build()
                .expect("valid primitive schema"),
        );
        Arc::new(ColumnDescriptor::new(
            primitive,
            0,
            0,
            ColumnPath::new(vec!["a".to_owned()]),
        ))
    }))
}

fn arrow_reader_props() -> Arc<ReaderProperties> {
    static PROPS: OnceLock<Arc<ReaderProperties>> = OnceLock::new();
    Arc::clone(PROPS.get_or_init(|| {
        Arc::new(
            ReaderProperties::builder()
                .set_read_page_statistics(false)
                .build(),
        )
    }))
}

fn check_framing_invariants(data: &[u8], header: PageHeader, header_size: u32) {
    let header_len = header_size as usize;
    assert!(header_len <= data.len());
    let full_chunk = u64::from(header_size) + u64::from(header.compressed_size);
    let limits = Limits::new();

    let Ok(frame) = page_frame(data, full_chunk, &limits) else {
        return;
    };
    let frame = frame.expect("complete header bytes were supplied");
    assert_eq!(frame.header, header);
    assert_eq!(frame.header_size, header_size);

    // Every strict prefix of a valid header when more chunk bytes remain must ask for
    // more bytes (`Ok(None)`) rather than mis-decoding or erroring.
    for cut in [0, header_len / 2, header_len.saturating_sub(1)] {
        if cut < header_len {
            assert_eq!(
                page_frame(&data[..cut], full_chunk, &limits),
                Ok(None),
                "truncated header prefix of {cut}/{header_len} bytes must return Ok(None)"
            );
        }
    }
}

fn compare_with_arrow(data: &[u8], header: PageHeader, header_size: u32) {
    let header_len = header_size as usize;
    let payload_len = header.compressed_size as usize;
    let mut buf = Vec::with_capacity(header_len + payload_len);
    buf.extend_from_slice(&data[..header_len]);
    // Use existing trailing bytes if present (preserves real CRC-checked seeds); pad
    // with a deterministic non-zero sentinel pattern otherwise so any header-size
    // disagreement shifts the payload arrow-rs reads.
    let trailing = &data[header_len..];
    let copied = trailing.len().min(payload_len);
    buf.extend_from_slice(&trailing[..copied]);
    for i in copied..payload_len {
        #[expect(
            clippy::cast_possible_truncation,
            reason = "deterministic byte sentinel pattern"
        )]
        let byte = (i as u8).wrapping_mul(37).wrapping_add(1);
        buf.push(byte);
    }

    let expected_payload = &buf[header_len..];
    let total_rows = match header.kind {
        PageKind::Data(dp) => usize::try_from(dp.value_count.max(1)).unwrap_or(1),
        PageKind::DataV2(v2) => usize::try_from(v2.value_count.max(1)).unwrap_or(1),
        PageKind::Dictionary(_) | PageKind::Index => 1,
    };

    let Ok(chunk_meta) = ColumnChunkMetaData::builder(dummy_column_descr())
        .set_compression(Compression::UNCOMPRESSED)
        .set_data_page_offset(0)
        .set_total_compressed_size(i64::try_from(buf.len()).unwrap_or(i64::MAX))
        .set_total_uncompressed_size(i64::try_from(buf.len()).unwrap_or(i64::MAX))
        .set_num_values(i64::try_from(total_rows).unwrap_or(i64::MAX))
        .build()
    else {
        return;
    };

    let Ok(mut page_reader) = SerializedPageReader::new_with_properties(
        Arc::new(Bytes::from(buf.clone())),
        &chunk_meta,
        total_rows,
        None,
        arrow_reader_props(),
    ) else {
        return;
    };

    let Ok(next) = page_reader.get_next_page() else {
        return;
    };

    assert_page_matches(header.kind, next, expected_payload);
}

fn assert_page_matches(kind: PageKind, next: Option<Page>, expected_payload: &[u8]) {
    match (kind, next) {
        (PageKind::Index, None) => {}
        (
            PageKind::Data(dp),
            Some(Page::DataPage {
                buf: arrow_buf,
                num_values,
                encoding,
                def_level_encoding,
                rep_level_encoding,
                ..
            }),
        ) => {
            assert_eq!(arrow_buf.as_ref(), expected_payload);
            assert_eq!(num_values, dp.value_count);
            assert_eq!(encoding, arrow_encoding(dp.encoding));
            assert_eq!(
                def_level_encoding,
                arrow_encoding(dp.definition_level_encoding)
            );
            assert_eq!(
                rep_level_encoding,
                arrow_encoding(dp.repetition_level_encoding)
            );
        }
        (
            PageKind::DataV2(v2),
            Some(Page::DataPageV2 {
                buf: arrow_buf,
                num_values,
                encoding,
                num_nulls,
                num_rows,
                def_levels_byte_len,
                rep_levels_byte_len,
                is_compressed,
                ..
            }),
        ) => {
            assert_eq!(arrow_buf.as_ref(), expected_payload);
            assert_eq!(num_values, v2.value_count);
            assert_eq!(num_nulls, v2.null_count);
            assert_eq!(num_rows, v2.row_count);
            assert_eq!(encoding, arrow_encoding(v2.encoding));
            assert_eq!(def_levels_byte_len, v2.definition_levels_size);
            assert_eq!(rep_levels_byte_len, v2.repetition_levels_size);
            assert_eq!(is_compressed, v2.is_compressed);
        }
        (
            PageKind::Dictionary(dict),
            Some(Page::DictionaryPage {
                buf: arrow_buf,
                num_values,
                encoding,
                ..
            }),
        ) => {
            assert_eq!(arrow_buf.as_ref(), expected_payload);
            assert_eq!(num_values, dict.value_count);
            assert_eq!(encoding, arrow_encoding(dict.encoding));
        }
        (kind, arrow_page) => {
            panic!("page kind mismatch: parkay={kind:?}, arrow-rs={arrow_page:?}");
        }
    }
}

fuzz_target!(|data: &[u8]| {
    // Always exercise both entry points on arbitrary bytes (must never panic).
    let limits = Limits::new().with_page_size_max(1024 * 1024);
    let _ = page_frame(data, data.len() as u64, &limits);
    let Ok((header, header_size)) = page_header_decode(data) else {
        return;
    };

    check_framing_invariants(data, header, header_size);

    // Only compare with arrow-rs where both parsers enforce the same Thrift rules
    // (ascending field ids, schema wire types, no bool lists/maps, uncompressed payload
    // small enough to materialize quickly).
    if header.compressed_size > MAX_PAYLOAD_COMPARE
        || header.uncompressed_size != header.compressed_size
    {
        return;
    }
    if !common::arrow_comparable(data, ElementType::Struct)
        || !common::fields_ascend(data, ElementType::Struct)
        || !common::shapes::fields_typed(data, common::shapes::PAGE_HEADER)
        || common::walk(&mut CompactReader::new(data, 0), ElementType::Struct, 0).is_none()
    {
        return;
    }
    // arrow-rs 60.2 adds a V2 page's two level sizes as `i32` before checking them
    // (`serialized_reader.rs`, `decode_page`), which overflows, and panics with overflow
    // checks on, when their sum passes `i32::MAX`. Parkay adds them checked and rejects
    // such a page, so there is nothing to compare.
    if let PageKind::DataV2(page) = header.kind
        && u64::from(page.definition_levels_size) + u64::from(page.repetition_levels_size)
            > u64::from(i32::MAX.unsigned_abs())
    {
        return;
    }

    compare_with_arrow(data, header, header_size);
});
