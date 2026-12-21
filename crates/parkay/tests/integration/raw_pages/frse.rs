//! `FRSE` (`Encoding::Frse = 11`) `BYTE_ARRAY` raw-page integration tests:
//! required & nullable decoding across `Offsets32`, `Offsets64`, and `View` layouts,
//! UTF-8 validation, O(1) skipping, row-selection reads, compressed-domain predicate
//! pushdown (`encoded_pushdown(true)` vs `encoded_pushdown(false)`), error paths, and
//! feature-disabled unsupported-encoding behavior.

use parkay::errors::PageReadError;
#[cfg(feature = "frse")]
use parkay::read::column::BinaryLayout;
use parkay::read::column::{Codecs, ColumnOutput, ReadError, ReadOptions};
#[cfg(feature = "frse")]
use parkay::read::column::{RowSelection, RowSelectionMut};
#[cfg(feature = "frse")]
use parkay::read::pruning::{Predicate, Value};

#[cfg(feature = "frse")]
use super::support::TYPE_INT32;
use super::support::{
    CHUNK_OFFSET, CODEC_UNCOMPRESSED, ColumnSpec, TYPE_BYTE_ARRAY, v2_values_page, wrap_raw_chunk,
};

const ENCODING_FRSE: i32 = 11;

#[cfg(feature = "frse")]
fn encode_frse_block(values: &[&[u8]]) -> Vec<u8> {
    frse::FrseCodec::default()
        .encode(values)
        .expect("frse encode should succeed")
        .as_bytes()
        .to_vec()
}

#[cfg(feature = "frse")]
fn frse_v2_page(entry_count: i32, null_count: i32, def_levels: &[u8], payload: &[u8]) -> Vec<u8> {
    v2_values_page(entry_count, null_count, ENCODING_FRSE, def_levels, payload)
}

#[cfg(feature = "frse")]
fn encode_rle_def_levels_bool(validity: &[bool]) -> Vec<u8> {
    let mut out = Vec::new();
    let mut idx = 0;
    while idx < validity.len() {
        let group_end = (idx + 8).min(validity.len());
        let mut byte = 0_u8;
        for (bit, &v) in validity[idx..group_end].iter().enumerate() {
            if v {
                byte |= 1_u8 << bit;
            }
        }
        // Single 8-value bit-packed group: header = (1 << 1) | 1 = 3.
        out.push(3);
        out.push(byte);
        idx = group_end;
    }
    out
}

#[cfg(feature = "frse")]
fn read_all_offsets32(
    page_bytes: &[u8],
    row_count: u32,
    nullable: bool,
    validate_utf8: bool,
    batch_rows: u32,
) -> Result<(Vec<Option<Vec<u8>>>, u32), ReadError> {
    let spec = ColumnSpec::new(TYPE_BYTE_ARRAY)
        .nullable(nullable)
        .codec(CODEC_UNCOMPRESSED);
    let raw = wrap_raw_chunk(page_bytes, u64::from(row_count), spec);
    let opts = ReadOptions::new()
        .with_binary_layout(BinaryLayout::Offsets32)
        .with_validate_utf8(validate_utf8);
    let mut reader = raw.reader(opts);
    let mut codecs = Codecs::new();

    let mut values_buf = vec![0_u8; 256 * 1024];
    let mut offsets_buf = vec![0_u8; (row_count as usize + 1) * 4];
    let mut validity_buf = vec![0_u8; (row_count as usize).div_ceil(8)];
    let mut output = ColumnOutput::new(&mut values_buf).with_offsets(&mut offsets_buf);
    if nullable {
        output = output.with_validity(&mut validity_buf);
    }

    let mut done = 0_u32;
    while done < row_count {
        let ask = (row_count - done).min(batch_rows);
        let prog = reader.read(raw.bytes(), &mut codecs, &mut output, ask)?;
        let before = done;
        done = output.row_count();
        assert!(done > before || prog.stopped() == parkay::read::column::Stopped::ChunkEnd);
        if prog.stopped() == parkay::read::column::Stopped::ChunkEnd {
            break;
        }
    }
    let rows_read = output.row_count();
    let mut result = Vec::with_capacity(rows_read as usize);
    for i in 0..rows_read as usize {
        let valid = !nullable || ((validity_buf[i / 8] >> (i % 8)) & 1) != 0;
        if valid {
            let start =
                u32::from_le_bytes(offsets_buf[i * 4..(i + 1) * 4].try_into().unwrap()) as usize;
            let end = u32::from_le_bytes(offsets_buf[(i + 1) * 4..(i + 2) * 4].try_into().unwrap())
                as usize;
            result.push(Some(values_buf[start..end].to_vec()));
        } else {
            result.push(None);
        }
    }
    Ok((result, rows_read))
}

#[cfg(feature = "frse")]
fn read_all_views(
    page_bytes: &[u8],
    row_count: u32,
    nullable: bool,
    validate_utf8: bool,
    batch_rows: u32,
) -> Result<Vec<Option<Vec<u8>>>, ReadError> {
    let spec = ColumnSpec::new(TYPE_BYTE_ARRAY)
        .nullable(nullable)
        .codec(CODEC_UNCOMPRESSED);
    let raw = wrap_raw_chunk(page_bytes, u64::from(row_count), spec);
    let opts = ReadOptions::new()
        .with_binary_layout(BinaryLayout::View)
        .with_validate_utf8(validate_utf8);
    let mut reader = raw.reader(opts);
    let mut codecs = Codecs::new();

    let mut values_buf = vec![0_u8; 256 * 1024];
    let mut views_buf = vec![0_u8; row_count as usize * 16];
    let mut validity_buf = vec![0_u8; (row_count as usize).div_ceil(8)];
    let mut output = ColumnOutput::new(&mut values_buf).with_offsets(&mut views_buf);
    if nullable {
        output = output.with_validity(&mut validity_buf);
    }

    let mut done = 0_u32;
    while done < row_count {
        let ask = (row_count - done).min(batch_rows);
        let prog = reader.read(raw.bytes(), &mut codecs, &mut output, ask)?;
        done = output.row_count();
        if prog.stopped() == parkay::read::column::Stopped::ChunkEnd {
            break;
        }
    }
    assert_eq!(output.row_count(), row_count);

    let mut result = Vec::with_capacity(row_count as usize);
    for i in 0..row_count as usize {
        let valid = !nullable || ((validity_buf[i / 8] >> (i % 8)) & 1) != 0;
        if !valid {
            result.push(None);
            continue;
        }
        let view = &views_buf[i * 16..(i + 1) * 16];
        let len = u32::from_le_bytes(view[0..4].try_into().unwrap()) as usize;
        if len <= 12 {
            result.push(Some(view[4..4 + len].to_vec()));
        } else {
            let offset = u32::from_le_bytes(view[12..16].try_into().unwrap()) as usize;
            result.push(Some(values_buf[offset..offset + len].to_vec()));
        }
    }
    Ok(result)
}

#[cfg(feature = "frse")]
#[test]
fn frse_roundtrip_required_and_nullable_offsets_and_views() {
    // Mix of low-cardinality, shared-prefix URLs, short inline strings, and empty strings.
    let strings: Vec<String> = (0..120)
        .map(|i| match i % 5 {
            0 => String::new(),
            1 => format!("short-{i}"),
            2 => format!("https://shop.example.com/products/item-{i:06}"),
            3 => format!("https://shop.example.com/checkout/cart-{i:06}"),
            _ => format!("{i:08x}-7b4d-4e21-9a0c-5d8e{i:08x}"),
        })
        .collect();
    let slices: Vec<&[u8]> = strings.iter().map(String::as_bytes).collect();
    let payload = encode_frse_block(&slices);
    let page = frse_v2_page(120, 0, &[], &payload);

    let expected_req: Vec<Option<Vec<u8>>> = slices.iter().map(|s| Some(s.to_vec())).collect();

    for batch_rows in [1, 7, 32, 120] {
        let (got_off, n) = read_all_offsets32(&page, 120, false, true, batch_rows).unwrap();
        assert_eq!(n, 120);
        assert_eq!(got_off, expected_req, "offsets32 batch={batch_rows}");

        let got_view = read_all_views(&page, 120, false, true, batch_rows).unwrap();
        assert_eq!(got_view, expected_req, "view batch={batch_rows}");
    }

    // Nullable page: 160 rows, 120 non-null, 40 null.
    let validity: Vec<bool> = (0..160).map(|i| i % 4 != 3).collect();
    let def_levels = encode_rle_def_levels_bool(&validity);
    let null_page = frse_v2_page(160, 40, &def_levels, &payload);

    let mut expected_null = Vec::with_capacity(160);
    let mut val_idx = 0;
    for &v in &validity {
        if v {
            expected_null.push(Some(slices[val_idx].to_vec()));
            val_idx += 1;
        } else {
            expected_null.push(None);
        }
    }

    for batch_rows in [5, 31, 160] {
        let (got_off, n) = read_all_offsets32(&null_page, 160, true, true, batch_rows).unwrap();
        assert_eq!(n, 160);
        assert_eq!(
            got_off, expected_null,
            "nullable offsets32 batch={batch_rows}"
        );

        let got_view = read_all_views(&null_page, 160, true, true, batch_rows).unwrap();
        assert_eq!(got_view, expected_null, "nullable view batch={batch_rows}");
    }
}

#[cfg(feature = "frse")]
#[test]
fn frse_binary_invalid_utf8_rejected_when_validating() {
    let values: Vec<&[u8]> = vec![b"valid-ascii", b"\xff\xfe\x00\x80", b"tail"];
    let payload = encode_frse_block(&values);
    let page = frse_v2_page(3, 0, &[], &payload);

    // Binary mode (validate_utf8 = false) succeeds.
    let (got, _) = read_all_offsets32(&page, 3, false, false, 3).unwrap();
    assert_eq!(
        got,
        vec![
            Some(b"valid-ascii".to_vec()),
            Some(b"\xff\xfe\x00\x80".to_vec()),
            Some(b"tail".to_vec()),
        ]
    );
    let got_view = read_all_views(&page, 3, false, false, 3).unwrap();
    assert_eq!(got_view, got);

    // Utf8 mode (validate_utf8 = true) rejects invalid UTF-8.
    let err = read_all_offsets32(&page, 3, false, true, 3).unwrap_err();
    assert!(matches!(
        err,
        ReadError::Page {
            offset: CHUNK_OFFSET,
            source: PageReadError::InvalidUtf8,
        }
    ));
    let err_view = read_all_views(&page, 3, false, true, 3).unwrap_err();
    assert!(matches!(
        err_view,
        ReadError::Page {
            offset: CHUNK_OFFSET,
            source: PageReadError::InvalidUtf8,
        }
    ));
}

#[cfg(feature = "frse")]
#[test]
fn frse_row_selection_skip_and_selective_read() {
    let strings: Vec<String> = (0..100)
        .map(|i| format!("https://example.org/item/{i:04}/payload"))
        .collect();
    let slices: Vec<&[u8]> = strings.iter().map(String::as_bytes).collect();
    let payload = encode_frse_block(&slices);
    let page = frse_v2_page(100, 0, &[], &payload);

    let spec = ColumnSpec::new(TYPE_BYTE_ARRAY).codec(CODEC_UNCOMPRESSED);
    let raw = wrap_raw_chunk(&page, 100, spec);
    let mut reader = raw.reader(
        ReadOptions::new()
            .with_binary_layout(BinaryLayout::View)
            .with_validate_utf8(true),
    );
    let mut codecs = Codecs::new();

    // Select rows where i % 7 == 0 (15 rows).
    let mut mask = vec![0_u8; 100_usize.div_ceil(8)];
    let mut expected = Vec::new();
    for (i, s) in slices.iter().enumerate() {
        if i % 7 == 0 {
            mask[i / 8] |= 1_u8 << (i % 8);
            expected.push(s.to_vec());
        }
    }
    let selection = RowSelection::new(&mask, 100).unwrap();
    let mut values_buf = vec![0_u8; 64 * 1024];
    let mut views_buf = vec![0_u8; expected.len() * 16];
    let mut output = ColumnOutput::new(&mut values_buf).with_offsets(&mut views_buf);
    let prog = reader
        .read_selected(raw.bytes(), &mut codecs, selection, &mut output)
        .unwrap();
    assert_eq!(prog.rows_consumed(), 100);
    assert_eq!(output.row_count(), expected.len() as u32);

    let mut actual = Vec::with_capacity(expected.len());
    for i in 0..expected.len() {
        let view = &views_buf[i * 16..(i + 1) * 16];
        let len = u32::from_le_bytes(view[0..4].try_into().unwrap()) as usize;
        let offset = u32::from_le_bytes(view[12..16].try_into().unwrap()) as usize;
        actual.push(values_buf[offset..offset + len].to_vec());
    }
    assert_eq!(actual, expected);
}

#[cfg(feature = "frse")]
fn assert_frse_pushdown_matches_materialized(
    page_bytes: &[u8],
    row_count: u32,
    nullable: bool,
    initial_mask: &[u8],
    predicates: &[Predicate<'_>],
) {
    let spec = ColumnSpec::new(TYPE_BYTE_ARRAY)
        .nullable(nullable)
        .codec(CODEC_UNCOMPRESSED);
    let raw = wrap_raw_chunk(page_bytes, u64::from(row_count), spec);
    let bytes = raw.bytes();
    let mut reader = raw.reader(ReadOptions::new().with_encoded_pushdown(true));
    let mut codecs = Codecs::new();

    for pred in predicates {
        let mut mask_on = initial_mask.to_vec();
        let mut mask_off = initial_mask.to_vec();
        let mut sel_on = RowSelectionMut::new(&mut mask_on, row_count).unwrap();
        let mut sel_off = RowSelectionMut::new(&mut mask_off, row_count).unwrap();

        reader.begin(
            &raw.chunk,
            &parkay::Limits::new(),
            ReadOptions::new().with_encoded_pushdown(true),
        );
        let prog_on = reader
            .filter(bytes, &mut codecs, pred, &mut sel_on)
            .unwrap();

        reader.begin(
            &raw.chunk,
            &parkay::Limits::new(),
            ReadOptions::new().with_encoded_pushdown(false),
        );
        let prog_off = reader
            .filter(bytes, &mut codecs, pred, &mut sel_off)
            .unwrap();

        assert_eq!(prog_on.rows_consumed(), row_count, "{pred:?}");
        assert_eq!(prog_off.rows_consumed(), row_count, "{pred:?}");
        assert_eq!(prog_on.rows_matched(), prog_off.rows_matched(), "{pred:?}");
        assert_eq!(mask_on, mask_off, "bitmask mismatch for {pred:?}");
    }
}

#[cfg(feature = "frse")]
#[test]
fn frse_encoded_pushdown_matches_materialized_all_predicates() {
    let urls: Vec<String> = (0..256)
        .map(|i| match i % 6 {
            0 => "https://shop.example.com/checkout/cart".to_owned(),
            1 => format!("https://shop.example.com/products/item-{i:04}"),
            2 => format!("https://NEWS.example.org/article/{i:04}/Google"),
            3 => format!("short-{i}"),
            4 => String::new(),
            _ => format!("https://cdn.example.net/assets/v2/file-{i:04}.js"),
        })
        .collect();
    let slices: Vec<&[u8]> = urls.iter().map(String::as_bytes).collect();
    let payload = encode_frse_block(&slices);

    let in_vals = [
        Value::ByteArray(b"https://shop.example.com/checkout/cart"),
        Value::ByteArray(b"short-3"),
        Value::ByteArray(b""),
        Value::ByteArray(b"nonexistent"),
    ];
    let in_ci_vals: [&[u8]; 2] = [b"SHORT-3", b"HTTPS://SHOP.EXAMPLE.COM/CHECKOUT/CART"];
    let predicates = [
        Predicate::Eq(Value::ByteArray(b"https://shop.example.com/checkout/cart")),
        Predicate::NotEq(Value::ByteArray(b"https://shop.example.com/checkout/cart")),
        Predicate::Lt(Value::ByteArray(b"https://shop.example.com/")),
        Predicate::LtEq(Value::ByteArray(b"https://shop.example.com/checkout/cart")),
        Predicate::Gt(Value::ByteArray(b"https://shop.example.com/")),
        Predicate::GtEq(Value::ByteArray(b"short-0")),
        Predicate::Between {
            low: Value::ByteArray(b"https://cdn.example.net/"),
            high: Value::ByteArray(b"https://shop.example.com/products/item-0100"),
        },
        Predicate::In(&in_vals),
        Predicate::IsNull,
        Predicate::IsNotNull,
        Predicate::StartsWith {
            prefix: b"https://shop.example.com/",
            ignore_ascii_case: false,
        },
        Predicate::StartsWith {
            prefix: b"https://news.example.org/",
            ignore_ascii_case: true,
        },
        Predicate::EndsWith {
            suffix: b".js",
            ignore_ascii_case: false,
        },
        Predicate::EndsWith {
            suffix: b"/google",
            ignore_ascii_case: true,
        },
        Predicate::Contains {
            needle: b"products/item-",
            ignore_ascii_case: false,
        },
        Predicate::Contains {
            needle: b"google",
            ignore_ascii_case: true,
        },
        Predicate::Like {
            pattern: b"https://%.example.%/item-____",
            ignore_ascii_case: false,
        },
        Predicate::Like {
            pattern: b"%NEWS%google%",
            ignore_ascii_case: true,
        },
        Predicate::EqIgnoreAsciiCase(b"SHORT-3"),
        Predicate::NotEqIgnoreAsciiCase(b"SHORT-3"),
        Predicate::InIgnoreAsciiCase(&in_ci_vals),
    ];

    // 1. Required page, all-selected initial mask.
    let req_page = frse_v2_page(256, 0, &[], &payload);
    let all_ones = vec![0xFF_u8; 256_usize.div_ceil(8)];
    assert_frse_pushdown_matches_materialized(&req_page, 256, false, &all_ones, &predicates);

    // 2. Required page, sparse pre-filtered initial mask (exercises selection-mask pushdown).
    let mut sparse = vec![0_u8; 256_usize.div_ceil(8)];
    for i in 0..256 {
        if i % 3 == 0 || i % 11 == 0 {
            sparse[i / 8] |= 1_u8 << (i % 8);
        }
    }
    assert_frse_pushdown_matches_materialized(&req_page, 256, false, &sparse, &predicates);

    // 3. Nullable page (320 rows: 256 non-null + 64 null), both all-ones and sparse masks.
    let validity: Vec<bool> = (0..320).map(|i| i % 5 != 4).collect();
    let def_levels = encode_rle_def_levels_bool(&validity);
    let null_page = frse_v2_page(320, 64, &def_levels, &payload);
    let all_ones_null = vec![0xFF_u8; 320_usize.div_ceil(8)];
    assert_frse_pushdown_matches_materialized(&null_page, 320, true, &all_ones_null, &predicates);

    let mut sparse_null = vec![0_u8; 320_usize.div_ceil(8)];
    for i in 0..320 {
        if i % 4 == 0 || i % 7 == 0 {
            sparse_null[i / 8] |= 1_u8 << (i % 8);
        }
    }
    assert_frse_pushdown_matches_materialized(&null_page, 320, true, &sparse_null, &predicates);
}

#[cfg(feature = "frse")]
#[test]
fn frse_rejects_corrupt_and_non_byte_array_pages() {
    // Corrupt FRSE payload.
    let bad_page = frse_v2_page(4, 0, &[], b"not-a-valid-frse-block");
    let err = read_all_offsets32(&bad_page, 4, false, false, 4).unwrap_err();
    assert!(matches!(
        err,
        ReadError::Page {
            offset: CHUNK_OFFSET,
            source: PageReadError::Frse(_),
        }
    ));

    // Row count mismatch (header says 3 values, page says 4).
    let payload = encode_frse_block(&[b"a", b"b", b"c"]);
    let mismatch_page = frse_v2_page(4, 0, &[], &payload);
    let mismatch_err = read_all_offsets32(&mismatch_page, 4, false, false, 4).unwrap_err();
    assert!(matches!(
        mismatch_err,
        ReadError::Page {
            offset: CHUNK_OFFSET,
            source: PageReadError::Frse(parkay::errors::FrseError::ValueCount {
                value_count: 3,
                read: 4,
            }),
        }
    ));

    // FRSE on INT32 is disallowed (`EncodingNotAllowed`).
    let int_page = frse_v2_page(3, 0, &[], &payload);
    let spec = ColumnSpec::new(TYPE_INT32).codec(CODEC_UNCOMPRESSED);
    let raw = wrap_raw_chunk(&int_page, 3, spec);
    let mut reader = raw.reader(ReadOptions::new());
    let mut codecs = Codecs::new();
    let mut buf = vec![0_u8; 16];
    let mut output = ColumnOutput::new(&mut buf);
    let int_err = reader
        .read(raw.bytes(), &mut codecs, &mut output, 3)
        .unwrap_err();
    assert!(matches!(
        int_err,
        ReadError::Page {
            offset: CHUNK_OFFSET,
            source: PageReadError::EncodingNotAllowed {
                encoding: parkay::types::Encoding::Frse,
            },
        }
    ));

    // FRSE block with internal FRSE nulls is rejected (Parquet encodes nulls in
    // definition levels, never inside the FRSE values payload).
    let nullable_frse = frse::FrseCodec::default()
        .encode_with(
            frse::EncodeInput::slices(&[b"a".as_slice(), b"", b"c"]).with_validity(&[0b101]),
        )
        .expect("nullable frse encode")
        .as_bytes()
        .to_vec();
    let internal_null_page = frse_v2_page(3, 0, &[], &nullable_frse);
    let null_err = read_all_offsets32(&internal_null_page, 3, false, false, 3).unwrap_err();
    assert!(matches!(
        null_err,
        ReadError::Page {
            offset: CHUNK_OFFSET,
            source: PageReadError::Frse(parkay::errors::FrseError::CorruptBlock),
        }
    ));
}

#[cfg(feature = "frse")]
#[test]
fn frse_multi_page_unaligned_selection_pushdown_matches_materialized() {
    // Page 0 has 100 rows (100 % 8 == 4), so Page 1 starts at an unaligned bit offset
    // (bit_offset = 100) in the chunk selection bitmap. Page 1 has 100 rows (> 60),
    // exercising full 64-bit word reads across unaligned byte boundaries.
    let page0_strings: Vec<String> = (0..100).map(|i| format!("row-{i:04}")).collect();
    let page1_strings: Vec<String> = (100..200)
        .map(|i| {
            if i % 2 == 0 {
                "target-match".to_owned()
            } else {
                format!("row-{i:04}")
            }
        })
        .collect();
    let p0_slices: Vec<&[u8]> = page0_strings.iter().map(String::as_bytes).collect();
    let p1_slices: Vec<&[u8]> = page1_strings.iter().map(String::as_bytes).collect();
    let p0 = frse_v2_page(100, 0, &[], &encode_frse_block(&p0_slices));
    let p1 = frse_v2_page(100, 0, &[], &encode_frse_block(&p1_slices));
    let mut chunk_pages = Vec::with_capacity(p0.len() + p1.len());
    chunk_pages.extend_from_slice(&p0);
    chunk_pages.extend_from_slice(&p1);

    let all_ones = vec![0xFF_u8; 200_usize.div_ceil(8)];
    let predicates = [
        Predicate::Eq(Value::ByteArray(b"target-match")),
        Predicate::StartsWith {
            prefix: b"target-",
            ignore_ascii_case: false,
        },
    ];
    assert_frse_pushdown_matches_materialized(&chunk_pages, 200, false, &all_ones, &predicates);
}

#[cfg(feature = "frse")]
#[test]
fn frse_like_utf8_continuation_after_wildcard_matches_materialized() {
    // Parkay's LIKE advances `%` on UTF-8 char boundaries (`b"\xC2\x80" LIKE b"%\x80"` is
    // false), so FRSE pushdown must fall back to materialized evaluation for patterns
    // where `%` is followed by a UTF-8 continuation byte (`0x80..=0xBF`).
    let values: Vec<&[u8]> = vec![b"\xC2\x80", b"prefix\xC2\x80", b"\x80", b"ascii"];
    let payload = encode_frse_block(&values);
    let page = frse_v2_page(4, 0, &[], &payload);
    let all_ones = [0x0F_u8];
    let predicates = [
        Predicate::Like {
            pattern: b"%\x80",
            ignore_ascii_case: false,
        },
        Predicate::Like {
            pattern: b"%\x80",
            ignore_ascii_case: true,
        },
        Predicate::Like {
            pattern: b"%%\x80%",
            ignore_ascii_case: false,
        },
    ];
    assert_frse_pushdown_matches_materialized(&page, 4, false, &all_ones, &predicates);
}

#[cfg(feature = "frse")]
#[test]
fn frse_nullable_large_in_list_matches_materialized() {
    // > 16 IN needles across a multi-block nullable page (> 1,024 rows) exercises the
    // page-hoisted IN needle buffer across multiple nullable blocks.
    let strings: Vec<String> = (0..1_200).map(|i| format!("key-{:03}", i % 40)).collect();
    let slices: Vec<&[u8]> = strings.iter().map(String::as_bytes).collect();
    let payload = encode_frse_block(&slices);

    let row_count = 1_500_u32;
    let validity: Vec<bool> = (0..row_count).map(|i| i % 5 != 0).collect();
    assert_eq!(validity.iter().filter(|&&v| v).count(), 1_200);
    let def_levels = encode_rle_def_levels_bool(&validity);
    let null_page = frse_v2_page(1_500, 300, &def_levels, &payload);

    let needle_strings: Vec<String> = (0..24).map(|i| format!("key-{i:03}")).collect();
    let in_vals: Vec<Value<'_>> = needle_strings
        .iter()
        .map(|s| Value::ByteArray(s.as_bytes()))
        .collect();
    let all_ones = vec![0xFF_u8; (row_count as usize).div_ceil(8)];
    let predicates = [Predicate::In(&in_vals)];
    assert_frse_pushdown_matches_materialized(&null_page, row_count, true, &all_ones, &predicates);
}

#[cfg(not(feature = "frse"))]
#[test]
fn frse_returns_unsupported_without_feature() {
    let page = v2_values_page(2, 0, ENCODING_FRSE, &[], b"dummy");
    let spec = ColumnSpec::new(TYPE_BYTE_ARRAY).codec(CODEC_UNCOMPRESSED);
    let raw = wrap_raw_chunk(&page, 2, spec);
    let mut reader = raw.reader(ReadOptions::new());
    let mut codecs = Codecs::new();
    let mut values_buf = vec![0_u8; 64];
    let mut offsets_buf = vec![0_u8; 16];
    let mut output = ColumnOutput::new(&mut values_buf).with_offsets(&mut offsets_buf);
    let err = reader
        .read(raw.bytes(), &mut codecs, &mut output, 2)
        .unwrap_err();
    assert!(matches!(
        err,
        ReadError::Page {
            offset: CHUNK_OFFSET,
            source: PageReadError::Unsupported(parkay::errors::ColumnUnsupported::Encoding(
                parkay::types::Encoding::Frse,
            )),
        }
    ));
}
