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

#[cfg(feature = "frse")]
fn read_views_with_sink(
    page_bytes: &[u8],
    row_count: u32,
    nullable: bool,
    validate_utf8: bool,
    batch_rows: u32,
    selection: Option<&[u8]>,
) -> Result<Vec<Option<Vec<u8>>>, ReadError> {
    use parkay::read::column::{OutputState, Stopped, ViewBuffer};

    let spec = ColumnSpec::new(TYPE_BYTE_ARRAY)
        .nullable(nullable)
        .codec(CODEC_UNCOMPRESSED);
    let raw = wrap_raw_chunk(page_bytes, u64::from(row_count), spec);
    let opts = ReadOptions::new()
        .with_binary_layout(BinaryLayout::View)
        .with_validate_utf8(validate_utf8);
    let mut reader = raw.reader(opts);
    let mut codecs = Codecs::new();

    let mut values_buf = vec![0_u8; 64];
    let mut views_buf = vec![0_u8; row_count as usize * 16];
    let mut validity_buf = vec![0_u8; (row_count as usize).div_ceil(8)];
    let mut view_page_bufs: Vec<ViewBuffer> = Vec::new();
    let mut state = OutputState::default();

    if let Some(mask) = selection {
        let sel = RowSelection::new(mask, row_count).unwrap();
        let mut consumed = 0_u32;
        while consumed < row_count {
            let step_rows = (row_count - consumed).min(batch_rows);
            let sub = sel.slice(consumed, step_rows).unwrap();
            let mut out = ColumnOutput::new(&mut values_buf)
                .with_views(&mut views_buf)
                .with_view_buffer_index(0)
                .with_view_page_buffers(&mut view_page_bufs, 1)
                .with_state(state);
            if nullable {
                out = out.with_validity(&mut validity_buf);
            }
            let prog = reader.read_selected(raw.bytes(), &mut codecs, sub, &mut out)?;
            state = out.state();
            consumed += prog.rows_consumed();
            if prog.stopped() == Some(Stopped::ChunkEnd) {
                break;
            }
            assert!(
                prog.stopped().is_none(),
                "unexpected stop: {:?}",
                prog.stopped()
            );
        }
    } else {
        let mut done = 0_u32;
        while done < row_count {
            let ask = (row_count - done).min(batch_rows);
            let mut out = ColumnOutput::new(&mut values_buf)
                .with_views(&mut views_buf)
                .with_view_buffer_index(0)
                .with_view_page_buffers(&mut view_page_bufs, 1)
                .with_state(state);
            if nullable {
                out = out.with_validity(&mut validity_buf);
            }
            let prog = reader.read(raw.bytes(), &mut codecs, &mut out, ask)?;
            state = out.state();
            done = state.row_count();
            if prog.stopped() == Stopped::ChunkEnd {
                break;
            }
            assert_eq!(prog.stopped(), Stopped::Done);
        }
    }

    let rows_out = state.row_count() as usize;
    let mut result = Vec::with_capacity(rows_out);
    for i in 0..rows_out {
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
            let buf_idx = u32::from_le_bytes(view[8..12].try_into().unwrap()) as usize;
            let off = u32::from_le_bytes(view[12..16].try_into().unwrap()) as usize;
            let slice = if buf_idx == 0 {
                &values_buf[off..off + len]
            } else {
                let vb = &view_page_bufs[buf_idx - 1];
                &vb.as_slice_in(raw.bytes()).unwrap()[off..off + len]
            };
            result.push(Some(slice.to_vec()));
        }
    }
    Ok(result)
}

#[cfg(feature = "frse")]
#[test]
fn frse_whole_dict_multi_batch_and_multi_page_cache_invalidation() {
    // Page 0: WholeDictionary with 512 rows and 32 distinct values (mix of inline <=12B
    // and out-of-line >12B strings, including multi-byte UTF-8).
    let p0_vals: Vec<String> = (0..512)
        .map(|i| match i % 4 {
            0 => String::new(),
            1 => format!("k_{:02}", i % 16),
            2 => format!("https://example.com/item/{:03}/detail", i % 16),
            _ => format!("café_naïve_résumé_{:02}", i % 16),
        })
        .collect();
    let p0_refs: Vec<&[u8]> = p0_vals.iter().map(String::as_bytes).collect();
    let p0_payload = encode_frse_block(&p0_refs);
    let p0 = frse_v2_page(512, 0, &[], &p0_payload);

    // Page 1: different WholeDictionary values so any stale cache from Page 0 is caught.
    let p1_vals: Vec<String> = (0..256)
        .map(|i| format!("page1_distinct_value_number_{:03}", i % 20))
        .collect();
    let p1_refs: Vec<&[u8]> = p1_vals.iter().map(String::as_bytes).collect();
    let p1_payload = encode_frse_block(&p1_refs);
    let p1 = frse_v2_page(256, 0, &[], &p1_payload);

    let mut chunk_bytes = Vec::new();
    chunk_bytes.extend_from_slice(&p0);
    chunk_bytes.extend_from_slice(&p1);

    let expected: Vec<Option<Vec<u8>>> = p0_vals
        .iter()
        .chain(p1_vals.iter())
        .map(|s| Some(s.as_bytes().to_vec()))
        .collect();

    // Read in 100-row batches across both pages with View + ViewPageSink and UTF-8 check.
    let got_views = read_views_with_sink(&chunk_bytes, 768, false, true, 100, None).unwrap();
    assert_eq!(got_views, expected);

    // Also verify Offsets32 multi-batch cached WholeDict gather.
    let (got_off, read_count) = read_all_offsets32(&chunk_bytes, 768, false, true, 100).unwrap();
    assert_eq!(read_count, 768);
    assert_eq!(got_off, expected);

    // Multi-page invalid UTF-8 on Page 1 after valid Page 0 must still fail validation.
    let bad_p1_refs: Vec<&[u8]> = (0..128)
        .map(|i| {
            if i % 8 == 0 {
                b"valid_ascii_long_string_value".as_slice()
            } else {
                b"bad_utf8_long_string_\xFF\xFE_tail".as_slice()
            }
        })
        .collect();
    let bad_p1_payload = encode_frse_block(&bad_p1_refs);
    let bad_p1 = frse_v2_page(128, 0, &[], &bad_p1_payload);
    let mut bad_chunk = Vec::new();
    bad_chunk.extend_from_slice(&p0);
    bad_chunk.extend_from_slice(&bad_p1);
    let err = read_views_with_sink(&bad_chunk, 640, false, true, 100, None).unwrap_err();
    assert!(matches!(
        err,
        ReadError::Page {
            source: PageReadError::InvalidUtf8,
            ..
        }
    ));
}

#[cfg(feature = "frse")]
fn build_three_page_nullable_frse_chunk() -> (Vec<u8>, Vec<Option<Vec<u8>>>) {
    let mut all_expected: Vec<Option<Vec<u8>>> = Vec::new();
    let mut chunk_bytes = Vec::new();

    // Page 0 (Framed long + inline strings + ~25% nulls)
    {
        let mut validity = Vec::with_capacity(300);
        let mut dense = Vec::new();
        let mut nulls = 0_i32;
        for i in 0..300_usize {
            if i % 4 == 0 {
                validity.push(false);
                nulls += 1;
                all_expected.push(None);
            } else {
                validity.push(true);
                let s = if i % 3 == 0 {
                    format!("s_{i}")
                } else {
                    format!(
                        "2026-12-20T12:00:{:02}Z INFO service=cart msg=framed_payload_{i}",
                        i % 60
                    )
                };
                all_expected.push(Some(s.as_bytes().to_vec()));
                dense.push(s);
            }
        }
        let refs: Vec<&[u8]> = dense.iter().map(String::as_bytes).collect();
        let payload = encode_frse_block(&refs);
        let defs = encode_rle_def_levels_bool(&validity);
        chunk_bytes.extend_from_slice(&frse_v2_page(300, nulls, &defs, &payload));
    }

    // Page 1 (unselected middle page)
    {
        let validity = vec![true; 200];
        let vals: Vec<String> = (0..200).map(|i| format!("skipped_page1_{i}")).collect();
        for s in &vals {
            all_expected.push(Some(s.as_bytes().to_vec()));
        }
        let refs: Vec<&[u8]> = vals.iter().map(String::as_bytes).collect();
        let payload = encode_frse_block(&refs);
        let defs = encode_rle_def_levels_bool(&validity);
        chunk_bytes.extend_from_slice(&frse_v2_page(200, 0, &defs, &payload));
    }

    // Page 2 (WholeDict + ~20% nulls)
    {
        let mut validity = Vec::with_capacity(300);
        let mut dense = Vec::new();
        let mut nulls = 0_i32;
        for i in 0..300_usize {
            if i % 5 == 0 {
                validity.push(false);
                nulls += 1;
                all_expected.push(None);
            } else {
                validity.push(true);
                let s = format!("https://shop.example.com/category/{:02}", i % 12);
                all_expected.push(Some(s.as_bytes().to_vec()));
                dense.push(s);
            }
        }
        let refs: Vec<&[u8]> = dense.iter().map(String::as_bytes).collect();
        let payload = encode_frse_block(&refs);
        let defs = encode_rle_def_levels_bool(&validity);
        chunk_bytes.extend_from_slice(&frse_v2_page(300, nulls, &defs, &payload));
    }

    (chunk_bytes, all_expected)
}

#[cfg(feature = "frse")]
#[test]
fn frse_masked_selection_required_nullable_and_output_full_retry() {
    use parkay::read::column::{OutputBuffer, OutputState, Stopped};

    let (chunk_bytes, all_expected) = build_three_page_nullable_frse_chunk();

    let total_rows = 800_u32;
    // Select ~5% scattered rows in Page 0 and Page 2 (including both null and non-null rows),
    // and ZERO rows in Page 1.
    let mut mask = vec![0_u8; (total_rows as usize).div_ceil(8)];
    let mut expected_sel = Vec::new();
    for i in 0..total_rows as usize {
        let pick = (i < 300 && (i % 19 == 0 || i == 4)) || (i >= 500 && (i % 17 == 0 || i == 505));
        if pick {
            mask[i / 8] |= 1_u8 << (i % 8);
            expected_sel.push(all_expected[i].clone());
        }
    }

    // 1. View + ViewPageSink (both whole-chunk and multi-batch 128-row windows).
    let got_view_all = read_views_with_sink(
        &chunk_bytes,
        total_rows,
        true,
        true,
        total_rows,
        Some(&mask),
    )
    .unwrap();
    assert_eq!(got_view_all, expected_sel);

    let got_view_batched =
        read_views_with_sink(&chunk_bytes, total_rows, true, true, 128, Some(&mask)).unwrap();
    assert_eq!(got_view_batched, expected_sel);

    // 2. Offsets32 with a tiny initial values buffer (32 bytes) to exercise OutputFull
    //    rollback and retry on masked FRSE selection.
    let spec = ColumnSpec::new(TYPE_BYTE_ARRAY)
        .nullable(true)
        .codec(CODEC_UNCOMPRESSED);
    let raw = wrap_raw_chunk(&chunk_bytes, u64::from(total_rows), spec);
    let opts = ReadOptions::new()
        .with_binary_layout(BinaryLayout::Offsets32)
        .with_validate_utf8(true);
    let mut reader = raw.reader(opts);
    let mut codecs = Codecs::new();
    let sel = RowSelection::new(&mask, total_rows).unwrap();
    let sel_count = sel.selected_count() as usize;

    let mut values_buf = vec![0_u8; 32]; // intentionally too small -> triggers OutputFull
    let mut offsets_buf = vec![0_u8; (sel_count + 1) * 4];
    let mut validity_buf = vec![0_u8; sel_count.div_ceil(8)];
    let mut state = OutputState::default();
    let mut consumed = 0_u32;
    let mut hit_output_full = false;
    while consumed < total_rows {
        let rem = sel.slice(consumed, total_rows - consumed).unwrap();
        let mut out = ColumnOutput::new(&mut values_buf)
            .with_offsets(&mut offsets_buf)
            .with_validity(&mut validity_buf)
            .with_state(state);
        let prog = reader
            .read_selected(raw.bytes(), &mut codecs, rem, &mut out)
            .unwrap();
        state = out.state();
        consumed += prog.rows_consumed();
        match prog.stopped() {
            None | Some(Stopped::ChunkEnd) => break,
            Some(Stopped::OutputFull {
                buffer: OutputBuffer::Values,
                needed,
            }) => {
                hit_output_full = true;
                let next_len =
                    (values_buf.len() * 2).max(state.values_size() as usize + needed as usize);
                values_buf.resize(next_len, 0);
            }
            Some(other) => panic!("unexpected stop: {other:?}"),
        }
    }
    assert!(
        hit_output_full,
        "expected OutputFull retry on tiny values buffer"
    );
    assert_eq!(state.row_count() as usize, sel_count);
    let mut got_off = Vec::with_capacity(sel_count);
    for i in 0..sel_count {
        let valid = ((validity_buf[i / 8] >> (i % 8)) & 1) != 0;
        if valid {
            let s =
                u32::from_le_bytes(offsets_buf[i * 4..(i + 1) * 4].try_into().unwrap()) as usize;
            let e = u32::from_le_bytes(offsets_buf[(i + 1) * 4..(i + 2) * 4].try_into().unwrap())
                as usize;
            got_off.push(Some(values_buf[s..e].to_vec()));
        } else {
            got_off.push(None);
        }
    }
    assert_eq!(got_off, expected_sel);

    // 3. Selected-but-all-null rows on a nullable FRSE page.
    let mut null_only_mask = vec![0_u8; (total_rows as usize).div_ceil(8)];
    for &idx in &[0_usize, 4, 8, 12, 500, 505, 510] {
        null_only_mask[idx / 8] |= 1_u8 << (idx % 8);
    }
    let got_nulls = read_views_with_sink(
        &chunk_bytes,
        total_rows,
        true,
        true,
        total_rows,
        Some(&null_only_mask),
    )
    .unwrap();
    assert_eq!(got_nulls, vec![None; 7]);
}

#[cfg(feature = "frse")]
#[test]
fn frse_read_selected_view_without_sink_and_empty_values_does_not_panic() {
    // Regression test: `BinaryLayout::View` without `ViewPageSink` and `< 12` bytes of
    // `values` buffer on inline strings must fall back cleanly instead of panicking in
    // `decode_masked_offsets`.
    let vals: Vec<String> = (0..32).map(|i| format!("in_{i:02}")).collect();
    let refs: Vec<&[u8]> = vals.iter().map(String::as_bytes).collect();
    let payload = encode_frse_block(&refs);
    let page = frse_v2_page(32, 0, &[], &payload);
    let spec = ColumnSpec::new(TYPE_BYTE_ARRAY).codec(CODEC_UNCOMPRESSED);
    let raw = wrap_raw_chunk(&page, 32, spec);
    let opts = ReadOptions::new()
        .with_binary_layout(BinaryLayout::View)
        .with_validate_utf8(true);
    let mut reader = raw.reader(opts);
    let mut codecs = Codecs::new();

    // Select 4 scattered rows (`0, 5, 11, 20`) with a 0-byte values buffer and no sink.
    let mut mask = [0_u8; 4];
    for idx in [0_usize, 5, 11, 20] {
        mask[idx / 8] |= 1_u8 << (idx % 8);
    }
    let sel = RowSelection::new(&mask, 32).unwrap();
    let mut views_buf = vec![0_u8; 4 * 16];
    let mut out = ColumnOutput::new(&mut []).with_views(&mut views_buf);
    let prog = reader
        .read_selected(raw.bytes(), &mut codecs, sel, &mut out)
        .unwrap();
    assert_eq!(prog.rows_consumed(), 32);
    assert_eq!(prog.rows_written(), 4);
    assert!(prog.stopped().is_none());
    for (slot, &orig) in [0_usize, 5, 11, 20].iter().enumerate() {
        let view = &views_buf[slot * 16..(slot + 1) * 16];
        let len = u32::from_le_bytes(view[0..4].try_into().unwrap()) as usize;
        assert_eq!(&view[4..4 + len], vals[orig].as_bytes());
    }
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
