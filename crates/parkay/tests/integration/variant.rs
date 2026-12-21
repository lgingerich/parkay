//! Integration tests for Parquet Variant metadata, value decoding, validation, and
//! canonical encoding against all official `apache/parquet-testing` Variant fixtures.

use std::path::PathBuf;

use parkay::Limits;
use parkay::read::metadata::{LogicalType, Opened, open};
use parkay::variant::{
    EMPTY_VARIANT_METADATA, OwnedVariant, Variant, VariantBuilder, VariantError, VariantMetadata,
    VariantValue,
};

fn parquet_testing_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../testdata/parquet-testing")
}

#[test]
fn decode_validate_and_roundtrip_all_official_variant_binary_fixtures() {
    let variant_dir = parquet_testing_root().join("variant");
    let mut tested = 0_u32;
    let mut builder = VariantBuilder::new();
    let mut meta_out = Vec::new();
    let mut val_out = Vec::new();

    for entry in std::fs::read_dir(&variant_dir).expect("read variant dir") {
        let path = entry.unwrap().path();
        if path.extension().and_then(|s| s.to_str()) != Some("metadata") {
            continue;
        }
        let stem = path.file_stem().unwrap().to_str().unwrap();
        let value_path = variant_dir.join(format!("{stem}.value"));
        if !value_path.exists() {
            continue;
        }
        let meta_bytes = std::fs::read(&path).unwrap();
        let val_bytes = std::fs::read(&value_path).unwrap();

        let variant = Variant::try_new(&meta_bytes, &val_bytes)
            .unwrap_or_else(|err| panic!("{stem}: Variant::try_new failed: {err}"));
        variant
            .validate()
            .unwrap_or_else(|err| panic!("{stem}: validate failed: {err}"));

        // Round-trip through OwnedVariant + VariantBuilder and verify semantic equality.
        let owned = OwnedVariant::try_from(variant)
            .unwrap_or_else(|err| panic!("{stem}: OwnedVariant::try_from failed: {err}"));
        builder
            .encode(&owned, &mut meta_out, &mut val_out)
            .unwrap_or_else(|err| panic!("{stem}: VariantBuilder::encode failed: {err}"));
        let rebuilt = Variant::try_new(&meta_out, &val_out)
            .unwrap_or_else(|err| panic!("{stem}: rebuilt Variant::try_new failed: {err}"));
        rebuilt
            .validate()
            .unwrap_or_else(|err| panic!("{stem}: rebuilt validate failed: {err}"));
        assert!(
            variant.semantic_eq(&rebuilt).unwrap(),
            "{stem}: round-tripped variant was not semantically equal"
        );
        tested += 1;
    }

    assert!(
        tested >= 25,
        "expected at least 25 official variant fixtures, tested {tested}"
    );
}

#[test]
fn decode_and_roundtrip_all_valid_shredded_variant_bin_fixtures() {
    let dir = parquet_testing_root().join("shredded_variant");
    let mut tested = 0_u32;
    let mut builder = VariantBuilder::new();
    let mut meta_out = Vec::new();
    let mut val_out = Vec::new();

    for entry in std::fs::read_dir(&dir).expect("read shredded_variant dir") {
        let path = entry.unwrap().path();
        let name = path.file_name().unwrap().to_str().unwrap();
        if !name.ends_with(".variant.bin") || name.contains("INVALID") {
            continue;
        }
        let raw = std::fs::read(&path).unwrap();
        let variant = Variant::parse_concatenated(&raw)
            .unwrap_or_else(|err| panic!("{name}: parse_concatenated failed: {err}"));
        variant
            .validate()
            .unwrap_or_else(|err| panic!("{name}: validate failed: {err}"));

        let owned = OwnedVariant::try_from(variant).unwrap();
        builder.encode(&owned, &mut meta_out, &mut val_out).unwrap();
        let rebuilt = Variant::try_new(&meta_out, &val_out).unwrap();
        assert!(
            variant.semantic_eq(&rebuilt).unwrap(),
            "{name}: round-trip mismatch"
        );
        tested += 1;
    }

    assert!(
        tested >= 100,
        "expected at least 100 .variant.bin fixtures, tested {tested}"
    );
}

#[test]
fn parquet_schema_decodes_variant_logical_type_and_bad_version_header() {
    // 1. Valid v1 Variant Parquet file.
    let valid_path = parquet_testing_root().join("shredded_variant/case-001.parquet");
    let valid_bytes = std::fs::read(&valid_path).unwrap();
    let Opened::File { schema, .. } = open(
        &valid_bytes,
        valid_bytes.len() as u64,
        &Limits::default(),
        None,
    )
    .unwrap() else {
        panic!("expected Opened::File");
    };
    let schema = schema.unwrap();
    let var_node = (0..schema.node_count())
        .filter_map(|i| schema.node(i))
        .find(|n| n.name() == "var")
        .expect("var group node");
    assert_eq!(
        var_node.logical_type(),
        Some(LogicalType::Variant {
            specification_version: Some(1)
        })
    );

    // 2. Direct v2 metadata header must be rejected.
    let err = VariantMetadata::parse(&[0x02, 0x00, 0x00]).unwrap_err();
    assert_eq!(err, VariantError::UnsupportedVersion { version: 2 });
}

#[test]
fn variant_error_paths_and_short_vs_long_string_equality() {
    // Empty metadata / value -> Truncated.
    assert!(matches!(
        VariantMetadata::parse(&[]),
        Err(VariantError::Truncated { .. })
    ));
    assert!(matches!(
        Variant::try_new(EMPTY_VARIANT_METADATA, &[]),
        Err(VariantError::Truncated { .. })
    ));

    // Unknown primitive type ID (e.g. 63).
    let bad_prim = [0xFC_u8];
    assert_eq!(
        Variant::try_new(EMPTY_VARIANT_METADATA, &bad_prim).unwrap_err(),
        VariantError::UnknownPrimitiveType { type_id: 63 }
    );

    // Invalid decimal scale (> 9 for Decimal4).
    let bad_dec4 = [(8_u8 << 2), 10, 0, 0, 0, 0];
    assert_eq!(
        Variant::try_new(EMPTY_VARIANT_METADATA, &bad_dec4).unwrap_err(),
        VariantError::InvalidDecimalScale {
            scale: 10,
            max_scale: 9
        }
    );

    // Duplicate object keys rejected by VariantBuilder.
    let mut builder = VariantBuilder::new();
    let mut meta = Vec::new();
    let mut val = Vec::new();
    let dup = OwnedVariant::Object(vec![
        ("a".to_owned(), OwnedVariant::Int32(1)),
        ("a".to_owned(), OwnedVariant::Int32(2)),
    ]);
    assert_eq!(
        builder.encode(&dup, &mut meta, &mut val),
        Err(VariantError::DuplicateFieldName)
    );

    // Trailing bytes rejected on VariantMetadata::parse and Variant::try_new.
    assert_eq!(
        VariantMetadata::parse(&[0x01, 0x00, 0x00, 0xFF]),
        Err(VariantError::TrailingBytes)
    );
    assert_eq!(
        Variant::try_new(EMPTY_VARIANT_METADATA, &[0x00, 0xFF]).unwrap_err(),
        VariantError::TrailingBytes
    );

    // Unsorted dictionary with `sorted_strings = 1` rejected.
    let unsorted_meta = [0x11_u8, 0x02, 0x00, 0x01, 0x02, b'b', b'a'];
    assert_eq!(
        VariantMetadata::parse(&unsorted_meta),
        Err(VariantError::UnsortedKeys)
    );

    // Out-of-range TimeNtz rejected on decode and encode.
    let mut bad_time = vec![17_u8 << 2];
    bad_time.extend_from_slice(&86_400_000_000_i64.to_le_bytes());
    assert_eq!(
        Variant::try_new(EMPTY_VARIANT_METADATA, &bad_time).unwrap_err(),
        VariantError::InvalidTimeValue
    );
    assert_eq!(
        builder.encode(&OwnedVariant::TimeNtz(-1), &mut meta, &mut val),
        Err(VariantError::InvalidTimeValue)
    );

    // Non-zero array offsets[0] rejected.
    let bad_arr = [0x03_u8, 0x00, 0x01, 0x00];
    assert_eq!(
        Variant::try_new(EMPTY_VARIANT_METADATA, &bad_arr).unwrap_err(),
        VariantError::InvalidOffsets
    );

    // Overlapping object value intervals (field 0 = Int32 at 0..5, field 1 = Null at 2..3) rejected.
    let two_key_meta = [0x11_u8, 0x02, 0x00, 0x01, 0x02, b'a', b'b'];
    let overlap_obj = [
        0x02_u8, // Object, 1-byte id/offset, small
        0x02,    // 2 fields
        0x00,
        0x01, // field_ids: "a", "b"
        0x00,
        0x02,
        0x05, // offsets: 0, 2 (inside 0..5!), end=5
        5 << 2,
        0x00,
        0x00,
        0x00,
        0x00, // Int32(0) at 0..5 (byte at offset 2 is 0x00 = Null!)
    ];
    let overlap_var = Variant::try_new(&two_key_meta, &overlap_obj).unwrap();
    assert_eq!(overlap_var.validate(), Err(VariantError::InvalidOffsets));

    // Unsorted object keys ("b" before "a") rejected by validate().
    let unsorted_obj = [
        0x02_u8, 0x02, 0x01, 0x00, // field_ids: "b", "a"
        0x00, 0x01, 0x02, // offsets: 0, 1, 2
        0x00, 0x00, // Null, Null
    ];
    let unsorted_var = Variant::try_new(&two_key_meta, &unsorted_obj).unwrap();
    assert_eq!(unsorted_var.validate(), Err(VariantError::UnsortedKeys));

    // ShortString vs long String encoding compare semantically equal.
    let short_str = [((3_u8) << 2) | 1, b'a', b'b', b'c'];
    let long_str = [16_u8 << 2, 3, 0, 0, 0, b'a', b'b', b'c'];
    let v_short = Variant::try_new(EMPTY_VARIANT_METADATA, &short_str).unwrap();
    let v_long = Variant::try_new(EMPTY_VARIANT_METADATA, &long_str).unwrap();
    assert!(matches!(
        v_short.decode().unwrap(),
        VariantValue::String("abc")
    ));
    assert!(matches!(
        v_long.decode().unwrap(),
        VariantValue::String("abc")
    ));
    assert!(v_short.semantic_eq(&v_long).unwrap());
}

#[test]
fn semantic_eq_rejects_aliased_exponential_objects_and_malformed_keys() {
    let two_key_meta = [0x11_u8, 0x02, 0x00, 0x01, 0x02, b'a', b'b'];

    // Build a deeply nested aliased object where at every level both "a" and "b" point to
    // offset 0 (the same child). Without O(bytes) pre-validation this would perform 2^N
    // recursive comparisons.
    let build_aliased = |levels: usize| -> Vec<u8> {
        let mut child = vec![0x00_u8]; // Null
        for _ in 0..levels {
            let total_len = child.len();
            let offset_size: u8 = if u8::try_from(total_len).is_ok() {
                1
            } else {
                2
            };
            let header = 0x02_u8 | ((offset_size - 1) << 2);
            let mut next = Vec::with_capacity(4 + 3 * usize::from(offset_size) + total_len);
            next.push(header);
            next.push(2); // 2 fields: "a", "b"
            next.push(0); // field_id 0 ("a")
            next.push(1); // field_id 1 ("b")
            for off in [0_usize, 0_usize, total_len] {
                let le = (off as u32).to_le_bytes();
                next.extend_from_slice(&le[..usize::from(offset_size)]);
            }
            next.extend_from_slice(&child);
            child = next;
        }
        child
    };

    for levels in [64_usize, 128] {
        let aliased_bytes = build_aliased(levels);
        let aliased = Variant::try_new(&two_key_meta, &aliased_bytes).unwrap();
        assert_eq!(
            aliased.semantic_eq(&aliased),
            Err(VariantError::InvalidOffsets)
        );
    }

    // Valid {"a": null, "b": null} for cross-comparison.
    let valid_obj = [
        0x02_u8, 0x02, 0x00, 0x01, // field_ids: "a", "b"
        0x00, 0x01, 0x02, // offsets: 0, 1, 2
        0x00, 0x00, // Null, Null
    ];
    let valid = Variant::try_new(&two_key_meta, &valid_obj).unwrap();

    // Unsorted object keys {"b": null, "a": null} must return Err rather than Ok(true/false).
    let unsorted_obj = [
        0x02_u8, 0x02, 0x01, 0x00, // field_ids: "b", "a"
        0x00, 0x01, 0x02, // offsets: 0, 1, 2
        0x00, 0x00, // Null, Null
    ];
    let unsorted = Variant::try_new(&two_key_meta, &unsorted_obj).unwrap();
    assert_eq!(
        unsorted.semantic_eq(&unsorted),
        Err(VariantError::UnsortedKeys)
    );
    assert_eq!(
        unsorted.semantic_eq(&valid),
        Err(VariantError::UnsortedKeys)
    );
    assert_eq!(
        valid.semantic_eq(&unsorted),
        Err(VariantError::UnsortedKeys)
    );

    // Duplicate object keys {"a": null, "a": null} must return Err rather than Ok(true/false).
    let duplicate_obj = [
        0x02_u8, 0x02, 0x00, 0x00, // field_ids: "a", "a"
        0x00, 0x01, 0x02, // offsets: 0, 1, 2
        0x00, 0x00, // Null, Null
    ];
    let duplicate = Variant::try_new(&two_key_meta, &duplicate_obj).unwrap();
    assert_eq!(
        duplicate.semantic_eq(&duplicate),
        Err(VariantError::DuplicateFieldName)
    );
    assert_eq!(
        duplicate.semantic_eq(&valid),
        Err(VariantError::DuplicateFieldName)
    );
    assert_eq!(
        valid.semantic_eq(&duplicate),
        Err(VariantError::DuplicateFieldName)
    );
}

#[test]
fn decimal_unscaled_precision_boundaries_roundtrip() {
    const DEC4_MAX: i32 = 999_999_999;
    const DEC8_MAX: i64 = 999_999_999_999_999_999;
    const DEC16_MAX: i128 = 99_999_999_999_999_999_999_999_999_999_999_999_999;

    let mut builder = VariantBuilder::new();
    let mut meta = Vec::new();
    let mut val = Vec::new();

    for value in [0_i32, DEC4_MAX, -DEC4_MAX] {
        for scale in [0_u8, 9] {
            let owned = OwnedVariant::Decimal4 { value, scale };
            builder.encode(&owned, &mut meta, &mut val).unwrap();
            let decoded = Variant::try_new(&meta, &val).unwrap();
            decoded.validate().unwrap();
            assert!(matches!(
                decoded.decode().unwrap(),
                VariantValue::Decimal4 {
                    value: v,
                    scale: s
                } if v == value && s == scale
            ));
        }
    }
    for value in [0_i64, DEC8_MAX, -DEC8_MAX] {
        for scale in [0_u8, 18] {
            let owned = OwnedVariant::Decimal8 { value, scale };
            builder.encode(&owned, &mut meta, &mut val).unwrap();
            let decoded = Variant::try_new(&meta, &val).unwrap();
            decoded.validate().unwrap();
            assert!(matches!(
                decoded.decode().unwrap(),
                VariantValue::Decimal8 {
                    value: v,
                    scale: s
                } if v == value && s == scale
            ));
        }
    }
    for value in [0_i128, DEC16_MAX, -DEC16_MAX] {
        for scale in [0_u8, 38] {
            let owned = OwnedVariant::Decimal16 { value, scale };
            builder.encode(&owned, &mut meta, &mut val).unwrap();
            let decoded = Variant::try_new(&meta, &val).unwrap();
            decoded.validate().unwrap();
            assert!(matches!(
                decoded.decode().unwrap(),
                VariantValue::Decimal16 {
                    value: v,
                    scale: s
                } if v == value && s == scale
            ));
        }
    }
}

#[test]
fn decimal_unscaled_precision_overflow_rejected_on_decode_and_encode() {
    const DEC4_OVERFLOW: i32 = 1_000_000_000;
    const DEC8_OVERFLOW: i64 = 1_000_000_000_000_000_000;
    const DEC16_OVERFLOW: i128 = 100_000_000_000_000_000_000_000_000_000_000_000_000;

    let mut builder = VariantBuilder::new();
    let mut meta = Vec::new();
    let mut val = Vec::new();

    for bad in [DEC4_OVERFLOW, -DEC4_OVERFLOW, i32::MAX, i32::MIN] {
        let mut raw = vec![8_u8 << 2, 0];
        raw.extend_from_slice(&bad.to_le_bytes());
        assert_eq!(
            Variant::try_new(EMPTY_VARIANT_METADATA, &raw).unwrap_err(),
            VariantError::InvalidDecimalValue { max_precision: 9 }
        );
        assert_eq!(
            builder.encode(
                &OwnedVariant::Decimal4 {
                    value: bad,
                    scale: 0
                },
                &mut meta,
                &mut val
            ),
            Err(VariantError::InvalidDecimalValue { max_precision: 9 })
        );
    }

    for bad in [DEC8_OVERFLOW, -DEC8_OVERFLOW, i64::MAX, i64::MIN] {
        let mut raw = vec![9_u8 << 2, 0];
        raw.extend_from_slice(&bad.to_le_bytes());
        assert_eq!(
            Variant::try_new(EMPTY_VARIANT_METADATA, &raw).unwrap_err(),
            VariantError::InvalidDecimalValue { max_precision: 18 }
        );
        assert_eq!(
            builder.encode(
                &OwnedVariant::Decimal8 {
                    value: bad,
                    scale: 0
                },
                &mut meta,
                &mut val
            ),
            Err(VariantError::InvalidDecimalValue { max_precision: 18 })
        );
    }

    for bad in [DEC16_OVERFLOW, -DEC16_OVERFLOW, i128::MAX, i128::MIN] {
        let mut raw = vec![10_u8 << 2, 0];
        raw.extend_from_slice(&bad.to_le_bytes());
        assert_eq!(
            Variant::try_new(EMPTY_VARIANT_METADATA, &raw).unwrap_err(),
            VariantError::InvalidDecimalValue { max_precision: 38 }
        );
        assert_eq!(
            builder.encode(
                &OwnedVariant::Decimal16 {
                    value: bad,
                    scale: 0
                },
                &mut meta,
                &mut val
            ),
            Err(VariantError::InvalidDecimalValue { max_precision: 38 })
        );
    }
}

#[test]
fn empty_variant_object_rejects_nonzero_total_values_len() {
    // Empty object with non-zero final offset (4) and trailing garbage payload.
    let bad_empty_obj = [0x02_u8, 0x00, 0x04, 0xDE, 0xAD, 0xBE, 0xEF];
    assert_eq!(
        Variant::try_new(EMPTY_VARIANT_METADATA, &bad_empty_obj).unwrap_err(),
        VariantError::InvalidOffsets
    );

    // Large-header empty object with non-zero final offset is also rejected.
    let bad_large_empty_obj = [0x42_u8, 0x00, 0x00, 0x00, 0x00, 0x01, 0xAA];
    assert_eq!(
        Variant::try_new(EMPTY_VARIANT_METADATA, &bad_large_empty_obj).unwrap_err(),
        VariantError::InvalidOffsets
    );

    // Nested bad empty object inside a 1-element array is rejected by validate().
    let mut nested_arr = vec![0x03_u8, 0x01, 0x00, bad_empty_obj.len() as u8];
    nested_arr.extend_from_slice(&bad_empty_obj);
    let arr_var = Variant::try_new(EMPTY_VARIANT_METADATA, &nested_arr).unwrap();
    assert_eq!(arr_var.validate(), Err(VariantError::InvalidOffsets));

    // Valid empty object with 0 offset succeeds.
    let valid_empty_obj = [0x02_u8, 0x00, 0x00];
    let valid = Variant::try_new(EMPTY_VARIANT_METADATA, &valid_empty_obj).unwrap();
    valid.validate().unwrap();
    assert!(matches!(
        valid.decode().unwrap(),
        VariantValue::Object(obj) if obj.is_empty()
    ));
}
