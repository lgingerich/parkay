//! Integration tests for Parquet Modular Encryption metadata opening and extraction
//! against official `apache/parquet-testing` `.parquet.encrypted` fixtures (AES-128 and
//! AES-256, `AES_GCM_V1` and `AES_GCM_CTR_V1`, encrypted `PARE` and signed `PAR1`
//! footers, AAD prefixes, Bloom filters, and `KeyRetriever`).

use std::sync::Arc;

use parkay::Limits;
use parkay::crypto::{AesKey, CryptoError, FileDecryptionProperties, KeyRetriever};
use parkay::errors::{IndexError, PageError};
use parkay::index::{BloomFilterHeader, ColumnIndex, OffsetIndex};
use parkay::read::column::{
    Chunk, ChunkBytes, Codecs, ColumnOutput, ColumnReader, PageReadError, ReadError, ReadOptions,
    RowSelection, Stopped, ValuesLayout,
};
use parkay::read::metadata::{
    ChunkFacts, ChunkSlot, Columns, ExtractError, FooterError, OpenError, Opened, Request,
    open_encrypted,
};

fn aes128_props() -> FileDecryptionProperties {
    FileDecryptionProperties::new()
        .with_footer_key(AesKey::try_from(&b"0123456789012345"[..]).unwrap())
        .with_column_key(
            "double_field",
            AesKey::try_from(&b"1234567890123450"[..]).unwrap(),
        )
        .with_column_key(
            "float_field",
            AesKey::try_from(&b"1234567890123451"[..]).unwrap(),
        )
}

fn aes256_props() -> FileDecryptionProperties {
    FileDecryptionProperties::new()
        .with_footer_key(AesKey::try_from(&b"01234567890123456789012345678901"[..]).unwrap())
        .with_column_key(
            "double_field",
            AesKey::try_from(&b"12345678901234567890123456789012"[..]).unwrap(),
        )
        .with_column_key(
            "float_field",
            AesKey::try_from(&b"12345678901234567890123456789013"[..]).unwrap(),
        )
        .with_column_key(
            "boolean_field",
            AesKey::try_from(&b"12345678901234567890123456789014"[..]).unwrap(),
        )
        .with_column_key(
            "int32_field",
            AesKey::try_from(&b"12345678901234567890123456789015"[..]).unwrap(),
        )
        .with_column_key(
            "ba_field",
            AesKey::try_from(&b"12345678901234567890123456789016"[..]).unwrap(),
        )
        .with_column_key(
            "flba_field",
            AesKey::try_from(&b"12345678901234567890123456789017"[..]).unwrap(),
        )
        .with_column_key(
            "int64_field.list.element",
            AesKey::try_from(&b"12345678901234567890123456789018"[..]).unwrap(),
        )
        .with_column_key(
            "int96_field",
            AesKey::try_from(&b"12345678901234567890123456789019"[..]).unwrap(),
        )
}

#[derive(Debug)]
struct Aes128Retriever;

impl KeyRetriever for Aes128Retriever {
    fn retrieve_key(&self, key_metadata: &[u8]) -> Result<AesKey, CryptoError> {
        match key_metadata {
            b"kf" => AesKey::try_from(&b"0123456789012345"[..]),
            b"kc1" => AesKey::try_from(&b"1234567890123450"[..]),
            b"kc2" => AesKey::try_from(&b"1234567890123451"[..]),
            _ => Err(CryptoError::KeyRetrievalFailed),
        }
    }
}

fn assert_opens_and_extracts(name: &str, props: &FileDecryptionProperties) {
    let bytes = crate::parquet_testing_file(name);
    let Opened::File {
        metadata, schema, ..
    } = open_encrypted(&bytes, bytes.len() as u64, &Limits::default(), None, props)
        .unwrap_or_else(|err| panic!("{name}: open_encrypted failed: {err}"))
    else {
        panic!("{name}: expected Opened::File");
    };
    let schema = schema.expect("fresh open returns schema");
    assert!(metadata.is_encrypted(), "{name}: expected is_encrypted()");
    assert!(metadata.cipher_mode().is_some(), "{name}: cipher_mode");
    assert!(metadata.row_count() > 0, "{name}: expected rows");
    assert!(
        metadata.row_group_count() > 0,
        "{name}: expected row groups"
    );
    assert!(schema.column_count() > 0, "{name}: expected columns");

    let mut facts = ChunkFacts::new();
    let request = Request::new(Columns::All, 0..metadata.row_group_count())
        .with_location()
        .with_statistics()
        .with_page_index_locations()
        .with_bloom_filter_locations();
    metadata
        .extract(&request, &mut facts)
        .unwrap_or_else(|err| panic!("{name}: extract failed: {err}"));

    for rg in 0..metadata.row_group_count() {
        for col in 0..schema.column_count() {
            let slot = ChunkSlot {
                row_group: rg,
                column: col,
            };
            let loc = facts.location(slot).unwrap();
            assert!(loc.compressed_size() > 0, "{name} rg={rg} col={col}");
            assert!(loc.value_count() > 0, "{name} rg={rg} col={col}");
            let stats = facts.statistics(slot).unwrap();
            if stats.min(&metadata, &facts).is_some() {
                assert!(stats.max(&metadata, &facts).is_some());
            }
        }
    }
}

#[test]
fn all_aes128_and_aes256_official_encrypted_fixtures_open_and_extract() {
    let p128 = aes128_props();
    let p128_aad = aes128_props().with_aad_prefix(b"tester".as_slice());
    let p128_retriever =
        FileDecryptionProperties::new().with_key_retriever(Arc::new(Aes128Retriever));

    for name in [
        "encrypt_columns_and_footer.parquet.encrypted",
        "encrypt_columns_and_footer_ctr.parquet.encrypted",
        "encrypt_columns_and_footer_aad.parquet.encrypted",
        "encrypt_columns_and_footer_bloom_filter.parquet.encrypted",
        "encrypt_columns_plaintext_footer.parquet.encrypted",
        "encrypt_columns_plaintext_footer_ctr.parquet.encrypted",
        "uniform_encryption.parquet.encrypted",
    ] {
        assert_opens_and_extracts(name, &p128);
        assert_opens_and_extracts(name, &p128_retriever);
    }

    assert_opens_and_extracts(
        "encrypt_columns_and_footer_aad.parquet.encrypted",
        &p128_aad,
    );
    assert_opens_and_extracts(
        "encrypt_columns_and_footer_disable_aad_storage.parquet.encrypted",
        &p128_aad,
    );

    let p256 = aes256_props();
    let p256_aad = aes256_props().with_aad_prefix(b"tester".as_slice());
    for name in [
        "aes256/encrypt_columns_and_footer.parquet.encrypted",
        "aes256/encrypt_columns_and_footer_ctr.parquet.encrypted",
        "aes256/encrypt_columns_plaintext_footer.parquet.encrypted",
        "aes256/uniform_encryption.parquet.encrypted",
    ] {
        assert_opens_and_extracts(name, &p256);
    }
    assert_opens_and_extracts(
        "aes256/encrypt_columns_and_footer_disable_aad_storage.parquet.encrypted",
        &p256_aad,
    );
}

#[test]
fn encrypted_fixture_error_paths() {
    // 1. Missing caller-supplied AAD prefix when `supply_aad_prefix = true`.
    let no_aad_bytes = crate::parquet_testing_file(
        "encrypt_columns_and_footer_disable_aad_storage.parquet.encrypted",
    );
    let missing_aad_err = open_encrypted(
        &no_aad_bytes,
        no_aad_bytes.len() as u64,
        &Limits::default(),
        None,
        &aes128_props(),
    )
    .unwrap_err();
    assert_eq!(
        missing_aad_err,
        OpenError::Crypto(CryptoError::MissingAadPrefix)
    );

    // 2. Wrong AAD prefix against stored prefix.
    let aad_bytes = crate::parquet_testing_file("encrypt_columns_and_footer_aad.parquet.encrypted");
    let wrong_aad = aes128_props().with_aad_prefix(b"wrong-prefix".as_slice());
    let mismatch_err = open_encrypted(
        &aad_bytes,
        aad_bytes.len() as u64,
        &Limits::default(),
        None,
        &wrong_aad,
    )
    .unwrap_err();
    assert_eq!(
        mismatch_err,
        OpenError::Crypto(CryptoError::AadPrefixMismatch)
    );

    // 3. Wrong footer key fails authentication on PARE and signed PAR1.
    let wrong_footer_key = FileDecryptionProperties::new()
        .with_footer_key(AesKey::try_from(&b"9999999999999999"[..]).unwrap());
    let encrypted_footer_bytes =
        crate::parquet_testing_file("encrypt_columns_and_footer.parquet.encrypted");
    assert_eq!(
        open_encrypted(
            &encrypted_footer_bytes,
            encrypted_footer_bytes.len() as u64,
            &Limits::default(),
            None,
            &wrong_footer_key,
        )
        .unwrap_err(),
        OpenError::Crypto(CryptoError::AuthenticationFailed)
    );
    let plaintext_footer_bytes =
        crate::parquet_testing_file("encrypt_columns_plaintext_footer.parquet.encrypted");
    assert_eq!(
        open_encrypted(
            &plaintext_footer_bytes,
            plaintext_footer_bytes.len() as u64,
            &Limits::default(),
            None,
            &wrong_footer_key,
        )
        .unwrap_err(),
        OpenError::Crypto(CryptoError::AuthenticationFailed)
    );

    // 4. Plaintext footer can open without footer key when integrity checking is disabled,
    //    and wrong column key fails authentication during `extract`.
    let no_footer_check =
        FileDecryptionProperties::new().with_plaintext_footer_integrity_check(false);
    let Opened::File {
        metadata: par1_meta,
        ..
    } = open_encrypted(
        &plaintext_footer_bytes,
        plaintext_footer_bytes.len() as u64,
        &Limits::default(),
        None,
        &no_footer_check,
    )
    .unwrap()
    else {
        panic!("expected Opened::File");
    };
    assert!(par1_meta.is_encrypted());
}

#[test]
fn encrypted_column_key_error_paths() {
    let encrypted_footer_bytes =
        crate::parquet_testing_file("encrypt_columns_and_footer.parquet.encrypted");
    let wrong_col_key = FileDecryptionProperties::new()
        .with_footer_key(AesKey::try_from(&b"0123456789012345"[..]).unwrap())
        .with_column_key(
            "float_field",
            AesKey::try_from(&b"1234567890123451"[..]).unwrap(),
        )
        .with_column_key(
            "double_field",
            AesKey::try_from(&b"0000000000000000"[..]).unwrap(),
        );
    let Opened::File { metadata, .. } = open_encrypted(
        &encrypted_footer_bytes,
        encrypted_footer_bytes.len() as u64,
        &Limits::default(),
        None,
        &wrong_col_key,
    )
    .unwrap() else {
        panic!("expected Opened::File");
    };
    let mut facts = ChunkFacts::new();
    let extract_err = metadata
        .extract(
            &Request::new(Columns::All, 0..1).with_location(),
            &mut facts,
        )
        .unwrap_err();
    assert!(matches!(
        extract_err,
        ExtractError::ColumnChunk {
            source: FooterError::Crypto(CryptoError::AuthenticationFailed),
            ..
        }
    ));
}

#[test]
fn encrypted_fixture_bloom_filter_locations() {
    let bloom_bytes =
        crate::parquet_testing_file("encrypt_columns_and_footer_bloom_filter.parquet.encrypted");
    let Opened::File { metadata, .. } = open_encrypted(
        &bloom_bytes,
        bloom_bytes.len() as u64,
        &Limits::default(),
        None,
        &aes128_props(),
    )
    .unwrap() else {
        panic!("expected Opened::File");
    };
    let mut facts = ChunkFacts::new();
    metadata
        .extract(
            &Request::new(Columns::All, 0..metadata.row_group_count())
                .with_bloom_filter_locations(),
            &mut facts,
        )
        .unwrap();
    let bloom_count = (0..metadata.column_count())
        .filter(|&col| {
            facts
                .bloom_filter_location(ChunkSlot {
                    row_group: 0,
                    column: col,
                })
                .is_some()
        })
        .count();
    assert!(
        bloom_count >= 2,
        "expected Bloom filters on encrypted columns"
    );
}

#[derive(Debug, PartialEq, Eq)]
struct DecodedColumn {
    name: String,
    row_count: u32,
    slot_count: u32,
    values: Vec<u8>,
    offsets: Vec<u8>,
    validity: Vec<u8>,
}

fn read_all_encrypted_columns(
    bytes: &[u8],
    props: &FileDecryptionProperties,
) -> Vec<DecodedColumn> {
    let limits = Limits::default();
    let Opened::File {
        metadata, schema, ..
    } = open_encrypted(bytes, bytes.len() as u64, &limits, None, props).expect("open_encrypted")
    else {
        panic!("expected Opened::File");
    };
    let schema = schema.expect("fresh open returns schema");
    let mut facts = ChunkFacts::new();
    let request = Request::new(Columns::All, 0..metadata.row_group_count()).with_location();
    metadata.extract(&request, &mut facts).expect("extract");

    let mut codecs = Codecs::new();
    let mut reader = ColumnReader::new();
    let mut out = Vec::new();

    for rg in 0..metadata.row_group_count() {
        let rg_rows = u32::try_from(metadata.row_group_row_count(rg).unwrap()).unwrap();
        for col in 0..schema.column_count() {
            let slot = ChunkSlot {
                row_group: rg,
                column: col,
            };
            let loc = facts.location(slot).unwrap();
            let col_node = schema.column(col).unwrap();
            let chunk = Chunk::new(col_node, loc).expect("resolve chunk");
            let decryptor = metadata
                .column_decryptor(rg, col)
                .expect("column_decryptor");
            reader.begin_encrypted(&chunk, &limits, ReadOptions::new(), decryptor);

            let capacity = (usize::try_from(loc.value_count()).unwrap()).max(rg_rows as usize) + 8;
            let layout = chunk.values_layout(ReadOptions::new());
            let nullable = chunk.definition_level_max() > 0;
            let (mut values, mut offsets) = match layout {
                ValuesLayout::Fixed { value_size } => {
                    (vec![0_u8; capacity * value_size as usize], Vec::new())
                }
                ValuesLayout::Bitmap => (vec![0_u8; capacity.div_ceil(8)], Vec::new()),
                ValuesLayout::Variable => (vec![0_u8; 64 * 1024], vec![0_u8; (capacity + 1) * 4]),
                other => panic!("unexpected layout: {other:?}"),
            };
            let mut validity = if nullable {
                vec![0_u8; capacity.div_ceil(8)]
            } else {
                Vec::new()
            };

            let mut output = ColumnOutput::new(&mut values);
            if layout == ValuesLayout::Variable {
                output = output.with_offsets(&mut offsets);
            }
            if nullable {
                output = output.with_validity(&mut validity);
            }

            let step = reader
                .read(ChunkBytes::new(bytes, 0), &mut codecs, &mut output, rg_rows)
                .expect("read encrypted column");
            assert_eq!(step.row_count(), rg_rows);
            assert!(matches!(step.stopped(), Stopped::Done | Stopped::ChunkEnd));
            let values_len = usize::try_from(output.values_size()).unwrap();
            let slot_count = output.slot_count();
            values.truncate(values_len);
            if layout == ValuesLayout::Variable {
                offsets.truncate((slot_count as usize + 1) * 4);
            }
            if nullable {
                validity.truncate((slot_count as usize).div_ceil(8));
            }
            out.push(DecodedColumn {
                name: col_node.name().to_owned(),
                row_count: step.row_count(),
                slot_count,
                values,
                offsets,
                validity,
            });
        }
    }
    out
}

#[test]
fn read_all_columns_of_all_14_encrypted_fixtures() {
    let p128 = aes128_props();
    let p128_aad = aes128_props().with_aad_prefix(b"tester".as_slice());
    let p128_retriever =
        FileDecryptionProperties::new().with_key_retriever(Arc::new(Aes128Retriever));

    let baseline_128 = read_all_encrypted_columns(
        &crate::parquet_testing_file("encrypt_columns_and_footer.parquet.encrypted"),
        &p128,
    );
    assert_ne!(baseline_128.len(), 0);
    assert!(baseline_128.iter().all(|col| col.row_count == 50));

    for (name, props) in [
        (
            "encrypt_columns_and_footer.parquet.encrypted",
            &p128_retriever,
        ),
        ("encrypt_columns_and_footer_ctr.parquet.encrypted", &p128),
        ("encrypt_columns_and_footer_aad.parquet.encrypted", &p128),
        (
            "encrypt_columns_and_footer_aad.parquet.encrypted",
            &p128_aad,
        ),
        (
            "encrypt_columns_and_footer_disable_aad_storage.parquet.encrypted",
            &p128_aad,
        ),
        ("encrypt_columns_plaintext_footer.parquet.encrypted", &p128),
        (
            "encrypt_columns_plaintext_footer_ctr.parquet.encrypted",
            &p128,
        ),
        ("uniform_encryption.parquet.encrypted", &p128),
    ] {
        let decoded = read_all_encrypted_columns(&crate::parquet_testing_file(name), props);
        assert_eq!(
            decoded, baseline_128,
            "{name} decoded columns diverged from AES-128 baseline"
        );
    }

    let bloom_decoded = read_all_encrypted_columns(
        &crate::parquet_testing_file("encrypt_columns_and_footer_bloom_filter.parquet.encrypted"),
        &p128,
    );
    assert_ne!(bloom_decoded.len(), 0);
    assert!(bloom_decoded.iter().all(|col| col.row_count == 2000));

    let p256 = aes256_props();
    let p256_aad = aes256_props().with_aad_prefix(b"tester".as_slice());
    let baseline_256 = read_all_encrypted_columns(
        &crate::parquet_testing_file("aes256/encrypt_columns_and_footer.parquet.encrypted"),
        &p256,
    );
    assert_ne!(baseline_256.len(), 0);
    assert!(baseline_256.iter().all(|col| col.row_count == 50));

    for (name, props) in [
        (
            "aes256/encrypt_columns_and_footer_ctr.parquet.encrypted",
            &p256,
        ),
        (
            "aes256/encrypt_columns_and_footer_disable_aad_storage.parquet.encrypted",
            &p256_aad,
        ),
        (
            "aes256/encrypt_columns_plaintext_footer.parquet.encrypted",
            &p256,
        ),
        ("aes256/uniform_encryption.parquet.encrypted", &p256),
    ] {
        let decoded = read_all_encrypted_columns(&crate::parquet_testing_file(name), props);
        assert_eq!(
            decoded, baseline_256,
            "{name} decoded columns diverged from AES-256 baseline"
        );
    }
}

#[test]
fn encrypted_page_indexes_and_indexed_reads() {
    let bytes = crate::parquet_testing_file("encrypt_columns_and_footer.parquet.encrypted");
    let limits = Limits::default();
    let Opened::File {
        metadata, schema, ..
    } = open_encrypted(&bytes, bytes.len() as u64, &limits, None, &aes128_props()).unwrap()
    else {
        panic!("expected Opened::File");
    };
    let schema = schema.unwrap();
    let mut facts = ChunkFacts::new();
    metadata
        .extract(
            &Request::new(Columns::All, 0..metadata.row_group_count())
                .with_location()
                .with_page_index_locations(),
            &mut facts,
        )
        .unwrap();

    let mut decoded_encrypted_index = 0_u32;
    let mut column_index = ColumnIndex::new();
    let mut offset_index = OffsetIndex::new();
    let mut codecs = Codecs::new();
    let mut reader = ColumnReader::new();

    for col in 0..schema.column_count() {
        let slot = ChunkSlot {
            row_group: 0,
            column: col,
        };
        let Some(decryptor) = metadata.column_decryptor(0, col).unwrap() else {
            continue;
        };
        let rg_rows = metadata.row_group_row_count(0).unwrap();
        let Some(page_indexes) = facts.page_index_locations(slot) else {
            continue;
        };
        if let Some(ci_loc) = page_indexes.column_index() {
            let start = usize::try_from(ci_loc.offset()).unwrap();
            let end = start + ci_loc.size() as usize;
            column_index
                .decode_encrypted(&bytes[start..end], &limits, &decryptor)
                .unwrap();
            assert!(column_index.page_count() > 0);
            decoded_encrypted_index += 1;
        }
        if let Some(oi_loc) = page_indexes.offset_index() {
            let start = usize::try_from(oi_loc.offset()).unwrap();
            let end = start + oi_loc.size() as usize;
            offset_index
                .decode_encrypted(&bytes[start..end], rg_rows, &limits, &decryptor)
                .unwrap();
            assert!(offset_index.page_count() > 0);

            // Also verify `read_selected_indexed` on this encrypted column.
            let loc = facts.location(slot).unwrap();
            let chunk = Chunk::new(schema.column(col).unwrap(), loc).unwrap();
            reader.begin_encrypted(&chunk, &limits, ReadOptions::new(), Some(decryptor));
            let ValuesLayout::Fixed { value_size } = chunk.values_layout(ReadOptions::new()) else {
                continue;
            };
            let mut values = vec![0_u8; 10 * value_size as usize];
            let mut validity = vec![0_u8; 2];
            let mut output = ColumnOutput::new(&mut values);
            if chunk.definition_level_max() > 0 {
                output = output.with_validity(&mut validity);
            }
            let rg_rows_u32 = u32::try_from(rg_rows).unwrap();
            let mut mask = vec![0_u8; (rg_rows_u32 as usize).div_ceil(8)];
            for row in (5..10).chain(30..35) {
                mask[row / 8] |= 1 << (row % 8);
            }
            let selection = RowSelection::new(&mask, rg_rows_u32).unwrap();
            let step = reader
                .read_selected_indexed(
                    ChunkBytes::new(&bytes, 0),
                    &mut codecs,
                    &offset_index,
                    rg_rows,
                    selection,
                    &mut output,
                )
                .unwrap();
            assert_eq!(step.rows_written(), 10);
        }
    }
    assert!(
        decoded_encrypted_index >= 2,
        "expected encrypted page indexes on at least double_field and float_field"
    );
}

#[test]
fn encrypted_bloom_filter_decodes_probes_and_rejects_tampering() {
    let bytes =
        crate::parquet_testing_file("encrypt_columns_and_footer_bloom_filter.parquet.encrypted");
    let limits = Limits::default();
    let Opened::File {
        metadata, schema, ..
    } = open_encrypted(&bytes, bytes.len() as u64, &limits, None, &aes128_props()).unwrap()
    else {
        panic!("expected Opened::File");
    };
    let schema = schema.unwrap();
    let mut facts = ChunkFacts::new();
    metadata
        .extract(
            &Request::new(Columns::All, 0..metadata.row_group_count())
                .with_location()
                .with_bloom_filter_locations(),
            &mut facts,
        )
        .unwrap();

    let decoded_cols = read_all_encrypted_columns(&bytes, &aes128_props());
    let mut encrypted_blooms = 0_u32;

    for col in 0..schema.column_count() {
        let slot = ChunkSlot {
            row_group: 0,
            column: col,
        };
        let Some(bf_loc) = facts.bloom_filter_location(slot) else {
            continue;
        };
        let Some(decryptor) = metadata.column_decryptor(0, col).unwrap() else {
            continue;
        };
        let start = usize::try_from(bf_loc.offset()).unwrap();
        let slice = match bf_loc.size() {
            Some(size) => &bytes[start..start + size as usize],
            None => &bytes[start..],
        };
        let (header, consumed) =
            BloomFilterHeader::decode_encrypted(slice, &limits, &decryptor).unwrap();
        let mut bitset_buf = Vec::new();
        let filter = header
            .into_filter_encrypted(&slice[consumed..], &decryptor, &mut bitset_buf)
            .unwrap();

        // Probe the first decoded value of the column — it must be present.
        let decoded = &decoded_cols[col as usize];
        let loc = facts.location(slot).unwrap();
        let chunk = Chunk::new(schema.column(col).unwrap(), loc).unwrap();
        if let ValuesLayout::Fixed { value_size: 8 } = chunk.values_layout(ReadOptions::new()) {
            let val = f64::from_le_bytes(decoded.values[..8].try_into().unwrap());
            assert!(filter.might_contain_f64(val), "col {col} missing {val}");
        } else if let ValuesLayout::Fixed { value_size: 4 } =
            chunk.values_layout(ReadOptions::new())
        {
            let val = f32::from_le_bytes(decoded.values[..4].try_into().unwrap());
            assert!(filter.might_contain_f32(val), "col {col} missing {val}");
        }

        // Tamper with the encrypted Bloom filter header -> AuthenticationFailed.
        let mut bad_header = slice.to_vec();
        bad_header[consumed - 1] ^= 0x01;
        let header_err =
            BloomFilterHeader::decode_encrypted(&bad_header, &limits, &decryptor).unwrap_err();
        assert!(matches!(
            header_err,
            IndexError::Crypto(CryptoError::AuthenticationFailed)
        ));

        // Tamper with the encrypted Bloom filter bitset -> AuthenticationFailed.
        let mut bad_bitset = slice[consumed..].to_vec();
        let last = bad_bitset.len() - 1;
        bad_bitset[last] ^= 0x01;
        let mut tmp = Vec::new();
        let bitset_err = header
            .into_filter_encrypted(&bad_bitset, &decryptor, &mut tmp)
            .unwrap_err();
        assert!(matches!(
            bitset_err,
            IndexError::Crypto(CryptoError::AuthenticationFailed)
        ));

        encrypted_blooms += 1;
    }
    assert!(
        encrypted_blooms >= 2,
        "expected at least 2 encrypted Bloom filters"
    );
}

#[test]
fn tampered_encrypted_page_header_and_body_fail_authentication() {
    let bytes = crate::parquet_testing_file("encrypt_columns_and_footer.parquet.encrypted");
    let limits = Limits::default();
    let Opened::File {
        metadata, schema, ..
    } = open_encrypted(&bytes, bytes.len() as u64, &limits, None, &aes128_props()).unwrap()
    else {
        panic!("expected Opened::File");
    };
    let schema = schema.unwrap();
    let mut facts = ChunkFacts::new();
    metadata
        .extract(
            &Request::new(Columns::All, 0..1).with_location(),
            &mut facts,
        )
        .unwrap();

    // Find the first encrypted column.
    let (col, decryptor) = (0..schema.column_count())
        .find_map(|c| metadata.column_decryptor(0, c).unwrap().map(|dec| (c, dec)))
        .expect("at least one encrypted column");
    let loc = facts
        .location(ChunkSlot {
            row_group: 0,
            column: col,
        })
        .unwrap();
    let chunk = Chunk::new(schema.column(col).unwrap(), loc).unwrap();
    let chunk_start = usize::try_from(chunk.byte_range().start).unwrap();
    let header_frame_len =
        u32::from_le_bytes(bytes[chunk_start..chunk_start + 4].try_into().unwrap()) as usize;

    // 1. Flip a byte inside the encrypted page header tag.
    let mut tampered_header = bytes.clone();
    tampered_header[chunk_start + 4 + header_frame_len - 1] ^= 0x01;
    let mut reader = ColumnReader::new();
    let mut codecs = Codecs::new();
    let mut values = vec![0_u8; 50 * 8];
    let mut validity = vec![0_u8; 8];
    reader.begin_encrypted(&chunk, &limits, ReadOptions::new(), Some(decryptor.clone()));
    let mut header_output = ColumnOutput::new(&mut values).with_validity(&mut validity);
    let header_err = reader
        .read(
            ChunkBytes::new(&tampered_header, 0),
            &mut codecs,
            &mut header_output,
            50,
        )
        .unwrap_err();
    assert!(
        matches!(
            header_err,
            ReadError::Page {
                source: PageReadError::Framing(PageError::Crypto(
                    CryptoError::AuthenticationFailed,
                )),
                ..
            }
        ),
        "unexpected error for tampered header: {header_err:?}"
    );

    // 2. Flip a byte inside the encrypted page body tag.
    let body_start = chunk_start + 4 + header_frame_len;
    let body_frame_len =
        u32::from_le_bytes(bytes[body_start..body_start + 4].try_into().unwrap()) as usize;
    let mut tampered_body = bytes;
    tampered_body[body_start + 4 + body_frame_len - 1] ^= 0x01;
    reader.begin_encrypted(&chunk, &limits, ReadOptions::new(), Some(decryptor));
    let mut body_output = ColumnOutput::new(&mut values).with_validity(&mut validity);
    let body_err = reader
        .read(
            ChunkBytes::new(&tampered_body, 0),
            &mut codecs,
            &mut body_output,
            50,
        )
        .unwrap_err();
    assert!(
        matches!(
            body_err,
            ReadError::Page {
                source: PageReadError::Framing(PageError::Crypto(
                    CryptoError::AuthenticationFailed,
                )),
                ..
            }
        ),
        "unexpected error for tampered body: {body_err:?}"
    );
}
