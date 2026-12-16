//! Integration tests for Parquet Modular Encryption metadata opening and extraction
//! against official `apache/parquet-testing` `.parquet.encrypted` fixtures (AES-128 and
//! AES-256, `AES_GCM_V1` and `AES_GCM_CTR_V1`, encrypted `PARE` and signed `PAR1`
//! footers, AAD prefixes, Bloom filters, and `KeyRetriever`).

use std::sync::Arc;

use parkay::Limits;
use parkay::crypto::{AesKey, CryptoError, FileDecryptionProperties, KeyRetriever};
use parkay::metadata::{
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
            if stats.min_in(&metadata, &facts).is_some() {
                assert!(stats.max_in(&metadata, &facts).is_some());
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
