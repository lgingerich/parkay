//! Integration tests for Parquet Modular Encryption (`parkay::write` + `parkay::read`).

use std::sync::Arc;

use parkay::Limits;
use parkay::crypto::{
    AesKey, CipherMode, FileDecryptionProperties, FileEncryptionProperties, KeyRetriever,
};
use parkay::errors::{CryptoError, OpenError, WriteError};
use parkay::index::{BloomFilterHeader, ColumnIndex, OffsetIndex};
use parkay::read::column::{
    Chunk, ChunkBytes, Codecs, ColumnOutput, ColumnReader, ReadOptions, Stopped, ValuesLayout,
};
use parkay::read::metadata::{
    ChunkFacts, ChunkSlot, Columns, Opened, Request, open, open_encrypted,
};
use parkay::schema::{LeafSpec, SchemaBuilder};
use parkay::types::{LogicalType, PhysicalType, Repetition};
use parkay::write::{
    BloomFilterOptions, ChunkBuffer, ColumnInput, ColumnWriter, CompatibilityProfile, Compression,
    Compressors, FileWriter, PARQUET_ENCRYPTED_MAGIC, PARQUET_MAGIC, PageVersion, StatisticsLevel,
    ValidityInput, ValuesInput, WriterOptions,
};

use super::write_file;

fn read_encrypted_i64_column(
    bytes: &[u8],
    decryption: &FileDecryptionProperties,
    rg: u32,
    col: u32,
) -> Vec<i64> {
    let limits = Limits::new();
    let Opened::File { metadata, schema } =
        open_encrypted(bytes, bytes.len() as u64, &limits, None, decryption).unwrap()
    else {
        panic!("full buffer must open in one pass");
    };
    let schema = schema.unwrap();
    let mut facts = ChunkFacts::new();
    let cols = [col];
    let request =
        Request::new(Columns::Indices(&cols), 0..metadata.row_group_count()).with_location();
    metadata.extract(&request, &mut facts).unwrap();
    let loc = facts
        .location(ChunkSlot {
            row_group: rg,
            column: 0,
        })
        .unwrap();
    let decryptor = metadata.column_decryptor(rg, col).unwrap();
    let chunk = Chunk::new(schema.column(col).unwrap(), loc).unwrap();
    let options = ReadOptions::new();
    assert_eq!(
        chunk.values_layout(options),
        ValuesLayout::Fixed { value_size: 8 }
    );

    let mut reader = ColumnReader::new();
    let mut codecs = Codecs::new();
    reader.begin_encrypted(&chunk, &limits, options, decryptor);

    let mut val_buf = vec![0_u8; 64 * 1024];
    let mut values = Vec::new();
    loop {
        let mut out = ColumnOutput::new(&mut val_buf);
        let progress = reader
            .read(ChunkBytes::new(bytes, 0), &mut codecs, &mut out, 1024)
            .unwrap();
        let n = progress.row_count() as usize;
        for &c in val_buf[..n * 8].as_chunks::<8>().0 {
            values.push(i64::from_le_bytes(c));
        }
        match progress.stopped() {
            Stopped::ChunkEnd => break,
            Stopped::Done | Stopped::OutputFull { .. } => {}
            Stopped::MissingBytes { .. } => panic!("full file bytes provided"),
        }
    }
    values
}

fn read_encrypted_strings_column(
    bytes: &[u8],
    decryption: &FileDecryptionProperties,
    rg: u32,
    col: u32,
) -> Vec<String> {
    let limits = Limits::new();
    let Opened::File { metadata, schema } =
        open_encrypted(bytes, bytes.len() as u64, &limits, None, decryption).unwrap()
    else {
        panic!("full buffer must open in one pass");
    };
    let schema = schema.unwrap();
    let mut facts = ChunkFacts::new();
    let cols = [col];
    let request =
        Request::new(Columns::Indices(&cols), 0..metadata.row_group_count()).with_location();
    metadata.extract(&request, &mut facts).unwrap();
    let loc = facts
        .location(ChunkSlot {
            row_group: rg,
            column: 0,
        })
        .unwrap();
    let decryptor = metadata.column_decryptor(rg, col).unwrap();
    let chunk = Chunk::new(schema.column(col).unwrap(), loc).unwrap();
    let options = ReadOptions::new();

    let mut reader = ColumnReader::new();
    let mut codecs = Codecs::new();
    reader.begin_encrypted(&chunk, &limits, options, decryptor);

    let batch_rows = 1024_u32;
    let mut val_buf = vec![0_u8; 256 * 1024];
    let mut off_buf = vec![0_u8; (batch_rows as usize + 1) * 4];
    let mut strings = Vec::new();
    loop {
        let mut out = ColumnOutput::new(&mut val_buf).with_offsets(&mut off_buf);
        let progress = reader
            .read(ChunkBytes::new(bytes, 0), &mut codecs, &mut out, batch_rows)
            .unwrap();
        let n = progress.row_count() as usize;
        let offsets: Vec<usize> = off_buf[..(n + 1) * 4]
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&c| usize::try_from(i32::from_le_bytes(c)).unwrap())
            .collect();
        for win in offsets.windows(2) {
            strings.push(
                std::str::from_utf8(&val_buf[win[0]..win[1]])
                    .unwrap()
                    .to_owned(),
            );
        }
        match progress.stopped() {
            Stopped::ChunkEnd => break,
            Stopped::Done | Stopped::OutputFull { .. } => {}
            Stopped::MissingBytes { .. } => panic!("full file bytes provided"),
        }
    }
    strings
}

#[expect(
    clippy::too_many_lines,
    reason = "end-to-end test covering GCM/CTR, V1/V2, multi-row-group, page indexes, and Bloom filters"
)]
#[test]
fn uniform_pare_gcm_and_ctr_v1_v2_indexes_and_bloom_roundtrip() {
    let schema = SchemaBuilder::new("encrypted_uniform")
        .add_leaf(LeafSpec::new(
            "id",
            PhysicalType::Int64,
            Repetition::Required,
        ))
        .add_leaf(
            LeafSpec::new("label", PhysicalType::ByteArray, Repetition::Required)
                .with_logical_type(LogicalType::String),
        )
        .build()
        .unwrap();

    let key128 = AesKey::try_from(&b"0123456789012345"[..]).unwrap();
    let key256 = AesKey::try_from(&b"01234567890123456789012345678901"[..]).unwrap();

    let rg0_ids: Vec<i64> = (0..120).collect();
    let rg1_ids: Vec<i64> = (120..200).collect();
    let rg0_id_bytes: Vec<u8> = rg0_ids.iter().flat_map(|v| v.to_le_bytes()).collect();
    let rg1_id_bytes: Vec<u8> = rg1_ids.iter().flat_map(|v| v.to_le_bytes()).collect();

    let make_ba = |strs: &[String]| -> (Vec<u8>, Vec<u8>) {
        let mut data = Vec::new();
        let mut offsets = Vec::new();
        offsets.extend_from_slice(&0_i32.to_le_bytes());
        for s in strs {
            data.extend_from_slice(s.as_bytes());
            offsets.extend_from_slice(&i32::try_from(data.len()).unwrap().to_le_bytes());
        }
        (data, offsets)
    };
    let rg0_labels: Vec<String> = (0..120).map(|i| format!("grp_{}", i % 7)).collect();
    let rg1_labels: Vec<String> = (120..200).map(|i| format!("unique_val_{i}")).collect();
    let (rg0_lbl_data, rg0_lbl_off) = make_ba(&rg0_labels);
    let (rg1_lbl_data, rg1_lbl_off) = make_ba(&rg1_labels);

    let cases = [
        (CipherMode::AesGcmV1, PageVersion::V1, key128),
        (CipherMode::AesGcmCtrV1, PageVersion::V2, key256),
    ];

    for (mode, page_version, footer_key) in cases {
        let enc = FileEncryptionProperties::new(footer_key.clone())
            .with_cipher_mode(mode)
            .with_footer_key_metadata(b"kf_meta".as_slice());
        let opts = WriterOptions::from_profile(CompatibilityProfile::Modern)
            .with_page_version(page_version)
            .with_compression(Compression::Snappy)
            .with_data_page_row_count_limit(40)
            .with_statistics_level(StatisticsLevel::Page)
            .with_bloom_filter(Some(BloomFilterOptions::new()))
            .with_encryption_properties(enc);

        let rg0_inputs = [
            ColumnInput::required(
                ValuesInput::Fixed {
                    values: &rg0_id_bytes,
                    value_size: 8,
                },
                rg0_ids.len() as u32,
            ),
            ColumnInput::required(
                ValuesInput::ByteArray32 {
                    values: &rg0_lbl_data,
                    offsets: &rg0_lbl_off,
                },
                rg0_labels.len() as u32,
            ),
        ];
        let rg1_inputs = [
            ColumnInput::required(
                ValuesInput::Fixed {
                    values: &rg1_id_bytes,
                    value_size: 8,
                },
                rg1_ids.len() as u32,
            ),
            ColumnInput::required(
                ValuesInput::ByteArray32 {
                    values: &rg1_lbl_data,
                    offsets: &rg1_lbl_off,
                },
                rg1_labels.len() as u32,
            ),
        ];

        let bytes = write_file(
            &schema,
            &opts,
            &[
                (&rg0_inputs, rg0_ids.len() as u64),
                (&rg1_inputs, rg1_ids.len() as u64),
            ],
        )
        .unwrap();

        // Encrypted footer files begin and end with `PARE`.
        assert_eq!(&bytes[..4], PARQUET_ENCRYPTED_MAGIC);
        assert_eq!(&bytes[bytes.len() - 4..], PARQUET_ENCRYPTED_MAGIC);

        // Plaintext `open()` rejects encrypted footers.
        assert!(matches!(
            open(&bytes, bytes.len() as u64, &Limits::new(), None),
            Err(OpenError::EncryptedFooter)
        ));

        let dec = FileDecryptionProperties::new().with_footer_key(footer_key);
        assert_eq!(read_encrypted_i64_column(&bytes, &dec, 0, 0), rg0_ids);
        assert_eq!(read_encrypted_i64_column(&bytes, &dec, 1, 0), rg1_ids);
        assert_eq!(
            read_encrypted_strings_column(&bytes, &dec, 0, 1),
            rg0_labels
        );
        assert_eq!(
            read_encrypted_strings_column(&bytes, &dec, 1, 1),
            rg1_labels
        );

        // Verify encrypted ColumnIndex, OffsetIndex, and BloomFilter round-trip.
        let limits = Limits::new();
        let Opened::File { metadata, .. } =
            open_encrypted(&bytes, bytes.len() as u64, &limits, None, &dec).unwrap()
        else {
            panic!("expected Opened::File");
        };
        let mut facts = ChunkFacts::new();
        let req = Request::new(Columns::All, 0..2)
            .with_location()
            .with_page_index_locations()
            .with_bloom_filter_locations();
        metadata.extract(&req, &mut facts).unwrap();

        let mut ci = ColumnIndex::new();
        let mut oi = OffsetIndex::new();
        let mut bloom_bitset = Vec::new();
        for rg in 0..2 {
            let rg_rows = metadata.row_group_row_count(rg).unwrap();
            for col in 0..2 {
                let slot = ChunkSlot {
                    row_group: rg,
                    column: col,
                };
                let decryptor = metadata.column_decryptor(rg, col).unwrap().unwrap();
                let pil = facts.page_index_locations(slot).unwrap();
                let ci_range = pil.column_index().unwrap();
                let oi_range = pil.offset_index().unwrap();

                ci.decode_encrypted(
                    &bytes[ci_range.offset() as usize..ci_range.end() as usize],
                    &limits,
                    &decryptor,
                )
                .unwrap();
                oi.decode_encrypted(
                    &bytes[oi_range.offset() as usize..oi_range.end() as usize],
                    rg_rows,
                    &limits,
                    &decryptor,
                )
                .unwrap();
                assert_eq!(ci.page_count(), oi.page_count());
                assert!(ci.page_count() >= 2);

                let bloom_loc = facts.bloom_filter_location(slot).unwrap();
                let bloom_start = bloom_loc.offset() as usize;
                let bloom_end = bloom_start + bloom_loc.size().unwrap() as usize;
                let bloom_slice = &bytes[bloom_start..bloom_end];
                let (bf_hdr, hdr_len) =
                    BloomFilterHeader::decode_encrypted(bloom_slice, &limits, &decryptor).unwrap();
                bloom_bitset.clear();
                let bf = bf_hdr
                    .into_filter_encrypted(&bloom_slice[hdr_len..], &decryptor, &mut bloom_bitset)
                    .unwrap();
                if col == 0 {
                    let probe = if rg == 0 { 42_i64 } else { 150_i64 };
                    assert!(bf.might_contain_bytes(&probe.to_le_bytes()));
                } else {
                    let probe = if rg == 0 { "grp_3" } else { "unique_val_150" };
                    assert!(bf.might_contain_bytes(probe.as_bytes()));
                }
            }
        }
    }
}

#[derive(Debug)]
struct MapKeyRetriever {
    footer_key: AesKey,
    col_key: AesKey,
}

impl KeyRetriever for MapKeyRetriever {
    fn retrieve_key(&self, key_metadata: &[u8]) -> Result<AesKey, CryptoError> {
        match key_metadata {
            b"footer_id" => Ok(self.footer_key.clone()),
            b"secret_col_id" => Ok(self.col_key.clone()),
            _ => Err(CryptoError::KeyRetrievalFailed),
        }
    }
}

#[test]
fn plaintext_footer_per_column_keys_and_signature_tamper() {
    let schema = SchemaBuilder::new("mixed_cols")
        .add_leaf(LeafSpec::new(
            "public_id",
            PhysicalType::Int64,
            Repetition::Required,
        ))
        .add_leaf(LeafSpec::new(
            "footer_enc_id",
            PhysicalType::Int64,
            Repetition::Required,
        ))
        .add_leaf(LeafSpec::new(
            "secret_id",
            PhysicalType::Int64,
            Repetition::Required,
        ))
        .build()
        .unwrap();

    let footer_key = AesKey::try_from(&b"0123456789012345"[..]).unwrap();
    let col_key = AesKey::try_from(&b"abcdefghijklmnop"[..]).unwrap();

    let enc = FileEncryptionProperties::new(footer_key.clone())
        .with_plaintext_footer()
        .with_footer_key_metadata(b"footer_id".as_slice())
        .with_column_encrypted_with_footer_key("footer_enc_id")
        .with_column_key_and_metadata("secret_id", col_key.clone(), b"secret_col_id".as_slice());

    let opts = WriterOptions::from_profile(CompatibilityProfile::Modern)
        .with_bloom_filter(Some(BloomFilterOptions::new()))
        .with_encryption_properties(enc);

    let v0: Vec<i64> = vec![1, 2, 3, 4, 5];
    let v1: Vec<i64> = vec![10, 20, 30, 40, 50];
    let v2: Vec<i64> = vec![100, 200, 300, 400, 500];
    let b0: Vec<u8> = v0.iter().flat_map(|v| v.to_le_bytes()).collect();
    let b1: Vec<u8> = v1.iter().flat_map(|v| v.to_le_bytes()).collect();
    let b2: Vec<u8> = v2.iter().flat_map(|v| v.to_le_bytes()).collect();
    let inputs = [
        ColumnInput::required(
            ValuesInput::Fixed {
                values: &b0,
                value_size: 8,
            },
            5,
        ),
        ColumnInput::required(
            ValuesInput::Fixed {
                values: &b1,
                value_size: 8,
            },
            5,
        ),
        ColumnInput::required(
            ValuesInput::Fixed {
                values: &b2,
                value_size: 8,
            },
            5,
        ),
    ];

    let bytes = write_file(&schema, &opts, &[(&inputs, 5)]).unwrap();
    assert_eq!(&bytes[..4], PARQUET_MAGIC);
    assert_eq!(&bytes[bytes.len() - 4..], PARQUET_MAGIC);

    // 1. Reader with NO keys and signature check disabled can still read the plaintext column.
    let no_keys = FileDecryptionProperties::new().with_plaintext_footer_integrity_check(false);
    assert_eq!(read_encrypted_i64_column(&bytes, &no_keys, 0, 0), v0);
    let Opened::File { metadata, .. } =
        open_encrypted(&bytes, bytes.len() as u64, &Limits::new(), None, &no_keys).unwrap()
    else {
        panic!("expected Opened::File");
    };
    assert!(metadata.column_decryptor(0, 0).unwrap().is_none());
    let _ = metadata.column_decryptor(0, 2).unwrap_err();

    // 2. Full KeyRetriever verifies plaintext-footer signature and decrypts all 3 columns.
    let retriever = Arc::new(MapKeyRetriever {
        footer_key,
        col_key,
    });
    let full_dec = FileDecryptionProperties::new().with_key_retriever(retriever);
    assert_eq!(read_encrypted_i64_column(&bytes, &full_dec, 0, 0), v0);
    assert_eq!(read_encrypted_i64_column(&bytes, &full_dec, 0, 1), v1);
    assert_eq!(read_encrypted_i64_column(&bytes, &full_dec, 0, 2), v2);

    // 3. Tampering with the plaintext footer fails signature verification.
    let mut tampered = bytes;
    let sig_byte_idx = tampered.len() - 8 - 1;
    tampered[sig_byte_idx] ^= 0xFF;
    assert!(matches!(
        open_encrypted(
            &tampered,
            tampered.len() as u64,
            &Limits::new(),
            None,
            &full_dec
        ),
        Err(OpenError::Crypto(CryptoError::AuthenticationFailed))
    ));
}

#[test]
fn aad_prefix_stored_and_external_supply_required() {
    let schema = SchemaBuilder::new("aad_test")
        .add_leaf(LeafSpec::new(
            "x",
            PhysicalType::Int64,
            Repetition::Required,
        ))
        .build()
        .unwrap();
    let key = AesKey::try_from(&b"0123456789012345"[..]).unwrap();
    let vals: Vec<i64> = vec![7, 8, 9];
    let raw: Vec<u8> = vals.iter().flat_map(|v| v.to_le_bytes()).collect();
    let inputs = [ColumnInput::required(
        ValuesInput::Fixed {
            values: &raw,
            value_size: 8,
        },
        3,
    )];

    // 1. Stored AAD prefix: succeeds without caller prefix, rejects wrong caller prefix.
    let stored_opts = WriterOptions::new().with_encryption_properties(
        FileEncryptionProperties::new(key.clone()).with_aad_prefix(b"tenant_a".as_slice(), true),
    );
    let stored_bytes = write_file(&schema, &stored_opts, &[(&inputs, 3)]).unwrap();
    let dec_no_pfx = FileDecryptionProperties::new().with_footer_key(key.clone());
    assert_eq!(
        read_encrypted_i64_column(&stored_bytes, &dec_no_pfx, 0, 0),
        vals
    );
    let dec_wrong_pfx = FileDecryptionProperties::new()
        .with_footer_key(key.clone())
        .with_aad_prefix(b"tenant_b".as_slice());
    assert!(matches!(
        open_encrypted(
            &stored_bytes,
            stored_bytes.len() as u64,
            &Limits::new(),
            None,
            &dec_wrong_pfx
        ),
        Err(OpenError::Crypto(CryptoError::AadPrefixMismatch))
    ));

    // 2. External AAD prefix (`supply_aad_prefix = true`): missing prefix rejected, right prefix succeeds.
    let ext_opts = WriterOptions::new().with_encryption_properties(
        FileEncryptionProperties::new(key.clone()).with_aad_prefix(b"secret_pfx".as_slice(), false),
    );
    let ext_bytes = write_file(&schema, &ext_opts, &[(&inputs, 3)]).unwrap();
    assert!(matches!(
        open_encrypted(
            &ext_bytes,
            ext_bytes.len() as u64,
            &Limits::new(),
            None,
            &dec_no_pfx
        ),
        Err(OpenError::Crypto(CryptoError::MissingAadPrefix))
    ));
    let dec_right_pfx = FileDecryptionProperties::new()
        .with_footer_key(key)
        .with_aad_prefix(b"secret_pfx".as_slice());
    assert_eq!(
        read_encrypted_i64_column(&ext_bytes, &dec_right_pfx, 0, 0),
        vals
    );
}

#[test]
fn explicit_row_group_ordinal_mismatch_rejected() {
    let schema = SchemaBuilder::new("ord_test")
        .add_leaf(LeafSpec::new(
            "x",
            PhysicalType::Int64,
            Repetition::Optional,
        ))
        .build()
        .unwrap();
    let key = AesKey::try_from(&b"0123456789012345"[..]).unwrap();
    let opts = WriterOptions::new().with_encryption_properties(FileEncryptionProperties::new(key));

    let mut fw = FileWriter::new(schema.clone(), opts.clone()).unwrap();
    let mut cw = ColumnWriter::new(&schema, 0, &opts).unwrap();
    let mut compressors = Compressors::new();
    let vals = 42_i64.to_le_bytes();

    // Encode a chunk targeting row group 1, then try to add it to row group 0 -> error.
    cw.begin_chunk_for_row_group(ChunkBuffer::new(), 1).unwrap();
    cw.write_batch(
        ColumnInput::nullable(
            ValuesInput::Fixed {
                values: &vals,
                value_size: 8,
            },
            ValidityInput::AllValid,
            1,
        ),
        &mut compressors,
    )
    .unwrap();
    let chunk = cw.finish_chunk(&mut compressors).unwrap();
    let (meta, _buf) = chunk.into_parts();
    let mut rg = fw.begin_row_group(1).unwrap();
    assert!(matches!(
        rg.add_column_chunk(meta),
        Err(WriteError::InvalidOption { .. })
    ));
}
