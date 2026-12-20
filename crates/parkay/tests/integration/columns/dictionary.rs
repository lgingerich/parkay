//! Integration tests for dictionary-encoded columns (`RLE_DICTIONARY` and legacy
//! `PLAIN_DICTIONARY`): materialized fixed-width and `BYTE_ARRAY` columns, compact
//! dictionary codes (`u8`/`u16`/`u32`) with zero-copy Arrow `DictionaryArray` handoff,
//! dictionary fallback, incremental `MissingBytes`, skipping, `parquet-testing` parity,
//! and corrupt-chunk fuzzing.

use std::sync::Arc;

use arrow_array::types::{UInt8Type, UInt16Type, UInt32Type};
use arrow_array::{
    Array, ArrayAccessor, DictionaryArray, Int32Array, PrimitiveArray, StringArray, UInt8Array,
    UInt16Array, UInt32Array,
};
use arrow_buffer::{Buffer, NullBuffer, OffsetBuffer, ScalarBuffer};
use parkay::Limits;
use parkay::read::column::{
    Chunk, ChunkBytes, Codecs, ColumnOutput, ColumnReader, OutputBuffer, ReadError, ReadOptions,
    Stopped, Unsupported, ValuesLayout,
};
use parkay::types::{LogicalType, PhysicalType};
use parquet::basic::{Compression, ZstdLevel};
use parquet::data_type::{
    BoolType, ByteArray, ByteArrayType, DoubleType, FixedLenByteArrayType, FloatType, Int32Type,
    Int64Type, Int96Type,
};
use parquet::file::properties::{WriterProperties, WriterPropertiesBuilder, WriterVersion};

use super::support::{
    arrow_byte_arrays_at, arrow_nullable_at, arrow_rows_at, arrow_values_at, bit_at,
    boolean_output, chunk_at, chunk_of, configs, decimal_output, int96_output, open_file,
    read_byte_array_chunk, read_chunk, read_nullable_byte_array_chunk, read_nullable_chunk,
    read_rows, sequence, unpack_byte_array_rows, value_size, with_nulls, with_run_nulls,
    write_file,
};

pub(super) fn dict_properties(
    compression: Compression,
    version: WriterVersion,
) -> WriterPropertiesBuilder {
    WriterProperties::builder()
        .set_writer_version(version)
        .set_dictionary_enabled(true)
        .set_compression(compression)
        .set_write_batch_size(64)
        .set_data_page_row_count_limit(300)
}

fn dict_i32_values(count: usize, distinct: u32, seed: u64) -> Vec<i32> {
    let palette: Vec<i32> = sequence(distinct as usize, seed)
        .map(|v| u32::try_from(v & 0xFFFF_FFFF).unwrap().cast_signed())
        .collect();
    let mut out = Vec::with_capacity(count);
    for (i, r) in sequence(count, seed ^ 0x9E37).enumerate() {
        let idx = if i < palette.len() {
            i
        } else {
            usize::try_from(r % (palette.len() as u64)).unwrap()
        };
        out.push(palette[idx]);
    }
    out
}

fn dict_strings(count: usize, distinct: usize, seed: u64) -> Vec<ByteArray> {
    let mut palette = Vec::with_capacity(distinct);
    for (i, r) in sequence(distinct, seed).enumerate() {
        let s = match i % 5 {
            0 => String::new(),
            1 => format!("k{i}"),
            2 => format!("val_{i:04}_{:x}", r & 0xFFFF),
            3 => format!("café_🦀_{i}"),
            _ => format!("long_dictionary_entry_{i:04}_padding_beyond_32_bytes_{r:016x}"),
        };
        palette.push(ByteArray::from(s.into_bytes()));
    }
    let mut out = Vec::with_capacity(count);
    for (i, r) in sequence(count, seed ^ 0xA5A5).enumerate() {
        let idx = if i < palette.len() {
            i
        } else {
            usize::try_from(r % (palette.len() as u64)).unwrap()
        };
        out.push(palette[idx].clone());
    }
    out
}

/// Decodes a dictionary page via [`ColumnReader::read_dictionary`], probing small initial
/// buffers to exercise `OutputTooSmall` / `OffsetsTooSmall` / `OutputFull` recovery.
fn decode_dictionary_entries(
    reader: &mut ColumnReader,
    codecs: &mut Codecs,
    file: &[u8],
    chunk: &Chunk,
    dict_values_cap: usize,
) -> Result<Vec<Vec<u8>>, ReadError> {
    if let Some(val_size) = value_size(chunk) {
        let mut dict_buf = vec![0xDE_u8; 4];
        loop {
            let mut out = ColumnOutput::new(&mut dict_buf);
            match reader.read_dictionary(ChunkBytes::new(file, 0), codecs, &mut out) {
                Ok(progress) => {
                    assert_eq!(progress.stopped(), Stopped::Done);
                    let count = progress.row_count() as usize;
                    return Ok(dict_buf[..count * val_size]
                        .chunks_exact(val_size)
                        .map(<[u8]>::to_vec)
                        .collect());
                }
                Err(ReadError::OutputTooSmall { needed, .. }) => {
                    dict_buf.resize(usize::try_from(needed).unwrap(), 0);
                }
                Err(err) => return Err(err),
            }
        }
    }
    let mut dict_values = vec![0xDE_u8; dict_values_cap];
    let mut dict_offsets = vec![0xAA_u8; 4];
    let mut entries = Vec::new();
    loop {
        let mut out = ColumnOutput::new(&mut dict_values).with_offsets(&mut dict_offsets);
        match reader.read_dictionary(ChunkBytes::new(file, 0), codecs, &mut out) {
            Ok(progress) => {
                let rows = progress.row_count() as usize;
                let used = usize::try_from(out.values_size()).unwrap();
                entries.extend(unpack_byte_array_rows(
                    &dict_values[..used],
                    &dict_offsets,
                    rows,
                ));
                match progress.stopped() {
                    Stopped::Done => return Ok(entries),
                    Stopped::OutputFull { needed, .. } => {
                        if rows == 0 {
                            dict_values.resize(needed as usize, 0);
                        }
                    }
                    other => panic!("unexpected stop in read_dictionary: {other:?}"),
                }
            }
            Err(ReadError::OffsetsTooSmall { needed, .. }) => {
                dict_offsets.resize(usize::try_from(needed).unwrap(), 0);
            }
            Err(err) => return Err(err),
        }
    }
}

/// Decodes a dictionary-encoded chunk in dictionary-codes mode and reconstructs the
/// materialized rows (one `Option<Vec<u8>>` per row) plus the reported code width.
pub(super) fn read_as_dictionary_codes(
    file: &[u8],
    chunk: &Chunk,
    batch_rows: u32,
    dict_values_cap: usize,
    options: ReadOptions,
) -> Result<(Vec<Option<Vec<u8>>>, u32, u32), ReadError> {
    let mut reader = ColumnReader::new();
    let mut codecs = Codecs::new();
    reader.begin(chunk, &Limits::new(), options.with_dictionary_codes(true));
    assert!(reader.is_dictionary_codes());
    let nullable = chunk.definition_level_max() > 0;

    let dict_entries =
        decode_dictionary_entries(&mut reader, &mut codecs, file, chunk, dict_values_cap)?;
    let code_size = reader.dictionary_code_width().unwrap().bytes();
    assert_eq!(
        reader.dictionary_value_count().unwrap() as usize,
        dict_entries.len()
    );

    // Calling read_dictionary again after completion reports ChunkEnd.
    let mut dummy = [0_u8; 8];
    let mut dummy_out = ColumnOutput::new(&mut dummy);
    let again = reader
        .read_dictionary(ChunkBytes::new(file, 0), &mut codecs, &mut dummy_out)
        .unwrap();
    assert_eq!(again.stopped(), Stopped::ChunkEnd);

    let mut codes_buf = vec![0xEE_u8; batch_rows as usize * code_size as usize];
    let mut validity = vec![
        0x55_u8;
        if nullable {
            (batch_rows as usize).div_ceil(8)
        } else {
            0
        }
    ];
    let mut out_rows = Vec::new();
    let mut total_nulls = 0_u32;
    loop {
        let mut out = if nullable {
            ColumnOutput::new(&mut codes_buf).with_validity(&mut validity)
        } else {
            ColumnOutput::new(&mut codes_buf)
        };
        let progress = reader.read(ChunkBytes::new(file, 0), &mut codecs, &mut out, batch_rows)?;
        let rows = progress.row_count() as usize;
        total_nulls += progress.null_count();
        for r in 0..rows {
            if nullable && !bit_at(&validity, r) {
                out_rows.push(None);
                continue;
            }
            let idx = match code_size {
                1 => usize::from(codes_buf[r]),
                2 => usize::from(u16::from_le_bytes(
                    codes_buf[r * 2..r * 2 + 2].try_into().unwrap(),
                )),
                4 => u32::from_le_bytes(codes_buf[r * 4..r * 4 + 4].try_into().unwrap()) as usize,
                _ => unreachable!(),
            };
            out_rows.push(Some(dict_entries[idx].clone()));
        }
        match progress.stopped() {
            Stopped::Done => {}
            Stopped::ChunkEnd => break,
            other => panic!("unexpected stop in read_codes: {other:?}"),
        }
    }
    Ok((out_rows, code_size, total_nulls))
}

#[test]
fn dictionary_fixed_width_versions_codecs_and_nullability() {
    // A dictionary of 4-byte values and one of 8-byte values: INT64 and FLOAT are gathered
    // as DOUBLE and INT32 are.
    let i32_req = dict_i32_values(750, 17, 101);
    let i32_opt = with_run_nulls(dict_i32_values(750, 29, 102), 103);
    let f64_opt: Vec<Option<f64>> = with_nulls(
        dict_i32_values(800, 400, 107)
            .into_iter()
            .map(|v| f64::from(v) * 0.125)
            .collect(),
        20,
        108,
    );

    for (compression, version) in configs() {
        {
            let props = dict_properties(compression, version);
            let file = write_file("required int32 a", std::slice::from_ref(&i32_req), props);
            let chunk = chunk_of(&open_file(&file), 0).unwrap();
            assert!(chunk.is_dictionary_encoded());
            let expected = arrow_values_at::<Int32Type>(&file, 0, 0);
            for batch in [1, 13, 513, 1000] {
                assert_eq!(read_chunk(&file, &chunk, batch).unwrap(), expected);
            }
            let (code_rows, code_size, nulls) =
                read_as_dictionary_codes(&file, &chunk, 67, 64, ReadOptions::new()).unwrap();
            assert_eq!((code_size, nulls), (1, 0));
            let flat: Vec<u8> = code_rows.into_iter().flat_map(Option::unwrap).collect();
            assert_eq!(flat, expected);
        }
        {
            let props = dict_properties(compression, version);
            let file = write_file("optional int32 a", std::slice::from_ref(&i32_opt), props);
            let chunk = chunk_of(&open_file(&file), 0).unwrap();
            let expected = arrow_nullable_at::<Int32Type>(&file, 0, 0);
            for batch in [1, 19, 513] {
                assert_eq!(
                    read_nullable_chunk(&file, &chunk, batch).unwrap().0,
                    expected
                );
            }
            let (code_rows, code_size, _) =
                read_as_dictionary_codes(&file, &chunk, 43, 64, ReadOptions::new()).unwrap();
            assert_eq!(code_size, 1);
            assert_eq!(code_rows, expected);
        }
        {
            // 300+ distinct entries -> 2-byte (`u16`) dictionary codes.
            let props = dict_properties(compression, version);
            let file = write_file("optional double a", std::slice::from_ref(&f64_opt), props);
            let chunk = chunk_of(&open_file(&file), 0).unwrap();
            let expected = arrow_nullable_at::<DoubleType>(&file, 0, 0);
            assert_eq!(read_nullable_chunk(&file, &chunk, 127).unwrap().0, expected);
            let (code_rows, code_size, _) =
                read_as_dictionary_codes(&file, &chunk, 111, 64, ReadOptions::new()).unwrap();
            assert_eq!(code_size, 2);
            assert_eq!(code_rows, expected);
        }
    }
}

#[test]
fn dictionary_single_entry_and_all_null_edge_cases() {
    // 1-entry dictionary exercises `bit_width == 0`.
    let ones = vec![99_i32; 700];
    let all_null: Vec<Option<i32>> = vec![None; 700];
    let all_null_str: Vec<Option<ByteArray>> = vec![None; 700];
    let single_str = vec![Some(ByteArray::from("solo")); 700];

    for version in [WriterVersion::PARQUET_1_0, WriterVersion::PARQUET_2_0] {
        let f1 = write_file(
            "required int32 a",
            std::slice::from_ref(&ones),
            dict_properties(Compression::SNAPPY, version),
        );
        let c1 = chunk_of(&open_file(&f1), 0).unwrap();
        assert_eq!(
            read_chunk(&f1, &c1, 131).unwrap(),
            arrow_values_at::<Int32Type>(&f1, 0, 0)
        );
        assert_eq!(
            read_as_dictionary_codes(&f1, &c1, 77, 16, ReadOptions::new())
                .unwrap()
                .1,
            1
        );

        let f2 = write_file(
            "optional int32 a",
            std::slice::from_ref(&all_null),
            dict_properties(Compression::ZSTD(ZstdLevel::default()), version),
        );
        let c2 = chunk_of(&open_file(&f2), 0).unwrap();
        let (int_rows, int_nulls) = read_nullable_chunk(&f2, &c2, 131).unwrap();
        assert_eq!(int_nulls, 700);
        assert_eq!(int_rows, vec![None; 700]);

        let f3 = write_file(
            "optional binary a",
            std::slice::from_ref(&all_null_str),
            dict_properties(Compression::LZ4_RAW, version),
        );
        let c3 = chunk_of(&open_file(&f3), 0).unwrap();
        let (null_str_rows, null_str_count) =
            read_nullable_byte_array_chunk(&f3, &c3, 131, 16, ReadOptions::new()).unwrap();
        assert_eq!(null_str_count, 700);
        assert_eq!(null_str_rows, vec![None; 700]);

        let f4 = write_file(
            "optional binary a",
            std::slice::from_ref(&single_str),
            dict_properties(Compression::UNCOMPRESSED, version),
        );
        let c4 = chunk_of(&open_file(&f4), 0).unwrap();
        let (solo_rows, solo_nulls) =
            read_nullable_byte_array_chunk(&f4, &c4, 131, 16, ReadOptions::new()).unwrap();
        assert_eq!(solo_nulls, 0);
        assert_eq!(solo_rows, vec![Some(b"solo".to_vec()); 700]);
    }
}

#[test]
fn dictionary_byte_array_materialized_codes_output_full_and_utf8() {
    let req_rows = dict_strings(750, 35, 201);
    let opt_rows = with_run_nulls(dict_strings(750, 45, 202), 203);

    for (compression, version) in configs() {
        {
            let file = write_file(
                "required binary a",
                std::slice::from_ref(&req_rows),
                dict_properties(compression, version),
            );
            let chunk = chunk_of(&open_file(&file), 0).unwrap();
            let expected = arrow_byte_arrays_at(&file, 0, 0);
            for (batch, cap) in [(1, 1), (17, 24), (200, 64), (1000, 65536)] {
                let got = read_byte_array_chunk(
                    &file,
                    &chunk,
                    batch,
                    cap,
                    ReadOptions::new().with_validate_utf8(true),
                )
                .unwrap();
                assert_eq!(got, expected);
            }
            let (code_rows, code_size, nulls) = read_as_dictionary_codes(
                &file,
                &chunk,
                89,
                24,
                ReadOptions::new().with_validate_utf8(true),
            )
            .unwrap();
            assert_eq!((code_size, nulls), (1, 0));
            let flat: Vec<Vec<u8>> = code_rows.into_iter().map(Option::unwrap).collect();
            assert_eq!(flat, expected);
        }
        {
            let file = write_file(
                "optional binary a",
                std::slice::from_ref(&opt_rows),
                dict_properties(compression, version),
            );
            let chunk = chunk_of(&open_file(&file), 0).unwrap();
            let expected = arrow_nullable_at::<ByteArrayType>(&file, 0, 0);
            for (batch, cap) in [(1, 1), (23, 20), (150, 48), (1000, 65536)] {
                let (got, _) = read_nullable_byte_array_chunk(
                    &file,
                    &chunk,
                    batch,
                    cap,
                    ReadOptions::new().with_validate_utf8(true),
                )
                .unwrap();
                assert_eq!(got, expected);
            }
            let (code_rows, code_size, _) = read_as_dictionary_codes(
                &file,
                &chunk,
                73,
                20,
                ReadOptions::new().with_validate_utf8(true),
            )
            .unwrap();
            assert_eq!(code_size, 1);
            assert_eq!(code_rows, expected);
        }
    }
}

#[test]
fn dictionary_byte_array_invalid_utf8_rejected_on_load() {
    // Invalid UTF-8 in dictionary fails once on dictionary load / read_dictionary when
    // `validate_utf8` is on, and succeeds when off.
    let bad_rows = vec![
        ByteArray::from(b"valid".to_vec()),
        ByteArray::from(vec![0xFF, 0xFE]),
        ByteArray::from(b"valid".to_vec()),
    ];
    let file = write_file(
        "required binary a",
        std::slice::from_ref(&bad_rows),
        dict_properties(Compression::SNAPPY, WriterVersion::PARQUET_2_0),
    );
    let chunk = chunk_of(&open_file(&file), 0).unwrap();
    assert_eq!(
        read_byte_array_chunk(&file, &chunk, 10, 64, ReadOptions::new()).unwrap(),
        vec![b"valid".to_vec(), vec![0xFF, 0xFE], b"valid".to_vec()]
    );
    // So does dictionary-codes mode: the entries are binary values an adapter hands on
    // as they are.
    let (code_rows, _, _) =
        read_as_dictionary_codes(&file, &chunk, 10, 64, ReadOptions::new()).unwrap();
    assert_eq!(
        code_rows,
        vec![
            Some(b"valid".to_vec()),
            Some(vec![0xFF, 0xFE]),
            Some(b"valid".to_vec())
        ]
    );
    assert!(matches!(
        read_byte_array_chunk(
            &file,
            &chunk,
            10,
            64,
            ReadOptions::new().with_validate_utf8(true),
        ),
        Err(ReadError::Page {
            source: parkay::read::column::PageReadError::InvalidUtf8,
            ..
        })
    ));
    assert!(matches!(
        read_as_dictionary_codes(
            &file,
            &chunk,
            10,
            64,
            ReadOptions::new().with_validate_utf8(true),
        ),
        Err(ReadError::Page {
            source: parkay::read::column::PageReadError::InvalidUtf8,
            ..
        })
    ));
}

#[test]
fn dictionary_fallback_to_plain_materializes_and_disables_codes() {
    let rows: Vec<ByteArray> = (0..1200)
        .map(|i| ByteArray::from(format!("distinct_entry_number_{i:06}").into_bytes()))
        .collect();
    let props = WriterProperties::builder()
        .set_writer_version(WriterVersion::PARQUET_1_0)
        .set_dictionary_enabled(true)
        .set_dictionary_page_size_limit(256)
        .set_data_page_row_count_limit(100)
        .set_compression(Compression::SNAPPY);
    let file = write_file("required binary a", std::slice::from_ref(&rows), props);
    let chunk = chunk_of(&open_file(&file), 0).unwrap();
    assert!(
        !chunk.is_dictionary_encoded(),
        "chunk with PLAIN fallback must not report all-dictionary"
    );
    let expected = arrow_byte_arrays_at(&file, 0, 0);
    assert_eq!(
        read_byte_array_chunk(&file, &chunk, 137, 256, ReadOptions::new()).unwrap(),
        expected
    );

    let mut reader = ColumnReader::new();
    let mut codecs = Codecs::new();
    reader.begin(
        &chunk,
        &Limits::new(),
        ReadOptions::new().with_dictionary_codes(true),
    );
    assert!(!reader.is_dictionary_codes());
    let mut buf = [0_u8; 16];
    let mut out = ColumnOutput::new(&mut buf);
    assert_eq!(
        reader.read_dictionary(ChunkBytes::new(&file, 0), &mut codecs, &mut out),
        Err(ReadError::DictionaryCodesNotActive)
    );
}

/// Verifies zero-copy Arrow `DictionaryArray<UInt8Type | UInt16Type>` handoff for a
/// nullable UTF-8 string column.
fn assert_zero_copy_string_dict(distinct: usize, expected_width: u32, codecs: &mut Codecs) {
    let rows = with_nulls(dict_strings(900, distinct, 301), 25, 302);
    let file = write_file(
        "optional binary a",
        std::slice::from_ref(&rows),
        dict_properties(
            Compression::ZSTD(ZstdLevel::default()),
            WriterVersion::PARQUET_2_0,
        ),
    );
    let chunk = chunk_of(&open_file(&file), 0).unwrap();
    let mut reader = ColumnReader::new();
    reader.begin(
        &chunk,
        &Limits::new(),
        ReadOptions::new()
            .with_validate_utf8(true)
            .with_dictionary_codes(true),
    );
    let mut dict_vals = vec![0_u8; 64 * 1024];
    let mut dict_offs = vec![0_u8; (distinct + 1) * 4];
    let mut dict_out = ColumnOutput::new(&mut dict_vals).with_offsets(&mut dict_offs);
    let dict_step = reader
        .read_dictionary(ChunkBytes::new(&file, 0), codecs, &mut dict_out)
        .unwrap();
    assert_eq!(dict_step.stopped(), Stopped::Done);
    assert_eq!(
        reader
            .dictionary_code_width()
            .map(parkay::read::column::DictionaryCodeWidth::bytes),
        Some(expected_width)
    );
    let dict_bytes = usize::try_from(dict_out.values_size()).unwrap();
    dict_vals.truncate(dict_bytes);
    dict_offs.truncate((dict_step.row_count() as usize + 1) * 4);
    let dict_vals_ptr = dict_vals.as_ptr();

    let n = 900_usize;
    let mut key_bytes = vec![0_u8; n * expected_width as usize];
    let mut validity = vec![0_u8; n.div_ceil(8)];
    let mut code_out = ColumnOutput::new(&mut key_bytes).with_validity(&mut validity);
    let read_step = reader
        .read(ChunkBytes::new(&file, 0), codecs, &mut code_out, 900)
        .unwrap();
    assert_eq!(read_step.row_count(), 900);
    let key_data_ptr = key_bytes.as_ptr();

    let offsets = OffsetBuffer::new(ScalarBuffer::<i32>::from(Buffer::from_vec(dict_offs)));
    let str_dict = StringArray::try_new(offsets, Buffer::from_vec(dict_vals), None).unwrap();
    assert_eq!(str_dict.value_data().as_ptr(), dict_vals_ptr);
    let nulls = NullBuffer::new(arrow_buffer::BooleanBuffer::new(
        Buffer::from_vec(validity),
        0,
        n,
    ));
    if expected_width == 1 {
        let keys: UInt8Array = PrimitiveArray::new(
            ScalarBuffer::<u8>::from(Buffer::from_vec(key_bytes)),
            Some(nulls),
        );
        let arr = DictionaryArray::<UInt8Type>::try_new(keys, Arc::new(str_dict)).unwrap();
        assert_eq!(arr.keys().to_data().buffers()[0].as_ptr(), key_data_ptr);
        let typed = arr.downcast_dict::<StringArray>().unwrap();
        for (i, want) in rows.iter().enumerate() {
            assert_eq!(
                (!arr.is_null(i)).then(|| typed.value(i).as_bytes()),
                want.as_ref().map(ByteArray::data)
            );
        }
    } else {
        let keys: UInt16Array = PrimitiveArray::new(
            ScalarBuffer::<u16>::from(Buffer::from_vec(key_bytes)),
            Some(nulls),
        );
        let arr = DictionaryArray::<UInt16Type>::try_new(keys, Arc::new(str_dict)).unwrap();
        assert_eq!(arr.keys().to_data().buffers()[0].as_ptr(), key_data_ptr);
        let typed = arr.downcast_dict::<StringArray>().unwrap();
        for (i, want) in rows.iter().enumerate() {
            assert_eq!(
                (!arr.is_null(i)).then(|| typed.value(i).as_bytes()),
                want.as_ref().map(ByteArray::data)
            );
        }
    }
}

#[test]
fn dictionary_codes_u32_and_zero_copy_arrow_dictionary_array() {
    // > 65,536 distinct values -> 4-byte (`u32`) dictionary codes.
    let mut values: Vec<i32> = (0..65_600_i32).collect();
    values.extend(0..200_i32);
    let props = WriterProperties::builder()
        .set_writer_version(WriterVersion::PARQUET_2_0)
        .set_dictionary_enabled(true)
        .set_dictionary_page_size_limit(4 * 1024 * 1024)
        .set_compression(Compression::LZ4_RAW);
    let file = write_file("required int32 a", std::slice::from_ref(&values), props);
    let chunk = chunk_of(&open_file(&file), 0).unwrap();
    assert!(chunk.is_dictionary_encoded());

    let mut reader = ColumnReader::new();
    let mut codecs = Codecs::new();
    reader.begin(
        &chunk,
        &Limits::new(),
        ReadOptions::new().with_dictionary_codes(true),
    );
    assert!(reader.is_dictionary_codes());
    let mut tmp = [0_u8; 16];
    let mut tmp_out = ColumnOutput::new(&mut tmp);
    assert_eq!(
        reader.read(ChunkBytes::new(&file, 0), &mut codecs, &mut tmp_out, 4),
        Err(ReadError::DictionaryNotRead)
    );

    let mut dict_buf = vec![0_u8; 65_600 * 4];
    let mut dict_out = ColumnOutput::new(&mut dict_buf);
    let dict_stepress = reader
        .read_dictionary(ChunkBytes::new(&file, 0), &mut codecs, &mut dict_out)
        .unwrap();
    assert_eq!(
        (dict_stepress.row_count(), dict_stepress.stopped()),
        (65_600, Stopped::Done)
    );
    assert_eq!(
        reader.dictionary_code_width(),
        Some(parkay::read::column::DictionaryCodeWidth::U32)
    );

    let row_count = usize::try_from(chunk.value_count()).unwrap();
    let mut code_buf = vec![0_u8; row_count * 4];
    let mut code_out = ColumnOutput::new(&mut code_buf);
    let read_progress = reader
        .read(
            ChunkBytes::new(&file, 0),
            &mut codecs,
            &mut code_out,
            u32::try_from(row_count).unwrap(),
        )
        .unwrap();
    assert_eq!(read_progress.row_count() as usize, row_count);

    let dict_ptr = dict_buf.as_ptr();
    let code_ptr = code_buf.as_ptr();
    let dict_array = Int32Array::new(ScalarBuffer::<i32>::from(Buffer::from_vec(dict_buf)), None);
    let keys = UInt32Array::new(ScalarBuffer::<u32>::from(Buffer::from_vec(code_buf)), None);
    let arr = DictionaryArray::<UInt32Type>::try_new(keys, Arc::new(dict_array)).unwrap();
    assert_eq!(arr.values().to_data().buffers()[0].as_ptr(), dict_ptr);
    assert_eq!(arr.keys().to_data().buffers()[0].as_ptr(), code_ptr);
    let typed = arr.downcast_dict::<Int32Array>().unwrap();
    for (i, &want) in values.iter().enumerate() {
        assert_eq!(typed.value(i), want);
    }

    assert_zero_copy_string_dict(40, 1, &mut codecs);
    assert_zero_copy_string_dict(400, 2, &mut codecs);
}

#[test]
fn dictionary_incremental_missing_bytes_and_skipping() {
    let rows = with_run_nulls(dict_strings(700, 23, 401), 402);
    let file = write_file(
        "optional binary a",
        std::slice::from_ref(&rows),
        dict_properties(Compression::SNAPPY, WriterVersion::PARQUET_1_0),
    );
    let chunk = chunk_of(&open_file(&file), 0).unwrap();
    let expected = arrow_nullable_at::<ByteArrayType>(&file, 0, 0);

    // 1. Incremental MissingBytes: feed only what the reader asks for.
    let mut codecs = Codecs::new();
    {
        let mut reader = ColumnReader::new();
        reader.begin(&chunk, &Limits::new(), ReadOptions::new());
        let mut window = 0..0_usize;
        let mut decoded = Vec::new();
        let mut values = vec![0_u8; 128];
        let mut offsets = vec![0_u8; 50 * 4];
        let mut validity = vec![0_u8; 49_usize.div_ceil(8)];
        loop {
            let mut out = ColumnOutput::new(&mut values)
                .with_offsets(&mut offsets)
                .with_validity(&mut validity);
            let bytes = ChunkBytes::new(&file[window.clone()], window.start as u64);
            let progress = reader.read(bytes, &mut codecs, &mut out, 49).unwrap();
            let n = progress.row_count() as usize;
            if n > 0 {
                let used = usize::try_from(out.values_size()).unwrap();
                let (batch, _) = super::support::unpack_nullable_byte_array_rows(
                    &values[..used],
                    &offsets,
                    &validity,
                    n,
                );
                decoded.extend(batch);
            }
            match progress.stopped() {
                Stopped::Done => {}
                Stopped::ChunkEnd => break,
                Stopped::MissingBytes { start, end } => {
                    window = usize::try_from(start).unwrap()..usize::try_from(end).unwrap();
                }
                Stopped::OutputFull { needed, .. } => {
                    if n == 0 {
                        values.resize(needed as usize, 0);
                    }
                }
            }
        }
        assert_eq!(decoded, expected);
    }

    // 2. Interleaved skip + read across pages (including partial skip inside a dictionary
    // page before the dictionary itself was ever loaded).
    {
        let mut reader = ColumnReader::new();
        reader.begin(&chunk, &Limits::new(), ReadOptions::new());
        let mut pos = 0_usize;
        let plan = [37_u32, 200, 15, 290, 50, 108];
        for (step_idx, &count) in plan.iter().enumerate() {
            if step_idx % 2 == 0 {
                let p = reader
                    .skip(ChunkBytes::new(&file, 0), &mut codecs, count)
                    .unwrap();
                assert_eq!(p.row_count(), count);
            } else {
                let mut vals = vec![0_u8; 32 * 1024];
                let mut offs = vec![0_u8; (count as usize + 1) * 4];
                let mut val = vec![0_u8; (count as usize).div_ceil(8)];
                let mut out = ColumnOutput::new(&mut vals)
                    .with_offsets(&mut offs)
                    .with_validity(&mut val);
                let p = reader
                    .read(ChunkBytes::new(&file, 0), &mut codecs, &mut out, count)
                    .unwrap();
                assert_eq!(p.row_count(), count);
                let used = usize::try_from(out.values_size()).unwrap();
                let (got, _) = super::support::unpack_nullable_byte_array_rows(
                    &vals[..used],
                    &offs,
                    &val,
                    count as usize,
                );
                assert_eq!(got, &expected[pos..pos + count as usize]);
            }
            pos += count as usize;
        }
    }

    // 3. Whole-chunk skip never reads or verifies the dictionary page body.
    let mut damaged_dict = file.clone();
    let start = usize::try_from(chunk.byte_range().start).unwrap();
    for b in &mut damaged_dict[start + 30..start + 40] {
        *b ^= 0xFF;
    }
    let mut skip_reader = ColumnReader::new();
    skip_reader.begin(&chunk, &Limits::new(), ReadOptions::new());
    let skipped = skip_reader
        .skip(ChunkBytes::new(&damaged_dict, 0), &mut codecs, 700)
        .unwrap();
    assert_eq!(
        (skipped.row_count(), skipped.stopped()),
        (700, Stopped::Done)
    );
}

/// Reads expected values for a column chunk via `arrow-rs` in uniform `Option<Vec<u8>>`
/// form for corpus-wide parity checks.
pub(super) fn arrow_expected_rows(
    file: &[u8],
    rg: usize,
    col: usize,
    phys: PhysicalType,
    nullable: bool,
    value_size: Option<usize>,
    is_decimal: bool,
) -> Vec<Option<Vec<u8>>> {
    // Converted columns: `INT96` as arrow-rs's nanosecond timestamps, and byte-array
    // decimals as its `Decimal128`/`Decimal256` integers.
    let slot = (rg, col);
    match (phys, is_decimal) {
        (PhysicalType::Int32, _) if matches!(value_size, Some(1 | 2)) => {
            let size = value_size.unwrap();
            return arrow_rows_at::<Int32Type>(file, slot, nullable, |value| {
                value.to_le_bytes()[..size].to_vec()
            });
        }
        (PhysicalType::Int96, _) => {
            return arrow_rows_at::<Int96Type>(file, slot, nullable, int96_output);
        }
        (PhysicalType::ByteArray, true) => {
            let size = value_size.unwrap();
            return arrow_rows_at::<ByteArrayType>(file, slot, nullable, |value| {
                decimal_output(value.data(), size)
            });
        }
        (PhysicalType::FixedLenByteArray, true) => {
            let size = value_size.unwrap();
            return arrow_rows_at::<FixedLenByteArrayType>(file, slot, nullable, |value| {
                decimal_output(value.data(), size)
            });
        }
        _ => {}
    }
    match (phys, nullable) {
        (PhysicalType::Int32, true) => arrow_nullable_at::<Int32Type>(file, rg, col),
        (PhysicalType::Int32, false) => arrow_values_at::<Int32Type>(file, rg, col)
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| Some(c.to_vec()))
            .collect(),
        (PhysicalType::Int64, true) => arrow_nullable_at::<Int64Type>(file, rg, col),
        (PhysicalType::Int64, false) => arrow_values_at::<Int64Type>(file, rg, col)
            .as_chunks::<8>()
            .0
            .iter()
            .map(|c| Some(c.to_vec()))
            .collect(),
        (PhysicalType::Float, true) => arrow_nullable_at::<FloatType>(file, rg, col),
        (PhysicalType::Float, false) => arrow_values_at::<FloatType>(file, rg, col)
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| Some(c.to_vec()))
            .collect(),
        (PhysicalType::Double, true) => arrow_nullable_at::<DoubleType>(file, rg, col),
        (PhysicalType::Double, false) => arrow_values_at::<DoubleType>(file, rg, col)
            .as_chunks::<8>()
            .0
            .iter()
            .map(|c| Some(c.to_vec()))
            .collect(),
        (PhysicalType::ByteArray, true) => arrow_nullable_at::<ByteArrayType>(file, rg, col),
        (PhysicalType::ByteArray, false) => arrow_byte_arrays_at(file, rg, col)
            .into_iter()
            .map(Some)
            .collect(),
        (PhysicalType::FixedLenByteArray, true) => {
            arrow_nullable_at::<FixedLenByteArrayType>(file, rg, col)
        }
        (PhysicalType::FixedLenByteArray, false) => {
            let width = value_size.unwrap();
            arrow_values_at::<FixedLenByteArrayType>(file, rg, col)
                .chunks_exact(width)
                .map(|c| Some(c.to_vec()))
                .collect()
        }
        _ => unreachable!(),
    }
}

/// Checks that a `BOOLEAN` chunk of a parquet-testing file reads what arrow-rs reads from
/// the chunk at `(row group, column)`, and returns whether it was read: a page in an
/// encoding Parkay does not read (none of the files has one) must say so.
fn booleans_match_arrow_rs(
    file: &[u8],
    chunk: &Chunk,
    (row_group, column): (usize, usize),
    label: &str,
) -> bool {
    let nullable = chunk.definition_level_max() > 0;
    match read_rows(file, chunk, 37, 64, ReadOptions::new()) {
        Ok((got, _)) => {
            let slot = (row_group, column);
            let expected =
                arrow_rows_at::<BoolType>(file, slot, nullable, |&value| boolean_output(value));
            assert_eq!(got, expected, "{label}");
            true
        }
        Err(ReadError::Page {
            source: parkay::read::column::PageReadError::Unsupported(Unsupported::Encoding(_)),
            ..
        }) => false,
        Err(other) => panic!("{label}: unexpected {other:?}"),
    }
}

#[test]
fn parquet_testing_all_supported_columns_match_arrow_rs() {
    let dir = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../testdata/parquet-testing/data");
    let mut entries: Vec<_> = std::fs::read_dir(&dir)
        .unwrap()
        .filter_map(Result::ok)
        .map(|e| e.path())
        .filter(|p| p.extension().and_then(|e| e.to_str()) == Some("parquet"))
        .collect();
    entries.sort();

    let mut tally = SweepTally::default();

    for path in entries {
        let name = path.file_name().unwrap().to_str().unwrap();
        if name.contains("corrupt-checksum")
            || name == "nation.dict-malformed.parquet"
            || name.starts_with("empty_data_pages_")
        {
            continue;
        }
        let file = std::fs::read(&path).unwrap();
        if parquet::file::reader::SerializedFileReader::new(bytes::Bytes::copy_from_slice(&file))
            .is_err()
        {
            continue;
        }
        let opened = open_file(&file);
        tally.files += 1;
        for rg in 0..opened.metadata.row_group_count() {
            for col in 0..opened.schema.column_count() {
                let node = opened.schema.column(col).unwrap();
                let Ok(chunk) = chunk_at(&opened, rg, col) else {
                    continue;
                };
                if chunk.repetition_level_max() > 0 {
                    // Repeated columns are swept against arrow-rs in `columns::lists`.
                    continue;
                }
                let nullable = chunk.definition_level_max() > 0;
                let phys = node.physical_type().unwrap();
                if chunk.values_layout(ReadOptions::new()) == ValuesLayout::Bitmap {
                    let label = format!("{name}: rg {rg} col {col}");
                    let slot = (rg as usize, col as usize);
                    tally.boolean +=
                        usize::from(booleans_match_arrow_rs(&file, &chunk, slot, &label));
                    continue;
                }
                let got = match read_rows(&file, &chunk, 37, 64, ReadOptions::new()) {
                    Ok((got, _)) => got,
                    Err(ReadError::Page {
                        source:
                            parkay::read::column::PageReadError::Unsupported(Unsupported::Encoding(_)),
                        ..
                    }) => continue,
                    Err(other) => panic!("{name}: rg {rg} col {col} unexpected {other:?}"),
                };

                let is_decimal = matches!(node.logical_type(), Some(LogicalType::Decimal { .. }));
                let expected = arrow_expected_rows(
                    &file,
                    rg as usize,
                    col as usize,
                    phys,
                    nullable,
                    value_size(&chunk),
                    is_decimal,
                );
                assert_eq!(got, expected, "{name}: rg {rg} col {col}");
                tally.count_materialized(phys, is_decimal);

                if chunk.is_dictionary_encoded() {
                    let (got_codes, _, _) =
                        read_as_dictionary_codes(&file, &chunk, 37, 64, ReadOptions::new())
                            .unwrap_or_else(|e| {
                                panic!("{name}: rg {rg} col {col} codes failed: {e:?}")
                            });
                    assert_eq!(got_codes, expected, "{name}: rg {rg} col {col} codes");
                    tally.codes += 1;
                }
            }
        }
    }

    tally.assert_enough();
}

/// What the parquet-testing sweep compared, by kind, so a sweep that silently skips a
/// kind fails.
#[derive(Debug, Default)]
struct SweepTally {
    files: usize,
    materialized: usize,
    codes: usize,
    fixed_len_byte_array: usize,
    boolean: usize,
    int96: usize,
    byte_array_decimal: usize,
}

impl SweepTally {
    /// Counts a materialized column of `physical_type`.
    fn count_materialized(&mut self, physical_type: PhysicalType, is_decimal: bool) {
        self.materialized += 1;
        match physical_type {
            PhysicalType::FixedLenByteArray => self.fixed_len_byte_array += 1,
            PhysicalType::Int96 => self.int96 += 1,
            _ => {}
        }
        let is_byte_array = matches!(
            physical_type,
            PhysicalType::ByteArray | PhysicalType::FixedLenByteArray
        );
        if is_decimal && is_byte_array {
            self.byte_array_decimal += 1;
        }
    }

    fn assert_enough(&self) {
        assert!(self.files >= 35, "{self:?}");
        assert!(self.materialized >= 80, "{self:?}");
        assert!(self.codes >= 10, "{self:?}");
        assert!(self.fixed_len_byte_array >= 1, "{self:?}");
        assert!(self.boolean >= 1, "{self:?}");
        assert!(self.int96 >= 3, "{self:?}");
        assert!(self.byte_array_decimal >= 3, "{self:?}");
    }
}

/// Reads dictionary codes for a required chunk until it ends, mapping each code back to
/// its entry in `dictionary_entries`.
fn read_required_codes_to_end(
    reader: &mut ColumnReader,
    codecs: &mut Codecs,
    file: &[u8],
    dictionary_entries: &[Vec<u8>],
) -> Vec<Vec<u8>> {
    let code_size = reader.dictionary_code_width().unwrap().bytes() as usize;
    let batch_rows = 97_u32;
    let mut code_buffer = vec![0_u8; batch_rows as usize * code_size];
    let mut rows = Vec::new();
    loop {
        let mut out = ColumnOutput::new(&mut code_buffer);
        let progress = reader
            .read(ChunkBytes::new(file, 0), codecs, &mut out, batch_rows)
            .unwrap();
        let written = &code_buffer[..progress.row_count() as usize * code_size];
        for code_bytes in written.chunks_exact(code_size) {
            let index = match code_size {
                1 => usize::from(code_bytes[0]),
                2 => usize::from(u16::from_le_bytes(code_bytes.try_into().unwrap())),
                _ => usize::try_from(u32::from_le_bytes(code_bytes.try_into().unwrap())).unwrap(),
            };
            rows.push(dictionary_entries[index].clone());
        }
        match progress.stopped() {
            Stopped::Done => {}
            Stopped::ChunkEnd => return rows,
            other => panic!("unexpected stop in read: {other:?}"),
        }
    }
}

/// Regression: in dictionary-codes mode a compressed `BYTE_ARRAY` dictionary was
/// decompressed into the same scratch buffer a partial `skip` decompresses a data page
/// into, so either call could overwrite the other's bytes and later calls decoded the
/// wrong page (wrong codes with no error, or garbage dictionary entries).
#[test]
fn dictionary_codes_skip_around_read_dictionary_keeps_both_pages() {
    let skip_count = 10_u32;
    for (distinct, version) in [
        (200, WriterVersion::PARQUET_1_0),
        (2_000, WriterVersion::PARQUET_1_0),
        (2_000, WriterVersion::PARQUET_2_0),
        (20_000, WriterVersion::PARQUET_1_0),
    ] {
        let rows = dict_strings(30_000, distinct, 7);
        let file = write_file(
            "required binary a",
            std::slice::from_ref(&rows),
            dict_properties(Compression::SNAPPY, version),
        );
        let chunk = chunk_of(&open_file(&file), 0).unwrap();
        assert!(chunk.is_dictionary_encoded());
        let expected = arrow_byte_arrays_at(&file, 0, 0);
        let expected_after_skip = &expected[skip_count as usize..];
        let options = ReadOptions::new().with_dictionary_codes(true);
        let mut codecs = Codecs::new();

        // A partial skip decompresses the first data page, then the dictionary loads.
        {
            let mut reader = ColumnReader::new();
            reader.begin(&chunk, &Limits::new(), options);
            let skipped = reader
                .skip(ChunkBytes::new(&file, 0), &mut codecs, skip_count)
                .unwrap();
            assert_eq!(skipped.row_count(), skip_count);
            let entries =
                decode_dictionary_entries(&mut reader, &mut codecs, &file, &chunk, 1 << 22)
                    .unwrap();
            let got = read_required_codes_to_end(&mut reader, &mut codecs, &file, &entries);
            assert_eq!(got, expected_after_skip, "skip first, distinct {distinct}");
        }

        // The dictionary stops partway on a full values buffer, a partial skip runs, and
        // the dictionary resumes.
        let mut reader = ColumnReader::new();
        reader.begin(&chunk, &Limits::new(), options);
        let mut dictionary_values = vec![0_u8; 64];
        let mut dictionary_offsets = vec![0_u8; 4];
        let mut entries = Vec::new();
        let mut skipped = false;
        loop {
            let mut out =
                ColumnOutput::new(&mut dictionary_values).with_offsets(&mut dictionary_offsets);
            match reader.read_dictionary(ChunkBytes::new(&file, 0), &mut codecs, &mut out) {
                Ok(progress) => {
                    let row_count = progress.row_count() as usize;
                    let used = usize::try_from(out.values_size()).unwrap();
                    entries.extend(unpack_byte_array_rows(
                        &dictionary_values[..used],
                        &dictionary_offsets,
                        row_count,
                    ));
                    match progress.stopped() {
                        Stopped::Done => break,
                        Stopped::OutputFull { needed, .. } => {
                            if !skipped && row_count > 0 {
                                let skip_progress = reader
                                    .skip(ChunkBytes::new(&file, 0), &mut codecs, skip_count)
                                    .unwrap();
                                assert_eq!(skip_progress.row_count(), skip_count);
                                skipped = true;
                            }
                            if row_count == 0 {
                                dictionary_values.resize(needed as usize, 0);
                            }
                        }
                        other => panic!("unexpected stop in read_dictionary: {other:?}"),
                    }
                }
                Err(ReadError::OffsetsTooSmall { needed, .. }) => {
                    dictionary_offsets.resize(usize::try_from(needed).unwrap(), 0);
                }
                Err(err) => panic!("read_dictionary failed, distinct {distinct}: {err}"),
            }
        }
        assert!(
            skipped,
            "dictionary never stopped partway, distinct {distinct}"
        );
        assert_eq!(
            entries.len(),
            reader.dictionary_value_count().unwrap() as usize
        );
        let got = read_required_codes_to_end(&mut reader, &mut codecs, &file, &entries);
        assert_eq!(
            got, expected_after_skip,
            "skip between, distinct {distinct}"
        );
    }
}

#[test]
fn dictionary_byte_array_output_full_reports_remaining_chunk_bytes() {
    // Exercise both `RleChunk::Repeated` and `RleChunk::Values` (bit-packed), and both
    // short-slot (<= 32 bytes) and long-entry (> 32 bytes) dictionaries.
    let cases: [(&str, Vec<ByteArray>, usize); 4] = [
        (
            "repeated_short",
            vec![ByteArray::from("repeated_entry_12345"); 40],
            45, // fits 2 * 20 = 40 bytes, 38 remain in the repeated run
        ),
        (
            "repeated_long",
            vec![ByteArray::from("repeated_long_entry_exceeding_32_bytes_0123456789"); 30],
            110, // fits 2 * 49 = 98 bytes, 28 remain in the repeated run
        ),
        (
            "values_short",
            (0..64)
                .map(|i| {
                    let s = match i % 4 {
                        0 => "alpha_00",
                        1 => "beta_00001",
                        2 => "gamma_000002",
                        _ => "delta_00000003",
                    };
                    ByteArray::from(s)
                })
                .collect(),
            35, // fits first few values, stops mid bit-packed chunk
        ),
        (
            "values_long",
            (0..64)
                .map(|i| {
                    let s = match i % 4 {
                        0 => "long_alpha_entry_exceeding_thirty_two_bytes_00000",
                        1 => "long_beta_entry_exceeding_thirty_two_bytes_0000001",
                        2 => "long_gamma_entry_exceeding_thirty_two_bytes_00000002",
                        _ => "long_delta_entry_exceeding_thirty_two_bytes_000000003",
                    };
                    ByteArray::from(s)
                })
                .collect(),
            120,
        ),
    ];

    for (label, values, initial_cap) in cases {
        let expected: Vec<Vec<u8>> = values.iter().map(|v| v.data().to_vec()).collect();
        let props = dict_properties(Compression::UNCOMPRESSED, WriterVersion::PARQUET_2_0)
            .set_data_page_row_count_limit(10_000)
            .set_data_page_size_limit(1 << 20);
        let file = write_file("required binary a (STRING)", &[values], props);
        let chunk = chunk_of(&open_file(&file), 0).unwrap();
        assert!(chunk.is_dictionary_encoded(), "{label}");

        let mut reader = ColumnReader::new();
        let mut codecs = Codecs::new();
        reader.begin(&chunk, &Limits::new(), ReadOptions::new());

        let mut values_buf = vec![0_u8; initial_cap];
        let mut offsets_buf = vec![0_u8; (expected.len() + 1) * 4];
        let mut collected = Vec::new();
        let mut saw_chunk_needed = false;

        while collected.len() < expected.len() {
            let ask = u32::try_from(expected.len() - collected.len()).unwrap();
            let mut out = ColumnOutput::new(&mut values_buf).with_offsets(&mut offsets_buf);
            let progress = reader
                .read(ChunkBytes::new(&file, 0), &mut codecs, &mut out, ask)
                .unwrap();
            let rows = progress.row_count() as usize;
            let written = usize::try_from(out.values_size()).unwrap();
            collected.extend(unpack_byte_array_rows(
                &values_buf[..written],
                &offsets_buf,
                rows,
            ));
            match progress.stopped() {
                Stopped::Done | Stopped::ChunkEnd => break,
                Stopped::OutputFull { buffer, needed } => {
                    assert_eq!(buffer, OutputBuffer::Values, "{label}");
                    let remaining_total: usize =
                        expected[collected.len()..].iter().map(Vec::len).sum();
                    let next_len = expected[collected.len()].len();
                    if !saw_chunk_needed {
                        assert!(
                            (needed as usize) > next_len,
                            "{label}: needed ({needed}) should cover remaining chunk, not just next string ({next_len})"
                        );
                        assert_eq!(
                            needed as usize, remaining_total,
                            "{label}: single RLE chunk should report exact remaining chunk bytes"
                        );
                        saw_chunk_needed = true;
                    }
                    assert!((needed as usize) >= next_len, "{label}");
                    if rows == 0 {
                        values_buf.resize(needed as usize, 0);
                    }
                }
                Stopped::MissingBytes { .. } => panic!("whole file given"),
            }
        }
        assert!(saw_chunk_needed, "{label}: expected OutputFull");
        assert_eq!(collected, expected, "{label}");
    }
}

fn check_min_code_width_case(
    label: &str,
    file: &[u8],
    dict_entries: usize,
    expected_rows: &[Option<i32>],
    width_matrix: &[(
        parkay::read::column::DictionaryCodeWidth,
        parkay::read::column::DictionaryCodeWidth,
    )],
    codecs: &mut Codecs,
) {
    use parkay::read::column::DictionaryCodeWidth;

    let chunk = chunk_of(&open_file(file), 0).unwrap();
    assert!(chunk.is_dictionary_encoded(), "{label}");
    let row_count = usize::try_from(chunk.value_count()).unwrap();

    for &(min_width, expected_width) in width_matrix {
        let mut reader = ColumnReader::new();
        let opts = ReadOptions::new()
            .with_dictionary_codes(true)
            .with_min_dictionary_code_width(min_width);
        assert_eq!(opts.min_dictionary_code_width(), min_width);
        reader.begin(&chunk, &Limits::new(), opts);

        let mut dict_buf = vec![0_u8; dict_entries * 4];
        let mut dict_out = ColumnOutput::new(&mut dict_buf);
        let dp = reader
            .read_dictionary(ChunkBytes::new(file, 0), codecs, &mut dict_out)
            .unwrap();
        assert_eq!(dp.stopped(), Stopped::Done, "{label} {min_width:?}");
        assert_eq!(
            reader.dictionary_code_width(),
            Some(expected_width),
            "{label} min={min_width:?}"
        );

        let code_size = expected_width.bytes() as usize;
        let mut code_buf = vec![0_u8; row_count * code_size];
        let mut validity = vec![0_u8; row_count.div_ceil(8)];
        let mut out = if chunk.is_leaf_nullable() {
            ColumnOutput::new(&mut code_buf).with_validity(&mut validity)
        } else {
            ColumnOutput::new(&mut code_buf)
        };
        let rp = reader
            .read(
                ChunkBytes::new(file, 0),
                codecs,
                &mut out,
                u32::try_from(row_count).unwrap(),
            )
            .unwrap();
        assert_eq!(rp.row_count() as usize, row_count, "{label} {min_width:?}");

        let dict_vals: Vec<i32> = dict_buf
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| i32::from_le_bytes(*c))
            .collect();
        let indices: Vec<usize> = match expected_width {
            DictionaryCodeWidth::U8 => code_buf.iter().map(|&b| usize::from(b)).collect(),
            DictionaryCodeWidth::U16 => code_buf
                .as_chunks::<2>()
                .0
                .iter()
                .map(|c| usize::from(u16::from_le_bytes(*c)))
                .collect(),
            DictionaryCodeWidth::U32 => code_buf
                .as_chunks::<4>()
                .0
                .iter()
                .map(|c| usize::try_from(u32::from_le_bytes(*c)).unwrap())
                .collect(),
        };

        for (i, want) in expected_rows.iter().enumerate() {
            if chunk.is_leaf_nullable() {
                let valid = (validity[i >> 3] >> (i & 7)) & 1 != 0;
                assert_eq!(valid, want.is_some(), "{label} {min_width:?} row {i}");
            }
            if let Some(v) = want {
                assert_eq!(dict_vals[indices[i]], *v, "{label} {min_width:?} row {i}");
            }
        }
    }
}

#[test]
fn min_dictionary_code_width_widens_without_truncating() {
    use parkay::read::column::DictionaryCodeWidth;

    let small: Vec<i32> = (0..600_i32).map(|i| i % 40).collect();
    let medium: Vec<i32> = (0..1_200_i32).map(|i| i % 400).collect();
    let mut large: Vec<i32> = (0..65_600_i32).collect();
    large.extend(0..200_i32);
    let small_nullable: Vec<Option<i32>> = (0..600_i32)
        .map(|i| (i % 5 != 0).then_some(i % 40))
        .collect();

    let props = || {
        WriterProperties::builder()
            .set_writer_version(WriterVersion::PARQUET_2_0)
            .set_dictionary_enabled(true)
            .set_dictionary_page_size_limit(4 * 1024 * 1024)
            .set_compression(Compression::LZ4_RAW)
    };

    let mut codecs = Codecs::new();
    let small_opt: Vec<Option<i32>> = small.iter().copied().map(Some).collect();
    let medium_opt: Vec<Option<i32>> = medium.iter().copied().map(Some).collect();
    let large_opt: Vec<Option<i32>> = large.iter().copied().map(Some).collect();

    check_min_code_width_case(
        "small_required",
        &write_file("required int32 a", std::slice::from_ref(&small), props()),
        40,
        &small_opt,
        &[
            (DictionaryCodeWidth::U8, DictionaryCodeWidth::U8),
            (DictionaryCodeWidth::U16, DictionaryCodeWidth::U16),
            (DictionaryCodeWidth::U32, DictionaryCodeWidth::U32),
        ],
        &mut codecs,
    );
    check_min_code_width_case(
        "medium_required",
        &write_file("required int32 a", std::slice::from_ref(&medium), props()),
        400,
        &medium_opt,
        &[
            (DictionaryCodeWidth::U8, DictionaryCodeWidth::U16),
            (DictionaryCodeWidth::U16, DictionaryCodeWidth::U16),
            (DictionaryCodeWidth::U32, DictionaryCodeWidth::U32),
        ],
        &mut codecs,
    );
    check_min_code_width_case(
        "large_required",
        &write_file("required int32 a", std::slice::from_ref(&large), props()),
        65_600,
        &large_opt,
        &[
            (DictionaryCodeWidth::U8, DictionaryCodeWidth::U32),
            (DictionaryCodeWidth::U16, DictionaryCodeWidth::U32),
            (DictionaryCodeWidth::U32, DictionaryCodeWidth::U32),
        ],
        &mut codecs,
    );
    check_min_code_width_case(
        "small_nullable",
        &write_file(
            "optional int32 a",
            std::slice::from_ref(&small_nullable),
            props(),
        ),
        40,
        &small_nullable,
        &[
            (DictionaryCodeWidth::U8, DictionaryCodeWidth::U8),
            (DictionaryCodeWidth::U16, DictionaryCodeWidth::U16),
            (DictionaryCodeWidth::U32, DictionaryCodeWidth::U32),
        ],
        &mut codecs,
    );
}

fn read_all_fixed(file: &[u8], row_count: usize, width: usize, codecs: &mut Codecs) -> Vec<u8> {
    let chunk = chunk_of(&open_file(file), 0).unwrap();
    let mut reader = ColumnReader::new();
    reader.begin(&chunk, &Limits::new(), ReadOptions::new());
    let mut dst = vec![0_u8; row_count * width];
    let mut out = ColumnOutput::new(&mut dst);
    reader
        .read(
            ChunkBytes::new(file, 0),
            codecs,
            &mut out,
            u32::try_from(row_count).unwrap(),
        )
        .unwrap();
    dst
}

#[test]
fn small_dictionary_fixed_width_gather_matches_all_widths() {
    // Exercises FixedGather::try_emit_packed in-register SIMD gather for W = 1, 2, 4, 8
    // across Table16 (<= 16 bytes) and Table64 (17..=64 bytes) dictionary sizes.
    let props = || {
        WriterProperties::builder()
            .set_writer_version(WriterVersion::PARQUET_2_0)
            .set_dictionary_enabled(true)
            .set_compression(Compression::UNCOMPRESSED)
    };
    let mut codecs = Codecs::new();

    for card in [3_i32, 12, 60] {
        let vals: Vec<i32> = (0..1_000_i32).map(|i| ((i * 13) % card) - 30).collect();
        let file = write_file(
            "required int32 a (INT_8)",
            std::slice::from_ref(&vals),
            props(),
        );
        let dst = read_all_fixed(&file, vals.len(), 1, &mut codecs);
        let got: Vec<i32> = dst.iter().map(|&b| i32::from(b.cast_signed())).collect();
        assert_eq!(got, vals, "INT_8 card={card}");
    }

    for card in [6_i32, 28] {
        let vals: Vec<i32> = (0..1_000_i32)
            .map(|i| ((i * 29) % card) * 100 - 1000)
            .collect();
        let file = write_file(
            "required int32 a (INT_16)",
            std::slice::from_ref(&vals),
            props(),
        );
        let dst = read_all_fixed(&file, vals.len(), 2, &mut codecs);
        let got: Vec<i32> = dst
            .as_chunks::<2>()
            .0
            .iter()
            .map(|c| i32::from(i16::from_le_bytes(*c)))
            .collect();
        assert_eq!(got, vals, "INT_16 card={card}");
    }

    for card in [4_i32, 15] {
        let vals: Vec<i32> = (0..1_000_i32)
            .map(|i| ((i * 7) % card) * 100_000 - 500_000)
            .collect();
        let file = write_file("required int32 a", std::slice::from_ref(&vals), props());
        let dst = read_all_fixed(&file, vals.len(), 4, &mut codecs);
        let got: Vec<i32> = dst
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| i32::from_le_bytes(*c))
            .collect();
        assert_eq!(got, vals, "INT32 card={card}");
    }

    for card in [2_i64, 7] {
        let vals: Vec<i64> = (0..1_000_i64)
            .map(|i| ((i * 11) % card) * 1_000_000_000_000 - 3_000_000_000_000)
            .collect();
        let file = write_file("required int64 a", std::slice::from_ref(&vals), props());
        let dst = read_all_fixed(&file, vals.len(), 8, &mut codecs);
        let got: Vec<i64> = dst
            .as_chunks::<8>()
            .0
            .iter()
            .map(|c| i64::from_le_bytes(*c))
            .collect();
        assert_eq!(got, vals, "INT64 card={card}");
    }
}
