//! Required and nullable PLAIN `BYTE_ARRAY` column chunk tests: round-trip against
//! arrow-rs, zero-copy Arrow `StringArray`/`BinaryArray` handoff, `Stopped::OutputFull`,
//! UTF-8 validation (`simdutf8`), skipping, incremental fetches, `parquet-testing`
//! fixtures, and damaged-chunk property tests.

use arrow_array::{Array, BinaryArray, StringArray};
use arrow_buffer::{BooleanBuffer, Buffer, MutableBuffer, NullBuffer, OffsetBuffer, ScalarBuffer};
use parkay::Limits;
use parkay::column::{
    ChunkBytes, Codecs, ColumnOutput, ColumnReader, ReadError, ReadOptions, Stopped, Unsupported,
};
use parkay::metadata::PhysicalType;
use parquet::basic::Compression;
use parquet::data_type::{ByteArray, ByteArrayType};
use parquet::file::properties::WriterVersion;
use proptest::prelude::*;

use super::support::{
    arrow_byte_arrays_at, arrow_nullable_at, assert_round_trip, chunk_at, chunk_of, codecs,
    open_file, parquet_testing_file, properties, read_byte_array_chunk,
    read_byte_array_chunk_incrementally, read_nullable_byte_array_chunk, sequence,
    unpack_byte_array_rows, unpack_nullable_byte_array_rows, with_nulls, with_run_nulls,
    write_file,
};

fn variable_utf8_values(count: usize, seed: u64) -> Vec<ByteArray> {
    let alphabet = [
        "a",
        "bc",
        "hello",
        "",
        "2026-11-27",
        "café",
        "日本語",
        "rust🦀",
        "a_slightly_longer_identifier_0123456789",
    ];
    sequence(count, seed)
        .map(|r| {
            let base = alphabet[usize::from((r & 0xFF) as u8) % alphabet.len()];
            if (r >> 8).trailing_zeros() >= 4 {
                let repeats = usize::from(((r >> 12) & 7) as u8) + 1;
                ByteArray::from(base.repeat(repeats).into_bytes())
            } else {
                ByteArray::from(base.as_bytes())
            }
        })
        .collect()
}

fn constant_length_values(count: usize, len: usize, seed: u64) -> Vec<ByteArray> {
    sequence(count, seed)
        .map(|r| {
            let buf: Vec<u8> = (0..len)
                .map(|i| b'a' + (((r.wrapping_add(i as u64 * 17)) % 26) as u8))
                .collect();
            ByteArray::from(buf)
        })
        .collect()
}

fn raw_binary_values(count: usize, seed: u64) -> Vec<ByteArray> {
    sequence(count, seed)
        .map(|r| {
            let len = usize::from((r & 0xFF) as u8) % 24;
            let bytes: Vec<u8> = (0..len)
                .map(|i| {
                    let byte = ((r >> ((i & 7) * 8)) & 0xFF) as u8;
                    byte.wrapping_add(u8::try_from(i).unwrap_or(0).wrapping_mul(31))
                })
                .collect();
            ByteArray::from(bytes)
        })
        .collect()
}

/// Reads a whole single-chunk file directly into caller-owned Arrow `MutableBuffer`s and
/// returns `(values_buf, offsets_buf, validity_buf, values_ptr, offsets_ptr, validity_ptr)`.
fn read_into_arrow_buffers(
    file: &[u8],
    rows: usize,
    total_bytes: usize,
    nullable: bool,
    expected_nulls: u32,
    options: ReadOptions,
) -> (
    MutableBuffer,
    MutableBuffer,
    Option<MutableBuffer>,
    *const u8,
    *const u8,
    Option<*const u8>,
) {
    let chunk = chunk_of(&open_file(file), 0).unwrap();
    assert_eq!(chunk.physical_type(), PhysicalType::ByteArray);
    assert_eq!(chunk.value_size(), None);

    let mut values_buf = MutableBuffer::from_len_zeroed(total_bytes);
    let mut offsets_buf = MutableBuffer::from_len_zeroed((rows + 1) * size_of::<i32>());
    let mut validity_buf = nullable.then(|| MutableBuffer::from_len_zeroed(rows.div_ceil(8)));
    let values_ptr = values_buf.as_ptr();
    let offsets_ptr = offsets_buf.as_ptr();
    let validity_ptr = validity_buf.as_ref().map(MutableBuffer::as_ptr);

    let mut reader = ColumnReader::new();
    reader.begin(&chunk, &Limits::new(), options);
    let mut output =
        ColumnOutput::new(values_buf.as_slice_mut()).with_offsets(offsets_buf.as_slice_mut());
    if let Some(validity) = validity_buf.as_mut() {
        output = output.with_validity(validity.as_slice_mut());
    }
    let progress = reader
        .read(
            ChunkBytes::new(file, 0),
            &mut Codecs::new(),
            &mut output,
            u32::try_from(rows).unwrap(),
        )
        .unwrap();
    assert_eq!(
        (
            progress.row_count(),
            progress.null_count(),
            progress.stopped()
        ),
        (u32::try_from(rows).unwrap(), expected_nulls, Stopped::Done)
    );
    assert_eq!(output.values_size(), total_bytes as u64);
    (
        values_buf,
        offsets_buf,
        validity_buf,
        values_ptr,
        offsets_ptr,
        validity_ptr,
    )
}

#[test]
fn required_and_nullable_byte_array_columns_match_arrow_rs() {
    for compression in codecs() {
        for version in [WriterVersion::PARQUET_1_0, WriterVersion::PARQUET_2_0] {
            let props = || properties(compression).set_writer_version(version);

            let required_groups = [
                variable_utf8_values(1000, 501),
                constant_length_values(700, 10, 502),
                raw_binary_values(650, 503),
                vec![ByteArray::from("")],
                vec![],
            ];
            assert_round_trip("required binary a", &required_groups, props());

            let nullable_groups: Vec<Vec<Option<ByteArray>>> = vec![
                // All valid, all null, single valid, single null, empty chunk.
                with_nulls(variable_utf8_values(700, 510), 0, 610),
                vec![None; 700],
                vec![Some(ByteArray::from("solo"))],
                vec![None],
                vec![],
                // Sparse (2%), half (50%), dense (90%), and mixed RLE + bit-packed runs.
                with_nulls(variable_utf8_values(900, 511), 2, 611),
                with_nulls(constant_length_values(901, 8, 512), 50, 612),
                with_nulls(raw_binary_values(900, 513), 90, 613),
                with_run_nulls(variable_utf8_values(903, 514), 614),
            ];
            assert_round_trip("optional binary a", &nullable_groups, props());
        }
    }
}

#[test]
fn required_byte_array_output_is_an_arrow_string_array_without_a_copy() {
    for compression in codecs() {
        for version in [WriterVersion::PARQUET_1_0, WriterVersion::PARQUET_2_0] {
            let req_values = variable_utf8_values(900, 520);
            let req_strings: Vec<String> = req_values
                .iter()
                .map(|b| std::str::from_utf8(b.data()).unwrap().to_owned())
                .collect();
            let total_bytes: usize = req_values.iter().map(ByteArray::len).sum();
            let file = write_file(
                "required binary a (UTF8)",
                std::slice::from_ref(&req_values),
                properties(compression).set_writer_version(version),
            );
            let (values_buf, offsets_buf, _, values_ptr, offsets_ptr, _) = read_into_arrow_buffers(
                &file,
                req_values.len(),
                total_bytes,
                false,
                0,
                ReadOptions::new().with_validate_utf8(true),
            );
            let offsets = OffsetBuffer::new(ScalarBuffer::<i32>::new(
                offsets_buf.into(),
                0,
                req_values.len() + 1,
            ));
            let array = StringArray::new(offsets, Buffer::from(values_buf), None);
            assert_eq!(array, StringArray::from(req_strings));
            assert_eq!(array.value_data().as_ptr(), values_ptr);
            assert_eq!(array.value_offsets().as_ptr().cast::<u8>(), offsets_ptr);
        }
    }
}

#[test]
fn nullable_byte_array_output_is_an_arrow_binary_array_without_a_copy() {
    for compression in codecs() {
        for version in [WriterVersion::PARQUET_1_0, WriterVersion::PARQUET_2_0] {
            let opt_values = with_nulls(raw_binary_values(903, 521), 40, 621);
            let expected_nulls =
                u32::try_from(opt_values.iter().filter(|v| v.is_none()).count()).unwrap();
            let total_bytes: usize = opt_values
                .iter()
                .filter_map(|v| v.as_ref().map(ByteArray::len))
                .sum();
            let file = write_file(
                "optional binary a",
                std::slice::from_ref(&opt_values),
                properties(compression).set_writer_version(version),
            );
            let (values_buf, offsets_buf, validity_buf, values_ptr, offsets_ptr, validity_ptr) =
                read_into_arrow_buffers(
                    &file,
                    opt_values.len(),
                    total_bytes,
                    true,
                    expected_nulls,
                    ReadOptions::new(),
                );
            let offsets = OffsetBuffer::new(ScalarBuffer::<i32>::new(
                offsets_buf.into(),
                0,
                opt_values.len() + 1,
            ));
            let nulls = NullBuffer::new(BooleanBuffer::new(
                validity_buf.unwrap().into(),
                0,
                opt_values.len(),
            ));
            let array = BinaryArray::new(offsets, Buffer::from(values_buf), Some(nulls));
            let want: Vec<Option<&[u8]>> = opt_values
                .iter()
                .map(|opt| opt.as_ref().map(ByteArray::data))
                .collect();
            assert_eq!(array, BinaryArray::from(want));
            assert_eq!(array.value_data().as_ptr(), values_ptr);
            assert_eq!(array.value_offsets().as_ptr().cast::<u8>(), offsets_ptr);
            assert_eq!(
                array.nulls().unwrap().inner().inner().as_ptr(),
                validity_ptr.unwrap()
            );
        }
    }
}

#[test]
fn output_full_supports_both_flushing_and_growing_for_required_and_nullable() {
    for compression in [Compression::UNCOMPRESSED, Compression::LZ4_RAW] {
        for version in [WriterVersion::PARQUET_1_0, WriterVersion::PARQUET_2_0] {
            let props = || properties(compression).set_writer_version(version);

            // Required and nullable with tiny starting buffers (flush strategy).
            let req_rows = variable_utf8_values(1000, 530);
            let req_expected: Vec<Vec<u8>> = req_rows.iter().map(|b| b.data().to_vec()).collect();
            let req_file = write_file(
                "required binary a",
                std::slice::from_ref(&req_rows),
                props(),
            );
            let req_chunk = chunk_of(&open_file(&req_file), 0).unwrap();

            let opt_rows = with_nulls(variable_utf8_values(1000, 531), 45, 631);
            let opt_expected: Vec<Option<Vec<u8>>> = opt_rows
                .iter()
                .map(|o| o.as_ref().map(|b| b.data().to_vec()))
                .collect();
            let opt_nulls = u32::try_from(opt_rows.iter().filter(|v| v.is_none()).count()).unwrap();
            let opt_file = write_file(
                "optional binary a",
                std::slice::from_ref(&opt_rows),
                props(),
            );
            let opt_chunk = chunk_of(&open_file(&opt_file), 0).unwrap();

            for cap in [0_usize, 1, 7, 32, 128] {
                assert_eq!(
                    read_byte_array_chunk(&req_file, &req_chunk, 250, cap, ReadOptions::new())
                        .unwrap(),
                    req_expected,
                    "required flush cap={cap}"
                );
                let (got, nulls) = read_nullable_byte_array_chunk(
                    &opt_file,
                    &opt_chunk,
                    250,
                    cap,
                    ReadOptions::new(),
                )
                .unwrap();
                assert_eq!((nulls, got), (opt_nulls, opt_expected.clone()), "cap={cap}");
            }

            // Growing `values` across `Stopped::OutputFull` calls.
            let mut reader = ColumnReader::new();
            let mut codecs = Codecs::new();
            reader.begin(&opt_chunk, &Limits::new(), ReadOptions::new());
            let mut values = vec![0_u8; 16];
            let mut offsets = vec![0_u8; (opt_rows.len() + 1) * 4];
            let mut validity = vec![0_u8; opt_rows.len().div_ceil(8)];
            let (mut total_rows, mut total_nulls, mut full_events) = (0_u32, 0_u32, 0_usize);
            let target_rows = u32::try_from(opt_rows.len()).unwrap();
            loop {
                let mut output = ColumnOutput::new(&mut values)
                    .with_offsets(&mut offsets)
                    .with_validity(&mut validity);
                let progress = reader
                    .read(
                        ChunkBytes::new(&opt_file, 0),
                        &mut codecs,
                        &mut output,
                        target_rows - total_rows,
                    )
                    .unwrap();
                let written = usize::try_from(output.values_size()).unwrap();
                let rows = progress.row_count() as usize;
                let (batch_rows, batch_nulls) =
                    unpack_nullable_byte_array_rows(&values[..written], &offsets, &validity, rows);
                assert_eq!(
                    batch_rows,
                    opt_expected[total_rows as usize..total_rows as usize + rows]
                );
                assert_eq!(batch_nulls, progress.null_count());
                total_rows += progress.row_count();
                total_nulls += progress.null_count();
                match progress.stopped() {
                    Stopped::Done | Stopped::ChunkEnd => break,
                    Stopped::OutputFull { needed } => {
                        full_events += 1;
                        assert!(needed > 0);
                        values.resize((needed as usize).max(values.len() * 2), 0);
                    }
                    Stopped::MissingBytes { .. } => panic!("whole file given"),
                }
            }
            assert!(full_events > 0);
            assert_eq!((total_rows, total_nulls), (target_rows, opt_nulls));
        }
    }
}

#[test]
fn empty_strings_and_nulls_succeed_with_zero_byte_values_buffer() {
    let mut reader = ColumnReader::new();
    let mut codecs = Codecs::new();
    let mut values: [u8; 0] = [];
    let mut offsets = [0xAA_u8; 21 * 4];

    let req_file = write_file(
        "required binary a",
        &[vec![ByteArray::from(""); 20]],
        properties(Compression::UNCOMPRESSED),
    );
    reader.begin(
        &chunk_of(&open_file(&req_file), 0).unwrap(),
        &Limits::new(),
        ReadOptions::new(),
    );
    let mut req_output = ColumnOutput::new(&mut values).with_offsets(&mut offsets);
    let req_progress = reader
        .read(
            ChunkBytes::new(&req_file, 0),
            &mut codecs,
            &mut req_output,
            20,
        )
        .unwrap();
    assert_eq!(
        (
            req_progress.row_count(),
            req_progress.stopped(),
            req_output.values_size()
        ),
        (20, Stopped::Done, 0)
    );
    assert_eq!(
        unpack_byte_array_rows(&[], &offsets, 20),
        vec![Vec::<u8>::new(); 20]
    );

    let opt_empty: Vec<Option<ByteArray>> = (0..20)
        .map(|i| (i % 2 != 0).then(|| ByteArray::from("")))
        .collect();
    let opt_file = write_file(
        "optional binary a",
        &[opt_empty],
        properties(Compression::UNCOMPRESSED),
    );
    reader.begin(
        &chunk_of(&open_file(&opt_file), 0).unwrap(),
        &Limits::new(),
        ReadOptions::new(),
    );
    let mut validity = [0xAA_u8; 3];
    let mut opt_output = ColumnOutput::new(&mut values)
        .with_offsets(&mut offsets)
        .with_validity(&mut validity);
    let opt_progress = reader
        .read(
            ChunkBytes::new(&opt_file, 0),
            &mut codecs,
            &mut opt_output,
            20,
        )
        .unwrap();
    assert_eq!(
        (
            opt_progress.row_count(),
            opt_progress.null_count(),
            opt_progress.stopped(),
            opt_output.values_size()
        ),
        (20, 10, Stopped::Done, 0)
    );
}

#[test]
fn one_byte_array_batch_is_filled_from_several_chunks() {
    for compression in codecs() {
        let row_groups = [
            with_nulls(variable_utf8_values(151, 540), 0, 640),
            with_nulls(constant_length_values(53, 6, 541), 50, 641),
            vec![None; 61],
            with_run_nulls(variable_utf8_values(235, 542), 642),
        ];
        let total_rows = 500_u32;
        let file = write_file("optional binary a", &row_groups, properties(compression));
        let opened = open_file(&file);
        let mut values = vec![0xEE_u8; 1 << 16];
        let mut offsets = vec![0xAA_u8; (total_rows as usize + 1) * 4];
        let mut validity = vec![0x55_u8; (total_rows as usize).div_ceil(8)];
        let mut output = ColumnOutput::new(&mut values)
            .with_offsets(&mut offsets)
            .with_validity(&mut validity);
        let mut reader = ColumnReader::new();
        let mut codecs = Codecs::new();
        for row_group in 0..4 {
            reader.begin(
                &chunk_of(&opened, row_group).unwrap(),
                &Limits::new(),
                ReadOptions::new().with_validate_utf8(true),
            );
            let room = total_rows - output.row_count();
            let progress = reader
                .read(ChunkBytes::new(&file, 0), &mut codecs, &mut output, room)
                .unwrap();
            let expected = if output.row_count() == total_rows {
                Stopped::Done
            } else {
                Stopped::ChunkEnd
            };
            assert_eq!(progress.stopped(), expected);
        }
        assert_eq!(output.row_count(), total_rows);
        let (bytes_written, out_nulls) = (
            usize::try_from(output.values_size()).unwrap(),
            output.null_count(),
        );
        let all_expected: Vec<Option<Vec<u8>>> = row_groups
            .concat()
            .into_iter()
            .map(|o| o.map(|b| b.data().to_vec()))
            .collect();
        let (got, nulls) = unpack_nullable_byte_array_rows(
            &values[..bytes_written],
            &offsets,
            &validity,
            total_rows as usize,
        );
        assert_eq!((nulls, got), (out_nulls, all_expected));
    }
}

#[test]
fn byte_array_incremental_missing_bytes_required_and_nullable() {
    for compression in codecs() {
        for version in [WriterVersion::PARQUET_1_0, WriterVersion::PARQUET_2_0] {
            let props = || properties(compression).set_writer_version(version);
            let req = raw_binary_values(1500, 550);
            let req_expected: Vec<Option<Vec<u8>>> =
                req.iter().map(|b| Some(b.data().to_vec())).collect();
            let opt = with_nulls(raw_binary_values(1503, 551), 35, 651);
            let opt_expected: Vec<Option<Vec<u8>>> = opt
                .iter()
                .map(|o| o.as_ref().map(|b| b.data().to_vec()))
                .collect();
            let opt_nulls = u32::try_from(opt.iter().filter(|v| v.is_none()).count()).unwrap();

            for (file, batch, expected, want_nulls) in [
                (
                    write_file("required binary a", &[req], props()),
                    400_u32,
                    req_expected,
                    0_u32,
                ),
                (
                    write_file("optional binary a", &[opt], props()),
                    403_u32,
                    opt_expected,
                    opt_nulls,
                ),
            ] {
                let chunk = chunk_of(&open_file(&file), 0).unwrap();
                let (got, nulls, fetches) = read_byte_array_chunk_incrementally(
                    &file,
                    &chunk,
                    batch,
                    1 << 18,
                    ReadOptions::new(),
                )
                .unwrap();
                assert!(fetches > 4);
                assert_eq!((nulls, got), (want_nulls, expected));
            }
        }
    }
}

#[test]
fn byte_array_skip_required_nullable_and_whole_page_without_body() {
    for compression in codecs() {
        for version in [WriterVersion::PARQUET_1_0, WriterVersion::PARQUET_2_0] {
            let props = || properties(compression).set_writer_version(version);
            let rows = with_nulls(variable_utf8_values(1500, 560), 40, 660);
            let file = write_file("optional binary a", std::slice::from_ref(&rows), props());
            let chunk = chunk_of(&open_file(&file), 0).unwrap();
            let bytes = ChunkBytes::new(&file, 0);
            let mut codecs = Codecs::new();

            for (skip_first, read, skip_second) in [
                (0_u32, 10_u32, 5_u32),
                (299, 2, 600),
                (320, 320, 320),
                (330, 5, 5),
                (1499, 1, 0),
            ] {
                let mut reader = ColumnReader::new();
                reader.begin(&chunk, &Limits::new(), ReadOptions::new());
                let mut values = vec![0xDE_u8; 1 << 18];
                let mut offsets = vec![0xAA_u8; 1501 * 4];
                let mut validity = vec![0x55_u8; 1500_usize.div_ceil(8)];
                let mut output = ColumnOutput::new(&mut values)
                    .with_offsets(&mut offsets)
                    .with_validity(&mut validity);

                let s1 = reader.skip(bytes, &mut codecs, skip_first).unwrap();
                assert_eq!((s1.row_count(), s1.null_count()), (skip_first, 0));
                assert_eq!(
                    reader
                        .read(bytes, &mut codecs, &mut output, read)
                        .unwrap()
                        .row_count(),
                    read
                );
                let s2 = reader.skip(bytes, &mut codecs, skip_second).unwrap();
                assert_eq!((s2.row_count(), s2.null_count()), (skip_second, 0));
                let rest = 1500 - skip_first - read - skip_second;
                let r2 = reader
                    .read(bytes, &mut codecs, &mut output, 1500 - read)
                    .unwrap();
                assert_eq!((r2.row_count(), r2.stopped()), (rest, Stopped::ChunkEnd));

                let (written, out_nulls) = (
                    usize::try_from(output.values_size()).unwrap(),
                    output.null_count(),
                );
                let kept: Vec<Option<Vec<u8>>> = [
                    &rows[skip_first as usize..][..read as usize],
                    &rows[(skip_first + read + skip_second) as usize..],
                ]
                .concat()
                .into_iter()
                .map(|o| o.map(|b| b.data().to_vec()))
                .collect();
                let (got, nulls) = unpack_nullable_byte_array_rows(
                    &values[..written],
                    &offsets,
                    &validity,
                    kept.len(),
                );
                assert_eq!((nulls, got), (out_nulls, kept));
            }

            // Whole-page skip never touches or decompresses the first page's body.
            let req = raw_binary_values(1500, 561);
            let mut req_file = write_file("required binary a", std::slice::from_ref(&req), props());
            let req_chunk = chunk_of(&open_file(&req_file), 0).unwrap();
            let start = usize::try_from(req_chunk.byte_range().start).unwrap();
            let intact = req_file.clone();
            req_file[start + 40..start + 200].fill(0xFF);
            let mut reader = ColumnReader::new();
            reader.begin(&req_chunk, &Limits::new(), ReadOptions::new());
            assert_eq!(
                reader
                    .skip(ChunkBytes::new(&req_file, 0), &mut codecs, 320)
                    .unwrap()
                    .row_count(),
                320
            );
            let mut values = vec![0_u8; 1 << 18];
            let mut offsets = vec![0_u8; 1181 * 4];
            let mut output = ColumnOutput::new(&mut values).with_offsets(&mut offsets);
            let read = reader
                .read(ChunkBytes::new(&intact, 0), &mut codecs, &mut output, 1180)
                .unwrap();
            assert_eq!((read.row_count(), read.stopped()), (1180, Stopped::Done));
            let written = usize::try_from(output.values_size()).unwrap();
            let expected: Vec<Vec<u8>> = req[320..].iter().map(|b| b.data().to_vec()).collect();
            assert_eq!(
                unpack_byte_array_rows(&values[..written], &offsets, 1180),
                expected
            );
        }
    }
}

#[test]
fn utf8_validation_rejects_invalid_and_split_sequences_when_enabled() {
    let b = |bytes: &[u8]| Some(ByteArray::from(bytes.to_vec()));
    let invalid_cases = [
        ("bad raw byte", vec![b(b"ok"), b(&[0xFF])]),
        ("overlong encoding", vec![b(&[0xC0, 0xAF])]),
        ("surrogate", vec![b(&[0xED, 0xA0, 0x80])]),
        (
            "split across adjacent strings",
            vec![b(&[0xC2]), b(&[0xA2])],
        ),
        (
            "split across empty string",
            vec![b(&[0xE2]), b(b""), b(&[0x82, 0xAC])],
        ),
        (
            "split across null row",
            vec![b(&[0xE2]), None, b(&[0x82, 0xAC])],
        ),
    ];

    for (label, rows) in invalid_cases {
        let file = write_file(
            "optional binary a",
            std::slice::from_ref(&rows),
            properties(Compression::UNCOMPRESSED),
        );
        let chunk = chunk_of(&open_file(&file), 0).unwrap();
        let (raw, _) =
            read_nullable_byte_array_chunk(&file, &chunk, 100, 1024, ReadOptions::new()).unwrap();
        assert_eq!(raw.len(), rows.len(), "{label}");
        let err = read_nullable_byte_array_chunk(
            &file,
            &chunk,
            100,
            1024,
            ReadOptions::new().with_validate_utf8(true),
        )
        .unwrap_err();
        assert_eq!(
            err,
            ReadError::InvalidUtf8 {
                offset: chunk.byte_range().start
            },
            "{label}"
        );
    }

    // Invalid UTF-8 in page 0 does not fail if page 0 is skipped whole before reading page 1.
    let mut mixed_pages = vec![ByteArray::from(vec![0xFF]); 320];
    mixed_pages.extend(std::iter::repeat_n(ByteArray::from("valid_utf8"), 320));
    let file = write_file(
        "required binary a",
        &[mixed_pages],
        properties(Compression::UNCOMPRESSED),
    );
    let chunk = chunk_of(&open_file(&file), 0).unwrap();
    let mut reader = ColumnReader::new();
    let mut codecs = Codecs::new();
    reader.begin(
        &chunk,
        &Limits::new(),
        ReadOptions::new().with_validate_utf8(true),
    );
    assert_eq!(
        reader
            .skip(ChunkBytes::new(&file, 0), &mut codecs, 320)
            .unwrap()
            .row_count(),
        320
    );
    let mut values = vec![0_u8; 320 * 16];
    let mut offsets = vec![0_u8; 321 * 4];
    let mut output = ColumnOutput::new(&mut values).with_offsets(&mut offsets);
    let progress = reader
        .read(ChunkBytes::new(&file, 0), &mut codecs, &mut output, 320)
        .unwrap();
    assert_eq!(
        (progress.row_count(), progress.stopped()),
        (320, Stopped::Done)
    );
}

#[test]
fn byte_array_missing_or_too_small_offsets_reads_nothing() {
    let file = write_file(
        "required binary a",
        &[variable_utf8_values(50, 570)],
        properties(Compression::UNCOMPRESSED),
    );
    let chunk = chunk_of(&open_file(&file), 0).unwrap();
    let mut reader = ColumnReader::new();
    let mut codecs = Codecs::new();
    reader.begin(&chunk, &Limits::new(), ReadOptions::new());
    let mut values = vec![0_u8; 4096];

    let mut no_offsets = ColumnOutput::new(&mut values);
    assert_eq!(
        reader.read(ChunkBytes::new(&file, 0), &mut codecs, &mut no_offsets, 50),
        Err(ReadError::OffsetsMissing)
    );
    assert_eq!(no_offsets.row_count(), 0);

    let mut short_offsets = vec![0_u8; 50 * 4]; // 50 rows need 51 * 4 = 204 bytes
    let mut short_output = ColumnOutput::new(&mut values).with_offsets(&mut short_offsets);
    assert_eq!(
        reader.read(
            ChunkBytes::new(&file, 0),
            &mut codecs,
            &mut short_output,
            50
        ),
        Err(ReadError::OffsetsTooSmall {
            needed: 204,
            found: 200
        })
    );
    assert_eq!(short_output.row_count(), 0);

    // Reader state untouched; reading with full offsets succeeds.
    let mut offsets = vec![0_u8; 51 * 4];
    let mut full_output = ColumnOutput::new(&mut values).with_offsets(&mut offsets);
    let progress = reader
        .read(ChunkBytes::new(&file, 0), &mut codecs, &mut full_output, 50)
        .unwrap();
    assert_eq!(
        (progress.row_count(), progress.stopped()),
        (50, Stopped::Done)
    );
}

#[test]
fn parquet_testing_plain_byte_array_columns_match_arrow_rs() {
    let mut decoded_columns = 0_usize;
    for name in [
        "alltypes_plain.parquet",
        "alltypes_plain.snappy.parquet",
        "alltypes_tiny_pages_plain.parquet",
        "binary.parquet",
        "binary_truncated_min_max.parquet",
        "bson.parquet",
        "byte_array_decimal.parquet",
        "datapage_v1-snappy-compressed-checksum.parquet",
        "datapage_v1-uncompressed-checksum.parquet",
        "datapage_v2.snappy.parquet",
        "datapage_v2_empty_datapage.snappy.parquet",
        "empty_data_pages_v1.parquet",
        "empty_data_pages_v2.parquet",
        "hadoop_lz4_compressed.parquet",
        "hadoop_lz4_compressed_larger.parquet",
        "json.parquet",
        "lz4_raw_compressed.parquet",
        "lz4_raw_compressed_larger.parquet",
        "non_hadoop_lz4_compressed.parquet",
        "sort_columns.parquet",
    ] {
        let file = parquet_testing_file(name);
        let opened = open_file(&file);
        for col in 0..opened.schema.column_count() {
            if opened.schema.column(col).unwrap().physical_type() != Some(PhysicalType::ByteArray) {
                continue;
            }
            let Ok(chunk) = chunk_at(&opened, 0, col) else {
                continue;
            };
            let nullable = chunk.definition_level_max() > 0;
            let expected: Vec<Option<Vec<u8>>> = if nullable {
                arrow_nullable_at::<ByteArrayType>(&file, 0, col as usize)
            } else {
                arrow_byte_arrays_at(&file, 0, col as usize)
                    .into_iter()
                    .map(Some)
                    .collect()
            };
            let mut matched = false;
            for batch in [1, 13, 1000] {
                let res = if nullable {
                    read_nullable_byte_array_chunk(&file, &chunk, batch, 64, ReadOptions::new())
                        .map(|(rows, _)| rows)
                } else {
                    read_byte_array_chunk(&file, &chunk, batch, 64, ReadOptions::new())
                        .map(|rows| rows.into_iter().map(Some).collect())
                };
                match res {
                    Ok(got) => {
                        assert_eq!(got, expected, "{name}: col {col} batch {batch}");
                        matched = true;
                    }
                    Err(ReadError::Unsupported {
                        feature: Unsupported::DictionaryPage | Unsupported::Encoding(_),
                        ..
                    }) => break,
                    Err(other) => panic!("{name}: col {col} unexpected error {other:?}"),
                }
            }
            if matched {
                decoded_columns += 1;
            }
        }
    }
    assert!(
        decoded_columns >= 6,
        "expected PLAIN BYTE_ARRAY columns across parquet-testing files, got {decoded_columns}"
    );
}

proptest! {
    #[test]
    fn a_damaged_byte_array_chunk_never_panics(
        changes in prop::collection::vec((any::<prop::sample::Index>(), any::<u8>()), 1..6),
        batch_row_count in 1_u32..500,
        values_cap in 1_usize..4096,
        codec_index in 0_usize..5,
        version_2 in any::<bool>(),
        nullable in any::<bool>(),
        validate_utf8 in any::<bool>(),
    ) {
        let compression = codecs()[codec_index];
        let version = if version_2 { WriterVersion::PARQUET_2_0 } else { WriterVersion::PARQUET_1_0 };
        let props = properties(compression).set_writer_version(version);
        let mut file = if nullable {
            let rows = with_nulls(variable_utf8_values(700, 580), 40, 680);
            write_file("optional binary a", &[rows], props)
        } else {
            let rows = variable_utf8_values(700, 581);
            write_file("required binary a", &[rows], props)
        };
        let chunk = chunk_of(&open_file(&file), 0).unwrap();
        let range = chunk.byte_range();
        let (start, end) = (
            usize::try_from(range.start).unwrap(),
            usize::try_from(range.end).unwrap(),
        );
        for (index, byte) in changes {
            file[start + index.index(end - start)] = byte;
        }
        let options = ReadOptions::new().with_validate_utf8(validate_utf8);
        if nullable {
            if let Ok((rows, nulls)) =
                read_nullable_byte_array_chunk(&file, &chunk, batch_row_count, values_cap, options)
            {
                prop_assert_eq!(rows.len(), 700);
                prop_assert!(nulls <= 700);
            }
        } else if let Ok(rows) =
            read_byte_array_chunk(&file, &chunk, batch_row_count, values_cap, options)
        {
            prop_assert_eq!(rows.len(), 700);
        }
    }
}
