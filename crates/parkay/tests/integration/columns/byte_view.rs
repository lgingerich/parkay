//! German-style 16-byte view tests (`BinaryLayout::View` -> Arrow `BinaryView` / `Utf8View`):
//! verifying inline (`<= 12` B), out-of-line (`> 12` B), empty data buffer for all-inline
//! columns, zero-copy multi-buffer streaming (`with_view_buffer_index`), selection
//! compaction, all 4 byte-array encodings, and direct `arrow_array::StringViewArray::try_new`
//! validation.

use std::sync::Arc;

use arrow_array::{Array, StringViewArray};
use arrow_buffer::{BooleanBuffer, Buffer, NullBuffer, ScalarBuffer};
use parkay::Limits;
use parkay::read::column::{
    AncestorOutput, BinaryLayout, Chunk, ChunkBytes, Codecs, ColumnOutput, ColumnReader,
    OutputBuffer, PageReadError, ReadError, ReadOptions, RowSelection, RowSelectionMut, Stopped,
    ViewBuffer,
};
use parkay::read::pruning::{Predicate, Value};
use parquet::basic::{Compression, Encoding};
use parquet::column::writer::ColumnWriter;
use parquet::data_type::ByteArray;
use parquet::file::properties::{WriterProperties, WriterVersion};
use parquet::file::writer::SerializedFileWriter;
use parquet::schema::parser::parse_message_type;

use super::support::{bit_at, chunk_of, open_file};

fn sample_strings(count: usize) -> Vec<String> {
    (0..count)
        .map(|i| match i % 6 {
            0 => String::new(),
            1 => format!("a{i}"),                      // <= 12 B inline
            2 => format!("exact12byte{}", i % 10),     // exactly 12 B inline
            3 => format!("thirteen13_{:02}", i % 100), // 13 B out-of-line
            4 => "utf8-inline-é".to_owned(),           // 14 B UTF-8 out-of-line
            _ => format!("long-german-style-view-payload-row-{i:05}"), // long out-of-line
        })
        .collect()
}

fn write_utf8_file(
    rows: &[Option<&str>],
    nullable: bool,
    dict: bool,
    encoding: Encoding,
) -> Vec<u8> {
    let rep = if nullable { "OPTIONAL" } else { "REQUIRED" };
    let schema_str = format!("message schema {{ {rep} BYTE_ARRAY a (UTF8); }}");
    let schema = Arc::new(parse_message_type(&schema_str).unwrap());
    let mut builder = WriterProperties::builder()
        .set_dictionary_enabled(dict)
        .set_data_page_size_limit(512)
        .set_write_batch_size(64)
        .set_compression(Compression::UNCOMPRESSED)
        .set_writer_version(WriterVersion::PARQUET_2_0);
    if !dict {
        builder = builder.set_encoding(encoding);
    }
    let props = Arc::new(builder.build());

    let mut dense = Vec::new();
    let mut defs = Vec::new();
    for &opt in rows {
        if let Some(s) = opt {
            dense.push(ByteArray::from(s));
            defs.push(1_i16);
        } else {
            defs.push(0_i16);
        }
    }

    let mut buf = Vec::new();
    let mut writer = SerializedFileWriter::new(&mut buf, schema, props).unwrap();
    let mut rg = writer.next_row_group().unwrap();
    {
        let mut col = rg.next_column().unwrap().unwrap();
        let ColumnWriter::ByteArrayColumnWriter(w) = col.untyped() else {
            panic!("expected ByteArrayColumnWriter");
        };
        let def_slice = if nullable {
            Some(defs.as_slice())
        } else {
            None
        };
        w.write_batch(&dense, def_slice, None).unwrap();
        col.close().unwrap();
    }
    rg.close().unwrap();
    writer.close().unwrap();
    buf
}

fn first_chunk(bytes: &[u8]) -> Chunk {
    chunk_of(&open_file(bytes), 0).unwrap()
}

fn assert_arrow_string_view(
    rows: &[Option<&str>],
    nullable: bool,
    views_bytes: &[u8],
    data_buffers: &[&[u8]],
    validity_bytes: &[u8],
) {
    let views: ScalarBuffer<u128> =
        ScalarBuffer::new(Buffer::from_slice_ref(views_bytes), 0, rows.len());
    let buffers: Vec<Buffer> = data_buffers.iter().map(Buffer::from_slice_ref).collect();
    let nulls = nullable.then(|| {
        NullBuffer::new(BooleanBuffer::new(
            Buffer::from_slice_ref(validity_bytes),
            0,
            rows.len(),
        ))
    });
    // `StringViewArray::try_new` validates every view's inline zero-padding, prefix4,
    // buffer_index, offset bounds, and UTF-8!
    let array = StringViewArray::try_new(views, buffers, nulls).unwrap();
    assert_eq!(array.len(), rows.len());
    for (i, &opt) in rows.iter().enumerate() {
        match opt {
            Some(expected) => {
                assert!(!array.is_null(i), "row {i} expected valid");
                assert_eq!(array.value(i), expected, "row {i}");
            }
            None => assert!(array.is_null(i), "row {i} expected null"),
        }
    }
}

#[test]
fn byte_view_all_encodings_and_selection_match_arrow() {
    let owned = sample_strings(200);
    let modes = [
        (false, Encoding::PLAIN),
        (true, Encoding::PLAIN),
        (false, Encoding::DELTA_LENGTH_BYTE_ARRAY),
        (false, Encoding::DELTA_BYTE_ARRAY),
    ];
    let options = ReadOptions::new()
        .with_validate_utf8(true)
        .with_binary_layout(BinaryLayout::View);

    let mut reader = ColumnReader::new();
    let mut codecs = Codecs::new();

    for nullable in [false, true] {
        let rows: Vec<Option<&str>> = owned
            .iter()
            .enumerate()
            .map(|(i, s)| {
                if nullable && i % 5 == 0 {
                    None
                } else {
                    Some(s.as_str())
                }
            })
            .collect();
        let expected_ool_bytes: usize = rows
            .iter()
            .filter_map(|opt| *opt)
            .filter(|s| s.len() > 12)
            .map(str::len)
            .sum();

        for (dict, encoding) in modes {
            let file = write_utf8_file(&rows, nullable, dict, encoding);
            let chunk = first_chunk(&file);

            // 1. Full read -> validate directly with Arrow's `StringViewArray::try_new`.
            let mut data = vec![0_u8; 64 * 1024];
            let mut views = vec![0_u8; rows.len() * 16];
            let mut validity = vec![0_u8; rows.len().div_ceil(8)];
            let mut output = ColumnOutput::new(&mut data).with_views(&mut views);
            if nullable {
                output = output.with_validity(&mut validity);
            }
            reader.begin(&chunk, &Limits::new(), options);
            let progress = reader
                .read(
                    ChunkBytes::new(&file, 0),
                    &mut codecs,
                    &mut output,
                    rows.len() as u32,
                )
                .unwrap();
            assert_eq!(progress.row_count(), rows.len() as u32);
            assert_eq!(progress.stopped(), Stopped::Done);
            let data_written = usize::try_from(output.values_size()).unwrap();
            // Inline strings (<= 12 B) must consume zero data-buffer bytes.
            assert_eq!(data_written, expected_ool_bytes);
            assert_arrow_string_view(&rows, nullable, &views, &[&data[..data_written]], &validity);

            // 2. Selection compaction on `BinaryLayout::View`.
            let mut sel_bytes = vec![0_u8; rows.len().div_ceil(8)];
            for i in 0..rows.len() {
                if i % 3 != 0 {
                    sel_bytes[i >> 3] |= 1_u8 << (i & 7);
                }
            }
            let selection = RowSelection::new(&sel_bytes, rows.len() as u32).unwrap();
            let mut sel_data = vec![0_u8; 64 * 1024];
            let mut sel_views = vec![0_u8; rows.len() * 16];
            let mut sel_validity = vec![0_u8; rows.len().div_ceil(8)];
            let mut sel_out = ColumnOutput::new(&mut sel_data).with_views(&mut sel_views);
            if nullable {
                sel_out = sel_out.with_validity(&mut sel_validity);
            }
            reader.begin(&chunk, &Limits::new(), options);
            let sp = reader
                .read_selected(
                    ChunkBytes::new(&file, 0),
                    &mut codecs,
                    selection,
                    &mut sel_out,
                )
                .unwrap();
            assert_eq!(sp.rows_consumed(), rows.len() as u32);
            let sel_written = usize::try_from(sel_out.values_size()).unwrap();
            let sel_count = sel_out.row_count() as usize;
            let expected_sel: Vec<Option<&str>> = rows
                .iter()
                .enumerate()
                .filter(|(i, _)| i % 3 != 0)
                .map(|(_, &v)| v)
                .collect();
            assert_eq!(sel_count, expected_sel.len());
            assert_arrow_string_view(
                &expected_sel,
                nullable,
                &sel_views[..sel_count * 16],
                &[&sel_data[..sel_written]],
                &sel_validity,
            );
        }
    }
}

#[test]
fn byte_view_all_inline_succeeds_with_empty_data_buffer() {
    let owned: Vec<String> = (0..150)
        .map(|i| match i % 4 {
            0 => String::new(),
            1 => format!("x{i}"),
            2 => format!("12bytes_{i:04}"),
            _ => "hello".to_owned(),
        })
        .collect();
    let rows: Vec<Option<&str>> = owned
        .iter()
        .enumerate()
        .map(|(i, s)| if i % 4 == 3 { None } else { Some(s.as_str()) })
        .collect();
    let file = write_utf8_file(&rows, true, false, Encoding::PLAIN);
    let chunk = first_chunk(&file);

    let mut empty_data = [];
    let mut views = vec![0_u8; rows.len() * 16];
    let mut validity = vec![0_u8; rows.len().div_ceil(8)];
    let mut output = ColumnOutput::new(&mut empty_data)
        .with_views(&mut views)
        .with_validity(&mut validity);

    let options = ReadOptions::new()
        .with_validate_utf8(true)
        .with_binary_layout(BinaryLayout::View);
    let mut reader = ColumnReader::new();
    let mut codecs = Codecs::new();
    reader.begin(&chunk, &Limits::new(), options);
    let progress = reader
        .read(
            ChunkBytes::new(&file, 0),
            &mut codecs,
            &mut output,
            rows.len() as u32,
        )
        .unwrap();
    assert_eq!(progress.row_count(), rows.len() as u32);
    assert_eq!(progress.stopped(), Stopped::Done);
    assert_eq!(output.values_size(), 0);
    assert_arrow_string_view(&rows, true, &views, &[], &validity);
}

#[test]
fn byte_view_multi_buffer_zero_copy_streaming() {
    let owned = sample_strings(120);
    let rows: Vec<Option<&str>> = owned
        .iter()
        .enumerate()
        .map(|(i, s)| if i % 7 == 0 { None } else { Some(s.as_str()) })
        .collect();
    let file = write_utf8_file(&rows, true, false, Encoding::PLAIN);
    let chunk = first_chunk(&file);

    let options = ReadOptions::new()
        .with_validate_utf8(true)
        .with_binary_layout(BinaryLayout::View);
    let mut reader = ColumnReader::new();
    let mut codecs = Codecs::new();
    reader.begin(&chunk, &Limits::new(), options);

    let mut views = vec![0_u8; rows.len() * 16];
    let mut validity = vec![0_u8; rows.len().div_ceil(8)];
    let mut finished_buffers: Vec<Vec<u8>> = Vec::new();
    let mut current_buf = vec![0_u8; 128]; // Tiny 128 B data buffer forces multiple buffers.
    let mut state = parkay::read::column::OutputState::default();

    loop {
        let buf_idx = u32::try_from(finished_buffers.len()).unwrap();
        let remaining = rows.len() as u32 - state.row_count();
        if remaining == 0 {
            break;
        }
        let mut output = ColumnOutput::new(&mut current_buf)
            .with_views(&mut views)
            .with_validity(&mut validity)
            .with_view_buffer_index(buf_idx)
            .with_state(state);
        let progress = reader
            .read(
                ChunkBytes::new(&file, 0),
                &mut codecs,
                &mut output,
                remaining,
            )
            .unwrap();
        state = output.state();
        match progress.stopped() {
            Stopped::Done => break,
            Stopped::OutputFull {
                buffer: OutputBuffer::Values,
                ..
            } => {
                let used = usize::try_from(state.values_size()).unwrap();
                current_buf.truncate(used);
                finished_buffers.push(current_buf);
                current_buf = vec![0_u8; 128];
                state = state.with_values_size(0);
            }
            other => panic!("unexpected stop: {other:?}"),
        }
    }
    let last_used = usize::try_from(state.values_size()).unwrap();
    if last_used > 0 {
        current_buf.truncate(last_used);
        finished_buffers.push(current_buf);
    }

    assert!(
        finished_buffers.len() >= 3,
        "expected multiple data buffers"
    );
    let refs: Vec<&[u8]> = finished_buffers.iter().map(Vec::as_slice).collect();
    assert_arrow_string_view(&rows, true, &views, &refs, &validity);
    for (i, &opt) in rows.iter().enumerate() {
        assert_eq!(bit_at(&validity, i), opt.is_some());
    }
}

#[test]
fn byte_view_filter_on_plain_page() {
    let rows = [
        Some("short"),
        None,
        Some("match-me-over-twelve-bytes"),
        Some("other"),
        Some("match-me-over-twelve-bytes"),
        Some("tiny"),
    ];
    let file = write_utf8_file(&rows, true, false, Encoding::PLAIN);
    let chunk = first_chunk(&file);

    let options = ReadOptions::new()
        .with_validate_utf8(true)
        .with_binary_layout(BinaryLayout::View);
    let mut reader = ColumnReader::new();
    let mut codecs = Codecs::new();
    reader.begin(&chunk, &Limits::new(), options);

    let mut sel_bytes = vec![0xFF_u8; rows.len().div_ceil(8)];
    let mut sel = RowSelectionMut::new(&mut sel_bytes, rows.len() as u32).unwrap();
    let pred = Predicate::Eq(Value::ByteArray(b"match-me-over-twelve-bytes"));
    let progress = reader
        .filter(ChunkBytes::new(&file, 0), &mut codecs, &pred, &mut sel)
        .unwrap();
    assert_eq!(progress.stopped(), None);
    assert_eq!(progress.rows_consumed(), rows.len() as u32);
    assert_eq!(progress.rows_matched(), 2);
    for (i, &opt) in rows.iter().enumerate() {
        assert_eq!(
            bit_at(&sel_bytes, i),
            opt == Some("match-me-over-twelve-bytes")
        );
    }
}

#[test]
fn byte_view_read_dictionary_all_inline_with_empty_data_buffer() {
    let dict_values = ["alpha", "beta", "gamma", "twelve_12345"];
    let rows: Vec<Option<&str>> = (0..64)
        .map(|i| Some(dict_values[i % dict_values.len()]))
        .collect();
    let file = write_utf8_file(&rows, false, true, Encoding::PLAIN);
    let chunk = first_chunk(&file);
    assert!(chunk.is_dictionary_encoded());

    let options = ReadOptions::new()
        .with_validate_utf8(true)
        .with_dictionary_codes(true)
        .with_binary_layout(BinaryLayout::View);
    let mut reader = ColumnReader::new();
    let mut codecs = Codecs::new();
    reader.begin(&chunk, &Limits::new(), options);

    let mut empty_data = [];
    let mut dict_views = vec![0_u8; dict_values.len() * 16];
    let mut dict_out = ColumnOutput::new(&mut empty_data).with_views(&mut dict_views);
    let progress = reader
        .read_dictionary(ChunkBytes::new(&file, 0), &mut codecs, &mut dict_out)
        .unwrap();
    assert_eq!(progress.stopped(), Stopped::Done);
    assert_eq!(dict_out.row_count(), dict_values.len() as u32);
    assert_eq!(dict_out.values_size(), 0);
    let code_size = reader
        .dictionary_code_width()
        .expect("dictionary_code_width must be set after read_dictionary completes")
        .bytes();

    let mut dict_codes = vec![0_u8; rows.len() * code_size as usize];
    let mut codes_out = ColumnOutput::new(&mut dict_codes);
    let read_progress = reader
        .read(
            ChunkBytes::new(&file, 0),
            &mut codecs,
            &mut codes_out,
            rows.len() as u32,
        )
        .unwrap();
    assert_eq!(read_progress.stopped(), Stopped::Done);
    assert_eq!(codes_out.row_count(), rows.len() as u32);

    let expected_dict: Vec<Option<&str>> = dict_values.iter().copied().map(Some).collect();
    assert_arrow_string_view(&expected_dict, false, &dict_views, &[], &[]);
}

#[test]
fn byte_view_repeated_list_all_inline_with_empty_data_buffer() {
    let schema = Arc::new(
        parse_message_type(
            "message schema {
                REQUIRED group items (LIST) {
                    REPEATED group list {
                        OPTIONAL BYTE_ARRAY element (UTF8);
                    }
                }
            }",
        )
        .unwrap(),
    );
    let props = Arc::new(
        WriterProperties::builder()
            .set_dictionary_enabled(false)
            .set_compression(Compression::UNCOMPRESSED)
            .build(),
    );

    // 4 rows: [["a", "bb"], ["ccc", null, "dddd"], [], ["exact12bytes"]]
    let dense = [
        ByteArray::from("a"),
        ByteArray::from("bb"),
        ByteArray::from("ccc"),
        ByteArray::from("dddd"),
        ByteArray::from("exact12bytes"),
    ];
    let defs = [2_i16, 2, 2, 1, 2, 0, 2];
    let reps = [0_i16, 1, 0, 1, 1, 0, 0];

    let mut file = Vec::new();
    let mut writer = SerializedFileWriter::new(&mut file, schema, props).unwrap();
    let mut rg = writer.next_row_group().unwrap();
    {
        let mut col = rg.next_column().unwrap().unwrap();
        let ColumnWriter::ByteArrayColumnWriter(w) = col.untyped() else {
            panic!("expected ByteArrayColumnWriter");
        };
        w.write_batch(&dense, Some(&defs), Some(&reps)).unwrap();
        col.close().unwrap();
    }
    rg.close().unwrap();
    writer.close().unwrap();

    let opened = open_file(&file);
    let chunk = chunk_of(&opened, 0).unwrap();
    let list_node = opened.schema.column(0).unwrap().parent().unwrap();

    let mut list_offsets = vec![0_u8; (4 + 1) * 4];
    let mut ancestors = [AncestorOutput::offsets(list_node, &mut list_offsets).unwrap()];
    let mut empty_data = [];
    // Exact capacity (6 leaf slots <= 256) with empty data buffer.
    let mut views = vec![0_u8; 6 * 16];
    let mut validity = vec![0_u8; 1];
    let mut output = ColumnOutput::new(&mut empty_data)
        .with_views(&mut views)
        .with_validity(&mut validity)
        .with_ancestors(&mut ancestors);

    let options = ReadOptions::new()
        .with_validate_utf8(true)
        .with_binary_layout(BinaryLayout::View);
    let mut reader = ColumnReader::new();
    let mut codecs = Codecs::new();
    reader.begin(&chunk, &Limits::new(), options);
    let progress = reader
        .read(ChunkBytes::new(&file, 0), &mut codecs, &mut output, 4)
        .unwrap();
    assert_eq!(progress.stopped(), Stopped::Done);
    assert_eq!(progress.row_count(), 4);
    assert_eq!(output.slot_count(), 6);
    assert_eq!(output.values_size(), 0);

    let expected = [
        Some("a"),
        Some("bb"),
        Some("ccc"),
        None,
        Some("dddd"),
        Some("exact12bytes"),
    ];
    assert_arrow_string_view(&expected, true, &views, &[], &validity);
}

#[test]
fn byte_view_small_data_buffer_with_inline_strings_no_spurious_output_full() {
    // 10 inline strings totaling 100 bytes (> 16-byte data buffer). Because every string
    // is <= 12 bytes, `pack_views_in_place` frees the data buffer on each iteration and
    // must finish in a single `read()` call with zero `OutputFull` stops.
    let owned: Vec<String> = (0..10).map(|i| format!("inline_{i:03}")).collect();
    let rows: Vec<Option<&str>> = owned.iter().map(|s| Some(s.as_str())).collect();
    let file = write_utf8_file(&rows, false, false, Encoding::PLAIN);
    let chunk = first_chunk(&file);

    let mut small_data = vec![0_u8; 16];
    let mut views = vec![0_u8; rows.len() * 16];
    let mut output = ColumnOutput::new(&mut small_data).with_views(&mut views);

    let options = ReadOptions::new()
        .with_validate_utf8(true)
        .with_binary_layout(BinaryLayout::View);
    let mut reader = ColumnReader::new();
    let mut codecs = Codecs::new();
    reader.begin(&chunk, &Limits::new(), options);
    let progress = reader
        .read(
            ChunkBytes::new(&file, 0),
            &mut codecs,
            &mut output,
            rows.len() as u32,
        )
        .unwrap();
    assert_eq!(progress.stopped(), Stopped::Done);
    assert_eq!(progress.row_count(), rows.len() as u32);
    assert_eq!(output.values_size(), 0);
    assert_arrow_string_view(&rows, false, &views, &[], &[]);
}

#[test]
fn byte_view_output_full_needed_bytes_for_views_buffer() {
    // Repeated `List<Utf8View>` with an undersized views buffer (8 bytes < 16 bytes):
    // `OutputFull::needed` must be at least 16 bytes per view, and resizing to `needed`
    // must make forward progress.
    let schema = Arc::new(
        parse_message_type(
            "message schema {
                REQUIRED group items (LIST) {
                    REPEATED group list {
                        REQUIRED BYTE_ARRAY element (UTF8);
                    }
                }
            }",
        )
        .unwrap(),
    );
    let props = Arc::new(
        WriterProperties::builder()
            .set_dictionary_enabled(false)
            .set_compression(Compression::UNCOMPRESSED)
            .build(),
    );
    let dense = [
        ByteArray::from("a"),
        ByteArray::from("long-string-over-12-bytes"),
        ByteArray::from("bb"),
    ];
    let defs = [1_i16, 1, 1];
    let reps = [0_i16, 1, 0];
    let mut file = Vec::new();
    let mut writer = SerializedFileWriter::new(&mut file, schema, props).unwrap();
    let mut rg = writer.next_row_group().unwrap();
    {
        let mut col = rg.next_column().unwrap().unwrap();
        let ColumnWriter::ByteArrayColumnWriter(w) = col.untyped() else {
            panic!("expected ByteArrayColumnWriter");
        };
        w.write_batch(&dense, Some(&defs), Some(&reps)).unwrap();
        col.close().unwrap();
    }
    rg.close().unwrap();
    writer.close().unwrap();

    let chunk = first_chunk(&file);
    let options = ReadOptions::new().with_binary_layout(BinaryLayout::View);

    let mut reader = ColumnReader::new();
    let mut codecs = Codecs::new();
    reader.begin(&chunk, &Limits::new(), options);

    let mut data = vec![0_u8; 64];
    let mut views = vec![0_u8; 8]; // < 16 bytes: cannot fit even 1 view.
    let mut output = ColumnOutput::new(&mut data).with_views(&mut views);
    let progress = reader
        .read(ChunkBytes::new(&file, 0), &mut codecs, &mut output, 2)
        .unwrap();
    let Stopped::OutputFull {
        buffer: OutputBuffer::Offsets,
        needed,
    } = progress.stopped()
    else {
        panic!(
            "expected OutputFull on Offsets, got {:?}",
            progress.stopped()
        );
    };
    assert!(needed >= 16, "expected views needed >= 16, got {needed}");
    let state = output.state();
    let grown = views.len() + usize::try_from(needed).unwrap();
    views.resize(grown, 0);
    let mut resumed_output = ColumnOutput::new(&mut data)
        .with_views(&mut views)
        .with_state(state);
    let resumed_progress = reader
        .read(
            ChunkBytes::new(&file, 0),
            &mut codecs,
            &mut resumed_output,
            2,
        )
        .unwrap();
    assert_eq!(resumed_progress.stopped(), Stopped::Done);
    assert_eq!(resumed_output.row_count(), 2);
    assert_eq!(resumed_output.slot_count(), 3);
    let written = usize::try_from(resumed_output.values_size()).unwrap();
    let expected = [Some("a"), Some("long-string-over-12-bytes"), Some("bb")];
    assert_arrow_string_view(&expected, false, &views[..3 * 16], &[&data[..written]], &[]);
}

fn write_plain_bytes_file(
    rows: &[Option<&[u8]>],
    nullable: bool,
    version: WriterVersion,
    compression: Compression,
    page_size_limit: usize,
) -> Vec<u8> {
    let rep = if nullable { "OPTIONAL" } else { "REQUIRED" };
    let schema_str = format!("message schema {{ {rep} BYTE_ARRAY a (UTF8); }}");
    let schema = Arc::new(parse_message_type(&schema_str).unwrap());
    let props = Arc::new(
        WriterProperties::builder()
            .set_dictionary_enabled(false)
            .set_encoding(Encoding::PLAIN)
            .set_compression(compression)
            .set_writer_version(version)
            .set_data_page_size_limit(page_size_limit)
            .set_write_batch_size(32)
            .build(),
    );

    let mut dense = Vec::new();
    let mut defs = Vec::new();
    for &opt in rows {
        if let Some(b) = opt {
            dense.push(ByteArray::from(b.to_vec()));
            defs.push(1_i16);
        } else {
            defs.push(0_i16);
        }
    }

    let mut buf = Vec::new();
    let mut writer = SerializedFileWriter::new(&mut buf, schema, props).unwrap();
    let mut rg = writer.next_row_group().unwrap();
    {
        let mut col = rg.next_column().unwrap().unwrap();
        let ColumnWriter::ByteArrayColumnWriter(w) = col.untyped() else {
            panic!("expected ByteArrayColumnWriter");
        };
        let def_slice = nullable.then_some(defs.as_slice());
        w.write_batch(&dense, def_slice, None).unwrap();
        col.close().unwrap();
    }
    rg.close().unwrap();
    writer.close().unwrap();
    buf
}

#[cfg(feature = "snappy")]
fn write_compressed_plain_bytes_file(
    rows: &[Option<&[u8]>],
    nullable: bool,
    version: WriterVersion,
    page_size_limit: usize,
) -> Vec<u8> {
    write_plain_bytes_file(
        rows,
        nullable,
        version,
        Compression::SNAPPY,
        page_size_limit,
    )
}

fn assert_zero_copy_views_resolve(
    expected: &[Option<&[u8]>],
    views: &[u8],
    validity: Option<&[u8]>,
    view_buffers: &[ViewBuffer],
    chunk: ChunkBytes<'_>,
    base_index: u32,
) {
    assert_eq!(views.len(), expected.len() * 16);
    for (i, want) in expected.iter().enumerate() {
        let slot = &views[i * 16..(i + 1) * 16];
        if let Some(val_bits) = validity {
            let is_valid = bit_at(val_bits, i);
            assert_eq!(is_valid, want.is_some(), "validity mismatch at row {i}");
        }
        let Some(want_bytes) = want else {
            assert_eq!(slot, &[0_u8; 16], "null view must be zeroed at row {i}");
            continue;
        };
        let len = u32::from_le_bytes(slot[0..4].try_into().unwrap()) as usize;
        assert_eq!(len, want_bytes.len(), "length mismatch at row {i}");
        if len <= 12 {
            assert_eq!(&slot[4..4 + len], *want_bytes, "inline mismatch at row {i}");
            assert_eq!(
                &slot[4 + len..16],
                &vec![0_u8; 12 - len][..],
                "inline zero-pad mismatch at row {i}"
            );
        } else {
            assert_eq!(&slot[4..8], &want_bytes[..4], "prefix mismatch at row {i}");
            let buf_idx = u32::from_le_bytes(slot[8..12].try_into().unwrap());
            let offset = u32::from_le_bytes(slot[12..16].try_into().unwrap()) as usize;
            let rel_idx = usize::try_from(buf_idx - base_index).unwrap();
            let page_slice = view_buffers[rel_idx]
                .as_slice_in(chunk)
                .expect("view buffer must resolve");
            assert_eq!(
                &page_slice[offset..offset + len],
                *want_bytes,
                "out-of-line mismatch at row {i} (buf_idx={buf_idx}, offset={offset})"
            );
        }
    }
}

#[cfg(feature = "snappy")]
#[test]
fn zero_copy_plain_byte_view_multiple_pages_v1_and_v2() {
    let owned = sample_strings(240);
    for version in [WriterVersion::PARQUET_1_0, WriterVersion::PARQUET_2_0] {
        for nullable in [false, true] {
            let rows_str: Vec<Option<&str>> = owned
                .iter()
                .enumerate()
                .map(|(i, s)| {
                    if nullable && i % 5 == 0 {
                        None
                    } else {
                        Some(s.as_str())
                    }
                })
                .collect();
            let rows_bytes: Vec<Option<&[u8]>> =
                rows_str.iter().map(|opt| opt.map(str::as_bytes)).collect();
            // Small page size forces multiple compressed PLAIN pages in one batch.
            let file = write_compressed_plain_bytes_file(&rows_bytes, nullable, version, 512);
            let chunk = first_chunk(&file);
            let options = ReadOptions::new()
                .with_validate_utf8(true)
                .with_binary_layout(BinaryLayout::View);

            let mut reader = ColumnReader::new();
            let mut codecs = Codecs::new();
            reader.begin(&chunk, &Limits::new(), options);

            // Empty values buffer proves zero bytes are copied into `values`.
            let mut empty_values = [];
            let mut views = vec![0_u8; rows_str.len() * 16];
            let mut validity = vec![0_u8; rows_str.len().div_ceil(8)];
            let mut page_buffers: Vec<ViewBuffer> = Vec::new();
            let mut output = ColumnOutput::new(&mut empty_values)
                .with_views(&mut views)
                .with_view_page_buffers(&mut page_buffers, 0);
            if nullable {
                output = output.with_validity(&mut validity);
            }
            let progress = reader
                .read(
                    ChunkBytes::new(&file, 0),
                    &mut codecs,
                    &mut output,
                    u32::try_from(rows_str.len()).unwrap(),
                )
                .unwrap();
            assert_eq!(progress.stopped(), Stopped::Done);
            assert_eq!(output.row_count(), u32::try_from(rows_str.len()).unwrap());
            assert_eq!(output.values_size(), 0);
            assert!(
                page_buffers.len() >= 2,
                "expected >= 2 borrowed pages for {version:?} nullable={nullable}, got {}",
                page_buffers.len()
            );

            assert_zero_copy_views_resolve(
                &rows_bytes,
                &views,
                nullable.then_some(validity.as_slice()),
                &page_buffers,
                ChunkBytes::new(&file, 0),
                0,
            );
            let data_slices: Vec<&[u8]> = page_buffers
                .iter()
                .map(|vb| vb.as_slice_in(ChunkBytes::new(&file, 0)).unwrap())
                .collect();
            assert_arrow_string_view(&rows_str, nullable, &views, &data_slices, &validity);
        }
    }
}

#[cfg(feature = "snappy")]
#[test]
fn zero_copy_plain_byte_view_single_page_across_two_batches() {
    let owned = sample_strings(100);
    let rows_bytes: Vec<Option<&[u8]>> = owned.iter().map(|s| Some(s.as_bytes())).collect();
    // Large page size keeps all 100 rows in a single compressed PLAIN page.
    let file =
        write_compressed_plain_bytes_file(&rows_bytes, false, WriterVersion::PARQUET_2_0, 1 << 20);
    let chunk = first_chunk(&file);
    let options = ReadOptions::new()
        .with_validate_utf8(true)
        .with_binary_layout(BinaryLayout::View);

    // Case A: read 40 rows into batch 1, then 60 rows into batch 2 with separate buffer lists
    // and non-zero base_index on batch 2.
    {
        let mut reader = ColumnReader::new();
        let mut codecs = Codecs::new();
        reader.begin(&chunk, &Limits::new(), options);

        let mut empty1 = [];
        let mut views1 = vec![0_u8; 40 * 16];
        let mut bufs1 = Vec::new();
        let mut out1 = ColumnOutput::new(&mut empty1)
            .with_views(&mut views1)
            .with_view_page_buffers(&mut bufs1, 0);
        let p1 = reader
            .read(ChunkBytes::new(&file, 0), &mut codecs, &mut out1, 40)
            .unwrap();
        assert_eq!(p1.stopped(), Stopped::Done);
        assert_eq!(out1.values_size(), 0);
        assert_eq!(bufs1.len(), 1);

        let mut empty2 = [];
        let mut views2 = vec![0_u8; 60 * 16];
        let mut bufs2 = Vec::new();
        let mut out2 = ColumnOutput::new(&mut empty2)
            .with_views(&mut views2)
            .with_view_page_buffers(&mut bufs2, 3);
        let p2 = reader
            .read(ChunkBytes::new(&file, 0), &mut codecs, &mut out2, 60)
            .unwrap();
        assert_eq!(p2.stopped(), Stopped::Done);
        assert_eq!(out2.values_size(), 0);
        assert_eq!(bufs2.len(), 1);

        let chunk_bytes = ChunkBytes::new(&file, 0);
        assert_zero_copy_views_resolve(&rows_bytes[..40], &views1, None, &bufs1, chunk_bytes, 0);
        assert_zero_copy_views_resolve(&rows_bytes[40..], &views2, None, &bufs2, chunk_bytes, 3);
    }

    // Case B: two reads from the same page sharing one `Vec<ViewBuffer>` deduplicate to 1 entry.
    {
        let mut reader = ColumnReader::new();
        let mut codecs = Codecs::new();
        reader.begin(&chunk, &Limits::new(), options);

        let mut empty = [];
        let mut views = vec![0_u8; 100 * 16];
        let mut shared_bufs = Vec::new();
        let mut out = ColumnOutput::new(&mut empty)
            .with_views(&mut views)
            .with_view_page_buffers(&mut shared_bufs, 0);
        assert_eq!(
            reader
                .read(ChunkBytes::new(&file, 0), &mut codecs, &mut out, 37)
                .unwrap()
                .stopped(),
            Stopped::Done
        );
        assert_eq!(
            reader
                .read(ChunkBytes::new(&file, 0), &mut codecs, &mut out, 63)
                .unwrap()
                .stopped(),
            Stopped::Done
        );
        assert_eq!(out.values_size(), 0);
        assert_eq!(
            shared_bufs.len(),
            1,
            "same page read in two calls must deduplicate ViewBuffer"
        );
        assert_zero_copy_views_resolve(
            &rows_bytes,
            &views,
            None,
            &shared_bufs,
            ChunkBytes::new(&file, 0),
            0,
        );
    }
}

#[cfg(feature = "snappy")]
#[test]
fn zero_copy_plain_byte_view_validates_utf8() {
    let invalid_long = b"valid-prefix-\xff-invalid-utf8-suffix";
    let rows: Vec<Option<&[u8]>> = vec![
        Some(b"short-ok"),
        Some(b"long-valid-ascii-string-over-12-bytes"),
        Some(invalid_long.as_slice()),
    ];
    let file = write_compressed_plain_bytes_file(&rows, false, WriterVersion::PARQUET_2_0, 1 << 20);
    let chunk = first_chunk(&file);

    // With UTF-8 validation enabled, zero-copy decode rejects invalid UTF-8 in place.
    let mut reader = ColumnReader::new();
    let mut codecs = Codecs::new();
    reader.begin(
        &chunk,
        &Limits::new(),
        ReadOptions::new()
            .with_validate_utf8(true)
            .with_binary_layout(BinaryLayout::View),
    );
    let mut empty = [];
    let mut views = vec![0_u8; rows.len() * 16];
    let mut bufs = Vec::new();
    let mut out = ColumnOutput::new(&mut empty)
        .with_views(&mut views)
        .with_view_page_buffers(&mut bufs, 0);
    let err = reader
        .read(ChunkBytes::new(&file, 0), &mut codecs, &mut out, 3)
        .unwrap_err();
    assert!(
        matches!(
            err,
            ReadError::Page {
                source: PageReadError::InvalidUtf8,
                ..
            }
        ),
        "expected InvalidUtf8, got {err:?}"
    );

    // With UTF-8 validation disabled, the same bytes decode zero-copy cleanly.
    reader.begin(
        &chunk,
        &Limits::new(),
        ReadOptions::new()
            .with_validate_utf8(false)
            .with_binary_layout(BinaryLayout::View),
    );
    bufs.clear();
    views.fill(0);
    let mut out_unchecked = ColumnOutput::new(&mut empty)
        .with_views(&mut views)
        .with_view_page_buffers(&mut bufs, 0);
    let progress = reader
        .read(
            ChunkBytes::new(&file, 0),
            &mut codecs,
            &mut out_unchecked,
            3,
        )
        .unwrap();
    assert_eq!(progress.stopped(), Stopped::Done);
    assert_eq!(out_unchecked.values_size(), 0);
    assert_eq!(bufs.len(), 1);
    assert_zero_copy_views_resolve(&rows, &views, None, &bufs, ChunkBytes::new(&file, 0), 0);
}

#[cfg(feature = "snappy")]
#[test]
fn zero_copy_plain_byte_view_selection_density_policy() {
    let owned = sample_strings(100);
    let rows_bytes: Vec<Option<&[u8]>> = owned.iter().map(|s| Some(s.as_bytes())).collect();
    let file =
        write_compressed_plain_bytes_file(&rows_bytes, false, WriterVersion::PARQUET_2_0, 1 << 20);
    let chunk = first_chunk(&file);
    let options = ReadOptions::new()
        .with_validate_utf8(true)
        .with_binary_layout(BinaryLayout::View);

    // Sparse selection (10 / 100 = 10% < 50%): must NOT pin the whole page buffer.
    {
        let mut mask = vec![0_u8; 100_usize.div_ceil(8)];
        for i in 0..10 {
            mask[i >> 3] |= 1 << (i & 7);
        }
        let sel = RowSelection::new(&mask, 100).unwrap();
        let mut reader = ColumnReader::new();
        let mut codecs = Codecs::new();
        reader.begin(&chunk, &Limits::new(), options);

        let mut data = vec![0_u8; 4096];
        let mut views = vec![0_u8; 10 * 16];
        let mut bufs = Vec::new();
        let mut out = ColumnOutput::new(&mut data)
            .with_views(&mut views)
            .with_view_page_buffers(&mut bufs, 1);
        let progress = reader
            .read_selected(ChunkBytes::new(&file, 0), &mut codecs, sel, &mut out)
            .unwrap();
        assert_eq!(progress.stopped(), None);
        assert_eq!(progress.rows_written(), 10);
        let written = usize::try_from(out.values_size()).unwrap();
        assert!(written > 0);
        assert!(
            bufs.is_empty(),
            "sparse selection (<50%) must not pin whole page ViewBuffer"
        );
        let expected: Vec<Option<&str>> = owned[..10].iter().map(|s| Some(s.as_str())).collect();
        assert_arrow_string_view(&expected, false, &views, &[&data[..written]], &[]);
    }

    // Dense selection (80 / 100 = 80% >= 50%, contiguous run -> SkipRuns): borrows page zero-copy.
    {
        let mut mask = vec![0_u8; 100_usize.div_ceil(8)];
        for i in 10..90 {
            mask[i >> 3] |= 1 << (i & 7);
        }
        let sel = RowSelection::new(&mask, 100).unwrap();
        let mut reader = ColumnReader::new();
        let mut codecs = Codecs::new();
        reader.begin(&chunk, &Limits::new(), options);

        let mut empty = [];
        let mut views = vec![0_u8; 80 * 16];
        let mut bufs = Vec::new();
        let mut out = ColumnOutput::new(&mut empty)
            .with_views(&mut views)
            .with_view_page_buffers(&mut bufs, 0);
        let progress = reader
            .read_selected(ChunkBytes::new(&file, 0), &mut codecs, sel, &mut out)
            .unwrap();
        assert_eq!(progress.stopped(), None);
        assert_eq!(progress.rows_written(), 80);
        assert_eq!(out.values_size(), 0);
        assert_eq!(bufs.len(), 1);
        assert_zero_copy_views_resolve(
            &rows_bytes[10..90],
            &views,
            None,
            &bufs,
            ChunkBytes::new(&file, 0),
            0,
        );
    }
}

#[test]
fn zero_copy_plain_byte_view_uncompressed_v1_and_v2() {
    let owned = sample_strings(240);
    for version in [WriterVersion::PARQUET_1_0, WriterVersion::PARQUET_2_0] {
        for nullable in [false, true] {
            let rows_str: Vec<Option<&str>> = owned
                .iter()
                .enumerate()
                .map(|(i, s)| {
                    if nullable && i % 5 == 0 {
                        None
                    } else {
                        Some(s.as_str())
                    }
                })
                .collect();
            let rows_bytes: Vec<Option<&[u8]>> =
                rows_str.iter().map(|opt| opt.map(str::as_bytes)).collect();
            let file = write_plain_bytes_file(
                &rows_bytes,
                nullable,
                version,
                Compression::UNCOMPRESSED,
                512,
            );
            let chunk = first_chunk(&file);
            let options = ReadOptions::new()
                .with_validate_utf8(true)
                .with_binary_layout(BinaryLayout::View);

            let mut reader = ColumnReader::new();
            let mut codecs = Codecs::new();
            reader.begin(&chunk, &Limits::new(), options);

            let mut empty_values = [];
            let mut views = vec![0_u8; rows_str.len() * 16];
            let mut validity = vec![0_u8; rows_str.len().div_ceil(8)];
            let mut page_buffers: Vec<ViewBuffer> = Vec::new();
            let mut output = ColumnOutput::new(&mut empty_values)
                .with_views(&mut views)
                .with_view_page_buffers(&mut page_buffers, 0);
            if nullable {
                output = output.with_validity(&mut validity);
            }
            let chunk_bytes = ChunkBytes::new(&file, 0);
            let progress = reader
                .read(
                    chunk_bytes,
                    &mut codecs,
                    &mut output,
                    u32::try_from(rows_str.len()).unwrap(),
                )
                .unwrap();
            assert_eq!(progress.stopped(), Stopped::Done);
            assert_eq!(output.row_count(), u32::try_from(rows_str.len()).unwrap());
            assert_eq!(output.values_size(), 0);
            assert!(
                page_buffers.len() >= 2,
                "expected >= 2 stored pages for {version:?} nullable={nullable}, got {}",
                page_buffers.len()
            );
            assert!(
                page_buffers
                    .iter()
                    .all(|vb| matches!(vb, ViewBuffer::Stored { .. })),
                "uncompressed PLAIN pages must emit ViewBuffer::Stored"
            );

            assert_zero_copy_views_resolve(
                &rows_bytes,
                &views,
                nullable.then_some(validity.as_slice()),
                &page_buffers,
                chunk_bytes,
                0,
            );
            let data_slices: Vec<&[u8]> = page_buffers
                .iter()
                .map(|vb| vb.as_slice_in(chunk_bytes).unwrap())
                .collect();
            assert_arrow_string_view(&rows_str, nullable, &views, &data_slices, &validity);
        }
    }
}

fn write_dict_bytes_file(
    rows: &[Option<&[u8]>],
    nullable: bool,
    version: WriterVersion,
    page_size_limit: usize,
) -> Vec<u8> {
    let rep = if nullable { "OPTIONAL" } else { "REQUIRED" };
    let schema_str = format!("message schema {{ {rep} BYTE_ARRAY a (UTF8); }}");
    let schema = Arc::new(parse_message_type(&schema_str).unwrap());
    let props = Arc::new(
        WriterProperties::builder()
            .set_dictionary_enabled(true)
            .set_compression(Compression::UNCOMPRESSED)
            .set_writer_version(version)
            .set_data_page_size_limit(page_size_limit)
            .set_write_batch_size(32)
            .build(),
    );
    let mut dense = Vec::new();
    let mut defs = Vec::new();
    for &opt in rows {
        if let Some(b) = opt {
            dense.push(ByteArray::from(b.to_vec()));
            defs.push(1_i16);
        } else {
            defs.push(0_i16);
        }
    }
    let mut file = Vec::new();
    let mut writer = SerializedFileWriter::new(&mut file, schema, props).unwrap();
    let mut rg = writer.next_row_group().unwrap();
    {
        let mut col = rg.next_column().unwrap().unwrap();
        let ColumnWriter::ByteArrayColumnWriter(w) = col.untyped() else {
            panic!("expected ByteArrayColumnWriter");
        };
        w.write_batch(&dense, nullable.then_some(defs.as_slice()), None)
            .unwrap();
        col.close().unwrap();
    }
    rg.close().unwrap();
    writer.close().unwrap();
    file
}

#[test]
fn zero_copy_dict_byte_view_v1_and_v2() {
    let vocab = [
        "",
        "short",
        "exactly_12ch",
        "thirteen_char",
        "https://example.com/some/longer/dictionary/url?param=12345",
        "another-long-dictionary-entry-exceeding-twelve-bytes",
    ];
    for version in [WriterVersion::PARQUET_1_0, WriterVersion::PARQUET_2_0] {
        for nullable in [false, true] {
            let rows_str: Vec<Option<&str>> = (0..300)
                .map(|i| {
                    if nullable && i % 7 == 0 {
                        None
                    } else if i % 25 < 10 {
                        Some(vocab[4])
                    } else {
                        Some(vocab[i % vocab.len()])
                    }
                })
                .collect();
            let rows_bytes: Vec<Option<&[u8]>> =
                rows_str.iter().map(|opt| opt.map(str::as_bytes)).collect();
            let file = write_dict_bytes_file(&rows_bytes, nullable, version, 128);
            let chunk = first_chunk(&file);
            let options = ReadOptions::new()
                .with_validate_utf8(true)
                .with_binary_layout(BinaryLayout::View);
            let mut reader = ColumnReader::new();
            let mut codecs = Codecs::new();
            reader.begin(&chunk, &Limits::new(), options);

            let mut empty_values = [];
            let mut views = vec![0_u8; rows_str.len() * 16];
            let mut validity = vec![0_u8; rows_str.len().div_ceil(8)];
            let mut page_buffers: Vec<ViewBuffer> = Vec::new();
            let mut output = ColumnOutput::new(&mut empty_values)
                .with_views(&mut views)
                .with_view_page_buffers(&mut page_buffers, 0);
            if nullable {
                output = output.with_validity(&mut validity);
            }
            let chunk_bytes = ChunkBytes::new(&file, 0);
            let progress = reader
                .read(
                    chunk_bytes,
                    &mut codecs,
                    &mut output,
                    u32::try_from(rows_str.len()).unwrap(),
                )
                .unwrap();
            assert_eq!(progress.stopped(), Stopped::Done);
            assert_eq!(output.row_count(), u32::try_from(rows_str.len()).unwrap());
            assert_eq!(output.values_size(), 0);
            assert_eq!(
                page_buffers.len(),
                1,
                "all dictionary pages in one batch must share a single ViewBuffer"
            );
            assert_zero_copy_views_resolve(
                &rows_bytes,
                &views,
                nullable.then_some(validity.as_slice()),
                &page_buffers,
                chunk_bytes,
                0,
            );
            let data_slices: Vec<&[u8]> = page_buffers
                .iter()
                .map(|vb| vb.as_slice_in(chunk_bytes).unwrap())
                .collect();
            assert_arrow_string_view(&rows_str, nullable, &views, &data_slices, &validity);
        }
    }
}
