//! German-style 16-byte view tests (`BinaryLayout::View` -> Arrow `BinaryView` / `Utf8View`):
//! verifying inline (`<= 12` B), out-of-line (`> 12` B), empty data buffer for all-inline
//! columns, zero-copy multi-buffer streaming (`with_view_buffer_index`), selection
//! compaction, all 4 byte-array encodings, and direct `arrow_array::StringViewArray::try_new`
//! validation.

use std::sync::Arc;

use arrow_array::{Array, StringViewArray};
use arrow_buffer::{BooleanBuffer, Buffer, NullBuffer, ScalarBuffer};
use parkay::Limits;
use parkay::column::{
    BinaryLayout, Chunk, ChunkBytes, Codecs, ColumnOutput, ColumnReader, OutputBuffer, ReadOptions,
    RowSelection, Stopped,
};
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
    let mut state = parkay::column::OutputState::default();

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
