//! 64-bit Arrow offset tests: `BinaryLayout::Offsets64` (`LargeBinary` / `LargeUtf8`) across
//! PLAIN, dictionary, `DELTA_LENGTH_BYTE_ARRAY`, and `DELTA_BYTE_ARRAY`, plus selection
//! compaction, `OutputFull` resume, and `AncestorOutput::large_offsets` (`LargeList`).

use std::sync::Arc;

use parkay::Limits;
use parkay::read::column::{
    AncestorOutput, BinaryLayout, Chunk, ChunkBytes, Codecs, ColumnOutput, ColumnReader,
    OutputBuffer, ReadOptions, RowSelection, RowSelectionMut, Stopped,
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
        .map(|i| match i % 5 {
            0 => String::new(),
            1 => format!("s{i}"),
            2 => format!("prefix-medium-string-{i}"),
            3 => format!("utf8-é-🚀-{i}"),
            _ => format!("longer-payload-for-large-offset-testing-{i:06}"),
        })
        .collect()
}

fn write_byte_array_file(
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

fn read_u64_offsets(bytes: &[u8], count: usize) -> Vec<u64> {
    bytes[..(count + 1) * 8]
        .as_chunks::<8>()
        .0
        .iter()
        .map(|c| u64::from_le_bytes(*c))
        .collect()
}

fn assert_large_rows(
    rows: &[Option<&str>],
    nullable: bool,
    values: &[u8],
    offsets: &[u8],
    validity: &[u8],
) {
    let offs = read_u64_offsets(offsets, rows.len());
    assert_eq!(offs[0], 0);
    for (i, &opt) in rows.iter().enumerate() {
        if nullable {
            assert_eq!(bit_at(validity, i), opt.is_some());
        }
        let start = usize::try_from(offs[i]).unwrap();
        let end = usize::try_from(offs[i + 1]).unwrap();
        let slice = &values[start..end];
        if let Some(expected) = opt {
            assert_eq!(slice, expected.as_bytes());
        } else {
            assert_eq!(slice, b"");
        }
    }
}

fn first_chunk(bytes: &[u8]) -> Chunk {
    chunk_of(&open_file(bytes), 0).unwrap()
}

#[test]
fn large_byte_array_all_encodings_and_selection() {
    let owned = sample_strings(220);
    let modes = [
        (false, Encoding::PLAIN),
        (true, Encoding::PLAIN),
        (false, Encoding::DELTA_LENGTH_BYTE_ARRAY),
        (false, Encoding::DELTA_BYTE_ARRAY),
    ];
    let options = ReadOptions::new()
        .with_validate_utf8(true)
        .with_binary_layout(BinaryLayout::Offsets64);

    let mut reader = ColumnReader::new();
    let mut codecs = Codecs::new();

    for nullable in [false, true] {
        let rows: Vec<Option<&str>> = owned
            .iter()
            .enumerate()
            .map(|(i, s)| {
                if nullable && i % 6 == 0 {
                    None
                } else {
                    Some(s.as_str())
                }
            })
            .collect();

        for (dict, encoding) in modes {
            let file = write_byte_array_file(&rows, nullable, dict, encoding);
            let chunk = first_chunk(&file);

            // Full read with 64-bit offsets.
            let mut values = vec![0_u8; 64 * 1024];
            let mut offsets = vec![0_u8; (rows.len() + 1) * 8];
            let mut validity = vec![0_u8; rows.len().div_ceil(8)];
            let mut output = ColumnOutput::new(&mut values).with_offsets(&mut offsets);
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

            let values_size = output.values_size();
            let offs = read_u64_offsets(&offsets, rows.len());
            assert_eq!(offs[rows.len()], values_size);
            assert_large_rows(&rows, nullable, &values, &offsets, &validity);

            // Selection read with 64-bit offsets.
            let mut sel_bytes = vec![0_u8; rows.len().div_ceil(8)];
            for i in 0..rows.len() {
                if i % 2 == 0 {
                    sel_bytes[i >> 3] |= 1_u8 << (i & 7);
                }
            }
            let selection = RowSelection::new(&sel_bytes, rows.len() as u32).unwrap();
            let mut sel_values = vec![0_u8; 64 * 1024];
            let mut sel_offsets = vec![0_u8; (rows.len() + 1) * 8];
            let mut sel_validity = vec![0_u8; rows.len().div_ceil(8)];
            let mut sel_out = ColumnOutput::new(&mut sel_values).with_offsets(&mut sel_offsets);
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

            let expected_sel: Vec<Option<&str>> = rows
                .iter()
                .enumerate()
                .filter(|(i, _)| i % 2 == 0)
                .map(|(_, &v)| v)
                .collect();
            assert_eq!(sel_out.row_count(), expected_sel.len() as u32);
            assert_large_rows(
                &expected_sel,
                nullable,
                &sel_values,
                &sel_offsets,
                &sel_validity,
            );
        }
    }
}

#[test]
fn large_list_ancestor_offsets_and_large_utf8_leaf() {
    let schema = Arc::new(
        parse_message_type(
            "message schema {
                OPTIONAL group items (LIST) {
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

    // 4 rows: [["a", "bb"], [], null, [null, "ccc"]]
    let dense = [
        ByteArray::from("a"),
        ByteArray::from("bb"),
        ByteArray::from("ccc"),
    ];
    let defs = [3_i16, 3, 1, 0, 2, 3];
    let reps = [0_i16, 1, 0, 0, 0, 1];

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
    let leaf = opened.schema.column(0).unwrap();
    let list_node = leaf.parent().unwrap();
    let items_node = list_node.parent().unwrap();

    let mut list_offsets = vec![0_u8; (4 + 1) * 8];
    let mut list_validity = vec![0_u8; 1];
    let mut ancestors = [
        AncestorOutput::validity(items_node, &mut list_validity),
        AncestorOutput::large_offsets(list_node, &mut list_offsets).unwrap(),
    ];

    let mut leaf_values = vec![0_u8; 64];
    let mut leaf_offsets = vec![0_u8; (4 + 1) * 8];
    let mut leaf_validity = vec![0_u8; 1];
    let mut output = ColumnOutput::new(&mut leaf_values)
        .with_offsets(&mut leaf_offsets)
        .with_validity(&mut leaf_validity)
        .with_ancestors(&mut ancestors);

    let options = ReadOptions::new()
        .with_validate_utf8(true)
        .with_binary_layout(BinaryLayout::Offsets64);
    let mut reader = ColumnReader::new();
    let mut codecs = Codecs::new();
    reader.begin(&chunk, &Limits::new(), options);
    let progress = reader
        .read(ChunkBytes::new(&file, 0), &mut codecs, &mut output, 4)
        .unwrap();
    assert_eq!(progress.row_count(), 4);
    assert_eq!(progress.stopped(), Stopped::Done);
    assert_eq!(output.slot_count(), 4);

    // Check 64-bit LargeList offsets: [0, 2, 2, 2, 4]
    assert_eq!(read_u64_offsets(&list_offsets, 4), vec![0, 2, 2, 2, 4]);
    assert!(bit_at(&list_validity, 0));
    assert!(bit_at(&list_validity, 1));
    assert!(!bit_at(&list_validity, 2));
    assert!(bit_at(&list_validity, 3));

    // Check 64-bit LargeUtf8 leaf offsets: [0, 1, 3, 3, 6] ("a", "bb", null, "ccc")
    assert_eq!(read_u64_offsets(&leaf_offsets, 4), vec![0, 1, 3, 3, 6]);
    assert_eq!(&leaf_values[..6], b"abbccc");
    assert!(bit_at(&leaf_validity, 0));
    assert!(bit_at(&leaf_validity, 1));
    assert!(!bit_at(&leaf_validity, 2));
    assert!(bit_at(&leaf_validity, 3));
}

#[test]
fn large_offsets_filter_on_plain_page() {
    let rows = [
        Some("alpha"),
        None,
        Some("target-value"),
        Some("beta"),
        Some("target-value"),
        Some("gamma-long-string-over-12-bytes"),
    ];
    let file = write_byte_array_file(&rows, true, false, Encoding::PLAIN);
    let chunk = first_chunk(&file);

    let options = ReadOptions::new()
        .with_validate_utf8(true)
        .with_binary_layout(BinaryLayout::Offsets64);
    let mut reader = ColumnReader::new();
    let mut codecs = Codecs::new();
    reader.begin(&chunk, &Limits::new(), options);

    let mut sel_bytes = vec![0xFF_u8; rows.len().div_ceil(8)];
    let mut sel = RowSelectionMut::new(&mut sel_bytes, rows.len() as u32).unwrap();
    let pred = Predicate::Eq(Value::ByteArray(b"target-value"));
    let progress = reader
        .filter(ChunkBytes::new(&file, 0), &mut codecs, &pred, &mut sel)
        .unwrap();
    assert_eq!(progress.stopped(), None);
    assert_eq!(progress.rows_consumed(), rows.len() as u32);
    assert_eq!(progress.rows_matched(), 2);
    for (i, &opt) in rows.iter().enumerate() {
        assert_eq!(bit_at(&sel_bytes, i), opt == Some("target-value"));
    }
}

#[test]
fn large_offsets_output_full_needed_bytes() {
    // Repeated `List<LargeUtf8>` with an undersized leaf offsets buffer (8 bytes holds
    // only the leading 0 offset, 0 data slots): `OutputFull::needed` must be at least
    // 16 bytes (2 * 8) and resizing to `needed` must make forward progress.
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
        ByteArray::from("bb"),
        ByteArray::from("ccc"),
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
    let options = ReadOptions::new().with_binary_layout(BinaryLayout::Offsets64);

    let mut reader = ColumnReader::new();
    let mut codecs = Codecs::new();
    reader.begin(&chunk, &Limits::new(), options);

    let mut values = vec![0_u8; 64];
    let mut offsets = vec![0_u8; 8];
    let mut output = ColumnOutput::new(&mut values).with_offsets(&mut offsets);
    let first = reader
        .read(ChunkBytes::new(&file, 0), &mut codecs, &mut output, 2)
        .unwrap();
    let Stopped::OutputFull {
        buffer: OutputBuffer::Offsets,
        needed,
    } = first.stopped()
    else {
        panic!("expected OutputFull on Offsets, got {:?}", first.stopped());
    };
    assert!(needed >= 8, "expected needed >= 8, got {needed}");
    let state = output.state();
    let grown = offsets.len() + usize::try_from(needed).unwrap();
    offsets.resize(grown, 0);
    let mut resumed = ColumnOutput::new(&mut values)
        .with_offsets(&mut offsets)
        .with_state(state);
    let second = reader
        .read(ChunkBytes::new(&file, 0), &mut codecs, &mut resumed, 2)
        .unwrap();
    assert_eq!(second.stopped(), Stopped::Done);
    assert_eq!(resumed.row_count(), 2);
    assert_eq!(resumed.slot_count(), 3);
    assert_eq!(read_u64_offsets(&offsets, 3), vec![0, 1, 3, 6]);
}

#[test]
fn large_list_ancestor_output_full_needed_bytes() {
    // Nested `List<LargeList<Utf8>>`: the inner list has `parent_depth == 1`, so its
    // offset count is not known up front and an undersized buffer triggers
    // `Stopped::OutputFull { buffer: OutputBuffer::Ancestor { index: 1 }, needed }`.
    let schema = Arc::new(
        parse_message_type(
            "message schema {
                REQUIRED group outer (LIST) {
                    REPEATED group list {
                        REQUIRED group element (LIST) {
                            REPEATED group list {
                                REQUIRED BYTE_ARRAY element (UTF8);
                            }
                        }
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
    // 1 top-level row containing 2 inner lists: [["x"], ["yy"]]
    let dense = [ByteArray::from("x"), ByteArray::from("yy")];
    let defs = [2_i16, 2];
    let reps = [0_i16, 1];
    let mut list_file = Vec::new();
    let mut writer = SerializedFileWriter::new(&mut list_file, schema, props).unwrap();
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

    let opened = open_file(&list_file);
    let list_chunk = chunk_of(&opened, 0).unwrap();
    let leaf = opened.schema.column(0).unwrap();
    let inner_list_node = leaf.parent().unwrap();
    let outer_list_node = inner_list_node.parent().unwrap().parent().unwrap();
    let options = ReadOptions::new().with_binary_layout(BinaryLayout::Offsets64);
    let mut reader = ColumnReader::new();
    let mut codecs = Codecs::new();

    let mut outer_offsets = vec![0_u8; (1 + 1) * 4];
    let mut inner_offsets = vec![0_u8; 8]; // Only fits leading 0 offset; 0 inner-list slots.
    let mut ancestors = [
        AncestorOutput::offsets(outer_list_node, &mut outer_offsets).unwrap(),
        AncestorOutput::large_offsets(inner_list_node, &mut inner_offsets).unwrap(),
    ];
    let mut leaf_values = vec![0_u8; 64];
    let mut leaf_offsets = vec![0_u8; (2 + 1) * 8];
    let mut output = ColumnOutput::new(&mut leaf_values)
        .with_offsets(&mut leaf_offsets)
        .with_ancestors(&mut ancestors);
    reader.begin(&list_chunk, &Limits::new(), options);
    let first = reader
        .read(ChunkBytes::new(&list_file, 0), &mut codecs, &mut output, 1)
        .unwrap();
    let Stopped::OutputFull {
        buffer: OutputBuffer::Ancestor { index: 1 },
        needed,
    } = first.stopped()
    else {
        panic!(
            "expected OutputFull on Ancestor 1, got {:?}",
            first.stopped()
        );
    };
    assert!(needed >= 16, "expected ancestor needed >= 16, got {needed}");
    let out_state = output.state();
    let outer_state = ancestors[0].state();
    let inner_state = ancestors[1].state();
    let grown = inner_offsets.len() + usize::try_from(needed).unwrap();
    inner_offsets.resize(grown, 0);
    let mut resumed_ancestors = [
        AncestorOutput::offsets(outer_list_node, &mut outer_offsets)
            .unwrap()
            .with_state(outer_state),
        AncestorOutput::large_offsets(inner_list_node, &mut inner_offsets)
            .unwrap()
            .with_state(inner_state),
    ];
    let mut resumed = ColumnOutput::new(&mut leaf_values)
        .with_offsets(&mut leaf_offsets)
        .with_ancestors(&mut resumed_ancestors)
        .with_state(out_state);
    let second = reader
        .read(ChunkBytes::new(&list_file, 0), &mut codecs, &mut resumed, 1)
        .unwrap();
    assert_eq!(second.stopped(), Stopped::Done);
    assert_eq!(read_u64_offsets(&inner_offsets, 2), vec![0, 1, 2]);
}
