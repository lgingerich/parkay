//! Narrowed `INT32` integer tests (`INT_8`, `UINT_8`, `INT_16`, `UINT_16`): verifying that
//! Parkay decodes 4-byte Parquet `INT32` columns with 8-bit / 16-bit integer logical types
//! directly into 1-byte / 2-byte Arrow-layout buffers across PLAIN, dictionary,
//! `DELTA_BINARY_PACKED`, and `BYTE_STREAM_SPLIT` encodings, plus selection and filtering.

use std::sync::Arc;

use parkay::Limits;
use parkay::read::column::{
    Chunk, ChunkBytes, Codecs, ColumnOutput, ColumnReader, ReadOptions, RowSelection,
    RowSelectionMut, Stopped, ValuesLayout,
};
use parkay::read::pruning::{Predicate, Value};
use parquet::basic::{Compression, Encoding};
use parquet::column::writer::ColumnWriter;
use parquet::file::properties::{WriterProperties, WriterVersion};
use parquet::file::writer::SerializedFileWriter;
use parquet::schema::parser::parse_message_type;

use super::support::{bit_at, chunk_of, open_file};

#[derive(Clone, Copy)]
enum NarrowKind {
    Int8,
    Uint8,
    Int16,
    Uint16,
}

impl NarrowKind {
    const fn schema_annotation(self) -> &'static str {
        match self {
            Self::Int8 => "INT_8",
            Self::Uint8 => "UINT_8",
            Self::Int16 => "INT_16",
            Self::Uint16 => "UINT_16",
        }
    }

    const fn output_width(self) -> u32 {
        match self {
            Self::Int8 | Self::Uint8 => 1,
            Self::Int16 | Self::Uint16 => 2,
        }
    }

    fn sample_values(self, count: usize) -> Vec<i32> {
        let edges: &[i32] = match self {
            Self::Int8 => &[i32::from(i8::MIN), -1, 0, 1, 42, i32::from(i8::MAX)],
            Self::Uint8 => &[0, 1, 42, 127, 128, 255],
            Self::Int16 => &[
                i32::from(i16::MIN),
                -256,
                -1,
                0,
                1,
                1024,
                i32::from(i16::MAX),
            ],
            Self::Uint16 => &[0, 1, 255, 32_767, 32_768, 65_535],
        };
        let mut out = Vec::with_capacity(count);
        for i in 0..count {
            if i < edges.len() {
                out.push(edges[i]);
            } else {
                let v = match self {
                    Self::Int8 => i32::from(((i * 37) as u8).cast_signed()),
                    Self::Uint8 => i32::from((i * 37) as u8),
                    Self::Int16 => i32::from(((i * 257) as u16).cast_signed()),
                    Self::Uint16 => i32::from((i * 257) as u16),
                };
                out.push(v);
            }
        }
        out
    }

    fn encode_expected_bytes(self, values: &[Option<i32>]) -> Vec<u8> {
        let width = self.output_width() as usize;
        let mut out = vec![0_u8; values.len() * width];
        for (i, &val) in values.iter().enumerate() {
            if let Some(v) = val {
                let le = v.to_le_bytes();
                out[i * width..(i + 1) * width].copy_from_slice(&le[..width]);
            }
        }
        out
    }
}

fn write_narrow_file(
    kind: NarrowKind,
    rows: &[Option<i32>],
    nullable: bool,
    dict: bool,
    encoding: Encoding,
) -> Vec<u8> {
    let rep = if nullable { "OPTIONAL" } else { "REQUIRED" };
    let schema_str = format!(
        "message schema {{ {rep} INT32 a ({}); }}",
        kind.schema_annotation()
    );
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
        if let Some(v) = opt {
            dense.push(v);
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
        let ColumnWriter::Int32ColumnWriter(w) = col.untyped() else {
            panic!("expected Int32ColumnWriter");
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

#[test]
fn narrow_int_all_types_and_encodings() {
    let kinds = [
        NarrowKind::Int8,
        NarrowKind::Uint8,
        NarrowKind::Int16,
        NarrowKind::Uint16,
    ];
    let modes = [
        (false, Encoding::PLAIN),
        (true, Encoding::PLAIN),
        (false, Encoding::DELTA_BINARY_PACKED),
        (false, Encoding::BYTE_STREAM_SPLIT),
    ];

    let mut reader = ColumnReader::new();
    let mut codecs = Codecs::new();

    for kind in kinds {
        let raw_vals = kind.sample_values(300);
        for nullable in [false, true] {
            let rows: Vec<Option<i32>> = raw_vals
                .iter()
                .enumerate()
                .map(|(i, &v)| {
                    if nullable && i % 5 == 0 {
                        None
                    } else {
                        Some(v)
                    }
                })
                .collect();
            let expected_bytes = kind.encode_expected_bytes(&rows);
            let width = kind.output_width();

            for (dict, encoding) in modes {
                let file = write_narrow_file(kind, &rows, nullable, dict, encoding);
                let chunk = first_chunk(&file);
                assert_eq!(
                    chunk.values_layout(ReadOptions::new()),
                    ValuesLayout::Fixed { value_size: width }
                );

                let mut values = vec![0_u8; rows.len() * width as usize];
                let mut validity = vec![0_u8; rows.len().div_ceil(8)];
                let mut output = ColumnOutput::new(&mut values);
                if nullable {
                    output = output.with_validity(&mut validity);
                }

                reader.begin(&chunk, &Limits::new(), ReadOptions::new());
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
                assert_eq!(output.row_count(), rows.len() as u32);

                for (i, &opt) in rows.iter().enumerate() {
                    if nullable {
                        assert_eq!(bit_at(&validity, i), opt.is_some());
                    }
                    if opt.is_some() {
                        let start = i * width as usize;
                        assert_eq!(
                            &values[start..start + width as usize],
                            &expected_bytes[start..start + width as usize],
                            "mismatch kind={} nullable={nullable} dict={dict} enc={encoding:?} row={i}",
                            kind.schema_annotation()
                        );
                    }
                }
            }
        }
    }
}

#[test]
fn narrow_int_predicates() {
    let mut reader = ColumnReader::new();
    let mut codecs = Codecs::new();

    for (kind, dict) in [
        (NarrowKind::Int8, false),
        (NarrowKind::Uint8, true),
        (NarrowKind::Int16, false),
        (NarrowKind::Uint16, true),
    ] {
        let raw_vals = kind.sample_values(260);
        let rows: Vec<Option<i32>> = raw_vals
            .iter()
            .enumerate()
            .map(|(i, &v)| if i % 7 == 0 { None } else { Some(v) })
            .collect();
        let file = write_narrow_file(kind, &rows, true, dict, Encoding::PLAIN);
        let chunk = first_chunk(&file);
        let chunk_bytes = ChunkBytes::new(&file, 0);

        // 1. Predicate filtering: signed vs unsigned ordering + out-of-range literals.
        let predicates: &[(Predicate<'_>, Box<dyn Fn(i32) -> bool>)] = match kind {
            NarrowKind::Int8 => &[
                (Predicate::Lt(Value::Int32(0)), Box::new(|v| v < 0)),
                (
                    Predicate::Between {
                        low: Value::Int32(-10),
                        high: Value::Int32(50),
                    },
                    Box::new(|v| (-10..=50).contains(&v)),
                ),
                (Predicate::Eq(Value::Int32(200)), Box::new(|_| false)),
            ],
            NarrowKind::Uint8 => &[
                (Predicate::Gt(Value::Int32(127)), Box::new(|v| v > 127)),
                (Predicate::Eq(Value::Int32(255)), Box::new(|v| v == 255)),
            ],
            NarrowKind::Int16 => &[
                (Predicate::Lt(Value::Int32(-100)), Box::new(|v| v < -100)),
                (
                    Predicate::In(&[
                        Value::Int32(-32_768),
                        Value::Int32(1024),
                        Value::Int32(99_999),
                    ]),
                    Box::new(|v| v == -32_768 || v == 1024),
                ),
            ],
            NarrowKind::Uint16 => &[
                (
                    Predicate::GtEq(Value::Int32(32_768)),
                    Box::new(|v| v >= 32_768),
                ),
                (
                    Predicate::Eq(Value::Int32(65_535)),
                    Box::new(|v| v == 65_535),
                ),
            ],
        };

        for (pred, check) in predicates {
            let mut mask_buf = vec![0xFF_u8; rows.len().div_ceil(8)];
            let mut out_sel = RowSelectionMut::new(&mut mask_buf, rows.len() as u32).unwrap();
            reader.begin(&chunk, &Limits::new(), ReadOptions::new());
            let fp = reader
                .filter(chunk_bytes, &mut codecs, pred, &mut out_sel)
                .unwrap();
            assert_eq!(fp.rows_consumed(), rows.len() as u32);
            for (i, &opt) in rows.iter().enumerate() {
                let expected = opt.is_some_and(check);
                assert_eq!(
                    bit_at(&mask_buf, i),
                    expected,
                    "filter mismatch kind={} row={i} val={opt:?} pred={pred:?}",
                    kind.schema_annotation()
                );
            }
        }
    }
}

#[test]
fn narrow_int_selection() {
    let mut reader = ColumnReader::new();
    let mut codecs = Codecs::new();

    for (kind, dict) in [
        (NarrowKind::Int8, false),
        (NarrowKind::Uint8, true),
        (NarrowKind::Int16, false),
        (NarrowKind::Uint16, true),
    ] {
        let raw_vals = kind.sample_values(260);
        let rows: Vec<Option<i32>> = raw_vals
            .iter()
            .enumerate()
            .map(|(i, &v)| if i % 7 == 0 { None } else { Some(v) })
            .collect();
        let file = write_narrow_file(kind, &rows, true, dict, Encoding::PLAIN);
        let chunk = first_chunk(&file);
        let chunk_bytes = ChunkBytes::new(&file, 0);
        let width = kind.output_width() as usize;

        // Selection compaction (exercises portable SIMD WIDTH = 1 | 2 compaction).
        let mut sel_bytes = vec![0_u8; rows.len().div_ceil(8)];
        for i in 0..rows.len() {
            if i % 3 != 0 {
                sel_bytes[i >> 3] |= 1_u8 << (i & 7);
            }
        }
        let selection = RowSelection::new(&sel_bytes, rows.len() as u32).unwrap();
        let mut values = vec![0_u8; rows.len() * width];
        let mut validity = vec![0_u8; rows.len().div_ceil(8)];
        let mut output = ColumnOutput::new(&mut values).with_validity(&mut validity);
        reader.begin(&chunk, &Limits::new(), ReadOptions::new());
        let sp = reader
            .read_selected(chunk_bytes, &mut codecs, selection, &mut output)
            .unwrap();
        assert_eq!(sp.rows_consumed(), rows.len() as u32);

        let expected_selected: Vec<Option<i32>> = rows
            .iter()
            .enumerate()
            .filter(|(i, _)| i % 3 != 0)
            .map(|(_, &v)| v)
            .collect();
        assert_eq!(output.row_count(), expected_selected.len() as u32);
        let expected_bytes = kind.encode_expected_bytes(&expected_selected);
        for (i, &opt) in expected_selected.iter().enumerate() {
            assert_eq!(bit_at(&validity, i), opt.is_some());
            if opt.is_some() {
                assert_eq!(
                    &values[i * width..(i + 1) * width],
                    &expected_bytes[i * width..(i + 1) * width]
                );
            }
        }
    }
}
