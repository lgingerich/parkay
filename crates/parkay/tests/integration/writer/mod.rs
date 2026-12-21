//! Integration tests for `parkay::write`: dual-reader differential oracle
//! verifying every written file with BOTH `parkay::read` AND `arrow-rs` (`parquet`).

mod encodings;
#[cfg(feature = "encryption")]
mod encryption;
mod nested;
mod stats_and_indexes;

use std::sync::Arc;

use bytes::Bytes;
use parkay::Limits;
use parkay::errors::WriteError;
use parkay::read::column::{
    Chunk, ChunkBytes, Codecs, ColumnOutput, ColumnReader, ReadOptions, Stopped, ValuesLayout,
};
use parkay::read::metadata::{ChunkFacts, ChunkSlot, Columns, Metadata, Opened, Request, open};
use parkay::schema::{LeafSpec, Schema, SchemaBuilder};
use parkay::types::{LogicalType, PhysicalType, Repetition};
use parkay::write::{
    BitSlice, BrotliLevel, ChunkBuffer, ColumnInput, ColumnWriter, ColumnWriterOptions,
    CompatibilityProfile, Compression, Compressors, DecimalInputWidth, DictionaryKeyWidth,
    DictionaryValuesInput, FileWriter, GzipLevel, NarrowIntInput, PageVersion, SortingColumn,
    ValidityInput, ValuesInput, WriterOptions, ZstdLevel,
};
use parquet::column::reader::ColumnReader as ArrowColReader;
use parquet::data_type::{ByteArray, FixedLenByteArray, Int96};
use parquet::file::reader::{FileReader, SerializedFileReader};

/// Writes one or more row groups to an in-memory Parquet file using `parkay::write`.
fn write_file(
    schema: &Schema,
    options: &WriterOptions,
    row_groups: &[(&[ColumnInput<'_>], u64)],
) -> Result<Vec<u8>, WriteError> {
    let mut file_writer = FileWriter::new(schema.clone(), options.clone())?;
    let mut out = Vec::new();
    out.extend_from_slice(file_writer.magic_bytes());

    let mut compressors = Compressors::new();
    let mut col_writers: Vec<ColumnWriter> = (0..schema.column_count())
        .map(|i| ColumnWriter::new(schema, i, options))
        .collect::<Result<_, _>>()?;
    let mut bufs: Vec<ChunkBuffer> = (0..schema.column_count())
        .map(|_| ChunkBuffer::new())
        .collect();
    let mut bloom_buf = Vec::new();

    for &(inputs, rg_rows) in row_groups {
        assert_eq!(inputs.len(), col_writers.len());
        for (cw, buf) in col_writers.iter_mut().zip(std::mem::take(&mut bufs)) {
            cw.begin_chunk(buf)?;
        }
        for (cw, &input) in col_writers.iter_mut().zip(inputs) {
            cw.write_batch(input, &mut compressors)?;
        }
        let mut rg = file_writer.begin_row_group(rg_rows)?;
        for cw in &mut col_writers {
            let chunk = cw.finish_chunk(&mut compressors)?;
            if let Some(dict) = chunk.dictionary_page_bytes() {
                out.extend_from_slice(dict);
            }
            out.extend_from_slice(chunk.data_page_bytes());
            let (meta, buf) = chunk.into_parts();
            rg.add_column_chunk(meta)?;
            bufs.push(buf);
        }
        bloom_buf.clear();
        rg.finish(&mut bloom_buf)?;
        out.extend_from_slice(&bloom_buf);
    }

    let tail = file_writer.finish()?;
    out.extend_from_slice(&tail);
    Ok(out)
}

/// Opens a written Parquet byte buffer with `parkay::read::metadata::open`.
fn open_parkay(bytes: &[u8]) -> (Metadata, Schema) {
    let Opened::File { metadata, schema } =
        open(bytes, bytes.len() as u64, &Limits::new(), None).unwrap()
    else {
        panic!("full file buffer must open in one pass");
    };
    (metadata, schema.unwrap())
}

/// Decoded rows for one column chunk: `None` for null, `Some(bytes)` for non-null
/// (booleans as `[0]`/`[1]`, fixed-width as raw LE bytes, byte arrays as raw payload).
struct ParkayDecoded {
    rows: Vec<Option<Vec<u8>>>,
}

fn read_parkay_column(bytes: &[u8], rg: u32, col: u32) -> ParkayDecoded {
    let (meta, schema) = open_parkay(bytes);
    let mut facts = ChunkFacts::new();
    let request = Request::new(Columns::All, 0..meta.row_group_count()).with_location();
    meta.extract(&request, &mut facts).unwrap();
    let loc = facts
        .location(ChunkSlot {
            row_group: rg,
            column: col,
        })
        .unwrap();
    let leaf = schema.column(col).unwrap();
    let chunk = Chunk::new(leaf, loc).unwrap();
    let nullable = leaf.definition_level_max() > 0;
    let options = ReadOptions::new();
    let layout = chunk.values_layout(options);

    let mut codecs = Codecs::new();
    let mut reader = ColumnReader::new();
    reader.begin(&chunk, &Limits::new(), options);

    let batch_rows = 1024_u32;
    let mut val_buf = vec![0_u8; 256 * 1024];
    let mut off_buf = vec![0_u8; (batch_rows as usize + 1) * 4];
    let mut validity_buf = vec![0_u8; (batch_rows as usize).div_ceil(8)];
    let mut rows = Vec::new();

    loop {
        let mut output = ColumnOutput::new(&mut val_buf);
        if layout == ValuesLayout::Variable {
            output = output.with_offsets(&mut off_buf);
        }
        if nullable {
            output = output.with_validity(&mut validity_buf);
        }
        let progress = reader
            .read(
                ChunkBytes::new(bytes, 0),
                &mut codecs,
                &mut output,
                batch_rows,
            )
            .unwrap();
        let n = progress.row_count() as usize;
        let values_size = output.values_size() as usize;
        let is_valid = |i: usize| !nullable || ((validity_buf[i >> 3] >> (i & 7)) & 1) != 0;
        match layout {
            ValuesLayout::Fixed { value_size } => {
                let w = value_size as usize;
                for i in 0..n {
                    if is_valid(i) {
                        rows.push(Some(val_buf[i * w..(i + 1) * w].to_vec()));
                    } else {
                        rows.push(None);
                    }
                }
            }
            ValuesLayout::Bitmap => {
                for i in 0..n {
                    if is_valid(i) {
                        let bit = (val_buf[i >> 3] >> (i & 7)) & 1;
                        rows.push(Some(vec![bit]));
                    } else {
                        rows.push(None);
                    }
                }
            }
            ValuesLayout::Variable => {
                let vbytes = &val_buf[..values_size];
                for i in 0..n {
                    if is_valid(i) {
                        let s = i32::from_le_bytes(off_buf[i * 4..i * 4 + 4].try_into().unwrap())
                            .cast_unsigned() as usize;
                        let e = i32::from_le_bytes(
                            off_buf[(i + 1) * 4..(i + 1) * 4 + 4].try_into().unwrap(),
                        )
                        .cast_unsigned() as usize;
                        rows.push(Some(vbytes[s..e].to_vec()));
                    } else {
                        rows.push(None);
                    }
                }
            }
            other => panic!("unexpected layout {other:?}"),
        }
        match progress.stopped() {
            Stopped::ChunkEnd => break,
            Stopped::Done | Stopped::OutputFull { .. } => {}
            Stopped::MissingBytes { .. } => panic!("full file bytes provided"),
        }
    }
    ParkayDecoded { rows }
}

/// Helper expanding arrow-rs `(values, opt_defs)` into `Vec<Option<Vec<u8>>>`.
fn arrow_expand<T>(
    vals: &[T],
    defs: Option<&[i16]>,
    total: usize,
    to_bytes: impl Fn(&T) -> Vec<u8>,
) -> Vec<Option<Vec<u8>>> {
    if let Some(defs) = defs {
        let mut iter = vals.iter();
        let out: Vec<Option<Vec<u8>>> = defs[..total]
            .iter()
            .map(|&d| (d > 0).then(|| to_bytes(iter.next().unwrap())))
            .collect();
        assert!(iter.next().is_none());
        out
    } else {
        vals.iter().map(|v| Some(to_bytes(v))).collect()
    }
}

/// Reads all values of `(rg, col)` with `arrow-rs` `SerializedFileReader` and asserts
/// exact bit-for-bit equality with `ParkayDecoded`.
#[expect(
    clippy::too_many_lines,
    reason = "exhaustive 8-physical-type dispatch over arrow-rs ColumnReader"
)]
fn assert_matches_arrow_rs(bytes: &[u8], rg: usize, col: usize, pk: &ParkayDecoded) {
    let arrow_reader = SerializedFileReader::new(Bytes::copy_from_slice(bytes)).unwrap();
    let rg_reader = arrow_reader.get_row_group(rg).unwrap();
    let col_reader = rg_reader.get_column_reader(col).unwrap();
    let descr = arrow_reader.metadata().file_metadata().schema_descr();
    let has_def = descr.column(col).max_def_level() > 0;
    let expected_count = pk.rows.len();

    let arrow_rows: Vec<Option<Vec<u8>>> = match col_reader {
        ArrowColReader::BoolColumnReader(mut r) => {
            let mut vals = Vec::new();
            let mut defs = Vec::new();
            let (total, _, _) = r
                .read_records(
                    expected_count,
                    has_def.then_some(&mut defs),
                    None,
                    &mut vals,
                )
                .unwrap();
            arrow_expand(&vals, has_def.then_some(defs.as_slice()), total, |&b| {
                vec![u8::from(b)]
            })
        }
        ArrowColReader::Int32ColumnReader(mut r) => {
            let mut vals = Vec::new();
            let mut defs = Vec::new();
            let (total, _, _) = r
                .read_records(
                    expected_count,
                    has_def.then_some(&mut defs),
                    None,
                    &mut vals,
                )
                .unwrap();
            arrow_expand(&vals, has_def.then_some(defs.as_slice()), total, |v| {
                v.to_le_bytes().to_vec()
            })
        }
        ArrowColReader::Int64ColumnReader(mut r) => {
            let mut vals = Vec::new();
            let mut defs = Vec::new();
            let (total, _, _) = r
                .read_records(
                    expected_count,
                    has_def.then_some(&mut defs),
                    None,
                    &mut vals,
                )
                .unwrap();
            arrow_expand(&vals, has_def.then_some(defs.as_slice()), total, |v| {
                v.to_le_bytes().to_vec()
            })
        }
        ArrowColReader::Int96ColumnReader(mut r) => {
            let mut vals: Vec<Int96> = Vec::new();
            let mut defs = Vec::new();
            let (total, _, _) = r
                .read_records(
                    expected_count,
                    has_def.then_some(&mut defs),
                    None,
                    &mut vals,
                )
                .unwrap();
            arrow_expand(&vals, has_def.then_some(defs.as_slice()), total, |v| {
                v.to_nanos().to_le_bytes().to_vec()
            })
        }
        ArrowColReader::FloatColumnReader(mut r) => {
            let mut vals = Vec::new();
            let mut defs = Vec::new();
            let (total, _, _) = r
                .read_records(
                    expected_count,
                    has_def.then_some(&mut defs),
                    None,
                    &mut vals,
                )
                .unwrap();
            arrow_expand(&vals, has_def.then_some(defs.as_slice()), total, |v| {
                v.to_bits().to_le_bytes().to_vec()
            })
        }
        ArrowColReader::DoubleColumnReader(mut r) => {
            let mut vals = Vec::new();
            let mut defs = Vec::new();
            let (total, _, _) = r
                .read_records(
                    expected_count,
                    has_def.then_some(&mut defs),
                    None,
                    &mut vals,
                )
                .unwrap();
            arrow_expand(&vals, has_def.then_some(defs.as_slice()), total, |v| {
                v.to_bits().to_le_bytes().to_vec()
            })
        }
        ArrowColReader::ByteArrayColumnReader(mut r) => {
            let mut vals: Vec<ByteArray> = Vec::new();
            let mut defs = Vec::new();
            let (total, _, _) = r
                .read_records(
                    expected_count,
                    has_def.then_some(&mut defs),
                    None,
                    &mut vals,
                )
                .unwrap();
            arrow_expand(&vals, has_def.then_some(defs.as_slice()), total, |v| {
                v.data().to_vec()
            })
        }
        ArrowColReader::FixedLenByteArrayColumnReader(mut r) => {
            let mut vals: Vec<FixedLenByteArray> = Vec::new();
            let mut defs = Vec::new();
            let (total, _, _) = r
                .read_records(
                    expected_count,
                    has_def.then_some(&mut defs),
                    None,
                    &mut vals,
                )
                .unwrap();
            arrow_expand(&vals, has_def.then_some(defs.as_slice()), total, |v| {
                v.data().to_vec()
            })
        }
    };
    assert_eq!(arrow_rows, pk.rows, "rg={rg} col={col}");
}

pub(crate) fn pack_byte_array32(items: &[&[u8]]) -> (Vec<u8>, Vec<u8>) {
    let mut values = Vec::new();
    let mut offsets = Vec::with_capacity((items.len() + 1) * 4);
    offsets.extend_from_slice(&0_i32.to_le_bytes());
    for item in items {
        values.extend_from_slice(item);
        offsets.extend_from_slice(&(values.len() as u32).cast_signed().to_le_bytes());
    }
    (values, offsets)
}

#[test]
fn empty_zero_row_file_opens_in_parkay_and_arrow_rs() {
    let schema = SchemaBuilder::new("root")
        .add_leaf(LeafSpec::new(
            "id",
            PhysicalType::Int64,
            Repetition::Required,
        ))
        .add_leaf(
            LeafSpec::new("label", PhysicalType::ByteArray, Repetition::Optional)
                .with_logical_type(LogicalType::String),
        )
        .build()
        .unwrap();
    let options = WriterOptions::new()
        .with_key_value_metadata("origin", Some("parkay-test"))
        .with_sorting_columns(vec![SortingColumn::new(0, false, false)]);
    let bytes = write_file(&schema, &options, &[]).unwrap();

    let (meta, decoded_schema) = open_parkay(&bytes);
    assert_eq!(meta.row_count(), 0);
    assert_eq!(meta.row_group_count(), 0);
    assert_eq!(decoded_schema, schema);
    assert_eq!(meta.version(), 1);

    let arrow_reader = SerializedFileReader::new(Bytes::from(bytes)).unwrap();
    assert_eq!(arrow_reader.metadata().file_metadata().num_rows(), 0);
    assert_eq!(arrow_reader.metadata().num_row_groups(), 0);
    assert_eq!(arrow_reader.metadata().file_metadata().version(), 1);
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "end-to-end test constructing all 8 Parquet physical types"
)]
fn all_eight_physical_types_required_and_nullable_v1_and_v2_dual_oracle() {
    let schema = SchemaBuilder::new("all_types")
        .add_leaf(LeafSpec::new(
            "bool_req",
            PhysicalType::Boolean,
            Repetition::Required,
        ))
        .add_leaf(LeafSpec::new(
            "i32_opt",
            PhysicalType::Int32,
            Repetition::Optional,
        ))
        .add_leaf(LeafSpec::new(
            "i64_req",
            PhysicalType::Int64,
            Repetition::Required,
        ))
        .add_leaf(LeafSpec::new(
            "i96_opt",
            PhysicalType::Int96,
            Repetition::Optional,
        ))
        .add_leaf(LeafSpec::new(
            "f32_req",
            PhysicalType::Float,
            Repetition::Required,
        ))
        .add_leaf(LeafSpec::new(
            "f64_opt",
            PhysicalType::Double,
            Repetition::Optional,
        ))
        .add_leaf(
            LeafSpec::new("str_opt", PhysicalType::ByteArray, Repetition::Optional)
                .with_logical_type(LogicalType::String),
        )
        .add_leaf(
            LeafSpec::new(
                "flba_req",
                PhysicalType::FixedLenByteArray,
                Repetition::Required,
            )
            .with_type_length(16)
            .with_logical_type(LogicalType::Uuid),
        )
        .build()
        .unwrap();

    let n = 1_500_usize;
    let mut raw_bool_buf = vec![0_u8; (n + 16).div_ceil(8)];
    let mut raw_val_buf = vec![0_u8; (n + 16).div_ceil(8)];
    for i in 0..n {
        if (i * 7 + 3) % 5 != 0 {
            let b = i + 5;
            raw_bool_buf[b >> 3] |= 1 << (b & 7);
        }
        if i % 4 != 0 {
            let b = i + 3;
            raw_val_buf[b >> 3] |= 1 << (b & 7);
        }
    }
    let bool_bits = BitSlice::new(&raw_bool_buf, 5, n).unwrap();
    let val_bits = BitSlice::new(&raw_val_buf, 3, n).unwrap();

    let n_u32 = 1_500_u32;
    let i32_bytes: Vec<u8> = (0..n_u32.cast_signed())
        .flat_map(|i| ((i % 17) - 8).to_le_bytes())
        .collect();
    let i64_bytes: Vec<u8> = (0..i64::from(n_u32))
        .flat_map(|i| (i * 1_000_003 - 500).to_le_bytes())
        .collect();
    let i96_bytes: Vec<u8> = (0..n_u32)
        .flat_map(|i| {
            let mut b = [0_u8; 12];
            b[0..4].copy_from_slice(&(i % 10).to_le_bytes());
            b[4..8].copy_from_slice(&0_u32.to_le_bytes());
            b[8..12].copy_from_slice(&2_440_588_u32.to_le_bytes());
            b
        })
        .collect();
    let f32_bytes: Vec<u8> = (0..n_u32)
        .flat_map(|i| {
            let v: f32 = match i % 7 {
                0 => -0.0,
                1 => 0.0,
                2 => f32::NAN,
                3 => f32::INFINITY,
                4 => f32::NEG_INFINITY,
                _ => f32::from((i % 1000) as u16) * 0.25,
            };
            v.to_bits().to_le_bytes()
        })
        .collect();
    let f64_bytes: Vec<u8> = (0..n_u32)
        .flat_map(|i| {
            let v: f64 = match i % 6 {
                0 => -0.0,
                1 => 0.0,
                2 => f64::NAN,
                3 => f64::INFINITY,
                _ => f64::from(i % 25) * -1.5,
            };
            v.to_bits().to_le_bytes()
        })
        .collect();
    let mut str_values = Vec::new();
    let mut str_offsets: Vec<u8> = Vec::with_capacity((n + 1) * 4);
    str_offsets.extend_from_slice(&0_i32.to_le_bytes());
    for i in 0..n {
        let s = if i % 10 == 0 {
            String::new()
        } else {
            format!("item-{:02}-🦀", i % 19)
        };
        str_values.extend_from_slice(s.as_bytes());
        str_offsets.extend_from_slice(&(str_values.len() as u32).cast_signed().to_le_bytes());
    }
    let flba_bytes: Vec<u8> = (0..n).flat_map(|i| [(i % 13) as u8; 16]).collect();

    let inputs = [
        ColumnInput::required(ValuesInput::Bitmap(bool_bits), n as u32),
        ColumnInput::nullable(
            ValuesInput::Fixed {
                values: &i32_bytes,
                value_size: 4,
            },
            ValidityInput::Bitmap(val_bits),
            n as u32,
        ),
        ColumnInput::required(
            ValuesInput::Fixed {
                values: &i64_bytes,
                value_size: 8,
            },
            n as u32,
        ),
        ColumnInput::nullable(
            ValuesInput::Fixed {
                values: &i96_bytes,
                value_size: 12,
            },
            ValidityInput::Bitmap(val_bits),
            n as u32,
        ),
        ColumnInput::required(
            ValuesInput::Fixed {
                values: &f32_bytes,
                value_size: 4,
            },
            n as u32,
        ),
        ColumnInput::nullable(
            ValuesInput::Fixed {
                values: &f64_bytes,
                value_size: 8,
            },
            ValidityInput::Bitmap(val_bits),
            n as u32,
        ),
        ColumnInput::nullable(
            ValuesInput::ByteArray32 {
                values: &str_values,
                offsets: &str_offsets,
            },
            ValidityInput::Bitmap(val_bits),
            n as u32,
        ),
        ColumnInput::required(
            ValuesInput::Fixed {
                values: &flba_bytes,
                value_size: 16,
            },
            n as u32,
        ),
    ];

    for profile in [CompatibilityProfile::Portable, CompatibilityProfile::Modern] {
        let options = WriterOptions::from_profile(profile).with_data_page_row_count_limit(400);
        let bytes = write_file(
            &schema,
            &options,
            &[(&inputs, n as u64), (&inputs, n as u64)],
        )
        .unwrap();

        let (meta, _) = open_parkay(&bytes);
        assert_eq!(meta.row_group_count(), 2);
        assert_eq!(meta.row_count(), (2 * n) as u64);

        for rg in 0..2 {
            for col in 0..schema.column_count() {
                let pk = read_parkay_column(&bytes, rg, col);
                assert_eq!(pk.rows.len(), n);
                assert_matches_arrow_rs(&bytes, rg as usize, col as usize, &pk);
            }
        }
    }
}

#[test]
fn all_eight_compression_codecs_roundtrip_v1_and_v2() {
    let schema = SchemaBuilder::new("codecs")
        .add_leaf(
            LeafSpec::new("payload", PhysicalType::ByteArray, Repetition::Optional)
                .with_logical_type(LogicalType::String),
        )
        .build()
        .unwrap();

    let n = 500_usize;
    let mut str_values = Vec::new();
    let mut str_offsets = Vec::new();
    str_offsets.extend_from_slice(&0_i32.to_le_bytes());
    for i in 0..n {
        let s = format!("compressible-repeated-string-prefix-{:03}", i % 16);
        str_values.extend_from_slice(s.as_bytes());
        str_offsets.extend_from_slice(&(str_values.len() as u32).cast_signed().to_le_bytes());
    }
    let input = ColumnInput::nullable(
        ValuesInput::ByteArray32 {
            values: &str_values,
            offsets: &str_offsets,
        },
        ValidityInput::AllValid,
        n as u32,
    );

    let codecs = [
        (Compression::Uncompressed, true),
        (Compression::Snappy, true),
        (Compression::Gzip(GzipLevel::DEFAULT), true),
        (Compression::Brotli(BrotliLevel::DEFAULT), true),
        (Compression::Lz4, true),
        (Compression::Zstd(ZstdLevel::DEFAULT), true),
        (Compression::Lz4Raw, true),
        (Compression::Lzo, false),
    ];

    for (compression, check_arrow) in codecs {
        for page_version in [PageVersion::V1, PageVersion::V2] {
            let options = WriterOptions::new()
                .with_page_version(page_version)
                .with_compression(compression)
                .with_dictionary_enabled(false);
            let bytes = write_file(&schema, &options, &[(&[input], n as u64)]).unwrap();
            let pk = read_parkay_column(&bytes, 0, 0);
            assert_eq!(pk.rows.len(), n);
            if check_arrow {
                assert_matches_arrow_rs(&bytes, 0, 0, &pk);
            }
        }
    }
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "end-to-end dictionary abandonment and fallback matrix"
)]
fn dictionary_abandonment_and_fallback_obey_zero_orphan_rule() {
    let schema = SchemaBuilder::new("dict_edge_cases")
        .add_leaf(LeafSpec::new(
            "high_card",
            PhysicalType::Int64,
            Repetition::Required,
        ))
        .add_leaf(LeafSpec::new(
            "page0_cap",
            PhysicalType::ByteArray,
            Repetition::Required,
        ))
        .add_leaf(LeafSpec::new(
            "page1_cap",
            PhysicalType::ByteArray,
            Repetition::Required,
        ))
        .add_leaf(LeafSpec::new(
            "single_val",
            PhysicalType::Int32,
            Repetition::Optional,
        ))
        .add_leaf(LeafSpec::new(
            "all_null",
            PhysicalType::Int32,
            Repetition::Optional,
        ))
        .build()
        .unwrap();

    let n = 5_000_usize;
    let high_card: Vec<u8> = (0..5_000_i64).flat_map(i64::to_le_bytes).collect();

    let mut page0_vals = Vec::new();
    let mut page0_offs = Vec::new();
    page0_offs.extend_from_slice(&0_i32.to_le_bytes());
    for i in 0..n {
        let s = format!("p0-unique-{i:06}");
        page0_vals.extend_from_slice(s.as_bytes());
        page0_offs.extend_from_slice(&(page0_vals.len() as u32).cast_signed().to_le_bytes());
    }

    let mut page1_vals = Vec::new();
    let mut page1_offs = Vec::new();
    page1_offs.extend_from_slice(&0_i32.to_le_bytes());
    for i in 0..n {
        let s = if i < 1_000 {
            format!("low-{}", i % 4)
        } else {
            format!("overflow-unique-string-{i:06}")
        };
        page1_vals.extend_from_slice(s.as_bytes());
        page1_offs.extend_from_slice(&(page1_vals.len() as u32).cast_signed().to_le_bytes());
    }

    let single_vals: Vec<u8> = vec![42_i32; n]
        .into_iter()
        .flat_map(i32::to_le_bytes)
        .collect();

    let inputs = [
        ColumnInput::required(
            ValuesInput::Fixed {
                values: &high_card,
                value_size: 8,
            },
            n as u32,
        ),
        ColumnInput::required(
            ValuesInput::ByteArray32 {
                values: &page0_vals,
                offsets: &page0_offs,
            },
            n as u32,
        ),
        ColumnInput::required(
            ValuesInput::ByteArray32 {
                values: &page1_vals,
                offsets: &page1_offs,
            },
            n as u32,
        ),
        ColumnInput::nullable(
            ValuesInput::Fixed {
                values: &single_vals,
                value_size: 4,
            },
            ValidityInput::AllValid,
            n as u32,
        ),
        ColumnInput::nullable(ValuesInput::AllNull, ValidityInput::AllNull, n as u32),
    ];

    let options = WriterOptions::from_profile(CompatibilityProfile::Modern)
        .with_data_page_row_count_limit(500)
        .with_column_options(
            1,
            ColumnWriterOptions::new().with_dictionary_page_size_limit(128),
        )
        .with_column_options(
            2,
            ColumnWriterOptions::new().with_dictionary_page_size_limit(256),
        );

    let bytes = write_file(&schema, &options, &[(&inputs, n as u64)]).unwrap();
    let (meta, _) = open_parkay(&bytes);
    let mut facts = ChunkFacts::new();
    let request = Request::new(Columns::All, 0..1).with_location();
    meta.extract(&request, &mut facts).unwrap();

    assert_eq!(
        facts
            .location(ChunkSlot {
                row_group: 0,
                column: 1
            })
            .unwrap()
            .dictionary_page_offset(),
        None
    );
    assert!(
        facts
            .location(ChunkSlot {
                row_group: 0,
                column: 2
            })
            .unwrap()
            .dictionary_page_offset()
            .is_some()
    );
    assert!(
        facts
            .location(ChunkSlot {
                row_group: 0,
                column: 3
            })
            .unwrap()
            .dictionary_page_offset()
            .is_some()
    );
    assert_eq!(
        facts
            .location(ChunkSlot {
                row_group: 0,
                column: 4
            })
            .unwrap()
            .dictionary_page_offset(),
        None
    );

    for col in 0..5 {
        let pk = read_parkay_column(&bytes, 0, col);
        assert_eq!(pk.rows.len(), n);
        assert_matches_arrow_rs(&bytes, 0, col as usize, &pk);
    }
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "end-to-end test covering narrow ints, decimals, byte views, and dictionary inputs"
)]
fn narrow_int_decimal_byte_view_and_dictionary_inputs_dual_oracle() {
    let schema =
        SchemaBuilder::new("special_inputs")
            .add_leaf(
                LeafSpec::new("i8_col", PhysicalType::Int32, Repetition::Required)
                    .with_logical_type(LogicalType::Integer {
                        bit_width: 8,
                        signed: true,
                    }),
            )
            .add_leaf(
                LeafSpec::new("u16_col", PhysicalType::Int32, Repetition::Optional)
                    .with_logical_type(LogicalType::Integer {
                        bit_width: 16,
                        signed: false,
                    }),
            )
            .add_leaf(
                LeafSpec::new(
                    "dec128_flba",
                    PhysicalType::FixedLenByteArray,
                    Repetition::Required,
                )
                .with_type_length(16)
                .with_logical_type(LogicalType::Decimal {
                    scale: 2,
                    precision: 38,
                }),
            )
            .add_leaf(
                LeafSpec::new("dec128_ba", PhysicalType::ByteArray, Repetition::Optional)
                    .with_logical_type(LogicalType::Decimal {
                        scale: 2,
                        precision: 38,
                    }),
            )
            .add_leaf(
                LeafSpec::new("view_str", PhysicalType::ByteArray, Repetition::Required)
                    .with_logical_type(LogicalType::String),
            )
            .add_leaf(
                LeafSpec::new("dict_str", PhysicalType::ByteArray, Repetition::Optional)
                    .with_logical_type(LogicalType::String),
            )
            .add_leaf(LeafSpec::new(
                "dict_bool",
                PhysicalType::Boolean,
                Repetition::Optional,
            ))
            .build()
            .unwrap();

    let n = 64_usize;
    let i8_vals: Vec<u8> = (0..n)
        .map(|i| ((i as u8).cast_signed().wrapping_sub(32)).cast_unsigned())
        .collect();
    let u16_vals: Vec<u8> = (0..n as u16)
        .flat_map(|i| (i * 500).to_le_bytes())
        .collect();
    let dec128_vals: Vec<u8> = (0..n as i128)
        .flat_map(|i| ((i - 32) * 1_000_000_000_000).to_le_bytes())
        .collect();

    let mut ool_buf = Vec::new();
    let mut views = Vec::with_capacity(n * 16);
    for i in 0..n {
        let mut v = [0_u8; 16];
        if i % 2 == 0 {
            let s = format!("in-{i:02}");
            v[0..4].copy_from_slice(&(s.len() as u32).cast_signed().to_le_bytes());
            v[4..4 + s.len()].copy_from_slice(s.as_bytes());
        } else {
            let s = format!("out-of-line-string-payload-{i:04}");
            let off = ool_buf.len() as u32;
            ool_buf.extend_from_slice(s.as_bytes());
            v[0..4].copy_from_slice(&(s.len() as u32).cast_signed().to_le_bytes());
            v[4..8].copy_from_slice(&s.as_bytes()[0..4]);
            v[8..12].copy_from_slice(&0_u32.to_le_bytes());
            v[12..16].copy_from_slice(&off.to_le_bytes());
        }
        views.extend_from_slice(&v);
    }
    let view_buffers: [&[u8]; 1] = [&ool_buf];

    let dict_raw = b"alpha_dictbeta_dict_ignoredgamma";
    let dict_offs: Vec<u8> = [0_i32, 10, 19, 27, 32]
        .into_iter()
        .flat_map(i32::to_le_bytes)
        .collect();
    let dict_val_bitmap = [0b0000_1011_u8];
    let dict_values_ba = ValuesInput::ByteArray32 {
        values: dict_raw,
        offsets: &dict_offs,
    };
    let dict_keys: Vec<u8> = (0..n).map(|i| (i % 4) as u8).collect();
    let dict_desc = DictionaryValuesInput::new(
        &dict_values_ba,
        ValidityInput::Bitmap(BitSlice::new(&dict_val_bitmap, 0, 4).unwrap()),
        4,
    )
    .with_identity(0xDEAD_BEEF);

    let bool_dict_bits = [0b0000_0010_u8];
    let bool_dict_vals = ValuesInput::Bitmap(BitSlice::new(&bool_dict_bits, 0, 2).unwrap());
    let bool_dict_keys: Vec<u8> = (0..n).map(|i| (i & 1) as u8).collect();
    let bool_dict_desc = DictionaryValuesInput::new(&bool_dict_vals, ValidityInput::AllValid, 2);

    let inputs = [
        ColumnInput::required(
            ValuesInput::NarrowInt {
                values: &i8_vals,
                width: NarrowIntInput::I8,
            },
            n as u32,
        ),
        ColumnInput::nullable(
            ValuesInput::NarrowInt {
                values: &u16_vals,
                width: NarrowIntInput::U16,
            },
            ValidityInput::AllValid,
            n as u32,
        ),
        ColumnInput::required(
            ValuesInput::Decimal {
                values: &dec128_vals,
                input_width: DecimalInputWidth::Decimal128,
            },
            n as u32,
        ),
        ColumnInput::nullable(
            ValuesInput::Decimal {
                values: &dec128_vals,
                input_width: DecimalInputWidth::Decimal128,
            },
            ValidityInput::AllValid,
            n as u32,
        ),
        ColumnInput::required(
            ValuesInput::ByteView {
                views: &views,
                buffers: &view_buffers,
            },
            n as u32,
        ),
        ColumnInput::nullable(
            ValuesInput::Dictionary {
                keys: &dict_keys,
                key_width: DictionaryKeyWidth::U8,
                dictionary: dict_desc,
            },
            ValidityInput::AllValid,
            n as u32,
        ),
        ColumnInput::nullable(
            ValuesInput::Dictionary {
                keys: &bool_dict_keys,
                key_width: DictionaryKeyWidth::U8,
                dictionary: bool_dict_desc,
            },
            ValidityInput::AllValid,
            n as u32,
        ),
    ];

    let bytes = write_file(
        &schema,
        &WriterOptions::from_profile(CompatibilityProfile::Modern),
        &[(&inputs, n as u64)],
    )
    .unwrap();

    // Verify all 7 columns in both parkay and arrow-rs!
    // Columns 4, 5, 6 have identical physical and logical byte layouts.
    for col in [4_u32, 5, 6] {
        let pk = read_parkay_column(&bytes, 0, col);
        assert_eq!(pk.rows.len(), n);
        assert_matches_arrow_rs(&bytes, 0, col as usize, &pk);
    }
    // Columns 0 (i8) and 1 (u16): parkay narrows to 1B/2B while arrow-rs reads physical i32.
    let pk_i8 = read_parkay_column(&bytes, 0, 0);
    let pk_i8_widened = ParkayDecoded {
        rows: pk_i8
            .rows
            .iter()
            .map(|r| {
                r.as_ref()
                    .map(|b| i32::from(b[0].cast_signed()).to_le_bytes().to_vec())
            })
            .collect(),
    };
    assert_matches_arrow_rs(&bytes, 0, 0, &pk_i8_widened);

    let pk_u16 = read_parkay_column(&bytes, 0, 1);
    let pk_u16_widened = ParkayDecoded {
        rows: pk_u16
            .rows
            .iter()
            .map(|r| {
                r.as_ref().map(|b| {
                    i32::from(u16::from_le_bytes([b[0], b[1]]))
                        .to_le_bytes()
                        .to_vec()
                })
            })
            .collect(),
    };
    assert_matches_arrow_rs(&bytes, 0, 1, &pk_u16_widened);

    // Columns 2 & 3 (decimals): parkay converts to 16-byte LE i128.
    for col in [2_u32, 3] {
        let pk = read_parkay_column(&bytes, 0, col);
        assert_eq!(pk.rows.len(), n);
        for (i, row) in pk.rows.iter().enumerate() {
            let expected = (((i as i128) - 32) * 1_000_000_000_000).to_le_bytes();
            assert_eq!(
                row.as_deref(),
                Some(expected.as_slice()),
                "col={col} row={i}"
            );
        }
    }
}

#[test]
fn malformed_inputs_return_typed_errors_and_abort_chunk_recovers_buffer() {
    let schema = SchemaBuilder::new("errors")
        .add_leaf(
            LeafSpec::new("s", PhysicalType::ByteArray, Repetition::Required)
                .with_logical_type(LogicalType::String),
        )
        .build()
        .unwrap();
    let options = WriterOptions::new();
    let mut compressors = Compressors::new();
    let mut cw = ColumnWriter::new(&schema, 0, &options).unwrap();

    let bad_utf8 = [0xFF_u8, 0xFE];
    let offs: Vec<u8> = [0_i32, 2].into_iter().flat_map(i32::to_le_bytes).collect();
    let bad_input = ColumnInput::required(
        ValuesInput::ByteArray32 {
            values: &bad_utf8,
            offsets: &offs,
        },
        1,
    );
    assert!(matches!(
        cw.write_batch(bad_input, &mut compressors),
        Err(WriteError::ChunkNotStarted)
    ));

    cw.begin_chunk(ChunkBuffer::new()).unwrap();
    assert!(matches!(
        cw.write_batch(bad_input, &mut compressors),
        Err(WriteError::InvalidUtf8 { slot: 0 })
    ));
    assert!(matches!(
        cw.finish_chunk(&mut compressors),
        Err(WriteError::ChunkNotStarted)
    ));
    let reclaimed = cw.abort_chunk().expect("buffer reclaimed after error");

    cw.begin_chunk(reclaimed).unwrap();
    let bad_offs: Vec<u8> = [2_i32, 1].into_iter().flat_map(i32::to_le_bytes).collect();
    let bad_off_input = ColumnInput::required(
        ValuesInput::ByteArray32 {
            values: b"ab",
            offsets: &bad_offs,
        },
        1,
    );
    assert!(matches!(
        cw.write_batch(bad_off_input, &mut compressors),
        Err(WriteError::InvalidOffsets { .. })
    ));

    let mut fw = FileWriter::new(schema, options).unwrap();
    assert!(matches!(
        fw.begin_row_group(0),
        Err(WriteError::EmptyRowGroup)
    ));
    let _fw_arc = Arc::new(fw);
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "grouped Pass A regression suite covering schema limits, all-null, dict nulls, and FLBA stats"
)]
fn pass_a_correctness_regressions_all_null_flba_stats_and_limits() {
    use parkay::errors::SchemaBuildError;
    use parkay::schema::GroupSpec;

    // 1. FixedLenByteArray type_length > i32::MAX rejected cleanly.
    assert!(matches!(
        SchemaBuilder::new("bad_len")
            .add_leaf(
                LeafSpec::new(
                    "huge",
                    PhysicalType::FixedLenByteArray,
                    Repetition::Required
                )
                .with_type_length((i32::MAX as u32) + 1)
            )
            .build(),
        Err(SchemaBuildError::InvalidFixedLen { .. })
    ));

    // 2. ValuesInput::Dictionary wrapping ValuesInput::AllNull with AllValid validity rejected (no panic).
    let opt_i32_schema = SchemaBuilder::new("opt_i32")
        .add_leaf(LeafSpec::new(
            "x",
            PhysicalType::Int32,
            Repetition::Optional,
        ))
        .build()
        .unwrap();
    let mut cw = ColumnWriter::new(&opt_i32_schema, 0, &WriterOptions::new()).unwrap();
    let mut comps = Compressors::new();
    cw.begin_chunk(ChunkBuffer::new()).unwrap();
    let keys = [0_u8, 0, 0, 0];
    let dict_input = DictionaryValuesInput::new(&ValuesInput::AllNull, ValidityInput::AllValid, 1);
    assert!(matches!(
        cw.write_batch(
            ColumnInput::nullable(
                ValuesInput::Dictionary {
                    keys: &keys,
                    key_width: DictionaryKeyWidth::I32,
                    dictionary: dict_input,
                },
                ValidityInput::AllValid,
                1,
            ),
            &mut comps,
        ),
        Err(WriteError::InputTypeMismatch { .. })
    ));

    // 3. ColumnInput::nullable(ValuesInput::AllNull, ValidityInput::AllValid, n) rejected.
    let buf = cw.abort_chunk().unwrap();
    cw.begin_chunk(buf).unwrap();
    assert!(matches!(
        cw.write_batch(
            ColumnInput::nullable(ValuesInput::AllNull, ValidityInput::AllValid, 3),
            &mut comps,
        ),
        Err(WriteError::InputLengthMismatch {
            expected: 3,
            found: 0
        })
    ));

    // 4. Null entry in DictionaryValuesInput rejected on `struct [OPTIONAL] -> leaf [REQUIRED]`.
    let nested_req_schema = SchemaBuilder::new("nested_req")
        .add_group(GroupSpec::new("s", Repetition::Optional), |g| {
            g.add_leaf(LeafSpec::new(
                "x",
                PhysicalType::Int32,
                Repetition::Required,
            ));
        })
        .build()
        .unwrap();
    let mut ncw = ColumnWriter::new(&nested_req_schema, 0, &WriterOptions::new()).unwrap();
    ncw.begin_chunk(ChunkBuffer::new()).unwrap();
    let dict_vals = ValuesInput::Fixed {
        values: &0_i32.to_le_bytes(),
        value_size: 4,
    };
    let null_dict = DictionaryValuesInput::new(&dict_vals, ValidityInput::AllNull, 1);
    assert!(matches!(
        ncw.write_batch(
            ColumnInput::nullable(
                ValuesInput::Dictionary {
                    keys: &keys,
                    key_width: DictionaryKeyWidth::I32,
                    dictionary: null_dict,
                },
                ValidityInput::AllValid,
                1,
            ),
            &mut comps,
        ),
        Err(WriteError::UnexpectedValidity)
    ));

    // 5. FixedLenByteArray(80) statistics must NEVER be truncated below 80 bytes.
    let flba_schema = SchemaBuilder::new("flba80")
        .add_leaf(
            LeafSpec::new("f", PhysicalType::FixedLenByteArray, Repetition::Required)
                .with_type_length(80),
        )
        .build()
        .unwrap();
    let mut raw = Vec::with_capacity(160);
    raw.extend_from_slice(&[b'a'; 80]);
    raw.extend_from_slice(&[b'z'; 80]);
    let flba_opts = WriterOptions::new()
        .with_statistics_truncate_length(Some(16))
        .with_column_index_truncate_length(Some(16));
    let flba_inputs = [ColumnInput::required(
        ValuesInput::Fixed {
            values: &raw,
            value_size: 80,
        },
        2,
    )];
    let flba_bytes = write_file(&flba_schema, &flba_opts, &[(&flba_inputs, 2)]).unwrap();
    let (meta, _) = open_parkay(&flba_bytes);
    let mut facts = ChunkFacts::new();
    meta.extract(
        &Request::new(Columns::All, 0..1).with_statistics(),
        &mut facts,
    )
    .unwrap();
    let st = facts
        .statistics(ChunkSlot {
            row_group: 0,
            column: 0,
        })
        .unwrap();
    assert_eq!(st.min(&meta, &facts).unwrap().len(), 80);
    assert_eq!(st.max(&meta, &facts).unwrap().len(), 80);
}
