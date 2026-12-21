#![no_main]

use bytes::Bytes;
use libfuzzer_sys::fuzz_target;
use parkay::Limits;
use parkay::read::column::{
    Chunk, ChunkBytes, Codecs, ColumnOutput, ColumnReader, ReadOptions, Stopped, ValuesLayout,
};
use parkay::read::metadata::{ChunkFacts, ChunkSlot, Columns, Opened, Request, open};
use parkay::schema::{LeafSpec, SchemaBuilder};
use parkay::types::{Encoding, PhysicalType, Repetition};
use parkay::write::{
    BitSlice, BloomFilterOptions, ChunkBuffer, ColumnInput, ColumnWriter, CompatibilityProfile,
    Compression, Compressors, EncodingPolicy, FileWriter, PageVersion, ValidityInput, ValuesInput,
    WriterOptions, ZstdLevel,
};
use parquet::column::reader::ColumnReader as ArrowColReader;
use parquet::file::reader::{FileReader, SerializedFileReader};

// Differential round-trip fuzzer: writes valid structured columns across arbitrary
// combinations of physical type, page version, codec, encoding, dictionary, and Bloom
// filter options, then asserts `parkay::read` and `arrow-rs` read identical rows.
fuzz_target!(|data: &[u8]| {
    if data.len() < 8 {
        return;
    }
    let flags = data[0];
    let enc_sel = data[1];
    let codec_sel = data[2];
    let page_rows = u32::from(data[3] % 32) + 1;
    let payload = &data[4..];

    let nullable = (flags & 1) != 0;
    let page_version = if (flags & 2) != 0 {
        PageVersion::V2
    } else {
        PageVersion::V1
    };
    let dict_enabled = (flags & 4) != 0;
    let bloom_enabled = (flags & 8) != 0;
    let profile = match (flags >> 4) % 3 {
        0 => CompatibilityProfile::Portable,
        1 => CompatibilityProfile::Modern,
        _ => CompatibilityProfile::Compact,
    };
    let compression = match codec_sel % 4 {
        0 => Compression::Uncompressed,
        1 => Compression::Snappy,
        2 => Compression::Lz4Raw,
        _ => Compression::Zstd(ZstdLevel::DEFAULT),
    };

    let rep = if nullable {
        Repetition::Optional
    } else {
        Repetition::Required
    };

    let (phys, width, encoding) = match enc_sel % 5 {
        0 => (PhysicalType::Int32, 4_usize, EncodingPolicy::Auto),
        1 => (
            PhysicalType::Int64,
            8_usize,
            EncodingPolicy::Explicit(Encoding::DeltaBinaryPacked),
        ),
        2 => (
            PhysicalType::Double,
            8_usize,
            EncodingPolicy::Explicit(Encoding::ByteStreamSplit),
        ),
        3 => (
            PhysicalType::Float,
            4_usize,
            EncodingPolicy::Explicit(Encoding::Plain),
        ),
        _ => (PhysicalType::Int64, 8_usize, EncodingPolicy::Auto),
    };

    let row_count = (payload.len() / width).min(128);
    if row_count == 0 {
        return;
    }
    let value_bytes = &payload[..row_count * width];

    let Ok(schema) = SchemaBuilder::new("fuzz_rt")
        .add_leaf(LeafSpec::new("c", phys, rep))
        .build()
    else {
        return;
    };

    let mut opts = WriterOptions::from_profile(profile)
        .with_page_version(page_version)
        .with_compression(compression)
        .with_dictionary_enabled(dict_enabled)
        .with_encoding(encoding)
        .with_data_page_row_count_limit(page_rows);
    if bloom_enabled {
        opts = opts.with_bloom_filter(Some(BloomFilterOptions::new()));
    }

    let Ok(mut fw) = FileWriter::new(schema.clone(), opts.clone()) else {
        return;
    };
    let Ok(mut cw) = ColumnWriter::new(&schema, 0, &opts) else {
        return;
    };
    let mut comps = Compressors::new();
    cw.begin_chunk(ChunkBuffer::new()).unwrap();

    let mut val_bitmap = vec![0_u8; row_count.div_ceil(8)];
    for i in 0..row_count {
        if payload[i % payload.len()] & 1 != 0 {
            val_bitmap[i >> 3] |= 1 << (i & 7);
        }
    }
    let Ok(width_u32) = u32::try_from(width) else {
        return;
    };
    let Ok(row_count_u32) = u32::try_from(row_count) else {
        return;
    };
    let input = if nullable {
        ColumnInput::nullable(
            ValuesInput::Fixed {
                values: value_bytes,
                value_size: width_u32,
            },
            ValidityInput::Bitmap(BitSlice::new(&val_bitmap, 0, row_count).unwrap()),
            row_count_u32,
        )
    } else {
        ColumnInput::required(
            ValuesInput::Fixed {
                values: value_bytes,
                value_size: width_u32,
            },
            row_count_u32,
        )
    };
    cw.write_batch(input, &mut comps).unwrap();
    let chunk = cw.finish_chunk(&mut comps).unwrap();

    let mut file = Vec::new();
    file.extend_from_slice(fw.magic_bytes());
    if let Some(d) = chunk.dictionary_page_bytes() {
        file.extend_from_slice(d);
    }
    file.extend_from_slice(chunk.data_page_bytes());
    let (meta, _) = chunk.into_parts();
    let mut rg = fw.begin_row_group(row_count as u64).unwrap();
    rg.add_column_chunk(meta).unwrap();
    let mut bloom = Vec::new();
    rg.finish(&mut bloom).unwrap();
    file.extend_from_slice(&bloom);
    file.extend_from_slice(&fw.finish().unwrap());

    // Read back with `parkay::read`.
    let Opened::File {
        metadata,
        schema: Some(decoded_schema),
    } = open(&file, file.len() as u64, &Limits::new(), None).unwrap()
    else {
        panic!("written file must open");
    };
    let mut facts = ChunkFacts::new();
    metadata
        .extract(
            &Request::new(Columns::All, 0..1).with_location(),
            &mut facts,
        )
        .unwrap();
    let loc = facts
        .location(ChunkSlot {
            row_group: 0,
            column: 0,
        })
        .unwrap();
    let leaf = decoded_schema.column(0).unwrap();
    let rd_chunk = Chunk::new(leaf, loc).unwrap();
    let mut codecs = Codecs::new();
    let mut reader = ColumnReader::new();
    reader.begin(&rd_chunk, &Limits::new(), ReadOptions::new());
    let ValuesLayout::Fixed { value_size } = rd_chunk.values_layout(ReadOptions::new()) else {
        panic!("expected fixed layout");
    };
    let w = value_size as usize;
    let mut out_vals = vec![0_u8; row_count * w];
    let mut out_val = vec![0_u8; row_count.div_ceil(8)];
    let mut pk_rows: Vec<Option<Vec<u8>>> = Vec::with_capacity(row_count);
    loop {
        let mut output = ColumnOutput::new(&mut out_vals);
        if nullable {
            output = output.with_validity(&mut out_val);
        }
        let prog = reader
            .read(
                ChunkBytes::new(&file, 0),
                &mut codecs,
                &mut output,
                row_count_u32,
            )
            .unwrap();
        let n = prog.row_count() as usize;
        for i in 0..n {
            let valid = !nullable || ((out_val[i >> 3] >> (i & 7)) & 1) != 0;
            if valid {
                pk_rows.push(Some(out_vals[i * w..(i + 1) * w].to_vec()));
            } else {
                pk_rows.push(None);
            }
        }
        if matches!(prog.stopped(), Stopped::ChunkEnd) {
            break;
        }
    }
    assert_eq!(pk_rows.len(), row_count);

    // Compare against `arrow-rs` (skipping ALP which arrow-rs does not decode).
    if loc.encodings().contains(Encoding::Alp) {
        return;
    }
    let arrow = SerializedFileReader::new(Bytes::from(file)).unwrap();
    let arrow_rg = arrow.get_row_group(0).unwrap();
    let mut defs = Vec::new();
    let arrow_rows: Vec<Option<Vec<u8>>> = match arrow_rg.get_column_reader(0).unwrap() {
        ArrowColReader::Int32ColumnReader(mut r) => {
            let mut vals = Vec::new();
            let (total, _, _) = r
                .read_records(row_count, nullable.then_some(&mut defs), None, &mut vals)
                .unwrap();
            let mut it = vals.into_iter();
            if nullable {
                defs[..total]
                    .iter()
                    .map(|&d| (d > 0).then(|| it.next().unwrap().to_le_bytes().to_vec()))
                    .collect()
            } else {
                it.map(|v| Some(v.to_le_bytes().to_vec())).collect()
            }
        }
        ArrowColReader::Int64ColumnReader(mut r) => {
            let mut vals = Vec::new();
            let (total, _, _) = r
                .read_records(row_count, nullable.then_some(&mut defs), None, &mut vals)
                .unwrap();
            let mut it = vals.into_iter();
            if nullable {
                defs[..total]
                    .iter()
                    .map(|&d| (d > 0).then(|| it.next().unwrap().to_le_bytes().to_vec()))
                    .collect()
            } else {
                it.map(|v| Some(v.to_le_bytes().to_vec())).collect()
            }
        }
        ArrowColReader::FloatColumnReader(mut r) => {
            let mut vals = Vec::new();
            let (total, _, _) = r
                .read_records(row_count, nullable.then_some(&mut defs), None, &mut vals)
                .unwrap();
            let mut it = vals.into_iter();
            if nullable {
                defs[..total]
                    .iter()
                    .map(|&d| (d > 0).then(|| it.next().unwrap().to_bits().to_le_bytes().to_vec()))
                    .collect()
            } else {
                it.map(|v| Some(v.to_bits().to_le_bytes().to_vec()))
                    .collect()
            }
        }
        ArrowColReader::DoubleColumnReader(mut r) => {
            let mut vals = Vec::new();
            let (total, _, _) = r
                .read_records(row_count, nullable.then_some(&mut defs), None, &mut vals)
                .unwrap();
            let mut it = vals.into_iter();
            if nullable {
                defs[..total]
                    .iter()
                    .map(|&d| (d > 0).then(|| it.next().unwrap().to_bits().to_le_bytes().to_vec()))
                    .collect()
            } else {
                it.map(|v| Some(v.to_bits().to_le_bytes().to_vec()))
                    .collect()
            }
        }
        _ => unreachable!(),
    };
    assert_eq!(arrow_rows, pk_rows);
});
