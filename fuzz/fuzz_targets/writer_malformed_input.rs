#![no_main]

use libfuzzer_sys::fuzz_target;
use parkay::schema::{GroupSpec, LeafSpec, SchemaBuilder};
use parkay::types::{LogicalType, PhysicalType, Repetition};
use parkay::write::{
    BitSlice, ChunkBuffer, ColumnInput, ColumnWriter, Compressors, DecimalInputWidth,
    DictionaryKeyWidth, DictionaryValuesInput, FileWriter, NarrowIntInput, ValidityInput,
    ValuesInput, WriterOptions,
};

// Fuzzes untrusted `SchemaBuilder`, `ColumnInput`, `ColumnWriter`, and `FileWriter`
// contracts with arbitrary bytes (corrupt offsets, German views, Dremel levels, dictionary
// keys, decimals, UTF-8, and WKB) asserting zero panics and zero OOM.
fuzz_target!(|data: &[u8]| {
    if data.len() < 8 {
        return;
    }
    let selector = data[0];
    let row_count = u32::from(data[1] % 32);
    let payload = &data[2..];

    match selector % 6 {
        0 => {
            // ByteArray32 with arbitrary offsets and UTF-8 validation.
            let Ok(schema) = SchemaBuilder::new("fuzz")
                .add_leaf(
                    LeafSpec::new("s", PhysicalType::ByteArray, Repetition::Optional)
                        .with_logical_type(LogicalType::String),
                )
                .build()
            else {
                return;
            };
            let split = payload.len() / 2;
            let (offsets, values) = payload.split_at(split);
            let opts = WriterOptions::new();
            let Ok(mut cw) = ColumnWriter::new(&schema, 0, &opts) else {
                return;
            };
            let _ = cw.begin_chunk(ChunkBuffer::new());
            let mut comps = Compressors::new();
            let input = ColumnInput::nullable(
                ValuesInput::ByteArray32 { values, offsets },
                ValidityInput::AllValid,
                row_count,
            );
            let _ = cw.write_batch(input, &mut comps);
            let _ = cw.abort_chunk();
        }
        1 => {
            // ByteView with arbitrary 16-byte views and data buffers.
            let Ok(schema) = SchemaBuilder::new("fuzz")
                .add_leaf(LeafSpec::new(
                    "v",
                    PhysicalType::ByteArray,
                    Repetition::Required,
                ))
                .build()
            else {
                return;
            };
            let split = payload.len() / 2;
            let (views, buf0) = payload.split_at(split);
            let buffers: [&[u8]; 1] = [buf0];
            let opts = WriterOptions::new();
            let Ok(mut cw) = ColumnWriter::new(&schema, 0, &opts) else {
                return;
            };
            let _ = cw.begin_chunk(ChunkBuffer::new());
            let mut comps = Compressors::new();
            let input = ColumnInput::required(
                ValuesInput::ByteView {
                    views,
                    buffers: &buffers,
                },
                row_count,
            );
            let _ = cw.write_batch(input, &mut comps);
            let _ = cw.abort_chunk();
        }
        2 => {
            // Nested List<List<Int32>> with arbitrary Dremel levels and values.
            let Ok(schema) = SchemaBuilder::new("fuzz")
                .add_group(
                    GroupSpec::new("o", Repetition::Optional).with_logical_type(LogicalType::List),
                    |o| {
                        o.add_group(GroupSpec::new("list", Repetition::Repeated), |el| {
                            el.add_list("element", Repetition::Optional, |inner| {
                                inner.add_leaf(LeafSpec::new(
                                    "element",
                                    PhysicalType::Int32,
                                    Repetition::Optional,
                                ));
                            });
                        });
                    },
                )
                .build()
            else {
                return;
            };
            let third = payload.len() / 3;
            let defs = &payload[..third];
            let reps = &payload[third..third * 2];
            let values = &payload[third * 2..];
            let opts = WriterOptions::new();
            let Ok(mut cw) = ColumnWriter::new(&schema, 0, &opts) else {
                return;
            };
            let _ = cw.begin_chunk(ChunkBuffer::new());
            let mut comps = Compressors::new();
            let input = ColumnInput::nested(
                ValuesInput::Fixed {
                    values,
                    value_size: 4,
                },
                defs,
                Some(reps),
                row_count,
            );
            let _ = cw.write_batch(input, &mut comps);
            let _ = cw.abort_chunk();
        }
        3 => {
            // Decimal128 into FLBA(4) with arbitrary bytes (tests overflow validation).
            let Ok(schema) = SchemaBuilder::new("fuzz")
                .add_leaf(
                    LeafSpec::new("d", PhysicalType::FixedLenByteArray, Repetition::Required)
                        .with_type_length(4)
                        .with_logical_type(LogicalType::Decimal {
                            scale: 2,
                            precision: 9,
                        }),
                )
                .build()
            else {
                return;
            };
            let opts = WriterOptions::new();
            let Ok(mut cw) = ColumnWriter::new(&schema, 0, &opts) else {
                return;
            };
            let _ = cw.begin_chunk(ChunkBuffer::new());
            let mut comps = Compressors::new();
            let input = ColumnInput::required(
                ValuesInput::Decimal {
                    values: payload,
                    input_width: DecimalInputWidth::Decimal128,
                },
                row_count,
            );
            let _ = cw.write_batch(input, &mut comps);
            let _ = cw.abort_chunk();
        }
        4 => {
            // GEOMETRY WKB parser with arbitrary untrusted byte payloads.
            let Ok(schema) = SchemaBuilder::new("fuzz")
                .add_leaf(
                    LeafSpec::new("g", PhysicalType::ByteArray, Repetition::Required)
                        .with_logical_type(LogicalType::Geometry),
                )
                .build()
            else {
                return;
            };
            let mut offsets = Vec::with_capacity(8);
            offsets.extend_from_slice(&0_i32.to_le_bytes());
            let Ok(payload_len) = i32::try_from(payload.len()) else {
                return;
            };
            offsets.extend_from_slice(&payload_len.to_le_bytes());
            let opts = WriterOptions::new();
            let Ok(mut cw) = ColumnWriter::new(&schema, 0, &opts) else {
                return;
            };
            let _ = cw.begin_chunk(ChunkBuffer::new());
            let mut comps = Compressors::new();
            let input = ColumnInput::required(
                ValuesInput::ByteArray32 {
                    values: payload,
                    offsets: &offsets,
                },
                1,
            );
            if cw.write_batch(input, &mut comps).is_ok()
                && let Ok(chunk) = cw.finish_chunk(&mut comps)
                && let Ok(mut fw) = FileWriter::new(schema, opts)
                && let Ok(mut rg) = fw.begin_row_group(1)
            {
                let (meta, _) = chunk.into_parts();
                let _ = rg.add_column_chunk(meta);
                let mut bloom = Vec::new();
                let _ = rg.finish(&mut bloom);
                let _ = fw.finish();
            }
        }
        _ => {
            // Dictionary + NarrowInt + BitSlice arbitrary input validation.
            let Ok(schema) = SchemaBuilder::new("fuzz")
                .add_leaf(LeafSpec::new(
                    "k",
                    PhysicalType::Int32,
                    Repetition::Optional,
                ))
                .build()
            else {
                return;
            };
            let split = payload.len() / 2;
            let (keys, dict_vals) = payload.split_at(split);
            let dict_len = u32::try_from(dict_vals.len() / 2).unwrap_or(u32::MAX);
            let dict_input = ValuesInput::NarrowInt {
                values: dict_vals,
                width: NarrowIntInput::I16,
            };
            let dict = DictionaryValuesInput::new(&dict_input, ValidityInput::AllValid, dict_len);
            let opts = WriterOptions::new();
            let Ok(mut cw) = ColumnWriter::new(&schema, 0, &opts) else {
                return;
            };
            let _ = cw.begin_chunk(ChunkBuffer::new());
            let mut comps = Compressors::new();
            let validity = BitSlice::new(payload, 0, row_count as usize)
                .map_or(ValidityInput::AllValid, ValidityInput::Bitmap);
            let input = ColumnInput::nullable(
                ValuesInput::Dictionary {
                    keys,
                    key_width: DictionaryKeyWidth::I8,
                    dictionary: dict,
                },
                validity,
                row_count,
            );
            let _ = cw.write_batch(input, &mut comps);
            let _ = cw.abort_chunk();
        }
    }
});
