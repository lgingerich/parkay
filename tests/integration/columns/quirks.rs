//! End-to-end tests for file-level writer quirks (`WriterQuirks`), including PARQUET-816
//! chunk-range padding for `parquet-mr` versions before `1.10.0`.

use parkay::Limits;
use parkay::column::{
    Chunk, ChunkBytes, Codecs, ColumnOutput, ColumnReader, PageError, ReadError, ReadOptions,
    Stopped, WriterQuirks,
};
use parkay::metadata::{ChunkFacts, ChunkSlot, Columns, Request};
use parquet::basic::Compression;
use parquet::file::metadata::{
    ColumnChunkMetaData, FileMetaData, ParquetMetaData, ParquetMetaDataReader,
    ParquetMetaDataWriter, RowGroupMetaData,
};

use super::support::{int32_values, le_bytes, open_file, properties, write_file};

/// Rewrites a Parquet file's footer with a new `created_by` string and subtracts
/// `under_report_bytes` from every column chunk's declared `total_compressed_size`
/// (simulating PARQUET-816).
fn patch_footer_for_parquet_816(
    file: &[u8],
    created_by: Option<&str>,
    under_report_bytes: i64,
) -> Vec<u8> {
    let footer_len = u32::from_le_bytes(file[file.len() - 8..file.len() - 4].try_into().unwrap());
    let footer_start = file.len() - 8 - footer_len as usize;
    let orig = ParquetMetaDataReader::decode_metadata(&file[footer_start..file.len() - 8]).unwrap();
    let orig_fm = orig.file_metadata();

    let new_fm = FileMetaData::new(
        orig_fm.version(),
        orig_fm.num_rows(),
        created_by.map(str::to_owned),
        orig_fm.key_value_metadata().cloned(),
        orig_fm.schema_descr_ptr(),
        orig_fm.column_orders().cloned(),
    );

    let new_rgs: Vec<RowGroupMetaData> = orig
        .row_groups()
        .iter()
        .map(|rg| {
            let mut rg_builder = RowGroupMetaData::builder(rg.schema_descr_ptr())
                .set_num_rows(rg.num_rows())
                .set_total_byte_size(rg.total_byte_size());
            let new_cols: Vec<ColumnChunkMetaData> = rg
                .columns()
                .iter()
                .map(|col| {
                    let mut builder = ColumnChunkMetaData::builder(col.column_descr_ptr())
                        .set_compression(col.compression())
                        .set_encodings(col.encodings().collect())
                        .set_num_values(col.num_values())
                        .set_total_uncompressed_size(col.uncompressed_size())
                        .set_total_compressed_size(col.compressed_size() - under_report_bytes)
                        .set_data_page_offset(col.data_page_offset());
                    if let Some(dict_offset) = col.dictionary_page_offset() {
                        builder = builder.set_dictionary_page_offset(Some(dict_offset));
                    }
                    builder.build().unwrap()
                })
                .collect();
            rg_builder = rg_builder.set_column_metadata(new_cols);
            rg_builder.build().unwrap()
        })
        .collect();

    let data_end = orig
        .row_groups()
        .iter()
        .flat_map(RowGroupMetaData::columns)
        .map(|col| {
            let start = col
                .dictionary_page_offset()
                .unwrap_or_else(|| col.data_page_offset());
            usize::try_from(start + col.compressed_size()).unwrap()
        })
        .max()
        .unwrap_or(footer_start);
    let patched = ParquetMetaData::new(new_fm, new_rgs);
    let mut out = file[..data_end].to_vec();
    ParquetMetaDataWriter::new(&mut out, &patched)
        .finish()
        .unwrap();
    out
}

/// Reads an entire fixed-width chunk by fetching strictly `chunk.byte_range()` from `file`.
fn read_exact_byte_range(
    file: &[u8],
    chunk: &Chunk,
    batch_rows: u32,
) -> Result<Vec<u8>, ReadError> {
    let range = chunk.byte_range();
    let fetched = &file[usize::try_from(range.start).unwrap()..usize::try_from(range.end).unwrap()];
    let bytes = ChunkBytes::new(fetched, range.start);
    let value_size = chunk.value_size().unwrap() as usize;
    let mut reader = ColumnReader::new();
    let mut codecs = Codecs::new();
    reader.begin(chunk, &Limits::new(), ReadOptions::new());
    let mut batch = vec![0_u8; batch_rows as usize * value_size];
    let mut out = Vec::new();
    loop {
        let mut output = ColumnOutput::new(&mut batch);
        let progress = reader.read(bytes, &mut codecs, &mut output, batch_rows)?;
        out.extend_from_slice(&batch[..progress.row_count() as usize * value_size]);
        match progress.stopped() {
            Stopped::Done => {}
            Stopped::ChunkEnd => return Ok(out),
            Stopped::MissingBytes { .. } => {
                panic!("fetched full chunk.byte_range() yet reader asked for more bytes");
            }
            Stopped::OutputFull { .. } => {
                panic!("fixed-width read returned OutputFull");
            }
        }
    }
}

#[test]
fn parquet_816_under_reported_chunk_length_is_read_with_padding() {
    const UNDER_REPORT: i64 = 64;
    let rg0 = int32_values(1_000, 101);
    let rg1 = int32_values(1_000, 202);
    let base = write_file(
        "required int32 a",
        &[rg0.clone(), rg1.clone()],
        properties(Compression::UNCOMPRESSED),
    );
    let file = patch_footer_for_parquet_816(
        &base,
        Some("parquet-mr version 1.8.1 (build 4aba4dae7bb0d4edbcf7923ae1339f28fd3f7fcf)"),
        UNDER_REPORT,
    );

    let opened = open_file(&file);
    let quirks = WriterQuirks::from_metadata(&opened.metadata).unwrap();
    assert_eq!(quirks.chunk_range_padding(), 100);

    let mut facts = ChunkFacts::new();
    opened
        .metadata
        .extract(
            &Request::new(Columns::All, 0..2).with_location(),
            &mut facts,
        )
        .unwrap();

    for (rg_idx, expected_vals) in [rg0, rg1].iter().enumerate() {
        let row_group = u32::try_from(rg_idx).unwrap();
        let loc = facts
            .location(ChunkSlot {
                row_group,
                column: 0,
            })
            .unwrap();
        let unpadded_end = loc.start() + loc.compressed_size();

        let padded = Chunk::new(opened.schema.column(0).unwrap(), loc, quirks).unwrap();
        if row_group == 0 {
            // Interior chunk: full +100 byte padding before the next chunk / footer.
            assert_eq!(padded.byte_range(), loc.start()..unpadded_end + 100);
        } else {
            // Final chunk: only 64 bytes remain before the footer, so padding clamps to `footer_offset`.
            assert_eq!(
                padded.byte_range(),
                loc.start()..opened.metadata.footer_offset()
            );
            assert_eq!(padded.byte_range().end, unpadded_end + 64);
        }

        // Reading strictly `padded.byte_range()` recovers every row.
        assert_eq!(
            read_exact_byte_range(&file, &padded, 257).unwrap(),
            le_bytes(expected_vals)
        );

        // Skipping across the under-reported tail also succeeds cleanly.
        let range = padded.byte_range();
        let fetched =
            &file[usize::try_from(range.start).unwrap()..usize::try_from(range.end).unwrap()];
        let mut reader = ColumnReader::new();
        let mut codecs = Codecs::new();
        reader.begin(&padded, &Limits::new(), ReadOptions::new());
        let progress = reader
            .skip(ChunkBytes::new(fetched, range.start), &mut codecs, 2_000)
            .unwrap();
        assert_eq!(
            (progress.row_count(), progress.stopped()),
            (1_000, Stopped::ChunkEnd)
        );

        // Without PARQUET-816 padding, the last page is truncated by the declared chunk end.
        let unpadded =
            Chunk::new(opened.schema.column(0).unwrap(), loc, WriterQuirks::none()).unwrap();
        assert_eq!(unpadded.byte_range(), loc.start()..unpadded_end);
        assert!(matches!(
            read_exact_byte_range(&file, &unpadded, 257),
            Err(ReadError::Page {
                source: PageError::PastChunkEnd { .. },
                ..
            })
        ));
    }
}

#[test]
fn parquet_816_pads_pre_1_6_and_skips_1_10_0() {
    let vals = int32_values(700, 303);
    let base = write_file(
        "required int32 a",
        std::slice::from_ref(&vals),
        properties(Compression::UNCOMPRESSED),
    );

    // Pre-1.6 parquet-mr (no version number): padded and reads cleanly despite under-report.
    let pre_1_6 = patch_footer_for_parquet_816(
        &base,
        Some("parquet-mr (build 32c46643845ea8a705c35d4ec8fc654cc8ff816d)"),
        48,
    );
    let opened = open_file(&pre_1_6);
    let quirks = WriterQuirks::from_metadata(&opened.metadata).unwrap();
    assert_eq!(quirks.chunk_range_padding(), 100);
    let mut facts = ChunkFacts::new();
    opened
        .metadata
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
    let chunk = Chunk::new(opened.schema.column(0).unwrap(), loc, quirks).unwrap();
    assert_eq!(
        read_exact_byte_range(&pre_1_6, &chunk, 128).unwrap(),
        le_bytes(&vals)
    );

    // Fixed parquet-mr 1.10.0: no padding applied.
    let fixed = patch_footer_for_parquet_816(
        &base,
        Some("parquet-mr version 1.10.0 (build 031a6654009e3b82020012a18434c582bd74c73a)"),
        0,
    );
    let fixed_opened = open_file(&fixed);
    let fixed_quirks = WriterQuirks::from_metadata(&fixed_opened.metadata).unwrap();
    assert_eq!(fixed_quirks.chunk_range_padding(), 0);
    fixed_opened
        .metadata
        .extract(
            &Request::new(Columns::All, 0..1).with_location(),
            &mut facts,
        )
        .unwrap();
    let fixed_loc = facts
        .location(ChunkSlot {
            row_group: 0,
            column: 0,
        })
        .unwrap();
    let fixed_chunk = Chunk::new(
        fixed_opened.schema.column(0).unwrap(),
        fixed_loc,
        fixed_quirks,
    )
    .unwrap();
    assert_eq!(
        fixed_chunk.byte_range(),
        fixed_loc.start()..fixed_loc.start() + fixed_loc.compressed_size()
    );
    assert_eq!(
        read_exact_byte_range(&fixed, &fixed_chunk, 128).unwrap(),
        le_bytes(&vals)
    );
}
