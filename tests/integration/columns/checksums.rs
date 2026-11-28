//! Per-page CRC-32 checksum verification and skip interaction tests.

use bytes::Bytes;
use parkay::Limits;
use parkay::column::{
    ChunkBytes, Codecs, ColumnOutput, ColumnReader, PageError, ReadError, ReadOptions, Stopped,
};
use parquet::column::reader::get_typed_column_reader;
use parquet::data_type::Int32Type;
use parquet::file::reader::{FileReader, SerializedFileReader};

use super::support::{
    arrow_values_at, chunk_at, open_file, parquet_testing_file, read_chunk,
    read_chunk_incrementally, read_chunk_with_options,
};

#[test]
fn valid_page_checksums_match_arrow_rs() {
    for name in [
        "datapage_v1-uncompressed-checksum.parquet",
        "datapage_v1-snappy-compressed-checksum.parquet",
    ] {
        let file = parquet_testing_file(name);
        let opened = open_file(&file);
        for column in 0..2 {
            let expected = arrow_values_at::<Int32Type>(&file, 0, column as usize);
            let chunk = chunk_at(&opened, 0, column).unwrap();
            for batch_row_count in [1, 100, 1024, 100_000] {
                assert_eq!(
                    read_chunk(&file, &chunk, batch_row_count).unwrap(),
                    expected,
                    "{name}: column {column} in batches of {batch_row_count}"
                );
            }
            let (incremental, fetch_count) =
                read_chunk_incrementally(&file, &chunk, 500, ReadOptions::new()).unwrap();
            assert!(fetch_count > 0, "{name}: column {column}");
            assert_eq!(incremental, expected, "{name}: column {column} incremental");
        }
    }
}

#[test]
fn corrupt_page_checksums_are_rejected_unless_disabled() {
    const PAGE_ROWS: u32 = 2560;
    let file = parquet_testing_file("datapage_v1-corrupt-checksum.parquet");
    let opened = open_file(&file);
    let col_a = chunk_at(&opened, 0, 0).unwrap();
    let col_b = chunk_at(&opened, 0, 1).unwrap();
    assert_eq!(col_a.value_count(), u64::from(PAGE_ROWS) * 2);
    assert_eq!(col_b.value_count(), u64::from(PAGE_ROWS) * 2);

    // Confirm arrow-rs (with its `crc` feature enabled) also rejects both columns.
    let arrow = SerializedFileReader::new(Bytes::copy_from_slice(&file)).unwrap();
    for column in 0..2 {
        let reader = arrow
            .get_row_group(0)
            .unwrap()
            .get_column_reader(column)
            .unwrap();
        let mut typed = get_typed_column_reader::<Int32Type>(reader);
        let mut values = Vec::new();
        let mut saw_error = false;
        loop {
            match typed.read_records(1024, None, None, &mut values) {
                Ok((0, _, _)) => break,
                Ok(_) => {}
                Err(_) => {
                    saw_error = true;
                    break;
                }
            }
        }
        assert!(saw_error, "arrow-rs should reject corrupt column {column}");
    }

    // Column `a` has a corrupt byte in page 0 and a valid page 1; column `b` has a valid
    // page 0 and a corrupt byte in page 1.
    for batch_row_count in [100, PAGE_ROWS, 10_000] {
        assert!(
            matches!(
                read_chunk(&file, &col_a, batch_row_count),
                Err(ReadError::Page {
                    offset,
                    source: PageError::Checksum { expected, found }
                }) if offset == col_a.byte_range().start && expected != found
            ),
            "column a should fail CRC on page 0 (batch {batch_row_count})"
        );
        assert!(
            matches!(
                read_chunk(&file, &col_b, batch_row_count),
                Err(ReadError::Page {
                    offset,
                    source: PageError::Checksum { expected, found }
                }) if offset > col_b.byte_range().start && expected != found
            ),
            "column b should fail CRC on page 1 (batch {batch_row_count})"
        );
    }

    // Disabling checksum verification reads both columns cleanly.
    let no_crc = ReadOptions::new().with_verify_checksums(false);
    let a_all = read_chunk_with_options(&file, &col_a, 1000, no_crc).unwrap();
    let b_all = read_chunk_with_options(&file, &col_b, 1000, no_crc).unwrap();
    assert_eq!(a_all.len(), PAGE_ROWS as usize * 2 * 4);
    assert_eq!(b_all.len(), PAGE_ROWS as usize * 2 * 4);
}

#[test]
fn skipping_a_corrupt_checksum_page_reads_the_valid_sibling_page() {
    const PAGE_ROWS: u32 = 2560;
    let file = parquet_testing_file("datapage_v1-corrupt-checksum.parquet");
    let opened = open_file(&file);
    let col_a = chunk_at(&opened, 0, 0).unwrap();
    let col_b = chunk_at(&opened, 0, 1).unwrap();
    let no_crc = ReadOptions::new().with_verify_checksums(false);
    let a_all = read_chunk_with_options(&file, &col_a, 1000, no_crc).unwrap();
    let b_all = read_chunk_with_options(&file, &col_b, 1000, no_crc).unwrap();
    let bytes = ChunkBytes::new(&file, 0);
    let mut reader = ColumnReader::new();
    let mut codecs = Codecs::new();

    // Skipping only part of the corrupt page of `a` still catches the bad CRC when
    // reading the rest of that page.
    reader.begin(&col_a, &Limits::new(), ReadOptions::new());
    let partial = reader.skip(bytes, &mut codecs, 1000).unwrap();
    assert_eq!(
        (partial.row_count(), partial.stopped()),
        (1000, Stopped::Done)
    );
    let mut partial_buf = [0_u8; 40];
    let mut partial_out = ColumnOutput::new(&mut partial_buf);
    assert!(matches!(
        reader.read(bytes, &mut codecs, &mut partial_out, 10),
        Err(ReadError::Page {
            offset,
            source: PageError::Checksum { .. }
        }) if offset == col_a.byte_range().start
    ));

    // Skipping the whole corrupt page of `a` and reading the valid second page succeeds
    // with checksum verification still enabled.
    reader.begin(&col_a, &Limits::new(), ReadOptions::new());
    let skip_a = reader.skip(bytes, &mut codecs, PAGE_ROWS).unwrap();
    assert_eq!(
        (skip_a.row_count(), skip_a.stopped()),
        (PAGE_ROWS, Stopped::Done)
    );
    let mut tail = vec![0_u8; PAGE_ROWS as usize * 4];
    let mut tail_out = ColumnOutput::new(&mut tail);
    let read_a = reader
        .read(bytes, &mut codecs, &mut tail_out, PAGE_ROWS)
        .unwrap();
    assert_eq!(
        (read_a.row_count(), read_a.stopped()),
        (PAGE_ROWS, Stopped::Done)
    );
    assert_eq!(tail, a_all[PAGE_ROWS as usize * 4..]);

    // Reading the valid first page of `b` and skipping its corrupt second page succeeds.
    reader.begin(&col_b, &Limits::new(), ReadOptions::new());
    let mut head = vec![0_u8; PAGE_ROWS as usize * 4];
    let mut head_out = ColumnOutput::new(&mut head);
    let read_b = reader
        .read(bytes, &mut codecs, &mut head_out, PAGE_ROWS)
        .unwrap();
    assert_eq!(
        (read_b.row_count(), read_b.stopped()),
        (PAGE_ROWS, Stopped::Done)
    );
    assert_eq!(head, b_all[..PAGE_ROWS as usize * 4]);
    let skip_b = reader.skip(bytes, &mut codecs, u32::MAX).unwrap();
    assert_eq!(
        (skip_b.row_count(), skip_b.stopped()),
        (PAGE_ROWS, Stopped::ChunkEnd)
    );
}
