//! Targeted FRSE (`Encoding::Frse = 11`) column decode benchmarks covering:
//! - Broad sequential scans (`BinaryLayout::View` with `ViewPageSink` and `BinaryLayout::Offsets32`)
//!   across `WholeDictionary` (large dict), `Framed` long strings (`RowLz`/`Symbol`), and
//!   `Framed` hex strings (`Radix`).
//! - Sparse `RowSelection` reads (`1%`, `5%`, and `LIMIT 100` in 65,536-row pages), required
//!   and nullable.
//! - Direct `frse::FrsePage` floor (`open_trusted` + `all_views` / `mask_views`) for reference.
//!
//! Run with: `cargo bench -p parkay --features frse --bench frse`

#![expect(
    clippy::unwrap_used,
    reason = "benchmark setup should panic on invalid fixture generation"
)]

use std::hint::black_box;

use criterion::{Criterion, Throughput, criterion_group, criterion_main};
use frse::{FrseCodec, FrsePage};
use parkay::Limits;
use parkay::read::column::{
    BinaryLayout, Chunk, ChunkBytes, Codecs, ColumnOutput, ColumnReader, OutputBuffer, OutputState,
    ReadOptions, RowSelection, Stopped, ViewBuffer,
};
use parkay::read::metadata::{ChunkFacts, ChunkSlot, Columns, Opened, Request, open};

const ENCODING_FRSE: i32 = 11;
const ENCODING_RLE: i32 = 3;
const TYPE_BYTE_ARRAY: i32 = 6;
const CODEC_UNCOMPRESSED: i32 = 0;

const PAGE_ROWS: usize = 65_536;
const BATCH_ROWS: u32 = 8_192;

// ---------------------------------------------------------------------------
// Minimal Thrift compact encoder for single-column V2 FRSE Parquet files
// ---------------------------------------------------------------------------

struct ThriftWriter {
    out: Vec<u8>,
    last_field: Vec<i16>,
}

impl ThriftWriter {
    fn new() -> Self {
        Self {
            out: Vec::new(),
            last_field: vec![0],
        }
    }

    fn write_varint(&mut self, mut v: u64) {
        while v >= 0x80 {
            self.out.push((v as u8 & 0x7F) | 0x80);
            v >>= 7;
        }
        self.out.push(v as u8);
    }

    fn write_zigzag_i32(&mut self, v: i32) {
        let zz = ((v << 1) ^ (v >> 31)).cast_unsigned();
        self.write_varint(u64::from(zz));
    }

    fn write_zigzag_i64(&mut self, v: i64) {
        let zz = ((v << 1) ^ (v >> 63)).cast_unsigned();
        self.write_varint(zz);
    }

    fn write_field_header(&mut self, field_id: i16, ty: u8) {
        let prev = *self.last_field.last().unwrap();
        let delta = field_id - prev;
        *self.last_field.last_mut().unwrap() = field_id;
        if let Ok(d) = u8::try_from(delta)
            && d > 0
            && d <= 15
        {
            self.out.push((d << 4) | ty);
        } else {
            self.out.push(ty);
            self.write_zigzag_i32(i32::from(field_id));
        }
    }

    fn field_bool(&mut self, field_id: i16, v: bool) {
        self.write_field_header(field_id, if v { 1 } else { 2 });
    }

    fn field_i32(&mut self, field_id: i16, v: i32) {
        self.write_field_header(field_id, 5);
        self.write_zigzag_i32(v);
    }

    fn field_i64(&mut self, field_id: i16, v: i64) {
        self.write_field_header(field_id, 6);
        self.write_zigzag_i64(v);
    }

    fn field_bytes(&mut self, field_id: i16, v: &[u8]) {
        self.write_field_header(field_id, 8);
        self.write_varint(v.len() as u64);
        self.out.extend_from_slice(v);
    }

    fn begin_struct(&mut self, field_id: i16) {
        self.write_field_header(field_id, 12);
        self.last_field.push(0);
    }

    fn end_struct(&mut self) {
        self.out.push(0);
        self.last_field.pop();
    }

    fn begin_list(&mut self, field_id: i16, elem_ty: u8, len: usize) {
        self.write_field_header(field_id, 9);
        if len < 15 {
            self.out.push(((len as u8) << 4) | elem_ty);
        } else {
            self.out.push(0xF0 | elem_ty);
            self.write_varint(len as u64);
        }
    }

    fn list_struct_begin(&mut self) {
        self.last_field.push(0);
    }

    fn list_struct_end(&mut self) {
        self.out.push(0);
        self.last_field.pop();
    }

    fn finish(mut self) -> Vec<u8> {
        self.out.push(0);
        self.out
    }
}

fn encode_rle_def_levels_bool(validity: &[bool]) -> Vec<u8> {
    let mut out = Vec::new();
    let mut idx = 0;
    while idx < validity.len() {
        let group_end = (idx + 8).min(validity.len());
        let mut byte = 0_u8;
        for (bit, &v) in validity[idx..group_end].iter().enumerate() {
            if v {
                byte |= 1_u8 << bit;
            }
        }
        out.push(3);
        out.push(byte);
        idx = group_end;
    }
    out
}

fn build_v2_frse_page(
    entry_count: i32,
    null_count: i32,
    def_levels: &[u8],
    payload: &[u8],
) -> Vec<u8> {
    let body_len = i32::try_from(def_levels.len() + payload.len()).unwrap();
    let mut w = ThriftWriter::new();
    w.field_i32(1, 3); // DATA_PAGE_V2
    w.field_i32(2, body_len);
    w.field_i32(3, body_len);
    w.begin_struct(8); // data_page_header_v2
    w.field_i32(1, entry_count);
    w.field_i32(2, null_count);
    w.field_i32(3, entry_count);
    w.field_i32(4, ENCODING_FRSE);
    w.field_i32(5, i32::try_from(def_levels.len()).unwrap());
    w.field_i32(6, 0);
    w.field_bool(7, false); // is_compressed = false
    w.end_struct();
    let mut page = w.finish();
    page.extend_from_slice(def_levels);
    page.extend_from_slice(payload);
    page
}

fn build_single_col_parquet(
    pages: &[Vec<u8>],
    row_count: usize,
    nullable: bool,
) -> (Vec<u8>, Chunk) {
    let mut file = Vec::new();
    file.extend_from_slice(b"PAR1");
    let data_offset = i64::try_from(file.len()).unwrap();
    for page in pages {
        file.extend_from_slice(page);
    }
    let chunk_size = i64::try_from(file.len()).unwrap() - data_offset;
    let row_count_i64 = i64::try_from(row_count).unwrap();

    let mut w = ThriftWriter::new();
    w.field_i32(1, 2); // version = 2
    // schema
    w.begin_list(2, 12, 2);
    w.list_struct_begin();
    w.field_bytes(4, b"root");
    w.field_i32(5, 1);
    w.list_struct_end();
    w.list_struct_begin();
    w.field_i32(1, TYPE_BYTE_ARRAY);
    w.field_i32(3, i32::from(nullable)); // OPTIONAL / REQUIRED
    w.field_bytes(4, b"col");
    w.field_i32(6, 0); // ConvertedType::UTF8
    w.list_struct_end();

    w.field_i64(3, row_count_i64);

    // row_groups
    w.begin_list(4, 12, 1);
    w.list_struct_begin();
    w.begin_list(1, 12, 1); // columns
    w.list_struct_begin();
    w.field_i64(2, data_offset);
    w.begin_struct(3); // meta_data
    w.field_i32(1, TYPE_BYTE_ARRAY);
    let encodings: &[i32] = if nullable {
        &[ENCODING_FRSE, ENCODING_RLE]
    } else {
        &[ENCODING_FRSE]
    };
    w.begin_list(2, 5, encodings.len());
    for &enc in encodings {
        w.write_zigzag_i32(enc);
    }
    w.begin_list(3, 8, 1);
    w.write_varint(3);
    w.out.extend_from_slice(b"col");
    w.field_i32(4, CODEC_UNCOMPRESSED);
    w.field_i64(5, row_count_i64);
    w.field_i64(6, chunk_size);
    w.field_i64(7, chunk_size);
    w.field_i64(9, data_offset);
    w.end_struct();
    w.list_struct_end();
    w.field_i64(2, chunk_size);
    w.field_i64(3, row_count_i64);
    w.list_struct_end();

    let footer = w.finish();
    file.extend_from_slice(&footer);
    file.extend_from_slice(&(footer.len() as u32).to_le_bytes());
    file.extend_from_slice(b"PAR1");

    let limits = Limits::default();
    let Opened::File { metadata, schema } = open(&file, file.len() as u64, &limits, None).unwrap()
    else {
        panic!("expected File metadata");
    };
    let schema = schema.unwrap();
    let mut facts = ChunkFacts::new();
    let request = Request::new(Columns::All, 0..metadata.row_group_count())
        .with_location()
        .with_data_page_encodings();
    metadata.extract(&request, &mut facts).unwrap();
    let slot = ChunkSlot {
        row_group: 0,
        column: 0,
    };
    let chunk = Chunk::new(schema.column(0).unwrap(), facts.location(slot).unwrap()).unwrap();
    (file, chunk)
}

struct FrseFixture {
    file: Vec<u8>,
    chunk: Chunk,
    raw_frse_page: Vec<u8>,
    row_count: usize,
    total_raw_bytes: usize,
    nullable: bool,
}

fn make_whole_dict_fixture() -> FrseFixture {
    // 65,536 rows with ~20,000 distinct values (mimicking ClickBench SearchPhrase/URL
    // where 8,192 < dict_count / 2!).
    let mut strings = Vec::with_capacity(PAGE_ROWS);
    let mut total_raw = 0_usize;
    let mut state = 0x1234_5678_9abc_def0_u64;
    for i in 0..PAGE_ROWS {
        state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        let s = if (state & 3) != 0 && (i & 1) == 0 {
            // ~37.5% empty strings like SearchPhrase
            String::new()
        } else {
            let id = (state >> 16) % 20_000;
            format!(
                "https://shop.example.com/search?q=item_{id:05}&cat={}",
                id % 47
            )
        };
        total_raw += s.len();
        strings.push(s);
    }
    let refs: Vec<&[u8]> = strings.iter().map(String::as_bytes).collect();
    let frse_buf = FrseCodec::default().encode(&refs).unwrap();
    let raw_frse_page = frse_buf.as_bytes().to_vec();
    let page = build_v2_frse_page(i32::try_from(PAGE_ROWS).unwrap(), 0, &[], &raw_frse_page);
    let (file, chunk) = build_single_col_parquet(&[page], PAGE_ROWS, false);
    FrseFixture {
        file,
        chunk,
        raw_frse_page,
        row_count: PAGE_ROWS,
        total_raw_bytes: total_raw,
        nullable: false,
    }
}

fn make_framed_long_fixture() -> FrseFixture {
    // 65,536 unique ~160B log/body strings (mimicking SearchBench Body -> Framed RowLz/Symbol).
    let mut strings = Vec::with_capacity(PAGE_ROWS);
    let mut total_raw = 0_usize;
    for i in 0..PAGE_ROWS {
        let svc = ["cart", "checkout", "payment", "auth", "inventory", "search"][i % 6];
        let s = format!(
            "2026-12-20T12:{:02}:{:02}.{:03}Z INFO service={svc} trace_id={:016x} \
             request_path=/api/v2/{svc}/items/{i} latency_ms={} status=200 msg=processed_ok_payload_{i}",
            (i / 60) % 60,
            i % 60,
            i % 1000,
            (i as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15),
            (i * 17) % 500,
        );
        total_raw += s.len();
        strings.push(s);
    }
    let refs: Vec<&[u8]> = strings.iter().map(String::as_bytes).collect();
    let frse_buf = FrseCodec::default().encode(&refs).unwrap();
    let raw_frse_page = frse_buf.as_bytes().to_vec();
    let page = build_v2_frse_page(i32::try_from(PAGE_ROWS).unwrap(), 0, &[], &raw_frse_page);
    let (file, chunk) = build_single_col_parquet(&[page], PAGE_ROWS, false);
    FrseFixture {
        file,
        chunk,
        raw_frse_page,
        row_count: PAGE_ROWS,
        total_raw_bytes: total_raw,
        nullable: false,
    }
}

fn make_radix_hex_fixture() -> FrseFixture {
    // 65,536 66-byte Ethereum topic0/address hex strings (mimicking Blockchain -> Framed Radix).
    let mut strings = Vec::with_capacity(PAGE_ROWS);
    let mut total_raw = 0_usize;
    for i in 0..PAGE_ROWS {
        let h1 = (i as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15);
        let h2 = h1.wrapping_mul(0xbf58_476d_1ce4_e5b9);
        let h3 = h2.wrapping_mul(0x94d0_49bb_1331_11eb);
        let h4 = h3.wrapping_mul(0xd6e8_feb8_6659_fd93);
        let s = format!("0x{h1:016x}{h2:016x}{h3:016x}{h4:016x}");
        total_raw += s.len();
        strings.push(s);
    }
    let refs: Vec<&[u8]> = strings.iter().map(String::as_bytes).collect();
    let frse_buf = FrseCodec::default().encode(&refs).unwrap();
    let raw_frse_page = frse_buf.as_bytes().to_vec();
    let page = build_v2_frse_page(i32::try_from(PAGE_ROWS).unwrap(), 0, &[], &raw_frse_page);
    let (file, chunk) = build_single_col_parquet(&[page], PAGE_ROWS, false);
    FrseFixture {
        file,
        chunk,
        raw_frse_page,
        row_count: PAGE_ROWS,
        total_raw_bytes: total_raw,
        nullable: false,
    }
}

fn make_nullable_framed_fixture() -> FrseFixture {
    let mut validity = Vec::with_capacity(PAGE_ROWS);
    let mut dense = Vec::new();
    let mut total_raw = 0_usize;
    let mut null_count = 0_i32;
    for i in 0..PAGE_ROWS {
        if i % 5 == 0 {
            validity.push(false);
            null_count += 1;
        } else {
            validity.push(true);
            let s = format!(
                "2026-12-20T12:{:02}:{:02}Z WARN service=cart trace={:016x} msg=nullable_event_{i}",
                (i / 60) % 60,
                i % 60,
                (i as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15),
            );
            total_raw += s.len();
            dense.push(s);
        }
    }
    let refs: Vec<&[u8]> = dense.iter().map(String::as_bytes).collect();
    let frse_buf = FrseCodec::default().encode(&refs).unwrap();
    let raw_frse_page = frse_buf.as_bytes().to_vec();
    let def_levels = encode_rle_def_levels_bool(&validity);
    let page = build_v2_frse_page(
        i32::try_from(PAGE_ROWS).unwrap(),
        null_count,
        &def_levels,
        &raw_frse_page,
    );
    let (file, chunk) = build_single_col_parquet(&[page], PAGE_ROWS, true);
    FrseFixture {
        file,
        chunk,
        raw_frse_page,
        row_count: PAGE_ROWS,
        total_raw_bytes: total_raw,
        nullable: true,
    }
}

fn build_selection_mask(rows: usize, stride: usize, limit: Option<usize>) -> Vec<u8> {
    let mut mask = vec![0_u8; rows.div_ceil(8)];
    let mut picked = 0_usize;
    let mut i = 0_usize;
    while i < rows {
        mask[i / 8] |= 1_u8 << (i % 8);
        picked += 1;
        if let Some(max) = limit
            && picked >= max
        {
            break;
        }
        i += stride;
    }
    mask
}

struct BenchScratch {
    reader: ColumnReader,
    codecs: Codecs,
    values_buf: Vec<u8>,
    views_buf: Vec<u8>,
    offsets_buf: Vec<u8>,
    validity_buf: Vec<u8>,
    view_page_bufs: Vec<ViewBuffer>,
}

impl BenchScratch {
    fn new() -> Self {
        Self {
            reader: ColumnReader::new(),
            codecs: Codecs::new(),
            values_buf: vec![0_u8; 512 * 1024],
            views_buf: vec![0_u8; PAGE_ROWS * 16],
            offsets_buf: vec![0_u8; (BATCH_ROWS as usize + 1) * 4],
            validity_buf: vec![0_u8; PAGE_ROWS.div_ceil(8)],
            view_page_bufs: Vec::new(),
        }
    }
}

fn read_bulk_view(fixture: &FrseFixture, s: &mut BenchScratch) -> usize {
    let opts = ReadOptions::new()
        .with_binary_layout(BinaryLayout::View)
        .with_validate_utf8(true);
    s.reader.begin(&fixture.chunk, &Limits::default(), opts);
    let mut total_rows = 0_usize;
    let bytes = ChunkBytes::new(&fixture.file, 0);
    while total_rows < fixture.row_count {
        let ask = ((fixture.row_count - total_rows) as u32).min(BATCH_ROWS);
        let mut state = OutputState::default();
        s.view_page_bufs.clear();
        loop {
            let mut out = ColumnOutput::new(s.values_buf.as_mut_slice())
                .with_views(s.views_buf.as_mut_slice())
                .with_view_buffer_index(0)
                .with_view_page_buffers(&mut s.view_page_bufs, 1)
                .with_state(state);
            if fixture.nullable {
                out = out.with_validity(s.validity_buf.as_mut_slice());
            }
            let rem = ask - state.row_count();
            let prog = s.reader.read(bytes, &mut s.codecs, &mut out, rem).unwrap();
            state = out.state();
            match prog.stopped() {
                Stopped::Done | Stopped::ChunkEnd => break,
                Stopped::OutputFull {
                    buffer: OutputBuffer::Values,
                    needed,
                } => {
                    let grow = (s.values_buf.len() * 2)
                        .max(state.values_size() as usize + needed as usize);
                    s.values_buf.resize(grow, 0);
                }
                other => panic!("unexpected stop: {other:?}"),
            }
        }
        total_rows += state.row_count() as usize;
    }
    total_rows
}

fn read_bulk_offsets(fixture: &FrseFixture, s: &mut BenchScratch) -> usize {
    let opts = ReadOptions::new()
        .with_binary_layout(BinaryLayout::Offsets32)
        .with_validate_utf8(true);
    s.reader.begin(&fixture.chunk, &Limits::default(), opts);
    let mut total_rows = 0_usize;
    let bytes = ChunkBytes::new(&fixture.file, 0);
    while total_rows < fixture.row_count {
        let ask = ((fixture.row_count - total_rows) as u32).min(BATCH_ROWS);
        let mut state = OutputState::default();
        loop {
            let mut out = ColumnOutput::new(s.values_buf.as_mut_slice())
                .with_offsets(s.offsets_buf.as_mut_slice())
                .with_state(state);
            if fixture.nullable {
                out = out.with_validity(s.validity_buf.as_mut_slice());
            }
            let rem = ask - state.row_count();
            let prog = s.reader.read(bytes, &mut s.codecs, &mut out, rem).unwrap();
            state = out.state();
            match prog.stopped() {
                Stopped::Done | Stopped::ChunkEnd => break,
                Stopped::OutputFull {
                    buffer: OutputBuffer::Values,
                    needed,
                } => {
                    let grow = (s.values_buf.len() * 2)
                        .max(state.values_size() as usize + needed as usize);
                    s.values_buf.resize(grow, 0);
                }
                other => panic!("unexpected stop: {other:?}"),
            }
        }
        total_rows += state.row_count() as usize;
    }
    total_rows
}

fn read_selected_view(fixture: &FrseFixture, mask: &[u8], s: &mut BenchScratch) -> usize {
    let opts = ReadOptions::new()
        .with_binary_layout(BinaryLayout::View)
        .with_validate_utf8(true);
    s.reader.begin(&fixture.chunk, &Limits::default(), opts);
    let sel = RowSelection::new(mask, fixture.row_count as u32).unwrap();
    let mut state = OutputState::default();
    let mut consumed = 0_u32;
    let bytes = ChunkBytes::new(&fixture.file, 0);
    s.view_page_bufs.clear();
    while consumed < sel.row_count() {
        let rem = sel.slice(consumed, sel.row_count() - consumed).unwrap();
        let mut out = ColumnOutput::new(s.values_buf.as_mut_slice())
            .with_views(s.views_buf.as_mut_slice())
            .with_view_buffer_index(0)
            .with_view_page_buffers(&mut s.view_page_bufs, 1)
            .with_state(state);
        if fixture.nullable {
            out = out.with_validity(s.validity_buf.as_mut_slice());
        }
        let prog = s
            .reader
            .read_selected(bytes, &mut s.codecs, rem, &mut out)
            .unwrap();
        state = out.state();
        consumed += prog.rows_consumed();
        match prog.stopped() {
            None | Some(Stopped::ChunkEnd) => break,
            Some(Stopped::OutputFull {
                buffer: OutputBuffer::Values,
                needed,
            }) => {
                let grow =
                    (s.values_buf.len() * 2).max(state.values_size() as usize + needed as usize);
                s.values_buf.resize(grow, 0);
            }
            Some(other) => panic!("unexpected stop: {other:?}"),
        }
    }
    state.row_count() as usize
}

fn pack_u64_words(mask: &[u8]) -> Vec<u64> {
    mask.chunks(8)
        .map(|ch| {
            let mut b = [0_u8; 8];
            b[..ch.len()].copy_from_slice(ch);
            u64::from_le_bytes(b)
        })
        .collect()
}

fn bench_frse_bulk(c: &mut Criterion, fixtures: &[(&str, &FrseFixture)], s: &mut BenchScratch) {
    let mut group = c.benchmark_group("frse_bulk");
    for &(name, fix) in fixtures {
        group.throughput(Throughput::Bytes(fix.total_raw_bytes as u64));
        group.bench_function(format!("{name}_view"), |b| {
            b.iter(|| black_box(read_bulk_view(fix, s)));
        });
        group.bench_function(format!("{name}_offsets"), |b| {
            b.iter(|| black_box(read_bulk_offsets(fix, s)));
        });
        group.bench_function(format!("{name}_frse_floor_all_views"), |b| {
            let mut data = Vec::new();
            let mut views = Vec::new();
            b.iter(|| {
                let page = FrsePage::open_trusted(&fix.raw_frse_page).unwrap();
                let outlined = page.decode().all_views(0, &mut data, &mut views);
                black_box((outlined, data.len(), views.len()))
            });
        });
    }
    group.finish();
}

fn bench_frse_sparse(
    c: &mut Criterion,
    fixtures: &[(&str, &FrseFixture)],
    framed_long: &FrseFixture,
    s: &mut BenchScratch,
) {
    let mask_1pct = build_selection_mask(PAGE_ROWS, 100, None);
    let mask_5pct = build_selection_mask(PAGE_ROWS, 20, None);
    let mask_limit100 = build_selection_mask(PAGE_ROWS, 100, Some(100));
    let mask_1pct_u64 = pack_u64_words(&mask_1pct);
    let mask_5pct_u64 = pack_u64_words(&mask_5pct);

    let mut group = c.benchmark_group("frse_sparse");
    for &(name, fix) in fixtures {
        group.bench_function(format!("{name}_sel_1pct_view"), |b| {
            b.iter(|| black_box(read_selected_view(fix, &mask_1pct, s)));
        });
        group.bench_function(format!("{name}_sel_5pct_view"), |b| {
            b.iter(|| black_box(read_selected_view(fix, &mask_5pct, s)));
        });
    }
    group.bench_function("framed_long_limit100_view", |b| {
        b.iter(|| black_box(read_selected_view(framed_long, &mask_limit100, s)));
    });
    group.bench_function("framed_long_frse_floor_1pct", |b| {
        let mut data = Vec::new();
        let mut views = Vec::new();
        b.iter(|| {
            let page = FrsePage::open_trusted(&framed_long.raw_frse_page).unwrap();
            let outlined = page
                .decode()
                .mask_views(&mask_1pct_u64, 0, &mut data, &mut views)
                .unwrap();
            black_box((outlined, data.len(), views.len()))
        });
    });
    group.bench_function("framed_long_frse_floor_5pct", |b| {
        let mut data = Vec::new();
        let mut views = Vec::new();
        b.iter(|| {
            let page = FrsePage::open_trusted(&framed_long.raw_frse_page).unwrap();
            let outlined = page
                .decode()
                .mask_views(&mask_5pct_u64, 0, &mut data, &mut views)
                .unwrap();
            black_box((outlined, data.len(), views.len()))
        });
    });
    group.finish();
}

fn bench_frse(c: &mut Criterion) {
    let whole_dict = make_whole_dict_fixture();
    let framed_long = make_framed_long_fixture();
    let radix_hex = make_radix_hex_fixture();
    let nullable_framed = make_nullable_framed_fixture();
    let mut scratch = BenchScratch::new();

    bench_frse_bulk(
        c,
        &[
            ("whole_dict", &whole_dict),
            ("framed_long", &framed_long),
            ("radix_hex", &radix_hex),
        ],
        &mut scratch,
    );
    bench_frse_sparse(
        c,
        &[
            ("whole_dict", &whole_dict),
            ("framed_long", &framed_long),
            ("radix_hex", &radix_hex),
            ("nullable_framed", &nullable_framed),
        ],
        &framed_long,
        &mut scratch,
    );
}

criterion_group!(benches, bench_frse);
criterion_main!(benches);
