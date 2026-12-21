//! End-to-end `DataFusion` SQL integration tests for `Encoding::FRSE` Parquet files:
//! verifies identical output between `encoded_pushdown = true` (`parkay-frse`),
//! `encoded_pushdown = false` (`parkay-frse-nopush`), and a reference in-memory
//! `RecordBatch` across projected and non-projected FRSE filters, nullable and required
//! columns, and `Utf8View` / `Utf8` schemas.

use std::sync::Arc;

#[cfg(feature = "frse")]
use arrow_array::{Array, Int64Array, RecordBatch, StringArray, StringViewArray};
#[cfg(feature = "frse")]
use arrow_schema::{DataType, Field, Schema};
use datafusion::error::Result as DFResult;
use datafusion::prelude::SessionContext;
#[cfg(feature = "frse")]
use parkay_datafusion::ParkayOptions;
use parkay_datafusion::ParkayTable;
use tempfile::TempDir;

const ENCODING_PLAIN: i32 = 0;
const ENCODING_RLE: i32 = 3;
const ENCODING_FRSE: i32 = 11;

const TYPE_INT64: i32 = 2;
const TYPE_BYTE_ARRAY: i32 = 6;
const CODEC_UNCOMPRESSED: i32 = 0;

// ---------------------------------------------------------------------------
// Minimal Thrift compact encoder to build a valid multi-column FRSE Parquet file
// ---------------------------------------------------------------------------

#[derive(Clone, Copy)]
enum ElemType {
    I32 = 5,
    Binary = 8,
    Struct = 12,
}

enum ThriftVal {
    Bool(bool),
    I32(i32),
    I64(i64),
    Binary(Vec<u8>),
    List(ElemType, Vec<Self>),
    Struct(Vec<(i16, Self)>),
}

impl ThriftVal {
    const fn wire_code(&self) -> u8 {
        match self {
            Self::Bool(true) => 1,
            Self::Bool(false) => 2,
            Self::I32(_) => 5,
            Self::I64(_) => 6,
            Self::Binary(_) => 8,
            Self::List(..) => 9,
            Self::Struct(_) => 12,
        }
    }
}

fn write_uleb128(out: &mut Vec<u8>, mut value: u64) {
    while value >= 0x80 {
        out.push(((value & 0x7F) as u8) | 0x80);
        value >>= 7;
    }
    out.push(value as u8);
}

fn write_zigzag(out: &mut Vec<u8>, value: i64) {
    write_uleb128(
        out,
        (value << 1).cast_unsigned() ^ (value >> 63).cast_unsigned(),
    );
}

fn encode_thrift(val: &ThriftVal, out: &mut Vec<u8>) {
    match val {
        ThriftVal::Bool(b) => out.push(if *b { 1 } else { 2 }),
        ThriftVal::I32(v) => write_zigzag(out, i64::from(*v)),
        ThriftVal::I64(v) => write_zigzag(out, *v),
        ThriftVal::Binary(bytes) => {
            write_uleb128(out, bytes.len() as u64);
            out.extend_from_slice(bytes);
        }
        ThriftVal::List(elem, items) => {
            let code = *elem as u8;
            if items.len() < 15 {
                out.push(((items.len() as u8) << 4) | code);
            } else {
                out.push(0xF0 | code);
                write_uleb128(out, items.len() as u64);
            }
            for item in items {
                encode_thrift(item, out);
            }
        }
        ThriftVal::Struct(fields) => {
            let mut last = 0_i16;
            for (id, field) in fields {
                let code = field.wire_code();
                let delta = i32::from(*id) - i32::from(last);
                if (1..=15).contains(&delta) {
                    out.push((u8::try_from(delta).unwrap() << 4) | code);
                } else {
                    out.push(code);
                    write_zigzag(out, i64::from(*id));
                }
                if !matches!(field, ThriftVal::Bool(_)) {
                    encode_thrift(field, out);
                }
                last = *id;
            }
            out.push(0);
        }
    }
}

fn thrift_bytes(val: &ThriftVal) -> Vec<u8> {
    let mut out = Vec::new();
    encode_thrift(val, &mut out);
    out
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
        out.push(3); // 1 bit-packed group of 8
        out.push(byte);
        idx = group_end;
    }
    out
}

fn make_v2_data_page(
    encoding: i32,
    entry_count: i32,
    null_count: i32,
    def_levels: &[u8],
    payload: &[u8],
) -> Vec<u8> {
    let body_len = i32::try_from(def_levels.len() + payload.len()).unwrap();
    let v2 = ThriftVal::Struct(vec![
        (1, ThriftVal::I32(entry_count)),
        (2, ThriftVal::I32(null_count)),
        (3, ThriftVal::I32(entry_count)),
        (4, ThriftVal::I32(encoding)),
        (5, ThriftVal::I32(i32::try_from(def_levels.len()).unwrap())),
        (6, ThriftVal::I32(0)),
        (7, ThriftVal::Bool(false)),
    ]);
    let header = ThriftVal::Struct(vec![
        (1, ThriftVal::I32(3)), // DATA_PAGE_V2
        (2, ThriftVal::I32(body_len)),
        (3, ThriftVal::I32(body_len)),
        (8, v2),
    ]);
    let mut page = thrift_bytes(&header);
    page.extend_from_slice(def_levels);
    page.extend_from_slice(payload);
    page
}

fn build_frse_footer(
    n_i64: i64,
    id_chunk: (i64, usize),
    url_chunk: (i64, usize),
    tag_chunk: (i64, usize),
) -> Vec<u8> {
    let schema = ThriftVal::List(
        ElemType::Struct,
        vec![
            ThriftVal::Struct(vec![
                (4, ThriftVal::Binary(b"schema".to_vec())),
                (5, ThriftVal::I32(3)),
            ]),
            ThriftVal::Struct(vec![
                (1, ThriftVal::I32(TYPE_INT64)),
                (3, ThriftVal::I32(0)),
                (4, ThriftVal::Binary(b"id".to_vec())),
            ]),
            ThriftVal::Struct(vec![
                (1, ThriftVal::I32(TYPE_BYTE_ARRAY)),
                (3, ThriftVal::I32(0)),
                (4, ThriftVal::Binary(b"url".to_vec())),
                (6, ThriftVal::I32(0)),
            ]),
            ThriftVal::Struct(vec![
                (1, ThriftVal::I32(TYPE_BYTE_ARRAY)),
                (3, ThriftVal::I32(1)),
                (4, ThriftVal::Binary(b"tag".to_vec())),
                (6, ThriftVal::I32(0)),
            ]),
        ],
    );

    let make_col_chunk = |name: &[u8], phys: i32, encs: Vec<i32>, (offset, size): (i64, usize)| {
        let size_i64 = i64::try_from(size).unwrap();
        let meta = ThriftVal::Struct(vec![
            (1, ThriftVal::I32(phys)),
            (
                2,
                ThriftVal::List(
                    ElemType::I32,
                    encs.into_iter().map(ThriftVal::I32).collect(),
                ),
            ),
            (
                3,
                ThriftVal::List(ElemType::Binary, vec![ThriftVal::Binary(name.to_vec())]),
            ),
            (4, ThriftVal::I32(CODEC_UNCOMPRESSED)),
            (5, ThriftVal::I64(n_i64)),
            (6, ThriftVal::I64(size_i64)),
            (7, ThriftVal::I64(size_i64)),
            (9, ThriftVal::I64(offset)),
        ]);
        ThriftVal::Struct(vec![(2, ThriftVal::I64(offset)), (3, meta)])
    };

    let total_bytes = i64::try_from(id_chunk.1 + url_chunk.1 + tag_chunk.1).unwrap();
    let row_group = ThriftVal::Struct(vec![
        (
            1,
            ThriftVal::List(
                ElemType::Struct,
                vec![
                    make_col_chunk(b"id", TYPE_INT64, vec![ENCODING_PLAIN], id_chunk),
                    make_col_chunk(b"url", TYPE_BYTE_ARRAY, vec![ENCODING_FRSE], url_chunk),
                    make_col_chunk(
                        b"tag",
                        TYPE_BYTE_ARRAY,
                        vec![ENCODING_FRSE, ENCODING_RLE],
                        tag_chunk,
                    ),
                ],
            ),
        ),
        (2, ThriftVal::I64(total_bytes)),
        (3, ThriftVal::I64(n_i64)),
    ]);

    thrift_bytes(&ThriftVal::Struct(vec![
        (1, ThriftVal::I32(2)),
        (2, schema),
        (3, ThriftVal::I64(n_i64)),
        (4, ThriftVal::List(ElemType::Struct, vec![row_group])),
    ]))
}

fn build_frse_parquet_file(ids: &[i64], urls: &[&str], tags: &[Option<&str>]) -> Vec<u8> {
    let row_count = ids.len();
    assert_eq!(urls.len(), row_count);
    assert_eq!(tags.len(), row_count);
    let n_i32 = i32::try_from(row_count).unwrap();
    let n_i64 = i64::try_from(row_count).unwrap();

    let mut id_payload = Vec::with_capacity(row_count * 8);
    for &id in ids {
        id_payload.extend_from_slice(&id.to_le_bytes());
    }
    let id_chunk = make_v2_data_page(ENCODING_PLAIN, n_i32, 0, &[], &id_payload);

    let url_slices: Vec<&[u8]> = urls.iter().map(|s| s.as_bytes()).collect();
    let url_frse = frse::FrseCodec::default()
        .encode(&url_slices)
        .unwrap()
        .as_bytes()
        .to_vec();
    let url_chunk = make_v2_data_page(ENCODING_FRSE, n_i32, 0, &[], &url_frse);

    let validity: Vec<bool> = tags.iter().map(Option::is_some).collect();
    let null_count = i32::try_from(validity.iter().filter(|&&v| !v).count()).unwrap();
    let tag_slices: Vec<&[u8]> = tags.iter().filter_map(|t| t.map(str::as_bytes)).collect();
    let tag_frse = frse::FrseCodec::default()
        .encode(&tag_slices)
        .unwrap()
        .as_bytes()
        .to_vec();
    let def_levels = encode_rle_def_levels_bool(&validity);
    let tag_chunk = make_v2_data_page(ENCODING_FRSE, n_i32, null_count, &def_levels, &tag_frse);

    let mut file = Vec::new();
    file.extend_from_slice(b"PAR1");

    let id_offset = i64::try_from(file.len()).unwrap();
    file.extend_from_slice(&id_chunk);
    let url_offset = i64::try_from(file.len()).unwrap();
    file.extend_from_slice(&url_chunk);
    let tag_offset = i64::try_from(file.len()).unwrap();
    file.extend_from_slice(&tag_chunk);

    let footer = build_frse_footer(
        n_i64,
        (id_offset, id_chunk.len()),
        (url_offset, url_chunk.len()),
        (tag_offset, tag_chunk.len()),
    );
    let footer_len = u32::try_from(footer.len()).unwrap();
    file.extend_from_slice(&footer);
    file.extend_from_slice(&footer_len.to_le_bytes());
    file.extend_from_slice(b"PAR1");
    file
}

#[cfg(feature = "frse")]
fn collect_rows(batches: &[RecordBatch]) -> Vec<(i64, String, Option<String>)> {
    let mut rows = Vec::new();
    for batch in batches {
        let ids = batch
            .column(0)
            .as_any()
            .downcast_ref::<Int64Array>()
            .unwrap();
        for i in 0..batch.num_rows() {
            let url = if let Some(v) = batch.column(1).as_any().downcast_ref::<StringViewArray>() {
                v.value(i).to_owned()
            } else {
                batch
                    .column(1)
                    .as_any()
                    .downcast_ref::<StringArray>()
                    .unwrap()
                    .value(i)
                    .to_owned()
            };
            let tag = if let Some(v) = batch.column(2).as_any().downcast_ref::<StringViewArray>() {
                (!v.is_null(i)).then(|| v.value(i).to_owned())
            } else {
                let s = batch
                    .column(2)
                    .as_any()
                    .downcast_ref::<StringArray>()
                    .unwrap();
                (!s.is_null(i)).then(|| s.value(i).to_owned())
            };
            rows.push((ids.value(i), url, tag));
        }
    }
    rows
}

#[cfg(feature = "frse")]
fn make_frse_test_dataset(n: usize) -> (Vec<u8>, RecordBatch) {
    let ids: Vec<i64> = (0..i64::try_from(n).unwrap()).collect();
    let urls_owned: Vec<String> = (0..n)
        .map(|i| match i % 5 {
            0 => "https://shop.example.com/checkout/cart".to_owned(),
            1 => format!("https://shop.example.com/products/item-{i:04}"),
            2 => format!("https://news.example.org/Google/story-{i:04}"),
            3 => format!("short-{i}"),
            _ => format!("https://cdn.example.net/assets/bundle-{i:04}.js"),
        })
        .collect();
    let tags_owned: Vec<Option<String>> = (0..n)
        .map(|i| {
            if i % 4 == 3 {
                None
            } else {
                Some(match i % 3 {
                    0 => "promo-google".to_owned(),
                    1 => "organic-search".to_owned(),
                    _ => format!("campaign-{i:03}"),
                })
            }
        })
        .collect();

    let url_refs: Vec<&str> = urls_owned.iter().map(String::as_str).collect();
    let tag_refs: Vec<Option<&str>> = tags_owned.iter().map(|t| t.as_deref()).collect();
    let file_bytes = build_frse_parquet_file(&ids, &url_refs, &tag_refs);

    let ref_schema = Arc::new(Schema::new(vec![
        Field::new("id", DataType::Int64, false),
        Field::new("url", DataType::Utf8, false),
        Field::new("tag", DataType::Utf8, true),
    ]));
    let ref_batch = RecordBatch::try_new(
        ref_schema,
        vec![
            Arc::new(Int64Array::from(ids)),
            Arc::new(StringArray::from(url_refs)),
            Arc::new(StringArray::from(tag_refs)),
        ],
    )
    .unwrap();
    (file_bytes, ref_batch)
}

#[cfg(feature = "frse")]
#[tokio::test]
async fn datafusion_frse_encoded_pushdown_matches_nopush_and_reference() -> DFResult<()> {
    let dir = TempDir::new()?;
    let path = dir.path().join("frse_test.parquet");
    let (file_bytes, ref_batch) = make_frse_test_dataset(200);
    std::fs::write(&path, file_bytes)?;

    let ctx = SessionContext::new();
    ctx.register_batch("ref_t", ref_batch)?;

    let push_opts = ParkayOptions::new()
        .with_force_view_types(true)
        .with_pushdown_filters(true)
        .with_encoded_pushdown(true);
    let nopush_opts = ParkayOptions::new()
        .with_force_view_types(true)
        .with_pushdown_filters(true)
        .with_encoded_pushdown(false);

    let t_push = ParkayTable::try_from_path_with_options(&ctx.state(), &path, push_opts).await?;
    let t_nopush =
        ParkayTable::try_from_path_with_options(&ctx.state(), &path, nopush_opts).await?;
    ctx.register_table("frse_push", Arc::new(t_push))?;
    ctx.register_table("frse_nopush", Arc::new(t_nopush))?;

    let queries = [
        "SELECT id, url, tag FROM {t} ORDER BY id",
        "SELECT id, url, tag FROM {t} WHERE url = 'https://shop.example.com/checkout/cart' ORDER BY id",
        "SELECT id, url, tag FROM {t} WHERE url != 'https://shop.example.com/checkout/cart' ORDER BY id",
        "SELECT id, url, tag FROM {t} WHERE url IN ('short-3', 'https://shop.example.com/checkout/cart', 'missing') ORDER BY id",
        "SELECT id, url, tag FROM {t} WHERE url LIKE 'https://shop.example.com/%' ORDER BY id",
        "SELECT id, url, tag FROM {t} WHERE url LIKE '%bundle-%.js' ORDER BY id",
        "SELECT id, url, tag FROM {t} WHERE url LIKE '%Google%' ORDER BY id",
        "SELECT id, url, tag FROM {t} WHERE url ILIKE '%google%' ORDER BY id",
        "SELECT id, url, tag FROM {t} WHERE tag LIKE '%google%' ORDER BY id",
        "SELECT id, url, tag FROM {t} WHERE tag IS NULL ORDER BY id",
        "SELECT id, url, tag FROM {t} WHERE tag IS NOT NULL AND starts_with(url, 'https://cdn.') ORDER BY id",
        "SELECT id, url, tag FROM {t} WHERE contains(url, 'products/item-') AND id >= 50 ORDER BY id",
    ];

    for template in queries {
        let ref_batches = ctx
            .sql(&template.replace("{t}", "ref_t"))
            .await?
            .collect()
            .await?;
        let push_batches = ctx
            .sql(&template.replace("{t}", "frse_push"))
            .await?
            .collect()
            .await?;
        let nopush_batches = ctx
            .sql(&template.replace("{t}", "frse_nopush"))
            .await?
            .collect()
            .await?;

        let expected = collect_rows(&ref_batches);
        let got_push = collect_rows(&push_batches);
        let got_nopush = collect_rows(&nopush_batches);
        assert_eq!(got_push, expected, "frse_push mismatch for {template}");
        assert_eq!(got_nopush, expected, "frse_nopush mismatch for {template}");
    }

    // Non-projected FRSE filter (`SELECT COUNT(*) FROM ... WHERE url LIKE ...`)
    let count_sql = "SELECT COUNT(*) FROM {t} WHERE url LIKE '%products/item-%'";
    let c_ref = ctx
        .sql(&count_sql.replace("{t}", "ref_t"))
        .await?
        .collect()
        .await?[0]
        .column(0)
        .as_any()
        .downcast_ref::<Int64Array>()
        .unwrap()
        .value(0);
    let c_push = ctx
        .sql(&count_sql.replace("{t}", "frse_push"))
        .await?
        .collect()
        .await?[0]
        .column(0)
        .as_any()
        .downcast_ref::<Int64Array>()
        .unwrap()
        .value(0);
    let c_nopush = ctx
        .sql(&count_sql.replace("{t}", "frse_nopush"))
        .await?
        .collect()
        .await?[0]
        .column(0)
        .as_any()
        .downcast_ref::<Int64Array>()
        .unwrap()
        .value(0);
    assert_eq!(c_push, c_ref);
    assert_eq!(c_nopush, c_ref);
    assert_eq!(c_ref, 40);

    Ok(())
}

#[cfg(not(feature = "frse"))]
#[tokio::test]
async fn datafusion_frse_errors_cleanly_without_feature() -> DFResult<()> {
    let dir = TempDir::new()?;
    let path = dir.path().join("frse_disabled.parquet");
    let file_bytes = build_frse_parquet_file(&[1, 2], &["alpha", "beta"], &[Some("x"), None]);
    std::fs::write(&path, file_bytes)?;

    let ctx = SessionContext::new();
    let table = ParkayTable::try_from_path(&ctx.state(), &path).await?;
    ctx.register_table("t", Arc::new(table))?;
    let err = ctx
        .sql("SELECT id, url FROM t")
        .await?
        .collect()
        .await
        .unwrap_err();
    assert!(
        err.to_string().contains("Frse") || err.to_string().contains("not supported"),
        "unexpected error: {err}"
    );
    Ok(())
}
