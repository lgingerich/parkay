//! Shared minimal Parquet file wrapper, Thrift compact encoder, page header builders,
//! and raw stream encoders for hand-built raw-page integration tests.

use parkay::Limits;
use parkay::column::{
    Chunk, ChunkBytes, Codecs, ColumnOutput, ColumnReader, ReadError, ReadOptions, Stopped,
};
use parkay::metadata::{ChunkFacts, ChunkSlot, Columns, Node, Opened, Request, Schema, open};

/// Byte offset in a synthetic Parquet file where the single column chunk begins (right
/// after the 4-byte `PAR1` magic header).
pub(super) const CHUNK_OFFSET: u64 = 4;

/// Levels of ten rows in two bit-packed groups, valid at rows 0, 2, 4, 6, and 8.
pub(super) const LEVELS: [u8; 3] = [5, 0x55, 0x01];

/// Parquet `Type` codes in `parquet.thrift`.
pub(super) const TYPE_BOOLEAN: i32 = 0;
pub(super) const TYPE_INT32: i32 = 1;
pub(super) const TYPE_INT64: i32 = 2;
pub(super) const TYPE_INT96: i32 = 3;
pub(super) const TYPE_FLOAT: i32 = 4;
pub(super) const TYPE_DOUBLE: i32 = 5;
pub(super) const TYPE_BYTE_ARRAY: i32 = 6;
pub(super) const TYPE_FIXED_LEN_BYTE_ARRAY: i32 = 7;

/// Parquet `CompressionCodec` codes in `parquet.thrift`.
pub(super) const CODEC_UNCOMPRESSED: i32 = 0;
pub(super) const CODEC_SNAPPY: i32 = 1;
pub(super) const CODEC_ZSTD: i32 = 6;

// ---------------------------------------------------------------------------
// Minimal Thrift compact encoder
// ---------------------------------------------------------------------------

#[derive(Clone, Copy)]
pub(super) enum ElemType {
    I32 = 5,
    Binary = 8,
    Struct = 12,
}

pub(super) enum Value {
    Bool(bool),
    I32(i32),
    I64(i64),
    Binary(Vec<u8>),
    List(ElemType, Vec<Self>),
    Struct(Vec<(i16, Self)>),
}

impl Value {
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

pub(super) fn write_uleb128(out: &mut Vec<u8>, mut value: u64) {
    while value >= 0x80 {
        out.push(u8::try_from(value & 0x7F).unwrap() | 0x80);
        value >>= 7;
    }
    out.push(u8::try_from(value).unwrap());
}

pub(super) fn write_zigzag(out: &mut Vec<u8>, value: i64) {
    write_uleb128(
        out,
        (value << 1).cast_unsigned() ^ (value >> 63).cast_unsigned(),
    );
}

fn encode_value(value: &Value, out: &mut Vec<u8>) {
    match value {
        Value::Bool(b) => out.push(if *b { 1 } else { 2 }),
        Value::I32(v) => write_zigzag(out, i64::from(*v)),
        Value::I64(v) => write_zigzag(out, *v),
        Value::Binary(bytes) => {
            write_uleb128(out, bytes.len() as u64);
            out.extend_from_slice(bytes);
        }
        Value::List(elem, items) => {
            let code = *elem as u8;
            if items.len() < 15 {
                out.push((u8::try_from(items.len()).unwrap() << 4) | code);
            } else {
                out.push(0xF0 | code);
                write_uleb128(out, items.len() as u64);
            }
            for item in items {
                encode_value(item, out);
            }
        }
        Value::Struct(fields) => {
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
                if !matches!(field, Value::Bool(_)) {
                    encode_value(field, out);
                }
                last = *id;
            }
            out.push(0); // STOP
        }
    }
}

pub(super) fn encoded(value: &Value) -> Vec<u8> {
    let mut out = Vec::new();
    encode_value(value, &mut out);
    out
}

// ---------------------------------------------------------------------------
// Synthetic Parquet file builder and public-API reader helper
// ---------------------------------------------------------------------------

/// Describes the single non-repeated column of a synthetic Parquet file wrapping raw
/// page bytes.
#[derive(Debug, Clone, Copy)]
pub(super) struct ColumnSpec {
    pub(super) physical_type: i32,
    pub(super) type_length: Option<i32>,
    pub(super) decimal_precision: Option<i32>,
    pub(super) nullable: bool,
    pub(super) optional_ancestors: u8,
    pub(super) repeated_ancestors: u8,
    pub(super) codec: i32,
    pub(super) all_dictionary: bool,
}

impl ColumnSpec {
    pub(super) const fn new(physical_type: i32) -> Self {
        Self {
            physical_type,
            type_length: None,
            decimal_precision: None,
            nullable: false,
            optional_ancestors: 0,
            repeated_ancestors: 0,
            codec: CODEC_UNCOMPRESSED,
            all_dictionary: false,
        }
    }

    pub(super) const fn int32() -> Self {
        Self::new(TYPE_INT32)
    }

    pub(super) const fn int64() -> Self {
        Self::new(TYPE_INT64)
    }

    pub(super) const fn boolean() -> Self {
        Self::new(TYPE_BOOLEAN)
    }

    pub(super) const fn int96() -> Self {
        Self::new(TYPE_INT96)
    }

    pub(super) const fn byte_array() -> Self {
        Self::new(TYPE_BYTE_ARRAY)
    }

    pub(super) const fn fixed(width: i32) -> Self {
        Self {
            type_length: Some(width),
            ..Self::new(TYPE_FIXED_LEN_BYTE_ARRAY)
        }
    }

    pub(super) const fn decimal_fixed(width: i32, precision: i32) -> Self {
        Self {
            type_length: Some(width),
            decimal_precision: Some(precision),
            ..Self::new(TYPE_FIXED_LEN_BYTE_ARRAY)
        }
    }

    pub(super) const fn decimal_byte_array(precision: i32) -> Self {
        Self {
            decimal_precision: Some(precision),
            ..Self::new(TYPE_BYTE_ARRAY)
        }
    }

    pub(super) const fn nullable(mut self, nullable: bool) -> Self {
        self.nullable = nullable;
        self
    }

    pub(super) const fn optional_ancestors(mut self, count: u8) -> Self {
        self.optional_ancestors = count;
        self
    }

    pub(super) const fn repeated_ancestors(mut self, count: u8) -> Self {
        self.repeated_ancestors = count;
        self
    }

    pub(super) const fn codec(mut self, codec: i32) -> Self {
        self.codec = codec;
        self
    }

    pub(super) const fn all_dictionary(mut self, all_dictionary: bool) -> Self {
        self.all_dictionary = all_dictionary;
        self
    }
}

/// A synthetic Parquet file holding one column chunk starting at [`CHUNK_OFFSET`], along
/// with its opened [`Chunk`] handle.
pub(super) struct RawChunk {
    pub(super) file: Vec<u8>,
    pub(super) chunk: Chunk,
    schema: Schema,
}

impl RawChunk {
    /// The node on the column's path whose definition level is `threshold`: one of its
    /// optional groups, or the leaf.
    pub(super) fn ancestor(&self, threshold: u8) -> Node<'_> {
        let mut node = self.schema.column(0).unwrap();
        while node.definition_level_max() != threshold {
            node = node.parent().expect("a node on the path has the threshold");
        }
        node
    }

    pub(super) fn bytes(&self) -> ChunkBytes<'_> {
        ChunkBytes::new(&self.file, 0)
    }

    pub(super) fn reader(&self, options: ReadOptions) -> ColumnReader {
        let mut reader = ColumnReader::new();
        reader.begin(&self.chunk, &Limits::new(), options);
        reader
    }
}

/// Wraps `chunk_bytes` (holding `value_count` values of `spec`) in a valid Parquet file
/// and opens its [`Chunk`] through Parkay's public metadata API.
pub(super) fn wrap_raw_chunk(chunk_bytes: &[u8], value_count: u64, spec: ColumnSpec) -> RawChunk {
    let root = Value::Struct(vec![
        (4, Value::Binary(b"schema".to_vec())),
        (5, Value::I32(1)),
    ]);
    let mut schema_elements = vec![root];
    let mut path = Vec::with_capacity(
        usize::from(spec.optional_ancestors) + usize::from(spec.repeated_ancestors) + 1,
    );
    for (prefix, rep, count) in [
        ("g", 1_i32, spec.optional_ancestors),
        ("r", 2_i32, spec.repeated_ancestors),
    ] {
        for depth in 0..count {
            let name = format!("{prefix}{depth}").into_bytes();
            schema_elements.push(Value::Struct(vec![
                (3, Value::I32(rep)),
                (4, Value::Binary(name.clone())),
                (5, Value::I32(1)),
            ]));
            path.push(Value::Binary(name));
        }
    }
    let mut leaf = vec![
        (1, Value::I32(spec.physical_type)),
        (3, Value::I32(i32::from(spec.nullable))),
        (4, Value::Binary(b"a".to_vec())),
    ];
    if let Some(len) = spec.type_length {
        leaf.push((2, Value::I32(len)));
    }
    if let Some(precision) = spec.decimal_precision {
        leaf.push((6, Value::I32(5))); // ConvertedType::DECIMAL
        leaf.push((7, Value::I32(0))); // scale
        leaf.push((8, Value::I32(precision)));
    }
    leaf.sort_by_key(|(field, _)| *field);
    schema_elements.push(Value::Struct(leaf));
    path.push(Value::Binary(b"a".to_vec()));

    let chunk_size = i64::try_from(chunk_bytes.len()).unwrap();
    let num_values = i64::try_from(value_count).unwrap();
    let mut column_meta = vec![
        (1, Value::I32(spec.physical_type)),
        (2, Value::List(ElemType::I32, vec![Value::I32(0)])),
        (3, Value::List(ElemType::Binary, path)),
        (4, Value::I32(spec.codec)),
        (5, Value::I64(num_values)),
        (6, Value::I64(chunk_size)),
        (7, Value::I64(chunk_size)),
        (9, Value::I64(i64::try_from(CHUNK_OFFSET).unwrap())),
    ];
    if spec.all_dictionary {
        let stat = Value::Struct(vec![
            (1, Value::I32(3)), // DATA_PAGE_V2
            (2, Value::I32(8)), // RLE_DICTIONARY
            (3, Value::I32(1)),
        ]);
        column_meta.push((13, Value::List(ElemType::Struct, vec![stat])));
    }
    let column_chunk = Value::Struct(vec![(2, Value::I64(0)), (3, Value::Struct(column_meta))]);
    let row_group = Value::Struct(vec![
        (1, Value::List(ElemType::Struct, vec![column_chunk])),
        (2, Value::I64(chunk_size)),
        (3, Value::I64(num_values)),
    ]);
    let footer = encoded(&Value::Struct(vec![
        (1, Value::I32(2)),
        (2, Value::List(ElemType::Struct, schema_elements)),
        (3, Value::I64(num_values)),
        (4, Value::List(ElemType::Struct, vec![row_group])),
    ]));

    let mut file = Vec::with_capacity(12 + chunk_bytes.len() + footer.len());
    file.extend_from_slice(b"PAR1");
    file.extend_from_slice(chunk_bytes);
    file.extend_from_slice(&footer);
    file.extend_from_slice(&u32::try_from(footer.len()).unwrap().to_le_bytes());
    file.extend_from_slice(b"PAR1");

    let Opened::File { metadata, schema } =
        open(&file, file.len() as u64, &Limits::new(), None).unwrap()
    else {
        panic!("full file was provided");
    };
    let schema = schema.unwrap();
    let mut facts = ChunkFacts::new();
    let request = Request::new(Columns::All, 0..1)
        .with_location()
        .with_data_page_encodings();
    metadata.extract(&request, &mut facts).unwrap();
    let slot = ChunkSlot {
        row_group: 0,
        column: 0,
    };
    let chunk = Chunk::new(schema.column(0).unwrap(), facts.location(slot).unwrap()).unwrap();
    assert_eq!(chunk.byte_range().start, CHUNK_OFFSET);
    RawChunk {
        file,
        chunk,
        schema,
    }
}

// ---------------------------------------------------------------------------
// Page header builders
// ---------------------------------------------------------------------------

pub(super) struct V2HeaderSpec {
    pub(super) value_count: i32,
    pub(super) null_count: i32,
    pub(super) def_levels_size: i32,
    pub(super) encoding: i32,
    pub(super) uncompressed_size: i32,
    pub(super) compressed_size: i32,
    pub(super) is_compressed: bool,
    pub(super) crc: Option<u32>,
}

pub(super) fn v2_page_header(
    value_count: i32,
    uncompressed_size: i32,
    compressed_size: i32,
    is_compressed: bool,
    crc: Option<u32>,
) -> Vec<u8> {
    v2_encoded_page_header(&V2HeaderSpec {
        value_count,
        null_count: 0,
        def_levels_size: 0,
        encoding: 0, // PLAIN
        uncompressed_size,
        compressed_size,
        is_compressed,
        crc,
    })
}

pub(super) fn v2_nullable_page_header(
    value_count: i32,
    null_count: i32,
    def_levels_size: i32,
    uncompressed_size: i32,
    compressed_size: i32,
    is_compressed: bool,
    crc: Option<u32>,
) -> Vec<u8> {
    v2_encoded_page_header(&V2HeaderSpec {
        value_count,
        null_count,
        def_levels_size,
        encoding: 0, // PLAIN
        uncompressed_size,
        compressed_size,
        is_compressed,
        crc,
    })
}

pub(super) fn v2_encoded_page_header(spec: &V2HeaderSpec) -> Vec<u8> {
    v2_page_header_with_rep_levels(spec, 0)
}

pub(super) fn v2_page_header_with_rep_levels(spec: &V2HeaderSpec, rep_levels_size: i32) -> Vec<u8> {
    let data_v2 = vec![
        (1, Value::I32(spec.value_count)),
        (2, Value::I32(spec.null_count)),
        (3, Value::I32(spec.value_count)),
        (4, Value::I32(spec.encoding)),
        (5, Value::I32(spec.def_levels_size)),
        (6, Value::I32(rep_levels_size)),
        (7, Value::Bool(spec.is_compressed)),
    ];
    let mut fields = vec![
        (1, Value::I32(3)), // DATA_PAGE_V2
        (2, Value::I32(spec.uncompressed_size)),
        (3, Value::I32(spec.compressed_size)),
    ];
    if let Some(crc) = spec.crc {
        fields.push((4, Value::I32(crc.cast_signed())));
    }
    fields.push((8, Value::Struct(data_v2)));
    encoded(&Value::Struct(fields))
}

pub(super) fn dict_page_header(
    value_count: i32,
    uncompressed_size: i32,
    compressed_size: i32,
    encoding: i32,
    crc: Option<u32>,
) -> Vec<u8> {
    let dict_hdr = vec![(1, Value::I32(value_count)), (2, Value::I32(encoding))];
    let mut fields = vec![
        (1, Value::I32(2)), // DICTIONARY_PAGE
        (2, Value::I32(uncompressed_size)),
        (3, Value::I32(compressed_size)),
    ];
    if let Some(crc) = crc {
        fields.push((4, Value::I32(crc.cast_signed())));
    }
    fields.push((7, Value::Struct(dict_hdr)));
    encoded(&Value::Struct(fields))
}

pub(super) fn v2_values_page(
    value_count: i32,
    null_count: i32,
    encoding: i32,
    levels: &[u8],
    values: &[u8],
) -> Vec<u8> {
    let size = i32::try_from(levels.len() + values.len()).unwrap();
    let mut chunk = v2_encoded_page_header(&V2HeaderSpec {
        value_count,
        null_count,
        def_levels_size: i32::try_from(levels.len()).unwrap(),
        encoding,
        uncompressed_size: size,
        compressed_size: size,
        is_compressed: false,
        crc: None,
    });
    chunk.extend_from_slice(levels);
    chunk.extend_from_slice(values);
    chunk
}

pub(super) fn v1_bit_packed_page(
    value_count: i32,
    encoding: i32,
    body: &[u8],
    compressed: bool,
) -> Vec<u8> {
    const BIT_PACKED: i32 = 4;
    let stored = if compressed {
        snap::raw::Encoder::new().compress_vec(body).unwrap()
    } else {
        body.to_vec()
    };
    let data_page = vec![
        (1, Value::I32(value_count)),
        (2, Value::I32(encoding)),
        (3, Value::I32(BIT_PACKED)),
        (4, Value::I32(BIT_PACKED)),
    ];
    let mut page = encoded(&Value::Struct(vec![
        (1, Value::I32(0)), // DATA_PAGE
        (2, Value::I32(i32::try_from(body.len()).unwrap())),
        (3, Value::I32(i32::try_from(stored.len()).unwrap())),
        (5, Value::Struct(data_page)),
    ]));
    page.extend_from_slice(&stored);
    page
}

// ---------------------------------------------------------------------------
// Shared BYTE_ARRAY reader helper
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy)]
pub(super) struct ByteArrayRead {
    pub(super) nullable: bool,
    pub(super) validate_utf8: bool,
    pub(super) skip_count: u32,
    pub(super) batch_row_count: u32,
    pub(super) values_size: usize,
}

pub(super) fn read_byte_arrays(
    chunk_bytes: &[u8],
    value_count: u32,
    read: ByteArrayRead,
) -> Result<Vec<Option<Vec<u8>>>, ReadError> {
    let raw = wrap_raw_chunk(
        chunk_bytes,
        u64::from(value_count),
        ColumnSpec::byte_array().nullable(read.nullable),
    );
    let mut reader = raw.reader(ReadOptions::new().with_validate_utf8(read.validate_utf8));
    let bytes = raw.bytes();
    let mut codecs = Codecs::new();
    assert_eq!(
        reader
            .skip(bytes, &mut codecs, read.skip_count)?
            .row_count(),
        read.skip_count
    );
    let mut row_count_left = value_count - read.skip_count;
    let mut rows = Vec::with_capacity(row_count_left as usize);
    let mut values = vec![0_u8; read.values_size];
    while row_count_left > 0 {
        let asked = read.batch_row_count.min(row_count_left);
        let mut offsets = vec![0_u8; (asked as usize + 1) * 4];
        let mut validity = vec![0_u8; (asked as usize).div_ceil(8)];
        let mut output = ColumnOutput::new(&mut values).with_offsets(&mut offsets);
        if read.nullable {
            output = output.with_validity(&mut validity);
        }
        let progress = reader.read(bytes, &mut codecs, &mut output, asked)?;
        let read_count = progress.row_count() as usize;
        let (ends, _) = offsets.as_chunks::<4>();
        for row in 0..read_count {
            let valid = !read.nullable || (validity[row / 8] >> (row % 8)) & 1 == 1;
            let start = u32::from_le_bytes(ends[row]) as usize;
            let end = u32::from_le_bytes(ends[row + 1]) as usize;
            rows.push(valid.then(|| values[start..end].to_vec()));
        }
        row_count_left -= progress.row_count();
        if let Stopped::OutputFull { needed, .. } = progress.stopped()
            && read_count == 0
        {
            values.resize(needed as usize, 0);
        }
    }
    Ok(rows)
}

// ---------------------------------------------------------------------------
// Minimal bit-packer, DELTA_BINARY_PACKED, and ALP raw stream encoders
// ---------------------------------------------------------------------------

fn pack_lsb_u64(values: &[u64], bit_width: u8) -> Vec<u8> {
    let width = usize::from(bit_width);
    if width == 0 {
        return Vec::new();
    }
    let mask = if width == 64 {
        u64::MAX
    } else {
        (1_u64 << width) - 1
    };
    let mut out = vec![0_u8; (values.len() * width).div_ceil(8)];
    let mut bit_pos = 0_usize;
    for &value in values {
        let masked = value & mask;
        for bit in 0..width {
            if (masked >> bit) & 1 != 0 {
                out[bit_pos / 8] |= 1_u8 << (bit_pos % 8);
            }
            bit_pos += 1;
        }
    }
    out
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum DeltaType {
    Int32,
    Int64,
}

impl DeltaType {
    pub(super) const fn value_size(self) -> usize {
        match self {
            Self::Int32 => 4,
            Self::Int64 => 8,
        }
    }

    pub(super) const fn physical_type(self) -> i32 {
        match self {
            Self::Int32 => TYPE_INT32,
            Self::Int64 => TYPE_INT64,
        }
    }

    const fn mask(self) -> u64 {
        match self {
            Self::Int32 => u32::MAX as u64,
            Self::Int64 => u64::MAX,
        }
    }

    fn signed(self, bits: u64) -> i64 {
        match self {
            Self::Int32 => i64::from(u32::try_from(bits).unwrap().cast_signed()),
            Self::Int64 => bits.cast_signed(),
        }
    }
}

pub(super) struct DeltaMiniblock {
    pub(super) bit_width: u8,
    pub(super) residuals: Vec<u64>,
}

pub(super) struct DeltaBlock {
    pub(super) min_delta: i64,
    pub(super) miniblocks: Vec<DeltaMiniblock>,
}

pub(super) struct DeltaStream {
    pub(super) block_size: u32,
    pub(super) miniblock_count: u32,
    pub(super) value_count: u32,
    pub(super) first_value: i64,
    pub(super) blocks: Vec<DeltaBlock>,
    pub(super) truncate_last: bool,
}

impl DeltaStream {
    pub(super) fn of_values(values: &[i64], value_type: DeltaType) -> Self {
        let mask = value_type.mask();
        let deltas: Vec<u64> = values
            .windows(2)
            .map(|pair| pair[1].wrapping_sub(pair[0]).cast_unsigned() & mask)
            .collect();
        let blocks = deltas
            .chunks(128)
            .map(|block| {
                let min_delta = block
                    .iter()
                    .map(|&delta| value_type.signed(delta))
                    .min()
                    .unwrap_or(0);
                let miniblocks = block
                    .chunks(32)
                    .map(|miniblock| {
                        let mut residuals: Vec<u64> = miniblock
                            .iter()
                            .map(|&delta| delta.wrapping_sub(min_delta.cast_unsigned()) & mask)
                            .collect();
                        let widest = residuals.iter().copied().max().unwrap_or(0);
                        let bit_width = u8::try_from(64 - widest.leading_zeros()).unwrap();
                        residuals.resize(32, 0);
                        DeltaMiniblock {
                            bit_width,
                            residuals,
                        }
                    })
                    .collect();
                DeltaBlock {
                    min_delta,
                    miniblocks,
                }
            })
            .collect();
        Self {
            block_size: 128,
            miniblock_count: 4,
            value_count: u32::try_from(values.len()).unwrap(),
            first_value: values.first().copied().unwrap_or(0),
            blocks,
            truncate_last: false,
        }
    }

    pub(super) fn encode(&self) -> Vec<u8> {
        let mut out = Vec::new();
        write_uleb128(&mut out, u64::from(self.block_size));
        write_uleb128(&mut out, u64::from(self.miniblock_count));
        write_uleb128(&mut out, u64::from(self.value_count));
        write_zigzag(&mut out, self.first_value);
        let miniblock_value_count = (self.block_size / self.miniblock_count) as usize;
        let mut deltas_left = (self.value_count as usize).saturating_sub(1);
        for block in &self.blocks {
            write_zigzag(&mut out, block.min_delta);
            for index in 0..self.miniblock_count as usize {
                let bit_width = block.miniblocks.get(index).map_or(0, |mb| mb.bit_width);
                out.push(bit_width);
            }
            for miniblock in &block.miniblocks {
                let packed = pack_lsb_u64(&miniblock.residuals, miniblock.bit_width);
                let used = deltas_left.min(miniblock_value_count);
                deltas_left -= used;
                if deltas_left == 0 && self.truncate_last {
                    let size = (used * usize::from(miniblock.bit_width)).div_ceil(8);
                    out.extend_from_slice(&packed[..size]);
                } else {
                    out.extend_from_slice(&packed);
                }
            }
        }
        out
    }
}

pub(super) fn encode_i32_stream(values: &[i32]) -> Vec<u8> {
    let wide: Vec<i64> = values.iter().map(|&value| i64::from(value)).collect();
    DeltaStream::of_values(&wide, DeltaType::Int32).encode()
}

pub(super) fn encode_delta_length_byte_array(values: &[&[u8]]) -> Vec<u8> {
    let lengths: Vec<i32> = values
        .iter()
        .map(|value| i32::try_from(value.len()).unwrap())
        .collect();
    let mut section = encode_i32_stream(&lengths);
    for value in values {
        section.extend_from_slice(value);
    }
    section
}

pub(super) fn encode_delta_byte_array(values: &[&[u8]]) -> Vec<u8> {
    let mut prefix_lengths = Vec::with_capacity(values.len());
    let mut suffix_lengths = Vec::with_capacity(values.len());
    let mut suffixes = Vec::new();
    let mut previous: &[u8] = &[];
    for &value in values {
        let prefix_size = previous
            .iter()
            .zip(value)
            .take_while(|(previous_byte, byte)| previous_byte == byte)
            .count();
        let suffix = &value[prefix_size..];
        prefix_lengths.push(i32::try_from(prefix_size).unwrap());
        suffix_lengths.push(i32::try_from(suffix.len()).unwrap());
        suffixes.extend_from_slice(suffix);
        previous = value;
    }
    encode_delta_byte_array_lengths(&prefix_lengths, &suffix_lengths, &suffixes)
}

pub(super) fn encode_delta_byte_array_lengths(
    prefix_lengths: &[i32],
    suffix_lengths: &[i32],
    suffixes: &[u8],
) -> Vec<u8> {
    let mut section = encode_i32_stream(prefix_lengths);
    section.extend_from_slice(&encode_i32_stream(suffix_lengths));
    section.extend_from_slice(suffixes);
    section
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum AlpType {
    Float,
    Double,
}

impl AlpType {
    pub(super) const fn value_size(self) -> usize {
        match self {
            Self::Float => 4,
            Self::Double => 8,
        }
    }

    pub(super) const fn physical_type(self) -> i32 {
        match self {
            Self::Float => TYPE_FLOAT,
            Self::Double => TYPE_DOUBLE,
        }
    }
}

pub(super) struct AlpVectorSpec {
    pub(super) exponent: u8,
    pub(super) factor: u8,
    pub(super) frame_of_reference: u64,
    pub(super) bit_width: u8,
    pub(super) deltas: Vec<u64>,
    pub(super) exceptions: Vec<(u16, u64)>,
}

impl AlpVectorSpec {
    fn encode(&self, value_type: AlpType) -> Vec<u8> {
        let mut out = Vec::new();
        out.push(self.exponent);
        out.push(self.factor);
        let num_exceptions = u16::try_from(self.exceptions.len()).unwrap();
        out.extend_from_slice(&num_exceptions.to_le_bytes());
        match value_type {
            AlpType::Float => {
                let for_u32 = u32::try_from(self.frame_of_reference).unwrap();
                out.extend_from_slice(&for_u32.to_le_bytes());
            }
            AlpType::Double => {
                out.extend_from_slice(&self.frame_of_reference.to_le_bytes());
            }
        }
        out.push(self.bit_width);
        out.extend_from_slice(&pack_lsb_u64(&self.deltas, self.bit_width));
        for &(pos, _) in &self.exceptions {
            out.extend_from_slice(&pos.to_le_bytes());
        }
        for &(_, bits) in &self.exceptions {
            match value_type {
                AlpType::Float => {
                    let bits_u32 = u32::try_from(bits).unwrap();
                    out.extend_from_slice(&bits_u32.to_le_bytes());
                }
                AlpType::Double => {
                    out.extend_from_slice(&bits.to_le_bytes());
                }
            }
        }
        out
    }
}

pub(super) struct AlpPageSpec {
    pub(super) value_type: AlpType,
    pub(super) log_vector_size: u8,
    pub(super) vectors: Vec<AlpVectorSpec>,
}

impl AlpPageSpec {
    pub(super) fn from_raw_f32(values: &[u32], log_vector_size: u8) -> Self {
        let vector_size = 1_usize << log_vector_size;
        let vectors = values
            .chunks(vector_size)
            .map(|chunk| AlpVectorSpec {
                exponent: 0,
                factor: 0,
                frame_of_reference: 0,
                bit_width: 0,
                deltas: vec![0; chunk.len()],
                exceptions: chunk
                    .iter()
                    .enumerate()
                    .map(|(i, &bits)| (u16::try_from(i).unwrap(), u64::from(bits)))
                    .collect(),
            })
            .collect();
        Self {
            value_type: AlpType::Float,
            log_vector_size,
            vectors,
        }
    }

    pub(super) fn from_raw_f64(values: &[u64], log_vector_size: u8) -> Self {
        let vector_size = 1_usize << log_vector_size;
        let vectors = values
            .chunks(vector_size)
            .map(|chunk| AlpVectorSpec {
                exponent: 0,
                factor: 0,
                frame_of_reference: 0,
                bit_width: 0,
                deltas: vec![0; chunk.len()],
                exceptions: chunk
                    .iter()
                    .enumerate()
                    .map(|(i, &bits)| (u16::try_from(i).unwrap(), bits))
                    .collect(),
            })
            .collect();
        Self {
            value_type: AlpType::Double,
            log_vector_size,
            vectors,
        }
    }

    pub(super) fn encode(&self) -> Vec<u8> {
        let total: usize = self.vectors.iter().map(|v| v.deltas.len()).sum();
        let num_elements = i32::try_from(total).unwrap();
        let encoded_vectors: Vec<Vec<u8>> = self
            .vectors
            .iter()
            .map(|v| v.encode(self.value_type))
            .collect();
        let offsets_size = u32::try_from(encoded_vectors.len() * 4).unwrap();

        let mut out = Vec::new();
        out.push(0); // ALP compression mode
        out.push(0); // FOR+BitPack integer encoding
        out.push(self.log_vector_size);
        out.extend_from_slice(&num_elements.to_le_bytes());

        let mut cursor = offsets_size;
        for vec_bytes in &encoded_vectors {
            out.extend_from_slice(&cursor.to_le_bytes());
            cursor += u32::try_from(vec_bytes.len()).unwrap();
        }
        for vec_bytes in &encoded_vectors {
            out.extend_from_slice(vec_bytes);
        }
        out
    }
}

pub(super) fn empty_alp_header(log_vector_size: u8) -> Vec<u8> {
    vec![0, 0, log_vector_size, 0, 0, 0, 0]
}
