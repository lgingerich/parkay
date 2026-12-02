//! Hand-built `ALP` stream builder and independent scalar reference decoder for kernel
//! and page tests.

use super::{
    ALP_COMPRESSION_MODE, ALP_INTEGER_ENCODING, AlpValueType, NEG_POW10_F32, NEG_POW10_F64,
    POW10_F32, POW10_F64,
};

/// One ALP vector specification, holding raw unsigned deltas, FOR bits, decimal scaling
/// parameters, and raw IEEE-754 exception bits.
#[derive(Debug, Clone)]
pub(crate) struct AlpVectorSpec {
    pub(crate) exponent: u8,
    pub(crate) factor: u8,
    /// Raw FOR bits (low 32 bits for `FLOAT`, full 64 bits for `DOUBLE`).
    pub(crate) frame_of_reference: u64,
    pub(crate) bit_width: u8,
    /// Unsigned bit-packed deltas (each must fit in `bit_width` bits; when `bit_width == 0`,
    /// every delta must be `0`).
    pub(crate) deltas: Vec<u64>,
    /// `(vector_local_position, raw_ieee754_bits)` patches (may be in any order, including
    /// unsorted or duplicate positions).
    pub(crate) exceptions: Vec<(u16, u64)>,
}

impl AlpVectorSpec {
    /// Serializes this vector according to the Parquet 2.14.0 ALP specification.
    pub(crate) fn encode(&self, value_type: AlpValueType) -> Vec<u8> {
        let mut out = Vec::new();
        out.push(self.exponent);
        out.push(self.factor);
        let num_exceptions = u16::try_from(self.exceptions.len()).unwrap();
        out.extend_from_slice(&num_exceptions.to_le_bytes());
        match value_type {
            AlpValueType::Float => {
                #[expect(
                    clippy::cast_possible_truncation,
                    reason = "test spec stores 32-bit FOR in low 32 bits"
                )]
                let for_u32 = self.frame_of_reference as u32;
                out.extend_from_slice(&for_u32.to_le_bytes());
            }
            AlpValueType::Double => {
                out.extend_from_slice(&self.frame_of_reference.to_le_bytes());
            }
        }
        out.push(self.bit_width);
        out.extend_from_slice(&pack_lsb_first(&self.deltas, self.bit_width));
        for &(pos, _) in &self.exceptions {
            out.extend_from_slice(&pos.to_le_bytes());
        }
        for &(_, bits) in &self.exceptions {
            match value_type {
                AlpValueType::Float => {
                    #[expect(
                        clippy::cast_possible_truncation,
                        reason = "test spec stores f32 raw bits in low 32 bits"
                    )]
                    let bits_u32 = bits as u32;
                    out.extend_from_slice(&bits_u32.to_le_bytes());
                }
                AlpValueType::Double => {
                    out.extend_from_slice(&bits.to_le_bytes());
                }
            }
        }
        out
    }

    /// Independent reference decode of this vector into exact little-endian IEEE-754 bytes.
    pub(crate) fn expected_bytes(&self, value_type: AlpValueType) -> Vec<u8> {
        let value_size = value_type.value_size();
        let mut out = Vec::with_capacity(self.deltas.len() * value_size);
        match value_type {
            AlpValueType::Float => {
                #[expect(
                    clippy::cast_possible_truncation,
                    reason = "test spec stores 32-bit FOR in low 32 bits"
                )]
                let for_u32 = self.frame_of_reference as u32;
                let p = POW10_F32[usize::from(self.factor)];
                let np = NEG_POW10_F32[usize::from(self.exponent)];
                for &delta in &self.deltas {
                    #[expect(clippy::cast_possible_truncation, reason = "FLOAT deltas are 32-bit")]
                    let encoded = (delta as u32).wrapping_add(for_u32).cast_signed();
                    #[expect(
                        clippy::cast_precision_loss,
                        reason = "ALP normative decode converts i32 to f32"
                    )]
                    let value = ((encoded as f32) * p) * np;
                    out.extend_from_slice(&value.to_le_bytes());
                }
                for &(pos, bits) in &self.exceptions {
                    let start = usize::from(pos) * 4;
                    #[expect(
                        clippy::cast_possible_truncation,
                        reason = "FLOAT raw bits fit in u32"
                    )]
                    let raw = (bits as u32).to_le_bytes();
                    out[start..start + 4].copy_from_slice(&raw);
                }
            }
            AlpValueType::Double => {
                let for_u64 = self.frame_of_reference;
                let p = POW10_F64[usize::from(self.factor)];
                let np = NEG_POW10_F64[usize::from(self.exponent)];
                for &delta in &self.deltas {
                    let encoded = delta.wrapping_add(for_u64).cast_signed();
                    #[expect(
                        clippy::cast_precision_loss,
                        reason = "ALP normative decode converts i64 to f64"
                    )]
                    let value = ((encoded as f64) * p) * np;
                    out.extend_from_slice(&value.to_le_bytes());
                }
                for &(pos, bits) in &self.exceptions {
                    let start = usize::from(pos) * 8;
                    out[start..start + 8].copy_from_slice(&bits.to_le_bytes());
                }
            }
        }
        out
    }
}

/// One ALP values section made of zero or more vectors.
#[derive(Debug, Clone)]
pub(crate) struct AlpPageSpec {
    pub(crate) value_type: AlpValueType,
    pub(crate) log_vector_size: u8,
    pub(crate) vectors: Vec<AlpVectorSpec>,
}

impl AlpPageSpec {
    /// Builds a valid `FLOAT` or `DOUBLE` ALP section encoding `values` as `(e = 0, f = 0)`
    /// exceptions or exact integers when possible. Useful for page-level tests where exact
    /// float payloads are specified directly.
    pub(crate) fn from_raw_f32(values: &[u32], log_vector_size: u8) -> Self {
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
            value_type: AlpValueType::Float,
            log_vector_size,
            vectors,
        }
    }

    /// Builds a valid `DOUBLE` ALP section holding exact raw IEEE-754 bit patterns.
    pub(crate) fn from_raw_f64(values: &[u64], log_vector_size: u8) -> Self {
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
            value_type: AlpValueType::Double,
            log_vector_size,
            vectors,
        }
    }

    /// Total number of elements across all vectors.
    pub(crate) fn num_elements(&self) -> u32 {
        let total: usize = self.vectors.iter().map(|v| v.deltas.len()).sum();
        u32::try_from(total).unwrap()
    }

    /// Serializes the full ALP values section (7-byte header + offset table + vectors).
    pub(crate) fn encode(&self) -> Vec<u8> {
        let num_elements = self.num_elements();
        let encoded_vectors: Vec<Vec<u8>> = self
            .vectors
            .iter()
            .map(|v| v.encode(self.value_type))
            .collect();
        let offsets_size = u32::try_from(encoded_vectors.len() * 4).unwrap();

        let mut out = Vec::new();
        out.push(ALP_COMPRESSION_MODE);
        out.push(ALP_INTEGER_ENCODING);
        out.push(self.log_vector_size);
        out.extend_from_slice(&i32::try_from(num_elements).unwrap().to_le_bytes());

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

    /// Reference-decoded little-endian bytes for all vectors in this section.
    pub(crate) fn expected_bytes(&self) -> Vec<u8> {
        let mut out = Vec::new();
        for vec_spec in &self.vectors {
            out.extend_from_slice(&vec_spec.expected_bytes(self.value_type));
        }
        out
    }
}

/// Packs `values` LSB-first at `bit_width` bits per value into `ceil(values.len() *
/// bit_width / 8)` bytes.
pub(crate) fn pack_lsb_first(values: &[u64], bit_width: u8) -> Vec<u8> {
    if bit_width == 0 || values.is_empty() {
        return Vec::new();
    }
    let bw = usize::from(bit_width);
    let total_bytes = (values.len() * bw).div_ceil(8);
    let mut out = vec![0_u8; total_bytes];
    let mut bit_pos = 0_usize;
    for &val in values {
        for bit in 0..bw {
            if (val >> bit) & 1 != 0 {
                let dst_bit = bit_pos + bit;
                out[dst_bit / 8] |= 1_u8 << (dst_bit % 8);
            }
        }
        bit_pos += bw;
    }
    out
}

/// Builds a 7-byte ALP header with `num_elements == 0`.
pub(crate) fn empty_header(log_vector_size: u8) -> Vec<u8> {
    vec![
        ALP_COMPRESSION_MODE,
        ALP_INTEGER_ENCODING,
        log_vector_size,
        0,
        0,
        0,
        0,
    ]
}
