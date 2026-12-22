//! Pure-Rust, zero-dependency GGUF v3 binary reader and exporter for `llama.cpp` / Ollama / LM Studio.
//!
//! Supports `F32`, `F16`, `BF16`, `Q8_0`, `Q4_0`, `Q4_1`, `Q5_0`, `Q5_1`, `Q4_K`, `Q5_K`, and `Q6_K`
//! with 32-byte alignment and standard Llama / Qwen2 / Qwen3 / Mistral metadata + optional GPT-2 / SentencePiece tokenizer tables.

use crate::config::{ActFn, GemmaExtraConfig, ModelConfig, RopeScaling};
use crate::model::{BlockWeights, Transformer};
use crate::quantized::{
    F32Linear, Q4KLinear, Q4Linear, Q6KLinear, Q8Linear, QuantBlock, QuantFormat, QuantLinear,
    QuantScheme, QuantizedTransformer,
};
use crate::tensor::Tensor;
use std::collections::HashMap;
use std::fs::{self, File};
use std::io::{BufReader, BufWriter, Read, Seek, SeekFrom, Write};
use std::path::Path;

/// GGUF magic bytes (`"GGUF"`).
pub const GGUF_MAGIC: [u8; 4] = *b"GGUF";
/// GGUF format version 3.
pub const GGUF_VERSION: u32 = 3;
/// Default GGUF tensor data alignment in bytes.
pub const GGUF_ALIGNMENT: usize = 32;
/// Block size for `Q8_0` and `Q4_0` quantization.
pub const QK_BLOCK_SIZE: usize = 32;
/// Super-block size for K-quant (`Q4_K`, `Q5_K`, `Q6_K`) quantization (`QK_K = 256`).
pub const QK_K_BLOCK_SIZE: usize = 256;
/// Byte size of one `ggml` `block_q4_K` super-block (2 + 2 + 12 + 128 = 144 bytes = 4.50 bpw).
pub const Q4_K_BLOCK_BYTES: usize = 144;
/// Byte size of one `ggml` `block_q5_K` super-block (2 + 2 + 12 + 32 + 128 = 176 bytes = 5.50 bpw).
pub const Q5_K_BLOCK_BYTES: usize = 176;
/// Byte size of one `ggml` `block_q6_K` super-block (128 + 64 + 16 + 2 = 210 bytes = 6.56 bpw).
pub const Q6_K_BLOCK_BYTES: usize = 210;

/// GGUF metadata value type tags (`gguf_metadata_value_type`).
#[repr(u32)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GgufValueType {
    Uint8 = 0,
    Int8 = 1,
    Uint16 = 2,
    Int16 = 3,
    Uint32 = 4,
    Int32 = 5,
    Float32 = 6,
    Bool = 7,
    String = 8,
    Array = 9,
    Uint64 = 10,
    Int64 = 11,
    Float64 = 12,
}

impl GgufValueType {
    /// Decode a numeric `gguf_metadata_value_type` tag.
    pub fn from_u32(v: u32) -> Result<Self, String> {
        match v {
            0 => Ok(Self::Uint8),
            1 => Ok(Self::Int8),
            2 => Ok(Self::Uint16),
            3 => Ok(Self::Int16),
            4 => Ok(Self::Uint32),
            5 => Ok(Self::Int32),
            6 => Ok(Self::Float32),
            7 => Ok(Self::Bool),
            8 => Ok(Self::String),
            9 => Ok(Self::Array),
            10 => Ok(Self::Uint64),
            11 => Ok(Self::Int64),
            12 => Ok(Self::Float64),
            other => Err(format!("Unsupported GGUF metadata value type {other}")),
        }
    }
}

/// Supported GGUF tensor quantization / storage formats.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GgufQuant {
    /// 32-bit IEEE-754 float (`ggml_type = 0`).
    F32,
    /// 16-bit IEEE-754 half float (`ggml_type = 1`).
    F16,
    /// 16-bit bfloat16 (`ggml_type = 30`).
    BF16,
    /// Symmetric 8-bit block quantization, 32 elements / 34 bytes (`ggml_type = 8`).
    Q8_0,
    /// Symmetric 4-bit block quantization, 32 elements / 18 bytes (`ggml_type = 2`).
    Q4_0,
    /// Asymmetric 4-bit block quantization, 32 elements / 20 bytes (`ggml_type = 3`).
    Q4_1,
    /// Symmetric 5-bit block quantization, 32 elements / 22 bytes (`ggml_type = 6`).
    Q5_0,
    /// Asymmetric 5-bit block quantization, 32 elements / 24 bytes (`ggml_type = 7`).
    Q5_1,
    /// Asymmetric 4-bit K-quant super-block, 256 elements / 144 bytes (`ggml_type = 12`).
    Q4K,
    /// Asymmetric 5-bit K-quant super-block, 256 elements / 176 bytes (`ggml_type = 13`).
    Q5K,
    /// Symmetric 6-bit K-quant super-block, 256 elements / 210 bytes (`ggml_type = 14`).
    Q6K,
}

impl GgufQuant {
    /// Parse a CLI/config quantization string (`f32`, `f16`, `bf16`, `q8_0`, `q4_0`, `q4_k`, `q4_k_m`, `q5_k`, `q6_k`).
    pub fn from_str_name(s: &str) -> Result<Self, String> {
        match s.trim().to_lowercase().as_str() {
            "f32" | "fp32" => Ok(Self::F32),
            "f16" | "fp16" => Ok(Self::F16),
            "bf16" => Ok(Self::BF16),
            "q8_0" | "q8" => Ok(Self::Q8_0),
            "q4_0" | "q4" => Ok(Self::Q4_0),
            "q4_1" => Ok(Self::Q4_1),
            "q5_0" => Ok(Self::Q5_0),
            "q5_1" => Ok(Self::Q5_1),
            "q4_k" | "q4_k_m" | "q4k" => Ok(Self::Q4K),
            "q5_k" | "q5_k_m" | "q5k" => Ok(Self::Q5K),
            "q6_k" | "q6k" => Ok(Self::Q6K),
            other => Err(format!(
                "Unsupported GGUF quant '{other}'. Expected one of: f32, f16, bf16, q8_0, q4_0, q4_k, q4_k_m"
            )),
        }
    }

    /// Canonical lowercase name.
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::F32 => "f32",
            Self::F16 => "f16",
            Self::BF16 => "bf16",
            Self::Q8_0 => "q8_0",
            Self::Q4_0 => "q4_0",
            Self::Q4_1 => "q4_1",
            Self::Q5_0 => "q5_0",
            Self::Q5_1 => "q5_1",
            Self::Q4K => "q4_k",
            Self::Q5K => "q5_k",
            Self::Q6K => "q6_k",
        }
    }

    /// Corresponding `ggml_type` numeric ID.
    pub fn ggml_type_id(&self) -> u32 {
        match self {
            Self::F32 => 0,
            Self::F16 => 1,
            Self::Q4_0 => 2,
            Self::Q4_1 => 3,
            Self::Q5_0 => 6,
            Self::Q5_1 => 7,
            Self::Q8_0 => 8,
            Self::Q4K => 12,
            Self::Q5K => 13,
            Self::Q6K => 14,
            Self::BF16 => 30,
        }
    }

    /// Decode a `ggml_type` numeric ID into a supported [`GgufQuant`].
    pub fn from_ggml_type_id(id: u32) -> Result<Self, String> {
        match id {
            0 => Ok(Self::F32),
            1 => Ok(Self::F16),
            2 => Ok(Self::Q4_0),
            3 => Ok(Self::Q4_1),
            6 => Ok(Self::Q5_0),
            7 => Ok(Self::Q5_1),
            8 => Ok(Self::Q8_0),
            12 => Ok(Self::Q4K),
            13 => Ok(Self::Q5K),
            14 => Ok(Self::Q6K),
            30 => Ok(Self::BF16),
            other => Err(format!(
                "Unsupported GGUF ggml_type {other} (supported: F32=0, F16=1, Q4_0=2, Q4_1=3, Q5_0=6, Q5_1=7, Q8_0=8, Q4_K=12, Q5_K=13, Q6_K=14, BF16=30)"
            )),
        }
    }

    /// Corresponding GGUF `general.file_type` (`llama_ftype`) value.
    pub fn file_type_id(&self) -> u32 {
        match self {
            Self::F32 => 0,   // ALL_F32
            Self::F16 => 1,   // MOSTLY_F16
            Self::Q4_0 => 2,  // MOSTLY_Q4_0
            Self::Q4_1 => 3,  // MOSTLY_Q4_1
            Self::Q5_0 => 8,  // MOSTLY_Q5_0
            Self::Q5_1 => 9,  // MOSTLY_Q5_1
            Self::Q8_0 => 7,  // MOSTLY_Q8_0
            Self::Q4K => 15,  // MOSTLY_Q4_K_M
            Self::Q5K => 17,  // MOSTLY_Q5_K_M
            Self::Q6K => 18,  // MOSTLY_Q6_K
            Self::BF16 => 32, // MOSTLY_BF16
        }
    }

    /// Required element block size for this format (1 for unquantized, 32 for Q4/Q5/Q8, 256 for K-quants).
    pub fn block_size(&self) -> usize {
        match self {
            Self::F32 | Self::F16 | Self::BF16 => 1,
            Self::Q8_0 | Self::Q4_0 | Self::Q4_1 | Self::Q5_0 | Self::Q5_1 => QK_BLOCK_SIZE,
            Self::Q4K | Self::Q5K | Self::Q6K => QK_K_BLOCK_SIZE,
        }
    }

    /// Whether this format is block-quantized (requires innermost dimension divisible by `block_size()`).
    pub fn is_block_quantized(&self) -> bool {
        matches!(
            self,
            Self::Q8_0
                | Self::Q4_0
                | Self::Q4_1
                | Self::Q5_0
                | Self::Q5_1
                | Self::Q4K
                | Self::Q5K
                | Self::Q6K
        )
    }
}

impl std::str::FromStr for GgufQuant {
    type Err = String;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        Self::from_str_name(s)
    }
}

/// Metadata value stored in a GGUF v2/v3 header.
#[derive(Clone, Debug)]
pub enum GgufValue {
    Uint8(u8),
    Int8(i8),
    Uint16(u16),
    Int16(i16),
    Uint32(u32),
    Int32(i32),
    Float32(f32),
    Bool(bool),
    String(String),
    Uint64(u64),
    Int64(i64),
    Float64(f64),
    StringArray(Vec<String>),
    Int32Array(Vec<i32>),
    Float32Array(Vec<f32>),
    Array(Vec<GgufValue>),
}

impl GgufValue {
    fn as_u64(&self) -> Option<u64> {
        match *self {
            Self::Uint8(v) => Some(v as u64),
            Self::Int8(v) if v >= 0 => Some(v as u64),
            Self::Uint16(v) => Some(v as u64),
            Self::Int16(v) if v >= 0 => Some(v as u64),
            Self::Uint32(v) => Some(v as u64),
            Self::Int32(v) if v >= 0 => Some(v as u64),
            Self::Uint64(v) => Some(v),
            Self::Int64(v) if v >= 0 => Some(v as u64),
            _ => None,
        }
    }

    fn as_usize(&self) -> Option<usize> {
        self.as_u64().map(|v| v as usize)
    }

    fn as_u32(&self) -> Option<u32> {
        self.as_u64().and_then(|v| u32::try_from(v).ok())
    }

    fn as_f32(&self) -> Option<f32> {
        match *self {
            Self::Float32(v) => Some(v),
            Self::Float64(v) => Some(v as f32),
            Self::Uint32(v) => Some(v as f32),
            Self::Int32(v) => Some(v as f32),
            Self::Uint64(v) => Some(v as f32),
            Self::Int64(v) => Some(v as f32),
            _ => None,
        }
    }

    fn as_str(&self) -> Option<&str> {
        match self {
            Self::String(s) => Some(s.as_str()),
            _ => None,
        }
    }

    fn as_string_array(&self) -> Option<&[String]> {
        match self {
            Self::StringArray(v) => Some(v.as_slice()),
            _ => None,
        }
    }

    fn as_i32_array(&self) -> Option<&[i32]> {
        match self {
            Self::Int32Array(v) => Some(v.as_slice()),
            _ => None,
        }
    }

    fn as_f32_array(&self) -> Option<&[f32]> {
        match self {
            Self::Float32Array(v) => Some(v.as_slice()),
            _ => None,
        }
    }
}

/// Optional tokenizer metadata embedded into the GGUF header.
#[derive(Clone, Debug)]
pub struct GgufTokenizer {
    /// Tokenizer model family (e.g. `"gpt2"` or `"llama"`).
    pub model: String,
    /// Ordered vocabulary token strings (`0..vocab_size`).
    pub tokens: Vec<String>,
    /// Optional per-token scores (`tokenizer.ggml.scores`).
    pub scores: Vec<f32>,
    /// Optional per-token type tags (`tokenizer.ggml.token_type`: 1=normal, 3=control).
    pub token_types: Vec<i32>,
    /// Optional BPE merge rules as `"left right"` strings (`tokenizer.ggml.merges`).
    pub merges: Vec<String>,
    /// Beginning-of-sequence token ID.
    pub bos_token_id: u32,
    /// End-of-sequence token ID.
    pub eos_token_id: u32,
}

/// Summary returned by [`export_gguf`].
#[derive(Clone, Debug)]
pub struct GgufExportReport {
    /// Number of metadata key-value pairs written.
    pub metadata_kv_count: u64,
    /// Number of tensors written.
    pub tensor_count: u64,
    /// Byte offset where the 32-byte-aligned tensor data section starts.
    pub tensor_data_offset: u64,
    /// Total output file size in bytes.
    pub total_bytes: u64,
}

/// Convert an `f32` to IEEE-754 binary16 (`f16`) bits with round-to-nearest-even.
#[inline]
pub fn f32_to_f16(v: f32) -> u16 {
    let bits = v.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xff) as i32;
    let mant = bits & 0x007f_ffff;

    if exp == 255 {
        if mant == 0 {
            return sign | 0x7c00;
        }
        let qnan = ((mant >> 13) as u16) | 0x0200;
        return sign | 0x7c00 | qnan;
    }

    let new_exp = exp - 127 + 15;
    if new_exp >= 31 {
        return sign | 0x7c00;
    }
    if new_exp <= 0 {
        if new_exp < -10 {
            return sign;
        }
        let shift = (1 - new_exp) as u32;
        let full_mant = mant | 0x0080_0000;
        let m = full_mant >> shift;
        let lost = full_mant & ((1u32 << shift) - 1);
        let round_bit = 1u32 << 12;
        let sticky = (m & (round_bit - 1)) | lost;
        let lsb = (m >> 13) & 1;
        let rounded = (m >> 13)
            + if (m & round_bit) != 0 && (sticky != 0 || lsb != 0) {
                1
            } else {
                0
            };
        return sign | (rounded as u16);
    }

    let round_bit = 1u32 << 12;
    let sticky = mant & (round_bit - 1);
    let lsb = (mant >> 13) & 1;
    let mut m = (mant >> 13)
        + if (mant & round_bit) != 0 && (sticky != 0 || lsb != 0) {
            1
        } else {
            0
        };
    let mut e = new_exp as u32;
    if m == 0x0400 {
        m = 0;
        e += 1;
        if e >= 31 {
            return sign | 0x7c00;
        }
    }
    sign | ((e as u16) << 10) | (m as u16)
}

/// Convert IEEE-754 binary16 (`f16`) bits back to `f32`.
#[inline]
pub fn f16_to_f32(h: u16) -> f32 {
    let sign = ((h as u32) & 0x8000) << 16;
    let exp = ((h >> 10) & 0x1f) as u32;
    let mant = (h & 0x03ff) as u32;

    if exp == 0 {
        if mant == 0 {
            return f32::from_bits(sign);
        }
        let mut m = mant;
        let mut e: i32 = -14;
        while (m & 0x0400) == 0 {
            m <<= 1;
            e -= 1;
        }
        m &= 0x03ff;
        let f32_exp = ((e + 127) as u32) << 23;
        return f32::from_bits(sign | f32_exp | (m << 13));
    }
    if exp == 31 {
        if mant == 0 {
            return f32::from_bits(sign | 0x7f80_0000);
        }
        return f32::from_bits(sign | 0x7fc0_0000 | (mant << 13));
    }
    let f32_exp = (exp + (127 - 15)) << 23;
    f32::from_bits(sign | f32_exp | (mant << 13))
}

/// Convert `f32` to `bf16` bits with round-to-nearest-even.
#[inline]
pub fn f32_to_bf16(v: f32) -> u16 {
    let bits = v.to_bits();
    if (bits & 0x7fff_ffff) > 0x7f80_0000 {
        return ((bits >> 16) as u16) | 0x0040;
    }
    let lsb = (bits >> 16) & 1;
    let rounding_bias = 0x7fffu32.wrapping_add(lsb);
    (bits.wrapping_add(rounding_bias) >> 16) as u16
}

/// Convert `bf16` bits back to `f32`.
#[inline]
pub fn bf16_to_f32(b: u16) -> f32 {
    f32::from_bits((b as u32) << 16)
}

/// Quantize an `f32` slice (length must be a multiple of 32) into `ggml` `block_q8_0` bytes.
///
/// Layout per 32-element block (34 bytes):
/// - `d: f16` (2 bytes LE)
/// - `qs: [i8; 32]` (32 bytes)
pub fn quantize_q8_0_bytes(src: &[f32]) -> Vec<u8> {
    assert_eq!(
        src.len() % QK_BLOCK_SIZE,
        0,
        "Q8_0 input length must be a multiple of 32"
    );
    let n_blocks = src.len() / QK_BLOCK_SIZE;
    let mut out = Vec::with_capacity(n_blocks * 34);
    for block in src.chunks_exact(QK_BLOCK_SIZE) {
        let mut amax = 0.0f32;
        for &v in block {
            let a = v.abs();
            if a > amax {
                amax = a;
            }
        }
        let d = amax / 127.0;
        let id = if d != 0.0 { 1.0 / d } else { 0.0 };
        out.extend_from_slice(&f32_to_f16(d).to_le_bytes());
        for &v in block {
            let q = (v * id).round().clamp(-127.0, 127.0) as i8;
            out.push(q as u8);
        }
    }
    out
}

/// Dequantize `ggml` `block_q8_0` bytes back to `f32`.
pub fn dequantize_q8_0_bytes(src: &[u8]) -> Vec<f32> {
    assert_eq!(src.len() % 34, 0, "Q8_0 byte length must be a multiple of 34");
    let n_blocks = src.len() / 34;
    let mut out = Vec::with_capacity(n_blocks * QK_BLOCK_SIZE);
    for block in src.chunks_exact(34) {
        let d = f16_to_f32(u16::from_le_bytes([block[0], block[1]]));
        for &b in &block[2..34] {
            out.push((b as i8) as f32 * d);
        }
    }
    out
}

/// Quantize an `f32` slice (length must be a multiple of 32) into `ggml` `block_q4_0` bytes.
///
/// Layout per 32-element block (18 bytes):
/// - `d: f16` (2 bytes LE)
/// - `qs: [u8; 16]` where low nibble = `q[j] + 8` and high nibble = `q[j + 16] + 8` (`j in 0..16`).
pub fn quantize_q4_0_bytes(src: &[f32]) -> Vec<u8> {
    assert_eq!(
        src.len() % QK_BLOCK_SIZE,
        0,
        "Q4_0 input length must be a multiple of 32"
    );
    let n_blocks = src.len() / QK_BLOCK_SIZE;
    let mut out = Vec::with_capacity(n_blocks * 18);
    for block in src.chunks_exact(QK_BLOCK_SIZE) {
        let mut amax = 0.0f32;
        let mut max_signed = 0.0f32;
        for &v in block {
            let a = v.abs();
            if a > amax {
                amax = a;
                max_signed = v;
            }
        }
        let d = max_signed / -8.0;
        let id = if d != 0.0 { 1.0 / d } else { 0.0 };
        out.extend_from_slice(&f32_to_f16(d).to_le_bytes());
        for j in 0..16 {
            let x0 = block[j] * id;
            let x1 = block[j + 16] * id;
            let xi0 = (x0.round() as i32 + 8).clamp(0, 15) as u8;
            let xi1 = (x1.round() as i32 + 8).clamp(0, 15) as u8;
            out.push((xi0 & 0x0f) | ((xi1 & 0x0f) << 4));
        }
    }
    out
}

/// Dequantize `ggml` `block_q4_0` bytes back to `f32`.
pub fn dequantize_q4_0_bytes(src: &[u8]) -> Vec<f32> {
    assert_eq!(src.len() % 18, 0, "Q4_0 byte length must be a multiple of 18");
    let n_blocks = src.len() / 18;
    let mut out = vec![0.0f32; n_blocks * QK_BLOCK_SIZE];
    for (bi, block) in src.chunks_exact(18).enumerate() {
        let d = f16_to_f32(u16::from_le_bytes([block[0], block[1]]));
        let dst = &mut out[bi * QK_BLOCK_SIZE..(bi + 1) * QK_BLOCK_SIZE];
        for j in 0..16 {
            let byte = block[2 + j];
            let x0 = ((byte & 0x0f) as i32) - 8;
            let x1 = ((byte >> 4) as i32) - 8;
            dst[j] = (x0 as f32) * d;
            dst[j + 16] = (x1 as f32) * d;
        }
    }
    out
}

/// Unpack the 6-bit sub-block scale and min `(sc, m)` for sub-block `j` (`0..8`)
/// from a `ggml` `block_q4_K::scales` 12-byte array (exact `ggml` `get_scale_min_k4`).
#[inline]
pub fn get_scale_min_k4(j: usize, scales: &[u8; 12]) -> (u8, u8) {
    debug_assert!(j < 8);
    if j < 4 {
        let sc = scales[j] & 63;
        let m = scales[j + 4] & 63;
        (sc, m)
    } else {
        let sc = (scales[j + 4] & 0x0f) | ((scales[j - 4] >> 6) << 4);
        let m = (scales[j + 4] >> 4) | ((scales[j] >> 6) << 4);
        (sc, m)
    }
}

/// Pack eight 6-bit sub-block scales `sc[0..8]` and mins `m[0..8]` into `ggml` `block_q4_K::scales` (12 bytes).
#[inline]
pub fn pack_scales_k4(sc: &[u8; 8], m: &[u8; 8]) -> [u8; 12] {
    let mut scales = [0u8; 12];
    for j in 0..4 {
        scales[j] = (sc[j] & 0x3f) | ((sc[j + 4] & 0x30) << 2);
        scales[j + 4] = (m[j] & 0x3f) | ((m[j + 4] & 0x30) << 2);
        scales[j + 8] = (sc[j + 4] & 0x0f) | ((m[j + 4] & 0x0f) << 4);
    }
    scales
}

/// Compute optimal affine `(scale, min)` for a 32-element Q4_K sub-block (`x[l] ≈ scale * q[l] - min`, `q in 0..=15`, `scale >= 0`, `min >= 0`).
#[inline]
fn fit_q4_k_subblock(x: &[f32]) -> (f32, f32) {
    let mut vmin = x[0];
    let mut vmax = x[0];
    for &v in &x[1..] {
        if v < vmin {
            vmin = v;
        }
        if v > vmax {
            vmax = v;
        }
    }
    if vmin > 0.0 {
        vmin = 0.0;
    }
    let range = vmax - vmin;
    if range <= 0.0 {
        return (0.0, -vmin);
    }
    let mut scale = range / 15.0;
    let mut min_val = -vmin;

    // 2 iterations of alternating least-squares refinement to minimize MSE.
    let mut best_mse = f32::INFINITY;
    let mut best = (scale, min_val);
    let mut qs = [0u8; QK_BLOCK_SIZE];
    let n = x.len() as f32;

    for _ in 0..3 {
        let inv_s = if scale > 0.0 { 1.0 / scale } else { 0.0 };
        let mut mse = 0.0f32;
        let mut sum_q = 0.0f32;
        let mut sum_x = 0.0f32;
        for (i, &v) in x.iter().enumerate() {
            let q = ((v + min_val) * inv_s).round().clamp(0.0, 15.0);
            qs[i] = q as u8;
            let err = (scale * q - min_val) - v;
            mse += err * err;
            sum_q += q;
            sum_x += v;
        }
        if mse < best_mse {
            best_mse = mse;
            best = (scale, min_val);
        }
        let mean_q = sum_q / n;
        let mean_x = sum_x / n;
        let mut num = 0.0f32;
        let mut den = 0.0f32;
        for (i, &v) in x.iter().enumerate() {
            let dq = qs[i] as f32 - mean_q;
            num += dq * (v - mean_x);
            den += dq * dq;
        }
        if den <= 1e-12 || num <= 0.0 {
            break;
        }
        let mut new_scale = num / den;
        let mut new_min = new_scale * mean_q - mean_x;
        if new_min < 0.0 {
            new_min = 0.0;
            let mut qx = 0.0f32;
            let mut qq = 0.0f32;
            for (i, &v) in x.iter().enumerate() {
                let q = qs[i] as f32;
                qx += q * v;
                qq += q * q;
            }
            if qq <= 1e-12 || qx <= 0.0 {
                break;
            }
            new_scale = qx / qq;
        }
        scale = new_scale;
        min_val = new_min;
    }

    best
}

/// Quantize an `f32` slice (length must be a multiple of 256) into `ggml` `block_q4_K` bytes.
///
/// Layout per 256-element super-block (144 bytes = 4.50 bits/weight):
/// - `d: f16` (2 bytes LE) — super-block scale for quantized 6-bit scales
/// - `dmin: f16` (2 bytes LE) — super-block scale for quantized 6-bit mins
/// - `scales: [u8; 12]` — packed 6-bit `sc[0..8]` and `m[0..8]` via [`pack_scales_k4`]
/// - `qs: [u8; 128]` — 4 groups of 32 bytes: low nibbles = sub-block `2*g`, high nibbles = sub-block `2*g+1`
pub fn quantize_q4_k_bytes(src: &[f32]) -> Vec<u8> {
    assert_eq!(
        src.len() % QK_K_BLOCK_SIZE,
        0,
        "Q4_K input length must be a multiple of 256"
    );
    let n_blocks = src.len() / QK_K_BLOCK_SIZE;
    let mut out = Vec::with_capacity(n_blocks * Q4_K_BLOCK_BYTES);

    for super_block in src.chunks_exact(QK_K_BLOCK_SIZE) {
        let mut sub_scales = [0.0f32; 8];
        let mut sub_mins = [0.0f32; 8];
        let mut max_scale = 0.0f32;
        let mut max_min = 0.0f32;

        for j in 0..8 {
            let sub = &super_block[j * QK_BLOCK_SIZE..(j + 1) * QK_BLOCK_SIZE];
            let (s, m) = fit_q4_k_subblock(sub);
            sub_scales[j] = s;
            sub_mins[j] = m;
            if s > max_scale {
                max_scale = s;
            }
            if m > max_min {
                max_min = m;
            }
        }

        let d_f16 = f32_to_f16(max_scale / 63.0);
        let dmin_f16 = f32_to_f16(max_min / 63.0);
        let d = f16_to_f32(d_f16);
        let dmin = f16_to_f32(dmin_f16);

        let inv_scale = if max_scale > 0.0 { 63.0 / max_scale } else { 0.0 };
        let inv_min = if max_min > 0.0 { 63.0 / max_min } else { 0.0 };

        let mut sc = [0u8; 8];
        let mut m = [0u8; 8];
        for j in 0..8 {
            sc[j] = (sub_scales[j] * inv_scale).round().clamp(0.0, 63.0) as u8;
            m[j] = (sub_mins[j] * inv_min).round().clamp(0.0, 63.0) as u8;
        }
        let packed_scales = pack_scales_k4(&sc, &m);

        out.extend_from_slice(&d_f16.to_le_bytes());
        out.extend_from_slice(&dmin_f16.to_le_bytes());
        out.extend_from_slice(&packed_scales);

        // 4 groups of 64 elements: each 32-byte chunk packs sub-block 2*g in low nibbles
        // and sub-block 2*g+1 in high nibbles.
        for g in 0..4 {
            let j0 = 2 * g;
            let j1 = j0 + 1;
            let (sc0, m0) = get_scale_min_k4(j0, &packed_scales);
            let (sc1, m1) = get_scale_min_k4(j1, &packed_scales);
            let d0 = d * (sc0 as f32);
            let min0 = dmin * (m0 as f32);
            let d1 = d * (sc1 as f32);
            let min1 = dmin * (m1 as f32);
            let id0 = if d0 > 0.0 { 1.0 / d0 } else { 0.0 };
            let id1 = if d1 > 0.0 { 1.0 / d1 } else { 0.0 };

            let sub0 = &super_block[j0 * QK_BLOCK_SIZE..(j0 + 1) * QK_BLOCK_SIZE];
            let sub1 = &super_block[j1 * QK_BLOCK_SIZE..(j1 + 1) * QK_BLOCK_SIZE];
            for l in 0..QK_BLOCK_SIZE {
                let q0 = ((sub0[l] + min0) * id0).round().clamp(0.0, 15.0) as u8;
                let q1 = ((sub1[l] + min1) * id1).round().clamp(0.0, 15.0) as u8;
                out.push((q0 & 0x0f) | ((q1 & 0x0f) << 4));
            }
        }
    }

    out
}

/// Dequantize `ggml` `block_q4_K` bytes back to `f32`.
pub fn dequantize_q4_k_bytes(src: &[u8]) -> Vec<f32> {
    assert_eq!(
        src.len() % Q4_K_BLOCK_BYTES,
        0,
        "Q4_K byte length must be a multiple of 144"
    );
    let n_blocks = src.len() / Q4_K_BLOCK_BYTES;
    let mut out = Vec::with_capacity(n_blocks * QK_K_BLOCK_SIZE);

    for block in src.chunks_exact(Q4_K_BLOCK_BYTES) {
        let d = f16_to_f32(u16::from_le_bytes([block[0], block[1]]));
        let dmin = f16_to_f32(u16::from_le_bytes([block[2], block[3]]));
        let scales: &[u8; 12] = block[4..16].try_into().unwrap();
        let qs = &block[16..144];

        for g in 0..4 {
            let (sc0, m0) = get_scale_min_k4(2 * g, scales);
            let (sc1, m1) = get_scale_min_k4(2 * g + 1, scales);
            let d1 = d * (sc0 as f32);
            let min1 = dmin * (m0 as f32);
            let d2 = d * (sc1 as f32);
            let min2 = dmin * (m1 as f32);

            let q_chunk = &qs[g * QK_BLOCK_SIZE..(g + 1) * QK_BLOCK_SIZE];
            for &byte in q_chunk {
                out.push(d1 * ((byte & 0x0f) as f32) - min1);
            }
            for &byte in q_chunk {
                out.push(d2 * ((byte >> 4) as f32) - min2);
            }
        }
    }

    out
}

/// Dequantize `ggml` `block_q4_1` bytes (20 bytes per 32 elements) back to `f32`.
pub fn dequantize_q4_1_bytes(src: &[u8]) -> Vec<f32> {
    assert_eq!(src.len() % 20, 0, "Q4_1 byte length must be a multiple of 20");
    let n_blocks = src.len() / 20;
    let mut out = vec![0.0f32; n_blocks * QK_BLOCK_SIZE];
    for (bi, block) in src.chunks_exact(20).enumerate() {
        let d = f16_to_f32(u16::from_le_bytes([block[0], block[1]]));
        let m = f16_to_f32(u16::from_le_bytes([block[2], block[3]]));
        let dst = &mut out[bi * QK_BLOCK_SIZE..(bi + 1) * QK_BLOCK_SIZE];
        for j in 0..16 {
            let byte = block[4 + j];
            dst[j] = ((byte & 0x0f) as f32) * d + m;
            dst[j + 16] = ((byte >> 4) as f32) * d + m;
        }
    }
    out
}

/// Dequantize `ggml` `block_q5_0` bytes (22 bytes per 32 elements) back to `f32`.
pub fn dequantize_q5_0_bytes(src: &[u8]) -> Vec<f32> {
    assert_eq!(src.len() % 22, 0, "Q5_0 byte length must be a multiple of 22");
    let n_blocks = src.len() / 22;
    let mut out = vec![0.0f32; n_blocks * QK_BLOCK_SIZE];
    for (bi, block) in src.chunks_exact(22).enumerate() {
        let d = f16_to_f32(u16::from_le_bytes([block[0], block[1]]));
        let qh = u32::from_le_bytes([block[2], block[3], block[4], block[5]]);
        let dst = &mut out[bi * QK_BLOCK_SIZE..(bi + 1) * QK_BLOCK_SIZE];
        for j in 0..16 {
            let byte = block[6 + j];
            let xh0 = (((qh >> j) & 1) << 4) as u8;
            let xh1 = (((qh >> (j + 16)) & 1) << 4) as u8;
            let x0 = (((byte & 0x0f) | xh0) as i32) - 16;
            let x1 = (((byte >> 4) | xh1) as i32) - 16;
            dst[j] = (x0 as f32) * d;
            dst[j + 16] = (x1 as f32) * d;
        }
    }
    out
}

/// Dequantize `ggml` `block_q5_1` bytes (24 bytes per 32 elements) back to `f32`.
pub fn dequantize_q5_1_bytes(src: &[u8]) -> Vec<f32> {
    assert_eq!(src.len() % 24, 0, "Q5_1 byte length must be a multiple of 24");
    let n_blocks = src.len() / 24;
    let mut out = vec![0.0f32; n_blocks * QK_BLOCK_SIZE];
    for (bi, block) in src.chunks_exact(24).enumerate() {
        let d = f16_to_f32(u16::from_le_bytes([block[0], block[1]]));
        let m = f16_to_f32(u16::from_le_bytes([block[2], block[3]]));
        let qh = u32::from_le_bytes([block[4], block[5], block[6], block[7]]);
        let dst = &mut out[bi * QK_BLOCK_SIZE..(bi + 1) * QK_BLOCK_SIZE];
        for j in 0..16 {
            let byte = block[8 + j];
            let xh0 = (((qh >> j) & 1) << 4) as u8;
            let xh1 = (((qh >> (j + 16)) & 1) << 4) as u8;
            let x0 = ((byte & 0x0f) | xh0) as f32;
            let x1 = ((byte >> 4) | xh1) as f32;
            dst[j] = x0 * d + m;
            dst[j + 16] = x1 * d + m;
        }
    }
    out
}

/// Dequantize `ggml` `block_q5_K` bytes (176 bytes per 256-element super-block) back to `f32`.
pub fn dequantize_q5_k_bytes(src: &[u8]) -> Vec<f32> {
    assert_eq!(
        src.len() % Q5_K_BLOCK_BYTES,
        0,
        "Q5_K byte length must be a multiple of 176"
    );
    let n_blocks = src.len() / Q5_K_BLOCK_BYTES;
    let mut out = Vec::with_capacity(n_blocks * QK_K_BLOCK_SIZE);

    for block in src.chunks_exact(Q5_K_BLOCK_BYTES) {
        let d = f16_to_f32(u16::from_le_bytes([block[0], block[1]]));
        let dmin = f16_to_f32(u16::from_le_bytes([block[2], block[3]]));
        let scales: &[u8; 12] = block[4..16].try_into().unwrap();
        let qh = &block[16..48];
        let qs = &block[48..176];

        for g in 0..4 {
            let (sc0, m0) = get_scale_min_k4(2 * g, scales);
            let (sc1, m1) = get_scale_min_k4(2 * g + 1, scales);
            let d1 = d * (sc0 as f32);
            let min1 = dmin * (m0 as f32);
            let d2 = d * (sc1 as f32);
            let min2 = dmin * (m1 as f32);
            let u1 = 1u8 << (2 * g);
            let u2 = 2u8 << (2 * g);

            let q_chunk = &qs[g * QK_BLOCK_SIZE..(g + 1) * QK_BLOCK_SIZE];
            for l in 0..QK_BLOCK_SIZE {
                let hi = if (qh[l] & u1) != 0 { 16 } else { 0 };
                out.push(d1 * (((q_chunk[l] & 0x0f) + hi) as f32) - min1);
            }
            for l in 0..QK_BLOCK_SIZE {
                let hi = if (qh[l] & u2) != 0 { 16 } else { 0 };
                out.push(d2 * (((q_chunk[l] >> 4) + hi) as f32) - min2);
            }
        }
    }

    out
}

/// Dequantize `ggml` `block_q6_K` bytes (210 bytes per 256-element super-block) back to `f32`.
pub fn dequantize_q6_k_bytes(src: &[u8]) -> Vec<f32> {
    assert_eq!(
        src.len() % Q6_K_BLOCK_BYTES,
        0,
        "Q6_K byte length must be a multiple of 210"
    );
    let n_blocks = src.len() / Q6_K_BLOCK_BYTES;
    let mut out = vec![0.0f32; n_blocks * QK_K_BLOCK_SIZE];

    for (bi, block) in src.chunks_exact(Q6_K_BLOCK_BYTES).enumerate() {
        let ql_all = &block[0..128];
        let qh_all = &block[128..192];
        let sc_all = &block[192..208];
        let d = f16_to_f32(u16::from_le_bytes([block[208], block[209]]));

        for half in 0..2 {
            let y = &mut out[bi * QK_K_BLOCK_SIZE + half * 128..bi * QK_K_BLOCK_SIZE + (half + 1) * 128];
            let ql = &ql_all[half * 64..(half + 1) * 64];
            let qh = &qh_all[half * 32..(half + 1) * 32];
            let sc = &sc_all[half * 8..(half + 1) * 8];

            for l in 0..32 {
                let is = l / 16;
                let q1 = (((ql[l] & 0x0f) | (((qh[l] >> 0) & 3) << 4)) as i32) - 32;
                let q2 = (((ql[l + 32] & 0x0f) | (((qh[l] >> 2) & 3) << 4)) as i32) - 32;
                let q3 = (((ql[l] >> 4) | (((qh[l] >> 4) & 3) << 4)) as i32) - 32;
                let q4 = (((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) as i32) - 32;
                y[l] = d * ((sc[is] as i8) as f32) * (q1 as f32);
                y[l + 32] = d * ((sc[is + 2] as i8) as f32) * (q2 as f32);
                y[l + 64] = d * ((sc[is + 4] as i8) as f32) * (q3 as f32);
                y[l + 96] = d * ((sc[is + 6] as i8) as f32) * (q4 as f32);
            }
        }
    }

    out
}

fn encode_tensor_bytes(data: &[f32], quant: GgufQuant) -> Vec<u8> {
    match quant {
        GgufQuant::F32 => {
            let mut out = Vec::with_capacity(data.len() * 4);
            for &v in data {
                out.extend_from_slice(&v.to_le_bytes());
            }
            out
        }
        GgufQuant::F16 => {
            let mut out = Vec::with_capacity(data.len() * 2);
            for &v in data {
                out.extend_from_slice(&f32_to_f16(v).to_le_bytes());
            }
            out
        }
        GgufQuant::BF16 => {
            let mut out = Vec::with_capacity(data.len() * 2);
            for &v in data {
                out.extend_from_slice(&f32_to_bf16(v).to_le_bytes());
            }
            out
        }
        GgufQuant::Q8_0 => quantize_q8_0_bytes(data),
        GgufQuant::Q4_0 => quantize_q4_0_bytes(data),
        GgufQuant::Q4K => quantize_q4_k_bytes(data),
        GgufQuant::Q4_1 | GgufQuant::Q5_0 | GgufQuant::Q5_1 | GgufQuant::Q5K | GgufQuant::Q6K => {
            unreachable!("export_gguf validates quant before encoding")
        }
    }
}

#[inline]
fn align_up(offset: usize, alignment: usize) -> usize {
    let rem = offset % alignment;
    if rem == 0 {
        offset
    } else {
        offset + (alignment - rem)
    }
}

fn write_gguf_string<W: Write>(w: &mut W, s: &str) -> Result<usize, String> {
    let bytes = s.as_bytes();
    w.write_all(&(bytes.len() as u64).to_le_bytes())
        .map_err(|e| e.to_string())?;
    w.write_all(bytes).map_err(|e| e.to_string())?;
    Ok(8 + bytes.len())
}

fn write_gguf_kv<W: Write>(w: &mut W, key: &str, val: &GgufValue) -> Result<usize, String> {
    let mut n = write_gguf_string(w, key)?;
    match val {
        GgufValue::Uint8(v) => {
            w.write_all(&(GgufValueType::Uint8 as u32).to_le_bytes())
                .map_err(|e| e.to_string())?;
            w.write_all(&[*v]).map_err(|e| e.to_string())?;
            n += 5;
        }
        GgufValue::Int8(v) => {
            w.write_all(&(GgufValueType::Int8 as u32).to_le_bytes())
                .map_err(|e| e.to_string())?;
            w.write_all(&[*v as u8]).map_err(|e| e.to_string())?;
            n += 5;
        }
        GgufValue::Uint16(v) => {
            w.write_all(&(GgufValueType::Uint16 as u32).to_le_bytes())
                .map_err(|e| e.to_string())?;
            w.write_all(&v.to_le_bytes()).map_err(|e| e.to_string())?;
            n += 6;
        }
        GgufValue::Int16(v) => {
            w.write_all(&(GgufValueType::Int16 as u32).to_le_bytes())
                .map_err(|e| e.to_string())?;
            w.write_all(&v.to_le_bytes()).map_err(|e| e.to_string())?;
            n += 6;
        }
        GgufValue::Uint32(v) => {
            w.write_all(&(GgufValueType::Uint32 as u32).to_le_bytes())
                .map_err(|e| e.to_string())?;
            w.write_all(&v.to_le_bytes()).map_err(|e| e.to_string())?;
            n += 8;
        }
        GgufValue::Int32(v) => {
            w.write_all(&(GgufValueType::Int32 as u32).to_le_bytes())
                .map_err(|e| e.to_string())?;
            w.write_all(&v.to_le_bytes()).map_err(|e| e.to_string())?;
            n += 8;
        }
        GgufValue::Float32(v) => {
            w.write_all(&(GgufValueType::Float32 as u32).to_le_bytes())
                .map_err(|e| e.to_string())?;
            w.write_all(&v.to_le_bytes()).map_err(|e| e.to_string())?;
            n += 8;
        }
        GgufValue::Bool(v) => {
            w.write_all(&(GgufValueType::Bool as u32).to_le_bytes())
                .map_err(|e| e.to_string())?;
            w.write_all(&[if *v { 1u8 } else { 0u8 }])
                .map_err(|e| e.to_string())?;
            n += 5;
        }
        GgufValue::String(s) => {
            w.write_all(&(GgufValueType::String as u32).to_le_bytes())
                .map_err(|e| e.to_string())?;
            n += 4 + write_gguf_string(w, s)?;
        }
        GgufValue::Uint64(v) => {
            w.write_all(&(GgufValueType::Uint64 as u32).to_le_bytes())
                .map_err(|e| e.to_string())?;
            w.write_all(&v.to_le_bytes()).map_err(|e| e.to_string())?;
            n += 12;
        }
        GgufValue::Int64(v) => {
            w.write_all(&(GgufValueType::Int64 as u32).to_le_bytes())
                .map_err(|e| e.to_string())?;
            w.write_all(&v.to_le_bytes()).map_err(|e| e.to_string())?;
            n += 12;
        }
        GgufValue::Float64(v) => {
            w.write_all(&(GgufValueType::Float64 as u32).to_le_bytes())
                .map_err(|e| e.to_string())?;
            w.write_all(&v.to_le_bytes()).map_err(|e| e.to_string())?;
            n += 12;
        }
        GgufValue::StringArray(items) => {
            w.write_all(&(GgufValueType::Array as u32).to_le_bytes())
                .map_err(|e| e.to_string())?;
            w.write_all(&(GgufValueType::String as u32).to_le_bytes())
                .map_err(|e| e.to_string())?;
            w.write_all(&(items.len() as u64).to_le_bytes())
                .map_err(|e| e.to_string())?;
            n += 16;
            for item in items {
                n += write_gguf_string(w, item)?;
            }
        }
        GgufValue::Int32Array(items) => {
            w.write_all(&(GgufValueType::Array as u32).to_le_bytes())
                .map_err(|e| e.to_string())?;
            w.write_all(&(GgufValueType::Int32 as u32).to_le_bytes())
                .map_err(|e| e.to_string())?;
            w.write_all(&(items.len() as u64).to_le_bytes())
                .map_err(|e| e.to_string())?;
            n += 16;
            for &item in items {
                w.write_all(&item.to_le_bytes()).map_err(|e| e.to_string())?;
                n += 4;
            }
        }
        GgufValue::Float32Array(items) => {
            w.write_all(&(GgufValueType::Array as u32).to_le_bytes())
                .map_err(|e| e.to_string())?;
            w.write_all(&(GgufValueType::Float32 as u32).to_le_bytes())
                .map_err(|e| e.to_string())?;
            w.write_all(&(items.len() as u64).to_le_bytes())
                .map_err(|e| e.to_string())?;
            n += 16;
            for &item in items {
                w.write_all(&item.to_le_bytes()).map_err(|e| e.to_string())?;
                n += 4;
            }
        }
        GgufValue::Array(_) => {
            return Err("Writing generic GgufValue::Array is not supported".into());
        }
    }
    Ok(n)
}

struct ExportTensor<'a> {
    name: String,
    /// GGUF dimensions `[ne0, ne1, ...]` where `ne0` is the innermost contiguous dimension.
    gguf_dims: Vec<u64>,
    quant: GgufQuant,
    data: &'a [f32],
    encoded_bytes: usize,
    offset: u64,
}

fn effective_quant_for_tensor(tensor: &Tensor, requested: GgufQuant, is_2d_linear: bool) -> GgufQuant {
    if !is_2d_linear {
        return GgufQuant::F32;
    }
    let in_dim = tensor.shape.last().copied().unwrap_or(0);
    match requested {
        GgufQuant::Q4K => {
            if in_dim % QK_K_BLOCK_SIZE == 0 && tensor.data.len() % QK_K_BLOCK_SIZE == 0 {
                GgufQuant::Q4K
            } else if in_dim % QK_BLOCK_SIZE == 0 && tensor.data.len() % QK_BLOCK_SIZE == 0 {
                GgufQuant::Q4_0
            } else {
                GgufQuant::F16
            }
        }
        GgufQuant::Q8_0 | GgufQuant::Q4_0 => {
            if in_dim % QK_BLOCK_SIZE != 0 || tensor.data.len() % QK_BLOCK_SIZE != 0 {
                GgufQuant::F16
            } else {
                requested
            }
        }
        _ => requested,
    }
}

fn encoded_byte_len(numel: usize, quant: GgufQuant) -> usize {
    match quant {
        GgufQuant::F32 => numel * 4,
        GgufQuant::F16 | GgufQuant::BF16 => numel * 2,
        GgufQuant::Q8_0 => (numel / QK_BLOCK_SIZE) * 34,
        GgufQuant::Q4_0 => (numel / QK_BLOCK_SIZE) * 18,
        GgufQuant::Q4_1 => (numel / QK_BLOCK_SIZE) * 20,
        GgufQuant::Q5_0 => (numel / QK_BLOCK_SIZE) * 22,
        GgufQuant::Q5_1 => (numel / QK_BLOCK_SIZE) * 24,
        GgufQuant::Q4K => (numel / QK_K_BLOCK_SIZE) * Q4_K_BLOCK_BYTES,
        GgufQuant::Q5K => (numel / QK_K_BLOCK_SIZE) * Q5_K_BLOCK_BYTES,
        GgufQuant::Q6K => (numel / QK_K_BLOCK_SIZE) * Q6_K_BLOCK_BYTES,
    }
}

fn push_tensor<'a>(
    list: &mut Vec<ExportTensor<'a>>,
    name: String,
    tensor: &'a Tensor,
    requested_quant: GgufQuant,
    is_2d_linear: bool,
) {
    let quant = effective_quant_for_tensor(tensor, requested_quant, is_2d_linear);
    // GGUF stores dimensions in innermost-first order: ne[0] = in_dim, ne[1] = out_dim.
    let gguf_dims: Vec<u64> = tensor.shape.iter().rev().map(|&d| d as u64).collect();
    let encoded_bytes = encoded_byte_len(tensor.data.len(), quant);
    list.push(ExportTensor {
        name,
        gguf_dims,
        quant,
        data: &tensor.data,
        encoded_bytes,
        offset: 0,
    });
}

/// Export a `Transformer` (and optional tokenizer metadata) to a GGUF v3 file.
pub fn export_gguf(
    path: &Path,
    model: &Transformer,
    tokenizer: Option<&GgufTokenizer>,
    quant: GgufQuant,
    model_name: Option<&str>,
) -> Result<GgufExportReport, String> {
    if matches!(
        quant,
        GgufQuant::Q4_1 | GgufQuant::Q5_0 | GgufQuant::Q5_1 | GgufQuant::Q5K | GgufQuant::Q6K
    ) {
        return Err(format!(
            "GGUF export does not support '{}' (supported for export: f32, f16, bf16, q8_0, q4_0, q4_k)",
            quant.as_str()
        ));
    }
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent)
                .map_err(|e| format!("Failed to create {}: {e}", parent.display()))?;
        }
    }

    let cfg = &model.config;
    let arch = if cfg.gemma.is_some() {
        if cfg.qk_norm { "gemma3" } else { "gemma2" }
    } else if cfg.embed_scale {
        "gemma"
    } else if cfg.qkv_bias {
        "qwen2"
    } else {
        "llama"
    };
    let name = model_name.unwrap_or("helium-superfluid").to_string();

    // 1. Build metadata key-value pairs.
    let mut kvs: Vec<(String, GgufValue)> = vec![
        ("general.architecture".into(), GgufValue::String(arch.into())),
        ("general.name".into(), GgufValue::String(name)),
        ("general.alignment".into(), GgufValue::Uint32(GGUF_ALIGNMENT as u32)),
        ("general.file_type".into(), GgufValue::Uint32(quant.file_type_id())),
        (format!("{arch}.context_length"), GgufValue::Uint32(cfg.max_seq_len as u32)),
        (format!("{arch}.embedding_length"), GgufValue::Uint32(cfg.dim as u32)),
        (format!("{arch}.block_count"), GgufValue::Uint32(cfg.n_layers as u32)),
        (format!("{arch}.feed_forward_length"), GgufValue::Uint32(cfg.hidden_dim as u32)),
        (format!("{arch}.attention.head_count"), GgufValue::Uint32(cfg.n_heads as u32)),
        (format!("{arch}.attention.head_count_kv"), GgufValue::Uint32(cfg.n_kv_heads as u32)),
        (format!("{arch}.attention.key_length"), GgufValue::Uint32(cfg.head_dim as u32)),
        (format!("{arch}.attention.value_length"), GgufValue::Uint32(cfg.head_dim as u32)),
        (format!("{arch}.attention.layer_norm_rms_epsilon"), GgufValue::Float32(cfg.rms_norm_eps)),
        (format!("{arch}.rope.freq_base"), GgufValue::Float32(cfg.rope_theta)),
        (format!("{arch}.rope.dimension_count"), GgufValue::Uint32(cfg.head_dim as u32)),
        (format!("{arch}.vocab_size"), GgufValue::Uint32(cfg.vocab_size as u32)),
    ];
    if let Some(ref g) = cfg.gemma {
        if let Some(w) = g.sliding_window {
            kvs.push((format!("{arch}.attention.sliding_window"), GgufValue::Uint32(w as u32)));
        }
        if g.sliding_window_pattern > 0 {
            kvs.push((format!("{arch}.attention.sliding_window_pattern"), GgufValue::Uint32(g.sliding_window_pattern as u32)));
        }
        if let Some(cap) = g.attn_logit_softcapping {
            kvs.push((format!("{arch}.attn_logit_softcapping"), GgufValue::Float32(cap)));
        }
        if let Some(cap) = g.final_logit_softcapping {
            kvs.push((format!("{arch}.final_logit_softcapping"), GgufValue::Float32(cap)));
        }
        if let Some(lt) = g.rope_local_theta {
            kvs.push((format!("{arch}.rope.freq_base_local"), GgufValue::Float32(lt)));
        }
        if let Some(sc) = g.attn_scale {
            if sc > 0.0 {
                kvs.push((format!("{arch}.attention.query_pre_attn_scalar"), GgufValue::Float32(1.0 / (sc * sc))));
            }
        }
    }

    match &cfg.rope_scaling {
        RopeScaling::Default => {}
        RopeScaling::Linear { factor } => {
            kvs.push((format!("{arch}.rope.scaling.type"), GgufValue::String("linear".into())));
            kvs.push((format!("{arch}.rope.scaling.factor"), GgufValue::Float32(*factor as f32)));
        }
        RopeScaling::Llama3 {
            factor,
            low_freq_factor,
            high_freq_factor,
            original_max_position_embeddings,
        } => {
            kvs.push((format!("{arch}.rope.scaling.type"), GgufValue::String("llama3".into())));
            kvs.push((format!("{arch}.rope.scaling.factor"), GgufValue::Float32(*factor as f32)));
            kvs.push((
                format!("{arch}.rope.scaling.original_context_length"),
                GgufValue::Uint32(*original_max_position_embeddings as u32),
            ));
            kvs.push((
                format!("{arch}.rope.scaling.low_freq_factor"),
                GgufValue::Float32(*low_freq_factor as f32),
            ));
            kvs.push((
                format!("{arch}.rope.scaling.high_freq_factor"),
                GgufValue::Float32(*high_freq_factor as f32),
            ));
        }
        RopeScaling::Yarn {
            factor,
            original_max_position_embeddings,
            beta_fast,
            beta_slow,
            attention_factor,
        } => {
            kvs.push((format!("{arch}.rope.scaling.type"), GgufValue::String("yarn".into())));
            kvs.push((format!("{arch}.rope.scaling.factor"), GgufValue::Float32(*factor as f32)));
            kvs.push((
                format!("{arch}.rope.scaling.original_context_length"),
                GgufValue::Uint32(*original_max_position_embeddings as u32),
            ));
            kvs.push((format!("{arch}.rope.scaling.beta_fast"), GgufValue::Float32(*beta_fast as f32)));
            kvs.push((format!("{arch}.rope.scaling.beta_slow"), GgufValue::Float32(*beta_slow as f32)));
            kvs.push((
                format!("{arch}.rope.scaling.attn_factor"),
                GgufValue::Float32(*attention_factor as f32),
            ));
        }
        RopeScaling::Custom { inv_freq } => {
            kvs.push((format!("{arch}.rope.scaling.type"), GgufValue::String("custom".into())));
            kvs.push((
                format!("{arch}.rope.scaling.inv_freq"),
                GgufValue::Float32Array(inv_freq.clone()),
            ));
        }
    }

    if let Some(tok) = tokenizer {
        kvs.push((
            "tokenizer.ggml.model".into(),
            GgufValue::String(if tok.model.is_empty() {
                "gpt2".into()
            } else {
                tok.model.clone()
            }),
        ));
        kvs.push((
            "tokenizer.ggml.tokens".into(),
            GgufValue::StringArray(tok.tokens.clone()),
        ));
        if !tok.scores.is_empty() {
            kvs.push((
                "tokenizer.ggml.scores".into(),
                GgufValue::Float32Array(tok.scores.clone()),
            ));
        }
        if !tok.token_types.is_empty() {
            kvs.push((
                "tokenizer.ggml.token_type".into(),
                GgufValue::Int32Array(tok.token_types.clone()),
            ));
        }
        kvs.push((
            "tokenizer.ggml.bos_token_id".into(),
            GgufValue::Uint32(tok.bos_token_id),
        ));
        kvs.push((
            "tokenizer.ggml.eos_token_id".into(),
            GgufValue::Uint32(tok.eos_token_id),
        ));
        if !tok.merges.is_empty() {
            kvs.push((
                "tokenizer.ggml.merges".into(),
                GgufValue::StringArray(tok.merges.clone()),
            ));
        }
    }

    // 2. Collect all model tensors in standard GGUF naming order.
    let mut tensors: Vec<ExportTensor<'_>> = Vec::new();
    push_tensor(&mut tensors, "token_embd.weight".into(), &model.tok_embeddings, quant, true);

    for (l, blk) in model.layers.iter().enumerate() {
        push_tensor(&mut tensors, format!("blk.{l}.attn_norm.weight"), &blk.attn_norm, quant, false);
        push_tensor(&mut tensors, format!("blk.{l}.attn_q.weight"), &blk.wq, quant, true);
        push_tensor(&mut tensors, format!("blk.{l}.attn_k.weight"), &blk.wk, quant, true);
        push_tensor(&mut tensors, format!("blk.{l}.attn_v.weight"), &blk.wv, quant, true);
        push_tensor(&mut tensors, format!("blk.{l}.attn_output.weight"), &blk.wo, quant, true);
        if let Some(bq) = &blk.bq {
            push_tensor(&mut tensors, format!("blk.{l}.attn_q.bias"), bq, quant, false);
        }
        if let Some(bk) = &blk.bk {
            push_tensor(&mut tensors, format!("blk.{l}.attn_k.bias"), bk, quant, false);
        }
        if let Some(bv) = &blk.bv {
            push_tensor(&mut tensors, format!("blk.{l}.attn_v.bias"), bv, quant, false);
        }
        if let Some(qn) = &blk.q_norm {
            push_tensor(&mut tensors, format!("blk.{l}.attn_q_norm.weight"), qn, quant, false);
        }
        if let Some(kn) = &blk.k_norm {
            push_tensor(&mut tensors, format!("blk.{l}.attn_k_norm.weight"), kn, quant, false);
        }
        if let Some(pan) = &blk.post_attn_norm {
            push_tensor(&mut tensors, format!("blk.{l}.post_attention_norm.weight"), pan, quant, false);
        }
        push_tensor(&mut tensors, format!("blk.{l}.ffn_norm.weight"), &blk.ffn_norm, quant, false);
        push_tensor(&mut tensors, format!("blk.{l}.ffn_gate.weight"), &blk.w_gate, quant, true);
        push_tensor(&mut tensors, format!("blk.{l}.ffn_up.weight"), &blk.w_up, quant, true);
        push_tensor(&mut tensors, format!("blk.{l}.ffn_down.weight"), &blk.w_down, quant, true);
        if let Some(pfn) = &blk.post_ffn_norm {
            push_tensor(&mut tensors, format!("blk.{l}.post_ffw_norm.weight"), pfn, quant, false);
        }
    }

    push_tensor(&mut tensors, "output_norm.weight".into(), &model.norm, quant, false);
    if let Some(head) = &model.lm_head {
        push_tensor(&mut tensors, "output.weight".into(), head, quant, true);
    }

    // 3. Assign 32-byte-aligned offsets within the tensor data section.
    let mut cur_data_offset = 0usize;
    for t in &mut tensors {
        t.offset = cur_data_offset as u64;
        cur_data_offset = align_up(cur_data_offset + t.encoded_bytes, GGUF_ALIGNMENT);
    }

    // 4. Write GGUF v3 file: header + metadata KVs + tensor infos + alignment pad + tensor data.
    let file = File::create(path).map_err(|e| format!("Failed to create {}: {e}", path.display()))?;
    let mut w = BufWriter::new(file);
    let mut written = 0usize;

    w.write_all(&GGUF_MAGIC).map_err(|e| e.to_string())?;
    w.write_all(&GGUF_VERSION.to_le_bytes())
        .map_err(|e| e.to_string())?;
    w.write_all(&(tensors.len() as u64).to_le_bytes())
        .map_err(|e| e.to_string())?;
    w.write_all(&(kvs.len() as u64).to_le_bytes())
        .map_err(|e| e.to_string())?;
    written += 4 + 4 + 8 + 8;

    for (k, v) in &kvs {
        written += write_gguf_kv(&mut w, k, v)?;
    }

    for t in &tensors {
        written += write_gguf_string(&mut w, &t.name)?;
        w.write_all(&(t.gguf_dims.len() as u32).to_le_bytes())
            .map_err(|e| e.to_string())?;
        written += 4;
        for &d in &t.gguf_dims {
            w.write_all(&d.to_le_bytes()).map_err(|e| e.to_string())?;
            written += 8;
        }
        w.write_all(&t.quant.ggml_type_id().to_le_bytes())
            .map_err(|e| e.to_string())?;
        w.write_all(&t.offset.to_le_bytes())
            .map_err(|e| e.to_string())?;
        written += 12;
    }

    // Pad header/info section to GGUF_ALIGNMENT (32 bytes).
    let tensor_data_start = align_up(written, GGUF_ALIGNMENT);
    let hdr_pad = tensor_data_start - written;
    if hdr_pad > 0 {
        let zeros = [0u8; GGUF_ALIGNMENT];
        w.write_all(&zeros[..hdr_pad]).map_err(|e| e.to_string())?;
        written += hdr_pad;
    }
    debug_assert_eq!(written, tensor_data_start);

    // Write each tensor payload followed by alignment padding so every tensor
    // starts on a 32-byte boundary and total file size matches tensor_data_start + cur_data_offset.
    let zeros = [0u8; GGUF_ALIGNMENT];
    for t in &tensors {
        let payload = encode_tensor_bytes(t.data, t.quant);
        debug_assert_eq!(payload.len(), t.encoded_bytes);
        w.write_all(&payload).map_err(|e| e.to_string())?;
        written += payload.len();

        let padded = align_up(payload.len(), GGUF_ALIGNMENT);
        let pad = padded - payload.len();
        if pad > 0 {
            w.write_all(&zeros[..pad]).map_err(|e| e.to_string())?;
            written += pad;
        }
    }

    w.flush().map_err(|e| e.to_string())?;

    Ok(GgufExportReport {
        metadata_kv_count: kvs.len() as u64,
        tensor_count: tensors.len() as u64,
        tensor_data_offset: tensor_data_start as u64,
        total_bytes: written as u64,
    })
}

// ============================================================================
// GGUF v2 / v3 Reader
// ============================================================================

struct CountingReader<R> {
    inner: R,
    bytes_read: usize,
}

impl<R: Read> CountingReader<R> {
    fn new(inner: R) -> Self {
        Self {
            inner,
            bytes_read: 0,
        }
    }

    fn read_exact_bytes(&mut self, buf: &mut [u8]) -> Result<(), String> {
        self.inner
            .read_exact(buf)
            .map_err(|e| format!("Unexpected EOF while reading GGUF: {e}"))?;
        self.bytes_read += buf.len();
        Ok(())
    }

    fn read_u8(&mut self) -> Result<u8, String> {
        let mut b = [0u8; 1];
        self.read_exact_bytes(&mut b)?;
        Ok(b[0])
    }

    fn read_i8(&mut self) -> Result<i8, String> {
        Ok(self.read_u8()? as i8)
    }

    fn read_u16(&mut self) -> Result<u16, String> {
        let mut b = [0u8; 2];
        self.read_exact_bytes(&mut b)?;
        Ok(u16::from_le_bytes(b))
    }

    fn read_i16(&mut self) -> Result<i16, String> {
        let mut b = [0u8; 2];
        self.read_exact_bytes(&mut b)?;
        Ok(i16::from_le_bytes(b))
    }

    fn read_u32(&mut self) -> Result<u32, String> {
        let mut b = [0u8; 4];
        self.read_exact_bytes(&mut b)?;
        Ok(u32::from_le_bytes(b))
    }

    fn read_i32(&mut self) -> Result<i32, String> {
        let mut b = [0u8; 4];
        self.read_exact_bytes(&mut b)?;
        Ok(i32::from_le_bytes(b))
    }

    fn read_u64(&mut self) -> Result<u64, String> {
        let mut b = [0u8; 8];
        self.read_exact_bytes(&mut b)?;
        Ok(u64::from_le_bytes(b))
    }

    fn read_i64(&mut self) -> Result<i64, String> {
        let mut b = [0u8; 8];
        self.read_exact_bytes(&mut b)?;
        Ok(i64::from_le_bytes(b))
    }

    fn read_f32(&mut self) -> Result<f32, String> {
        let mut b = [0u8; 4];
        self.read_exact_bytes(&mut b)?;
        Ok(f32::from_le_bytes(b))
    }

    fn read_f64(&mut self) -> Result<f64, String> {
        let mut b = [0u8; 8];
        self.read_exact_bytes(&mut b)?;
        Ok(f64::from_le_bytes(b))
    }

    fn read_gguf_string(&mut self) -> Result<String, String> {
        let len = self.read_u64()? as usize;
        if len > 256 * 1024 * 1024 {
            return Err(format!("GGUF string length {len} exceeds 256 MB safety limit"));
        }
        let mut buf = vec![0u8; len];
        self.read_exact_bytes(&mut buf)?;
        Ok(String::from_utf8(buf)
            .unwrap_or_else(|e| String::from_utf8_lossy(e.as_bytes()).into_owned()))
    }

    fn read_gguf_value(&mut self, vtype: GgufValueType) -> Result<GgufValue, String> {
        match vtype {
            GgufValueType::Uint8 => Ok(GgufValue::Uint8(self.read_u8()?)),
            GgufValueType::Int8 => Ok(GgufValue::Int8(self.read_i8()?)),
            GgufValueType::Uint16 => Ok(GgufValue::Uint16(self.read_u16()?)),
            GgufValueType::Int16 => Ok(GgufValue::Int16(self.read_i16()?)),
            GgufValueType::Uint32 => Ok(GgufValue::Uint32(self.read_u32()?)),
            GgufValueType::Int32 => Ok(GgufValue::Int32(self.read_i32()?)),
            GgufValueType::Float32 => Ok(GgufValue::Float32(self.read_f32()?)),
            GgufValueType::Bool => Ok(GgufValue::Bool(self.read_u8()? != 0)),
            GgufValueType::String => Ok(GgufValue::String(self.read_gguf_string()?)),
            GgufValueType::Uint64 => Ok(GgufValue::Uint64(self.read_u64()?)),
            GgufValueType::Int64 => Ok(GgufValue::Int64(self.read_i64()?)),
            GgufValueType::Float64 => Ok(GgufValue::Float64(self.read_f64()?)),
            GgufValueType::Array => {
                let elem_type = GgufValueType::from_u32(self.read_u32()?)?;
                let len = self.read_u64()? as usize;
                if len > 16_000_000 {
                    return Err(format!("GGUF array length {len} exceeds 16M safety limit"));
                }
                match elem_type {
                    GgufValueType::String => {
                        let mut out = Vec::with_capacity(len);
                        for _ in 0..len {
                            out.push(self.read_gguf_string()?);
                        }
                        Ok(GgufValue::StringArray(out))
                    }
                    GgufValueType::Int32 => {
                        let mut out = Vec::with_capacity(len);
                        for _ in 0..len {
                            out.push(self.read_i32()?);
                        }
                        Ok(GgufValue::Int32Array(out))
                    }
                    GgufValueType::Float32 => {
                        let mut out = Vec::with_capacity(len);
                        for _ in 0..len {
                            out.push(self.read_f32()?);
                        }
                        Ok(GgufValue::Float32Array(out))
                    }
                    other => {
                        let mut out = Vec::with_capacity(len);
                        for _ in 0..len {
                            out.push(self.read_gguf_value(other)?);
                        }
                        Ok(GgufValue::Array(out))
                    }
                }
            }
        }
    }
}

struct GgufTensorInfo {
    name: String,
    /// GGUF dimensions `[ne0, ne1, ...]` (innermost first).
    gguf_dims: Vec<u64>,
    quant: GgufQuant,
    /// Byte offset relative to the aligned tensor data section start.
    offset: u64,
}

fn parse_gguf_preamble<R: Read>(r: &mut CountingReader<R>) -> Result<(u64, HashMap<String, GgufValue>), String> {
    let mut magic = [0u8; 4];
    r.read_exact_bytes(&mut magic)?;
    if magic != GGUF_MAGIC {
        return Err(format!(
            "Invalid GGUF magic {:?} (expected {:?})",
            magic, GGUF_MAGIC
        ));
    }
    let version = r.read_u32()?;
    if version != 2 && version != 3 {
        return Err(format!(
            "Unsupported GGUF version {version} (supported: 2, 3)"
        ));
    }
    let tensor_count = r.read_u64()?;
    let kv_count = r.read_u64()?;

    let mut meta = HashMap::with_capacity(kv_count as usize);
    for _ in 0..kv_count {
        let key = r.read_gguf_string()?;
        let vtype = GgufValueType::from_u32(r.read_u32()?)?;
        let val = r.read_gguf_value(vtype)?;
        meta.insert(key, val);
    }
    Ok((tensor_count, meta))
}

fn parse_gguf_tensor_infos<R: Read>(
    r: &mut CountingReader<R>,
    tensor_count: u64,
) -> Result<Vec<GgufTensorInfo>, String> {
    let mut infos = Vec::with_capacity(tensor_count as usize);
    for _ in 0..tensor_count {
        let name = r.read_gguf_string()?;
        let ndim = r.read_u32()? as usize;
        if ndim > 8 {
            return Err(format!("GGUF tensor '{name}' has invalid ndim={ndim}"));
        }
        let mut gguf_dims = Vec::with_capacity(ndim);
        for _ in 0..ndim {
            gguf_dims.push(r.read_u64()?);
        }
        let ggml_type = r.read_u32()?;
        let quant = GgufQuant::from_ggml_type_id(ggml_type)
            .map_err(|e| format!("Tensor '{name}': {e}"))?;
        let offset = r.read_u64()?;
        infos.push(GgufTensorInfo {
            name,
            gguf_dims,
            quant,
            offset,
        });
    }
    Ok(infos)
}

fn extract_gguf_rope_scaling<R: Read + Seek>(
    meta: &HashMap<String, GgufValue>,
    arch: &str,
    tensor_map: &HashMap<&str, &GgufTensorInfo>,
    r: &mut R,
    data_start: u64,
    head_dim: usize,
    rope_theta: f32,
) -> Result<RopeScaling, String> {
    let scaling_type = meta
        .get(&format!("{arch}.rope.scaling.type"))
        .and_then(|v| v.as_str());
    match scaling_type {
        Some("linear") => {
            let factor = meta
                .get(&format!("{arch}.rope.scaling.factor"))
                .and_then(|v| v.as_f32())
                .unwrap_or(1.0) as f64;
            return Ok(RopeScaling::Linear { factor });
        }
        Some("llama3") => {
            let factor = meta
                .get(&format!("{arch}.rope.scaling.factor"))
                .and_then(|v| v.as_f32())
                .unwrap_or(8.0) as f64;
            let low_freq_factor = meta
                .get(&format!("{arch}.rope.scaling.low_freq_factor"))
                .and_then(|v| v.as_f32())
                .unwrap_or(1.0) as f64;
            let high_freq_factor = meta
                .get(&format!("{arch}.rope.scaling.high_freq_factor"))
                .and_then(|v| v.as_f32())
                .unwrap_or(4.0) as f64;
            let orig = meta
                .get(&format!("{arch}.rope.scaling.original_context_length"))
                .and_then(|v| v.as_usize())
                .unwrap_or(8192);
            return Ok(RopeScaling::Llama3 {
                factor,
                low_freq_factor,
                high_freq_factor,
                original_max_position_embeddings: orig,
            });
        }
        Some("yarn") => {
            let factor = meta
                .get(&format!("{arch}.rope.scaling.factor"))
                .and_then(|v| v.as_f32())
                .unwrap_or(1.0) as f64;
            let orig = meta
                .get(&format!("{arch}.rope.scaling.original_context_length"))
                .and_then(|v| v.as_usize())
                .unwrap_or(8192);
            let beta_fast = meta
                .get(&format!("{arch}.rope.scaling.beta_fast"))
                .and_then(|v| v.as_f32())
                .unwrap_or(32.0) as f64;
            let beta_slow = meta
                .get(&format!("{arch}.rope.scaling.beta_slow"))
                .and_then(|v| v.as_f32())
                .unwrap_or(1.0) as f64;
            let attention_factor = meta
                .get(&format!("{arch}.rope.scaling.attn_factor"))
                .and_then(|v| v.as_f32())
                .map(|x| x as f64)
                .unwrap_or_else(|| if factor <= 1.0 { 1.0 } else { 0.1 * factor.ln() + 1.0 });
            return Ok(RopeScaling::Yarn {
                factor,
                original_max_position_embeddings: orig,
                beta_fast,
                beta_slow,
                attention_factor,
            });
        }
        Some("custom") => {
            if let Some(GgufValue::Float32Array(v)) = meta.get(&format!("{arch}.rope.scaling.inv_freq")) {
                if v.len() == head_dim / 2 {
                    return Ok(RopeScaling::Custom { inv_freq: v.clone() });
                }
            }
        }
        _ => {}
    }
    // External llama.cpp Llama-3.1 GGUFs store per-dim frequency divisors in `rope_freqs.weight` (`[head_dim/2]`).
    if tensor_map.contains_key("rope_freqs.weight") {
        let half = head_dim / 2;
        let factors = read_gguf_tensor(r, data_start, tensor_map, "rope_freqs.weight", &[half])?;
        let base = rope_theta as f64;
        let inv_freq: Vec<f32> = (0..half)
            .map(|i| {
                let base_inv = 1.0 / base.powf((2 * i) as f64 / head_dim as f64);
                let f = (factors.data[i] as f64).max(1e-12);
                (base_inv / f) as f32
            })
            .collect();
        return Ok(RopeScaling::Custom { inv_freq });
    }
    Ok(RopeScaling::Default)
}

fn extract_gguf_tokenizer(meta: &HashMap<String, GgufValue>) -> Option<GgufTokenizer> {
    let tokens = meta.get("tokenizer.ggml.tokens")?.as_string_array()?;
    if tokens.is_empty() {
        return None;
    }
    let model = meta
        .get("tokenizer.ggml.model")
        .and_then(|v| v.as_str())
        .unwrap_or("gpt2")
        .to_string();
    let scores = meta
        .get("tokenizer.ggml.scores")
        .and_then(|v| v.as_f32_array())
        .map(|s| s.to_vec())
        .unwrap_or_default();
    let token_types = meta
        .get("tokenizer.ggml.token_type")
        .and_then(|v| v.as_i32_array())
        .map(|s| s.to_vec())
        .unwrap_or_default();
    let merges = meta
        .get("tokenizer.ggml.merges")
        .and_then(|v| v.as_string_array())
        .map(|s| s.to_vec())
        .unwrap_or_default();
    let bos_token_id = meta
        .get("tokenizer.ggml.bos_token_id")
        .and_then(|v| v.as_u32())
        .unwrap_or(1);
    let eos_token_id = meta
        .get("tokenizer.ggml.eos_token_id")
        .and_then(|v| v.as_u32())
        .unwrap_or(2);
    Some(GgufTokenizer {
        model,
        tokens: tokens.to_vec(),
        scores,
        token_types,
        merges,
        bos_token_id,
        eos_token_id,
    })
}

fn decode_tensor_bytes(bytes: &[u8], quant: GgufQuant, numel: usize) -> Result<Vec<f32>, String> {
    match quant {
        GgufQuant::F32 => {
            if bytes.len() != numel * 4 {
                return Err(format!(
                    "F32 tensor byte length mismatch: expected {}, got {}",
                    numel * 4,
                    bytes.len()
                ));
            }
            let mut out = Vec::with_capacity(numel);
            for chunk in bytes.chunks_exact(4) {
                out.push(f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
            }
            Ok(out)
        }
        GgufQuant::F16 => {
            if bytes.len() != numel * 2 {
                return Err(format!(
                    "F16 tensor byte length mismatch: expected {}, got {}",
                    numel * 2,
                    bytes.len()
                ));
            }
            let mut out = Vec::with_capacity(numel);
            for chunk in bytes.chunks_exact(2) {
                out.push(f16_to_f32(u16::from_le_bytes([chunk[0], chunk[1]])));
            }
            Ok(out)
        }
        GgufQuant::BF16 => {
            if bytes.len() != numel * 2 {
                return Err(format!(
                    "BF16 tensor byte length mismatch: expected {}, got {}",
                    numel * 2,
                    bytes.len()
                ));
            }
            let mut out = Vec::with_capacity(numel);
            for chunk in bytes.chunks_exact(2) {
                out.push(bf16_to_f32(u16::from_le_bytes([chunk[0], chunk[1]])));
            }
            Ok(out)
        }
        GgufQuant::Q8_0 => {
            if numel % QK_BLOCK_SIZE != 0 {
                return Err(format!(
                    "Q8_0 tensor numel {numel} is not a multiple of {QK_BLOCK_SIZE}"
                ));
            }
            let expected = (numel / QK_BLOCK_SIZE) * 34;
            if bytes.len() != expected {
                return Err(format!(
                    "Q8_0 tensor byte length mismatch: expected {expected}, got {}",
                    bytes.len()
                ));
            }
            Ok(dequantize_q8_0_bytes(bytes))
        }
        GgufQuant::Q4_0 => {
            if numel % QK_BLOCK_SIZE != 0 {
                return Err(format!(
                    "Q4_0 tensor numel {numel} is not a multiple of {QK_BLOCK_SIZE}"
                ));
            }
            let expected = (numel / QK_BLOCK_SIZE) * 18;
            if bytes.len() != expected {
                return Err(format!(
                    "Q4_0 tensor byte length mismatch: expected {expected}, got {}",
                    bytes.len()
                ));
            }
            Ok(dequantize_q4_0_bytes(bytes))
        }
        GgufQuant::Q4_1 => {
            if numel % QK_BLOCK_SIZE != 0 {
                return Err(format!(
                    "Q4_1 tensor numel {numel} is not a multiple of {QK_BLOCK_SIZE}"
                ));
            }
            let expected = (numel / QK_BLOCK_SIZE) * 20;
            if bytes.len() != expected {
                return Err(format!(
                    "Q4_1 tensor byte length mismatch: expected {expected}, got {}",
                    bytes.len()
                ));
            }
            Ok(dequantize_q4_1_bytes(bytes))
        }
        GgufQuant::Q5_0 => {
            if numel % QK_BLOCK_SIZE != 0 {
                return Err(format!(
                    "Q5_0 tensor numel {numel} is not a multiple of {QK_BLOCK_SIZE}"
                ));
            }
            let expected = (numel / QK_BLOCK_SIZE) * 22;
            if bytes.len() != expected {
                return Err(format!(
                    "Q5_0 tensor byte length mismatch: expected {expected}, got {}",
                    bytes.len()
                ));
            }
            Ok(dequantize_q5_0_bytes(bytes))
        }
        GgufQuant::Q5_1 => {
            if numel % QK_BLOCK_SIZE != 0 {
                return Err(format!(
                    "Q5_1 tensor numel {numel} is not a multiple of {QK_BLOCK_SIZE}"
                ));
            }
            let expected = (numel / QK_BLOCK_SIZE) * 24;
            if bytes.len() != expected {
                return Err(format!(
                    "Q5_1 tensor byte length mismatch: expected {expected}, got {}",
                    bytes.len()
                ));
            }
            Ok(dequantize_q5_1_bytes(bytes))
        }
        GgufQuant::Q4K => {
            if numel % QK_K_BLOCK_SIZE != 0 {
                return Err(format!(
                    "Q4_K tensor numel {numel} is not a multiple of {QK_K_BLOCK_SIZE}"
                ));
            }
            let expected = (numel / QK_K_BLOCK_SIZE) * Q4_K_BLOCK_BYTES;
            if bytes.len() != expected {
                return Err(format!(
                    "Q4_K tensor byte length mismatch: expected {expected}, got {}",
                    bytes.len()
                ));
            }
            Ok(dequantize_q4_k_bytes(bytes))
        }
        GgufQuant::Q5K => {
            if numel % QK_K_BLOCK_SIZE != 0 {
                return Err(format!(
                    "Q5_K tensor numel {numel} is not a multiple of {QK_K_BLOCK_SIZE}"
                ));
            }
            let expected = (numel / QK_K_BLOCK_SIZE) * Q5_K_BLOCK_BYTES;
            if bytes.len() != expected {
                return Err(format!(
                    "Q5_K tensor byte length mismatch: expected {expected}, got {}",
                    bytes.len()
                ));
            }
            Ok(dequantize_q5_k_bytes(bytes))
        }
        GgufQuant::Q6K => {
            if numel % QK_K_BLOCK_SIZE != 0 {
                return Err(format!(
                    "Q6_K tensor numel {numel} is not a multiple of {QK_K_BLOCK_SIZE}"
                ));
            }
            let expected = (numel / QK_K_BLOCK_SIZE) * Q6_K_BLOCK_BYTES;
            if bytes.len() != expected {
                return Err(format!(
                    "Q6_K tensor byte length mismatch: expected {expected}, got {}",
                    bytes.len()
                ));
            }
            Ok(dequantize_q6_k_bytes(bytes))
        }
    }
}

fn read_gguf_tensor<R: Read + Seek>(
    reader: &mut R,
    data_start: u64,
    tensor_map: &HashMap<&str, &GgufTensorInfo>,
    name: &str,
    expected_shape: &[usize],
) -> Result<Tensor, String> {
    let info = tensor_map
        .get(name)
        .ok_or_else(|| format!("Missing required GGUF tensor '{name}'"))?;
    let shape: Vec<usize> = info.gguf_dims.iter().rev().map(|&d| d as usize).collect();
    if shape != expected_shape {
        return Err(format!(
            "GGUF tensor '{name}' shape mismatch: expected {:?}, got {:?}",
            expected_shape, shape
        ));
    }
    let numel: usize = shape.iter().product();
    let blk = info.quant.block_size();
    if blk > 1 && numel % blk != 0 {
        return Err(format!(
            "GGUF tensor '{name}' ({}) numel {numel} is not divisible by {blk}",
            info.quant.as_str()
        ));
    }
    let byte_len = encoded_byte_len(numel, info.quant);
    let abs_offset = data_start
        .checked_add(info.offset)
        .ok_or_else(|| format!("GGUF tensor '{name}' offset overflow"))?;
    reader
        .seek(SeekFrom::Start(abs_offset))
        .map_err(|e| format!("Failed to seek to GGUF tensor '{name}' at {abs_offset}: {e}"))?;
    let mut raw = vec![0u8; byte_len];
    reader
        .read_exact(&mut raw)
        .map_err(|e| format!("Failed to read GGUF tensor '{name}' ({byte_len} bytes): {e}"))?;
    let data = decode_tensor_bytes(&raw, info.quant, numel)
        .map_err(|e| format!("Failed to decode GGUF tensor '{name}': {e}"))?;
    Ok(Tensor { data, shape })
}

/// Read only the embedded `tokenizer.ggml.*` metadata from a GGUF v2/v3 file without loading tensors.
pub fn load_gguf_tokenizer(path: &Path) -> Result<Option<GgufTokenizer>, String> {
    let file = File::open(path).map_err(|e| format!("Failed to open {}: {e}", path.display()))?;
    let mut reader = CountingReader::new(BufReader::new(file));
    let (_tensor_count, meta) = parse_gguf_preamble(&mut reader)?;
    Ok(extract_gguf_tokenizer(&meta))
}

/// Inspect a GGUF v2/v3 file header and return `true` if any tensor uses a block-quantized
/// format (`Q4_K`, `Q5_K`, `Q6_K`, `Q4_0`, `Q4_1`, `Q5_0`, `Q5_1`, `Q8_0`).
pub fn gguf_is_quantized(path: &Path) -> Result<bool, String> {
    let file = File::open(path).map_err(|e| format!("Failed to open {}: {e}", path.display()))?;
    let mut reader = CountingReader::new(BufReader::new(file));
    let (tensor_count, _meta) = parse_gguf_preamble(&mut reader)?;
    let infos = parse_gguf_tensor_infos(&mut reader, tensor_count)?;
    Ok(infos.iter().any(|t| t.quant.is_block_quantized()))
}

/// Inspect a GGUF v2/v3 file header and return `true` if any tensor uses a compact format
/// natively accelerated by `QuantizedTransformer` / `CudaDenseRunner` (block-quantized, `BF16`, or `F16`).
pub fn gguf_is_compact(path: &Path) -> Result<bool, String> {
    let file = File::open(path).map_err(|e| format!("Failed to open {}: {e}", path.display()))?;
    let mut reader = CountingReader::new(BufReader::new(file));
    let (tensor_count, _meta) = parse_gguf_preamble(&mut reader)?;
    let infos = parse_gguf_tensor_infos(&mut reader, tensor_count)?;
    Ok(infos.iter().any(|t| {
        t.quant.is_block_quantized() || matches!(t.quant, GgufQuant::BF16 | GgufQuant::F16)
    }))
}

/// Load a `Transformer` (and optional embedded `GgufTokenizer`) from a GGUF v2/v3 file.
///
/// Supports `F32`, `F16`, `BF16`, `Q8_0`, `Q4_0`, and `Q4_K` tensors and Llama / Qwen2 / Qwen3 / Mistral
/// (plus Gemma) dense architectures.
pub fn load_gguf(path: &Path) -> Result<(Transformer, Option<GgufTokenizer>), String> {
    let file = File::open(path).map_err(|e| format!("Failed to open {}: {e}", path.display()))?;
    let mut reader = CountingReader::new(BufReader::new(file));
    let (tensor_count, meta) = parse_gguf_preamble(&mut reader)?;
    let tensor_infos = parse_gguf_tensor_infos(&mut reader, tensor_count)?;
    let header_end = reader.bytes_read;

    let alignment = meta
        .get("general.alignment")
        .and_then(|v| v.as_usize())
        .unwrap_or(GGUF_ALIGNMENT)
        .max(1);
    let data_start = align_up(header_end, alignment) as u64;

    let tensor_map: HashMap<&str, &GgufTensorInfo> = tensor_infos
        .iter()
        .map(|info| (info.name.as_str(), info))
        .collect();

    let arch = meta
        .get("general.architecture")
        .and_then(|v| v.as_str())
        .unwrap_or("llama");

    let req_usize = |suffix: &str| -> Result<usize, String> {
        let key = format!("{arch}.{suffix}");
        meta.get(&key)
            .and_then(|v| v.as_usize())
            .ok_or_else(|| format!("Missing required GGUF metadata key '{key}'"))
    };

    let dim = req_usize("embedding_length")?;
    let n_layers = req_usize("block_count")?;
    let hidden_dim = req_usize("feed_forward_length")?;
    let n_heads = req_usize("attention.head_count")?;
    if n_heads == 0 {
        return Err(format!("Invalid GGUF {arch}.attention.head_count = 0"));
    }
    let n_kv_heads = meta
        .get(&format!("{arch}.attention.head_count_kv"))
        .and_then(|v| v.as_usize())
        .unwrap_or(n_heads);
    let head_dim = meta
        .get(&format!("{arch}.attention.key_length"))
        .and_then(|v| v.as_usize())
        .or_else(|| {
            tensor_map
                .get("blk.0.attn_q.weight")
                .and_then(|info| (info.gguf_dims.len() == 2).then(|| info.gguf_dims[1] as usize / n_heads))
        })
        .unwrap_or(dim / n_heads);
    if head_dim == 0 {
        return Err(format!(
            "Invalid GGUF head_dim=0 (dim={dim}, n_heads={n_heads})"
        ));
    }
    let max_seq_len = meta
        .get(&format!("{arch}.context_length"))
        .and_then(|v| v.as_usize())
        .unwrap_or(2048);
    let rms_norm_eps = meta
        .get(&format!("{arch}.attention.layer_norm_rms_epsilon"))
        .and_then(|v| v.as_f32())
        .unwrap_or(1e-5);
    let rope_theta = meta
        .get(&format!("{arch}.rope.freq_base"))
        .and_then(|v| v.as_f32())
        .unwrap_or(10_000.0);

    let mut r = reader.inner;
    let rope_scaling = extract_gguf_rope_scaling(
        &meta,
        arch,
        &tensor_map,
        &mut r,
        data_start,
        head_dim,
        rope_theta,
    )?;

    let tokenizer = extract_gguf_tokenizer(&meta);

    let vocab_size = tensor_map
        .get("token_embd.weight")
        .and_then(|info| (info.gguf_dims.len() == 2).then(|| info.gguf_dims[1] as usize))
        .or_else(|| meta.get(&format!("{arch}.vocab_size")).and_then(|v| v.as_usize()))
        .or_else(|| tokenizer.as_ref().map(|t| t.tokens.len()))
        .ok_or_else(|| {
            "Could not determine vocab_size from GGUF metadata or token_embd.weight".to_string()
        })?;

    let qk_norm = tensor_map.contains_key("blk.0.attn_q_norm.weight");
    let qkv_bias = tensor_map.contains_key("blk.0.attn_q.bias");
    let tie_word_embeddings = !tensor_map.contains_key("output.weight");
    let is_gemma = arch.starts_with("gemma");
    let has_post_norms = tensor_map.contains_key("blk.0.post_attention_norm.weight")
        && tensor_map.contains_key("blk.0.post_ffw_norm.weight");
    let gemma = if has_post_norms || arch == "gemma2" || arch == "gemma3" {
        let sw = meta
            .get(&format!("{arch}.attention.sliding_window"))
            .and_then(|v| v.as_usize())
            .filter(|&w| w > 0);
        let sw_pat = meta
            .get(&format!("{arch}.attention.sliding_window_pattern"))
            .and_then(|v| v.as_usize())
            .unwrap_or(if arch == "gemma2" { 2 } else if arch == "gemma3" { 6 } else { 0 });
        let attn_cap = meta
            .get(&format!("{arch}.attn_logit_softcapping"))
            .and_then(|v| v.as_f32())
            .filter(|&v| v > 0.0);
        let final_cap = meta
            .get(&format!("{arch}.final_logit_softcapping"))
            .and_then(|v| v.as_f32())
            .filter(|&v| v > 0.0);
        let rope_local = meta
            .get(&format!("{arch}.rope.freq_base_local"))
            .and_then(|v| v.as_f32())
            .or_else(|| if arch == "gemma3" { Some(10_000.0) } else { None });
        let attn_scale = meta
            .get(&format!("{arch}.attention.query_pre_attn_scalar"))
            .and_then(|v| v.as_f32())
            .filter(|&v| v > 0.0)
            .map(|v| 1.0 / v.sqrt());
        Some(GemmaExtraConfig {
            post_norms: has_post_norms,
            attn_scale,
            attn_logit_softcapping: attn_cap,
            final_logit_softcapping: final_cap,
            sliding_window: sw,
            sliding_window_pattern: sw_pat,
            rope_local_theta: rope_local,
            norm_add_one: true,
        })
    } else {
        None
    };

    let config = ModelConfig {
        vocab_size,
        dim,
        hidden_dim,
        n_layers,
        n_heads,
        n_kv_heads,
        head_dim,
        max_seq_len,
        rope_theta,
        rope_scaling,
        rms_norm_eps,
        qk_norm,
        tie_word_embeddings,
        n_experts: 1,
        n_experts_per_tok: 1,
        qkv_bias,
        act_fn: if is_gemma { ActFn::GeluTanh } else { ActFn::Silu },
        embed_scale: is_gemma,
        gemma,
    };

    let q_dim = n_heads * head_dim;
    let kv_dim = n_kv_heads * head_dim;

    let tok_embeddings = read_gguf_tensor(
        &mut r,
        data_start,
        &tensor_map,
        "token_embd.weight",
        &[vocab_size, dim],
    )?;

    let mut layers = Vec::with_capacity(n_layers);
    for l in 0..n_layers {
        let attn_norm = read_gguf_tensor(
            &mut r,
            data_start,
            &tensor_map,
            &format!("blk.{l}.attn_norm.weight"),
            &[dim],
        )?;
        let wq = read_gguf_tensor(
            &mut r,
            data_start,
            &tensor_map,
            &format!("blk.{l}.attn_q.weight"),
            &[q_dim, dim],
        )?;
        let wk = read_gguf_tensor(
            &mut r,
            data_start,
            &tensor_map,
            &format!("blk.{l}.attn_k.weight"),
            &[kv_dim, dim],
        )?;
        let wv = read_gguf_tensor(
            &mut r,
            data_start,
            &tensor_map,
            &format!("blk.{l}.attn_v.weight"),
            &[kv_dim, dim],
        )?;
        let wo = read_gguf_tensor(
            &mut r,
            data_start,
            &tensor_map,
            &format!("blk.{l}.attn_output.weight"),
            &[dim, q_dim],
        )?;

        let (bq, bk, bv) = if qkv_bias {
            (
                Some(read_gguf_tensor(
                    &mut r,
                    data_start,
                    &tensor_map,
                    &format!("blk.{l}.attn_q.bias"),
                    &[q_dim],
                )?),
                Some(read_gguf_tensor(
                    &mut r,
                    data_start,
                    &tensor_map,
                    &format!("blk.{l}.attn_k.bias"),
                    &[kv_dim],
                )?),
                Some(read_gguf_tensor(
                    &mut r,
                    data_start,
                    &tensor_map,
                    &format!("blk.{l}.attn_v.bias"),
                    &[kv_dim],
                )?),
            )
        } else {
            (None, None, None)
        };

        let (q_norm, k_norm) = if qk_norm {
            (
                Some(read_gguf_tensor(
                    &mut r,
                    data_start,
                    &tensor_map,
                    &format!("blk.{l}.attn_q_norm.weight"),
                    &[head_dim],
                )?),
                Some(read_gguf_tensor(
                    &mut r,
                    data_start,
                    &tensor_map,
                    &format!("blk.{l}.attn_k_norm.weight"),
                    &[head_dim],
                )?),
            )
        } else {
            (None, None)
        };

        let post_attn_norm = if has_post_norms {
            Some(read_gguf_tensor(
                &mut r,
                data_start,
                &tensor_map,
                &format!("blk.{l}.post_attention_norm.weight"),
                &[dim],
            )?)
        } else {
            None
        };
        let ffn_norm = read_gguf_tensor(
            &mut r,
            data_start,
            &tensor_map,
            &format!("blk.{l}.ffn_norm.weight"),
            &[dim],
        )?;
        let w_gate = read_gguf_tensor(
            &mut r,
            data_start,
            &tensor_map,
            &format!("blk.{l}.ffn_gate.weight"),
            &[hidden_dim, dim],
        )?;
        let w_up = read_gguf_tensor(
            &mut r,
            data_start,
            &tensor_map,
            &format!("blk.{l}.ffn_up.weight"),
            &[hidden_dim, dim],
        )?;
        let w_down = read_gguf_tensor(
            &mut r,
            data_start,
            &tensor_map,
            &format!("blk.{l}.ffn_down.weight"),
            &[dim, hidden_dim],
        )?;
        let post_ffn_norm = if has_post_norms {
            Some(read_gguf_tensor(
                &mut r,
                data_start,
                &tensor_map,
                &format!("blk.{l}.post_ffw_norm.weight"),
                &[dim],
            )?)
        } else {
            None
        };

        layers.push(BlockWeights {
            attn_norm,
            wq,
            wk,
            wv,
            wo,
            bq,
            bk,
            bv,
            q_norm,
            k_norm,
            post_attn_norm,
            ffn_norm,
            w_gate,
            w_up,
            w_down,
            post_ffn_norm,
            moe: None,
        });
    }

    let norm = read_gguf_tensor(
        &mut r,
        data_start,
        &tensor_map,
        "output_norm.weight",
        &[dim],
    )?;
    let lm_head = if tie_word_embeddings {
        None
    } else {
        Some(read_gguf_tensor(
            &mut r,
            data_start,
            &tensor_map,
            "output.weight",
            &[vocab_size, dim],
        )?)
    };

    Ok((
        Transformer {
            config,
            tok_embeddings,
            layers,
            norm,
            lm_head,
        },
        tokenizer,
    ))
}

fn read_gguf_raw_tensor<R: Read + Seek>(
    reader: &mut R,
    data_start: u64,
    tensor_map: &HashMap<&str, &GgufTensorInfo>,
    name: &str,
    expected_shape: &[usize],
) -> Result<(Vec<u8>, GgufQuant), String> {
    let info = tensor_map
        .get(name)
        .ok_or_else(|| format!("Missing required GGUF tensor '{name}'"))?;
    let shape: Vec<usize> = info.gguf_dims.iter().rev().map(|&d| d as usize).collect();
    if shape != expected_shape {
        return Err(format!(
            "GGUF tensor '{name}' shape mismatch: expected {:?}, got {:?}",
            expected_shape, shape
        ));
    }
    let numel: usize = shape.iter().product();
    let blk = info.quant.block_size();
    if blk > 1 && numel % blk != 0 {
        return Err(format!(
            "GGUF tensor '{name}' ({}) numel {numel} is not divisible by {blk}",
            info.quant.as_str()
        ));
    }
    let byte_len = encoded_byte_len(numel, info.quant);
    let abs_offset = data_start
        .checked_add(info.offset)
        .ok_or_else(|| format!("GGUF tensor '{name}' offset overflow"))?;
    reader
        .seek(SeekFrom::Start(abs_offset))
        .map_err(|e| format!("Failed to seek to GGUF tensor '{name}' at {abs_offset}: {e}"))?;
    let mut raw = vec![0u8; byte_len];
    reader
        .read_exact(&mut raw)
        .map_err(|e| format!("Failed to read GGUF tensor '{name}' ({byte_len} bytes): {e}"))?;
    Ok((raw, info.quant))
}

fn read_gguf_quant_linear<R: Read + Seek>(
    reader: &mut R,
    data_start: u64,
    tensor_map: &HashMap<&str, &GgufTensorInfo>,
    name: &str,
    out_dim: usize,
    in_dim: usize,
) -> Result<QuantLinear, String> {
    let (raw, quant) = read_gguf_raw_tensor(reader, data_start, tensor_map, name, &[out_dim, in_dim])?;
    match quant {
        GgufQuant::Q4K if in_dim % QK_K_BLOCK_SIZE == 0 => {
            Ok(QuantLinear::Q4K(Q4KLinear::from_raw_blocks(raw, out_dim, in_dim)?))
        }
        GgufQuant::Q6K if in_dim % QK_K_BLOCK_SIZE == 0 => {
            Ok(QuantLinear::Q6K(Q6KLinear::from_raw_blocks(raw, out_dim, in_dim)?))
        }
        GgufQuant::Q4_0 if in_dim % QK_BLOCK_SIZE == 0 => {
            let n_blocks = (out_dim * in_dim) / QK_BLOCK_SIZE;
            let mut packed = Vec::with_capacity(n_blocks * 16);
            let mut scales = Vec::with_capacity(n_blocks);
            for block in raw.chunks_exact(18) {
                scales.push(f16_to_f32(u16::from_le_bytes([block[0], block[1]])));
                packed.extend_from_slice(&block[2..18]);
            }
            Ok(QuantLinear::Q4(Q4Linear {
                packed,
                scales,
                out_dim,
                in_dim,
            }))
        }
        GgufQuant::Q8_0 if in_dim % QK_BLOCK_SIZE == 0 => {
            let n_blocks = (out_dim * in_dim) / QK_BLOCK_SIZE;
            let mut q = Vec::with_capacity(out_dim * in_dim);
            let mut scales = Vec::with_capacity(n_blocks);
            for block in raw.chunks_exact(34) {
                scales.push(f16_to_f32(u16::from_le_bytes([block[0], block[1]])));
                for &b in &block[2..34] {
                    q.push(b as i8);
                }
            }
            Ok(QuantLinear::Q8(Q8Linear {
                q,
                scales,
                out_dim,
                in_dim,
            }))
        }
        GgufQuant::Q5K | GgufQuant::Q5_0 | GgufQuant::Q5_1 | GgufQuant::Q4_1
            if in_dim % QK_BLOCK_SIZE == 0 =>
        {
            let data = decode_tensor_bytes(&raw, quant, out_dim * in_dim)
                .map_err(|e| format!("Failed to decode GGUF tensor '{name}': {e}"))?;
            let t = Tensor {
                data,
                shape: vec![out_dim, in_dim],
            };
            Ok(QuantLinear::Q8(Q8Linear::from_tensor(&t)))
        }
        GgufQuant::BF16 => {
            let mut data = Vec::with_capacity(out_dim * in_dim);
            for chunk in raw.chunks_exact(2) {
                data.push(u16::from_le_bytes([chunk[0], chunk[1]]));
            }
            Ok(QuantLinear::BF16(crate::quantized::Bf16Linear {
                data,
                out_dim,
                in_dim,
            }))
        }
        GgufQuant::F16 => {
            let mut data = Vec::with_capacity(out_dim * in_dim);
            for chunk in raw.chunks_exact(2) {
                let f = f16_to_f32(u16::from_le_bytes([chunk[0], chunk[1]]));
                data.push(crate::quantized::Bf16Linear::f32_to_bf16(f));
            }
            Ok(QuantLinear::BF16(crate::quantized::Bf16Linear {
                data,
                out_dim,
                in_dim,
            }))
        }
        other => {
            let data = decode_tensor_bytes(&raw, other, out_dim * in_dim)
                .map_err(|e| format!("Failed to decode GGUF tensor '{name}': {e}"))?;
            Ok(QuantLinear::F32(F32Linear {
                data,
                out_dim,
                in_dim,
            }))
        }
    }
}

/// Load a GGUF v2/v3 file directly into a [`QuantizedTransformer`] without expanding quantized
/// 2D projections to FP32.
///
/// Preserves raw `Q4_K` (type 12, 144 bytes / 256 weights) super-blocks directly in [`Q4KLinear`],
/// as well as `Q4_0` and `Q8_0` blocks, falling back to FP32 only for unquantized tensors.
pub fn load_gguf_quantized(
    path: &Path,
) -> Result<(QuantizedTransformer, Option<GgufTokenizer>), String> {
    let file = File::open(path).map_err(|e| format!("Failed to open {}: {e}", path.display()))?;
    let mut reader = CountingReader::new(BufReader::new(file));
    let (tensor_count, meta) = parse_gguf_preamble(&mut reader)?;
    let tensor_infos = parse_gguf_tensor_infos(&mut reader, tensor_count)?;
    let header_end = reader.bytes_read;

    let alignment = meta
        .get("general.alignment")
        .and_then(|v| v.as_usize())
        .unwrap_or(GGUF_ALIGNMENT)
        .max(1);
    let data_start = align_up(header_end, alignment) as u64;

    let tensor_map: HashMap<&str, &GgufTensorInfo> = tensor_infos
        .iter()
        .map(|info| (info.name.as_str(), info))
        .collect();

    let arch = meta
        .get("general.architecture")
        .and_then(|v| v.as_str())
        .unwrap_or("llama");

    let req_usize = |suffix: &str| -> Result<usize, String> {
        let key = format!("{arch}.{suffix}");
        meta.get(&key)
            .and_then(|v| v.as_usize())
            .ok_or_else(|| format!("Missing required GGUF metadata key '{key}'"))
    };

    let dim = req_usize("embedding_length")?;
    let n_layers = req_usize("block_count")?;
    let hidden_dim = req_usize("feed_forward_length")?;
    let n_heads = req_usize("attention.head_count")?;
    if n_heads == 0 {
        return Err(format!("Invalid GGUF {arch}.attention.head_count = 0"));
    }
    let n_kv_heads = meta
        .get(&format!("{arch}.attention.head_count_kv"))
        .and_then(|v| v.as_usize())
        .unwrap_or(n_heads);
    let head_dim = meta
        .get(&format!("{arch}.attention.key_length"))
        .and_then(|v| v.as_usize())
        .or_else(|| {
            tensor_map
                .get("blk.0.attn_q.weight")
                .and_then(|info| (info.gguf_dims.len() == 2).then(|| info.gguf_dims[1] as usize / n_heads))
        })
        .unwrap_or(dim / n_heads);
    if head_dim == 0 {
        return Err(format!(
            "Invalid GGUF head_dim=0 (dim={dim}, n_heads={n_heads})"
        ));
    }
    let max_seq_len = meta
        .get(&format!("{arch}.context_length"))
        .and_then(|v| v.as_usize())
        .unwrap_or(2048);
    let rms_norm_eps = meta
        .get(&format!("{arch}.attention.layer_norm_rms_epsilon"))
        .and_then(|v| v.as_f32())
        .unwrap_or(1e-5);
    let rope_theta = meta
        .get(&format!("{arch}.rope.freq_base"))
        .and_then(|v| v.as_f32())
        .unwrap_or(10_000.0);

    let mut r = reader.inner;
    let rope_scaling = extract_gguf_rope_scaling(
        &meta,
        arch,
        &tensor_map,
        &mut r,
        data_start,
        head_dim,
        rope_theta,
    )?;

    let tokenizer = extract_gguf_tokenizer(&meta);

    let vocab_size = tensor_map
        .get("token_embd.weight")
        .and_then(|info| (info.gguf_dims.len() == 2).then(|| info.gguf_dims[1] as usize))
        .or_else(|| meta.get(&format!("{arch}.vocab_size")).and_then(|v| v.as_usize()))
        .or_else(|| tokenizer.as_ref().map(|t| t.tokens.len()))
        .ok_or_else(|| {
            "Could not determine vocab_size from GGUF metadata or token_embd.weight".to_string()
        })?;

    let qk_norm = tensor_map.contains_key("blk.0.attn_q_norm.weight");
    let qkv_bias = tensor_map.contains_key("blk.0.attn_q.bias");
    let tie_word_embeddings = !tensor_map.contains_key("output.weight");
    let is_gemma = arch.starts_with("gemma");
    let has_post_norms = tensor_map.contains_key("blk.0.post_attention_norm.weight")
        && tensor_map.contains_key("blk.0.post_ffw_norm.weight");
    let gemma = if has_post_norms || arch == "gemma2" || arch == "gemma3" {
        let sw = meta
            .get(&format!("{arch}.attention.sliding_window"))
            .and_then(|v| v.as_usize())
            .filter(|&w| w > 0);
        let sw_pat = meta
            .get(&format!("{arch}.attention.sliding_window_pattern"))
            .and_then(|v| v.as_usize())
            .unwrap_or(if arch == "gemma2" { 2 } else if arch == "gemma3" { 6 } else { 0 });
        let attn_cap = meta
            .get(&format!("{arch}.attn_logit_softcapping"))
            .and_then(|v| v.as_f32())
            .filter(|&v| v > 0.0);
        let final_cap = meta
            .get(&format!("{arch}.final_logit_softcapping"))
            .and_then(|v| v.as_f32())
            .filter(|&v| v > 0.0);
        let rope_local = meta
            .get(&format!("{arch}.rope.freq_base_local"))
            .and_then(|v| v.as_f32())
            .or_else(|| if arch == "gemma3" { Some(10_000.0) } else { None });
        let attn_scale = meta
            .get(&format!("{arch}.attention.query_pre_attn_scalar"))
            .and_then(|v| v.as_f32())
            .filter(|&v| v > 0.0)
            .map(|v| 1.0 / v.sqrt());
        Some(GemmaExtraConfig {
            post_norms: has_post_norms,
            attn_scale,
            attn_logit_softcapping: attn_cap,
            final_logit_softcapping: final_cap,
            sliding_window: sw,
            sliding_window_pattern: sw_pat,
            rope_local_theta: rope_local,
            norm_add_one: true,
        })
    } else {
        None
    };

    let config = ModelConfig {
        vocab_size,
        dim,
        hidden_dim,
        n_layers,
        n_heads,
        n_kv_heads,
        head_dim,
        max_seq_len,
        rope_theta,
        rope_scaling,
        rms_norm_eps,
        qk_norm,
        tie_word_embeddings,
        n_experts: 1,
        n_experts_per_tok: 1,
        qkv_bias,
        act_fn: if is_gemma { ActFn::GeluTanh } else { ActFn::Silu },
        embed_scale: is_gemma,
        gemma,
    };

    let q_dim = n_heads * head_dim;
    let kv_dim = n_kv_heads * head_dim;

    let tok_embeddings = read_gguf_tensor(
        &mut r,
        data_start,
        &tensor_map,
        "token_embd.weight",
        &[vocab_size, dim],
    )?
    .data;

    let mut saw_q4k = false;
    let mut saw_q6k = false;
    let mut saw_q4 = false;
    let mut saw_q8 = false;
    let mut saw_bf16 = false;
    let mut track = |w: &QuantLinear| match w {
        QuantLinear::Q4K(_) => saw_q4k = true,
        QuantLinear::Q6K(_) => saw_q6k = true,
        QuantLinear::Q4(_) => saw_q4 = true,
        QuantLinear::Q8(_) => saw_q8 = true,
        QuantLinear::BF16(_) => saw_bf16 = true,
        QuantLinear::F32(_) => {}
    };

    let mut layers = Vec::with_capacity(n_layers);
    for l in 0..n_layers {
        let attn_norm = read_gguf_tensor(
            &mut r,
            data_start,
            &tensor_map,
            &format!("blk.{l}.attn_norm.weight"),
            &[dim],
        )?
        .data;
        let wq = read_gguf_quant_linear(&mut r, data_start, &tensor_map, &format!("blk.{l}.attn_q.weight"), q_dim, dim)?;
        let wk = read_gguf_quant_linear(&mut r, data_start, &tensor_map, &format!("blk.{l}.attn_k.weight"), kv_dim, dim)?;
        let wv = read_gguf_quant_linear(&mut r, data_start, &tensor_map, &format!("blk.{l}.attn_v.weight"), kv_dim, dim)?;
        let wo = read_gguf_quant_linear(&mut r, data_start, &tensor_map, &format!("blk.{l}.attn_output.weight"), dim, q_dim)?;

        let (bq, bk, bv) = if qkv_bias {
            (
                Some(read_gguf_tensor(&mut r, data_start, &tensor_map, &format!("blk.{l}.attn_q.bias"), &[q_dim])?.data),
                Some(read_gguf_tensor(&mut r, data_start, &tensor_map, &format!("blk.{l}.attn_k.bias"), &[kv_dim])?.data),
                Some(read_gguf_tensor(&mut r, data_start, &tensor_map, &format!("blk.{l}.attn_v.bias"), &[kv_dim])?.data),
            )
        } else {
            (None, None, None)
        };

        let (q_norm, k_norm) = if qk_norm {
            (
                Some(read_gguf_tensor(&mut r, data_start, &tensor_map, &format!("blk.{l}.attn_q_norm.weight"), &[head_dim])?.data),
                Some(read_gguf_tensor(&mut r, data_start, &tensor_map, &format!("blk.{l}.attn_k_norm.weight"), &[head_dim])?.data),
            )
        } else {
            (None, None)
        };

        let post_attn_norm = if has_post_norms {
            Some(read_gguf_tensor(&mut r, data_start, &tensor_map, &format!("blk.{l}.post_attention_norm.weight"), &[dim])?.data)
        } else {
            None
        };
        let ffn_norm = read_gguf_tensor(
            &mut r,
            data_start,
            &tensor_map,
            &format!("blk.{l}.ffn_norm.weight"),
            &[dim],
        )?
        .data;
        let w_gate = read_gguf_quant_linear(&mut r, data_start, &tensor_map, &format!("blk.{l}.ffn_gate.weight"), hidden_dim, dim)?;
        let w_up = read_gguf_quant_linear(&mut r, data_start, &tensor_map, &format!("blk.{l}.ffn_up.weight"), hidden_dim, dim)?;
        let w_down = read_gguf_quant_linear(&mut r, data_start, &tensor_map, &format!("blk.{l}.ffn_down.weight"), dim, hidden_dim)?;
        let post_ffn_norm = if has_post_norms {
            Some(read_gguf_tensor(&mut r, data_start, &tensor_map, &format!("blk.{l}.post_ffw_norm.weight"), &[dim])?.data)
        } else {
            None
        };

        track(&wq);
        track(&wk);
        track(&wv);
        track(&wo);
        track(&w_gate);
        track(&w_up);
        track(&w_down);

        layers.push(QuantBlock {
            attn_norm,
            wq,
            wk,
            wv,
            wo,
            bq,
            bk,
            bv,
            q_norm,
            k_norm,
            post_attn_norm,
            ffn_norm,
            w_gate,
            w_up,
            w_down,
            post_ffn_norm,
        });
    }

    let norm = read_gguf_tensor(
        &mut r,
        data_start,
        &tensor_map,
        "output_norm.weight",
        &[dim],
    )?
    .data;
    let lm_head_name = if tie_word_embeddings {
        "token_embd.weight"
    } else {
        "output.weight"
    };
    let lm_head = read_gguf_quant_linear(&mut r, data_start, &tensor_map, lm_head_name, vocab_size, dim)?;
    track(&lm_head);

    let format = if saw_q4k {
        QuantFormat::Q4K
    } else if saw_q4 {
        QuantFormat::Q4_0
    } else if saw_q6k {
        QuantFormat::Q6K
    } else if saw_q8 {
        QuantFormat::Q8_0
    } else if saw_bf16 {
        QuantFormat::BF16
    } else {
        QuantFormat::Q8_0
    };
    let scheme = match format {
        QuantFormat::Q8_0 | QuantFormat::Q6K | QuantFormat::BF16 => QuantScheme::Q8_0,
        QuantFormat::Q4_0 | QuantFormat::Q4K => QuantScheme::Q4_0,
    };

    Ok((
        QuantizedTransformer {
            scheme,
            format,
            config,
            tok_embeddings,
            layers,
            norm,
            lm_head,
            gpu_runner: std::sync::OnceLock::new(),
        },
        tokenizer,
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::{ActFn, ModelConfig, RopeScaling};
    use crate::tensor::Rng;

    fn read_u32(buf: &[u8], pos: &mut usize) -> u32 {
        let v = u32::from_le_bytes(buf[*pos..*pos + 4].try_into().unwrap());
        *pos += 4;
        v
    }

    fn read_u64(buf: &[u8], pos: &mut usize) -> u64 {
        let v = u64::from_le_bytes(buf[*pos..*pos + 8].try_into().unwrap());
        *pos += 8;
        v
    }

    fn read_gguf_str(buf: &[u8], pos: &mut usize) -> String {
        let len = read_u64(buf, pos) as usize;
        let s = std::str::from_utf8(&buf[*pos..*pos + len])
            .unwrap()
            .to_string();
        *pos += len;
        s
    }

    fn skip_gguf_val(buf: &[u8], pos: &mut usize, vtype: u32) {
        match vtype {
            4 | 5 | 6 => *pos += 4,
            7 => *pos += 1,
            8 => {
                let _ = read_gguf_str(buf, pos);
            }
            9 => {
                let elem_type = read_u32(buf, pos);
                let len = read_u64(buf, pos) as usize;
                for _ in 0..len {
                    skip_gguf_val(buf, pos, elem_type);
                }
            }
            10 => *pos += 8,
            other => panic!("Unexpected GGUF value type {other}"),
        }
    }

    #[test]
    fn test_f16_bf16_roundtrip() {
        let vals = [0.0f32, -0.0, 1.0, -1.0, 0.5, 3.140625, -42.5, 65504.0, 1e-4, -1e-4];
        for &v in &vals {
            let h = f32_to_f16(v);
            let r = f16_to_f32(h);
            assert!(
                (v - r).abs() <= v.abs() * 1e-3 + 1e-6,
                "f16 roundtrip mismatch for {v}: got {r} (bits=0x{h:04x})"
            );
            let b = f32_to_bf16(v);
            let rb = bf16_to_f32(b);
            assert!(
                (v - rb).abs() <= v.abs() * 1e-2 + 1e-6,
                "bf16 roundtrip mismatch for {v}: got {rb}"
            );
        }
        assert_eq!(f32_to_f16(1.0), 0x3c00);
        assert_eq!(f32_to_f16(-2.0), 0xc000);
        assert!(f16_to_f32(f32_to_f16(f32::INFINITY)).is_infinite());
        assert!(f16_to_f32(f32_to_f16(f32::NAN)).is_nan());
    }

    #[test]
    fn test_q8_0_and_q4_0_known_and_random_accuracy() {
        // Known ramp vector of length 32
        let ramp: Vec<f32> = (0..32).map(|i| (i as f32 - 16.0) * 0.25).collect();

        // Q8_0: 34 bytes/block, very high precision
        let q8 = quantize_q8_0_bytes(&ramp);
        assert_eq!(q8.len(), 34);
        let dq8 = dequantize_q8_0_bytes(&q8);
        assert_eq!(dq8.len(), 32);
        let max_err_q8 = ramp
            .iter()
            .zip(dq8.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(max_err_q8 < 0.05, "Q8_0 ramp max_err={max_err_q8}");

        // Q4_0: 18 bytes/block, check nibble layout (low=0..16, high=16..32) and accuracy
        let q4 = quantize_q4_0_bytes(&ramp);
        assert_eq!(q4.len(), 18);
        let dq4 = dequantize_q4_0_bytes(&q4);
        assert_eq!(dq4.len(), 32);
        // ramp[0] = -4.0 (max magnitude), ramp[16] = 0.0
        assert!((dq4[0] - (-4.0)).abs() < 0.05, "Q4_0 ramp[0]={}", dq4[0]);
        assert!(dq4[16].abs() < 0.05, "Q4_0 ramp[16]={}", dq4[16]);

        // Random Gaussian weights (256 elements = 8 blocks)
        let mut rng = Rng::new(2026);
        let rand_w: Vec<f32> = (0..256).map(|_| rng.next_normal() * 0.5).collect();

        let q8_r = quantize_q8_0_bytes(&rand_w);
        assert_eq!(q8_r.len(), 8 * 34);
        let dq8_r = dequantize_q8_0_bytes(&q8_r);
        let mse_q8: f32 = rand_w
            .iter()
            .zip(dq8_r.iter())
            .map(|(a, b)| (a - b) * (a - b))
            .sum::<f32>()
            / rand_w.len() as f32;
        assert!(mse_q8 < 1e-4, "Q8_0 random MSE too high: {mse_q8}");

        let q4_r = quantize_q4_0_bytes(&rand_w);
        assert_eq!(q4_r.len(), 8 * 18);
        let dq4_r = dequantize_q4_0_bytes(&q4_r);
        let mse_q4: f32 = rand_w
            .iter()
            .zip(dq4_r.iter())
            .map(|(a, b)| (a - b) * (a - b))
            .sum::<f32>()
            / rand_w.len() as f32;
        assert!(mse_q4 < 2e-2, "Q4_0 random MSE too high: {mse_q4}");
    }

    #[test]
    fn test_export_gguf_all_quants_and_binary_validation() {
        let cfg = ModelConfig {
            vocab_size: 64,
            dim: 64,
            hidden_dim: 128,
            n_layers: 2,
            n_heads: 4,
            n_kv_heads: 2,
            head_dim: 16,
            max_seq_len: 128,
            rope_theta: 10_000.0,
            rope_scaling: Default::default(),
            rms_norm_eps: 1e-5,
            qk_norm: true,
            tie_word_embeddings: false,
            n_experts: 1,
            n_experts_per_tok: 1,
            qkv_bias: false,
            act_fn: ActFn::Silu,
            embed_scale: false,
            gemma: None,
        };
        let model = Transformer::new(cfg.clone(), 42).unwrap();

        let tok = GgufTokenizer {
            model: "gpt2".into(),
            tokens: (0..cfg.vocab_size).map(|i| format!("tok_{i}")).collect(),
            scores: vec![],
            token_types: (0..cfg.vocab_size)
                .map(|i| if i < 4 { 3 } else { 1 })
                .collect(),
            merges: vec!["tok_4 tok_5".into(), "tok_6 tok_7".into()],
            bos_token_id: 1,
            eos_token_id: 2,
        };

        // Expected tensors:
        // token_embd (1) + 2 layers * (attn_norm + wq + wk + wv + wo + q_norm + k_norm + ffn_norm + gate + up + down = 11) + output_norm (1) + output (1) = 25
        let expected_tensors = 1 + 2 * 11 + 1 + 1;

        for quant in [GgufQuant::F16, GgufQuant::BF16, GgufQuant::Q8_0, GgufQuant::Q4_0] {
            let path = std::env::temp_dir().join(format!(
                "helium_test_export_{}.gguf",
                quant.as_str()
            ));
            let report = export_gguf(&path, &model, Some(&tok), quant, Some("tiny-test")).unwrap();
            let bytes = fs::read(&path).unwrap();
            let _ = fs::remove_file(&path);

            // Exact file size match
            assert_eq!(bytes.len() as u64, report.total_bytes);
            assert_eq!(report.tensor_count, expected_tensors);
            assert_eq!(report.tensor_data_offset as usize % GGUF_ALIGNMENT, 0);
            assert_eq!(bytes.len() % GGUF_ALIGNMENT, 0);

            // Parse header
            assert_eq!(&bytes[0..4], b"GGUF");
            let mut pos = 4usize;
            let version = read_u32(&bytes, &mut pos);
            assert_eq!(version, 3);
            let n_tensors = read_u64(&bytes, &mut pos);
            let n_kv = read_u64(&bytes, &mut pos);
            assert_eq!(n_tensors, expected_tensors);
            assert_eq!(n_kv, report.metadata_kv_count);

            // Parse metadata KVs
            let mut saw_arch = false;
            let mut saw_tokens = false;
            for _ in 0..n_kv {
                let k = read_gguf_str(&bytes, &mut pos);
                let vt = read_u32(&bytes, &mut pos);
                if k == "general.architecture" {
                    assert_eq!(vt, GgufValueType::String as u32);
                    let v = read_gguf_str(&bytes, &mut pos);
                    assert_eq!(v, "llama");
                    saw_arch = true;
                } else if k == "tokenizer.ggml.tokens" {
                    assert_eq!(vt, GgufValueType::Array as u32);
                    let et = read_u32(&bytes, &mut pos);
                    let len = read_u64(&bytes, &mut pos);
                    assert_eq!(et, GgufValueType::String as u32);
                    assert_eq!(len, cfg.vocab_size as u64);
                    for _ in 0..len {
                        let _ = read_gguf_str(&bytes, &mut pos);
                    }
                    saw_tokens = true;
                } else {
                    skip_gguf_val(&bytes, &mut pos, vt);
                }
            }
            assert!(saw_arch && saw_tokens);

            // Parse tensor infos and verify offsets + types + dimensions
            let mut expected_data_bytes = 0usize;
            for _ in 0..n_tensors {
                let name = read_gguf_str(&bytes, &mut pos);
                let ndim = read_u32(&bytes, &mut pos) as usize;
                let mut dims = Vec::with_capacity(ndim);
                for _ in 0..ndim {
                    dims.push(read_u64(&bytes, &mut pos));
                }
                let ttype = read_u32(&bytes, &mut pos);
                let offset = read_u64(&bytes, &mut pos);

                assert_eq!(offset as usize % GGUF_ALIGNMENT, 0);
                assert_eq!(offset as usize, expected_data_bytes);

                let is_norm = name.contains("norm");
                if is_norm {
                    assert_eq!(ndim, 1);
                    assert_eq!(ttype, GgufQuant::F32.ggml_type_id());
                } else {
                    assert_eq!(ndim, 2);
                    assert_eq!(ttype, quant.ggml_type_id());
                }

                // Verify ne[0] = in_dim, ne[1] = out_dim for token_embd.weight
                if name == "token_embd.weight" {
                    assert_eq!(dims, vec![cfg.dim as u64, cfg.vocab_size as u64]);
                }
                if name == "blk.0.ffn_gate.weight" {
                    assert_eq!(dims, vec![cfg.dim as u64, cfg.hidden_dim as u64]);
                }
                if name == "blk.0.ffn_down.weight" {
                    assert_eq!(dims, vec![cfg.hidden_dim as u64, cfg.dim as u64]);
                }

                let numel: usize = dims.iter().map(|&d| d as usize).product();
                let q = if is_norm { GgufQuant::F32 } else { quant };
                expected_data_bytes = align_up(
                    expected_data_bytes + encoded_byte_len(numel, q),
                    GGUF_ALIGNMENT,
                );
            }

            let data_start = align_up(pos, GGUF_ALIGNMENT);
            assert_eq!(data_start as u64, report.tensor_data_offset);
            assert_eq!(data_start + expected_data_bytes, bytes.len());
        }
    }

    #[test]
    fn test_export_gguf_qwen2_bias_and_f16_fallback() {
        let cfg = ModelConfig {
            vocab_size: 32,
            dim: 16, // not divisible by 32 -> Q4_0/Q8_0 must fall back to F16
            hidden_dim: 48,
            n_layers: 1,
            n_heads: 4,
            n_kv_heads: 2,
            head_dim: 4,
            max_seq_len: 32,
            rope_theta: 1_000_000.0,
            rope_scaling: Default::default(),
            rms_norm_eps: 1e-6,
            qk_norm: false,
            tie_word_embeddings: true,
            n_experts: 1,
            n_experts_per_tok: 1,
            qkv_bias: true,
            act_fn: ActFn::Silu,
            embed_scale: false,
            gemma: None,
        };
        let model = Transformer::new(cfg, 7).unwrap();
        let path = std::env::temp_dir().join("helium_test_qwen2_fallback.gguf");
        let report = export_gguf(&path, &model, None, GgufQuant::Q4_0, None).unwrap();
        let bytes = fs::read(&path).unwrap();
        let _ = fs::remove_file(&path);

        assert_eq!(bytes.len() as u64, report.total_bytes);
        assert_eq!(&bytes[0..4], b"GGUF");
        let mut pos = 4usize;
        assert_eq!(read_u32(&bytes, &mut pos), 3);
        let n_tensors = read_u64(&bytes, &mut pos);
        let n_kv = read_u64(&bytes, &mut pos);
        // token_embd(1) + layer(attn_norm+q+k+v+o+bq+bk+bv+ffn_norm+gate+up+down = 12) + output_norm(1) = 14
        assert_eq!(n_tensors, 14);

        let mut arch = String::new();
        for _ in 0..n_kv {
            let k = read_gguf_str(&bytes, &mut pos);
            let vt = read_u32(&bytes, &mut pos);
            if k == "general.architecture" {
                arch = read_gguf_str(&bytes, &mut pos);
            } else {
                skip_gguf_val(&bytes, &mut pos, vt);
            }
        }
        assert_eq!(arch, "qwen2");

        for _ in 0..n_tensors {
            let name = read_gguf_str(&bytes, &mut pos);
            let ndim = read_u32(&bytes, &mut pos) as usize;
            for _ in 0..ndim {
                let _ = read_u64(&bytes, &mut pos);
            }
            let ttype = read_u32(&bytes, &mut pos);
            let _offset = read_u64(&bytes, &mut pos);
            if ndim == 1 {
                assert_eq!(ttype, GgufQuant::F32.ggml_type_id(), "1D tensor {name} must be F32");
            } else {
                assert_eq!(ttype, GgufQuant::F16.ggml_type_id(), "2D tensor {name} with in_dim%32!=0 must fall back to F16");
            }
        }
    }

    fn cosine_sim(a: &[f32], b: &[f32]) -> f64 {
        let mut dot = 0.0f64;
        let mut na = 0.0f64;
        let mut nb = 0.0f64;
        for (&x, &y) in a.iter().zip(b.iter()) {
            dot += (x as f64) * (y as f64);
            na += (x as f64) * (x as f64);
            nb += (y as f64) * (y as f64);
        }
        dot / (na.sqrt() * nb.sqrt()).max(1e-12)
    }

    #[test]
    fn test_gguf_export_load_roundtrip_all_quants() {
        use crate::model::KvCache;

        let cfg = ModelConfig {
            vocab_size: 64,
            dim: 64,
            hidden_dim: 128,
            n_layers: 2,
            n_heads: 4,
            n_kv_heads: 2,
            head_dim: 16,
            max_seq_len: 128,
            rope_theta: 10_000.0,
            rope_scaling: Default::default(),
            rms_norm_eps: 1e-5,
            qk_norm: true,
            tie_word_embeddings: false,
            n_experts: 1,
            n_experts_per_tok: 1,
            qkv_bias: false,
            act_fn: ActFn::Silu,
            embed_scale: false,
            gemma: None,
        };
        let model = Transformer::new(cfg.clone(), 1337).unwrap();
        let prompt = [3i32, 11, 27, 45, 8];
        let mut kv_ref = KvCache::new(&cfg);
        let logits_ref = model.forward_infer(&prompt, &mut kv_ref).unwrap();

        let tok = GgufTokenizer {
            model: "gpt2".into(),
            tokens: (0..cfg.vocab_size).map(|i| format!("tok_{i}")).collect(),
            scores: (0..cfg.vocab_size).map(|i| -(i as f32) * 0.1).collect(),
            token_types: (0..cfg.vocab_size)
                .map(|i| if i < 4 { 3 } else { 1 })
                .collect(),
            merges: vec!["tok_4 tok_5".into(), "tok_6 tok_7".into()],
            bos_token_id: 1,
            eos_token_id: 2,
        };

        for quant in [
            GgufQuant::F32,
            GgufQuant::F16,
            GgufQuant::BF16,
            GgufQuant::Q8_0,
            GgufQuant::Q4_0,
        ] {
            let path = std::env::temp_dir().join(format!(
                "helium_test_roundtrip_{}.gguf",
                quant.as_str()
            ));
            export_gguf(&path, &model, Some(&tok), quant, Some("roundtrip-test")).unwrap();

            // Verify fast header-only tokenizer reader matches full load_gguf
            let tok_only = load_gguf_tokenizer(&path).unwrap().expect("expected tokenizer");
            let (loaded, loaded_tok) = load_gguf(&path).unwrap();
            let _ = fs::remove_file(&path);

            // Verify config roundtrip
            assert_eq!(loaded.config.vocab_size, cfg.vocab_size);
            assert_eq!(loaded.config.dim, cfg.dim);
            assert_eq!(loaded.config.hidden_dim, cfg.hidden_dim);
            assert_eq!(loaded.config.n_layers, cfg.n_layers);
            assert_eq!(loaded.config.n_heads, cfg.n_heads);
            assert_eq!(loaded.config.n_kv_heads, cfg.n_kv_heads);
            assert_eq!(loaded.config.head_dim, cfg.head_dim);
            assert_eq!(loaded.config.max_seq_len, cfg.max_seq_len);
            assert!((loaded.config.rope_theta - cfg.rope_theta).abs() < 1e-4);
            assert!((loaded.config.rms_norm_eps - cfg.rms_norm_eps).abs() < 1e-9);
            assert_eq!(loaded.config.qk_norm, cfg.qk_norm);
            assert_eq!(loaded.config.qkv_bias, cfg.qkv_bias);
            assert_eq!(loaded.config.tie_word_embeddings, cfg.tie_word_embeddings);
            assert!(loaded.lm_head.is_some());

            // Verify tokenizer roundtrip
            let lt = loaded_tok.expect("expected GgufTokenizer from load_gguf");
            assert_eq!(lt.model, tok.model);
            assert_eq!(lt.tokens, tok.tokens);
            assert_eq!(lt.scores, tok.scores);
            assert_eq!(lt.token_types, tok.token_types);
            assert_eq!(lt.merges, tok.merges);
            assert_eq!(lt.bos_token_id, tok.bos_token_id);
            assert_eq!(lt.eos_token_id, tok.eos_token_id);
            assert_eq!(tok_only.tokens, tok.tokens);
            assert_eq!(tok_only.merges, tok.merges);

            // Verify forward logits accuracy
            let mut kv_loaded = KvCache::new(&loaded.config);
            let logits = loaded.forward_infer(&prompt, &mut kv_loaded).unwrap();
            assert_eq!(logits.len(), logits_ref.len());
            assert!(logits.iter().all(|x| x.is_finite()));

            let max_diff = logits_ref
                .iter()
                .zip(logits.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            let cos = cosine_sim(&logits_ref, &logits);

            match quant {
                GgufQuant::F32 => {
                    assert!(
                        max_diff < 1e-6,
                        "F32 GGUF roundtrip max_diff={max_diff} (expected exact)"
                    );
                }
                GgufQuant::F16 | GgufQuant::BF16 => {
                    assert!(
                        max_diff < 1e-2,
                        "{} GGUF roundtrip max_diff={max_diff} >= 1e-2 (cos={cos:.6})",
                        quant.as_str()
                    );
                }
                GgufQuant::Q8_0
                | GgufQuant::Q4_0
                | GgufQuant::Q4_1
                | GgufQuant::Q5_0
                | GgufQuant::Q5_1
                | GgufQuant::Q4K
                | GgufQuant::Q5K
                | GgufQuant::Q6K => {
                    assert!(
                        cos > 0.98,
                        "{} GGUF roundtrip cosine similarity too low: cos={cos:.6} (max_diff={max_diff})",
                        quant.as_str()
                    );
                }
            }
        }
    }

    #[test]
    fn test_gguf_load_qwen2_bias_and_tied_embeddings() {
        use crate::model::KvCache;

        let cfg = ModelConfig {
            vocab_size: 48,
            dim: 64,
            hidden_dim: 128,
            n_layers: 2,
            n_heads: 4,
            n_kv_heads: 2,
            head_dim: 16,
            max_seq_len: 64,
            rope_theta: 1_000_000.0,
            rope_scaling: Default::default(),
            rms_norm_eps: 1e-6,
            qk_norm: false,
            tie_word_embeddings: true,
            n_experts: 1,
            n_experts_per_tok: 1,
            qkv_bias: true,
            act_fn: ActFn::Silu,
            embed_scale: false,
            gemma: None,
        };
        let mut model = Transformer::new(cfg.clone(), 4242).unwrap();
        // Give non-zero biases so bias loading is exercised in forward pass
        for l in &mut model.layers {
            for (i, v) in l.bq.as_mut().unwrap().data.iter_mut().enumerate() {
                *v = (i as f32 - 32.0) * 0.01;
            }
            for (i, v) in l.bk.as_mut().unwrap().data.iter_mut().enumerate() {
                *v = (i as f32 - 16.0) * 0.01;
            }
            for (i, v) in l.bv.as_mut().unwrap().data.iter_mut().enumerate() {
                *v = (16.0 - i as f32) * 0.01;
            }
        }

        let path = std::env::temp_dir().join("helium_test_qwen2_roundtrip.gguf");
        export_gguf(&path, &model, None, GgufQuant::F32, Some("qwen2-tiny")).unwrap();
        let (loaded, tok) = load_gguf(&path).unwrap();
        let _ = fs::remove_file(&path);

        assert!(tok.is_none());
        assert!(loaded.config.qkv_bias);
        assert!(!loaded.config.qk_norm);
        assert!(loaded.config.tie_word_embeddings);
        assert!(loaded.lm_head.is_none());
        assert!((loaded.config.rope_theta - 1_000_000.0).abs() < 1.0);

        let prompt = [1i32, 5, 19, 31];
        let mut kv_a = KvCache::new(&cfg);
        let mut kv_b = KvCache::new(&loaded.config);
        let la = model.forward_infer(&prompt, &mut kv_a).unwrap();
        let lb = loaded.forward_infer(&prompt, &mut kv_b).unwrap();
        let max_diff = la
            .iter()
            .zip(lb.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(max_diff < 1e-6, "Qwen2 F32 GGUF roundtrip max_diff={max_diff}");
    }

    #[test]
    fn test_q4_k_scale_min_pack_unpack_roundtrip() {
        // Test exhaustive combinations of 6-bit scales and mins across all 8 sub-blocks.
        let patterns: [([u8; 8], [u8; 8]); 4] = [
            ([0, 1, 2, 3, 4, 5, 6, 7], [63, 62, 61, 60, 59, 58, 57, 56]),
            ([63, 0, 31, 32, 15, 16, 48, 47], [1, 63, 0, 42, 33, 19, 60, 11]),
            ([0; 8], [0; 8]),
            ([63; 8], [63; 8]),
        ];
        for (sc, m) in patterns {
            let packed = pack_scales_k4(&sc, &m);
            for j in 0..8 {
                let (u_sc, u_m) = get_scale_min_k4(j, &packed);
                assert_eq!(u_sc, sc[j], "scale mismatch at sub-block {j}");
                assert_eq!(u_m, m[j], "min mismatch at sub-block {j}");
            }
        }
        // Exhaustively sweep every 6-bit value (0..64) in every slot.
        for val in 0u8..64 {
            let sc = [
                val,
                (val + 7) & 63,
                (val + 13) & 63,
                (val + 29) & 63,
                (val + 31) & 63,
                (val + 41) & 63,
                (val + 53) & 63,
                (63 - val) & 63,
            ];
            let m = [
                (63 - val) & 63,
                (val + 3) & 63,
                (val + 17) & 63,
                (val + 23) & 63,
                (val + 37) & 63,
                (val + 43) & 63,
                (val + 59) & 63,
                val,
            ];
            let packed = pack_scales_k4(&sc, &m);
            for j in 0..8 {
                let (u_sc, u_m) = get_scale_min_k4(j, &packed);
                assert_eq!((u_sc, u_m), (sc[j], m[j]), "sweep val={val} slot={j}");
            }
        }
    }

    #[test]
    fn test_q4_k_quantize_dequantize_beats_q4_0_mse() {
        assert_eq!(GgufQuant::from_str_name("q4_k").unwrap(), GgufQuant::Q4K);
        assert_eq!(GgufQuant::from_str_name("q4_k_m").unwrap(), GgufQuant::Q4K);
        assert_eq!("q4_k_m".parse::<GgufQuant>().unwrap(), GgufQuant::Q4K);
        assert_eq!(GgufQuant::Q4K.ggml_type_id(), 12);
        assert_eq!(GgufQuant::from_ggml_type_id(12).unwrap(), GgufQuant::Q4K);
        assert_eq!(GgufQuant::Q4K.file_type_id(), 15);

        // Edge cases: zeros, strictly positive, strictly negative.
        let zeros = vec![0.0f32; 256];
        let qz = quantize_q4_k_bytes(&zeros);
        assert_eq!(qz.len(), Q4_K_BLOCK_BYTES);
        let dqz = dequantize_q4_k_bytes(&qz);
        assert!(dqz.iter().all(|&v| v == 0.0));

        let pos: Vec<f32> = (0..256).map(|i| 0.5 + (i as f32) * 0.01).collect();
        let dqp = dequantize_q4_k_bytes(&quantize_q4_k_bytes(&pos));
        let max_err_pos = pos
            .iter()
            .zip(dqp.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(max_err_pos < 0.25, "Q4_K positive max_err={max_err_pos}");

        let neg: Vec<f32> = (0..256).map(|i| -3.0 + (i as f32) * 0.01).collect();
        let dqn = dequantize_q4_k_bytes(&quantize_q4_k_bytes(&neg));
        let max_err_neg = neg
            .iter()
            .zip(dqn.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(max_err_neg < 0.15, "Q4_K negative max_err={max_err_neg}");

        // Random Gaussian weights (1024 elements = 4 super-blocks): Q4_K must have strictly lower MSE than Q4_0.
        let mut rng = Rng::new(202604);
        let rand_w: Vec<f32> = (0..1024).map(|_| rng.next_normal() * 0.5).collect();

        let q4k_bytes = quantize_q4_k_bytes(&rand_w);
        assert_eq!(q4k_bytes.len(), 4 * Q4_K_BLOCK_BYTES);
        let dq4k = dequantize_q4_k_bytes(&q4k_bytes);
        assert_eq!(dq4k.len(), rand_w.len());

        let q40_bytes = quantize_q4_0_bytes(&rand_w);
        let dq40 = dequantize_q4_0_bytes(&q40_bytes);

        let mse_q4k: f32 = rand_w
            .iter()
            .zip(dq4k.iter())
            .map(|(a, b)| (a - b) * (a - b))
            .sum::<f32>()
            / rand_w.len() as f32;
        let mse_q40: f32 = rand_w
            .iter()
            .zip(dq40.iter())
            .map(|(a, b)| (a - b) * (a - b))
            .sum::<f32>()
            / rand_w.len() as f32;

        assert!(
            mse_q4k < mse_q40,
            "Expected Q4_K MSE ({mse_q4k:.6}) < Q4_0 MSE ({mse_q40:.6})"
        );
    }

    #[test]
    fn test_gguf_export_load_roundtrip_q4_k() {
        use crate::model::KvCache;

        // dim=256 and hidden_dim=512 are divisible by 256 so every 2D linear tensor uses Q4_K (type 12).
        let cfg = ModelConfig {
            vocab_size: 64,
            dim: 256,
            hidden_dim: 512,
            n_layers: 2,
            n_heads: 4,
            n_kv_heads: 2,
            head_dim: 64,
            max_seq_len: 64,
            rope_theta: 10_000.0,
            rope_scaling: Default::default(),
            rms_norm_eps: 1e-5,
            qk_norm: true,
            tie_word_embeddings: false,
            n_experts: 1,
            n_experts_per_tok: 1,
            qkv_bias: false,
            act_fn: ActFn::Silu,
            embed_scale: false,
            gemma: None,
        };
        let model = Transformer::new(cfg.clone(), 777).unwrap();
        let prompt = [2i32, 9, 17, 33, 5];
        let mut kv_ref = KvCache::new(&cfg);
        let logits_ref = model.forward_infer(&prompt, &mut kv_ref).unwrap();

        let path = std::env::temp_dir().join("helium_test_roundtrip_q4_k.gguf");
        let report = export_gguf(&path, &model, None, GgufQuant::Q4K, Some("q4k-test")).unwrap();
        let bytes = fs::read(&path).unwrap();

        // Verify binary header has file_type=15 and all 2D tensors encoded as ggml_type=12 (Q4_K).
        assert_eq!(bytes.len() as u64, report.total_bytes);
        let mut pos = 4usize;
        assert_eq!(read_u32(&bytes, &mut pos), 3);
        let n_tensors = read_u64(&bytes, &mut pos);
        let n_kv = read_u64(&bytes, &mut pos);
        let mut saw_file_type = false;
        for _ in 0..n_kv {
            let k = read_gguf_str(&bytes, &mut pos);
            let vt = read_u32(&bytes, &mut pos);
            if k == "general.file_type" {
                assert_eq!(read_u32(&bytes, &mut pos), 15);
                saw_file_type = true;
            } else {
                skip_gguf_val(&bytes, &mut pos, vt);
            }
        }
        assert!(saw_file_type);
        let mut q4k_tensor_count = 0usize;
        for _ in 0..n_tensors {
            let _name = read_gguf_str(&bytes, &mut pos);
            let ndim = read_u32(&bytes, &mut pos) as usize;
            for _ in 0..ndim {
                let _ = read_u64(&bytes, &mut pos);
            }
            let ttype = read_u32(&bytes, &mut pos);
            let _offset = read_u64(&bytes, &mut pos);
            if ndim == 2 {
                assert_eq!(ttype, GgufQuant::Q4K.ggml_type_id());
                q4k_tensor_count += 1;
            } else {
                assert_eq!(ttype, GgufQuant::F32.ggml_type_id());
            }
        }
        assert!(q4k_tensor_count >= 16);

        let (loaded, _tok) = load_gguf(&path).unwrap();
        let _ = fs::remove_file(&path);

        let mut kv_loaded = KvCache::new(&loaded.config);
        let logits = loaded.forward_infer(&prompt, &mut kv_loaded).unwrap();
        let cos = cosine_sim(&logits_ref, &logits);
        assert!(
            cos > 0.98,
            "Q4_K GGUF roundtrip cosine similarity too low: cos={cos:.6}"
        );

        // Also verify Q4_K fallback to Q4_0 when in_dim % 256 != 0 (in_dim = 64 % 32 == 0).
        let small_cfg = ModelConfig {
            vocab_size: 32,
            dim: 64,
            hidden_dim: 128,
            n_layers: 1,
            n_heads: 4,
            n_kv_heads: 2,
            head_dim: 16,
            max_seq_len: 32,
            rope_theta: 10_000.0,
            rope_scaling: Default::default(),
            rms_norm_eps: 1e-5,
            qk_norm: false,
            tie_word_embeddings: true,
            n_experts: 1,
            n_experts_per_tok: 1,
            qkv_bias: false,
            act_fn: ActFn::Silu,
            embed_scale: false,
            gemma: None,
        };
        let small_model = Transformer::new(small_cfg.clone(), 123).unwrap();
        let fb_path = std::env::temp_dir().join("helium_test_q4k_fallback_q40.gguf");
        export_gguf(&fb_path, &small_model, None, GgufQuant::Q4K, None).unwrap();
        let (fb_loaded, _) = load_gguf(&fb_path).unwrap();
        let _ = fs::remove_file(&fb_path);
        let mut kv_fb = KvCache::new(&fb_loaded.config);
        let fb_logits = fb_loaded.forward_infer(&[1, 2, 3], &mut kv_fb).unwrap();
        assert!(fb_logits.iter().all(|x| x.is_finite()));
    }

    #[test]
    fn test_gguf_native_q4_k_quantized_model_roundtrip() {
        use crate::model::KvCache;

        // dim=256 and hidden_dim=512 are multiples of 256 so all 2D projections stay native Q4_K.
        let cfg = ModelConfig {
            vocab_size: 64,
            dim: 256,
            hidden_dim: 512,
            n_layers: 2,
            n_heads: 4,
            n_kv_heads: 2,
            head_dim: 64,
            max_seq_len: 64,
            rope_theta: 10_000.0,
            rope_scaling: Default::default(),
            rms_norm_eps: 1e-5,
            qk_norm: true,
            tie_word_embeddings: false,
            n_experts: 1,
            n_experts_per_tok: 1,
            qkv_bias: false,
            act_fn: ActFn::Silu,
            embed_scale: false,
            gemma: None,
        };
        let model = Transformer::new(cfg.clone(), 9001).unwrap();
        let path = std::env::temp_dir().join("helium_test_native_q4k_quantized.gguf");
        export_gguf(&path, &model, None, GgufQuant::Q4K, Some("native-q4k-test")).unwrap();

        // Load both as dequantized FP32 Transformer and directly as native Q4_K QuantizedTransformer.
        let (fp32_dequant, _) = load_gguf(&path).unwrap();
        let (q_model, _) = load_gguf_quantized(&path).unwrap();
        let _ = fs::remove_file(&path);

        assert_eq!(q_model.format, QuantFormat::Q4K);
        assert_eq!(q_model.quant_label(), "q4_k");
        assert!(q_model.lm_head.is_q4k(), "lm_head should remain native Q4_K");
        for (i, l) in q_model.layers.iter().enumerate() {
            assert!(l.wq.is_q4k(), "layer {i} wq should be native Q4_K");
            assert!(l.wk.is_q4k(), "layer {i} wk should be native Q4_K");
            assert!(l.wv.is_q4k(), "layer {i} wv should be native Q4_K");
            assert!(l.wo.is_q4k(), "layer {i} wo should be native Q4_K");
            assert!(l.w_gate.is_q4k(), "layer {i} w_gate should be native Q4_K");
            assert!(l.w_up.is_q4k(), "layer {i} w_up should be native Q4_K");
            assert!(l.w_down.is_q4k(), "layer {i} w_down should be native Q4_K");
        }

        // Verify substantial RAM savings vs FP32 dequantized model.
        let fp32_proj_bytes: usize = fp32_dequant
            .layers
            .iter()
            .map(|l| {
                (l.wq.data.len()
                    + l.wk.data.len()
                    + l.wv.data.len()
                    + l.wo.data.len()
                    + l.w_gate.data.len()
                    + l.w_up.data.len()
                    + l.w_down.data.len())
                    * 4
            })
            .sum();
        let q4k_proj_bytes: usize = q_model
            .layers
            .iter()
            .map(|l| {
                l.wq.byte_size()
                    + l.wk.byte_size()
                    + l.wv.byte_size()
                    + l.wo.byte_size()
                    + l.w_gate.byte_size()
                    + l.w_up.byte_size()
                    + l.w_down.byte_size()
            })
            .sum();
        // 32 bpw / 4.5 bpw = 7.11x reduction
        assert!(
            fp32_proj_bytes >= q4k_proj_bytes * 7,
            "Expected >=7x projection RAM reduction: fp32={fp32_proj_bytes}, q4k={q4k_proj_bytes}"
        );

        let prompt = [2i32, 9, 17, 33, 5];
        let next_tok = [11i32];

        let mut kv_fp32 = KvCache::new(&fp32_dequant.config);
        let logits_fp32_prefill = fp32_dequant.forward_infer(&prompt, &mut kv_fp32).unwrap();
        let logits_fp32_decode = fp32_dequant.forward_infer(&next_tok, &mut kv_fp32).unwrap();

        let prev_backend = helium_kernels::get_backend();
        for backend in [helium_kernels::DeviceBackend::Cpu, helium_kernels::DeviceBackend::Metal] {
            if backend == helium_kernels::DeviceBackend::Metal && !helium_kernels::metal_available() {
                continue;
            }
            helium_kernels::set_backend(backend);

            let mut kv_q = KvCache::new(&q_model.config);
            let logits_q_prefill = q_model.forward_infer(&prompt, &mut kv_q).unwrap();
            let logits_q_decode = q_model.forward_infer(&next_tok, &mut kv_q).unwrap();

            for (phase, a, b) in [
                ("prefill", &logits_fp32_prefill, &logits_q_prefill),
                ("decode", &logits_fp32_decode, &logits_q_decode),
            ] {
                let max_diff = a
                    .iter()
                    .zip(b.iter())
                    .map(|(x, y)| (x - y).abs())
                    .fold(0.0f32, f32::max);
                let cos = cosine_sim(a, b);
                assert!(
                    max_diff < 1e-3 && cos > 0.9999,
                    "Native Q4_K ({backend:?}) {phase} mismatch vs dequant FP32: max_diff={max_diff}, cos={cos:.6}"
                );
            }
        }
        helium_kernels::set_backend(prev_backend);
    }

    #[test]
    fn test_dequantize_q6_k_and_q5_k_exact_layout() {
        // 1. Q6_K: 210-byte super-block (ql[128], qh[64], scales[16], d: f16)
        assert_eq!(GgufQuant::from_ggml_type_id(14).unwrap(), GgufQuant::Q6K);
        assert_eq!(GgufQuant::from_ggml_type_id(13).unwrap(), GgufQuant::Q5K);
        assert_eq!(GgufQuant::Q6K.block_size(), 256);
        assert_eq!(GgufQuant::Q5K.block_size(), 256);

        let mut q6 = vec![0u8; Q6_K_BLOCK_BYTES];
        // Super-block scale d = 0.5
        let d_bits = f32_to_f16(0.5).to_le_bytes();
        q6[208] = d_bits[0];
        q6[209] = d_bits[1];
        // scales[0..16]: set signed scales including negative values
        for i in 0..16 {
            q6[192 + i] = (if i % 2 == 0 { 2i8 } else { -3i8 }) as u8;
        }
        // Set known 6-bit quants at l=0 in half 0:
        // q1 (y[0]):  low4=5,  hi2=1 => (5 | 16) - 32 = -11; scale=sc[0]=2  => 0.5 * 2 * (-11) = -11.0
        // q2 (y[32]): low4=10, hi2=2 => (10 | 32) - 32 = 10; scale=sc[2]=2  => 0.5 * 2 * 10 = 10.0
        // q3 (y[64]): low4=15, hi2=3 => (15 | 48) - 32 = 31; scale=sc[4]=2  => 0.5 * 2 * 31 = 31.0
        // q4 (y[96]): low4=0,  hi2=0 => (0 | 0) - 32 = -32;  scale=sc[6]=2  => 0.5 * 2 * (-32) = -32.0
        q6[0] = 5 | (15 << 4);        // ql[0]: q1 low4=5, q3 low4=15
        q6[32] = 10 | (0 << 4);       // ql[32]: q2 low4=10, q4 low4=0
        q6[128] = 1 | (2 << 2) | (3 << 4) | (0 << 6); // qh[0]

        let dq6 = dequantize_q6_k_bytes(&q6);
        assert_eq!(dq6.len(), 256);
        assert!((dq6[0] - (-11.0)).abs() < 1e-4, "dq6[0]={}", dq6[0]);
        assert!((dq6[32] - 10.0).abs() < 1e-4, "dq6[32]={}", dq6[32]);
        assert!((dq6[64] - 31.0).abs() < 1e-4, "dq6[64]={}", dq6[64]);
        assert!((dq6[96] - (-32.0)).abs() < 1e-4, "dq6[96]={}", dq6[96]);

        // 2. Q5_K: 176-byte super-block (d: f16, dmin: f16, scales[12], qh[32], qs[128])
        let mut q5 = vec![0u8; Q5_K_BLOCK_BYTES];
        let d5 = f32_to_f16(0.25).to_le_bytes();
        let dm5 = f32_to_f16(0.5).to_le_bytes();
        q5[0] = d5[0];
        q5[1] = d5[1];
        q5[2] = dm5[0];
        q5[3] = dm5[1];
        let sc = [4u8, 8, 2, 6, 10, 12, 14, 16];
        let m = [1u8, 2, 3, 4, 5, 6, 7, 8];
        let packed_sc = pack_scales_k4(&sc, &m);
        q5[4..16].copy_from_slice(&packed_sc);
        // Group 0, l=0: low nibble=7, hi bit u1=1 set => q=7+16=23; d1=0.25*4=1.0, min1=0.5*1=0.5 => 22.5
        // Group 0, l=0: high nibble=3, hi bit u2=2 clear => q=3; d2=0.25*8=2.0, min2=0.5*2=1.0 => 5.0
        q5[16] = 0b0000_0001; // qh[0]: u1=1 set, u2=2 clear
        q5[48] = 7 | (3 << 4); // qs[0]

        let dq5 = dequantize_q5_k_bytes(&q5);
        assert_eq!(dq5.len(), 256);
        assert!((dq5[0] - 22.5).abs() < 1e-4, "dq5[0]={}", dq5[0]);
        assert!((dq5[32] - 5.0).abs() < 1e-4, "dq5[32]={}", dq5[32]);

        // 3. Q5_0 & Q4_1 sanity checks
        let mut q5_0 = vec![0u8; 22];
        let d_one = f32_to_f16(1.0).to_le_bytes();
        q5_0[0] = d_one[0];
        q5_0[1] = d_one[1];
        q5_0[2..6].copy_from_slice(&(1u32 | (1u32 << 16)).to_le_bytes()); // hi bits for j=0 and j=16
        q5_0[6] = 5 | (2 << 4); // j=0: (5|16)-16 = 5; j=16: (2|16)-16 = 2
        let dq50 = dequantize_q5_0_bytes(&q5_0);
        assert!((dq50[0] - 5.0).abs() < 1e-4);
        assert!((dq50[16] - 2.0).abs() < 1e-4);
    }

    #[test]
    fn test_gguf_quantized_qwen2_bias_and_qwen3_qk_norm_head_dim() {
        use crate::model::KvCache;

        // Test Qwen2 (qkv_bias=true, tied embeddings, Q4_K)
        let qwen2_cfg = ModelConfig {
            vocab_size: 64,
            dim: 256,
            hidden_dim: 512,
            n_layers: 1,
            n_heads: 4,
            n_kv_heads: 2,
            head_dim: 64,
            max_seq_len: 64,
            rope_theta: 1_000_000.0,
            rope_scaling: Default::default(),
            rms_norm_eps: 1e-6,
            qk_norm: false,
            tie_word_embeddings: true,
            n_experts: 1,
            n_experts_per_tok: 1,
            qkv_bias: true,
            act_fn: ActFn::Silu,
            embed_scale: false,
            gemma: None,
        };
        let mut q2_model = Transformer::new(qwen2_cfg.clone(), 555).unwrap();
        for (i, v) in q2_model.layers[0].bq.as_mut().unwrap().data.iter_mut().enumerate() {
            *v = (i as f32 - 128.0) * 0.005;
        }
        let q2_path = std::env::temp_dir().join("helium_test_qwen2_q4k_quant.gguf");
        export_gguf(&q2_path, &q2_model, None, GgufQuant::Q4K, Some("qwen2-q4k")).unwrap();
        assert!(gguf_is_quantized(&q2_path).unwrap());
        let (q2_loaded, _) = load_gguf_quantized(&q2_path).unwrap();
        let (q2_fp32, _) = load_gguf(&q2_path).unwrap();
        let _ = fs::remove_file(&q2_path);

        assert!(q2_loaded.config.qkv_bias);
        assert!(q2_loaded.config.tie_word_embeddings);
        assert_eq!(q2_loaded.format, QuantFormat::Q4K);
        assert!(q2_loaded.layers[0].bq.is_some());
        assert!(q2_loaded.layers[0].wq.is_q4k());

        let mut kv_a = KvCache::new(&q2_fp32.config);
        let mut kv_b = KvCache::new(&q2_loaded.config);
        let la = q2_fp32.forward_infer(&[1, 7, 13], &mut kv_a).unwrap();
        let lb = q2_loaded.forward_infer(&[1, 7, 13], &mut kv_b).unwrap();
        assert!(cosine_sim(&la, &lb) > 0.9999);

        // Test Qwen3 (qk_norm=true, explicit head_dim != dim/n_heads: dim=256, n_heads=4, head_dim=128 => q_dim=512!)
        let qwen3_cfg = ModelConfig {
            vocab_size: 64,
            dim: 256,
            hidden_dim: 512,
            n_layers: 1,
            n_heads: 4,
            n_kv_heads: 2,
            head_dim: 128, // explicit key_length != dim / n_heads (64)
            max_seq_len: 64,
            rope_theta: 1_000_000.0,
            rope_scaling: Default::default(),
            rms_norm_eps: 1e-6,
            qk_norm: true,
            tie_word_embeddings: false,
            n_experts: 1,
            n_experts_per_tok: 1,
            qkv_bias: false,
            act_fn: ActFn::Silu,
            embed_scale: false,
            gemma: None,
        };
        let q3_model = Transformer::new(qwen3_cfg.clone(), 666).unwrap();
        let q3_path = std::env::temp_dir().join("helium_test_qwen3_q4k_quant.gguf");
        export_gguf(&q3_path, &q3_model, None, GgufQuant::Q4K, Some("qwen3-q4k")).unwrap();
        let (q3_loaded, _) = load_gguf_quantized(&q3_path).unwrap();
        let (q3_fp32, _) = load_gguf(&q3_path).unwrap();
        let _ = fs::remove_file(&q3_path);

        assert_eq!(q3_loaded.config.head_dim, 128);
        assert!(q3_loaded.config.qk_norm);
        assert!(q3_loaded.layers[0].q_norm.is_some());
        assert!(q3_loaded.layers[0].k_norm.is_some());

        let mut kv_c = KvCache::new(&q3_fp32.config);
        let mut kv_d = KvCache::new(&q3_loaded.config);
        let lc = q3_fp32.forward_infer(&[2, 9, 21], &mut kv_c).unwrap();
        let ld = q3_loaded.forward_infer(&[2, 9, 21], &mut kv_d).unwrap();
        assert!(cosine_sim(&lc, &ld) > 0.9999);
    }

    #[test]
    fn test_gguf_native_q6_k_linear_roundtrip() {
        // Construct a minimal valid GGUF v3 file containing a raw Q6_K [out_dim=32, in_dim=512] tensor
        // and verify `read_gguf_quant_linear` loads it directly into `QuantLinear::Q6K` with zero repacking
        // and matches FP32 dequantized matvec (`max_diff < 1e-4`) on both CPU and Metal.
        let out_dim = 32usize;
        let in_dim = 512usize;
        let n_blocks = out_dim * (in_dim / QK_K_BLOCK_SIZE);
        let mut raw_q6 = vec![0u8; n_blocks * Q6_K_BLOCK_BYTES];
        let mut state: u64 = 0x0606_cafe_1234_5678;
        let mut next_u32 = || -> u32 {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (state >> 32) as u32
        };
        let f16_pool: [u16; 8] = [0x1400, 0x1600, 0x1800, 0x1a00, 0x1c00, 0x1e00, 0x2000, 0x2200];
        for b in 0..n_blocks {
            let blk = &mut raw_q6[b * Q6_K_BLOCK_BYTES..(b + 1) * Q6_K_BLOCK_BYTES];
            for byte in &mut blk[0..208] {
                *byte = (next_u32() & 0xff) as u8;
            }
            let d = f16_pool[(next_u32() as usize) % f16_pool.len()];
            blk[208..210].copy_from_slice(&d.to_le_bytes());
        }

        // Write a tiny in-memory GGUF tensor section and read via `read_gguf_quant_linear`
        let info = GgufTensorInfo {
            name: "output.weight".to_string(),
            gguf_dims: vec![in_dim as u64, out_dim as u64], // GGUF innermost-first: [ne0=in_dim, ne1=out_dim]
            quant: GgufQuant::Q6K,
            offset: 0,
        };
        let mut tensor_map = HashMap::new();
        tensor_map.insert("output.weight", &info);
        let mut cursor = std::io::Cursor::new(raw_q6.clone());
        let qlin = read_gguf_quant_linear(&mut cursor, 0, &tensor_map, "output.weight", out_dim, in_dim)
            .expect("read_gguf_quant_linear Q6_K");

        // Verify zero repacking: loaded directly as QuantLinear::Q6K with exact raw byte count (6.56 bpw)
        assert!(qlin.is_q6k(), "Expected QuantLinear::Q6K, got {qlin:?}");
        assert_eq!(qlin.byte_size(), raw_q6.len());
        if let QuantLinear::Q6K(ref q6) = qlin {
            assert_eq!(q6.blocks, raw_q6, "Q6KLinear must store raw GGUF blocks without repacking");
        }

        // Reference FP32 matvec from dequantize_q6_k_bytes
        let w_f32 = dequantize_q6_k_bytes(&raw_q6);
        let f32_lin = F32Linear {
            data: w_f32,
            out_dim,
            in_dim,
        };
        let x: Vec<f32> = (0..in_dim)
            .map(|i| (((i * 37 + 11) % 29) as f32 - 14.0) * 0.05)
            .collect();

        let prev_backend = helium_kernels::get_backend();
        helium_kernels::set_backend(helium_kernels::DeviceBackend::Cpu);
        let mut y_ref = vec![0.0f32; out_dim];
        f32_lin.matmul(&x, 1, &mut y_ref);

        let mut backends = vec![helium_kernels::DeviceBackend::Cpu];
        if helium_kernels::metal_available() {
            backends.push(helium_kernels::DeviceBackend::Metal);
        }
        for backend in backends {
            helium_kernels::set_backend(backend);
            let mut y_q6 = vec![0.0f32; out_dim];
            qlin.matmul(&x, 1, &mut y_q6);
            let max_ref = y_ref.iter().map(|a| a.abs()).fold(0.0f32, f32::max);
            let max_diff = y_ref
                .iter()
                .zip(y_q6.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            let rel_err = max_diff / max_ref.max(1.0);
            assert!(
                rel_err < 1e-4,
                "Q6KLinear ({backend:?}) mismatch vs FP32 dequant matvec: max_diff={max_diff}, max_ref={max_ref}, rel_err={rel_err}"
            );
        }
        helium_kernels::set_backend(prev_backend);
    }

    #[test]
    fn test_gguf_llama3_rope_scaling_roundtrip_and_forward() {
        let llama3_rope = RopeScaling::Llama3 {
            factor: 8.0,
            low_freq_factor: 1.0,
            high_freq_factor: 4.0,
            original_max_position_embeddings: 8192,
        };
        let cfg = ModelConfig {
            vocab_size: 64,
            dim: 64,
            hidden_dim: 128,
            n_layers: 1,
            n_heads: 2,
            n_kv_heads: 1,
            head_dim: 32,
            max_seq_len: 128,
            rope_theta: 500_000.0,
            rope_scaling: llama3_rope.clone(),
            rms_norm_eps: 1e-5,
            qk_norm: false,
            tie_word_embeddings: false,
            n_experts: 1,
            n_experts_per_tok: 1,
            qkv_bias: false,
            act_fn: ActFn::Silu,
            embed_scale: false,
            gemma: None,
        };
        // Check Llama-3.1 frequency table differs from unscaled at low-frequency dims (large i)
        let freqs = cfg.rope_inv_freq_f32().expect("llama3 inv_freq");
        assert_eq!(freqs.len(), cfg.head_dim / 2);
        let unscaled_last = (1.0f64 / 500_000.0f64.powf(30.0 / 32.0)) as f32;
        assert!(
            (freqs[15] - unscaled_last / 8.0).abs() < 1e-8,
            "lowest-freq dim should scale by 1/8: got {} vs {}",
            freqs[15],
            unscaled_last / 8.0
        );
        assert!(
            (freqs[0] - 1.0).abs() < 1e-6,
            "highest-freq dim should remain unscaled (1.0): got {}",
            freqs[0]
        );

        let model = Transformer::new(cfg.clone(), 77).unwrap();
        let path = std::env::temp_dir().join(format!("hsf_llama3_rope_{}.gguf", std::process::id()));
        export_gguf(&path, &model, None, GgufQuant::Q8_0, Some("llama31-test")).unwrap();

        let (loaded_f32, _) = load_gguf(&path).unwrap();
        assert_eq!(loaded_f32.config.rope_scaling, llama3_rope);
        let (loaded_q, _) = load_gguf_quantized(&path).unwrap();
        assert_eq!(loaded_q.config.rope_scaling, llama3_rope);

        // Verify scaled RoPE produces materially different logits from unscaled RoPE (using a small theta/orig
        // so low-frequency wavelengths rotate noticeably within a short 16-token sequence).
        let mut short_cfg = cfg.clone();
        short_cfg.rope_theta = 100.0;
        short_cfg.rope_scaling = RopeScaling::Llama3 {
            factor: 8.0,
            low_freq_factor: 1.0,
            high_freq_factor: 4.0,
            original_max_position_embeddings: 32,
        };
        let short_model = Transformer::new(short_cfg, 77).unwrap();
        let short_path = std::env::temp_dir().join(format!("hsf_llama3_rope_short_{}.gguf", std::process::id()));
        export_gguf(&short_path, &short_model, None, GgufQuant::Q8_0, Some("llama31-short")).unwrap();
        let (loaded_short, _) = load_gguf_quantized(&short_path).unwrap();
        let toks = [1i32, 5, 9, 13, 17, 21, 25, 29, 33, 37, 41, 45];
        let mut kv_scaled = crate::model::KvCache::new(&loaded_short.config);
        let logits_scaled = loaded_short.forward_infer(&toks, &mut kv_scaled).unwrap();

        let mut unscaled_q = loaded_short;
        unscaled_q.config.rope_scaling = RopeScaling::Default;
        let mut kv_unscaled = crate::model::KvCache::new(&unscaled_q.config);
        let logits_unscaled = unscaled_q.forward_infer(&toks, &mut kv_unscaled).unwrap();

        let max_diff = logits_scaled
            .iter()
            .zip(logits_unscaled.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(max_diff > 1e-4, "expected llama3 RoPE scaling to affect logits, max_diff={max_diff}");

        let _ = std::fs::remove_file(&path);
        let _ = std::fs::remove_file(&short_path);
    }
}
