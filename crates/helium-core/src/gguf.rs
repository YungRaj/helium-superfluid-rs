//! Pure-Rust, zero-dependency GGUF v3 binary exporter for `llama.cpp` / Ollama / LM Studio.
//!
//! Supports `F32`, `F16`, `BF16`, `Q8_0`, and `Q4_0` quantization with 32-byte alignment
//! and standard Llama / Qwen2 metadata + optional GPT-2 BPE tokenizer tables.

use crate::model::Transformer;
use crate::tensor::Tensor;
use std::fs::{self, File};
use std::io::{BufWriter, Write};
use std::path::Path;

/// GGUF magic bytes (`"GGUF"`).
pub const GGUF_MAGIC: [u8; 4] = *b"GGUF";
/// GGUF format version 3.
pub const GGUF_VERSION: u32 = 3;
/// Default GGUF tensor data alignment in bytes.
pub const GGUF_ALIGNMENT: usize = 32;
/// Block size for `Q8_0` and `Q4_0` quantization.
pub const QK_BLOCK_SIZE: usize = 32;

/// GGUF metadata value type tags (`gguf_metadata_value_type`).
#[repr(u32)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GgufValueType {
    Uint32 = 4,
    Int32 = 5,
    Float32 = 6,
    Bool = 7,
    String = 8,
    Array = 9,
    Uint64 = 10,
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
}

impl GgufQuant {
    /// Parse a CLI/config quantization string (`f32`, `f16`, `bf16`, `q8_0`, `q4_0`).
    pub fn from_str_name(s: &str) -> Result<Self, String> {
        match s.trim().to_lowercase().as_str() {
            "f32" | "fp32" => Ok(Self::F32),
            "f16" | "fp16" => Ok(Self::F16),
            "bf16" => Ok(Self::BF16),
            "q8_0" | "q8" => Ok(Self::Q8_0),
            "q4_0" | "q4" => Ok(Self::Q4_0),
            other => Err(format!(
                "Unsupported GGUF quant '{other}'. Expected one of: f32, f16, bf16, q8_0, q4_0"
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
        }
    }

    /// Corresponding `ggml_type` numeric ID.
    pub fn ggml_type_id(&self) -> u32 {
        match self {
            Self::F32 => 0,
            Self::F16 => 1,
            Self::Q4_0 => 2,
            Self::Q8_0 => 8,
            Self::BF16 => 30,
        }
    }

    /// Corresponding GGUF `general.file_type` (`llama_ftype`) value.
    pub fn file_type_id(&self) -> u32 {
        match self {
            Self::F32 => 0,  // ALL_F32
            Self::F16 => 1,  // MOSTLY_F16
            Self::Q4_0 => 2, // MOSTLY_Q4_0
            Self::Q8_0 => 7, // MOSTLY_Q8_0
            Self::BF16 => 32, // MOSTLY_BF16
        }
    }

    /// Whether this format requires innermost dimension divisible by 32.
    pub fn is_block_quantized(&self) -> bool {
        matches!(self, Self::Q8_0 | Self::Q4_0)
    }
}

/// Metadata value stored in a GGUF v3 header.
#[derive(Clone, Debug)]
pub enum GgufValue {
    Uint32(u32),
    Int32(i32),
    Float32(f32),
    Bool(bool),
    String(String),
    Uint64(u64),
    StringArray(Vec<String>),
    Int32Array(Vec<i32>),
    Float32Array(Vec<f32>),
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
    if requested.is_block_quantized() {
        let in_dim = tensor.shape.last().copied().unwrap_or(0);
        if in_dim % QK_BLOCK_SIZE != 0 || tensor.data.len() % QK_BLOCK_SIZE != 0 {
            return GgufQuant::F16;
        }
    }
    requested
}

fn encoded_byte_len(numel: usize, quant: GgufQuant) -> usize {
    match quant {
        GgufQuant::F32 => numel * 4,
        GgufQuant::F16 | GgufQuant::BF16 => numel * 2,
        GgufQuant::Q8_0 => (numel / QK_BLOCK_SIZE) * 34,
        GgufQuant::Q4_0 => (numel / QK_BLOCK_SIZE) * 18,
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
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent)
                .map_err(|e| format!("Failed to create {}: {e}", parent.display()))?;
        }
    }

    let cfg = &model.config;
    let arch = if cfg.qkv_bias { "qwen2" } else { "llama" };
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
        push_tensor(&mut tensors, format!("blk.{l}.ffn_norm.weight"), &blk.ffn_norm, quant, false);
        push_tensor(&mut tensors, format!("blk.{l}.ffn_gate.weight"), &blk.w_gate, quant, true);
        push_tensor(&mut tensors, format!("blk.{l}.ffn_up.weight"), &blk.w_up, quant, true);
        push_tensor(&mut tensors, format!("blk.{l}.ffn_down.weight"), &blk.w_down, quant, true);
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::{ActFn, ModelConfig};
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
            rms_norm_eps: 1e-5,
            qk_norm: true,
            tie_word_embeddings: false,
            n_experts: 1,
            n_experts_per_tok: 1,
            qkv_bias: false,
            act_fn: ActFn::Silu,
            embed_scale: false,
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
            rms_norm_eps: 1e-6,
            qk_norm: false,
            tie_word_embeddings: true,
            n_experts: 1,
            n_experts_per_tok: 1,
            qkv_bias: true,
            act_fn: ActFn::Silu,
            embed_scale: false,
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
}
