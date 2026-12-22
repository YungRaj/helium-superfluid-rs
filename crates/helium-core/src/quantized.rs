//! `Q8_0`, `Q4_0`, native `Q4_K`, and native `Q6_K` Quantized Transformer for ~3.5x–7.1x smaller memory footprint and fast local inference.

use crate::config::{ActFn, ModelConfig};
use crate::model::{gated_act_fwd, splice_visual_embeddings, KvCache, Transformer};
use crate::tensor::Tensor;

/// Number of weights per symmetric `Q8_0` quantization block.
pub const Q8_BLOCK_SIZE: usize = 32;

/// Number of weights per symmetric `Q4_0` quantization block.
pub const Q4_BLOCK_SIZE: usize = 32;

/// Number of weights per GGUF `Q4_K` super-block (`QK_K = 256`).
pub const Q4K_BLOCK_SIZE: usize = 256;

/// Byte size of one GGUF `block_q4_K` super-block (144 bytes = 4.50 bpw).
pub const Q4K_BLOCK_BYTES: usize = 144;

/// Number of weights per GGUF `Q6_K` super-block (`QK_K = 256`).
pub const Q6K_BLOCK_SIZE: usize = 256;

/// Byte size of one GGUF `block_q6_K` super-block (210 bytes = 6.56 bpw).
pub const Q6K_BLOCK_BYTES: usize = 210;

/// Supported weight quantization schemes for [`QuantizedTransformer::from_transformer_with_scheme`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum QuantScheme {
    /// Symmetric 8-bit block-32 quantization (~3.5x smaller than FP32).
    Q8_0,
    /// Symmetric 4-bit block-32 quantization (~6.4x smaller than FP32).
    Q4_0,
}

impl QuantScheme {
    /// Return the canonical lowercase label (`"q8_0"` or `"q4_0"`).
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Q8_0 => "q8_0",
            Self::Q4_0 => "q4_0",
        }
    }
}

/// Active storage / compute quantization format of a [`QuantizedTransformer`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum QuantFormat {
    /// Symmetric 8-bit block-32 quantization (~3.5x smaller than FP32).
    Q8_0,
    /// Symmetric 4-bit block-32 quantization (~6.4x smaller than FP32).
    Q4_0,
    /// Native GGUF `Q4_K` (ggml type 12, 256-element super-blocks, 144 bytes/block = 4.50 bpw, ~7.1x smaller than FP32).
    Q4K,
    /// Native GGUF `Q6_K` (ggml type 14, 256-element super-blocks, 210 bytes/block = 6.56 bpw, ~4.9x smaller than FP32).
    Q6K,
    /// Native IEEE-754 BF16 (`u16`) weights (16 bpw, 2x smaller than FP32, direct Tensor Core GEMM).
    BF16,
}

impl QuantFormat {
    /// Return the canonical lowercase label (`"q8_0"`, `"q4_0"`, `"q4_k"`, `"q6_k"`, or `"bf16"`).
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Q8_0 => "q8_0",
            Self::Q4_0 => "q4_0",
            Self::Q4K => "q4_k",
            Self::Q6K => "q6_k",
            Self::BF16 => "bf16",
        }
    }
}

impl From<QuantScheme> for QuantFormat {
    fn from(s: QuantScheme) -> Self {
        match s {
            QuantScheme::Q8_0 => Self::Q8_0,
            QuantScheme::Q4_0 => Self::Q4_0,
        }
    }
}

/// Row-wise `Q8_0` quantized linear weight matrix (`q_i8 * scale_f32`).
#[derive(Clone, Debug)]
pub struct Q8Linear {
    /// Signed 8-bit quantized weights `[out_dim, in_dim]`.
    pub q: Vec<i8>,
    /// Per-block FP32 scale factors `[out_dim, ceil(in_dim / Q8_BLOCK_SIZE)]`.
    pub scales: Vec<f32>,
    /// Output feature dimension.
    pub out_dim: usize,
    /// Input feature dimension.
    pub in_dim: usize,
}

impl Q8Linear {
    /// Quantize a 2D FP32 `Tensor` row-by-row into `Q8_0` format.
    pub fn from_tensor(t: &Tensor) -> Self {
        assert_eq!(t.shape.len(), 2);
        let out_dim = t.shape[0];
        let in_dim = t.shape[1];
        let blocks_per_row = (in_dim + Q8_BLOCK_SIZE - 1) / Q8_BLOCK_SIZE;
        let mut q = Vec::with_capacity(out_dim * in_dim);
        let mut scales = Vec::with_capacity(out_dim * blocks_per_row);
        for r in 0..out_dim {
            let row = &t.data[r * in_dim..(r + 1) * in_dim];
            let (rq, rsc) = helium_kernels::quantize_q8_0(row, Q8_BLOCK_SIZE);
            q.extend_from_slice(&rq);
            scales.extend_from_slice(&rsc);
        }
        Self {
            q,
            scales,
            out_dim,
            in_dim,
        }
    }

    /// Compute `out = x @ W^T` using quantized `Q8_0` matrix multiplication.
    pub fn matmul(&self, x: &[f32], rows: usize, out: &mut [f32]) {
        helium_kernels::sgemm_q8_0(
            rows,
            self.out_dim,
            self.in_dim,
            x,
            &self.q,
            &self.scales,
            Q8_BLOCK_SIZE,
            out,
        );
    }

    /// Total memory footprint in bytes of quantized weights and scales.
    pub fn byte_size(&self) -> usize {
        self.q.len() + self.scales.len() * 4
    }
}

/// Row-wise symmetric block-32 `Q4_0` quantized linear weight matrix (~6.4x smaller than FP32).
#[derive(Clone, Debug)]
pub struct Q4Linear {
    /// Packed 4-bit quantized weights `[out_dim, ceil(in_dim / Q4_BLOCK_SIZE) * 16]`.
    pub packed: Vec<u8>,
    /// Per-block FP32 scale factors `[out_dim, ceil(in_dim / Q4_BLOCK_SIZE)]`.
    pub scales: Vec<f32>,
    /// Output feature dimension.
    pub out_dim: usize,
    /// Input feature dimension.
    pub in_dim: usize,
}

impl Q4Linear {
    /// Quantize a 2D FP32 `Tensor` row-by-row into symmetric block-32 `Q4_0` format.
    pub fn from_tensor(t: &Tensor) -> Self {
        assert_eq!(t.shape.len(), 2);
        let out_dim = t.shape[0];
        let in_dim = t.shape[1];
        let (packed, scales) = helium_kernels::quantize_q4_0(&t.data, out_dim, in_dim);
        Self {
            packed,
            scales,
            out_dim,
            in_dim,
        }
    }

    /// Compute `out = x @ W^T` using quantized `Q4_0` matrix multiplication (CPU NEON or Metal GPU).
    pub fn matmul(&self, x: &[f32], rows: usize, out: &mut [f32]) {
        helium_kernels::sgemm_q4_0(
            x,
            &self.packed,
            &self.scales,
            out,
            rows,
            self.out_dim,
            self.in_dim,
        );
    }

    /// Total memory footprint in bytes of packed 4-bit weights and FP32 block scales.
    pub fn byte_size(&self) -> usize {
        self.packed.len() + self.scales.len() * 4
    }
}

/// Row-wise native GGUF `Q4_K` (ggml type 12, 256-element super-block, 144 bytes/block) linear weight matrix.
///
/// Stores raw GGUF `block_q4_K` super-blocks directly without FP32 expansion (~7.1x smaller than FP32).
#[derive(Clone, Debug)]
pub struct Q4KLinear {
    /// Raw GGUF `block_q4_K` super-blocks `[out_dim * (in_dim / 256) * 144]`.
    pub blocks: Vec<u8>,
    /// Output feature dimension.
    pub out_dim: usize,
    /// Input feature dimension (must be a multiple of 256).
    pub in_dim: usize,
}

impl Q4KLinear {
    /// Construct a `Q4KLinear` directly from raw GGUF `block_q4_K` bytes without dequantizing.
    pub fn from_raw_blocks(blocks: Vec<u8>, out_dim: usize, in_dim: usize) -> Result<Self, String> {
        if in_dim % Q4K_BLOCK_SIZE != 0 {
            return Err(format!(
                "Q4KLinear in_dim={in_dim} must be a multiple of {Q4K_BLOCK_SIZE}"
            ));
        }
        let expected = out_dim * (in_dim / Q4K_BLOCK_SIZE) * Q4K_BLOCK_BYTES;
        if blocks.len() != expected {
            return Err(format!(
                "Q4KLinear byte length mismatch: expected {expected} for [{out_dim}, {in_dim}], got {}",
                blocks.len()
            ));
        }
        Ok(Self {
            blocks,
            out_dim,
            in_dim,
        })
    }

    /// Quantize a 2D FP32 `Tensor` (with `in_dim % 256 == 0`) into native `Q4_K` super-blocks.
    pub fn from_tensor(t: &Tensor) -> Self {
        assert_eq!(t.shape.len(), 2);
        let out_dim = t.shape[0];
        let in_dim = t.shape[1];
        assert_eq!(
            in_dim % Q4K_BLOCK_SIZE,
            0,
            "Q4KLinear::from_tensor requires in_dim ({in_dim}) to be a multiple of {Q4K_BLOCK_SIZE}"
        );
        let blocks = crate::gguf::quantize_q4_k_bytes(&t.data);
        Self {
            blocks,
            out_dim,
            in_dim,
        }
    }

    /// Compute `out = x @ W^T` using native `Q4_K` SIMD (ARM NEON / x86 AVX2) or Metal GPU kernel.
    pub fn matmul(&self, x: &[f32], rows: usize, out: &mut [f32]) {
        if rows == 1 {
            helium_kernels::q4k_matvec_f32(&self.blocks, x, out, self.out_dim, self.in_dim);
        } else {
            helium_kernels::q4k_matmul_f32(&self.blocks, x, out, rows, self.out_dim, self.in_dim);
        }
    }

    /// Total memory footprint in bytes of raw `Q4_K` super-blocks.
    pub fn byte_size(&self) -> usize {
        self.blocks.len()
    }
}

/// Row-wise native GGUF `Q6_K` (ggml type 14, 256-element super-block, 210 bytes/block) linear weight matrix.
///
/// Stores raw GGUF `block_q6_K` super-blocks directly without FP32 or `Q8_0` repacking (6.56 bpw, ~4.9x smaller than FP32).
#[derive(Clone, Debug)]
pub struct Q6KLinear {
    /// Raw GGUF `block_q6_K` super-blocks `[out_dim * (in_dim / 256) * 210]`.
    pub blocks: Vec<u8>,
    /// Output feature dimension.
    pub out_dim: usize,
    /// Input feature dimension (must be a multiple of 256).
    pub in_dim: usize,
}

impl Q6KLinear {
    /// Construct a `Q6KLinear` directly from raw GGUF `block_q6_K` bytes without dequantizing or repacking.
    pub fn from_raw_blocks(blocks: Vec<u8>, out_dim: usize, in_dim: usize) -> Result<Self, String> {
        if in_dim % Q6K_BLOCK_SIZE != 0 {
            return Err(format!(
                "Q6KLinear in_dim={in_dim} must be a multiple of {Q6K_BLOCK_SIZE}"
            ));
        }
        let expected = out_dim * (in_dim / Q6K_BLOCK_SIZE) * Q6K_BLOCK_BYTES;
        if blocks.len() != expected {
            return Err(format!(
                "Q6KLinear byte length mismatch: expected {expected} for [{out_dim}, {in_dim}], got {}",
                blocks.len()
            ));
        }
        Ok(Self {
            blocks,
            out_dim,
            in_dim,
        })
    }

    /// Compute `out = x @ W^T` using native `Q6_K` SIMD (ARM NEON / x86 AVX2) or Metal GPU kernel.
    pub fn matmul(&self, x: &[f32], rows: usize, out: &mut [f32]) {
        if rows == 1 {
            helium_kernels::q6k_matvec_f32(&self.blocks, x, out, self.out_dim, self.in_dim);
        } else {
            helium_kernels::q6k_matmul_f32(&self.blocks, x, out, rows, self.out_dim, self.in_dim);
        }
    }

    /// Total memory footprint in bytes of raw `Q6_K` super-blocks.
    pub fn byte_size(&self) -> usize {
        self.blocks.len()
    }
}

/// Unquantized FP32 linear weight matrix `[out_dim, in_dim]` (used as fallback for mixed-quant GGUFs).
#[derive(Clone, Debug)]
pub struct F32Linear {
    /// Row-major FP32 weights `[out_dim, in_dim]`.
    pub data: Vec<f32>,
    /// Output feature dimension.
    pub out_dim: usize,
    /// Input feature dimension.
    pub in_dim: usize,
}

impl F32Linear {
    /// Wrap a 2D FP32 `Tensor`.
    pub fn from_tensor(t: &Tensor) -> Self {
        assert_eq!(t.shape.len(), 2);
        Self {
            data: t.data.clone(),
            out_dim: t.shape[0],
            in_dim: t.shape[1],
        }
    }

    /// Compute `out = x @ W^T` via SGEMM.
    pub fn matmul(&self, x: &[f32], rows: usize, out: &mut [f32]) {
        helium_kernels::sgemm(
            false,
            true,
            rows,
            self.out_dim,
            self.in_dim,
            1.0,
            x,
            &self.data,
            0.0,
            out,
        );
    }

    /// Total memory footprint in bytes.
    pub fn byte_size(&self) -> usize {
        self.data.len() * 4
    }
}

/// Row-major IEEE-754 BF16 (`u16`) linear weight matrix (2 bytes/weight, direct CUDA Tensor Core GEMM).
#[derive(Clone, Debug)]
pub struct Bf16Linear {
    /// Raw IEEE-754 BF16 bit patterns `[out_dim, in_dim]`.
    pub data: Vec<u16>,
    /// Output feature dimension.
    pub out_dim: usize,
    /// Input feature dimension.
    pub in_dim: usize,
}

impl Bf16Linear {
    /// Convert a 2D FP32 `Tensor` into BF16 (`round-to-nearest-even`).
    pub fn from_tensor(t: &Tensor) -> Self {
        assert_eq!(t.shape.len(), 2);
        let data = t.data.iter().map(|&f| Self::f32_to_bf16(f)).collect();
        Self {
            data,
            out_dim: t.shape[0],
            in_dim: t.shape[1],
        }
    }

    /// Convert an `f32` to an IEEE-754 BF16 `u16` (round-to-nearest-even).
    #[inline]
    pub fn f32_to_bf16(f: f32) -> u16 {
        let u = f.to_bits();
        if (u & 0x7FFF_FFFF) > 0x7F80_0000 {
            return ((u >> 16) | 0x0040) as u16;
        }
        let lsb = (u >> 16) & 1;
        ((u.wrapping_add(0x7FFF).wrapping_add(lsb)) >> 16) as u16
    }

    /// Compute `out = x @ W^T` on CPU (fallback when CUDA is unavailable).
    pub fn matmul(&self, x: &[f32], rows: usize, out: &mut [f32]) {
        assert_eq!(x.len(), rows * self.in_dim);
        assert_eq!(out.len(), rows * self.out_dim);
        let mut w_f32 = vec![0.0f32; self.out_dim * self.in_dim];
        for (dst, &b) in w_f32.iter_mut().zip(self.data.iter()) {
            *dst = f32::from_bits((b as u32) << 16);
        }
        helium_kernels::sgemm(
            false,
            true,
            rows,
            self.out_dim,
            self.in_dim,
            1.0,
            x,
            &w_f32,
            0.0,
            out,
        );
    }

    /// Total memory footprint in bytes.
    pub fn byte_size(&self) -> usize {
        self.data.len() * 2
    }
}

/// Quantized linear projection supporting `Q8_0`, `Q4_0`, native `Q4_K`, native `Q6_K`, `BF16`, and FP32 fallback.
#[derive(Clone, Debug)]
pub enum QuantLinear {
    /// Symmetric block-32 `Q8_0` linear weight matrix.
    Q8(Q8Linear),
    /// Symmetric block-32 `Q4_0` linear weight matrix.
    Q4(Q4Linear),
    /// Native GGUF `Q4_K` (256-element super-block, 144 bytes/block) linear weight matrix.
    Q4K(Q4KLinear),
    /// Native GGUF `Q6_K` (256-element super-block, 210 bytes/block) linear weight matrix.
    Q6K(Q6KLinear),
    /// Native IEEE-754 BF16 (`u16`) linear weight matrix.
    BF16(Bf16Linear),
    /// Unquantized FP32 linear weight matrix (fallback for mixed-quant GGUFs).
    F32(F32Linear),
}

impl QuantLinear {
    /// Quantize a 2D FP32 `Tensor` using `scheme`.
    pub fn from_tensor(t: &Tensor, scheme: QuantScheme) -> Self {
        match scheme {
            QuantScheme::Q8_0 => Self::Q8(Q8Linear::from_tensor(t)),
            QuantScheme::Q4_0 => Self::Q4(Q4Linear::from_tensor(t)),
        }
    }

    /// Quantize a 2D FP32 `Tensor` into native `Q4_K` when `in_dim % 256 == 0`,
    /// falling back to `Q4_0` (`in_dim % 32 == 0`) or `F32` otherwise.
    pub fn from_tensor_q4k(t: &Tensor) -> Self {
        assert_eq!(t.shape.len(), 2);
        let in_dim = t.shape[1];
        if in_dim % Q4K_BLOCK_SIZE == 0 {
            Self::Q4K(Q4KLinear::from_tensor(t))
        } else if in_dim % Q4_BLOCK_SIZE == 0 {
            Self::Q4(Q4Linear::from_tensor(t))
        } else {
            Self::F32(F32Linear::from_tensor(t))
        }
    }

    /// Returns `true` if this projection is backed by native `Q4_K` super-blocks.
    pub fn is_q4k(&self) -> bool {
        matches!(self, Self::Q4K(_))
    }

    /// Returns `true` if this projection is backed by native `Q6_K` super-blocks.
    pub fn is_q6k(&self) -> bool {
        matches!(self, Self::Q6K(_))
    }

    /// Returns `true` if this projection is backed by native `BF16` weights.
    pub fn is_bf16(&self) -> bool {
        matches!(self, Self::BF16(_))
    }

    /// Compute `out = x @ W^T`.
    pub fn matmul(&self, x: &[f32], rows: usize, out: &mut [f32]) {
        match self {
            Self::Q8(w) => w.matmul(x, rows, out),
            Self::Q4(w) => w.matmul(x, rows, out),
            Self::Q4K(w) => w.matmul(x, rows, out),
            Self::Q6K(w) => w.matmul(x, rows, out),
            Self::BF16(w) => w.matmul(x, rows, out),
            Self::F32(w) => w.matmul(x, rows, out),
        }
    }

    /// Total memory footprint in bytes of quantized weights and scales.
    pub fn byte_size(&self) -> usize {
        match self {
            Self::Q8(w) => w.byte_size(),
            Self::Q4(w) => w.byte_size(),
            Self::Q4K(w) => w.byte_size(),
            Self::Q6K(w) => w.byte_size(),
            Self::BF16(w) => w.byte_size(),
            Self::F32(w) => w.byte_size(),
        }
    }
}

/// Quantized Transformer decoder layer (`Q8_0` or `Q4_0` projections + FP32 norms and biases).
pub struct QuantBlock {
    /// Attention pre-RMSNorm weights.
    pub attn_norm: Vec<f32>,
    /// Quantized query projection.
    pub wq: QuantLinear,
    /// Quantized key projection.
    pub wk: QuantLinear,
    /// Quantized value projection.
    pub wv: QuantLinear,
    /// Quantized attention output projection.
    pub wo: QuantLinear,
    /// Optional query bias (Qwen2/2.5/3).
    pub bq: Option<Vec<f32>>,
    /// Optional key bias (Qwen2/2.5/3).
    pub bk: Option<Vec<f32>>,
    /// Optional value bias (Qwen2/2.5/3).
    pub bv: Option<Vec<f32>>,
    /// Optional per-head query RMSNorm.
    pub q_norm: Option<Vec<f32>>,
    /// Optional per-head key RMSNorm.
    pub k_norm: Option<Vec<f32>>,
    /// Optional post-attention RMSNorm weights `[dim]` (Gemma 2/3/4).
    pub post_attn_norm: Option<Vec<f32>>,
    /// FFN pre-RMSNorm weights.
    pub ffn_norm: Vec<f32>,
    /// Quantized gated MLP gate projection.
    pub w_gate: QuantLinear,
    /// Quantized gated MLP up projection.
    pub w_up: QuantLinear,
    /// Quantized gated MLP down projection.
    pub w_down: QuantLinear,
    /// Optional post-FFN RMSNorm weights `[dim]` (Gemma 2/3/4).
    pub post_ffn_norm: Option<Vec<f32>>,
}

/// Backwards-compatible alias for [`QuantBlock`].
pub type Q8Block = QuantBlock;

/// `Q8_0` / `Q4_0` / native `Q4_K` block-quantized Transformer for fast, low-RAM local inference.
pub struct QuantizedTransformer {
    /// Active weight quantization scheme (`Q8_0` or `Q4_0`).
    pub scheme: QuantScheme,
    /// Active storage / compute quantization format (`Q8_0`, `Q4_0`, or `Q4K`).
    pub format: QuantFormat,
    /// Model architecture configuration.
    pub config: ModelConfig,
    /// FP32 token embedding table `[vocab_size, dim]`.
    pub tok_embeddings: Vec<f32>,
    /// Quantized decoder layers.
    pub layers: Vec<QuantBlock>,
    /// Final RMSNorm weights.
    pub norm: Vec<f32>,
    /// Quantized LM head projection `[vocab_size, dim]`.
    pub lm_head: QuantLinear,
    /// Lazily initialized 100% GPU-resident CUDA dense runner (active when CUDA backend is selected).
    pub(crate) gpu_runner: std::sync::OnceLock<Option<std::sync::Mutex<helium_kernels::CudaDenseRunner>>>,
}

impl QuantizedTransformer {
    /// Quantize an FP32 `Transformer` into `QuantizedTransformer` using `scheme` (`Q8_0` or `Q4_0`).
    pub fn from_transformer_with_scheme(m: &Transformer, scheme: QuantScheme) -> Self {
        let layers = m
            .layers
            .iter()
            .map(|l| QuantBlock {
                attn_norm: l.attn_norm.data.clone(),
                wq: QuantLinear::from_tensor(&l.wq, scheme),
                wk: QuantLinear::from_tensor(&l.wk, scheme),
                wv: QuantLinear::from_tensor(&l.wv, scheme),
                wo: QuantLinear::from_tensor(&l.wo, scheme),
                bq: l.bq.as_ref().map(|b| b.data.clone()),
                bk: l.bk.as_ref().map(|b| b.data.clone()),
                bv: l.bv.as_ref().map(|b| b.data.clone()),
                q_norm: l.q_norm.as_ref().map(|n| n.data.clone()),
                k_norm: l.k_norm.as_ref().map(|n| n.data.clone()),
                post_attn_norm: l.post_attn_norm.as_ref().map(|n| n.data.clone()),
                ffn_norm: l.ffn_norm.data.clone(),
                w_gate: QuantLinear::from_tensor(&l.w_gate, scheme),
                w_up: QuantLinear::from_tensor(&l.w_up, scheme),
                w_down: QuantLinear::from_tensor(&l.w_down, scheme),
                post_ffn_norm: l.post_ffn_norm.as_ref().map(|n| n.data.clone()),
            })
            .collect();

        let head_t = m.lm_head.as_ref().unwrap_or(&m.tok_embeddings);
        Self {
            scheme,
            format: QuantFormat::from(scheme),
            config: m.config.clone(),
            tok_embeddings: m.tok_embeddings.data.clone(),
            layers,
            norm: m.norm.data.clone(),
            lm_head: QuantLinear::from_tensor(head_t, scheme),
            gpu_runner: std::sync::OnceLock::new(),
        }
    }

    /// Quantize an FP32 `Transformer` into `QuantizedTransformer` (`Q8_0`).
    pub fn from_transformer(m: &Transformer) -> Self {
        Self::from_transformer_with_scheme(m, QuantScheme::Q8_0)
    }

    /// Quantize an FP32 `Transformer` into `QuantizedTransformer` (`Q4_0`, ~6.4x smaller projections).
    pub fn from_transformer_q4(m: &Transformer) -> Self {
        Self::from_transformer_with_scheme(m, QuantScheme::Q4_0)
    }

    /// Quantize an FP32 `Transformer` into `QuantizedTransformer` using native `Q4_K` super-blocks (~7.1x smaller projections).
    pub fn from_transformer_q4k(m: &Transformer) -> Self {
        let layers = m
            .layers
            .iter()
            .map(|l| QuantBlock {
                attn_norm: l.attn_norm.data.clone(),
                wq: QuantLinear::from_tensor_q4k(&l.wq),
                wk: QuantLinear::from_tensor_q4k(&l.wk),
                wv: QuantLinear::from_tensor_q4k(&l.wv),
                wo: QuantLinear::from_tensor_q4k(&l.wo),
                bq: l.bq.as_ref().map(|b| b.data.clone()),
                bk: l.bk.as_ref().map(|b| b.data.clone()),
                bv: l.bv.as_ref().map(|b| b.data.clone()),
                q_norm: l.q_norm.as_ref().map(|n| n.data.clone()),
                k_norm: l.k_norm.as_ref().map(|n| n.data.clone()),
                post_attn_norm: l.post_attn_norm.as_ref().map(|n| n.data.clone()),
                ffn_norm: l.ffn_norm.data.clone(),
                w_gate: QuantLinear::from_tensor_q4k(&l.w_gate),
                w_up: QuantLinear::from_tensor_q4k(&l.w_up),
                w_down: QuantLinear::from_tensor_q4k(&l.w_down),
                post_ffn_norm: l.post_ffn_norm.as_ref().map(|n| n.data.clone()),
            })
            .collect();

        let head_t = m.lm_head.as_ref().unwrap_or(&m.tok_embeddings);
        Self {
            scheme: QuantScheme::Q4_0,
            format: QuantFormat::Q4K,
            config: m.config.clone(),
            tok_embeddings: m.tok_embeddings.data.clone(),
            layers,
            norm: m.norm.data.clone(),
            lm_head: QuantLinear::from_tensor_q4k(head_t),
            gpu_runner: std::sync::OnceLock::new(),
        }
    }

    /// Load a GGUF v2/v3 file directly into a `QuantizedTransformer`, preserving native `Q4_K`
    /// (and `Q4_0` / `Q8_0`) weight blocks without expanding projections to FP32.
    pub fn from_gguf(
        path: &std::path::Path,
    ) -> Result<(Self, Option<crate::gguf::GgufTokenizer>), String> {
        crate::gguf::load_gguf_quantized(path)
    }

    /// Return the canonical precision label (`"q8_0"`, `"q4_0"`, or `"q4_k"`).
    pub fn quant_label(&self) -> &'static str {
        self.format.as_str()
    }

    /// Return total memory footprint in bytes across embeddings, quantized layers, and LM head.
    pub fn memory_bytes(&self) -> usize {
        let mut total = self.tok_embeddings.len() * 4 + self.norm.len() * 4 + self.lm_head.byte_size();
        for l in &self.layers {
            total += l.wq.byte_size()
                + l.wk.byte_size()
                + l.wv.byte_size()
                + l.wo.byte_size()
                + l.w_gate.byte_size()
                + l.w_up.byte_size()
                + l.w_down.byte_size();
        }
        total
    }

    /// Look up (and optionally scale) token embeddings `[tokens.len(), dim]`.
    pub fn embed_tokens(&self, tokens: &[i32]) -> Vec<f32> {
        let cfg = &self.config;
        let dim = cfg.dim;
        let mut x = vec![0.0f32; tokens.len() * dim];
        let emb_s = if cfg.embed_scale { (dim as f32).sqrt() } else { 1.0 };
        for (t, &tok) in tokens.iter().enumerate() {
            let tid = (tok.max(0) as usize).min(cfg.vocab_size - 1);
            let src = &self.tok_embeddings[tid * dim..(tid + 1) * dim];
            let dst = &mut x[t * dim..(t + 1) * dim];
            if cfg.embed_scale {
                for d in 0..dim {
                    dst[d] = src[d] * emb_s;
                }
            } else {
                dst.copy_from_slice(src);
            }
        }
        x
    }

    /// Build a combined multimodal embedding sequence by looking up text token embeddings and
    /// splicing each `[num_visual_tokens, dim]` visual slice at every `image_pad_id` placeholder.
    ///
    /// Returns `(embeddings, total_seq_len)` where `embeddings.len() == total_seq_len * config.dim`.
    pub fn build_multimodal_embeddings(
        &self,
        tokens: &[usize],
        image_pad_id: usize,
        visual_embeds: &[&[f32]],
    ) -> Result<(Vec<f32>, usize), String> {
        let dim = self.config.dim;
        for (idx, ve) in visual_embeds.iter().enumerate() {
            if ve.len() % dim != 0 {
                return Err(format!(
                    "visual_embeds[{idx}] length {} is not divisible by model dim {dim}",
                    ve.len()
                ));
            }
        }
        let i32_tokens: Vec<i32> = tokens
            .iter()
            .map(|&t| if t == image_pad_id { 0 } else { t as i32 })
            .collect();
        let tok_embeds = self.embed_tokens(&i32_tokens);
        let spliced = splice_visual_embeddings(&tok_embeds, tokens, image_pad_id, visual_embeds, dim);
        let seq_len = spliced.len() / dim;
        Ok((spliced, seq_len))
    }

    /// Run incremental KV-cached inference on `tokens` and return next-token logits.
    pub fn forward_infer(&self, tokens: &[i32], kv_cache: &mut KvCache) -> Result<Vec<f32>, String> {
        let seq_q = tokens.len();
        if seq_q == 0 {
            return Err("Empty token slice".into());
        }
        let x = self.embed_tokens(tokens);
        self.forward_infer_embeddings(&x, seq_q, kv_cache)
    }

    /// Run incremental KV-cached prefill on `tokens` WITHOUT computing `lm_head` logits
    /// (avoids wasted `lm_head` GEMM + 608 KB D2H copy on intermediate prefill chunks).
    pub fn forward_prefill_only(&self, tokens: &[i32], kv_cache: &mut KvCache) -> Result<(), String> {
        let seq_q = tokens.len();
        if seq_q == 0 {
            return Ok(());
        }
        let x = self.embed_tokens(tokens);
        let _ = self.forward_infer_embeddings_single_chunk(&x, seq_q, kv_cache, false)?;
        Ok(())
    }

    /// Zero-logit-copy single-token greedy decode step on GPU (returns `Some(next_tok)` when
    /// GPU-resident embeddings + CUDA Graph argmax are available, `None` otherwise).
    pub fn forward_decode_greedy_gpu(&self, token: i32, kv_cache: &mut KvCache) -> Option<i32> {
        if helium_kernels::get_backend() != helium_kernels::DeviceBackend::Cuda
            || !helium_kernels::cuda_available()
        {
            return None;
        }
        let pos_offset = kv_cache.len;
        if pos_offset + 1 > kv_cache.max_seq_len {
            return None;
        }
        let mu = self.gpu_runner.get_or_init(|| self.try_init_gpu_runner()).as_ref()?;
        let mut runner = mu.lock().unwrap_or_else(|e| e.into_inner());
        let next = runner.decode_greedy(token, pos_offset)?;
        kv_cache.len = pos_offset + 1;
        Some(next)
    }

    /// Multi-step async GPU greedy decode (`n_steps <= 16` consecutive tokens with ONE host sync).
    pub fn forward_decode_greedy_multi_gpu(
        &self,
        first_tok: i32,
        n_steps: usize,
        kv_cache: &mut KvCache,
    ) -> Option<Vec<i32>> {
        if helium_kernels::get_backend() != helium_kernels::DeviceBackend::Cuda
            || !helium_kernels::cuda_available()
        {
            return None;
        }
        let pos_offset = kv_cache.len;
        if n_steps == 0 || pos_offset + n_steps > kv_cache.max_seq_len {
            return None;
        }
        let mu = self.gpu_runner.get_or_init(|| self.try_init_gpu_runner()).as_ref()?;
        let mut runner = mu.lock().unwrap_or_else(|e| e.into_inner());
        let toks = runner.decode_greedy_multi(first_tok, pos_offset, n_steps)?;
        kv_cache.len = pos_offset + n_steps;
        Some(toks)
    }

    /// Multi-step async GPU greedy decode with an optional generation-only repetition penalty
    /// applied on-GPU inside the CUDA Graph (zero logit D2H copies).
    pub fn forward_decode_greedy_multi_pen_gpu(
        &self,
        first_tok: i32,
        n_steps: usize,
        gen_hist: &[i32],
        penalty: Option<f32>,
        kv_cache: &mut KvCache,
    ) -> Option<Vec<i32>> {
        let Some(p) = penalty else {
            return self.forward_decode_greedy_multi_gpu(first_tok, n_steps, kv_cache);
        };
        if helium_kernels::get_backend() != helium_kernels::DeviceBackend::Cuda
            || !helium_kernels::cuda_available()
        {
            return None;
        }
        let pos_offset = kv_cache.len;
        if n_steps == 0 || pos_offset + n_steps > kv_cache.max_seq_len {
            return None;
        }
        let mu = self.gpu_runner.get_or_init(|| self.try_init_gpu_runner()).as_ref()?;
        let mut runner = mu.lock().unwrap_or_else(|e| e.into_inner());
        let toks = runner.decode_greedy_multi_pen(first_tok, pos_offset, n_steps, gen_hist, p)?;
        kv_cache.len = pos_offset + n_steps;
        Some(toks)
    }

    /// Run a single batched verification pass for `tokens` (`<= 16`) and return `[vocab_size]`
    /// logits for **every** token position (used by speculative decoding).
    pub fn forward_infer_verify(
        &self,
        tokens: &[i32],
        kv_cache: &mut KvCache,
    ) -> Result<Vec<Vec<f32>>, String> {
        let seq_q = tokens.len();
        if seq_q == 0 {
            return Err("Empty token slice".into());
        }
        let pos_offset = kv_cache.len;
        let seq_kv = pos_offset + seq_q;
        if seq_kv > kv_cache.max_seq_len {
            return Err(format!(
                "Sequence length {seq_kv} exceeds max_seq_len {}",
                kv_cache.max_seq_len
            ));
        }
        if seq_q <= 16
            && helium_kernels::get_backend() == helium_kernels::DeviceBackend::Cuda
            && helium_kernels::cuda_available()
        {
            if let Some(mu) = self.gpu_runner.get_or_init(|| self.try_init_gpu_runner()) {
                let x = self.embed_tokens(tokens);
                let mut runner = mu.lock().unwrap_or_else(|e| e.into_inner());
                if let Some(flat) = runner.forward_verify(&x, seq_q, pos_offset) {
                    kv_cache.len = seq_kv;
                    let v = self.config.vocab_size;
                    return Ok((0..seq_q).map(|i| flat[i * v..(i + 1) * v].to_vec()).collect());
                }
            }
        }
        let mut all = Vec::with_capacity(seq_q);
        for &tok in tokens {
            all.push(self.forward_infer(&[tok], kv_cache)?);
        }
        Ok(all)
    }

    /// Default prefill chunk size (in tokens) to bound peak activation memory on long prompts.
    pub const PREFILL_CHUNK_SIZE: usize = 512;

    /// Run incremental KV-cached inference starting from pre-assembled `[seq_len, dim]` embeddings
    /// (e.g. text token embeddings spliced with visual token embeddings from `VisionEncoder`).
    /// Returns next-token logits `[vocab_size]` for the last position.
    ///
    /// Sequences longer than `PREFILL_CHUNK_SIZE` (512 tokens) are automatically processed in
    /// 512-token chunks so peak activation memory stays bounded while producing identical logits.
    pub fn forward_infer_embeddings(
        &self,
        hidden_embeds: &[f32],
        seq_len: usize,
        kv_cache: &mut KvCache,
    ) -> Result<Vec<f32>, String> {
        let chunk = if helium_kernels::get_backend() == helium_kernels::DeviceBackend::Cuda
            && helium_kernels::cuda_available()
        {
            2048
        } else {
            Self::PREFILL_CHUNK_SIZE
        };
        self.forward_infer_embeddings_chunked(hidden_embeds, seq_len, kv_cache, chunk)
    }

    /// Chunked variant of [`Self::forward_infer_embeddings`] with a configurable `chunk_size`.
    /// Intermediate chunks populate `kv_cache` and skip final RMSNorm + `lm_head`; only the
    /// final chunk computes and returns last-token logits `[vocab_size]`.
    pub fn forward_infer_embeddings_chunked(
        &self,
        hidden_embeds: &[f32],
        seq_len: usize,
        kv_cache: &mut KvCache,
        chunk_size: usize,
    ) -> Result<Vec<f32>, String> {
        if seq_len == 0 {
            return Err("Empty embedding sequence".into());
        }
        let dim = self.config.dim;
        if hidden_embeds.len() != seq_len * dim {
            return Err(format!(
                "Embedding buffer length {} does not match seq_len ({seq_len}) * dim ({dim})",
                hidden_embeds.len()
            ));
        }
        let total_seq_kv = kv_cache.len + seq_len;
        if total_seq_kv > kv_cache.max_seq_len {
            return Err(format!(
                "Sequence length {total_seq_kv} exceeds max_seq_len {}",
                kv_cache.max_seq_len
            ));
        }

        let step = chunk_size.max(1);
        let mut offset = 0usize;
        while offset < seq_len {
            let chunk_len = (seq_len - offset).min(step);
            let is_last = offset + chunk_len == seq_len;
            let chunk_slice = &hidden_embeds[offset * dim..(offset + chunk_len) * dim];
            let maybe_logits =
                self.forward_infer_embeddings_single_chunk(chunk_slice, chunk_len, kv_cache, is_last)?;
            if is_last {
                return Ok(maybe_logits.expect("last chunk always computes logits"));
            }
            offset += chunk_len;
        }
        unreachable!("seq_len > 0 guarantees at least one chunk")
    }

    fn cuda_weight_buf(
        w: &QuantLinear,
    ) -> Option<(helium_kernels::CudaDenseWeightKind, *const std::ffi::c_void, Option<Vec<u8>>)> {
        match w {
            QuantLinear::F32(l) => Some((
                helium_kernels::CudaDenseWeightKind::F32,
                l.data.as_ptr() as *const std::ffi::c_void,
                None,
            )),
            QuantLinear::Q4K(l) => Some((
                helium_kernels::CudaDenseWeightKind::Q4K,
                l.blocks.as_ptr() as *const std::ffi::c_void,
                None,
            )),
            QuantLinear::Q6K(l) => Some((
                helium_kernels::CudaDenseWeightKind::Q6K,
                l.blocks.as_ptr() as *const std::ffi::c_void,
                None,
            )),
            QuantLinear::BF16(l) => Some((
                helium_kernels::CudaDenseWeightKind::BF16,
                l.data.as_ptr() as *const std::ffi::c_void,
                None,
            )),
            QuantLinear::Q8(l) if l.in_dim % Q8_BLOCK_SIZE == 0 => {
                let q_bytes = l.q.len();
                let s_bytes = l.scales.len() * std::mem::size_of::<f32>();
                let mut packed = Vec::with_capacity(q_bytes + s_bytes);
                let q_u8 = unsafe {
                    std::slice::from_raw_parts(l.q.as_ptr() as *const u8, q_bytes)
                };
                let s_u8 = unsafe {
                    std::slice::from_raw_parts(l.scales.as_ptr() as *const u8, s_bytes)
                };
                packed.extend_from_slice(q_u8);
                packed.extend_from_slice(s_u8);
                let ptr = packed.as_ptr() as *const std::ffi::c_void;
                Some((helium_kernels::CudaDenseWeightKind::Q8_0, ptr, Some(packed)))
            }
            QuantLinear::Q8(_) | QuantLinear::Q4(_) => None,
        }
    }

    fn try_init_gpu_runner(&self) -> Option<std::sync::Mutex<helium_kernels::CudaDenseRunner>> {
        if helium_kernels::get_backend() != helium_kernels::DeviceBackend::Cuda
            || !helium_kernels::cuda_available()
        {
            return None;
        }
        let cfg = &self.config;
        if cfg.gemma.is_some() {
            return None;
        }
        let (lm_kind, lm_ptr, _lm_owned) = Self::cuda_weight_buf(&self.lm_head)?;
        let mut runner = helium_kernels::CudaDenseRunner::new(
            cfg.n_layers,
            cfg.dim,
            cfg.hidden_dim,
            cfg.n_heads,
            cfg.n_kv_heads,
            cfg.head_dim,
            cfg.vocab_size,
            cfg.max_seq_len,
            cfg.rms_norm_eps,
            cfg.rope_theta,
        )?;
        if let Some(inv_freq) = cfg.rope_inv_freq_f32() {
            if !runner.set_rope_freqs(&inv_freq, cfg.attn_scale()) {
                return None;
            }
        }
        for (i, l) in self.layers.iter().enumerate() {
            let (wq_k, wq_p, _wq_b) = Self::cuda_weight_buf(&l.wq)?;
            let (wk_k, wk_p, _wk_b) = Self::cuda_weight_buf(&l.wk)?;
            let (wv_k, wv_p, _wv_b) = Self::cuda_weight_buf(&l.wv)?;
            let (wo_k, wo_p, _wo_b) = Self::cuda_weight_buf(&l.wo)?;
            let (wg_k, wg_p, _wg_b) = Self::cuda_weight_buf(&l.w_gate)?;
            let (wu_k, wu_p, _wu_b) = Self::cuda_weight_buf(&l.w_up)?;
            let (wd_k, wd_p, _wd_b) = Self::cuda_weight_buf(&l.w_down)?;
            let ok = runner.upload_layer(
                i,
                &l.attn_norm,
                &l.ffn_norm,
                l.bq.as_deref(),
                l.bk.as_deref(),
                l.bv.as_deref(),
                l.q_norm.as_deref(),
                l.k_norm.as_deref(),
                (wq_k, wq_p),
                (wk_k, wk_p),
                (wv_k, wv_p),
                (wo_k, wo_p),
                (wg_k, wg_p),
                (wu_k, wu_p),
                (wd_k, wd_p),
            );
            if !ok {
                return None;
            }
        }
        if !runner.upload_head(&self.norm, (lm_kind, lm_ptr)) {
            return None;
        }
        let emb_scale = if cfg.embed_scale { (cfg.dim as f32).sqrt() } else { 1.0 };
        let _ = runner.upload_embeddings(&self.tok_embeddings, emb_scale);
        eprintln!(
            "[Helium CUDA] GPU-resident dense runner initialized ({} layers, dim={}, max_seq={}, format={})",
            cfg.n_layers, cfg.dim, cfg.max_seq_len, self.format.as_str()
        );
        Some(std::sync::Mutex::new(runner))
    }

    fn forward_infer_embeddings_single_chunk(
        &self,
        hidden_embeds: &[f32],
        seq_q: usize,
        kv_cache: &mut KvCache,
        compute_logits: bool,
    ) -> Result<Option<Vec<f32>>, String> {
        let cfg = &self.config;
        let dim = cfg.dim;
        let pos_offset = kv_cache.len;
        let seq_kv = pos_offset + seq_q;
        if seq_kv > kv_cache.max_seq_len {
            return Err(format!(
                "Sequence length {seq_kv} exceeds max_seq_len {}",
                kv_cache.max_seq_len
            ));
        }

        if helium_kernels::get_backend() == helium_kernels::DeviceBackend::Cuda
            && helium_kernels::cuda_available()
        {
            if let Some(mu) = self.gpu_runner.get_or_init(|| self.try_init_gpu_runner()) {
                let mut runner = mu.lock().unwrap_or_else(|e| e.into_inner());
                if let Some(res) = runner.forward_chunk(hidden_embeds, seq_q, pos_offset, compute_logits) {
                    kv_cache.len = seq_kv;
                    return Ok(res);
                }
            }
        }

        kv_cache.ensure_capacity(seq_kv);

        let q_dim = cfg.n_heads * cfg.head_dim;
        let kv_dim = cfg.n_kv_heads * cfg.head_dim;
        let scale = cfg.layer_attn_scale();
        let rope_freqs = cfg.rope_inv_freq_f32();
        let attn_cap = cfg.attn_logit_softcapping();

        let mut x = hidden_embeds.to_vec();

        let mut norm_buf = vec![0.0f32; seq_q * dim];
        let mut q = vec![0.0f32; seq_q * q_dim];
        let mut k = vec![0.0f32; seq_q * kv_dim];
        let mut v = vec![0.0f32; seq_q * kv_dim];
        let mut attn_out = vec![0.0f32; seq_q * q_dim];
        let mut proj_out = vec![0.0f32; seq_q * dim];
        let mut gate = vec![0.0f32; seq_q * cfg.hidden_dim];
        let mut up = vec![0.0f32; seq_q * cfg.hidden_dim];
        let mut swiglu = vec![0.0f32; seq_q * cfg.hidden_dim];

        let is_decode = seq_q == 1;

        for (layer_idx, l) in self.layers.iter().enumerate() {
            if is_decode {
                helium_kernels::decode_rmsnorm_f32(&x, &l.attn_norm, &mut norm_buf, 1, dim, cfg.rms_norm_eps);
            } else {
                helium_kernels::rmsnorm_fwd(&x, &l.attn_norm, &mut norm_buf, None, seq_q, dim, cfg.rms_norm_eps);
            }
            l.wq.matmul(&norm_buf, seq_q, &mut q);
            l.wk.matmul(&norm_buf, seq_q, &mut k);
            l.wv.matmul(&norm_buf, seq_q, &mut v);

            if let Some(bq) = &l.bq {
                for s in 0..seq_q {
                    for d in 0..q_dim { q[s * q_dim + d] += bq[d]; }
                }
            }
            if let Some(bk) = &l.bk {
                for s in 0..seq_q {
                    for d in 0..kv_dim { k[s * kv_dim + d] += bk[d]; }
                }
            }
            if let Some(bv) = &l.bv {
                for s in 0..seq_q {
                    for d in 0..kv_dim { v[s * kv_dim + d] += bv[d]; }
                }
            }

            if let Some(qn) = &l.q_norm {
                let mut tmp = vec![0.0f32; q.len()];
                if is_decode {
                    helium_kernels::decode_rmsnorm_f32(&q, qn, &mut tmp, cfg.n_heads, cfg.head_dim, cfg.rms_norm_eps);
                } else {
                    helium_kernels::rmsnorm_fwd(&q, qn, &mut tmp, None, seq_q * cfg.n_heads, cfg.head_dim, cfg.rms_norm_eps);
                }
                q.copy_from_slice(&tmp);
            }
            if let Some(kn) = &l.k_norm {
                let mut tmp = vec![0.0f32; k.len()];
                if is_decode {
                    helium_kernels::decode_rmsnorm_f32(&k, kn, &mut tmp, cfg.n_kv_heads, cfg.head_dim, cfg.rms_norm_eps);
                } else {
                    helium_kernels::rmsnorm_fwd(&k, kn, &mut tmp, None, seq_q * cfg.n_kv_heads, cfg.head_dim, cfg.rms_norm_eps);
                }
                k.copy_from_slice(&tmp);
            }

            let layer_theta = cfg.layer_rope_theta(layer_idx);
            let layer_freqs = if cfg.gemma_is_sliding(layer_idx) && cfg.gemma.as_ref().and_then(|g| g.rope_local_theta).is_some() {
                None
            } else {
                rope_freqs.as_deref()
            };
            if is_decode {
                helium_kernels::decode_rope_freqs_f32(&mut q, Some(&mut k), cfg.n_heads, cfg.n_kv_heads, cfg.head_dim, pos_offset, layer_theta, layer_freqs);
            } else {
                helium_kernels::rope_fwd_freqs(&mut q, Some(&mut k), 1, seq_q, cfg.n_heads, cfg.n_kv_heads, cfg.head_dim, pos_offset, layer_theta, layer_freqs);
            }

            let cache_off = pos_offset * kv_dim;
            kv_cache.k[layer_idx][cache_off..cache_off + seq_q * kv_dim].copy_from_slice(&k);
            kv_cache.v[layer_idx][cache_off..cache_off + seq_q * kv_dim].copy_from_slice(&v);

            let win = cfg.layer_sliding_window(layer_idx);
            if win > 0 || attn_cap.is_some() {
                crate::model::gemma_causal_gqa_fwd(
                    &q,
                    &kv_cache.k[layer_idx][..seq_kv * kv_dim],
                    &kv_cache.v[layer_idx][..seq_kv * kv_dim],
                    &mut attn_out,
                    None,
                    None,
                    1,
                    seq_q,
                    seq_kv,
                    pos_offset,
                    cfg.n_heads,
                    cfg.n_kv_heads,
                    cfg.head_dim,
                    scale,
                    win,
                    attn_cap,
                );
            } else if is_decode {
                helium_kernels::decode_gqa_attn_f32(
                    &q,
                    &kv_cache.k[layer_idx][..seq_kv * kv_dim],
                    &kv_cache.v[layer_idx][..seq_kv * kv_dim],
                    &mut attn_out,
                    seq_kv,
                    cfg.n_heads,
                    cfg.n_kv_heads,
                    cfg.head_dim,
                    scale,
                );
            } else {
                helium_kernels::causal_gqa_fwd(
                    &q,
                    &kv_cache.k[layer_idx][..seq_kv * kv_dim],
                    &kv_cache.v[layer_idx][..seq_kv * kv_dim],
                    &mut attn_out,
                    None,
                    1,
                    seq_q,
                    seq_kv,
                    cfg.n_heads,
                    cfg.n_kv_heads,
                    cfg.head_dim,
                    pos_offset,
                    scale,
                );
            }

            l.wo.matmul(&attn_out, seq_q, &mut proj_out);
            if let Some(pan) = &l.post_attn_norm {
                if is_decode {
                    helium_kernels::decode_rmsnorm_f32(&proj_out, pan, &mut norm_buf, 1, dim, cfg.rms_norm_eps);
                } else {
                    helium_kernels::rmsnorm_fwd(&proj_out, pan, &mut norm_buf, None, seq_q, dim, cfg.rms_norm_eps);
                }
                helium_kernels::vec_axpy(1.0, &norm_buf, &mut x);
            } else {
                helium_kernels::vec_axpy(1.0, &proj_out, &mut x);
            }

            if is_decode {
                helium_kernels::decode_rmsnorm_f32(&x, &l.ffn_norm, &mut norm_buf, 1, dim, cfg.rms_norm_eps);
            } else {
                helium_kernels::rmsnorm_fwd(&x, &l.ffn_norm, &mut norm_buf, None, seq_q, dim, cfg.rms_norm_eps);
            }
            l.w_gate.matmul(&norm_buf, seq_q, &mut gate);
            l.w_up.matmul(&norm_buf, seq_q, &mut up);
            if is_decode && cfg.act_fn == ActFn::Silu {
                helium_kernels::decode_swiglu_f32(&gate, &up, &mut swiglu);
            } else {
                gated_act_fwd(cfg.act_fn, &gate, &up, &mut swiglu);
            }
            l.w_down.matmul(&swiglu, seq_q, &mut proj_out);
            if let Some(pfn) = &l.post_ffn_norm {
                if is_decode {
                    helium_kernels::decode_rmsnorm_f32(&proj_out, pfn, &mut norm_buf, 1, dim, cfg.rms_norm_eps);
                } else {
                    helium_kernels::rmsnorm_fwd(&proj_out, pfn, &mut norm_buf, None, seq_q, dim, cfg.rms_norm_eps);
                }
                helium_kernels::vec_axpy(1.0, &norm_buf, &mut x);
            } else {
                helium_kernels::vec_axpy(1.0, &proj_out, &mut x);
            }
        }

        kv_cache.len = seq_kv;
        if !compute_logits {
            return Ok(None);
        }
        let last_x = &x[(seq_q - 1) * dim..seq_q * dim];
        let mut last_norm = vec![0.0f32; dim];
        helium_kernels::decode_rmsnorm_f32(last_x, &self.norm, &mut last_norm, 1, dim, cfg.rms_norm_eps);

        let mut logits = vec![0.0f32; cfg.vocab_size];
        self.lm_head.matmul(&last_norm, 1, &mut logits);
        if let Some(cap) = cfg.final_logit_softcapping() {
            crate::model::apply_softcap_inplace(&mut logits, cap);
        }
        Ok(Some(logits))
    }

    /// Run quantized Transformer layers + final RMSNorm (skipping `lm_head`), mean-pool across all
    /// sequence positions, and L2-normalize to a unit-norm `[dim]` embedding vector.
    pub fn forward_hidden_pooled(&self, tokens: &[usize]) -> Result<Vec<f32>, String> {
        let seq_q = tokens.len();
        if seq_q == 0 {
            return Err("Empty token slice".into());
        }
        let cfg = &self.config;
        if seq_q > cfg.max_seq_len {
            return Err(format!(
                "Sequence length {seq_q} exceeds max_seq_len {}",
                cfg.max_seq_len
            ));
        }

        let dim = cfg.dim;
        let q_dim = cfg.n_heads * cfg.head_dim;
        let kv_dim = cfg.n_kv_heads * cfg.head_dim;
        let scale = cfg.layer_attn_scale();
        let rope_freqs = cfg.rope_inv_freq_f32();
        let attn_cap = cfg.attn_logit_softcapping();

        let i32_tokens: Vec<i32> = tokens.iter().map(|&t| t as i32).collect();
        let mut x = self.embed_tokens(&i32_tokens);

        let mut norm_buf = vec![0.0f32; seq_q * dim];
        let mut q = vec![0.0f32; seq_q * q_dim];
        let mut k = vec![0.0f32; seq_q * kv_dim];
        let mut v = vec![0.0f32; seq_q * kv_dim];
        let mut attn_out = vec![0.0f32; seq_q * q_dim];
        let mut proj_out = vec![0.0f32; seq_q * dim];
        let mut gate = vec![0.0f32; seq_q * cfg.hidden_dim];
        let mut up = vec![0.0f32; seq_q * cfg.hidden_dim];
        let mut swiglu = vec![0.0f32; seq_q * cfg.hidden_dim];

        for (layer_idx, l) in self.layers.iter().enumerate() {
            helium_kernels::rmsnorm_fwd(&x, &l.attn_norm, &mut norm_buf, None, seq_q, dim, cfg.rms_norm_eps);
            l.wq.matmul(&norm_buf, seq_q, &mut q);
            l.wk.matmul(&norm_buf, seq_q, &mut k);
            l.wv.matmul(&norm_buf, seq_q, &mut v);

            if let Some(bq) = &l.bq {
                for s in 0..seq_q {
                    for d in 0..q_dim {
                        q[s * q_dim + d] += bq[d];
                    }
                }
            }
            if let Some(bk) = &l.bk {
                for s in 0..seq_q {
                    for d in 0..kv_dim {
                        k[s * kv_dim + d] += bk[d];
                    }
                }
            }
            if let Some(bv) = &l.bv {
                for s in 0..seq_q {
                    for d in 0..kv_dim {
                        v[s * kv_dim + d] += bv[d];
                    }
                }
            }

            if let Some(qn) = &l.q_norm {
                let mut tmp = vec![0.0f32; q.len()];
                helium_kernels::rmsnorm_fwd(&q, qn, &mut tmp, None, seq_q * cfg.n_heads, cfg.head_dim, cfg.rms_norm_eps);
                q.copy_from_slice(&tmp);
            }
            if let Some(kn) = &l.k_norm {
                let mut tmp = vec![0.0f32; k.len()];
                helium_kernels::rmsnorm_fwd(&k, kn, &mut tmp, None, seq_q * cfg.n_kv_heads, cfg.head_dim, cfg.rms_norm_eps);
                k.copy_from_slice(&tmp);
            }

            let layer_theta = cfg.layer_rope_theta(layer_idx);
            let layer_freqs = if cfg.gemma_is_sliding(layer_idx) && cfg.gemma.as_ref().and_then(|g| g.rope_local_theta).is_some() {
                None
            } else {
                rope_freqs.as_deref()
            };
            helium_kernels::rope_fwd_freqs(&mut q, Some(&mut k), 1, seq_q, cfg.n_heads, cfg.n_kv_heads, cfg.head_dim, 0, layer_theta, layer_freqs);
            let win = cfg.layer_sliding_window(layer_idx);
            if win > 0 || attn_cap.is_some() {
                crate::model::gemma_causal_gqa_fwd(&q, &k, &v, &mut attn_out, None, None, 1, seq_q, seq_q, 0, cfg.n_heads, cfg.n_kv_heads, cfg.head_dim, scale, win, attn_cap);
            } else {
                helium_kernels::causal_gqa_fwd(
                    &q,
                    &k,
                    &v,
                    &mut attn_out,
                    None,
                    1,
                    seq_q,
                    seq_q,
                    cfg.n_heads,
                    cfg.n_kv_heads,
                    cfg.head_dim,
                    0,
                    scale,
                );
            }

            l.wo.matmul(&attn_out, seq_q, &mut proj_out);
            if let Some(pan) = &l.post_attn_norm {
                helium_kernels::rmsnorm_fwd(&proj_out, pan, &mut norm_buf, None, seq_q, dim, cfg.rms_norm_eps);
                helium_kernels::vec_axpy(1.0, &norm_buf, &mut x);
            } else {
                helium_kernels::vec_axpy(1.0, &proj_out, &mut x);
            }

            helium_kernels::rmsnorm_fwd(&x, &l.ffn_norm, &mut norm_buf, None, seq_q, dim, cfg.rms_norm_eps);
            l.w_gate.matmul(&norm_buf, seq_q, &mut gate);
            l.w_up.matmul(&norm_buf, seq_q, &mut up);
            gated_act_fwd(cfg.act_fn, &gate, &up, &mut swiglu);
            l.w_down.matmul(&swiglu, seq_q, &mut proj_out);
            if let Some(pfn) = &l.post_ffn_norm {
                helium_kernels::rmsnorm_fwd(&proj_out, pfn, &mut norm_buf, None, seq_q, dim, cfg.rms_norm_eps);
                helium_kernels::vec_axpy(1.0, &norm_buf, &mut x);
            } else {
                helium_kernels::vec_axpy(1.0, &proj_out, &mut x);
            }
        }

        // Final RMSNorm over all sequence positions (skipping lm_head)
        helium_kernels::rmsnorm_fwd(&x, &self.norm, &mut norm_buf, None, seq_q, dim, cfg.rms_norm_eps);

        // Mean-pool over sequence positions
        let mut pooled = vec![0.0f32; dim];
        let inv_seq = 1.0 / (seq_q as f32);
        for s in 0..seq_q {
            let row = &norm_buf[s * dim..(s + 1) * dim];
            for d in 0..dim {
                pooled[d] += row[d];
            }
        }
        for v in &mut pooled {
            *v *= inv_seq;
        }

        // L2-normalize to unit norm
        let norm = pooled.iter().map(|v| v * v).sum::<f32>().sqrt();
        if norm > 1e-12 {
            let inv_norm = 1.0 / norm;
            for v in &mut pooled {
                *v *= inv_norm;
            }
        }

        Ok(pooled)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_chunked_prefill_matches_unchunked_logits() {
        let cfg = ModelConfig {
            vocab_size: 64,
            dim: 32,
            hidden_dim: 64,
            n_layers: 2,
            n_heads: 4,
            n_kv_heads: 2,
            head_dim: 8,
            max_seq_len: 1024,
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
        let tf = Transformer::new(cfg.clone(), 123).expect("init transformer");
        let q8 = QuantizedTransformer::from_transformer(&tf);

        // Test both 600 tokens (chunks 512 + 88) and 513 tokens (chunks 512 + 1 decode tail).
        for seq_len in [600usize, 513usize] {
            let tokens: Vec<i32> = (0..seq_len).map(|i| ((i * 17 + 5) % cfg.vocab_size) as i32).collect();
            let embeds = q8.embed_tokens(&tokens);

            let mut kv_chunked = KvCache::new(&cfg);
            let logits_chunked = q8
                .forward_infer_embeddings(&embeds, seq_len, &mut kv_chunked)
                .expect("chunked prefill");

            let mut kv_single = KvCache::new(&cfg);
            let logits_single = q8
                .forward_infer_embeddings_chunked(&embeds, seq_len, &mut kv_single, seq_len)
                .expect("single-shot prefill");

            assert_eq!(kv_chunked.len, seq_len);
            assert_eq!(kv_single.len, seq_len);
            assert_eq!(logits_chunked.len(), logits_single.len());

            let max_diff = logits_chunked
                .iter()
                .zip(logits_single.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(
                max_diff < 1e-5,
                "seq_len={seq_len}: chunked vs unchunked max logit diff {max_diff} >= 1e-5"
            );
        }
    }
}
