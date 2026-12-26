//! Frozen base weights: storage formats, the streaming HuggingFace loader, and the `.hsfq` converted format.
//!
//! ## `.hsfq` (Helium quantized safetensors) — single file
//! A valid safetensors file (inspectable with any safetensors tool) with
//! `__metadata__ = { "format": "helium-qwen3moe-hsfq", "version": "1", "linear_format": "nf4"|"bf16"|"f32",
//! "config_json": <verbatim HF config.json> }` and tensors named after the canonical HF names:
//! * NF4 linear `X.weight` → `X.weight.nf4` (U8 `[out, in/2]`, packed codes, low nibble = even element) and
//!   `X.weight.absmax` (F32 `[out, in/64]`). Linears with `in % 64 != 0` fall back to BF16 `X.weight`.
//! * BF16 / F32 linear → `X.weight` with that dtype.  Biases (if `attention_bias`) → F32 `X.bias`.
//! * Embeddings, `lm_head.weight` (absent when tied) and routers (`mlp.gate.weight`) → BF16.
//! * Norm weights → F32.  Experts always use per-expert names `mlp.experts.{e}.{gate,up,down}_proj`.
//! Tensors are written in canonical order (embed, then layer by layer, then norm, lm_head) so a GPU loader can
//! stream layer by layer with positioned reads. The data section is 64-byte aligned.

use crate::config::Qwen3MoeConfig;
use crate::mxfp4::{MxFp4Tensor, MXFP4_BLOCK};
use crate::nf4::{Nf4Tensor, NF4_BLOCK};
use crate::st::{bytes_to_bf16, bytes_to_f32, bf16_to_f32, Dtype, StCollection, StFile, StWriter};
use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;

/// 4-bit weight quantization scheme for GPU QLoRA / inference (`Nf4` = 4.5 bpw default, `MxFp4` = 4.25 bpw).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum WeightQuantFormat {
    #[default]
    Nf4,
    MxFp4,
}

impl WeightQuantFormat {
    pub fn name(self) -> &'static str {
        match self {
            Self::Nf4 => "nf4",
            Self::MxFp4 => "mxfp4",
        }
    }

    pub fn parse(s: &str) -> Result<Self, String> {
        match s.to_ascii_lowercase().as_str() {
            "nf4" => Ok(Self::Nf4),
            "mxfp4" | "fp4" => Ok(Self::MxFp4),
            o => Err(format!("unknown quantization format '{o}' (expected nf4 or mxfp4)")),
        }
    }

    /// Effective bits per weight (codes + per-block scales).
    pub fn bits_per_weight(self) -> f64 {
        match self {
            Self::Nf4 => 4.5,
            Self::MxFp4 => 4.25,
        }
    }

    /// Quantization block size along the input dimension.
    pub fn block_size(self) -> usize {
        match self {
            Self::Nf4 => NF4_BLOCK,
            Self::MxFp4 => MXFP4_BLOCK,
        }
    }

    pub fn to_linear_format(self) -> LinearFormat {
        match self {
            Self::Nf4 => LinearFormat::Nf4,
            Self::MxFp4 => LinearFormat::MxFp4,
        }
    }

    pub fn from_linear_format(fmt: LinearFormat) -> Option<Self> {
        match fmt {
            LinearFormat::Nf4 => Some(Self::Nf4),
            LinearFormat::MxFp4 => Some(Self::MxFp4),
            LinearFormat::Bf16 | LinearFormat::F32 => None,
        }
    }
}

/// How frozen linear (projection / expert / dense-MLP) weights are stored in memory.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LinearFormat {
    Nf4,
    MxFp4,
    Bf16,
    F32,
}

impl LinearFormat {
    pub fn name(self) -> &'static str {
        match self {
            LinearFormat::Nf4 => "nf4",
            LinearFormat::MxFp4 => "mxfp4",
            LinearFormat::Bf16 => "bf16",
            LinearFormat::F32 => "f32",
        }
    }
    pub fn parse(s: &str) -> Result<Self, String> {
        match s.to_ascii_lowercase().as_str() {
            "nf4" => Ok(Self::Nf4),
            "mxfp4" | "fp4" => Ok(Self::MxFp4),
            "bf16" => Ok(Self::Bf16),
            "f32" => Ok(Self::F32),
            o => Err(format!("unknown linear format '{o}' (expected nf4, mxfp4, bf16, or f32)")),
        }
    }
}

/// Weight payload of a frozen matrix `[out, in]`.
#[derive(Clone, Debug)]
pub enum WeightStore {
    Nf4(Nf4Tensor),
    MxFp4(MxFp4Tensor),
    Bf16(Vec<u16>),
    F32(Vec<f32>),
}

/// A frozen linear layer `y = x W^T (+ b)` with `W: [out, in]`.
#[derive(Clone, Debug)]
pub struct Linear {
    pub out_dim: usize,
    pub in_dim: usize,
    pub w: WeightStore,
    pub bias: Option<Vec<f32>>,
}

/// Max f32 elements dequantized at once inside a matmul (bounds scratch memory to 16 MB).
const CHUNK_ELEMS: usize = 4 << 20;

impl Linear {
    /// Build from f32 data in the requested format (NF4 falls back to BF16 when `in % 64 != 0`;
    /// MXFP4 falls back to BF16 when `in % 32 != 0`).
    pub fn from_f32(w: &[f32], out_dim: usize, in_dim: usize, fmt: LinearFormat) -> Result<Self, String> {
        let store = match fmt {
            LinearFormat::Nf4 if in_dim % NF4_BLOCK == 0 => WeightStore::Nf4(Nf4Tensor::quantize(w, out_dim, in_dim)?),
            LinearFormat::MxFp4 if in_dim > 0 && in_dim % MXFP4_BLOCK == 0 => WeightStore::MxFp4(MxFp4Tensor::quantize(w, out_dim, in_dim)?),
            LinearFormat::Nf4 | LinearFormat::MxFp4 | LinearFormat::Bf16 => {
                WeightStore::Bf16(w.iter().map(|&x| crate::st::f32_to_bf16(x)).collect())
            }
            LinearFormat::F32 => WeightStore::F32(w.to_vec()),
        };
        Ok(Self { out_dim, in_dim, w: store, bias: None })
    }

    pub fn format_name(&self) -> &'static str {
        match self.w {
            WeightStore::Nf4(_) => "nf4",
            WeightStore::MxFp4(_) => "mxfp4",
            WeightStore::Bf16(_) => "bf16",
            WeightStore::F32(_) => "f32",
        }
    }

    /// Dequantize rows `[r0, r1)` into `out`.
    pub fn rows_f32(&self, r0: usize, r1: usize, out: &mut [f32]) {
        let k = self.in_dim;
        match &self.w {
            WeightStore::Nf4(q) => q.dequant_rows(r0, r1, out),
            WeightStore::MxFp4(q) => q.dequant_rows(r0, r1, out),
            WeightStore::Bf16(b) => {
                for (o, &x) in out[..(r1 - r0) * k].iter_mut().zip(&b[r0 * k..r1 * k]) {
                    *o = bf16_to_f32(x);
                }
            }
            WeightStore::F32(f) => out[..(r1 - r0) * k].copy_from_slice(&f[r0 * k..r1 * k]),
        }
    }

    /// Full f32 copy of the (dequantized) weight.
    pub fn to_f32(&self) -> Vec<f32> {
        let mut o = vec![0.0; self.out_dim * self.in_dim];
        self.rows_f32(0, self.out_dim, &mut o);
        o
    }

    fn rows_per_chunk(&self) -> usize {
        (CHUNK_ELEMS / self.in_dim.max(1)).clamp(1, self.out_dim.max(1))
    }

    /// `y[n, out] = x[n, in] W^T (+ bias)` (overwrites `y`).
    pub fn forward(&self, x: &[f32], n: usize, y: &mut [f32]) {
        let (k, o) = (self.in_dim, self.out_dim);
        assert!(x.len() >= n * k && y.len() >= n * o);
        if n == 0 {
            return;
        }
        let rc = self.rows_per_chunk();
        if let WeightStore::F32(w) = &self.w {
            helium_kernels::sgemm(false, true, n, o, k, 1.0, &x[..n * k], w, 0.0, &mut y[..n * o]);
        } else if rc >= o {
            let mut wf = vec![0.0f32; o * k];
            self.rows_f32(0, o, &mut wf);
            helium_kernels::sgemm(false, true, n, o, k, 1.0, &x[..n * k], &wf, 0.0, &mut y[..n * o]);
        } else {
            let mut wf = vec![0.0f32; rc * k];
            let mut tmp = vec![0.0f32; n * rc];
            let mut r0 = 0;
            while r0 < o {
                let r1 = (r0 + rc).min(o);
                let m = r1 - r0;
                self.rows_f32(r0, r1, &mut wf);
                helium_kernels::sgemm(false, true, n, m, k, 1.0, &x[..n * k], &wf[..m * k], 0.0, &mut tmp[..n * m]);
                for i in 0..n {
                    y[i * o + r0..i * o + r1].copy_from_slice(&tmp[i * m..(i + 1) * m]);
                }
                r0 = r1;
            }
        }
        if let Some(b) = &self.bias {
            for i in 0..n {
                for (yv, bv) in y[i * o..(i + 1) * o].iter_mut().zip(b) {
                    *yv += bv;
                }
            }
        }
    }

    /// `dx[n, in] += dy[n, out] W` (gradient w.r.t. the input through the frozen weight).
    pub fn backward_dx(&self, dy: &[f32], n: usize, dx: &mut [f32]) {
        let (k, o) = (self.in_dim, self.out_dim);
        assert!(dy.len() >= n * o && dx.len() >= n * k);
        if n == 0 {
            return;
        }
        let rc = self.rows_per_chunk();
        if let WeightStore::F32(w) = &self.w {
            helium_kernels::sgemm(false, false, n, k, o, 1.0, &dy[..n * o], w, 1.0, &mut dx[..n * k]);
        } else if rc >= o {
            let mut wf = vec![0.0f32; o * k];
            self.rows_f32(0, o, &mut wf);
            helium_kernels::sgemm(false, false, n, k, o, 1.0, &dy[..n * o], &wf, 1.0, &mut dx[..n * k]);
        } else {
            let mut wf = vec![0.0f32; rc * k];
            let mut dyc = vec![0.0f32; n * rc];
            let mut r0 = 0;
            while r0 < o {
                let r1 = (r0 + rc).min(o);
                let m = r1 - r0;
                self.rows_f32(r0, r1, &mut wf);
                for i in 0..n {
                    dyc[i * m..(i + 1) * m].copy_from_slice(&dy[i * o + r0..i * o + r1]);
                }
                helium_kernels::sgemm(false, false, n, k, m, 1.0, &dyc[..n * m], &wf[..m * k], 1.0, &mut dx[..n * k]);
                r0 = r1;
            }
        }
    }

    /// Bytes of weight storage.
    pub fn nbytes(&self) -> usize {
        match &self.w {
            WeightStore::Nf4(q) => q.nbytes(),
            WeightStore::MxFp4(q) => q.nbytes(),
            WeightStore::Bf16(b) => b.len() * 2,
            WeightStore::F32(f) => f.len() * 4,
        }
    }
}

/// Attention block weights of one layer.
#[derive(Clone, Debug)]
pub struct AttnWeights {
    pub q_proj: Linear,
    pub k_proj: Linear,
    pub v_proj: Linear,
    pub o_proj: Linear,
    /// Per-head Q/K RMSNorm weights (`Some` when `cfg.has_qk_norm`, `None` for Llama / Qwen2 / Mistral).
    pub q_norm: Option<Vec<f32>>,
    pub k_norm: Option<Vec<f32>>,
}

/// SwiGLU MLP weights (dense MLP or one expert).
#[derive(Clone, Debug)]
pub struct MlpWeights {
    pub gate_proj: Linear,
    pub up_proj: Linear,
    pub down_proj: Linear,
}

/// Sparse MoE block: router (BF16) + experts.
#[derive(Clone, Debug)]
pub struct MoeWeights {
    /// `mlp.gate.weight [num_experts, hidden]`, BF16.
    pub router: Linear,
    pub experts: Vec<MlpWeights>,
}

#[derive(Clone, Debug)]
pub enum FfnWeights {
    Dense(MlpWeights),
    Moe(MoeWeights),
}

#[derive(Clone, Debug)]
pub struct LayerWeights {
    pub input_layernorm: Vec<f32>,
    pub post_attention_layernorm: Vec<f32>,
    pub attn: AttnWeights,
    pub ffn: FfnWeights,
}

/// All frozen weights of a Qwen3-MoE causal LM.
#[derive(Clone, Debug)]
pub struct Qwen3MoeWeights {
    pub config: Qwen3MoeConfig,
    /// `model.embed_tokens.weight [vocab, hidden]`, BF16 store.
    pub embed: Linear,
    pub layers: Vec<LayerWeights>,
    pub norm: Vec<f32>,
    /// `lm_head.weight` (None when tied to the embedding).
    pub lm_head: Option<Linear>,
    pub linear_format: LinearFormat,
}

impl Qwen3MoeWeights {
    pub fn lm_head(&self) -> &Linear {
        self.lm_head.as_ref().unwrap_or(&self.embed)
    }

    /// Total bytes of resident weight storage.
    pub fn nbytes(&self) -> usize {
        let mut t = self.embed.nbytes() + self.norm.len() * 4 + self.lm_head.as_ref().map_or(0, |l| l.nbytes());
        for l in &self.layers {
            t += (l.input_layernorm.len() + l.post_attention_layernorm.len()) * 4;
            let a = &l.attn;
            t += a.q_proj.nbytes() + a.k_proj.nbytes() + a.v_proj.nbytes() + a.o_proj.nbytes();
            t += (a.q_norm.as_ref().map_or(0, Vec::len) + a.k_norm.as_ref().map_or(0, Vec::len)) * 4;
            match &l.ffn {
                FfnWeights::Dense(m) => t += m.gate_proj.nbytes() + m.up_proj.nbytes() + m.down_proj.nbytes(),
                FfnWeights::Moe(m) => {
                    t += m.router.nbytes();
                    for e in &m.experts {
                        t += e.gate_proj.nbytes() + e.up_proj.nbytes() + e.down_proj.nbytes();
                    }
                }
            }
        }
        t
    }

    /// Load a HuggingFace checkpoint directory (config.json + safetensors, sharded or not), quantizing
    /// linear weights to `fmt` one tensor at a time.
    pub fn load_hf_dir(dir: &Path, fmt: LinearFormat) -> Result<Self, String> {
        let cfg = Qwen3MoeConfig::from_file(&dir.join("config.json"))?;
        let mut src = HfSource::open(dir, &cfg)?;
        let w = build(&cfg, &mut src, fmt)?;
        src.check_all_used()?;
        Ok(w)
    }

    /// Load a `.hsfq` file written by [`convert_hf_to_hsfq`].
    pub fn load_hsfq(path: &Path) -> Result<Self, String> {
        let f = StFile::open(path)?;
        if f.metadata.get("format").map(|s| s.as_str()) != Some(HSFQ_FORMAT) {
            return Err(format!("{}: not a helium hsfq file", path.display()));
        }
        let cfg = Qwen3MoeConfig::from_json_str(f.metadata.get("config_json").ok_or("hsfq: missing config_json")?)?;
        let fmt = LinearFormat::parse(f.metadata.get("linear_format").map(|s| s.as_str()).unwrap_or("?"))?;
        let mut src = HsfqSource { f };
        build(&cfg, &mut src, fmt)
    }
}

/// Kind of a canonical tensor.
#[derive(Clone, Debug, PartialEq)]
pub enum TensorKind {
    /// Frozen linear weight `[out, in]` → NF4/BF16/F32 per `LinearFormat`.
    Linear { out: usize, inp: usize },
    /// Bias `[dim]` → F32.
    Bias { dim: usize },
    /// Embedding / lm_head / router `[rows, cols]` → BF16.
    Bf16 { rows: usize, cols: usize },
    /// Norm weight `[dim]` → F32.
    Norm { dim: usize },
}

/// The canonical (HF-named) tensor list of a config, in on-disk / load order.
pub fn canonical_tensors(cfg: &Qwen3MoeConfig) -> Vec<(String, TensorKind)> {
    let (h, v) = (cfg.hidden_size, cfg.vocab_size);
    let mut t = vec![("model.embed_tokens.weight".to_string(), TensorKind::Bf16 { rows: v, cols: h })];
    for i in 0..cfg.num_hidden_layers {
        let p = format!("model.layers.{i}");
        t.push((format!("{p}.input_layernorm.weight"), TensorKind::Norm { dim: h }));
        for (proj, out, inp, has_bias) in [
            ("q_proj", cfg.q_dim(), h, cfg.has_qkv_bias()),
            ("k_proj", cfg.kv_dim(), h, cfg.has_qkv_bias()),
            ("v_proj", cfg.kv_dim(), h, cfg.has_qkv_bias()),
            ("o_proj", h, cfg.q_dim(), cfg.has_o_bias()),
        ] {
            t.push((format!("{p}.self_attn.{proj}.weight"), TensorKind::Linear { out, inp }));
            if has_bias {
                t.push((format!("{p}.self_attn.{proj}.bias"), TensorKind::Bias { dim: out }));
            }
        }
        if cfg.has_qk_norm {
            t.push((format!("{p}.self_attn.q_norm.weight"), TensorKind::Norm { dim: cfg.head_dim }));
            t.push((format!("{p}.self_attn.k_norm.weight"), TensorKind::Norm { dim: cfg.head_dim }));
        }
        t.push((format!("{p}.post_attention_layernorm.weight"), TensorKind::Norm { dim: h }));
        if cfg.is_sparse_layer(i) {
            let im = cfg.moe_intermediate_size;
            t.push((format!("{p}.mlp.gate.weight"), TensorKind::Bf16 { rows: cfg.num_experts, cols: h }));
            for e in 0..cfg.num_experts {
                t.push((format!("{p}.mlp.experts.{e}.gate_proj.weight"), TensorKind::Linear { out: im, inp: h }));
                t.push((format!("{p}.mlp.experts.{e}.up_proj.weight"), TensorKind::Linear { out: im, inp: h }));
                t.push((format!("{p}.mlp.experts.{e}.down_proj.weight"), TensorKind::Linear { out: h, inp: im }));
            }
        } else {
            let im = cfg.intermediate_size;
            t.push((format!("{p}.mlp.gate_proj.weight"), TensorKind::Linear { out: im, inp: h }));
            t.push((format!("{p}.mlp.up_proj.weight"), TensorKind::Linear { out: im, inp: h }));
            t.push((format!("{p}.mlp.down_proj.weight"), TensorKind::Linear { out: h, inp: im }));
        }
    }
    t.push(("model.norm.weight".to_string(), TensorKind::Norm { dim: h }));
    if !cfg.tie_word_embeddings {
        t.push(("lm_head.weight".to_string(), TensorKind::Bf16 { rows: v, cols: h }));
    }
    t
}

/// A source of canonical tensors.
pub trait WeightSource {
    fn linear(&mut self, name: &str, out: usize, inp: usize, fmt: LinearFormat) -> Result<Linear, String>;
    fn f32_vec(&mut self, name: &str, len: usize) -> Result<Vec<f32>, String>;
    fn bf16_mat(&mut self, name: &str, rows: usize, cols: usize) -> Result<Vec<u16>, String>;
}

fn build(cfg: &Qwen3MoeConfig, src: &mut dyn WeightSource, fmt: LinearFormat) -> Result<Qwen3MoeWeights, String> {
    let (h, v) = (cfg.hidden_size, cfg.vocab_size);
    let bf16_lin = |w: Vec<u16>, out: usize, inp: usize| Linear { out_dim: out, in_dim: inp, w: WeightStore::Bf16(w), bias: None };
    let embed = bf16_lin(src.bf16_mat("model.embed_tokens.weight", v, h)?, v, h);
    let mut layers = Vec::with_capacity(cfg.num_hidden_layers);
    for i in 0..cfg.num_hidden_layers {
        let p = format!("model.layers.{i}");
        let mut lin = |name: &str, out: usize, inp: usize, bias: bool| -> Result<Linear, String> {
            let mut l = src.linear(&format!("{p}.{name}.weight"), out, inp, fmt)?;
            if bias {
                l.bias = Some(src.f32_vec(&format!("{p}.{name}.bias"), out)?);
            }
            Ok(l)
        };
        let (qkv_b, o_b) = (cfg.has_qkv_bias(), cfg.has_o_bias());
        let q_proj = lin("self_attn.q_proj", cfg.q_dim(), h, qkv_b)?;
        let k_proj = lin("self_attn.k_proj", cfg.kv_dim(), h, qkv_b)?;
        let v_proj = lin("self_attn.v_proj", cfg.kv_dim(), h, qkv_b)?;
        let o_proj = lin("self_attn.o_proj", h, cfg.q_dim(), o_b)?;
        let ffn = if cfg.is_sparse_layer(i) {
            let im = cfg.moe_intermediate_size;
            let mut experts = Vec::with_capacity(cfg.num_experts);
            for e in 0..cfg.num_experts {
                experts.push(MlpWeights {
                    gate_proj: lin(&format!("mlp.experts.{e}.gate_proj"), im, h, false)?,
                    up_proj: lin(&format!("mlp.experts.{e}.up_proj"), im, h, false)?,
                    down_proj: lin(&format!("mlp.experts.{e}.down_proj"), h, im, false)?,
                });
            }
            let router = bf16_lin(src.bf16_mat(&format!("{p}.mlp.gate.weight"), cfg.num_experts, h)?, cfg.num_experts, h);
            FfnWeights::Moe(MoeWeights { router, experts })
        } else {
            let im = cfg.intermediate_size;
            FfnWeights::Dense(MlpWeights {
                gate_proj: lin("mlp.gate_proj", im, h, false)?,
                up_proj: lin("mlp.up_proj", im, h, false)?,
                down_proj: lin("mlp.down_proj", h, im, false)?,
            })
        };
        layers.push(LayerWeights {
            input_layernorm: src.f32_vec(&format!("{p}.input_layernorm.weight"), h)?,
            post_attention_layernorm: src.f32_vec(&format!("{p}.post_attention_layernorm.weight"), h)?,
            attn: AttnWeights {
                q_proj,
                k_proj,
                v_proj,
                o_proj,
                q_norm: if cfg.has_qk_norm { Some(src.f32_vec(&format!("{p}.self_attn.q_norm.weight"), cfg.head_dim)?) } else { None },
                k_norm: if cfg.has_qk_norm { Some(src.f32_vec(&format!("{p}.self_attn.k_norm.weight"), cfg.head_dim)?) } else { None },
            },
            ffn,
        });
    }
    let norm = src.f32_vec("model.norm.weight", h)?;
    let lm_head = if cfg.tie_word_embeddings { None } else { Some(bf16_lin(src.bf16_mat("lm_head.weight", v, h)?, v, h)) };
    Ok(Qwen3MoeWeights { config: cfg.clone(), embed, layers, norm, lm_head, linear_format: fmt })
}

pub(crate) fn check_finite(name: &str, v: &[f32]) -> Result<(), String> {
    if let Some(i) = v.iter().position(|x| !x.is_finite()) {
        return Err(format!("tensor {name}: non-finite value {} at element {i}", v[i]));
    }
    Ok(())
}

/// Streaming reader of a HuggingFace checkpoint that maps canonical names onto what is on disk
/// (per-expert names, or transformers-v5 fused `mlp.experts.gate_up_proj [E, 2I, H]` / `down_proj [E, H, I]`).
pub struct HfSource {
    pub st: StCollection,
    used: BTreeSet<String>,
    tie_word_embeddings: bool,
}

impl HfSource {
    pub fn open(dir: &Path, cfg: &Qwen3MoeConfig) -> Result<Self, String> {
        Ok(Self { st: StCollection::open_dir(dir)?, used: BTreeSet::new(), tie_word_embeddings: cfg.tie_word_embeddings })
    }

    /// Error if the checkpoint contains tensors we did not consume (unsupported features).
    pub fn check_all_used(&self) -> Result<(), String> {
        let unused: Vec<&String> = self
            .st
            .names()
            .filter(|n| {
                !self.used.contains(*n)
                    && !n.ends_with("rotary_emb.inv_freq")
                    && !(self.tie_word_embeddings && n.as_str() == "lm_head.weight")
            })
            .collect();
        if !unused.is_empty() {
            return Err(format!(
                "checkpoint contains {} unexpected tensors (unsupported architecture feature?), e.g. {:?}",
                unused.len(),
                &unused[..unused.len().min(5)]
            ));
        }
        Ok(())
    }

    /// Read a canonical tensor as f32 (resolving fused expert layouts). Returns (data, shape-as-2D).
    pub fn read_f32(&mut self, name: &str, expect: &[usize]) -> Result<Vec<f32>, String> {
        let numel: usize = expect.iter().product();
        if self.st.has(name) {
            let info = self.st.info(name)?;
            if info.shape != expect {
                return Err(format!("tensor {name}: shape {:?}, expected {expect:?}", info.shape));
            }
            self.used.insert(name.to_string());
            let d = self.st.file_of(name)?.read_f32(name)?;
            check_finite(name, &d)?;
            return Ok(d);
        }
        // fused experts: model.layers.{i}.mlp.experts.{e}.{gate,up,down}_proj.weight
        if let Some((prefix, rest)) = name.split_once(".mlp.experts.") {
            let mut it = rest.splitn(2, '.');
            let e: usize = it.next().and_then(|s| s.parse().ok()).ok_or_else(|| format!("bad expert name {name}"))?;
            let proj = it.next().unwrap_or("");
            let (fused, part) = match proj {
                "gate_proj.weight" => (format!("{prefix}.mlp.experts.gate_up_proj"), 0usize),
                "up_proj.weight" => (format!("{prefix}.mlp.experts.gate_up_proj"), 1),
                "down_proj.weight" => (format!("{prefix}.mlp.experts.down_proj"), 2),
                _ => return Err(format!("tensor {name} not found")),
            };
            if !self.st.has(&fused) {
                return Err(format!("tensor '{name}' not found (neither per-expert nor fused '{fused}')"));
            }
            let info = self.st.info(&fused)?.clone();
            let (o, i) = (expect[0], expect[1]);
            let per_expert = if part == 2 { o * i } else { 2 * o * i };
            let want_shape: Vec<usize> = if part == 2 { vec![info.shape[0], o, i] } else { vec![info.shape[0], 2 * o, i] };
            if info.shape.len() != 3 || info.shape[1..] != want_shape[1..] || e >= info.shape[0] {
                return Err(format!("fused tensor {fused}: shape {:?} incompatible with {name}", info.shape));
            }
            let off = e * per_expert + if part == 1 { o * i } else { 0 };
            self.used.insert(fused.clone());
            let d = self.st.file_of(&fused)?.read_f32_range(&fused, off, numel)?;
            check_finite(name, &d)?;
            return Ok(d);
        }
        Err(format!("tensor '{name}' not found in checkpoint"))
    }

    fn read_bf16(&mut self, name: &str, rows: usize, cols: usize) -> Result<Vec<u16>, String> {
        let info = self.st.info(name)?.clone();
        if info.shape != [rows, cols] {
            return Err(format!("tensor {name}: shape {:?}, expected [{rows}, {cols}]", info.shape));
        }
        self.used.insert(name.to_string());
        let raw = self.st.file_of(name)?.read_bytes(name)?;
        if info.dtype != Dtype::BF16 {
            check_finite(name, &bytes_to_f32(&raw, info.dtype)?)?;
        }
        bytes_to_bf16(&raw, info.dtype)
    }
}

impl WeightSource for HfSource {
    fn linear(&mut self, name: &str, out: usize, inp: usize, fmt: LinearFormat) -> Result<Linear, String> {
        let d = self.read_f32(name, &[out, inp])?;
        Linear::from_f32(&d, out, inp, fmt)
    }
    fn f32_vec(&mut self, name: &str, len: usize) -> Result<Vec<f32>, String> {
        self.read_f32(name, &[len])
    }
    fn bf16_mat(&mut self, name: &str, rows: usize, cols: usize) -> Result<Vec<u16>, String> {
        self.read_bf16(name, rows, cols)
    }
}

pub const HSFQ_FORMAT: &str = "helium-qwen3moe-hsfq";

/// Summary metadata of an `.hsfq` checkpoint (without reading tensor payloads).
#[derive(Clone, Debug)]
pub struct HsfqInfo {
    pub format: String,
    pub version: String,
    pub linear_format: LinearFormat,
    pub config: Qwen3MoeConfig,
    pub num_tensors: usize,
    pub file_bytes: u64,
}

/// Inspect an `.hsfq` file header without loading tensor payloads.
pub fn inspect_hsfq(path: &Path) -> Result<HsfqInfo, String> {
    let f = StFile::open(path)?;
    let format = f.metadata.get("format").cloned().unwrap_or_default();
    if format != HSFQ_FORMAT {
        return Err(format!("{}: not a helium hsfq file (format='{format}')", path.display()));
    }
    let version = f.metadata.get("version").cloned().unwrap_or_else(|| "1".into());
    let linear_format = LinearFormat::parse(f.metadata.get("linear_format").map(|s| s.as_str()).unwrap_or("?"))?;
    let config = Qwen3MoeConfig::from_json_str(f.metadata.get("config_json").ok_or("hsfq: missing config_json")?)?;
    let file_bytes = std::fs::metadata(path).map(|m| m.len()).unwrap_or(0);
    Ok(HsfqInfo { format, version, linear_format, config, num_tensors: f.tensors.len(), file_bytes })
}

struct HsfqSource {
    f: StFile,
}

impl WeightSource for HsfqSource {
    fn linear(&mut self, name: &str, out: usize, inp: usize, _fmt: LinearFormat) -> Result<Linear, String> {
        let nf = format!("{name}.nf4");
        if let Some(info) = self.f.info(&nf) {
            if info.shape != [out, inp / 2] {
                return Err(format!("hsfq {nf}: bad shape {:?}", info.shape));
            }
            let codes = self.f.read_bytes(&nf)?;
            let absmax = self.f.read_f32(&format!("{name}.absmax"))?;
            if absmax.len() != out * inp / NF4_BLOCK {
                return Err(format!("hsfq {name}.absmax: bad length"));
            }
            return Ok(Linear { out_dim: out, in_dim: inp, w: WeightStore::Nf4(Nf4Tensor { out_dim: out, in_dim: inp, codes, absmax }), bias: None });
        }
        let mx = format!("{name}.mxfp4");
        if let Some(info) = self.f.info(&mx) {
            if info.shape != [out, inp / 2] {
                return Err(format!("hsfq {mx}: bad shape {:?}", info.shape));
            }
            let codes = self.f.read_bytes(&mx)?;
            let sc_name = format!("{name}.e8m0");
            let sc_info = self.f.info(&sc_name).ok_or_else(|| format!("hsfq: {sc_name} missing"))?;
            if sc_info.shape != [out, inp / MXFP4_BLOCK] || sc_info.dtype != Dtype::U8 {
                return Err(format!("hsfq {sc_name}: bad shape/dtype {:?} {:?}", sc_info.shape, sc_info.dtype));
            }
            let scales = self.f.read_bytes(&sc_name)?;
            return Ok(Linear { out_dim: out, in_dim: inp, w: WeightStore::MxFp4(MxFp4Tensor { out_dim: out, in_dim: inp, codes, scales }), bias: None });
        }
        let info = self.f.info(name).ok_or_else(|| format!("hsfq: tensor {name} missing"))?.clone();
        if info.shape != [out, inp] {
            return Err(format!("hsfq {name}: bad shape {:?}", info.shape));
        }
        let raw = self.f.read_bytes(name)?;
        let w = match info.dtype {
            Dtype::BF16 => WeightStore::Bf16(bytes_to_bf16(&raw, Dtype::BF16)?),
            Dtype::F32 => WeightStore::F32(bytes_to_f32(&raw, Dtype::F32)?),
            d => return Err(format!("hsfq {name}: unexpected dtype {d:?}")),
        };
        Ok(Linear { out_dim: out, in_dim: inp, w, bias: None })
    }
    fn f32_vec(&mut self, name: &str, len: usize) -> Result<Vec<f32>, String> {
        let v = self.f.read_f32(name)?;
        if v.len() != len {
            return Err(format!("hsfq {name}: length {} != {len}", v.len()));
        }
        Ok(v)
    }
    fn bf16_mat(&mut self, name: &str, rows: usize, cols: usize) -> Result<Vec<u16>, String> {
        let info = self.f.info(name).ok_or_else(|| format!("hsfq: tensor {name} missing"))?;
        if info.shape != [rows, cols] || info.dtype != Dtype::BF16 {
            return Err(format!("hsfq {name}: expected BF16 [{rows},{cols}]"));
        }
        bytes_to_bf16(&self.f.read_bytes(name)?, Dtype::BF16)
    }
}

/// Convert a HuggingFace checkpoint directory to a single `.hsfq` file. Checkpoints with an index (or a single
/// `model.safetensors`) go through the parallel streaming converter ([`crate::convert`], NF4 quantization on
/// all cores, byte-identical output); others use [`convert_hf_to_hsfq_serial`]. Returns bytes written.
pub fn convert_hf_to_hsfq(src_dir: &Path, out: &Path, fmt: LinearFormat) -> Result<u64, String> {
    if src_dir.join("model.safetensors.index.json").is_file() || src_dir.join("model.safetensors").is_file() {
        let o = crate::convert::StreamOpts { fmt, ..Default::default() };
        return crate::convert::convert_local_dir(src_dir, out, &o).map(|r| r.bytes_written);
    }
    convert_hf_to_hsfq_serial(src_dir, out, fmt)
}

/// `.hsfq` header plan (tensor name, dtype, shape in canonical order) + metadata for a config.
pub(crate) fn hsfq_plan(cfg: &Qwen3MoeConfig, fmt: LinearFormat) -> (Vec<(String, Dtype, Vec<usize>)>, BTreeMap<String, String>) {
    let canon = canonical_tensors(cfg);
    let mut plan = Vec::new();
    for (name, kind) in &canon {
        match kind {
            TensorKind::Linear { out, inp } => match fmt {
                LinearFormat::Nf4 if inp % NF4_BLOCK == 0 => {
                    plan.push((format!("{name}.nf4"), Dtype::U8, vec![*out, inp / 2]));
                    plan.push((format!("{name}.absmax"), Dtype::F32, vec![*out, inp / NF4_BLOCK]));
                }
                LinearFormat::MxFp4 if *inp > 0 && inp % MXFP4_BLOCK == 0 => {
                    plan.push((format!("{name}.mxfp4"), Dtype::U8, vec![*out, inp / 2]));
                    plan.push((format!("{name}.e8m0"), Dtype::U8, vec![*out, inp / MXFP4_BLOCK]));
                }
                LinearFormat::F32 => plan.push((name.clone(), Dtype::F32, vec![*out, *inp])),
                _ => plan.push((name.clone(), Dtype::BF16, vec![*out, *inp])),
            },
            TensorKind::Bias { dim } | TensorKind::Norm { dim } => plan.push((name.clone(), Dtype::F32, vec![*dim])),
            TensorKind::Bf16 { rows, cols } => plan.push((name.clone(), Dtype::BF16, vec![*rows, *cols])),
        }
    }
    let mut meta = BTreeMap::new();
    meta.insert("format".to_string(), HSFQ_FORMAT.to_string());
    meta.insert("version".to_string(), "1".to_string());
    meta.insert("linear_format".to_string(), fmt.name().to_string());
    meta.insert("config_json".to_string(), cfg.raw_json.clone());
    (plan, meta)
}

/// Single-threaded converter (one tensor at a time; peak extra RAM ≈ one source tensor in f32 + its quantized
/// form). Reference for the parallel path and fallback for index-less multi-file checkpoints.
pub fn convert_hf_to_hsfq_serial(src_dir: &Path, out: &Path, fmt: LinearFormat) -> Result<u64, String> {
    let cfg = Qwen3MoeConfig::from_file(&src_dir.join("config.json"))?;
    let mut src = HfSource::open(src_dir, &cfg)?;
    let canon = canonical_tensors(&cfg);
    let (plan, meta) = hsfq_plan(&cfg, fmt);
    let mut w = StWriter::create(out, plan, &meta)?;
    for (name, kind) in &canon {
        match kind {
            TensorKind::Linear { out, inp } => {
                let l = src.linear(name, *out, *inp, fmt)?;
                match &l.w {
                    WeightStore::Nf4(q) => {
                        w.write(&format!("{name}.nf4"), &q.codes)?;
                        w.write_f32(&format!("{name}.absmax"), &q.absmax)?;
                    }
                    WeightStore::MxFp4(q) => {
                        w.write(&format!("{name}.mxfp4"), &q.codes)?;
                        w.write(&format!("{name}.e8m0"), &q.scales)?;
                    }
                    WeightStore::Bf16(b) => w.write_u16(name, b)?,
                    WeightStore::F32(f) => w.write_f32(name, f)?,
                }
            }
            TensorKind::Bias { dim } | TensorKind::Norm { dim } => {
                let v = src.f32_vec(name, *dim)?;
                w.write_f32(name, &v)?;
            }
            TensorKind::Bf16 { rows, cols } => {
                let v = src.bf16_mat(name, *rows, *cols)?;
                w.write_u16(name, &v)?;
            }
        }
    }
    w.finish()?;
    src.check_all_used()?;
    Ok(std::fs::metadata(out).map_err(|e| e.to_string())?.len())
}
