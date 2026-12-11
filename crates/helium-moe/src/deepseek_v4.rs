//! DeepSeek-V4 (`DeepseekV4ForCausalLM`, `model_type: "deepseek_v4"` / `"deepseek_v41"`) architecture:
//! - Manifold-Constrained Hyper-Connections (mHC) with `hc_mult` parallel residual streams and
//!   Sinkhorn–Knopp doubly-stochastic residual mixing (`H_res`)
//! - Compressed Sparse Attention (CSA) with single compressed KV head (`num_key_value_heads = 1`),
//!   YaRN RoPE scaling, Lightning Indexer top-`index_topk` causal selection, and grouped low-rank
//!   output projection (`o_lora_rank`, `o_groups`)
//! - Hash-Routing MoE (`num_hash_layers` with static `tid2eid` lookup) + `sqrtsoftplus` dynamic
//!   routing + always-on shared SwiGLU experts
//! - Full HuggingFace safetensors load/save, compressed CSA KV-cache generation, and exact LoRA
//!   forward/backward.
//!
//! Pure Rust, zero external crates.

use crate::engram::{EngramConfig, EngramDecodeState, EngramDtype, EngramLayer, EngramTable};
use crate::lora::LoraAdapter;
use crate::model::{cross_entropy, rmsnorm_rows, rmsnorm_rows_bwd, rope_apply, rope_apply_bwd};
use crate::st::{f32_to_bf16, f32_to_f16, json_str, Dtype, StCollection, StWriter};
use helium_core::json::{parse_json, JsonValue};
use helium_core::Rng;
use helium_kernels::sgemm;
use std::cmp::Ordering;
use std::collections::BTreeMap;
use std::path::Path;

// ----------------------------------------------------------------------------------------------- Config

/// Router scoring function for DeepSeek-V4 MoE layers.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum V4ScoringFunc {
    /// DeepSeek-V4 default: `sqrt(ln(1 + exp(x)))`.
    SqrtSoftplus,
    /// Sigmoid fallback: `1 / (1 + exp(-x))`.
    Sigmoid,
    /// Softmax fallback across experts.
    Softmax,
}

impl V4ScoringFunc {
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::SqrtSoftplus => "sqrtsoftplus",
            Self::Sigmoid => "sigmoid",
            Self::Softmax => "softmax",
        }
    }

    pub fn parse(s: &str) -> Result<Self, String> {
        match s.to_ascii_lowercase().as_str() {
            "sqrtsoftplus" | "sqrt_softplus" => Ok(Self::SqrtSoftplus),
            "sigmoid" => Ok(Self::Sigmoid),
            "softmax" => Ok(Self::Softmax),
            other => Err(format!(
                "deepseek_v4 config: unsupported scoring_func '{other}' (expected 'sqrtsoftplus', 'sigmoid', or 'softmax')"
            )),
        }
    }
}

/// Architecture hyper-parameters of a DeepSeek-V4 (`DeepseekV4ForCausalLM`) causal LM.
#[derive(Clone, Debug, PartialEq)]
pub struct DeepSeekV4Config {
    /// HuggingFace `model_type` (`"deepseek_v4"` or `"deepseek_v41"`).
    pub model_type: String,
    pub vocab_size: usize,
    pub hidden_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    /// Single-KV compressed head dimension (`c_kv`, also V dimension).
    pub head_dim: usize,
    /// Decoupled RoPE query/key head dimension (`k_pe`).
    pub qk_rope_head_dim: usize,
    /// Query low-rank compression dimension.
    pub q_lora_rank: usize,
    /// Output projection low-rank bottleneck dimension.
    pub o_lora_rank: usize,
    /// Number of groups in grouped low-rank output projection (`o_a_proj`).
    pub o_groups: usize,
    /// Per-expert SwiGLU intermediate width.
    pub moe_intermediate_size: usize,
    /// Number of routed experts per layer.
    pub n_routed_experts: usize,
    /// Number of always-on shared experts per layer.
    pub n_shared_experts: usize,
    /// Active routed experts per token.
    pub num_experts_per_tok: usize,
    pub norm_topk_prob: bool,
    pub routed_scaling_factor: f32,
    pub scoring_func: V4ScoringFunc,
    /// Lightning Indexer per-head dimension.
    pub index_head_dim: usize,
    /// Lightning Indexer number of heads.
    pub index_n_heads: usize,
    /// Lightning Indexer top-k causal positions attended when `seq > index_topk`.
    pub index_topk: usize,
    /// Number of leading layers using static hash routing (`tid2eid`).
    pub num_hash_layers: usize,
    /// Sinkhorn–Knopp / mHC epsilon.
    pub hc_eps: f32,
    /// Number of parallel mHC residual streams.
    pub hc_mult: usize,
    /// Number of Sinkhorn–Knopp alternating row/col normalization iterations.
    pub hc_sinkhorn_iters: usize,
    pub rms_norm_eps: f32,
    pub rope_theta: f64,
    /// YaRN RoPE scaling factor (`<= 1.0` disables YaRN).
    pub rope_yarn_factor: f64,
    /// Original context length before YaRN extension.
    pub rope_original_max_position_embeddings: usize,
    pub max_position_embeddings: usize,
    pub tie_word_embeddings: bool,
    /// Optional Engram Conditional Memory configuration (`None` by default for backwards compatibility).
    pub engram: Option<EngramConfig>,
}

fn get_usize(v: &JsonValue, key: &str) -> Result<usize, String> {
    let n = v
        .get(key)
        .and_then(|x| x.as_f64())
        .ok_or_else(|| format!("deepseek_v4 config.json: missing or non-numeric required field '{key}'"))?;
    if n < 0.0 || n.fract() != 0.0 {
        return Err(format!("deepseek_v4 config.json: field '{key}' must be a non-negative integer, got {n}"));
    }
    Ok(n as usize)
}

fn get_opt<'a>(v: &'a JsonValue, key: &str) -> Option<&'a JsonValue> {
    match v.get(key) {
        Some(JsonValue::Null) | None => None,
        Some(x) => Some(x),
    }
}

impl DeepSeekV4Config {
    /// Load and validate a DeepSeek-V4 `config.json` from disk.
    pub fn from_file(path: &Path) -> Result<Self, String> {
        let text = std::fs::read_to_string(path).map_err(|e| format!("read {}: {e}", path.display()))?;
        Self::from_json_str(&text)
    }

    /// Parse and validate a HuggingFace DeepSeek-V4 `config.json` string.
    pub fn from_json_str(text: &str) -> Result<Self, String> {
        let v = parse_json(text)?;
        if v.as_obj().is_none() {
            return Err("deepseek_v4 config.json: top level must be an object".into());
        }
        let model_type = v.get("model_type").and_then(|x| x.as_str()).unwrap_or("");
        if !matches!(model_type, "deepseek_v4" | "deepseek_v41") {
            return Err(format!(
                "deepseek_v4 config.json: model_type '{model_type}' is not supported (expected 'deepseek_v4' or 'deepseek_v41')"
            ));
        }

        let hidden_size = get_usize(&v, "hidden_size")?;
        let num_hidden_layers = get_usize(&v, "num_hidden_layers")?;
        let num_attention_heads = get_usize(&v, "num_attention_heads")?;
        let num_key_value_heads = get_opt(&v, "num_key_value_heads")
            .and_then(|x| x.as_usize())
            .unwrap_or(1);
        let head_dim = get_opt(&v, "head_dim").and_then(|x| x.as_usize()).unwrap_or(512);
        let qk_rope_head_dim = get_opt(&v, "qk_rope_head_dim").and_then(|x| x.as_usize()).unwrap_or(64);
        let q_lora_rank = get_opt(&v, "q_lora_rank").and_then(|x| x.as_usize()).unwrap_or(1536);
        let o_lora_rank = get_opt(&v, "o_lora_rank").and_then(|x| x.as_usize()).unwrap_or(1024);
        let o_groups = get_opt(&v, "o_groups").and_then(|x| x.as_usize()).unwrap_or(16);
        let moe_intermediate_size = get_usize(&v, "moe_intermediate_size")?;
        let n_routed_experts = get_usize(&v, "n_routed_experts")?;
        let n_shared_experts = get_opt(&v, "n_shared_experts").and_then(|x| x.as_usize()).unwrap_or(1);
        let num_experts_per_tok = get_usize(&v, "num_experts_per_tok")?;
        let norm_topk_prob = get_opt(&v, "norm_topk_prob").and_then(|x| x.as_bool()).unwrap_or(true);
        let routed_scaling_factor = get_opt(&v, "routed_scaling_factor")
            .and_then(|x| x.as_f64())
            .unwrap_or(2.5) as f32;
        let scoring_str = get_opt(&v, "scoring_func")
            .and_then(|x| x.as_str())
            .unwrap_or("sqrtsoftplus");
        let scoring_func = V4ScoringFunc::parse(scoring_str)?;
        let index_head_dim = get_opt(&v, "index_head_dim").and_then(|x| x.as_usize()).unwrap_or(128);
        let index_n_heads = get_opt(&v, "index_n_heads").and_then(|x| x.as_usize()).unwrap_or(64);
        let index_topk = get_opt(&v, "index_topk").and_then(|x| x.as_usize()).unwrap_or(1024);
        let num_hash_layers = get_opt(&v, "num_hash_layers").and_then(|x| x.as_usize()).unwrap_or(3);
        let hc_eps = get_opt(&v, "hc_eps").and_then(|x| x.as_f64()).unwrap_or(1e-6) as f32;
        let hc_mult = get_opt(&v, "hc_mult").and_then(|x| x.as_usize()).unwrap_or(4);
        let hc_sinkhorn_iters = get_opt(&v, "hc_sinkhorn_iters").and_then(|x| x.as_usize()).unwrap_or(20);
        let rms_norm_eps = get_opt(&v, "rms_norm_eps").and_then(|x| x.as_f64()).unwrap_or(1e-6) as f32;
        let rope_theta = get_opt(&v, "rope_theta").and_then(|x| x.as_f64()).unwrap_or(10000.0);
        let max_position_embeddings = get_opt(&v, "max_position_embeddings")
            .and_then(|x| x.as_usize())
            .unwrap_or(1_048_576);
        let tie_word_embeddings = get_opt(&v, "tie_word_embeddings")
            .and_then(|x| x.as_bool())
            .unwrap_or(false);

        let (rope_yarn_factor, rope_original_max_position_embeddings) =
            if let Some(rs) = get_opt(&v, "rope_scaling") {
                let factor = rs.get("factor").and_then(|x| x.as_f64()).unwrap_or(1.0);
                let orig = rs
                    .get("original_max_position_embeddings")
                    .and_then(|x| x.as_usize())
                    .unwrap_or(4096);
                (factor, orig)
            } else {
                (1.0, 4096)
            };

        let engram = match get_opt(&v, "engram") {
            Some(ev) => Some(EngramConfig::from_json(ev)?),
            None => None,
        };

        let cfg = Self {
            model_type: model_type.to_string(),
            vocab_size: get_usize(&v, "vocab_size")?,
            hidden_size,
            num_hidden_layers,
            num_attention_heads,
            num_key_value_heads,
            head_dim,
            qk_rope_head_dim,
            q_lora_rank,
            o_lora_rank,
            o_groups,
            moe_intermediate_size,
            n_routed_experts,
            n_shared_experts,
            num_experts_per_tok,
            norm_topk_prob,
            routed_scaling_factor,
            scoring_func,
            index_head_dim,
            index_n_heads,
            index_topk,
            num_hash_layers,
            hc_eps,
            hc_mult,
            hc_sinkhorn_iters,
            rms_norm_eps,
            rope_theta,
            rope_yarn_factor,
            rope_original_max_position_embeddings,
            max_position_embeddings,
            tie_word_embeddings,
            engram,
        };
        cfg.validate()?;
        Ok(cfg)
    }

    /// Structural validation of hyper-parameters.
    pub fn validate(&self) -> Result<(), String> {
        let nz = [
            ("vocab_size", self.vocab_size),
            ("hidden_size", self.hidden_size),
            ("num_hidden_layers", self.num_hidden_layers),
            ("num_attention_heads", self.num_attention_heads),
            ("num_key_value_heads", self.num_key_value_heads),
            ("head_dim", self.head_dim),
            ("qk_rope_head_dim", self.qk_rope_head_dim),
            ("q_lora_rank", self.q_lora_rank),
            ("o_lora_rank", self.o_lora_rank),
            ("o_groups", self.o_groups),
            ("moe_intermediate_size", self.moe_intermediate_size),
            ("n_routed_experts", self.n_routed_experts),
            ("num_experts_per_tok", self.num_experts_per_tok),
            ("index_head_dim", self.index_head_dim),
            ("index_n_heads", self.index_n_heads),
            ("hc_mult", self.hc_mult),
            ("hc_sinkhorn_iters", self.hc_sinkhorn_iters),
        ];
        for (name, val) in nz {
            if val == 0 {
                return Err(format!("deepseek_v4 config: {name} must be > 0"));
            }
        }
        if self.qk_rope_head_dim % 2 != 0 {
            return Err("deepseek_v4 config: qk_rope_head_dim must be even for RoPE".into());
        }
        if self.num_attention_heads % self.o_groups != 0 {
            return Err("deepseek_v4 config: num_attention_heads must be divisible by o_groups".into());
        }
        if self.o_lora_rank % self.o_groups != 0 {
            return Err("deepseek_v4 config: o_lora_rank must be divisible by o_groups".into());
        }
        if self.num_experts_per_tok > self.n_routed_experts {
            return Err("deepseek_v4 config: num_experts_per_tok must be <= n_routed_experts".into());
        }
        if let Some(ref e) = self.engram {
            e.validate(self.num_hidden_layers)?;
        }
        Ok(())
    }

    /// Whether layer `li` uses static hash routing (`tid2eid`) instead of dynamic top-k routing.
    pub fn is_hash_layer(&self, li: usize) -> bool {
        li < self.num_hash_layers
    }

    /// Total query head dimension (`head_dim + qk_rope_head_dim`).
    pub fn qk_head_dim(&self) -> usize {
        self.head_dim + self.qk_rope_head_dim
    }

    /// Per-layer compressed CSA KV + indexer cache vector width: `head_dim + qk_rope_head_dim + index_head_dim`.
    pub fn csa_kv_cache_dim(&self) -> usize {
        self.head_dim + self.qk_rope_head_dim + self.index_head_dim
    }

    /// Compressed CSA KV cache bytes per token across all layers (BF16 = 2 bytes/element).
    pub fn csa_kv_cache_bytes_per_token_bf16(&self) -> usize {
        self.num_hidden_layers * self.csa_kv_cache_dim() * 2
    }

    /// Equivalent uncompressed MHA KV cache bytes per token across all layers (BF16).
    pub fn uncompressed_mha_kv_cache_bytes_per_token_bf16(&self) -> usize {
        self.num_hidden_layers * self.num_attention_heads * (self.qk_head_dim() + self.head_dim) * 2
    }

    /// Compression ratio of uncompressed MHA KV cache vs. CSA compressed single-KV cache.
    pub fn kv_compression_ratio(&self) -> f64 {
        self.uncompressed_mha_kv_cache_bytes_per_token_bf16() as f64
            / self.csa_kv_cache_bytes_per_token_bf16().max(1) as f64
    }

    /// Built-in preset: DeepSeek-V4 Pro (~1T+ params, 1M context, 384 experts top-6, mHC x4, CSA).
    pub fn deepseek_v4_pro() -> Self {
        Self {
            model_type: "deepseek_v4".into(),
            vocab_size: 129280,
            hidden_size: 7168,
            num_hidden_layers: 61,
            num_attention_heads: 128,
            num_key_value_heads: 1,
            head_dim: 512,
            qk_rope_head_dim: 64,
            q_lora_rank: 1536,
            o_lora_rank: 1024,
            o_groups: 16,
            moe_intermediate_size: 3072,
            n_routed_experts: 384,
            n_shared_experts: 1,
            num_experts_per_tok: 6,
            norm_topk_prob: true,
            routed_scaling_factor: 2.5,
            scoring_func: V4ScoringFunc::SqrtSoftplus,
            index_head_dim: 128,
            index_n_heads: 64,
            index_topk: 1024,
            num_hash_layers: 3,
            hc_eps: 1e-6,
            hc_mult: 4,
            hc_sinkhorn_iters: 20,
            rms_norm_eps: 1e-6,
            rope_theta: 10000.0,
            rope_yarn_factor: 40.0,
            rope_original_max_position_embeddings: 4096,
            max_position_embeddings: 1_048_576,
            tie_word_embeddings: false,
            engram: None,
        }
    }

    /// Built-in preset: DeepSeek-V4 Flash (efficient sibling: 40 layers, 256 experts top-6, mHC x4, CSA).
    pub fn deepseek_v4_flash() -> Self {
        Self {
            model_type: "deepseek_v4".into(),
            vocab_size: 129280,
            hidden_size: 4096,
            num_hidden_layers: 40,
            num_attention_heads: 64,
            num_key_value_heads: 1,
            head_dim: 256,
            qk_rope_head_dim: 64,
            q_lora_rank: 1024,
            o_lora_rank: 512,
            o_groups: 8,
            moe_intermediate_size: 1536,
            n_routed_experts: 256,
            n_shared_experts: 1,
            num_experts_per_tok: 6,
            norm_topk_prob: true,
            routed_scaling_factor: 2.5,
            scoring_func: V4ScoringFunc::SqrtSoftplus,
            index_head_dim: 64,
            index_n_heads: 32,
            index_topk: 1024,
            num_hash_layers: 3,
            hc_eps: 1e-6,
            hc_mult: 4,
            hc_sinkhorn_iters: 20,
            rms_norm_eps: 1e-6,
            rope_theta: 10000.0,
            rope_yarn_factor: 40.0,
            rope_original_max_position_embeddings: 4096,
            max_position_embeddings: 1_048_576,
            tie_word_embeddings: false,
            engram: None,
        }
    }

    /// Tiny valid DeepSeek-V4 configuration for fast unit & CLI tests (dims divisible by 32/64 where helpful).
    pub fn tiny_fixture() -> Self {
        Self {
            model_type: "deepseek_v4".into(),
            vocab_size: 384,
            hidden_size: 64,
            num_hidden_layers: 3,
            num_attention_heads: 4,
            num_key_value_heads: 1,
            head_dim: 16,
            qk_rope_head_dim: 8,
            q_lora_rank: 32,
            o_lora_rank: 32,
            o_groups: 2,
            moe_intermediate_size: 32,
            n_routed_experts: 6,
            n_shared_experts: 1,
            num_experts_per_tok: 2,
            norm_topk_prob: true,
            routed_scaling_factor: 2.5,
            scoring_func: V4ScoringFunc::SqrtSoftplus,
            index_head_dim: 8,
            index_n_heads: 2,
            index_topk: 8,
            num_hash_layers: 1,
            hc_eps: 1e-6,
            hc_mult: 4,
            hc_sinkhorn_iters: 10,
            rms_norm_eps: 1e-6,
            rope_theta: 10000.0,
            rope_yarn_factor: 1.0,
            rope_original_max_position_embeddings: 1024,
            max_position_embeddings: 1024,
            tie_word_embeddings: false,
            engram: None,
        }
    }

    /// Look up a built-in DeepSeek-V4 preset by short name (case-insensitive).
    pub fn from_preset(name: &str) -> Option<Self> {
        match name.to_ascii_lowercase().as_str() {
            "deepseek-v4" | "deepseek_v4" | "deepseek-v4-pro" | "deepseek_v4_pro" | "v4-pro" => {
                Some(Self::deepseek_v4_pro())
            }
            "deepseek-v4-flash" | "deepseek_v4_flash" | "v4-flash" => Some(Self::deepseek_v4_flash()),
            _ => None,
        }
    }

    /// Serialize this configuration to a HuggingFace-compatible `config.json` string.
    pub fn to_json_string(&self) -> String {
        let rope_scaling = if self.rope_yarn_factor > 1.0 {
            format!(
                r#"{{"type": "yarn", "factor": {}, "original_max_position_embeddings": {}}}"#,
                self.rope_yarn_factor, self.rope_original_max_position_embeddings
            )
        } else {
            "null".to_string()
        };
        let engram_field = match &self.engram {
            Some(e) => format!(",\n  \"engram\": {}", e.to_json_string()),
            None => String::new(),
        };
        format!(
            r#"{{
  "architectures": ["DeepseekV4ForCausalLM"],
  "model_type": {},
  "vocab_size": {},
  "hidden_size": {},
  "num_hidden_layers": {},
  "num_attention_heads": {},
  "num_key_value_heads": {},
  "head_dim": {},
  "qk_rope_head_dim": {},
  "q_lora_rank": {},
  "o_lora_rank": {},
  "o_groups": {},
  "moe_intermediate_size": {},
  "n_routed_experts": {},
  "n_shared_experts": {},
  "num_experts_per_tok": {},
  "norm_topk_prob": {},
  "routed_scaling_factor": {},
  "scoring_func": "{}",
  "index_head_dim": {},
  "index_n_heads": {},
  "index_topk": {},
  "num_hash_layers": {},
  "hc_eps": {:e},
  "hc_mult": {},
  "hc_sinkhorn_iters": {},
  "rms_norm_eps": {:e},
  "rope_theta": {},
  "rope_scaling": {rope_scaling},
  "max_position_embeddings": {},
  "tie_word_embeddings": {}{engram_field}
}}
"#,
            json_str(&self.model_type),
            self.vocab_size,
            self.hidden_size,
            self.num_hidden_layers,
            self.num_attention_heads,
            self.num_key_value_heads,
            self.head_dim,
            self.qk_rope_head_dim,
            self.q_lora_rank,
            self.o_lora_rank,
            self.o_groups,
            self.moe_intermediate_size,
            self.n_routed_experts,
            self.n_shared_experts,
            self.num_experts_per_tok,
            self.norm_topk_prob,
            self.routed_scaling_factor,
            self.scoring_func.as_str(),
            self.index_head_dim,
            self.index_n_heads,
            self.index_topk,
            self.num_hash_layers,
            self.hc_eps,
            self.hc_mult,
            self.hc_sinkhorn_iters,
            self.rms_norm_eps,
            self.rope_theta,
            self.max_position_embeddings,
            self.tie_word_embeddings,
        )
    }
}

// ----------------------------------------------------------------------------------------------- Math helpers

#[inline]
pub fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

#[inline]
pub fn sigmoid(x: f32) -> f32 {
    if x >= 0.0 {
        1.0 / (1.0 + (-x).exp())
    } else {
        let e = x.exp();
        e / (1.0 + e)
    }
}

/// Numerically stable `sqrt(softplus(x)) = sqrt(ln(1 + exp(x)))`.
#[inline]
pub fn sqrtsoftplus(x: f32) -> f32 {
    let sp = if x > 20.0 {
        x
    } else if x < -20.0 {
        x.exp()
    } else {
        (1.0 + x.exp()).ln()
    };
    sp.max(0.0).sqrt()
}

/// Derivative `d/dx sqrtsoftplus(x) = sigmoid(x) / (2 * sqrtsoftplus(x))`.
#[inline]
pub fn sqrtsoftplus_grad(x: f32) -> f32 {
    let s = sqrtsoftplus(x);
    if s < 1e-12 {
        0.0
    } else {
        sigmoid(x) / (2.0 * s)
    }
}

fn rand_weight(rng: &mut Rng, n: usize, scale: f32) -> Vec<f32> {
    (0..n).map(|_| (rng.next_f32() * 2.0 - 1.0) * scale).collect()
}

/// Compute RoPE inverse frequencies with optional YaRN scaling.
pub fn rope_inv_freq_yarn(
    rope_dim: usize,
    rope_theta: f64,
    yarn_factor: f64,
    orig_max_pos: usize,
) -> Vec<f32> {
    let half = rope_dim / 2;
    let mut inv = Vec::with_capacity(half);
    for i in 0..half {
        let freq_base = 1.0 / rope_theta.powf((2 * i) as f64 / rope_dim as f64);
        let freq = if yarn_factor > 1.0 {
            // YaRN ramp between low and high frequency bands (beta_fast=32, beta_slow=1)
            let wavelength = 2.0 * std::f64::consts::PI / freq_base;
            let low = (orig_max_pos as f64) / 32.0;
            let high = orig_max_pos as f64;
            let ramp = if wavelength <= low {
                1.0
            } else if wavelength >= high {
                0.0
            } else {
                1.0 - (wavelength - low) / (high - low)
            };
            let freq_inter = freq_base / yarn_factor;
            freq_inter * (1.0 - ramp) + freq_base * ramp
        } else {
            freq_base
        };
        inv.push(freq as f32);
    }
    inv
}

fn rope_cs(inv: &[f32], pos: usize, cos: &mut [f32], sin: &mut [f32]) {
    for (i, &f) in inv.iter().enumerate() {
        let a = (pos as f64) * (f as f64);
        cos[i] = a.cos() as f32;
        sin[i] = a.sin() as f32;
    }
}

/// `y = x @ w^T` where `x: [m, k]`, `w: [n, k]`, `y: [m, n]`.
fn linear_fwd(x: &[f32], w: &[f32], m: usize, n: usize, k: usize, y: &mut [f32]) {
    sgemm(false, true, m, n, k, 1.0, x, w, 0.0, y);
}

fn lora_add_fwd(x: &[f32], adapter: &LoraAdapter, scale: f32, m: usize, y: &mut [f32]) {
    let (r, k, n) = (adapter.r, adapter.in_dim, adapter.out_dim);
    let mut h = vec![0.0f32; m * r];
    sgemm(false, true, m, r, k, 1.0, x, &adapter.a, 0.0, &mut h);
    sgemm(false, true, m, n, r, scale, &h, &adapter.b, 1.0, y);
}

fn linear_lora_fwd(
    x: &[f32],
    w: &[f32],
    adapter: Option<&LoraAdapter>,
    scale: f32,
    m: usize,
    n: usize,
    k: usize,
) -> Vec<f32> {
    let mut y = vec![0.0f32; m * n];
    linear_fwd(x, w, m, n, k, &mut y);
    if let Some(ad) = adapter {
        lora_add_fwd(x, ad, scale, m, &mut y);
    }
    y
}

#[allow(clippy::too_many_arguments)]
fn linear_lora_bwd(
    x: &[f32],
    w: &[f32],
    adapter: Option<&LoraAdapter>,
    grad: Option<&mut LoraAdapter>,
    scale: f32,
    dy: &[f32],
    m: usize,
    n: usize,
    k: usize,
    dx: &mut [f32],
) {
    sgemm(false, false, m, k, n, 1.0, dy, w, 1.0, dx);
    if let (Some(ad), Some(g)) = (adapter, grad) {
        let r = ad.r;
        let mut h = vec![0.0f32; m * r];
        sgemm(false, true, m, r, k, 1.0, x, &ad.a, 0.0, &mut h);
        sgemm(true, false, n, r, m, scale, dy, &h, 1.0, &mut g.b);
        let mut dh = vec![0.0f32; m * r];
        sgemm(false, false, m, r, n, scale, dy, &ad.b, 0.0, &mut dh);
        sgemm(true, false, r, k, m, 1.0, &dh, x, 1.0, &mut g.a);
        sgemm(false, false, m, k, r, 1.0, &dh, &ad.a, 1.0, dx);
    }
}

// ----------------------------------------------------------------------------------------------- Sinkhorn-Knopp & mHC

/// Project an `n x n` matrix of logits onto the Birkhoff polytope of doubly-stochastic matrices
/// via `iters` Sinkhorn–Knopp row/column normalization steps.
pub fn sinkhorn_knopp(logits: &[f32], n: usize, iters: usize, eps: f32) -> Vec<f32> {
    assert_eq!(logits.len(), n * n);
    let max_v = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mut p: Vec<f32> = logits.iter().map(|&x| (x - max_v).exp()).collect();
    for _ in 0..iters {
        // Row normalize
        for i in 0..n {
            let mut s = 0.0f32;
            for j in 0..n {
                s += p[i * n + j];
            }
            let inv = 1.0 / (s + eps);
            for j in 0..n {
                p[i * n + j] *= inv;
            }
        }
        // Column normalize
        for j in 0..n {
            let mut s = 0.0f32;
            for i in 0..n {
                s += p[i * n + j];
            }
            let inv = 1.0 / (s + eps);
            for i in 0..n {
                p[i * n + j] *= inv;
            }
        }
    }
    p
}

struct SinkhornTrace {
    p0: Vec<f32>,
    row_sums: Vec<Vec<f32>>,
    q_mats: Vec<Vec<f32>>,
    col_sums: Vec<Vec<f32>>,
    p_mats: Vec<Vec<f32>>,
}

fn sinkhorn_knopp_trace(logits: &[f32], n: usize, iters: usize, eps: f32) -> (Vec<f32>, SinkhornTrace) {
    let max_v = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let p0: Vec<f32> = logits.iter().map(|&x| (x - max_v).exp()).collect();
    let mut p = p0.clone();
    let mut row_sums = Vec::with_capacity(iters);
    let mut q_mats = Vec::with_capacity(iters);
    let mut col_sums = Vec::with_capacity(iters);
    let mut p_mats = Vec::with_capacity(iters);

    for _ in 0..iters {
        let mut rs = vec![0.0f32; n];
        let mut q = vec![0.0f32; n * n];
        for i in 0..n {
            let mut s = 0.0f32;
            for j in 0..n {
                s += p[i * n + j];
            }
            let denom = s + eps;
            rs[i] = denom;
            for j in 0..n {
                q[i * n + j] = p[i * n + j] / denom;
            }
        }
        let mut cs = vec![0.0f32; n];
        let mut p_next = vec![0.0f32; n * n];
        for j in 0..n {
            let mut s = 0.0f32;
            for i in 0..n {
                s += q[i * n + j];
            }
            let denom = s + eps;
            cs[j] = denom;
            for i in 0..n {
                p_next[i * n + j] = q[i * n + j] / denom;
            }
        }
        row_sums.push(rs);
        q_mats.push(q);
        col_sums.push(cs);
        p_mats.push(p_next.clone());
        p = p_next;
    }

    (
        p,
        SinkhornTrace {
            p0,
            row_sums,
            q_mats,
            col_sums,
            p_mats,
        },
    )
}

fn sinkhorn_knopp_bwd(trace: &SinkhornTrace, dp_out: &[f32], n: usize) -> Vec<f32> {
    let mut dp = dp_out.to_vec();
    let iters = trace.row_sums.len();
    for it in (0..iters).rev() {
        let cs = &trace.col_sums[it];
        let p_next = &trace.p_mats[it];
        let mut dq = vec![0.0f32; n * n];
        for j in 0..n {
            let mut dot = 0.0f32;
            for i in 0..n {
                dot += dp[i * n + j] * p_next[i * n + j];
            }
            let inv = 1.0 / cs[j];
            for i in 0..n {
                dq[i * n + j] = (dp[i * n + j] - dot) * inv;
            }
        }
        let rs = &trace.row_sums[it];
        let q = &trace.q_mats[it];
        let mut dp_prev = vec![0.0f32; n * n];
        for i in 0..n {
            let mut dot = 0.0f32;
            for j in 0..n {
                dot += dq[i * n + j] * q[i * n + j];
            }
            let inv = 1.0 / rs[i];
            for j in 0..n {
                dp_prev[i * n + j] = (dq[i * n + j] - dot) * inv;
            }
        }
        dp = dp_prev;
    }
    let mut dlogits = vec![0.0f32; n * n];
    for k in 0..n * n {
        dlogits[k] = dp[k] * trace.p0[k];
    }
    dlogits
}

/// Manifold-Constrained Hyper-Connection (mHC) module for one sublayer (attention or FFN).
#[derive(Clone, Debug)]
pub struct HyperConnection {
    pub hc_mult: usize,
    pub hidden_size: usize,
    pub hc_eps: f32,
    pub hc_sinkhorn_iters: usize,
    /// Static bias `[2 * hc_mult + hc_mult * hc_mult]`: `[base_pre (M), base_post (M), base_res (M*M)]`.
    pub base: Vec<f32>,
    /// Dynamic projection `[2 * hc_mult + hc_mult * hc_mult, hidden_size]`.
    pub fn_weight: Vec<f32>,
    /// Dynamic scales `[scale_pre, scale_post, scale_res]`.
    pub scale: [f32; 3],
}

pub(crate) struct HcSaved {
    streams_in: Vec<f32>,
    mean_x: Vec<f32>,
    mean_inv: Vec<f32>,
    h_pre: Vec<f32>,
    h_post: Vec<f32>,
    h_res: Vec<f32>,
    traces: Vec<SinkhornTrace>,
    sublayer_out: Vec<f32>,
}

impl HyperConnection {
    pub fn param_dim(hc_mult: usize) -> usize {
        2 * hc_mult + hc_mult * hc_mult
    }

    pub fn random(cfg: &DeepSeekV4Config, rng: &mut Rng) -> Self {
        let m = cfg.hc_mult;
        let h = cfg.hidden_size;
        let pdim = Self::param_dim(m);
        let mut base = vec![0.0f32; pdim];
        // Initialize base_res strongly diagonal so Sinkhorn starts near identity
        for i in 0..m {
            base[i] = 0.0; // sigmoid(0) = 0.5
            base[m + i] = 0.0; // 2 * sigmoid(0) = 1.0
            for j in 0..m {
                base[2 * m + i * m + j] = if i == j { 2.0 } else { -1.0 };
            }
        }
        let fn_weight = rand_weight(rng, pdim * h, 0.04);
        Self {
            hc_mult: m,
            hidden_size: h,
            hc_eps: cfg.hc_eps,
            hc_sinkhorn_iters: cfg.hc_sinkhorn_iters,
            base,
            fn_weight,
            scale: [0.1, 0.1, 0.1],
        }
    }

    /// Compute `(h_pre [T, M], h_post [T, M], h_res [T, M, M])` and the collapsed sublayer input `[T, H]`.
    pub fn pre_forward(&self, streams: &[f32], n_tok: usize) -> (Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>) {
        let (sub_in, h_pre, h_post, h_res, _) = self.pre_forward_inner(streams, n_tok, false);
        (sub_in, h_pre, h_post, h_res)
    }

    fn pre_forward_inner(
        &self,
        streams: &[f32],
        n_tok: usize,
        save_trace: bool,
    ) -> (Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>, Option<HcSaved>) {
        let m = self.hc_mult;
        let h = self.hidden_size;
        let pdim = Self::param_dim(m);
        let inv_m = 1.0 / m as f32;

        // Stream summary: mean across the M parallel streams
        let mut mean_x = vec![0.0f32; n_tok * h];
        for t in 0..n_tok {
            for s in 0..m {
                let src = &streams[(t * m + s) * h..(t * m + s + 1) * h];
                let dst = &mut mean_x[t * h..(t + 1) * h];
                for d in 0..h {
                    dst[d] += src[d] * inv_m;
                }
            }
        }

        let ones = vec![1.0f32; h];
        let mut norm_x = vec![0.0f32; n_tok * h];
        let mut mean_inv = vec![0.0f32; n_tok];
        rmsnorm_rows(&mean_x, &ones, n_tok, h, self.hc_eps, &mut norm_x, &mut mean_inv);

        let mut proj = vec![0.0f32; n_tok * pdim];
        linear_fwd(&norm_x, &self.fn_weight, n_tok, pdim, h, &mut proj);

        let mut h_pre = vec![0.0f32; n_tok * m];
        let mut h_post = vec![0.0f32; n_tok * m];
        let mut h_res = vec![0.0f32; n_tok * m * m];
        let mut traces = if save_trace { Vec::with_capacity(n_tok) } else { Vec::new() };
        let mut raw_res = vec![0.0f32; m * m];

        for t in 0..n_tok {
            let pr = &proj[t * pdim..(t + 1) * pdim];
            for i in 0..m {
                let raw_pre = self.base[i] + self.scale[0] * pr[i];
                h_pre[t * m + i] = sigmoid(raw_pre);
                let raw_post = self.base[m + i] + self.scale[1] * pr[m + i];
                h_post[t * m + i] = 2.0 * sigmoid(raw_post);
            }
            for k in 0..m * m {
                raw_res[k] = self.base[2 * m + k] + self.scale[2] * pr[2 * m + k];
            }
            if save_trace {
                let (mat, tr) = sinkhorn_knopp_trace(&raw_res, m, self.hc_sinkhorn_iters, self.hc_eps);
                h_res[t * m * m..(t + 1) * m * m].copy_from_slice(&mat);
                traces.push(tr);
            } else {
                let mat = sinkhorn_knopp(&raw_res, m, self.hc_sinkhorn_iters, self.hc_eps);
                h_res[t * m * m..(t + 1) * m * m].copy_from_slice(&mat);
            }
        }

        // Collapse streams into sublayer input: u[t, d] = sum_s h_pre[t, s] * streams[t, s, d]
        let mut sub_in = vec![0.0f32; n_tok * h];
        for t in 0..n_tok {
            let dst = &mut sub_in[t * h..(t + 1) * h];
            for s in 0..m {
                let w = h_pre[t * m + s];
                let src = &streams[(t * m + s) * h..(t * m + s + 1) * h];
                for d in 0..h {
                    dst[d] += w * src[d];
                }
            }
        }

        let saved = if save_trace {
            Some(HcSaved {
                streams_in: streams.to_vec(),
                mean_x,
                mean_inv,
                h_pre: h_pre.clone(),
                h_post: h_post.clone(),
                h_res: h_res.clone(),
                traces,
                sublayer_out: Vec::new(),
            })
        } else {
            None
        };
        (sub_in, h_pre, h_post, h_res, saved)
    }

    /// Mix streams via `H_res` and broadcast sublayer output via `H_post`:
    /// `out[t, i, d] = sum_j H_res[t, i, j] * streams[t, j, d] + H_post[t, i] * y[t, d]`.
    pub fn post_forward(
        &self,
        streams: &[f32],
        y: &[f32],
        h_post: &[f32],
        h_res: &[f32],
        n_tok: usize,
    ) -> Vec<f32> {
        let m = self.hc_mult;
        let h = self.hidden_size;
        let mut out = vec![0.0f32; n_tok * m * h];
        for t in 0..n_tok {
            let yt = &y[t * h..(t + 1) * h];
            for i in 0..m {
                let dst = &mut out[(t * m + i) * h..(t * m + i + 1) * h];
                let wp = h_post[t * m + i];
                for d in 0..h {
                    dst[d] = wp * yt[d];
                }
                for j in 0..m {
                    let wr = h_res[t * m * m + i * m + j];
                    let src = &streams[(t * m + j) * h..(t * m + j + 1) * h];
                    for d in 0..h {
                        dst[d] += wr * src[d];
                    }
                }
            }
        }
        out
    }

    /// Extract `dy [T, H]` from `dstreams_out [T, M, H]` for the sublayer backward pass.
    pub(crate) fn post_backward_dy(&self, saved: &HcSaved, dstreams_out: &[f32], n_tok: usize) -> Vec<f32> {
        let m = self.hc_mult;
        let h = self.hidden_size;
        let mut dy = vec![0.0f32; n_tok * h];
        for t in 0..n_tok {
            let dyt = &mut dy[t * h..(t + 1) * h];
            for i in 0..m {
                let wp = saved.h_post[t * m + i];
                let dso = &dstreams_out[(t * m + i) * h..(t * m + i + 1) * h];
                for d in 0..h {
                    dyt[d] += wp * dso[d];
                }
            }
        }
        dy
    }

    /// Full backward through mHC given `dstreams_out [T, M, H]` and `dsub_in [T, H]`, returning `dstreams_in [T, M, H]`.
    pub(crate) fn backward(&self, saved: &HcSaved, dstreams_out: &[f32], dsub_in: &[f32], n_tok: usize) -> Vec<f32> {
        let m = self.hc_mult;
        let h = self.hidden_size;
        let pdim = Self::param_dim(m);
        let mut dstreams = vec![0.0f32; n_tok * m * h];
        let mut dproj = vec![0.0f32; n_tok * pdim];

        for t in 0..n_tok {
            let yt = &saved.sublayer_out[t * h..(t + 1) * h];
            let dsub_t = &dsub_in[t * h..(t + 1) * h];
            let dpr = &mut dproj[t * pdim..(t + 1) * pdim];

            // Direct gradient from sublayer_in = sum_s h_pre[s] * streams[s]
            for s in 0..m {
                let wp = saved.h_pre[t * m + s];
                let src = &saved.streams_in[(t * m + s) * h..(t * m + s + 1) * h];
                let dst = &mut dstreams[(t * m + s) * h..(t * m + s + 1) * h];
                let mut dh_pre = 0.0f32;
                for d in 0..h {
                    dst[d] += wp * dsub_t[d];
                    dh_pre += dsub_t[d] * src[d];
                }
                dpr[s] = dh_pre * wp * (1.0 - wp) * self.scale[0];
            }

            // Direct gradient from post_forward: out[i] = sum_j h_res[i,j] * streams[j] + h_post[i] * y
            let mut dh_res = vec![0.0f32; m * m];
            for i in 0..m {
                let dso = &dstreams_out[(t * m + i) * h..(t * m + i + 1) * h];
                let mut dh_post = 0.0f32;
                for d in 0..h {
                    dh_post += dso[d] * yt[d];
                }
                let sig_post = saved.h_post[t * m + i] * 0.5;
                dpr[m + i] = dh_post * 2.0 * sig_post * (1.0 - sig_post) * self.scale[1];

                for j in 0..m {
                    let wr = saved.h_res[t * m * m + i * m + j];
                    let src = &saved.streams_in[(t * m + j) * h..(t * m + j + 1) * h];
                    let dst = &mut dstreams[(t * m + j) * h..(t * m + j + 1) * h];
                    let mut dr = 0.0f32;
                    for d in 0..h {
                        dst[d] += wr * dso[d];
                        dr += dso[d] * src[d];
                    }
                    dh_res[i * m + j] = dr;
                }
            }

            let draw_res = sinkhorn_knopp_bwd(&saved.traces[t], &dh_res, m);
            for k in 0..m * m {
                dpr[2 * m + k] = draw_res[k] * self.scale[2];
            }
        }

        // Backprop dproj -> dnorm_x -> dmean_x -> dstreams
        let mut dnorm_x = vec![0.0f32; n_tok * h];
        sgemm(false, false, n_tok, h, pdim, 1.0, &dproj, &self.fn_weight, 0.0, &mut dnorm_x);

        let ones = vec![1.0f32; h];
        let mut dmean_x = vec![0.0f32; n_tok * h];
        rmsnorm_rows_bwd(&saved.mean_x, &ones, &saved.mean_inv, &dnorm_x, n_tok, h, &mut dmean_x);

        let inv_m = 1.0 / m as f32;
        for t in 0..n_tok {
            let dm = &dmean_x[t * h..(t + 1) * h];
            for s in 0..m {
                let dst = &mut dstreams[(t * m + s) * h..(t * m + s + 1) * h];
                for d in 0..h {
                    dst[d] += dm[d] * inv_m;
                }
            }
        }
        dstreams
    }
}

// ----------------------------------------------------------------------------------------------- LoRA for DeepSeek-V4

/// LoRA adapters for one DeepSeek-V4 CSA layer.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct CsaLoraLayer {
    pub q_a: Option<LoraAdapter>,
    pub q_b: Option<LoraAdapter>,
    pub kv_a: Option<LoraAdapter>,
    pub o_b: Option<LoraAdapter>,
}

/// Full LoRA adapter set for `DeepSeekV4Model` (also holds matching gradients).
#[derive(Clone, Debug, PartialEq)]
pub struct DeepSeekV4Lora {
    pub r: usize,
    pub alpha: f32,
    pub layers: Vec<CsaLoraLayer>,
}

impl DeepSeekV4Lora {
    pub fn scale(&self) -> f32 {
        self.alpha / self.r as f32
    }

    pub fn init(cfg: &DeepSeekV4Config, r: usize, alpha: f32, rng: &mut Rng) -> Self {
        let h = cfg.hidden_size;
        let q_out = cfg.num_attention_heads * cfg.qk_head_dim();
        let kv_out = cfg.head_dim + cfg.qk_rope_head_dim;
        let layers = (0..cfg.num_hidden_layers)
            .map(|_| CsaLoraLayer {
                q_a: Some(LoraAdapter::init(r, h, cfg.q_lora_rank, rng)),
                q_b: Some(LoraAdapter::init(r, cfg.q_lora_rank, q_out, rng)),
                kv_a: Some(LoraAdapter::init(r, h, kv_out, rng)),
                o_b: Some(LoraAdapter::init(r, cfg.o_lora_rank, h, rng)),
            })
            .collect();
        Self { r, alpha, layers }
    }

    pub fn zeros_like(&self) -> Self {
        let z = |opt: &Option<LoraAdapter>| opt.as_ref().map(|a| LoraAdapter::zeros(a.r, a.in_dim, a.out_dim));
        Self {
            r: self.r,
            alpha: self.alpha,
            layers: self
                .layers
                .iter()
                .map(|l| CsaLoraLayer {
                    q_a: z(&l.q_a),
                    q_b: z(&l.q_b),
                    kv_a: z(&l.kv_a),
                    o_b: z(&l.o_b),
                })
                .collect(),
        }
    }
}

// ----------------------------------------------------------------------------------------------- CSA KV Cache

/// Compressed single-KV + Lightning Indexer cache for DeepSeek-V4.
/// Stores `[c_kv (head_dim), k_pe (qk_rope_head_dim), k_idx (index_head_dim)]` per token per layer.
#[derive(Clone, Debug)]
pub struct CsaKvCache {
    pub num_layers: usize,
    pub head_dim: usize,
    pub qk_rope_head_dim: usize,
    pub index_head_dim: usize,
    pub layers: Vec<Vec<f32>>,
    pub seq_len: usize,
    /// Optional incremental decode state for Engram (N-gram token history + causal conv buffers).
    pub engram_state: Option<EngramDecodeState>,
}

impl CsaKvCache {
    pub fn new(cfg: &DeepSeekV4Config) -> Self {
        let engram_state = cfg
            .engram
            .as_ref()
            .filter(|e| e.enabled)
            .map(|e| EngramDecodeState::new(e, cfg.num_hidden_layers, cfg.hidden_size));
        Self {
            num_layers: cfg.num_hidden_layers,
            head_dim: cfg.head_dim,
            qk_rope_head_dim: cfg.qk_rope_head_dim,
            index_head_dim: cfg.index_head_dim,
            layers: vec![Vec::new(); cfg.num_hidden_layers],
            seq_len: 0,
            engram_state,
        }
    }

    pub fn entry_dim(&self) -> usize {
        self.head_dim + self.qk_rope_head_dim + self.index_head_dim
    }

    pub fn append(&mut self, li: usize, rows: &[f32]) {
        debug_assert_eq!(rows.len() % self.entry_dim(), 0);
        self.layers[li].extend_from_slice(rows);
    }

    pub fn advance(&mut self, n_tok: usize) {
        self.seq_len += n_tok;
    }

    pub fn bytes_bf16(&self) -> usize {
        self.layers.iter().map(|v| v.len() * 2).sum()
    }
}

// ----------------------------------------------------------------------------------------------- CSA + Lightning Indexer

/// Compressed Sparse Attention (CSA) with Lightning Indexer and Grouped Low-Rank Output Projection.
#[derive(Clone, Debug)]
pub struct CsaLayer {
    pub hidden_size: usize,
    pub num_heads: usize,
    pub head_dim: usize,
    pub qk_rope_head_dim: usize,
    pub q_lora_rank: usize,
    pub o_lora_rank: usize,
    pub o_groups: usize,
    pub index_n_heads: usize,
    pub index_head_dim: usize,
    pub index_topk: usize,
    pub rms_norm_eps: f32,
    pub rope_inv_freq: Vec<f32>,

    /// `[q_lora_rank, hidden_size]`
    pub q_a_proj: Vec<f32>,
    /// `[q_lora_rank]`
    pub q_a_layernorm: Vec<f32>,
    /// `[num_heads * (head_dim + qk_rope_head_dim), q_lora_rank]`
    pub q_b_proj: Vec<f32>,
    /// `[head_dim + qk_rope_head_dim, hidden_size]`
    pub kv_a_proj: Vec<f32>,
    /// `[head_dim]`
    pub kv_a_layernorm: Vec<f32>,
    /// Grouped low-rank output projection A: `[o_lora_rank, (num_heads / o_groups) * head_dim]`
    pub o_a_proj: Vec<f32>,
    /// Low-rank output projection B: `[hidden_size, o_lora_rank]`
    pub o_b_proj: Vec<f32>,

    // Lightning Indexer weights
    /// `[index_n_heads * index_head_dim, q_lora_rank]`
    pub idx_wq: Vec<f32>,
    /// `[index_head_dim, hidden_size]`
    pub idx_wk: Vec<f32>,
    /// `[index_n_heads, hidden_size]`
    pub idx_weights: Vec<f32>,
}

struct CsaSaved {
    x: Vec<f32>,
    q_lat: Vec<f32>,
    q_lat_inv: Vec<f32>,
    q_lat_norm: Vec<f32>,
    q_nope: Vec<f32>,
    q_rope: Vec<f32>,
    c_kv_raw: Vec<f32>,
    c_kv_inv: Vec<f32>,
    c_kv: Vec<f32>,
    k_pe: Vec<f32>,
    /// Selected key positions per query token `t`: `selected[t]` is a sorted list of key indices `s <= t`.
    selected: Vec<Vec<usize>>,
    /// Softmax weights per query `t`, head `h`, position `idx` in `selected[t]`.
    attn_probs: Vec<Vec<f32>>,
    o_lat: Vec<f32>,
}

impl CsaLayer {
    pub fn random(cfg: &DeepSeekV4Config, rng: &mut Rng) -> Self {
        let h = cfg.hidden_size;
        let nh = cfg.num_attention_heads;
        let qk_d = cfg.qk_head_dim();
        let hpg = nh / cfg.o_groups;
        let scale = 0.08;
        Self {
            hidden_size: h,
            num_heads: nh,
            head_dim: cfg.head_dim,
            qk_rope_head_dim: cfg.qk_rope_head_dim,
            q_lora_rank: cfg.q_lora_rank,
            o_lora_rank: cfg.o_lora_rank,
            o_groups: cfg.o_groups,
            index_n_heads: cfg.index_n_heads,
            index_head_dim: cfg.index_head_dim,
            index_topk: cfg.index_topk,
            rms_norm_eps: cfg.rms_norm_eps,
            rope_inv_freq: rope_inv_freq_yarn(
                cfg.qk_rope_head_dim,
                cfg.rope_theta,
                cfg.rope_yarn_factor,
                cfg.rope_original_max_position_embeddings,
            ),
            q_a_proj: rand_weight(rng, cfg.q_lora_rank * h, scale),
            q_a_layernorm: vec![1.0; cfg.q_lora_rank],
            q_b_proj: rand_weight(rng, nh * qk_d * cfg.q_lora_rank, scale),
            kv_a_proj: rand_weight(rng, (cfg.head_dim + cfg.qk_rope_head_dim) * h, scale),
            kv_a_layernorm: vec![1.0; cfg.head_dim],
            o_a_proj: rand_weight(rng, cfg.o_lora_rank * hpg * cfg.head_dim, scale),
            o_b_proj: rand_weight(rng, h * cfg.o_lora_rank, scale),
            idx_wq: rand_weight(rng, cfg.index_n_heads * cfg.index_head_dim * cfg.q_lora_rank, scale),
            idx_wk: rand_weight(rng, cfg.index_head_dim * h, scale),
            idx_weights: rand_weight(rng, cfg.index_n_heads * h, scale),
        }
    }

    pub fn qk_head_dim(&self) -> usize {
        self.head_dim + self.qk_rope_head_dim
    }

    /// Select top-`index_topk` causal key positions `s <= pos_q` using the Lightning Indexer.
    /// When `pos_q + 1 <= index_topk` (or `index_topk == 0`), returns all causal positions `0..=pos_q`.
    fn select_topk_positions(
        &self,
        q_idx_row: &[f32],
        w_idx_row: &[f32],
        k_idx_all: &[f32],
        pos_q: usize,
    ) -> Vec<usize> {
        let causal_len = pos_q + 1;
        if self.index_topk == 0 || causal_len <= self.index_topk {
            return (0..causal_len).collect();
        }
        let ih = self.index_n_heads;
        let id = self.index_head_dim;
        let mut scores: Vec<(usize, f32)> = Vec::with_capacity(causal_len);
        for s in 0..causal_len {
            let ks = &k_idx_all[s * id..(s + 1) * id];
            let mut total = 0.0f32;
            for head in 0..ih {
                let qh = &q_idx_row[head * id..(head + 1) * id];
                let mut dot = 0.0f32;
                for d in 0..id {
                    dot += qh[d] * ks[d];
                }
                if dot > 0.0 {
                    total += w_idx_row[head] * dot;
                }
            }
            scores.push((s, total));
        }
        scores.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(Ordering::Equal).then(a.0.cmp(&b.0)));
        scores.truncate(self.index_topk);
        let mut sel: Vec<usize> = scores.into_iter().map(|(s, _)| s).collect();
        sel.sort_unstable();
        sel
    }

    pub fn forward(
        &self,
        x: &[f32],
        n_tok: usize,
        cache: Option<(&mut CsaKvCache, usize)>,
        lora: Option<&CsaLoraLayer>,
        lora_scale: f32,
    ) -> Vec<f32> {
        self.forward_inner(x, n_tok, cache, lora, lora_scale, false).0
    }

    fn forward_inner(
        &self,
        x: &[f32],
        n_tok: usize,
        cache: Option<(&mut CsaKvCache, usize)>,
        lora: Option<&CsaLoraLayer>,
        lora_scale: f32,
        save: bool,
    ) -> (Vec<f32>, Option<CsaSaved>) {
        let h = self.hidden_size;
        let nh = self.num_heads;
        let hd = self.head_dim;
        let rd = self.qk_rope_head_dim;
        let qk_d = self.qk_head_dim();
        let qr = self.q_lora_rank;
        let start_pos = cache.as_ref().map_or(0, |(c, _)| c.seq_len);

        // 1. Compressed Q projection
        let q_lat = linear_lora_fwd(x, &self.q_a_proj, lora.and_then(|l| l.q_a.as_ref()), lora_scale, n_tok, qr, h);
        let mut q_lat_norm = vec![0.0f32; n_tok * qr];
        let mut q_lat_inv = vec![0.0f32; n_tok];
        rmsnorm_rows(&q_lat, &self.q_a_layernorm, n_tok, qr, self.rms_norm_eps, &mut q_lat_norm, &mut q_lat_inv);
        let q_full = linear_lora_fwd(
            &q_lat_norm,
            &self.q_b_proj,
            lora.and_then(|l| l.q_b.as_ref()),
            lora_scale,
            n_tok,
            nh * qk_d,
            qr,
        );

        let mut q_nope = vec![0.0f32; n_tok * nh * hd];
        let mut q_rope = vec![0.0f32; n_tok * nh * rd];
        let mut cos = vec![0.0f32; rd / 2];
        let mut sin = vec![0.0f32; rd / 2];

        for t in 0..n_tok {
            rope_cs(&self.rope_inv_freq, start_pos + t, &mut cos, &mut sin);
            for head in 0..nh {
                let src = &q_full[(t * nh + head) * qk_d..(t * nh + head + 1) * qk_d];
                q_nope[(t * nh + head) * hd..(t * nh + head + 1) * hd].copy_from_slice(&src[..hd]);
                let qr_dst = &mut q_rope[(t * nh + head) * rd..(t * nh + head + 1) * rd];
                qr_dst.copy_from_slice(&src[hd..]);
                rope_apply(qr_dst, &cos, &sin);
            }
        }

        // 2. Compressed single-KV head + RoPE key
        let kv_out = hd + rd;
        let kv_a = linear_lora_fwd(
            x,
            &self.kv_a_proj,
            lora.and_then(|l| l.kv_a.as_ref()),
            lora_scale,
            n_tok,
            kv_out,
            h,
        );
        let mut c_kv_raw = vec![0.0f32; n_tok * hd];
        let mut k_pe_new = vec![0.0f32; n_tok * rd];
        for t in 0..n_tok {
            rope_cs(&self.rope_inv_freq, start_pos + t, &mut cos, &mut sin);
            c_kv_raw[t * hd..(t + 1) * hd].copy_from_slice(&kv_a[t * kv_out..t * kv_out + hd]);
            let kp = &mut k_pe_new[t * rd..(t + 1) * rd];
            kp.copy_from_slice(&kv_a[t * kv_out + hd..(t + 1) * kv_out]);
            rope_apply(kp, &cos, &sin);
        }
        let mut c_kv_new = vec![0.0f32; n_tok * hd];
        let mut c_kv_inv = vec![0.0f32; n_tok];
        rmsnorm_rows(&c_kv_raw, &self.kv_a_layernorm, n_tok, hd, self.rms_norm_eps, &mut c_kv_new, &mut c_kv_inv);

        // 3. Lightning Indexer queries, keys, and per-head weights
        let mut q_idx = vec![0.0f32; n_tok * self.index_n_heads * self.index_head_dim];
        linear_fwd(&q_lat_norm, &self.idx_wq, n_tok, self.index_n_heads * self.index_head_dim, qr, &mut q_idx);
        let mut k_idx_new = vec![0.0f32; n_tok * self.index_head_dim];
        linear_fwd(x, &self.idx_wk, n_tok, self.index_head_dim, h, &mut k_idx_new);
        let mut w_idx = vec![0.0f32; n_tok * self.index_n_heads];
        linear_fwd(x, &self.idx_weights, n_tok, self.index_n_heads, h, &mut w_idx);

        // 4. Assemble full KV sequence (with optional cache)
        let (total_kv, c_kv_all, k_pe_all, k_idx_all) = if let Some((c, li)) = cache {
            let ed = c.entry_dim();
            let mut packed = vec![0.0f32; n_tok * ed];
            for t in 0..n_tok {
                let row = &mut packed[t * ed..(t + 1) * ed];
                row[..hd].copy_from_slice(&c_kv_new[t * hd..(t + 1) * hd]);
                row[hd..hd + rd].copy_from_slice(&k_pe_new[t * rd..(t + 1) * rd]);
                row[hd + rd..].copy_from_slice(&k_idx_new[t * self.index_head_dim..(t + 1) * self.index_head_dim]);
            }
            c.append(li, &packed);
            let total = start_pos + n_tok;
            let buf = &c.layers[li];
            let mut ck = vec![0.0f32; total * hd];
            let mut kp = vec![0.0f32; total * rd];
            let mut ki = vec![0.0f32; total * self.index_head_dim];
            for s in 0..total {
                let row = &buf[s * ed..(s + 1) * ed];
                ck[s * hd..(s + 1) * hd].copy_from_slice(&row[..hd]);
                kp[s * rd..(s + 1) * rd].copy_from_slice(&row[hd..hd + rd]);
                ki[s * self.index_head_dim..(s + 1) * self.index_head_dim].copy_from_slice(&row[hd + rd..]);
            }
            (total, ck, kp, ki)
        } else {
            (n_tok, c_kv_new.clone(), k_pe_new.clone(), k_idx_new)
        };
        let _ = total_kv;

        // 5. Sparse/Dense Causal Attention over single-KV head
        let attn_scale = 1.0 / (qk_d as f32).sqrt();
        let mut ctx = vec![0.0f32; n_tok * nh * hd];
        let mut selected_all: Vec<Vec<usize>> = if save { Vec::with_capacity(n_tok) } else { Vec::new() };
        let mut probs_all: Vec<Vec<f32>> = if save { Vec::with_capacity(n_tok * nh) } else { Vec::new() };

        for t in 0..n_tok {
            let pos_q = start_pos + t;
            let q_idx_row = &q_idx[t * self.index_n_heads * self.index_head_dim..(t + 1) * self.index_n_heads * self.index_head_dim];
            let w_idx_row = &w_idx[t * self.index_n_heads..(t + 1) * self.index_n_heads];
            let sel = self.select_topk_positions(q_idx_row, w_idx_row, &k_idx_all, pos_q);
            let m_sel = sel.len();

            for head in 0..nh {
                let qn = &q_nope[(t * nh + head) * hd..(t * nh + head + 1) * hd];
                let qr_v = &q_rope[(t * nh + head) * rd..(t * nh + head + 1) * rd];
                let mut scores = vec![0.0f32; m_sel];
                let mut max_s = f32::NEG_INFINITY;
                for (idx, &s) in sel.iter().enumerate() {
                    let kv_s = &c_kv_all[s * hd..(s + 1) * hd];
                    let kp_s = &k_pe_all[s * rd..(s + 1) * rd];
                    let mut dot = 0.0f32;
                    for d in 0..hd {
                        dot += qn[d] * kv_s[d];
                    }
                    for d in 0..rd {
                        dot += qr_v[d] * kp_s[d];
                    }
                    let sc = dot * attn_scale;
                    scores[idx] = sc;
                    if sc > max_s {
                        max_s = sc;
                    }
                }
                let mut sum_e = 0.0f32;
                for sc in &mut scores {
                    *sc = (*sc - max_s).exp();
                    sum_e += *sc;
                }
                let inv_e = 1.0 / sum_e;
                for sc in &mut scores {
                    *sc *= inv_e;
                }
                let out_h = &mut ctx[(t * nh + head) * hd..(t * nh + head + 1) * hd];
                for (idx, &s) in sel.iter().enumerate() {
                    let p = scores[idx];
                    let kv_s = &c_kv_all[s * hd..(s + 1) * hd];
                    for d in 0..hd {
                        out_h[d] += p * kv_s[d];
                    }
                }
                if save {
                    probs_all.push(scores);
                }
            }
            if save {
                selected_all.push(sel);
            }
        }

        // 6. Grouped low-rank output projection: ctx [T, o_groups, hpg*hd] -> o_lat [T, o_lora_rank] -> out [T, H]
        let g = self.o_groups;
        let hpg = nh / g;
        let g_in = hpg * hd;
        let g_rank = self.o_lora_rank / g;
        let mut o_lat = vec![0.0f32; n_tok * self.o_lora_rank];
        for grp in 0..g {
            let mut x_grp = vec![0.0f32; n_tok * g_in];
            for t in 0..n_tok {
                x_grp[t * g_in..(t + 1) * g_in]
                    .copy_from_slice(&ctx[t * nh * hd + grp * g_in..t * nh * hd + (grp + 1) * g_in]);
            }
            let w_grp = &self.o_a_proj[grp * g_rank * g_in..(grp + 1) * g_rank * g_in];
            let mut y_grp = vec![0.0f32; n_tok * g_rank];
            linear_fwd(&x_grp, w_grp, n_tok, g_rank, g_in, &mut y_grp);
            for t in 0..n_tok {
                o_lat[t * self.o_lora_rank + grp * g_rank..t * self.o_lora_rank + (grp + 1) * g_rank]
                    .copy_from_slice(&y_grp[t * g_rank..(t + 1) * g_rank]);
            }
        }

        let out = linear_lora_fwd(
            &o_lat,
            &self.o_b_proj,
            lora.and_then(|l| l.o_b.as_ref()),
            lora_scale,
            n_tok,
            h,
            self.o_lora_rank,
        );

        let saved = if save {
            Some(CsaSaved {
                x: x.to_vec(),
                q_lat,
                q_lat_inv,
                q_lat_norm,
                q_nope,
                q_rope,
                c_kv_raw,
                c_kv_inv,
                c_kv: c_kv_new,
                k_pe: k_pe_new,
                selected: selected_all,
                attn_probs: probs_all,
                o_lat,
            })
        } else {
            None
        };
        (out, saved)
    }

    fn backward(
        &self,
        saved: &CsaSaved,
        dout: &[f32],
        n_tok: usize,
        lora: Option<&CsaLoraLayer>,
        mut grads: Option<&mut CsaLoraLayer>,
        lora_scale: f32,
        dx: &mut [f32],
    ) {
        let h = self.hidden_size;
        let nh = self.num_heads;
        let hd = self.head_dim;
        let rd = self.qk_rope_head_dim;
        let qk_d = self.qk_head_dim();
        let qr = self.q_lora_rank;

        // 1. o_b_proj backward
        let mut do_lat = vec![0.0f32; n_tok * self.o_lora_rank];
        linear_lora_bwd(
            &saved.o_lat,
            &self.o_b_proj,
            lora.and_then(|l| l.o_b.as_ref()),
            grads.as_mut().and_then(|g| g.o_b.as_mut()),
            lora_scale,
            dout,
            n_tok,
            h,
            self.o_lora_rank,
            &mut do_lat,
        );

        // 2. Grouped o_a_proj backward
        let g = self.o_groups;
        let hpg = nh / g;
        let g_in = hpg * hd;
        let g_rank = self.o_lora_rank / g;
        let mut dctx = vec![0.0f32; n_tok * nh * hd];
        for grp in 0..g {
            let mut dy_grp = vec![0.0f32; n_tok * g_rank];
            for t in 0..n_tok {
                dy_grp[t * g_rank..(t + 1) * g_rank]
                    .copy_from_slice(&do_lat[t * self.o_lora_rank + grp * g_rank..t * self.o_lora_rank + (grp + 1) * g_rank]);
            }
            let w_grp = &self.o_a_proj[grp * g_rank * g_in..(grp + 1) * g_rank * g_in];
            let mut dx_grp = vec![0.0f32; n_tok * g_in];
            sgemm(false, false, n_tok, g_in, g_rank, 1.0, &dy_grp, w_grp, 0.0, &mut dx_grp);
            for t in 0..n_tok {
                dctx[t * nh * hd + grp * g_in..t * nh * hd + (grp + 1) * g_in]
                    .copy_from_slice(&dx_grp[t * g_in..(t + 1) * g_in]);
            }
        }

        // 3. Attention backward over selected sparse/dense positions
        let attn_scale = 1.0 / (qk_d as f32).sqrt();
        let mut dq_nope = vec![0.0f32; n_tok * nh * hd];
        let mut dq_rope = vec![0.0f32; n_tok * nh * rd];
        let mut dc_kv = vec![0.0f32; n_tok * hd];
        let mut dk_pe = vec![0.0f32; n_tok * rd];

        for t in 0..n_tok {
            let sel = &saved.selected[t];
            let m_sel = sel.len();
            for head in 0..nh {
                let probs = &saved.attn_probs[t * nh + head];
                let dctx_h = &dctx[(t * nh + head) * hd..(t * nh + head + 1) * hd];
                let mut dprobs = vec![0.0f32; m_sel];
                let mut dot_pd = 0.0f32;
                for (idx, &s) in sel.iter().enumerate() {
                    let kv_s = &saved.c_kv[s * hd..(s + 1) * hd];
                    let p = probs[idx];
                    let mut dp = 0.0f32;
                    for d in 0..hd {
                        dp += dctx_h[d] * kv_s[d];
                        dc_kv[s * hd + d] += p * dctx_h[d];
                    }
                    dprobs[idx] = dp;
                    dot_pd += p * dp;
                }
                let qn = &saved.q_nope[(t * nh + head) * hd..(t * nh + head + 1) * hd];
                let qr_v = &saved.q_rope[(t * nh + head) * rd..(t * nh + head + 1) * rd];
                let dqn = &mut dq_nope[(t * nh + head) * hd..(t * nh + head + 1) * hd];
                let dqr = &mut dq_rope[(t * nh + head) * rd..(t * nh + head + 1) * rd];
                for (idx, &s) in sel.iter().enumerate() {
                    let ds = probs[idx] * (dprobs[idx] - dot_pd) * attn_scale;
                    let kv_s = &saved.c_kv[s * hd..(s + 1) * hd];
                    let kp_s = &saved.k_pe[s * rd..(s + 1) * rd];
                    for d in 0..hd {
                        dqn[d] += ds * kv_s[d];
                        dc_kv[s * hd + d] += ds * qn[d];
                    }
                    for d in 0..rd {
                        dqr[d] += ds * kp_s[d];
                        dk_pe[s * rd + d] += ds * qr_v[d];
                    }
                }
            }
        }

        // 4. KV norm + RoPE + kv_a_proj backward
        let mut dc_kv_raw = vec![0.0f32; n_tok * hd];
        rmsnorm_rows_bwd(&saved.c_kv_raw, &self.kv_a_layernorm, &saved.c_kv_inv, &dc_kv, n_tok, hd, &mut dc_kv_raw);

        let kv_out = hd + rd;
        let mut dkv_a = vec![0.0f32; n_tok * kv_out];
        let mut cos = vec![0.0f32; rd / 2];
        let mut sin = vec![0.0f32; rd / 2];
        for t in 0..n_tok {
            rope_cs(&self.rope_inv_freq, t, &mut cos, &mut sin);
            dkv_a[t * kv_out..t * kv_out + hd].copy_from_slice(&dc_kv_raw[t * hd..(t + 1) * hd]);
            let dkp = &mut dk_pe[t * rd..(t + 1) * rd];
            rope_apply_bwd(dkp, &cos, &sin);
            dkv_a[t * kv_out + hd..(t + 1) * kv_out].copy_from_slice(dkp);
        }
        linear_lora_bwd(
            &saved.x,
            &self.kv_a_proj,
            lora.and_then(|l| l.kv_a.as_ref()),
            grads.as_mut().and_then(|g| g.kv_a.as_mut()),
            lora_scale,
            &dkv_a,
            n_tok,
            kv_out,
            h,
            dx,
        );

        // 5. Q RoPE + q_b_proj + q_a_layernorm + q_a_proj backward
        let mut dq_full = vec![0.0f32; n_tok * nh * qk_d];
        for t in 0..n_tok {
            rope_cs(&self.rope_inv_freq, t, &mut cos, &mut sin);
            for head in 0..nh {
                let dqr = &mut dq_rope[(t * nh + head) * rd..(t * nh + head + 1) * rd];
                rope_apply_bwd(dqr, &cos, &sin);
                let dst = &mut dq_full[(t * nh + head) * qk_d..(t * nh + head + 1) * qk_d];
                dst[..hd].copy_from_slice(&dq_nope[(t * nh + head) * hd..(t * nh + head + 1) * hd]);
                dst[hd..].copy_from_slice(dqr);
            }
        }
        let mut dq_lat_norm = vec![0.0f32; n_tok * qr];
        linear_lora_bwd(
            &saved.q_lat_norm,
            &self.q_b_proj,
            lora.and_then(|l| l.q_b.as_ref()),
            grads.as_mut().and_then(|g| g.q_b.as_mut()),
            lora_scale,
            &dq_full,
            n_tok,
            nh * qk_d,
            qr,
            &mut dq_lat_norm,
        );
        let mut dq_lat = vec![0.0f32; n_tok * qr];
        rmsnorm_rows_bwd(&saved.q_lat, &self.q_a_layernorm, &saved.q_lat_inv, &dq_lat_norm, n_tok, qr, &mut dq_lat);
        linear_lora_bwd(
            &saved.x,
            &self.q_a_proj,
            lora.and_then(|l| l.q_a.as_ref()),
            grads.as_mut().and_then(|g| g.q_a.as_mut()),
            lora_scale,
            &dq_lat,
            n_tok,
            qr,
            h,
            dx,
        );
    }
}

// ----------------------------------------------------------------------------------------------- SwiGLU & V4 MoE

#[derive(Clone, Debug)]
pub struct V4SwiGluMlp {
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub gate_proj: Vec<f32>,
    pub up_proj: Vec<f32>,
    pub down_proj: Vec<f32>,
}

impl V4SwiGluMlp {
    pub fn random(hidden_size: usize, intermediate_size: usize, rng: &mut Rng) -> Self {
        let scale = 0.08;
        Self {
            hidden_size,
            intermediate_size,
            gate_proj: rand_weight(rng, intermediate_size * hidden_size, scale),
            up_proj: rand_weight(rng, intermediate_size * hidden_size, scale),
            down_proj: rand_weight(rng, hidden_size * intermediate_size, scale),
        }
    }

    pub fn forward(&self, x: &[f32], n_tok: usize) -> Vec<f32> {
        let (h, im) = (self.hidden_size, self.intermediate_size);
        let mut g = vec![0.0f32; n_tok * im];
        let mut u = vec![0.0f32; n_tok * im];
        linear_fwd(x, &self.gate_proj, n_tok, im, h, &mut g);
        linear_fwd(x, &self.up_proj, n_tok, im, h, &mut u);
        for i in 0..n_tok * im {
            g[i] = silu(g[i]) * u[i];
        }
        let mut out = vec![0.0f32; n_tok * h];
        linear_fwd(&g, &self.down_proj, n_tok, h, im, &mut out);
        out
    }

    pub fn backward(&self, x: &[f32], dout: &[f32], n_tok: usize, dx: &mut [f32]) {
        let (h, im) = (self.hidden_size, self.intermediate_size);
        let mut g = vec![0.0f32; n_tok * im];
        let mut u = vec![0.0f32; n_tok * im];
        linear_fwd(x, &self.gate_proj, n_tok, im, h, &mut g);
        linear_fwd(x, &self.up_proj, n_tok, im, h, &mut u);
        let mut dact = vec![0.0f32; n_tok * im];
        sgemm(false, false, n_tok, im, h, 1.0, dout, &self.down_proj, 0.0, &mut dact);
        let mut dg = vec![0.0f32; n_tok * im];
        let mut du = vec![0.0f32; n_tok * im];
        for i in 0..n_tok * im {
            let s = sigmoid(g[i]);
            let si = g[i] * s;
            let dsi = s * (1.0 + g[i] * (1.0 - s));
            du[i] = dact[i] * si;
            dg[i] = dact[i] * u[i] * dsi;
        }
        sgemm(false, false, n_tok, h, im, 1.0, &dg, &self.gate_proj, 1.0, dx);
        sgemm(false, false, n_tok, h, im, 1.0, &du, &self.up_proj, 1.0, dx);
    }
}

/// DeepSeek-V4 MoE block: supports Hash-Routing (`tid2eid`) for layers `< num_hash_layers`,
/// dynamic `sqrtsoftplus` / `sigmoid` / `softmax` top-k routing for layers `>= num_hash_layers`,
/// and always-on shared SwiGLU experts.
#[derive(Clone, Debug)]
pub struct DeepSeekV4MoeLayer {
    pub hidden_size: usize,
    pub n_routed_experts: usize,
    pub num_experts_per_tok: usize,
    pub scoring_func: V4ScoringFunc,
    pub norm_topk_prob: bool,
    pub routed_scaling_factor: f32,
    /// `[n_routed_experts, hidden_size]`
    pub gate_weight: Vec<f32>,
    /// `[n_routed_experts]`
    pub e_score_correction_bias: Vec<f32>,
    /// Optional static token-ID -> expert-IDs table `[vocab_size, num_experts_per_tok]` for hash layers.
    pub tid2eid: Option<Vec<i64>>,
    pub experts: Vec<V4SwiGluMlp>,
    pub shared_experts: Option<V4SwiGluMlp>,
}

pub(crate) struct V4RouteResult {
    pub indices: Vec<usize>,
    pub weights: Vec<f32>,
    pub raw_logits: Vec<f32>,
    pub scores: Vec<f32>,
}

impl DeepSeekV4MoeLayer {
    pub fn random(cfg: &DeepSeekV4Config, is_hash: bool, rng: &mut Rng) -> Self {
        let h = cfg.hidden_size;
        let e = cfg.n_routed_experts;
        let k = cfg.num_experts_per_tok;
        let tid2eid = if is_hash {
            let mut tbl = vec![0i64; cfg.vocab_size * k];
            for tid in 0..cfg.vocab_size {
                // Deterministic distinct expert IDs per token
                for j in 0..k {
                    tbl[tid * k + j] = ((tid.wrapping_mul(31).wrapping_add(j * 7 + 1)) % e) as i64;
                }
            }
            Some(tbl)
        } else {
            None
        };
        let experts = (0..e)
            .map(|_| V4SwiGluMlp::random(h, cfg.moe_intermediate_size, rng))
            .collect();
        let shared_experts = if cfg.n_shared_experts > 0 {
            Some(V4SwiGluMlp::random(h, cfg.n_shared_experts * cfg.moe_intermediate_size, rng))
        } else {
            None
        };
        Self {
            hidden_size: h,
            n_routed_experts: e,
            num_experts_per_tok: k,
            scoring_func: cfg.scoring_func,
            norm_topk_prob: cfg.norm_topk_prob,
            routed_scaling_factor: cfg.routed_scaling_factor,
            gate_weight: rand_weight(rng, e * h, 0.08),
            e_score_correction_bias: vec![0.0; e],
            tid2eid,
            experts,
            shared_experts,
        }
    }

    pub(crate) fn route(&self, x: &[f32], token_ids: &[u32], n_tok: usize) -> V4RouteResult {
        let h = self.hidden_size;
        let e = self.n_routed_experts;
        let k = self.num_experts_per_tok;
        let mut raw_logits = vec![0.0f32; n_tok * e];
        linear_fwd(x, &self.gate_weight, n_tok, e, h, &mut raw_logits);

        let mut scores = vec![0.0f32; n_tok * e];
        for t in 0..n_tok {
            let lr = &raw_logits[t * e..(t + 1) * e];
            let sr = &mut scores[t * e..(t + 1) * e];
            match self.scoring_func {
                V4ScoringFunc::SqrtSoftplus => {
                    for i in 0..e {
                        sr[i] = sqrtsoftplus(lr[i]);
                    }
                }
                V4ScoringFunc::Sigmoid => {
                    for i in 0..e {
                        sr[i] = sigmoid(lr[i]);
                    }
                }
                V4ScoringFunc::Softmax => {
                    let m = lr.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                    let mut sum = 0.0f32;
                    for i in 0..e {
                        sr[i] = (lr[i] - m).exp();
                        sum += sr[i];
                    }
                    let inv = 1.0 / sum;
                    for v in sr.iter_mut() {
                        *v *= inv;
                    }
                }
            }
        }

        let mut indices = vec![0usize; n_tok * k];
        let mut weights = vec![0.0f32; n_tok * k];

        for t in 0..n_tok {
            let sr = &scores[t * e..(t + 1) * e];
            if let Some(ref tbl) = self.tid2eid {
                let tid = token_ids[t] as usize;
                for j in 0..k {
                    let eid = (tbl[tid * k + j].rem_euclid(e as i64)) as usize;
                    indices[t * k + j] = eid;
                    weights[t * k + j] = sr[eid];
                }
            } else {
                let mut cands: Vec<(usize, f32)> = (0..e)
                    .map(|i| (i, sr[i] + self.e_score_correction_bias[i]))
                    .collect();
                cands.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(Ordering::Equal).then(a.0.cmp(&b.0)));
                for j in 0..k {
                    let eid = cands[j].0;
                    indices[t * k + j] = eid;
                    weights[t * k + j] = sr[eid];
                }
            }

            if self.norm_topk_prob && k > 1 {
                let sum: f32 = weights[t * k..(t + 1) * k].iter().sum();
                let denom = sum + 1e-20;
                for j in 0..k {
                    weights[t * k + j] = (weights[t * k + j] / denom) * self.routed_scaling_factor;
                }
            } else {
                for j in 0..k {
                    weights[t * k + j] *= self.routed_scaling_factor;
                }
            }
        }

        V4RouteResult {
            indices,
            weights,
            raw_logits,
            scores,
        }
    }

    pub fn forward(&self, x: &[f32], token_ids: &[u32], n_tok: usize) -> Vec<f32> {
        self.forward_with_route(x, token_ids, n_tok).0
    }

    pub(crate) fn forward_with_route(&self, x: &[f32], token_ids: &[u32], n_tok: usize) -> (Vec<f32>, V4RouteResult) {
        let h = self.hidden_size;
        let k = self.num_experts_per_tok;
        let route = self.route(x, token_ids, n_tok);
        let mut out = if let Some(ref shared) = self.shared_experts {
            shared.forward(x, n_tok)
        } else {
            vec![0.0f32; n_tok * h]
        };

        for t in 0..n_tok {
            let xt = &x[t * h..(t + 1) * h];
            let ot = &mut out[t * h..(t + 1) * h];
            for j in 0..k {
                let eid = route.indices[t * k + j];
                let w = route.weights[t * k + j];
                let y = self.experts[eid].forward(xt, 1);
                for d in 0..h {
                    ot[d] += w * y[d];
                }
            }
        }
        (out, route)
    }

    pub(crate) fn backward(&self, x: &[f32], route: &V4RouteResult, dout: &[f32], n_tok: usize, dx: &mut [f32]) {
        let h = self.hidden_size;
        let e = self.n_routed_experts;
        let k = self.num_experts_per_tok;

        if let Some(ref shared) = self.shared_experts {
            shared.backward(x, dout, n_tok, dx);
        }

        let mut dlogits = vec![0.0f32; n_tok * e];
        let mut dw = vec![0.0f32; k];
        let mut dsc_sel = vec![0.0f32; k];
        let mut scaled_dout = vec![0.0f32; h];

        for t in 0..n_tok {
            let xt = &x[t * h..(t + 1) * h];
            let dxt = &mut dx[t * h..(t + 1) * h];
            let dot_t = &dout[t * h..(t + 1) * h];

            for j in 0..k {
                let eid = route.indices[t * k + j];
                let w = route.weights[t * k + j];
                let y = self.experts[eid].forward(xt, 1);
                let mut d = 0.0f32;
                for i in 0..h {
                    d += dot_t[i] * y[i];
                    scaled_dout[i] = dot_t[i] * w;
                }
                dw[j] = d;
                self.experts[eid].backward(xt, &scaled_dout, 1, dxt);
            }

            let sc_row = &route.scores[t * e..(t + 1) * e];
            let lr_row = &route.raw_logits[t * e..(t + 1) * e];
            if self.norm_topk_prob && k > 1 {
                let mut sum_s = 0.0f32;
                for j in 0..k {
                    sum_s += sc_row[route.indices[t * k + j]];
                }
                let denom = sum_s + 1e-20;
                let mut dot_ws = 0.0f32;
                for j in 0..k {
                    let s_j = sc_row[route.indices[t * k + j]];
                    dot_ws += dw[j] * self.routed_scaling_factor * (s_j / denom);
                }
                for j in 0..k {
                    dsc_sel[j] = (dw[j] * self.routed_scaling_factor - dot_ws) / denom;
                }
            } else {
                for j in 0..k {
                    dsc_sel[j] = dw[j] * self.routed_scaling_factor;
                }
            }

            let dl = &mut dlogits[t * e..(t + 1) * e];
            match self.scoring_func {
                V4ScoringFunc::SqrtSoftplus => {
                    for j in 0..k {
                        let eid = route.indices[t * k + j];
                        dl[eid] += dsc_sel[j] * sqrtsoftplus_grad(lr_row[eid]);
                    }
                }
                V4ScoringFunc::Sigmoid => {
                    for j in 0..k {
                        let eid = route.indices[t * k + j];
                        let s = sc_row[eid];
                        dl[eid] += dsc_sel[j] * s * (1.0 - s);
                    }
                }
                V4ScoringFunc::Softmax => {
                    let mut dot_p = 0.0f32;
                    for j in 0..k {
                        let eid = route.indices[t * k + j];
                        dot_p += sc_row[eid] * dsc_sel[j];
                    }
                    for j in 0..k {
                        let eid = route.indices[t * k + j];
                        dl[eid] += sc_row[eid] * dsc_sel[j];
                    }
                    for eid in 0..e {
                        dl[eid] -= sc_row[eid] * dot_p;
                    }
                }
            }
        }
        sgemm(false, false, n_tok, h, e, 1.0, &dlogits, &self.gate_weight, 1.0, dx);
    }
}

// ----------------------------------------------------------------------------------------------- Full DeepSeek-V4 Model

/// One DeepSeek-V4 decoder layer (mHC + CSA + mHC + Hash/Dynamic MoE).
#[derive(Clone, Debug)]
pub struct DeepSeekV4DecoderLayer {
    pub attn_hc: HyperConnection,
    pub input_layernorm: Vec<f32>,
    pub self_attn: CsaLayer,
    pub ffn_hc: HyperConnection,
    pub post_attention_layernorm: Vec<f32>,
    pub mlp: DeepSeekV4MoeLayer,
}

/// Full DeepSeek-V4 (`DeepseekV4ForCausalLM`) language model.
#[derive(Clone, Debug)]
pub struct DeepSeekV4Model {
    pub cfg: DeepSeekV4Config,
    /// `[vocab_size, hidden_size]`
    pub embed_tokens: Vec<f32>,
    pub layers: Vec<DeepSeekV4DecoderLayer>,
    /// Final RMSNorm `[hidden_size]`
    pub norm: Vec<f32>,
    /// `[vocab_size, hidden_size]`
    pub lm_head: Vec<f32>,
    /// Optional host-RAM / `mmap`-backed Engram N-gram hash table (zero GPU VRAM).
    pub engram_table: Option<EngramTable>,
    /// Per-layer optional context-aware Engram fusion modules (length `num_hidden_layers`).
    pub engram_layers: Vec<Option<EngramLayer>>,
}

struct V4LayerSaved {
    attn_hc: HcSaved,
    attn_sub_in: Vec<f32>,
    inv1: Vec<f32>,
    csa: CsaSaved,
    ffn_hc: HcSaved,
    ffn_sub_in: Vec<f32>,
    inv2: Vec<f32>,
    x_norm2: Vec<f32>,
    route: V4RouteResult,
}

fn load_st_f32(st: &StCollection, name: &str, expected: &[usize]) -> Result<Vec<f32>, String> {
    let file = st.file_of(name)?;
    let info = file
        .info(name)
        .ok_or_else(|| format!("tensor '{name}' not found in {}", st.dir.display()))?;
    if info.shape.as_slice() != expected {
        return Err(format!("tensor '{name}': shape mismatch: expected {expected:?}, got {:?}", info.shape));
    }
    file.read_f32(name)
}

fn load_hc_from_st(st: &StCollection, prefix: &str, alt_prefix: Option<&str>, cfg: &DeepSeekV4Config) -> Result<HyperConnection, String> {
    let p = if st.has(&format!("{prefix}.base")) {
        prefix
    } else if let Some(alt) = alt_prefix.filter(|a| st.has(&format!("{a}.base"))) {
        alt
    } else {
        prefix
    };
    let pdim = HyperConnection::param_dim(cfg.hc_mult);
    let base = load_st_f32(st, &format!("{p}.base"), &[pdim])?;
    let fn_weight = load_st_f32(st, &format!("{p}.fn"), &[pdim, cfg.hidden_size])?;
    let scale_v = load_st_f32(st, &format!("{p}.scale"), &[3])?;
    Ok(HyperConnection {
        hc_mult: cfg.hc_mult,
        hidden_size: cfg.hidden_size,
        hc_eps: cfg.hc_eps,
        hc_sinkhorn_iters: cfg.hc_sinkhorn_iters,
        base,
        fn_weight,
        scale: [scale_v[0], scale_v[1], scale_v[2]],
    })
}

impl DeepSeekV4Model {
    /// Construct a randomly initialized DeepSeek-V4 model for testing / fixture generation.
    pub fn init_random(cfg: DeepSeekV4Config, seed: u64) -> Self {
        let mut rng = Rng::new(seed);
        let h = cfg.hidden_size;
        let embed_tokens = rand_weight(&mut rng, cfg.vocab_size * h, 0.1);
        let layers = (0..cfg.num_hidden_layers)
            .map(|li| DeepSeekV4DecoderLayer {
                attn_hc: HyperConnection::random(&cfg, &mut rng),
                input_layernorm: vec![1.0; h],
                self_attn: CsaLayer::random(&cfg, &mut rng),
                ffn_hc: HyperConnection::random(&cfg, &mut rng),
                post_attention_layernorm: vec![1.0; h],
                mlp: DeepSeekV4MoeLayer::random(&cfg, cfg.is_hash_layer(li), &mut rng),
            })
            .collect();
        let norm = vec![1.0; h];
        let lm_head = if cfg.tie_word_embeddings {
            embed_tokens.clone()
        } else {
            rand_weight(&mut rng, cfg.vocab_size * h, 0.08)
        };
        let (engram_table, engram_layers) = if let Some(ref ecfg) = cfg.engram.as_ref().filter(|e| e.enabled) {
            let table = EngramTable::init_random(ecfg, rng.next_u64());
            let elayers = (0..cfg.num_hidden_layers)
                .map(|li| {
                    if ecfg.has_layer(li) {
                        Some(EngramLayer::random(ecfg, h, cfg.rms_norm_eps, &mut rng))
                    } else {
                        None
                    }
                })
                .collect();
            (Some(table), elayers)
        } else {
            (None, vec![None; cfg.num_hidden_layers])
        };
        Self {
            cfg,
            embed_tokens,
            layers,
            norm,
            lm_head,
            engram_table,
            engram_layers,
        }
    }

    /// Save this DeepSeek-V4 model to a HuggingFace directory (`config.json` + `model.safetensors`).
    pub fn save_hf_dir(&self, dir: &Path, dtype: Dtype) -> Result<(), String> {
        if !matches!(dtype, Dtype::F32 | Dtype::BF16 | Dtype::F16) {
            return Err(format!("save_hf_dir: unsupported float dtype {dtype:?}"));
        }
        std::fs::create_dir_all(dir).map_err(|e| format!("mkdir {}: {e}", dir.display()))?;
        std::fs::write(dir.join("config.json"), self.cfg.to_json_string())
            .map_err(|e| format!("write config.json: {e}"))?;

        let h = self.cfg.hidden_size;
        let nh = self.cfg.num_attention_heads;
        let hd = self.cfg.head_dim;
        let rd = self.cfg.qk_rope_head_dim;
        let qk_d = self.cfg.qk_head_dim();
        let qr = self.cfg.q_lora_rank;
        let hpg = nh / self.cfg.o_groups;
        let pdim = HyperConnection::param_dim(self.cfg.hc_mult);

        enum Payload<'a> {
            Float(&'a [f32], Dtype),
            I64(&'a [i64]),
        }

        let mut plan: Vec<(String, Dtype, Vec<usize>)> = Vec::new();
        let mut payloads: Vec<(String, Payload)> = Vec::new();

        let mut push_f = |name: String, shape: Vec<usize>, data: &'static [f32]| {
            let _ = (name, shape, data);
        };
        let _ = &mut push_f;

        macro_rules! add_f {
            ($name:expr, $shape:expr, $data:expr, $dt:expr) => {{
                let n: String = $name;
                plan.push((n.clone(), $dt, $shape));
                payloads.push((n, Payload::Float($data, $dt)));
            }};
        }

        add_f!("model.embed_tokens.weight".into(), vec![self.cfg.vocab_size, h], &self.embed_tokens, dtype);
        for (li, layer) in self.layers.iter().enumerate() {
            let p = format!("model.layers.{li}");
            add_f!(format!("{p}.attn_hc.base"), vec![pdim], &layer.attn_hc.base, Dtype::F32);
            add_f!(format!("{p}.attn_hc.fn"), vec![pdim, h], &layer.attn_hc.fn_weight, dtype);
            add_f!(format!("{p}.attn_hc.scale"), vec![3], &layer.attn_hc.scale, Dtype::F32);
            add_f!(format!("{p}.input_layernorm.weight"), vec![h], &layer.input_layernorm, Dtype::F32);

            let a = &layer.self_attn;
            add_f!(format!("{p}.self_attn.q_a_proj.weight"), vec![qr, h], &a.q_a_proj, dtype);
            add_f!(format!("{p}.self_attn.q_a_layernorm.weight"), vec![qr], &a.q_a_layernorm, Dtype::F32);
            add_f!(format!("{p}.self_attn.q_b_proj.weight"), vec![nh * qk_d, qr], &a.q_b_proj, dtype);
            add_f!(format!("{p}.self_attn.kv_a_proj.weight"), vec![hd + rd, h], &a.kv_a_proj, dtype);
            add_f!(format!("{p}.self_attn.kv_a_layernorm.weight"), vec![hd], &a.kv_a_layernorm, Dtype::F32);
            add_f!(format!("{p}.self_attn.o_a_proj.weight"), vec![self.cfg.o_lora_rank, hpg * hd], &a.o_a_proj, dtype);
            add_f!(format!("{p}.self_attn.o_b_proj.weight"), vec![h, self.cfg.o_lora_rank], &a.o_b_proj, dtype);
            add_f!(format!("{p}.self_attn.indexer.wq.weight"), vec![self.cfg.index_n_heads * self.cfg.index_head_dim, qr], &a.idx_wq, dtype);
            add_f!(format!("{p}.self_attn.indexer.wk.weight"), vec![self.cfg.index_head_dim, h], &a.idx_wk, dtype);
            add_f!(format!("{p}.self_attn.indexer.weights_proj.weight"), vec![self.cfg.index_n_heads, h], &a.idx_weights, dtype);

            add_f!(format!("{p}.ffn_hc.base"), vec![pdim], &layer.ffn_hc.base, Dtype::F32);
            add_f!(format!("{p}.ffn_hc.fn"), vec![pdim, h], &layer.ffn_hc.fn_weight, dtype);
            add_f!(format!("{p}.ffn_hc.scale"), vec![3], &layer.ffn_hc.scale, Dtype::F32);
            add_f!(format!("{p}.post_attention_layernorm.weight"), vec![h], &layer.post_attention_layernorm, Dtype::F32);

            let m = &layer.mlp;
            add_f!(format!("{p}.mlp.gate.weight"), vec![self.cfg.n_routed_experts, h], &m.gate_weight, dtype);
            add_f!(format!("{p}.mlp.gate.e_score_correction_bias"), vec![self.cfg.n_routed_experts], &m.e_score_correction_bias, Dtype::F32);
            if let Some(ref tbl) = m.tid2eid {
                let n = format!("{p}.mlp.tid2eid");
                plan.push((n.clone(), Dtype::I64, vec![self.cfg.vocab_size, self.cfg.num_experts_per_tok]));
                payloads.push((n, Payload::I64(tbl)));
            }
            if let Some(ref sh) = m.shared_experts {
                let sim = sh.intermediate_size;
                add_f!(format!("{p}.mlp.shared_experts.gate_proj.weight"), vec![sim, h], &sh.gate_proj, dtype);
                add_f!(format!("{p}.mlp.shared_experts.up_proj.weight"), vec![sim, h], &sh.up_proj, dtype);
                add_f!(format!("{p}.mlp.shared_experts.down_proj.weight"), vec![h, sim], &sh.down_proj, dtype);
            }
            for (ei, ex) in m.experts.iter().enumerate() {
                let im = ex.intermediate_size;
                add_f!(format!("{p}.mlp.experts.{ei}.gate_proj.weight"), vec![im, h], &ex.gate_proj, dtype);
                add_f!(format!("{p}.mlp.experts.{ei}.up_proj.weight"), vec![im, h], &ex.up_proj, dtype);
                add_f!(format!("{p}.mlp.experts.{ei}.down_proj.weight"), vec![h, im], &ex.down_proj, dtype);
            }
            if let Some(Some(el)) = self.engram_layers.get(li) {
                add_f!(format!("{p}.engram.w_k.weight"), vec![h, el.engram_total_dim], &el.w_k, dtype);
                add_f!(format!("{p}.engram.w_v.weight"), vec![h, el.engram_total_dim], &el.w_v, dtype);
                add_f!(format!("{p}.engram.norm_h.weight"), vec![h], &el.norm_h, Dtype::F32);
                add_f!(format!("{p}.engram.norm_k.weight"), vec![h], &el.norm_k, Dtype::F32);
                if el.conv_kernel > 0 {
                    add_f!(format!("{p}.engram.conv.weight"), vec![h, el.conv_kernel], &el.conv_weight, Dtype::F32);
                }
            }
        }
        add_f!("model.norm.weight".into(), vec![h], &self.norm, Dtype::F32);
        if !self.cfg.tie_word_embeddings {
            add_f!("lm_head.weight".into(), vec![self.cfg.vocab_size, h], &self.lm_head, dtype);
        }

        let mut meta = BTreeMap::new();
        meta.insert("format".to_string(), "pt".to_string());
        let mut writer = StWriter::create(&dir.join("model.safetensors"), plan, &meta)?;
        for (name, payload) in payloads {
            match payload {
                Payload::Float(data, Dtype::F32) => writer.write_f32(&name, data)?,
                Payload::Float(data, Dtype::BF16) => {
                    let buf: Vec<u16> = data.iter().map(|&x| f32_to_bf16(x)).collect();
                    writer.write_u16(&name, &buf)?;
                }
                Payload::Float(data, Dtype::F16) => {
                    let buf: Vec<u16> = data.iter().map(|&x| f32_to_f16(x)).collect();
                    writer.write_u16(&name, &buf)?;
                }
                Payload::I64(data) => writer.write_i64(&name, data)?,
                _ => unreachable!(),
            }
        }
        writer.finish()?;

        if let Some(ref table) = self.engram_table {
            table.save_file(&dir.join("engram.bin"), EngramDtype::from_st_dtype(dtype))?;
        }
        Ok(())
    }

    /// Load a DeepSeek-V4 model from a HuggingFace checkpoint directory.
    pub fn load_hf_dir(dir: &Path) -> Result<Self, String> {
        let cfg = DeepSeekV4Config::from_file(&dir.join("config.json"))?;
        let st = StCollection::open_dir(dir)?;
        let h = cfg.hidden_size;
        let nh = cfg.num_attention_heads;
        let hd = cfg.head_dim;
        let rd = cfg.qk_rope_head_dim;
        let qk_d = cfg.qk_head_dim();
        let qr = cfg.q_lora_rank;
        let hpg = nh / cfg.o_groups;

        let embed_tokens = load_st_f32(&st, "model.embed_tokens.weight", &[cfg.vocab_size, h])?;
        let norm = load_st_f32(&st, "model.norm.weight", &[h])?;
        let lm_head = if st.has("lm_head.weight") {
            load_st_f32(&st, "lm_head.weight", &[cfg.vocab_size, h])?
        } else if cfg.tie_word_embeddings {
            embed_tokens.clone()
        } else {
            return Err("deepseek_v4 checkpoint missing lm_head.weight and tie_word_embeddings=false".into());
        };

        let rope_inv = rope_inv_freq_yarn(
            rd,
            cfg.rope_theta,
            cfg.rope_yarn_factor,
            cfg.rope_original_max_position_embeddings,
        );

        let mut layers = Vec::with_capacity(cfg.num_hidden_layers);
        for li in 0..cfg.num_hidden_layers {
            let p = format!("model.layers.{li}");
            let attn_hc = load_hc_from_st(&st, &format!("{p}.attn_hc"), None, &cfg)?;
            let input_layernorm = load_st_f32(&st, &format!("{p}.input_layernorm.weight"), &[h])?;

            let kv_name = if st.has(&format!("{p}.self_attn.kv_a_proj.weight")) {
                format!("{p}.self_attn.kv_a_proj.weight")
            } else {
                format!("{p}.self_attn.kv_a_proj_with_mqa.weight")
            };
            let self_attn = CsaLayer {
                hidden_size: h,
                num_heads: nh,
                head_dim: hd,
                qk_rope_head_dim: rd,
                q_lora_rank: qr,
                o_lora_rank: cfg.o_lora_rank,
                o_groups: cfg.o_groups,
                index_n_heads: cfg.index_n_heads,
                index_head_dim: cfg.index_head_dim,
                index_topk: cfg.index_topk,
                rms_norm_eps: cfg.rms_norm_eps,
                rope_inv_freq: rope_inv.clone(),
                q_a_proj: load_st_f32(&st, &format!("{p}.self_attn.q_a_proj.weight"), &[qr, h])?,
                q_a_layernorm: load_st_f32(&st, &format!("{p}.self_attn.q_a_layernorm.weight"), &[qr])?,
                q_b_proj: load_st_f32(&st, &format!("{p}.self_attn.q_b_proj.weight"), &[nh * qk_d, qr])?,
                kv_a_proj: load_st_f32(&st, &kv_name, &[hd + rd, h])?,
                kv_a_layernorm: load_st_f32(&st, &format!("{p}.self_attn.kv_a_layernorm.weight"), &[hd])?,
                o_a_proj: load_st_f32(&st, &format!("{p}.self_attn.o_a_proj.weight"), &[cfg.o_lora_rank, hpg * hd])?,
                o_b_proj: load_st_f32(&st, &format!("{p}.self_attn.o_b_proj.weight"), &[h, cfg.o_lora_rank])?,
                idx_wq: load_st_f32(
                    &st,
                    &format!("{p}.self_attn.indexer.wq.weight"),
                    &[cfg.index_n_heads * cfg.index_head_dim, qr],
                )?,
                idx_wk: load_st_f32(&st, &format!("{p}.self_attn.indexer.wk.weight"), &[cfg.index_head_dim, h])?,
                idx_weights: load_st_f32(
                    &st,
                    &format!("{p}.self_attn.indexer.weights_proj.weight"),
                    &[cfg.index_n_heads, h],
                )?,
            };

            let ffn_hc = load_hc_from_st(&st, &format!("{p}.ffn_hc"), Some(&format!("{p}.mlp_hc")), &cfg)?;
            let post_attention_layernorm = load_st_f32(&st, &format!("{p}.post_attention_layernorm.weight"), &[h])?;

            let gate_weight = load_st_f32(&st, &format!("{p}.mlp.gate.weight"), &[cfg.n_routed_experts, h])?;
            let bias_name = format!("{p}.mlp.gate.e_score_correction_bias");
            let e_score_correction_bias = if st.has(&bias_name) {
                load_st_f32(&st, &bias_name, &[cfg.n_routed_experts])?
            } else {
                vec![0.0; cfg.n_routed_experts]
            };
            let tid_name = format!("{p}.mlp.tid2eid");
            let tid2eid = if cfg.is_hash_layer(li) || st.has(&tid_name) {
                let file = st.file_of(&tid_name)?;
                let info = file.info(&tid_name).ok_or_else(|| format!("missing {tid_name}"))?;
                if info.shape.as_slice() != [cfg.vocab_size, cfg.num_experts_per_tok] {
                    return Err(format!("tensor '{tid_name}': bad shape {:?}", info.shape));
                }
                Some(file.read_i64(&tid_name)?)
            } else {
                None
            };

            let shared_experts = if cfg.n_shared_experts > 0 {
                let sim = cfg.n_shared_experts * cfg.moe_intermediate_size;
                Some(V4SwiGluMlp {
                    hidden_size: h,
                    intermediate_size: sim,
                    gate_proj: load_st_f32(&st, &format!("{p}.mlp.shared_experts.gate_proj.weight"), &[sim, h])?,
                    up_proj: load_st_f32(&st, &format!("{p}.mlp.shared_experts.up_proj.weight"), &[sim, h])?,
                    down_proj: load_st_f32(&st, &format!("{p}.mlp.shared_experts.down_proj.weight"), &[h, sim])?,
                })
            } else {
                None
            };

            let mut experts = Vec::with_capacity(cfg.n_routed_experts);
            let im = cfg.moe_intermediate_size;
            for ei in 0..cfg.n_routed_experts {
                experts.push(V4SwiGluMlp {
                    hidden_size: h,
                    intermediate_size: im,
                    gate_proj: load_st_f32(&st, &format!("{p}.mlp.experts.{ei}.gate_proj.weight"), &[im, h])?,
                    up_proj: load_st_f32(&st, &format!("{p}.mlp.experts.{ei}.up_proj.weight"), &[im, h])?,
                    down_proj: load_st_f32(&st, &format!("{p}.mlp.experts.{ei}.down_proj.weight"), &[h, im])?,
                });
            }

            layers.push(DeepSeekV4DecoderLayer {
                attn_hc,
                input_layernorm,
                self_attn,
                ffn_hc,
                post_attention_layernorm,
                mlp: DeepSeekV4MoeLayer {
                    hidden_size: h,
                    n_routed_experts: cfg.n_routed_experts,
                    num_experts_per_tok: cfg.num_experts_per_tok,
                    scoring_func: cfg.scoring_func,
                    norm_topk_prob: cfg.norm_topk_prob,
                    routed_scaling_factor: cfg.routed_scaling_factor,
                    gate_weight,
                    e_score_correction_bias,
                    tid2eid,
                    experts,
                    shared_experts,
                },
            });
        }

        let (engram_table, engram_layers) = if let Some(ecfg) = cfg.engram.as_ref().filter(|e| e.enabled) {
            let table = EngramTable::mmap_open(&dir.join("engram.bin"))?;
            table.validate_against(ecfg)?;
            let total_dim = ecfg.total_dim();
            let mut elayers = Vec::with_capacity(cfg.num_hidden_layers);
            for li in 0..cfg.num_hidden_layers {
                if ecfg.has_layer(li) {
                    let p = format!("model.layers.{li}.engram");
                    let w_k = load_st_f32(&st, &format!("{p}.w_k.weight"), &[h, total_dim])?;
                    let w_v = load_st_f32(&st, &format!("{p}.w_v.weight"), &[h, total_dim])?;
                    let norm_h = load_st_f32(&st, &format!("{p}.norm_h.weight"), &[h])?;
                    let norm_k = load_st_f32(&st, &format!("{p}.norm_k.weight"), &[h])?;
                    let conv_weight = if ecfg.conv_kernel > 0 {
                        load_st_f32(&st, &format!("{p}.conv.weight"), &[h, ecfg.conv_kernel])?
                    } else {
                        Vec::new()
                    };
                    elayers.push(Some(EngramLayer {
                        hidden_size: h,
                        engram_total_dim: total_dim,
                        conv_kernel: ecfg.conv_kernel,
                        rms_norm_eps: cfg.rms_norm_eps,
                        w_k,
                        w_v,
                        norm_h,
                        norm_k,
                        conv_weight,
                    }));
                } else {
                    elayers.push(None);
                }
            }
            (Some(table), elayers)
        } else {
            (None, vec![None; cfg.num_hidden_layers])
        };

        Ok(Self {
            cfg,
            embed_tokens,
            layers,
            norm,
            lm_head,
            engram_table,
            engram_layers,
        })
    }

    /// Replicate token embeddings across `hc_mult` parallel residual streams `[T, M, H]`.
    fn embed_streams(&self, tokens: &[u32]) -> Vec<f32> {
        let h = self.cfg.hidden_size;
        let m = self.cfg.hc_mult;
        let mut out = vec![0.0f32; tokens.len() * m * h];
        for (t, &tok) in tokens.iter().enumerate() {
            let id = tok as usize;
            assert!(id < self.cfg.vocab_size, "token id {id} >= vocab_size {}", self.cfg.vocab_size);
            let emb = &self.embed_tokens[id * h..(id + 1) * h];
            for s in 0..m {
                out[(t * m + s) * h..(t * m + s + 1) * h].copy_from_slice(emb);
            }
        }
        out
    }

    /// Collapse `hc_mult` parallel streams `[T, M, H]` into `[T, H]` by mean before final RMSNorm.
    fn collapse_streams(&self, streams: &[f32], n_tok: usize) -> Vec<f32> {
        let h = self.cfg.hidden_size;
        let m = self.cfg.hc_mult;
        let inv_m = 1.0 / m as f32;
        let mut hidden = vec![0.0f32; n_tok * h];
        for t in 0..n_tok {
            let dst = &mut hidden[t * h..(t + 1) * h];
            for s in 0..m {
                let src = &streams[(t * m + s) * h..(t * m + s + 1) * h];
                for d in 0..h {
                    dst[d] += src[d] * inv_m;
                }
            }
        }
        hidden
    }

    /// Add a per-token Engram residual `delta [T, H]` across all `hc_mult` parallel residual streams `[T, M, H]`.
    fn fuse_engram_streams(&self, streams: &mut [f32], delta: &[f32], n_tok: usize) {
        let h = self.cfg.hidden_size;
        let m = self.cfg.hc_mult;
        for t in 0..n_tok {
            let dt = &delta[t * h..(t + 1) * h];
            for s in 0..m {
                let dst = &mut streams[(t * m + s) * h..(t * m + s + 1) * h];
                for d in 0..h {
                    dst[d] += dt[d];
                }
            }
        }
    }

    /// Full-sequence forward pass returning logits `[tokens.len(), vocab_size]`.
    pub fn forward(&self, tokens: &[u32], lora: Option<&DeepSeekV4Lora>) -> Vec<f32> {
        let n_tok = tokens.len();
        let h = self.cfg.hidden_size;
        let lora_scale = lora.map_or(0.0, |l| l.scale());
        let mut streams = self.embed_streams(tokens);
        let mut x_norm = vec![0.0f32; n_tok * h];
        let mut inv = vec![0.0f32; n_tok];

        let engram_emb = match (self.cfg.engram.as_ref().filter(|e| e.enabled), self.engram_table.as_ref()) {
            (Some(ecfg), Some(table)) => Some(table.lookup_sequence(ecfg, tokens, &[])),
            _ => None,
        };

        for (li, layer) in self.layers.iter().enumerate() {
            if let (Some(Some(el)), Some(e_seq)) = (self.engram_layers.get(li), &engram_emb) {
                let h_ctx = self.collapse_streams(&streams, n_tok);
                let delta = el.forward(&h_ctx, e_seq, n_tok, None);
                self.fuse_engram_streams(&mut streams, &delta, n_tok);
            }

            let (attn_in, _, h_post1, h_res1) = layer.attn_hc.pre_forward(&streams, n_tok);
            rmsnorm_rows(&attn_in, &layer.input_layernorm, n_tok, h, self.cfg.rms_norm_eps, &mut x_norm, &mut inv);
            let attn_out = layer.self_attn.forward(&x_norm, n_tok, None, lora.map(|l| &l.layers[li]), lora_scale);
            streams = layer.attn_hc.post_forward(&streams, &attn_out, &h_post1, &h_res1, n_tok);

            let (ffn_in, _, h_post2, h_res2) = layer.ffn_hc.pre_forward(&streams, n_tok);
            rmsnorm_rows(&ffn_in, &layer.post_attention_layernorm, n_tok, h, self.cfg.rms_norm_eps, &mut x_norm, &mut inv);
            let ffn_out = layer.mlp.forward(&x_norm, tokens, n_tok);
            streams = layer.ffn_hc.post_forward(&streams, &ffn_out, &h_post2, &h_res2, n_tok);
        }

        let hidden = self.collapse_streams(&streams, n_tok);
        rmsnorm_rows(&hidden, &self.norm, n_tok, h, self.cfg.rms_norm_eps, &mut x_norm, &mut inv);
        let mut logits = vec![0.0f32; n_tok * self.cfg.vocab_size];
        linear_fwd(&x_norm, &self.lm_head, n_tok, self.cfg.vocab_size, h, &mut logits);
        logits
    }

    /// Incremental forward pass using compressed `CsaKvCache`.
    pub fn forward_with_cache(&self, tokens: &[u32], cache: &mut CsaKvCache, lora: Option<&DeepSeekV4Lora>) -> Vec<f32> {
        let n_tok = tokens.len();
        let h = self.cfg.hidden_size;
        let lora_scale = lora.map_or(0.0, |l| l.scale());
        let mut streams = self.embed_streams(tokens);
        let mut x_norm = vec![0.0f32; n_tok * h];
        let mut inv = vec![0.0f32; n_tok];

        let engram_emb = match (self.cfg.engram.as_ref().filter(|e| e.enabled), self.engram_table.as_ref()) {
            (Some(ecfg), Some(table)) => {
                let prev = cache
                    .engram_state
                    .as_ref()
                    .map_or(&[][..], |s| s.prev_tokens.as_slice());
                Some(table.lookup_sequence(ecfg, tokens, prev))
            }
            _ => None,
        };

        for (li, layer) in self.layers.iter().enumerate() {
            if let (Some(Some(el)), Some(e_seq)) = (self.engram_layers.get(li), &engram_emb) {
                let h_ctx = self.collapse_streams(&streams, n_tok);
                let conv_st = cache
                    .engram_state
                    .as_mut()
                    .and_then(|s| s.conv_states.get_mut(li))
                    .and_then(|o| o.as_mut());
                let delta = el.forward(&h_ctx, e_seq, n_tok, conv_st);
                self.fuse_engram_streams(&mut streams, &delta, n_tok);
            }

            let (attn_in, _, h_post1, h_res1) = layer.attn_hc.pre_forward(&streams, n_tok);
            rmsnorm_rows(&attn_in, &layer.input_layernorm, n_tok, h, self.cfg.rms_norm_eps, &mut x_norm, &mut inv);
            let attn_out = layer.self_attn.forward(&x_norm, n_tok, Some((cache, li)), lora.map(|l| &l.layers[li]), lora_scale);
            streams = layer.attn_hc.post_forward(&streams, &attn_out, &h_post1, &h_res1, n_tok);

            let (ffn_in, _, h_post2, h_res2) = layer.ffn_hc.pre_forward(&streams, n_tok);
            rmsnorm_rows(&ffn_in, &layer.post_attention_layernorm, n_tok, h, self.cfg.rms_norm_eps, &mut x_norm, &mut inv);
            let ffn_out = layer.mlp.forward(&x_norm, tokens, n_tok);
            streams = layer.ffn_hc.post_forward(&streams, &ffn_out, &h_post2, &h_res2, n_tok);
        }
        cache.advance(n_tok);
        if let Some(ref mut es) = cache.engram_state {
            es.push_tokens(tokens);
        }

        let hidden = self.collapse_streams(&streams, n_tok);
        rmsnorm_rows(&hidden, &self.norm, n_tok, h, self.cfg.rms_norm_eps, &mut x_norm, &mut inv);
        let mut logits = vec![0.0f32; n_tok * self.cfg.vocab_size];
        linear_fwd(&x_norm, &self.lm_head, n_tok, self.cfg.vocab_size, h, &mut logits);
        logits
    }

    /// Greedy autoregressive generation using compressed `CsaKvCache`.
    pub fn generate_greedy(&self, prompt: &[u32], max_new_tokens: usize, lora: Option<&DeepSeekV4Lora>) -> Vec<u32> {
        assert!(!prompt.is_empty(), "prompt must be non-empty");
        let mut cache = CsaKvCache::new(&self.cfg);
        let mut logits = self.forward_with_cache(prompt, &mut cache, lora);
        let v = self.cfg.vocab_size;
        let mut generated = Vec::with_capacity(max_new_tokens);
        for _ in 0..max_new_tokens {
            let last = &logits[logits.len() - v..];
            let next = last
                .iter()
                .enumerate()
                .max_by(|a, b| a.1.partial_cmp(b.1).unwrap_or(Ordering::Equal).then(b.0.cmp(&a.0)))
                .map(|(i, _)| i as u32)
                .unwrap_or(0);
            generated.push(next);
            if generated.len() < max_new_tokens {
                logits = self.forward_with_cache(&[next], &mut cache, lora);
            }
        }
        generated
    }

    /// Autoregressive generation with compressed `CsaKvCache`, configurable sampler, stop tokens,
    /// optional logits processor (e.g. JSON schema constraint), and streaming callback.
    #[allow(clippy::too_many_arguments)]
    pub fn generate_with_sampler(
        &self,
        prompt: &[u32],
        max_new: usize,
        sampler: &helium_core::SamplerConfig,
        seed: u64,
        stop_tokens: &[u32],
        mut on_logits: Option<&mut dyn FnMut(&mut [f32])>,
        mut on_token: impl FnMut(u32),
    ) -> Result<Vec<u32>, String> {
        if prompt.is_empty() {
            return Err("deepseek_v4 generate: empty prompt".into());
        }
        let v = self.cfg.vocab_size;
        if let Some(&bad) = prompt.iter().find(|&&t| (t as usize) >= v) {
            return Err(format!("deepseek_v4 generate: prompt token {bad} out of range (vocab {v})"));
        }
        if max_new == 0 {
            return Ok(Vec::new());
        }
        let mut cache = CsaKvCache::new(&self.cfg);
        let mut rng = Rng::new(seed);
        let mut history: Vec<i32> = prompt.iter().map(|&t| t as i32).collect();
        let mut logits = self.forward_with_cache(prompt, &mut cache, None);
        let mut generated = Vec::with_capacity(max_new);

        for step in 0..max_new {
            let start = logits.len() - v;
            let last = &mut logits[start..];
            if let Some(ref mut proc_fn) = on_logits {
                proc_fn(last);
            }
            let next = helium_core::sample_token(last, &history, sampler, &mut rng) as u32;
            generated.push(next);
            history.push(next as i32);
            on_token(next);
            if stop_tokens.contains(&next) {
                break;
            }
            if step + 1 < max_new {
                logits = self.forward_with_cache(&[next], &mut cache, None);
            }
        }
        Ok(generated)
    }

    /// Forward + backward pass computing mean cross-entropy loss and exact LoRA adapter gradients.
    pub fn forward_backward_lora(
        &self,
        tokens: &[u32],
        targets: &[i32],
        lora: &DeepSeekV4Lora,
    ) -> (f32, DeepSeekV4Lora) {
        let n_tok = tokens.len();
        let h = self.cfg.hidden_size;
        let m = self.cfg.hc_mult;
        let v = self.cfg.vocab_size;
        let lora_scale = lora.scale();

        let mut streams = self.embed_streams(tokens);
        let mut saved_layers = Vec::with_capacity(self.cfg.num_hidden_layers);

        for (li, layer) in self.layers.iter().enumerate() {
            let (attn_in, _, h_post1, h_res1, attn_hc_saved_opt) = layer.attn_hc.pre_forward_inner(&streams, n_tok, true);
            let mut attn_hc_saved = attn_hc_saved_opt.unwrap();
            let mut x_norm1 = vec![0.0f32; n_tok * h];
            let mut inv1 = vec![0.0f32; n_tok];
            rmsnorm_rows(&attn_in, &layer.input_layernorm, n_tok, h, self.cfg.rms_norm_eps, &mut x_norm1, &mut inv1);

            let (attn_out, csa_saved) = layer.self_attn.forward_inner(
                &x_norm1,
                n_tok,
                None,
                Some(&lora.layers[li]),
                lora_scale,
                true,
            );
            attn_hc_saved.sublayer_out = attn_out.clone();
            streams = layer.attn_hc.post_forward(&streams, &attn_out, &h_post1, &h_res1, n_tok);

            let (ffn_in, _, h_post2, h_res2, ffn_hc_saved_opt) = layer.ffn_hc.pre_forward_inner(&streams, n_tok, true);
            let mut ffn_hc_saved = ffn_hc_saved_opt.unwrap();
            let mut x_norm2 = vec![0.0f32; n_tok * h];
            let mut inv2 = vec![0.0f32; n_tok];
            rmsnorm_rows(&ffn_in, &layer.post_attention_layernorm, n_tok, h, self.cfg.rms_norm_eps, &mut x_norm2, &mut inv2);

            let (ffn_out, route) = layer.mlp.forward_with_route(&x_norm2, tokens, n_tok);
            ffn_hc_saved.sublayer_out = ffn_out.clone();
            streams = layer.ffn_hc.post_forward(&streams, &ffn_out, &h_post2, &h_res2, n_tok);

            saved_layers.push(V4LayerSaved {
                attn_hc: attn_hc_saved,
                attn_sub_in: attn_in,
                inv1,
                csa: csa_saved.unwrap(),
                ffn_hc: ffn_hc_saved,
                ffn_sub_in: ffn_in,
                inv2,
                x_norm2,
                route,
            });
        }

        let hidden = self.collapse_streams(&streams, n_tok);
        let mut h_final_norm = vec![0.0f32; n_tok * h];
        let mut inv_final = vec![0.0f32; n_tok];
        rmsnorm_rows(&hidden, &self.norm, n_tok, h, self.cfg.rms_norm_eps, &mut h_final_norm, &mut inv_final);

        let mut logits = vec![0.0f32; n_tok * v];
        linear_fwd(&h_final_norm, &self.lm_head, n_tok, v, h, &mut logits);
        let (loss, dlogits) = cross_entropy(&logits, targets, v, -100);

        let mut dh_final_norm = vec![0.0f32; n_tok * h];
        sgemm(false, false, n_tok, h, v, 1.0, &dlogits, &self.lm_head, 0.0, &mut dh_final_norm);
        let mut dh = vec![0.0f32; n_tok * h];
        rmsnorm_rows_bwd(&hidden, &self.norm, &inv_final, &dh_final_norm, n_tok, h, &mut dh);

        // Expand dh across the M parallel streams (mean collapse backward)
        let inv_m = 1.0 / m as f32;
        let mut dstreams = vec![0.0f32; n_tok * m * h];
        for t in 0..n_tok {
            let dht = &dh[t * h..(t + 1) * h];
            for s in 0..m {
                let dst = &mut dstreams[(t * m + s) * h..(t * m + s + 1) * h];
                for d in 0..h {
                    dst[d] = dht[d] * inv_m;
                }
            }
        }

        let mut grads = lora.zeros_like();
        for li in (0..self.cfg.num_hidden_layers).rev() {
            let layer = &self.layers[li];
            let s = &saved_layers[li];

            // FFN mHC + MoE backward
            let dffn_out = layer.ffn_hc.post_backward_dy(&s.ffn_hc, &dstreams, n_tok);
            let mut dx_norm2 = vec![0.0f32; n_tok * h];
            layer.mlp.backward(&s.x_norm2, &s.route, &dffn_out, n_tok, &mut dx_norm2);
            let mut dffn_in = vec![0.0f32; n_tok * h];
            rmsnorm_rows_bwd(&s.ffn_sub_in, &layer.post_attention_layernorm, &s.inv2, &dx_norm2, n_tok, h, &mut dffn_in);
            dstreams = layer.ffn_hc.backward(&s.ffn_hc, &dstreams, &dffn_in, n_tok);

            // CSA mHC + Attention backward
            let dattn_out = layer.attn_hc.post_backward_dy(&s.attn_hc, &dstreams, n_tok);
            let mut dx_norm1 = vec![0.0f32; n_tok * h];
            layer.self_attn.backward(
                &s.csa,
                &dattn_out,
                n_tok,
                Some(&lora.layers[li]),
                Some(&mut grads.layers[li]),
                lora_scale,
                &mut dx_norm1,
            );
            let mut dattn_in = vec![0.0f32; n_tok * h];
            rmsnorm_rows_bwd(&s.attn_sub_in, &layer.input_layernorm, &s.inv1, &dx_norm1, n_tok, h, &mut dattn_in);
            dstreams = layer.attn_hc.backward(&s.attn_hc, &dstreams, &dattn_in, n_tok);
        }

        (loss, grads)
    }
}

// ----------------------------------------------------------------------------------------------- Tests

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn config_presets_and_json_roundtrip() {
        let pro = DeepSeekV4Config::deepseek_v4_pro();
        pro.validate().unwrap();
        assert_eq!(pro.hidden_size, 7168);
        assert_eq!(pro.num_hidden_layers, 61);
        assert_eq!(pro.num_attention_heads, 128);
        assert_eq!(pro.num_key_value_heads, 1);
        assert_eq!(pro.head_dim, 512);
        assert_eq!(pro.qk_rope_head_dim, 64);
        assert_eq!(pro.n_routed_experts, 384);
        assert_eq!(pro.num_experts_per_tok, 6);
        assert_eq!(pro.hc_mult, 4);
        assert_eq!(pro.hc_sinkhorn_iters, 20);
        assert_eq!(pro.max_position_embeddings, 1_048_576);
        assert_eq!(pro.scoring_func, V4ScoringFunc::SqrtSoftplus);
        assert!(pro.kv_compression_ratio() > 150.0);

        let pro_rt = DeepSeekV4Config::from_json_str(&pro.to_json_string()).unwrap();
        assert_eq!(pro, pro_rt);

        let flash = DeepSeekV4Config::deepseek_v4_flash();
        flash.validate().unwrap();
        let flash_rt = DeepSeekV4Config::from_json_str(&flash.to_json_string()).unwrap();
        assert_eq!(flash, flash_rt);

        // Also accept model_type "deepseek_v41"
        let v41_json = pro.to_json_string().replace("\"deepseek_v4\"", "\"deepseek_v41\"");
        let v41 = DeepSeekV4Config::from_json_str(&v41_json).unwrap();
        assert_eq!(v41.model_type, "deepseek_v41");
    }

    #[test]
    fn sinkhorn_knopp_is_doubly_stochastic() {
        let logits = vec![
            1.2, -0.5, 0.3, -1.1,
            -0.8, 2.1, -0.4, 0.7,
            0.4, 0.1, 1.9, -0.2,
            -1.3, 0.6, -0.7, 1.5,
        ];
        let p = sinkhorn_knopp(&logits, 4, 20, 1e-6);
        for &v in &p {
            assert!(v > 0.0 && v.is_finite());
        }
        for i in 0..4 {
            let rsum: f32 = (0..4).map(|j| p[i * 4 + j]).sum();
            let csum: f32 = (0..4).map(|j| p[j * 4 + i]).sum();
            assert!((rsum - 1.0).abs() < 1e-4, "row {i} sum = {rsum}");
            assert!((csum - 1.0).abs() < 1e-4, "col {i} sum = {csum}");
        }
    }

    #[test]
    fn sqrtsoftplus_numerical_stability() {
        for &x in &[-100.0f32, -30.0, -5.0, 0.0, 5.0, 30.0, 100.0, 1000.0] {
            let y = sqrtsoftplus(x);
            let dy = sqrtsoftplus_grad(x);
            assert!(y.is_finite() && y >= 0.0, "sqrtsoftplus({x}) = {y}");
            assert!(dy.is_finite() && dy >= 0.0, "sqrtsoftplus_grad({x}) = {dy}");
        }
        assert!((sqrtsoftplus(0.0) - (2.0f32.ln()).sqrt()).abs() < 1e-6);
        assert!((sqrtsoftplus(100.0) - 10.0).abs() < 1e-5);
        // Finite-difference check for sqrtsoftplus_grad
        let eps = 1e-4f32;
        for &x in &[-3.0f32, -0.5, 0.0, 1.2, 4.0] {
            let num = (sqrtsoftplus(x + eps) - sqrtsoftplus(x - eps)) / (2.0 * eps);
            let ana = sqrtsoftplus_grad(x);
            assert!((num - ana).abs() < 1e-3, "x={x}: num={num}, ana={ana}");
        }
    }

    #[test]
    fn hash_routing_uses_tid2eid_deterministically() {
        let cfg = DeepSeekV4Config::tiny_fixture();
        let model = DeepSeekV4Model::init_random(cfg.clone(), 42);
        let hash_layer = &model.layers[0].mlp;
        let dyn_layer = &model.layers[1].mlp;
        assert!(hash_layer.tid2eid.is_some());
        assert!(dyn_layer.tid2eid.is_none());

        let tokens = [5u32, 17, 5, 42];
        let x = vec![0.1f32; tokens.len() * cfg.hidden_size];
        let r = hash_layer.route(&x, &tokens, tokens.len());
        let tbl = hash_layer.tid2eid.as_ref().unwrap();
        let k = cfg.num_experts_per_tok;
        for (t, &tid) in tokens.iter().enumerate() {
            for j in 0..k {
                assert_eq!(r.indices[t * k + j], tbl[tid as usize * k + j] as usize);
            }
        }
    }

    #[test]
    fn lightning_indexer_exact_dense_when_seq_le_topk_and_sparse_when_gt() {
        let mut cfg = DeepSeekV4Config::tiny_fixture();
        cfg.index_topk = 4;
        let model = DeepSeekV4Model::init_random(cfg.clone(), 99);

        // seq = 4 <= index_topk -> exact dense causal attention
        let toks_short = [1u32, 2, 3, 4];
        let logits_sparse = model.forward(&toks_short, None);
        let mut model_dense = model.clone();
        for l in &mut model_dense.layers {
            l.self_attn.index_topk = 1024;
        }
        let logits_dense = model_dense.forward(&toks_short, None);
        for (a, b) in logits_sparse.iter().zip(logits_dense.iter()) {
            assert!((a - b).abs() < 1e-6, "short seq should match dense exactly");
        }

        // seq = 8 > index_topk -> sparse attention selects top-4 positions (differs from dense)
        let toks_long = [1u32, 2, 3, 4, 5, 6, 7, 8];
        let l_sp = model.forward(&toks_long, None);
        let l_dn = model_dense.forward(&toks_long, None);
        let max_diff = l_sp
            .iter()
            .zip(l_dn.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(max_diff > 1e-5, "seq > index_topk should activate sparse top-k attention (max_diff={max_diff})");
    }

    #[test]
    fn hf_safetensors_save_load_bit_exact_and_kv_cache_parity() {
        let cfg = DeepSeekV4Config::tiny_fixture();
        let model = DeepSeekV4Model::init_random(cfg.clone(), 123);
        let dir = std::env::temp_dir().join(format!("helium_dsv4_hf_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        model.save_hf_dir(&dir, Dtype::F32).unwrap();
        let loaded = DeepSeekV4Model::load_hf_dir(&dir).unwrap();
        let _ = std::fs::remove_dir_all(&dir);

        let tokens = [3u32, 11, 7, 25, 2, 9];
        let l1 = model.forward(&tokens, None);
        let l2 = loaded.forward(&tokens, None);
        assert_eq!(l1, l2, "F32 HF save/load must be bit-exact");

        // KV-cache incremental decode parity vs full prefill (seq <= index_topk = 8)
        let mut cache = CsaKvCache::new(&cfg);
        let p1 = loaded.forward_with_cache(&tokens[..3], &mut cache, None);
        let p2 = loaded.forward_with_cache(&tokens[3..4], &mut cache, None);
        let p3 = loaded.forward_with_cache(&tokens[4..6], &mut cache, None);
        let mut cat = p1;
        cat.extend_from_slice(&p2);
        cat.extend_from_slice(&p3);
        assert_eq!(cat.len(), l2.len());
        let max_err = cat.iter().zip(l2.iter()).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        assert!(max_err < 1e-4, "KV cache parity error {max_err}");

        // Greedy generation smoke test
        let generated = loaded.generate_greedy(&[3, 11, 7], 4, None);
        assert_eq!(generated.len(), 4);
    }

    #[test]
    fn engram_hf_save_load_mmap_and_kv_cache_parity() {
        let mut cfg = DeepSeekV4Config::tiny_fixture();
        cfg.engram = Some(EngramConfig::tiny_fixture());
        cfg.validate().unwrap();

        // Config JSON roundtrip with Engram
        let cfg_rt = DeepSeekV4Config::from_json_str(&cfg.to_json_string()).unwrap();
        assert_eq!(cfg.engram, cfg_rt.engram);

        let model = DeepSeekV4Model::init_random(cfg.clone(), 314);
        assert!(model.engram_table.is_some());
        assert!(model.engram_layers[0].is_some());
        assert!(model.engram_layers[1].is_some());
        assert!(model.engram_layers[2].is_none());

        let dir = std::env::temp_dir().join(format!("helium_dsv4_engram_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        model.save_hf_dir(&dir, Dtype::F32).unwrap();
        assert!(dir.join("engram.bin").exists());

        let loaded = DeepSeekV4Model::load_hf_dir(&dir).unwrap();
        #[cfg(unix)]
        assert!(
            loaded.engram_table.as_ref().unwrap().is_mmap(),
            "load_hf_dir must mmap engram.bin zero-copy"
        );

        let tokens = [3u32, 11, 7, 25, 2, 9, 11];
        let l1 = model.forward(&tokens, None);
        let l2 = loaded.forward(&tokens, None);
        assert_eq!(l1, l2, "F32 HF+Engram save/load must be bit-exact");

        // Verify Engram actually contributes to logits (disabling changes output)
        let mut no_engram = model.clone();
        no_engram.engram_table = None;
        let l_no = no_engram.forward(&tokens, None);
        let engram_delta = l1
            .iter()
            .zip(l_no.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(engram_delta > 1e-5, "Engram should visibly affect logits (delta={engram_delta})");

        // KV-cache incremental decode parity vs full prefill (prefill [0..3], then 1 token at a time)
        let mut cache = CsaKvCache::new(&cfg);
        assert!(cache.engram_state.is_some());
        let mut cat = loaded.forward_with_cache(&tokens[..3], &mut cache, None);
        for t in 3..tokens.len() {
            let step = loaded.forward_with_cache(&tokens[t..t + 1], &mut cache, None);
            cat.extend_from_slice(&step);
        }
        assert_eq!(cat.len(), l2.len());
        let max_err = cat.iter().zip(l2.iter()).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        assert!(max_err < 1e-4, "Engram KV cache parity error {max_err}");

        // Also test BF16 save/load roundtrip (2x smaller engram.bin)
        let dir_bf16 = std::env::temp_dir().join(format!("helium_dsv4_engram_bf16_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir_bf16);
        model.save_hf_dir(&dir_bf16, Dtype::BF16).unwrap();
        let loaded_bf16 = DeepSeekV4Model::load_hf_dir(&dir_bf16).unwrap();
        assert_eq!(loaded_bf16.engram_table.as_ref().unwrap().dtype, EngramDtype::BF16);
        let l_bf16 = loaded_bf16.forward(&tokens, None);
        assert!(l_bf16.iter().all(|x| x.is_finite()));

        // Drop mmap'd models before cleaning up temp dirs
        drop(loaded);
        drop(loaded_bf16);
        let _ = std::fs::remove_dir_all(&dir);
        let _ = std::fs::remove_dir_all(&dir_bf16);
    }

    #[test]
    fn lora_backward_matches_finite_differences() {
        let mut cfg = DeepSeekV4Config::tiny_fixture();
        cfg.num_hidden_layers = 2;
        cfg.hidden_size = 16;
        cfg.q_lora_rank = 8;
        cfg.o_lora_rank = 8;
        cfg.o_groups = 2;
        cfg.head_dim = 8;
        cfg.qk_rope_head_dim = 4;
        cfg.moe_intermediate_size = 12;
        cfg.n_routed_experts = 4;
        cfg.num_experts_per_tok = 2;
        cfg.vocab_size = 32;
        cfg.hc_mult = 2;
        cfg.hc_sinkhorn_iters = 5;
        cfg.index_topk = 16;

        let model = DeepSeekV4Model::init_random(cfg.clone(), 55);
        let mut rng = Rng::new(77);
        let mut lora = DeepSeekV4Lora::init(&cfg, 2, 4.0, &mut rng);
        // Non-zero B so gradients flow through both A and B
        for layer in &mut lora.layers {
            for ad in [&mut layer.q_a, &mut layer.q_b, &mut layer.kv_a, &mut layer.o_b] {
                if let Some(a) = ad {
                    for v in &mut a.b {
                        *v = (rng.next_f32() * 2.0 - 1.0) * 0.1;
                    }
                }
            }
        }

        let tokens = [2u32, 5, 9, 1];
        let targets = [5i32, 9, 1, 7];
        let (loss0, grads) = model.forward_backward_lora(&tokens, &targets, &lora);
        assert!(loss0.is_finite());

        let eps = 5e-3f32;
        let check = |name: &str, ana: f32, l_plus: f32, l_minus: f32| {
            let num = (l_plus - l_minus) / (2.0 * eps);
            let denom = num.abs().max(ana.abs()).max(1e-3);
            let rel = (num - ana).abs() / denom;
            assert!(rel < 2e-2, "{name}: ana={ana:.6}, num={num:.6}, rel={rel:.4}");
        };

        // Check one element of A and B on each adapter in layer 0 and layer 1
        for li in 0..2 {
            // q_a.a[0]
            let mut lp = lora.clone();
            lp.layers[li].q_a.as_mut().unwrap().a[0] += eps;
            let (l1, _) = model.forward_backward_lora(&tokens, &targets, &lp);
            let mut lm = lora.clone();
            lm.layers[li].q_a.as_mut().unwrap().a[0] -= eps;
            let (l2, _) = model.forward_backward_lora(&tokens, &targets, &lm);
            check(&format!("L{li}.q_a.a[0]"), grads.layers[li].q_a.as_ref().unwrap().a[0], l1, l2);

            // q_b.b[0]
            let mut lp = lora.clone();
            lp.layers[li].q_b.as_mut().unwrap().b[0] += eps;
            let (l1, _) = model.forward_backward_lora(&tokens, &targets, &lp);
            let mut lm = lora.clone();
            lm.layers[li].q_b.as_mut().unwrap().b[0] -= eps;
            let (l2, _) = model.forward_backward_lora(&tokens, &targets, &lm);
            check(&format!("L{li}.q_b.b[0]"), grads.layers[li].q_b.as_ref().unwrap().b[0], l1, l2);

            // kv_a.a[0]
            let mut lp = lora.clone();
            lp.layers[li].kv_a.as_mut().unwrap().a[0] += eps;
            let (l1, _) = model.forward_backward_lora(&tokens, &targets, &lp);
            let mut lm = lora.clone();
            lm.layers[li].kv_a.as_mut().unwrap().a[0] -= eps;
            let (l2, _) = model.forward_backward_lora(&tokens, &targets, &lm);
            check(&format!("L{li}.kv_a.a[0]"), grads.layers[li].kv_a.as_ref().unwrap().a[0], l1, l2);

            // o_b.b[0]
            let mut lp = lora.clone();
            lp.layers[li].o_b.as_mut().unwrap().b[0] += eps;
            let (l1, _) = model.forward_backward_lora(&tokens, &targets, &lp);
            let mut lm = lora.clone();
            lm.layers[li].o_b.as_mut().unwrap().b[0] -= eps;
            let (l2, _) = model.forward_backward_lora(&tokens, &targets, &lm);
            check(&format!("L{li}.o_b.b[0]"), grads.layers[li].o_b.as_ref().unwrap().b[0], l1, l2);
        }
    }
}
