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
use crate::model::{cross_entropy, rmsnorm_rows, rmsnorm_rows_bwd};
use crate::st::{f32_to_bf16, f32_to_f16, f8_e4m3_to_f32, json_str, Dtype, StCollection, StWriter};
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
    /// Single-KV head dimension (includes `qk_rope_head_dim`; e.g. 512 = 448 nope + 64 rope).
    pub head_dim: usize,
    /// Trailing RoPE head dimension (`qk_rope_head_dim`, interleaved pairs; e.g. 64).
    pub qk_rope_head_dim: usize,
    /// Query low-rank compression dimension.
    pub q_lora_rank: usize,
    /// Per-group output projection low-rank bottleneck dimension (total width = `o_groups * o_lora_rank`).
    pub o_lora_rank: usize,
    /// Number of groups in grouped low-rank output projection (`wo_a`).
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
    /// SwiGLU clamp limit (`0.0` disables clamping; `10.0` in DeepSeek-V4-Flash).
    pub swiglu_limit: f32,
    /// Local sliding-window attention size (`128` in DeepSeek-V4-Flash).
    pub sliding_window: usize,
    /// Per-layer KV compression ratio (`0` = pure sliding window, `4` = overlap + indexer, `128` = non-overlap).
    pub compress_ratios: Vec<usize>,
    /// RoPE base theta for compressed layers (`compress_ratio > 0`).
    pub compress_rope_theta: f64,
    /// Lightning Indexer per-head dimension.
    pub index_head_dim: usize,
    /// Lightning Indexer number of heads.
    pub index_n_heads: usize,
    /// Lightning Indexer top-k compressed KV positions selected when `compress_ratio == 4`.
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
    /// YaRN `beta_fast` (default `32.0`).
    pub rope_beta_fast: f64,
    /// YaRN `beta_slow` (default `1.0`).
    pub rope_beta_slow: f64,
    /// Original context length before YaRN extension (`0` disables YaRN).
    pub rope_original_max_position_embeddings: usize,
    pub max_position_embeddings: usize,
    pub tie_word_embeddings: bool,
    /// Whether to apply QAT activation fake-quant (FP8 block-64 on KV nope, FP4 block-32 on indexer).
    pub quant_act_sim: bool,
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
        let swiglu_limit = get_opt(&v, "swiglu_limit").and_then(|x| x.as_f64()).unwrap_or(0.0) as f32;
        let sliding_window = get_opt(&v, "sliding_window").and_then(|x| x.as_usize()).unwrap_or(128);
        let compress_ratios: Vec<usize> = match get_opt(&v, "compress_ratios").and_then(|x| x.as_arr()) {
            Some(arr) => arr.iter().map(|x| x.as_usize().unwrap_or(0)).collect(),
            None => Vec::new(),
        };
        let index_head_dim = get_opt(&v, "index_head_dim").and_then(|x| x.as_usize()).unwrap_or(128);
        let index_n_heads = get_opt(&v, "index_n_heads").and_then(|x| x.as_usize()).unwrap_or(64);
        let index_topk = get_opt(&v, "index_topk").and_then(|x| x.as_usize()).unwrap_or(1024);
        let num_hash_layers = get_opt(&v, "num_hash_layers").and_then(|x| x.as_usize()).unwrap_or(3);
        let hc_eps = get_opt(&v, "hc_eps").and_then(|x| x.as_f64()).unwrap_or(1e-6) as f32;
        let hc_mult = get_opt(&v, "hc_mult").and_then(|x| x.as_usize()).unwrap_or(4);
        let hc_sinkhorn_iters = get_opt(&v, "hc_sinkhorn_iters").and_then(|x| x.as_usize()).unwrap_or(20);
        let rms_norm_eps = get_opt(&v, "rms_norm_eps").and_then(|x| x.as_f64()).unwrap_or(1e-6) as f32;
        let rope_theta = get_opt(&v, "rope_theta").and_then(|x| x.as_f64()).unwrap_or(10000.0);
        let compress_rope_theta = get_opt(&v, "compress_rope_theta").and_then(|x| x.as_f64()).unwrap_or(rope_theta);
        let max_position_embeddings = get_opt(&v, "max_position_embeddings")
            .and_then(|x| x.as_usize())
            .unwrap_or(1_048_576);
        let tie_word_embeddings = get_opt(&v, "tie_word_embeddings")
            .and_then(|x| x.as_bool())
            .unwrap_or(false);

        let (rope_yarn_factor, rope_beta_fast, rope_beta_slow, rope_original_max_position_embeddings) =
            if let Some(rs) = get_opt(&v, "rope_scaling") {
                let factor = rs.get("factor").and_then(|x| x.as_f64()).unwrap_or(1.0);
                let bf = rs.get("beta_fast").and_then(|x| x.as_f64()).unwrap_or(32.0);
                let bs = rs.get("beta_slow").and_then(|x| x.as_f64()).unwrap_or(1.0);
                let orig = rs
                    .get("original_max_position_embeddings")
                    .and_then(|x| x.as_usize())
                    .unwrap_or(0);
                (factor, bf, bs, orig)
            } else {
                (1.0, 32.0, 1.0, 0)
            };

        let quant_act_sim = get_opt(&v, "quantization_config")
            .and_then(|q| q.get("quant_method"))
            .and_then(|m| m.as_str())
            == Some("fp8")
            || get_opt(&v, "quant_act_sim").and_then(|x| x.as_bool()).unwrap_or(false);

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
            swiglu_limit,
            sliding_window,
            compress_ratios,
            compress_rope_theta,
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
            rope_beta_fast,
            rope_beta_slow,
            rope_original_max_position_embeddings,
            max_position_embeddings,
            tie_word_embeddings,
            quant_act_sim,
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
        if self.qk_rope_head_dim > self.head_dim {
            return Err("deepseek_v4 config: qk_rope_head_dim must be <= head_dim".into());
        }
        if self.num_attention_heads % self.o_groups != 0 {
            return Err("deepseek_v4 config: num_attention_heads must be divisible by o_groups".into());
        }
        if self.sliding_window == 0 {
            return Err("deepseek_v4 config: sliding_window must be > 0".into());
        }
        if self.num_experts_per_tok > self.n_routed_experts {
            return Err("deepseek_v4 config: num_experts_per_tok must be <= n_routed_experts".into());
        }
        if self.compress_ratios.contains(&4) && !self.index_head_dim.is_power_of_two() {
            return Err("deepseek_v4 config: index_head_dim must be a power of two for Hadamard rotation".into());
        }
        if let Some(ref e) = self.engram {
            e.validate(self.num_hidden_layers)?;
        }
        Ok(())
    }

    /// Per-layer KV compression ratio (`0` = pure sliding window).
    pub fn compress_ratio(&self, li: usize) -> usize {
        self.compress_ratios.get(li).copied().unwrap_or(0)
    }

    /// Whether layer `li` uses static hash routing (`tid2eid`) instead of dynamic top-k routing.
    pub fn is_hash_layer(&self, li: usize) -> bool {
        li < self.num_hash_layers
    }

    /// Non-RoPE portion of `head_dim` (`head_dim - qk_rope_head_dim`).
    pub fn nope_head_dim(&self) -> usize {
        self.head_dim - self.qk_rope_head_dim
    }

    /// Total query/key head dimension (equals `head_dim` in DeepSeek-V4).
    pub fn qk_head_dim(&self) -> usize {
        self.head_dim
    }

    /// Total grouped output projection bottleneck width (`o_groups * o_lora_rank`).
    pub fn o_inner_dim(&self) -> usize {
        self.o_groups * self.o_lora_rank
    }

    /// Per-layer compressed CSA KV + indexer cache vector width: `head_dim + index_head_dim`.
    pub fn csa_kv_cache_dim(&self) -> usize {
        self.head_dim + self.index_head_dim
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
            swiglu_limit: 10.0,
            sliding_window: 128,
            compress_ratios: (0..61).map(|i| if i < 2 { 0 } else if i % 2 == 0 { 4 } else { 128 }).collect(),
            compress_rope_theta: 160000.0,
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
            rope_beta_fast: 32.0,
            rope_beta_slow: 1.0,
            rope_original_max_position_embeddings: 4096,
            max_position_embeddings: 1_048_576,
            tie_word_embeddings: false,
            quant_act_sim: true,
            engram: None,
        }
    }

    /// Built-in preset: DeepSeek-V4 Flash (43 layers, 256 experts top-6, mHC x4, CSA + Compressor).
    pub fn deepseek_v4_flash() -> Self {
        let mut compress_ratios = vec![0; 44];
        for i in 2..43 {
            compress_ratios[i] = if i % 2 == 0 { 4 } else { 128 };
        }
        Self {
            model_type: "deepseek_v4".into(),
            vocab_size: 129280,
            hidden_size: 4096,
            num_hidden_layers: 43,
            num_attention_heads: 64,
            num_key_value_heads: 1,
            head_dim: 512,
            qk_rope_head_dim: 64,
            q_lora_rank: 1024,
            o_lora_rank: 1024,
            o_groups: 8,
            moe_intermediate_size: 2048,
            n_routed_experts: 256,
            n_shared_experts: 1,
            num_experts_per_tok: 6,
            norm_topk_prob: true,
            routed_scaling_factor: 1.5,
            scoring_func: V4ScoringFunc::SqrtSoftplus,
            swiglu_limit: 10.0,
            sliding_window: 128,
            compress_ratios,
            compress_rope_theta: 160000.0,
            index_head_dim: 128,
            index_n_heads: 64,
            index_topk: 512,
            num_hash_layers: 3,
            hc_eps: 1e-6,
            hc_mult: 4,
            hc_sinkhorn_iters: 20,
            rms_norm_eps: 1e-6,
            rope_theta: 10000.0,
            rope_yarn_factor: 16.0,
            rope_beta_fast: 32.0,
            rope_beta_slow: 1.0,
            rope_original_max_position_embeddings: 65536,
            max_position_embeddings: 1_048_576,
            tie_word_embeddings: false,
            quant_act_sim: true,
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
            o_lora_rank: 16,
            o_groups: 2,
            moe_intermediate_size: 32,
            n_routed_experts: 6,
            n_shared_experts: 1,
            num_experts_per_tok: 2,
            norm_topk_prob: true,
            routed_scaling_factor: 2.5,
            scoring_func: V4ScoringFunc::SqrtSoftplus,
            swiglu_limit: 10.0,
            sliding_window: 8,
            compress_ratios: vec![0, 4, 0],
            compress_rope_theta: 160000.0,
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
            rope_beta_fast: 32.0,
            rope_beta_slow: 1.0,
            rope_original_max_position_embeddings: 0,
            max_position_embeddings: 1024,
            tie_word_embeddings: false,
            quant_act_sim: false,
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
                r#"{{"type": "yarn", "factor": {}, "beta_fast": {}, "beta_slow": {}, "original_max_position_embeddings": {}}}"#,
                self.rope_yarn_factor, self.rope_beta_fast, self.rope_beta_slow, self.rope_original_max_position_embeddings
            )
        } else {
            "null".to_string()
        };
        let cr_str = format!(
            "[{}]",
            self.compress_ratios.iter().map(|x| x.to_string()).collect::<Vec<_>>().join(", ")
        );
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
  "swiglu_limit": {},
  "sliding_window": {},
  "compress_ratios": {cr_str},
  "compress_rope_theta": {},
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
  "tie_word_embeddings": {},
  "quant_act_sim": {}{engram_field}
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
            self.swiglu_limit,
            self.sliding_window,
            self.compress_rope_theta,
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
            self.quant_act_sim,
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

/// Compute RoPE inverse frequencies with optional YaRN scaling (`beta_fast`, `beta_slow`),
/// matching `DeepSeek-V4` `inference/model.py::precompute_freqs_cis`.
pub fn rope_inv_freq_yarn_ex(
    rope_dim: usize,
    rope_theta: f64,
    yarn_factor: f64,
    beta_fast: f64,
    beta_slow: f64,
    orig_max_pos: usize,
) -> Vec<f32> {
    let half = rope_dim / 2;
    let mut inv = Vec::with_capacity(half);
    let find_dim = |num_rot: f64| -> f64 {
        (rope_dim as f64) * ((orig_max_pos as f64) / (num_rot * 2.0 * std::f64::consts::PI)).ln()
            / (2.0 * rope_theta.ln())
    };
    let (low, mut high) = if orig_max_pos > 0 && yarn_factor > 1.0 {
        let l = find_dim(beta_fast).floor().max(0.0);
        let h = find_dim(beta_slow).ceil().min((rope_dim.saturating_sub(1)) as f64);
        (l, h)
    } else {
        (0.0, 0.0)
    };
    if orig_max_pos > 0 && yarn_factor > 1.0 && (high - low).abs() < 1e-12 {
        high += 0.001;
    }
    for i in 0..half {
        let freq_base = 1.0 / rope_theta.powf((2 * i) as f64 / rope_dim as f64);
        let freq = if orig_max_pos > 0 && yarn_factor > 1.0 {
            let ramp = ((i as f64 - low) / (high - low)).clamp(0.0, 1.0);
            let smooth = 1.0 - ramp;
            (freq_base / yarn_factor) * (1.0 - smooth) + freq_base * smooth
        } else {
            freq_base
        };
        inv.push(freq as f32);
    }
    inv
}

/// Compute RoPE inverse frequencies with optional YaRN scaling (`beta_fast=32, beta_slow=1`).
pub fn rope_inv_freq_yarn(
    rope_dim: usize,
    rope_theta: f64,
    yarn_factor: f64,
    orig_max_pos: usize,
) -> Vec<f32> {
    rope_inv_freq_yarn_ex(rope_dim, rope_theta, yarn_factor, 32.0, 1.0, orig_max_pos)
}

/// Per-layer RoPE inverse frequencies for DeepSeek-V4 (YaRN + `compress_rope_theta` when `compress_ratio > 0`,
/// else plain `rope_theta` with YaRN disabled).
pub fn v4_rope_inv_freq_layer(cfg: &DeepSeekV4Config, li: usize) -> Vec<f32> {
    if cfg.compress_ratio(li) > 0 {
        rope_inv_freq_yarn_ex(
            cfg.qk_rope_head_dim,
            cfg.compress_rope_theta,
            cfg.rope_yarn_factor,
            cfg.rope_beta_fast,
            cfg.rope_beta_slow,
            cfg.rope_original_max_position_embeddings,
        )
    } else {
        rope_inv_freq_yarn_ex(cfg.qk_rope_head_dim, cfg.rope_theta, 1.0, 32.0, 1.0, 0)
    }
}

pub(crate) fn rope_cs(inv: &[f32], pos: usize, cos: &mut [f32], sin: &mut [f32]) {
    for (i, &f) in inv.iter().enumerate() {
        let a = (pos as f64) * (f as f64);
        cos[i] = a.cos() as f32;
        sin[i] = a.sin() as f32;
    }
}

/// Interleaved (complex-pair `(2i, 2i+1)`) RoPE rotation matching `torch.view_as_complex`.
#[inline]
pub(crate) fn rope_apply_interleaved(x: &mut [f32], cos: &[f32], sin: &[f32]) {
    for i in 0..cos.len() {
        let (re, im) = (x[2 * i], x[2 * i + 1]);
        x[2 * i] = re * cos[i] - im * sin[i];
        x[2 * i + 1] = re * sin[i] + im * cos[i];
    }
}

/// Inverse / transpose of [`rope_apply_interleaved`] (conjugate rotation).
#[inline]
pub(crate) fn rope_apply_interleaved_bwd(x: &mut [f32], cos: &[f32], sin: &[f32]) {
    for i in 0..cos.len() {
        let (re, im) = (x[2 * i], x[2 * i + 1]);
        x[2 * i] = re * cos[i] + im * sin[i];
        x[2 * i + 1] = -re * sin[i] + im * cos[i];
    }
}

/// Normalized Sylvester Walsh-Hadamard transform (in-place, `x.len()` must be a power of 2).
/// Matches `fast_hadamard_transform.hadamard_transform(x, scale=d**-0.5)`.
#[inline]
pub(crate) fn hadamard_transform(x: &mut [f32]) {
    let n = x.len();
    debug_assert!(n.is_power_of_two());
    let mut h = 1usize;
    while h < n {
        let step = h * 2;
        let mut i = 0;
        while i < n {
            for j in i..i + h {
                let u = x[j];
                let v = x[j + h];
                x[j] = u + v;
                x[j + h] = u - v;
            }
            i += step;
        }
        h = step;
    }
    let scale = (n as f32).sqrt().recip();
    for v in x.iter_mut() {
        *v *= scale;
    }
}

#[inline]
fn ceil_pow2_e8m0(v: f32) -> f32 {
    if v <= 0.0 || !v.is_finite() {
        return f32::from_bits(1u32 << 23);
    }
    let bits = v.to_bits();
    let exp = (bits >> 23) & 0xFF;
    let mant = bits & 0x7F_FFFF;
    let e = (exp + u32::from(mant != 0)).clamp(1, 254);
    f32::from_bits(e << 23)
}

#[inline]
fn f32_to_f8_e4m3_rne(x: f32) -> u8 {
    let bits = x.to_bits();
    let sign = ((bits >> 31) & 1) as u8;
    let ax = f32::from_bits(bits & 0x7FFF_FFFF);
    if ax.is_nan() {
        return (sign << 7) | 0x7F;
    }
    if ax >= 448.0 {
        return (sign << 7) | 0x7E;
    }
    if ax < 0.015625 {
        // Subnormal: multiples of 2^-9 = 1/512
        let scaled = ax * 512.0;
        let m = scaled.round_ties_even().clamp(0.0, 8.0) as u8;
        if m == 8 {
            return (sign << 7) | 0x08;
        }
        return (sign << 7) | m;
    }
    let abits = ax.to_bits();
    let exp = ((abits >> 23) & 0xFF) as i32 - 127 + 7; // 1..=15
    let mant = abits & 0x7F_FFFF;
    let mut r = ((exp as u32) << 3) | (mant >> 20);
    let rem = mant & 0xF_FFFF;
    if rem > 0x8_0000 || (rem == 0x8_0000 && (r & 1) == 1) {
        r += 1;
    }
    if r >= 0x7F {
        r = 0x7E;
    }
    (sign << 7) | (r as u8)
}

/// In-place block-wise FP8 E4M3FN fake-quantization with UE8M0 power-of-2 scales
/// (matches `kernel.py::act_quant(..., scale_fmt="ue8m0", inplace=True)`).
pub(crate) fn fake_quant_fp8_e4m3_ue8m0(x: &mut [f32], block: usize) {
    if block == 0 || x.len() % block != 0 {
        return;
    }
    for blk in x.chunks_exact_mut(block) {
        let mut amax = 1e-4f32;
        for &v in blk.iter() {
            let av = v.abs();
            if av > amax {
                amax = av;
            }
        }
        let s = ceil_pow2_e8m0(amax / 448.0);
        let inv_s = 1.0 / s;
        for v in blk.iter_mut() {
            let q = f32_to_f8_e4m3_rne((*v * inv_s).clamp(-448.0, 448.0));
            *v = f8_e4m3_to_f32(q) * s;
        }
    }
}

/// In-place block-32 FP4 E2M1 fake-quantization with UE8M0 power-of-2 scales
/// (matches `kernel.py::fp4_act_quant(..., block_size=32, inplace=True)`).
pub(crate) fn fake_quant_fp4_e2m1_ue8m0(x: &mut [f32]) {
    const BLOCK: usize = 32;
    if x.len() % BLOCK != 0 {
        return;
    }
    for blk in x.chunks_exact_mut(BLOCK) {
        let mut amax = 0.0f32;
        for &v in blk.iter() {
            let av = v.abs();
            if av > amax {
                amax = av;
            }
        }
        let e = helium_kernels::e8m0_from_amax(amax);
        let s = helium_kernels::e8m0_to_f32(e);
        let inv_s = if s > 0.0 { 1.0 / s } else { 0.0 };
        for v in blk.iter_mut() {
            let c = helium_kernels::f32_to_fp4_e2m1((*v * inv_s).clamp(-6.0, 6.0));
            *v = helium_kernels::fp4_e2m1_to_f32(c) * s;
        }
    }
}

#[inline]
pub(crate) fn v4_logaddexp(a: f32, b: f32) -> f32 {
    if a == f32::NEG_INFINITY {
        return b;
    }
    if b == f32::NEG_INFINITY {
        return a;
    }
    let m = a.max(b);
    m + ((a - m).exp() + (b - m).exp()).ln()
}

/// Apply learnable `attn_sink [n_heads]` to an un-sinked attention output `out [n_tok, n_heads, hd]`
/// given its log-sum-exp `lse [n_tok, n_heads]`, updating `lse` in-place to `logaddexp(lse, sink)`.
pub(crate) fn v4_apply_attn_sink_fwd(out: &mut [f32], lse: &mut [f32], attn_sink: &[f32], n_tok: usize, nh: usize, hd: usize) {
    for t in 0..n_tok {
        for h in 0..nh {
            let lv = lse[t * nh + h];
            let sv = attn_sink[h];
            let alpha = if lv.is_finite() {
                sigmoid(lv - sv)
            } else {
                0.0
            };
            let row = &mut out[(t * nh + h) * hd..(t * nh + h + 1) * hd];
            for v in row.iter_mut() {
                *v *= alpha;
            }
            lse[t * nh + h] = v4_logaddexp(lv, sv);
        }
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

/// Project an `n x n` matrix of logits onto the Birkhoff polytope of doubly-stochastic matrices,
/// matching `kernel.py::hc_split_sinkhorn_kernel` (row-softmax + `eps`, col-norm, then `iters - 1`
/// alternating row/col normalizations).
pub fn sinkhorn_knopp(logits: &[f32], n: usize, iters: usize, eps: f32) -> Vec<f32> {
    assert_eq!(logits.len(), n * n);
    let mut p = vec![0.0f32; n * n];
    // Initial row-wise softmax + eps
    for i in 0..n {
        let mut mv = f32::NEG_INFINITY;
        for j in 0..n {
            mv = mv.max(logits[i * n + j]);
        }
        let mut s = 0.0f32;
        for j in 0..n {
            let e = (logits[i * n + j] - mv).exp();
            p[i * n + j] = e;
            s += e;
        }
        let inv = 1.0 / s;
        for j in 0..n {
            p[i * n + j] = p[i * n + j] * inv + eps;
        }
    }
    if iters == 0 {
        return p;
    }
    // First column normalize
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
    for _ in 0..(iters - 1) {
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

pub(crate) struct SinkhornTrace {
    /// Pure row-softmax output (without `+ eps`).
    sm0: Vec<f32>,
    /// Row-norm denominators for iterations `1..iters` (empty for iter 0 which is softmax).
    row_sums: Vec<Vec<f32>>,
    q_mats: Vec<Vec<f32>>,
    /// Col-norm denominators for iterations `0..iters`.
    col_sums: Vec<Vec<f32>>,
    p_mats: Vec<Vec<f32>>,
}

fn sinkhorn_knopp_trace(logits: &[f32], n: usize, iters: usize, eps: f32) -> (Vec<f32>, SinkhornTrace) {
    let mut sm0 = vec![0.0f32; n * n];
    let mut p = vec![0.0f32; n * n];
    for i in 0..n {
        let mut mv = f32::NEG_INFINITY;
        for j in 0..n {
            mv = mv.max(logits[i * n + j]);
        }
        let mut s = 0.0f32;
        for j in 0..n {
            let e = (logits[i * n + j] - mv).exp();
            sm0[i * n + j] = e;
            s += e;
        }
        let inv = 1.0 / s;
        for j in 0..n {
            sm0[i * n + j] *= inv;
            p[i * n + j] = sm0[i * n + j] + eps;
        }
    }
    let mut row_sums = Vec::with_capacity(iters.saturating_sub(1));
    let mut q_mats = Vec::with_capacity(iters.saturating_sub(1));
    let mut col_sums = Vec::with_capacity(iters);
    let mut p_mats = Vec::with_capacity(iters);

    if iters > 0 {
        let mut cs0 = vec![0.0f32; n];
        let mut p_next = vec![0.0f32; n * n];
        for j in 0..n {
            let mut s = 0.0f32;
            for i in 0..n {
                s += p[i * n + j];
            }
            let denom = s + eps;
            cs0[j] = denom;
            for i in 0..n {
                p_next[i * n + j] = p[i * n + j] / denom;
            }
        }
        col_sums.push(cs0);
        p_mats.push(p_next.clone());
        p = p_next;

        for _ in 0..(iters - 1) {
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
    }

    (p, SinkhornTrace { sm0, row_sums, q_mats, col_sums, p_mats })
}

fn sinkhorn_knopp_bwd(trace: &SinkhornTrace, dp_out: &[f32], n: usize) -> Vec<f32> {
    let mut dp = dp_out.to_vec();
    let iters = trace.col_sums.len();
    for it in (1..iters).rev() {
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
        let rs = &trace.row_sums[it - 1];
        let q = &trace.q_mats[it - 1];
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
    if iters > 0 {
        let cs0 = &trace.col_sums[0];
        let p0 = &trace.p_mats[0];
        let mut dq = vec![0.0f32; n * n];
        for j in 0..n {
            let mut dot = 0.0f32;
            for i in 0..n {
                dot += dp[i * n + j] * p0[i * n + j];
            }
            let inv = 1.0 / cs0[j];
            for i in 0..n {
                dq[i * n + j] = (dp[i * n + j] - dot) * inv;
            }
        }
        dp = dq;
    }
    // Backprop through initial row-wise softmax (the `+ eps` has zero derivative)
    let mut dlogits = vec![0.0f32; n * n];
    for i in 0..n {
        let mut dot = 0.0f32;
        for j in 0..n {
            dot += dp[i * n + j] * trace.sm0[i * n + j];
        }
        for j in 0..n {
            dlogits[i * n + j] = trace.sm0[i * n + j] * (dp[i * n + j] - dot);
        }
    }
    dlogits
}

/// Manifold-Constrained Hyper-Connection (mHC) module for one sublayer (attention or FFN).
#[derive(Clone, Debug)]
pub struct HyperConnection {
    pub hc_mult: usize,
    pub hidden_size: usize,
    pub norm_eps: f32,
    pub hc_eps: f32,
    pub hc_sinkhorn_iters: usize,
    /// Static bias `[2 * hc_mult + hc_mult * hc_mult]`: `[base_pre (M), base_post (M), base_res (M*M)]`.
    pub base: Vec<f32>,
    /// Dynamic projection `[2 * hc_mult + hc_mult * hc_mult, hc_mult * hidden_size]`.
    pub fn_weight: Vec<f32>,
    /// Dynamic scales `[scale_pre, scale_post, scale_res]`.
    pub scale: [f32; 3],
}

pub(crate) struct HcSaved {
    pub(crate) streams_in: Vec<f32>,
    flat_inv: Vec<f32>,
    pub(crate) h_pre: Vec<f32>,
    pub(crate) h_post: Vec<f32>,
    pub(crate) h_res: Vec<f32>,
    traces: Vec<SinkhornTrace>,
    pub(crate) sublayer_out: Vec<f32>,
}

impl HcSaved {
    pub(crate) fn from_gpu(
        streams_in: Vec<f32>,
        h_pre: Vec<f32>,
        h_post: Vec<f32>,
        h_res: Vec<f32>,
        traces: Vec<SinkhornTrace>,
        sublayer_out: Vec<f32>,
    ) -> Self {
        Self { streams_in, flat_inv: Vec::new(), h_pre, h_post, h_res, traces, sublayer_out }
    }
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
        for i in 0..m {
            base[i] = 0.0;
            base[m + i] = 0.0;
            for j in 0..m {
                base[2 * m + i * m + j] = if i == j { 2.0 } else { -1.0 };
            }
        }
        let fn_weight = rand_weight(rng, pdim * m * h, 0.04);
        Self {
            hc_mult: m,
            hidden_size: h,
            norm_eps: cfg.rms_norm_eps,
            hc_eps: cfg.hc_eps,
            hc_sinkhorn_iters: cfg.hc_sinkhorn_iters,
            base,
            fn_weight,
            scale: [0.1, 0.1, 0.1],
        }
    }

    /// Compute `(sub_in [T, H], h_pre [T, M], h_post [T, M], h_res [T, M, M])`.
    pub(crate) fn compute_gates(&self, proj: &[f32], n_tok: usize) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
        let (hp, hpo, hr, _) = self.compute_gates_inner(proj, n_tok, false);
        (hp, hpo, hr)
    }

    pub(crate) fn compute_gates_with_trace(
        &self,
        proj: &[f32],
        n_tok: usize,
    ) -> (Vec<f32>, Vec<f32>, Vec<f32>, Vec<SinkhornTrace>) {
        self.compute_gates_inner(proj, n_tok, true)
    }

    fn compute_gates_inner(
        &self,
        proj: &[f32],
        n_tok: usize,
        save_trace: bool,
    ) -> (Vec<f32>, Vec<f32>, Vec<f32>, Vec<SinkhornTrace>) {
        let m = self.hc_mult;
        let pdim = Self::param_dim(m);
        let mut h_pre = vec![0.0f32; n_tok * m];
        let mut h_post = vec![0.0f32; n_tok * m];
        let mut h_res = vec![0.0f32; n_tok * m * m];
        let mut traces = if save_trace { Vec::with_capacity(n_tok) } else { Vec::new() };
        let mut raw_res = vec![0.0f32; m * m];
        for t in 0..n_tok {
            let pr = &proj[t * pdim..(t + 1) * pdim];
            for i in 0..m {
                h_pre[t * m + i] = sigmoid(self.base[i] + self.scale[0] * pr[i]) + self.hc_eps;
                h_post[t * m + i] = 2.0 * sigmoid(self.base[m + i] + self.scale[1] * pr[m + i]);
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
        (h_pre, h_post, h_res, traces)
    }

    /// Map gate dot-product gradients `(dh_pre, dh_post, dh_res)` to `dproj [n_tok, pdim]`.
    pub(crate) fn compute_dproj(
        &self,
        saved: &HcSaved,
        dh_pre: &[f32],
        dh_post: &[f32],
        dh_res: &[f32],
        n_tok: usize,
    ) -> Vec<f32> {
        let m = self.hc_mult;
        let pdim = Self::param_dim(m);
        let mut dproj = vec![0.0f32; n_tok * pdim];
        for t in 0..n_tok {
            let dpr = &mut dproj[t * pdim..(t + 1) * pdim];
            for s in 0..m {
                let sig_pre = (saved.h_pre[t * m + s] - self.hc_eps).clamp(0.0, 1.0);
                dpr[s] = dh_pre[t * m + s] * sig_pre * (1.0 - sig_pre) * self.scale[0];
            }
            for i in 0..m {
                let sig_post = saved.h_post[t * m + i] * 0.5;
                dpr[m + i] = dh_post[t * m + i] * 2.0 * sig_post * (1.0 - sig_post) * self.scale[1];
            }
            let draw_res = sinkhorn_knopp_bwd(&saved.traces[t], &dh_res[t * m * m..(t + 1) * m * m], m);
            for k in 0..m * m {
                dpr[2 * m + k] = draw_res[k] * self.scale[2];
            }
        }
        dproj
    }

    pub fn pre_forward(&self, streams: &[f32], n_tok: usize) -> (Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>) {
        let (sub_in, h_pre, h_post, h_res, _) = self.pre_forward_inner(streams, n_tok, false);
        (sub_in, h_pre, h_post, h_res)
    }

    pub(crate) fn pre_forward_inner(
        &self,
        streams: &[f32],
        n_tok: usize,
        save_trace: bool,
    ) -> (Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>, Option<HcSaved>) {
        let m = self.hc_mult;
        let h = self.hidden_size;
        let hc_dim = m * h;
        let pdim = Self::param_dim(m);

        // Flatten [T, M, H] -> [T, M*H], RMSNorm over M*H with norm_eps, project via fn_weight [pdim, M*H]
        let ones = vec![1.0f32; hc_dim];
        let mut norm_x = vec![0.0f32; n_tok * hc_dim];
        let mut flat_inv = vec![0.0f32; n_tok];
        rmsnorm_rows(streams, &ones, n_tok, hc_dim, self.norm_eps, &mut norm_x, &mut flat_inv);

        let mut proj = vec![0.0f32; n_tok * pdim];
        linear_fwd(&norm_x, &self.fn_weight, n_tok, pdim, hc_dim, &mut proj);

        let mut h_pre = vec![0.0f32; n_tok * m];
        let mut h_post = vec![0.0f32; n_tok * m];
        let mut h_res = vec![0.0f32; n_tok * m * m];
        let mut traces = if save_trace { Vec::with_capacity(n_tok) } else { Vec::new() };
        let mut raw_res = vec![0.0f32; m * m];

        for t in 0..n_tok {
            let pr = &proj[t * pdim..(t + 1) * pdim];
            for i in 0..m {
                h_pre[t * m + i] = sigmoid(self.base[i] + self.scale[0] * pr[i]) + self.hc_eps;
                h_post[t * m + i] = 2.0 * sigmoid(self.base[m + i] + self.scale[1] * pr[m + i]);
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
                flat_inv,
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

    /// Mix streams via `comb` and broadcast sublayer output via `post`:
    /// `out[t, i, d] = post[t, i] * y[t, d] + sum_j comb[t, j, i] * streams[t, j, d]`
    /// (matches `model.py::Block::hc_post`: `sum(comb[..., None] * residual[..., None, :], dim=2)`).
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
                    let wr = h_res[t * m * m + j * m + i];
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
        let hc_dim = m * h;
        let pdim = Self::param_dim(m);
        let mut dstreams = vec![0.0f32; n_tok * hc_dim];
        let mut dproj = vec![0.0f32; n_tok * pdim];

        for t in 0..n_tok {
            let yt = &saved.sublayer_out[t * h..(t + 1) * h];
            let dsub_t = &dsub_in[t * h..(t + 1) * h];
            let dpr = &mut dproj[t * pdim..(t + 1) * pdim];

            for s in 0..m {
                let wp = saved.h_pre[t * m + s];
                let src = &saved.streams_in[(t * m + s) * h..(t * m + s + 1) * h];
                let dst = &mut dstreams[(t * m + s) * h..(t * m + s + 1) * h];
                let mut dh_pre = 0.0f32;
                for d in 0..h {
                    dst[d] += wp * dsub_t[d];
                    dh_pre += dsub_t[d] * src[d];
                }
                let sig_pre = (wp - self.hc_eps).clamp(0.0, 1.0);
                dpr[s] = dh_pre * sig_pre * (1.0 - sig_pre) * self.scale[0];
            }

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
                    let wr = saved.h_res[t * m * m + j * m + i];
                    let src = &saved.streams_in[(t * m + j) * h..(t * m + j + 1) * h];
                    let dst = &mut dstreams[(t * m + j) * h..(t * m + j + 1) * h];
                    let mut dr = 0.0f32;
                    for d in 0..h {
                        dst[d] += wr * dso[d];
                        dr += dso[d] * src[d];
                    }
                    dh_res[j * m + i] += dr;
                }
            }

            let draw_res = sinkhorn_knopp_bwd(&saved.traces[t], &dh_res, m);
            for k in 0..m * m {
                dpr[2 * m + k] = draw_res[k] * self.scale[2];
            }
        }

        let mut dnorm_x = vec![0.0f32; n_tok * hc_dim];
        sgemm(false, false, n_tok, hc_dim, pdim, 1.0, &dproj, &self.fn_weight, 0.0, &mut dnorm_x);
        let ones = vec![1.0f32; hc_dim];
        let mut dflat = vec![0.0f32; n_tok * hc_dim];
        rmsnorm_rows_bwd(&saved.streams_in, &ones, &saved.flat_inv, &dnorm_x, n_tok, hc_dim, &mut dflat);
        for i in 0..dstreams.len() {
            dstreams[i] += dflat[i];
        }
        dstreams
    }
}

/// Learned final-head stream collapse (`ParallelHead::hc_head` in `model.py`).
#[derive(Clone, Debug)]
pub struct HcHead {
    pub hc_mult: usize,
    pub hidden_size: usize,
    pub norm_eps: f32,
    pub hc_eps: f32,
    /// `[hc_mult, hc_mult * hidden_size]`
    pub fn_weight: Vec<f32>,
    /// `[hc_mult]`
    pub base: Vec<f32>,
    /// Scalar (`[1]` in checkpoint)
    pub scale: f32,
}

pub(crate) struct HcHeadSaved {
    streams_in: Vec<f32>,
    flat_inv: Vec<f32>,
    pre: Vec<f32>,
}

impl HcHead {
    pub fn random(cfg: &DeepSeekV4Config, rng: &mut Rng) -> Self {
        let m = cfg.hc_mult;
        let h = cfg.hidden_size;
        Self {
            hc_mult: m,
            hidden_size: h,
            norm_eps: cfg.rms_norm_eps,
            hc_eps: cfg.hc_eps,
            fn_weight: rand_weight(rng, m * m * h, 0.04),
            base: vec![0.0; m],
            scale: 0.1,
        }
    }

    pub fn forward(&self, streams: &[f32], n_tok: usize) -> Vec<f32> {
        self.forward_inner(streams, n_tok, false).0
    }

    pub(crate) fn forward_inner(&self, streams: &[f32], n_tok: usize, save: bool) -> (Vec<f32>, Option<HcHeadSaved>) {
        let m = self.hc_mult;
        let h = self.hidden_size;
        let hc_dim = m * h;
        let ones = vec![1.0f32; hc_dim];
        let mut norm_x = vec![0.0f32; n_tok * hc_dim];
        let mut flat_inv = vec![0.0f32; n_tok];
        rmsnorm_rows(streams, &ones, n_tok, hc_dim, self.norm_eps, &mut norm_x, &mut flat_inv);
        let mut mixes = vec![0.0f32; n_tok * m];
        linear_fwd(&norm_x, &self.fn_weight, n_tok, m, hc_dim, &mut mixes);
        let mut pre = vec![0.0f32; n_tok * m];
        for t in 0..n_tok {
            for s in 0..m {
                pre[t * m + s] = sigmoid(mixes[t * m + s] * self.scale + self.base[s]) + self.hc_eps;
            }
        }
        let mut out = vec![0.0f32; n_tok * h];
        for t in 0..n_tok {
            let dst = &mut out[t * h..(t + 1) * h];
            for s in 0..m {
                let w = pre[t * m + s];
                let src = &streams[(t * m + s) * h..(t * m + s + 1) * h];
                for d in 0..h {
                    dst[d] += w * src[d];
                }
            }
        }
        let saved = if save {
            Some(HcHeadSaved { streams_in: streams.to_vec(), flat_inv, pre })
        } else {
            None
        };
        (out, saved)
    }

    pub(crate) fn backward(&self, saved: &HcHeadSaved, dy: &[f32], n_tok: usize) -> Vec<f32> {
        let m = self.hc_mult;
        let h = self.hidden_size;
        let hc_dim = m * h;
        let mut dstreams = vec![0.0f32; n_tok * hc_dim];
        let mut dmixes = vec![0.0f32; n_tok * m];
        for t in 0..n_tok {
            let dyt = &dy[t * h..(t + 1) * h];
            for s in 0..m {
                let wp = saved.pre[t * m + s];
                let src = &saved.streams_in[(t * m + s) * h..(t * m + s + 1) * h];
                let dst = &mut dstreams[(t * m + s) * h..(t * m + s + 1) * h];
                let mut dpre = 0.0f32;
                for d in 0..h {
                    dst[d] += wp * dyt[d];
                    dpre += dyt[d] * src[d];
                }
                let sig = (wp - self.hc_eps).clamp(0.0, 1.0);
                dmixes[t * m + s] = dpre * sig * (1.0 - sig) * self.scale;
            }
        }
        let mut dnorm_x = vec![0.0f32; n_tok * hc_dim];
        sgemm(false, false, n_tok, hc_dim, m, 1.0, &dmixes, &self.fn_weight, 0.0, &mut dnorm_x);
        let ones = vec![1.0f32; hc_dim];
        let mut dflat = vec![0.0f32; n_tok * hc_dim];
        rmsnorm_rows_bwd(&saved.streams_in, &ones, &saved.flat_inv, &dnorm_x, n_tok, hc_dim, &mut dflat);
        for i in 0..dstreams.len() {
            dstreams[i] += dflat[i];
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
        let q_out = cfg.num_attention_heads * cfg.head_dim;
        let kv_out = cfg.head_dim;
        let o_in = cfg.o_inner_dim();
        let layers = (0..cfg.num_hidden_layers)
            .map(|_| CsaLoraLayer {
                q_a: Some(LoraAdapter::init(r, h, cfg.q_lora_rank, rng)),
                q_b: Some(LoraAdapter::init(r, cfg.q_lora_rank, q_out, rng)),
                kv_a: Some(LoraAdapter::init(r, h, kv_out, rng)),
                o_b: Some(LoraAdapter::init(r, o_in, h, rng)),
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

// ----------------------------------------------------------------------------------------------- V4 KV Compressor

/// Incremental decode state for a [`V4Compressor`].
#[derive(Clone, Debug)]
pub struct V4CompressorState {
    pub kv_state: Vec<f32>,
    pub score_state: Vec<f32>,
}

impl V4CompressorState {
    pub fn new(compress_ratio: usize, head_dim: usize) -> Self {
        let overlap = compress_ratio == 4;
        let coff = if overlap { 2 } else { 1 };
        let len = coff * compress_ratio * coff * head_dim;
        Self {
            kv_state: vec![0.0; len],
            score_state: vec![f32::NEG_INFINITY; len],
        }
    }
}

/// Learned gated-pooling KV compressor (`model.py::Compressor`).
#[derive(Clone, Debug)]
pub struct V4Compressor {
    pub dim: usize,
    pub head_dim: usize,
    pub rope_head_dim: usize,
    pub compress_ratio: usize,
    pub overlap: bool,
    pub rotate: bool,
    pub norm_eps: f32,
    /// `[compress_ratio, coff * head_dim]`
    pub ape: Vec<f32>,
    /// `[coff * head_dim, dim]`
    pub wkv: Vec<f32>,
    /// `[coff * head_dim, dim]`
    pub wgate: Vec<f32>,
    /// `[head_dim]`
    pub norm: Vec<f32>,
}

pub(crate) struct V4CompressorSaved {
    pub(crate) n_tok: usize,
    n_chunks: usize,
    kv_raw: Vec<f32>,
    probs: Vec<f32>,
    pooled: Vec<f32>,
    norm_inv: Vec<f32>,
}

impl V4Compressor {
    pub fn coff(&self) -> usize {
        if self.overlap { 2 } else { 1 }
    }

    pub fn random(cfg: &DeepSeekV4Config, compress_ratio: usize, head_dim: usize, rotate: bool, rng: &mut Rng) -> Self {
        let overlap = compress_ratio == 4;
        let coff = if overlap { 2 } else { 1 };
        let out_d = coff * head_dim;
        Self {
            dim: cfg.hidden_size,
            head_dim,
            rope_head_dim: cfg.qk_rope_head_dim,
            compress_ratio,
            overlap,
            rotate,
            norm_eps: cfg.rms_norm_eps,
            ape: rand_weight(rng, compress_ratio * out_d, 0.04),
            wkv: rand_weight(rng, out_d * cfg.hidden_size, 0.08),
            wgate: rand_weight(rng, out_d * cfg.hidden_size, 0.08),
            norm: vec![1.0; head_dim],
        }
    }

    fn post_process(&self, mut kv: Vec<f32>, n_out: usize, pos_base: usize, rope_inv: &[f32], quant_sim: bool) -> (Vec<f32>, Vec<f32>) {
        let d = self.head_dim;
        let rd = self.rope_head_dim;
        let mut normed = vec![0.0f32; n_out * d];
        let mut norm_inv = vec![0.0f32; n_out];
        rmsnorm_rows(&kv, &self.norm, n_out, d, self.norm_eps, &mut normed, &mut norm_inv);
        kv = normed;
        let mut cos = vec![0.0f32; rd / 2];
        let mut sin = vec![0.0f32; rd / 2];
        for c in 0..n_out {
            rope_cs(rope_inv, pos_base + c * self.compress_ratio, &mut cos, &mut sin);
            rope_apply_interleaved(&mut kv[c * d + (d - rd)..(c + 1) * d], &cos, &sin);
        }
        if self.rotate {
            for c in 0..n_out {
                hadamard_transform(&mut kv[c * d..(c + 1) * d]);
            }
            if quant_sim && d % 32 == 0 {
                fake_quant_fp4_e2m1_ue8m0(&mut kv);
            }
        } else if quant_sim && (d - rd) % 64 == 0 {
            for c in 0..n_out {
                fake_quant_fp8_e4m3_ue8m0(&mut kv[c * d..c * d + (d - rd)], 64);
            }
        }
        (kv, norm_inv)
    }

    /// Prefill / training forward (`start_pos == 0`). Returns `(compressed [n_chunks, head_dim], n_chunks, saved)`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn forward_prefill(
        &self,
        x: &[f32],
        n_tok: usize,
        rope_inv: &[f32],
        quant_sim: bool,
        state: Option<&mut V4CompressorState>,
        save: bool,
    ) -> (Vec<f32>, usize, Option<V4CompressorSaved>) {
        let out_d = self.coff() * self.head_dim;
        let mut kv_raw = vec![0.0f32; n_tok * out_d];
        let mut score_raw = vec![0.0f32; n_tok * out_d];
        linear_fwd(x, &self.wkv, n_tok, out_d, self.dim, &mut kv_raw);
        linear_fwd(x, &self.wgate, n_tok, out_d, self.dim, &mut score_raw);
        self.forward_prefill_with_proj(kv_raw, score_raw, n_tok, rope_inv, quant_sim, state, save)
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn forward_prefill_with_proj(
        &self,
        kv_raw: Vec<f32>,
        score_raw: Vec<f32>,
        n_tok: usize,
        rope_inv: &[f32],
        quant_sim: bool,
        mut state: Option<&mut V4CompressorState>,
        save: bool,
    ) -> (Vec<f32>, usize, Option<V4CompressorSaved>) {
        let r = self.compress_ratio;
        let d = self.head_dim;
        let coff = self.coff();
        let out_d = coff * d;

        let remainder = n_tok % r;
        let cutoff = n_tok - remainder;
        let n_chunks = cutoff / r;
        let offset = if self.overlap { r } else { 0 };

        if let Some(ref mut st) = state {
            if self.overlap && cutoff >= r {
                for u in 0..r {
                    let t = cutoff - r + u;
                    st.kv_state[u * out_d..(u + 1) * out_d].copy_from_slice(&kv_raw[t * out_d..(t + 1) * out_d]);
                    for j in 0..out_d {
                        st.score_state[u * out_d + j] = score_raw[t * out_d + j] + self.ape[u * out_d + j];
                    }
                }
            }
            if remainder > 0 {
                for u in 0..remainder {
                    let t = cutoff + u;
                    st.kv_state[(offset + u) * out_d..(offset + u + 1) * out_d]
                        .copy_from_slice(&kv_raw[t * out_d..(t + 1) * out_d]);
                    for j in 0..out_d {
                        st.score_state[(offset + u) * out_d + j] = score_raw[t * out_d + j] + self.ape[u * out_d + j];
                    }
                }
            }
        }

        if n_chunks == 0 {
            let saved = if save {
                Some(V4CompressorSaved {
                    n_tok,
                    n_chunks: 0,
                    kv_raw: Vec::new(),
                    probs: Vec::new(),
                    pooled: Vec::new(),
                    norm_inv: Vec::new(),
                })
            } else {
                None
            };
            return (Vec::new(), 0, saved);
        }

        let win_r = coff * r;
        let mut pooled = vec![0.0f32; n_chunks * d];
        let mut probs = if save { vec![0.0f32; n_chunks * win_r * d] } else { Vec::new() };
        let mut sc_buf = vec![0.0f32; win_r];
        let mut kv_buf = vec![0.0f32; win_r];

        for c in 0..n_chunks {
            for j in 0..d {
                if self.overlap {
                    for u in 0..r {
                        if c == 0 {
                            sc_buf[u] = f32::NEG_INFINITY;
                            kv_buf[u] = 0.0;
                        } else {
                            let t = (c - 1) * r + u;
                            sc_buf[u] = score_raw[t * out_d + j] + self.ape[u * out_d + j];
                            kv_buf[u] = kv_raw[t * out_d + j];
                        }
                        let t2 = c * r + u;
                        sc_buf[r + u] = score_raw[t2 * out_d + d + j] + self.ape[u * out_d + d + j];
                        kv_buf[r + u] = kv_raw[t2 * out_d + d + j];
                    }
                } else {
                    for u in 0..r {
                        let t = c * r + u;
                        sc_buf[u] = score_raw[t * out_d + j] + self.ape[u * out_d + j];
                        kv_buf[u] = kv_raw[t * out_d + j];
                    }
                }
                let mut mv = f32::NEG_INFINITY;
                for &v in &sc_buf {
                    mv = mv.max(v);
                }
                let mut sum_e = 0.0f32;
                for v in &mut sc_buf {
                    *v = (*v - mv).exp();
                    sum_e += *v;
                }
                let inv_e = 1.0 / sum_e;
                let mut acc = 0.0f32;
                for u in 0..win_r {
                    let p = sc_buf[u] * inv_e;
                    acc += p * kv_buf[u];
                    if save {
                        probs[(c * win_r + u) * d + j] = p;
                    }
                }
                pooled[c * d + j] = acc;
            }
        }

        let (out, norm_inv) = self.post_process(pooled.clone(), n_chunks, 0, rope_inv, quant_sim);
        let saved = if save {
            Some(V4CompressorSaved { n_tok, n_chunks, kv_raw, probs, pooled, norm_inv })
        } else {
            None
        };
        (out, n_chunks, saved)
    }

    /// Single-token incremental decode forward (`pos > 0`). Returns `Some(vec[head_dim])` when a chunk completes.
    pub(crate) fn forward_step(
        &self,
        x_row: &[f32],
        pos: usize,
        rope_inv: &[f32],
        quant_sim: bool,
        st: &mut V4CompressorState,
    ) -> Option<Vec<f32>> {
        let out_d = self.coff() * self.head_dim;
        let mut kv = vec![0.0f32; out_d];
        let mut sc = vec![0.0f32; out_d];
        linear_fwd(x_row, &self.wkv, 1, out_d, self.dim, &mut kv);
        linear_fwd(x_row, &self.wgate, 1, out_d, self.dim, &mut sc);
        self.forward_step_with_proj(&kv, &mut sc, pos, rope_inv, quant_sim, st)
    }

    pub(crate) fn forward_step_with_proj(
        &self,
        kv: &[f32],
        sc: &mut [f32],
        pos: usize,
        rope_inv: &[f32],
        quant_sim: bool,
        st: &mut V4CompressorState,
    ) -> Option<Vec<f32>> {
        let r = self.compress_ratio;
        let d = self.head_dim;
        let coff = self.coff();
        let out_d = coff * d;
        let slot_r = pos % r;
        for j in 0..out_d {
            sc[j] += self.ape[slot_r * out_d + j];
        }
        let should_compress = (pos + 1) % r == 0;
        if self.overlap {
            let dst = (r + slot_r) * out_d;
            st.kv_state[dst..dst + out_d].copy_from_slice(&kv);
            st.score_state[dst..dst + out_d].copy_from_slice(&sc);
        } else {
            let dst = slot_r * out_d;
            st.kv_state[dst..dst + out_d].copy_from_slice(&kv);
            st.score_state[dst..dst + out_d].copy_from_slice(&sc);
        }
        if !should_compress {
            return None;
        }
        let win_r = coff * r;
        let mut pooled = vec![0.0f32; d];
        let mut sc_buf = vec![0.0f32; win_r];
        let mut kv_buf = vec![0.0f32; win_r];
        for j in 0..d {
            if self.overlap {
                for u in 0..r {
                    sc_buf[u] = st.score_state[u * out_d + j];
                    kv_buf[u] = st.kv_state[u * out_d + j];
                    sc_buf[r + u] = st.score_state[(r + u) * out_d + d + j];
                    kv_buf[r + u] = st.kv_state[(r + u) * out_d + d + j];
                }
            } else {
                for u in 0..r {
                    sc_buf[u] = st.score_state[u * out_d + j];
                    kv_buf[u] = st.kv_state[u * out_d + j];
                }
            }
            let mut mv = f32::NEG_INFINITY;
            for &v in &sc_buf {
                mv = mv.max(v);
            }
            let mut sum_e = 0.0f32;
            for v in &mut sc_buf {
                *v = (*v - mv).exp();
                sum_e += *v;
            }
            let inv_e = 1.0 / sum_e;
            let mut acc = 0.0f32;
            for u in 0..win_r {
                acc += (sc_buf[u] * inv_e) * kv_buf[u];
            }
            pooled[j] = acc;
        }
        if self.overlap {
            let half = r * out_d;
            st.kv_state.copy_within(half..2 * half, 0);
            st.score_state.copy_within(half..2 * half, 0);
        }
        let (out, _) = self.post_process(pooled, 1, pos + 1 - r, rope_inv, quant_sim);
        Some(out)
    }

    /// Exact backward through `forward_prefill` (non-rotated attention compressor), accumulating into `dx [n_tok, dim]`.
    pub(crate) fn backward(&self, saved: &V4CompressorSaved, dout: &[f32], rope_inv: &[f32], dx: &mut [f32]) {
        if let Some((dkv_raw, dscore_raw)) = self.backward_to_proj(saved, dout, rope_inv) {
            let out_d = self.coff() * self.head_dim;
            sgemm(false, false, saved.n_tok, self.dim, out_d, 1.0, &dkv_raw, &self.wkv, 1.0, dx);
            sgemm(false, false, saved.n_tok, self.dim, out_d, 1.0, &dscore_raw, &self.wgate, 1.0, dx);
        }
    }

    pub(crate) fn backward_to_proj(&self, saved: &V4CompressorSaved, dout: &[f32], rope_inv: &[f32]) -> Option<(Vec<f32>, Vec<f32>)> {
        if saved.n_chunks == 0 {
            return None;
        }
        let n_tok = saved.n_tok;
        let n_chunks = saved.n_chunks;
        let r = self.compress_ratio;
        let d = self.head_dim;
        let rd = self.rope_head_dim;
        let coff = self.coff();
        let out_d = coff * d;
        let win_r = coff * r;

        let mut dnormed = dout.to_vec();
        let mut cos = vec![0.0f32; rd / 2];
        let mut sin = vec![0.0f32; rd / 2];
        for c in 0..n_chunks {
            rope_cs(rope_inv, c * r, &mut cos, &mut sin);
            rope_apply_interleaved_bwd(&mut dnormed[c * d + (d - rd)..(c + 1) * d], &cos, &sin);
        }
        let mut dpooled = vec![0.0f32; n_chunks * d];
        rmsnorm_rows_bwd(&saved.pooled, &self.norm, &saved.norm_inv, &dnormed, n_chunks, d, &mut dpooled);

        let mut dkv_raw = vec![0.0f32; n_tok * out_d];
        let mut dscore_raw = vec![0.0f32; n_tok * out_d];
        for c in 0..n_chunks {
            for j in 0..d {
                let dp_cj = dpooled[c * d + j];
                let mean_v = saved.pooled[c * d + j];
                if self.overlap {
                    for u in 0..r {
                        if c > 0 {
                            let t = (c - 1) * r + u;
                            let p = saved.probs[(c * win_r + u) * d + j];
                            let v = saved.kv_raw[t * out_d + j];
                            dkv_raw[t * out_d + j] += p * dp_cj;
                            dscore_raw[t * out_d + j] += p * dp_cj * (v - mean_v);
                        }
                        let t2 = c * r + u;
                        let p2 = saved.probs[(c * win_r + r + u) * d + j];
                        let v2 = saved.kv_raw[t2 * out_d + d + j];
                        dkv_raw[t2 * out_d + d + j] += p2 * dp_cj;
                        dscore_raw[t2 * out_d + d + j] += p2 * dp_cj * (v2 - mean_v);
                    }
                } else {
                    for u in 0..r {
                        let t = c * r + u;
                        let p = saved.probs[(c * win_r + u) * d + j];
                        let v = saved.kv_raw[t * out_d + j];
                        dkv_raw[t * out_d + j] += p * dp_cj;
                        dscore_raw[t * out_d + j] += p * dp_cj * (v - mean_v);
                    }
                }
            }
        }
        Some((dkv_raw, dscore_raw))
    }
}

/// Build local sliding-window KV indices for query position `pos_q` in `start_pos == 0` (prefill/train)
/// or decode (`start_pos > 0`, where `win_kv` is a circular buffer of size `win`).
pub(crate) fn v4_build_window_indices(win: usize, pos_q: usize, is_decode: bool, out: &mut Vec<usize>) {
    if is_decode {
        if pos_q >= win - 1 {
            let cur = pos_q % win;
            for i in (cur + 1)..win {
                out.push(i);
            }
            for i in 0..=cur {
                out.push(i);
            }
        } else {
            for i in 0..=pos_q {
                out.push(i);
            }
        }
    } else {
        let lo = pos_q.saturating_sub(win - 1);
        for i in lo..=pos_q {
            out.push(i);
        }
    }
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn v4_indexer_select_from_dots(
    dots_t: &[f32],
    w_idx_row: &[f32],
    stride: usize,
    n_comp: usize,
    ih: usize,
    index_topk: usize,
    offset: usize,
    scores: &mut Vec<f32>,
    ranked: &mut Vec<(usize, f32)>,
    out: &mut Vec<usize>,
) {
    scores.clear();
    scores.resize(n_comp, 0.0);
    for h in 0..ih {
        let wh = w_idx_row[h];
        let row = &dots_t[h * stride..h * stride + n_comp];
        for c in 0..n_comp {
            let d = row[c];
            if d > 0.0 {
                scores[c] += wh * d;
            }
        }
    }
    ranked.clear();
    ranked.extend(scores.iter().copied().enumerate());
    let cmp = |a: &(usize, f32), b: &(usize, f32)| {
        b.1.partial_cmp(&a.1).unwrap_or(Ordering::Equal).then(a.0.cmp(&b.0))
    };
    ranked.select_nth_unstable_by(index_topk, cmp);
    ranked.truncate(index_topk);
    ranked.sort_by(cmp);
    out.reserve(index_topk);
    for &(c, _) in ranked.iter() {
        out.push(offset + c);
    }
}

/// Select the top-`index_topk` compressed blocks for a single query token via the Lightning Indexer
/// (`sum_h relu(q_idx[h] . k_idx[c]) * w_idx[h]`), appending `c + offset` to `out`.
pub(crate) fn v4_select_indexer_topk(
    q_idx_row: &[f32],
    w_idx_row: &[f32],
    k_idx_all: &[f32],
    n_comp: usize,
    ih: usize,
    id: usize,
    index_topk: usize,
    offset: usize,
    out: &mut Vec<usize>,
) {
    if n_comp == 0 {
        return;
    }
    if index_topk == 0 || n_comp <= index_topk {
        out.extend(offset..offset + n_comp);
        return;
    }
    let mut dots = vec![0.0f32; ih * n_comp];
    sgemm(false, true, ih, n_comp, id, 1.0, q_idx_row, &k_idx_all[..n_comp * id], 0.0, &mut dots);
    let mut scores = Vec::with_capacity(n_comp);
    let mut ranked = Vec::with_capacity(n_comp);
    v4_indexer_select_from_dots(&dots, w_idx_row, n_comp, n_comp, ih, index_topk, offset, &mut scores, &mut ranked, out);
}

/// Select top-`index_topk` compressed block indices from precomputed GPU scores
/// (`scores[(t - t_start) * max_comp + c]`) for `t in t_start..sels.len()`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn v4_select_indexer_topk_from_scores(
    scores: &[f32],
    t_start: usize,
    cr: usize,
    max_comp: usize,
    index_topk: usize,
    offset: usize,
    sels: &mut [Vec<usize>],
) {
    let n_tok = sels.len();
    for (t, sel) in sels[..t_start.min(n_tok)].iter_mut().enumerate() {
        sel.extend(offset..offset + (t + 1) / cr);
    }
    if t_start >= n_tok {
        return;
    }
    let cmp = |a: &(usize, f32), b: &(usize, f32)| {
        b.1.partial_cmp(&a.1).unwrap_or(Ordering::Equal).then(a.0.cmp(&b.0))
    };
    let mut ranked: Vec<(usize, f32)> = Vec::with_capacity(max_comp);
    for (lt, sel) in sels[t_start..].iter_mut().enumerate() {
        let t = t_start + lt;
        let avail = ((t + 1) / cr).min(max_comp);
        if avail <= index_topk {
            sel.extend(offset..offset + avail);
            continue;
        }
        let row = &scores[lt * max_comp..lt * max_comp + avail];
        ranked.clear();
        ranked.extend(row.iter().copied().enumerate());
        ranked.select_nth_unstable_by(index_topk, cmp);
        ranked.truncate(index_topk);
        ranked.sort_by(cmp);
        sel.reserve(index_topk);
        for &(c, _) in &ranked {
            sel.push(offset + c);
        }
    }
}

/// Batched Lightning Indexer top-k selection for prefill: appends compressed block indices
/// (`c + offset`) into `sels[t]` for each `t in 0..sels.len()`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn v4_select_indexer_topk_prefill(
    q_idx: &[f32],
    w_idx: &[f32],
    k_idx_all: &[f32],
    cr: usize,
    ih: usize,
    id: usize,
    index_topk: usize,
    offset: usize,
    sels: &mut [Vec<usize>],
) {
    let n_tok = sels.len();
    if cr == 0 || n_tok == 0 {
        return;
    }
    let t_start = if index_topk == 0 {
        n_tok
    } else {
        (index_topk + 1).saturating_mul(cr).saturating_sub(1).min(n_tok)
    };
    for (t, sel) in sels[..t_start].iter_mut().enumerate() {
        let avail = (t + 1) / cr;
        sel.extend(offset..offset + avail);
    }
    if t_start >= n_tok {
        return;
    }
    const CHUNK_T: usize = 64;
    let mut dots = Vec::new();
    let max_threads = std::thread::available_parallelism().map_or(1, |n| n.get());
    let mut ts = t_start;
    while ts < n_tok {
        let te = (ts + CHUNK_T).min(n_tok);
        let ct = te - ts;
        let max_avail = te / cr;
        let rows = ct * ih;
        dots.resize(rows * max_avail, 0.0);
        sgemm(
            false,
            true,
            rows,
            max_avail,
            id,
            1.0,
            &q_idx[ts * ih * id..te * ih * id],
            &k_idx_all[..max_avail * id],
            0.0,
            &mut dots,
        );
        let n_threads = max_threads.min(ct);
        if n_threads <= 1 || ct < 4 {
            let mut scores = Vec::with_capacity(max_avail);
            let mut ranked = Vec::with_capacity(max_avail);
            for (lt, sel) in sels[ts..te].iter_mut().enumerate() {
                let t = ts + lt;
                let avail = (t + 1) / cr;
                v4_indexer_select_from_dots(
                    &dots[lt * ih * max_avail..(lt + 1) * ih * max_avail],
                    &w_idx[t * ih..(t + 1) * ih],
                    max_avail,
                    avail,
                    ih,
                    index_topk,
                    offset,
                    &mut scores,
                    &mut ranked,
                    sel,
                );
            }
        } else {
            let per = (ct + n_threads - 1) / n_threads;
            let dots_ref = dots.as_slice();
            std::thread::scope(|scope| {
                for (bi, slice) in sels[ts..te].chunks_mut(per).enumerate() {
                    let base_lt = bi * per;
                    scope.spawn(move || {
                        let mut scores = Vec::with_capacity(max_avail);
                        let mut ranked = Vec::with_capacity(max_avail);
                        for (k, sel) in slice.iter_mut().enumerate() {
                            let lt = base_lt + k;
                            let t = ts + lt;
                            let avail = (t + 1) / cr;
                            v4_indexer_select_from_dots(
                                &dots_ref[lt * ih * max_avail..(lt + 1) * ih * max_avail],
                                &w_idx[t * ih..(t + 1) * ih],
                                max_avail,
                                avail,
                                ih,
                                index_topk,
                                offset,
                                &mut scores,
                                &mut ranked,
                                sel,
                            );
                        }
                    });
                }
            });
        }
        ts = te;
    }
}

// ----------------------------------------------------------------------------------------------- CSA KV Cache

/// Per-layer sliding-window + compressed KV cache for DeepSeek-V4.
#[derive(Clone, Debug)]
pub struct CsaLayerCache {
    pub compress_ratio: usize,
    /// Circular buffer `[window_size, head_dim]`.
    pub win_kv: Vec<f32>,
    /// Compressed KV vectors `[n_comp, head_dim]`.
    pub compress_kv: Vec<f32>,
    /// Incremental compressor state (when `compress_ratio > 0`).
    pub comp_state: Option<V4CompressorState>,
    /// Compressed indexer KV vectors `[n_comp, index_head_dim]` (when `compress_ratio == 4`).
    pub idx_kv: Vec<f32>,
    /// Incremental indexer compressor state (when `compress_ratio == 4`).
    pub idx_comp_state: Option<V4CompressorState>,
}

/// Compressed single-KV + Lightning Indexer cache for DeepSeek-V4.
#[derive(Clone, Debug)]
pub struct CsaKvCache {
    pub num_layers: usize,
    pub head_dim: usize,
    pub qk_rope_head_dim: usize,
    pub index_head_dim: usize,
    pub window_size: usize,
    pub has_compression: bool,
    pub layers: Vec<CsaLayerCache>,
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
        let mut has_compression = false;
        let layers = (0..cfg.num_hidden_layers)
            .map(|li| {
                let cr = cfg.compress_ratio(li);
                if cr > 0 {
                    has_compression = true;
                }
                CsaLayerCache {
                    compress_ratio: cr,
                    win_kv: vec![0.0; cfg.sliding_window * cfg.head_dim],
                    compress_kv: Vec::new(),
                    comp_state: if cr > 0 { Some(V4CompressorState::new(cr, cfg.head_dim)) } else { None },
                    idx_kv: Vec::new(),
                    idx_comp_state: if cr == 4 { Some(V4CompressorState::new(cr, cfg.index_head_dim)) } else { None },
                }
            })
            .collect();
        Self {
            num_layers: cfg.num_hidden_layers,
            head_dim: cfg.head_dim,
            qk_rope_head_dim: cfg.qk_rope_head_dim,
            index_head_dim: cfg.index_head_dim,
            window_size: cfg.sliding_window,
            has_compression,
            layers,
            seq_len: 0,
            engram_state,
        }
    }

    pub fn entry_dim(&self) -> usize {
        self.head_dim + self.index_head_dim
    }

    pub fn advance(&mut self, n_tok: usize) {
        self.seq_len += n_tok;
    }

    pub fn bytes_bf16(&self) -> usize {
        self.layers
            .iter()
            .map(|l| (l.win_kv.len() + l.compress_kv.len() + l.idx_kv.len()) * 2)
            .sum()
    }
}

// ----------------------------------------------------------------------------------------------- CSA + Lightning Indexer

/// Compressed Sparse Attention (CSA) with Sliding Window, learned KV Compressor,
/// Lightning Indexer (`compress_ratio == 4`), `attn_sink`, and Grouped Low-Rank Output Projection.
#[derive(Clone, Debug)]
pub struct CsaLayer {
    pub hidden_size: usize,
    pub num_heads: usize,
    /// Full head dimension (includes trailing `qk_rope_head_dim`).
    pub head_dim: usize,
    pub qk_rope_head_dim: usize,
    pub q_lora_rank: usize,
    /// Per-group output bottleneck width (total = `o_groups * o_lora_rank`).
    pub o_lora_rank: usize,
    pub o_groups: usize,
    pub sliding_window: usize,
    pub compress_ratio: usize,
    pub index_n_heads: usize,
    pub index_head_dim: usize,
    pub index_topk: usize,
    pub rms_norm_eps: f32,
    pub quant_act_sim: bool,
    pub rope_inv_freq: Vec<f32>,

    /// `[num_heads]`
    pub attn_sink: Vec<f32>,
    /// `[q_lora_rank, hidden_size]`
    pub q_a_proj: Vec<f32>,
    /// `[q_lora_rank]`
    pub q_a_layernorm: Vec<f32>,
    /// `[num_heads * head_dim, q_lora_rank]`
    pub q_b_proj: Vec<f32>,
    /// `[head_dim, hidden_size]`
    pub kv_a_proj: Vec<f32>,
    /// `[head_dim]`
    pub kv_a_layernorm: Vec<f32>,
    /// Grouped low-rank output projection A: `[o_groups * o_lora_rank, (num_heads / o_groups) * head_dim]`
    pub o_a_proj: Vec<f32>,
    /// Low-rank output projection B: `[hidden_size, o_groups * o_lora_rank]`
    pub o_b_proj: Vec<f32>,

    /// Optional KV compressor (when `compress_ratio > 0`).
    pub compressor: Option<V4Compressor>,
    /// Optional Lightning Indexer (when `compress_ratio == 4`).
    pub idx_wq: Option<Vec<f32>>,
    pub idx_weights: Option<Vec<f32>>,
    pub idx_compressor: Option<V4Compressor>,
}

struct CsaSaved {
    x: Vec<f32>,
    q_lat: Vec<f32>,
    q_lat_inv: Vec<f32>,
    q_lat_norm: Vec<f32>,
    q_raw: Vec<f32>,
    q_head_inv: Vec<f32>,
    q_rot: Vec<f32>,
    kv_raw: Vec<f32>,
    kv_inv: Vec<f32>,
    kv_all: Vec<f32>,
    n_comp: usize,
    comp_saved: Option<V4CompressorSaved>,
    selected: Vec<Vec<usize>>,
    attn_probs: Vec<Vec<f32>>,
    o_lat: Vec<f32>,
}

impl CsaLayer {
    pub fn random(cfg: &DeepSeekV4Config, li: usize, rng: &mut Rng) -> Self {
        let h = cfg.hidden_size;
        let nh = cfg.num_attention_heads;
        let hd = cfg.head_dim;
        let hpg = nh / cfg.o_groups;
        let o_in = cfg.o_inner_dim();
        let cr = cfg.compress_ratio(li);
        let scale = 0.08;
        let compressor = if cr > 0 {
            Some(V4Compressor::random(cfg, cr, hd, false, rng))
        } else {
            None
        };
        let (idx_wq, idx_weights, idx_compressor) = if cr == 4 {
            (
                Some(rand_weight(rng, cfg.index_n_heads * cfg.index_head_dim * cfg.q_lora_rank, scale)),
                Some(rand_weight(rng, cfg.index_n_heads * h, scale)),
                Some(V4Compressor::random(cfg, cr, cfg.index_head_dim, true, rng)),
            )
        } else {
            (None, None, None)
        };
        Self {
            hidden_size: h,
            num_heads: nh,
            head_dim: hd,
            qk_rope_head_dim: cfg.qk_rope_head_dim,
            q_lora_rank: cfg.q_lora_rank,
            o_lora_rank: cfg.o_lora_rank,
            o_groups: cfg.o_groups,
            sliding_window: cfg.sliding_window,
            compress_ratio: cr,
            index_n_heads: cfg.index_n_heads,
            index_head_dim: cfg.index_head_dim,
            index_topk: cfg.index_topk,
            rms_norm_eps: cfg.rms_norm_eps,
            quant_act_sim: cfg.quant_act_sim,
            rope_inv_freq: v4_rope_inv_freq_layer(cfg, li),
            attn_sink: vec![0.0; nh],
            q_a_proj: rand_weight(rng, cfg.q_lora_rank * h, scale),
            q_a_layernorm: vec![1.0; cfg.q_lora_rank],
            q_b_proj: rand_weight(rng, nh * hd * cfg.q_lora_rank, scale),
            kv_a_proj: rand_weight(rng, hd * h, scale),
            kv_a_layernorm: vec![1.0; hd],
            o_a_proj: rand_weight(rng, o_in * hpg * hd, scale),
            o_b_proj: rand_weight(rng, h * o_in, scale),
            compressor,
            idx_wq,
            idx_weights,
            idx_compressor,
        }
    }

    pub fn qk_head_dim(&self) -> usize {
        self.head_dim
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
        mut cache: Option<(&mut CsaKvCache, usize)>,
        lora: Option<&CsaLoraLayer>,
        lora_scale: f32,
        save: bool,
    ) -> (Vec<f32>, Option<CsaSaved>) {
        let h = self.hidden_size;
        let nh = self.num_heads;
        let hd = self.head_dim;
        let rd = self.qk_rope_head_dim;
        let nope = hd - rd;
        let qr = self.q_lora_rank;
        let win = self.sliding_window;
        let start_pos = cache.as_ref().map_or(0, |(c, _)| c.seq_len);
        let is_decode = start_pos > 0;
        let qsim = self.quant_act_sim && !save;

        // 1. Q: wq_a -> q_norm -> wq_b -> per-head weightless RMSNorm -> interleaved RoPE on last rd
        let q_lat = linear_lora_fwd(x, &self.q_a_proj, lora.and_then(|l| l.q_a.as_ref()), lora_scale, n_tok, qr, h);
        let mut q_lat_norm = vec![0.0f32; n_tok * qr];
        let mut q_lat_inv = vec![0.0f32; n_tok];
        rmsnorm_rows(&q_lat, &self.q_a_layernorm, n_tok, qr, self.rms_norm_eps, &mut q_lat_norm, &mut q_lat_inv);
        let q_raw = linear_lora_fwd(
            &q_lat_norm,
            &self.q_b_proj,
            lora.and_then(|l| l.q_b.as_ref()),
            lora_scale,
            n_tok,
            nh * hd,
            qr,
        );
        let ones_hd = vec![1.0f32; hd];
        let mut q_rot = vec![0.0f32; n_tok * nh * hd];
        let mut q_head_inv = vec![0.0f32; n_tok * nh];
        rmsnorm_rows(&q_raw, &ones_hd, n_tok * nh, hd, self.rms_norm_eps, &mut q_rot, &mut q_head_inv);

        let mut cos = vec![0.0f32; rd / 2];
        let mut sin = vec![0.0f32; rd / 2];
        for t in 0..n_tok {
            rope_cs(&self.rope_inv_freq, start_pos + t, &mut cos, &mut sin);
            for head in 0..nh {
                let row = &mut q_rot[(t * nh + head) * hd..(t * nh + head + 1) * hd];
                rope_apply_interleaved(&mut row[nope..], &cos, &sin);
            }
        }

        // 2. Window KV: wkv -> kv_norm (over all head_dim) -> interleaved RoPE on last rd -> FP8 QAT sim on nope
        let kv_raw = linear_lora_fwd(x, &self.kv_a_proj, lora.and_then(|l| l.kv_a.as_ref()), lora_scale, n_tok, hd, h);
        let mut kv_new = vec![0.0f32; n_tok * hd];
        let mut kv_inv = vec![0.0f32; n_tok];
        rmsnorm_rows(&kv_raw, &self.kv_a_layernorm, n_tok, hd, self.rms_norm_eps, &mut kv_new, &mut kv_inv);
        for t in 0..n_tok {
            rope_cs(&self.rope_inv_freq, start_pos + t, &mut cos, &mut sin);
            rope_apply_interleaved(&mut kv_new[t * hd + nope..(t + 1) * hd], &cos, &sin);
            if qsim && nope % 64 == 0 {
                fake_quant_fp8_e4m3_ue8m0(&mut kv_new[t * hd..t * hd + nope], 64);
            }
        }

        // 3. Compressor & Indexer + KV cache update
        let mut comp_saved = None;
        let (kv_all, n_comp, offset, selected_all) = if !is_decode {
            let (kv_comp, nc) = if let Some(ref comp) = self.compressor {
                let st = cache.as_mut().and_then(|(c, li)| c.layers[*li].comp_state.as_mut());
                let (kc, nc, cs) = comp.forward_prefill(x, n_tok, &self.rope_inv_freq, qsim, st, save);
                comp_saved = cs;
                (kc, nc)
            } else {
                (Vec::new(), 0)
            };

            let (q_idx, w_idx, k_idx_all) = if let (Some(wq), Some(wp), Some(icomp)) =
                (&self.idx_wq, &self.idx_weights, &self.idx_compressor)
            {
                let ih = self.index_n_heads;
                let id = self.index_head_dim;
                let mut qi = vec![0.0f32; n_tok * ih * id];
                linear_fwd(&q_lat_norm, wq, n_tok, ih * id, qr, &mut qi);
                for t in 0..n_tok {
                    rope_cs(&self.rope_inv_freq, t, &mut cos, &mut sin);
                    for head in 0..ih {
                        let row = &mut qi[(t * ih + head) * id..(t * ih + head + 1) * id];
                        rope_apply_interleaved(&mut row[id - rd..], &cos, &sin);
                        hadamard_transform(row);
                    }
                }
                if qsim && id % 32 == 0 {
                    fake_quant_fp4_e2m1_ue8m0(&mut qi);
                }
                let ist = cache.as_mut().and_then(|(c, li)| c.layers[*li].idx_comp_state.as_mut());
                let (ki, _, _) = icomp.forward_prefill(x, n_tok, &self.rope_inv_freq, qsim, ist, false);
                let mut wi = vec![0.0f32; n_tok * ih];
                linear_fwd(x, wp, n_tok, ih, h, &mut wi);
                let wscale = (id as f32).sqrt().recip() * (ih as f32).sqrt().recip();
                for v in &mut wi {
                    *v *= wscale;
                }
                (Some(qi), Some(wi), ki)
            } else {
                (None, None, Vec::new())
            };

            if let Some((ref mut c, li)) = cache {
                let lc = &mut c.layers[li];
                let start_keep = n_tok.saturating_sub(win);
                for t in start_keep..n_tok {
                    let slot = t % win;
                    lc.win_kv[slot * hd..(slot + 1) * hd].copy_from_slice(&kv_new[t * hd..(t + 1) * hd]);
                }
                lc.compress_kv = kv_comp.clone();
                if self.idx_compressor.is_some() {
                    lc.idx_kv = k_idx_all.clone();
                }
            }

            let off = n_tok;
            let mut kv_cat = kv_new;
            kv_cat.extend_from_slice(&kv_comp);

            let mut sels = Vec::with_capacity(n_tok);
            for t in 0..n_tok {
                let mut sel = Vec::new();
                v4_build_window_indices(win, t, false, &mut sel);
                if self.compress_ratio > 0 && (q_idx.is_none() || w_idx.is_none()) {
                    let avail = (t + 1) / self.compress_ratio;
                    sel.extend(off..off + avail);
                }
                sels.push(sel);
            }
            if self.compress_ratio > 0 {
                if let (Some(qi), Some(wi)) = (&q_idx, &w_idx) {
                    v4_select_indexer_topk_prefill(
                        qi,
                        wi,
                        &k_idx_all,
                        self.compress_ratio,
                        self.index_n_heads,
                        self.index_head_dim,
                        self.index_topk,
                        off,
                        &mut sels,
                    );
                }
            }
            (kv_cat, nc, off, sels)
        } else {
            debug_assert_eq!(n_tok, 1, "decode path expects 1 token at a time");
            let pos = start_pos;
            let (c, li) = cache.expect("start_pos > 0 requires CsaKvCache");
            let lc = &mut c.layers[li];
            let slot = pos % win;
            lc.win_kv[slot * hd..(slot + 1) * hd].copy_from_slice(&kv_new[..hd]);
            if let Some(ref comp) = self.compressor {
                if let Some(new_c) = comp.forward_step(x, pos, &self.rope_inv_freq, qsim, lc.comp_state.as_mut().unwrap()) {
                    lc.compress_kv.extend_from_slice(&new_c);
                }
            }
            let avail = if self.compress_ratio > 0 { (pos + 1) / self.compress_ratio } else { 0 };
            let mut sel = Vec::new();
            v4_build_window_indices(win, pos, true, &mut sel);
            let off = win;
            if self.compress_ratio > 0 {
                if let (Some(wq), Some(wp), Some(icomp)) =
                    (&self.idx_wq, &self.idx_weights, &self.idx_compressor)
                {
                    let ih = self.index_n_heads;
                    let id = self.index_head_dim;
                    if let Some(new_ic) = icomp.forward_step(x, pos, &self.rope_inv_freq, qsim, lc.idx_comp_state.as_mut().unwrap()) {
                        lc.idx_kv.extend_from_slice(&new_ic);
                    }
                    let mut qi = vec![0.0f32; ih * id];
                    linear_fwd(&q_lat_norm, wq, 1, ih * id, qr, &mut qi);
                    rope_cs(&self.rope_inv_freq, pos, &mut cos, &mut sin);
                    for head in 0..ih {
                        let row = &mut qi[head * id..(head + 1) * id];
                        rope_apply_interleaved(&mut row[id - rd..], &cos, &sin);
                        hadamard_transform(row);
                    }
                    if qsim && id % 32 == 0 {
                        fake_quant_fp4_e2m1_ue8m0(&mut qi);
                    }
                    let mut wi = vec![0.0f32; ih];
                    linear_fwd(x, wp, 1, ih, h, &mut wi);
                    let wscale = (id as f32).sqrt().recip() * (ih as f32).sqrt().recip();
                    for v in &mut wi {
                        *v *= wscale;
                    }
                    v4_select_indexer_topk(&qi, &wi, &lc.idx_kv, avail, ih, id, self.index_topk, off, &mut sel);
                } else {
                    for c_idx in 0..avail {
                        sel.push(off + c_idx);
                    }
                }
            }
            let mut kv_cat = lc.win_kv.clone();
            kv_cat.extend_from_slice(&lc.compress_kv[..avail * hd]);
            (kv_cat, avail, off, vec![sel])
        };
        let _ = offset;

        // 4. Sparse attention over full 512-dim KV (with attn_sink) + inverse RoPE on output trailing rd
        let attn_scale = 1.0 / (hd as f32).sqrt();
        let mut ctx = vec![0.0f32; n_tok * nh * hd];
        let mut probs_all: Vec<Vec<f32>> = if save { Vec::with_capacity(n_tok * nh) } else { Vec::new() };

        for t in 0..n_tok {
            let sel = &selected_all[t];
            let m_sel = sel.len();
            rope_cs(&self.rope_inv_freq, start_pos + t, &mut cos, &mut sin);
            for head in 0..nh {
                let qh = &q_rot[(t * nh + head) * hd..(t * nh + head + 1) * hd];
                let mut scores = vec![0.0f32; m_sel];
                let mut max_s = f32::NEG_INFINITY;
                for (idx, &s) in sel.iter().enumerate() {
                    let ks = &kv_all[s * hd..(s + 1) * hd];
                    let mut dot = 0.0f32;
                    for d in 0..hd {
                        dot += qh[d] * ks[d];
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
                sum_e += (self.attn_sink[head] - max_s).exp();
                let inv_e = 1.0 / sum_e;
                for sc in &mut scores {
                    *sc *= inv_e;
                }
                let out_h = &mut ctx[(t * nh + head) * hd..(t * nh + head + 1) * hd];
                for (idx, &s) in sel.iter().enumerate() {
                    let p = scores[idx];
                    let vs = &kv_all[s * hd..(s + 1) * hd];
                    for d in 0..hd {
                        out_h[d] += p * vs[d];
                    }
                }
                // Inverse RoPE on output trailing rope dims
                rope_apply_interleaved_bwd(&mut out_h[nope..], &cos, &sin);
                if save {
                    probs_all.push(scores);
                }
            }
        }

        // 5. Grouped low-rank output projection: ctx [T, g, hpg*hd] -> o_lat [T, g*o_lora_rank] -> out [T, H]
        let g = self.o_groups;
        let hpg = nh / g;
        let g_in = hpg * hd;
        let g_rank = self.o_lora_rank;
        let o_in = g * g_rank;
        let mut o_lat = vec![0.0f32; n_tok * o_in];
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
                o_lat[t * o_in + grp * g_rank..t * o_in + (grp + 1) * g_rank]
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
            o_in,
        );

        let saved = if save {
            Some(CsaSaved {
                x: x.to_vec(),
                q_lat,
                q_lat_inv,
                q_lat_norm,
                q_raw,
                q_head_inv,
                q_rot,
                kv_raw,
                kv_inv,
                kv_all,
                n_comp,
                comp_saved,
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
        let nope = hd - rd;
        let qr = self.q_lora_rank;
        let g = self.o_groups;
        let hpg = nh / g;
        let g_in = hpg * hd;
        let g_rank = self.o_lora_rank;
        let o_in = g * g_rank;

        // 1. o_b_proj backward
        let mut do_lat = vec![0.0f32; n_tok * o_in];
        linear_lora_bwd(
            &saved.o_lat,
            &self.o_b_proj,
            lora.and_then(|l| l.o_b.as_ref()),
            grads.as_mut().and_then(|g| g.o_b.as_mut()),
            lora_scale,
            dout,
            n_tok,
            h,
            o_in,
            &mut do_lat,
        );

        // 2. Grouped o_a_proj backward + transpose of inverse RoPE (= forward RoPE)
        let mut dctx = vec![0.0f32; n_tok * nh * hd];
        for grp in 0..g {
            let mut dy_grp = vec![0.0f32; n_tok * g_rank];
            for t in 0..n_tok {
                dy_grp[t * g_rank..(t + 1) * g_rank]
                    .copy_from_slice(&do_lat[t * o_in + grp * g_rank..t * o_in + (grp + 1) * g_rank]);
            }
            let w_grp = &self.o_a_proj[grp * g_rank * g_in..(grp + 1) * g_rank * g_in];
            let mut dx_grp = vec![0.0f32; n_tok * g_in];
            sgemm(false, false, n_tok, g_in, g_rank, 1.0, &dy_grp, w_grp, 0.0, &mut dx_grp);
            for t in 0..n_tok {
                dctx[t * nh * hd + grp * g_in..t * nh * hd + (grp + 1) * g_in]
                    .copy_from_slice(&dx_grp[t * g_in..(t + 1) * g_in]);
            }
        }
        let mut cos = vec![0.0f32; rd / 2];
        let mut sin = vec![0.0f32; rd / 2];
        for t in 0..n_tok {
            rope_cs(&self.rope_inv_freq, t, &mut cos, &mut sin);
            for head in 0..nh {
                let row = &mut dctx[(t * nh + head) * hd..(t * nh + head + 1) * hd];
                rope_apply_interleaved(&mut row[nope..], &cos, &sin);
            }
        }

        // 3. Attention backward over selected positions (note probs already include attn_sink in denom)
        let attn_scale = 1.0 / (hd as f32).sqrt();
        let mut dq_rot = vec![0.0f32; n_tok * nh * hd];
        let mut dkv_all = vec![0.0f32; (n_tok + saved.n_comp) * hd];

        for t in 0..n_tok {
            let sel = &saved.selected[t];
            let m_sel = sel.len();
            for head in 0..nh {
                let probs = &saved.attn_probs[t * nh + head];
                let dctx_h = &dctx[(t * nh + head) * hd..(t * nh + head + 1) * hd];
                let mut dprobs = vec![0.0f32; m_sel];
                let mut dot_pd = 0.0f32;
                for (idx, &s) in sel.iter().enumerate() {
                    let kv_s = &saved.kv_all[s * hd..(s + 1) * hd];
                    let p = probs[idx];
                    let mut dp = 0.0f32;
                    for d in 0..hd {
                        dp += dctx_h[d] * kv_s[d];
                        dkv_all[s * hd + d] += p * dctx_h[d];
                    }
                    dprobs[idx] = dp;
                    dot_pd += p * dp;
                }
                let qh = &saved.q_rot[(t * nh + head) * hd..(t * nh + head + 1) * hd];
                let dqh = &mut dq_rot[(t * nh + head) * hd..(t * nh + head + 1) * hd];
                for (idx, &s) in sel.iter().enumerate() {
                    let ds = probs[idx] * (dprobs[idx] - dot_pd) * attn_scale;
                    let kv_s = &saved.kv_all[s * hd..(s + 1) * hd];
                    for d in 0..hd {
                        dqh[d] += ds * kv_s[d];
                        dkv_all[s * hd + d] += ds * qh[d];
                    }
                }
            }
        }

        // 4. Compressor backward (for compressed KV slice)
        if let (Some(comp), Some(cs)) = (&self.compressor, &saved.comp_saved) {
            comp.backward(cs, &dkv_all[n_tok * hd..], &self.rope_inv_freq, dx);
        }

        // 5. Window KV backward: RoPE bwd -> kv_norm bwd -> wkv bwd
        for t in 0..n_tok {
            rope_cs(&self.rope_inv_freq, t, &mut cos, &mut sin);
            rope_apply_interleaved_bwd(&mut dkv_all[t * hd + nope..(t + 1) * hd], &cos, &sin);
        }
        let mut dkv_raw = vec![0.0f32; n_tok * hd];
        rmsnorm_rows_bwd(&saved.kv_raw, &self.kv_a_layernorm, &saved.kv_inv, &dkv_all[..n_tok * hd], n_tok, hd, &mut dkv_raw);
        linear_lora_bwd(
            &saved.x,
            &self.kv_a_proj,
            lora.and_then(|l| l.kv_a.as_ref()),
            grads.as_mut().and_then(|g| g.kv_a.as_mut()),
            lora_scale,
            &dkv_raw,
            n_tok,
            hd,
            h,
            dx,
        );

        // 6. Q backward: RoPE bwd -> per-head weightless RMSNorm bwd -> wq_b -> q_norm -> wq_a
        for t in 0..n_tok {
            rope_cs(&self.rope_inv_freq, t, &mut cos, &mut sin);
            for head in 0..nh {
                let row = &mut dq_rot[(t * nh + head) * hd..(t * nh + head + 1) * hd];
                rope_apply_interleaved_bwd(&mut row[nope..], &cos, &sin);
            }
        }
        let ones_hd = vec![1.0f32; hd];
        let mut dq_raw = vec![0.0f32; n_tok * nh * hd];
        rmsnorm_rows_bwd(&saved.q_raw, &ones_hd, &saved.q_head_inv, &dq_rot, n_tok * nh, hd, &mut dq_raw);
        let mut dq_lat_norm = vec![0.0f32; n_tok * qr];
        linear_lora_bwd(
            &saved.q_lat_norm,
            &self.q_b_proj,
            lora.and_then(|l| l.q_b.as_ref()),
            grads.as_mut().and_then(|g| g.q_b.as_mut()),
            lora_scale,
            &dq_raw,
            n_tok,
            nh * hd,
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
        self.forward_clamped(x, n_tok, 0.0)
    }

    pub fn forward_clamped(&self, x: &[f32], n_tok: usize, swiglu_limit: f32) -> Vec<f32> {
        let (h, im) = (self.hidden_size, self.intermediate_size);
        let mut g = vec![0.0f32; n_tok * im];
        let mut u = vec![0.0f32; n_tok * im];
        linear_fwd(x, &self.gate_proj, n_tok, im, h, &mut g);
        linear_fwd(x, &self.up_proj, n_tok, im, h, &mut u);
        if swiglu_limit > 0.0 {
            for i in 0..n_tok * im {
                let gv = g[i].min(swiglu_limit);
                let uv = u[i].clamp(-swiglu_limit, swiglu_limit);
                g[i] = silu(gv) * uv;
            }
        } else {
            for i in 0..n_tok * im {
                g[i] = silu(g[i]) * u[i];
            }
        }
        let mut out = vec![0.0f32; n_tok * h];
        linear_fwd(&g, &self.down_proj, n_tok, h, im, &mut out);
        out
    }

    pub fn backward_clamped(&self, x: &[f32], dout: &[f32], n_tok: usize, swiglu_limit: f32, dx: &mut [f32]) {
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
            let (gv, g_ok) = if swiglu_limit > 0.0 { (g[i].min(swiglu_limit), g[i] <= swiglu_limit) } else { (g[i], true) };
            let (uv, u_ok) = if swiglu_limit > 0.0 {
                (u[i].clamp(-swiglu_limit, swiglu_limit), u[i] >= -swiglu_limit && u[i] <= swiglu_limit)
            } else {
                (u[i], true)
            };
            let s = sigmoid(gv);
            let si = gv * s;
            let dsi = s * (1.0 + gv * (1.0 - s));
            du[i] = if u_ok { dact[i] * si } else { 0.0 };
            dg[i] = if g_ok { dact[i] * uv * dsi } else { 0.0 };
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
    pub swiglu_limit: f32,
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
            swiglu_limit: cfg.swiglu_limit,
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
            shared.forward_clamped(x, n_tok, self.swiglu_limit)
        } else {
            vec![0.0f32; n_tok * h]
        };

        for t in 0..n_tok {
            let xt = &x[t * h..(t + 1) * h];
            let ot = &mut out[t * h..(t + 1) * h];
            for j in 0..k {
                let eid = route.indices[t * k + j];
                let w = route.weights[t * k + j];
                let y = self.experts[eid].forward_clamped(xt, 1, self.swiglu_limit);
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
            shared.backward_clamped(x, dout, n_tok, self.swiglu_limit, dx);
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
                let y = self.experts[eid].forward_clamped(xt, 1, self.swiglu_limit);
                let mut d = 0.0f32;
                for i in 0..h {
                    d += dot_t[i] * y[i];
                    scaled_dout[i] = dot_t[i] * w;
                }
                dw[j] = d;
                self.experts[eid].backward_clamped(xt, &scaled_dout, 1, self.swiglu_limit, dxt);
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
    /// Learned final-head stream collapse (`ParallelHead::hc_head`).
    pub hc_head: HcHead,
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

pub(crate) fn v4_pick_name(st: &StCollection, cands: &[String]) -> Result<String, String> {
    for c in cands {
        if st.has(c) {
            return Ok(c.clone());
        }
    }
    Err(format!("deepseek_v4 checkpoint missing tensor (tried: {})", cands.join(", ")))
}

pub(crate) fn load_hc_from_st(st: &StCollection, li: usize, kind: &str, cfg: &DeepSeekV4Config) -> Result<HyperConnection, String> {
    let pdim = HyperConnection::param_dim(cfg.hc_mult);
    let hc_dim = cfg.hc_mult * cfg.hidden_size;
    let base_name = v4_pick_name(st, &[
        format!("layers.{li}.hc_{kind}_base"),
        format!("model.layers.{li}.hc_{kind}_base"),
        format!("model.layers.{li}.{kind}_hc.base"),
    ])?;
    let fn_name = v4_pick_name(st, &[
        format!("layers.{li}.hc_{kind}_fn"),
        format!("model.layers.{li}.hc_{kind}_fn"),
        format!("model.layers.{li}.{kind}_hc.fn"),
    ])?;
    let scale_name = v4_pick_name(st, &[
        format!("layers.{li}.hc_{kind}_scale"),
        format!("model.layers.{li}.hc_{kind}_scale"),
        format!("model.layers.{li}.{kind}_hc.scale"),
    ])?;
    let base = load_st_f32(st, &base_name, &[pdim])?;
    let fn_weight = load_st_f32(st, &fn_name, &[pdim, hc_dim])?;
    let scale_v = load_st_f32(st, &scale_name, &[3])?;
    Ok(HyperConnection {
        hc_mult: cfg.hc_mult,
        hidden_size: cfg.hidden_size,
        norm_eps: cfg.rms_norm_eps,
        hc_eps: cfg.hc_eps,
        hc_sinkhorn_iters: cfg.hc_sinkhorn_iters,
        base,
        fn_weight,
        scale: [scale_v[0], scale_v[1], scale_v[2]],
    })
}

pub(crate) fn load_compressor_from_st(
    st: &StCollection,
    prefix: &str,
    alt_prefix: &str,
    cfg: &DeepSeekV4Config,
    compress_ratio: usize,
    head_dim: usize,
    rotate: bool,
) -> Result<V4Compressor, String> {
    let overlap = compress_ratio == 4;
    let coff = if overlap { 2 } else { 1 };
    let out_d = coff * head_dim;
    let ape_n = v4_pick_name(st, &[format!("{prefix}.ape"), format!("{alt_prefix}.ape")])?;
    let wkv_n = v4_pick_name(st, &[format!("{prefix}.wkv.weight"), format!("{alt_prefix}.wkv.weight")])?;
    let wgate_n = v4_pick_name(st, &[format!("{prefix}.wgate.weight"), format!("{alt_prefix}.wgate.weight")])?;
    let norm_n = v4_pick_name(st, &[format!("{prefix}.norm.weight"), format!("{alt_prefix}.norm.weight")])?;
    Ok(V4Compressor {
        dim: cfg.hidden_size,
        head_dim,
        rope_head_dim: cfg.qk_rope_head_dim,
        compress_ratio,
        overlap,
        rotate,
        norm_eps: cfg.rms_norm_eps,
        ape: load_st_f32(st, &ape_n, &[compress_ratio, out_d])?,
        wkv: st.read_f32_linear(&wkv_n, out_d, cfg.hidden_size)?,
        wgate: st.read_f32_linear(&wgate_n, out_d, cfg.hidden_size)?,
        norm: load_st_f32(st, &norm_n, &[head_dim])?,
    })
}

pub(crate) fn load_hc_head_from_st(st: &StCollection, cfg: &DeepSeekV4Config) -> Result<HcHead, String> {
    let m = cfg.hc_mult;
    let hc_dim = m * cfg.hidden_size;
    let fn_n = v4_pick_name(st, &["hc_head_fn".into(), "model.hc_head_fn".into()])?;
    let base_n = v4_pick_name(st, &["hc_head_base".into(), "model.hc_head_base".into()])?;
    let scale_n = v4_pick_name(st, &["hc_head_scale".into(), "model.hc_head_scale".into()])?;
    let scale_v = load_st_f32(st, &scale_n, &[1])?;
    Ok(HcHead {
        hc_mult: m,
        hidden_size: cfg.hidden_size,
        norm_eps: cfg.rms_norm_eps,
        hc_eps: cfg.hc_eps,
        fn_weight: load_st_f32(st, &fn_n, &[m, hc_dim])?,
        base: load_st_f32(st, &base_n, &[m])?,
        scale: scale_v[0],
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
                self_attn: CsaLayer::random(&cfg, li, &mut rng),
                ffn_hc: HyperConnection::random(&cfg, &mut rng),
                post_attention_layernorm: vec![1.0; h],
                mlp: DeepSeekV4MoeLayer::random(&cfg, cfg.is_hash_layer(li), &mut rng),
            })
            .collect();
        let norm = vec![1.0; h];
        let hc_head = HcHead::random(&cfg, &mut rng);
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
            hc_head,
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
        let qr = self.cfg.q_lora_rank;
        let hpg = nh / self.cfg.o_groups;
        let o_in = self.cfg.o_inner_dim();
        let m = self.cfg.hc_mult;
        let hc_dim = m * h;
        let pdim = HyperConnection::param_dim(m);

        enum Payload<'a> {
            Float(&'a [f32], Dtype),
            I64(&'a [i64]),
        }

        let mut plan: Vec<(String, Dtype, Vec<usize>)> = Vec::new();
        let mut payloads: Vec<(String, Payload)> = Vec::new();
        let hc_head_scale_arr = [self.hc_head.scale];

        macro_rules! add_f {
            ($name:expr, $shape:expr, $data:expr, $dt:expr) => {{
                let n: String = $name;
                plan.push((n.clone(), $dt, $shape));
                payloads.push((n, Payload::Float($data, $dt)));
            }};
        }

        add_f!("embed.weight".into(), vec![self.cfg.vocab_size, h], &self.embed_tokens, dtype);
        for (li, layer) in self.layers.iter().enumerate() {
            let p = format!("layers.{li}");
            add_f!(format!("{p}.hc_attn_base"), vec![pdim], &layer.attn_hc.base, Dtype::F32);
            add_f!(format!("{p}.hc_attn_fn"), vec![pdim, hc_dim], &layer.attn_hc.fn_weight, Dtype::F32);
            add_f!(format!("{p}.hc_attn_scale"), vec![3], &layer.attn_hc.scale, Dtype::F32);
            add_f!(format!("{p}.attn_norm.weight"), vec![h], &layer.input_layernorm, Dtype::F32);

            let a = &layer.self_attn;
            add_f!(format!("{p}.attn.attn_sink"), vec![nh], &a.attn_sink, Dtype::F32);
            add_f!(format!("{p}.attn.wq_a.weight"), vec![qr, h], &a.q_a_proj, dtype);
            add_f!(format!("{p}.attn.q_norm.weight"), vec![qr], &a.q_a_layernorm, Dtype::F32);
            add_f!(format!("{p}.attn.wq_b.weight"), vec![nh * hd, qr], &a.q_b_proj, dtype);
            add_f!(format!("{p}.attn.wkv.weight"), vec![hd, h], &a.kv_a_proj, dtype);
            add_f!(format!("{p}.attn.kv_norm.weight"), vec![hd], &a.kv_a_layernorm, Dtype::F32);
            add_f!(format!("{p}.attn.wo_a.weight"), vec![o_in, hpg * hd], &a.o_a_proj, dtype);
            add_f!(format!("{p}.attn.wo_b.weight"), vec![h, o_in], &a.o_b_proj, dtype);
            if let Some(ref comp) = a.compressor {
                let cd = comp.coff() * comp.head_dim;
                add_f!(format!("{p}.attn.compressor.ape"), vec![comp.compress_ratio, cd], &comp.ape, Dtype::F32);
                add_f!(format!("{p}.attn.compressor.wkv.weight"), vec![cd, h], &comp.wkv, dtype);
                add_f!(format!("{p}.attn.compressor.wgate.weight"), vec![cd, h], &comp.wgate, dtype);
                add_f!(format!("{p}.attn.compressor.norm.weight"), vec![comp.head_dim], &comp.norm, Dtype::F32);
            }
            if let (Some(wq), Some(wp), Some(icomp)) = (&a.idx_wq, &a.idx_weights, &a.idx_compressor) {
                let cd = icomp.coff() * icomp.head_dim;
                add_f!(format!("{p}.attn.indexer.wq_b.weight"), vec![self.cfg.index_n_heads * self.cfg.index_head_dim, qr], wq, dtype);
                add_f!(format!("{p}.attn.indexer.weights_proj.weight"), vec![self.cfg.index_n_heads, h], wp, dtype);
                add_f!(format!("{p}.attn.indexer.compressor.ape"), vec![icomp.compress_ratio, cd], &icomp.ape, Dtype::F32);
                add_f!(format!("{p}.attn.indexer.compressor.wkv.weight"), vec![cd, h], &icomp.wkv, dtype);
                add_f!(format!("{p}.attn.indexer.compressor.wgate.weight"), vec![cd, h], &icomp.wgate, dtype);
                add_f!(format!("{p}.attn.indexer.compressor.norm.weight"), vec![icomp.head_dim], &icomp.norm, Dtype::F32);
            }

            add_f!(format!("{p}.hc_ffn_base"), vec![pdim], &layer.ffn_hc.base, Dtype::F32);
            add_f!(format!("{p}.hc_ffn_fn"), vec![pdim, hc_dim], &layer.ffn_hc.fn_weight, Dtype::F32);
            add_f!(format!("{p}.hc_ffn_scale"), vec![3], &layer.ffn_hc.scale, Dtype::F32);
            add_f!(format!("{p}.ffn_norm.weight"), vec![h], &layer.post_attention_layernorm, Dtype::F32);

            let ml = &layer.mlp;
            add_f!(format!("{p}.ffn.gate.weight"), vec![self.cfg.n_routed_experts, h], &ml.gate_weight, dtype);
            if let Some(ref tbl) = ml.tid2eid {
                let n = format!("{p}.ffn.gate.tid2eid");
                plan.push((n.clone(), Dtype::I64, vec![self.cfg.vocab_size, self.cfg.num_experts_per_tok]));
                payloads.push((n, Payload::I64(tbl)));
            } else {
                add_f!(format!("{p}.ffn.gate.bias"), vec![self.cfg.n_routed_experts], &ml.e_score_correction_bias, Dtype::F32);
            }
            if let Some(ref sh) = ml.shared_experts {
                let sim = sh.intermediate_size;
                add_f!(format!("{p}.ffn.shared_experts.w1.weight"), vec![sim, h], &sh.gate_proj, dtype);
                add_f!(format!("{p}.ffn.shared_experts.w3.weight"), vec![sim, h], &sh.up_proj, dtype);
                add_f!(format!("{p}.ffn.shared_experts.w2.weight"), vec![h, sim], &sh.down_proj, dtype);
            }
            for (ei, ex) in ml.experts.iter().enumerate() {
                let im = ex.intermediate_size;
                add_f!(format!("{p}.ffn.experts.{ei}.w1.weight"), vec![im, h], &ex.gate_proj, dtype);
                add_f!(format!("{p}.ffn.experts.{ei}.w3.weight"), vec![im, h], &ex.up_proj, dtype);
                add_f!(format!("{p}.ffn.experts.{ei}.w2.weight"), vec![h, im], &ex.down_proj, dtype);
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
        add_f!("norm.weight".into(), vec![h], &self.norm, Dtype::F32);
        add_f!("hc_head_fn".into(), vec![m, hc_dim], &self.hc_head.fn_weight, Dtype::F32);
        add_f!("hc_head_base".into(), vec![m], &self.hc_head.base, Dtype::F32);
        add_f!("hc_head_scale".into(), vec![1], &hc_head_scale_arr, Dtype::F32);
        if !self.cfg.tie_word_embeddings {
            add_f!("head.weight".into(), vec![self.cfg.vocab_size, h], &self.lm_head, dtype);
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
        let qr = cfg.q_lora_rank;
        let hpg = nh / cfg.o_groups;
        let o_in = cfg.o_inner_dim();

        let emb_n = v4_pick_name(&st, &["embed.weight".into(), "model.embed_tokens.weight".into()])?;
        let embed_tokens = load_st_f32(&st, &emb_n, &[cfg.vocab_size, h])?;
        let norm_n = v4_pick_name(&st, &["norm.weight".into(), "model.norm.weight".into()])?;
        let norm = load_st_f32(&st, &norm_n, &[h])?;
        let hc_head = load_hc_head_from_st(&st, &cfg)?;
        let lm_head = if let Ok(hn) = v4_pick_name(&st, &["head.weight".into(), "lm_head.weight".into()]) {
            load_st_f32(&st, &hn, &[cfg.vocab_size, h])?
        } else if cfg.tie_word_embeddings {
            embed_tokens.clone()
        } else {
            return Err("deepseek_v4 checkpoint missing head.weight / lm_head.weight and tie_word_embeddings=false".into());
        };

        let mut layers = Vec::with_capacity(cfg.num_hidden_layers);
        for li in 0..cfg.num_hidden_layers {
            let p = format!("layers.{li}");
            let mp = format!("model.layers.{li}");
            let attn_hc = load_hc_from_st(&st, li, "attn", &cfg)?;
            let in_norm_n = v4_pick_name(&st, &[format!("{p}.attn_norm.weight"), format!("{mp}.input_layernorm.weight")])?;
            let input_layernorm = load_st_f32(&st, &in_norm_n, &[h])?;

            let sink_n = v4_pick_name(&st, &[format!("{p}.attn.attn_sink"), format!("{mp}.self_attn.attn_sink")])?;
            let wqa_n = v4_pick_name(&st, &[format!("{p}.attn.wq_a.weight"), format!("{mp}.self_attn.q_a_proj.weight")])?;
            let qn_n = v4_pick_name(&st, &[format!("{p}.attn.q_norm.weight"), format!("{mp}.self_attn.q_a_layernorm.weight")])?;
            let wqb_n = v4_pick_name(&st, &[format!("{p}.attn.wq_b.weight"), format!("{mp}.self_attn.q_b_proj.weight")])?;
            let wkv_n = v4_pick_name(&st, &[format!("{p}.attn.wkv.weight"), format!("{mp}.self_attn.kv_a_proj.weight")])?;
            let kvn_n = v4_pick_name(&st, &[format!("{p}.attn.kv_norm.weight"), format!("{mp}.self_attn.kv_a_layernorm.weight")])?;
            let woa_n = v4_pick_name(&st, &[format!("{p}.attn.wo_a.weight"), format!("{mp}.self_attn.o_a_proj.weight")])?;
            let wob_n = v4_pick_name(&st, &[format!("{p}.attn.wo_b.weight"), format!("{mp}.self_attn.o_b_proj.weight")])?;

            let cr = cfg.compress_ratio(li);
            let compressor = if cr > 0 {
                Some(load_compressor_from_st(
                    &st,
                    &format!("{p}.attn.compressor"),
                    &format!("{mp}.self_attn.compressor"),
                    &cfg,
                    cr,
                    hd,
                    false,
                )?)
            } else {
                None
            };
            let (idx_wq, idx_weights, idx_compressor) = if cr == 4 {
                let iwq_n = v4_pick_name(&st, &[
                    format!("{p}.attn.indexer.wq_b.weight"),
                    format!("{mp}.self_attn.indexer.wq_b.weight"),
                ])?;
                let iwp_n = v4_pick_name(&st, &[
                    format!("{p}.attn.indexer.weights_proj.weight"),
                    format!("{mp}.self_attn.indexer.weights_proj.weight"),
                ])?;
                (
                    Some(st.read_f32_linear(&iwq_n, cfg.index_n_heads * cfg.index_head_dim, qr)?),
                    Some(st.read_f32_linear(&iwp_n, cfg.index_n_heads, h)?),
                    Some(load_compressor_from_st(
                        &st,
                        &format!("{p}.attn.indexer.compressor"),
                        &format!("{mp}.self_attn.indexer.compressor"),
                        &cfg,
                        cr,
                        cfg.index_head_dim,
                        true,
                    )?),
                )
            } else {
                (None, None, None)
            };

            let self_attn = CsaLayer {
                hidden_size: h,
                num_heads: nh,
                head_dim: hd,
                qk_rope_head_dim: rd,
                q_lora_rank: qr,
                o_lora_rank: cfg.o_lora_rank,
                o_groups: cfg.o_groups,
                sliding_window: cfg.sliding_window,
                compress_ratio: cr,
                index_n_heads: cfg.index_n_heads,
                index_head_dim: cfg.index_head_dim,
                index_topk: cfg.index_topk,
                rms_norm_eps: cfg.rms_norm_eps,
                quant_act_sim: cfg.quant_act_sim,
                rope_inv_freq: v4_rope_inv_freq_layer(&cfg, li),
                attn_sink: load_st_f32(&st, &sink_n, &[nh])?,
                q_a_proj: st.read_f32_linear(&wqa_n, qr, h)?,
                q_a_layernorm: load_st_f32(&st, &qn_n, &[qr])?,
                q_b_proj: st.read_f32_linear(&wqb_n, nh * hd, qr)?,
                kv_a_proj: st.read_f32_linear(&wkv_n, hd, h)?,
                kv_a_layernorm: load_st_f32(&st, &kvn_n, &[hd])?,
                o_a_proj: st.read_f32_linear(&woa_n, o_in, hpg * hd)?,
                o_b_proj: st.read_f32_linear(&wob_n, h, o_in)?,
                compressor,
                idx_wq,
                idx_weights,
                idx_compressor,
            };

            let ffn_hc = load_hc_from_st(&st, li, "ffn", &cfg)?;
            let post_norm_n = v4_pick_name(&st, &[format!("{p}.ffn_norm.weight"), format!("{mp}.post_attention_layernorm.weight")])?;
            let post_attention_layernorm = load_st_f32(&st, &post_norm_n, &[h])?;

            let gate_n = v4_pick_name(&st, &[format!("{p}.ffn.gate.weight"), format!("{mp}.mlp.gate.weight")])?;
            let gate_weight = st.read_f32_linear(&gate_n, cfg.n_routed_experts, h)?;
            let e_score_correction_bias = if let Ok(bn) = v4_pick_name(&st, &[
                format!("{p}.ffn.gate.bias"),
                format!("{mp}.mlp.gate.e_score_correction_bias"),
            ]) {
                load_st_f32(&st, &bn, &[cfg.n_routed_experts])?
            } else {
                vec![0.0; cfg.n_routed_experts]
            };
            let tid_opt = v4_pick_name(&st, &[format!("{p}.ffn.gate.tid2eid"), format!("{mp}.mlp.tid2eid")]).ok();
            let tid2eid = if let Some(tid_name) = tid_opt {
                let file = st.file_of(&tid_name)?;
                let info = file.info(&tid_name).ok_or_else(|| format!("missing {tid_name}"))?;
                if info.shape.as_slice() != [cfg.vocab_size, cfg.num_experts_per_tok] {
                    return Err(format!("tensor '{tid_name}': bad shape {:?}", info.shape));
                }
                Some(file.read_i64(&tid_name)?)
            } else if cfg.is_hash_layer(li) {
                return Err(format!("deepseek_v4 hash layer {li} missing tid2eid"));
            } else {
                None
            };

            let shared_experts = if cfg.n_shared_experts > 0 {
                let sim = cfg.n_shared_experts * cfg.moe_intermediate_size;
                let w1_n = v4_pick_name(&st, &[format!("{p}.ffn.shared_experts.w1.weight"), format!("{mp}.mlp.shared_experts.gate_proj.weight")])?;
                let w3_n = v4_pick_name(&st, &[format!("{p}.ffn.shared_experts.w3.weight"), format!("{mp}.mlp.shared_experts.up_proj.weight")])?;
                let w2_n = v4_pick_name(&st, &[format!("{p}.ffn.shared_experts.w2.weight"), format!("{mp}.mlp.shared_experts.down_proj.weight")])?;
                Some(V4SwiGluMlp {
                    hidden_size: h,
                    intermediate_size: sim,
                    gate_proj: st.read_f32_linear(&w1_n, sim, h)?,
                    up_proj: st.read_f32_linear(&w3_n, sim, h)?,
                    down_proj: st.read_f32_linear(&w2_n, h, sim)?,
                })
            } else {
                None
            };

            let mut experts = Vec::with_capacity(cfg.n_routed_experts);
            let im = cfg.moe_intermediate_size;
            for ei in 0..cfg.n_routed_experts {
                let w1_n = v4_pick_name(&st, &[format!("{p}.ffn.experts.{ei}.w1.weight"), format!("{mp}.mlp.experts.{ei}.gate_proj.weight")])?;
                let w3_n = v4_pick_name(&st, &[format!("{p}.ffn.experts.{ei}.w3.weight"), format!("{mp}.mlp.experts.{ei}.up_proj.weight")])?;
                let w2_n = v4_pick_name(&st, &[format!("{p}.ffn.experts.{ei}.w2.weight"), format!("{mp}.mlp.experts.{ei}.down_proj.weight")])?;
                experts.push(V4SwiGluMlp {
                    hidden_size: h,
                    intermediate_size: im,
                    gate_proj: st.read_f32_linear(&w1_n, im, h)?,
                    up_proj: st.read_f32_linear(&w3_n, im, h)?,
                    down_proj: st.read_f32_linear(&w2_n, h, im)?,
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
                    swiglu_limit: cfg.swiglu_limit,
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
                    let wk_n = v4_pick_name(&st, &[format!("layers.{li}.engram.w_k.weight"), format!("model.layers.{li}.engram.w_k.weight")])?;
                    let wv_n = v4_pick_name(&st, &[format!("layers.{li}.engram.w_v.weight"), format!("model.layers.{li}.engram.w_v.weight")])?;
                    let nh_n = v4_pick_name(&st, &[format!("layers.{li}.engram.norm_h.weight"), format!("model.layers.{li}.engram.norm_h.weight")])?;
                    let nk_n = v4_pick_name(&st, &[format!("layers.{li}.engram.norm_k.weight"), format!("model.layers.{li}.engram.norm_k.weight")])?;
                    let w_k = load_st_f32(&st, &wk_n, &[h, total_dim])?;
                    let w_v = load_st_f32(&st, &wv_n, &[h, total_dim])?;
                    let norm_h = load_st_f32(&st, &nh_n, &[h])?;
                    let norm_k = load_st_f32(&st, &nk_n, &[h])?;
                    let conv_weight = if ecfg.conv_kernel > 0 {
                        let cn = v4_pick_name(&st, &[format!("layers.{li}.engram.conv.weight"), format!("model.layers.{li}.engram.conv.weight")])?;
                        load_st_f32(&st, &cn, &[h, ecfg.conv_kernel])?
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
            hc_head,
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

        let hidden = self.hc_head.forward(&streams, n_tok);
        rmsnorm_rows(&hidden, &self.norm, n_tok, h, self.cfg.rms_norm_eps, &mut x_norm, &mut inv);
        let mut logits = vec![0.0f32; n_tok * self.cfg.vocab_size];
        linear_fwd(&x_norm, &self.lm_head, n_tok, self.cfg.vocab_size, h, &mut logits);
        logits
    }

    /// Incremental forward pass using compressed `CsaKvCache`.
    pub fn forward_with_cache(&self, tokens: &[u32], cache: &mut CsaKvCache, lora: Option<&DeepSeekV4Lora>) -> Vec<f32> {
        let n_tok = tokens.len();
        if n_tok == 0 {
            return Vec::new();
        }
        if cache.seq_len > 0 && n_tok > 1 {
            let mut out = Vec::with_capacity(n_tok * self.cfg.vocab_size);
            for i in 0..n_tok {
                let step = self.forward_with_cache(&tokens[i..i + 1], cache, lora);
                out.extend_from_slice(&step);
            }
            return out;
        }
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

        let hidden = self.hc_head.forward(&streams, n_tok);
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

        let (hidden, hc_head_saved) = self.hc_head.forward_inner(&streams, n_tok, true);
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

        let mut dstreams = self.hc_head.backward(hc_head_saved.as_ref().unwrap(), &dh, n_tok);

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
        cfg.compress_ratios = vec![0, 4, 0];
        cfg.index_topk = 2; // selects at most 2 compressed chunks (each chunk = 4 tokens)
        let model = DeepSeekV4Model::init_random(cfg.clone(), 99);

        // seq = 8 -> 2 compressed chunks <= index_topk -> exact match to dense
        let toks_short = [1u32, 2, 3, 4, 5, 6, 7, 8];
        let logits_sparse = model.forward(&toks_short, None);
        let mut model_dense = model.clone();
        for l in &mut model_dense.layers {
            l.self_attn.index_topk = 1024;
        }
        let logits_dense = model_dense.forward(&toks_short, None);
        for (a, b) in logits_sparse.iter().zip(logits_dense.iter()) {
            assert!((a - b).abs() < 1e-5, "short seq should match dense ({a} vs {b})");
        }

        // seq = 16 -> 4 compressed chunks > index_topk -> sparse attention selects top-2
        let toks_long = [1u32, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16];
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

        let tokens = [3u32, 11, 7, 25, 2, 9, 4, 15, 6, 1, 8, 12];
        let l1 = model.forward(&tokens, None);
        let l2 = loaded.forward(&tokens, None);
        assert_eq!(l1, l2, "F32 HF save/load must be bit-exact");

        // KV-cache incremental decode parity vs full prefill across compressor & sliding-window boundaries
        let mut cache = CsaKvCache::new(&cfg);
        let p1 = loaded.forward_with_cache(&tokens[..3], &mut cache, None);
        let p2 = loaded.forward_with_cache(&tokens[3..4], &mut cache, None);
        let p3 = loaded.forward_with_cache(&tokens[4..12], &mut cache, None);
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
        cfg.sliding_window = 4;
        cfg.compress_ratios = vec![0, 4];
        cfg.index_head_dim = 8;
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

        let tokens = [2u32, 5, 9, 1, 3, 7, 4, 8, 6];
        let targets = [5i32, 9, 1, 3, 7, 4, 8, 6, 2];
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

    #[test]
    fn v4_parity_and_config_smoke() {
        let mut cfg = DeepSeekV4Config::tiny_fixture();
        cfg.num_hidden_layers = 3;
        cfg.num_hash_layers = 1;
        cfg.sliding_window = 4;
        cfg.compress_ratios = vec![0, 4, 8];
        cfg.index_topk = 2;
        cfg.rope_yarn_factor = 4.0;
        cfg.rope_original_max_position_embeddings = 16;
        cfg.swiglu_limit = 10.0;
        let model = DeepSeekV4Model::init_random(cfg.clone(), 2026);
        let tokens = [3u32, 17, 5, 29, 11, 2, 19, 7, 13, 23, 31, 4];
        let logits = model.forward(&tokens, None);
        let mut cache = CsaKvCache::new(&cfg);
        let mut cat = model.forward_with_cache(&tokens[..5], &mut cache, None);
        for t in 5..tokens.len() {
            cat.extend_from_slice(&model.forward_with_cache(&tokens[t..t + 1], &mut cache, None));
        }
        let max_err = logits.iter().zip(cat.iter()).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        assert!(max_err < 1e-4, "prefill vs decode parity error across ratio=4/8 & window=4: {max_err}");

        if let Ok(dir_str) = std::env::var("HELIUM_V4_PARITY_DIR") {
            let dir = std::path::PathBuf::from(dir_str);
            model.save_hf_dir(&dir, Dtype::F32).unwrap();
            let v = cfg.vocab_size;
            let sum: f64 = logits.iter().map(|&x| x as f64).sum();
            let norm: f64 = logits.iter().map(|&x| (x as f64) * (x as f64)).sum::<f64>().sqrt();
            let last = &logits[logits.len() - v..];
            let mut idx: Vec<usize> = (0..v).collect();
            idx.sort_by(|&a, &b| last[b].partial_cmp(&last[a]).unwrap());
            let top5: Vec<(usize, f64)> = idx[..5].iter().map(|&i| (i, (last[i] as f64 * 1e6).round() / 1e6)).collect();
            println!("RUST shape=({}, {}) sum={sum} norm={norm}", tokens.len(), v);
            println!("RUST last_top5={top5:?}");
        }
    }
}
