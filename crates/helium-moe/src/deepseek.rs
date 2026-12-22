//! DeepSeek-V2 / V3 / R1 MoE architecture support:
//! - Multi-Head Latent Attention (MLA) with compressed `[c_kv, k_pe]` KV cache
//! - Shared Experts + Group-Limited Sigmoid/Softmax Routing MoE (`noaux_tc` / `group_limited_greedy`)
//! - Full `DeepSeekV3Model` with forward, cached greedy generation, and LoRA forward/backward.
//!
//! Pure Rust, zero external crates.

use crate::deepseek_v4::{rope_apply_interleaved, rope_apply_interleaved_bwd, rope_inv_freq_yarn_ex};
use crate::lora::LoraAdapter;
use crate::model::{cross_entropy, rmsnorm_rows, rmsnorm_rows_bwd};
use crate::st::{f32_to_bf16, f32_to_f16, json_str, Dtype, StCollection, StWriter};
use helium_core::json::{parse_json, JsonValue};
use helium_core::Rng;
use helium_kernels::sgemm;
use std::cmp::Ordering;
use std::collections::BTreeMap;
use std::path::Path;

// ----------------------------------------------------------------------------------------------- Config

/// Router scoring function used by DeepSeek MoE models.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ScoringFunc {
    /// DeepSeek-V3 / R1: `sigmoid(logits)`.
    Sigmoid,
    /// DeepSeek-V2 / V2-Lite: `softmax(logits)`.
    Softmax,
}

impl ScoringFunc {
    pub fn as_str(&self) -> &'static str {
        match self {
            ScoringFunc::Sigmoid => "sigmoid",
            ScoringFunc::Softmax => "softmax",
        }
    }
}

/// Returns `true` for HuggingFace `model_type` values backed by Helium's MLA + MoE (`DeepSeekV3`) engine:
/// DeepSeek-V2/V3/R1, GLM-4.7-Flash (`glm4_moe_lite`), GLM-5/5.1/5.2/5.3 (`glm_moe_dsa`),
/// Kimi-K2 (`kimi_k2`), and Kimi-K2.5/K2.7-Code (`kimi_k25`).
pub fn is_mla_moe_model_type(mt: &str) -> bool {
    matches!(
        mt,
        "deepseek_v3" | "deepseek_v2" | "glm4_moe_lite" | "glm_moe_dsa" | "kimi_k2" | "kimi_k25"
    )
}

/// Architecture hyper-parameters of a DeepSeek-V2 / V3 / R1 / GLM-4.7-Flash / GLM-5 / Kimi-K2 / Kimi-K2.5 causal LM.
#[derive(Clone, Debug, PartialEq)]
pub struct DeepSeekV3Config {
    /// HuggingFace `model_type` (`"deepseek_v3"`, `"deepseek_v2"`, `"glm4_moe_lite"`, `"glm_moe_dsa"`, `"kimi_k2"`, `"kimi_k25"`).
    pub model_type: String,
    pub vocab_size: usize,
    pub hidden_size: usize,
    pub num_hidden_layers: usize,
    /// Dense SwiGLU MLP width (for the first `first_k_dense_replace` layers).
    pub intermediate_size: usize,
    /// Per-expert SwiGLU width (both routed and shared experts).
    pub moe_intermediate_size: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    /// Low-rank query compression dimension (`None` or `Some(0)` for DeepSeek-V2-Lite direct `q_proj`).
    pub q_lora_rank: Option<usize>,
    /// Low-rank KV latent compression dimension (`c_kv`).
    pub kv_lora_rank: usize,
    /// Non-RoPE query/key head dimension.
    pub qk_nope_head_dim: usize,
    /// Decoupled RoPE query/key head dimension (`k_pe`).
    pub qk_rope_head_dim: usize,
    /// Value head dimension.
    pub v_head_dim: usize,
    /// Number of routed experts per MoE layer.
    pub n_routed_experts: usize,
    /// Number of always-active shared experts per MoE layer.
    pub n_shared_experts: usize,
    /// Active routed experts selected per token.
    pub num_experts_per_tok: usize,
    /// Number of leading decoder layers that use a dense SwiGLU MLP instead of MoE.
    pub first_k_dense_replace: usize,
    /// Multiplicative scaling factor applied to routed expert weights.
    pub routed_scaling_factor: f32,
    /// Number of expert groups for group-limited routing.
    pub n_group: usize,
    /// Number of top groups retained before selecting top-k experts.
    pub topk_group: usize,
    /// Router scoring function (`Sigmoid` for V3/R1/GLM/Kimi, `Softmax` for V2-Lite).
    pub scoring_func: ScoringFunc,
    /// Whether to normalize top-k routed weights to sum to 1 before multiplying by `routed_scaling_factor`.
    pub norm_topk_prob: bool,
    pub rms_norm_eps: f32,
    pub rope_theta: f64,
    pub rope_yarn_factor: f64,
    pub rope_orig_max_pos: usize,
    pub rope_beta_fast: f64,
    pub rope_beta_slow: f64,
    pub rope_mscale: f64,
    pub rope_mscale_all_dim: f64,
    pub max_position_embeddings: usize,
    pub tie_word_embeddings: bool,
    /// Optional DSA (DeepSeek Sparse Attention / GLM-5) Lightning Indexer head dim (`0` = disabled).
    pub index_head_dim: usize,
    /// Optional DSA Lightning Indexer head count (`0` = disabled).
    pub index_n_heads: usize,
    /// Optional DSA top-k causal positions selected when `seq > index_topk` (`0` = full causal MLA).
    pub index_topk: usize,
}

fn get_usize(v: &JsonValue, key: &str) -> Result<usize, String> {
    let n = v
        .get(key)
        .and_then(|x| x.as_f64())
        .ok_or_else(|| format!("deepseek config.json: missing or non-numeric required field '{key}'"))?;
    if n < 0.0 || n.fract() != 0.0 {
        return Err(format!("deepseek config.json: field '{key}' must be a non-negative integer, got {n}"));
    }
    Ok(n as usize)
}

fn get_opt<'a>(v: &'a JsonValue, key: &str) -> Option<&'a JsonValue> {
    match v.get(key) {
        Some(JsonValue::Null) | None => None,
        Some(x) => Some(x),
    }
}

impl DeepSeekV3Config {
    /// Load and validate a DeepSeek `config.json` from disk.
    pub fn from_file(path: &Path) -> Result<Self, String> {
        let text = std::fs::read_to_string(path).map_err(|e| format!("read {}: {e}", path.display()))?;
        Self::from_json(&text)
    }

    /// Parse and validate a HuggingFace DeepSeek-V2 / V3 / R1 / GLM-4.7-Flash / GLM-5 / Kimi-K2 / Kimi-K2.5 `config.json`.
    pub fn from_json(text: &str) -> Result<Self, String> {
        let root = parse_json(text)?;
        if root.as_obj().is_none() {
            return Err("deepseek config.json: top level must be an object".into());
        }
        let outer_mt = root.get("model_type").and_then(|x| x.as_str()).unwrap_or("");
        // Unwrap multimodal wrappers (e.g. `kimi_k25` -> `text_config` with `model_type: "kimi_k2"`).
        let (v, model_type) = if let Some(tc) = root.get("text_config").filter(|x| x.as_obj().is_some()) {
            let inner_mt = tc.get("model_type").and_then(|x| x.as_str()).unwrap_or(outer_mt);
            if !is_mla_moe_model_type(inner_mt) && !is_mla_moe_model_type(outer_mt) {
                return Err(format!(
                    "deepseek config.json: model_type '{outer_mt}' (text_config '{inner_mt}') is not supported"
                ));
            }
            let effective_mt = if is_mla_moe_model_type(outer_mt) { outer_mt } else { inner_mt };
            (tc, effective_mt)
        } else {
            if !is_mla_moe_model_type(outer_mt) {
                return Err(format!(
                    "deepseek config.json: model_type '{outer_mt}' is not supported \
                     (expected deepseek_v3, deepseek_v2, glm4_moe_lite, glm_moe_dsa, kimi_k2, or kimi_k25)"
                ));
            }
            (&root, outer_mt)
        };

        let hidden_size = get_usize(v, "hidden_size")?;
        let num_attention_heads = get_usize(v, "num_attention_heads")?;
        let num_key_value_heads = match get_opt(v, "num_key_value_heads") {
            Some(x) => x.as_usize().ok_or("deepseek config.json: bad num_key_value_heads")?,
            None => num_attention_heads,
        };
        let q_lora_rank = match get_opt(v, "q_lora_rank") {
            Some(x) => {
                let r = x.as_usize().ok_or("deepseek config.json: bad q_lora_rank")?;
                if r == 0 { None } else { Some(r) }
            }
            None => None,
        };
        let kv_lora_rank = get_usize(v, "kv_lora_rank")?;
        let qk_nope_head_dim = get_usize(v, "qk_nope_head_dim")?;
        let qk_rope_head_dim = get_usize(v, "qk_rope_head_dim")?;
        let v_head_dim = get_usize(v, "v_head_dim")?;

        let n_routed_experts = get_opt(v, "n_routed_experts")
            .and_then(|x| x.as_usize())
            .unwrap_or(0);
        let n_shared_experts = get_opt(v, "n_shared_experts")
            .and_then(|x| x.as_usize())
            .unwrap_or(0);
        let num_experts_per_tok = get_opt(v, "num_experts_per_tok")
            .and_then(|x| x.as_usize())
            .unwrap_or(0);
        let first_k_dense_replace = get_opt(v, "first_k_dense_replace")
            .and_then(|x| x.as_usize())
            .unwrap_or(0);
        let routed_scaling_factor = get_opt(v, "routed_scaling_factor")
            .and_then(|x| x.as_f64())
            .unwrap_or(1.0) as f32;
        let n_group = get_opt(v, "n_group").and_then(|x| x.as_usize()).unwrap_or(1);
        let topk_group = get_opt(v, "topk_group").and_then(|x| x.as_usize()).unwrap_or(1);

        let default_scoring = if model_type == "deepseek_v2" { "softmax" } else { "sigmoid" };
        let scoring_str = get_opt(v, "scoring_func")
            .and_then(|x| x.as_str())
            .unwrap_or(default_scoring);
        let scoring_func = match scoring_str {
            "sigmoid" => ScoringFunc::Sigmoid,
            "softmax" => ScoringFunc::Softmax,
            other => {
                return Err(format!(
                    "deepseek config.json: unsupported scoring_func '{other}' (expected 'sigmoid' or 'softmax')"
                ))
            }
        };

        let norm_topk_prob = get_opt(v, "norm_topk_prob")
            .and_then(|x| x.as_bool())
            .unwrap_or(model_type != "deepseek_v2");
        let rms_norm_eps = get_opt(v, "rms_norm_eps")
            .and_then(|x| x.as_f64())
            .unwrap_or(1e-6) as f32;
        // Support both legacy top-level `rope_theta` and transformers-v5 `rope_parameters.rope_theta` (GLM-5/5.3).
        let rope_params = v.get("rope_parameters").filter(|x| x.as_obj().is_some());
        let rope_theta = get_opt(v, "rope_theta")
            .or_else(|| rope_params.and_then(|rp| rp.get("rope_theta")))
            .and_then(|x| x.as_f64())
            .unwrap_or(10000.0);
        let max_position_embeddings = get_opt(v, "max_position_embeddings")
            .and_then(|x| x.as_usize())
            .unwrap_or(163840);
        let rs = v.get("rope_scaling").filter(|x| x.as_obj().is_some()).or(rope_params);
        let is_yarn = rs
            .and_then(|o| o.get("type").or_else(|| o.get("rope_type")))
            .and_then(|x| x.as_str())
            == Some("yarn");
        let rope_yarn_factor = if is_yarn {
            rs.and_then(|o| o.get("factor")).and_then(|x| x.as_f64()).unwrap_or(1.0)
        } else {
            1.0
        };
        let rope_orig_max_pos = if is_yarn {
            rs.and_then(|o| o.get("original_max_position_embeddings"))
                .and_then(|x| x.as_usize())
                .unwrap_or(max_position_embeddings)
        } else {
            0
        };
        let rope_beta_fast = rs.and_then(|o| o.get("beta_fast")).and_then(|x| x.as_f64()).unwrap_or(32.0);
        let rope_beta_slow = rs.and_then(|o| o.get("beta_slow")).and_then(|x| x.as_f64()).unwrap_or(1.0);
        let rope_mscale = rs.and_then(|o| o.get("mscale")).and_then(|x| x.as_f64()).unwrap_or(1.0);
        let rope_mscale_all_dim = rs.and_then(|o| o.get("mscale_all_dim")).and_then(|x| x.as_f64()).unwrap_or(0.0);
        let tie_word_embeddings = get_opt(v, "tie_word_embeddings")
            .and_then(|x| x.as_bool())
            .unwrap_or(false);
        let index_head_dim = get_opt(v, "index_head_dim").and_then(|x| x.as_usize()).unwrap_or(0);
        let index_n_heads = get_opt(v, "index_n_heads").and_then(|x| x.as_usize()).unwrap_or(0);
        let index_topk = get_opt(v, "index_topk").and_then(|x| x.as_usize()).unwrap_or(0);

        let cfg = Self {
            model_type: model_type.to_string(),
            vocab_size: get_usize(v, "vocab_size")?,
            hidden_size,
            num_hidden_layers: get_usize(v, "num_hidden_layers")?,
            intermediate_size: get_usize(v, "intermediate_size")?,
            moe_intermediate_size: get_opt(v, "moe_intermediate_size")
                .and_then(|x| x.as_usize())
                .unwrap_or(0),
            num_attention_heads,
            num_key_value_heads,
            q_lora_rank,
            kv_lora_rank,
            qk_nope_head_dim,
            qk_rope_head_dim,
            v_head_dim,
            n_routed_experts,
            n_shared_experts,
            num_experts_per_tok,
            first_k_dense_replace,
            routed_scaling_factor,
            n_group,
            topk_group,
            scoring_func,
            norm_topk_prob,
            rms_norm_eps,
            rope_theta,
            rope_yarn_factor,
            rope_orig_max_pos,
            rope_beta_fast,
            rope_beta_slow,
            rope_mscale,
            rope_mscale_all_dim,
            max_position_embeddings,
            tie_word_embeddings,
            index_head_dim,
            index_n_heads,
            index_topk,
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
            ("kv_lora_rank", self.kv_lora_rank),
            ("qk_nope_head_dim", self.qk_nope_head_dim),
            ("qk_rope_head_dim", self.qk_rope_head_dim),
            ("v_head_dim", self.v_head_dim),
        ];
        for (name, val) in nz {
            if val == 0 {
                return Err(format!("deepseek config: {name} must be > 0"));
            }
        }
        if self.qk_rope_head_dim % 2 != 0 {
            return Err("deepseek config: qk_rope_head_dim must be even for RoPE".into());
        }
        if self.n_routed_experts > 0 {
            if self.moe_intermediate_size == 0 {
                return Err("deepseek config: moe_intermediate_size must be > 0 when n_routed_experts > 0".into());
            }
            if self.num_experts_per_tok == 0 || self.num_experts_per_tok > self.n_routed_experts {
                return Err("deepseek config: num_experts_per_tok must be in 1..=n_routed_experts".into());
            }
            if self.n_group == 0 || self.n_routed_experts % self.n_group != 0 {
                return Err("deepseek config: n_routed_experts must be divisible by n_group (> 0)".into());
            }
            if self.topk_group == 0 || self.topk_group > self.n_group {
                return Err("deepseek config: topk_group must be in 1..=n_group".into());
            }
            let group_size = self.n_routed_experts / self.n_group;
            if self.num_experts_per_tok > self.topk_group * group_size {
                return Err("deepseek config: num_experts_per_tok exceeds topk_group * (n_routed_experts / n_group)".into());
            }
        }
        if self.first_k_dense_replace > 0 && self.intermediate_size == 0 {
            return Err("deepseek config: intermediate_size must be > 0 when first_k_dense_replace > 0".into());
        }
        Ok(())
    }

    /// Total query/key head dimension (`qk_nope_head_dim + qk_rope_head_dim`).
    pub fn qk_head_dim(&self) -> usize {
        self.qk_nope_head_dim + self.qk_rope_head_dim
    }

    /// DeepSeek-V2/V3 YaRN attention-temperature multiplier (`yarn_get_mscale`).
    pub fn yarn_mscale(scale: f64, mscale: f64) -> f64 {
        if scale <= 1.0 {
            1.0
        } else {
            0.1 * mscale * scale.ln() + 1.0
        }
    }

    /// Softmax attention scale (`1 / sqrt(qk_head_dim)` times `yarn_mscale(factor, mscale_all_dim)^2` when YaRN is active).
    pub fn attn_scale(&self) -> f32 {
        let mut s = (self.qk_head_dim() as f64).powf(-0.5);
        if self.rope_yarn_factor > 1.0 && self.rope_mscale_all_dim != 0.0 {
            let m = Self::yarn_mscale(self.rope_yarn_factor, self.rope_mscale_all_dim);
            s *= m * m;
        }
        s as f32
    }

    /// YaRN inverse frequencies matching `DeepseekV2YarnRotaryEmbedding`.
    pub fn rope_inv_freq(&self) -> Vec<f32> {
        let orig = if self.rope_orig_max_pos > 0 { self.rope_orig_max_pos } else { self.max_position_embeddings };
        rope_inv_freq_yarn_ex(
            self.qk_rope_head_dim,
            self.rope_theta,
            self.rope_yarn_factor,
            self.rope_beta_fast,
            self.rope_beta_slow,
            orig,
        )
    }

    /// Extra cos/sin magnitude factor when `rope_mscale != rope_mscale_all_dim`.
    pub fn rope_cos_sin_scale(&self) -> f32 {
        if self.rope_yarn_factor > 1.0 {
            (Self::yarn_mscale(self.rope_yarn_factor, self.rope_mscale)
                / Self::yarn_mscale(self.rope_yarn_factor, self.rope_mscale_all_dim.max(0.0))) as f32
        } else {
            1.0
        }
    }

    /// Whether layer `li` uses the MoE block (rather than the dense SwiGLU MLP).
    pub fn is_moe_layer(&self, li: usize) -> bool {
        li >= self.first_k_dense_replace && self.n_routed_experts > 0
    }

    /// Whether query low-rank projection (`q_a_proj -> norm -> q_b_proj`) is enabled.
    pub fn has_q_lora(&self) -> bool {
        self.q_lora_rank.unwrap_or(0) > 0
    }

    /// Per-layer compressed MLA KV cache vector width (`kv_lora_rank + qk_rope_head_dim`).
    pub fn mla_kv_cache_dim(&self) -> usize {
        self.kv_lora_rank + self.qk_rope_head_dim
    }

    /// Compressed MLA KV cache bytes per token across all layers (BF16 = 2 bytes/element).
    pub fn mla_kv_cache_bytes_per_token_bf16(&self) -> usize {
        self.num_hidden_layers * self.mla_kv_cache_dim() * 2
    }

    /// Equivalent uncompressed MHA KV cache bytes per token across all layers (BF16 = 2 bytes/element).
    /// Standard MHA caches `K: [H_kv, qk_head_dim]` + `V: [H_kv, v_head_dim]` per layer.
    pub fn uncompressed_mha_kv_cache_bytes_per_token_bf16(&self) -> usize {
        self.num_hidden_layers * self.num_key_value_heads * (self.qk_head_dim() + self.v_head_dim) * 2
    }

    /// Compression ratio of uncompressed MHA KV cache vs. compressed MLA KV cache.
    pub fn kv_compression_ratio(&self) -> f64 {
        self.uncompressed_mha_kv_cache_bytes_per_token_bf16() as f64
            / self.mla_kv_cache_bytes_per_token_bf16().max(1) as f64
    }

    /// Built-in preset: DeepSeek-V3 (671B total / 37B active).
    pub fn deepseek_v3() -> Self {
        Self::from_json(&Self::deepseek_v3_json()).expect("valid deepseek-v3 preset")
    }

    /// Built-in preset: DeepSeek-R1 (671B total / 37B active).
    pub fn deepseek_r1() -> Self {
        Self::from_json(&Self::deepseek_r1_json()).expect("valid deepseek-r1 preset")
    }

    /// Built-in preset: DeepSeek-V2-Lite (16B total / 2.4B active).
    pub fn deepseek_v2_lite() -> Self {
        Self::from_json(&Self::deepseek_v2_lite_json()).expect("valid deepseek-v2-lite preset")
    }

    /// Whether DSA (DeepSeek Sparse Attention / GLM-5) Lightning Indexer parameters are configured.
    pub fn is_dsa(&self) -> bool {
        self.index_topk > 0 && self.index_head_dim > 0 && self.index_n_heads > 0
    }

    /// Look up a built-in MLA+MoE preset by short name (case-insensitive).
    pub fn from_preset(name: &str) -> Option<Self> {
        match name.to_ascii_lowercase().as_str() {
            "deepseek-v3" | "deepseek_v3" => Some(Self::deepseek_v3()),
            "deepseek-r1" | "deepseek_r1" => Some(Self::deepseek_r1()),
            "deepseek-v2-lite" | "deepseek_v2_lite" => Some(Self::deepseek_v2_lite()),
            "glm-4.7-flash" | "glm4.7-flash" | "glm4_moe_lite" => Some(Self::glm_4_7_flash()),
            "glm-5" | "glm5" => Some(Self::glm_5()),
            "glm-5.3" | "glm5.3" => Some(Self::glm_5_3()),
            "moonlight-16b" | "moonlight" => Some(Self::moonlight_16b()),
            "kimi-k2" | "kimi_k2" => Some(Self::kimi_k2()),
            "kimi-k2.5" | "kimi_k25" | "kimi-k2.7-code" => Some(Self::kimi_k2_5()),
            _ => None,
        }
    }

    /// Built-in preset: GLM-4.7-Flash (30B total / 3B active, `glm4_moe_lite`).
    pub fn glm_4_7_flash() -> Self {
        Self::from_json(r#"{
  "architectures": ["Glm4MoeLiteForCausalLM"],
  "model_type": "glm4_moe_lite",
  "vocab_size": 154880,
  "hidden_size": 2048,
  "num_hidden_layers": 47,
  "intermediate_size": 10240,
  "moe_intermediate_size": 1536,
  "num_attention_heads": 20,
  "num_key_value_heads": 20,
  "q_lora_rank": 768,
  "kv_lora_rank": 512,
  "qk_nope_head_dim": 192,
  "qk_rope_head_dim": 64,
  "v_head_dim": 256,
  "n_routed_experts": 64,
  "n_shared_experts": 1,
  "num_experts_per_tok": 4,
  "first_k_dense_replace": 1,
  "routed_scaling_factor": 1.8,
  "n_group": 1,
  "topk_group": 1,
  "scoring_func": "sigmoid",
  "norm_topk_prob": true,
  "rms_norm_eps": 1e-05,
  "rope_theta": 1000000.0,
  "max_position_embeddings": 202752,
  "tie_word_embeddings": false
}"#).expect("valid glm-4.7-flash preset")
    }

    /// Built-in preset: GLM-5 (744B total / 40B active, `glm_moe_dsa`, 202K ctx).
    pub fn glm_5() -> Self {
        Self::from_json(r#"{
  "architectures": ["GlmMoeDsaForCausalLM"],
  "model_type": "glm_moe_dsa",
  "vocab_size": 154880,
  "hidden_size": 6144,
  "num_hidden_layers": 78,
  "intermediate_size": 12288,
  "moe_intermediate_size": 2048,
  "num_attention_heads": 64,
  "num_key_value_heads": 64,
  "q_lora_rank": 2048,
  "kv_lora_rank": 512,
  "qk_nope_head_dim": 192,
  "qk_rope_head_dim": 64,
  "v_head_dim": 256,
  "n_routed_experts": 256,
  "n_shared_experts": 1,
  "num_experts_per_tok": 8,
  "first_k_dense_replace": 3,
  "routed_scaling_factor": 2.5,
  "n_group": 1,
  "topk_group": 1,
  "scoring_func": "sigmoid",
  "norm_topk_prob": true,
  "rms_norm_eps": 1e-05,
  "rope_theta": 1000000.0,
  "max_position_embeddings": 202752,
  "tie_word_embeddings": false,
  "index_head_dim": 128,
  "index_n_heads": 32,
  "index_topk": 2048
}"#).expect("valid glm-5 preset")
    }

    /// Built-in preset: GLM-5.3 (744B total / 40B active, `glm_moe_dsa`, 1M ctx).
    pub fn glm_5_3() -> Self {
        let mut c = Self::glm_5();
        c.rope_theta = 8_000_000.0;
        c.max_position_embeddings = 1_048_576;
        c
    }

    /// Built-in preset: Moonshot Moonlight-16B-A3B (`deepseek_v3`, 16B total / 3B active).
    pub fn moonlight_16b() -> Self {
        Self::from_json(r#"{
  "architectures": ["DeepseekV3ForCausalLM"],
  "model_type": "deepseek_v3",
  "vocab_size": 163840,
  "hidden_size": 2048,
  "num_hidden_layers": 27,
  "intermediate_size": 11264,
  "moe_intermediate_size": 1408,
  "num_attention_heads": 16,
  "num_key_value_heads": 16,
  "q_lora_rank": null,
  "kv_lora_rank": 512,
  "qk_nope_head_dim": 128,
  "qk_rope_head_dim": 64,
  "v_head_dim": 128,
  "n_routed_experts": 64,
  "n_shared_experts": 2,
  "num_experts_per_tok": 6,
  "first_k_dense_replace": 1,
  "routed_scaling_factor": 2.446,
  "n_group": 1,
  "topk_group": 1,
  "scoring_func": "sigmoid",
  "norm_topk_prob": true,
  "rms_norm_eps": 1e-05,
  "rope_theta": 50000.0,
  "max_position_embeddings": 8192,
  "tie_word_embeddings": false
}"#).expect("valid moonlight-16b preset")
    }

    /// Built-in preset: Kimi-K2 (1T total / 32B active, `kimi_k2`, 128K ctx).
    pub fn kimi_k2() -> Self {
        Self::from_json(r#"{
  "architectures": ["DeepseekV3ForCausalLM"],
  "model_type": "kimi_k2",
  "vocab_size": 163840,
  "hidden_size": 7168,
  "num_hidden_layers": 61,
  "intermediate_size": 18432,
  "moe_intermediate_size": 2048,
  "num_attention_heads": 64,
  "num_key_value_heads": 64,
  "q_lora_rank": 1536,
  "kv_lora_rank": 512,
  "qk_nope_head_dim": 128,
  "qk_rope_head_dim": 64,
  "v_head_dim": 128,
  "n_routed_experts": 384,
  "n_shared_experts": 1,
  "num_experts_per_tok": 8,
  "first_k_dense_replace": 1,
  "routed_scaling_factor": 2.827,
  "n_group": 1,
  "topk_group": 1,
  "scoring_func": "sigmoid",
  "norm_topk_prob": true,
  "rms_norm_eps": 1e-06,
  "rope_theta": 50000.0,
  "rope_scaling": {"type": "yarn", "factor": 32.0, "original_max_position_embeddings": 4096, "beta_fast": 1.0, "beta_slow": 1.0, "mscale": 1.0, "mscale_all_dim": 1.0},
  "max_position_embeddings": 131072,
  "tie_word_embeddings": false
}"#).expect("valid kimi-k2 preset")
    }

    /// Built-in preset: Kimi-K2.5 / Kimi-K2.7-Code (1T total / 32B active, `kimi_k25`, 256K ctx).
    pub fn kimi_k2_5() -> Self {
        let mut c = Self::kimi_k2();
        c.model_type = "kimi_k25".into();
        c.max_position_embeddings = 262_144;
        c.rope_yarn_factor = 64.0;
        c.rope_beta_fast = 32.0;
        c
    }

    /// Canonical HuggingFace `config.json` for DeepSeek-V3 (671B-A37B).
    pub fn deepseek_v3_json() -> String {
        r#"{
  "architectures": ["DeepseekV3ForCausalLM"],
  "model_type": "deepseek_v3",
  "vocab_size": 129280,
  "hidden_size": 7168,
  "num_hidden_layers": 61,
  "intermediate_size": 18432,
  "moe_intermediate_size": 2048,
  "num_attention_heads": 128,
  "num_key_value_heads": 128,
  "q_lora_rank": 1536,
  "kv_lora_rank": 512,
  "qk_nope_head_dim": 128,
  "qk_rope_head_dim": 64,
  "v_head_dim": 128,
  "n_routed_experts": 256,
  "n_shared_experts": 1,
  "num_experts_per_tok": 8,
  "first_k_dense_replace": 3,
  "routed_scaling_factor": 2.5,
  "n_group": 8,
  "topk_group": 4,
  "scoring_func": "sigmoid",
  "norm_topk_prob": true,
  "rms_norm_eps": 1e-06,
  "rope_theta": 10000.0,
  "max_position_embeddings": 163840,
  "tie_word_embeddings": false
}"#
        .to_string()
    }

    /// Canonical HuggingFace `config.json` for DeepSeek-R1 (671B-A37B).
    pub fn deepseek_r1_json() -> String {
        Self::deepseek_v3_json()
    }

    /// Canonical HuggingFace `config.json` for DeepSeek-V2-Lite (16B-A2.4B).
    pub fn deepseek_v2_lite_json() -> String {
        r#"{
  "architectures": ["DeepseekV2ForCausalLM"],
  "model_type": "deepseek_v2",
  "vocab_size": 102400,
  "hidden_size": 2048,
  "num_hidden_layers": 27,
  "intermediate_size": 10944,
  "moe_intermediate_size": 1408,
  "num_attention_heads": 16,
  "num_key_value_heads": 16,
  "q_lora_rank": null,
  "kv_lora_rank": 512,
  "qk_nope_head_dim": 128,
  "qk_rope_head_dim": 64,
  "v_head_dim": 128,
  "n_routed_experts": 64,
  "n_shared_experts": 2,
  "num_experts_per_tok": 6,
  "first_k_dense_replace": 1,
  "routed_scaling_factor": 1.0,
  "n_group": 1,
  "topk_group": 1,
  "scoring_func": "softmax",
  "norm_topk_prob": false,
  "rms_norm_eps": 1e-06,
  "rope_theta": 10000.0,
  "max_position_embeddings": 163840,
  "tie_word_embeddings": false
}"#
        .to_string()
    }

    /// Serialize this configuration to a HuggingFace-compatible `config.json` string.
    pub fn to_json(&self) -> String {
        let arch = match self.model_type.as_str() {
            "deepseek_v2" => "DeepseekV2ForCausalLM",
            "glm4_moe_lite" => "Glm4MoeLiteForCausalLM",
            "glm_moe_dsa" => "GlmMoeDsaForCausalLM",
            _ => "DeepseekV3ForCausalLM",
        };
        let q_lora_rank = match self.q_lora_rank {
            Some(r) if r > 0 => r.to_string(),
            _ => "null".to_string(),
        };
        let rope_scaling_line = if self.rope_yarn_factor > 1.0 {
            let orig = if self.rope_orig_max_pos > 0 { self.rope_orig_max_pos } else { self.max_position_embeddings };
            format!(
                ",\n  \"rope_scaling\": {{\"type\": \"yarn\", \"factor\": {}, \"original_max_position_embeddings\": {}, \"beta_fast\": {}, \"beta_slow\": {}, \"mscale\": {}, \"mscale_all_dim\": {}}}",
                self.rope_yarn_factor, orig, self.rope_beta_fast, self.rope_beta_slow, self.rope_mscale, self.rope_mscale_all_dim
            )
        } else {
            String::new()
        };
        let dsa_line = if self.is_dsa() {
            format!(
                ",\n  \"index_head_dim\": {},\n  \"index_n_heads\": {},\n  \"index_topk\": {}",
                self.index_head_dim, self.index_n_heads, self.index_topk
            )
        } else {
            String::new()
        };
        format!(
            r#"{{
  "architectures": ["{arch}"],
  "model_type": {},
  "vocab_size": {},
  "hidden_size": {},
  "num_hidden_layers": {},
  "intermediate_size": {},
  "moe_intermediate_size": {},
  "num_attention_heads": {},
  "num_key_value_heads": {},
  "q_lora_rank": {q_lora_rank},
  "kv_lora_rank": {},
  "qk_nope_head_dim": {},
  "qk_rope_head_dim": {},
  "v_head_dim": {},
  "n_routed_experts": {},
  "n_shared_experts": {},
  "num_experts_per_tok": {},
  "first_k_dense_replace": {},
  "routed_scaling_factor": {},
  "n_group": {},
  "topk_group": {},
  "scoring_func": "{}",
  "norm_topk_prob": {},
  "rms_norm_eps": {:e},
  "rope_theta": {},
  "max_position_embeddings": {},
  "tie_word_embeddings": {}{rope_scaling_line}{dsa_line}
}}
"#,
            json_str(&self.model_type),
            self.vocab_size,
            self.hidden_size,
            self.num_hidden_layers,
            self.intermediate_size,
            self.moe_intermediate_size,
            self.num_attention_heads,
            self.num_key_value_heads,
            self.kv_lora_rank,
            self.qk_nope_head_dim,
            self.qk_rope_head_dim,
            self.v_head_dim,
            self.n_routed_experts,
            self.n_shared_experts,
            self.num_experts_per_tok,
            self.first_k_dense_replace,
            self.routed_scaling_factor,
            self.n_group,
            self.topk_group,
            self.scoring_func.as_str(),
            self.norm_topk_prob,
            self.rms_norm_eps,
            self.rope_theta,
            self.max_position_embeddings,
            self.tie_word_embeddings,
        )
    }
}

// ----------------------------------------------------------------------------------------------- Helpers

#[inline]
fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

#[inline]
fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

fn rand_weight(rng: &mut Rng, n: usize, scale: f32) -> Vec<f32> {
    (0..n).map(|_| (rng.next_f32() * 2.0 - 1.0) * scale).collect()
}

#[allow(dead_code)]
fn rope_inv_freq(rope_dim: usize, rope_theta: f64) -> Vec<f32> {
    let base = rope_theta as f32;
    (0..rope_dim / 2).map(|i| 1.0 / base.powf((2 * i) as f32 / rope_dim as f32)).collect()
}

fn rope_cs(inv: &[f32], pos: usize, cos: &mut [f32], sin: &mut [f32]) {
    for (i, &f) in inv.iter().enumerate() {
        let a = (pos as f32) * f;
        cos[i] = (a as f64).cos() as f32;
        sin[i] = (a as f64).sin() as f32;
    }
}

/// `y = x @ w^T` where `x: [m, k]`, `w: [n, k]`, `y: [m, n]` (overwrites `y`).
fn linear_fwd(x: &[f32], w: &[f32], m: usize, n: usize, k: usize, y: &mut [f32]) {
    sgemm(false, true, m, n, k, 1.0, x, w, 0.0, y);
}

/// `y += scale * (x @ A^T) @ B^T` where `A: [r, k]`, `B: [n, r]`.
fn lora_add_fwd(x: &[f32], adapter: &LoraAdapter, scale: f32, m: usize, y: &mut [f32]) {
    let (r, k, n) = (adapter.r, adapter.in_dim, adapter.out_dim);
    let mut h = vec![0.0f32; m * r];
    sgemm(false, true, m, r, k, 1.0, x, &adapter.a, 0.0, &mut h);
    sgemm(false, true, m, n, r, scale, &h, &adapter.b, 1.0, y);
}

/// Linear + optional LoRA forward: `y = x @ w^T (+ scale * (x @ A^T) @ B^T)`.
fn linear_lora_fwd(x: &[f32], w: &[f32], adapter: Option<&LoraAdapter>, scale: f32, m: usize, n: usize, k: usize) -> Vec<f32> {
    let mut y = vec![0.0f32; m * n];
    linear_fwd(x, w, m, n, k, &mut y);
    if let Some(ad) = adapter {
        lora_add_fwd(x, ad, scale, m, &mut y);
    }
    y
}

/// Linear + optional LoRA backward:
/// - `dx += dy @ w`
/// - if `adapter`: `dB += scale * dy^T @ (x @ A^T)`, `dA += scale * (dy @ B)^T @ x`, `dx += scale * (dy @ B) @ A`.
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
        // dB [n, r] += scale * dy^T [n, m] @ h [m, r]
        sgemm(true, false, n, r, m, scale, dy, &h, 1.0, &mut g.b);
        // dh [m, r] = scale * dy [m, n] @ B [n, r]
        let mut dh = vec![0.0f32; m * r];
        sgemm(false, false, m, r, n, scale, dy, &ad.b, 0.0, &mut dh);
        // dA [r, k] += dh^T [r, m] @ x [m, k]
        sgemm(true, false, r, k, m, 1.0, &dh, x, 1.0, &mut g.a);
        // dx [m, k] += dh [m, r] @ A [r, k]
        sgemm(false, false, m, k, r, 1.0, &dh, &ad.a, 1.0, dx);
    }
}

// ----------------------------------------------------------------------------------------------- LoRA for DeepSeek

/// LoRA adapters for one DeepSeek MLA layer.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct MlaLoraLayer {
    /// Adapter on `q_a_proj` (when `q_lora_rank > 0`).
    pub q_a: Option<LoraAdapter>,
    /// Adapter on `q_b_proj` (when `q_lora_rank > 0`).
    pub q_b: Option<LoraAdapter>,
    /// Adapter on direct `q_proj` (when `q_lora_rank == None`).
    pub q_proj: Option<LoraAdapter>,
    /// Adapter on `kv_a_proj_with_mqa`.
    pub kv_a: Option<LoraAdapter>,
    /// Adapter on `kv_b_proj`.
    pub kv_b: Option<LoraAdapter>,
    /// Adapter on `o_proj`.
    pub o_proj: Option<LoraAdapter>,
}

/// Full LoRA adapter set for `DeepSeekV3Model` (also used to hold matching gradients).
#[derive(Clone, Debug, PartialEq)]
pub struct DeepSeekLoraSet {
    pub r: usize,
    pub alpha: f32,
    pub layers: Vec<MlaLoraLayer>,
}

impl DeepSeekLoraSet {
    pub fn scale(&self) -> f32 {
        self.alpha / self.r as f32
    }

    /// Create an initialized LoRA set targeting all MLA projections across all layers.
    pub fn init(cfg: &DeepSeekV3Config, r: usize, alpha: f32, rng: &mut Rng) -> Self {
        let h = cfg.hidden_size;
        let q_out = cfg.num_attention_heads * cfg.qk_head_dim();
        let kv_a_out = cfg.kv_lora_rank + cfg.qk_rope_head_dim;
        let kv_b_out = cfg.num_attention_heads * (cfg.qk_nope_head_dim + cfg.v_head_dim);
        let o_in = cfg.num_attention_heads * cfg.v_head_dim;

        let layers = (0..cfg.num_hidden_layers)
            .map(|_| {
                let (q_a, q_b, q_proj) = if let Some(qr) = cfg.q_lora_rank {
                    (
                        Some(LoraAdapter::init(r, h, qr, rng)),
                        Some(LoraAdapter::init(r, qr, q_out, rng)),
                        None,
                    )
                } else {
                    (None, None, Some(LoraAdapter::init(r, h, q_out, rng)))
                };
                MlaLoraLayer {
                    q_a,
                    q_b,
                    q_proj,
                    kv_a: Some(LoraAdapter::init(r, h, kv_a_out, rng)),
                    kv_b: Some(LoraAdapter::init(r, cfg.kv_lora_rank, kv_b_out, rng)),
                    o_proj: Some(LoraAdapter::init(r, o_in, h, rng)),
                }
            })
            .collect();
        Self { r, alpha, layers }
    }

    /// Create a zeroed LoRA set with the same shapes (used for accumulating gradients).
    pub fn zeros_like(&self) -> Self {
        let z = |opt: &Option<LoraAdapter>| opt.as_ref().map(|a| LoraAdapter::zeros(a.r, a.in_dim, a.out_dim));
        Self {
            r: self.r,
            alpha: self.alpha,
            layers: self
                .layers
                .iter()
                .map(|l| MlaLoraLayer {
                    q_a: z(&l.q_a),
                    q_b: z(&l.q_b),
                    q_proj: z(&l.q_proj),
                    kv_a: z(&l.kv_a),
                    kv_b: z(&l.kv_b),
                    o_proj: z(&l.o_proj),
                })
                .collect(),
        }
    }
}

// ----------------------------------------------------------------------------------------------- MLA KV Cache

/// Compressed MLA KV cache storing ONLY `[c_kv (kv_lora_rank), k_pe (qk_rope_head_dim)]` per token per layer.
///
/// Compared to standard MHA (which caches `[H_kv, qk_head_dim]` for K and `[H_kv, v_head_dim]` for V),
/// MLA caches only a single compressed latent vector plus a single shared RoPE key vector — 10x–70x smaller.
#[derive(Clone, Debug)]
pub struct MlaKvCache {
    pub num_layers: usize,
    pub kv_lora_rank: usize,
    pub qk_rope_head_dim: usize,
    /// Per layer: contiguous `[seq_len, kv_lora_rank + qk_rope_head_dim]`.
    pub layers: Vec<Vec<f32>>,
    pub seq_len: usize,
}

impl MlaKvCache {
    pub fn new(cfg: &DeepSeekV3Config) -> Self {
        Self {
            num_layers: cfg.num_hidden_layers,
            kv_lora_rank: cfg.kv_lora_rank,
            qk_rope_head_dim: cfg.qk_rope_head_dim,
            layers: vec![Vec::new(); cfg.num_hidden_layers],
            seq_len: 0,
        }
    }

    pub fn entry_dim(&self) -> usize {
        self.kv_lora_rank + self.qk_rope_head_dim
    }

    /// Append `n_tok` compressed `[c_kv, k_pe]` rows to layer `li`.
    pub fn append(&mut self, li: usize, compressed_kv: &[f32]) {
        let d = self.entry_dim();
        debug_assert_eq!(compressed_kv.len() % d, 0);
        self.layers[li].extend_from_slice(compressed_kv);
    }

    /// Advance the logical sequence length after all layers have appended `n_tok` tokens.
    pub fn advance(&mut self, n_tok: usize) {
        self.seq_len += n_tok;
    }

    /// Total bytes currently stored in f32.
    pub fn bytes_f32(&self) -> usize {
        self.layers.iter().map(|v| v.len() * 4).sum()
    }

    /// Equivalent bytes if stored in BF16 (2 bytes/element).
    pub fn bytes_bf16(&self) -> usize {
        self.layers.iter().map(|v| v.len() * 2).sum()
    }
}

// ----------------------------------------------------------------------------------------------- MLA Layer

/// Query projection path of MLA: low-rank compressed (V3/R1) or direct (V2-Lite).
#[derive(Clone, Debug)]
pub enum MlaQProj {
    /// `q_a_proj [q_lora_rank, hidden] -> RMSNorm -> q_b_proj [H * qk_head_dim, q_lora_rank]`.
    Lora {
        q_a_proj: Vec<f32>,
        q_a_layernorm: Vec<f32>,
        q_b_proj: Vec<f32>,
        q_lora_rank: usize,
    },
    /// Direct `q_proj [H * qk_head_dim, hidden]`.
    Direct {
        q_proj: Vec<f32>,
    },
}

/// Multi-Head Latent Attention (MLA) layer.
#[derive(Clone, Debug)]
pub struct MlaLayer {
    pub hidden_size: usize,
    pub num_heads: usize,
    pub kv_lora_rank: usize,
    pub qk_nope_head_dim: usize,
    pub qk_rope_head_dim: usize,
    pub v_head_dim: usize,
    pub rms_norm_eps: f32,
    pub attn_scale: f32,
    pub rope_cs_scale: f32,
    pub rope_inv_freq: Vec<f32>,
    pub q_path: MlaQProj,
    /// `[kv_lora_rank + qk_rope_head_dim, hidden_size]`
    pub kv_a_proj_with_mqa: Vec<f32>,
    /// `[kv_lora_rank]`
    pub kv_a_layernorm: Vec<f32>,
    /// `[num_heads * (qk_nope_head_dim + v_head_dim), kv_lora_rank]`
    pub kv_b_proj: Vec<f32>,
    /// `[hidden_size, num_heads * v_head_dim]`
    pub o_proj: Vec<f32>,
}

/// Saved activations from one MLA forward pass (for exact backward).
struct MlaSaved {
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
    k_nope: Vec<f32>,
    v: Vec<f32>,
    attn_probs: Vec<f32>,
    ctx: Vec<f32>,
}

impl MlaLayer {
    pub fn random(cfg: &DeepSeekV3Config, rng: &mut Rng) -> Self {
        let h = cfg.hidden_size;
        let nh = cfg.num_attention_heads;
        let qk_d = cfg.qk_head_dim();
        let scale = 0.08;
        let q_path = if let Some(qr) = cfg.q_lora_rank {
            MlaQProj::Lora {
                q_a_proj: rand_weight(rng, qr * h, scale),
                q_a_layernorm: vec![1.0; qr],
                q_b_proj: rand_weight(rng, nh * qk_d * qr, scale),
                q_lora_rank: qr,
            }
        } else {
            MlaQProj::Direct {
                q_proj: rand_weight(rng, nh * qk_d * h, scale),
            }
        };
        let kv_a_out = cfg.kv_lora_rank + cfg.qk_rope_head_dim;
        let kv_b_out = nh * (cfg.qk_nope_head_dim + cfg.v_head_dim);
        Self {
            hidden_size: h,
            num_heads: nh,
            kv_lora_rank: cfg.kv_lora_rank,
            qk_nope_head_dim: cfg.qk_nope_head_dim,
            qk_rope_head_dim: cfg.qk_rope_head_dim,
            v_head_dim: cfg.v_head_dim,
            rms_norm_eps: cfg.rms_norm_eps,
            attn_scale: cfg.attn_scale(),
            rope_cs_scale: cfg.rope_cos_sin_scale(),
            rope_inv_freq: cfg.rope_inv_freq(),
            q_path,
            kv_a_proj_with_mqa: rand_weight(rng, kv_a_out * h, scale),
            kv_a_layernorm: vec![1.0; cfg.kv_lora_rank],
            kv_b_proj: rand_weight(rng, kv_b_out * cfg.kv_lora_rank, scale),
            o_proj: rand_weight(rng, h * nh * cfg.v_head_dim, scale),
        }
    }

    pub fn qk_head_dim(&self) -> usize {
        self.qk_nope_head_dim + self.qk_rope_head_dim
    }

    /// Forward pass with optional compressed `MlaKvCache` and optional LoRA adapters.
    ///
    /// When `cache` is `Some((cache, layer_idx))`, appends `[c_kv, k_pe]` for the new tokens
    /// at `pos_offset = cache.seq_len` and attends over all `0..=(pos_offset + t)`.
    pub fn forward(
        &self,
        x: &[f32],
        n_tok: usize,
        cache: Option<(&mut MlaKvCache, usize)>,
        lora: Option<&MlaLoraLayer>,
        lora_scale: f32,
    ) -> Vec<f32> {
        let (out, _) = self.forward_inner(x, n_tok, cache, lora, lora_scale, false);
        out
    }

    fn forward_inner(
        &self,
        x: &[f32],
        n_tok: usize,
        cache: Option<(&mut MlaKvCache, usize)>,
        lora: Option<&MlaLoraLayer>,
        lora_scale: f32,
        save: bool,
    ) -> (Vec<f32>, Option<MlaSaved>) {
        let h = self.hidden_size;
        let nh = self.num_heads;
        let d_nope = self.qk_nope_head_dim;
        let d_rope = self.qk_rope_head_dim;
        let d_qk = d_nope + d_rope;
        let d_v = self.v_head_dim;
        let r_kv = self.kv_lora_rank;
        let pos_offset = cache.as_ref().map(|(c, _)| c.seq_len).unwrap_or(0);

        // 1. Query projection
        let mut q_lat = Vec::new();
        let mut q_lat_inv = Vec::new();
        let mut q_lat_norm = Vec::new();
        let q_full = match &self.q_path {
            MlaQProj::Lora { q_a_proj, q_a_layernorm, q_b_proj, q_lora_rank } => {
                let qr = *q_lora_rank;
                let ql = linear_lora_fwd(x, q_a_proj, lora.and_then(|l| l.q_a.as_ref()), lora_scale, n_tok, qr, h);
                let mut qln = vec![0.0f32; n_tok * qr];
                let mut inv = vec![0.0f32; n_tok];
                rmsnorm_rows(&ql, q_a_layernorm, n_tok, qr, self.rms_norm_eps, &mut qln, &mut inv);
                let q = linear_lora_fwd(&qln, q_b_proj, lora.and_then(|l| l.q_b.as_ref()), lora_scale, n_tok, nh * d_qk, qr);
                if save {
                    q_lat = ql;
                    q_lat_inv = inv;
                    q_lat_norm = qln;
                }
                q
            }
            MlaQProj::Direct { q_proj } => {
                linear_lora_fwd(x, q_proj, lora.and_then(|l| l.q_proj.as_ref()), lora_scale, n_tok, nh * d_qk, h)
            }
        };

        // Split q_full into q_nope [n_tok, nh, d_nope] and q_rope [n_tok, nh, d_rope], apply RoPE to q_rope.
        let mut q_nope = vec![0.0f32; n_tok * nh * d_nope];
        let mut q_rope = vec![0.0f32; n_tok * nh * d_rope];
        let mut cos = vec![0.0f32; d_rope / 2];
        let mut sin = vec![0.0f32; d_rope / 2];
        let cs_scale = self.rope_cs_scale;
        for t in 0..n_tok {
            rope_cs(&self.rope_inv_freq, pos_offset + t, &mut cos, &mut sin);
            if cs_scale != 1.0 {
                for v in &mut cos { *v *= cs_scale; }
                for v in &mut sin { *v *= cs_scale; }
            }
            for head in 0..nh {
                let src = &q_full[(t * nh + head) * d_qk..(t * nh + head + 1) * d_qk];
                q_nope[(t * nh + head) * d_nope..(t * nh + head + 1) * d_nope].copy_from_slice(&src[..d_nope]);
                let qr = &mut q_rope[(t * nh + head) * d_rope..(t * nh + head + 1) * d_rope];
                qr.copy_from_slice(&src[d_nope..]);
                rope_apply_interleaved(qr, &cos, &sin);
            }
        }

        // 2. KV latent compression: kv_a_proj_with_mqa -> [c_kv_raw (r_kv), k_pe (d_rope)]
        let kv_a_dim = r_kv + d_rope;
        let kv_a = linear_lora_fwd(
            x,
            &self.kv_a_proj_with_mqa,
            lora.and_then(|l| l.kv_a.as_ref()),
            lora_scale,
            n_tok,
            kv_a_dim,
            h,
        );
        let mut c_kv_raw = vec![0.0f32; n_tok * r_kv];
        let mut k_pe_new = vec![0.0f32; n_tok * d_rope];
        for t in 0..n_tok {
            let row = &kv_a[t * kv_a_dim..(t + 1) * kv_a_dim];
            c_kv_raw[t * r_kv..(t + 1) * r_kv].copy_from_slice(&row[..r_kv]);
            let kp = &mut k_pe_new[t * d_rope..(t + 1) * d_rope];
            kp.copy_from_slice(&row[r_kv..]);
            rope_cs(&self.rope_inv_freq, pos_offset + t, &mut cos, &mut sin);
            if cs_scale != 1.0 {
                for v in &mut cos { *v *= cs_scale; }
                for v in &mut sin { *v *= cs_scale; }
            }
            rope_apply_interleaved(kp, &cos, &sin);
        }
        let mut c_kv_new = vec![0.0f32; n_tok * r_kv];
        let mut c_kv_inv = vec![0.0f32; n_tok];
        rmsnorm_rows(&c_kv_raw, &self.kv_a_layernorm, n_tok, r_kv, self.rms_norm_eps, &mut c_kv_new, &mut c_kv_inv);

        // 3. Cache ONLY compressed [c_kv, k_pe] and gather full sequence [0..total_seq].
        let (total_seq, c_kv_all, k_pe_all) = if let Some((c, li)) = cache {
            let mut packed = vec![0.0f32; n_tok * kv_a_dim];
            for t in 0..n_tok {
                packed[t * kv_a_dim..t * kv_a_dim + r_kv].copy_from_slice(&c_kv_new[t * r_kv..(t + 1) * r_kv]);
                packed[t * kv_a_dim + r_kv..(t + 1) * kv_a_dim].copy_from_slice(&k_pe_new[t * d_rope..(t + 1) * d_rope]);
            }
            c.append(li, &packed);
            let tot = pos_offset + n_tok;
            let buf = &c.layers[li];
            let mut c_all = vec![0.0f32; tot * r_kv];
            let mut kp_all = vec![0.0f32; tot * d_rope];
            for s in 0..tot {
                c_all[s * r_kv..(s + 1) * r_kv].copy_from_slice(&buf[s * kv_a_dim..s * kv_a_dim + r_kv]);
                kp_all[s * d_rope..(s + 1) * d_rope].copy_from_slice(&buf[s * kv_a_dim + r_kv..(s + 1) * kv_a_dim]);
            }
            (tot, c_all, kp_all)
        } else {
            (n_tok, c_kv_new, k_pe_new)
        };

        // 4. Expand c_kv via kv_b_proj into k_nope [total_seq, nh, d_nope] and v [total_seq, nh, d_v].
        let kv_b_out = nh * (d_nope + d_v);
        let kv_exp = linear_lora_fwd(
            &c_kv_all,
            &self.kv_b_proj,
            lora.and_then(|l| l.kv_b.as_ref()),
            lora_scale,
            total_seq,
            kv_b_out,
            r_kv,
        );
        let mut k_nope = vec![0.0f32; total_seq * nh * d_nope];
        let mut v = vec![0.0f32; total_seq * nh * d_v];
        for s in 0..total_seq {
            for head in 0..nh {
                let src = &kv_exp[(s * nh + head) * (d_nope + d_v)..(s * nh + head + 1) * (d_nope + d_v)];
                k_nope[(s * nh + head) * d_nope..(s * nh + head + 1) * d_nope].copy_from_slice(&src[..d_nope]);
                v[(s * nh + head) * d_v..(s * nh + head + 1) * d_v].copy_from_slice(&src[d_nope..]);
            }
        }

        // 5. Scaled dot-product causal attention: scale = 1 / sqrt(d_nope + d_rope).
        let scale = self.attn_scale;
        let mut ctx = vec![0.0f32; n_tok * nh * d_v];
        let mut attn_probs = if save { vec![0.0f32; nh * n_tok * total_seq] } else { Vec::new() };
        let mut scores = vec![0.0f32; total_seq];

        for head in 0..nh {
            for t in 0..n_tok {
                let q_pos = pos_offset + t;
                let qn = &q_nope[(t * nh + head) * d_nope..(t * nh + head + 1) * d_nope];
                let qr = &q_rope[(t * nh + head) * d_rope..(t * nh + head + 1) * d_rope];

                let mut max_s = f32::NEG_INFINITY;
                for s in 0..=q_pos {
                    let kn = &k_nope[(s * nh + head) * d_nope..(s * nh + head + 1) * d_nope];
                    let kp = &k_pe_all[s * d_rope..(s + 1) * d_rope];
                    let mut dot = 0.0f32;
                    for i in 0..d_nope {
                        dot += qn[i] * kn[i];
                    }
                    for i in 0..d_rope {
                        dot += qr[i] * kp[i];
                    }
                    let sc = dot * scale;
                    scores[s] = sc;
                    if sc > max_s {
                        max_s = sc;
                    }
                }
                let mut sum_e = 0.0f32;
                for s in 0..=q_pos {
                    let e = (scores[s] - max_s).exp();
                    scores[s] = e;
                    sum_e += e;
                }
                let inv_sum = 1.0 / sum_e;
                let out_head = &mut ctx[(t * nh + head) * d_v..(t * nh + head + 1) * d_v];
                for s in 0..=q_pos {
                    let p = scores[s] * inv_sum;
                    if save {
                        attn_probs[(head * n_tok + t) * total_seq + s] = p;
                    }
                    let vs = &v[(s * nh + head) * d_v..(s * nh + head + 1) * d_v];
                    for i in 0..d_v {
                        out_head[i] += p * vs[i];
                    }
                }
            }
        }

        // 6. Output projection: ctx [n_tok, nh * d_v] -> out [n_tok, h]
        let out = linear_lora_fwd(
            &ctx,
            &self.o_proj,
            lora.and_then(|l| l.o_proj.as_ref()),
            lora_scale,
            n_tok,
            h,
            nh * d_v,
        );

        let saved = if save {
            Some(MlaSaved {
                x: x.to_vec(),
                q_lat,
                q_lat_inv,
                q_lat_norm,
                q_nope,
                q_rope,
                c_kv_raw,
                c_kv_inv,
                c_kv: c_kv_all,
                k_pe: k_pe_all,
                k_nope,
                v,
                attn_probs,
                ctx,
            })
        } else {
            None
        };
        (out, saved)
    }

    /// Exact backward pass of MLA (no KV cache, full sequence `0..n_tok`).
    /// Accumulates input gradient into `dx` and LoRA gradients into `lora_grad`.
    fn backward(
        &self,
        saved: &MlaSaved,
        dout: &[f32],
        n_tok: usize,
        lora: Option<&MlaLoraLayer>,
        mut lora_grad: Option<&mut MlaLoraLayer>,
        lora_scale: f32,
        dx: &mut [f32],
    ) {
        let h = self.hidden_size;
        let nh = self.num_heads;
        let d_nope = self.qk_nope_head_dim;
        let d_rope = self.qk_rope_head_dim;
        let d_qk = d_nope + d_rope;
        let d_v = self.v_head_dim;
        let r_kv = self.kv_lora_rank;
        let scale = self.attn_scale;
        let cs_scale = self.rope_cs_scale;

        // 6. o_proj backward
        let mut dctx = vec![0.0f32; n_tok * nh * d_v];
        linear_lora_bwd(
            &saved.ctx,
            &self.o_proj,
            lora.and_then(|l| l.o_proj.as_ref()),
            lora_grad.as_deref_mut().and_then(|g| g.o_proj.as_mut()),
            lora_scale,
            dout,
            n_tok,
            h,
            nh * d_v,
            &mut dctx,
        );

        // 5. Attention backward
        let mut dq_nope = vec![0.0f32; n_tok * nh * d_nope];
        let mut dq_rope = vec![0.0f32; n_tok * nh * d_rope];
        let mut dk_nope = vec![0.0f32; n_tok * nh * d_nope];
        let mut dk_pe = vec![0.0f32; n_tok * d_rope];
        let mut dv = vec![0.0f32; n_tok * nh * d_v];
        let mut dprob = vec![0.0f32; n_tok];

        for head in 0..nh {
            for t in 0..n_tok {
                let dc = &dctx[(t * nh + head) * d_v..(t * nh + head + 1) * d_v];
                let probs = &saved.attn_probs[(head * n_tok + t) * n_tok..(head * n_tok + t + 1) * n_tok];
                let mut dot_p = 0.0f32;
                for s in 0..=t {
                    let p = probs[s];
                    let vs = &saved.v[(s * nh + head) * d_v..(s * nh + head + 1) * d_v];
                    let dvs = &mut dv[(s * nh + head) * d_v..(s * nh + head + 1) * d_v];
                    let mut dp = 0.0f32;
                    for i in 0..d_v {
                        dp += dc[i] * vs[i];
                        dvs[i] += p * dc[i];
                    }
                    dprob[s] = dp;
                    dot_p += p * dp;
                }
                let qn = &saved.q_nope[(t * nh + head) * d_nope..(t * nh + head + 1) * d_nope];
                let qr = &saved.q_rope[(t * nh + head) * d_rope..(t * nh + head + 1) * d_rope];
                let dqn = &mut dq_nope[(t * nh + head) * d_nope..(t * nh + head + 1) * d_nope];
                let dqr = &mut dq_rope[(t * nh + head) * d_rope..(t * nh + head + 1) * d_rope];
                for s in 0..=t {
                    let ds = probs[s] * (dprob[s] - dot_p) * scale;
                    let kn = &saved.k_nope[(s * nh + head) * d_nope..(s * nh + head + 1) * d_nope];
                    let dkn = &mut dk_nope[(s * nh + head) * d_nope..(s * nh + head + 1) * d_nope];
                    for i in 0..d_nope {
                        dqn[i] += ds * kn[i];
                        dkn[i] += ds * qn[i];
                    }
                    let kp = &saved.k_pe[s * d_rope..(s + 1) * d_rope];
                    let dkp = &mut dk_pe[s * d_rope..(s + 1) * d_rope];
                    for i in 0..d_rope {
                        dqr[i] += ds * kp[i];
                        dkp[i] += ds * qr[i];
                    }
                }
            }
        }

        // 4. kv_b_proj backward: pack [dk_nope, dv] -> dc_kv
        let kv_b_out = nh * (d_nope + d_v);
        let mut dkv_exp = vec![0.0f32; n_tok * kv_b_out];
        for s in 0..n_tok {
            for head in 0..nh {
                let dst = &mut dkv_exp[(s * nh + head) * (d_nope + d_v)..(s * nh + head + 1) * (d_nope + d_v)];
                dst[..d_nope].copy_from_slice(&dk_nope[(s * nh + head) * d_nope..(s * nh + head + 1) * d_nope]);
                dst[d_nope..].copy_from_slice(&dv[(s * nh + head) * d_v..(s * nh + head + 1) * d_v]);
            }
        }
        let mut dc_kv = vec![0.0f32; n_tok * r_kv];
        linear_lora_bwd(
            &saved.c_kv,
            &self.kv_b_proj,
            lora.and_then(|l| l.kv_b.as_ref()),
            lora_grad.as_deref_mut().and_then(|g| g.kv_b.as_mut()),
            lora_scale,
            &dkv_exp,
            n_tok,
            kv_b_out,
            r_kv,
            &mut dc_kv,
        );

        // 3 & 2. kv_a_layernorm backward + RoPE backward on dk_pe -> kv_a_proj_with_mqa backward
        let mut dc_kv_raw = vec![0.0f32; n_tok * r_kv];
        rmsnorm_rows_bwd(&saved.c_kv_raw, &self.kv_a_layernorm, &saved.c_kv_inv, &dc_kv, n_tok, r_kv, &mut dc_kv_raw);
        let mut cos = vec![0.0f32; d_rope / 2];
        let mut sin = vec![0.0f32; d_rope / 2];
        let kv_a_dim = r_kv + d_rope;
        let mut dkv_a = vec![0.0f32; n_tok * kv_a_dim];
        for t in 0..n_tok {
            rope_cs(&self.rope_inv_freq, t, &mut cos, &mut sin);
            if cs_scale != 1.0 {
                for v in &mut cos { *v *= cs_scale; }
                for v in &mut sin { *v *= cs_scale; }
            }
            rope_apply_interleaved_bwd(&mut dk_pe[t * d_rope..(t + 1) * d_rope], &cos, &sin);
            dkv_a[t * kv_a_dim..t * kv_a_dim + r_kv].copy_from_slice(&dc_kv_raw[t * r_kv..(t + 1) * r_kv]);
            dkv_a[t * kv_a_dim + r_kv..(t + 1) * kv_a_dim].copy_from_slice(&dk_pe[t * d_rope..(t + 1) * d_rope]);
        }
        linear_lora_bwd(
            &saved.x,
            &self.kv_a_proj_with_mqa,
            lora.and_then(|l| l.kv_a.as_ref()),
            lora_grad.as_deref_mut().and_then(|g| g.kv_a.as_mut()),
            lora_scale,
            &dkv_a,
            n_tok,
            kv_a_dim,
            h,
            dx,
        );

        // 1. RoPE backward on dq_rope -> pack dq_full -> Q path backward
        let mut dq_full = vec![0.0f32; n_tok * nh * d_qk];
        for t in 0..n_tok {
            rope_cs(&self.rope_inv_freq, t, &mut cos, &mut sin);
            if cs_scale != 1.0 {
                for v in &mut cos { *v *= cs_scale; }
                for v in &mut sin { *v *= cs_scale; }
            }
            for head in 0..nh {
                let dqr = &mut dq_rope[(t * nh + head) * d_rope..(t * nh + head + 1) * d_rope];
                rope_apply_interleaved_bwd(dqr, &cos, &sin);
                let dst = &mut dq_full[(t * nh + head) * d_qk..(t * nh + head + 1) * d_qk];
                dst[..d_nope].copy_from_slice(&dq_nope[(t * nh + head) * d_nope..(t * nh + head + 1) * d_nope]);
                dst[d_nope..].copy_from_slice(dqr);
            }
        }
        match &self.q_path {
            MlaQProj::Lora { q_a_proj, q_a_layernorm, q_b_proj, q_lora_rank } => {
                let qr = *q_lora_rank;
                let mut dq_lat_norm = vec![0.0f32; n_tok * qr];
                linear_lora_bwd(
                    &saved.q_lat_norm,
                    q_b_proj,
                    lora.and_then(|l| l.q_b.as_ref()),
                    lora_grad.as_deref_mut().and_then(|g| g.q_b.as_mut()),
                    lora_scale,
                    &dq_full,
                    n_tok,
                    nh * d_qk,
                    qr,
                    &mut dq_lat_norm,
                );
                let mut dq_lat = vec![0.0f32; n_tok * qr];
                rmsnorm_rows_bwd(&saved.q_lat, q_a_layernorm, &saved.q_lat_inv, &dq_lat_norm, n_tok, qr, &mut dq_lat);
                linear_lora_bwd(
                    &saved.x,
                    q_a_proj,
                    lora.and_then(|l| l.q_a.as_ref()),
                    lora_grad.as_deref_mut().and_then(|g| g.q_a.as_mut()),
                    lora_scale,
                    &dq_lat,
                    n_tok,
                    qr,
                    h,
                    dx,
                );
            }
            MlaQProj::Direct { q_proj } => {
                linear_lora_bwd(
                    &saved.x,
                    q_proj,
                    lora.and_then(|l| l.q_proj.as_ref()),
                    lora_grad.as_deref_mut().and_then(|g| g.q_proj.as_mut()),
                    lora_scale,
                    &dq_full,
                    n_tok,
                    nh * d_qk,
                    h,
                    dx,
                );
            }
        }
    }
}

// ----------------------------------------------------------------------------------------------- SwiGLU & DeepSeek MoE

/// Dense SwiGLU MLP: `(silu(x @ gate^T) * (x @ up^T)) @ down^T`.
#[derive(Clone, Debug)]
pub struct SwiGluMlp {
    pub hidden_size: usize,
    pub intermediate_size: usize,
    /// `[intermediate_size, hidden_size]`
    pub gate_proj: Vec<f32>,
    /// `[intermediate_size, hidden_size]`
    pub up_proj: Vec<f32>,
    /// `[hidden_size, intermediate_size]`
    pub down_proj: Vec<f32>,
}

impl SwiGluMlp {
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
        let mut gate = vec![0.0f32; n_tok * im];
        let mut up = vec![0.0f32; n_tok * im];
        linear_fwd(x, &self.gate_proj, n_tok, im, h, &mut gate);
        linear_fwd(x, &self.up_proj, n_tok, im, h, &mut up);
        let mut act = vec![0.0f32; n_tok * im];
        for i in 0..n_tok * im {
            act[i] = silu(gate[i]) * up[i];
        }
        let mut out = vec![0.0f32; n_tok * h];
        linear_fwd(&act, &self.down_proj, n_tok, h, im, &mut out);
        out
    }

    /// Backward through frozen SwiGLU MLP: accumulates into `dx`.
    pub fn backward(&self, x: &[f32], dout: &[f32], n_tok: usize, dx: &mut [f32]) {
        let (h, im) = (self.hidden_size, self.intermediate_size);
        let mut gate = vec![0.0f32; n_tok * im];
        let mut up = vec![0.0f32; n_tok * im];
        linear_fwd(x, &self.gate_proj, n_tok, im, h, &mut gate);
        linear_fwd(x, &self.up_proj, n_tok, im, h, &mut up);

        let mut dact = vec![0.0f32; n_tok * im];
        sgemm(false, false, n_tok, im, h, 1.0, dout, &self.down_proj, 0.0, &mut dact);

        let mut dgate = vec![0.0f32; n_tok * im];
        let mut dup = vec![0.0f32; n_tok * im];
        for i in 0..n_tok * im {
            let g = gate[i];
            let s = sigmoid(g);
            let sg = g * s;
            let dsilu = s * (1.0 + g * (1.0 - s));
            dgate[i] = dact[i] * up[i] * dsilu;
            dup[i] = dact[i] * sg;
        }
        sgemm(false, false, n_tok, h, im, 1.0, &dgate, &self.gate_proj, 1.0, dx);
        sgemm(false, false, n_tok, h, im, 1.0, &dup, &self.up_proj, 1.0, dx);
    }
}

/// Output of DeepSeek group-limited routing.
#[derive(Clone, Debug)]
pub struct RouteResult {
    /// Unbiased router scores `[n_tok, n_routed_experts]` (after sigmoid or softmax).
    pub scores: Vec<f32>,
    /// Selected expert indices `[n_tok, top_k]`.
    pub indices: Vec<usize>,
    /// Final routing weights `[n_tok, top_k]` (after optional renormalization and `routed_scaling_factor`).
    pub weights: Vec<f32>,
}

/// DeepSeek-V3 / V2 group-limited routing:
/// 1. Compute `scores` via `Sigmoid` or `Softmax`.
/// 2. Add optional `e_score_correction_bias` to form `choice_scores` (selection only).
/// 3. Partition experts into `n_group` groups, score each group (sum of top-2 for `Sigmoid`, max for `Softmax`),
///    and keep the top `topk_group` groups.
/// 4. Pick top `k` experts across the kept groups by `choice_scores`.
/// 5. Gather unbiased `scores` for the selected experts, optionally normalize (`norm_topk_prob`),
///    and multiply by `routed_scaling_factor`.
#[allow(clippy::too_many_arguments)]
pub fn route_group_limited(
    logits: &[f32],
    n_tok: usize,
    n_experts: usize,
    top_k: usize,
    n_group: usize,
    topk_group: usize,
    scoring: ScoringFunc,
    bias: Option<&[f32]>,
    norm_topk_prob: bool,
    routed_scaling_factor: f32,
) -> RouteResult {
    let group_size = n_experts / n_group;
    let mut scores = vec![0.0f32; n_tok * n_experts];
    let mut indices = vec![0usize; n_tok * top_k];
    let mut weights = vec![0.0f32; n_tok * top_k];

    let mut choice = vec![0.0f32; n_experts];
    let mut group_scores = vec![(0usize, 0.0f32); n_group];
    let mut candidates: Vec<(usize, f32)> = Vec::with_capacity(topk_group * group_size);

    for t in 0..n_tok {
        let l = &logits[t * n_experts..(t + 1) * n_experts];
        let sc = &mut scores[t * n_experts..(t + 1) * n_experts];
        match scoring {
            ScoringFunc::Sigmoid => {
                for e in 0..n_experts {
                    sc[e] = sigmoid(l[e]);
                }
            }
            ScoringFunc::Softmax => {
                let m = l.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
                let mut s = 0.0f32;
                for e in 0..n_experts {
                    sc[e] = (l[e] - m).exp();
                    s += sc[e];
                }
                let inv = 1.0 / s;
                for e in 0..n_experts {
                    sc[e] *= inv;
                }
            }
        }
        for e in 0..n_experts {
            choice[e] = sc[e] + bias.map_or(0.0, |b| b[e]);
        }

        // Score each group
        for g in 0..n_group {
            let start = g * group_size;
            let end = start + group_size;
            let gs = match scoring {
                ScoringFunc::Sigmoid if group_size >= 2 => {
                    let mut top1 = f32::NEG_INFINITY;
                    let mut top2 = f32::NEG_INFINITY;
                    for &v in &choice[start..end] {
                        if v > top1 {
                            top2 = top1;
                            top1 = v;
                        } else if v > top2 {
                            top2 = v;
                        }
                    }
                    top1 + top2
                }
                _ => choice[start..end].iter().cloned().fold(f32::NEG_INFINITY, f32::max),
            };
            group_scores[g] = (g, gs);
        }
        group_scores.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(Ordering::Equal).then(a.0.cmp(&b.0)));

        // Collect experts from top `topk_group` groups
        candidates.clear();
        for &(g, _) in group_scores.iter().take(topk_group) {
            let start = g * group_size;
            for e in start..start + group_size {
                candidates.push((e, choice[e]));
            }
        }
        candidates.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(Ordering::Equal).then(a.0.cmp(&b.0)));

        // Gather unbiased scores for top_k experts
        let mut denom = 0.0f32;
        for j in 0..top_k {
            let e = candidates[j].0;
            indices[t * top_k + j] = e;
            weights[t * top_k + j] = sc[e];
            denom += sc[e];
        }
        if norm_topk_prob && top_k > 1 {
            let inv = 1.0 / (denom + 1e-20);
            for j in 0..top_k {
                weights[t * top_k + j] *= inv;
            }
        }
        for j in 0..top_k {
            weights[t * top_k + j] *= routed_scaling_factor;
        }
    }

    RouteResult { scores, indices, weights }
}

/// DeepSeek MoE layer: group-limited sigmoid/softmax routed experts + always-active shared experts.
#[derive(Clone, Debug)]
pub struct DeepSeekMoeLayer {
    pub hidden_size: usize,
    pub n_routed_experts: usize,
    pub n_shared_experts: usize,
    pub num_experts_per_tok: usize,
    pub n_group: usize,
    pub topk_group: usize,
    pub scoring_func: ScoringFunc,
    pub norm_topk_prob: bool,
    pub routed_scaling_factor: f32,
    /// Router weight `[n_routed_experts, hidden_size]`.
    pub gate_weight: Vec<f32>,
    /// Optional auxiliary-loss-free load balancing bias `[n_routed_experts]` (DeepSeek-V3/R1).
    pub e_score_correction_bias: Option<Vec<f32>>,
    /// Routed experts (`len == n_routed_experts`).
    pub experts: Vec<SwiGluMlp>,
    /// Combined shared experts MLP with intermediate size `n_shared_experts * moe_intermediate_size`.
    pub shared_experts: Option<SwiGluMlp>,
}

impl DeepSeekMoeLayer {
    pub fn random(cfg: &DeepSeekV3Config, rng: &mut Rng) -> Self {
        let h = cfg.hidden_size;
        let e = cfg.n_routed_experts;
        let im = cfg.moe_intermediate_size;
        let experts = (0..e).map(|_| SwiGluMlp::random(h, im, rng)).collect();
        let shared_experts = if cfg.n_shared_experts > 0 {
            Some(SwiGluMlp::random(h, cfg.n_shared_experts * im, rng))
        } else {
            None
        };
        let bias = if cfg.scoring_func == ScoringFunc::Sigmoid {
            Some(rand_weight(rng, e, 0.05))
        } else {
            None
        };
        Self {
            hidden_size: h,
            n_routed_experts: e,
            n_shared_experts: cfg.n_shared_experts,
            num_experts_per_tok: cfg.num_experts_per_tok,
            n_group: cfg.n_group,
            topk_group: cfg.topk_group,
            scoring_func: cfg.scoring_func,
            norm_topk_prob: cfg.norm_topk_prob,
            routed_scaling_factor: cfg.routed_scaling_factor,
            gate_weight: rand_weight(rng, e * h, 0.08),
            e_score_correction_bias: bias,
            experts,
            shared_experts,
        }
    }

    /// Forward pass: routed experts SwiGLU sum + shared experts SwiGLU MLP.
    pub fn forward(&self, x: &[f32], n_tok: usize) -> Vec<f32> {
        let (out, _) = self.forward_with_route(x, n_tok);
        out
    }

    pub fn forward_with_route(&self, x: &[f32], n_tok: usize) -> (Vec<f32>, RouteResult) {
        let h = self.hidden_size;
        let e = self.n_routed_experts;
        let k = self.num_experts_per_tok;

        let mut logits = vec![0.0f32; n_tok * e];
        linear_fwd(x, &self.gate_weight, n_tok, e, h, &mut logits);
        let route = route_group_limited(
            &logits,
            n_tok,
            e,
            k,
            self.n_group,
            self.topk_group,
            self.scoring_func,
            self.e_score_correction_bias.as_deref(),
            self.norm_topk_prob,
            self.routed_scaling_factor,
        );

        let mut out = vec![0.0f32; n_tok * h];
        for t in 0..n_tok {
            let xt = &x[t * h..(t + 1) * h];
            let ot = &mut out[t * h..(t + 1) * h];
            for j in 0..k {
                let eid = route.indices[t * k + j];
                let w = route.weights[t * k + j];
                let y = self.experts[eid].forward(xt, 1);
                for i in 0..h {
                    ot[i] += w * y[i];
                }
            }
        }

        if let Some(shared) = &self.shared_experts {
            let y_shared = shared.forward(x, n_tok);
            for i in 0..n_tok * h {
                out[i] += y_shared[i];
            }
        }
        (out, route)
    }

    /// Exact backward through frozen MoE layer (routed experts + router + shared experts).
    pub fn backward(&self, x: &[f32], route: &RouteResult, dout: &[f32], n_tok: usize, dx: &mut [f32]) {
        let h = self.hidden_size;
        let e = self.n_routed_experts;
        let k = self.num_experts_per_tok;

        if let Some(shared) = &self.shared_experts {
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

            // Backprop through routed_scaling_factor and optional norm_topk_prob
            let sc_row = &route.scores[t * e..(t + 1) * e];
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

            // Backprop through scoring_func (Sigmoid or Softmax)
            let dl = &mut dlogits[t * e..(t + 1) * e];
            match self.scoring_func {
                ScoringFunc::Sigmoid => {
                    for j in 0..k {
                        let eid = route.indices[t * k + j];
                        let s = sc_row[eid];
                        dl[eid] += dsc_sel[j] * s * (1.0 - s);
                    }
                }
                ScoringFunc::Softmax => {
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

// ----------------------------------------------------------------------------------------------- Full Model

/// FFN block of a DeepSeek decoder layer: dense SwiGLU MLP (first `first_k_dense_replace` layers) or MoE.
#[derive(Clone, Debug)]
pub enum DeepSeekFfn {
    Dense(SwiGluMlp),
    Moe(DeepSeekMoeLayer),
}

/// One DeepSeek-V3 / V2 decoder layer (pre-norm MLA + pre-norm Dense/MoE FFN).
#[derive(Clone, Debug)]
pub struct DeepSeekDecoderLayer {
    pub input_layernorm: Vec<f32>,
    pub self_attn: MlaLayer,
    pub post_attention_layernorm: Vec<f32>,
    pub ffn: DeepSeekFfn,
}

/// Full DeepSeek-V3 / R1 / V2-Lite language model.
#[derive(Clone, Debug)]
pub struct DeepSeekV3Model {
    pub cfg: DeepSeekV3Config,
    /// `[vocab_size, hidden_size]`
    pub embed_tokens: Vec<f32>,
    pub layers: Vec<DeepSeekDecoderLayer>,
    /// Final RMSNorm weight `[hidden_size]`
    pub norm: Vec<f32>,
    /// `[vocab_size, hidden_size]`
    pub lm_head: Vec<f32>,
}

struct LayerSaved {
    h_in: Vec<f32>,
    inv1: Vec<f32>,
    mla: MlaSaved,
    h_mid: Vec<f32>,
    inv2: Vec<f32>,
    x_norm2: Vec<f32>,
    route: Option<RouteResult>,
}

fn load_st_tensor(st: &StCollection, name: &str, expected_shape: &[usize]) -> Result<Vec<f32>, String> {
    let file = st.file_of(name)?;
    let info = file
        .info(name)
        .ok_or_else(|| format!("tensor '{name}' not found in checkpoint {}", st.dir.display()))?;
    if info.shape.as_slice() != expected_shape {
        return Err(format!(
            "tensor '{name}': shape mismatch: expected {:?}, got {:?}",
            expected_shape, info.shape
        ));
    }
    file.read_f32(name)
}

fn load_st_linear(st: &StCollection, name: &str, rows: usize, cols: usize) -> Result<Vec<f32>, String> {
    st.read_f32_linear(name, rows, cols)
}

impl DeepSeekV3Model {
    /// Construct a tiny randomly initialized DeepSeek-V3/V2 model for testing and verification.
    pub fn random_tiny(cfg: DeepSeekV3Config, seed: u64) -> Self {
        let mut rng = Rng::new(seed);
        let h = cfg.hidden_size;
        let embed_tokens = rand_weight(&mut rng, cfg.vocab_size * h, 0.1);
        let layers = (0..cfg.num_hidden_layers)
            .map(|li| {
                let ffn = if cfg.is_moe_layer(li) {
                    DeepSeekFfn::Moe(DeepSeekMoeLayer::random(&cfg, &mut rng))
                } else {
                    DeepSeekFfn::Dense(SwiGluMlp::random(h, cfg.intermediate_size, &mut rng))
                };
                DeepSeekDecoderLayer {
                    input_layernorm: vec![1.0; h],
                    self_attn: MlaLayer::random(&cfg, &mut rng),
                    post_attention_layernorm: vec![1.0; h],
                    ffn,
                }
            })
            .collect();
        let norm = vec![1.0; h];
        let lm_head = if cfg.tie_word_embeddings {
            embed_tokens.clone()
        } else {
            rand_weight(&mut rng, cfg.vocab_size * h, 0.08)
        };
        Self { cfg, embed_tokens, layers, norm, lm_head }
    }

    /// Load a DeepSeek-V2/V3/R1, GLM-4.7-Flash, GLM-5/5.3, or Kimi-K2/K2.5 model from a HuggingFace directory
    /// (`config.json` + single-file or sharded `*.safetensors` in F32, BF16, F16, FP8, MXFP4, or packed INT4).
    pub fn load_hf_dir(dir: &Path) -> Result<Self, String> {
        let cfg_path = dir.join("config.json");
        let cfg_text = std::fs::read_to_string(&cfg_path)
            .map_err(|e| format!("read {}: {e}", cfg_path.display()))?;
        let cfg = DeepSeekV3Config::from_json(&cfg_text)?;
        let st = StCollection::open_dir(dir)?;

        let root_pfx = if st.has("language_model.model.embed_tokens.weight") {
            "language_model."
        } else {
            ""
        };

        let h = cfg.hidden_size;
        let nh = cfg.num_attention_heads;
        let qk_d = cfg.qk_head_dim();
        let kv_a_out = cfg.kv_lora_rank + cfg.qk_rope_head_dim;
        let kv_b_out = nh * (cfg.qk_nope_head_dim + cfg.v_head_dim);
        let o_in = nh * cfg.v_head_dim;

        let embed_tokens = load_st_tensor(&st, &format!("{root_pfx}model.embed_tokens.weight"), &[cfg.vocab_size, h])?;
        let norm = load_st_tensor(&st, &format!("{root_pfx}model.norm.weight"), &[h])?;
        let lm_head_name = format!("{root_pfx}lm_head.weight");
        let lm_head = if st.has(&lm_head_name) {
            load_st_tensor(&st, &lm_head_name, &[cfg.vocab_size, h])?
        } else if st.has("lm_head.weight") {
            load_st_tensor(&st, "lm_head.weight", &[cfg.vocab_size, h])?
        } else {
            embed_tokens.clone()
        };

        let inv_freq = cfg.rope_inv_freq();
        let mut layers = Vec::with_capacity(cfg.num_hidden_layers);

        for l in 0..cfg.num_hidden_layers {
            let pfx = format!("{root_pfx}model.layers.{l}");
            let input_layernorm = load_st_tensor(&st, &format!("{pfx}.input_layernorm.weight"), &[h])?;
            let post_attention_layernorm =
                load_st_tensor(&st, &format!("{pfx}.post_attention_layernorm.weight"), &[h])?;

            let q_path = if cfg.has_q_lora() {
                let qr = cfg.q_lora_rank.unwrap();
                let q_a_proj = load_st_linear(&st, &format!("{pfx}.self_attn.q_a_proj.weight"), qr, h)?;
                let q_a_layernorm = load_st_tensor(&st, &format!("{pfx}.self_attn.q_a_layernorm.weight"), &[qr])?;
                let q_b_proj =
                    load_st_linear(&st, &format!("{pfx}.self_attn.q_b_proj.weight"), nh * qk_d, qr)?;
                MlaQProj::Lora { q_a_proj, q_a_layernorm, q_b_proj, q_lora_rank: qr }
            } else {
                let q_proj = load_st_linear(&st, &format!("{pfx}.self_attn.q_proj.weight"), nh * qk_d, h)?;
                MlaQProj::Direct { q_proj }
            };

            let kv_a_proj_with_mqa =
                load_st_linear(&st, &format!("{pfx}.self_attn.kv_a_proj_with_mqa.weight"), kv_a_out, h)?;
            let kv_a_layernorm =
                load_st_tensor(&st, &format!("{pfx}.self_attn.kv_a_layernorm.weight"), &[cfg.kv_lora_rank])?;
            let kv_b_proj =
                load_st_linear(&st, &format!("{pfx}.self_attn.kv_b_proj.weight"), kv_b_out, cfg.kv_lora_rank)?;
            let o_proj = load_st_linear(&st, &format!("{pfx}.self_attn.o_proj.weight"), h, o_in)?;

            let self_attn = MlaLayer {
                hidden_size: h,
                num_heads: nh,
                kv_lora_rank: cfg.kv_lora_rank,
                qk_nope_head_dim: cfg.qk_nope_head_dim,
                qk_rope_head_dim: cfg.qk_rope_head_dim,
                v_head_dim: cfg.v_head_dim,
                rms_norm_eps: cfg.rms_norm_eps,
                attn_scale: cfg.attn_scale(),
                rope_cs_scale: cfg.rope_cos_sin_scale(),
                rope_inv_freq: inv_freq.clone(),
                q_path,
                kv_a_proj_with_mqa,
                kv_a_layernorm,
                kv_b_proj,
                o_proj,
            };

            let ffn = if !cfg.is_moe_layer(l) {
                let im = cfg.intermediate_size;
                let gate_proj = load_st_linear(&st, &format!("{pfx}.mlp.gate_proj.weight"), im, h)?;
                let up_proj = load_st_linear(&st, &format!("{pfx}.mlp.up_proj.weight"), im, h)?;
                let down_proj = load_st_linear(&st, &format!("{pfx}.mlp.down_proj.weight"), h, im)?;
                DeepSeekFfn::Dense(SwiGluMlp {
                    hidden_size: h,
                    intermediate_size: im,
                    gate_proj,
                    up_proj,
                    down_proj,
                })
            } else {
                let n_exp = cfg.n_routed_experts;
                let moe_im = cfg.moe_intermediate_size;
                let gate_weight = load_st_linear(&st, &format!("{pfx}.mlp.gate.weight"), n_exp, h)?;
                let bias_name = format!("{pfx}.mlp.gate.e_score_correction_bias");
                let e_score_correction_bias = if st.has(&bias_name) {
                    Some(load_st_tensor(&st, &bias_name, &[n_exp])?)
                } else {
                    Some(vec![0.0f32; n_exp])
                };
                let mut experts = Vec::with_capacity(n_exp);
                for e in 0..n_exp {
                    let epfx = format!("{pfx}.mlp.experts.{e}");
                    let gate_proj = load_st_linear(&st, &format!("{epfx}.gate_proj.weight"), moe_im, h)?;
                    let up_proj = load_st_linear(&st, &format!("{epfx}.up_proj.weight"), moe_im, h)?;
                    let down_proj = load_st_linear(&st, &format!("{epfx}.down_proj.weight"), h, moe_im)?;
                    experts.push(SwiGluMlp {
                        hidden_size: h,
                        intermediate_size: moe_im,
                        gate_proj,
                        up_proj,
                        down_proj,
                    });
                }
                let shared_experts = if cfg.n_shared_experts > 0 {
                    let shared_im = cfg.n_shared_experts * moe_im;
                    let gate_proj =
                        load_st_linear(&st, &format!("{pfx}.mlp.shared_experts.gate_proj.weight"), shared_im, h)?;
                    let up_proj =
                        load_st_linear(&st, &format!("{pfx}.mlp.shared_experts.up_proj.weight"), shared_im, h)?;
                    let down_proj =
                        load_st_linear(&st, &format!("{pfx}.mlp.shared_experts.down_proj.weight"), h, shared_im)?;
                    Some(SwiGluMlp {
                        hidden_size: h,
                        intermediate_size: shared_im,
                        gate_proj,
                        up_proj,
                        down_proj,
                    })
                } else {
                    None
                };
                DeepSeekFfn::Moe(DeepSeekMoeLayer {
                    hidden_size: h,
                    n_routed_experts: n_exp,
                    n_shared_experts: cfg.n_shared_experts,
                    num_experts_per_tok: cfg.num_experts_per_tok,
                    n_group: cfg.n_group,
                    topk_group: cfg.topk_group,
                    scoring_func: cfg.scoring_func,
                    norm_topk_prob: cfg.norm_topk_prob,
                    routed_scaling_factor: cfg.routed_scaling_factor,
                    gate_weight,
                    e_score_correction_bias,
                    experts,
                    shared_experts,
                })
            };

            layers.push(DeepSeekDecoderLayer {
                input_layernorm,
                self_attn,
                post_attention_layernorm,
                ffn,
            });
        }

        Ok(Self { cfg, embed_tokens, layers, norm, lm_head })
    }

    /// Save this model in HuggingFace checkpoint format (`config.json` + `model.safetensors`)
    /// using the requested floating-point `dtype` (`Dtype::F32`, `Dtype::BF16`, or `Dtype::F16`).
    pub fn save_hf_dir(&self, dir: &Path, dtype: Dtype) -> Result<(), String> {
        if !matches!(dtype, Dtype::F32 | Dtype::BF16 | Dtype::F16) {
            return Err(format!(
                "save_hf_dir: unsupported dtype {dtype:?} (expected Dtype::F32, Dtype::BF16, or Dtype::F16)"
            ));
        }
        std::fs::create_dir_all(dir).map_err(|e| format!("create_dir_all {}: {e}", dir.display()))?;
        let cfg_path = dir.join("config.json");
        std::fs::write(&cfg_path, self.cfg.to_json())
            .map_err(|e| format!("write {}: {e}", cfg_path.display()))?;

        let cfg = &self.cfg;
        let h = cfg.hidden_size;
        let nh = cfg.num_attention_heads;
        let qk_d = cfg.qk_head_dim();
        let kv_a_out = cfg.kv_lora_rank + cfg.qk_rope_head_dim;
        let kv_b_out = nh * (cfg.qk_nope_head_dim + cfg.v_head_dim);
        let o_in = nh * cfg.v_head_dim;

        let mut tensors: Vec<(String, Vec<usize>, &[f32])> = Vec::new();
        tensors.push(("model.embed_tokens.weight".into(), vec![cfg.vocab_size, h], &self.embed_tokens));

        for (l, layer) in self.layers.iter().enumerate() {
            let pfx = format!("model.layers.{l}");
            tensors.push((format!("{pfx}.input_layernorm.weight"), vec![h], &layer.input_layernorm));
            tensors.push((
                format!("{pfx}.post_attention_layernorm.weight"),
                vec![h],
                &layer.post_attention_layernorm,
            ));

            match &layer.self_attn.q_path {
                MlaQProj::Lora { q_a_proj, q_a_layernorm, q_b_proj, q_lora_rank } => {
                    let qr = *q_lora_rank;
                    tensors.push((format!("{pfx}.self_attn.q_a_proj.weight"), vec![qr, h], q_a_proj));
                    tensors.push((format!("{pfx}.self_attn.q_a_layernorm.weight"), vec![qr], q_a_layernorm));
                    tensors.push((format!("{pfx}.self_attn.q_b_proj.weight"), vec![nh * qk_d, qr], q_b_proj));
                }
                MlaQProj::Direct { q_proj } => {
                    tensors.push((format!("{pfx}.self_attn.q_proj.weight"), vec![nh * qk_d, h], q_proj));
                }
            }
            tensors.push((
                format!("{pfx}.self_attn.kv_a_proj_with_mqa.weight"),
                vec![kv_a_out, h],
                &layer.self_attn.kv_a_proj_with_mqa,
            ));
            tensors.push((
                format!("{pfx}.self_attn.kv_a_layernorm.weight"),
                vec![cfg.kv_lora_rank],
                &layer.self_attn.kv_a_layernorm,
            ));
            tensors.push((
                format!("{pfx}.self_attn.kv_b_proj.weight"),
                vec![kv_b_out, cfg.kv_lora_rank],
                &layer.self_attn.kv_b_proj,
            ));
            tensors.push((format!("{pfx}.self_attn.o_proj.weight"), vec![h, o_in], &layer.self_attn.o_proj));

            match &layer.ffn {
                DeepSeekFfn::Dense(mlp) => {
                    let im = mlp.intermediate_size;
                    tensors.push((format!("{pfx}.mlp.gate_proj.weight"), vec![im, h], &mlp.gate_proj));
                    tensors.push((format!("{pfx}.mlp.up_proj.weight"), vec![im, h], &mlp.up_proj));
                    tensors.push((format!("{pfx}.mlp.down_proj.weight"), vec![h, im], &mlp.down_proj));
                }
                DeepSeekFfn::Moe(moe) => {
                    let n_exp = moe.n_routed_experts;
                    tensors.push((format!("{pfx}.mlp.gate.weight"), vec![n_exp, h], &moe.gate_weight));
                    if let Some(bias) = &moe.e_score_correction_bias {
                        tensors.push((
                            format!("{pfx}.mlp.gate.e_score_correction_bias"),
                            vec![n_exp],
                            bias,
                        ));
                    }
                    for (e, exp) in moe.experts.iter().enumerate() {
                        let epfx = format!("{pfx}.mlp.experts.{e}");
                        let im = exp.intermediate_size;
                        tensors.push((format!("{epfx}.gate_proj.weight"), vec![im, h], &exp.gate_proj));
                        tensors.push((format!("{epfx}.up_proj.weight"), vec![im, h], &exp.up_proj));
                        tensors.push((format!("{epfx}.down_proj.weight"), vec![h, im], &exp.down_proj));
                    }
                    if let Some(shared) = &moe.shared_experts {
                        let im = shared.intermediate_size;
                        tensors.push((
                            format!("{pfx}.mlp.shared_experts.gate_proj.weight"),
                            vec![im, h],
                            &shared.gate_proj,
                        ));
                        tensors.push((
                            format!("{pfx}.mlp.shared_experts.up_proj.weight"),
                            vec![im, h],
                            &shared.up_proj,
                        ));
                        tensors.push((
                            format!("{pfx}.mlp.shared_experts.down_proj.weight"),
                            vec![h, im],
                            &shared.down_proj,
                        ));
                    }
                }
            }
        }

        tensors.push(("model.norm.weight".into(), vec![h], &self.norm));
        if !cfg.tie_word_embeddings {
            tensors.push(("lm_head.weight".into(), vec![cfg.vocab_size, h], &self.lm_head));
        }

        let plan: Vec<(String, Dtype, Vec<usize>)> =
            tensors.iter().map(|(n, s, _)| (n.clone(), dtype, s.clone())).collect();
        let mut meta = BTreeMap::new();
        meta.insert("format".to_string(), "pt".to_string());
        let mut writer = StWriter::create(&dir.join("model.safetensors"), plan, &meta)?;

        for (name, _, data) in tensors {
            match dtype {
                Dtype::F32 => writer.write_f32(&name, data)?,
                Dtype::BF16 => {
                    let buf: Vec<u16> = data.iter().map(|&x| f32_to_bf16(x)).collect();
                    writer.write_u16(&name, &buf)?;
                }
                Dtype::F16 => {
                    let buf: Vec<u16> = data.iter().map(|&x| f32_to_f16(x)).collect();
                    writer.write_u16(&name, &buf)?;
                }
                _ => unreachable!(),
            }
        }
        writer.finish()
    }

    fn embed(&self, tokens: &[u32]) -> Vec<f32> {
        let h = self.cfg.hidden_size;
        let mut out = vec![0.0f32; tokens.len() * h];
        for (t, &tok) in tokens.iter().enumerate() {
            let id = tok as usize;
            assert!(id < self.cfg.vocab_size, "token id {id} >= vocab_size {}", self.cfg.vocab_size);
            out[t * h..(t + 1) * h].copy_from_slice(&self.embed_tokens[id * h..(id + 1) * h]);
        }
        out
    }

    /// Full-sequence forward pass returning logits `[tokens.len(), vocab_size]`.
    pub fn forward(&self, tokens: &[u32], lora: Option<&DeepSeekLoraSet>) -> Vec<f32> {
        let n_tok = tokens.len();
        let h = self.cfg.hidden_size;
        let lora_scale = lora.map_or(0.0, |l| l.scale());
        let mut hidden = self.embed(tokens);
        let mut x_norm = vec![0.0f32; n_tok * h];
        let mut inv = vec![0.0f32; n_tok];

        for (li, layer) in self.layers.iter().enumerate() {
            rmsnorm_rows(&hidden, &layer.input_layernorm, n_tok, h, self.cfg.rms_norm_eps, &mut x_norm, &mut inv);
            let attn = layer.self_attn.forward(&x_norm, n_tok, None, lora.map(|l| &l.layers[li]), lora_scale);
            for i in 0..n_tok * h {
                hidden[i] += attn[i];
            }
            rmsnorm_rows(&hidden, &layer.post_attention_layernorm, n_tok, h, self.cfg.rms_norm_eps, &mut x_norm, &mut inv);
            let ffn_out = match &layer.ffn {
                DeepSeekFfn::Dense(mlp) => mlp.forward(&x_norm, n_tok),
                DeepSeekFfn::Moe(moe) => moe.forward(&x_norm, n_tok),
            };
            for i in 0..n_tok * h {
                hidden[i] += ffn_out[i];
            }
        }

        rmsnorm_rows(&hidden, &self.norm, n_tok, h, self.cfg.rms_norm_eps, &mut x_norm, &mut inv);
        let mut logits = vec![0.0f32; n_tok * self.cfg.vocab_size];
        linear_fwd(&x_norm, &self.lm_head, n_tok, self.cfg.vocab_size, h, &mut logits);
        logits
    }

    /// Incremental forward pass using compressed `MlaKvCache`.
    pub fn forward_with_cache(&self, tokens: &[u32], cache: &mut MlaKvCache, lora: Option<&DeepSeekLoraSet>) -> Vec<f32> {
        let n_tok = tokens.len();
        let h = self.cfg.hidden_size;
        let lora_scale = lora.map_or(0.0, |l| l.scale());
        let mut hidden = self.embed(tokens);
        let mut x_norm = vec![0.0f32; n_tok * h];
        let mut inv = vec![0.0f32; n_tok];

        for (li, layer) in self.layers.iter().enumerate() {
            rmsnorm_rows(&hidden, &layer.input_layernorm, n_tok, h, self.cfg.rms_norm_eps, &mut x_norm, &mut inv);
            let attn = layer.self_attn.forward(&x_norm, n_tok, Some((cache, li)), lora.map(|l| &l.layers[li]), lora_scale);
            for i in 0..n_tok * h {
                hidden[i] += attn[i];
            }
            rmsnorm_rows(&hidden, &layer.post_attention_layernorm, n_tok, h, self.cfg.rms_norm_eps, &mut x_norm, &mut inv);
            let ffn_out = match &layer.ffn {
                DeepSeekFfn::Dense(mlp) => mlp.forward(&x_norm, n_tok),
                DeepSeekFfn::Moe(moe) => moe.forward(&x_norm, n_tok),
            };
            for i in 0..n_tok * h {
                hidden[i] += ffn_out[i];
            }
        }
        cache.advance(n_tok);

        rmsnorm_rows(&hidden, &self.norm, n_tok, h, self.cfg.rms_norm_eps, &mut x_norm, &mut inv);
        let mut logits = vec![0.0f32; n_tok * self.cfg.vocab_size];
        linear_fwd(&x_norm, &self.lm_head, n_tok, self.cfg.vocab_size, h, &mut logits);
        logits
    }

    /// Greedy autoregressive generation using compressed `MlaKvCache`.
    /// Returns the newly generated tokens (length `max_new_tokens`).
    pub fn generate_greedy(&self, prompt: &[u32], max_new_tokens: usize, lora: Option<&DeepSeekLoraSet>) -> Vec<u32> {
        assert!(!prompt.is_empty(), "prompt must be non-empty");
        let mut cache = MlaKvCache::new(&self.cfg);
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

    /// Autoregressive generation with compressed `MlaKvCache`, configurable sampling
    /// (`helium_core::SamplerConfig`), early stop on `stop_tokens`, and a per-token callback
    /// (`on_token`) for streaming.
    pub fn generate_with_sampler(
        &self,
        prompt: &[u32],
        max_new: usize,
        sampler: &helium_core::SamplerConfig,
        seed: u64,
        stop_tokens: &[u32],
        on_token: impl FnMut(u32),
    ) -> Result<Vec<u32>, String> {
        self.generate_with_sampler_constrained(prompt, max_new, sampler, seed, stop_tokens, None, on_token)
    }

    /// Like [`Self::generate_with_sampler`], with an optional per-step logits processor (e.g. JSON schema constraint).
    #[allow(clippy::too_many_arguments)]
    pub fn generate_with_sampler_constrained(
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
            return Err("deepseek generate: empty prompt".into());
        }
        let v = self.cfg.vocab_size;
        if let Some(&bad) = prompt.iter().find(|&&t| (t as usize) >= v) {
            return Err(format!("deepseek generate: prompt token {bad} out of range (vocab {v})"));
        }
        if max_new == 0 {
            return Ok(Vec::new());
        }
        let mut cache = MlaKvCache::new(&self.cfg);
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
        lora: &DeepSeekLoraSet,
    ) -> (f32, DeepSeekLoraSet) {
        let n_tok = tokens.len();
        let h = self.cfg.hidden_size;
        let v = self.cfg.vocab_size;
        let lora_scale = lora.scale();

        let mut hidden = self.embed(tokens);
        let mut saved_layers = Vec::with_capacity(self.cfg.num_hidden_layers);

        for (li, layer) in self.layers.iter().enumerate() {
            let h_in = hidden.clone();
            let mut x_norm1 = vec![0.0f32; n_tok * h];
            let mut inv1 = vec![0.0f32; n_tok];
            rmsnorm_rows(&h_in, &layer.input_layernorm, n_tok, h, self.cfg.rms_norm_eps, &mut x_norm1, &mut inv1);

            let (attn, mla_saved) = layer.self_attn.forward_inner(
                &x_norm1,
                n_tok,
                None,
                Some(&lora.layers[li]),
                lora_scale,
                true,
            );
            for i in 0..n_tok * h {
                hidden[i] += attn[i];
            }
            let h_mid = hidden.clone();
            let mut x_norm2 = vec![0.0f32; n_tok * h];
            let mut inv2 = vec![0.0f32; n_tok];
            rmsnorm_rows(&h_mid, &layer.post_attention_layernorm, n_tok, h, self.cfg.rms_norm_eps, &mut x_norm2, &mut inv2);

            let (ffn_out, route) = match &layer.ffn {
                DeepSeekFfn::Dense(mlp) => (mlp.forward(&x_norm2, n_tok), None),
                DeepSeekFfn::Moe(moe) => {
                    let (y, r) = moe.forward_with_route(&x_norm2, n_tok);
                    (y, Some(r))
                }
            };
            for i in 0..n_tok * h {
                hidden[i] += ffn_out[i];
            }
            saved_layers.push(LayerSaved {
                h_in,
                inv1,
                mla: mla_saved.unwrap(),
                h_mid,
                inv2,
                x_norm2,
                route,
            });
        }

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

        let mut grads = lora.zeros_like();
        for li in (0..self.cfg.num_hidden_layers).rev() {
            let layer = &self.layers[li];
            let s = &saved_layers[li];

            // FFN backward
            let mut dx_norm2 = vec![0.0f32; n_tok * h];
            match &layer.ffn {
                DeepSeekFfn::Dense(mlp) => mlp.backward(&s.x_norm2, &dh, n_tok, &mut dx_norm2),
                DeepSeekFfn::Moe(moe) => moe.backward(&s.x_norm2, s.route.as_ref().unwrap(), &dh, n_tok, &mut dx_norm2),
            }
            let mut dh_mid = dh;
            rmsnorm_rows_bwd(&s.h_mid, &layer.post_attention_layernorm, &s.inv2, &dx_norm2, n_tok, h, &mut dh_mid);

            // MLA backward
            let mut dx_norm1 = vec![0.0f32; n_tok * h];
            layer.self_attn.backward(
                &s.mla,
                &dh_mid,
                n_tok,
                Some(&lora.layers[li]),
                Some(&mut grads.layers[li]),
                lora_scale,
                &mut dx_norm1,
            );
            let mut dh_in = dh_mid;
            rmsnorm_rows_bwd(&s.h_in, &layer.input_layernorm, &s.inv1, &dx_norm1, n_tok, h, &mut dh_in);
            dh = dh_in;
        }

        (loss, grads)
    }
}

// ----------------------------------------------------------------------------------------------- Tests

#[cfg(test)]
mod tests {
    use super::*;

    fn tiny_v3_config() -> DeepSeekV3Config {
        DeepSeekV3Config {
            model_type: "deepseek_v3".into(),
            vocab_size: 64,
            hidden_size: 32,
            num_hidden_layers: 3,
            intermediate_size: 48,
            moe_intermediate_size: 24,
            num_attention_heads: 4,
            num_key_value_heads: 4,
            q_lora_rank: Some(16),
            kv_lora_rank: 12,
            qk_nope_head_dim: 8,
            qk_rope_head_dim: 4,
            v_head_dim: 8,
            n_routed_experts: 8,
            n_shared_experts: 1,
            num_experts_per_tok: 2,
            first_k_dense_replace: 1,
            routed_scaling_factor: 2.5,
            n_group: 2,
            topk_group: 1,
            scoring_func: ScoringFunc::Sigmoid,
            norm_topk_prob: true,
            rms_norm_eps: 1e-6,
            rope_theta: 10000.0,
            rope_yarn_factor: 1.0,
            rope_orig_max_pos: 0,
            rope_beta_fast: 32.0,
            rope_beta_slow: 1.0,
            rope_mscale: 1.0,
            rope_mscale_all_dim: 0.0,
            max_position_embeddings: 1024,
            tie_word_embeddings: false,
            index_head_dim: 0,
            index_n_heads: 0,
            index_topk: 0,
        }
    }

    fn tiny_v2_lite_config() -> DeepSeekV3Config {
        let mut cfg = tiny_v3_config();
        cfg.model_type = "deepseek_v2".into();
        cfg.q_lora_rank = None;
        cfg.scoring_func = ScoringFunc::Softmax;
        cfg.n_group = 1;
        cfg.topk_group = 1;
        cfg.norm_topk_prob = false;
        cfg.routed_scaling_factor = 1.0;
        cfg.n_shared_experts = 2;
        cfg
    }

    #[test]
    fn config_parses_v3_r1_and_v2_lite_presets() {
        let v3 = DeepSeekV3Config::from_json(&DeepSeekV3Config::deepseek_v3_json()).unwrap();
        assert_eq!(v3.model_type, "deepseek_v3");
        assert_eq!(v3.vocab_size, 129280);
        assert_eq!(v3.hidden_size, 7168);
        assert_eq!(v3.num_hidden_layers, 61);
        assert_eq!(v3.q_lora_rank, Some(1536));
        assert_eq!(v3.kv_lora_rank, 512);
        assert_eq!(v3.qk_nope_head_dim, 128);
        assert_eq!(v3.qk_rope_head_dim, 64);
        assert_eq!(v3.v_head_dim, 128);
        assert_eq!(v3.n_routed_experts, 256);
        assert_eq!(v3.n_shared_experts, 1);
        assert_eq!(v3.num_experts_per_tok, 8);
        assert_eq!(v3.first_k_dense_replace, 3);
        assert!((v3.routed_scaling_factor - 2.5).abs() < 1e-6);
        assert_eq!(v3.n_group, 8);
        assert_eq!(v3.topk_group, 4);
        assert_eq!(v3.scoring_func, ScoringFunc::Sigmoid);
        assert!(v3.norm_topk_prob);
        assert!(!v3.is_moe_layer(0));
        assert!(!v3.is_moe_layer(2));
        assert!(v3.is_moe_layer(3));
        assert!(v3.kv_compression_ratio() > 60.0, "DeepSeek-V3 MLA compression ratio should be >60x, got {}", v3.kv_compression_ratio());

        let r1 = DeepSeekV3Config::from_preset("deepseek-r1").unwrap();
        assert_eq!(r1, v3);

        let v2 = DeepSeekV3Config::from_json(&DeepSeekV3Config::deepseek_v2_lite_json()).unwrap();
        assert_eq!(v2.model_type, "deepseek_v2");
        assert_eq!(v2.q_lora_rank, None);
        assert!(!v2.has_q_lora());
        assert_eq!(v2.n_routed_experts, 64);
        assert_eq!(v2.n_shared_experts, 2);
        assert_eq!(v2.num_experts_per_tok, 6);
        assert_eq!(v2.first_k_dense_replace, 1);
        assert_eq!(v2.scoring_func, ScoringFunc::Softmax);
        assert!(!v2.norm_topk_prob);
        assert!(v2.kv_compression_ratio() > 8.0, "V2-Lite MLA compression ratio should be >8x, got {}", v2.kv_compression_ratio());
    }

    #[test]
    fn mla_kv_cache_matches_full_forward_and_compresses_dramatically() {
        for cfg in [tiny_v3_config(), tiny_v2_lite_config()] {
            let model = DeepSeekV3Model::random_tiny(cfg.clone(), 42);
            let tokens = [3u32, 11, 7, 25, 1, 19, 44];
            let full_logits = model.forward(&tokens, None);

            // Prefill first 4 tokens, then decode remaining 3 tokens one by one
            let mut cache = MlaKvCache::new(&cfg);
            let v = cfg.vocab_size;
            let prefill_logits = model.forward_with_cache(&tokens[..4], &mut cache, None);
            assert_eq!(cache.seq_len, 4);

            let mut max_diff = 0.0f32;
            for i in 0..4 * v {
                max_diff = max_diff.max((prefill_logits[i] - full_logits[i]).abs());
            }
            for t in 4..tokens.len() {
                let step_logits = model.forward_with_cache(&tokens[t..t + 1], &mut cache, None);
                assert_eq!(cache.seq_len, t + 1);
                for j in 0..v {
                    max_diff = max_diff.max((step_logits[j] - full_logits[t * v + j]).abs());
                }
            }
            assert!(max_diff < 1e-5, "MlaKvCache incremental decode max diff {max_diff} >= 1e-5");

            // Check dramatic KV cache compression vs. uncompressed MHA
            let mla_bytes = cache.bytes_bf16();
            let uncompressed_bytes = tokens.len() * cfg.uncompressed_mha_kv_cache_bytes_per_token_bf16();
            assert!(
                uncompressed_bytes >= 5 * mla_bytes,
                "expected significant compression: uncompressed={uncompressed_bytes} vs mla={mla_bytes}"
            );
        }
    }

    #[test]
    fn group_limited_sigmoid_routing_and_shared_experts_match_naive_reference() {
        let cfg = tiny_v3_config();
        let mut rng = Rng::new(123);
        let moe = DeepSeekMoeLayer::random(&cfg, &mut rng);
        let n_tok = 4;
        let h = cfg.hidden_size;
        let x = rand_weight(&mut rng, n_tok * h, 0.5);

        let actual = moe.forward(&x, n_tok);

        // Independent naive f64 reference
        let e = cfg.n_routed_experts;
        let k = cfg.num_experts_per_tok;
        let g_size = e / cfg.n_group;
        let mut expected = vec![0.0f64; n_tok * h];

        for t in 0..n_tok {
            let xt = &x[t * h..(t + 1) * h];
            let mut scores = vec![0.0f64; e];
            let mut choice = vec![0.0f64; e];
            for eid in 0..e {
                let mut l = 0.0f64;
                for i in 0..h {
                    l += (xt[i] as f64) * (moe.gate_weight[eid * h + i] as f64);
                }
                let s = 1.0 / (1.0 + (-l).exp());
                scores[eid] = s;
                choice[eid] = s + moe.e_score_correction_bias.as_ref().unwrap()[eid] as f64;
            }
            let mut grp: Vec<(usize, f64)> = (0..cfg.n_group)
                .map(|g| {
                    let mut vals: Vec<f64> = choice[g * g_size..(g + 1) * g_size].to_vec();
                    vals.sort_by(|a, b| b.partial_cmp(a).unwrap());
                    (g, vals[0] + vals[1])
                })
                .collect();
            grp.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap().then(a.0.cmp(&b.0)));

            let mut cands = Vec::new();
            for &(g, _) in grp.iter().take(cfg.topk_group) {
                for eid in g * g_size..(g + 1) * g_size {
                    cands.push((eid, choice[eid]));
                }
            }
            cands.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap().then(a.0.cmp(&b.0)));

            let sum_s: f64 = cands.iter().take(k).map(|&(eid, _)| scores[eid]).sum();
            for &(eid, _) in cands.iter().take(k) {
                let w = (scores[eid] / (sum_s + 1e-20)) * (cfg.routed_scaling_factor as f64);
                let y = moe.experts[eid].forward(xt, 1);
                for i in 0..h {
                    expected[t * h + i] += w * (y[i] as f64);
                }
            }
            // Shared experts
            let ys = moe.shared_experts.as_ref().unwrap().forward(xt, 1);
            for i in 0..h {
                expected[t * h + i] += ys[i] as f64;
            }
        }

        let mut max_diff = 0.0f64;
        for i in 0..n_tok * h {
            max_diff = max_diff.max((actual[i] as f64 - expected[i]).abs());
        }
        assert!(max_diff < 1e-6, "MoE routing + shared experts max diff {max_diff} >= 1e-6");
    }

    #[test]
    fn full_model_forward_and_greedy_generation_work() {
        let cfg = tiny_v3_config();
        let model = DeepSeekV3Model::random_tiny(cfg.clone(), 7);
        let prompt = [2u32, 5, 9, 12];
        let logits = model.forward(&prompt, None);
        assert_eq!(logits.len(), prompt.len() * cfg.vocab_size);
        assert!(logits.iter().all(|v| v.is_finite()), "all logits must be finite");

        let generated = model.generate_greedy(&prompt, 5, None);
        assert_eq!(generated.len(), 5);
        assert!(generated.iter().all(|&tok| (tok as usize) < cfg.vocab_size));

        // Verify greedy generation matches step-by-step full-sequence forward
        let mut seq = prompt.to_vec();
        for &tok in &generated {
            let full = model.forward(&seq, None);
            let last = &full[full.len() - cfg.vocab_size..];
            let expected = last
                .iter()
                .enumerate()
                .max_by(|a, b| a.1.partial_cmp(b.1).unwrap_or(Ordering::Equal).then(b.0.cmp(&a.0)))
                .unwrap()
                .0 as u32;
            assert_eq!(tok, expected, "cached greedy token must match full-sequence greedy token");
            seq.push(tok);
        }
    }

    #[test]
    fn lora_backward_matches_finite_differences() {
        let cfg = tiny_v3_config();
        let model = DeepSeekV3Model::random_tiny(cfg.clone(), 99);
        let mut rng = Rng::new(777);
        let mut lora = DeepSeekLoraSet::init(&cfg, 4, 16.0, &mut rng);
        // Non-zero B so all A gradients are non-trivial as well
        for layer in &mut lora.layers {
            for ad in [
                layer.q_a.as_mut(),
                layer.q_b.as_mut(),
                layer.q_proj.as_mut(),
                layer.kv_a.as_mut(),
                layer.kv_b.as_mut(),
                layer.o_proj.as_mut(),
            ]
            .into_iter()
            .flatten()
            {
                for v in &mut ad.b {
                    *v = (rng.next_f32() * 2.0 - 1.0) * 0.3;
                }
            }
        }

        let tokens = [1u32, 8, 15, 22];
        let targets = [8i32, 15, 22, 31];
        let (loss, grads) = model.forward_backward_lora(&tokens, &targets, &lora);
        assert!(loss.is_finite() && loss > 0.0);

        let eps = 5e-3f32;
        let eval_loss = |l: &DeepSeekLoraSet| -> f64 {
            let logits = model.forward(&tokens, Some(l));
            // Compute cross-entropy in f64 to avoid f32 cancellation in finite differences
            let v = cfg.vocab_size;
            let mut sum = 0.0f64;
            let mut cnt = 0usize;
            for (t, &tgt) in targets.iter().enumerate() {
                if tgt == -100 {
                    continue;
                }
                let row = &logits[t * v..(t + 1) * v];
                let m = row.iter().cloned().fold(f32::NEG_INFINITY, f32::max) as f64;
                let z: f64 = row.iter().map(|&x| (x as f64 - m).exp()).sum();
                sum += -(row[tgt as usize] as f64 - m - z.ln());
                cnt += 1;
            }
            sum / cnt as f64
        };

        // Spot-check A and B entries across layer 0 (dense) and layer 1 (MoE) for q_a, q_b, kv_a, kv_b, o_proj
        let mut max_rel = 0.0f32;
        let mut worst = (0usize, 0usize, false, 0.0f32, 0.0f32);
        let mut checked = 0usize;
        for li in [0usize, 1usize] {
            for slot in 0..5 {
                for is_b in [false, true] {
                    let analytic = {
                        let gl = &grads.layers[li];
                        let ad = match slot {
                            0 => gl.q_a.as_ref().unwrap(),
                            1 => gl.q_b.as_ref().unwrap(),
                            2 => gl.kv_a.as_ref().unwrap(),
                            3 => gl.kv_b.as_ref().unwrap(),
                            _ => gl.o_proj.as_ref().unwrap(),
                        };
                        if is_b { ad.b[0] } else { ad.a[0] }
                    };

                    let mut plus = lora.clone();
                    let mut minus = lora.clone();
                    let bump = |s: &mut DeepSeekLoraSet, delta: f32| {
                        let l = &mut s.layers[li];
                        let ad = match slot {
                            0 => l.q_a.as_mut().unwrap(),
                            1 => l.q_b.as_mut().unwrap(),
                            2 => l.kv_a.as_mut().unwrap(),
                            3 => l.kv_b.as_mut().unwrap(),
                            _ => l.o_proj.as_mut().unwrap(),
                        };
                        if is_b { ad.b[0] += delta; } else { ad.a[0] += delta; }
                    };
                    bump(&mut plus, eps);
                    bump(&mut minus, -eps);
                    let numeric = ((eval_loss(&plus) - eval_loss(&minus)) / (2.0 * eps as f64)) as f32;
                    // f32 forward finite differences have ~1e-4 cancellation noise across ARM64/x86_64
                    let denom = analytic.abs().max(numeric.abs()).max(1e-3);
                    let rel = (analytic - numeric).abs() / denom;
                    if rel > max_rel {
                        max_rel = rel;
                        worst = (li, slot, is_b, analytic, numeric);
                    }
                    checked += 1;
                }
            }
        }
        assert!(checked >= 20);
        assert!(
            max_rel < 2e-2,
            "LoRA finite-diff max relative error {max_rel} too large (worst: layer={} slot={} is_b={} analytic={} numeric={})",
            worst.0, worst.1, worst.2, worst.3, worst.4
        );
    }

    fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
        assert_eq!(a.len(), b.len());
        a.iter().zip(b.iter()).map(|(x, y)| (x - y).abs()).fold(0.0f32, f32::max)
    }

    #[test]
    fn hf_safetensors_roundtrip_deepseek_v3_f32_and_bf16() {
        let cfg = tiny_v3_config();
        assert!(cfg.has_q_lora());
        assert!(!cfg.is_moe_layer(0));
        assert!(cfg.is_moe_layer(1));
        assert!(cfg.n_shared_experts > 0);

        let model = DeepSeekV3Model::random_tiny(cfg, 31415);
        let tokens = [3u32, 11, 7, 25, 1, 19];
        let orig_logits = model.forward(&tokens, None);

        let base = std::env::temp_dir().join(format!("hmoe_ds_v3_rt_{}", std::process::id()));

        // 1. F32 roundtrip: exact (< 1e-6) logit parity
        let dir_f32 = base.join("v3_f32");
        let _ = std::fs::remove_dir_all(&dir_f32);
        model.save_hf_dir(&dir_f32, Dtype::F32).unwrap();
        let loaded_f32 = DeepSeekV3Model::load_hf_dir(&dir_f32).unwrap();
        assert_eq!(loaded_f32.cfg, model.cfg);
        let f32_logits = loaded_f32.forward(&tokens, None);
        let f32_diff = max_abs_diff(&orig_logits, &f32_logits);
        assert!(f32_diff < 1e-6, "DeepSeek-V3 F32 roundtrip max logit diff {f32_diff} >= 1e-6");

        // 2. BF16 roundtrip: < 2e-2 logit parity
        let dir_bf16 = base.join("v3_bf16");
        let _ = std::fs::remove_dir_all(&dir_bf16);
        model.save_hf_dir(&dir_bf16, Dtype::BF16).unwrap();
        let loaded_bf16 = DeepSeekV3Model::load_hf_dir(&dir_bf16).unwrap();
        assert_eq!(loaded_bf16.cfg, model.cfg);
        let bf16_logits = loaded_bf16.forward(&tokens, None);
        let bf16_diff = max_abs_diff(&orig_logits, &bf16_logits);
        assert!(bf16_diff < 2e-2, "DeepSeek-V3 BF16 roundtrip max logit diff {bf16_diff} >= 2e-2");

        let _ = std::fs::remove_dir_all(&base);
    }

    #[test]
    fn hf_safetensors_roundtrip_deepseek_v2_lite_f32() {
        let cfg = tiny_v2_lite_config();
        assert!(!cfg.has_q_lora());
        assert_eq!(cfg.scoring_func, ScoringFunc::Softmax);

        let model = DeepSeekV3Model::random_tiny(cfg, 27182);
        let tokens = [4u32, 16, 2, 33, 9];
        let orig_logits = model.forward(&tokens, None);

        let dir = std::env::temp_dir().join(format!("hmoe_ds_v2_rt_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        model.save_hf_dir(&dir, Dtype::F32).unwrap();
        let loaded = DeepSeekV3Model::load_hf_dir(&dir).unwrap();
        assert_eq!(loaded.cfg, model.cfg);
        let loaded_logits = loaded.forward(&tokens, None);
        let diff = max_abs_diff(&orig_logits, &loaded_logits);
        assert!(diff < 1e-6, "DeepSeek-V2-Lite F32 roundtrip max logit diff {diff} >= 1e-6");

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn hf_safetensors_missing_tensor_and_bad_shape_return_clear_errors() {
        let cfg = tiny_v3_config();
        let base = std::env::temp_dir().join(format!("hmoe_ds_err_{}", std::process::id()));

        // 1. Missing required tensor (only write embed_tokens, omit model.norm.weight and layers)
        let dir_missing = base.join("missing");
        let _ = std::fs::remove_dir_all(&dir_missing);
        std::fs::create_dir_all(&dir_missing).unwrap();
        std::fs::write(dir_missing.join("config.json"), cfg.to_json()).unwrap();
        let meta = BTreeMap::new();
        let embed = vec![0.0f32; cfg.vocab_size * cfg.hidden_size];
        let plan = vec![(
            "model.embed_tokens.weight".to_string(),
            Dtype::F32,
            vec![cfg.vocab_size, cfg.hidden_size],
        )];
        let mut w = StWriter::create(&dir_missing.join("model.safetensors"), plan, &meta).unwrap();
        w.write_f32("model.embed_tokens.weight", &embed).unwrap();
        w.finish().unwrap();

        let err = DeepSeekV3Model::load_hf_dir(&dir_missing).unwrap_err();
        assert!(
            err.contains("model.norm.weight") && err.contains("not found"),
            "expected clear missing-tensor error mentioning model.norm.weight, got: {err}"
        );

        // 2. Wrong tensor shape
        let dir_shape = base.join("bad_shape");
        let _ = std::fs::remove_dir_all(&dir_shape);
        std::fs::create_dir_all(&dir_shape).unwrap();
        std::fs::write(dir_shape.join("config.json"), cfg.to_json()).unwrap();
        let wrong_embed = vec![0.0f32; (cfg.vocab_size - 1) * cfg.hidden_size];
        let plan = vec![(
            "model.embed_tokens.weight".to_string(),
            Dtype::F32,
            vec![cfg.vocab_size - 1, cfg.hidden_size],
        )];
        let mut w = StWriter::create(&dir_shape.join("model.safetensors"), plan, &meta).unwrap();
        w.write_f32("model.embed_tokens.weight", &wrong_embed).unwrap();
        w.finish().unwrap();

        let err = DeepSeekV3Model::load_hf_dir(&dir_shape).unwrap_err();
        assert!(
            err.contains("model.embed_tokens.weight") && err.contains("shape mismatch"),
            "expected clear shape-mismatch error, got: {err}"
        );

        let _ = std::fs::remove_dir_all(&base);
    }

    #[test]
    fn generate_with_sampler_matches_greedy_and_honors_stops_and_callback() {
        let cfg = tiny_v3_config();
        let model = DeepSeekV3Model::random_tiny(cfg, 19);
        let prompt = [2u32, 5, 9, 12];
        let greedy_ref = model.generate_greedy(&prompt, 6, None);

        let greedy_cfg = helium_core::SamplerConfig {
            temperature: 0.0,
            top_k: 0,
            top_p: 1.0,
            min_p: 0.0,
            repetition_penalty: 1.0,
        };
        let mut streamed = Vec::new();
        let out = model
            .generate_with_sampler(&prompt, 6, &greedy_cfg, 42, &[], |t| streamed.push(t))
            .unwrap();
        assert_eq!(out, greedy_ref);
        assert_eq!(streamed, greedy_ref);

        // Stop immediately when stop_token is produced
        let stop_tok = greedy_ref[2];
        let mut stopped_stream = Vec::new();
        let stopped = model
            .generate_with_sampler(&prompt, 6, &greedy_cfg, 42, &[stop_tok], |t| stopped_stream.push(t))
            .unwrap();
        assert_eq!(stopped, &greedy_ref[..=2]);
        assert_eq!(stopped_stream, stopped);

        // Sampling with temperature > 0 is deterministic for the same seed
        let samp_cfg = helium_core::SamplerConfig {
            temperature: 0.8,
            top_k: 16,
            top_p: 0.9,
            min_p: 0.0,
            repetition_penalty: 1.05,
        };
        let s1 = model.generate_with_sampler(&prompt, 5, &samp_cfg, 123, &[], |_| {}).unwrap();
        let s2 = model.generate_with_sampler(&prompt, 5, &samp_cfg, 123, &[], |_| {}).unwrap();
        assert_eq!(s1, s2);
        assert_eq!(s1.len(), 5);
    }

    #[test]
    fn glm_and_kimi_configs_and_presets_parse_cleanly() {
        for name in ["glm-4.7-flash", "glm-5", "glm-5.3", "moonlight-16b", "kimi-k2", "kimi-k2.5"] {
            let c = DeepSeekV3Config::from_preset(name).expect(name);
            let round = DeepSeekV3Config::from_json(&c.to_json()).expect(name);
            assert_eq!(c, round, "roundtrip mismatch for preset {name}");
        }
        // Nested `rope_parameters.rope_theta` (transformers v5 GLM-5.3)
        let glm53_raw = r#"{
            "model_type": "glm_moe_dsa", "vocab_size": 154880, "hidden_size": 6144,
            "num_hidden_layers": 78, "intermediate_size": 12288, "moe_intermediate_size": 2048,
            "num_attention_heads": 64, "num_key_value_heads": 64, "q_lora_rank": 2048,
            "kv_lora_rank": 512, "qk_nope_head_dim": 192, "qk_rope_head_dim": 64, "v_head_dim": 256,
            "n_routed_experts": 256, "n_shared_experts": 1, "num_experts_per_tok": 8,
            "first_k_dense_replace": 3, "routed_scaling_factor": 2.5,
            "rope_parameters": {"rope_theta": 8000000, "rope_type": "default"},
            "index_head_dim": 128, "index_n_heads": 32, "index_topk": 2048
        }"#;
        let g = DeepSeekV3Config::from_json(glm53_raw).unwrap();
        assert_eq!(g.rope_theta, 8_000_000.0);
        assert!(g.is_dsa());
        assert_eq!(g.index_topk, 2048);

        // Multimodal wrapper `kimi_k25` -> unwraps `text_config`
        let k25_raw = r#"{
            "model_type": "kimi_k25",
            "text_config": {
                "model_type": "kimi_k2", "vocab_size": 163840, "hidden_size": 7168,
                "num_hidden_layers": 61, "intermediate_size": 18432, "moe_intermediate_size": 2048,
                "num_attention_heads": 64, "num_key_value_heads": 64, "q_lora_rank": 1536,
                "kv_lora_rank": 512, "qk_nope_head_dim": 128, "qk_rope_head_dim": 64, "v_head_dim": 128,
                "n_routed_experts": 384, "n_shared_experts": 1, "num_experts_per_tok": 8,
                "first_k_dense_replace": 1, "routed_scaling_factor": 2.827, "rope_theta": 50000.0
            }
        }"#;
        let k = DeepSeekV3Config::from_json(k25_raw).unwrap();
        assert_eq!(k.model_type, "kimi_k25");
        assert_eq!(k.n_routed_experts, 384);
        assert_eq!(k.scoring_func, ScoringFunc::Sigmoid);
    }
}
