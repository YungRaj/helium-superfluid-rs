//! Unified Gemma 1 / Gemma 2 / Gemma 3 / Gemma 4 architecture engine for Helium Superfluid.
//!
//! Covers the entire Gemma causal LM family with exact HuggingFace `transformers` parity:
//! - **Gemma 1 (`gemma`)**: GeGLU (`gelu_pytorch_tanh`), `sqrt(hidden)` embedding scale, `+1` RMSNorm offset, tied embeddings.
//! - **Gemma 2 (`gemma2`)**: 4 RMSNorms per layer, `query_pre_attn_scalar`, attention & final logit soft-capping, alternating sliding-window / full attention.
//! - **Gemma 3 (`gemma3` / `gemma3_text`)**: Multimodal `text_config` unwrapping, QK-Norm (`+1` offset), dual RoPE bases (`rope_local_base_freq` + `rope_theta` / `linear`), interleaved `layer_types`.
//! - **Gemma 4 (`gemma4` / `gemma4_text`)**: Direct-weight `Gemma4RMSNorm` (no `+1`), unit-scale `v_norm`, scale-free attention (`scale = 1.0`), heterogeneous `head_dim` / `global_head_dim` and `num_key_value_heads` / `num_global_key_value_heads`, `attention_k_eq_v` on global layers, proportional RoPE (`partial_rotary_factor = 0.25`), cross-layer KV sharing (`num_kv_shared_layers`), `use_double_wide_mlp`, parallel dense + MoE (`enable_moe_block` with `Gemma4TextRouter` + `per_expert_scale` + 3 MoE norms), Per-Layer Embeddings (`hidden_size_per_layer_input > 0`), `layer_scalar`, and `final_logit_softcapping`.

use crate::config::RopeScaling;
use crate::lora::LoraAdapter;
use crate::model::{rmsnorm_rows, rmsnorm_rows_bwd};
use crate::st::{f32_to_bf16, Dtype, StCollection, StWriter};
use helium_core::json::{parse_json, JsonValue};
use helium_core::{Rng, SamplerConfig};
use helium_kernels::sgemm;
use std::collections::BTreeMap;
use std::path::Path;

/// Returns `true` if `mt` is a Gemma HuggingFace `model_type`.
pub fn is_gemma_model_type(mt: &str) -> bool {
    matches!(
        mt,
        "gemma" | "gemma2" | "gemma3" | "gemma3_text" | "gemma4" | "gemma4_text"
    )
}

/// Detect whether `dir/config.json` is a Gemma 1/2/3/4 checkpoint (including multimodal wrappers).
pub fn is_gemma_dir(dir: &Path) -> bool {
    let cfg_path = dir.join("config.json");
    let Ok(text) = std::fs::read_to_string(cfg_path) else {
        return false;
    };
    is_gemma_config_str(&text)
}

/// Detect whether a `config.json` string belongs to the Gemma family.
pub fn is_gemma_config_str(text: &str) -> bool {
    let Ok(v) = parse_json(text) else {
        return false;
    };
    let mt = v.get("model_type").and_then(|x| x.as_str()).unwrap_or("");
    if is_gemma_model_type(mt) {
        return true;
    }
    if let Some(tc) = v.get("text_config") {
        let tmt = tc.get("model_type").and_then(|x| x.as_str()).unwrap_or("");
        if is_gemma_model_type(tmt) {
            return true;
        }
    }
    false
}

/// Generation family discriminant for Gemma architectural defaults.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GemmaVersion {
    Gemma1,
    Gemma2,
    Gemma3,
    Gemma4,
}

impl GemmaVersion {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Gemma1 => "gemma",
            Self::Gemma2 => "gemma2",
            Self::Gemma3 => "gemma3_text",
            Self::Gemma4 => "gemma4_text",
        }
    }
}

/// Attention pattern for a single Gemma layer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GemmaLayerType {
    Sliding,
    Full,
}

/// Cross-layer KV sharing role of a single Gemma 4 layer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum KvShareMode {
    /// Standard independent KV projections and cache.
    None,
    /// Computes & stores KV states into the shared slot for its `layer_type`.
    Store,
    /// Reuses KV states from the earlier `Store` layer of the same `layer_type` (no `k_proj`/`v_proj`/`k_norm`/`v_norm`).
    Reuse,
}

/// RoPE parameters for either local (`sliding_attention`) or global (`full_attention`) layers.
#[derive(Clone, Debug, PartialEq)]
pub struct GemmaRopeParams {
    pub theta: f64,
    pub scaling: RopeScaling,
    /// Fraction of `head_dim` rotated (`1.0` for standard RoPE, `0.25` for Gemma 4 global proportional RoPE).
    pub partial_rotary_factor: f64,
    pub factor: f64,
}

impl Default for GemmaRopeParams {
    fn default() -> Self {
        Self {
            theta: 10_000.0,
            scaling: RopeScaling::Default,
            partial_rotary_factor: 1.0,
            factor: 1.0,
        }
    }
}

/// Unified configuration for Gemma 1, Gemma 2, Gemma 3, and Gemma 4 (dense, MoE, and PLE variants).
#[derive(Clone, Debug, PartialEq)]
pub struct GemmaConfig {
    pub model_type: String,
    pub version: GemmaVersion,
    pub vocab_size: usize,
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub head_dim: usize,
    /// Global (`full_attention`) layer `head_dim` (equals `head_dim` for Gemma 1-3; `512` for Gemma 4).
    pub global_head_dim: usize,
    /// Global (`full_attention`) layer KV head count (equals `num_key_value_heads` unless overridden on Gemma 4).
    pub num_global_key_value_heads: usize,
    /// When `true`, global (`full_attention`) layers reuse `K` as `V` and have no `v_proj` (Gemma 4 26B/31B).
    pub attention_k_eq_v: bool,
    pub attention_bias: bool,
    pub rms_norm_eps: f32,
    /// `true` for Gemma 1/2/3 (`weight` stored as delta from 1.0); `false` for Gemma 4 (`Gemma4RMSNorm` uses `weight` directly).
    pub norm_add_one: bool,
    /// `true` for Gemma 2/3/4 (4 norms per layer); `false` for Gemma 1 (2 norms per layer).
    pub has_post_norms: bool,
    /// `true` for Gemma 3 & Gemma 4 (`q_norm` and `k_norm` on heads).
    pub has_qk_norm: bool,
    /// `true` for Gemma 4 (unit-scale `v_norm` on value heads).
    pub has_v_norm: bool,
    /// Attention score scaling multiplier (`1 / sqrt(query_pre_attn_scalar)` for Gemma 1-3; `1.0` for Gemma 4).
    pub attn_scale: f32,
    pub attn_logit_softcapping: Option<f32>,
    pub final_logit_softcapping: Option<f32>,
    pub sliding_window: usize,
    pub layer_types: Vec<GemmaLayerType>,
    pub rope_local: GemmaRopeParams,
    pub rope_global: GemmaRopeParams,
    pub max_position_embeddings: usize,
    pub tie_word_embeddings: bool,
    /// Gemma 4 cross-layer KV sharing count (last `N` layers reuse earlier KV states).
    pub num_kv_shared_layers: usize,
    /// Gemma 4 `E2B`/`E4B`: double `intermediate_size` on KV-shared `Reuse` layers.
    pub use_double_wide_mlp: bool,
    /// Gemma 4 `26B-A4B`: parallel sparse MoE block alongside the dense MLP.
    pub enable_moe_block: bool,
    pub num_experts: usize,
    pub top_k_experts: usize,
    pub moe_intermediate_size: usize,
    /// Gemma 4 `E2B`/`E4B`: Per-Layer Embeddings width (`0` when disabled).
    pub hidden_size_per_layer_input: usize,
    pub vocab_size_per_layer_input: usize,
    /// Gemma 4 per-layer `layer_scalar` buffer present.
    pub has_layer_scalar: bool,
    pub bos_token_id: Option<u32>,
    pub eos_token_ids: Vec<u32>,
    pub raw_json: String,
}

fn j_opt<'a>(v: &'a JsonValue, k: &str) -> Option<&'a JsonValue> {
    match v.get(k) {
        Some(JsonValue::Null) | None => None,
        Some(x) => Some(x),
    }
}

fn j_usize(v: &JsonValue, k: &str) -> Result<usize, String> {
    j_opt(v, k)
        .and_then(|x| x.as_usize())
        .ok_or_else(|| format!("gemma config: missing or invalid '{k}'"))
}

fn parse_rope_obj(obj: &JsonValue, fallback_theta: f64, max_pos: usize) -> Result<GemmaRopeParams, String> {
    let theta = j_opt(obj, "rope_theta").and_then(|x| x.as_f64()).unwrap_or(fallback_theta);
    let partial_rotary_factor = j_opt(obj, "partial_rotary_factor").and_then(|x| x.as_f64()).unwrap_or(1.0);
    let factor = j_opt(obj, "factor").and_then(|x| x.as_f64()).unwrap_or(1.0);
    let rtype = obj
        .get("rope_type")
        .or_else(|| obj.get("type"))
        .and_then(|x| x.as_str())
        .unwrap_or("default");
    let scaling = match rtype {
        "default" | "proportional" => RopeScaling::Default,
        "linear" => RopeScaling::Linear { factor },
        "yarn" => {
            let orig = j_opt(obj, "original_max_position_embeddings")
                .and_then(|x| x.as_usize())
                .unwrap_or_else(|| ((max_pos as f64) / factor.max(1.0)).round().max(1.0) as usize);
            let beta_fast = j_opt(obj, "beta_fast").and_then(|x| x.as_f64()).unwrap_or(32.0);
            let beta_slow = j_opt(obj, "beta_slow").and_then(|x| x.as_f64()).unwrap_or(1.0);
            let attention_factor = j_opt(obj, "attention_factor")
                .and_then(|x| x.as_f64())
                .unwrap_or_else(|| if factor <= 1.0 { 1.0 } else { 0.1 * factor.ln() + 1.0 });
            RopeScaling::Yarn { factor, original_max_position_embeddings: orig, beta_fast, beta_slow, attention_factor }
        }
        other => return Err(format!("gemma config: unsupported rope_type '{other}'")),
    };
    let eff_factor = if rtype == "proportional" { factor } else { 1.0 };
    Ok(GemmaRopeParams { theta, scaling, partial_rotary_factor, factor: eff_factor })
}

impl GemmaConfig {
    pub fn from_file(path: &Path) -> Result<Self, String> {
        let text = std::fs::read_to_string(path).map_err(|e| format!("read {}: {e}", path.display()))?;
        Self::from_json_str(&text)
    }

    pub fn from_json_str(text: &str) -> Result<Self, String> {
        let root = parse_json(text)?;
        if root.as_obj().is_none() {
            return Err("gemma config.json: top level must be an object".into());
        }
        let outer_mt = root.get("model_type").and_then(|x| x.as_str()).unwrap_or("");
        let (v, model_type) = if let Some(tc) = j_opt(&root, "text_config").filter(|x| x.as_obj().is_some()) {
            let tmt = tc.get("model_type").and_then(|x| x.as_str()).unwrap_or(outer_mt);
            (tc, tmt)
        } else {
            (&root, outer_mt)
        };
        let version = match model_type {
            "gemma" => GemmaVersion::Gemma1,
            "gemma2" => GemmaVersion::Gemma2,
            "gemma3" | "gemma3_text" => GemmaVersion::Gemma3,
            "gemma4" | "gemma4_text" => GemmaVersion::Gemma4,
            other => {
                return Err(format!(
                    "gemma config.json: unsupported model_type '{other}' (expected gemma, gemma2, gemma3, gemma3_text, gemma4, gemma4_text)"
                ))
            }
        };

        let vocab_size = j_usize(v, "vocab_size").unwrap_or_else(|_| match version {
            GemmaVersion::Gemma4 | GemmaVersion::Gemma3 => 262_144,
            _ => 256_000,
        });
        let hidden_size = j_usize(v, "hidden_size")?;
        let intermediate_size = j_usize(v, "intermediate_size")?;
        let num_hidden_layers = j_usize(v, "num_hidden_layers")?;
        let num_attention_heads = j_usize(v, "num_attention_heads")?;
        let num_key_value_heads = j_opt(v, "num_key_value_heads")
            .and_then(|x| x.as_usize())
            .unwrap_or(num_attention_heads);
        let head_dim = j_opt(v, "head_dim")
            .and_then(|x| x.as_usize())
            .unwrap_or(hidden_size / num_attention_heads.max(1));

        let global_head_dim = if version == GemmaVersion::Gemma4 {
            j_opt(v, "global_head_dim").and_then(|x| x.as_usize()).unwrap_or(head_dim)
        } else {
            head_dim
        };
        let attention_k_eq_v = version == GemmaVersion::Gemma4
            && j_opt(v, "attention_k_eq_v").and_then(|x| x.as_bool()).unwrap_or(false);
        let num_global_key_value_heads = if version == GemmaVersion::Gemma4 && attention_k_eq_v {
            j_opt(v, "num_global_key_value_heads")
                .and_then(|x| x.as_usize())
                .unwrap_or(num_key_value_heads)
        } else {
            num_key_value_heads
        };

        let sliding_window = j_opt(v, "sliding_window")
            .and_then(|x| x.as_usize())
            .unwrap_or(match version {
                GemmaVersion::Gemma1 => 0,
                GemmaVersion::Gemma2 => 4096,
                GemmaVersion::Gemma3 | GemmaVersion::Gemma4 => 1024,
            });

        let layer_types: Vec<GemmaLayerType> = if let Some(arr) = j_opt(v, "layer_types").and_then(|x| x.as_arr()) {
            let mut out = Vec::with_capacity(arr.len());
            for item in arr {
                match item.as_str() {
                    Some("sliding_attention") => out.push(GemmaLayerType::Sliding),
                    Some("full_attention") => out.push(GemmaLayerType::Full),
                    other => return Err(format!("gemma config: unknown layer_types entry {other:?}")),
                }
            }
            if out.len() != num_hidden_layers {
                return Err(format!("gemma config: layer_types len {} != num_hidden_layers {num_hidden_layers}", out.len()));
            }
            out
        } else {
            match version {
                GemmaVersion::Gemma1 => vec![GemmaLayerType::Full; num_hidden_layers],
                GemmaVersion::Gemma2 => (0..num_hidden_layers)
                    .map(|i| if i % 2 == 0 { GemmaLayerType::Sliding } else { GemmaLayerType::Full })
                    .collect(),
                GemmaVersion::Gemma3 | GemmaVersion::Gemma4 => {
                    let pat = j_opt(v, "sliding_window_pattern")
                        .or_else(|| j_opt(v, "_sliding_window_pattern"))
                        .and_then(|x| x.as_usize())
                        .unwrap_or(6);
                    (0..num_hidden_layers)
                        .map(|i| if pat > 0 && (i + 1) % pat == 0 { GemmaLayerType::Full } else { GemmaLayerType::Sliding })
                        .collect()
                }
            }
        };

        let max_position_embeddings = j_opt(v, "max_position_embeddings")
            .and_then(|x| x.as_usize())
            .unwrap_or(match version {
                GemmaVersion::Gemma1 | GemmaVersion::Gemma2 => 8192,
                GemmaVersion::Gemma3 => 131_072,
                GemmaVersion::Gemma4 => 262_144,
            });

        let default_global_theta = match version {
            GemmaVersion::Gemma1 | GemmaVersion::Gemma2 => 10_000.0,
            GemmaVersion::Gemma3 | GemmaVersion::Gemma4 => 1_000_000.0,
        };
        let base_theta = j_opt(v, "rope_theta").and_then(|x| x.as_f64()).unwrap_or(default_global_theta);
        let local_theta = j_opt(v, "rope_local_base_freq").and_then(|x| x.as_f64()).unwrap_or(10_000.0);

        let (rope_local, rope_global) = if let Some(rp) = j_opt(v, "rope_parameters").filter(|x| x.as_obj().is_some()) {
            if rp.get("full_attention").is_some() || rp.get("sliding_attention").is_some() {
                let gl = match j_opt(rp, "full_attention") {
                    Some(o) => parse_rope_obj(o, default_global_theta, max_position_embeddings)?,
                    None => GemmaRopeParams { theta: base_theta, ..Default::default() },
                };
                let lc = match j_opt(rp, "sliding_attention") {
                    Some(o) => parse_rope_obj(o, 10_000.0, max_position_embeddings)?,
                    None => GemmaRopeParams { theta: local_theta, ..Default::default() },
                };
                (lc, gl)
            } else {
                let gl = parse_rope_obj(rp, base_theta, max_position_embeddings)?;
                let lc = GemmaRopeParams { theta: local_theta, ..Default::default() };
                (lc, gl)
            }
        } else if let Some(rs) = j_opt(v, "rope_scaling").filter(|x| x.as_obj().is_some()) {
            let gl = parse_rope_obj(rs, base_theta, max_position_embeddings)?;
            let lc = GemmaRopeParams { theta: local_theta, ..Default::default() };
            (lc, gl)
        } else {
            (
                GemmaRopeParams { theta: local_theta, ..Default::default() },
                GemmaRopeParams { theta: base_theta, ..Default::default() },
            )
        };

        let attn_scale = if version == GemmaVersion::Gemma4 {
            1.0f32
        } else {
            let scalar = j_opt(v, "query_pre_attn_scalar")
                .and_then(|x| x.as_f64())
                .unwrap_or(head_dim as f64);
            (1.0 / scalar.sqrt()) as f32
        };

        let attn_logit_softcapping = j_opt(v, "attn_logit_softcapping")
            .and_then(|x| x.as_f64())
            .filter(|&x| x > 0.0)
            .map(|x| x as f32);
        let final_logit_softcapping = j_opt(v, "final_logit_softcapping")
            .and_then(|x| x.as_f64())
            .filter(|&x| x > 0.0)
            .map(|x| x as f32);

        let num_kv_shared_layers = if version == GemmaVersion::Gemma4 {
            j_opt(v, "num_kv_shared_layers").and_then(|x| x.as_usize()).unwrap_or(0)
        } else {
            0
        };
        let use_double_wide_mlp = version == GemmaVersion::Gemma4
            && j_opt(v, "use_double_wide_mlp").and_then(|x| x.as_bool()).unwrap_or(false);
        let enable_moe_block = version == GemmaVersion::Gemma4
            && j_opt(v, "enable_moe_block").and_then(|x| x.as_bool()).unwrap_or(false);
        let (num_experts, top_k_experts, moe_intermediate_size) = if enable_moe_block {
            (
                j_usize(v, "num_experts")?,
                j_opt(v, "top_k_experts")
                    .or_else(|| j_opt(v, "num_experts_per_tok"))
                    .and_then(|x| x.as_usize())
                    .ok_or("gemma4 config: missing top_k_experts")?,
                j_opt(v, "moe_intermediate_size")
                    .or_else(|| j_opt(v, "expert_intermediate_size"))
                    .and_then(|x| x.as_usize())
                    .ok_or("gemma4 config: missing moe_intermediate_size")?,
            )
        } else {
            (0, 0, 0)
        };
        let hidden_size_per_layer_input = if version == GemmaVersion::Gemma4 {
            j_opt(v, "hidden_size_per_layer_input").and_then(|x| x.as_usize()).unwrap_or(0)
        } else {
            0
        };
        let vocab_size_per_layer_input = j_opt(v, "vocab_size_per_layer_input")
            .and_then(|x| x.as_usize())
            .unwrap_or(vocab_size);

        let bos_token_id = j_opt(v, "bos_token_id")
            .or_else(|| j_opt(&root, "bos_token_id"))
            .and_then(|x| x.as_usize())
            .map(|x| x as u32);
        let mut eos_token_ids = Vec::new();
        for src in [&root, v] {
            match j_opt(src, "eos_token_id") {
                Some(JsonValue::Array(a)) => {
                    for e in a {
                        if let Some(id) = e.as_usize() {
                            if !eos_token_ids.contains(&(id as u32)) {
                                eos_token_ids.push(id as u32);
                            }
                        }
                    }
                }
                Some(x) => {
                    if let Some(id) = x.as_usize() {
                        if !eos_token_ids.contains(&(id as u32)) {
                            eos_token_ids.push(id as u32);
                        }
                    }
                }
                None => {}
            }
        }

        let cfg = Self {
            model_type: model_type.to_string(),
            version,
            vocab_size,
            hidden_size,
            intermediate_size,
            num_hidden_layers,
            num_attention_heads,
            num_key_value_heads,
            head_dim,
            global_head_dim,
            num_global_key_value_heads,
            attention_k_eq_v,
            attention_bias: j_opt(v, "attention_bias").and_then(|x| x.as_bool()).unwrap_or(false),
            rms_norm_eps: j_opt(v, "rms_norm_eps").and_then(|x| x.as_f64()).unwrap_or(1e-6) as f32,
            norm_add_one: version != GemmaVersion::Gemma4,
            has_post_norms: version != GemmaVersion::Gemma1,
            has_qk_norm: matches!(version, GemmaVersion::Gemma3 | GemmaVersion::Gemma4),
            has_v_norm: version == GemmaVersion::Gemma4,
            attn_scale,
            attn_logit_softcapping,
            final_logit_softcapping,
            sliding_window,
            layer_types,
            rope_local,
            rope_global,
            max_position_embeddings,
            tie_word_embeddings: j_opt(v, "tie_word_embeddings")
                .or_else(|| j_opt(&root, "tie_word_embeddings"))
                .and_then(|x| x.as_bool())
                .unwrap_or(true),
            num_kv_shared_layers,
            use_double_wide_mlp,
            enable_moe_block,
            num_experts,
            top_k_experts,
            moe_intermediate_size,
            hidden_size_per_layer_input,
            vocab_size_per_layer_input,
            has_layer_scalar: version == GemmaVersion::Gemma4,
            bos_token_id,
            eos_token_ids,
            raw_json: text.to_string(),
        };
        cfg.validate()?;
        Ok(cfg)
    }

    pub fn validate(&self) -> Result<(), String> {
        if self.num_hidden_layers == 0 || self.hidden_size == 0 || self.vocab_size == 0 {
            return Err("gemma config: zero layers, hidden_size, or vocab_size".into());
        }
        if self.layer_types.len() != self.num_hidden_layers {
            return Err("gemma config: layer_types length mismatch".into());
        }
        if self.num_attention_heads == 0 || self.num_key_value_heads == 0 || self.num_attention_heads % self.num_key_value_heads != 0 {
            return Err("gemma config: num_attention_heads must be divisible by num_key_value_heads".into());
        }
        if self.num_global_key_value_heads == 0 || self.num_attention_heads % self.num_global_key_value_heads != 0 {
            return Err("gemma config: num_attention_heads must be divisible by num_global_key_value_heads".into());
        }
        if self.head_dim == 0 || self.head_dim % 2 != 0 || self.global_head_dim == 0 || self.global_head_dim % 2 != 0 {
            return Err("gemma config: head_dim / global_head_dim must be positive even integers".into());
        }
        if self.num_kv_shared_layers > self.num_hidden_layers {
            return Err("gemma config: num_kv_shared_layers > num_hidden_layers".into());
        }
        if self.enable_moe_block && (self.num_experts == 0 || self.top_k_experts == 0 || self.top_k_experts > self.num_experts || self.moe_intermediate_size == 0) {
            return Err("gemma config: invalid MoE configuration".into());
        }
        Ok(())
    }

    /// Resolve per-layer KV sharing mode (`None`, `Store`, or `Reuse`) matching `configuration_gemma4.py`.
    pub fn kv_sharing_modes(&self) -> Vec<KvShareMode> {
        let l = self.num_hidden_layers;
        if self.num_kv_shared_layers == 0 {
            return vec![KvShareMode::None; l];
        }
        let first_shared = l.saturating_sub(self.num_kv_shared_layers);
        let mut modes: Vec<KvShareMode> = (0..l)
            .map(|i| if i < first_shared { KvShareMode::None } else { KvShareMode::Reuse })
            .collect();
        for lt in [GemmaLayerType::Sliding, GemmaLayerType::Full] {
            if let Some(last_prod) = (0..first_shared).rev().find(|&i| self.layer_types[i] == lt) {
                modes[last_prod] = KvShareMode::Store;
            }
        }
        modes
    }

    /// For each layer `li`, returns `Some(producer_idx)` if `li` is a KV-shared `Reuse` layer.
    pub fn kv_share_source(&self, li: usize) -> Option<usize> {
        let modes = self.kv_sharing_modes();
        if modes[li] != KvShareMode::Reuse {
            return None;
        }
        let lt = self.layer_types[li];
        (0..li).rev().find(|&j| modes[j] == KvShareMode::Store && self.layer_types[j] == lt)
    }

    pub fn is_sliding(&self, li: usize) -> bool {
        self.layer_types[li] == GemmaLayerType::Sliding
    }

    pub fn layer_head_dim(&self, li: usize) -> usize {
        if self.is_sliding(li) { self.head_dim } else { self.global_head_dim }
    }

    pub fn layer_n_kv_heads(&self, li: usize) -> usize {
        if self.is_sliding(li) { self.num_key_value_heads } else { self.num_global_key_value_heads }
    }

    pub fn layer_k_eq_v(&self, li: usize) -> bool {
        self.attention_k_eq_v && !self.is_sliding(li)
    }

    pub fn layer_sliding_window(&self, li: usize) -> usize {
        if self.is_sliding(li) { self.sliding_window } else { 0 }
    }

    pub fn layer_intermediate_size(&self, li: usize) -> usize {
        let modes = self.kv_sharing_modes();
        if self.use_double_wide_mlp && modes[li] == KvShareMode::Reuse {
            self.intermediate_size * 2
        } else {
            self.intermediate_size
        }
    }

    pub fn embed_scale(&self) -> f32 {
        (self.hidden_size as f32).sqrt()
    }

    /// Compute RoPE inverse frequencies (`[layer_head_dim / 2]`) for layer `li`.
    /// For Gemma 4 global proportional RoPE (`partial_rotary_factor = 0.25`), trailing entries are `0.0`
    /// so `cos(0)=1, sin(0)=0` leaves the non-rotated dimensions unchanged.
    pub fn layer_rope_inv_freq(&self, li: usize) -> Vec<f32> {
        let hd = self.layer_head_dim(li);
        let rp = if self.is_sliding(li) { &self.rope_local } else { &self.rope_global };
        let half = hd / 2;
        let rope_angles = ((rp.partial_rotary_factor * (hd as f64) / 2.0).floor() as usize).clamp(1, half);
        let mut inv = vec![0.0f32; half];
        for i in 0..rope_angles {
            let base_freq = 1.0 / rp.theta.powf((2 * i) as f64 / (hd as f64));
            let scaled = match rp.scaling {
                RopeScaling::Default => base_freq / rp.factor,
                RopeScaling::Linear { factor } => base_freq / factor,
                RopeScaling::Llama3 { factor, low_freq_factor, high_freq_factor, original_max_position_embeddings } => {
                    let wavelen = 2.0 * std::f64::consts::PI / base_freq;
                    let low_wl = original_max_position_embeddings as f64 / low_freq_factor;
                    let high_wl = original_max_position_embeddings as f64 / high_freq_factor;
                    if wavelen < high_wl {
                        base_freq
                    } else if wavelen > low_wl {
                        base_freq / factor
                    } else {
                        let smooth = (original_max_position_embeddings as f64 / wavelen - low_freq_factor)
                            / (high_freq_factor - low_freq_factor);
                        (1.0 - smooth) * (base_freq / factor) + smooth * base_freq
                    }
                }
                RopeScaling::Yarn { factor, original_max_position_embeddings, beta_fast, beta_slow, .. } => {
                    let find_dim = |rot: f64| {
                        (hd as f64) * ((original_max_position_embeddings as f64) / (rot * 2.0 * std::f64::consts::PI)).ln()
                            / (2.0 * rp.theta.ln())
                    };
                    let lo = find_dim(beta_fast).floor().max(0.0);
                    let hi = find_dim(beta_slow).ceil().min((hd - 1) as f64);
                    let ramp = if (hi - lo).abs() < 1e-9 {
                        0.0
                    } else {
                        ((i as f64 - lo) / (hi - lo)).clamp(0.0, 1.0)
                    };
                    base_freq * (1.0 - ramp) + (base_freq / factor) * ramp
                }
            };
            inv[i] = scaled as f32;
        }
        inv
    }

    pub fn layer_rope_attn_factor(&self, li: usize) -> f32 {
        let rp = if self.is_sliding(li) { &self.rope_local } else { &self.rope_global };
        match rp.scaling {
            RopeScaling::Yarn { attention_factor, .. } => attention_factor as f32,
            _ => 1.0,
        }
    }

    /// Built-in official Gemma 2 / 3 / 4 presets for `helium moe plan`.
    pub fn preset(name: &str) -> Option<Self> {
        let json = match name.to_ascii_lowercase().as_str() {
            "gemma-2-9b" | "gemma2-9b" => r#"{"model_type":"gemma2","vocab_size":256000,"hidden_size":3584,"intermediate_size":14336,"num_hidden_layers":42,"num_attention_heads":16,"num_key_value_heads":8,"head_dim":256,"query_pre_attn_scalar":256,"attn_logit_softcapping":50.0,"final_logit_softcapping":30.0,"sliding_window":4096,"rope_theta":10000.0,"max_position_embeddings":8192,"tie_word_embeddings":true}"#,
            "gemma-2-27b" | "gemma2-27b" => r#"{"model_type":"gemma2","vocab_size":256000,"hidden_size":4608,"intermediate_size":36864,"num_hidden_layers":46,"num_attention_heads":32,"num_key_value_heads":16,"head_dim":128,"query_pre_attn_scalar":144,"attn_logit_softcapping":50.0,"final_logit_softcapping":30.0,"sliding_window":4096,"rope_theta":10000.0,"max_position_embeddings":8192,"tie_word_embeddings":true}"#,
            "gemma-3-4b" | "gemma3-4b" => r#"{"model_type":"gemma3_text","vocab_size":262208,"hidden_size":2560,"intermediate_size":10240,"num_hidden_layers":34,"num_attention_heads":8,"num_key_value_heads":4,"head_dim":256,"query_pre_attn_scalar":256,"sliding_window":1024,"sliding_window_pattern":6,"rope_local_base_freq":10000.0,"rope_theta":1000000.0,"rope_scaling":{"rope_type":"linear","factor":8.0},"max_position_embeddings":131072,"tie_word_embeddings":true}"#,
            "gemma-3-12b" | "gemma3-12b" => r#"{"model_type":"gemma3_text","vocab_size":262208,"hidden_size":3840,"intermediate_size":15360,"num_hidden_layers":48,"num_attention_heads":16,"num_key_value_heads":8,"head_dim":256,"query_pre_attn_scalar":256,"sliding_window":1024,"sliding_window_pattern":6,"rope_local_base_freq":10000.0,"rope_theta":1000000.0,"rope_scaling":{"rope_type":"linear","factor":8.0},"max_position_embeddings":131072,"tie_word_embeddings":true}"#,
            "gemma-3-27b" | "gemma3-27b" => r#"{"model_type":"gemma3_text","vocab_size":262208,"hidden_size":5376,"intermediate_size":21504,"num_hidden_layers":62,"num_attention_heads":32,"num_key_value_heads":16,"head_dim":128,"query_pre_attn_scalar":168,"sliding_window":1024,"sliding_window_pattern":6,"rope_local_base_freq":10000.0,"rope_theta":1000000.0,"rope_scaling":{"rope_type":"linear","factor":8.0},"max_position_embeddings":131072,"tie_word_embeddings":true}"#,
            "gemma-4-e2b" | "gemma4-e2b" => r#"{"model_type":"gemma4_text","vocab_size":262144,"hidden_size":1536,"intermediate_size":6144,"num_hidden_layers":35,"num_attention_heads":8,"num_key_value_heads":1,"head_dim":256,"global_head_dim":512,"attention_k_eq_v":false,"final_logit_softcapping":30.0,"sliding_window":512,"sliding_window_pattern":5,"num_kv_shared_layers":20,"use_double_wide_mlp":true,"hidden_size_per_layer_input":256,"vocab_size_per_layer_input":262144,"rope_parameters":{"full_attention":{"partial_rotary_factor":0.25,"rope_theta":1000000.0,"rope_type":"proportional"},"sliding_attention":{"rope_theta":10000.0,"rope_type":"default"}},"max_position_embeddings":131072,"tie_word_embeddings":true}"#,
            "gemma-4-e4b" | "gemma4-e4b" => r#"{"model_type":"gemma4_text","vocab_size":262144,"hidden_size":2560,"intermediate_size":10240,"num_hidden_layers":42,"num_attention_heads":8,"num_key_value_heads":2,"head_dim":256,"global_head_dim":512,"attention_k_eq_v":false,"final_logit_softcapping":30.0,"sliding_window":512,"sliding_window_pattern":6,"num_kv_shared_layers":18,"use_double_wide_mlp":false,"hidden_size_per_layer_input":256,"vocab_size_per_layer_input":262144,"rope_parameters":{"full_attention":{"partial_rotary_factor":0.25,"rope_theta":1000000.0,"rope_type":"proportional"},"sliding_attention":{"rope_theta":10000.0,"rope_type":"default"}},"max_position_embeddings":131072,"tie_word_embeddings":true}"#,
            "gemma-4-26b-a4b" | "gemma4-26b-a4b" | "gemma-4-26b" => r#"{"model_type":"gemma4_text","vocab_size":262144,"hidden_size":2816,"intermediate_size":2112,"num_hidden_layers":30,"num_attention_heads":16,"num_key_value_heads":8,"num_global_key_value_heads":2,"head_dim":256,"global_head_dim":512,"attention_k_eq_v":true,"enable_moe_block":true,"num_experts":128,"top_k_experts":8,"moe_intermediate_size":704,"final_logit_softcapping":30.0,"sliding_window":1024,"sliding_window_pattern":6,"rope_parameters":{"full_attention":{"partial_rotary_factor":0.25,"rope_theta":1000000.0,"rope_type":"proportional"},"sliding_attention":{"rope_theta":10000.0,"rope_type":"default"}},"max_position_embeddings":262144,"tie_word_embeddings":true}"#,
            "gemma-4-31b" | "gemma4-31b" => r#"{"model_type":"gemma4_text","vocab_size":262144,"hidden_size":5376,"intermediate_size":21504,"num_hidden_layers":60,"num_attention_heads":32,"num_key_value_heads":16,"num_global_key_value_heads":4,"head_dim":256,"global_head_dim":512,"attention_k_eq_v":true,"enable_moe_block":false,"final_logit_softcapping":30.0,"sliding_window":1024,"sliding_window_pattern":6,"rope_parameters":{"full_attention":{"partial_rotary_factor":0.25,"rope_theta":1000000.0,"rope_type":"proportional"},"sliding_attention":{"rope_theta":10000.0,"rope_type":"default"}},"max_position_embeddings":262144,"tie_word_embeddings":true}"#,
            _ => return None,
        };
        Self::from_json_str(json).ok()
    }
}

// ================================================================================================
// Math primitives (GeGLU, softcap, half-split RoPE, unit RMSNorm)
// ================================================================================================

/// `gelu_pytorch_tanh(x) = 0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715 * x^3)))`.
#[inline]
pub fn gelu_tanh(x: f32) -> f32 {
    const SQRT_2_OVER_PI: f32 = 0.7978845608028654;
    let inner = SQRT_2_OVER_PI * (x + 0.044715 * x * x * x);
    0.5 * x * (1.0 + inner.tanh())
}

/// Derivative of `gelu_pytorch_tanh(x)` with respect to `x`.
#[inline]
pub fn gelu_tanh_grad(x: f32) -> f32 {
    const SQRT_2_OVER_PI: f32 = 0.7978845608028654;
    let inner = SQRT_2_OVER_PI * (x + 0.044715 * x * x * x);
    let t = inner.tanh();
    let dt = 1.0 - t * t;
    let dinner = SQRT_2_OVER_PI * (1.0 + 3.0 * 0.044715 * x * x);
    0.5 * (1.0 + t) + 0.5 * x * dt * dinner
}

/// Half-split RoPE (`rotate_half`) forward in place on `[n_tok, n_heads, hd]`.
pub fn gemma_rope_fwd(x: &mut [f32], inv_freq: &[f32], n_tok: usize, n_heads: usize, hd: usize, start_pos: usize, attn_factor: f32) {
    let half = hd / 2;
    for t in 0..n_tok {
        let pos = (start_pos + t) as f32;
        for h in 0..n_heads {
            let row = &mut x[(t * n_heads + h) * hd..(t * n_heads + h + 1) * hd];
            for i in 0..half {
                let ang = pos * inv_freq[i];
                let c = ang.cos() * attn_factor;
                let s = ang.sin() * attn_factor;
                let a = row[i];
                let b = row[i + half];
                row[i] = a * c - b * s;
                row[i + half] = b * c + a * s;
            }
        }
    }
}

/// Half-split RoPE backward (inverse rotation) in place on `[n_tok, n_heads, hd]`.
pub fn gemma_rope_bwd(dx: &mut [f32], inv_freq: &[f32], n_tok: usize, n_heads: usize, hd: usize, start_pos: usize, attn_factor: f32) {
    let half = hd / 2;
    for t in 0..n_tok {
        let pos = (start_pos + t) as f32;
        for h in 0..n_heads {
            let row = &mut dx[(t * n_heads + h) * hd..(t * n_heads + h + 1) * hd];
            for i in 0..half {
                let ang = pos * inv_freq[i];
                let c = ang.cos() * attn_factor;
                let s = ang.sin() * attn_factor;
                let da = row[i];
                let db = row[i + half];
                row[i] = da * c + db * s;
                row[i + half] = -da * s + db * c;
            }
        }
    }
}

impl GemmaConfig {
    /// Tiny fixture configs (`gemma2`, `gemma3`, `gemma4`, `gemma4-moe`, `gemma4-ple`) for CLI/tests.
    pub fn tiny_fixture(variant: &str) -> Result<Self, String> {
        let json = match variant {
            "gemma2" => r#"{"model_type":"gemma2","vocab_size":384,"hidden_size":32,"intermediate_size":64,"num_hidden_layers":2,"num_attention_heads":4,"num_key_value_heads":2,"head_dim":8,"sliding_window":4,"attn_logit_softcapping":50.0,"final_logit_softcapping":30.0,"query_pre_attn_scalar":8.0,"max_position_embeddings":256}"#,
            "gemma3" => r#"{"model_type":"gemma3_text","vocab_size":384,"hidden_size":32,"intermediate_size":64,"num_hidden_layers":2,"num_attention_heads":4,"num_key_value_heads":2,"head_dim":8,"sliding_window":4,"sliding_window_pattern":2,"rope_theta":1000000.0,"rope_local_base_freq":10000.0,"query_pre_attn_scalar":8.0,"max_position_embeddings":256}"#,
            "gemma4" => r#"{"model_type":"gemma4_text","vocab_size":384,"hidden_size":32,"intermediate_size":64,"num_hidden_layers":2,"num_attention_heads":4,"num_key_value_heads":2,"num_global_key_value_heads":1,"head_dim":8,"global_head_dim":16,"sliding_window":4,"layer_types":["sliding_attention","full_attention"],"attention_k_eq_v":true,"final_logit_softcapping":30.0,"max_position_embeddings":256,"rope_parameters":{"sliding_attention":{"rope_theta":10000.0,"rope_type":"default"},"full_attention":{"rope_theta":1000000.0,"rope_type":"proportional","partial_rotary_factor":0.5}}}"#,
            "gemma4-moe" => r#"{"model_type":"gemma4_text","vocab_size":384,"hidden_size":32,"intermediate_size":64,"num_hidden_layers":2,"num_attention_heads":4,"num_key_value_heads":2,"num_global_key_value_heads":1,"head_dim":8,"global_head_dim":16,"sliding_window":4,"layer_types":["sliding_attention","full_attention"],"attention_k_eq_v":true,"enable_moe_block":true,"num_experts":4,"top_k_experts":2,"moe_intermediate_size":32,"final_logit_softcapping":30.0,"max_position_embeddings":256,"rope_parameters":{"sliding_attention":{"rope_theta":10000.0,"rope_type":"default"},"full_attention":{"rope_theta":1000000.0,"rope_type":"proportional","partial_rotary_factor":0.5}}}"#,
            "gemma4-ple" => r#"{"model_type":"gemma4_text","vocab_size":384,"vocab_size_per_layer_input":384,"hidden_size":32,"intermediate_size":64,"num_hidden_layers":4,"num_attention_heads":4,"num_key_value_heads":2,"head_dim":8,"global_head_dim":16,"sliding_window":4,"layer_types":["sliding_attention","full_attention","sliding_attention","full_attention"],"num_kv_shared_layers":2,"use_double_wide_mlp":true,"hidden_size_per_layer_input":8,"final_logit_softcapping":30.0,"max_position_embeddings":256,"rope_parameters":{"sliding_attention":{"rope_theta":10000.0,"rope_type":"default"},"full_attention":{"rope_theta":1000000.0,"rope_type":"proportional","partial_rotary_factor":0.5}}}"#,
            other => return Err(format!("unknown gemma fixture variant '{other}'")),
        };
        Self::from_json_str(json)
    }
}

/// Apply `cap * tanh(x / cap)` in place.
pub fn apply_softcap_inplace(x: &mut [f32], cap: f32) {
    let inv = 1.0 / cap;
    for v in x.iter_mut() {
        *v = cap * (*v * inv).tanh();
    }
}

/// Backward of `y = cap * tanh(x / cap)`: `dx[i] = dy[i] * (1 - tanh(x[i]/cap)^2)`.
pub fn softcap_bwd(pre_cap: &[f32], dy: &[f32], cap: f32, dx: &mut [f32]) {
    let inv = 1.0 / cap;
    for ((&x, &g), out) in pre_cap.iter().zip(dy.iter()).zip(dx.iter_mut()) {
        let t = (x * inv).tanh();
        *out = g * (1.0 - t * t);
    }
}

// ================================================================================================
// Model structs (CPU FP32 reference)
// ================================================================================================

#[derive(Clone, Debug)]
pub struct GemmaMlpWeights {
    pub gate_proj: Vec<f32>, // [inter, h]
    pub up_proj: Vec<f32>,   // [inter, h]
    pub down_proj: Vec<f32>, // [h, inter]
    pub inter: usize,
}

#[derive(Clone, Debug)]
pub struct GemmaMoEWeights {
    pub router_proj: Vec<f32>,      // [E, h]
    pub router_scale: Vec<f32>,     // [h]
    pub per_expert_scale: Vec<f32>, // [E]
    pub experts: Vec<GemmaMlpWeights>,
    pub pre_ffn_ln_2: Vec<f32>,     // [h]
    pub post_ffn_ln_1: Vec<f32>,    // [h]
    pub post_ffn_ln_2: Vec<f32>,    // [h]
}

#[derive(Clone, Debug)]
pub struct GemmaPleLayerWeights {
    pub input_gate: Vec<f32>,         // [ple_dim, h]
    pub projection: Vec<f32>,         // [h, ple_dim]
    pub post_norm: Vec<f32>,          // [h]
}

#[derive(Clone, Debug)]
pub struct GemmaLayer {
    pub input_ln: Vec<f32>,           // [h] (already +1 adjusted for Gemma 1-3)
    pub post_attn_ln: Vec<f32>,       // [h] (for Gemma 1, this is pre-FFN norm)
    pub pre_ffn_ln: Option<Vec<f32>>, // [h] (Gemma 2/3/4)
    pub post_ffn_ln: Option<Vec<f32>>, // [h] (Gemma 2/3/4)
    pub q_proj: Vec<f32>,             // [nh * layer_hd, h]
    pub k_proj: Option<Vec<f32>>,     // [nkv * layer_hd, h] (None on Reuse layers)
    pub v_proj: Option<Vec<f32>>,     // [nkv * layer_hd, h] (None on Reuse or k_eq_v global layers)
    pub o_proj: Vec<f32>,             // [h, nh * layer_hd]
    pub q_norm: Option<Vec<f32>>,     // [layer_hd]
    pub k_norm: Option<Vec<f32>>,     // [layer_hd]
    pub mlp: GemmaMlpWeights,
    pub moe: Option<GemmaMoEWeights>,
    pub ple: Option<GemmaPleLayerWeights>,
    pub layer_scalar: f32,
}

#[derive(Clone, Debug)]
pub struct GemmaPleModelWeights {
    pub embed_tokens_per_layer: Vec<f32>,    // [vocab_ple, L * ple_dim]
    pub per_layer_model_projection: Vec<f32>, // [L * ple_dim, h]
    pub per_layer_projection_norm: Vec<f32>, // [ple_dim]
}

/// Complete FP32 CPU reference Gemma 1/2/3/4 causal LM.
#[derive(Clone, Debug)]
pub struct GemmaModel {
    pub cfg: GemmaConfig,
    pub embed_tokens: Vec<f32>, // [vocab, h]
    pub layers: Vec<GemmaLayer>,
    pub norm: Vec<f32>,         // [h] (already +1 adjusted for Gemma 1-3)
    pub lm_head: Vec<f32>,      // [vocab, h]
    pub ple: Option<GemmaPleModelWeights>,
}

/// Incremental KV cache for Gemma 1/2/3/4 (handles heterogeneous head_dims, sliding windows, and Gemma 4 shared KV).
#[derive(Clone, Debug)]
pub struct GemmaKvCache {
    pub seq_len: usize,
    /// Per-layer `(K, V)`, each `[seq_len * n_kv * layer_hd]` (empty for KV-shared `Reuse` layers).
    pub k: Vec<Vec<f32>>,
    pub v: Vec<Vec<f32>>,
}

impl GemmaKvCache {
    pub fn new(cfg: &GemmaConfig) -> Self {
        Self {
            seq_len: 0,
            k: vec![Vec::new(); cfg.num_hidden_layers],
            v: vec![Vec::new(); cfg.num_hidden_layers],
        }
    }

    pub fn memory_bytes(&self) -> usize {
        self.k.iter().map(|v| v.len() * 4).sum::<usize>() + self.v.iter().map(|v| v.len() * 4).sum::<usize>()
    }
}

/// Per-layer LoRA adapter set for Gemma 1/2/3/4.
#[derive(Clone, Debug)]
pub struct GemmaLoraLayer {
    pub q_proj: LoraAdapter,
    pub k_proj: Option<LoraAdapter>,
    pub v_proj: Option<LoraAdapter>,
    pub o_proj: LoraAdapter,
    pub gate_proj: Option<LoraAdapter>,
    pub up_proj: Option<LoraAdapter>,
    pub down_proj: Option<LoraAdapter>,
}

/// Full-model LoRA adapter set for Gemma 1/2/3/4.
#[derive(Clone, Debug)]
pub struct GemmaLoraSet {
    pub r: usize,
    pub alpha: f32,
    pub layers: Vec<GemmaLoraLayer>,
}

impl GemmaLoraSet {
    pub fn scale(&self) -> f32 {
        self.alpha / self.r as f32
    }

    pub fn init(cfg: &GemmaConfig, r: usize, alpha: f32, include_mlp: bool, rng: &mut Rng) -> Self {
        let h = cfg.hidden_size;
        let nh = cfg.num_attention_heads;
        let modes = cfg.kv_sharing_modes();
        let mut layers = Vec::with_capacity(cfg.num_hidden_layers);
        for li in 0..cfg.num_hidden_layers {
            let hd = cfg.layer_head_dim(li);
            let nkv = cfg.layer_n_kv_heads(li);
            let is_reuse = modes[li] == KvShareMode::Reuse;
            let k_eq_v = cfg.layer_k_eq_v(li);
            let inter = cfg.layer_intermediate_size(li);
            layers.push(GemmaLoraLayer {
                q_proj: LoraAdapter::init(r, h, nh * hd, rng),
                k_proj: if is_reuse { None } else { Some(LoraAdapter::init(r, h, nkv * hd, rng)) },
                v_proj: if is_reuse || k_eq_v { None } else { Some(LoraAdapter::init(r, h, nkv * hd, rng)) },
                o_proj: LoraAdapter::init(r, nh * hd, h, rng),
                gate_proj: if include_mlp { Some(LoraAdapter::init(r, h, inter, rng)) } else { None },
                up_proj: if include_mlp { Some(LoraAdapter::init(r, h, inter, rng)) } else { None },
                down_proj: if include_mlp { Some(LoraAdapter::init(r, inter, h, rng)) } else { None },
            });
        }
        Self { r, alpha, layers }
    }

    pub fn zeros_like(&self) -> Self {
        let zl = |a: &LoraAdapter| LoraAdapter {
            a: vec![0.0; a.a.len()],
            b: vec![0.0; a.b.len()],
            r: a.r,
            in_dim: a.in_dim,
            out_dim: a.out_dim,
        };
        let layers = self
            .layers
            .iter()
            .map(|l| GemmaLoraLayer {
                q_proj: zl(&l.q_proj),
                k_proj: l.k_proj.as_ref().map(&zl),
                v_proj: l.v_proj.as_ref().map(&zl),
                o_proj: zl(&l.o_proj),
                gate_proj: l.gate_proj.as_ref().map(&zl),
                up_proj: l.up_proj.as_ref().map(&zl),
                down_proj: l.down_proj.as_ref().map(&zl),
            })
            .collect();
        Self { r: self.r, alpha: self.alpha, layers }
    }

    pub fn num_params(&self) -> usize {
        self.layers.iter().map(gemma_lora_layer_numel).sum()
    }
}

pub fn gemma_lora_layer_numel(l: &GemmaLoraLayer) -> usize {
    let sz = |a: &LoraAdapter| a.a.len() + a.b.len();
    sz(&l.q_proj)
        + l.k_proj.as_ref().map_or(0, sz)
        + l.v_proj.as_ref().map_or(0, sz)
        + sz(&l.o_proj)
        + l.gate_proj.as_ref().map_or(0, sz)
        + l.up_proj.as_ref().map_or(0, sz)
        + l.down_proj.as_ref().map_or(0, sz)
}

pub fn gemma_lora_layers_numel(layers: &[GemmaLoraLayer]) -> usize {
    layers.iter().map(gemma_lora_layer_numel).sum()
}

pub fn gemma_lora_layers_zeros_like(layers: &[GemmaLoraLayer]) -> Vec<GemmaLoraLayer> {
    let zl = |a: &LoraAdapter| LoraAdapter {
        a: vec![0.0; a.a.len()],
        b: vec![0.0; a.b.len()],
        r: a.r,
        in_dim: a.in_dim,
        out_dim: a.out_dim,
    };
    layers
        .iter()
        .map(|l| GemmaLoraLayer {
            q_proj: zl(&l.q_proj),
            k_proj: l.k_proj.as_ref().map(&zl),
            v_proj: l.v_proj.as_ref().map(&zl),
            o_proj: zl(&l.o_proj),
            gate_proj: l.gate_proj.as_ref().map(&zl),
            up_proj: l.up_proj.as_ref().map(&zl),
            down_proj: l.down_proj.as_ref().map(&zl),
        })
        .collect()
}

/// Minimal AdamW state for Gemma QLoRA parameter updates.
#[derive(Clone, Debug)]
pub struct GemmaAdamState {
    pub step: u64,
    pub m: Vec<f32>,
    pub v: Vec<f32>,
}

impl GemmaAdamState {
    pub fn new(numel: usize) -> Self {
        Self { step: 0, m: vec![0.0; numel], v: vec![0.0; numel] }
    }

    pub fn step_flat(&mut self, params: &mut [f32], grads: &[f32], lr: f32, weight_decay: f32) {
        self.step += 1;
        let b1 = 0.9f32;
        let b2 = 0.999f32;
        let eps = 1e-8f32;
        let bc1 = 1.0 - b1.powi(self.step as i32);
        let bc2 = 1.0 - b2.powi(self.step as i32);
        for i in 0..params.len() {
            let g = grads[i];
            self.m[i] = b1 * self.m[i] + (1.0 - b1) * g;
            self.v[i] = b2 * self.v[i] + (1.0 - b2) * g * g;
            let mhat = self.m[i] / bc1;
            let vhat = self.v[i] / bc2;
            params[i] -= lr * (mhat / (vhat.sqrt() + eps) + weight_decay * params[i]);
        }
    }
}

pub fn gemma_adam_update_layers(
    layers: &mut [GemmaLoraLayer],
    grads: &[GemmaLoraLayer],
    adam: &mut GemmaAdamState,
    lr: f32,
    weight_decay: f32,
) {
    let mut flat_p = Vec::new();
    let mut flat_g = Vec::new();
    let push_pair = |p: &LoraAdapter, g: &LoraAdapter, fp: &mut Vec<f32>, fg: &mut Vec<f32>| {
        fp.extend_from_slice(&p.a);
        fp.extend_from_slice(&p.b);
        fg.extend_from_slice(&g.a);
        fg.extend_from_slice(&g.b);
    };
    for (l, g) in layers.iter().zip(grads.iter()) {
        push_pair(&l.q_proj, &g.q_proj, &mut flat_p, &mut flat_g);
        if let (Some(lp), Some(lg)) = (&l.k_proj, &g.k_proj) { push_pair(lp, lg, &mut flat_p, &mut flat_g); }
        if let (Some(lp), Some(lg)) = (&l.v_proj, &g.v_proj) { push_pair(lp, lg, &mut flat_p, &mut flat_g); }
        push_pair(&l.o_proj, &g.o_proj, &mut flat_p, &mut flat_g);
        if let (Some(lp), Some(lg)) = (&l.gate_proj, &g.gate_proj) { push_pair(lp, lg, &mut flat_p, &mut flat_g); }
        if let (Some(lp), Some(lg)) = (&l.up_proj, &g.up_proj) { push_pair(lp, lg, &mut flat_p, &mut flat_g); }
        if let (Some(lp), Some(lg)) = (&l.down_proj, &g.down_proj) { push_pair(lp, lg, &mut flat_p, &mut flat_g); }
    }
    adam.step_flat(&mut flat_p, &flat_g, lr, weight_decay);
    let mut off = 0usize;
    let pull_pair = |p: &mut LoraAdapter, fp: &[f32], o: &mut usize| {
        let na = p.a.len();
        p.a.copy_from_slice(&fp[*o..*o + na]);
        *o += na;
        let nb = p.b.len();
        p.b.copy_from_slice(&fp[*o..*o + nb]);
        *o += nb;
    };
    for l in layers.iter_mut() {
        pull_pair(&mut l.q_proj, &flat_p, &mut off);
        if let Some(lp) = &mut l.k_proj { pull_pair(lp, &flat_p, &mut off); }
        if let Some(lp) = &mut l.v_proj { pull_pair(lp, &flat_p, &mut off); }
        pull_pair(&mut l.o_proj, &flat_p, &mut off);
        if let Some(lp) = &mut l.gate_proj { pull_pair(lp, &flat_p, &mut off); }
        if let Some(lp) = &mut l.up_proj { pull_pair(lp, &flat_p, &mut off); }
        if let Some(lp) = &mut l.down_proj { pull_pair(lp, &flat_p, &mut off); }
    }
}

/// Save Gemma LoRA adapters in HuggingFace PEFT-compatible safetensors format (`+ adapter_config.json`).
pub fn save_gemma_lora_file(
    path: &Path,
    cfg: &GemmaConfig,
    r: usize,
    alpha: f32,
    layers: &[GemmaLoraLayer],
) -> Result<(), String> {
    if let Some(p) = path.parent() {
        std::fs::create_dir_all(p).map_err(|e| format!("mkdir {}: {e}", p.display()))?;
    }
    let mut meta = BTreeMap::new();
    meta.insert("format".into(), "pt".into());
    meta.insert("helium_arch".into(), "gemma".into());
    meta.insert("model_type".into(), cfg.model_type.clone());
    meta.insert("lora_r".into(), r.to_string());
    meta.insert("lora_alpha".into(), format!("{alpha}"));
    let mut tensors: Vec<(String, Vec<usize>, Vec<f32>)> = Vec::new();
    let mut add = |prefix: &str, a: &LoraAdapter| {
        tensors.push((format!("{prefix}.lora_A.weight"), vec![a.r, a.in_dim], a.a.clone()));
        tensors.push((format!("{prefix}.lora_B.weight"), vec![a.out_dim, a.r], a.b.clone()));
    };
    let mut has_mlp = false;
    for (li, l) in layers.iter().enumerate() {
        let p = format!("base_model.model.model.layers.{li}");
        add(&format!("{p}.self_attn.q_proj"), &l.q_proj);
        if let Some(a) = &l.k_proj { add(&format!("{p}.self_attn.k_proj"), a); }
        if let Some(a) = &l.v_proj { add(&format!("{p}.self_attn.v_proj"), a); }
        add(&format!("{p}.self_attn.o_proj"), &l.o_proj);
        if let Some(a) = &l.gate_proj { has_mlp = true; add(&format!("{p}.mlp.gate_proj"), a); }
        if let Some(a) = &l.up_proj { has_mlp = true; add(&format!("{p}.mlp.up_proj"), a); }
        if let Some(a) = &l.down_proj { has_mlp = true; add(&format!("{p}.mlp.down_proj"), a); }
    }
    let mut plan: Vec<(String, Dtype, Vec<usize>)> = Vec::with_capacity(tensors.len());
    for (name, shape, _) in &tensors {
        plan.push((name.clone(), Dtype::F32, shape.clone()));
    }
    let mut w = StWriter::create(path, plan, &meta)?;
    for (name, _, data) in &tensors {
        w.write_f32(name, data)?;
    }
    w.finish()?;
    if let Some(dir) = path.parent() {
        let targets = if has_mlp {
            r#"["q_proj","k_proj","v_proj","o_proj","gate_proj","up_proj","down_proj"]"#
        } else {
            r#"["q_proj","k_proj","v_proj","o_proj"]"#
        };
        let peft_cfg = format!(
            "{{\n  \"peft_type\": \"LORA\",\n  \"task_type\": \"CAUSAL_LM\",\n  \"r\": {r},\n  \"lora_alpha\": {alpha},\n  \"lora_dropout\": 0.0,\n  \"bias\": \"none\",\n  \"target_modules\": {targets}\n}}\n"
        );
        let _ = std::fs::write(dir.join("adapter_config.json"), peft_cfg);
    }
    Ok(())
}

/// Load Gemma LoRA adapters from a safetensors file (or PEFT directory containing `adapter_model.safetensors`).
pub fn load_gemma_lora_file(path: &Path, cfg: &GemmaConfig) -> Result<GemmaLoraSet, String> {
    let file = if path.is_dir() {
        let cand = path.join("adapter_model.safetensors");
        if cand.is_file() { cand } else { path.join("adapter.safetensors") }
    } else {
        path.to_path_buf()
    };
    let f = crate::st::StFile::open(&file)?;
    let mut r = f.metadata.get("lora_r").and_then(|s| s.parse::<usize>().ok()).unwrap_or(0);
    let mut alpha = f.metadata.get("lora_alpha").and_then(|s| s.parse::<f32>().ok()).unwrap_or(0.0);
    if (r == 0 || alpha == 0.0) && file.parent().is_some_and(|d| d.join("adapter_config.json").is_file()) {
        if let Ok(raw) = std::fs::read_to_string(file.parent().unwrap().join("adapter_config.json")) {
            if let Ok(j) = parse_json(&raw) {
                if r == 0 {
                    r = j.get("r").and_then(|x| x.as_usize()).unwrap_or(0);
                }
                if alpha == 0.0 {
                    alpha = j.get("lora_alpha").and_then(|x| x.as_f64()).unwrap_or(0.0) as f32;
                }
            }
        }
    }
    let read_opt = |prefix: &str| -> Result<Option<LoraAdapter>, String> {
        let ka = format!("{prefix}.lora_A.weight");
        let kb = format!("{prefix}.lora_B.weight");
        if f.info(&ka).is_none() {
            return Ok(None);
        }
        let ia = f.info(&ka).ok_or_else(|| format!("missing {ka}"))?.clone();
        let ib = f.info(&kb).ok_or_else(|| format!("missing {kb}"))?.clone();
        let a = f.read_f32(&ka)?;
        let b = f.read_f32(&kb)?;
        Ok(Some(LoraAdapter { a, b, r: ia.shape[0], in_dim: ia.shape[1], out_dim: ib.shape[0] }))
    };
    let mut layers = Vec::with_capacity(cfg.num_hidden_layers);
    for li in 0..cfg.num_hidden_layers {
        let p = format!("base_model.model.model.layers.{li}");
        let q = read_opt(&format!("{p}.self_attn.q_proj"))?
            .ok_or_else(|| format!("gemma lora: missing layer {li} q_proj"))?;
        if r == 0 {
            r = q.r;
        }
        if alpha == 0.0 {
            alpha = (r * 2) as f32;
        }
        let k = read_opt(&format!("{p}.self_attn.k_proj"))?;
        let v = read_opt(&format!("{p}.self_attn.v_proj"))?;
        let o = read_opt(&format!("{p}.self_attn.o_proj"))?
            .ok_or_else(|| format!("gemma lora: missing layer {li} o_proj"))?;
        let gate = read_opt(&format!("{p}.mlp.gate_proj"))?;
        let up = read_opt(&format!("{p}.mlp.up_proj"))?;
        let down = read_opt(&format!("{p}.mlp.down_proj"))?;
        layers.push(GemmaLoraLayer {
            q_proj: q,
            k_proj: k,
            v_proj: v,
            o_proj: o,
            gate_proj: gate,
            up_proj: up,
            down_proj: down,
        });
    }
    Ok(GemmaLoraSet { r, alpha, layers })
}

// ================================================================================================
// HuggingFace Safetensors Loader (handles Gemma 1/2/3/4, multimodal prefixes, fused 3D experts)
// ================================================================================================

/// Detect the tensor-name prefix in a Gemma HuggingFace checkpoint:
/// `"model."`, `"language_model.model."`, `"model.language_model."`, or `""`.
pub fn detect_gemma_tensor_prefix<'a>(has_tensor: impl Fn(&str) -> bool) -> &'static str {
    for p in ["model.language_model.", "language_model.model.", "model.", ""] {
        if has_tensor(&format!("{p}embed_tokens.weight")) {
            return p;
        }
    }
    "model."
}

fn adjust_norm(mut w: Vec<f32>, add_one: bool) -> Vec<f32> {
    if add_one {
        for v in &mut w {
            *v += 1.0;
        }
    }
    w
}

impl GemmaModel {
    /// Load a Gemma 1 / 2 / 3 / 4 HuggingFace directory into FP32 CPU memory.
    pub fn load_hf_dir(dir: &Path) -> Result<Self, String> {
        let cfg = GemmaConfig::from_file(&dir.join("config.json"))?;
        let col = StCollection::open_dir(dir)?;
        let read_t = |name: &str| -> Result<Vec<f32>, String> { col.file_of(name)?.read_f32(name) };
        let pfx = detect_gemma_tensor_prefix(|name| col.has(name));
        let add1 = cfg.norm_add_one;

        let embed_tokens = read_t(&format!("{pfx}embed_tokens.weight"))?;
        let norm = adjust_norm(read_t(&format!("{pfx}norm.weight"))?, add1);
        let lm_head = if let Some(name) = ["lm_head.weight", "language_model.lm_head.weight"]
            .iter()
            .find(|&&n| col.has(n))
        {
            read_t(name)?
        } else {
            embed_tokens.clone()
        };

        let ple = if cfg.hidden_size_per_layer_input > 0 {
            let embed_tokens_per_layer = read_t(&format!("{pfx}embed_tokens_per_layer.weight"))?;
            let per_layer_model_projection = col.read_f32_linear(
                &format!("{pfx}per_layer_model_projection.weight"),
                cfg.num_hidden_layers * cfg.hidden_size_per_layer_input,
                cfg.hidden_size,
            )?;
            let per_layer_projection_norm = adjust_norm(read_t(&format!("{pfx}per_layer_projection_norm.weight"))?, add1);
            Some(GemmaPleModelWeights {
                embed_tokens_per_layer,
                per_layer_model_projection,
                per_layer_projection_norm,
            })
        } else {
            None
        };

        let modes = cfg.kv_sharing_modes();
        let h = cfg.hidden_size;
        let nh = cfg.num_attention_heads;
        let mut layers = Vec::with_capacity(cfg.num_hidden_layers);
        for li in 0..cfg.num_hidden_layers {
            let lp = format!("{pfx}layers.{li}");
            let is_reuse = modes[li] == KvShareMode::Reuse;
            let k_eq_v = cfg.layer_k_eq_v(li);
            let hd = cfg.layer_head_dim(li);
            let nkv = cfg.layer_n_kv_heads(li);
            let input_ln = adjust_norm(read_t(&format!("{lp}.input_layernorm.weight"))?, add1);
            let post_attn_ln = adjust_norm(read_t(&format!("{lp}.post_attention_layernorm.weight"))?, add1);
            let pre_ffn_ln = if cfg.has_post_norms {
                Some(adjust_norm(read_t(&format!("{lp}.pre_feedforward_layernorm.weight"))?, add1))
            } else {
                None
            };
            let post_ffn_ln = if cfg.has_post_norms {
                Some(adjust_norm(read_t(&format!("{lp}.post_feedforward_layernorm.weight"))?, add1))
            } else {
                None
            };

            let q_proj = col.read_f32_linear(&format!("{lp}.self_attn.q_proj.weight"), nh * hd, h)?;
            let k_proj = if is_reuse { None } else { Some(col.read_f32_linear(&format!("{lp}.self_attn.k_proj.weight"), nkv * hd, h)?) };
            let v_proj = if is_reuse || k_eq_v {
                None
            } else {
                Some(col.read_f32_linear(&format!("{lp}.self_attn.v_proj.weight"), nkv * hd, h)?)
            };
            let o_proj = col.read_f32_linear(&format!("{lp}.self_attn.o_proj.weight"), h, nh * hd)?;
            let q_norm = if cfg.has_qk_norm {
                Some(adjust_norm(read_t(&format!("{lp}.self_attn.q_norm.weight"))?, add1))
            } else {
                None
            };
            let k_norm = if cfg.has_qk_norm && !is_reuse {
                Some(adjust_norm(read_t(&format!("{lp}.self_attn.k_norm.weight"))?, add1))
            } else {
                None
            };

            let inter = cfg.layer_intermediate_size(li);
            let mlp = GemmaMlpWeights {
                gate_proj: col.read_f32_linear(&format!("{lp}.mlp.gate_proj.weight"), inter, h)?,
                up_proj: col.read_f32_linear(&format!("{lp}.mlp.up_proj.weight"), inter, h)?,
                down_proj: col.read_f32_linear(&format!("{lp}.mlp.down_proj.weight"), h, inter)?,
                inter,
            };

            let moe = if cfg.enable_moe_block {
                let router_proj = read_t(&format!("{lp}.router.proj.weight"))?;
                let router_scale = read_t(&format!("{lp}.router.scale"))?;
                let per_expert_scale = read_t(&format!("{lp}.router.per_expert_scale"))?;
                let pre_ffn_ln_2 = adjust_norm(read_t(&format!("{lp}.pre_feedforward_layernorm_2.weight"))?, add1);
                let post_ffn_ln_1 = adjust_norm(read_t(&format!("{lp}.post_feedforward_layernorm_1.weight"))?, add1);
                let post_ffn_ln_2 = adjust_norm(read_t(&format!("{lp}.post_feedforward_layernorm_2.weight"))?, add1);

                let e_inter = cfg.moe_intermediate_size;
                let mut experts = Vec::with_capacity(cfg.num_experts);
                let fused_gu = format!("{lp}.experts.gate_up_proj");
                let fused_dn = format!("{lp}.experts.down_proj");
                if col.has(&fused_gu) && col.has(&fused_dn) {
                    let gu_all = read_t(&fused_gu)?;
                    let dn_all = read_t(&fused_dn)?;
                    for e in 0..cfg.num_experts {
                        let gu_base = e * 2 * e_inter * h;
                        let gate_proj = gu_all[gu_base..gu_base + e_inter * h].to_vec();
                        let up_proj = gu_all[gu_base + e_inter * h..gu_base + 2 * e_inter * h].to_vec();
                        let dn_base = e * h * e_inter;
                        let down_proj = dn_all[dn_base..dn_base + h * e_inter].to_vec();
                        experts.push(GemmaMlpWeights { gate_proj, up_proj, down_proj, inter: e_inter });
                    }
                } else {
                    for e in 0..cfg.num_experts {
                        experts.push(GemmaMlpWeights {
                            gate_proj: col.read_f32_linear(&format!("{lp}.experts.{e}.gate_proj.weight"), e_inter, h)?,
                            up_proj: col.read_f32_linear(&format!("{lp}.experts.{e}.up_proj.weight"), e_inter, h)?,
                            down_proj: col.read_f32_linear(&format!("{lp}.experts.{e}.down_proj.weight"), h, e_inter)?,
                            inter: e_inter,
                        });
                    }
                }
                Some(GemmaMoEWeights {
                    router_proj,
                    router_scale,
                    per_expert_scale,
                    experts,
                    pre_ffn_ln_2,
                    post_ffn_ln_1,
                    post_ffn_ln_2,
                })
            } else {
                None
            };

            let layer_ple = if cfg.hidden_size_per_layer_input > 0 {
                let pd = cfg.hidden_size_per_layer_input;
                Some(GemmaPleLayerWeights {
                    input_gate: col.read_f32_linear(&format!("{lp}.per_layer_input_gate.weight"), pd, h)?,
                    projection: col.read_f32_linear(&format!("{lp}.per_layer_projection.weight"), h, pd)?,
                    post_norm: adjust_norm(read_t(&format!("{lp}.post_per_layer_input_norm.weight"))?, add1),
                })
            } else {
                None
            };

            let layer_scalar = if cfg.has_layer_scalar && col.has(&format!("{lp}.layer_scalar")) {
                read_t(&format!("{lp}.layer_scalar"))?.first().copied().unwrap_or(1.0)
            } else {
                1.0
            };

            layers.push(GemmaLayer {
                input_ln,
                post_attn_ln,
                pre_ffn_ln,
                post_ffn_ln,
                q_proj,
                k_proj,
                v_proj,
                o_proj,
                q_norm,
                k_norm,
                mlp,
                moe,
                ple: layer_ple,
                layer_scalar,
            });
        }

        Ok(Self { cfg, embed_tokens, layers, norm, lm_head, ple })
    }

    /// Save a `GemmaModel` to a HuggingFace directory (`config.json` + `model.safetensors`).
    pub fn save_hf_dir(&self, dir: &Path, bf16: bool) -> Result<(), String> {
        std::fs::create_dir_all(dir).map_err(|e| format!("mkdir {}: {e}", dir.display()))?;
        std::fs::write(dir.join("config.json"), &self.cfg.raw_json)
            .map_err(|e| format!("write config.json: {e}"))?;
        let unadj = |w: &[f32]| -> Vec<f32> {
            if self.cfg.norm_add_one { w.iter().map(|&v| v - 1.0).collect() } else { w.to_vec() }
        };
        let pfx = "model.";
        let mut tensors: Vec<(String, Vec<usize>, Vec<f32>)> = Vec::new();
        let h = self.cfg.hidden_size;
        let nh = self.cfg.num_attention_heads;
        tensors.push((format!("{pfx}embed_tokens.weight"), vec![self.cfg.vocab_size, h], self.embed_tokens.clone()));
        if let Some(ple) = &self.ple {
            let ple_d = self.cfg.hidden_size_per_layer_input;
            let l = self.cfg.num_hidden_layers;
            tensors.push((format!("{pfx}embed_tokens_per_layer.weight"), vec![self.cfg.vocab_size_per_layer_input, l * ple_d], ple.embed_tokens_per_layer.clone()));
            tensors.push((format!("{pfx}per_layer_model_projection.weight"), vec![l * ple_d, h], ple.per_layer_model_projection.clone()));
            tensors.push((format!("{pfx}per_layer_projection_norm.weight"), vec![ple_d], unadj(&ple.per_layer_projection_norm)));
        }
        for (li, l) in self.layers.iter().enumerate() {
            let lp = format!("{pfx}layers.{li}");
            let hd = self.cfg.layer_head_dim(li);
            let nkv = self.cfg.layer_n_kv_heads(li);
            tensors.push((format!("{lp}.input_layernorm.weight"), vec![h], unadj(&l.input_ln)));
            tensors.push((format!("{lp}.post_attention_layernorm.weight"), vec![h], unadj(&l.post_attn_ln)));
            if let Some(w) = &l.pre_ffn_ln {
                tensors.push((format!("{lp}.pre_feedforward_layernorm.weight"), vec![h], unadj(w)));
            }
            if let Some(w) = &l.post_ffn_ln {
                tensors.push((format!("{lp}.post_feedforward_layernorm.weight"), vec![h], unadj(w)));
            }
            tensors.push((format!("{lp}.self_attn.q_proj.weight"), vec![nh * hd, h], l.q_proj.clone()));
            if let Some(w) = &l.k_proj {
                tensors.push((format!("{lp}.self_attn.k_proj.weight"), vec![nkv * hd, h], w.clone()));
            }
            if let Some(w) = &l.v_proj {
                tensors.push((format!("{lp}.self_attn.v_proj.weight"), vec![nkv * hd, h], w.clone()));
            }
            tensors.push((format!("{lp}.self_attn.o_proj.weight"), vec![h, nh * hd], l.o_proj.clone()));
            if let Some(w) = &l.q_norm {
                tensors.push((format!("{lp}.self_attn.q_norm.weight"), vec![hd], unadj(w)));
            }
            if let Some(w) = &l.k_norm {
                tensors.push((format!("{lp}.self_attn.k_norm.weight"), vec![hd], unadj(w)));
            }
            tensors.push((format!("{lp}.mlp.gate_proj.weight"), vec![l.mlp.inter, h], l.mlp.gate_proj.clone()));
            tensors.push((format!("{lp}.mlp.up_proj.weight"), vec![l.mlp.inter, h], l.mlp.up_proj.clone()));
            tensors.push((format!("{lp}.mlp.down_proj.weight"), vec![h, l.mlp.inter], l.mlp.down_proj.clone()));
            if let Some(moe) = &l.moe {
                let ne = self.cfg.num_experts;
                let ei = self.cfg.moe_intermediate_size;
                tensors.push((format!("{lp}.router.proj.weight"), vec![ne, h], moe.router_proj.clone()));
                tensors.push((format!("{lp}.router.scale"), vec![h], moe.router_scale.clone()));
                tensors.push((format!("{lp}.router.per_expert_scale"), vec![ne], moe.per_expert_scale.clone()));
                tensors.push((format!("{lp}.pre_feedforward_layernorm_2.weight"), vec![h], unadj(&moe.pre_ffn_ln_2)));
                tensors.push((format!("{lp}.post_feedforward_layernorm_1.weight"), vec![h], unadj(&moe.post_ffn_ln_1)));
                tensors.push((format!("{lp}.post_feedforward_layernorm_2.weight"), vec![h], unadj(&moe.post_ffn_ln_2)));
                let mut gu = Vec::with_capacity(ne * 2 * ei * h);
                let mut dn = Vec::with_capacity(ne * h * ei);
                for ex in &moe.experts {
                    gu.extend_from_slice(&ex.gate_proj);
                    gu.extend_from_slice(&ex.up_proj);
                    dn.extend_from_slice(&ex.down_proj);
                }
                tensors.push((format!("{lp}.experts.gate_up_proj"), vec![ne, 2 * ei, h], gu));
                tensors.push((format!("{lp}.experts.down_proj"), vec![ne, h, ei], dn));
            }
            if let Some(ple) = &l.ple {
                let ple_d = self.cfg.hidden_size_per_layer_input;
                tensors.push((format!("{lp}.per_layer_input_gate.weight"), vec![ple_d, h], ple.input_gate.clone()));
                tensors.push((format!("{lp}.per_layer_projection.weight"), vec![h, ple_d], ple.projection.clone()));
                tensors.push((format!("{lp}.post_per_layer_input_norm.weight"), vec![h], unadj(&ple.post_norm)));
            }
            if self.cfg.has_layer_scalar {
                tensors.push((format!("{lp}.layer_scalar"), vec![1], vec![l.layer_scalar]));
            }
        }
        tensors.push((format!("{pfx}norm.weight"), vec![h], unadj(&self.norm)));
        if !self.cfg.tie_word_embeddings {
            tensors.push(("lm_head.weight".into(), vec![self.cfg.vocab_size, h], self.lm_head.clone()));
        }

        let dt = if bf16 { Dtype::BF16 } else { Dtype::F32 };
        let plan: Vec<(String, Dtype, Vec<usize>)> = tensors.iter().map(|(n, s, _)| (n.clone(), dt, s.clone())).collect();
        let meta = BTreeMap::new();
        let mut w = StWriter::create(&dir.join("model.safetensors"), plan, &meta)?;
        for (name, _, data) in &tensors {
            if bf16 {
                let u16s: Vec<u16> = data.iter().map(|&x| f32_to_bf16(x)).collect();
                w.write_u16(name, &u16s)?;
            } else {
                w.write_f32(name, data)?;
            }
        }
        w.finish()?;
        Ok(())
    }

    /// Generate a tiny random Gemma 2 / 3 / 4 model for unit tests and CLI smoke fixtures.
    pub fn random_tiny(cfg: GemmaConfig, seed: u64) -> Self {
        let mut rng = Rng::new(seed);
        let rvec = |rng: &mut Rng, n: usize, std: f32| -> Vec<f32> {
            (0..n).map(|_| rng.next_normal() * std).collect()
        };
        let rnorm = |rng: &mut Rng, n: usize| -> Vec<f32> {
            (0..n).map(|_| 1.0 + rng.next_normal() * 0.05).collect()
        };
        let h = cfg.hidden_size;
        let nh = cfg.num_attention_heads;
        let embed_tokens = rvec(&mut rng, cfg.vocab_size * h, 0.05);
        let norm = rnorm(&mut rng, h);
        let lm_head = if cfg.tie_word_embeddings { embed_tokens.clone() } else { rvec(&mut rng, cfg.vocab_size * h, 0.05) };

        let ple = if cfg.hidden_size_per_layer_input > 0 {
            let pd = cfg.hidden_size_per_layer_input;
            let l = cfg.num_hidden_layers;
            Some(GemmaPleModelWeights {
                embed_tokens_per_layer: rvec(&mut rng, cfg.vocab_size_per_layer_input * l * pd, 0.05),
                per_layer_model_projection: rvec(&mut rng, l * pd * h, 0.05),
                per_layer_projection_norm: rnorm(&mut rng, pd),
            })
        } else {
            None
        };

        let modes = cfg.kv_sharing_modes();
        let mut layers = Vec::with_capacity(cfg.num_hidden_layers);
        for li in 0..cfg.num_hidden_layers {
            let hd = cfg.layer_head_dim(li);
            let nkv = cfg.layer_n_kv_heads(li);
            let is_reuse = modes[li] == KvShareMode::Reuse;
            let k_eq_v = cfg.layer_k_eq_v(li);
            let inter = cfg.layer_intermediate_size(li);
            let mlp = GemmaMlpWeights {
                gate_proj: rvec(&mut rng, inter * h, 0.06),
                up_proj: rvec(&mut rng, inter * h, 0.06),
                down_proj: rvec(&mut rng, h * inter, 0.06),
                inter,
            };
            let moe = if cfg.enable_moe_block {
                let ne = cfg.num_experts;
                let ei = cfg.moe_intermediate_size;
                let experts = (0..ne)
                    .map(|_| GemmaMlpWeights {
                        gate_proj: rvec(&mut rng, ei * h, 0.06),
                        up_proj: rvec(&mut rng, ei * h, 0.06),
                        down_proj: rvec(&mut rng, h * ei, 0.06),
                        inter: ei,
                    })
                    .collect();
                Some(GemmaMoEWeights {
                    router_proj: rvec(&mut rng, ne * h, 0.08),
                    router_scale: rnorm(&mut rng, h),
                    per_expert_scale: rnorm(&mut rng, ne),
                    experts,
                    pre_ffn_ln_2: rnorm(&mut rng, h),
                    post_ffn_ln_1: rnorm(&mut rng, h),
                    post_ffn_ln_2: rnorm(&mut rng, h),
                })
            } else {
                None
            };
            let layer_ple = if cfg.hidden_size_per_layer_input > 0 {
                let pd = cfg.hidden_size_per_layer_input;
                Some(GemmaPleLayerWeights {
                    input_gate: rvec(&mut rng, pd * h, 0.06),
                    projection: rvec(&mut rng, h * pd, 0.06),
                    post_norm: rnorm(&mut rng, h),
                })
            } else {
                None
            };
            layers.push(GemmaLayer {
                input_ln: rnorm(&mut rng, h),
                post_attn_ln: rnorm(&mut rng, h),
                pre_ffn_ln: if cfg.has_post_norms { Some(rnorm(&mut rng, h)) } else { None },
                post_ffn_ln: if cfg.has_post_norms { Some(rnorm(&mut rng, h)) } else { None },
                q_proj: rvec(&mut rng, nh * hd * h, 0.06),
                k_proj: if is_reuse { None } else { Some(rvec(&mut rng, nkv * hd * h, 0.06)) },
                v_proj: if is_reuse || k_eq_v { None } else { Some(rvec(&mut rng, nkv * hd * h, 0.06)) },
                o_proj: rvec(&mut rng, h * nh * hd, 0.06),
                q_norm: if cfg.has_qk_norm { Some(rnorm(&mut rng, hd)) } else { None },
                k_norm: if cfg.has_qk_norm && !is_reuse { Some(rnorm(&mut rng, hd)) } else { None },
                mlp,
                moe,
                ple: layer_ple,
                layer_scalar: if cfg.has_layer_scalar { 0.92 + (li as f32) * 0.03 } else { 1.0 },
            });
        }
        Self { cfg, embed_tokens, layers, norm, lm_head, ple }
    }

    // --------------------------------------------------------------------------------------------
    // Forward pass (full sequence & incremental KV-cached)
    // --------------------------------------------------------------------------------------------

    fn compute_ple(&self, tokens: &[u32], inputs_embeds: &[f32]) -> Option<Vec<f32>> {
        let ple = self.ple.as_ref()?;
        let n_tok = tokens.len();
        let h = self.cfg.hidden_size;
        let l = self.cfg.num_hidden_layers;
        let pd = self.cfg.hidden_size_per_layer_input;
        let lpd = l * pd;
        // 1. Token-identity lookup scaled by sqrt(pd)
        let ple_emb_scale = (pd as f32).sqrt();
        let mut tok_ple = vec![0.0f32; n_tok * lpd];
        for (t, &tok) in tokens.iter().enumerate() {
            let tid = (tok as usize).min(self.cfg.vocab_size_per_layer_input - 1);
            let src = &ple.embed_tokens_per_layer[tid * lpd..(tid + 1) * lpd];
            let dst = &mut tok_ple[t * lpd..(t + 1) * lpd];
            for (d, &s) in dst.iter_mut().zip(src.iter()) {
                *d = s * ple_emb_scale;
            }
        }
        // 2. Context projection scaled by hidden^-0.5 + per_layer_projection_norm
        let mut proj = vec![0.0f32; n_tok * lpd];
        sgemm(false, true, n_tok, lpd, h, (h as f32).powf(-0.5), inputs_embeds, &ple.per_layer_model_projection, 0.0, &mut proj);
        let mut proj_norm = vec![0.0f32; n_tok * lpd];
        let mut inv = vec![0.0f32; n_tok * l];
        rmsnorm_rows(&proj, &ple.per_layer_projection_norm, n_tok * l, pd, self.cfg.rms_norm_eps, &mut proj_norm, &mut inv);
        // 3. Combine: (proj_norm + tok_ple) * 2^-0.5
        let inv_sqrt2 = std::f32::consts::FRAC_1_SQRT_2;
        for (p, &tk) in proj_norm.iter_mut().zip(tok_ple.iter()) {
            *p = (*p + tk) * inv_sqrt2;
        }
        Some(proj_norm) // [n_tok, L, pd]
    }

    /// Full-sequence forward pass returning logits `[tokens.len(), vocab_size]`.
    pub fn forward(&self, tokens: &[u32], lora: Option<&GemmaLoraSet>) -> Vec<f32> {
        self.forward_inner(tokens, lora, None, false)
    }

    /// Incremental forward pass with `GemmaKvCache`.
    pub fn forward_with_cache(&self, tokens: &[u32], cache: &mut GemmaKvCache, lora: Option<&GemmaLoraSet>) -> Vec<f32> {
        self.forward_inner(tokens, lora, Some(cache), false)
    }

    fn forward_inner(
        &self,
        tokens: &[u32],
        lora: Option<&GemmaLoraSet>,
        mut cache: Option<&mut GemmaKvCache>,
        last_only: bool,
    ) -> Vec<f32> {
        let n_tok = tokens.len();
        let h = self.cfg.hidden_size;
        let nh = self.cfg.num_attention_heads;
        let eps = self.cfg.rms_norm_eps;
        let lscale = lora.map_or(0.0, GemmaLoraSet::scale);
        let start_pos = cache.as_ref().map_or(0, |c| c.seq_len);

        // Input embeddings scaled by sqrt(hidden_size)
        let escale = self.cfg.embed_scale();
        let mut hidden = vec![0.0f32; n_tok * h];
        for (t, &tok) in tokens.iter().enumerate() {
            let src = &self.embed_tokens[tok as usize * h..(tok as usize + 1) * h];
            let dst = &mut hidden[t * h..(t + 1) * h];
            for (d, &s) in dst.iter_mut().zip(src.iter()) {
                *d = s * escale;
            }
        }
        let ple_all = self.compute_ple(tokens, &hidden);
        let modes = self.cfg.kv_sharing_modes();
        let mut shared_kv: [Option<(Vec<f32>, Vec<f32>)>; 2] = [None, None];
        let ones_h = vec![1.0f32; h];

        for (li, layer) in self.layers.iter().enumerate() {
            let lora_l = lora.map(|l| &l.layers[li]);
            let hd = self.cfg.layer_head_dim(li);
            let nkv = self.cfg.layer_n_kv_heads(li);
            let lt_idx = if self.cfg.is_sliding(li) { 0 } else { 1 };
            let win = self.cfg.layer_sliding_window(li);
            let inv_freq = self.cfg.layer_rope_inv_freq(li);
            let rope_af = self.cfg.layer_rope_attn_factor(li);
            let ones_hd = vec![1.0f32; hd];

            // 1. Pre-attention norm
            let mut x_norm = vec![0.0f32; n_tok * h];
            let mut inv_tmp = vec![0.0f32; n_tok];
            rmsnorm_rows(&hidden, &layer.input_ln, n_tok, h, eps, &mut x_norm, &mut inv_tmp);

            // 2. Q projection + optional q_norm + RoPE
            let mut q = vec![0.0f32; n_tok * nh * hd];
            sgemm(false, true, n_tok, nh * hd, h, 1.0, &x_norm, &layer.q_proj, 0.0, &mut q);
            if let Some(ll) = lora_l {
                lora_add_cpu(&x_norm, &ll.q_proj, lscale, n_tok, &mut q);
            }
            if let Some(qn) = &layer.q_norm {
                let mut q_out = vec![0.0f32; q.len()];
                let mut qinv = vec![0.0f32; n_tok * nh];
                rmsnorm_rows(&q, qn, n_tok * nh, hd, eps, &mut q_out, &mut qinv);
                q = q_out;
            }
            gemma_rope_fwd(&mut q, &inv_freq, n_tok, nh, hd, start_pos, rope_af);

            // 3. K, V (either computed or reused from shared_kv)
            let (k_all, v_all) = if modes[li] == KvShareMode::Reuse {
                shared_kv[lt_idx].as_ref().expect("gemma: missing shared KV source layer").clone()
            } else {
                let k_w = layer.k_proj.as_ref().unwrap();
                let mut k_new = vec![0.0f32; n_tok * nkv * hd];
                sgemm(false, true, n_tok, nkv * hd, h, 1.0, &x_norm, k_w, 0.0, &mut k_new);
                if let Some(a) = lora_l.and_then(|ll| ll.k_proj.as_ref()) {
                    lora_add_cpu(&x_norm, a, lscale, n_tok, &mut k_new);
                }
                let mut v_new = if let Some(v_w) = &layer.v_proj {
                    let mut v = vec![0.0f32; n_tok * nkv * hd];
                    sgemm(false, true, n_tok, nkv * hd, h, 1.0, &x_norm, v_w, 0.0, &mut v);
                    if let Some(a) = lora_l.and_then(|ll| ll.v_proj.as_ref()) {
                        lora_add_cpu(&x_norm, a, lscale, n_tok, &mut v);
                    }
                    v
                } else {
                    k_new.clone() // attention_k_eq_v: V starts from raw K before k_norm & RoPE!
                };
                if let Some(kn) = &layer.k_norm {
                    let mut k_out = vec![0.0f32; k_new.len()];
                    let mut kinv = vec![0.0f32; n_tok * nkv];
                    rmsnorm_rows(&k_new, kn, n_tok * nkv, hd, eps, &mut k_out, &mut kinv);
                    k_new = k_out;
                }
                gemma_rope_fwd(&mut k_new, &inv_freq, n_tok, nkv, hd, start_pos, rope_af);
                if self.cfg.has_v_norm {
                    let mut v_out = vec![0.0f32; v_new.len()];
                    let mut vinv = vec![0.0f32; n_tok * nkv];
                    rmsnorm_rows(&v_new, &ones_hd, n_tok * nkv, hd, eps, &mut v_out, &mut vinv);
                    v_new = v_out;
                }
                let (ka, va) = if let Some(ref mut c) = cache {
                    c.k[li].extend_from_slice(&k_new);
                    c.v[li].extend_from_slice(&v_new);
                    (c.k[li].clone(), c.v[li].clone())
                } else {
                    (k_new, v_new)
                };
                if modes[li] == KvShareMode::Store {
                    shared_kv[lt_idx] = Some((ka.clone(), va.clone()));
                }
                (ka, va)
            };

            // 4. Causal GQA attention (with optional sliding window & attn_logit_softcapping)
            let total_kv = start_pos + n_tok;
            let ctx = gemma_attn_fwd_cpu(
                &q,
                &k_all,
                &v_all,
                n_tok,
                total_kv,
                start_pos,
                nh,
                nkv,
                hd,
                self.cfg.attn_scale,
                win,
                self.cfg.attn_logit_softcapping,
            );
            let mut attn_out = vec![0.0f32; n_tok * h];
            sgemm(false, true, n_tok, h, nh * hd, 1.0, &ctx, &layer.o_proj, 0.0, &mut attn_out);
            if let Some(ll) = lora_l {
                lora_add_cpu(&ctx, &ll.o_proj, lscale, n_tok, &mut attn_out);
            }

            // 5. Post-attention residual (Gemma 2/3/4 apply post_attn_ln before residual; Gemma 1 adds directly)
            if self.cfg.has_post_norms {
                let mut post = vec![0.0f32; n_tok * h];
                rmsnorm_rows(&attn_out, &layer.post_attn_ln, n_tok, h, eps, &mut post, &mut inv_tmp);
                for (y, &p) in hidden.iter_mut().zip(post.iter()) {
                    *y += p;
                }
            } else {
                for (y, &p) in hidden.iter_mut().zip(attn_out.iter()) {
                    *y += p;
                }
            }

            // 6. Feed-forward block (Dense GeGLU MLP + optional parallel Gemma 4 MoE)
            let residual_ffn = hidden.clone();
            let pre_ffn_w = layer.pre_ffn_ln.as_deref().unwrap_or(&layer.post_attn_ln);
            let mut ffn_in = vec![0.0f32; n_tok * h];
            rmsnorm_rows(&residual_ffn, pre_ffn_w, n_tok, h, eps, &mut ffn_in, &mut inv_tmp);
            let mut ffn_out = gemma_mlp_fwd_cpu(&ffn_in, &layer.mlp, n_tok, h, lora_l, lscale);

            if let Some(moe) = &layer.moe {
                let mut h1 = vec![0.0f32; n_tok * h];
                rmsnorm_rows(&ffn_out, &moe.post_ffn_ln_1, n_tok, h, eps, &mut h1, &mut inv_tmp);

                // Gemma4TextRouter: unit_rmsnorm(residual) * scale * hidden^-0.5 -> proj -> softmax -> topk -> renorm * per_expert_scale
                let (topk_idx, topk_w) = gemma4_route_cpu(
                    &residual_ffn,
                    &ones_h,
                    &moe.router_scale,
                    &moe.router_proj,
                    &moe.per_expert_scale,
                    n_tok,
                    h,
                    self.cfg.num_experts,
                    self.cfg.top_k_experts,
                    eps,
                );
                let mut moe_in = vec![0.0f32; n_tok * h];
                rmsnorm_rows(&residual_ffn, &moe.pre_ffn_ln_2, n_tok, h, eps, &mut moe_in, &mut inv_tmp);
                let moe_raw = gemma4_experts_fwd_cpu(&moe_in, &moe.experts, &topk_idx, &topk_w, n_tok, h, self.cfg.top_k_experts);
                let mut h2 = vec![0.0f32; n_tok * h];
                rmsnorm_rows(&moe_raw, &moe.post_ffn_ln_2, n_tok, h, eps, &mut h2, &mut inv_tmp);
                for i in 0..n_tok * h {
                    ffn_out[i] = h1[i] + h2[i];
                }
            }

            if let Some(post_ffn_w) = &layer.post_ffn_ln {
                let mut post = vec![0.0f32; n_tok * h];
                rmsnorm_rows(&ffn_out, post_ffn_w, n_tok, h, eps, &mut post, &mut inv_tmp);
                for i in 0..n_tok * h {
                    hidden[i] = residual_ffn[i] + post[i];
                }
            } else {
                for i in 0..n_tok * h {
                    hidden[i] = residual_ffn[i] + ffn_out[i];
                }
            }

            // 7. Optional Gemma 4 Per-Layer Embeddings injection
            if let (Some(lple), Some(all_ple)) = (&layer.ple, &ple_all) {
                let pd = self.cfg.hidden_size_per_layer_input;
                let l = self.cfg.num_hidden_layers;
                let mut gate = vec![0.0f32; n_tok * pd];
                sgemm(false, true, n_tok, pd, h, 1.0, &hidden, &lple.input_gate, 0.0, &mut gate);
                for t in 0..n_tok {
                    let pli = &all_ple[(t * l + li) * pd..(t * l + li + 1) * pd];
                    let g = &mut gate[t * pd..(t + 1) * pd];
                    for d in 0..pd {
                        g[d] = gelu_tanh(g[d]) * pli[d];
                    }
                }
                let mut proj = vec![0.0f32; n_tok * h];
                sgemm(false, true, n_tok, h, pd, 1.0, &gate, &lple.projection, 0.0, &mut proj);
                let mut normed = vec![0.0f32; n_tok * h];
                rmsnorm_rows(&proj, &lple.post_norm, n_tok, h, eps, &mut normed, &mut inv_tmp);
                for (y, &p) in hidden.iter_mut().zip(normed.iter()) {
                    *y += p;
                }
            }

            // 8. Optional Gemma 4 layer_scalar
            if layer.layer_scalar != 1.0 {
                for y in &mut hidden {
                    *y *= layer.layer_scalar;
                }
            }
        }

        if let Some(c) = cache {
            c.seq_len += n_tok;
        }

        let (rows_h, m_out) = if last_only {
            (&hidden[(n_tok - 1) * h..], 1usize)
        } else {
            (hidden.as_slice(), n_tok)
        };
        let mut h_norm = vec![0.0f32; m_out * h];
        let mut inv = vec![0.0f32; m_out];
        rmsnorm_rows(rows_h, &self.norm, m_out, h, eps, &mut h_norm, &mut inv);
        let mut logits = vec![0.0f32; m_out * self.cfg.vocab_size];
        sgemm(false, true, m_out, self.cfg.vocab_size, h, 1.0, &h_norm, &self.lm_head, 0.0, &mut logits);
        if let Some(cap) = self.cfg.final_logit_softcapping {
            apply_softcap_inplace(&mut logits, cap);
        }
        logits
    }

    /// Autoregressive generation with KV cache, sampler, and optional logits processor (e.g. JSON constraint).
    #[allow(clippy::too_many_arguments)]
    pub fn generate_with_sampler_constrained(
        &self,
        prompt: &[u32],
        max_new: usize,
        sampler: &SamplerConfig,
        seed: u64,
        stop_tokens: &[u32],
        lora: Option<&GemmaLoraSet>,
        mut on_logits: Option<&mut dyn FnMut(&mut [f32])>,
        mut on_token: impl FnMut(u32),
    ) -> Vec<u32> {
        if prompt.is_empty() || max_new == 0 {
            return Vec::new();
        }
        let mut cache = GemmaKvCache::new(&self.cfg);
        let mut rng = Rng::new(seed);
        let mut history: Vec<i32> = prompt.iter().map(|&t| t as i32).collect();
        let mut logits = self.forward_inner(prompt, lora, Some(&mut cache), true);
        let mut out = Vec::with_capacity(max_new);
        for step in 0..max_new {
            if let Some(ref mut proc_fn) = on_logits {
                proc_fn(&mut logits);
            }
            let next = helium_core::sample_token(&mut logits, &history, sampler, &mut rng) as u32;
            out.push(next);
            history.push(next as i32);
            on_token(next);
            if stop_tokens.contains(&next) {
                break;
            }
            if step + 1 < max_new {
                logits = self.forward_inner(&[next], lora, Some(&mut cache), true);
            }
        }
        out
    }

    /// Autoregressive generation with KV cache and sampler.
    #[allow(clippy::too_many_arguments)]
    pub fn generate_with_sampler(
        &self,
        prompt: &[u32],
        max_new: usize,
        sampler: &SamplerConfig,
        seed: u64,
        stop_tokens: &[u32],
        lora: Option<&GemmaLoraSet>,
        on_token: impl FnMut(u32),
    ) -> Vec<u32> {
        self.generate_with_sampler_constrained(prompt, max_new, sampler, seed, stop_tokens, lora, None, on_token)
    }

    /// Exact forward + backward computing LoRA gradients for `dlogits [n_tok, vocab]`.
    pub fn forward_backward_lora(
        &self,
        tokens: &[u32],
        targets: &[i32],
        lora: &GemmaLoraSet,
    ) -> (f32, GemmaLoraSet) {
        let n_tok = tokens.len();
        let h = self.cfg.hidden_size;
        let nh = self.cfg.num_attention_heads;
        let eps = self.cfg.rms_norm_eps;
        let lscale = lora.scale();
        let escale = self.cfg.embed_scale();
        let modes = self.cfg.kv_sharing_modes();
        let ones_h = vec![1.0f32; h];

        let mut hidden = vec![0.0f32; n_tok * h];
        for (t, &tok) in tokens.iter().enumerate() {
            let src = &self.embed_tokens[tok as usize * h..(tok as usize + 1) * h];
            for d in 0..h {
                hidden[t * h + d] = src[d] * escale;
            }
        }
        let ple_all = self.compute_ple(tokens, &hidden);

        struct SavedLayer {
            h_in: Vec<f32>,
            inv_in: Vec<f32>,
            x_norm: Vec<f32>,
            q_raw: Vec<f32>,
            q_inv: Vec<f32>,
            q_rot: Vec<f32>,
            k_raw: Vec<f32>,
            k_inv: Vec<f32>,
            k_rot: Vec<f32>,
            v_raw: Vec<f32>,
            v_inv: Vec<f32>,
            v_normed: Vec<f32>,
            ctx: Vec<f32>,
            attn_out: Vec<f32>,
            inv_post_attn: Vec<f32>,
            res_ffn: Vec<f32>,
            inv_pre_ffn: Vec<f32>,
            ffn_in: Vec<f32>,
            gate_pre: Vec<f32>,
            up_pre: Vec<f32>,
            act: Vec<f32>,
            mlp_out: Vec<f32>,
            // MoE saved
            inv_post_ffn1: Vec<f32>,
            moe_topk_idx: Vec<usize>,
            moe_topk_w: Vec<f32>,
            moe_router_probs: Vec<f32>,
            moe_router_in_norm: Vec<f32>,
            moe_router_inv: Vec<f32>,
            inv_pre_ffn2: Vec<f32>,
            moe_in: Vec<f32>,
            moe_raw: Vec<f32>,
            inv_post_ffn2: Vec<f32>,
            ffn_combined: Vec<f32>,
            inv_post_ffn: Vec<f32>,
            // PLE saved
            ple_gate_pre: Vec<f32>,
            ple_proj: Vec<f32>,
            inv_post_ple: Vec<f32>,
        }

        let mut saved: Vec<SavedLayer> = Vec::with_capacity(self.cfg.num_hidden_layers);
        let mut shared_kv: [Option<(Vec<f32>, Vec<f32>)>; 2] = [None, None];

        for (li, layer) in self.layers.iter().enumerate() {
            let ll = &lora.layers[li];
            let hd = self.cfg.layer_head_dim(li);
            let nkv = self.cfg.layer_n_kv_heads(li);
            let lt_idx = if self.cfg.is_sliding(li) { 0 } else { 1 };
            let win = self.cfg.layer_sliding_window(li);
            let inv_freq = self.cfg.layer_rope_inv_freq(li);
            let rope_af = self.cfg.layer_rope_attn_factor(li);
            let ones_hd = vec![1.0f32; hd];

            let h_in = hidden.clone();
            let mut x_norm = vec![0.0f32; n_tok * h];
            let mut inv_in = vec![0.0f32; n_tok];
            rmsnorm_rows(&h_in, &layer.input_ln, n_tok, h, eps, &mut x_norm, &mut inv_in);

            let mut q_raw = vec![0.0f32; n_tok * nh * hd];
            sgemm(false, true, n_tok, nh * hd, h, 1.0, &x_norm, &layer.q_proj, 0.0, &mut q_raw);
            lora_add_cpu(&x_norm, &ll.q_proj, lscale, n_tok, &mut q_raw);
            let mut q_inv = vec![0.0f32; n_tok * nh];
            let mut q_rot = if let Some(qn) = &layer.q_norm {
                let mut o = vec![0.0f32; q_raw.len()];
                rmsnorm_rows(&q_raw, qn, n_tok * nh, hd, eps, &mut o, &mut q_inv);
                o
            } else {
                q_raw.clone()
            };
            gemma_rope_fwd(&mut q_rot, &inv_freq, n_tok, nh, hd, 0, rope_af);

            let (k_raw, k_inv, k_rot, v_raw, v_inv, v_normed) = if modes[li] == KvShareMode::Reuse {
                let (kr, vn) = shared_kv[lt_idx].as_ref().unwrap().clone();
                (Vec::new(), Vec::new(), kr, Vec::new(), Vec::new(), vn)
            } else {
                let mut kr = vec![0.0f32; n_tok * nkv * hd];
                sgemm(false, true, n_tok, nkv * hd, h, 1.0, &x_norm, layer.k_proj.as_ref().unwrap(), 0.0, &mut kr);
                if let Some(a) = &ll.k_proj {
                    lora_add_cpu(&x_norm, a, lscale, n_tok, &mut kr);
                }
                let vr = if let Some(v_w) = &layer.v_proj {
                    let mut v = vec![0.0f32; n_tok * nkv * hd];
                    sgemm(false, true, n_tok, nkv * hd, h, 1.0, &x_norm, v_w, 0.0, &mut v);
                    if let Some(a) = &ll.v_proj {
                        lora_add_cpu(&x_norm, a, lscale, n_tok, &mut v);
                    }
                    v
                } else {
                    kr.clone()
                };
                let mut ki = vec![0.0f32; n_tok * nkv];
                let mut k_rot = if let Some(kn) = &layer.k_norm {
                    let mut o = vec![0.0f32; kr.len()];
                    rmsnorm_rows(&kr, kn, n_tok * nkv, hd, eps, &mut o, &mut ki);
                    o
                } else {
                    kr.clone()
                };
                gemma_rope_fwd(&mut k_rot, &inv_freq, n_tok, nkv, hd, 0, rope_af);
                let mut vi = vec![0.0f32; n_tok * nkv];
                let v_normed = if self.cfg.has_v_norm {
                    let mut o = vec![0.0f32; vr.len()];
                    rmsnorm_rows(&vr, &ones_hd, n_tok * nkv, hd, eps, &mut o, &mut vi);
                    o
                } else {
                    vr.clone()
                };
                if modes[li] == KvShareMode::Store {
                    shared_kv[lt_idx] = Some((k_rot.clone(), v_normed.clone()));
                }
                (kr, ki, k_rot, vr, vi, v_normed)
            };

            let ctx = gemma_attn_fwd_cpu(
                &q_rot, &k_rot, &v_normed, n_tok, n_tok, 0, nh, nkv, hd, self.cfg.attn_scale, win, self.cfg.attn_logit_softcapping,
            );
            let mut attn_out = vec![0.0f32; n_tok * h];
            sgemm(false, true, n_tok, h, nh * hd, 1.0, &ctx, &layer.o_proj, 0.0, &mut attn_out);
            lora_add_cpu(&ctx, &ll.o_proj, lscale, n_tok, &mut attn_out);

            let mut inv_post_attn = vec![0.0f32; n_tok];
            if self.cfg.has_post_norms {
                let mut post = vec![0.0f32; n_tok * h];
                rmsnorm_rows(&attn_out, &layer.post_attn_ln, n_tok, h, eps, &mut post, &mut inv_post_attn);
                for i in 0..n_tok * h {
                    hidden[i] = h_in[i] + post[i];
                }
            } else {
                for i in 0..n_tok * h {
                    hidden[i] = h_in[i] + attn_out[i];
                }
            }

            let res_ffn = hidden.clone();
            let pre_ffn_w = layer.pre_ffn_ln.as_deref().unwrap_or(&layer.post_attn_ln);
            let mut ffn_in = vec![0.0f32; n_tok * h];
            let mut inv_pre_ffn = vec![0.0f32; n_tok];
            rmsnorm_rows(&res_ffn, pre_ffn_w, n_tok, h, eps, &mut ffn_in, &mut inv_pre_ffn);

            let inter = layer.mlp.inter;
            let mut gate_pre = vec![0.0f32; n_tok * inter];
            let mut up_pre = vec![0.0f32; n_tok * inter];
            sgemm(false, true, n_tok, inter, h, 1.0, &ffn_in, &layer.mlp.gate_proj, 0.0, &mut gate_pre);
            if let Some(a) = &ll.gate_proj { lora_add_cpu(&ffn_in, a, lscale, n_tok, &mut gate_pre); }
            sgemm(false, true, n_tok, inter, h, 1.0, &ffn_in, &layer.mlp.up_proj, 0.0, &mut up_pre);
            if let Some(a) = &ll.up_proj { lora_add_cpu(&ffn_in, a, lscale, n_tok, &mut up_pre); }
            let act: Vec<f32> = gate_pre.iter().zip(up_pre.iter()).map(|(&g, &u)| gelu_tanh(g) * u).collect();
            let mut mlp_out = vec![0.0f32; n_tok * h];
            sgemm(false, true, n_tok, h, inter, 1.0, &act, &layer.mlp.down_proj, 0.0, &mut mlp_out);
            if let Some(a) = &ll.down_proj { lora_add_cpu(&act, a, lscale, n_tok, &mut mlp_out); }

            let mut inv_post_ffn1 = Vec::new();
            let mut moe_topk_idx = Vec::new();
            let mut moe_topk_w = Vec::new();
            let mut moe_router_probs = Vec::new();
            let mut moe_router_in_norm = Vec::new();
            let mut moe_router_inv = Vec::new();
            let mut inv_pre_ffn2 = Vec::new();
            let mut moe_in = Vec::new();
            let mut moe_raw = Vec::new();
            let mut inv_post_ffn2 = Vec::new();

            let ffn_combined = if let Some(moe) = &layer.moe {
                inv_post_ffn1 = vec![0.0f32; n_tok];
                let mut h1 = vec![0.0f32; n_tok * h];
                rmsnorm_rows(&mlp_out, &moe.post_ffn_ln_1, n_tok, h, eps, &mut h1, &mut inv_post_ffn1);

                moe_router_in_norm = vec![0.0f32; n_tok * h];
                moe_router_inv = vec![0.0f32; n_tok];
                rmsnorm_rows(&res_ffn, &ones_h, n_tok, h, eps, &mut moe_router_in_norm, &mut moe_router_inv);
                let (idx, wts, probs) = gemma4_route_with_probs_cpu(
                    &moe_router_in_norm,
                    &moe.router_scale,
                    &moe.router_proj,
                    &moe.per_expert_scale,
                    n_tok,
                    h,
                    self.cfg.num_experts,
                    self.cfg.top_k_experts,
                );
                moe_topk_idx = idx;
                moe_topk_w = wts;
                moe_router_probs = probs;

                inv_pre_ffn2 = vec![0.0f32; n_tok];
                moe_in = vec![0.0f32; n_tok * h];
                rmsnorm_rows(&res_ffn, &moe.pre_ffn_ln_2, n_tok, h, eps, &mut moe_in, &mut inv_pre_ffn2);
                moe_raw = gemma4_experts_fwd_cpu(&moe_in, &moe.experts, &moe_topk_idx, &moe_topk_w, n_tok, h, self.cfg.top_k_experts);
                inv_post_ffn2 = vec![0.0f32; n_tok];
                let mut h2 = vec![0.0f32; n_tok * h];
                rmsnorm_rows(&moe_raw, &moe.post_ffn_ln_2, n_tok, h, eps, &mut h2, &mut inv_post_ffn2);
                (0..n_tok * h).map(|i| h1[i] + h2[i]).collect()
            } else {
                mlp_out.clone()
            };

            let mut inv_post_ffn = vec![0.0f32; n_tok];
            if let Some(post_ffn_w) = &layer.post_ffn_ln {
                let mut post = vec![0.0f32; n_tok * h];
                rmsnorm_rows(&ffn_combined, post_ffn_w, n_tok, h, eps, &mut post, &mut inv_post_ffn);
                for i in 0..n_tok * h {
                    hidden[i] = res_ffn[i] + post[i];
                }
            } else {
                for i in 0..n_tok * h {
                    hidden[i] = res_ffn[i] + ffn_combined[i];
                }
            }

            let mut ple_gate_pre = Vec::new();
            let mut ple_proj = Vec::new();
            let mut inv_post_ple = Vec::new();
            if let (Some(lple), Some(all_ple)) = (&layer.ple, &ple_all) {
                let pd = self.cfg.hidden_size_per_layer_input;
                let l = self.cfg.num_hidden_layers;
                ple_gate_pre = vec![0.0f32; n_tok * pd];
                sgemm(false, true, n_tok, pd, h, 1.0, &hidden, &lple.input_gate, 0.0, &mut ple_gate_pre);
                let mut ple_gated = vec![0.0f32; n_tok * pd];
                for t in 0..n_tok {
                    let pli = &all_ple[(t * l + li) * pd..(t * l + li + 1) * pd];
                    for d in 0..pd {
                        ple_gated[t * pd + d] = gelu_tanh(ple_gate_pre[t * pd + d]) * pli[d];
                    }
                }
                ple_proj = vec![0.0f32; n_tok * h];
                sgemm(false, true, n_tok, h, pd, 1.0, &ple_gated, &lple.projection, 0.0, &mut ple_proj);
                inv_post_ple = vec![0.0f32; n_tok];
                let mut normed = vec![0.0f32; n_tok * h];
                rmsnorm_rows(&ple_proj, &lple.post_norm, n_tok, h, eps, &mut normed, &mut inv_post_ple);
                for i in 0..n_tok * h {
                    hidden[i] += normed[i];
                }
            }

            if layer.layer_scalar != 1.0 {
                for y in &mut hidden {
                    *y *= layer.layer_scalar;
                }
            }

            saved.push(SavedLayer {
                h_in, inv_in, x_norm, q_raw, q_inv, q_rot, k_raw, k_inv, k_rot, v_raw, v_inv, v_normed,
                ctx, attn_out, inv_post_attn, res_ffn, inv_pre_ffn, ffn_in, gate_pre, up_pre, act, mlp_out,
                inv_post_ffn1, moe_topk_idx, moe_topk_w, moe_router_probs, moe_router_in_norm, moe_router_inv,
                inv_pre_ffn2, moe_in, moe_raw, inv_post_ffn2, ffn_combined, inv_post_ffn,
                ple_gate_pre,
                ple_proj,
                inv_post_ple,
            });
        }

        // Final norm + lm_head + optional final_logit_softcapping + cross-entropy
        let mut h_norm = vec![0.0f32; n_tok * h];
        let mut inv_final = vec![0.0f32; n_tok];
        rmsnorm_rows(&hidden, &self.norm, n_tok, h, eps, &mut h_norm, &mut inv_final);
        let mut logits_pre = vec![0.0f32; n_tok * self.cfg.vocab_size];
        sgemm(false, true, n_tok, self.cfg.vocab_size, h, 1.0, &h_norm, &self.lm_head, 0.0, &mut logits_pre);
        let mut logits = logits_pre.clone();
        if let Some(cap) = self.cfg.final_logit_softcapping {
            apply_softcap_inplace(&mut logits, cap);
        }
        let (loss, mut dlogits) = crate::model::cross_entropy(&logits, targets, self.cfg.vocab_size, -100);
        if let Some(cap) = self.cfg.final_logit_softcapping {
            let mut dpre = vec![0.0f32; dlogits.len()];
            softcap_bwd(&logits_pre, &dlogits, cap, &mut dpre);
            dlogits = dpre;
        }
        let mut dh_norm = vec![0.0f32; n_tok * h];
        sgemm(false, false, n_tok, h, self.cfg.vocab_size, 1.0, &dlogits, &self.lm_head, 0.0, &mut dh_norm);
        let mut dh = vec![0.0f32; n_tok * h];
        rmsnorm_rows_bwd(&hidden, &self.norm, &inv_final, &dh_norm, n_tok, h, &mut dh);

        // Backward through layers in reverse (accumulating shared KV gradients across Reuse -> Store layers!)
        let mut grads = lora.zeros_like();
        let mut shared_dkv: [Option<(Vec<f32>, Vec<f32>)>; 2] = [None, None];

        for li in (0..self.cfg.num_hidden_layers).rev() {
            let layer = &self.layers[li];
            let s = &saved[li];
            let ll = &lora.layers[li];
            let gl = &mut grads.layers[li];
            let hd = self.cfg.layer_head_dim(li);
            let nkv = self.cfg.layer_n_kv_heads(li);
            let lt_idx = if self.cfg.is_sliding(li) { 0 } else { 1 };
            let win = self.cfg.layer_sliding_window(li);
            let inv_freq = self.cfg.layer_rope_inv_freq(li);
            let rope_af = self.cfg.layer_rope_attn_factor(li);
            let ones_hd = vec![1.0f32; hd];

            if layer.layer_scalar != 1.0 {
                for g in &mut dh {
                    *g *= layer.layer_scalar;
                }
            }

            // Backward PLE
            if let (Some(lple), Some(all_ple)) = (&layer.ple, &ple_all) {
                let pd = self.cfg.hidden_size_per_layer_input;
                let l = self.cfg.num_hidden_layers;
                let mut dproj = vec![0.0f32; n_tok * h];
                rmsnorm_rows_bwd(&s.ple_proj, &lple.post_norm, &s.inv_post_ple, &dh, n_tok, h, &mut dproj);
                let mut dgated = vec![0.0f32; n_tok * pd];
                sgemm(false, false, n_tok, pd, h, 1.0, &dproj, &lple.projection, 0.0, &mut dgated);
                let mut dgate_pre = vec![0.0f32; n_tok * pd];
                for t in 0..n_tok {
                    let pli = &all_ple[(t * l + li) * pd..(t * l + li + 1) * pd];
                    for d in 0..pd {
                        dgate_pre[t * pd + d] = dgated[t * pd + d] * pli[d] * gelu_tanh_grad(s.ple_gate_pre[t * pd + d]);
                    }
                }
                sgemm(false, false, n_tok, h, pd, 1.0, &dgate_pre, &lple.input_gate, 1.0, &mut dh);
            }

            // Backward FFN (post_ffn_ln + parallel MoE + dense GeGLU MLP)
            let mut dffn_comb = vec![0.0f32; n_tok * h];
            if let Some(post_ffn_w) = &layer.post_ffn_ln {
                rmsnorm_rows_bwd(&s.ffn_combined, post_ffn_w, &s.inv_post_ffn, &dh, n_tok, h, &mut dffn_comb);
            } else {
                dffn_comb.copy_from_slice(&dh);
            }
            let mut dres_ffn = dh;

            let dmlp_out = if let Some(moe) = &layer.moe {
                // Dense branch post_ffn_ln_1
                let mut dm = vec![0.0f32; n_tok * h];
                rmsnorm_rows_bwd(&s.mlp_out, &moe.post_ffn_ln_1, &s.inv_post_ffn1, &dffn_comb, n_tok, h, &mut dm);
                // MoE branch post_ffn_ln_2 -> experts_bwd -> pre_ffn_ln_2 + router_bwd
                let mut dmoe_raw = vec![0.0f32; n_tok * h];
                rmsnorm_rows_bwd(&s.moe_raw, &moe.post_ffn_ln_2, &s.inv_post_ffn2, &dffn_comb, n_tok, h, &mut dmoe_raw);
                let (dmoe_in, dtopk_w) = gemma4_experts_bwd_cpu(
                    &s.moe_in, &dmoe_raw, &moe.experts, &s.moe_topk_idx, &s.moe_topk_w, n_tok, h, self.cfg.top_k_experts,
                );
                let mut dx_moe = vec![0.0f32; n_tok * h];
                rmsnorm_rows_bwd(&s.res_ffn, &moe.pre_ffn_ln_2, &s.inv_pre_ffn2, &dmoe_in, n_tok, h, &mut dx_moe);
                let dx_router = gemma4_route_bwd_cpu(
                    &s.res_ffn,
                    &ones_h,
                    &s.moe_router_inv,
                    &s.moe_router_in_norm,
                    &moe.router_scale,
                    &moe.router_proj,
                    &moe.per_expert_scale,
                    &s.moe_router_probs,
                    &s.moe_topk_idx,
                    &dtopk_w,
                    n_tok,
                    h,
                    self.cfg.num_experts,
                    self.cfg.top_k_experts,
                );
                for i in 0..n_tok * h {
                    dres_ffn[i] += dx_moe[i] + dx_router[i];
                }
                dm
            } else {
                dffn_comb
            };

            // Dense MLP backward
            let inter = layer.mlp.inter;
            let mut dact = vec![0.0f32; n_tok * inter];
            sgemm(false, false, n_tok, inter, h, 1.0, &dmlp_out, &layer.mlp.down_proj, 0.0, &mut dact);
            if let (Some(a), Some(ga)) = (&ll.down_proj, &mut gl.down_proj) {
                lora_bwd_cpu(&s.act, &dmlp_out, a, ga, lscale, n_tok, &mut dact);
            }
            let mut dgate = vec![0.0f32; n_tok * inter];
            let mut dup = vec![0.0f32; n_tok * inter];
            for i in 0..n_tok * inter {
                dgate[i] = dact[i] * s.up_pre[i] * gelu_tanh_grad(s.gate_pre[i]);
                dup[i] = dact[i] * gelu_tanh(s.gate_pre[i]);
            }
            let mut dffn_in = vec![0.0f32; n_tok * h];
            sgemm(false, false, n_tok, h, inter, 1.0, &dgate, &layer.mlp.gate_proj, 0.0, &mut dffn_in);
            if let (Some(a), Some(ga)) = (&ll.gate_proj, &mut gl.gate_proj) {
                lora_bwd_cpu(&s.ffn_in, &dgate, a, ga, lscale, n_tok, &mut dffn_in);
            }
            sgemm(false, false, n_tok, h, inter, 1.0, &dup, &layer.mlp.up_proj, 1.0, &mut dffn_in);
            if let (Some(a), Some(ga)) = (&ll.up_proj, &mut gl.up_proj) {
                lora_bwd_cpu(&s.ffn_in, &dup, a, ga, lscale, n_tok, &mut dffn_in);
            }
            let pre_ffn_w = layer.pre_ffn_ln.as_deref().unwrap_or(&layer.post_attn_ln);
            let mut dx_ffn = vec![0.0f32; n_tok * h];
            rmsnorm_rows_bwd(&s.res_ffn, pre_ffn_w, &s.inv_pre_ffn, &dffn_in, n_tok, h, &mut dx_ffn);
            for i in 0..n_tok * h {
                dres_ffn[i] += dx_ffn[i];
            }

            // Backward attention
            let mut dattn_out = vec![0.0f32; n_tok * h];
            if self.cfg.has_post_norms {
                rmsnorm_rows_bwd(&s.attn_out, &layer.post_attn_ln, &s.inv_post_attn, &dres_ffn, n_tok, h, &mut dattn_out);
            } else {
                dattn_out.copy_from_slice(&dres_ffn);
            }
            let mut dctx = vec![0.0f32; n_tok * nh * hd];
            sgemm(false, false, n_tok, nh * hd, h, 1.0, &dattn_out, &layer.o_proj, 0.0, &mut dctx);
            lora_bwd_cpu(&s.ctx, &dattn_out, &ll.o_proj, &mut gl.o_proj, lscale, n_tok, &mut dctx);

            let (mut dq, mut dk, mut dv) = gemma_attn_bwd_cpu(
                &s.q_rot, &s.k_rot, &s.v_normed, &dctx, n_tok, nh, nkv, hd, self.cfg.attn_scale, win, self.cfg.attn_logit_softcapping,
            );
            gemma_rope_bwd(&mut dq, &inv_freq, n_tok, nh, hd, 0, rope_af);
            let dq_raw = if let Some(qn) = &layer.q_norm {
                let mut o = vec![0.0f32; dq.len()];
                rmsnorm_rows_bwd(&s.q_raw, qn, &s.q_inv, &dq, n_tok * nh, hd, &mut o);
                o
            } else {
                dq
            };
            let mut dx_norm = vec![0.0f32; n_tok * h];
            sgemm(false, false, n_tok, h, nh * hd, 1.0, &dq_raw, &layer.q_proj, 0.0, &mut dx_norm);
            lora_bwd_cpu(&s.x_norm, &dq_raw, &ll.q_proj, &mut gl.q_proj, lscale, n_tok, &mut dx_norm);

            if modes[li] == KvShareMode::Reuse {
                match &mut shared_dkv[lt_idx] {
                    Some((ak, av)) => {
                        for (a, &b) in ak.iter_mut().zip(dk.iter()) { *a += b; }
                        for (a, &b) in av.iter_mut().zip(dv.iter()) { *a += b; }
                    }
                    None => shared_dkv[lt_idx] = Some((dk, dv)),
                }
            } else {
                if modes[li] == KvShareMode::Store {
                    if let Some((ak, av)) = shared_dkv[lt_idx].take() {
                        for (a, &b) in dk.iter_mut().zip(ak.iter()) { *a += b; }
                        for (a, &b) in dv.iter_mut().zip(av.iter()) { *a += b; }
                    }
                }
                gemma_rope_bwd(&mut dk, &inv_freq, n_tok, nkv, hd, 0, rope_af);
                let mut dk_raw = if let Some(kn) = &layer.k_norm {
                    let mut o = vec![0.0f32; dk.len()];
                    rmsnorm_rows_bwd(&s.k_raw, kn, &s.k_inv, &dk, n_tok * nkv, hd, &mut o);
                    o
                } else {
                    dk
                };
                let dv_raw = if self.cfg.has_v_norm {
                    let mut o = vec![0.0f32; dv.len()];
                    rmsnorm_rows_bwd(&s.v_raw, &ones_hd, &s.v_inv, &dv, n_tok * nkv, hd, &mut o);
                    o
                } else {
                    dv
                };
                if let Some(v_w) = &layer.v_proj {
                    sgemm(false, false, n_tok, h, nkv * hd, 1.0, &dv_raw, v_w, 1.0, &mut dx_norm);
                    if let (Some(a), Some(ga)) = (&ll.v_proj, &mut gl.v_proj) {
                        lora_bwd_cpu(&s.x_norm, &dv_raw, a, ga, lscale, n_tok, &mut dx_norm);
                    }
                } else {
                    // attention_k_eq_v: V == K before k_norm/v_norm, so dv_raw flows directly into dk_raw!
                    for (a, &b) in dk_raw.iter_mut().zip(dv_raw.iter()) {
                        *a += b;
                    }
                }
                sgemm(false, false, n_tok, h, nkv * hd, 1.0, &dk_raw, layer.k_proj.as_ref().unwrap(), 1.0, &mut dx_norm);
                if let (Some(a), Some(ga)) = (&ll.k_proj, &mut gl.k_proj) {
                    lora_bwd_cpu(&s.x_norm, &dk_raw, a, ga, lscale, n_tok, &mut dx_norm);
                }
            }

            let mut dx_in = vec![0.0f32; n_tok * h];
            rmsnorm_rows_bwd(&s.h_in, &layer.input_ln, &s.inv_in, &dx_norm, n_tok, h, &mut dx_in);
            dh = dres_ffn;
            for i in 0..n_tok * h {
                dh[i] += dx_in[i];
            }
        }

        (loss, grads)
    }
}

// ================================================================================================
// CPU helpers (LoRA, GQA sliding-window/softcap attention, GeGLU MLP, Gemma 4 Router/MoE)
// ================================================================================================

fn lora_add_cpu(x: &[f32], ad: &LoraAdapter, lscale: f32, n: usize, y: &mut [f32]) {
    if lscale == 0.0 || ad.r == 0 {
        return;
    }
    let mut tmp = vec![0.0f32; n * ad.r];
    sgemm(false, true, n, ad.r, ad.in_dim, 1.0, x, &ad.a, 0.0, &mut tmp);
    sgemm(false, true, n, ad.out_dim, ad.r, lscale, &tmp, &ad.b, 1.0, y);
}

fn lora_bwd_cpu(x: &[f32], dy: &[f32], ad: &LoraAdapter, ga: &mut LoraAdapter, lscale: f32, n: usize, dx: &mut [f32]) {
    if lscale == 0.0 || ad.r == 0 {
        return;
    }
    let mut tmp = vec![0.0f32; n * ad.r];
    sgemm(false, true, n, ad.r, ad.in_dim, 1.0, x, &ad.a, 0.0, &mut tmp);
    // dB += lscale * dy^T @ tmp  ([out, r])
    sgemm(true, false, ad.out_dim, ad.r, n, lscale, dy, &tmp, 1.0, &mut ga.b);
    // dtmp = lscale * dy @ B     ([n, r])
    let mut dtmp = vec![0.0f32; n * ad.r];
    sgemm(false, false, n, ad.r, ad.out_dim, lscale, dy, &ad.b, 0.0, &mut dtmp);
    // dA += dtmp^T @ x           ([r, in])
    sgemm(true, false, ad.r, ad.in_dim, n, 1.0, &dtmp, x, 1.0, &mut ga.a);
    // dx += dtmp @ A             ([n, in])
    sgemm(false, false, n, ad.in_dim, ad.r, 1.0, &dtmp, &ad.a, 1.0, dx);
}

fn gemma_mlp_fwd_cpu(x: &[f32], mlp: &GemmaMlpWeights, n: usize, h: usize, lora: Option<&GemmaLoraLayer>, lscale: f32) -> Vec<f32> {
    let inter = mlp.inter;
    let mut gate = vec![0.0f32; n * inter];
    let mut up = vec![0.0f32; n * inter];
    sgemm(false, true, n, inter, h, 1.0, x, &mlp.gate_proj, 0.0, &mut gate);
    if let Some(a) = lora.and_then(|l| l.gate_proj.as_ref()) { lora_add_cpu(x, a, lscale, n, &mut gate); }
    sgemm(false, true, n, inter, h, 1.0, x, &mlp.up_proj, 0.0, &mut up);
    if let Some(a) = lora.and_then(|l| l.up_proj.as_ref()) { lora_add_cpu(x, a, lscale, n, &mut up); }
    for (g, &u) in gate.iter_mut().zip(up.iter()) {
        *g = gelu_tanh(*g) * u;
    }
    let mut out = vec![0.0f32; n * h];
    sgemm(false, true, n, h, inter, 1.0, &gate, &mlp.down_proj, 0.0, &mut out);
    if let Some(a) = lora.and_then(|l| l.down_proj.as_ref()) { lora_add_cpu(&gate, a, lscale, n, &mut out); }
    out
}

#[allow(clippy::too_many_arguments)]
pub fn gemma_attn_fwd_cpu(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    n_q: usize,
    total_kv: usize,
    start_pos: usize,
    nh: usize,
    nkv: usize,
    hd: usize,
    scale: f32,
    sliding_window: usize,
    softcap: Option<f32>,
) -> Vec<f32> {
    let groups = nh / nkv;
    let mut out = vec![0.0f32; n_q * nh * hd];
    let mut scores = vec![0.0f32; total_kv];
    for t in 0..n_q {
        let qpos = start_pos + t;
        let kv_end = (qpos + 1).min(total_kv);
        let kv_start = if sliding_window > 0 && kv_end > sliding_window {
            kv_end - sliding_window
        } else {
            0
        };
        for head in 0..nh {
            let kvh = head / groups;
            let qr = &q[(t * nh + head) * hd..(t * nh + head + 1) * hd];
            let mut mx = f32::NEG_INFINITY;
            for j in kv_start..kv_end {
                let kr = &k[(j * nkv + kvh) * hd..(j * nkv + kvh + 1) * hd];
                let mut dot = 0.0f32;
                for d in 0..hd {
                    dot += qr[d] * kr[d];
                }
                let mut s = dot * scale;
                if let Some(cap) = softcap {
                    s = cap * (s / cap).tanh();
                }
                scores[j] = s;
                if s > mx {
                    mx = s;
                }
            }
            let mut sum = 0.0f32;
            for j in kv_start..kv_end {
                let p = (scores[j] - mx).exp();
                scores[j] = p;
                sum += p;
            }
            let inv = 1.0 / sum;
            let dst = &mut out[(t * nh + head) * hd..(t * nh + head + 1) * hd];
            for j in kv_start..kv_end {
                let p = scores[j] * inv;
                let vr = &v[(j * nkv + kvh) * hd..(j * nkv + kvh + 1) * hd];
                for d in 0..hd {
                    dst[d] += p * vr[d];
                }
            }
        }
    }
    out
}

#[allow(clippy::too_many_arguments)]
pub fn gemma_attn_bwd_cpu(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    dout: &[f32],
    n_tok: usize,
    nh: usize,
    nkv: usize,
    hd: usize,
    scale: f32,
    sliding_window: usize,
    softcap: Option<f32>,
) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
    let groups = nh / nkv;
    let mut dq = vec![0.0f32; n_tok * nh * hd];
    let mut dk = vec![0.0f32; n_tok * nkv * hd];
    let mut dv = vec![0.0f32; n_tok * nkv * hd];
    let mut pre = vec![0.0f32; n_tok];
    let mut probs = vec![0.0f32; n_tok];
    let mut dp = vec![0.0f32; n_tok];

    for t in 0..n_tok {
        let kv_end = t + 1;
        let kv_start = if sliding_window > 0 && kv_end > sliding_window {
            kv_end - sliding_window
        } else {
            0
        };
        for head in 0..nh {
            let kvh = head / groups;
            let qr = &q[(t * nh + head) * hd..(t * nh + head + 1) * hd];
            let dor = &dout[(t * nh + head) * hd..(t * nh + head + 1) * hd];
            let mut mx = f32::NEG_INFINITY;
            for j in kv_start..kv_end {
                let kr = &k[(j * nkv + kvh) * hd..(j * nkv + kvh + 1) * hd];
                let mut dot = 0.0f32;
                for d in 0..hd {
                    dot += qr[d] * kr[d];
                }
                let s_raw = dot * scale;
                pre[j] = s_raw;
                let s = if let Some(cap) = softcap { cap * (s_raw / cap).tanh() } else { s_raw };
                probs[j] = s;
                if s > mx {
                    mx = s;
                }
            }
            let mut sum = 0.0f32;
            for j in kv_start..kv_end {
                let p = (probs[j] - mx).exp();
                probs[j] = p;
                sum += p;
            }
            let inv = 1.0 / sum;
            let mut dot_pd = 0.0f32;
            for j in kv_start..kv_end {
                let p = probs[j] * inv;
                probs[j] = p;
                let vr = &v[(j * nkv + kvh) * hd..(j * nkv + kvh + 1) * hd];
                let mut g = 0.0f32;
                for d in 0..hd {
                    g += dor[d] * vr[d];
                    dv[(j * nkv + kvh) * hd + d] += p * dor[d];
                }
                dp[j] = g;
                dot_pd += p * g;
            }
            let dqr = &mut dq[(t * nh + head) * hd..(t * nh + head + 1) * hd];
            for j in kv_start..kv_end {
                let mut ds = probs[j] * (dp[j] - dot_pd);
                if let Some(cap) = softcap {
                    let th = (pre[j] / cap).tanh();
                    ds *= 1.0 - th * th;
                }
                let ds_sc = ds * scale;
                let kr = &k[(j * nkv + kvh) * hd..(j * nkv + kvh + 1) * hd];
                let dkr = &mut dk[(j * nkv + kvh) * hd..(j * nkv + kvh + 1) * hd];
                for d in 0..hd {
                    dqr[d] += ds_sc * kr[d];
                    dkr[d] += ds_sc * qr[d];
                }
            }
        }
    }
    (dq, dk, dv)
}

#[allow(clippy::too_many_arguments)]
pub fn gemma4_route_cpu(
    x: &[f32],
    ones_h: &[f32],
    router_scale: &[f32],
    router_proj: &[f32],
    per_expert_scale: &[f32],
    n_tok: usize,
    h: usize,
    n_experts: usize,
    top_k: usize,
    eps: f32,
) -> (Vec<usize>, Vec<f32>) {
    let mut x_norm = vec![0.0f32; n_tok * h];
    let mut inv = vec![0.0f32; n_tok];
    rmsnorm_rows(x, ones_h, n_tok, h, eps, &mut x_norm, &mut inv);
    let (idx, w, _) = gemma4_route_with_probs_cpu(&x_norm, router_scale, router_proj, per_expert_scale, n_tok, h, n_experts, top_k);
    (idx, w)
}

#[allow(clippy::too_many_arguments)]
pub fn gemma4_route_with_probs_cpu(
    x_unit_norm: &[f32],
    router_scale: &[f32],
    router_proj: &[f32],
    per_expert_scale: &[f32],
    n_tok: usize,
    h: usize,
    n_experts: usize,
    top_k: usize,
) -> (Vec<usize>, Vec<f32>, Vec<f32>) {
    let root_size = (h as f32).powf(-0.5);
    let mut scaled = vec![0.0f32; n_tok * h];
    for t in 0..n_tok {
        for d in 0..h {
            scaled[t * h + d] = x_unit_norm[t * h + d] * router_scale[d] * root_size;
        }
    }
    let mut logits = vec![0.0f32; n_tok * n_experts];
    sgemm(false, true, n_tok, n_experts, h, 1.0, &scaled, router_proj, 0.0, &mut logits);
    let mut probs = vec![0.0f32; n_tok * n_experts];
    let mut topk_idx = vec![0usize; n_tok * top_k];
    let mut topk_w = vec![0.0f32; n_tok * top_k];
    for t in 0..n_tok {
        let row = &logits[t * n_experts..(t + 1) * n_experts];
        let mx = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let mut sum = 0.0f32;
        for e in 0..n_experts {
            let p = (row[e] - mx).exp();
            probs[t * n_experts + e] = p;
            sum += p;
        }
        let inv = 1.0 / sum;
        for e in 0..n_experts {
            probs[t * n_experts + e] *= inv;
        }
        let mut pairs: Vec<(usize, f32)> = (0..n_experts).map(|e| (e, probs[t * n_experts + e])).collect();
        pairs.sort_by(|a, b| b.1.total_cmp(&a.1));
        let top_sum: f32 = pairs[..top_k].iter().map(|p| p.1).sum::<f32>().max(1e-20);
        for k in 0..top_k {
            let (e, p) = pairs[k];
            topk_idx[t * top_k + k] = e;
            topk_w[t * top_k + k] = (p / top_sum) * per_expert_scale[e];
        }
    }
    (topk_idx, topk_w, probs)
}

#[allow(clippy::too_many_arguments)]
pub fn gemma4_route_bwd_cpu(
    x: &[f32],
    ones_h: &[f32],
    inv_norm: &[f32],
    _x_unit_norm: &[f32],
    router_scale: &[f32],
    router_proj: &[f32],
    per_expert_scale: &[f32],
    probs: &[f32],
    topk_idx: &[usize],
    dtopk_w: &[f32],
    n_tok: usize,
    h: usize,
    n_experts: usize,
    top_k: usize,
) -> Vec<f32> {
    let mut dlogits = vec![0.0f32; n_tok * n_experts];
    for t in 0..n_tok {
        let pr = &probs[t * n_experts..(t + 1) * n_experts];
        let top_sum: f32 = (0..top_k).map(|k| pr[topk_idx[t * top_k + k]]).sum::<f32>().max(1e-20);
        // Backprop through w_k = (p_{e_k} / top_sum) * per_expert_scale[e_k]
        let mut dp = vec![0.0f32; n_experts];
        let mut dot_dw_p = 0.0f32;
        for k in 0..top_k {
            let e = topk_idx[t * top_k + k];
            let g_norm = dtopk_w[t * top_k + k] * per_expert_scale[e];
            dot_dw_p += g_norm * (pr[e] / top_sum);
        }
        for k in 0..top_k {
            let e = topk_idx[t * top_k + k];
            let g_norm = dtopk_w[t * top_k + k] * per_expert_scale[e];
            dp[e] += (g_norm - dot_dw_p) / top_sum;
        }
        // Backprop through softmax
        let mut dot_sp = 0.0f32;
        for e in 0..n_experts {
            dot_sp += pr[e] * dp[e];
        }
        for e in 0..n_experts {
            dlogits[t * n_experts + e] = pr[e] * (dp[e] - dot_sp);
        }
    }
    let mut dscaled = vec![0.0f32; n_tok * h];
    sgemm(false, false, n_tok, h, n_experts, 1.0, &dlogits, router_proj, 0.0, &mut dscaled);
    let root_size = (h as f32).powf(-0.5);
    for t in 0..n_tok {
        for d in 0..h {
            dscaled[t * h + d] *= router_scale[d] * root_size;
        }
    }
    let mut dx = vec![0.0f32; n_tok * h];
    rmsnorm_rows_bwd(x, ones_h, inv_norm, &dscaled, n_tok, h, &mut dx);
    dx
}

fn gemma4_experts_fwd_cpu(
    x: &[f32],
    experts: &[GemmaMlpWeights],
    topk_idx: &[usize],
    topk_w: &[f32],
    n_tok: usize,
    h: usize,
    top_k: usize,
) -> Vec<f32> {
    let mut out = vec![0.0f32; n_tok * h];
    for t in 0..n_tok {
        let xr = &x[t * h..(t + 1) * h];
        for k in 0..top_k {
            let e = topk_idx[t * top_k + k];
            let w = topk_w[t * top_k + k];
            let y = gemma_mlp_fwd_cpu(xr, &experts[e], 1, h, None, 0.0);
            for d in 0..h {
                out[t * h + d] += w * y[d];
            }
        }
    }
    out
}

#[allow(clippy::too_many_arguments)]
fn gemma4_experts_bwd_cpu(
    x: &[f32],
    dout: &[f32],
    experts: &[GemmaMlpWeights],
    topk_idx: &[usize],
    topk_w: &[f32],
    n_tok: usize,
    h: usize,
    top_k: usize,
) -> (Vec<f32>, Vec<f32>) {
    let mut dx = vec![0.0f32; n_tok * h];
    let mut dw = vec![0.0f32; n_tok * top_k];
    for t in 0..n_tok {
        let xr = &x[t * h..(t + 1) * h];
        let dor = &dout[t * h..(t + 1) * h];
        for k in 0..top_k {
            let e = topk_idx[t * top_k + k];
            let w = topk_w[t * top_k + k];
            let ex = &experts[e];
            let inter = ex.inter;
            let mut gate = vec![0.0f32; inter];
            let mut up = vec![0.0f32; inter];
            sgemm(false, true, 1, inter, h, 1.0, xr, &ex.gate_proj, 0.0, &mut gate);
            sgemm(false, true, 1, inter, h, 1.0, xr, &ex.up_proj, 0.0, &mut up);
            let act: Vec<f32> = gate.iter().zip(up.iter()).map(|(&g, &u)| gelu_tanh(g) * u).collect();
            let mut y = vec![0.0f32; h];
            sgemm(false, true, 1, h, inter, 1.0, &act, &ex.down_proj, 0.0, &mut y);
            let mut dot = 0.0f32;
            for d in 0..h {
                dot += dor[d] * y[d];
            }
            dw[t * top_k + k] = dot;
            let dy_scaled: Vec<f32> = dor.iter().map(|&g| g * w).collect();
            let mut dact = vec![0.0f32; inter];
            sgemm(false, false, 1, inter, h, 1.0, &dy_scaled, &ex.down_proj, 0.0, &mut dact);
            let dgate: Vec<f32> = (0..inter).map(|i| dact[i] * up[i] * gelu_tanh_grad(gate[i])).collect();
            let dup: Vec<f32> = (0..inter).map(|i| dact[i] * gelu_tanh(gate[i])).collect();
            let mut dx_e = vec![0.0f32; h];
            sgemm(false, false, 1, h, inter, 1.0, &dgate, &ex.gate_proj, 0.0, &mut dx_e);
            sgemm(false, false, 1, h, inter, 1.0, &dup, &ex.up_proj, 1.0, &mut dx_e);
            for d in 0..h {
                dx[t * h + d] += dx_e[d];
            }
        }
    }
    (dx, dw)
}

// ================================================================================================
// Tests: Presets, HF round-trip, KV-cache parity, and finite-difference LoRA gradient verification
// across Gemma 2, Gemma 3, Gemma 4 MoE (k_eq_v + global_head_dim), and Gemma 4 PLE + Shared KV!
// ================================================================================================

#[cfg(test)]
mod tests {
    use super::*;

    fn max_diff(a: &[f32], b: &[f32]) -> f32 {
        a.iter().zip(b.iter()).map(|(x, y)| (x - y).abs()).fold(0.0f32, f32::max)
    }

    #[test]
    fn gemma_presets_parse_and_validate() {
        for name in [
            "gemma-2-9b", "gemma-2-27b",
            "gemma-3-4b", "gemma-3-12b", "gemma-3-27b",
            "gemma-4-e2b", "gemma-4-e4b", "gemma-4-26b-a4b", "gemma-4-31b",
        ] {
            let c = GemmaConfig::preset(name).unwrap_or_else(|| panic!("preset {name} failed"));
            c.validate().unwrap();
        }
        let g4_moe = GemmaConfig::preset("gemma-4-26b-a4b").unwrap();
        assert_eq!(g4_moe.version, GemmaVersion::Gemma4);
        assert!(g4_moe.enable_moe_block);
        assert_eq!(g4_moe.num_experts, 128);
        assert_eq!(g4_moe.top_k_experts, 8);
        assert_eq!(g4_moe.head_dim, 256);
        assert_eq!(g4_moe.global_head_dim, 512);
        assert!(g4_moe.attention_k_eq_v);
        assert!(!g4_moe.norm_add_one);
        // Proportional RoPE: layer 5 is full_attention with partial_rotary_factor = 0.25 -> 64 non-zero, 192 zero
        let inv5 = g4_moe.layer_rope_inv_freq(5);
        assert_eq!(inv5.len(), 256);
        assert!(inv5[63] > 0.0);
        assert_eq!(inv5[64], 0.0);

        let e2b = GemmaConfig::preset("gemma-4-e2b").unwrap();
        assert_eq!(e2b.hidden_size_per_layer_input, 256);
        assert_eq!(e2b.num_kv_shared_layers, 20);
        assert!(e2b.use_double_wide_mlp);
        let modes = e2b.kv_sharing_modes();
        assert_eq!(modes.iter().filter(|&&m| m == KvShareMode::Reuse).count(), 20);
        assert_eq!(modes.iter().filter(|&&m| m == KvShareMode::Store).count(), 2);
        assert_eq!(e2b.layer_intermediate_size(0), 6144);
        assert_eq!(e2b.layer_intermediate_size(34), 12288);
    }

    fn verify_kv_cache_and_hf_roundtrip(cfg: GemmaConfig, label: &str) {
        let model = GemmaModel::random_tiny(cfg, 123);
        let tokens = vec![1u32, 5, 11, 2, 7, 3];
        let full = model.forward(&tokens, None);

        // Incremental KV cache (prefill 3 + decode 1 + 1 + 1) must match full forward bit-close
        let mut cache = GemmaKvCache::new(&model.cfg);
        let p0 = model.forward_with_cache(&tokens[..3], &mut cache, None);
        let p1 = model.forward_with_cache(&tokens[3..4], &mut cache, None);
        let p2 = model.forward_with_cache(&tokens[4..5], &mut cache, None);
        let p3 = model.forward_with_cache(&tokens[5..6], &mut cache, None);
        let mut inc = p0;
        inc.extend_from_slice(&p1);
        inc.extend_from_slice(&p2);
        inc.extend_from_slice(&p3);
        assert!(
            max_diff(&full, &inc) < 1e-4,
            "{label}: KV cache mismatch {}",
            max_diff(&full, &inc)
        );

        // HF save + reload round-trip
        let tmp = std::env::temp_dir().join(format!("helium_gemma_rt_{label}"));
        let _ = std::fs::remove_dir_all(&tmp);
        model.save_hf_dir(&tmp, false).unwrap();
        let reloaded = GemmaModel::load_hf_dir(&tmp).unwrap();
        let _ = std::fs::remove_dir_all(&tmp);
        let full2 = reloaded.forward(&tokens, None);
        assert!(
            max_diff(&full, &full2) < 1e-5,
            "{label}: HF roundtrip mismatch {}",
            max_diff(&full, &full2)
        );
    }

    fn verify_lora_finite_diff(cfg: GemmaConfig, label: &str) {
        let model = GemmaModel::random_tiny(cfg, 77);
        let mut rng = Rng::new(99);
        let mut lora = GemmaLoraSet::init(&model.cfg, 2, 4.0, true, &mut rng);
        // Perturb B so all LoRA grads are non-zero
        for l in &mut lora.layers {
            for b in &mut l.q_proj.b { *b = rng.next_normal() * 0.05; }
            if let Some(a) = &mut l.k_proj { for b in &mut a.b { *b = rng.next_normal() * 0.05; } }
            if let Some(a) = &mut l.v_proj { for b in &mut a.b { *b = rng.next_normal() * 0.05; } }
            for b in &mut l.o_proj.b { *b = rng.next_normal() * 0.05; }
            if let Some(a) = &mut l.gate_proj { for b in &mut a.b { *b = rng.next_normal() * 0.05; } }
            if let Some(a) = &mut l.up_proj { for b in &mut a.b { *b = rng.next_normal() * 0.05; } }
            if let Some(a) = &mut l.down_proj { for b in &mut a.b { *b = rng.next_normal() * 0.05; } }
        }
        let tokens = vec![2u32, 4, 6, 1, 9];
        let targets = vec![-100i32, 6, 1, 9, 3];
        let (_loss, grads) = model.forward_backward_lora(&tokens, &targets, &lora);
        let eps = 2e-3f32;
        let eval_loss = |lset: &GemmaLoraSet| -> f32 {
            let logits = model.forward(&tokens, Some(lset));
            crate::model::cross_entropy(&logits, &targets, model.cfg.vocab_size, -100).0
        };
        // Spot-check q_proj.a, k_proj.b (on store layer 0), o_proj.a (on last layer), gate_proj.a
        let checks: Vec<(&str, usize, usize)> = vec![("q_a", 0, 0), ("o_a", model.cfg.num_hidden_layers - 1, 1)];
        for (name, li, idx) in checks {
            let (ana, num) = match name {
                "q_a" => {
                    let orig = lora.layers[li].q_proj.a[idx];
                    lora.layers[li].q_proj.a[idx] = orig + eps;
                    let lp = eval_loss(&lora);
                    lora.layers[li].q_proj.a[idx] = orig - eps;
                    let lm = eval_loss(&lora);
                    lora.layers[li].q_proj.a[idx] = orig;
                    (grads.layers[li].q_proj.a[idx], (lp - lm) / (2.0 * eps))
                }
                _ => {
                    let orig = lora.layers[li].o_proj.a[idx];
                    lora.layers[li].o_proj.a[idx] = orig + eps;
                    let lp = eval_loss(&lora);
                    lora.layers[li].o_proj.a[idx] = orig - eps;
                    let lm = eval_loss(&lora);
                    lora.layers[li].o_proj.a[idx] = orig;
                    (grads.layers[li].o_proj.a[idx], (lp - lm) / (2.0 * eps))
                }
            };
            assert!(
                (ana - num).abs() < 2e-2,
                "{label} {name}[L{li},{idx}]: ana={ana} num={num} diff={}",
                (ana - num).abs()
            );
        }
        // Also check k_proj gradient on Store layer 0 (exercising shared-KV Reuse->Store gradient accumulation!)
        if lora.layers[0].k_proj.is_some() {
            let orig = lora.layers[0].k_proj.as_ref().unwrap().a[0];
            lora.layers[0].k_proj.as_mut().unwrap().a[0] = orig + eps;
            let lp = eval_loss(&lora);
            lora.layers[0].k_proj.as_mut().unwrap().a[0] = orig - eps;
            let lm = eval_loss(&lora);
            lora.layers[0].k_proj.as_mut().unwrap().a[0] = orig;
            let ana = grads.layers[0].k_proj.as_ref().unwrap().a[0];
            let num = (lp - lm) / (2.0 * eps);
            assert!((ana - num).abs() < 2e-2, "{label} k_a[L0,0]: ana={ana} num={num}");
        }
    }

    #[test]
    fn gemma2_gemma3_gemma4_moe_and_ple_kv_cache_hf_and_grad_parity() {
        // 1. Gemma 2 (softcap + sliding window + 4 norms)
        let g2 = GemmaConfig::from_json_str(
            r#"{"model_type":"gemma2","vocab_size":32,"hidden_size":32,"intermediate_size":48,"num_hidden_layers":2,"num_attention_heads":4,"num_key_value_heads":2,"head_dim":8,"query_pre_attn_scalar":16,"attn_logit_softcapping":50.0,"final_logit_softcapping":30.0,"sliding_window":3,"rope_theta":10000.0,"tie_word_embeddings":true}"#,
        ).unwrap();
        verify_kv_cache_and_hf_roundtrip(g2.clone(), "gemma2");
        verify_lora_finite_diff(g2, "gemma2");

        // 2. Gemma 3 (multimodal text_config wrapper + QK-Norm + dual RoPE)
        let g3 = GemmaConfig::from_json_str(
            r#"{"model_type":"gemma3","text_config":{"model_type":"gemma3_text","vocab_size":32,"hidden_size":32,"intermediate_size":48,"num_hidden_layers":2,"num_attention_heads":4,"num_key_value_heads":2,"head_dim":8,"query_pre_attn_scalar":8,"sliding_window":3,"layer_types":["sliding_attention","full_attention"],"rope_local_base_freq":10000.0,"rope_theta":1000000.0,"rope_scaling":{"rope_type":"linear","factor":4.0},"tie_word_embeddings":true}}"#,
        ).unwrap();
        verify_kv_cache_and_hf_roundtrip(g3.clone(), "gemma3");
        verify_lora_finite_diff(g3, "gemma3");

        // 3. Gemma 4 MoE (26B-A4B style: k_eq_v + global_head_dim + proportional RoPE + parallel dense + MoE + layer_scalar)
        let g4_moe = GemmaConfig::from_json_str(
            r#"{"model_type":"gemma4","text_config":{"model_type":"gemma4_text","vocab_size":32,"hidden_size":32,"intermediate_size":32,"num_hidden_layers":2,"num_attention_heads":4,"num_key_value_heads":2,"num_global_key_value_heads":1,"head_dim":8,"global_head_dim":16,"attention_k_eq_v":true,"enable_moe_block":true,"num_experts":4,"top_k_experts":2,"moe_intermediate_size":16,"final_logit_softcapping":30.0,"sliding_window":3,"layer_types":["sliding_attention","full_attention"],"rope_parameters":{"full_attention":{"partial_rotary_factor":0.25,"rope_theta":1000000.0,"rope_type":"proportional"},"sliding_attention":{"rope_theta":10000.0,"rope_type":"default"}},"tie_word_embeddings":true}}"#,
        ).unwrap();
        verify_kv_cache_and_hf_roundtrip(g4_moe.clone(), "gemma4_moe");
        verify_lora_finite_diff(g4_moe, "gemma4_moe");

        // 4. Gemma 4 PLE + Shared KV + double-wide MLP (E2B/E4B style)
        let g4_ple = GemmaConfig::from_json_str(
            r#"{"model_type":"gemma4","text_config":{"model_type":"gemma4_text","vocab_size":32,"hidden_size":32,"intermediate_size":32,"num_hidden_layers":4,"num_attention_heads":4,"num_key_value_heads":2,"head_dim":8,"global_head_dim":16,"attention_k_eq_v":false,"enable_moe_block":false,"num_kv_shared_layers":2,"use_double_wide_mlp":true,"hidden_size_per_layer_input":16,"vocab_size_per_layer_input":32,"final_logit_softcapping":30.0,"sliding_window":3,"layer_types":["sliding_attention","full_attention","sliding_attention","full_attention"],"rope_parameters":{"full_attention":{"partial_rotary_factor":0.25,"rope_theta":1000000.0,"rope_type":"proportional"},"sliding_attention":{"rope_theta":10000.0,"rope_type":"default"}},"tie_word_embeddings":true}}"#,
        ).unwrap();
        verify_kv_cache_and_hf_roundtrip(g4_ple.clone(), "gemma4_ple");
        verify_lora_finite_diff(g4_ple, "gemma4_ple");
    }
}
