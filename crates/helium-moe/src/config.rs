//! Qwen3-MoE configuration parsed from a HuggingFace `config.json`.
//!
//! Field semantics follow `transformers/models/qwen3_moe/{configuration,modeling}_qwen3_moe.py`
//! (verified against transformers 5.25). Unsupported features are rejected loudly instead of being
//! silently ignored.

use helium_core::json::{parse_json, JsonValue};
use std::path::Path;

/// Architecture hyper-parameters of a Qwen3-MoE causal LM.
#[derive(Clone, Debug, PartialEq)]
pub struct Qwen3MoeConfig {
    pub vocab_size: usize,
    pub hidden_size: usize,
    /// Dense SwiGLU MLP width (used on non-sparse layers).
    pub intermediate_size: usize,
    /// Per-expert SwiGLU width.
    pub moe_intermediate_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub head_dim: usize,
    pub num_experts: usize,
    pub num_experts_per_tok: usize,
    pub norm_topk_prob: bool,
    pub decoder_sparse_step: usize,
    pub mlp_only_layers: Vec<usize>,
    pub rms_norm_eps: f32,
    pub rope_theta: f64,
    pub max_position_embeddings: usize,
    pub tie_word_embeddings: bool,
    pub attention_bias: bool,
    pub router_aux_loss_coef: f32,
    pub bos_token_id: Option<u32>,
    pub eos_token_ids: Vec<u32>,
    /// The original `config.json` text (kept so converted checkpoints stay self-describing).
    pub raw_json: String,
}

fn get_usize(v: &JsonValue, key: &str) -> Result<usize, String> {
    let n = v
        .get(key)
        .and_then(|x| x.as_f64())
        .ok_or_else(|| format!("config.json: missing or non-numeric required field '{key}'"))?;
    if n < 0.0 || n.fract() != 0.0 {
        return Err(format!("config.json: field '{key}' must be a non-negative integer, got {n}"));
    }
    Ok(n as usize)
}

fn get_opt<'a>(v: &'a JsonValue, key: &str) -> Option<&'a JsonValue> {
    match v.get(key) {
        Some(JsonValue::Null) | None => None,
        Some(x) => Some(x),
    }
}

impl Qwen3MoeConfig {
    /// Load and validate `config.json` from a file path.
    pub fn from_file(path: &Path) -> Result<Self, String> {
        let text = std::fs::read_to_string(path).map_err(|e| format!("read {}: {e}", path.display()))?;
        Self::from_json_str(&text)
    }

    /// Parse and validate a `config.json` string.
    pub fn from_json_str(text: &str) -> Result<Self, String> {
        let v = parse_json(text)?;
        if v.as_obj().is_none() {
            return Err("config.json: top level must be an object".into());
        }
        // A multimodal / wrapper config could nest the text config.
        if let Some(tc) = get_opt(&v, "text_config") {
            if tc.as_obj().is_some() {
                return Err("config.json: nested text_config (multimodal wrapper) is not supported; \
                            pass the text model config"
                    .into());
            }
        }
        let model_type = v.get("model_type").and_then(|x| x.as_str()).unwrap_or("");
        if model_type != "qwen3_moe" {
            return Err(format!(
                "config.json: model_type '{model_type}' is not supported (expected 'qwen3_moe')"
            ));
        }
        let hidden_act = v.get("hidden_act").and_then(|x| x.as_str()).unwrap_or("silu");
        if hidden_act != "silu" {
            return Err(format!("config.json: hidden_act '{hidden_act}' unsupported (only 'silu')"));
        }
        if v.get("use_sliding_window").and_then(|x| x.as_bool()).unwrap_or(false) {
            return Err("config.json: use_sliding_window=true is not supported".into());
        }
        if let Some(q) = get_opt(&v, "quantization_config") {
            return Err(format!(
                "config.json: pre-quantized checkpoints are not supported (quantization_config={:?}); \
                 use the bf16/fp16 original",
                q.get("quant_method").and_then(|m| m.as_str()).unwrap_or("?")
            ));
        }

        let hidden_size = get_usize(&v, "hidden_size")?;
        let num_attention_heads = get_usize(&v, "num_attention_heads")?;
        let num_key_value_heads = match get_opt(&v, "num_key_value_heads") {
            Some(x) => x.as_usize().ok_or("config.json: bad num_key_value_heads")?,
            None => num_attention_heads,
        };
        let head_dim = match get_opt(&v, "head_dim") {
            Some(x) => x.as_usize().ok_or("config.json: bad head_dim")?,
            None => hidden_size / num_attention_heads,
        };
        // transformers serializes `num_experts` as `num_local_experts` via attribute_map in v5.
        let num_experts = match (get_opt(&v, "num_experts"), get_opt(&v, "num_local_experts")) {
            (Some(x), _) | (None, Some(x)) => x.as_usize().ok_or("config.json: bad num_experts")?,
            (None, None) => return Err("config.json: missing num_experts / num_local_experts".into()),
        };

        // RoPE: v5 uses `rope_parameters`, v4 uses `rope_theta` + `rope_scaling`.
        let mut rope_theta = None;
        let mut rope_type = "default".to_string();
        if let Some(rp) = get_opt(&v, "rope_parameters") {
            rope_theta = rp.get("rope_theta").and_then(|x| x.as_f64());
            if let Some(t) = rp.get("rope_type").and_then(|x| x.as_str()) {
                rope_type = t.to_string();
            }
        }
        if let Some(t) = get_opt(&v, "rope_theta").and_then(|x| x.as_f64()) {
            rope_theta.get_or_insert(t);
        }
        if let Some(rs) = get_opt(&v, "rope_scaling") {
            let t = rs
                .get("rope_type")
                .or_else(|| rs.get("type"))
                .and_then(|x| x.as_str())
                .unwrap_or("?");
            rope_type = t.to_string();
        }
        if rope_type != "default" {
            return Err(format!(
                "config.json: rope type '{rope_type}' is not supported (only default RoPE; YaRN etc. TODO)"
            ));
        }
        let rope_theta = rope_theta.unwrap_or(10000.0);

        let mlp_only_layers = match get_opt(&v, "mlp_only_layers") {
            Some(x) => x
                .as_arr()
                .ok_or("config.json: mlp_only_layers must be an array")?
                .iter()
                .map(|e| e.as_usize().ok_or("config.json: bad mlp_only_layers entry".to_string()))
                .collect::<Result<Vec<_>, _>>()?,
            None => vec![],
        };
        let eos_token_ids = match get_opt(&v, "eos_token_id") {
            Some(JsonValue::Array(a)) => a.iter().filter_map(|e| e.as_usize()).map(|x| x as u32).collect(),
            Some(x) => x.as_usize().map(|t| vec![t as u32]).unwrap_or_default(),
            None => vec![],
        };

        let cfg = Self {
            vocab_size: get_usize(&v, "vocab_size")?,
            hidden_size,
            intermediate_size: get_usize(&v, "intermediate_size")?,
            moe_intermediate_size: get_usize(&v, "moe_intermediate_size")?,
            num_hidden_layers: get_usize(&v, "num_hidden_layers")?,
            num_attention_heads,
            num_key_value_heads,
            head_dim,
            num_experts,
            num_experts_per_tok: get_usize(&v, "num_experts_per_tok")?,
            norm_topk_prob: v.get("norm_topk_prob").and_then(|x| x.as_bool()).unwrap_or(false),
            decoder_sparse_step: get_opt(&v, "decoder_sparse_step").and_then(|x| x.as_usize()).unwrap_or(1),
            mlp_only_layers,
            rms_norm_eps: get_opt(&v, "rms_norm_eps").and_then(|x| x.as_f64()).unwrap_or(1e-6) as f32,
            rope_theta,
            max_position_embeddings: get_opt(&v, "max_position_embeddings")
                .and_then(|x| x.as_usize())
                .unwrap_or(32768),
            tie_word_embeddings: v.get("tie_word_embeddings").and_then(|x| x.as_bool()).unwrap_or(false),
            attention_bias: v.get("attention_bias").and_then(|x| x.as_bool()).unwrap_or(false),
            router_aux_loss_coef: get_opt(&v, "router_aux_loss_coef").and_then(|x| x.as_f64()).unwrap_or(0.001)
                as f32,
            bos_token_id: get_opt(&v, "bos_token_id").and_then(|x| x.as_usize()).map(|x| x as u32),
            eos_token_ids,
            raw_json: text.to_string(),
        };
        cfg.validate()?;
        Ok(cfg)
    }

    /// Structural sanity checks.
    pub fn validate(&self) -> Result<(), String> {
        let c = self;
        let nz = [
            ("vocab_size", c.vocab_size),
            ("hidden_size", c.hidden_size),
            ("num_hidden_layers", c.num_hidden_layers),
            ("num_attention_heads", c.num_attention_heads),
            ("num_key_value_heads", c.num_key_value_heads),
            ("head_dim", c.head_dim),
            ("decoder_sparse_step", c.decoder_sparse_step),
        ];
        for (n, val) in nz {
            if val == 0 {
                return Err(format!("config: {n} must be > 0"));
            }
        }
        if c.num_attention_heads % c.num_key_value_heads != 0 {
            return Err("config: num_attention_heads must be a multiple of num_key_value_heads".into());
        }
        if c.head_dim % 2 != 0 {
            return Err("config: head_dim must be even for RoPE".into());
        }
        if c.num_experts > 0 && (c.num_experts_per_tok == 0 || c.num_experts_per_tok > c.num_experts) {
            return Err("config: num_experts_per_tok must be in 1..=num_experts".into());
        }
        if (0..c.num_hidden_layers).any(|i| c.is_sparse_layer(i)) && c.moe_intermediate_size == 0 {
            return Err("config: moe_intermediate_size must be > 0".into());
        }
        if (0..c.num_hidden_layers).any(|i| !c.is_sparse_layer(i)) && c.intermediate_size == 0 {
            return Err("config: intermediate_size must be > 0 (dense layers present)".into());
        }
        Ok(())
    }

    /// Whether decoder layer `i` uses the sparse MoE block (exact transformers rule).
    pub fn is_sparse_layer(&self, i: usize) -> bool {
        !self.mlp_only_layers.contains(&i)
            && self.num_experts > 0
            && (i + 1) % self.decoder_sparse_step == 0
    }

    pub fn q_dim(&self) -> usize {
        self.num_attention_heads * self.head_dim
    }
    pub fn kv_dim(&self) -> usize {
        self.num_key_value_heads * self.head_dim
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const QWEN3_30B_A3B: &str = r#"{
      "architectures": ["Qwen3MoeForCausalLM"], "attention_bias": false, "attention_dropout": 0.0,
      "bos_token_id": 151643, "decoder_sparse_step": 1, "eos_token_id": 151645, "head_dim": 128,
      "hidden_act": "silu", "hidden_size": 2048, "initializer_range": 0.02, "intermediate_size": 6144,
      "max_position_embeddings": 40960, "max_window_layers": 48, "mlp_only_layers": [],
      "model_type": "qwen3_moe", "moe_intermediate_size": 768, "norm_topk_prob": true,
      "num_attention_heads": 32, "num_experts": 128, "num_experts_per_tok": 8, "num_hidden_layers": 48,
      "num_key_value_heads": 4, "output_router_logits": false, "rms_norm_eps": 1e-06,
      "rope_scaling": null, "rope_theta": 1000000.0, "router_aux_loss_coef": 0.001,
      "sliding_window": null, "tie_word_embeddings": false, "torch_dtype": "bfloat16",
      "transformers_version": "4.51.0", "use_cache": true, "use_sliding_window": false, "vocab_size": 151936
    }"#;

    #[test]
    fn parse_qwen3_30b() {
        let c = Qwen3MoeConfig::from_json_str(QWEN3_30B_A3B).unwrap();
        assert_eq!(c.num_experts, 128);
        assert_eq!(c.num_experts_per_tok, 8);
        assert_eq!(c.head_dim, 128);
        assert_eq!(c.q_dim(), 4096);
        assert_eq!(c.kv_dim(), 512);
        assert!(c.norm_topk_prob);
        assert_eq!(c.rope_theta, 1e6);
        assert_eq!(c.eos_token_ids, vec![151645]);
        assert!((0..48).all(|i| c.is_sparse_layer(i)));
    }

    #[test]
    fn sparse_layer_rule() {
        let mut c = Qwen3MoeConfig::from_json_str(QWEN3_30B_A3B).unwrap();
        c.decoder_sparse_step = 2;
        c.mlp_only_layers = vec![3];
        let sparse: Vec<usize> = (0..8).filter(|&i| c.is_sparse_layer(i)).collect();
        assert_eq!(sparse, vec![1, 5, 7]);
    }

    #[test]
    fn rejects_unsupported() {
        let bad = [
            QWEN3_30B_A3B.replace("\"use_sliding_window\": false", "\"use_sliding_window\": true"),
            QWEN3_30B_A3B.replace("\"rope_scaling\": null", "\"rope_scaling\": {\"rope_type\": \"yarn\", \"factor\": 4.0}"),
            QWEN3_30B_A3B.replace("\"model_type\": \"qwen3_moe\"", "\"model_type\": \"qwen2_moe\""),
            QWEN3_30B_A3B.replace("\"hidden_act\": \"silu\"", "\"hidden_act\": \"gelu\""),
            QWEN3_30B_A3B.replace("\"num_experts_per_tok\": 8", "\"num_experts_per_tok\": 200"),
            QWEN3_30B_A3B.replace("\"use_cache\": true", "\"quantization_config\": {\"quant_method\": \"fp8\"}"),
        ];
        for b in bad {
            assert!(Qwen3MoeConfig::from_json_str(&b).is_err());
        }
    }

    #[test]
    fn parse_v5_style() {
        let s = QWEN3_30B_A3B
            .replace("\"num_experts\": 128", "\"num_local_experts\": 128")
            .replace("\"rope_theta\": 1000000.0", "\"rope_parameters\": {\"rope_type\": \"default\", \"rope_theta\": 5000.0}");
        let c = Qwen3MoeConfig::from_json_str(&s).unwrap();
        assert_eq!(c.num_experts, 128);
        assert_eq!(c.rope_theta, 5000.0);
    }
}
