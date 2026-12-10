//! Tiny random Qwen3-MoE checkpoints written in real HuggingFace format (config.json + sharded
//! safetensors + `model.safetensors.index.json`), so tests exercise the loader exactly like a download.
//!
//! Values are deterministic per (seed, tensor name), so a checkpoint written with per-expert names and one
//! written with transformers-v5 fused expert tensors contain identical weights.

use crate::config::Qwen3MoeConfig;
use crate::st::{f32_to_bf16, f32_to_f16, f32_bytes, json_str, Dtype, StWriter};
use crate::weights::{canonical_tensors, TensorKind};
use std::collections::BTreeMap;
use std::path::Path;

/// Options for [`write_tiny_checkpoint`].
#[derive(Clone, Debug)]
pub struct TinyCheckpointOpts {
    pub seed: u64,
    /// On-disk dtype for all tensors (F32, F16 or BF16).
    pub dtype: Dtype,
    /// Number of shards (1 → single `model.safetensors`, no index).
    pub shards: usize,
    /// Write experts as fused `mlp.experts.gate_up_proj [E,2I,H]` / `mlp.experts.down_proj [E,H,I]`.
    pub fused_experts: bool,
}

impl Default for TinyCheckpointOpts {
    fn default() -> Self {
        Self { seed: 1234, dtype: Dtype::BF16, shards: 2, fused_experts: false }
    }
}

/// A tiny Qwen3-MoE `config.json`: 4 layers (layer 0 dense via `mlp_only_layers`), hidden 64, GQA 4/2 heads
/// of dim 16, 8 experts top-2, vocab 256. `variant` 0 = Qwen3-like defaults (norm_topk_prob, untied, no bias);
/// variant 1 = `norm_topk_prob=false`, tied embeddings, attention bias, `decoder_sparse_step=2`.
pub fn tiny_config_json(variant: u32) -> String {
    let (norm_topk, tie, bias, step, mlp_only) = match variant {
        0 => (true, false, false, 1, "[0]"),
        _ => (false, true, true, 2, "[]"),
    };
    format!(
        r#"{{
  "architectures": ["Qwen3MoeForCausalLM"],
  "model_type": "qwen3_moe",
  "vocab_size": 256,
  "hidden_size": 64,
  "intermediate_size": 128,
  "moe_intermediate_size": 64,
  "num_hidden_layers": 4,
  "num_attention_heads": 4,
  "num_key_value_heads": 2,
  "head_dim": 16,
  "hidden_act": "silu",
  "num_experts": 8,
  "num_experts_per_tok": 2,
  "norm_topk_prob": {norm_topk},
  "decoder_sparse_step": {step},
  "mlp_only_layers": {mlp_only},
  "rms_norm_eps": 1e-06,
  "rope_theta": 10000.0,
  "rope_scaling": null,
  "max_position_embeddings": 512,
  "tie_word_embeddings": {tie},
  "attention_bias": {bias},
  "attention_dropout": 0.0,
  "use_sliding_window": false,
  "sliding_window": null,
  "router_aux_loss_coef": 0.001,
  "bos_token_id": 1,
  "eos_token_id": 2,
  "torch_dtype": "bfloat16"
}}
"#
    )
}

/// Tiny dense Qwen3 `config.json` (`model_type = "qwen3"`, `has_qk_norm = true`, `num_experts = 0`).
pub fn tiny_qwen3_dense_config_json() -> String {
    r#"{
  "architectures": ["Qwen3ForCausalLM"],
  "model_type": "qwen3",
  "vocab_size": 256,
  "hidden_size": 64,
  "intermediate_size": 128,
  "num_hidden_layers": 4,
  "num_attention_heads": 4,
  "num_key_value_heads": 2,
  "head_dim": 16,
  "hidden_act": "silu",
  "rms_norm_eps": 1e-06,
  "rope_theta": 10000.0,
  "rope_scaling": null,
  "max_position_embeddings": 512,
  "tie_word_embeddings": false,
  "attention_bias": false,
  "attention_dropout": 0.0,
  "use_sliding_window": false,
  "sliding_window": null,
  "bos_token_id": 1,
  "eos_token_id": 2,
  "torch_dtype": "bfloat16"
}
"#
    .to_string()
}

/// Tiny dense Llama-3 `config.json` (`model_type = "llama"`, `has_qk_norm = false`, `num_experts = 0`).
pub fn tiny_llama3_config_json() -> String {
    r#"{
  "architectures": ["LlamaForCausalLM"],
  "model_type": "llama",
  "vocab_size": 256,
  "hidden_size": 64,
  "intermediate_size": 128,
  "num_hidden_layers": 4,
  "num_attention_heads": 4,
  "num_key_value_heads": 2,
  "hidden_act": "silu",
  "rms_norm_eps": 1e-05,
  "rope_theta": 500000.0,
  "rope_scaling": null,
  "max_position_embeddings": 512,
  "tie_word_embeddings": false,
  "attention_bias": false,
  "mlp_bias": false,
  "bos_token_id": 1,
  "eos_token_id": 2,
  "torch_dtype": "bfloat16"
}
"#
    .to_string()
}

/// Tiny dense Qwen2.5 `config.json` (`model_type = "qwen2"`, `has_qk_norm = false`, QKV bias, no `o_proj` bias).
pub fn tiny_qwen2_config_json() -> String {
    r#"{
  "architectures": ["Qwen2ForCausalLM"],
  "model_type": "qwen2",
  "vocab_size": 256,
  "hidden_size": 64,
  "intermediate_size": 128,
  "num_hidden_layers": 4,
  "num_attention_heads": 4,
  "num_key_value_heads": 2,
  "hidden_act": "silu",
  "rms_norm_eps": 1e-06,
  "rope_theta": 1000000.0,
  "max_position_embeddings": 512,
  "tie_word_embeddings": false,
  "use_sliding_window": false,
  "bos_token_id": 1,
  "eos_token_id": 2,
  "torch_dtype": "bfloat16"
}
"#
    .to_string()
}

fn hash_name(seed: u64, name: &str) -> u64 {
    let mut h = 0xcbf29ce484222325u64 ^ seed.wrapping_mul(0x9E3779B97F4A7C15);
    for b in name.bytes() {
        h ^= b as u64;
        h = h.wrapping_mul(0x100000001b3);
    }
    h | 1
}

/// Deterministic random values of a canonical tensor (f32, before dtype rounding).
pub fn tiny_tensor_values(seed: u64, name: &str, kind: &TensorKind, hidden: usize) -> Vec<f32> {
    let mut rng = helium_core::Rng::new(hash_name(seed, name));
    match kind {
        TensorKind::Norm { dim } => (0..*dim).map(|_| 1.0 + 0.2 * rng.next_normal()).collect(),
        TensorKind::Bias { dim } => (0..*dim).map(|_| 0.1 * rng.next_normal()).collect(),
        TensorKind::Bf16 { rows, cols } => {
            let s = if name.ends_with("mlp.gate.weight") {
                2.0 / (hidden as f32).sqrt()
            } else if name == "lm_head.weight" {
                1.0 / (*cols as f32).sqrt() * 2.0
            } else {
                1.0
            };
            (0..rows * cols).map(|_| s * rng.next_normal()).collect()
        }
        TensorKind::Linear { out, inp } => {
            let s = 1.0 / (*inp as f32).sqrt();
            (0..out * inp).map(|_| s * rng.next_normal()).collect()
        }
    }
}

fn encode(v: &[f32], dt: Dtype) -> Vec<u8> {
    match dt {
        Dtype::F32 => f32_bytes(v),
        Dtype::BF16 => v.iter().flat_map(|&x| f32_to_bf16(x).to_le_bytes()).collect(),
        Dtype::F16 => v.iter().flat_map(|&x| f32_to_f16(x).to_le_bytes()).collect(),
        d => panic!("unsupported fixture dtype {d:?}"),
    }
}

/// Write a random Qwen3-MoE checkpoint for `config_json` into `dir` in HuggingFace layout.
pub fn write_tiny_checkpoint(dir: &Path, config_json: &str, opts: &TinyCheckpointOpts) -> Result<(), String> {
    let cfg = Qwen3MoeConfig::from_json_str(config_json)?;
    std::fs::create_dir_all(dir).map_err(|e| e.to_string())?;
    std::fs::write(dir.join("config.json"), config_json).map_err(|e| e.to_string())?;
    let canon = canonical_tensors(&cfg);
    let h = cfg.hidden_size;
    // Build the on-disk tensor list: (name, shape, bytes)
    let mut disk: Vec<(String, Vec<usize>, Vec<u8>)> = Vec::new();
    let mut fused: BTreeMap<String, (Vec<usize>, Vec<f32>)> = BTreeMap::new();
    for (name, kind) in &canon {
        let vals = tiny_tensor_values(opts.seed, name, kind, h);
        let shape = match kind {
            TensorKind::Linear { out, inp } => vec![*out, *inp],
            TensorKind::Bf16 { rows, cols } => vec![*rows, *cols],
            TensorKind::Norm { dim } | TensorKind::Bias { dim } => vec![*dim],
        };
        if opts.fused_experts {
            if let Some((prefix, rest)) = name.split_once(".mlp.experts.") {
                let proj = rest.split_once('.').map(|x| x.1).unwrap_or("");
                let (key, inner) = if proj.starts_with("down_proj") {
                    (format!("{prefix}.mlp.experts.down_proj"), vec![shape[0], shape[1]])
                } else {
                    (format!("{prefix}.mlp.experts.gate_up_proj"), vec![2 * shape[0], shape[1]])
                };
                // canonical order is e0.gate, e0.up, e0.down, e1.gate, ... so appending yields
                // gate_up = [e][gate rows; up rows] and down = [e][...]; count experts on gate / down.
                let ent = fused.entry(key).or_insert((vec![0, inner[0], inner[1]], Vec::new()));
                ent.1.extend_from_slice(&vals);
                if !proj.starts_with("up_proj") {
                    ent.0[0] += 1;
                }
                continue;
            }
        }
        disk.push((name.clone(), shape, encode(&vals, opts.dtype)));
    }
    for (k, (shape, vals)) in fused {
        disk.push((k, shape, encode(&vals, opts.dtype)));
    }
    disk.sort_by(|a, b| a.0.cmp(&b.0));
    // shard by size
    let total: usize = disk.iter().map(|d| d.2.len()).sum();
    let nsh = opts.shards.max(1);
    let per = total.div_ceil(nsh);
    let mut groups: Vec<Vec<usize>> = vec![Vec::new(); nsh];
    let mut acc = 0usize;
    for (i, d) in disk.iter().enumerate() {
        let g = (acc / per.max(1)).min(nsh - 1);
        groups[g].push(i);
        acc += d.2.len();
    }
    let mut weight_map = Vec::new();
    for (gi, g) in groups.iter().enumerate() {
        let fname = if nsh == 1 { "model.safetensors".to_string() } else { format!("model-{:05}-of-{:05}.safetensors", gi + 1, nsh) };
        let plan = g.iter().map(|&i| (disk[i].0.clone(), opts.dtype, disk[i].1.clone())).collect();
        let mut meta = BTreeMap::new();
        meta.insert("format".to_string(), "pt".to_string());
        let mut w = StWriter::create(&dir.join(&fname), plan, &meta)?;
        for &i in g {
            w.write(&disk[i].0, &disk[i].2)?;
            weight_map.push((disk[i].0.clone(), fname.clone()));
        }
        w.finish()?;
    }
    if nsh > 1 {
        let body = weight_map.iter().map(|(k, f)| format!("    {}: {}", json_str(k), json_str(f))).collect::<Vec<_>>().join(",\n");
        let idx = format!("{{\n  \"metadata\": {{\"total_size\": {total}}},\n  \"weight_map\": {{\n{body}\n  }}\n}}\n");
        std::fs::write(dir.join("model.safetensors.index.json"), idx).map_err(|e| e.to_string())?;
    }
    Ok(())
}
