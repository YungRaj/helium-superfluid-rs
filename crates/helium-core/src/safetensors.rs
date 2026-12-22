//! Native HuggingFace `.safetensors` + `config.json` loader & exporter (F32, BF16, F16).
//! Maps Llama / Qwen2 / Qwen2.5 / Qwen3 / Gemma / Gemma2 / SmolLM2 into `helium_core::Transformer`,
//! supporting both single-file `model.safetensors` and sharded `model.safetensors.index.json` directories.

use crate::config::{ActFn, GemmaExtraConfig, ModelConfig, RopeScaling};
use crate::json::{parse_json, JsonValue};
use crate::model::Transformer;
use std::collections::HashMap;
use std::fs::{self, File};
use std::io::{BufWriter, Read, Seek, SeekFrom, Write};
use std::path::{Component, Path, PathBuf};

const MAX_HEADER_BYTES: usize = 64 * 1024 * 1024;

#[derive(Clone, Debug)]
struct TensorMeta {
    dtype: String,
    shape: Vec<usize>,
    start: usize,
    end: usize,
}

fn parse_safetensors_header(file: &mut File) -> Result<(u64, HashMap<String, TensorMeta>), String> {
    let mut len_buf = [0u8; 8];
    file.read_exact(&mut len_buf).map_err(|e| e.to_string())?;
    let header_len = u64::from_le_bytes(len_buf) as usize;
    if header_len == 0 || header_len > MAX_HEADER_BYTES {
        return Err(format!("Invalid safetensors header length: {header_len}"));
    }
    let mut hdr_bytes = vec![0u8; header_len];
    file.read_exact(&mut hdr_bytes).map_err(|e| e.to_string())?;
    let hdr_str = String::from_utf8(hdr_bytes).map_err(|e| e.to_string())?;
    let root = parse_json(&hdr_str)?;
    let obj = root.as_obj().ok_or("Safetensors header is not a JSON object")?;

    let mut map = HashMap::new();
    for (name, val) in obj {
        if name == "__metadata__" {
            continue;
        }
        let dtype = val
            .get("dtype")
            .and_then(JsonValue::as_str)
            .ok_or_else(|| format!("Missing dtype for {name}"))?
            .to_string();
        let shape: Vec<usize> = val
            .get("shape")
            .and_then(JsonValue::as_arr)
            .ok_or_else(|| format!("Missing shape for {name}"))?
            .iter()
            .filter_map(JsonValue::as_usize)
            .collect();
        let offsets = val
            .get("data_offsets")
            .and_then(JsonValue::as_arr)
            .ok_or_else(|| format!("Missing data_offsets for {name}"))?;
        let start = offsets.first().and_then(JsonValue::as_usize).unwrap_or(0);
        let end = offsets.get(1).and_then(JsonValue::as_usize).unwrap_or(0);
        if end < start {
            return Err(format!("Corrupt data_offsets for tensor {name}"));
        }
        map.insert(
            name.clone(),
            TensorMeta {
                dtype,
                shape,
                start,
                end,
            },
        );
    }

    Ok((8 + header_len as u64, map))
}

fn read_tensor_f32(
    file: &mut File,
    data_base: u64,
    meta: &TensorMeta,
) -> Result<Vec<f32>, String> {
    let byte_len = meta.end - meta.start;
    let numel: usize = meta.shape.iter().product();
    file.seek(SeekFrom::Start(data_base + meta.start as u64))
        .map_err(|e| e.to_string())?;
    let mut raw = vec![0u8; byte_len];
    file.read_exact(&mut raw).map_err(|e| e.to_string())?;

    match meta.dtype.as_str() {
        "F32" => {
            if byte_len != numel * 4 {
                return Err("F32 tensor byte length mismatch".into());
            }
            let mut out = vec![0.0f32; numel];
            unsafe {
                std::ptr::copy_nonoverlapping(raw.as_ptr(), out.as_mut_ptr() as *mut u8, byte_len);
            }
            Ok(out)
        }
        "BF16" => {
            if byte_len != numel * 2 {
                return Err("BF16 tensor byte length mismatch".into());
            }
            let mut u16_buf = vec![0u16; numel];
            unsafe {
                std::ptr::copy_nonoverlapping(
                    raw.as_ptr(),
                    u16_buf.as_mut_ptr() as *mut u8,
                    byte_len,
                );
            }
            let mut out = vec![0.0f32; numel];
            helium_kernels::bf16_to_f32(&u16_buf, &mut out);
            Ok(out)
        }
        "F16" => {
            if byte_len != numel * 2 {
                return Err("F16 tensor byte length mismatch".into());
            }
            let mut u16_buf = vec![0u16; numel];
            unsafe {
                std::ptr::copy_nonoverlapping(
                    raw.as_ptr(),
                    u16_buf.as_mut_ptr() as *mut u8,
                    byte_len,
                );
            }
            let mut out = vec![0.0f32; numel];
            helium_kernels::f16_to_f32(&u16_buf, &mut out);
            Ok(out)
        }
        other => Err(format!("Unsupported safetensors dtype '{other}'")),
    }
}

/// Parse a HuggingFace `config.json` (Qwen2/2.5/3, Gemma 1/2/3/4, Llama) into `ModelConfig`.
pub fn load_hf_config(config_json_path: &Path) -> Result<ModelConfig, String> {
    let text = fs::read_to_string(config_json_path).map_err(|e| e.to_string())?;
    let top_root = parse_json(&text)?;
    let top_mt = top_root
        .get("model_type")
        .and_then(JsonValue::as_str)
        .unwrap_or("")
        .to_lowercase();
    let root = if let Some(tc) = top_root.get("text_config").filter(|v| v.as_obj().is_some()) {
        tc
    } else {
        &top_root
    };
    let model_type = root
        .get("model_type")
        .and_then(JsonValue::as_str)
        .map(str::to_lowercase)
        .filter(|s| !s.is_empty())
        .unwrap_or(top_mt);
    let is_gemma = model_type.starts_with("gemma");
    let is_gemma2 = model_type == "gemma2";
    let is_gemma3 = model_type == "gemma3" || model_type == "gemma3_text";
    let is_gemma4 = model_type == "gemma4" || model_type == "gemma4_text";

    let vocab_size = root.get("vocab_size").and_then(JsonValue::as_usize).ok_or("Missing vocab_size")?;
    let dim = root.get("hidden_size").and_then(JsonValue::as_usize).ok_or("Missing hidden_size")?;
    let hidden_dim = root.get("intermediate_size").and_then(JsonValue::as_usize).ok_or("Missing intermediate_size")?;
    let n_layers = root.get("num_hidden_layers").and_then(JsonValue::as_usize).ok_or("Missing num_hidden_layers")?;
    let n_heads = root.get("num_attention_heads").and_then(JsonValue::as_usize).ok_or("Missing num_attention_heads")?;
    let n_kv_heads = root.get("num_key_value_heads").and_then(JsonValue::as_usize).unwrap_or(n_heads);
    let head_dim = root.get("head_dim").and_then(JsonValue::as_usize).unwrap_or(dim / n_heads);
    let raw_max_pos = root
        .get("max_position_embeddings")
        .and_then(JsonValue::as_usize)
        .unwrap_or(4096);
    let max_seq_len = raw_max_pos.min(16384);
    let rope_obj = root
        .get("rope_scaling")
        .filter(|v| !matches!(v, JsonValue::Null))
        .or_else(|| root.get("rope_parameters").filter(|v| !matches!(v, JsonValue::Null)));
    let rope_theta = root
        .get("rope_theta")
        .and_then(JsonValue::as_f64)
        .or_else(|| rope_obj.and_then(|o| o.get("rope_theta")).and_then(JsonValue::as_f64))
        .unwrap_or(10_000.0) as f32;
    let rope_scaling = if let Some(rs) = rope_obj {
        let t = rs
            .get("rope_type")
            .or_else(|| rs.get("type"))
            .and_then(JsonValue::as_str)
            .unwrap_or("default");
        match t {
            "default" => RopeScaling::Default,
            "linear" => {
                let factor = rs.get("factor").and_then(JsonValue::as_f64).unwrap_or(1.0);
                if !factor.is_finite() || factor <= 0.0 {
                    return Err(format!("{}: invalid linear rope_scaling factor={factor}", config_json_path.display()));
                }
                RopeScaling::Linear { factor }
            }
            "llama3" => {
                let factor = rs.get("factor").and_then(JsonValue::as_f64).unwrap_or(8.0);
                let low_freq_factor = rs.get("low_freq_factor").and_then(JsonValue::as_f64).unwrap_or(1.0);
                let high_freq_factor = rs.get("high_freq_factor").and_then(JsonValue::as_f64).unwrap_or(4.0);
                let orig = rs
                    .get("original_max_position_embeddings")
                    .and_then(JsonValue::as_usize)
                    .unwrap_or(8192);
                if !factor.is_finite() || factor < 1.0 || orig == 0 || high_freq_factor <= low_freq_factor || low_freq_factor <= 0.0 {
                    return Err(format!(
                        "{}: invalid llama3 rope_scaling (factor={factor}, low={low_freq_factor}, high={high_freq_factor}, orig={orig})",
                        config_json_path.display()
                    ));
                }
                RopeScaling::Llama3 {
                    factor,
                    low_freq_factor,
                    high_freq_factor,
                    original_max_position_embeddings: orig,
                }
            }
            "yarn" => {
                let factor = rs.get("factor").and_then(JsonValue::as_f64).unwrap_or(1.0);
                if !factor.is_finite() || factor < 1.0 {
                    return Err(format!("{}: invalid yarn rope_scaling factor={factor}", config_json_path.display()));
                }
                let orig = rs
                    .get("original_max_position_embeddings")
                    .and_then(JsonValue::as_usize)
                    .unwrap_or_else(|| ((raw_max_pos as f64) / factor).round().max(1.0) as usize);
                let beta_fast = rs.get("beta_fast").and_then(JsonValue::as_f64).unwrap_or(32.0);
                let beta_slow = rs.get("beta_slow").and_then(JsonValue::as_f64).unwrap_or(1.0);
                let attention_factor = if let Some(af) = rs.get("attention_factor").and_then(JsonValue::as_f64) {
                    af
                } else if let Some(ms) = rs.get("mscale").and_then(JsonValue::as_f64) {
                    let ms_all = rs.get("mscale_all_dim").and_then(JsonValue::as_f64).unwrap_or(0.0);
                    let get_m = |scale: f64, m: f64| if scale <= 1.0 { 1.0 } else { 0.1 * m * scale.ln() + 1.0 };
                    if ms_all > 0.0 {
                        get_m(factor, ms) / get_m(factor, ms_all)
                    } else {
                        get_m(factor, ms)
                    }
                } else if factor <= 1.0 {
                    1.0
                } else {
                    0.1 * factor.ln() + 1.0
                };
                if orig == 0 || !attention_factor.is_finite() || attention_factor <= 0.0 {
                    return Err(format!(
                        "{}: invalid yarn rope_scaling (factor={factor}, orig={orig}, attention_factor={attention_factor})",
                        config_json_path.display()
                    ));
                }
                RopeScaling::Yarn {
                    factor,
                    original_max_position_embeddings: orig,
                    beta_fast,
                    beta_slow,
                    attention_factor,
                }
            }
            other => {
                return Err(format!(
                    "{}: rope_scaling type '{other}' is not supported (supported: default, linear, llama3, yarn)",
                    config_json_path.display()
                ));
            }
        }
    } else {
        RopeScaling::Default
    };
    let rms_norm_eps = root.get("rms_norm_eps").and_then(JsonValue::as_f64).unwrap_or(1e-6) as f32;
    let tie_word_embeddings = root
        .get("tie_word_embeddings")
        .and_then(JsonValue::as_bool)
        .unwrap_or(is_gemma);
    let qkv_bias = root
        .get("attention_bias")
        .and_then(JsonValue::as_bool)
        .unwrap_or(model_type == "qwen2");
    let act_fn = root
        .get("hidden_act")
        .or_else(|| root.get("hidden_activation"))
        .and_then(JsonValue::as_str)
        .map(ActFn::from_str_name)
        .unwrap_or(if is_gemma { ActFn::GeluTanh } else { ActFn::Silu });

    let gemma = if is_gemma2 || is_gemma3 || is_gemma4 {
        let query_pre_attn_scalar = root
            .get("query_pre_attn_scalar")
            .and_then(JsonValue::as_f64)
            .map(|v| v as f32);
        let attn_scale = if is_gemma4 {
            Some(1.0f32)
        } else {
            query_pre_attn_scalar.map(|s| 1.0 / s.sqrt())
        };
        let attn_logit_softcapping = root
            .get("attn_logit_softcapping")
            .and_then(JsonValue::as_f64)
            .map(|v| v as f32)
            .filter(|&v| v > 0.0);
        let final_logit_softcapping = root
            .get("final_logit_softcapping")
            .and_then(JsonValue::as_f64)
            .map(|v| v as f32)
            .filter(|&v| v > 0.0);
        let sliding_window = root
            .get("sliding_window")
            .and_then(JsonValue::as_usize)
            .filter(|&w| w > 0);
        let sliding_window_pattern = root
            .get("sliding_window_pattern")
            .and_then(JsonValue::as_usize)
            .unwrap_or(if is_gemma2 { 2 } else if is_gemma3 { 6 } else { 0 });
        let rope_local_theta = root
            .get("rope_local_base_freq")
            .and_then(JsonValue::as_f64)
            .map(|v| v as f32);
        Some(GemmaExtraConfig {
            post_norms: true,
            attn_scale,
            attn_logit_softcapping,
            final_logit_softcapping,
            sliding_window,
            sliding_window_pattern,
            rope_local_theta,
            norm_add_one: !is_gemma4,
        })
    } else {
        None
    };

    Ok(ModelConfig {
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
        qk_norm: model_type == "qwen3" || is_gemma3 || is_gemma4,
        tie_word_embeddings,
        n_experts: 1,
        n_experts_per_tok: 1,
        qkv_bias,
        act_fn,
        embed_scale: is_gemma,
        gemma,
    })
}

fn adjust_gemma_norm(weights: &mut [f32], is_gemma: bool) {
    if is_gemma {
        for w in weights {
            *w += 1.0;
        }
    }
}

/// Load a multi-shard or single-file set of `.safetensors` files into a `Transformer`.
/// Load weights from one or more HuggingFace `.safetensors` shards into a new `Transformer`.
pub fn load_safetensors_shards(
    shard_paths: &[PathBuf],
    mut config: ModelConfig,
) -> Result<Transformer, String> {
    if shard_paths.is_empty() {
        return Err("No safetensors shard paths provided".into());
    }
    let mut shards: Vec<(File, u64, HashMap<String, TensorMeta>)> = Vec::with_capacity(shard_paths.len());
    for p in shard_paths {
        let mut f = File::open(p).map_err(|e| format!("Failed to open {}: {e}", p.display()))?;
        let (base, metas) = parse_safetensors_header(&mut f)?;
        shards.push((f, base, metas));
    }

    let has_key = |k: &str| shards.iter().any(|(_, _, m)| m.contains_key(k));
    let pfx = if has_key("model.language_model.embed_tokens.weight") {
        "model.language_model."
    } else if has_key("language_model.model.embed_tokens.weight") {
        "language_model.model."
    } else {
        "model."
    };

    // Auto-detect QK-Norm, QKV-bias, post-norms, and tied embeddings from tensor presence
    if has_key(&format!("{pfx}layers.0.self_attn.q_norm.weight")) {
        config.qk_norm = true;
    }
    if has_key(&format!("{pfx}layers.0.self_attn.q_proj.bias")) {
        config.qkv_bias = true;
    }
    if has_key(&format!("{pfx}layers.0.pre_feedforward_layernorm.weight"))
        && has_key(&format!("{pfx}layers.0.post_feedforward_layernorm.weight"))
    {
        if let Some(ref mut g) = config.gemma {
            g.post_norms = true;
        } else {
            config.gemma = Some(GemmaExtraConfig {
                post_norms: true,
                norm_add_one: config.embed_scale,
                ..Default::default()
            });
        }
    }
    if !has_key("lm_head.weight") && !has_key("language_model.lm_head.weight") {
        config.tie_word_embeddings = true;
    }

    let add_one = config.gemma_norm_add_one();
    let has_post = config.gemma_post_norms();
    let mut model = Transformer::new(config.clone(), 42)?;

    let mut fetch = |name: &str| -> Result<Option<(Vec<usize>, Vec<f32>)>, String> {
        for (file, base, metas) in &mut shards {
            if let Some(meta) = metas.get(name) {
                let data = read_tensor_f32(file, *base, meta)?;
                return Ok(Some((meta.shape.clone(), data)));
            }
        }
        Ok(None)
    };

    if let Some((_, data)) = fetch(&format!("{pfx}embed_tokens.weight"))? {
        model.tok_embeddings.data = data;
    }
    if let Some((_, mut data)) = fetch(&format!("{pfx}norm.weight"))? {
        adjust_gemma_norm(&mut data, add_one);
        model.norm.data = data;
    }
    if let Some(head) = &mut model.lm_head {
        if let Some((_, data)) = fetch("lm_head.weight")?.or(fetch("language_model.lm_head.weight")?) {
            head.data = data;
        }
    }

    for (i, l) in model.layers.iter_mut().enumerate() {
        let p = format!("{pfx}layers.{i}");
        if let Some((_, mut data)) = fetch(&format!("{p}.input_layernorm.weight"))? {
            adjust_gemma_norm(&mut data, add_one);
            l.attn_norm.data = data;
        }
        if let Some((_, data)) = fetch(&format!("{p}.self_attn.q_proj.weight"))? {
            l.wq.data = data;
        }
        if let Some((_, data)) = fetch(&format!("{p}.self_attn.k_proj.weight"))? {
            l.wk.data = data;
        }
        if let Some((_, data)) = fetch(&format!("{p}.self_attn.v_proj.weight"))? {
            l.wv.data = data;
        }
        if let Some((_, data)) = fetch(&format!("{p}.self_attn.o_proj.weight"))? {
            l.wo.data = data;
        }
        if let Some((shape, data)) = fetch(&format!("{p}.self_attn.q_proj.bias"))? {
            l.bq = Some(crate::tensor::Tensor { shape, data });
        }
        if let Some((shape, data)) = fetch(&format!("{p}.self_attn.k_proj.bias"))? {
            l.bk = Some(crate::tensor::Tensor { shape, data });
        }
        if let Some((shape, data)) = fetch(&format!("{p}.self_attn.v_proj.bias"))? {
            l.bv = Some(crate::tensor::Tensor { shape, data });
        }
        if let Some(qn) = &mut l.q_norm {
            if let Some((_, mut data)) = fetch(&format!("{p}.self_attn.q_norm.weight"))? {
                adjust_gemma_norm(&mut data, add_one);
                qn.data = data;
            }
        }
        if let Some(kn) = &mut l.k_norm {
            if let Some((_, mut data)) = fetch(&format!("{p}.self_attn.k_norm.weight"))? {
                adjust_gemma_norm(&mut data, add_one);
                kn.data = data;
            }
        }
        if has_post {
            if let Some(pan) = &mut l.post_attn_norm {
                if let Some((_, mut data)) = fetch(&format!("{p}.post_attention_layernorm.weight"))? {
                    adjust_gemma_norm(&mut data, add_one);
                    pan.data = data;
                }
            }
            if let Some((_, mut data)) = fetch(&format!("{p}.pre_feedforward_layernorm.weight"))? {
                adjust_gemma_norm(&mut data, add_one);
                l.ffn_norm.data = data;
            }
            if let Some(pfn) = &mut l.post_ffn_norm {
                if let Some((_, mut data)) = fetch(&format!("{p}.post_feedforward_layernorm.weight"))? {
                    adjust_gemma_norm(&mut data, add_one);
                    pfn.data = data;
                }
            }
        } else if let Some((_, mut data)) = fetch(&format!("{p}.post_attention_layernorm.weight"))? {
            adjust_gemma_norm(&mut data, add_one);
            l.ffn_norm.data = data;
        } else if let Some((_, mut data)) = fetch(&format!("{p}.pre_feedforward_layernorm.weight"))? {
            adjust_gemma_norm(&mut data, add_one);
            l.ffn_norm.data = data;
        }
        if let Some((_, data)) = fetch(&format!("{p}.mlp.gate_proj.weight"))? {
            l.w_gate.data = data;
        }
        if let Some((_, data)) = fetch(&format!("{p}.mlp.up_proj.weight"))? {
            l.w_up.data = data;
        }
        if let Some((_, data)) = fetch(&format!("{p}.mlp.down_proj.weight"))? {
            l.w_down.data = data;
        }
    }

    Ok(model)
}

/// Load a single HuggingFace `model.safetensors` into a `Transformer`.
/// Load weights from a single `.safetensors` file into a new `Transformer`.
pub fn load_safetensors(
    safetensors_path: &Path,
    config: ModelConfig,
) -> Result<Transformer, String> {
    load_safetensors_shards(&[safetensors_path.to_path_buf()], config)
}

fn validate_shard_rel_name(dir: &Path, shard_name: &str) -> Result<PathBuf, String> {
    let rel = Path::new(shard_name);
    if rel.is_absolute()
        || rel.components().any(|c| matches!(c, Component::ParentDir | Component::RootDir | Component::Prefix(_)))
    {
        return Err(format!("Refusing unsafe shard path '{shard_name}'"));
    }
    let canon_dir = fs::canonicalize(dir).map_err(|e| e.to_string())?;
    let joined = canon_dir.join(rel);
    let canon_shard = fs::canonicalize(&joined).map_err(|e| format!("Missing shard {}: {e}", joined.display()))?;
    if !canon_shard.starts_with(&canon_dir) {
        return Err("Shard escapes HuggingFace model directory".into());
    }
    Ok(canon_shard)
}

/// Load a HuggingFace model directory (`config.json` + single or sharded `.safetensors`).
/// Load a complete HuggingFace model directory (`config.json` + `.safetensors` shards).
pub fn load_hf_dir(dir: &Path) -> Result<Transformer, String> {
    let cfg_path = dir.join("config.json");
    let config = load_hf_config(&cfg_path)?;

    let single = dir.join("model.safetensors");
    if single.is_file() {
        return load_safetensors(&single, config);
    }

    let index_path = dir.join("model.safetensors.index.json");
    if index_path.is_file() {
        let idx_str = fs::read_to_string(&index_path).map_err(|e| e.to_string())?;
        let root = parse_json(&idx_str)?;
        if let Some(wmap) = root.get("weight_map").and_then(JsonValue::as_obj) {
            let mut shard_names: Vec<String> = wmap
                .values()
                .filter_map(JsonValue::as_str)
                .map(|s| s.to_string())
                .collect();
            shard_names.sort();
            shard_names.dedup();
            let mut paths = Vec::with_capacity(shard_names.len());
            for name in &shard_names {
                paths.push(validate_shard_rel_name(dir, name)?);
            }
            if !paths.is_empty() {
                return load_safetensors_shards(&paths, config);
            }
        }
    }

    // Fallback: collect all *.safetensors files inside dir
    let mut paths = Vec::new();
    for entry in fs::read_dir(dir).map_err(|e| e.to_string())?.flatten() {
        let p = entry.path();
        if p.is_file() && p.extension().and_then(|e| e.to_str()) == Some("safetensors") {
            paths.push(p);
        }
    }
    paths.sort();
    if paths.is_empty() {
        return Err(format!("No .safetensors files found in {}", dir.display()));
    }
    load_safetensors_shards(&paths, config)
}

#[inline]
fn f32_to_bf16_bits(v: f32) -> u16 {
    let bits = v.to_bits();
    let lsb = (bits >> 16) & 1;
    let rounding_bias = 0x7fffu32.wrapping_add(lsb);
    (bits.wrapping_add(rounding_bias) >> 16) as u16
}

/// Export a `Transformer` to a HuggingFace-compatible directory (`config.json` + `model.safetensors`).
/// Export a `Transformer` back to HuggingFace `config.json` + `model.safetensors` (`bf16` or `fp32`).
pub fn save_hf_dir(dir: &Path, model: &Transformer, use_bf16: bool) -> Result<(), String> {
    fs::create_dir_all(dir).map_err(|e| format!("Failed to create {}: {e}", dir.display()))?;
    let cfg = &model.config;
    let is_gemma = cfg.embed_scale;
    let add_one = cfg.gemma_norm_add_one();
    let (arch, model_type, hidden_act) = if let Some(ref g) = cfg.gemma {
        if cfg.qk_norm && !g.norm_add_one {
            ("Gemma4ForCausalLM", "gemma4_text", "gelu_pytorch_tanh")
        } else if cfg.qk_norm {
            ("Gemma3ForCausalLM", "gemma3_text", "gelu_pytorch_tanh")
        } else {
            ("Gemma2ForCausalLM", "gemma2", "gelu_pytorch_tanh")
        }
    } else if is_gemma {
        ("GemmaForCausalLM", "gemma", "gelu_pytorch_tanh")
    } else if cfg.qkv_bias {
        ("Qwen2ForCausalLM", "qwen2", "silu")
    } else if cfg.qk_norm {
        ("Qwen3ForCausalLM", "qwen3", "silu")
    } else {
        ("LlamaForCausalLM", "llama", "silu")
    };

    let mut gemma_fields = String::new();
    if let Some(ref g) = cfg.gemma {
        if let Some(sc) = g.attn_scale {
            if sc > 0.0 && model_type != "gemma4_text" {
                let qpas = 1.0 / (sc * sc);
                gemma_fields.push_str(&format!("  \"query_pre_attn_scalar\": {qpas},\n"));
            }
        }
        if let Some(cap) = g.attn_logit_softcapping {
            gemma_fields.push_str(&format!("  \"attn_logit_softcapping\": {cap},\n"));
        }
        if let Some(cap) = g.final_logit_softcapping {
            gemma_fields.push_str(&format!("  \"final_logit_softcapping\": {cap},\n"));
        }
        if let Some(w) = g.sliding_window {
            gemma_fields.push_str(&format!("  \"sliding_window\": {w},\n"));
        }
        if g.sliding_window_pattern > 0 {
            gemma_fields.push_str(&format!("  \"sliding_window_pattern\": {},\n", g.sliding_window_pattern));
        }
        if let Some(lt) = g.rope_local_theta {
            gemma_fields.push_str(&format!("  \"rope_local_base_freq\": {lt},\n"));
        }
    }

    let rope_scaling_json = match &cfg.rope_scaling {
        RopeScaling::Default | RopeScaling::Custom { .. } => String::new(),
        RopeScaling::Linear { factor } => format!(
            "  \"rope_scaling\": {{\"rope_type\": \"linear\", \"factor\": {factor}}},\n"
        ),
        RopeScaling::Llama3 {
            factor,
            low_freq_factor,
            high_freq_factor,
            original_max_position_embeddings,
        } => format!(
            "  \"rope_scaling\": {{\"rope_type\": \"llama3\", \"factor\": {factor}, \"low_freq_factor\": {low_freq_factor}, \"high_freq_factor\": {high_freq_factor}, \"original_max_position_embeddings\": {original_max_position_embeddings}}},\n"
        ),
        RopeScaling::Yarn {
            factor,
            original_max_position_embeddings,
            beta_fast,
            beta_slow,
            attention_factor,
        } => format!(
            "  \"rope_scaling\": {{\"rope_type\": \"yarn\", \"factor\": {factor}, \"original_max_position_embeddings\": {original_max_position_embeddings}, \"beta_fast\": {beta_fast}, \"beta_slow\": {beta_slow}, \"attention_factor\": {attention_factor}}},\n"
        ),
    };

    let cfg_json = format!(
        "{{\n  \"architectures\": [\"{arch}\"],\n  \"model_type\": \"{model_type}\",\n  \"vocab_size\": {},\n  \"hidden_size\": {},\n  \"intermediate_size\": {},\n  \"num_hidden_layers\": {},\n  \"num_attention_heads\": {},\n  \"num_key_value_heads\": {},\n  \"head_dim\": {},\n  \"max_position_embeddings\": {},\n  \"rope_theta\": {},\n{rope_scaling_json}{gemma_fields}  \"rms_norm_eps\": {},\n  \"tie_word_embeddings\": {},\n  \"attention_bias\": {},\n  \"hidden_act\": \"{hidden_act}\",\n  \"torch_dtype\": \"{}\"\n}}\n",
        cfg.vocab_size,
        cfg.dim,
        cfg.hidden_dim,
        cfg.n_layers,
        cfg.n_heads,
        cfg.n_kv_heads,
        cfg.head_dim,
        cfg.max_seq_len,
        cfg.rope_theta,
        cfg.rms_norm_eps,
        cfg.tie_word_embeddings,
        cfg.qkv_bias,
        if use_bf16 { "bfloat16" } else { "float32" },
    );
    fs::write(dir.join("config.json"), cfg_json).map_err(|e| e.to_string())?;

    // Collect named tensors in deterministic order (is_norm_for_gemma flag)
    let mut entries: Vec<(String, Vec<usize>, Vec<f32>)> = Vec::new();
    let norm_export = |data: &[f32]| -> Vec<f32> {
        if add_one {
            data.iter().map(|&w| w - 1.0).collect()
        } else {
            data.to_vec()
        }
    };

    entries.push((
        "model.embed_tokens.weight".into(),
        model.tok_embeddings.shape.clone(),
        model.tok_embeddings.data.clone(),
    ));
    for (i, l) in model.layers.iter().enumerate() {
        let p = format!("model.layers.{i}");
        entries.push((format!("{p}.input_layernorm.weight"), l.attn_norm.shape.clone(), norm_export(&l.attn_norm.data)));
        entries.push((format!("{p}.self_attn.q_proj.weight"), l.wq.shape.clone(), l.wq.data.clone()));
        entries.push((format!("{p}.self_attn.k_proj.weight"), l.wk.shape.clone(), l.wk.data.clone()));
        entries.push((format!("{p}.self_attn.v_proj.weight"), l.wv.shape.clone(), l.wv.data.clone()));
        entries.push((format!("{p}.self_attn.o_proj.weight"), l.wo.shape.clone(), l.wo.data.clone()));
        if let Some(bq) = &l.bq {
            entries.push((format!("{p}.self_attn.q_proj.bias"), bq.shape.clone(), bq.data.clone()));
        }
        if let Some(bk) = &l.bk {
            entries.push((format!("{p}.self_attn.k_proj.bias"), bk.shape.clone(), bk.data.clone()));
        }
        if let Some(bv) = &l.bv {
            entries.push((format!("{p}.self_attn.v_proj.bias"), bv.shape.clone(), bv.data.clone()));
        }
        if let Some(qn) = &l.q_norm {
            entries.push((format!("{p}.self_attn.q_norm.weight"), qn.shape.clone(), norm_export(&qn.data)));
        }
        if let Some(kn) = &l.k_norm {
            entries.push((format!("{p}.self_attn.k_norm.weight"), kn.shape.clone(), norm_export(&kn.data)));
        }
        if let Some(pan) = &l.post_attn_norm {
            entries.push((format!("{p}.post_attention_layernorm.weight"), pan.shape.clone(), norm_export(&pan.data)));
            entries.push((format!("{p}.pre_feedforward_layernorm.weight"), l.ffn_norm.shape.clone(), norm_export(&l.ffn_norm.data)));
        } else {
            entries.push((format!("{p}.post_attention_layernorm.weight"), l.ffn_norm.shape.clone(), norm_export(&l.ffn_norm.data)));
        }
        entries.push((format!("{p}.mlp.gate_proj.weight"), l.w_gate.shape.clone(), l.w_gate.data.clone()));
        entries.push((format!("{p}.mlp.up_proj.weight"), l.w_up.shape.clone(), l.w_up.data.clone()));
        entries.push((format!("{p}.mlp.down_proj.weight"), l.w_down.shape.clone(), l.w_down.data.clone()));
        if let Some(pfn) = &l.post_ffn_norm {
            entries.push((format!("{p}.post_feedforward_layernorm.weight"), pfn.shape.clone(), norm_export(&pfn.data)));
        }
    }
    entries.push(("model.norm.weight".into(), model.norm.shape.clone(), norm_export(&model.norm.data)));
    if let Some(head) = &model.lm_head {
        entries.push(("lm_head.weight".into(), head.shape.clone(), head.data.clone()));
    }

    let elem_bytes = if use_bf16 { 2usize } else { 4usize };
    let dtype_str = if use_bf16 { "BF16" } else { "F32" };
    let mut header = String::from("{\"__metadata__\":{\"format\":\"pt\"}");
    let mut offset = 0usize;
    for (name, shape, data) in &entries {
        let len_bytes = data.len() * elem_bytes;
        let shape_str = shape
            .iter()
            .map(|d| d.to_string())
            .collect::<Vec<_>>()
            .join(",");
        header.push_str(&format!(
            ",\"{name}\":{{\"dtype\":\"{dtype_str}\",\"shape\":[{shape_str}],\"data_offsets\":[{offset},{}]}}",
            offset + len_bytes
        ));
        offset += len_bytes;
    }
    header.push('}');
    // Pad header to 8-byte alignment per safetensors spec
    while header.len() % 8 != 0 {
        header.push(' ');
    }

    let st_file = File::create(dir.join("model.safetensors")).map_err(|e| e.to_string())?;
    let mut w = BufWriter::new(st_file);
    let hdr_len = header.len() as u64;
    w.write_all(&hdr_len.to_le_bytes()).map_err(|e| e.to_string())?;
    w.write_all(header.as_bytes()).map_err(|e| e.to_string())?;

    for (_, _, data) in &entries {
        if use_bf16 {
            let mut buf = Vec::with_capacity(data.len() * 2);
            for &v in data {
                buf.extend_from_slice(&f32_to_bf16_bits(v).to_le_bytes());
            }
            w.write_all(&buf).map_err(|e| e.to_string())?;
        } else {
            let bytes = unsafe {
                std::slice::from_raw_parts(data.as_ptr() as *const u8, data.len() * 4)
            };
            w.write_all(bytes).map_err(|e| e.to_string())?;
        }
    }
    w.flush().map_err(|e| e.to_string())?;
    Ok(())
}
