//! Native HuggingFace `.safetensors` + `config.json` loader (F32, BF16, F16).
//! Maps Llama / Qwen2 / Qwen2.5 / SmolLM2 architectures into `helium_core::Transformer`.

use crate::config::ModelConfig;
use crate::json::{parse_json, JsonValue};
use crate::model::Transformer;
use std::collections::HashMap;
use std::fs::{self, File};
use std::io::{Read, Seek, SeekFrom};
use std::path::Path;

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
            let mut out = vec![0.0f32; numel];
            unsafe {
                std::ptr::copy_nonoverlapping(raw.as_ptr(), out.as_mut_ptr() as *mut u8, byte_len);
            }
            Ok(out)
        }
        "BF16" => {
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

pub fn load_hf_config(config_json_path: &Path) -> Result<ModelConfig, String> {
    let text = fs::read_to_string(config_json_path).map_err(|e| e.to_string())?;
    let root = parse_json(&text)?;
    let vocab_size = root.get("vocab_size").and_then(JsonValue::as_usize).ok_or("Missing vocab_size")?;
    let dim = root.get("hidden_size").and_then(JsonValue::as_usize).ok_or("Missing hidden_size")?;
    let hidden_dim = root.get("intermediate_size").and_then(JsonValue::as_usize).ok_or("Missing intermediate_size")?;
    let n_layers = root.get("num_hidden_layers").and_then(JsonValue::as_usize).ok_or("Missing num_hidden_layers")?;
    let n_heads = root.get("num_attention_heads").and_then(JsonValue::as_usize).ok_or("Missing num_attention_heads")?;
    let n_kv_heads = root.get("num_key_value_heads").and_then(JsonValue::as_usize).unwrap_or(n_heads);
    let head_dim = root.get("head_dim").and_then(JsonValue::as_usize).unwrap_or(dim / n_heads);
    let max_seq_len = root.get("max_position_embeddings").and_then(JsonValue::as_usize).unwrap_or(4096).min(8192);
    let rope_theta = root.get("rope_theta").and_then(JsonValue::as_f64).unwrap_or(10_000.0) as f32;
    let rms_norm_eps = root.get("rms_norm_eps").and_then(JsonValue::as_f64).unwrap_or(1e-5) as f32;
    let tie_word_embeddings = root.get("tie_word_embeddings").and_then(JsonValue::as_bool).unwrap_or(false);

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
        rms_norm_eps,
        qk_norm: false,
        tie_word_embeddings,
        n_experts: 1,
        n_experts_per_tok: 1,
    })
}

/// Load a HuggingFace `model.safetensors` into a `Transformer`.
pub fn load_safetensors(
    safetensors_path: &Path,
    mut config: ModelConfig,
) -> Result<Transformer, String> {
    let mut file = File::open(safetensors_path).map_err(|e| e.to_string())?;
    let (data_base, metas) = parse_safetensors_header(&mut file)?;

    // Auto-detect QK-Norm and tied embeddings from tensor presence
    if metas.contains_key("model.layers.0.self_attn.q_norm.weight") {
        config.qk_norm = true;
    }
    if !metas.contains_key("lm_head.weight") {
        config.tie_word_embeddings = true;
    }

    let mut model = Transformer::new(config.clone(), 42)?;

    if let Some(m) = metas.get("model.embed_tokens.weight") {
        model.tok_embeddings.data = read_tensor_f32(&mut file, data_base, m)?;
    }
    if let Some(m) = metas.get("model.norm.weight") {
        model.norm.data = read_tensor_f32(&mut file, data_base, m)?;
    }
    if let (Some(head), Some(m)) = (&mut model.lm_head, metas.get("lm_head.weight")) {
        head.data = read_tensor_f32(&mut file, data_base, m)?;
    }

    for (i, l) in model.layers.iter_mut().enumerate() {
        let p = format!("model.layers.{i}");
        if let Some(m) = metas.get(&format!("{p}.input_layernorm.weight")) {
            l.attn_norm.data = read_tensor_f32(&mut file, data_base, m)?;
        }
        if let Some(m) = metas.get(&format!("{p}.self_attn.q_proj.weight")) {
            l.wq.data = read_tensor_f32(&mut file, data_base, m)?;
        }
        if let Some(m) = metas.get(&format!("{p}.self_attn.k_proj.weight")) {
            l.wk.data = read_tensor_f32(&mut file, data_base, m)?;
        }
        if let Some(m) = metas.get(&format!("{p}.self_attn.v_proj.weight")) {
            l.wv.data = read_tensor_f32(&mut file, data_base, m)?;
        }
        if let Some(m) = metas.get(&format!("{p}.self_attn.o_proj.weight")) {
            l.wo.data = read_tensor_f32(&mut file, data_base, m)?;
        }
        if let Some(m) = metas.get(&format!("{p}.self_attn.q_proj.bias")) {
            let data = read_tensor_f32(&mut file, data_base, m)?;
            l.bq = Some(crate::tensor::Tensor { shape: m.shape.clone(), data });
        }
        if let Some(m) = metas.get(&format!("{p}.self_attn.k_proj.bias")) {
            let data = read_tensor_f32(&mut file, data_base, m)?;
            l.bk = Some(crate::tensor::Tensor { shape: m.shape.clone(), data });
        }
        if let Some(m) = metas.get(&format!("{p}.self_attn.v_proj.bias")) {
            let data = read_tensor_f32(&mut file, data_base, m)?;
            l.bv = Some(crate::tensor::Tensor { shape: m.shape.clone(), data });
        }
        if let (Some(qn), Some(m)) = (&mut l.q_norm, metas.get(&format!("{p}.self_attn.q_norm.weight"))) {
            qn.data = read_tensor_f32(&mut file, data_base, m)?;
        }
        if let (Some(kn), Some(m)) = (&mut l.k_norm, metas.get(&format!("{p}.self_attn.k_norm.weight"))) {
            kn.data = read_tensor_f32(&mut file, data_base, m)?;
        }
        if let Some(m) = metas.get(&format!("{p}.post_attention_layernorm.weight")) {
            l.ffn_norm.data = read_tensor_f32(&mut file, data_base, m)?;
        }
        if let Some(m) = metas.get(&format!("{p}.mlp.gate_proj.weight")) {
            l.w_gate.data = read_tensor_f32(&mut file, data_base, m)?;
        }
        if let Some(m) = metas.get(&format!("{p}.mlp.up_proj.weight")) {
            l.w_up.data = read_tensor_f32(&mut file, data_base, m)?;
        }
        if let Some(m) = metas.get(&format!("{p}.mlp.down_proj.weight")) {
            l.w_down.data = read_tensor_f32(&mut file, data_base, m)?;
        }
    }

    Ok(model)
}
