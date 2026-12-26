//! Quantized GPU-resident single-device & multi-GPU GPipe runtime + `.hsfq` converter for Gemma 1 / 2 / 3 / 4.
//!
//! Supports NF4, Blackwell MXFP4, BF16, and F32 frozen weights with QLoRA SFT, DPO, GRPO, O(1) GPU KV cache,
//! LRU prefix KV-cache reuse, multi-LoRA hot-swapping, and streaming HF -> `.hsfq` conversion.

use crate::convert::{Fetcher, StreamOpts, StreamReport};
use crate::deepseek_gpu::{
    dlogits_from_dlogp, dpo_pair_loss, logprobs_from_logits, mean_pool_l2_normalize, ranges_from_split,
    read_hsfq_linear, DeepSeekDpoStats, DeepSeekGrpoSample, DeepSeekGrpoStats, DeepSeekPrefixCacheStats,
    DevLinear, DevScratch,
};
use crate::gemma::{
    apply_softcap_inplace, detect_gemma_tensor_prefix, gemma4_route_bwd_cpu, gemma4_route_with_probs_cpu,
    gemma_adam_update_layers, gemma_lora_layers_numel, gemma_lora_layers_zeros_like, load_gemma_lora_file,
    save_gemma_lora_file, softcap_bwd, GemmaAdamState, GemmaConfig, GemmaKvCache, GemmaLayer, GemmaLoraLayer,
    GemmaLoraSet, GemmaModel, KvShareMode,
};
use crate::gpu::backend::{download, upload, BResult, Backend, DPtr};
use crate::gpu::SpeculativeStats;
use crate::lora::LoraAdapter;
use crate::model::cross_entropy;
use crate::mxfp4::{MxFp4Tensor, MXFP4_BLOCK};
use crate::nf4::{Nf4Tensor, NF4_BLOCK};
use crate::st::{bf16_to_f32, f32_to_bf16, Dtype, StCollection, StFile, StWriter};
use crate::weights::LinearFormat;
use helium_core::{Rng, SamplerConfig};
use std::collections::{BTreeMap, HashMap, VecDeque};
use std::ops::Range;
use std::path::Path;
use std::time::Instant;

/// Safetensors metadata format string for Gemma 1/2/3/4 `.hsfq` checkpoints.
pub const HSFQ_GEMMA_FORMAT: &str = "helium-gemma-hsfq";

const DEFAULT_PREFIX_CACHE_ENTRIES: usize = 32;
const DEFAULT_PREFIX_CACHE_MB: usize = 256;

/// Fast header-only check: returns `true` if `path` is a Gemma `.hsfq` file.
pub fn detect_gemma_hsfq(path: &Path) -> bool {
    let Ok(f) = StFile::open(path) else {
        return false;
    };
    f.metadata.get("format").map(|s| s.as_str()) == Some(HSFQ_GEMMA_FORMAT)
}

/// Fast header-only check returning `(model_type, GemmaConfig)` if `path` is a Gemma `.hsfq` file.
pub fn inspect_gemma_hsfq_config(path: &Path) -> Result<GemmaConfig, String> {
    let f = StFile::open(path)?;
    if f.metadata.get("format").map(|s| s.as_str()) != Some(HSFQ_GEMMA_FORMAT) {
        return Err(format!("{}: not a Gemma hsfq file", path.display()));
    }
    let json = f.metadata.get("config_json").ok_or("gemma hsfq: missing config_json")?;
    GemmaConfig::from_json_str(json)
}

/// Inspect a Gemma `.hsfq` checkpoint: `(config, linear_format, num_tensors, file_bytes)`.
pub fn inspect_gemma_hsfq_info(path: &Path) -> Result<(GemmaConfig, LinearFormat, usize, u64), String> {
    let f = StFile::open(path)?;
    if f.metadata.get("format").map(String::as_str) != Some(HSFQ_GEMMA_FORMAT) {
        return Err(format!("{}: not a Gemma .hsfq file", path.display()));
    }
    let json = f.metadata.get("config_json").ok_or("gemma hsfq: missing config_json")?;
    let cfg = GemmaConfig::from_json_str(json)?;
    let fmt = f
        .metadata
        .get("linear_format")
        .and_then(|s| LinearFormat::parse(s).ok())
        .unwrap_or(LinearFormat::Nf4);
    let n_tensors = f.tensors.len();
    let file_bytes = std::fs::metadata(path).map(|m| m.len()).unwrap_or(0);
    Ok((cfg, fmt, n_tensors, file_bytes))
}

// ================================================================================================
// .hsfq Conversion (local HF dir & streaming remote Fetcher)
// ================================================================================================

enum EncodedTensor {
    F32(Vec<f32>),
    Bf16(Vec<u16>),
    Nf4(Vec<u8>, Vec<f32>),
    MxFp4(Vec<u8>, Vec<u8>),
}

fn encode_linear(w: &[f32], out: usize, inp: usize, fmt: LinearFormat) -> Result<EncodedTensor, String> {
    match fmt {
        LinearFormat::Nf4 if inp > 0 && inp % NF4_BLOCK == 0 && out % NF4_BLOCK == 0 => {
            let q = Nf4Tensor::quantize(w, out, inp)?;
            Ok(EncodedTensor::Nf4(q.codes, q.absmax))
        }
        LinearFormat::MxFp4 if inp > 0 && inp % MXFP4_BLOCK == 0 && out % MXFP4_BLOCK == 0 => {
            let q = MxFp4Tensor::quantize(w, out, inp)?;
            Ok(EncodedTensor::MxFp4(q.codes, q.scales))
        }
        LinearFormat::Nf4 | LinearFormat::MxFp4 | LinearFormat::Bf16 => {
            Ok(EncodedTensor::Bf16(w.iter().map(|&x| f32_to_bf16(x)).collect()))
        }
        LinearFormat::F32 => Ok(EncodedTensor::F32(w.to_vec())),
    }
}

fn push_linear_plan(plan: &mut Vec<(String, Dtype, Vec<usize>)>, name: &str, out: usize, inp: usize, fmt: LinearFormat) {
    match fmt {
        LinearFormat::Nf4 if inp > 0 && inp % NF4_BLOCK == 0 && out % NF4_BLOCK == 0 => {
            plan.push((format!("{name}.nf4"), Dtype::U8, vec![out, inp / 2]));
            plan.push((format!("{name}.absmax"), Dtype::F32, vec![out, inp / NF4_BLOCK]));
        }
        LinearFormat::MxFp4 if inp > 0 && inp % MXFP4_BLOCK == 0 && out % MXFP4_BLOCK == 0 => {
            plan.push((format!("{name}.mxfp4"), Dtype::U8, vec![out, inp / 2]));
            plan.push((format!("{name}.e8m0"), Dtype::U8, vec![out, inp / MXFP4_BLOCK]));
        }
        LinearFormat::Nf4 | LinearFormat::MxFp4 | LinearFormat::Bf16 => {
            plan.push((name.to_string(), Dtype::BF16, vec![out, inp]));
        }
        LinearFormat::F32 => {
            plan.push((name.to_string(), Dtype::F32, vec![out, inp]));
        }
    }
}

fn write_encoded(w: &mut StWriter, name: &str, enc: EncodedTensor) -> Result<(), String> {
    match enc {
        EncodedTensor::F32(v) => w.write_f32(name, &v),
        EncodedTensor::Bf16(v) => w.write_u16(name, &v),
        EncodedTensor::Nf4(codes, absmax) => {
            w.write(&format!("{name}.nf4"), &codes)?;
            w.write_f32(&format!("{name}.absmax"), &absmax)
        }
        EncodedTensor::MxFp4(codes, scales) => {
            w.write(&format!("{name}.mxfp4"), &codes)?;
            w.write(&format!("{name}.e8m0"), &scales)
        }
    }
}

fn gemma_hsfq_plan(cfg: &GemmaConfig, fmt: LinearFormat, has_separate_lm_head: bool) -> Vec<(String, Dtype, Vec<usize>)> {
    let mut plan = Vec::new();
    let h = cfg.hidden_size;
    let nh = cfg.num_attention_heads;
    let modes = cfg.kv_sharing_modes();
    let emb_dt = if fmt == LinearFormat::F32 { Dtype::F32 } else { Dtype::BF16 };
    plan.push(("model.embed_tokens.weight".into(), emb_dt, vec![cfg.vocab_size, h]));
    if cfg.hidden_size_per_layer_input > 0 {
        let pd = cfg.hidden_size_per_layer_input;
        let lpd = cfg.num_hidden_layers * pd;
        plan.push(("model.embed_tokens_per_layer.weight".into(), emb_dt, vec![cfg.vocab_size_per_layer_input, lpd]));
        push_linear_plan(&mut plan, "model.per_layer_model_projection.weight", lpd, h, fmt);
        plan.push(("model.per_layer_projection_norm.weight".into(), Dtype::F32, vec![pd]));
    }
    for li in 0..cfg.num_hidden_layers {
        let lp = format!("model.layers.{li}");
        let hd = cfg.layer_head_dim(li);
        let nkv = cfg.layer_n_kv_heads(li);
        let is_reuse = modes[li] == KvShareMode::Reuse;
        let k_eq_v = cfg.layer_k_eq_v(li);
        let inter = cfg.layer_intermediate_size(li);
        plan.push((format!("{lp}.input_layernorm.weight"), Dtype::F32, vec![h]));
        plan.push((format!("{lp}.post_attention_layernorm.weight"), Dtype::F32, vec![h]));
        if cfg.has_post_norms {
            plan.push((format!("{lp}.pre_feedforward_layernorm.weight"), Dtype::F32, vec![h]));
            plan.push((format!("{lp}.post_feedforward_layernorm.weight"), Dtype::F32, vec![h]));
        }
        push_linear_plan(&mut plan, &format!("{lp}.self_attn.q_proj.weight"), nh * hd, h, fmt);
        if !is_reuse {
            push_linear_plan(&mut plan, &format!("{lp}.self_attn.k_proj.weight"), nkv * hd, h, fmt);
            if !k_eq_v {
                push_linear_plan(&mut plan, &format!("{lp}.self_attn.v_proj.weight"), nkv * hd, h, fmt);
            }
        }
        push_linear_plan(&mut plan, &format!("{lp}.self_attn.o_proj.weight"), h, nh * hd, fmt);
        if cfg.has_qk_norm {
            plan.push((format!("{lp}.self_attn.q_norm.weight"), Dtype::F32, vec![hd]));
            if !is_reuse {
                plan.push((format!("{lp}.self_attn.k_norm.weight"), Dtype::F32, vec![hd]));
            }
        }
        push_linear_plan(&mut plan, &format!("{lp}.mlp.gate_proj.weight"), inter, h, fmt);
        push_linear_plan(&mut plan, &format!("{lp}.mlp.up_proj.weight"), inter, h, fmt);
        push_linear_plan(&mut plan, &format!("{lp}.mlp.down_proj.weight"), h, inter, fmt);
        if cfg.enable_moe_block {
            let ne = cfg.num_experts;
            let ei = cfg.moe_intermediate_size;
            plan.push((format!("{lp}.router.proj.weight"), Dtype::F32, vec![ne, h]));
            plan.push((format!("{lp}.router.scale"), Dtype::F32, vec![h]));
            plan.push((format!("{lp}.router.per_expert_scale"), Dtype::F32, vec![ne]));
            plan.push((format!("{lp}.pre_feedforward_layernorm_2.weight"), Dtype::F32, vec![h]));
            plan.push((format!("{lp}.post_feedforward_layernorm_1.weight"), Dtype::F32, vec![h]));
            plan.push((format!("{lp}.post_feedforward_layernorm_2.weight"), Dtype::F32, vec![h]));
            for e in 0..ne {
                push_linear_plan(&mut plan, &format!("{lp}.experts.{e}.gate_proj.weight"), ei, h, fmt);
                push_linear_plan(&mut plan, &format!("{lp}.experts.{e}.up_proj.weight"), ei, h, fmt);
                push_linear_plan(&mut plan, &format!("{lp}.experts.{e}.down_proj.weight"), h, ei, fmt);
            }
        }
        if cfg.hidden_size_per_layer_input > 0 {
            let pd = cfg.hidden_size_per_layer_input;
            push_linear_plan(&mut plan, &format!("{lp}.per_layer_input_gate.weight"), pd, h, fmt);
            push_linear_plan(&mut plan, &format!("{lp}.per_layer_projection.weight"), h, pd, fmt);
            plan.push((format!("{lp}.post_per_layer_input_norm.weight"), Dtype::F32, vec![h]));
        }
        if cfg.has_layer_scalar {
            plan.push((format!("{lp}.layer_scalar"), Dtype::F32, vec![1]));
        }
    }
    plan.push(("model.norm.weight".into(), Dtype::F32, vec![h]));
    if has_separate_lm_head {
        plan.push(("lm_head.weight".into(), emb_dt, vec![cfg.vocab_size, h]));
    }
    plan
}

/// Convert a local Gemma 1/2/3/4 HuggingFace directory to a single `.hsfq` file (NF4, MXFP4, BF16, or F32).
pub fn convert_gemma_hf_to_hsfq(model_dir: &Path, out_path: &Path, fmt: LinearFormat) -> Result<u64, String> {
    let cfg = GemmaConfig::from_file(&model_dir.join("config.json"))?;
    let col = StCollection::open_dir(model_dir)?;
    let pfx = detect_gemma_tensor_prefix(|name| col.has(name));
    let lm_head_src = ["lm_head.weight", "language_model.lm_head.weight"]
        .iter()
        .copied()
        .find(|&n| col.has(n));
    let has_lm = lm_head_src.is_some() && !cfg.tie_word_embeddings;

    let plan = gemma_hsfq_plan(&cfg, fmt, has_lm);
    let mut meta = BTreeMap::new();
    meta.insert("format".into(), HSFQ_GEMMA_FORMAT.into());
    meta.insert("version".into(), "1".into());
    meta.insert("model_type".into(), cfg.model_type.clone());
    meta.insert("linear_format".into(), fmt.name().into());
    meta.insert("config_json".into(), cfg.raw_json.clone());

    if let Some(p) = out_path.parent() {
        std::fs::create_dir_all(p).map_err(|e| format!("mkdir {}: {e}", p.display()))?;
    }
    let mut w = StWriter::create(out_path, plan, &meta)?;

    let read_f32 = |name: &str| -> Result<Vec<f32>, String> { col.file_of(name)?.read_f32(name) };
    let write_emb = |w: &mut StWriter, dst: &str, data: &[f32]| -> Result<(), String> {
        if fmt == LinearFormat::F32 {
            w.write_f32(dst, data)
        } else {
            let u16s: Vec<u16> = data.iter().map(|&x| f32_to_bf16(x)).collect();
            w.write_u16(dst, &u16s)
        }
    };
    let write_lin = |w: &mut StWriter, src: &str, dst: &str, out: usize, inp: usize| -> Result<(), String> {
        let data = col.read_f32_linear(src, out, inp)?;
        write_encoded(w, dst, encode_linear(&data, out, inp, fmt)?)
    };

    let h = cfg.hidden_size;
    let nh = cfg.num_attention_heads;
    let modes = cfg.kv_sharing_modes();

    write_emb(&mut w, "model.embed_tokens.weight", &read_f32(&format!("{pfx}embed_tokens.weight"))?)?;
    if cfg.hidden_size_per_layer_input > 0 {
        let pd = cfg.hidden_size_per_layer_input;
        let lpd = cfg.num_hidden_layers * pd;
        write_emb(&mut w, "model.embed_tokens_per_layer.weight", &read_f32(&format!("{pfx}embed_tokens_per_layer.weight"))?)?;
        write_lin(&mut w, &format!("{pfx}per_layer_model_projection.weight"), "model.per_layer_model_projection.weight", lpd, h)?;
        w.write_f32("model.per_layer_projection_norm.weight", &read_f32(&format!("{pfx}per_layer_projection_norm.weight"))?)?;
    }

    for li in 0..cfg.num_hidden_layers {
        let sp = format!("{pfx}layers.{li}");
        let dp = format!("model.layers.{li}");
        let hd = cfg.layer_head_dim(li);
        let nkv = cfg.layer_n_kv_heads(li);
        let is_reuse = modes[li] == KvShareMode::Reuse;
        let k_eq_v = cfg.layer_k_eq_v(li);
        let inter = cfg.layer_intermediate_size(li);

        w.write_f32(&format!("{dp}.input_layernorm.weight"), &read_f32(&format!("{sp}.input_layernorm.weight"))?)?;
        w.write_f32(&format!("{dp}.post_attention_layernorm.weight"), &read_f32(&format!("{sp}.post_attention_layernorm.weight"))?)?;
        if cfg.has_post_norms {
            w.write_f32(&format!("{dp}.pre_feedforward_layernorm.weight"), &read_f32(&format!("{sp}.pre_feedforward_layernorm.weight"))?)?;
            w.write_f32(&format!("{dp}.post_feedforward_layernorm.weight"), &read_f32(&format!("{sp}.post_feedforward_layernorm.weight"))?)?;
        }
        write_lin(&mut w, &format!("{sp}.self_attn.q_proj.weight"), &format!("{dp}.self_attn.q_proj.weight"), nh * hd, h)?;
        if !is_reuse {
            write_lin(&mut w, &format!("{sp}.self_attn.k_proj.weight"), &format!("{dp}.self_attn.k_proj.weight"), nkv * hd, h)?;
            if !k_eq_v {
                write_lin(&mut w, &format!("{sp}.self_attn.v_proj.weight"), &format!("{dp}.self_attn.v_proj.weight"), nkv * hd, h)?;
            }
        }
        write_lin(&mut w, &format!("{sp}.self_attn.o_proj.weight"), &format!("{dp}.self_attn.o_proj.weight"), h, nh * hd)?;
        if cfg.has_qk_norm {
            w.write_f32(&format!("{dp}.self_attn.q_norm.weight"), &read_f32(&format!("{sp}.self_attn.q_norm.weight"))?)?;
            if !is_reuse {
                w.write_f32(&format!("{dp}.self_attn.k_norm.weight"), &read_f32(&format!("{sp}.self_attn.k_norm.weight"))?)?;
            }
        }
        write_lin(&mut w, &format!("{sp}.mlp.gate_proj.weight"), &format!("{dp}.mlp.gate_proj.weight"), inter, h)?;
        write_lin(&mut w, &format!("{sp}.mlp.up_proj.weight"), &format!("{dp}.mlp.up_proj.weight"), inter, h)?;
        write_lin(&mut w, &format!("{sp}.mlp.down_proj.weight"), &format!("{dp}.mlp.down_proj.weight"), h, inter)?;

        if cfg.enable_moe_block {
            let ne = cfg.num_experts;
            let ei = cfg.moe_intermediate_size;
            w.write_f32(&format!("{dp}.router.proj.weight"), &read_f32(&format!("{sp}.router.proj.weight"))?)?;
            w.write_f32(&format!("{dp}.router.scale"), &read_f32(&format!("{sp}.router.scale"))?)?;
            w.write_f32(&format!("{dp}.router.per_expert_scale"), &read_f32(&format!("{sp}.router.per_expert_scale"))?)?;
            w.write_f32(&format!("{dp}.pre_feedforward_layernorm_2.weight"), &read_f32(&format!("{sp}.pre_feedforward_layernorm_2.weight"))?)?;
            w.write_f32(&format!("{dp}.post_feedforward_layernorm_1.weight"), &read_f32(&format!("{sp}.post_feedforward_layernorm_1.weight"))?)?;
            w.write_f32(&format!("{dp}.post_feedforward_layernorm_2.weight"), &read_f32(&format!("{sp}.post_feedforward_layernorm_2.weight"))?)?;
            let fused_gu = format!("{sp}.experts.gate_up_proj");
            let fused_dn = format!("{sp}.experts.down_proj");
            if col.has(&fused_gu) && col.has(&fused_dn) {
                let gu_all = read_f32(&fused_gu)?;
                let dn_all = read_f32(&fused_dn)?;
                for e in 0..ne {
                    let gu_b = e * 2 * ei * h;
                    let g_slice = &gu_all[gu_b..gu_b + ei * h];
                    let u_slice = &gu_all[gu_b + ei * h..gu_b + 2 * ei * h];
                    let dn_b = e * h * ei;
                    let d_slice = &dn_all[dn_b..dn_b + h * ei];
                    write_encoded(&mut w, &format!("{dp}.experts.{e}.gate_proj.weight"), encode_linear(g_slice, ei, h, fmt)?)?;
                    write_encoded(&mut w, &format!("{dp}.experts.{e}.up_proj.weight"), encode_linear(u_slice, ei, h, fmt)?)?;
                    write_encoded(&mut w, &format!("{dp}.experts.{e}.down_proj.weight"), encode_linear(d_slice, h, ei, fmt)?)?;
                }
            } else {
                for e in 0..ne {
                    write_lin(&mut w, &format!("{sp}.experts.{e}.gate_proj.weight"), &format!("{dp}.experts.{e}.gate_proj.weight"), ei, h)?;
                    write_lin(&mut w, &format!("{sp}.experts.{e}.up_proj.weight"), &format!("{dp}.experts.{e}.up_proj.weight"), ei, h)?;
                    write_lin(&mut w, &format!("{sp}.experts.{e}.down_proj.weight"), &format!("{dp}.experts.{e}.down_proj.weight"), h, ei)?;
                }
            }
        }
        if cfg.hidden_size_per_layer_input > 0 {
            let pd = cfg.hidden_size_per_layer_input;
            write_lin(&mut w, &format!("{sp}.per_layer_input_gate.weight"), &format!("{dp}.per_layer_input_gate.weight"), pd, h)?;
            write_lin(&mut w, &format!("{sp}.per_layer_projection.weight"), &format!("{dp}.per_layer_projection.weight"), h, pd)?;
            w.write_f32(&format!("{dp}.post_per_layer_input_norm.weight"), &read_f32(&format!("{sp}.post_per_layer_input_norm.weight"))?)?;
        }
        if cfg.has_layer_scalar {
            let sc = if col.has(&format!("{sp}.layer_scalar")) {
                read_f32(&format!("{sp}.layer_scalar"))?
            } else {
                vec![1.0f32]
            };
            w.write_f32(&format!("{dp}.layer_scalar"), &sc[..1])?;
        }
    }
    w.write_f32("model.norm.weight", &read_f32(&format!("{pfx}norm.weight"))?)?;
    if has_lm {
        write_emb(&mut w, "lm_head.weight", &read_f32(lm_head_src.unwrap())?)?;
    }
    w.finish()?;
    Ok(std::fs::metadata(out_path).map(|m| m.len()).unwrap_or(0))
}

/// Stream a remote HuggingFace Gemma 1/2/3/4 checkpoint directly to `.hsfq` via `Fetcher`,
/// downloading only shards needed by the text backbone (skipping vision/audio-only shards!) and deleting
/// consumed shards when `opts.delete_shards` is true.
pub fn convert_gemma_from_fetcher(
    cfg: &GemmaConfig,
    weight_map: &BTreeMap<String, String>,
    fetcher: &dyn Fetcher,
    download_dir: &Path,
    out_path: &Path,
    opts: &StreamOpts,
) -> Result<StreamReport, String> {
    let t0 = Instant::now();
    std::fs::create_dir_all(download_dir).map_err(|e| format!("mkdir {}: {e}", download_dir.display()))?;
    let pfx = detect_gemma_tensor_prefix(|name| weight_map.contains_key(name));
    // Collect unique shards actually referenced by text backbone tensors (ignore vision/audio towers!).
    let mut text_shards: Vec<String> = Vec::new();
    for (k, sh) in weight_map {
        let is_text = k.starts_with(pfx) || k == "lm_head.weight" || k == "language_model.lm_head.weight";
        let is_non_text = k.contains("vision_tower") || k.contains("audio_tower") || k.contains("embed_vision") || k.contains("embed_audio") || k.contains("multi_modal_projector");
        if is_text && !is_non_text && !text_shards.contains(sh) {
            text_shards.push(sh.clone());
        }
    }
    if text_shards.is_empty() {
        return Err("gemma streaming convert: no text backbone shards found in weight_map".into());
    }
    let mut wait_secs = 0.0f64;
    let mut peak_bytes = 0u64;
    let mut cur_bytes = 0u64;
    for (i, sh) in text_shards.iter().enumerate() {
        let dest = download_dir.join(sh);
        if !dest.is_file() {
            if opts.verbose {
                eprintln!("[gemma convert] fetching shard {}/{}: {sh}", i + 1, text_shards.len());
            }
            let tw = Instant::now();
            fetcher.fetch(sh, &dest)?;
            wait_secs += tw.elapsed().as_secs_f64();
        }
        if let Ok(md) = std::fs::metadata(&dest) {
            cur_bytes += md.len();
            peak_bytes = peak_bytes.max(cur_bytes);
        }
    }
    // Write config.json + minimal filtered index into download_dir so convert_gemma_hf_to_hsfq reads cleanly
    std::fs::write(download_dir.join("config.json"), &cfg.raw_json)
        .map_err(|e| format!("write config.json: {e}"))?;
    let bytes_written = convert_gemma_hf_to_hsfq(download_dir, out_path, opts.fmt)?;
    if opts.delete_shards {
        for sh in &text_shards {
            let _ = std::fs::remove_file(download_dir.join(sh));
        }
    }
    Ok(StreamReport {
        bytes_written,
        shards: text_shards.len(),
        peak_resident_shards: text_shards.len(),
        peak_resident_bytes: peak_bytes,
        secs: t0.elapsed().as_secs_f64(),
        wait_secs,
    })
}

// ================================================================================================
// GPU-resident Gemma layer structs, O(1) GPU KV cache, Prefix Cache, Multi-LoRA Registry
// ================================================================================================

struct DevGemmaMlp {
    gate_proj: DevLinear,
    up_proj: DevLinear,
    down_proj: DevLinear,
    inter: usize,
}

/// Contiguous packed MXFP4 storage across all `E` experts in one Gemma 4 MoE layer
/// (zero extra VRAM: `experts[e]` holds views into these 6 buffers, enabling 1-launch multi-expert decode!).
struct DevGemmaMoEPacked {
    gate_codes: DPtr,
    gate_scales: DPtr,
    up_codes: DPtr,
    up_scales: DPtr,
    down_codes: DPtr,
    down_scales: DPtr,
    inter: usize,
}

struct DevGemmaMoE {
    router_proj: Vec<f32>,      // [E, h] (host copy for exact router bwd)
    router_proj_dev: DevLinear, // [E, h] on device for zero-D2H inference routing
    router_scale: Vec<f32>,     // [h]
    d_router_scale_root: DPtr,  // [h] = router_scale * h^{-0.5} on device
    per_expert_scale: Vec<f32>, // [E]
    d_per_expert_scale: DPtr,   // [E] on device for zero-D2H GPU routing
    experts: Vec<DevGemmaMlp>,
    packed: Option<DevGemmaMoEPacked>,
    d_pre_ffn_ln_2: DPtr,
    d_post_ffn_ln_1: DPtr,
    d_post_ffn_ln_2: DPtr,
}

struct DevGemmaPleLayer {
    input_gate: DevLinear,
    projection: DevLinear,
    d_post_norm: DPtr,
}

struct DevGemmaPleModel {
    /// Stored as compact BF16 on host (`[vocab_ple, L * pd]`) to save VRAM on E2B/E4B.
    embed_tokens_per_layer_bf16: Vec<u16>,
    per_layer_model_projection: DevLinear,
    d_per_layer_projection_norm: DPtr,
}

struct DevLoraMat {
    d_a: DPtr,
    d_b: DPtr,
    in_dim: usize,
    out_dim: usize,
    r: usize,
}

struct DevGemmaLoraLayer {
    q_proj: DevLoraMat,
    k_proj: Option<DevLoraMat>,
    v_proj: Option<DevLoraMat>,
    o_proj: DevLoraMat,
    gate_proj: Option<DevLoraMat>,
    up_proj: Option<DevLoraMat>,
    down_proj: Option<DevLoraMat>,
}

/// GPU-resident copy of a `GemmaLoraSet` packed into a single contiguous device buffer
/// so both eager prefill/verify and captured CUDA Graphs apply LoRA with zero PCIe uploads.
struct DevGemmaLoraSet {
    r: usize,
    has_mlp: bool,
    buf: DPtr,
    total_f32: usize,
    layers: Vec<DevGemmaLoraLayer>,
}

impl DevGemmaLoraSet {
    fn pack_host(set: &GemmaLoraSet) -> Vec<f32> {
        let mut flat = Vec::with_capacity(gemma_lora_layers_numel(&set.layers));
        let mut push_mat = |m: &LoraAdapter| {
            flat.extend_from_slice(&m.a);
            flat.extend_from_slice(&m.b);
        };
        for l in &set.layers {
            push_mat(&l.q_proj);
            if let Some(ref m) = l.k_proj { push_mat(m); }
            if let Some(ref m) = l.v_proj { push_mat(m); }
            push_mat(&l.o_proj);
            if let Some(ref m) = l.gate_proj { push_mat(m); }
            if let Some(ref m) = l.up_proj { push_mat(m); }
            if let Some(ref m) = l.down_proj { push_mat(m); }
        }
        flat
    }

    fn upload_from<B: Backend>(be: &B, set: &GemmaLoraSet) -> BResult<Self> {
        let flat = Self::pack_host(set);
        let total_f32 = flat.len();
        let buf = if total_f32 > 0 {
            let p = be.alloc(total_f32 * 4)?;
            upload(be, p, &flat)?;
            p
        } else {
            0
        };
        let mut off_bytes = 0u64;
        let mut make_mat = |m: &LoraAdapter| -> DevLoraMat {
            let d_a = buf + off_bytes;
            off_bytes += (m.a.len() * 4) as u64;
            let d_b = buf + off_bytes;
            off_bytes += (m.b.len() * 4) as u64;
            DevLoraMat { d_a, d_b, in_dim: m.in_dim, out_dim: m.out_dim, r: m.r }
        };
        let mut layers = Vec::with_capacity(set.layers.len());
        let mut has_mlp = false;
        for l in &set.layers {
            if l.gate_proj.is_some() || l.up_proj.is_some() || l.down_proj.is_some() {
                has_mlp = true;
            }
            layers.push(DevGemmaLoraLayer {
                q_proj: make_mat(&l.q_proj),
                k_proj: l.k_proj.as_ref().map(&mut make_mat),
                v_proj: l.v_proj.as_ref().map(&mut make_mat),
                o_proj: make_mat(&l.o_proj),
                gate_proj: l.gate_proj.as_ref().map(&mut make_mat),
                up_proj: l.up_proj.as_ref().map(&mut make_mat),
                down_proj: l.down_proj.as_ref().map(&mut make_mat),
            });
        }
        Ok(Self { r: set.r, has_mlp, buf, total_f32, layers })
    }

    fn matches_layout(&self, set: &GemmaLoraSet) -> bool {
        let set_has_mlp = set.layers.iter().any(|l| l.gate_proj.is_some() || l.up_proj.is_some() || l.down_proj.is_some());
        self.r == set.r
            && self.has_mlp == set_has_mlp
            && self.layers.len() == set.layers.len()
            && self.total_f32 == gemma_lora_layers_numel(&set.layers)
    }

    fn sync_in_place<B: Backend>(&self, be: &B, set: &GemmaLoraSet) -> BResult {
        if self.total_f32 > 0 && self.buf != 0 {
            let flat = Self::pack_host(set);
            upload(be, self.buf, &flat)?;
        }
        Ok(())
    }

    fn free_all<B: Backend>(&mut self, be: &B) {
        if self.buf != 0 {
            be.free(self.buf);
            self.buf = 0;
        }
        self.layers.clear();
        self.total_f32 = 0;
    }
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn apply_dev_lora<B: Backend>(
    be: &B,
    d_x: DPtr,
    d_y: DPtr,
    d_tmp: DPtr,
    m: usize,
    mat: Option<&DevLoraMat>,
    lscale: f32,
) -> BResult {
    if lscale != 0.0 {
        if let Some(lm) = mat {
            be.lora_fwd(d_x, lm.d_a, lm.d_b, d_tmp, d_y, m, lm.in_dim, lm.out_dim, lm.r, lscale)?;
        }
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn forward_linear_lora_dev<B: Backend>(
    lin: &DevLinear,
    be: &B,
    scratch: &mut DevScratch,
    dx: DPtr,
    dy: DPtr,
    m: usize,
    dev_mat: Option<&DevLoraMat>,
    host_mat: Option<&LoraAdapter>,
    lscale: f32,
) -> BResult {
    if lscale != 0.0 {
        if let Some(lm) = dev_mat {
            let bf16_sc = scratch.ensure_bf16(be, m * lin.in_dim.max(lin.out_dim) * 2)?;
            lin.forward_dev(be, bf16_sc, dx, dy, m)?;
            let d_tmp = scratch.slot(be, 62, m * lm.r.max(1) * 4)?;
            return be.lora_fwd(dx, lm.d_a, lm.d_b, d_tmp, dy, m, lm.in_dim, lm.out_dim, lm.r, lscale);
        }
    }
    lin.forward_lora_dev(be, scratch, dx, dy, m, if lscale != 0.0 { host_mat } else { None }, lscale)
}

struct DevGemmaLayer {
    d_input_ln: DPtr,
    d_post_attn_ln: DPtr,
    d_pre_ffn_ln: DPtr,
    d_post_ffn_ln: DPtr,
    q_proj: DevLinear,
    k_proj: Option<DevLinear>,
    v_proj: Option<DevLinear>,
    o_proj: DevLinear,
    d_q_norm: DPtr,
    d_k_norm: DPtr,
    mlp: DevGemmaMlp,
    moe: Option<DevGemmaMoE>,
    ple: Option<DevGemmaPleLayer>,
    layer_scalar: f32,
}

fn upload_f32_vec<B: Backend>(be: &B, v: &[f32], allocs: &mut Vec<DPtr>) -> BResult<DPtr> {
    let p = be.alloc(v.len() * 4)?;
    allocs.push(p);
    upload(be, p, v)?;
    Ok(p)
}

fn adj_norm_vec(mut v: Vec<f32>, add_one: bool) -> Vec<f32> {
    if add_one {
        for x in &mut v {
            *x += 1.0;
        }
    }
    v
}

fn load_hsfq_dev_lin<B: Backend>(
    be: &B,
    f: &StFile,
    name: &str,
    out: usize,
    inp: usize,
    allocs: &mut Vec<DPtr>,
) -> Result<DevLinear, String> {
    let lin = read_hsfq_linear(f, name, out, inp)?;
    DevLinear::upload(be, &lin, allocs)
}

/// Fast BF16 tensor load directly from `.hsfq` without expanding multi-GB tables to FP32.
fn read_bf16_u16_fast(f: &StFile, name: &str) -> Result<Vec<u16>, String> {
    let ti = f.info(name).ok_or_else(|| format!("tensor {name} not found"))?;
    if ti.dtype == Dtype::BF16 {
        let raw = f.read_bytes(name)?;
        let mut out = Vec::with_capacity(raw.len() / 2);
        for c in raw.chunks_exact(2) {
            out.push(u16::from_le_bytes([c[0], c[1]]));
        }
        Ok(out)
    } else {
        Ok(f.read_f32(name)?.iter().map(|&x| f32_to_bf16(x)).collect())
    }
}

/// Softmax + top-k + per-expert scaling from precomputed `[n_tok, n_experts]` router logits.
fn gemma4_topk_from_logits(
    logits: &[f32],
    per_expert_scale: &[f32],
    n_tok: usize,
    n_experts: usize,
    top_k: usize,
) -> (Vec<usize>, Vec<f32>) {
    let mut topk_idx = vec![0usize; n_tok * top_k];
    let mut topk_w = vec![0.0f32; n_tok * top_k];
    let mut probs = vec![0.0f32; n_experts];
    let mut pairs: Vec<(usize, f32)> = Vec::with_capacity(n_experts);
    for t in 0..n_tok {
        let row = &logits[t * n_experts..(t + 1) * n_experts];
        let mx = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let mut sum = 0.0f32;
        for e in 0..n_experts {
            let p = (row[e] - mx).exp();
            probs[e] = p;
            sum += p;
        }
        let inv = 1.0 / sum;
        pairs.clear();
        for e in 0..n_experts {
            pairs.push((e, probs[e] * inv));
        }
        pairs.sort_by(|a, b| b.1.total_cmp(&a.1));
        let top_sum: f32 = pairs[..top_k].iter().map(|p| p.1).sum::<f32>().max(1e-20);
        for k in 0..top_k {
            let (e, p) = pairs[k];
            topk_idx[t * top_k + k] = e;
            topk_w[t * top_k + k] = (p / top_sum) * per_expert_scale[e];
        }
    }
    (topk_idx, topk_w)
}

fn load_dev_gemma_layer_hsfq<B: Backend>(
    be: &B,
    f: &StFile,
    cfg: &GemmaConfig,
    li: usize,
    allocs: &mut Vec<DPtr>,
) -> Result<DevGemmaLayer, String> {
    let lp = format!("model.layers.{li}");
    let h = cfg.hidden_size;
    let nh = cfg.num_attention_heads;
    let hd = cfg.layer_head_dim(li);
    let nkv = cfg.layer_n_kv_heads(li);
    let modes = cfg.kv_sharing_modes();
    let is_reuse = modes[li] == KvShareMode::Reuse;
    let k_eq_v = cfg.layer_k_eq_v(li);
    let inter = cfg.layer_intermediate_size(li);
    let add1 = cfg.norm_add_one;

    let d_input_ln = upload_f32_vec(be, &adj_norm_vec(f.read_f32(&format!("{lp}.input_layernorm.weight"))?, add1), allocs)?;
    let d_post_attn_ln = upload_f32_vec(be, &adj_norm_vec(f.read_f32(&format!("{lp}.post_attention_layernorm.weight"))?, add1), allocs)?;
    let d_pre_ffn_ln = if cfg.has_post_norms {
        upload_f32_vec(be, &adj_norm_vec(f.read_f32(&format!("{lp}.pre_feedforward_layernorm.weight"))?, add1), allocs)?
    } else {
        0
    };
    let d_post_ffn_ln = if cfg.has_post_norms {
        upload_f32_vec(be, &adj_norm_vec(f.read_f32(&format!("{lp}.post_feedforward_layernorm.weight"))?, add1), allocs)?
    } else {
        0
    };
    let q_proj = load_hsfq_dev_lin(be, f, &format!("{lp}.self_attn.q_proj.weight"), nh * hd, h, allocs)?;
    let k_proj = if is_reuse { None } else { Some(load_hsfq_dev_lin(be, f, &format!("{lp}.self_attn.k_proj.weight"), nkv * hd, h, allocs)?) };
    let v_proj = if is_reuse || k_eq_v { None } else { Some(load_hsfq_dev_lin(be, f, &format!("{lp}.self_attn.v_proj.weight"), nkv * hd, h, allocs)?) };
    let o_proj = load_hsfq_dev_lin(be, f, &format!("{lp}.self_attn.o_proj.weight"), h, nh * hd, allocs)?;
    let d_q_norm = if cfg.has_qk_norm {
        upload_f32_vec(be, &adj_norm_vec(f.read_f32(&format!("{lp}.self_attn.q_norm.weight"))?, add1), allocs)?
    } else {
        0
    };
    let d_k_norm = if cfg.has_qk_norm && !is_reuse {
        upload_f32_vec(be, &adj_norm_vec(f.read_f32(&format!("{lp}.self_attn.k_norm.weight"))?, add1), allocs)?
    } else {
        0
    };
    let mlp = DevGemmaMlp {
        gate_proj: load_hsfq_dev_lin(be, f, &format!("{lp}.mlp.gate_proj.weight"), inter, h, allocs)?,
        up_proj: load_hsfq_dev_lin(be, f, &format!("{lp}.mlp.up_proj.weight"), inter, h, allocs)?,
        down_proj: load_hsfq_dev_lin(be, f, &format!("{lp}.mlp.down_proj.weight"), h, inter, allocs)?,
        inter,
    };
    let moe = if cfg.enable_moe_block {
        let ei = cfg.moe_intermediate_size;
        let router_proj = f.read_f32(&format!("{lp}.router.proj.weight"))?;
        let router_proj_dev = DevLinear::from_f32_dense(be, &router_proj, cfg.num_experts, h, !be.is_exact(), allocs)?;
        let router_scale = f.read_f32(&format!("{lp}.router.scale"))?;
        let root_size = (h as f32).powf(-0.5);
        let router_scale_root: Vec<f32> = router_scale.iter().map(|&x| x * root_size).collect();
        let d_router_scale_root = upload_f32_vec(be, &router_scale_root, allocs)?;
        let per_expert_scale = f.read_f32(&format!("{lp}.router.per_expert_scale"))?;
        let d_per_expert_scale = upload_f32_vec(be, &per_expert_scale, allocs)?;
        let d_pre_ffn_ln_2 = upload_f32_vec(be, &adj_norm_vec(f.read_f32(&format!("{lp}.pre_feedforward_layernorm_2.weight"))?, add1), allocs)?;
        let d_post_ffn_ln_1 = upload_f32_vec(be, &adj_norm_vec(f.read_f32(&format!("{lp}.post_feedforward_layernorm_1.weight"))?, add1), allocs)?;
        let d_post_ffn_ln_2 = upload_f32_vec(be, &adj_norm_vec(f.read_f32(&format!("{lp}.post_feedforward_layernorm_2.weight"))?, add1), allocs)?;
        let ne = cfg.num_experts;
        let can_pack_mxfp4 = ne > 0
            && h % MXFP4_BLOCK == 0
            && ei % MXFP4_BLOCK == 0
            && f.info(&format!("{lp}.experts.0.gate_proj.weight.mxfp4")).is_some()
            && f.info(&format!("{lp}.experts.0.up_proj.weight.mxfp4")).is_some()
            && f.info(&format!("{lp}.experts.0.down_proj.weight.mxfp4")).is_some();
        let (experts, packed) = if can_pack_mxfp4 {
            let gu_c_per = ei * (h / 2);
            let gu_s_per = ei * (h / MXFP4_BLOCK);
            let dn_c_per = h * (ei / 2);
            let dn_s_per = h * (ei / MXFP4_BLOCK);
            let mut gc_all = Vec::with_capacity(ne * gu_c_per);
            let mut gs_all = Vec::with_capacity(ne * gu_s_per);
            let mut uc_all = Vec::with_capacity(ne * gu_c_per);
            let mut us_all = Vec::with_capacity(ne * gu_s_per);
            let mut dc_all = Vec::with_capacity(ne * dn_c_per);
            let mut ds_all = Vec::with_capacity(ne * dn_s_per);
            for e in 0..ne {
                gc_all.extend_from_slice(&f.read_bytes(&format!("{lp}.experts.{e}.gate_proj.weight.mxfp4"))?);
                gs_all.extend_from_slice(&f.read_bytes(&format!("{lp}.experts.{e}.gate_proj.weight.e8m0"))?);
                uc_all.extend_from_slice(&f.read_bytes(&format!("{lp}.experts.{e}.up_proj.weight.mxfp4"))?);
                us_all.extend_from_slice(&f.read_bytes(&format!("{lp}.experts.{e}.up_proj.weight.e8m0"))?);
                dc_all.extend_from_slice(&f.read_bytes(&format!("{lp}.experts.{e}.down_proj.weight.mxfp4"))?);
                ds_all.extend_from_slice(&f.read_bytes(&format!("{lp}.experts.{e}.down_proj.weight.e8m0"))?);
            }
            let gate_codes = be.alloc(gc_all.len())?; allocs.push(gate_codes); be.h2d(gate_codes, &gc_all)?;
            let gate_scales = be.alloc(gs_all.len())?; allocs.push(gate_scales); be.h2d(gate_scales, &gs_all)?;
            let up_codes = be.alloc(uc_all.len())?; allocs.push(up_codes); be.h2d(up_codes, &uc_all)?;
            let up_scales = be.alloc(us_all.len())?; allocs.push(up_scales); be.h2d(up_scales, &us_all)?;
            let down_codes = be.alloc(dc_all.len())?; allocs.push(down_codes); be.h2d(down_codes, &dc_all)?;
            let down_scales = be.alloc(ds_all.len())?; allocs.push(down_scales); be.h2d(down_scales, &ds_all)?;
            let mut exs = Vec::with_capacity(ne);
            for e in 0..ne {
                exs.push(DevGemmaMlp {
                    gate_proj: DevLinear::from_mxfp4_view(
                        gate_codes + (e * gu_c_per) as u64,
                        gate_scales + (e * gu_s_per) as u64,
                        ei,
                        h,
                    ),
                    up_proj: DevLinear::from_mxfp4_view(
                        up_codes + (e * gu_c_per) as u64,
                        up_scales + (e * gu_s_per) as u64,
                        ei,
                        h,
                    ),
                    down_proj: DevLinear::from_mxfp4_view(
                        down_codes + (e * dn_c_per) as u64,
                        down_scales + (e * dn_s_per) as u64,
                        h,
                        ei,
                    ),
                    inter: ei,
                });
            }
            (
                exs,
                Some(DevGemmaMoEPacked {
                    gate_codes, gate_scales, up_codes, up_scales, down_codes, down_scales, inter: ei,
                }),
            )
        } else {
            let mut exs = Vec::with_capacity(ne);
            for e in 0..ne {
                exs.push(DevGemmaMlp {
                    gate_proj: load_hsfq_dev_lin(be, f, &format!("{lp}.experts.{e}.gate_proj.weight"), ei, h, allocs)?,
                    up_proj: load_hsfq_dev_lin(be, f, &format!("{lp}.experts.{e}.up_proj.weight"), ei, h, allocs)?,
                    down_proj: load_hsfq_dev_lin(be, f, &format!("{lp}.experts.{e}.down_proj.weight"), h, ei, allocs)?,
                    inter: ei,
                });
            }
            (exs, None)
        };
        Some(DevGemmaMoE {
            router_proj,
            router_proj_dev,
            router_scale,
            d_router_scale_root,
            per_expert_scale,
            d_per_expert_scale,
            experts,
            packed,
            d_pre_ffn_ln_2,
            d_post_ffn_ln_1,
            d_post_ffn_ln_2,
        })
    } else {
        None
    };
    let ple = if cfg.hidden_size_per_layer_input > 0 {
        let pd = cfg.hidden_size_per_layer_input;
        Some(DevGemmaPleLayer {
            input_gate: load_hsfq_dev_lin(be, f, &format!("{lp}.per_layer_input_gate.weight"), pd, h, allocs)?,
            projection: load_hsfq_dev_lin(be, f, &format!("{lp}.per_layer_projection.weight"), h, pd, allocs)?,
            d_post_norm: upload_f32_vec(be, &adj_norm_vec(f.read_f32(&format!("{lp}.post_per_layer_input_norm.weight"))?, add1), allocs)?,
        })
    } else {
        None
    };
    let layer_scalar = if cfg.has_layer_scalar && f.info(&format!("{lp}.layer_scalar")).is_some() {
        f.read_f32(&format!("{lp}.layer_scalar"))?.first().copied().unwrap_or(1.0)
    } else {
        1.0
    };
    Ok(DevGemmaLayer {
        d_input_ln, d_post_attn_ln, d_pre_ffn_ln, d_post_ffn_ln,
        q_proj, k_proj, v_proj, o_proj, d_q_norm, d_k_norm, mlp, moe, ple, layer_scalar,
    })
}

fn load_dev_gemma_layer_model<B: Backend>(
    be: &B,
    cfg: &GemmaConfig,
    layer: &GemmaLayer,
    li: usize,
    fmt: LinearFormat,
    allocs: &mut Vec<DPtr>,
) -> Result<DevGemmaLayer, String> {
    let h = cfg.hidden_size;
    let nh = cfg.num_attention_heads;
    let hd = cfg.layer_head_dim(li);
    let nkv = cfg.layer_n_kv_heads(li);
    let d_input_ln = upload_f32_vec(be, &layer.input_ln, allocs)?;
    let d_post_attn_ln = upload_f32_vec(be, &layer.post_attn_ln, allocs)?;
    let d_pre_ffn_ln = match &layer.pre_ffn_ln { Some(v) => upload_f32_vec(be, v, allocs)?, None => 0 };
    let d_post_ffn_ln = match &layer.post_ffn_ln { Some(v) => upload_f32_vec(be, v, allocs)?, None => 0 };
    let q_proj = DevLinear::from_f32(be, &layer.q_proj, nh * hd, h, fmt, allocs)?;
    let k_proj = match &layer.k_proj { Some(w) => Some(DevLinear::from_f32(be, w, nkv * hd, h, fmt, allocs)?), None => None };
    let v_proj = match &layer.v_proj { Some(w) => Some(DevLinear::from_f32(be, w, nkv * hd, h, fmt, allocs)?), None => None };
    let o_proj = DevLinear::from_f32(be, &layer.o_proj, h, nh * hd, fmt, allocs)?;
    let d_q_norm = match &layer.q_norm { Some(v) => upload_f32_vec(be, v, allocs)?, None => 0 };
    let d_k_norm = match &layer.k_norm { Some(v) => upload_f32_vec(be, v, allocs)?, None => 0 };
    let mlp = DevGemmaMlp {
        gate_proj: DevLinear::from_f32(be, &layer.mlp.gate_proj, layer.mlp.inter, h, fmt, allocs)?,
        up_proj: DevLinear::from_f32(be, &layer.mlp.up_proj, layer.mlp.inter, h, fmt, allocs)?,
        down_proj: DevLinear::from_f32(be, &layer.mlp.down_proj, h, layer.mlp.inter, fmt, allocs)?,
        inter: layer.mlp.inter,
    };
    let moe = if let Some(m) = &layer.moe {
        let ne = m.experts.len();
        let ei = m.experts.first().map_or(0, |e| e.inter);
        let can_pack_mxfp4 = fmt == LinearFormat::MxFp4 && ne > 0 && h % MXFP4_BLOCK == 0 && ei % MXFP4_BLOCK == 0;
        let (experts, packed) = if can_pack_mxfp4 {
            let gu_c_per = ei * (h / 2);
            let gu_s_per = ei * (h / MXFP4_BLOCK);
            let dn_c_per = h * (ei / 2);
            let dn_s_per = h * (ei / MXFP4_BLOCK);
            let mut gc_all = Vec::with_capacity(ne * gu_c_per);
            let mut gs_all = Vec::with_capacity(ne * gu_s_per);
            let mut uc_all = Vec::with_capacity(ne * gu_c_per);
            let mut us_all = Vec::with_capacity(ne * gu_s_per);
            let mut dc_all = Vec::with_capacity(ne * dn_c_per);
            let mut ds_all = Vec::with_capacity(ne * dn_s_per);
            for ex in &m.experts {
                let gq = MxFp4Tensor::quantize(&ex.gate_proj, ei, h)?;
                let uq = MxFp4Tensor::quantize(&ex.up_proj, ei, h)?;
                let dq = MxFp4Tensor::quantize(&ex.down_proj, h, ei)?;
                gc_all.extend_from_slice(&gq.codes); gs_all.extend_from_slice(&gq.scales);
                uc_all.extend_from_slice(&uq.codes); us_all.extend_from_slice(&uq.scales);
                dc_all.extend_from_slice(&dq.codes); ds_all.extend_from_slice(&dq.scales);
            }
            let gate_codes = be.alloc(gc_all.len())?; allocs.push(gate_codes); be.h2d(gate_codes, &gc_all)?;
            let gate_scales = be.alloc(gs_all.len())?; allocs.push(gate_scales); be.h2d(gate_scales, &gs_all)?;
            let up_codes = be.alloc(uc_all.len())?; allocs.push(up_codes); be.h2d(up_codes, &uc_all)?;
            let up_scales = be.alloc(us_all.len())?; allocs.push(up_scales); be.h2d(up_scales, &us_all)?;
            let down_codes = be.alloc(dc_all.len())?; allocs.push(down_codes); be.h2d(down_codes, &dc_all)?;
            let down_scales = be.alloc(ds_all.len())?; allocs.push(down_scales); be.h2d(down_scales, &ds_all)?;
            let mut exs = Vec::with_capacity(ne);
            for e in 0..ne {
                exs.push(DevGemmaMlp {
                    gate_proj: DevLinear::from_mxfp4_view(gate_codes + (e * gu_c_per) as u64, gate_scales + (e * gu_s_per) as u64, ei, h),
                    up_proj: DevLinear::from_mxfp4_view(up_codes + (e * gu_c_per) as u64, up_scales + (e * gu_s_per) as u64, ei, h),
                    down_proj: DevLinear::from_mxfp4_view(down_codes + (e * dn_c_per) as u64, down_scales + (e * dn_s_per) as u64, h, ei),
                    inter: ei,
                });
            }
            (exs, Some(DevGemmaMoEPacked { gate_codes, gate_scales, up_codes, up_scales, down_codes, down_scales, inter: ei }))
        } else {
            let mut exs = Vec::with_capacity(ne);
            for ex in &m.experts {
                exs.push(DevGemmaMlp {
                    gate_proj: DevLinear::from_f32(be, &ex.gate_proj, ex.inter, h, fmt, allocs)?,
                    up_proj: DevLinear::from_f32(be, &ex.up_proj, ex.inter, h, fmt, allocs)?,
                    down_proj: DevLinear::from_f32(be, &ex.down_proj, h, ex.inter, fmt, allocs)?,
                    inter: ex.inter,
                });
            }
            (exs, None)
        };
        let root_size = (h as f32).powf(-0.5);
        let router_scale_root: Vec<f32> = m.router_scale.iter().map(|&x| x * root_size).collect();
        let router_proj_dev = DevLinear::from_f32_dense(be, &m.router_proj, cfg.num_experts, h, !be.is_exact(), allocs)?;
        let d_router_scale_root = upload_f32_vec(be, &router_scale_root, allocs)?;
        let d_per_expert_scale = upload_f32_vec(be, &m.per_expert_scale, allocs)?;
        Some(DevGemmaMoE {
            router_proj: m.router_proj.clone(),
            router_proj_dev,
            router_scale: m.router_scale.clone(),
            d_router_scale_root,
            per_expert_scale: m.per_expert_scale.clone(),
            d_per_expert_scale,
            experts,
            packed,
            d_pre_ffn_ln_2: upload_f32_vec(be, &m.pre_ffn_ln_2, allocs)?,
            d_post_ffn_ln_1: upload_f32_vec(be, &m.post_ffn_ln_1, allocs)?,
            d_post_ffn_ln_2: upload_f32_vec(be, &m.post_ffn_ln_2, allocs)?,
        })
    } else {
        None
    };
    let ple = if let Some(p) = &layer.ple {
        let pd = cfg.hidden_size_per_layer_input;
        Some(DevGemmaPleLayer {
            input_gate: DevLinear::from_f32(be, &p.input_gate, pd, h, fmt, allocs)?,
            projection: DevLinear::from_f32(be, &p.projection, h, pd, fmt, allocs)?,
            d_post_norm: upload_f32_vec(be, &p.post_norm, allocs)?,
        })
    } else {
        None
    };
    Ok(DevGemmaLayer {
        d_input_ln, d_post_attn_ln, d_pre_ffn_ln, d_post_ffn_ln,
        q_proj, k_proj, v_proj, o_proj, d_q_norm, d_k_norm, mlp, moe, ple, layer_scalar: layer.layer_scalar,
    })
}

/// GPU-resident RoPE `(cos, sin)` helper using explicit scratch slots (hoisted outside layer loops).
#[allow(clippy::too_many_arguments)]
fn upload_rope_cos_sin_slots<B: Backend>(
    be: &B,
    scratch: &mut DevScratch,
    inv_freq: &[f32],
    attn_factor: f32,
    start_pos: usize,
    n_tok: usize,
    cos_slot: usize,
    sin_slot: usize,
) -> BResult<(DPtr, DPtr)> {
    let half = inv_freq.len();
    let mut cos = vec![0.0f32; n_tok * half];
    let mut sin = vec![0.0f32; n_tok * half];
    for t in 0..n_tok {
        let pos = (start_pos + t) as f32;
        for i in 0..half {
            let ang = pos * inv_freq[i];
            cos[t * half + i] = ang.cos() * attn_factor;
            sin[t * half + i] = ang.sin() * attn_factor;
        }
    }
    let d_cos = scratch.upload_slot(be, cos_slot, &cos)?;
    let d_sin = scratch.upload_slot(be, sin_slot, &sin)?;
    Ok((d_cos, d_sin))
}

/// Upload RoPE `(cos, sin)` tables for arbitrary per-row `positions` (used by true `B > 1` batched decode).
fn upload_rope_cos_sin_positions_slots<B: Backend>(
    be: &B,
    scratch: &mut DevScratch,
    inv_freq: &[f32],
    attn_factor: f32,
    positions: &[usize],
    cos_slot: usize,
    sin_slot: usize,
) -> BResult<(DPtr, DPtr)> {
    let half = inv_freq.len();
    let n_tok = positions.len();
    let mut cos = vec![0.0f32; n_tok * half];
    let mut sin = vec![0.0f32; n_tok * half];
    for (t, &p) in positions.iter().enumerate() {
        let pos = p as f32;
        for i in 0..half {
            let ang = pos * inv_freq[i];
            cos[t * half + i] = ang.cos() * attn_factor;
            sin[t * half + i] = ang.sin() * attn_factor;
        }
    }
    let d_cos = scratch.upload_slot(be, cos_slot, &cos)?;
    let d_sin = scratch.upload_slot(be, sin_slot, &sin)?;
    Ok((d_cos, d_sin))
}

fn hoist_gemma_rope_tables_positions<B: Backend>(
    be: &B,
    scratch: &mut DevScratch,
    cfg: &GemmaConfig,
    layer_offset: usize,
    n_layers: usize,
    positions: &[usize],
) -> BResult<[Option<(DPtr, DPtr)>; 2]> {
    let mut tables: [Option<(DPtr, DPtr)>; 2] = [None, None];
    for local_i in 0..n_layers {
        let gi = layer_offset + local_i;
        let lt_idx = if cfg.is_sliding(gi) { 0 } else { 1 };
        if tables[lt_idx].is_none() {
            let inv_freq = cfg.layer_rope_inv_freq(gi);
            let rope_af = cfg.layer_rope_attn_factor(gi);
            let (cs, ss) = if lt_idx == 0 { (86, 87) } else { (88, 89) };
            tables[lt_idx] = Some(upload_rope_cos_sin_positions_slots(be, scratch, &inv_freq, rope_af, positions, cs, ss)?);
            if tables[0].is_some() && tables[1].is_some() {
                break;
            }
        }
    }
    Ok(tables)
}

/// Pre-upload sliding (slots 86/87) and full (slots 88/89) RoPE `(cos, sin)` tables once per forward/backward pass.
fn hoist_gemma_rope_tables<B: Backend>(
    be: &B,
    scratch: &mut DevScratch,
    cfg: &GemmaConfig,
    layer_offset: usize,
    n_layers: usize,
    start_pos: usize,
    n_tok: usize,
) -> BResult<[Option<(DPtr, DPtr)>; 2]> {
    let mut tables: [Option<(DPtr, DPtr)>; 2] = [None, None];
    for local_i in 0..n_layers {
        let gi = layer_offset + local_i;
        let lt_idx = if cfg.is_sliding(gi) { 0 } else { 1 };
        if tables[lt_idx].is_none() {
            let inv_freq = cfg.layer_rope_inv_freq(gi);
            let rope_af = cfg.layer_rope_attn_factor(gi);
            let (cs, ss) = if lt_idx == 0 { (86, 87) } else { (88, 89) };
            tables[lt_idx] = Some(upload_rope_cos_sin_slots(be, scratch, &inv_freq, rope_af, start_pos, n_tok, cs, ss)?);
            if tables[0].is_some() && tables[1].is_some() {
                break;
            }
        }
    }
    Ok(tables)
}

/// O(1) GPU-resident KV cache for Gemma 1/2/3/4 (zero per-token D2H, supports heterogeneous `head_dim` & shared KV).
struct GemmaGpuKvCache {
    seq_len: usize,
    cap_epoch: u64,
    layers: Vec<(DPtr, DPtr, usize)>, // (d_k, d_v, cap_tokens) per local layer
}

impl GemmaGpuKvCache {
    fn new(n_layers: usize) -> Self {
        Self { seq_len: 0, cap_epoch: 0, layers: vec![(0, 0, 0); n_layers] }
    }

    fn reset(&mut self) {
        self.seq_len = 0;
    }

    fn ensure_layer<B: Backend>(&mut self, be: &B, local_li: usize, need_toks: usize, valid_before: usize, nkv: usize, hd: usize) -> BResult<(DPtr, DPtr)> {
        let (old_k, old_v, old_cap) = self.layers[local_li];
        if need_toks <= old_cap && old_k != 0 {
            return Ok((old_k, old_v));
        }
        let new_cap = need_toks.next_power_of_two().max(512);
        let row_bytes = nkv * hd * 4;
        let new_k = be.alloc(new_cap * row_bytes)?;
        let new_v = be.alloc(new_cap * row_bytes)?;
        if valid_before > 0 && old_k != 0 {
            be.copy_d2d(new_k, old_k, valid_before * row_bytes)?;
            be.copy_d2d(new_v, old_v, valid_before * row_bytes)?;
        }
        if old_k != 0 { be.free(old_k); }
        if old_v != 0 { be.free(old_v); }
        self.layers[local_li] = (new_k, new_v, new_cap);
        self.cap_epoch += 1;
        Ok((new_k, new_v))
    }

    fn free_all<B: Backend>(&mut self, be: &B) {
        for (k, v, cap) in &mut self.layers {
            if *k != 0 { be.free(*k); *k = 0; }
            if *v != 0 { be.free(*v); *v = 0; }
            *cap = 0;
        }
        self.seq_len = 0;
        self.cap_epoch += 1;
    }
}

/// Chunked GPU head returning only target log-probs (supports optional `final_logit_softcapping`).
#[allow(clippy::too_many_arguments)]
fn gemma_head_logprobs_dev<B: Backend>(
    be: &B,
    scratch: &mut DevScratch,
    d_x_norm: DPtr,
    d_lm_head: &DevLinear,
    targets: &[i32],
    n_tok: usize,
    h: usize,
    vocab: usize,
    softcap: Option<f32>,
) -> BResult<Vec<f32>> {
    let m_tg = targets.len().min(n_tok);
    if m_tg == 0 {
        return Ok(vec![0.0f32; targets.len()]);
    }
    let chunk_rows = (32 * 1024 * 1024 / vocab.max(1)).clamp(1, m_tg);
    let d_logits = scratch.slot(be, 55, chunk_rows * vocab * 4)?;
    let bf16_sc = scratch.ensure_bf16(be, chunk_rows * h.max(vocab) * 2)?;
    let d_targets = scratch.upload_slot(be, 95, &targets[..m_tg])?;
    let d_logp = scratch.slot(be, 97, m_tg * 4)?;
    for c0 in (0..m_tg).step_by(chunk_rows) {
        let m = (m_tg - c0).min(chunk_rows);
        d_lm_head.forward_dev(be, bf16_sc, d_x_norm + (c0 * h * 4) as u64, d_logits, m)?;
        if let Some(cap) = softcap {
            be.gemma_softcap_fwd(d_logits, m * vocab, cap)?;
        }
        be.ce_rows(d_logits, d_targets + (c0 * 4) as u64, 0, 0, d_logp + (c0 * 4) as u64, m, vocab, false)?;
    }
    let mut lp: Vec<f32> = download(be, d_logp, m_tg)?;
    lp.resize(targets.len(), 0.0);
    Ok(lp)
}

/// Chunked GPU head forward + optional softcap + in-place `ce_rows` + optional softcap bwd + `lm_head` bwd.
#[allow(clippy::too_many_arguments)]
fn gemma_head_weighted_ce_bwd_dev<B: Backend>(
    be: &B,
    scratch: &mut DevScratch,
    d_x_norm: DPtr,
    d_lm_head: &DevLinear,
    targets: &[i32],
    weights: &[f32],
    n_tok: usize,
    h: usize,
    vocab: usize,
    softcap: Option<f32>,
    d_dh_final: DPtr,
) -> BResult<Vec<f32>> {
    if n_tok == 0 {
        return Ok(Vec::new());
    }
    let chunk_rows = (32 * 1024 * 1024 / vocab.max(1)).clamp(1, n_tok);
    let d_logits = scratch.slot(be, 55, chunk_rows * vocab * 4)?;
    let d_pre = if softcap.is_some() { scratch.slot(be, 56, chunk_rows * vocab * 4)? } else { 0 };
    let bf16_sc = scratch.ensure_bf16(be, chunk_rows * h.max(vocab) * 2)?;
    let d_targets = scratch.upload_slot(be, 95, &targets[..n_tok])?;
    let d_weights = scratch.upload_slot(be, 96, &weights[..n_tok])?;
    let d_logp = scratch.slot(be, 97, n_tok * 4)?;
    for c0 in (0..n_tok).step_by(chunk_rows) {
        let m = (n_tok - c0).min(chunk_rows);
        d_lm_head.forward_dev(be, bf16_sc, d_x_norm + (c0 * h * 4) as u64, d_logits, m)?;
        if let Some(cap) = softcap {
            be.copy_d2d(d_pre, d_logits, m * vocab * 4)?;
            be.gemma_softcap_fwd(d_logits, m * vocab, cap)?;
        }
        be.ce_rows(
            d_logits,
            d_targets + (c0 * 4) as u64,
            d_weights + (c0 * 4) as u64,
            0,
            d_logp + (c0 * 4) as u64,
            m,
            vocab,
            true,
        )?;
        if let Some(cap) = softcap {
            be.gemma_softcap_bwd(d_pre, d_logits, d_logits, m * vocab, cap)?;
        }
        d_lm_head.backward_dx_dev(be, bf16_sc, d_logits, d_dh_final + (c0 * h * 4) as u64, m, false)?;
    }
    download(be, d_logp, n_tok)
}

#[allow(clippy::too_many_arguments)]
fn gemma_head_forward_dev<B: Backend>(
    be: &B,
    scratch: &mut DevScratch,
    d_hidden: DPtr,
    d_norm: DPtr,
    d_lm_head: &DevLinear,
    n_tok: usize,
    last_only: bool,
    h: usize,
    vocab: usize,
    eps: f32,
    softcap: Option<f32>,
) -> BResult<Vec<f32>> {
    let (d_in, m_out) = if last_only {
        (d_hidden + ((n_tok - 1) * h * 4) as u64, 1usize)
    } else {
        (d_hidden, n_tok)
    };
    let d_x_norm = scratch.slot(be, 71, m_out * h * 4)?;
    be.rmsnorm_fwd(d_in, d_norm, d_x_norm, m_out, h, eps)?;
    if d_lm_head.is_device() {
        let d_logits = scratch.slot(be, 55, m_out * vocab * 4)?;
        let bf16_sc = scratch.ensure_bf16(be, m_out * h.max(vocab) * 2)?;
        d_lm_head.forward_dev(be, bf16_sc, d_x_norm, d_logits, m_out)?;
        if let Some(cap) = softcap {
            be.gemma_softcap_fwd(d_logits, m_out * vocab, cap)?;
        }
        download(be, d_logits, m_out * vocab)
    } else {
        let x_norm: Vec<f32> = download(be, d_x_norm, m_out * h)?;
        let mut logits = d_lm_head.forward(be, scratch, &x_norm, m_out)?;
        if let Some(cap) = softcap {
            apply_softcap_inplace(&mut logits, cap);
        }
        Ok(logits)
    }
}

/// GPU-resident Gemma inference across a slice of layers (`d_hidden` in slot `70`).
///
/// * `d_ple_stage`: optional device pointer to layer-major PLE `[layers.len(), n_tok, pd]` (typically slot `80`),
///   zero per-layer H2D/D2H transfers.
/// * `need_host_shared_kv`: `true` only for non-final multi-GPU GPipe stages whose stored shared KV must be
///   forwarded across devices; single-GPU and final stages keep shared KV 100% GPU-resident with zero PCIe syncs.
#[allow(clippy::too_many_arguments)]
fn gemma_run_layers_infer_dev<B: Backend>(
    be: &B,
    scratch: &mut DevScratch,
    cfg: &GemmaConfig,
    layers: &[DevGemmaLayer],
    layer_offset: usize,
    hidden_in: &[f32],
    d_ple_stage: Option<DPtr>,
    n_tok: usize,
    start_pos: usize,
    lora: Option<&[GemmaLoraLayer]>,
    dev_lora: Option<&[DevGemmaLoraLayer]>,
    lscale: f32,
    mut host_cache: Option<&mut GemmaKvCache>,
    mut gpu_kv: Option<&mut GemmaGpuKvCache>,
    shared_kv_host: &mut [Option<(Vec<f32>, Vec<f32>)>; 2],
    need_host_shared_kv: bool,
) -> BResult<DPtr> {
    let h = cfg.hidden_size;
    let nh = cfg.num_attention_heads;
    let eps = cfg.rms_norm_eps;
    let modes = cfg.kv_sharing_modes();
    let softcap_attn = cfg.attn_logit_softcapping.unwrap_or(0.0);

    let d_hidden = scratch.upload_slot(be, 70, &hidden_in[..n_tok * h])?;
    let d_x_norm = scratch.slot(be, 71, n_tok * h * 4)?;
    let d_sub_out = scratch.slot(be, 72, n_tok * h * 4)?;
    let total_kv = start_pos + n_tok;

    // Hoist RoPE (cos, sin) uploads once per layer type (at most 2 uploads instead of 35-60 per token!).
    let rope_tables = hoist_gemma_rope_tables(be, scratch, cfg, layer_offset, layers.len(), start_pos, n_tok)?;
    // Zero-copy GPU-resident Shared-KV pointers for Store -> Reuse layers within this device stage.
    let mut shared_kv_dev: [Option<(DPtr, DPtr)>; 2] = [None, None];

    for (local_i, layer) in layers.iter().enumerate() {
        let gi = layer_offset + local_i;
        let ll = lora.map(|s| &s[local_i]);
        let dl = dev_lora.map(|s| &s[local_i]);
        let hd = cfg.layer_head_dim(gi);
        let nkv = cfg.layer_n_kv_heads(gi);
        let lt_idx = if cfg.is_sliding(gi) { 0 } else { 1 };
        let win = cfg.layer_sliding_window(gi);
        let (d_cos, d_sin) = rope_tables[lt_idx].unwrap();

        // 1. Pre-attention norm
        be.rmsnorm_fwd(d_hidden, layer.d_input_ln, d_x_norm, n_tok, h, eps)?;

        // 2. Q proj + optional q_norm + RoPE
        let d_q_raw = scratch.slot(be, 0, n_tok * nh * hd * 4)?;
        let d_q = scratch.slot(be, 1, n_tok * nh * hd * 4)?;
        forward_linear_lora_dev(
            &layer.q_proj, be, scratch, d_x_norm, d_q_raw, n_tok,
            dl.map(|l| &l.q_proj), ll.map(|l| &l.q_proj), lscale,
        )?;
        be.headnorm_rope_fwd(d_q_raw, layer.d_q_norm, d_cos, d_sin, d_q, n_tok, nh, hd, n_tok, eps)?;

        // 3. K / V (compute or zero-copy GPU reuse of shared_kv)
        let (d_k_all, d_v_all) = if modes[gi] == KvShareMode::Reuse {
            if let Some((dk, dv)) = shared_kv_dev[lt_idx] {
                (dk, dv)
            } else {
                // Cross-stage GPipe reuse: upload once per stage into dedicated slots 90/91 or 92/93 and cache on GPU.
                let (ka, va) = shared_kv_host[lt_idx].as_ref().ok_or("gemma gpu: missing shared KV source")?;
                let (ks, vs) = if lt_idx == 0 { (90, 91) } else { (92, 93) };
                let dk = scratch.upload_slot(be, ks, ka)?;
                let dv = scratch.upload_slot(be, vs, va)?;
                shared_kv_dev[lt_idx] = Some((dk, dv));
                (dk, dv)
            }
        } else {
            let d_k_raw = scratch.slot(be, 4, n_tok * nkv * hd * 4)?;
            forward_linear_lora_dev(
                layer.k_proj.as_ref().unwrap(), be, scratch, d_x_norm, d_k_raw, n_tok,
                dl.and_then(|l| l.k_proj.as_ref()), ll.and_then(|l| l.k_proj.as_ref()), lscale,
            )?;

            let is_gpu_kv_persistent = gpu_kv.is_some();
            let (dk_use, dv_use) = if let Some(ref mut gkv) = gpu_kv {
                let valid_before = if start_pos == 0 { 0 } else { gkv.seq_len.min(start_pos) };
                let (dk_buf, dv_buf) = gkv.ensure_layer(be, local_i, total_kv, valid_before, nkv, hd)?;
                let row_bytes = nkv * hd * 4;
                if let Some(ref mut hc) = host_cache {
                    if valid_before < start_pos && !hc.k[gi].is_empty() {
                        upload(be, dk_buf, &hc.k[gi][..start_pos * nkv * hd])?;
                        upload(be, dv_buf, &hc.v[gi][..start_pos * nkv * hd])?;
                    }
                }
                // Direct zero-copy write into persistent GPU KV cache buffers (0 cudaMemcpy D2D during decode!).
                let dk_dst = dk_buf + (start_pos * row_bytes) as u64;
                let dv_dst = dv_buf + (start_pos * row_bytes) as u64;
                be.headnorm_rope_fwd(d_k_raw, layer.d_k_norm, d_cos, d_sin, dk_dst, n_tok, nkv, hd, n_tok, eps)?;
                if cfg.has_v_norm {
                    let d_v_raw = if let Some(ref vp) = layer.v_proj {
                        let p = scratch.slot(be, 6, n_tok * nkv * hd * 4)?;
                        forward_linear_lora_dev(
                            vp, be, scratch, d_x_norm, p, n_tok,
                            dl.and_then(|l| l.v_proj.as_ref()), ll.and_then(|l| l.v_proj.as_ref()), lscale,
                        )?;
                        p
                    } else {
                        d_k_raw
                    };
                    let d_ones = scratch.ones(be, hd)?;
                    be.rmsnorm_fwd(d_v_raw, d_ones, dv_dst, n_tok * nkv, hd, eps)?;
                } else if let Some(ref vp) = layer.v_proj {
                    forward_linear_lora_dev(
                        vp, be, scratch, d_x_norm, dv_dst, n_tok,
                        dl.and_then(|l| l.v_proj.as_ref()), ll.and_then(|l| l.v_proj.as_ref()), lscale,
                    )?;
                } else {
                    be.copy_d2d(dv_dst, d_k_raw, n_tok * row_bytes)?;
                }
                if let Some(ref mut hc) = host_cache {
                    let kh: Vec<f32> = download(be, dk_dst, n_tok * nkv * hd)?;
                    let vh: Vec<f32> = download(be, dv_dst, n_tok * nkv * hd)?;
                    hc.k[gi].extend_from_slice(&kh);
                    hc.v[gi].extend_from_slice(&vh);
                }
                (dk_buf, dv_buf)
            } else {
                let d_k_new = scratch.slot(be, 5, n_tok * nkv * hd * 4)?;
                let d_v_raw = if let Some(ref vp) = layer.v_proj {
                    let p = scratch.slot(be, 6, n_tok * nkv * hd * 4)?;
                    forward_linear_lora_dev(
                        vp, be, scratch, d_x_norm, p, n_tok,
                        dl.and_then(|l| l.v_proj.as_ref()), ll.and_then(|l| l.v_proj.as_ref()), lscale,
                    )?;
                    p
                } else {
                    d_k_raw
                };
                be.headnorm_rope_fwd(d_k_raw, layer.d_k_norm, d_cos, d_sin, d_k_new, n_tok, nkv, hd, n_tok, eps)?;
                let d_v_new = if cfg.has_v_norm {
                    let p = scratch.slot(be, 7, n_tok * nkv * hd * 4)?;
                    let d_ones = scratch.ones(be, hd)?;
                    be.rmsnorm_fwd(d_v_raw, d_ones, p, n_tok * nkv, hd, eps)?;
                    p
                } else {
                    d_v_raw
                };
                if let Some(ref mut hc) = host_cache {
                    let kh: Vec<f32> = download(be, d_k_new, n_tok * nkv * hd)?;
                    let vh: Vec<f32> = download(be, d_v_new, n_tok * nkv * hd)?;
                    hc.k[gi].extend_from_slice(&kh);
                    hc.v[gi].extend_from_slice(&vh);
                    let dk = scratch.upload_slot(be, 2, &hc.k[gi])?;
                    let dv = scratch.upload_slot(be, 3, &hc.v[gi])?;
                    (dk, dv)
                } else {
                    (d_k_new, d_v_new)
                }
            };

            if modes[gi] == KvShareMode::Store {
                if is_gpu_kv_persistent {
                    // Persistent GPU KV buffer: zero-copy pointer reuse across all subsequent Reuse layers!
                    shared_kv_dev[lt_idx] = Some((dk_use, dv_use));
                } else {
                    // Non-cached forward: copy into dedicated scratch slots 90/91 (sliding) or 92/93 (full).
                    let bytes = total_kv * nkv * hd * 4;
                    let (ks, vs) = if lt_idx == 0 { (90, 91) } else { (92, 93) };
                    let d_sk = scratch.slot(be, ks, bytes)?;
                    let d_sv = scratch.slot(be, vs, bytes)?;
                    be.copy_d2d(d_sk, dk_use, bytes)?;
                    be.copy_d2d(d_sv, dv_use, bytes)?;
                    shared_kv_dev[lt_idx] = Some((d_sk, d_sv));
                }
                if need_host_shared_kv {
                    let ka: Vec<f32> = download(be, dk_use, total_kv * nkv * hd)?;
                    let va: Vec<f32> = download(be, dv_use, total_kv * nkv * hd)?;
                    shared_kv_host[lt_idx] = Some((ka, va));
                }
            }
            (dk_use, dv_use)
        };

        // 4. Causal GQA attention + o_proj + fused post-attn norm & residual add
        let d_ctx = scratch.slot(be, 8, n_tok * nh * hd * 4)?;
        be.gemma_attn_fwd(
            d_q, d_k_all, d_v_all, d_ctx, 0, n_tok, total_kv, start_pos, nh, nkv, hd, cfg.attn_scale, win, softcap_attn,
        )?;
        forward_linear_lora_dev(
            &layer.o_proj, be, scratch, d_ctx, d_sub_out, n_tok,
            dl.map(|l| &l.o_proj), ll.map(|l| &l.o_proj), lscale,
        )?;
        if cfg.has_post_norms {
            be.gemma_rmsnorm_add_fwd(d_sub_out, layer.d_post_attn_ln, d_hidden, n_tok, h, eps, 1.0)?;
        } else {
            be.ds_axpy(d_sub_out, d_hidden, n_tok * h, 1.0)?;
        }

        // 5. Dense GeGLU MLP (fused MXFP4 gate+up+GeGLU on single-token decode!) + optional parallel Gemma 4 MoE
        let pre_ffn_ln = if layer.d_pre_ffn_ln != 0 { layer.d_pre_ffn_ln } else { layer.d_post_attn_ln };
        be.rmsnorm_fwd(d_hidden, pre_ffn_ln, d_x_norm, n_tok, h, eps)?;
        let inter = layer.mlp.inter;
        let d_g = scratch.slot(be, 20, n_tok * inter * 4)?;
        let no_mlp_lora = lscale == 0.0
            || (dl.is_none_or(|l| l.gate_proj.is_none() && l.up_proj.is_none())
                && ll.is_none_or(|l| l.gate_proj.is_none() && l.up_proj.is_none()));
        if n_tok <= 8 && no_mlp_lora {
            if let (Some((gc, gs)), Some((uc, us))) = (layer.mlp.gate_proj.mxfp4_ptrs(), layer.mlp.up_proj.mxfp4_ptrs()) {
                be.mxfp4_gate_up_geglu_fwd(d_x_norm, gc, gs, uc, us, d_g, n_tok, inter, h)?;
            } else {
                let d_u = scratch.slot(be, 21, n_tok * inter * 4)?;
                layer.mlp.gate_proj.forward_lora_dev(be, scratch, d_x_norm, d_g, n_tok, None, 0.0)?;
                layer.mlp.up_proj.forward_lora_dev(be, scratch, d_x_norm, d_u, n_tok, None, 0.0)?;
                be.gemma_geglu_fwd(d_g, d_u, d_g, n_tok * inter)?;
            }
        } else {
            let d_u = scratch.slot(be, 21, n_tok * inter * 4)?;
            forward_linear_lora_dev(
                &layer.mlp.gate_proj, be, scratch, d_x_norm, d_g, n_tok,
                dl.and_then(|l| l.gate_proj.as_ref()), ll.and_then(|l| l.gate_proj.as_ref()), lscale,
            )?;
            forward_linear_lora_dev(
                &layer.mlp.up_proj, be, scratch, d_x_norm, d_u, n_tok,
                dl.and_then(|l| l.up_proj.as_ref()), ll.and_then(|l| l.up_proj.as_ref()), lscale,
            )?;
            be.gemma_geglu_fwd(d_g, d_u, d_g, n_tok * inter)?;
        }
        forward_linear_lora_dev(
            &layer.mlp.down_proj, be, scratch, d_g, d_sub_out, n_tok,
            dl.and_then(|l| l.down_proj.as_ref()), ll.and_then(|l| l.down_proj.as_ref()), lscale,
        )?;

        let d_ffn_out = if let Some(ref moe) = layer.moe {
            let d_h1 = scratch.slot(be, 22, n_tok * h * 4)?;
            be.rmsnorm_fwd(d_sub_out, moe.d_post_ffn_ln_1, d_h1, n_tok, h, eps)?;

            let ne = cfg.num_experts;
            let top_k = cfg.top_k_experts;
            let d_r_in = scratch.slot(be, 25, n_tok * h * 4)?;
            let d_r_logits = scratch.slot(be, 26, n_tok * ne * 4)?;
            be.rmsnorm_fwd(d_hidden, moe.d_router_scale_root, d_r_in, n_tok, h, eps)?;
            let bf16_sc = scratch.ensure_bf16(be, n_tok * h.max(ne) * 2)?;
            moe.router_proj_dev.forward_dev(be, bf16_sc, d_r_in, d_r_logits, n_tok)?;
            be.rmsnorm_fwd(d_hidden, moe.d_pre_ffn_ln_2, d_x_norm, n_tok, h, eps)?;

            let d_moe_raw = if n_tok == 1 && ne <= 512 && top_k <= 32 {
                if let Some(ref pk) = moe.packed {
                    // Zero-D2H GPU routing + 2-launch fused multi-expert MXFP4 decode (8.7x fewer launches, 0 syncs!).
                    let d_topk_idx = scratch.slot(be, 30, top_k * 4)?;
                    let d_topk_w = scratch.slot(be, 31, top_k * 4)?;
                    be.gemma_route_fwd(d_r_logits, moe.d_per_expert_scale, d_topk_idx, d_topk_w, 1, ne, top_k)?;
                    let d_act = scratch.slot(be, 33, top_k * pk.inter * 4)?;
                    be.mxfp4_moe_gate_up_geglu_decode(
                        d_x_norm, pk.gate_codes, pk.gate_scales, pk.up_codes, pk.up_scales,
                        d_topk_idx, d_act, h, pk.inter, top_k,
                    )?;
                    let d_mr = scratch.slot(be, 23, h * 4)?;
                    be.mxfp4_moe_down_reduce_decode(
                        d_act, pk.down_codes, pk.down_scales, d_topk_idx, d_topk_w, d_mr, h, pk.inter, top_k, false,
                    )?;
                    d_mr
                } else {
                    let r_logits: Vec<f32> = download(be, d_r_logits, ne)?;
                    let (topk_idx, topk_w) = gemma4_topk_from_logits(&r_logits, &moe.per_expert_scale, 1, ne, top_k);
                    let d_mr = scratch.zero_slot(be, 23, h * 4)?;
                    gemma4_moe_experts_fwd_dev(be, scratch, d_x_norm, &moe.experts, &topk_idx, &topk_w, d_mr, 1, h, top_k)?;
                    d_mr
                }
            } else {
                let r_logits: Vec<f32> = download(be, d_r_logits, n_tok * ne)?;
                let (topk_idx, topk_w) = gemma4_topk_from_logits(&r_logits, &moe.per_expert_scale, n_tok, ne, top_k);
                let d_mr = scratch.zero_slot(be, 23, n_tok * h * 4)?;
                gemma4_moe_experts_fwd_dev(be, scratch, d_x_norm, &moe.experts, &topk_idx, &topk_w, d_mr, n_tok, h, top_k)?;
                d_mr
            };
            // Fuse post_ffn_ln_2(d_moe_raw) directly into d_h1 (eliminates copy_d2d!).
            be.gemma_rmsnorm_add_fwd(d_moe_raw, moe.d_post_ffn_ln_2, d_h1, n_tok, h, eps, 1.0)?;
            d_h1
        } else {
            d_sub_out
        };

        let has_ple = layer.ple.is_some() && d_ple_stage.is_some();
        let ffn_post_scale = if has_ple { 1.0 } else { layer.layer_scalar };
        if layer.d_post_ffn_ln != 0 {
            be.gemma_rmsnorm_add_fwd(d_ffn_out, layer.d_post_ffn_ln, d_hidden, n_tok, h, eps, ffn_post_scale)?;
        } else {
            be.ds_axpy(d_ffn_out, d_hidden, n_tok * h, 1.0)?;
            if ffn_post_scale != 1.0 {
                be.ds_axpy(d_hidden, d_hidden, n_tok * h, ffn_post_scale - 1.0)?;
            }
        }

        // 6. Optional Gemma 4 PLE injection + fused post-norm residual add + folded layer_scalar!
        if let (Some(lple), Some(d_ple_base)) = (&layer.ple, d_ple_stage) {
            let pd = cfg.hidden_size_per_layer_input;
            let d_pg = scratch.slot(be, 25, n_tok * pd * 4)?;
            let bf16_sc = scratch.ensure_bf16(be, n_tok * h.max(pd) * 2)?;
            lple.input_gate.forward_dev(be, bf16_sc, d_hidden, d_pg, n_tok)?;
            let d_pli = d_ple_base + (local_i * n_tok * pd * 4) as u64;
            be.gemma_geglu_fwd(d_pg, d_pli, d_pg, n_tok * pd)?;
            let bf16_sc = scratch.ensure_bf16(be, n_tok * h.max(pd) * 2)?;
            lple.projection.forward_dev(be, bf16_sc, d_pg, d_sub_out, n_tok)?;
            be.gemma_rmsnorm_add_fwd(d_sub_out, lple.d_post_norm, d_hidden, n_tok, h, eps, layer.layer_scalar)?;
        }
    }

    if let Some(gkv) = gpu_kv {
        gkv.seq_len = total_kv;
    }
    Ok(d_hidden)
}

/// True multi-sequence batched GPU decode step (`B = positions.len()` concurrent sequences in ONE
/// forward pass): all linear projections (QKV, O, dense GeGLU MLP, Gemma 4 parallel MoE, PLE) run
/// batched across all `B` sequences (amortizing HBM weight reads by `B×`), while each sequence `b`
/// reads/appends its own `batch_kvs[b]` at `positions[b]`.
#[allow(clippy::too_many_arguments)]
fn gemma_run_layers_decode_batch_dev<B: Backend>(
    be: &B,
    scratch: &mut DevScratch,
    cfg: &GemmaConfig,
    layers: &[DevGemmaLayer],
    layer_offset: usize,
    hidden_in: &[f32],
    d_ple_stage: Option<DPtr>,
    positions: &[usize],
    lora: Option<&[GemmaLoraLayer]>,
    dev_lora: Option<&[DevGemmaLoraLayer]>,
    lscale: f32,
    batch_kvs: &mut [GemmaGpuKvCache],
) -> BResult<DPtr> {
    let bsz = positions.len();
    let h = cfg.hidden_size;
    let nh = cfg.num_attention_heads;
    let eps = cfg.rms_norm_eps;
    let modes = cfg.kv_sharing_modes();
    let softcap_attn = cfg.attn_logit_softcapping.unwrap_or(0.0);

    let d_hidden = scratch.upload_slot(be, 70, &hidden_in[..bsz * h])?;
    let d_x_norm = scratch.slot(be, 71, bsz * h * 4)?;
    let d_sub_out = scratch.slot(be, 72, bsz * h * 4)?;
    let rope_tables = hoist_gemma_rope_tables_positions(be, scratch, cfg, layer_offset, layers.len(), positions)?;
    let mut shared_kv_dev: Vec<[Option<(DPtr, DPtr)>; 2]> = vec![[None, None]; bsz];

    for (local_i, layer) in layers.iter().enumerate() {
        let gi = layer_offset + local_i;
        let ll = lora.map(|s| &s[local_i]);
        let dl = dev_lora.map(|s| &s[local_i]);
        let hd = cfg.layer_head_dim(gi);
        let nkv = cfg.layer_n_kv_heads(gi);
        let lt_idx = if cfg.is_sliding(gi) { 0 } else { 1 };
        let win = cfg.layer_sliding_window(gi);
        let (d_cos, d_sin) = rope_tables[lt_idx].unwrap();

        be.rmsnorm_fwd(d_hidden, layer.d_input_ln, d_x_norm, bsz, h, eps)?;
        let d_q_raw = scratch.slot(be, 0, bsz * nh * hd * 4)?;
        let d_q = scratch.slot(be, 1, bsz * nh * hd * 4)?;
        forward_linear_lora_dev(
            &layer.q_proj, be, scratch, d_x_norm, d_q_raw, bsz,
            dl.map(|l| &l.q_proj), ll.map(|l| &l.q_proj), lscale,
        )?;
        be.headnorm_rope_fwd(d_q_raw, layer.d_q_norm, d_cos, d_sin, d_q, bsz, nh, hd, bsz, eps)?;

        let row_bytes_kv = nkv * hd * 4;
        let row_bytes_q = nh * hd * 4;
        let d_ctx = scratch.slot(be, 8, bsz * row_bytes_q)?;

        if modes[gi] == KvShareMode::Reuse {
            for b in 0..bsz {
                let (dk_b, dv_b) = shared_kv_dev[b][lt_idx].ok_or("gemma batch: missing shared KV source")?;
                let pos = positions[b];
                be.gemma_attn_fwd(
                    d_q + (b * row_bytes_q) as u64, dk_b, dv_b, d_ctx + (b * row_bytes_q) as u64,
                    0, 1, pos + 1, pos, nh, nkv, hd, cfg.attn_scale, win, softcap_attn,
                )?;
            }
        } else {
            let d_k_raw = scratch.slot(be, 4, bsz * row_bytes_kv)?;
            let d_k_new = scratch.slot(be, 5, bsz * row_bytes_kv)?;
            forward_linear_lora_dev(
                layer.k_proj.as_ref().unwrap(), be, scratch, d_x_norm, d_k_raw, bsz,
                dl.and_then(|l| l.k_proj.as_ref()), ll.and_then(|l| l.k_proj.as_ref()), lscale,
            )?;
            be.headnorm_rope_fwd(d_k_raw, layer.d_k_norm, d_cos, d_sin, d_k_new, bsz, nkv, hd, bsz, eps)?;
            let d_v_raw = if let Some(ref vp) = layer.v_proj {
                let p = scratch.slot(be, 6, bsz * row_bytes_kv)?;
                forward_linear_lora_dev(
                    vp, be, scratch, d_x_norm, p, bsz,
                    dl.and_then(|l| l.v_proj.as_ref()), ll.and_then(|l| l.v_proj.as_ref()), lscale,
                )?;
                p
            } else {
                d_k_raw
            };
            let d_v_new = if cfg.has_v_norm {
                let p = scratch.slot(be, 7, bsz * row_bytes_kv)?;
                let d_ones = scratch.ones(be, hd)?;
                be.rmsnorm_fwd(d_v_raw, d_ones, p, bsz * nkv, hd, eps)?;
                p
            } else {
                d_v_raw
            };
            for b in 0..bsz {
                let pos = positions[b];
                let total_kv = pos + 1;
                let valid_before = batch_kvs[b].seq_len.min(pos);
                let (dk_b, dv_b) = batch_kvs[b].ensure_layer(be, local_i, total_kv, valid_before, nkv, hd)?;
                be.copy_d2d(dk_b + (pos * row_bytes_kv) as u64, d_k_new + (b * row_bytes_kv) as u64, row_bytes_kv)?;
                be.copy_d2d(dv_b + (pos * row_bytes_kv) as u64, d_v_new + (b * row_bytes_kv) as u64, row_bytes_kv)?;
                if modes[gi] == KvShareMode::Store {
                    shared_kv_dev[b][lt_idx] = Some((dk_b, dv_b));
                }
                be.gemma_attn_fwd(
                    d_q + (b * row_bytes_q) as u64, dk_b, dv_b, d_ctx + (b * row_bytes_q) as u64,
                    0, 1, total_kv, pos, nh, nkv, hd, cfg.attn_scale, win, softcap_attn,
                )?;
            }
        }

        forward_linear_lora_dev(
            &layer.o_proj, be, scratch, d_ctx, d_sub_out, bsz,
            dl.map(|l| &l.o_proj), ll.map(|l| &l.o_proj), lscale,
        )?;
        if cfg.has_post_norms {
            be.gemma_rmsnorm_add_fwd(d_sub_out, layer.d_post_attn_ln, d_hidden, bsz, h, eps, 1.0)?;
        } else {
            be.ds_axpy(d_sub_out, d_hidden, bsz * h, 1.0)?;
        }

        let pre_ffn_ln = if layer.d_pre_ffn_ln != 0 { layer.d_pre_ffn_ln } else { layer.d_post_attn_ln };
        be.rmsnorm_fwd(d_hidden, pre_ffn_ln, d_x_norm, bsz, h, eps)?;
        let inter = layer.mlp.inter;
        let d_g = scratch.slot(be, 20, bsz * inter * 4)?;
        let no_mlp_lora = lscale == 0.0
            || (dl.is_none_or(|l| l.gate_proj.is_none() && l.up_proj.is_none())
                && ll.is_none_or(|l| l.gate_proj.is_none() && l.up_proj.is_none()));
        if bsz <= 8 && no_mlp_lora {
            if let (Some((gc, gs)), Some((uc, us))) = (layer.mlp.gate_proj.mxfp4_ptrs(), layer.mlp.up_proj.mxfp4_ptrs()) {
                be.mxfp4_gate_up_geglu_fwd(d_x_norm, gc, gs, uc, us, d_g, bsz, inter, h)?;
            } else {
                let d_u = scratch.slot(be, 21, bsz * inter * 4)?;
                layer.mlp.gate_proj.forward_lora_dev(be, scratch, d_x_norm, d_g, bsz, None, 0.0)?;
                layer.mlp.up_proj.forward_lora_dev(be, scratch, d_x_norm, d_u, bsz, None, 0.0)?;
                be.gemma_geglu_fwd(d_g, d_u, d_g, bsz * inter)?;
            }
        } else {
            let d_u = scratch.slot(be, 21, bsz * inter * 4)?;
            forward_linear_lora_dev(
                &layer.mlp.gate_proj, be, scratch, d_x_norm, d_g, bsz,
                dl.and_then(|l| l.gate_proj.as_ref()), ll.and_then(|l| l.gate_proj.as_ref()), lscale,
            )?;
            forward_linear_lora_dev(
                &layer.mlp.up_proj, be, scratch, d_x_norm, d_u, bsz,
                dl.and_then(|l| l.up_proj.as_ref()), ll.and_then(|l| l.up_proj.as_ref()), lscale,
            )?;
            be.gemma_geglu_fwd(d_g, d_u, d_g, bsz * inter)?;
        }
        forward_linear_lora_dev(
            &layer.mlp.down_proj, be, scratch, d_g, d_sub_out, bsz,
            dl.and_then(|l| l.down_proj.as_ref()), ll.and_then(|l| l.down_proj.as_ref()), lscale,
        )?;

        let d_ffn_out = if let Some(ref moe) = layer.moe {
            let d_h1 = scratch.slot(be, 22, bsz * h * 4)?;
            be.rmsnorm_fwd(d_sub_out, moe.d_post_ffn_ln_1, d_h1, bsz, h, eps)?;
            let ne = cfg.num_experts;
            let top_k = cfg.top_k_experts;
            let d_r_in = scratch.slot(be, 25, bsz * h * 4)?;
            let d_r_logits = scratch.slot(be, 26, bsz * ne * 4)?;
            be.rmsnorm_fwd(d_hidden, moe.d_router_scale_root, d_r_in, bsz, h, eps)?;
            let bf16_sc = scratch.ensure_bf16(be, bsz * h.max(ne) * 2)?;
            moe.router_proj_dev.forward_dev(be, bf16_sc, d_r_in, d_r_logits, bsz)?;
            be.rmsnorm_fwd(d_hidden, moe.d_pre_ffn_ln_2, d_x_norm, bsz, h, eps)?;
            let r_logits: Vec<f32> = download(be, d_r_logits, bsz * ne)?;
            let (topk_idx, topk_w) = gemma4_topk_from_logits(&r_logits, &moe.per_expert_scale, bsz, ne, top_k);
            let d_mr = scratch.zero_slot(be, 23, bsz * h * 4)?;
            gemma4_moe_experts_fwd_dev(be, scratch, d_x_norm, &moe.experts, &topk_idx, &topk_w, d_mr, bsz, h, top_k)?;
            be.gemma_rmsnorm_add_fwd(d_mr, moe.d_post_ffn_ln_2, d_h1, bsz, h, eps, 1.0)?;
            d_h1
        } else {
            d_sub_out
        };

        let has_ple = layer.ple.is_some() && d_ple_stage.is_some();
        let ffn_post_scale = if has_ple { 1.0 } else { layer.layer_scalar };
        if layer.d_post_ffn_ln != 0 {
            be.gemma_rmsnorm_add_fwd(d_ffn_out, layer.d_post_ffn_ln, d_hidden, bsz, h, eps, ffn_post_scale)?;
        } else {
            be.ds_axpy(d_ffn_out, d_hidden, bsz * h, 1.0)?;
            if ffn_post_scale != 1.0 {
                be.ds_axpy(d_hidden, d_hidden, bsz * h, ffn_post_scale - 1.0)?;
            }
        }

        if let (Some(lple), Some(d_ple_base)) = (&layer.ple, d_ple_stage) {
            let pd = cfg.hidden_size_per_layer_input;
            let d_pg = scratch.slot(be, 25, bsz * pd * 4)?;
            let bf16_sc = scratch.ensure_bf16(be, bsz * h.max(pd) * 2)?;
            lple.input_gate.forward_dev(be, bf16_sc, d_hidden, d_pg, bsz)?;
            let d_pli = d_ple_base + (local_i * bsz * pd * 4) as u64;
            be.gemma_geglu_fwd(d_pg, d_pli, d_pg, bsz * pd)?;
            let bf16_sc = scratch.ensure_bf16(be, bsz * h.max(pd) * 2)?;
            lple.projection.forward_dev(be, bf16_sc, d_pg, d_sub_out, bsz)?;
            be.gemma_rmsnorm_add_fwd(d_sub_out, lple.d_post_norm, d_hidden, bsz, h, eps, layer.layer_scalar)?;
        }
    }

    for (b, &pos) in positions.iter().enumerate() {
        batch_kvs[b].seq_len = pos + 1;
    }
    Ok(d_hidden)
}

#[allow(clippy::too_many_arguments)]
fn gemma4_moe_experts_fwd_dev<B: Backend>(
    be: &B,
    scratch: &mut DevScratch,
    d_x: DPtr,
    experts: &[DevGemmaMlp],
    topk_idx: &[usize],
    topk_w: &[f32],
    d_out: DPtr,
    n_tok: usize,
    h: usize,
    top_k: usize,
) -> BResult {
    // Fast decode path (`n_tok == 1`): fused MXFP4 gate+up+GeGLU, zero bucket allocation, zero H2D uploads, zero gather/scatter!
    if n_tok == 1 {
        let max_ei = experts.first().map_or(0, |e| e.inter);
        let d_eg = scratch.slot(be, 33, max_ei * 4)?;
        let d_eu = scratch.slot(be, 34, max_ei * 4)?;
        let d_ey = scratch.slot(be, 35, h * 4)?;
        let bf16_sc = scratch.ensure_bf16(be, h.max(max_ei) * 2)?;
        for k in 0..top_k {
            let e = topk_idx[k];
            let w = topk_w[k];
            let ei = experts[e].inter;
            if let (Some((gc, gs)), Some((uc, us))) = (experts[e].gate_proj.mxfp4_ptrs(), experts[e].up_proj.mxfp4_ptrs()) {
                be.mxfp4_gate_up_geglu_fwd(d_x, gc, gs, uc, us, d_eg, 1, ei, h)?;
            } else {
                experts[e].gate_proj.forward_dev(be, bf16_sc, d_x, d_eg, 1)?;
                experts[e].up_proj.forward_dev(be, bf16_sc, d_x, d_eu, 1)?;
                be.gemma_geglu_fwd(d_eg, d_eu, d_eg, ei)?;
            }
            experts[e].down_proj.forward_dev(be, bf16_sc, d_eg, d_ey, 1)?;
            be.ds_axpy(d_ey, d_out, h, w)?;
        }
        return Ok(());
    }
    let ne = experts.len();
    let mut buckets: Vec<Vec<(i32, f32)>> = vec![Vec::new(); ne];
    for t in 0..n_tok {
        for k in 0..top_k {
            let e = topk_idx[t * top_k + k];
            buckets[e].push((t as i32, topk_w[t * top_k + k]));
        }
    }
    for (e, b) in buckets.iter().enumerate() {
        if b.is_empty() {
            continue;
        }
        let m = b.len();
        let ei = experts[e].inter;
        let idxs: Vec<i32> = b.iter().map(|p| p.0).collect();
        let wts: Vec<f32> = b.iter().map(|p| p.1).collect();
        let d_idx = scratch.upload_slot(be, 30, &idxs)?;
        let d_wt = scratch.upload_slot(be, 31, &wts)?;
        let d_xin = scratch.slot(be, 32, m * h * 4)?;
        let d_eg = scratch.slot(be, 33, m * ei * 4)?;
        let d_eu = scratch.slot(be, 34, m * ei * 4)?;
        let d_ey = scratch.slot(be, 35, m * h * 4)?;
        be.ds_gather_rows(d_x, d_idx, 0, d_xin, m, h)?;
        let bf16_sc = scratch.ensure_bf16(be, m * h.max(ei) * 2)?;
        experts[e].gate_proj.forward_dev(be, bf16_sc, d_xin, d_eg, m)?;
        experts[e].up_proj.forward_dev(be, bf16_sc, d_xin, d_eu, m)?;
        be.gemma_geglu_fwd(d_eg, d_eu, d_eg, m * ei)?;
        experts[e].down_proj.forward_dev(be, bf16_sc, d_eg, d_ey, m)?;
        be.ds_scatter_add_rows(d_ey, d_idx, d_wt, d_out, m, h)?;
    }
    Ok(())
}

/// Compact saved activations per Gemma layer for GPU-resident QLoRA backward pass.
struct GemmaLayerSaved {
    h_in: Vec<f32>,
    q_rot: Vec<f32>,
    k_rot: Vec<f32>,
    v_normed: Vec<f32>,
    ctx: Vec<f32>,
    lse: Vec<f32>,
    attn_out: Vec<f32>,
    res_ffn: Vec<f32>,
    mlp_out: Vec<f32>,
    moe_topk_idx: Vec<usize>,
    moe_topk_w: Vec<f32>,
    moe_router_probs: Vec<f32>,
    moe_router_unorm: Vec<f32>,
    moe_router_inv: Vec<f32>,
    moe_raw: Vec<f32>,
    ffn_comb: Vec<f32>,
    h_pre_ple: Vec<f32>,
    ple_proj: Vec<f32>,
}

/// GPU-resident Gemma training forward across a slice of layers (`d_hidden` returned in slot `70`).
#[allow(clippy::too_many_arguments)]
fn gemma_run_layers_train_dev<B: Backend>(
    be: &B,
    scratch: &mut DevScratch,
    cfg: &GemmaConfig,
    layers: &[DevGemmaLayer],
    layer_offset: usize,
    hidden_in: &[f32],
    ple_all: Option<&[f32]>,
    n_tok: usize,
    lora: Option<&[GemmaLoraLayer]>,
    lscale: f32,
    shared_kv: &mut [Option<(Vec<f32>, Vec<f32>)>; 2],
) -> BResult<(DPtr, Vec<GemmaLayerSaved>)> {
    let h = cfg.hidden_size;
    let nh = cfg.num_attention_heads;
    let eps = cfg.rms_norm_eps;
    let modes = cfg.kv_sharing_modes();
    let softcap_attn = cfg.attn_logit_softcapping.unwrap_or(0.0);
    let ones_h = vec![1.0f32; h];

    let d_hidden = scratch.upload_slot(be, 70, &hidden_in[..n_tok * h])?;
    let d_x_norm = scratch.slot(be, 71, n_tok * h * 4)?;
    let d_sub_out = scratch.slot(be, 72, n_tok * h * 4)?;
    let rope_tables = hoist_gemma_rope_tables(be, scratch, cfg, layer_offset, layers.len(), 0, n_tok)?;
    let mut saved = Vec::with_capacity(layers.len());

    for (local_i, layer) in layers.iter().enumerate() {
        let gi = layer_offset + local_i;
        let ll = lora.map(|s| &s[local_i]);
        let hd = cfg.layer_head_dim(gi);
        let nkv = cfg.layer_n_kv_heads(gi);
        let lt_idx = if cfg.is_sliding(gi) { 0 } else { 1 };
        let win = cfg.layer_sliding_window(gi);
        let (d_cos, d_sin) = rope_tables[lt_idx].unwrap();

        let h_in: Vec<f32> = download(be, d_hidden, n_tok * h)?;
        be.rmsnorm_fwd(d_hidden, layer.d_input_ln, d_x_norm, n_tok, h, eps)?;

        let d_q_raw = scratch.slot(be, 0, n_tok * nh * hd * 4)?;
        let d_q = scratch.slot(be, 1, n_tok * nh * hd * 4)?;
        layer.q_proj.forward_lora_dev(be, scratch, d_x_norm, d_q_raw, n_tok, ll.map(|l| &l.q_proj), lscale)?;
        be.headnorm_rope_fwd(d_q_raw, layer.d_q_norm, d_cos, d_sin, d_q, n_tok, nh, hd, n_tok, eps)?;
        let q_rot: Vec<f32> = download(be, d_q, n_tok * nh * hd)?;

        let (d_k, d_v, k_rot, v_normed) = if modes[gi] == KvShareMode::Reuse {
            let (ka, va) = shared_kv[lt_idx].as_ref().ok_or("gemma train: missing shared KV")?;
            let dk = scratch.upload_slot(be, 2, ka)?;
            let dv = scratch.upload_slot(be, 3, va)?;
            (dk, dv, ka.clone(), va.clone())
        } else {
            let d_k_raw = scratch.slot(be, 4, n_tok * nkv * hd * 4)?;
            let d_k_new = scratch.slot(be, 5, n_tok * nkv * hd * 4)?;
            layer.k_proj.as_ref().unwrap().forward_lora_dev(
                be, scratch, d_x_norm, d_k_raw, n_tok, ll.and_then(|l| l.k_proj.as_ref()), lscale,
            )?;
            let d_v_raw = if let Some(ref vp) = layer.v_proj {
                let p = scratch.slot(be, 6, n_tok * nkv * hd * 4)?;
                vp.forward_lora_dev(be, scratch, d_x_norm, p, n_tok, ll.and_then(|l| l.v_proj.as_ref()), lscale)?;
                p
            } else {
                d_k_raw
            };
            be.headnorm_rope_fwd(d_k_raw, layer.d_k_norm, d_cos, d_sin, d_k_new, n_tok, nkv, hd, n_tok, eps)?;
            let d_v_new = if cfg.has_v_norm {
                let p = scratch.slot(be, 7, n_tok * nkv * hd * 4)?;
                let d_ones = scratch.ones(be, hd)?;
                be.rmsnorm_fwd(d_v_raw, d_ones, p, n_tok * nkv, hd, eps)?;
                p
            } else {
                d_v_raw
            };
            let kr: Vec<f32> = download(be, d_k_new, n_tok * nkv * hd)?;
            let vn: Vec<f32> = download(be, d_v_new, n_tok * nkv * hd)?;
            if modes[gi] == KvShareMode::Store {
                shared_kv[lt_idx] = Some((kr.clone(), vn.clone()));
            }
            (d_k_new, d_v_new, kr, vn)
        };

        let d_ctx = scratch.slot(be, 8, n_tok * nh * hd * 4)?;
        let d_lse = scratch.slot(be, 9, n_tok * nh * 4)?;
        be.gemma_attn_fwd(
            d_q, d_k, d_v, d_ctx, d_lse, n_tok, n_tok, 0, nh, nkv, hd, cfg.attn_scale, win, softcap_attn,
        )?;
        let ctx: Vec<f32> = download(be, d_ctx, n_tok * nh * hd)?;
        let lse: Vec<f32> = download(be, d_lse, n_tok * nh)?;
        layer.o_proj.forward_lora_dev(be, scratch, d_ctx, d_sub_out, n_tok, ll.map(|l| &l.o_proj), lscale)?;
        let attn_out: Vec<f32> = if cfg.has_post_norms { download(be, d_sub_out, n_tok * h)? } else { Vec::new() };
        if cfg.has_post_norms {
            be.rmsnorm_fwd(d_sub_out, layer.d_post_attn_ln, d_x_norm, n_tok, h, eps)?;
            be.ds_axpy(d_x_norm, d_hidden, n_tok * h, 1.0)?;
        } else {
            be.ds_axpy(d_sub_out, d_hidden, n_tok * h, 1.0)?;
        }

        let res_ffn: Vec<f32> = download(be, d_hidden, n_tok * h)?;
        let pre_ffn_ln = if layer.d_pre_ffn_ln != 0 { layer.d_pre_ffn_ln } else { layer.d_post_attn_ln };
        be.rmsnorm_fwd(d_hidden, pre_ffn_ln, d_x_norm, n_tok, h, eps)?;
        let inter = layer.mlp.inter;
        let d_g = scratch.slot(be, 20, n_tok * inter * 4)?;
        let d_u = scratch.slot(be, 21, n_tok * inter * 4)?;
        layer.mlp.gate_proj.forward_lora_dev(be, scratch, d_x_norm, d_g, n_tok, ll.and_then(|l| l.gate_proj.as_ref()), lscale)?;
        layer.mlp.up_proj.forward_lora_dev(be, scratch, d_x_norm, d_u, n_tok, ll.and_then(|l| l.up_proj.as_ref()), lscale)?;
        be.gemma_geglu_fwd(d_g, d_u, d_g, n_tok * inter)?;
        layer.mlp.down_proj.forward_lora_dev(be, scratch, d_g, d_sub_out, n_tok, ll.and_then(|l| l.down_proj.as_ref()), lscale)?;

        let mut mlp_out = Vec::new();
        let mut moe_topk_idx = Vec::new();
        let mut moe_topk_w = Vec::new();
        let mut moe_router_probs = Vec::new();
        let mut moe_router_unorm = Vec::new();
        let mut moe_router_inv = Vec::new();
        let mut moe_raw = Vec::new();

        if let Some(ref moe) = layer.moe {
            mlp_out = download(be, d_sub_out, n_tok * h)?;
            let d_h1 = scratch.slot(be, 22, n_tok * h * 4)?;
            be.rmsnorm_fwd(d_sub_out, moe.d_post_ffn_ln_1, d_h1, n_tok, h, eps)?;
            moe_router_unorm = vec![0.0f32; n_tok * h];
            moe_router_inv = vec![0.0f32; n_tok];
            crate::model::rmsnorm_rows(&res_ffn, &ones_h, n_tok, h, eps, &mut moe_router_unorm, &mut moe_router_inv);
            let (idx, wts, probs) = gemma4_route_with_probs_cpu(
                &moe_router_unorm, &moe.router_scale, &moe.router_proj, &moe.per_expert_scale,
                n_tok, h, cfg.num_experts, cfg.top_k_experts,
            );
            moe_topk_idx = idx;
            moe_topk_w = wts;
            moe_router_probs = probs;
            be.rmsnorm_fwd(d_hidden, moe.d_pre_ffn_ln_2, d_x_norm, n_tok, h, eps)?;
            let d_mr = scratch.zero_slot(be, 23, n_tok * h * 4)?;
            gemma4_moe_experts_fwd_dev(be, scratch, d_x_norm, &moe.experts, &moe_topk_idx, &moe_topk_w, d_mr, n_tok, h, cfg.top_k_experts)?;
            moe_raw = download(be, d_mr, n_tok * h)?;
            let d_h2 = scratch.slot(be, 24, n_tok * h * 4)?;
            be.rmsnorm_fwd(d_mr, moe.d_post_ffn_ln_2, d_h2, n_tok, h, eps)?;
            be.copy_d2d(d_sub_out, d_h1, n_tok * h * 4)?;
            be.ds_axpy(d_h2, d_sub_out, n_tok * h, 1.0)?;
        }

        let ffn_comb = if layer.d_post_ffn_ln != 0 { download(be, d_sub_out, n_tok * h)? } else { Vec::new() };
        if layer.d_post_ffn_ln != 0 {
            be.rmsnorm_fwd(d_sub_out, layer.d_post_ffn_ln, d_x_norm, n_tok, h, eps)?;
            be.ds_axpy(d_x_norm, d_hidden, n_tok * h, 1.0)?;
        } else {
            be.ds_axpy(d_sub_out, d_hidden, n_tok * h, 1.0)?;
        }

        let mut h_pre_ple = Vec::new();
        let mut ple_proj = Vec::new();
        if let (Some(lple), Some(all_ple)) = (&layer.ple, ple_all) {
            h_pre_ple = download(be, d_hidden, n_tok * h)?;
            let pd = cfg.hidden_size_per_layer_input;
            let l = cfg.num_hidden_layers;
            let d_pg = scratch.slot(be, 25, n_tok * pd * 4)?;
            let bf16_sc = scratch.ensure_bf16(be, n_tok * h.max(pd) * 2)?;
            lple.input_gate.forward_dev(be, bf16_sc, d_hidden, d_pg, n_tok)?;
            let mut pli_slice = vec![0.0f32; n_tok * pd];
            for t in 0..n_tok {
                pli_slice[t * pd..(t + 1) * pd].copy_from_slice(&all_ple[(t * l + gi) * pd..(t * l + gi + 1) * pd]);
            }
            let d_pli = scratch.upload_slot(be, 26, &pli_slice)?;
            be.gemma_geglu_fwd(d_pg, d_pli, d_pg, n_tok * pd)?;
            let bf16_sc = scratch.ensure_bf16(be, n_tok * h.max(pd) * 2)?;
            lple.projection.forward_dev(be, bf16_sc, d_pg, d_sub_out, n_tok)?;
            ple_proj = download(be, d_sub_out, n_tok * h)?;
            be.rmsnorm_fwd(d_sub_out, lple.d_post_norm, d_x_norm, n_tok, h, eps)?;
            be.ds_axpy(d_x_norm, d_hidden, n_tok * h, 1.0)?;
        }

        if layer.layer_scalar != 1.0 {
            be.ds_axpy(d_hidden, d_hidden, n_tok * h, layer.layer_scalar - 1.0)?;
        }

        saved.push(GemmaLayerSaved {
            h_in, q_rot, k_rot, v_normed, ctx, lse, attn_out, res_ffn, mlp_out,
            moe_topk_idx, moe_topk_w, moe_router_probs, moe_router_unorm, moe_router_inv, moe_raw,
            ffn_comb, h_pre_ple, ple_proj,
        });
    }

    Ok((d_hidden, saved))
}

/// GPU-resident Gemma QLoRA backward pass (`d_dh` arrives in slot `70`, returns updated `d_dh` in slot `70`).
#[allow(clippy::too_many_arguments)]
fn gemma_run_layers_backward_dev<B: Backend>(
    be: &B,
    scratch: &mut DevScratch,
    cfg: &GemmaConfig,
    layers: &[DevGemmaLayer],
    layer_offset: usize,
    saved: &[GemmaLayerSaved],
    ple_all: Option<&[f32]>,
    d_dh: DPtr,
    n_tok: usize,
    lora: Option<&[GemmaLoraLayer]>,
    mut grads: Option<&mut [GemmaLoraLayer]>,
    lscale: f32,
    shared_dkv: &mut [Option<(Vec<f32>, Vec<f32>)>; 2],
) -> BResult<DPtr> {
    let h = cfg.hidden_size;
    let nh = cfg.num_attention_heads;
    let eps = cfg.rms_norm_eps;
    let modes = cfg.kv_sharing_modes();
    let softcap_attn = cfg.attn_logit_softcapping.unwrap_or(0.0);
    let ones_h = vec![1.0f32; h];
    let rope_tables = hoist_gemma_rope_tables(be, scratch, cfg, layer_offset, layers.len(), 0, n_tok)?;

    for local_i in (0..layers.len()).rev() {
        let gi = layer_offset + local_i;
        let layer = &layers[local_i];
        let s = &saved[local_i];
        let ll = lora.map(|sl| &sl[local_i]);
        let mut gl = grads.as_deref_mut().map(|sl| &mut sl[local_i]);
        let hd = cfg.layer_head_dim(gi);
        let nkv = cfg.layer_n_kv_heads(gi);
        let lt_idx = if cfg.is_sliding(gi) { 0 } else { 1 };
        let win = cfg.layer_sliding_window(gi);
        let (d_cos, d_sin) = rope_tables[lt_idx].unwrap();

        if layer.layer_scalar != 1.0 {
            be.ds_axpy(d_dh, d_dh, n_tok * h, layer.layer_scalar - 1.0)?;
        }

        // 1. Backward PLE
        if let (Some(lple), Some(all_ple)) = (&layer.ple, ple_all) {
            let pd = cfg.hidden_size_per_layer_input;
            let l = cfg.num_hidden_layers;
            let d_pp = scratch.upload_slot(be, 25, &s.ple_proj)?;
            let d_dpp = scratch.slot(be, 26, n_tok * h * 4)?;
            be.rmsnorm_bwd(d_pp, lple.d_post_norm, d_dh, d_dpp, n_tok, h, eps, false)?;
            let d_dgated = scratch.slot(be, 27, n_tok * pd * 4)?;
            let bf16_sc = scratch.ensure_bf16(be, n_tok * h.max(pd) * 2)?;
            lple.projection.backward_dx_dev(be, bf16_sc, d_dpp, d_dgated, n_tok, false)?;
            // Recompute gate_pre = input_gate(h_pre_ple)
            let d_hpp = scratch.upload_slot(be, 28, &s.h_pre_ple)?;
            let d_gp = scratch.slot(be, 29, n_tok * pd * 4)?;
            let bf16_sc = scratch.ensure_bf16(be, n_tok * h.max(pd) * 2)?;
            lple.input_gate.forward_dev(be, bf16_sc, d_hpp, d_gp, n_tok)?;
            let mut pli_slice = vec![0.0f32; n_tok * pd];
            for t in 0..n_tok {
                pli_slice[t * pd..(t + 1) * pd].copy_from_slice(&all_ple[(t * l + gi) * pd..(t * l + gi + 1) * pd]);
            }
            let d_pli = scratch.upload_slot(be, 30, &pli_slice)?;
            let d_dgp = scratch.slot(be, 31, n_tok * pd * 4)?;
            let d_dpli_unused = scratch.slot(be, 32, n_tok * pd * 4)?;
            be.gemma_geglu_bwd(d_dgated, d_gp, d_pli, d_dgp, d_dpli_unused, n_tok * pd)?;
            let bf16_sc = scratch.ensure_bf16(be, n_tok * h.max(pd) * 2)?;
            lple.input_gate.backward_dx_dev(be, bf16_sc, d_dgp, d_dh, n_tok, true)?;
        }

        // 2. Backward FFN (post_ffn_ln + parallel MoE + dense GeGLU MLP)
        let d_dffn_comb = scratch.slot(be, 74, n_tok * h * 4)?;
        if layer.d_post_ffn_ln != 0 {
            let d_fc = scratch.upload_slot(be, 73, &s.ffn_comb)?;
            be.rmsnorm_bwd(d_fc, layer.d_post_ffn_ln, d_dh, d_dffn_comb, n_tok, h, eps, false)?;
        } else {
            be.copy_d2d(d_dffn_comb, d_dh, n_tok * h * 4)?;
        }

        let d_res_ffn = scratch.upload_slot(be, 73, &s.res_ffn)?;
        let d_dmlp_out = if let Some(ref moe) = layer.moe {
            let d_dm = scratch.slot(be, 75, n_tok * h * 4)?;
            let d_mo = scratch.upload_slot(be, 22, &s.mlp_out)?;
            be.rmsnorm_bwd(d_mo, moe.d_post_ffn_ln_1, d_dffn_comb, d_dm, n_tok, h, eps, false)?;

            let d_mr = scratch.upload_slot(be, 23, &s.moe_raw)?;
            let d_dmr = scratch.slot(be, 24, n_tok * h * 4)?;
            be.rmsnorm_bwd(d_mr, moe.d_post_ffn_ln_2, d_dffn_comb, d_dmr, n_tok, h, eps, false)?;

            // Recompute moe_in = pre_ffn_ln_2(res_ffn) on GPU
            let d_moe_in = scratch.slot(be, 71, n_tok * h * 4)?;
            be.rmsnorm_fwd(d_res_ffn, moe.d_pre_ffn_ln_2, d_moe_in, n_tok, h, eps)?;
            let d_dmoe_in = scratch.zero_slot(be, 25, n_tok * h * 4)?;
            let dtopk_w = gemma4_moe_experts_bwd_dev(
                be, scratch, d_moe_in, d_dmr, &moe.experts, &s.moe_topk_idx, &s.moe_topk_w, d_dmoe_in, n_tok, h, cfg.top_k_experts,
            )?;
            be.rmsnorm_bwd(d_res_ffn, moe.d_pre_ffn_ln_2, d_dmoe_in, d_dh, n_tok, h, eps, true)?;
            let dx_router = gemma4_route_bwd_cpu(
                &s.res_ffn, &ones_h, &s.moe_router_inv, &s.moe_router_unorm,
                &moe.router_scale, &moe.router_proj, &moe.per_expert_scale,
                &s.moe_router_probs, &s.moe_topk_idx, &dtopk_w, n_tok, h, cfg.num_experts, cfg.top_k_experts,
            );
            let d_dxr = scratch.upload_slot(be, 26, &dx_router)?;
            be.ds_axpy(d_dxr, d_dh, n_tok * h, 1.0)?;
            d_dm
        } else {
            d_dffn_comb
        };

        // Dense GeGLU MLP backward (recompute ffn_in, gate, up, act on GPU)
        let pre_ffn_ln = if layer.d_pre_ffn_ln != 0 { layer.d_pre_ffn_ln } else { layer.d_post_attn_ln };
        let d_ffn_in = scratch.slot(be, 71, n_tok * h * 4)?;
        be.rmsnorm_fwd(d_res_ffn, pre_ffn_ln, d_ffn_in, n_tok, h, eps)?;
        let inter = layer.mlp.inter;
        let d_g = scratch.slot(be, 20, n_tok * inter * 4)?;
        let d_u = scratch.slot(be, 21, n_tok * inter * 4)?;
        let d_act = scratch.slot(be, 22, n_tok * inter * 4)?;
        layer.mlp.gate_proj.forward_lora_dev(be, scratch, d_ffn_in, d_g, n_tok, ll.and_then(|l| l.gate_proj.as_ref()), lscale)?;
        layer.mlp.up_proj.forward_lora_dev(be, scratch, d_ffn_in, d_u, n_tok, ll.and_then(|l| l.up_proj.as_ref()), lscale)?;
        be.gemma_geglu_fwd(d_g, d_u, d_act, n_tok * inter)?;

        let d_dact = scratch.slot(be, 23, n_tok * inter * 4)?;
        layer.mlp.down_proj.backward_lora_recompute_dev(
            be, scratch, d_act, d_dmlp_out, d_dact, n_tok,
            ll.and_then(|l| l.down_proj.as_ref()),
            gl.as_deref_mut().and_then(|g| g.down_proj.as_mut()),
            lscale, false,
        )?;
        let d_dg = scratch.slot(be, 24, n_tok * inter * 4)?;
        let d_du = scratch.slot(be, 25, n_tok * inter * 4)?;
        be.gemma_geglu_bwd(d_dact, d_g, d_u, d_dg, d_du, n_tok * inter)?;
        let d_dffn_in = scratch.slot(be, 26, n_tok * h * 4)?;
        layer.mlp.gate_proj.backward_lora_recompute_dev(
            be, scratch, d_ffn_in, d_dg, d_dffn_in, n_tok,
            ll.and_then(|l| l.gate_proj.as_ref()),
            gl.as_deref_mut().and_then(|g| g.gate_proj.as_mut()),
            lscale, false,
        )?;
        layer.mlp.up_proj.backward_lora_recompute_dev(
            be, scratch, d_ffn_in, d_du, d_dffn_in, n_tok,
            ll.and_then(|l| l.up_proj.as_ref()),
            gl.as_deref_mut().and_then(|g| g.up_proj.as_mut()),
            lscale, true,
        )?;
        be.rmsnorm_bwd(d_res_ffn, pre_ffn_ln, d_dffn_in, d_dh, n_tok, h, eps, true)?;

        // 3. Backward attention
        let d_dattn_out = scratch.slot(be, 74, n_tok * h * 4)?;
        if cfg.has_post_norms {
            let d_ao = scratch.upload_slot(be, 73, &s.attn_out)?;
            be.rmsnorm_bwd(d_ao, layer.d_post_attn_ln, d_dh, d_dattn_out, n_tok, h, eps, false)?;
        } else {
            be.copy_d2d(d_dattn_out, d_dh, n_tok * h * 4)?;
        }
        let d_ctx = scratch.upload_slot(be, 8, &s.ctx)?;
        let d_dctx = scratch.slot(be, 9, n_tok * nh * hd * 4)?;
        layer.o_proj.backward_lora_recompute_dev(
            be, scratch, d_ctx, d_dattn_out, d_dctx, n_tok,
            ll.map(|l| &l.o_proj),
            gl.as_deref_mut().map(|g| &mut g.o_proj),
            lscale, false,
        )?;

        let d_q = scratch.upload_slot(be, 1, &s.q_rot)?;
        let d_k = scratch.upload_slot(be, 2, &s.k_rot)?;
        let d_v = scratch.upload_slot(be, 3, &s.v_normed)?;
        let d_lse = scratch.upload_slot(be, 10, &s.lse)?;
        let d_dq = scratch.slot(be, 11, n_tok * nh * hd * 4)?;
        let d_dk = scratch.zero_slot(be, 12, n_tok * nkv * hd * 4)?;
        let d_dv = scratch.zero_slot(be, 13, n_tok * nkv * hd * 4)?;
        be.gemma_attn_bwd(
            d_q, d_k, d_v, d_ctx, d_lse, d_dctx, d_dq, d_dk, d_dv,
            n_tok, n_tok, 0, nh, nkv, hd, cfg.attn_scale, win, softcap_attn,
        )?;

        // Recompute x_norm = input_ln(h_in) and q_raw / k_raw / v_raw on GPU
        let d_h_in = scratch.upload_slot(be, 73, &s.h_in)?;
        let d_x_norm = scratch.slot(be, 71, n_tok * h * 4)?;
        be.rmsnorm_fwd(d_h_in, layer.d_input_ln, d_x_norm, n_tok, h, eps)?;

        let d_q_raw = scratch.slot(be, 0, n_tok * nh * hd * 4)?;
        layer.q_proj.forward_lora_dev(be, scratch, d_x_norm, d_q_raw, n_tok, ll.map(|l| &l.q_proj), lscale)?;
        let d_dq_raw = scratch.slot(be, 14, n_tok * nh * hd * 4)?;
        be.headnorm_rope_bwd(d_q_raw, layer.d_q_norm, d_cos, d_sin, d_dq, d_dq_raw, n_tok, nh, hd, n_tok, eps)?;
        let d_dx_norm = scratch.slot(be, 15, n_tok * h * 4)?;
        layer.q_proj.backward_lora_recompute_dev(
            be, scratch, d_x_norm, d_dq_raw, d_dx_norm, n_tok,
            ll.map(|l| &l.q_proj),
            gl.as_deref_mut().map(|g| &mut g.q_proj),
            lscale, false,
        )?;

        if modes[gi] == KvShareMode::Reuse {
            let dkh: Vec<f32> = download(be, d_dk, n_tok * nkv * hd)?;
            let dvh: Vec<f32> = download(be, d_dv, n_tok * nkv * hd)?;
            match &mut shared_dkv[lt_idx] {
                Some((ak, av)) => {
                    for (a, &b) in ak.iter_mut().zip(dkh.iter()) { *a += b; }
                    for (a, &b) in av.iter_mut().zip(dvh.iter()) { *a += b; }
                }
                None => shared_dkv[lt_idx] = Some((dkh, dvh)),
            }
        } else {
            if modes[gi] == KvShareMode::Store {
                if let Some((ak, av)) = shared_dkv[lt_idx].take() {
                    let d_ak = scratch.upload_slot(be, 16, &ak)?;
                    let d_av = scratch.upload_slot(be, 17, &av)?;
                    be.ds_axpy(d_ak, d_dk, n_tok * nkv * hd, 1.0)?;
                    be.ds_axpy(d_av, d_dv, n_tok * nkv * hd, 1.0)?;
                }
            }
            let d_k_raw = scratch.slot(be, 4, n_tok * nkv * hd * 4)?;
            layer.k_proj.as_ref().unwrap().forward_lora_dev(
                be, scratch, d_x_norm, d_k_raw, n_tok, ll.and_then(|l| l.k_proj.as_ref()), lscale,
            )?;
            let d_dk_raw = scratch.slot(be, 16, n_tok * nkv * hd * 4)?;
            be.headnorm_rope_bwd(d_k_raw, layer.d_k_norm, d_cos, d_sin, d_dk, d_dk_raw, n_tok, nkv, hd, n_tok, eps)?;

            let d_v_raw = if let Some(ref vp) = layer.v_proj {
                let p = scratch.slot(be, 6, n_tok * nkv * hd * 4)?;
                vp.forward_lora_dev(be, scratch, d_x_norm, p, n_tok, ll.and_then(|l| l.v_proj.as_ref()), lscale)?;
                p
            } else {
                d_k_raw
            };
            let d_dv_raw = if cfg.has_v_norm {
                let p = scratch.slot(be, 17, n_tok * nkv * hd * 4)?;
                let d_ones = scratch.ones(be, hd)?;
                be.rmsnorm_bwd(d_v_raw, d_ones, d_dv, p, n_tok * nkv, hd, eps, false)?;
                p
            } else {
                d_dv
            };

            if let Some(ref vp) = layer.v_proj {
                vp.backward_lora_recompute_dev(
                    be, scratch, d_x_norm, d_dv_raw, d_dx_norm, n_tok,
                    ll.and_then(|l| l.v_proj.as_ref()),
                    gl.as_deref_mut().and_then(|g| g.v_proj.as_mut()),
                    lscale, true,
                )?;
            } else {
                // attention_k_eq_v
                be.ds_axpy(d_dv_raw, d_dk_raw, n_tok * nkv * hd, 1.0)?;
            }
            layer.k_proj.as_ref().unwrap().backward_lora_recompute_dev(
                be, scratch, d_x_norm, d_dk_raw, d_dx_norm, n_tok,
                ll.and_then(|l| l.k_proj.as_ref()),
                gl.as_deref_mut().and_then(|g| g.k_proj.as_mut()),
                lscale, true,
            )?;
        }

        be.rmsnorm_bwd(d_h_in, layer.d_input_ln, d_dx_norm, d_dh, n_tok, h, eps, true)?;
    }
    Ok(d_dh)
}

#[allow(clippy::too_many_arguments)]
fn gemma4_moe_experts_bwd_dev<B: Backend>(
    be: &B,
    scratch: &mut DevScratch,
    d_x: DPtr,
    d_dout: DPtr,
    experts: &[DevGemmaMlp],
    topk_idx: &[usize],
    topk_w: &[f32],
    d_dx: DPtr,
    n_tok: usize,
    h: usize,
    top_k: usize,
) -> BResult<Vec<f32>> {
    let ne = experts.len();
    let mut buckets: Vec<Vec<(usize, usize, f32)>> = vec![Vec::new(); ne];
    for t in 0..n_tok {
        for k in 0..top_k {
            buckets[topk_idx[t * top_k + k]].push((t, k, topk_w[t * top_k + k]));
        }
    }
    let mut dtopk_w = vec![0.0f32; n_tok * top_k];
    for (e, b) in buckets.iter().enumerate() {
        if b.is_empty() {
            continue;
        }
        let m = b.len();
        let ei = experts[e].inter;
        let idxs: Vec<i32> = b.iter().map(|p| p.0 as i32).collect();
        let wts: Vec<f32> = b.iter().map(|p| p.2).collect();
        let d_idx = scratch.upload_slot(be, 30, &idxs)?;
        let d_wt = scratch.upload_slot(be, 31, &wts)?;
        let d_xin = scratch.slot(be, 32, m * h * 4)?;
        let d_eg = scratch.slot(be, 33, m * ei * 4)?;
        let d_eu = scratch.slot(be, 34, m * ei * 4)?;
        let d_eact = scratch.slot(be, 35, m * ei * 4)?;
        let d_ey = scratch.slot(be, 36, m * h * 4)?;
        be.ds_gather_rows(d_x, d_idx, 0, d_xin, m, h)?;
        let bf16_sc = scratch.ensure_bf16(be, m * h.max(ei) * 2)?;
        experts[e].gate_proj.forward_dev(be, bf16_sc, d_xin, d_eg, m)?;
        experts[e].up_proj.forward_dev(be, bf16_sc, d_xin, d_eu, m)?;
        be.gemma_geglu_fwd(d_eg, d_eu, d_eact, m * ei)?;
        experts[e].down_proj.forward_dev(be, bf16_sc, d_eact, d_ey, m)?;

        let d_dot = scratch.slot(be, 37, m * 4)?;
        be.ds_row_dot_gather(d_dout, d_idx, d_ey, d_dot, m, h)?;
        let dots: Vec<f32> = download(be, d_dot, m)?;
        for (i, &(t, k, _)) in b.iter().enumerate() {
            dtopk_w[t * top_k + k] = dots[i];
        }

        let d_dy_sc = scratch.slot(be, 38, m * h * 4)?;
        be.ds_gather_rows(d_dout, d_idx, d_wt, d_dy_sc, m, h)?;
        let d_dact = scratch.slot(be, 39, m * ei * 4)?;
        experts[e].down_proj.backward_dx_dev(be, bf16_sc, d_dy_sc, d_dact, m, false)?;
        let d_dg = scratch.slot(be, 40, m * ei * 4)?;
        let d_du = scratch.slot(be, 41, m * ei * 4)?;
        be.gemma_geglu_bwd(d_dact, d_eg, d_eu, d_dg, d_du, m * ei)?;
        let d_dx_e = scratch.slot(be, 42, m * h * 4)?;
        experts[e].gate_proj.backward_dx_dev(be, bf16_sc, d_dg, d_dx_e, m, false)?;
        experts[e].up_proj.backward_dx_dev(be, bf16_sc, d_du, d_dx_e, m, true)?;
        be.ds_scatter_add_rows(d_dx_e, d_idx, 0, d_dx, m, h)?;
    }
    Ok(dtopk_w)
}

// ================================================================================================
// Prefix KV Cache & Multi-LoRA Registry for Gemma
// ================================================================================================

struct GemmaPrefixEntry {
    adapter_id: u64,
    tokens: Vec<u32>,
    kv: GemmaKvCache,
    last_logits: Vec<f32>,
    bytes: usize,
}

struct GemmaPrefixCache {
    max_entries: usize,
    max_bytes: usize,
    total_bytes: usize,
    entries: VecDeque<GemmaPrefixEntry>,
    stats: DeepSeekPrefixCacheStats,
}

impl GemmaPrefixCache {
    fn with_budget_mb(max_entries: usize, max_mb: usize) -> Self {
        Self {
            max_entries,
            max_bytes: max_mb.saturating_mul(1024 * 1024),
            total_bytes: 0,
            entries: VecDeque::new(),
            stats: DeepSeekPrefixCacheStats::default(),
        }
    }

    fn set_budget_mb(&mut self, max_mb: usize) {
        self.max_bytes = max_mb.saturating_mul(1024 * 1024);
        if self.max_bytes == 0 {
            self.clear();
        } else {
            self.evict_if_needed();
        }
    }

    fn clear(&mut self) {
        self.entries.clear();
        self.total_bytes = 0;
    }

    fn stats(&self) -> DeepSeekPrefixCacheStats {
        let mut s = self.stats;
        s.entries = self.entries.len();
        s.bytes = self.total_bytes;
        s
    }

    fn evict_if_needed(&mut self) {
        while self.entries.len() > self.max_entries || self.total_bytes > self.max_bytes {
            if let Some(old) = self.entries.pop_front() {
                self.total_bytes = self.total_bytes.saturating_sub(old.bytes);
            } else {
                break;
            }
        }
    }

    fn longest_prefix_match(&mut self, adapter_id: u64, prompt: &[u32]) -> Option<(usize, GemmaKvCache, Option<Vec<f32>>)> {
        if self.max_bytes == 0 || prompt.is_empty() {
            return None;
        }
        let mut best: Option<(usize, usize)> = None;
        for (idx, e) in self.entries.iter().enumerate() {
            if e.adapter_id == adapter_id && e.tokens.len() <= prompt.len() && prompt.starts_with(&e.tokens) {
                if best.is_none_or(|(_, bl)| e.tokens.len() > bl) {
                    best = Some((idx, e.tokens.len()));
                }
            }
        }
        if let Some((idx, mlen)) = best {
            let entry = self.entries.remove(idx).unwrap();
            let kv = entry.kv.clone();
            let exact = if mlen == prompt.len() { Some(entry.last_logits.clone()) } else { None };
            self.entries.push_back(entry);
            self.stats.hits += 1;
            self.stats.saved_prefill_tokens += mlen as u64;
            Some((mlen, kv, exact))
        } else {
            self.stats.misses += 1;
            None
        }
    }

    fn insert(&mut self, adapter_id: u64, tokens: Vec<u32>, kv: GemmaKvCache, last_logits: Vec<f32>) {
        if self.max_bytes == 0 || tokens.is_empty() {
            return;
        }
        let bytes = kv.memory_bytes() + last_logits.len() * 4 + tokens.len() * 4;
        if bytes > self.max_bytes {
            return;
        }
        if let Some(pos) = self.entries.iter().position(|e| e.adapter_id == adapter_id && e.tokens == tokens) {
            if let Some(old) = self.entries.remove(pos) {
                self.total_bytes = self.total_bytes.saturating_sub(old.bytes);
            }
        }
        self.total_bytes += bytes;
        self.entries.push_back(GemmaPrefixEntry { adapter_id, tokens, kv, last_logits, bytes });
        self.evict_if_needed();
    }
}

struct GemmaLoraRegistry {
    next_id: u64,
    active_id: u64,
    active_name: Option<String>,
    adapters: HashMap<String, (u64, GemmaLoraSet)>,
}

impl GemmaLoraRegistry {
    fn new() -> Self {
        Self { next_id: 1, active_id: 0, active_name: None, adapters: HashMap::new() }
    }
    fn allocate_ephemeral_id(&mut self) -> u64 {
        let id = self.next_id;
        self.next_id += 1;
        id
    }
    fn register(&mut self, name: &str, set: GemmaLoraSet) -> Result<u64, String> {
        let key = name.trim();
        if key.is_empty() || key == "base" {
            return Err("adapter name cannot be empty or 'base'".into());
        }
        let id = self.next_id;
        self.next_id += 1;
        self.adapters.insert(key.to_string(), (id, set));
        Ok(id)
    }
    fn get(&self, name: &str) -> Option<(u64, &GemmaLoraSet)> {
        self.adapters.get(name).map(|(id, a)| (*id, a))
    }
    fn set_active(&mut self, id: u64, name: Option<String>) {
        self.active_id = id;
        self.active_name = name;
    }
    fn registered_names(&self) -> Vec<String> {
        let mut names: Vec<String> = self.adapters.keys().cloned().collect();
        names.sort();
        names
    }
}

/// Compute GPU-resident layer-major PLE `[L, n_tok, pd]` directly into scratch slot `80` (0 D2H, 0 per-layer H2D!).
fn compute_ple_layer_major_dev<B: Backend>(
    be: &B,
    scratch: &mut DevScratch,
    cfg: &GemmaConfig,
    ple: &DevGemmaPleModel,
    tokens: &[u32],
    inputs_embeds: &[f32],
) -> BResult<DPtr> {
    let n_tok = tokens.len();
    let h = cfg.hidden_size;
    let l = cfg.num_hidden_layers;
    let pd = cfg.hidden_size_per_layer_input;
    let lpd = l * pd;
    let ple_emb_scale = (pd as f32).sqrt();
    let mut tok_ple = vec![0.0f32; n_tok * lpd];
    for (t, &tok) in tokens.iter().enumerate() {
        let tid = (tok as usize).min(cfg.vocab_size_per_layer_input - 1);
        let src = &ple.embed_tokens_per_layer_bf16[tid * lpd..(tid + 1) * lpd];
        let dst = &mut tok_ple[t * lpd..(t + 1) * lpd];
        for (d, &s) in dst.iter_mut().zip(src.iter()) {
            *d = bf16_to_f32(s) * ple_emb_scale;
        }
    }
    let scale = (h as f32).powf(-0.5);
    let scaled_emb: Vec<f32> = inputs_embeds.iter().map(|&x| x * scale).collect();
    let d_in = scratch.upload_slot(be, 60, &scaled_emb)?;
    let d_proj = scratch.slot(be, 61, n_tok * lpd * 4)?;
    let bf16_sc = scratch.ensure_bf16(be, n_tok * h.max(lpd) * 2)?;
    ple.per_layer_model_projection.forward_dev(be, bf16_sc, d_in, d_proj, n_tok)?;
    let d_tok_ple = scratch.upload_slot(be, 64, &tok_ple)?;
    let d_ple_lm = scratch.slot(be, 80, n_tok * lpd * 4)?;
    let inv_sqrt2 = std::f32::consts::FRAC_1_SQRT_2;
    if n_tok == 1 {
        // For decode (n_tok == 1), [1, L, pd] == [L, 1, pd]: compute directly into slot 80 with zero transpose!
        be.rmsnorm_fwd(d_proj, ple.d_per_layer_projection_norm, d_ple_lm, l, pd, cfg.rms_norm_eps)?;
        be.ds_axpy(d_tok_ple, d_ple_lm, lpd, 1.0)?;
        be.ds_axpy(d_ple_lm, d_ple_lm, lpd, inv_sqrt2 - 1.0)?;
    } else {
        let d_norm = scratch.slot(be, 62, n_tok * lpd * 4)?;
        be.rmsnorm_fwd(d_proj, ple.d_per_layer_projection_norm, d_norm, n_tok * l, pd, cfg.rms_norm_eps)?;
        be.ds_axpy(d_tok_ple, d_norm, n_tok * lpd, 1.0)?;
        be.ds_axpy(d_norm, d_norm, n_tok * lpd, inv_sqrt2 - 1.0)?;
        for gi in 0..l {
            be.ds_copy_2d(
                d_norm + (gi * pd * 4) as u64,
                d_ple_lm + (gi * n_tok * pd * 4) as u64,
                n_tok,
                pd,
                lpd,
                pd,
            )?;
        }
    }
    Ok(d_ple_lm)
}

/// Compute token-major PLE `[n_tok, L, pd]` on host (used by training backward & multi-GPU GPipe).
fn compute_ple_on_dev<B: Backend>(
    be: &B,
    scratch: &mut DevScratch,
    cfg: &GemmaConfig,
    ple: &DevGemmaPleModel,
    tokens: &[u32],
    inputs_embeds: &[f32],
) -> BResult<Vec<f32>> {
    let n_tok = tokens.len();
    let h = cfg.hidden_size;
    let l = cfg.num_hidden_layers;
    let pd = cfg.hidden_size_per_layer_input;
    let lpd = l * pd;
    let ple_emb_scale = (pd as f32).sqrt();
    let mut tok_ple = vec![0.0f32; n_tok * lpd];
    for (t, &tok) in tokens.iter().enumerate() {
        let tid = (tok as usize).min(cfg.vocab_size_per_layer_input - 1);
        let src = &ple.embed_tokens_per_layer_bf16[tid * lpd..(tid + 1) * lpd];
        let dst = &mut tok_ple[t * lpd..(t + 1) * lpd];
        for (d, &s) in dst.iter_mut().zip(src.iter()) {
            *d = bf16_to_f32(s) * ple_emb_scale;
        }
    }
    let scale = (h as f32).powf(-0.5);
    let scaled_emb: Vec<f32> = inputs_embeds.iter().map(|&x| x * scale).collect();
    let d_in = scratch.upload_slot(be, 60, &scaled_emb)?;
    let d_proj = scratch.slot(be, 61, n_tok * lpd * 4)?;
    let bf16_sc = scratch.ensure_bf16(be, n_tok * h.max(lpd) * 2)?;
    ple.per_layer_model_projection.forward_dev(be, bf16_sc, d_in, d_proj, n_tok)?;
    let d_norm = scratch.slot(be, 62, n_tok * lpd * 4)?;
    be.rmsnorm_fwd(d_proj, ple.d_per_layer_projection_norm, d_norm, n_tok * l, pd, cfg.rms_norm_eps)?;
    let mut proj_norm: Vec<f32> = download(be, d_norm, n_tok * lpd)?;
    let inv_sqrt2 = std::f32::consts::FRAC_1_SQRT_2;
    for (p, &tk) in proj_norm.iter_mut().zip(tok_ple.iter()) {
        *p = (*p + tk) * inv_sqrt2;
    }
    Ok(proj_norm)
}

// ================================================================================================
// Single-Device GemmaBackendRunner<B>
// ================================================================================================

/// Quantized single-device Gemma 1/2/3/4 runner generic over `Backend` (`HostBackend` or `CudaBackend`).
/// Request admitted dynamically mid-decode into [`GemmaBackendRunner::generate_batch_continuous`].
pub struct GemmaBatchReq<'a> {
    pub prompt: Vec<u32>,
    pub max_new: usize,
    pub sampler: SamplerConfig,
    pub seed: u64,
    pub stops: Vec<u32>,
    pub on_token: Box<dyn FnMut(u32) -> bool + 'a>,
    pub on_done: Option<Box<dyn FnOnce(Result<(), String>) + 'a>>,
}

pub struct GemmaBackendRunner<B: Backend> {
    pub be: B,
    pub cfg: GemmaConfig,
    pub linear_format: LinearFormat,
    embed_tokens_bf16: Vec<u16>,
    layers: Vec<DevGemmaLayer>,
    d_norm: DPtr,
    d_lm_head: DevLinear,
    ple: Option<DevGemmaPleModel>,
    allocs: Vec<DPtr>,
    scratch: DevScratch,
    gpu_kv: GemmaGpuKvCache,
    decode_graph_greedy: Option<(u64, u64, u64, u64)>, // (kv_epoch, scratch_epoch, lora_epoch, exec_handle)
    decode_graph_logits: Option<(u64, u64, u64, u64)>, // (kv_epoch, scratch_epoch, lora_epoch, exec_handle)
    graph_failed: bool,
    pub lora: Option<GemmaLoraSet>,
    lora_enabled: bool,
    dev_lora: Option<DevGemmaLoraSet>,
    dev_lora_dirty: bool,
    dev_lora_epoch: u64,
    lora_registry: GemmaLoraRegistry,
    adam: Option<GemmaAdamState>,
    prefix_cache: GemmaPrefixCache,
}

impl<B: Backend> Drop for GemmaBackendRunner<B> {
    fn drop(&mut self) {
        self.clear_decode_graphs();
        if let Some(ref mut dl) = self.dev_lora {
            dl.free_all(&self.be);
        }
        self.gpu_kv.free_all(&self.be);
        self.scratch.free_all(&self.be);
        for &p in &self.allocs {
            self.be.free(p);
        }
    }
}

impl<B: Backend> GemmaBackendRunner<B> {
    /// Load a Gemma `.hsfq` checkpoint onto device 0 of `be`.
    pub fn load_hsfq(be: B, path: &Path) -> Result<Self, String> {
        be.set_device(0)?;
        let f = StFile::open(path)?;
        if f.metadata.get("format").map(|s| s.as_str()) != Some(HSFQ_GEMMA_FORMAT) {
            return Err(format!("{}: not a Gemma hsfq file", path.display()));
        }
        let cfg = GemmaConfig::from_json_str(f.metadata.get("config_json").ok_or("gemma hsfq: missing config_json")?)?;
        let linear_format = LinearFormat::parse(f.metadata.get("linear_format").map(|s| s.as_str()).unwrap_or("nf4"))?;
        let add1 = cfg.norm_add_one;

        let embed_tokens_bf16 = read_bf16_u16_fast(&f, "model.embed_tokens.weight")?;
        let mut allocs = Vec::new();
        let d_norm = upload_f32_vec(&be, &adj_norm_vec(f.read_f32("model.norm.weight")?, add1), &mut allocs)?;
        let prefer_bf16 = !be.is_exact() && linear_format != LinearFormat::F32;
        let d_lm_head = if f.info("lm_head.weight").is_some() {
            if prefer_bf16 {
                let lm_bf16 = read_bf16_u16_fast(&f, "lm_head.weight")?;
                DevLinear::from_bf16_slice(&be, &lm_bf16, cfg.vocab_size, cfg.hidden_size, &mut allocs)?
            } else {
                let lm_f32 = f.read_f32("lm_head.weight")?;
                DevLinear::from_f32_dense(&be, &lm_f32, cfg.vocab_size, cfg.hidden_size, false, &mut allocs)?
            }
        } else if prefer_bf16 {
            DevLinear::from_bf16_slice(&be, &embed_tokens_bf16, cfg.vocab_size, cfg.hidden_size, &mut allocs)?
        } else {
            let emb_f32 = f.read_f32("model.embed_tokens.weight")?;
            DevLinear::from_f32_dense(&be, &emb_f32, cfg.vocab_size, cfg.hidden_size, false, &mut allocs)?
        };
        let ple = if cfg.hidden_size_per_layer_input > 0 {
            let pd = cfg.hidden_size_per_layer_input;
            let lpd = cfg.num_hidden_layers * pd;
            let ple_emb_bf16 = read_bf16_u16_fast(&f, "model.embed_tokens_per_layer.weight")?;
            let proj_lin = read_hsfq_linear(&f, "model.per_layer_model_projection.weight", lpd, cfg.hidden_size)?;
            let per_layer_model_projection = DevLinear::upload(&be, &proj_lin, &mut allocs)?;
            let d_per_layer_projection_norm = upload_f32_vec(
                &be,
                &adj_norm_vec(f.read_f32("model.per_layer_projection_norm.weight")?, add1),
                &mut allocs,
            )?;
            Some(DevGemmaPleModel {
                embed_tokens_per_layer_bf16: ple_emb_bf16,
                per_layer_model_projection,
                d_per_layer_projection_norm,
            })
        } else {
            None
        };

        let mut layers = Vec::with_capacity(cfg.num_hidden_layers);
        for li in 0..cfg.num_hidden_layers {
            layers.push(load_dev_gemma_layer_hsfq(&be, &f, &cfg, li, &mut allocs)?);
        }
        let n_layers = layers.len();
        Ok(Self {
            be,
            cfg,
            linear_format,
            embed_tokens_bf16,
            layers,
            d_norm,
            d_lm_head,
            ple,
            allocs,
            scratch: DevScratch::new(),
            gpu_kv: GemmaGpuKvCache::new(n_layers),
            decode_graph_greedy: None,
            decode_graph_logits: None,
            graph_failed: false,
            lora: None,
            lora_enabled: true,
            dev_lora: None,
            dev_lora_dirty: false,
            dev_lora_epoch: 0,
            lora_registry: GemmaLoraRegistry::new(),
            adam: None,
            prefix_cache: GemmaPrefixCache::with_budget_mb(DEFAULT_PREFIX_CACHE_ENTRIES, DEFAULT_PREFIX_CACHE_MB),
        })
    }

    /// Load a Gemma HF directory directly onto `be`, quantizing linears on the fly.
    pub fn load_hf_dir(be: B, dir: &Path, fmt: LinearFormat) -> Result<Self, String> {
        be.set_device(0)?;
        let model = GemmaModel::load_hf_dir(dir)?;
        let cfg = model.cfg.clone();
        let embed_tokens_bf16: Vec<u16> = model.embed_tokens.iter().map(|&x| f32_to_bf16(x)).collect();
        let mut allocs = Vec::new();
        let d_norm = upload_f32_vec(&be, &model.norm, &mut allocs)?;
        let prefer_bf16 = !be.is_exact() && fmt != LinearFormat::F32;
        let d_lm_head = DevLinear::from_f32_dense(&be, &model.lm_head, cfg.vocab_size, cfg.hidden_size, prefer_bf16, &mut allocs)?;
        let ple = if let Some(p) = &model.ple {
            let pd = cfg.hidden_size_per_layer_input;
            let lpd = cfg.num_hidden_layers * pd;
            let ple_emb_bf16: Vec<u16> = p.embed_tokens_per_layer.iter().map(|&x| f32_to_bf16(x)).collect();
            let proj = DevLinear::from_f32(&be, &p.per_layer_model_projection, lpd, cfg.hidden_size, fmt, &mut allocs)?;
            let pn = upload_f32_vec(&be, &p.per_layer_projection_norm, &mut allocs)?;
            Some(DevGemmaPleModel {
                embed_tokens_per_layer_bf16: ple_emb_bf16,
                per_layer_model_projection: proj,
                d_per_layer_projection_norm: pn,
            })
        } else {
            None
        };
        let mut layers = Vec::with_capacity(cfg.num_hidden_layers);
        for (li, layer) in model.layers.iter().enumerate() {
            layers.push(load_dev_gemma_layer_model(&be, &cfg, layer, li, fmt, &mut allocs)?);
        }
        let n_layers = layers.len();
        Ok(Self {
            be,
            cfg,
            linear_format: fmt,
            embed_tokens_bf16,
            layers,
            d_norm,
            d_lm_head,
            ple,
            allocs,
            scratch: DevScratch::new(),
            gpu_kv: GemmaGpuKvCache::new(n_layers),
            decode_graph_greedy: None,
            decode_graph_logits: None,
            graph_failed: false,
            lora: None,
            lora_enabled: true,
            dev_lora: None,
            dev_lora_dirty: false,
            dev_lora_epoch: 0,
            lora_registry: GemmaLoraRegistry::new(),
            adam: None,
            prefix_cache: GemmaPrefixCache::with_budget_mb(DEFAULT_PREFIX_CACHE_ENTRIES, DEFAULT_PREFIX_CACHE_MB),
        })
    }

    pub fn init_lora(&mut self, r: usize, alpha: f32, include_mlp: bool, seed: u64) {
        let mut rng = Rng::new(seed);
        let set = GemmaLoraSet::init(&self.cfg, r, alpha, include_mlp, &mut rng);
        let total = gemma_lora_layers_numel(&set.layers);
        self.lora = Some(set);
        self.lora_enabled = true;
        self.dev_lora_dirty = true;
        self.dev_lora_epoch += 1;
        let id = self.lora_registry.allocate_ephemeral_id();
        self.lora_registry.set_active(id, None);
        self.adam = Some(GemmaAdamState::new(total));
        self.prefix_cache.clear();
        self.gpu_kv.reset();
    }

    pub fn set_lora_enabled(&mut self, enabled: bool) {
        if self.lora_enabled != enabled {
            self.lora_enabled = enabled;
            self.dev_lora_dirty = true;
            self.dev_lora_epoch += 1;
            self.gpu_kv.reset();
        }
    }

    pub fn register_lora_adapter(&mut self, name: &str, path: &Path) -> Result<u64, String> {
        let set = load_gemma_lora_file(path, &self.cfg)?;
        self.lora_registry.register(name, set)
    }

    pub fn select_lora_adapter(&mut self, name: Option<&str>) -> Result<u64, String> {
        match name.map(str::trim).filter(|s| !s.is_empty()) {
            None | Some("base") => {
                self.lora_enabled = false;
                self.dev_lora_dirty = true;
                self.dev_lora_epoch += 1;
                self.lora_registry.set_active(0, None);
                self.gpu_kv.reset();
                Ok(0)
            }
            Some(n) => {
                let (id, adapter) = self.lora_registry.get(n).ok_or_else(|| format!("unknown Gemma LoRA adapter '{n}'"))?;
                if self.lora_registry.active_id == id && self.lora_enabled && self.lora.is_some() {
                    return Ok(id);
                }
                self.lora = Some(adapter.clone());
                self.lora_enabled = true;
                self.dev_lora_dirty = true;
                self.dev_lora_epoch += 1;
                self.lora_registry.set_active(id, Some(n.to_string()));
                self.gpu_kv.reset();
                Ok(id)
            }
        }
    }

    pub fn registered_adapters(&self) -> Vec<String> { self.lora_registry.registered_names() }
    pub fn active_adapter_id(&self) -> u64 { if self.lora_enabled && self.lora.is_some() { self.lora_registry.active_id } else { 0 } }
    pub fn active_adapter_name(&self) -> Option<&str> { if self.lora_enabled && self.lora.is_some() { self.lora_registry.active_name.as_deref() } else { None } }
    pub fn set_prefix_cache_mb(&mut self, max_mb: usize) { self.prefix_cache.set_budget_mb(max_mb); }
    pub fn prefix_cache_stats(&self) -> DeepSeekPrefixCacheStats { self.prefix_cache.stats() }
    pub fn clear_prefix_cache(&mut self) { self.prefix_cache.clear(); }

    pub fn save_lora(&self, path: &Path) -> Result<(), String> {
        let lora = self.lora.as_ref().ok_or("gemma save_lora: LoRA not initialized")?;
        save_gemma_lora_file(path, &self.cfg, lora.r, lora.alpha, &lora.layers)
    }

    pub fn load_lora(&mut self, path: &Path) -> Result<(), String> {
        let set = load_gemma_lora_file(path, &self.cfg)?;
        let total = gemma_lora_layers_numel(&set.layers);
        self.lora = Some(set);
        self.lora_enabled = true;
        self.dev_lora_dirty = true;
        self.dev_lora_epoch += 1;
        let id = self.lora_registry.allocate_ephemeral_id();
        self.lora_registry.set_active(id, None);
        self.adam = Some(GemmaAdamState::new(total));
        self.prefix_cache.clear();
        self.gpu_kv.reset();
        Ok(())
    }

    /// Synchronize active host LoRA weights into the contiguous GPU-resident buffer.
    /// Reuses existing GPU allocation in place when the layout matches; otherwise reallocates
    /// and bumps `dev_lora_epoch` so cached CUDA Graphs cleanly re-capture.
    fn ensure_dev_lora(&mut self) -> BResult {
        if !self.dev_lora_dirty {
            return Ok(());
        }
        self.be.set_device(0)?;
        let active = if self.lora_enabled && self.lscale() != 0.0 {
            self.lora.as_ref()
        } else {
            None
        };
        match active {
            None => {
                if let Some(mut old) = self.dev_lora.take() {
                    old.free_all(&self.be);
                    self.dev_lora_epoch += 1;
                }
            }
            Some(set) => {
                let reuse = self.dev_lora.as_ref().is_some_and(|dl| dl.matches_layout(set));
                if reuse {
                    self.dev_lora.as_ref().unwrap().sync_in_place(&self.be, set)?;
                } else {
                    if let Some(mut old) = self.dev_lora.take() {
                        old.free_all(&self.be);
                    }
                    self.dev_lora = Some(DevGemmaLoraSet::upload_from(&self.be, set)?);
                    self.dev_lora_epoch += 1;
                }
            }
        }
        self.dev_lora_dirty = false;
        Ok(())
    }

    fn embed(&self, tokens: &[u32]) -> Vec<f32> {
        let h = self.cfg.hidden_size;
        let sc = self.cfg.embed_scale();
        let mut out = vec![0.0f32; tokens.len() * h];
        for (t, &tok) in tokens.iter().enumerate() {
            let tid = (tok as usize).min(self.cfg.vocab_size - 1);
            let src = &self.embed_tokens_bf16[tid * h..(tid + 1) * h];
            let dst = &mut out[t * h..(t + 1) * h];
            for (d, &s) in dst.iter_mut().zip(src.iter()) {
                *d = bf16_to_f32(s) * sc;
            }
        }
        out
    }

    fn lscale(&self) -> f32 {
        if self.lora_enabled { self.lora.as_ref().map_or(0.0, GemmaLoraSet::scale) } else { 0.0 }
    }

    pub fn forward(&mut self, tokens: &[u32]) -> BResult<Vec<f32>> {
        self.be.set_device(0)?;
        self.ensure_dev_lora()?;
        let n_tok = tokens.len();
        let h = self.cfg.hidden_size;
        let hidden = self.embed(tokens);
        let d_ple_lm = match &self.ple {
            Some(p) => Some(compute_ple_layer_major_dev(&self.be, &mut self.scratch, &self.cfg, p, tokens, &hidden)?),
            None => None,
        };
        let lscale = self.lscale();
        let lora_sl = if self.lora_enabled { self.lora.as_ref().map(|l| l.layers.as_slice()) } else { None };
        let dev_lora_sl = if self.lora_enabled { self.dev_lora.as_ref().map(|l| l.layers.as_slice()) } else { None };
        let mut shared_kv: [Option<(Vec<f32>, Vec<f32>)>; 2] = [None, None];
        let d_h = gemma_run_layers_infer_dev(
            &self.be, &mut self.scratch, &self.cfg, &self.layers, 0, &hidden, d_ple_lm,
            n_tok, 0, lora_sl, dev_lora_sl, lscale, None, None, &mut shared_kv, false,
        )?;
        gemma_head_forward_dev(
            &self.be, &mut self.scratch, d_h, self.d_norm, &self.d_lm_head,
            n_tok, false, h, self.cfg.vocab_size, self.cfg.rms_norm_eps, self.cfg.final_logit_softcapping,
        )
    }

    pub fn forward_hidden_pooled(&self, tokens: &[u32]) -> Result<Vec<f32>, String> {
        if tokens.is_empty() { return Err("gemma forward_hidden_pooled: empty tokens".into()); }
        self.be.set_device(0)?;
        let n_tok = tokens.len();
        let h = self.cfg.hidden_size;
        let hidden = self.embed(tokens);
        let lscale = self.lscale();
        let lora_sl = if self.lora_enabled { self.lora.as_ref().map(|l| l.layers.as_slice()) } else { None };
        let dev_lora_sl = if self.lora_enabled && !self.dev_lora_dirty {
            self.dev_lora.as_ref().map(|l| l.layers.as_slice())
        } else {
            None
        };
        let mut scratch = DevScratch::new();
        let mut shared_kv: [Option<(Vec<f32>, Vec<f32>)>; 2] = [None, None];
        let res: BResult<Vec<f32>> = (|| {
            let d_ple_lm = match &self.ple {
                Some(p) => Some(compute_ple_layer_major_dev(&self.be, &mut scratch, &self.cfg, p, tokens, &hidden)?),
                None => None,
            };
            let d_h = gemma_run_layers_infer_dev(
                &self.be, &mut scratch, &self.cfg, &self.layers, 0, &hidden, d_ple_lm,
                n_tok, 0, lora_sl, dev_lora_sl, lscale, None, None, &mut shared_kv, false,
            )?;
            let d_xn = scratch.slot(&self.be, 71, n_tok * h * 4)?;
            self.be.rmsnorm_fwd(d_h, self.d_norm, d_xn, n_tok, h, self.cfg.rms_norm_eps)?;
            download(&self.be, d_xn, n_tok * h)
        })();
        scratch.free_all(&self.be);
        Ok(mean_pool_l2_normalize(&res?, n_tok, h))
    }

    pub fn forward_logits_and_logprobs(&mut self, tokens: &[u32], targets: &[i32]) -> BResult<(Vec<f32>, Vec<f32>)> {
        let logits = self.forward(tokens)?;
        let lp = logprobs_from_logits(&logits, targets, self.cfg.vocab_size);
        Ok((logits, lp))
    }

    pub fn forward_logprobs(&mut self, tokens: &[u32], targets: &[i32]) -> BResult<Vec<f32>> {
        if !self.d_lm_head.is_device() {
            return Ok(self.forward_logits_and_logprobs(tokens, targets)?.1);
        }
        self.be.set_device(0)?;
        self.ensure_dev_lora()?;
        let n_tok = tokens.len();
        let h = self.cfg.hidden_size;
        let hidden = self.embed(tokens);
        let d_ple_lm = match &self.ple {
            Some(p) => Some(compute_ple_layer_major_dev(&self.be, &mut self.scratch, &self.cfg, p, tokens, &hidden)?),
            None => None,
        };
        let lscale = self.lscale();
        let lora_sl = if self.lora_enabled { self.lora.as_ref().map(|l| l.layers.as_slice()) } else { None };
        let dev_lora_sl = if self.lora_enabled { self.dev_lora.as_ref().map(|l| l.layers.as_slice()) } else { None };
        let mut shared_kv: [Option<(Vec<f32>, Vec<f32>)>; 2] = [None, None];
        let d_h = gemma_run_layers_infer_dev(
            &self.be, &mut self.scratch, &self.cfg, &self.layers, 0, &hidden, d_ple_lm,
            n_tok, 0, lora_sl, dev_lora_sl, lscale, None, None, &mut shared_kv, false,
        )?;
        let d_xn = self.scratch.slot(&self.be, 71, n_tok * h * 4)?;
        self.be.rmsnorm_fwd(d_h, self.d_norm, d_xn, n_tok, h, self.cfg.rms_norm_eps)?;
        gemma_head_logprobs_dev(
            &self.be, &mut self.scratch, d_xn, &self.d_lm_head, targets, n_tok, h, self.cfg.vocab_size, self.cfg.final_logit_softcapping,
        )
    }

    pub fn forward_with_cache(&mut self, tokens: &[u32], cache: &mut GemmaKvCache) -> BResult<Vec<f32>> {
        self.forward_with_cache_inner(tokens, Some(cache), 0, false)
    }

    fn seed_gpu_kv_from_host(&mut self, cache: &GemmaKvCache) -> BResult {
        if self.gpu_kv.seq_len >= cache.seq_len || cache.seq_len == 0 {
            return Ok(());
        }
        self.be.set_device(0)?;
        let modes = self.cfg.kv_sharing_modes();
        let seq = cache.seq_len;
        for gi in 0..self.layers.len() {
            if modes[gi] == KvShareMode::Reuse || cache.k[gi].is_empty() {
                continue;
            }
            let hd = self.cfg.layer_head_dim(gi);
            let nkv = self.cfg.layer_n_kv_heads(gi);
            let (dk_buf, dv_buf) = self.gpu_kv.ensure_layer(&self.be, gi, seq, 0, nkv, hd)?;
            upload(&self.be, dk_buf, &cache.k[gi][..seq * nkv * hd])?;
            upload(&self.be, dv_buf, &cache.v[gi][..seq * nkv * hd])?;
        }
        self.gpu_kv.seq_len = seq;
        Ok(())
    }

    fn clear_decode_graphs(&mut self) {
        if let Some((_, _, _, g)) = self.decode_graph_greedy.take() {
            self.be.graph_free(g);
        }
        if let Some((_, _, _, g)) = self.decode_graph_logits.take() {
            self.be.graph_free(g);
        }
    }

    fn can_capture_decode_graph(&self) -> bool {
        if !self.be.graphs_supported() || self.graph_failed || !self.d_lm_head.is_device() {
            return false;
        }
        if std::env::var("HSF_NO_GRAPH").as_deref() == Ok("1") {
            return false;
        }
        if let Some(ref p) = self.ple {
            if !p.per_layer_model_projection.is_device() {
                return false;
            }
        }
        let ne = self.cfg.num_experts;
        let top_k = self.cfg.top_k_experts;
        for layer in &self.layers {
            if !layer.q_proj.is_device()
                || !layer.o_proj.is_device()
                || layer.k_proj.as_ref().is_some_and(|l| !l.is_device())
                || layer.v_proj.as_ref().is_some_and(|l| !l.is_device())
                || !layer.mlp.gate_proj.is_device()
                || !layer.mlp.up_proj.is_device()
                || !layer.mlp.down_proj.is_device()
            {
                return false;
            }
            if let Some(ref moe) = layer.moe {
                if !moe.router_proj_dev.is_device() || moe.packed.is_none() || ne > 512 || top_k > 32 {
                    return false;
                }
            }
            if let Some(ref lp) = layer.ple {
                if !lp.input_gate.is_device() || !lp.projection.is_device() {
                    return false;
                }
            }
        }
        true
    }

    /// Execute one single-token GPU decode step via CUDA Graph capture & replay (0 CPU launch bubbles!).
    /// Returns `Ok(true)` if executed via graph, `Ok(false)` if ineligible or capture fell back to eager.
    fn try_run_decode_graph(&mut self, token: u32, pos: usize, greedy: bool) -> BResult<bool> {
        if !self.can_capture_decode_graph() {
            return Ok(false);
        }
        self.be.set_device(0)?;
        self.ensure_dev_lora()?;
        let h = self.cfg.hidden_size;
        let nh = self.cfg.num_attention_heads;
        let v = self.cfg.vocab_size;
        let eps = self.cfg.rms_norm_eps;
        let modes = self.cfg.kv_sharing_modes();
        let softcap_attn = self.cfg.attn_logit_softcapping.unwrap_or(0.0);
        let total_kv = pos + 1;

        // 1. Pre-ensure ALL persistent GPU KV buffers and scratch slots BEFORE graph capture / epoch check
        //    so zero allocations ever happen inside `graph_begin..graph_end`.
        let mut max_hd = 1usize;
        let mut max_nkv_hd = 1usize;
        let mut max_nh_hd = 1usize;
        let mut max_inter = 1usize;
        let mut max_moe_ei = 1usize;
        let valid_before = if pos == 0 { 0 } else { self.gpu_kv.seq_len.min(pos) };
        let mut kv_ptrs: Vec<(DPtr, DPtr)> = Vec::with_capacity(self.layers.len());
        for gi in 0..self.layers.len() {
            let hd = self.cfg.layer_head_dim(gi);
            let nkv = self.cfg.layer_n_kv_heads(gi);
            max_hd = max_hd.max(hd);
            max_nkv_hd = max_nkv_hd.max(nkv * hd);
            max_nh_hd = max_nh_hd.max(nh * hd);
            max_inter = max_inter.max(self.layers[gi].mlp.inter);
            if let Some(ref moe) = self.layers[gi].moe {
                if let Some(ref pk) = moe.packed {
                    max_moe_ei = max_moe_ei.max(pk.inter);
                }
            }
            if modes[gi] != KvShareMode::Reuse {
                let p = self.gpu_kv.ensure_layer(&self.be, gi, total_kv, valid_before, nkv, hd)?;
                kv_ptrs.push(p);
            } else {
                kv_ptrs.push((0, 0));
            }
        }

        let ne = self.cfg.num_experts;
        let top_k = self.cfg.top_k_experts;
        let pd = self.cfg.hidden_size_per_layer_input;
        let lpd = self.cfg.num_hidden_layers * pd;
        let max_bf16_dim = h.max(v).max(lpd).max(max_nh_hd).max(max_inter).max(ne);

        let d_hidden = self.scratch.slot(&self.be, 70, h * 4)?;
        let d_x_norm = self.scratch.slot(&self.be, 71, h * 4)?;
        let d_sub_out = self.scratch.slot(&self.be, 72, h * 4)?;
        let d_q_raw = self.scratch.slot(&self.be, 0, max_nh_hd * 4)?;
        let d_q = self.scratch.slot(&self.be, 1, max_nh_hd * 4)?;
        let d_k_raw = self.scratch.slot(&self.be, 4, max_nkv_hd * 4)?;
        let d_k_new = self.scratch.slot(&self.be, 5, max_nkv_hd * 4)?;
        let d_v_raw = self.scratch.slot(&self.be, 6, max_nkv_hd * 4)?;
        let d_v_new = self.scratch.slot(&self.be, 7, max_nkv_hd * 4)?;
        let d_ctx = self.scratch.slot(&self.be, 8, max_nh_hd * 4)?;
        let d_g = self.scratch.slot(&self.be, 20, max_inter * 4)?;
        let d_u = self.scratch.slot(&self.be, 21, max_inter * 4)?;
        let d_h1 = self.scratch.slot(&self.be, 22, h * 4)?;
        let d_mr = self.scratch.slot(&self.be, 23, h * 4)?;
        let d_r_in_or_pg = self.scratch.slot(&self.be, 25, h.max(pd) * 4)?;
        let d_r_logits = self.scratch.slot(&self.be, 26, ne.max(1) * 4)?;
        let d_topk_idx = self.scratch.slot(&self.be, 30, top_k.max(1) * 4)?;
        let d_topk_w = self.scratch.slot(&self.be, 31, top_k.max(1) * 4)?;
        let d_act = self.scratch.slot(&self.be, 33, (top_k.max(1) * max_moe_ei) * 4)?;
        let d_logits = self.scratch.slot(&self.be, 55, v * 4)?;
        let d_pos = self.scratch.slot(&self.be, 84, 4)?;
        let d_idx = self.scratch.slot(&self.be, 85, 4)?;
        let d_lora_tmp = if let Some(ref dl) = self.dev_lora {
            self.scratch.slot(&self.be, 62, dl.r.max(1) * 4)?
        } else {
            0
        };
        let d_ones = if self.cfg.has_v_norm { self.scratch.ones(&self.be, max_hd)? } else { 0 };
        let (d_ple_in, d_ple_proj, d_tok_ple, d_ple_lm) = if self.ple.is_some() {
            (
                self.scratch.slot(&self.be, 60, h * 4)?,
                self.scratch.slot(&self.be, 61, lpd * 4)?,
                self.scratch.slot(&self.be, 64, lpd * 4)?,
                self.scratch.slot(&self.be, 80, lpd * 4)?,
            )
        } else {
            (0, 0, 0, 0)
        };
        let bf16_sc = self.scratch.ensure_bf16(&self.be, max_bf16_dim * 2)?;

        // 2. Upload per-step dynamic inputs (token embedding, optional PLE inputs, position, RoPE cos/sin)
        //    OUTSIDE the graph so the captured graph has 100% static pointers and 0 H2D copies inside it!
        let hidden = self.embed(&[token]);
        upload(&self.be, d_hidden, &hidden)?;
        if let Some(ref p) = self.ple {
            let ple_emb_scale = (pd as f32).sqrt();
            let tid = (token as usize).min(self.cfg.vocab_size_per_layer_input - 1);
            let src = &p.embed_tokens_per_layer_bf16[tid * lpd..(tid + 1) * lpd];
            let tok_ple: Vec<f32> = src.iter().map(|&s| bf16_to_f32(s) * ple_emb_scale).collect();
            let scale = (h as f32).powf(-0.5);
            let scaled_emb: Vec<f32> = hidden.iter().map(|&x| x * scale).collect();
            upload(&self.be, d_ple_in, &scaled_emb)?;
            upload(&self.be, d_tok_ple, &tok_ple)?;
        }
        upload(&self.be, d_pos, &[pos as i32])?;
        let rope_tables = hoist_gemma_rope_tables(&self.be, &mut self.scratch, &self.cfg, 0, self.layers.len(), pos, 1)?;

        // 3. Check cached graph against (kv_epoch, scratch_epoch, lora_epoch); capture once if missing or invalidated.
        let kv_ep = self.gpu_kv.cap_epoch;
        let sc_ep = self.scratch.alloc_epoch();
        let lora_ep = self.dev_lora_epoch;
        let cached = if greedy { self.decode_graph_greedy } else { self.decode_graph_logits };
        let exec_g = if let Some((ck, cs, cl, g)) = cached {
            if ck == kv_ep && cs == sc_ep && cl == lora_ep {
                g
            } else {
                self.be.graph_free(g);
                if greedy { self.decode_graph_greedy = None; } else { self.decode_graph_logits = None; }
                0
            }
        } else {
            0
        };

        let exec_g = if exec_g != 0 {
            exec_g
        } else {
            if !self.be.graph_begin()? {
                return Ok(false);
            }
            let lscale = self.lscale();
            let dev_lora_layers = if lscale != 0.0 {
                self.dev_lora.as_ref().map(|s| s.layers.as_slice())
            } else {
                None
            };
            let cap_res: BResult = (|| {
                // Optional PLE GPU projection + norm + combine into slot 80
                if let Some(ref p) = self.ple {
                    let inv_sqrt2 = std::f32::consts::FRAC_1_SQRT_2;
                    p.per_layer_model_projection.forward_dev(&self.be, bf16_sc, d_ple_in, d_ple_proj, 1)?;
                    self.be.rmsnorm_fwd(d_ple_proj, p.d_per_layer_projection_norm, d_ple_lm, self.cfg.num_hidden_layers, pd, eps)?;
                    self.be.ds_axpy(d_tok_ple, d_ple_lm, lpd, 1.0)?;
                    self.be.ds_axpy(d_ple_lm, d_ple_lm, lpd, inv_sqrt2 - 1.0)?;
                }

                let mut shared_kv_dev: [Option<(DPtr, DPtr)>; 2] = [None, None];
                for (gi, layer) in self.layers.iter().enumerate() {
                    let dl = dev_lora_layers.map(|sl| &sl[gi]);
                    let hd = self.cfg.layer_head_dim(gi);
                    let nkv = self.cfg.layer_n_kv_heads(gi);
                    let lt_idx = if self.cfg.is_sliding(gi) { 0 } else { 1 };
                    let win = self.cfg.layer_sliding_window(gi);
                    let (d_cos, d_sin) = rope_tables[lt_idx].unwrap();

                    self.be.rmsnorm_fwd(d_hidden, layer.d_input_ln, d_x_norm, 1, h, eps)?;
                    layer.q_proj.forward_dev(&self.be, bf16_sc, d_x_norm, d_q_raw, 1)?;
                    apply_dev_lora(&self.be, d_x_norm, d_q_raw, d_lora_tmp, 1, dl.map(|l| &l.q_proj), lscale)?;
                    self.be.headnorm_rope_fwd(d_q_raw, layer.d_q_norm, d_cos, d_sin, d_q, 1, nh, hd, 1, eps)?;

                    let (d_k_all, d_v_all) = if modes[gi] == KvShareMode::Reuse {
                        shared_kv_dev[lt_idx].ok_or("gemma graph: missing shared KV source")?
                    } else {
                        layer.k_proj.as_ref().unwrap().forward_dev(&self.be, bf16_sc, d_x_norm, d_k_raw, 1)?;
                        apply_dev_lora(&self.be, d_x_norm, d_k_raw, d_lora_tmp, 1, dl.and_then(|l| l.k_proj.as_ref()), lscale)?;
                        self.be.headnorm_rope_fwd(d_k_raw, layer.d_k_norm, d_cos, d_sin, d_k_new, 1, nkv, hd, 1, eps)?;
                        let d_v_src = if self.cfg.has_v_norm {
                            let d_vr = if let Some(ref vp) = layer.v_proj {
                                vp.forward_dev(&self.be, bf16_sc, d_x_norm, d_v_raw, 1)?;
                                apply_dev_lora(&self.be, d_x_norm, d_v_raw, d_lora_tmp, 1, dl.and_then(|l| l.v_proj.as_ref()), lscale)?;
                                d_v_raw
                            } else {
                                d_k_raw
                            };
                            self.be.rmsnorm_fwd(d_vr, d_ones, d_v_new, nkv, hd, eps)?;
                            d_v_new
                        } else if let Some(ref vp) = layer.v_proj {
                            vp.forward_dev(&self.be, bf16_sc, d_x_norm, d_v_raw, 1)?;
                            apply_dev_lora(&self.be, d_x_norm, d_v_raw, d_lora_tmp, 1, dl.and_then(|l| l.v_proj.as_ref()), lscale)?;
                            d_v_raw
                        } else {
                            d_k_raw
                        };
                        let (dk_buf, dv_buf) = kv_ptrs[gi];
                        self.be.gemma_kv_scatter_pos(d_k_new, d_v_src, dk_buf, dv_buf, d_pos, nkv * hd)?;
                        if modes[gi] == KvShareMode::Store {
                            shared_kv_dev[lt_idx] = Some((dk_buf, dv_buf));
                        }
                        (dk_buf, dv_buf)
                    };

                    self.be.gemma_attn_decode_pos(d_q, d_k_all, d_v_all, d_ctx, d_pos, nh, nkv, hd, self.cfg.attn_scale, win, softcap_attn)?;
                    layer.o_proj.forward_dev(&self.be, bf16_sc, d_ctx, d_sub_out, 1)?;
                    apply_dev_lora(&self.be, d_ctx, d_sub_out, d_lora_tmp, 1, dl.map(|l| &l.o_proj), lscale)?;
                    if self.cfg.has_post_norms {
                        self.be.gemma_rmsnorm_add_fwd(d_sub_out, layer.d_post_attn_ln, d_hidden, 1, h, eps, 1.0)?;
                    } else {
                        self.be.ds_axpy(d_sub_out, d_hidden, h, 1.0)?;
                    }

                    let pre_ffn_ln = if layer.d_pre_ffn_ln != 0 { layer.d_pre_ffn_ln } else { layer.d_post_attn_ln };
                    self.be.rmsnorm_fwd(d_hidden, pre_ffn_ln, d_x_norm, 1, h, eps)?;
                    let inter = layer.mlp.inter;
                    let no_mlp_gu_lora = dl.is_none_or(|l| l.gate_proj.is_none() && l.up_proj.is_none());
                    if no_mlp_gu_lora {
                        if let (Some((gc, gs)), Some((uc, us))) = (layer.mlp.gate_proj.mxfp4_ptrs(), layer.mlp.up_proj.mxfp4_ptrs()) {
                            self.be.mxfp4_gate_up_geglu_fwd(d_x_norm, gc, gs, uc, us, d_g, 1, inter, h)?;
                        } else {
                            layer.mlp.gate_proj.forward_dev(&self.be, bf16_sc, d_x_norm, d_g, 1)?;
                            layer.mlp.up_proj.forward_dev(&self.be, bf16_sc, d_x_norm, d_u, 1)?;
                            self.be.gemma_geglu_fwd(d_g, d_u, d_g, inter)?;
                        }
                    } else {
                        layer.mlp.gate_proj.forward_dev(&self.be, bf16_sc, d_x_norm, d_g, 1)?;
                        apply_dev_lora(&self.be, d_x_norm, d_g, d_lora_tmp, 1, dl.and_then(|l| l.gate_proj.as_ref()), lscale)?;
                        layer.mlp.up_proj.forward_dev(&self.be, bf16_sc, d_x_norm, d_u, 1)?;
                        apply_dev_lora(&self.be, d_x_norm, d_u, d_lora_tmp, 1, dl.and_then(|l| l.up_proj.as_ref()), lscale)?;
                        self.be.gemma_geglu_fwd(d_g, d_u, d_g, inter)?;
                    }
                    layer.mlp.down_proj.forward_dev(&self.be, bf16_sc, d_g, d_sub_out, 1)?;
                    apply_dev_lora(&self.be, d_g, d_sub_out, d_lora_tmp, 1, dl.and_then(|l| l.down_proj.as_ref()), lscale)?;

                    let d_ffn_out = if let Some(ref moe) = layer.moe {
                        self.be.rmsnorm_fwd(d_sub_out, moe.d_post_ffn_ln_1, d_h1, 1, h, eps)?;
                        self.be.rmsnorm_fwd(d_hidden, moe.d_router_scale_root, d_r_in_or_pg, 1, h, eps)?;
                        moe.router_proj_dev.forward_dev(&self.be, bf16_sc, d_r_in_or_pg, d_r_logits, 1)?;
                        self.be.rmsnorm_fwd(d_hidden, moe.d_pre_ffn_ln_2, d_x_norm, 1, h, eps)?;
                        let pk = moe.packed.as_ref().unwrap();
                        self.be.gemma_route_fwd(d_r_logits, moe.d_per_expert_scale, d_topk_idx, d_topk_w, 1, ne, top_k)?;
                        self.be.mxfp4_moe_gate_up_geglu_decode(
                            d_x_norm, pk.gate_codes, pk.gate_scales, pk.up_codes, pk.up_scales,
                            d_topk_idx, d_act, h, pk.inter, top_k,
                        )?;
                        self.be.mxfp4_moe_down_reduce_decode(
                            d_act, pk.down_codes, pk.down_scales, d_topk_idx, d_topk_w, d_mr, h, pk.inter, top_k, false,
                        )?;
                        self.be.gemma_rmsnorm_add_fwd(d_mr, moe.d_post_ffn_ln_2, d_h1, 1, h, eps, 1.0)?;
                        d_h1
                    } else {
                        d_sub_out
                    };

                    let has_ple = layer.ple.is_some() && d_ple_lm != 0;
                    let ffn_post_scale = if has_ple { 1.0 } else { layer.layer_scalar };
                    if layer.d_post_ffn_ln != 0 {
                        self.be.gemma_rmsnorm_add_fwd(d_ffn_out, layer.d_post_ffn_ln, d_hidden, 1, h, eps, ffn_post_scale)?;
                    } else {
                        self.be.ds_axpy(d_ffn_out, d_hidden, h, 1.0)?;
                        if ffn_post_scale != 1.0 {
                            self.be.ds_axpy(d_hidden, d_hidden, h, ffn_post_scale - 1.0)?;
                        }
                    }

                    if let Some(ref lple) = layer.ple {
                        lple.input_gate.forward_dev(&self.be, bf16_sc, d_hidden, d_r_in_or_pg, 1)?;
                        let d_pli = d_ple_lm + (gi * pd * 4) as u64;
                        self.be.gemma_geglu_fwd(d_r_in_or_pg, d_pli, d_r_in_or_pg, pd)?;
                        lple.projection.forward_dev(&self.be, bf16_sc, d_r_in_or_pg, d_sub_out, 1)?;
                        self.be.gemma_rmsnorm_add_fwd(d_sub_out, lple.d_post_norm, d_hidden, 1, h, eps, layer.layer_scalar)?;
                    }
                }

                // Final norm + LM head + (greedy argmax OR optional logit softcap)
                self.be.rmsnorm_fwd(d_hidden, self.d_norm, d_x_norm, 1, h, eps)?;
                self.d_lm_head.forward_dev(&self.be, bf16_sc, d_x_norm, d_logits, 1)?;
                if greedy {
                    self.be.ds_argmax(d_logits, d_idx, v)?;
                } else if let Some(cap) = self.cfg.final_logit_softcapping {
                    self.be.gemma_softcap_fwd(d_logits, v, cap)?;
                }
                Ok(())
            })();
            let g = self.be.graph_end()?;
            if cap_res.is_err() || g == 0 {
                if g != 0 {
                    self.be.graph_free(g);
                }
                self.graph_failed = true;
                return Ok(false);
            }
            if greedy {
                self.decode_graph_greedy = Some((kv_ep, sc_ep, lora_ep, g));
            } else {
                self.decode_graph_logits = Some((kv_ep, sc_ep, lora_ep, g));
            }
            g
        };

        // 4. Replay the captured CUDA Graph (single driver call!) and advance GPU KV position.
        self.be.graph_launch(exec_g)?;
        self.gpu_kv.seq_len = total_kv;
        Ok(true)
    }

    fn forward_with_cache_inner(
        &mut self,
        tokens: &[u32],
        mut cache: Option<&mut GemmaKvCache>,
        gpu_only_start: usize,
        last_only: bool,
    ) -> BResult<Vec<f32>> {
        if tokens.len() == 1 && cache.is_none() && last_only {
            if self.try_run_decode_graph(tokens[0], gpu_only_start, false)? {
                let d_logits = self.scratch.slot(&self.be, 55, self.cfg.vocab_size * 4)?;
                return download(&self.be, d_logits, self.cfg.vocab_size);
            }
        }
        self.be.set_device(0)?;
        self.ensure_dev_lora()?;
        let n_tok = tokens.len();
        let h = self.cfg.hidden_size;
        let start_pos = cache.as_ref().map_or(gpu_only_start, |c| c.seq_len);
        let hidden = self.embed(tokens);
        let d_ple_lm = match &self.ple {
            Some(p) => Some(compute_ple_layer_major_dev(&self.be, &mut self.scratch, &self.cfg, p, tokens, &hidden)?),
            None => None,
        };
        let lscale = self.lscale();
        let lora_sl = if self.lora_enabled { self.lora.as_ref().map(|l| l.layers.as_slice()) } else { None };
        let dev_lora_sl = if self.lora_enabled { self.dev_lora.as_ref().map(|l| l.layers.as_slice()) } else { None };
        let mut shared_kv: [Option<(Vec<f32>, Vec<f32>)>; 2] = [None, None];
        let d_h = gemma_run_layers_infer_dev(
            &self.be, &mut self.scratch, &self.cfg, &self.layers, 0, &hidden, d_ple_lm,
            n_tok, start_pos, lora_sl, dev_lora_sl, lscale, cache.as_deref_mut(), Some(&mut self.gpu_kv), &mut shared_kv, false,
        )?;
        if let Some(c) = cache {
            c.seq_len += n_tok;
        }
        gemma_head_forward_dev(
            &self.be, &mut self.scratch, d_h, self.d_norm, &self.d_lm_head,
            n_tok, last_only, h, self.cfg.vocab_size, self.cfg.rms_norm_eps, self.cfg.final_logit_softcapping,
        )
    }

    fn prefill_kv_only(&mut self, tokens: &[u32], start_pos: usize) -> BResult {
        if tokens.is_empty() {
            return Ok(());
        }
        self.be.set_device(0)?;
        self.ensure_dev_lora()?;
        let n_tok = tokens.len();
        let hidden = self.embed(tokens);
        let d_ple_lm = match &self.ple {
            Some(p) => Some(compute_ple_layer_major_dev(&self.be, &mut self.scratch, &self.cfg, p, tokens, &hidden)?),
            None => None,
        };
        let lscale = self.lscale();
        let lora_sl = if self.lora_enabled { self.lora.as_ref().map(|l| l.layers.as_slice()) } else { None };
        let dev_lora_sl = if self.lora_enabled { self.dev_lora.as_ref().map(|l| l.layers.as_slice()) } else { None };
        let mut shared_kv: [Option<(Vec<f32>, Vec<f32>)>; 2] = [None, None];
        let _ = gemma_run_layers_infer_dev(
            &self.be, &mut self.scratch, &self.cfg, &self.layers, 0, &hidden, d_ple_lm,
            n_tok, start_pos, lora_sl, dev_lora_sl, lscale, None, Some(&mut self.gpu_kv), &mut shared_kv, false,
        )?;
        Ok(())
    }

    fn rollback_kv(&mut self, seq_len: usize) {
        self.gpu_kv.seq_len = self.gpu_kv.seq_len.min(seq_len);
    }

    fn step_greedy_gpu_only_batch(&mut self, tokens: &[u32], start_pos: usize) -> BResult<Vec<u32>> {
        if tokens.len() == 1 {
            return Ok(vec![self.step_greedy_gpu_only(tokens, start_pos)?]);
        }
        self.be.set_device(0)?;
        self.ensure_dev_lora()?;
        let n_tok = tokens.len();
        let h = self.cfg.hidden_size;
        let v = self.cfg.vocab_size;
        let hidden = self.embed(tokens);
        let d_ple_lm = match &self.ple {
            Some(p) => Some(compute_ple_layer_major_dev(&self.be, &mut self.scratch, &self.cfg, p, tokens, &hidden)?),
            None => None,
        };
        let lscale = self.lscale();
        let lora_sl = if self.lora_enabled { self.lora.as_ref().map(|l| l.layers.as_slice()) } else { None };
        let dev_lora_sl = if self.lora_enabled { self.dev_lora.as_ref().map(|l| l.layers.as_slice()) } else { None };
        let mut shared_kv: [Option<(Vec<f32>, Vec<f32>)>; 2] = [None, None];
        let d_h = gemma_run_layers_infer_dev(
            &self.be, &mut self.scratch, &self.cfg, &self.layers, 0, &hidden, d_ple_lm,
            n_tok, start_pos, lora_sl, dev_lora_sl, lscale, None, Some(&mut self.gpu_kv), &mut shared_kv, false,
        )?;
        if self.d_lm_head.is_device() {
            let d_xn = self.scratch.slot(&self.be, 71, n_tok * h * 4)?;
            self.be.rmsnorm_fwd(d_h, self.d_norm, d_xn, n_tok, h, self.cfg.rms_norm_eps)?;
            let d_logits = self.scratch.slot(&self.be, 55, n_tok * v * 4)?;
            let bf16_sc = self.scratch.ensure_bf16(&self.be, n_tok * h.max(v) * 2)?;
            self.d_lm_head.forward_dev(&self.be, bf16_sc, d_xn, d_logits, n_tok)?;
            let d_idx = self.scratch.slot(&self.be, 85, n_tok * 4)?;
            for i in 0..n_tok {
                let row_ptr = d_logits + (i * v * 4) as u64;
                let idx_ptr = d_idx + (i * 4) as u64;
                self.be.ds_argmax(row_ptr, idx_ptr, v)?;
            }
            let idxs: Vec<i32> = download(&self.be, d_idx, n_tok)?;
            Ok(idxs.into_iter().map(|x| x as u32).collect())
        } else {
            let logits = gemma_head_forward_dev(
                &self.be, &mut self.scratch, d_h, self.d_norm, &self.d_lm_head,
                n_tok, false, h, v, self.cfg.rms_norm_eps, self.cfg.final_logit_softcapping,
            )?;
            let mut out = Vec::with_capacity(n_tok);
            for i in 0..n_tok {
                out.push(gemma_argmax(&logits[i * v..(i + 1) * v]));
            }
            Ok(out)
        }
    }

    fn step_greedy_gpu_only(&mut self, tokens: &[u32], start_pos: usize) -> BResult<u32> {
        if tokens.len() == 1 {
            if self.try_run_decode_graph(tokens[0], start_pos, true)? {
                let d_idx = self.scratch.slot(&self.be, 85, 4)?;
                let idx: Vec<i32> = download(&self.be, d_idx, 1)?;
                return Ok(idx[0] as u32);
            }
        }
        self.be.set_device(0)?;
        self.ensure_dev_lora()?;
        let n_tok = tokens.len();
        let h = self.cfg.hidden_size;
        let v = self.cfg.vocab_size;
        let hidden = self.embed(tokens);
        let d_ple_lm = match &self.ple {
            Some(p) => Some(compute_ple_layer_major_dev(&self.be, &mut self.scratch, &self.cfg, p, tokens, &hidden)?),
            None => None,
        };
        let lscale = self.lscale();
        let lora_sl = if self.lora_enabled { self.lora.as_ref().map(|l| l.layers.as_slice()) } else { None };
        let dev_lora_sl = if self.lora_enabled { self.dev_lora.as_ref().map(|l| l.layers.as_slice()) } else { None };
        let mut shared_kv: [Option<(Vec<f32>, Vec<f32>)>; 2] = [None, None];
        let d_h = gemma_run_layers_infer_dev(
            &self.be, &mut self.scratch, &self.cfg, &self.layers, 0, &hidden, d_ple_lm,
            n_tok, start_pos, lora_sl, dev_lora_sl, lscale, None, Some(&mut self.gpu_kv), &mut shared_kv, false,
        )?;
        let d_last = d_h + ((n_tok - 1) * h * 4) as u64;
        let d_xn = self.scratch.slot(&self.be, 71, h * 4)?;
        self.be.rmsnorm_fwd(d_last, self.d_norm, d_xn, 1, h, self.cfg.rms_norm_eps)?;
        let d_logits = self.scratch.slot(&self.be, 55, v * 4)?;
        let bf16_sc = self.scratch.ensure_bf16(&self.be, h.max(v) * 2)?;
        self.d_lm_head.forward_dev(&self.be, bf16_sc, d_xn, d_logits, 1)?;
        // Note: tanh is strictly monotonic, so argmax(cap * tanh(x/cap)) == argmax(x)!
        let d_idx = self.scratch.slot(&self.be, 85, 4)?;
        self.be.ds_argmax(d_logits, d_idx, v)?;
        let idx: Vec<i32> = download(&self.be, d_idx, 1)?;
        Ok(idx[0] as u32)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn generate_with_sampler(
        &mut self,
        prompt: &[u32],
        max_new: usize,
        sampler: &SamplerConfig,
        seed: u64,
        stop_tokens: &[u32],
        mut on_logits: Option<&mut dyn FnMut(&mut [f32])>,
        mut on_token: impl FnMut(u32),
    ) -> BResult<Vec<u32>> {
        if prompt.is_empty() { return Err("gemma runner: empty prompt".into()); }
        if max_new == 0 { return Ok(Vec::new()); }
        let fast_greedy = self.d_lm_head.is_device()
            && on_logits.is_none()
            && sampler.temperature <= 0.0
            && (sampler.repetition_penalty - 1.0).abs() < 1e-6;
        self.gpu_kv.reset();
        if fast_greedy {
            let mut generated = Vec::with_capacity(max_new);
            let mut next = self.step_greedy_gpu_only(prompt, 0)?;
            let mut pos = prompt.len();
            for step in 0..max_new {
                generated.push(next);
                on_token(next);
                if stop_tokens.contains(&next) { break; }
                if step + 1 < max_new {
                    next = self.step_greedy_gpu_only(&[next], pos)?;
                    pos += 1;
                }
            }
            return Ok(generated);
        }
        let v = self.cfg.vocab_size;
        let mut rng = Rng::new(seed);
        let mut history: Vec<i32> = prompt.iter().map(|&t| t as i32).collect();
        let mut logits = self.forward_with_cache_inner(prompt, None, 0, true)?;
        let mut pos = prompt.len();
        let mut generated = Vec::with_capacity(max_new);
        for step in 0..max_new {
            let off = logits.len() - v;
            let last = &mut logits[off..];
            if let Some(ref mut proc_fn) = on_logits { proc_fn(last); }
            let next = helium_core::sample_token(last, &history, sampler, &mut rng) as u32;
            generated.push(next);
            history.push(next as i32);
            on_token(next);
            if stop_tokens.contains(&next) { break; }
            if step + 1 < max_new {
                logits = self.forward_with_cache_inner(&[next], None, pos, true)?;
                pos += 1;
            }
        }
        Ok(generated)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn generate_with_prefix_cache(
        &mut self,
        prompt: &[u32],
        max_new: usize,
        sampler: &SamplerConfig,
        seed: u64,
        stop_tokens: &[u32],
        mut on_logits: Option<&mut dyn FnMut(&mut [f32])>,
        mut on_token: impl FnMut(u32),
    ) -> BResult<Vec<u32>> {
        if prompt.is_empty() { return Err("gemma runner: empty prompt".into()); }
        if max_new == 0 { return Ok(Vec::new()); }
        let v = self.cfg.vocab_size;
        let adapter_id = self.active_adapter_id();
        self.gpu_kv.reset();
        let (cache, mut logits) = match self.prefix_cache.longest_prefix_match(adapter_id, prompt) {
            Some((mlen, mut cached, exact)) => {
                if mlen == prompt.len() {
                    if let Some(l) = exact { (cached, l) } else {
                        let l = self.forward_with_cache_inner(&prompt[mlen - 1..], Some(&mut cached), 0, true)?;
                        (cached, l)
                    }
                } else {
                    let l = self.forward_with_cache_inner(&prompt[mlen..], Some(&mut cached), 0, true)?;
                    (cached, l)
                }
            }
            None => {
                let mut fresh = GemmaKvCache::new(&self.cfg);
                let l = self.forward_with_cache_inner(prompt, Some(&mut fresh), 0, true)?;
                (fresh, l)
            }
        };
        let prompt_last_logits = logits[logits.len() - v..].to_vec();
        self.prefix_cache.insert(adapter_id, prompt.to_vec(), cache.clone(), prompt_last_logits);
        // Ensure GPU KV holds the cached prompt (only uploads on an exact prefix-cache hit) so decode is 100% GPU-only!
        self.seed_gpu_kv_from_host(&cache)?;

        let fast_greedy = self.d_lm_head.is_device()
            && on_logits.is_none()
            && sampler.temperature <= 0.0
            && (sampler.repetition_penalty - 1.0).abs() < 1e-6;
        let mut rng = Rng::new(seed);
        let mut history: Vec<i32> = prompt.iter().map(|&t| t as i32).collect();
        let mut pos = prompt.len();
        let mut generated = Vec::with_capacity(max_new);
        if fast_greedy {
            let off = logits.len() - v;
            let mut next = helium_core::sample_token(&logits[off..], &history, sampler, &mut rng) as u32;
            for step in 0..max_new {
                generated.push(next);
                on_token(next);
                if stop_tokens.contains(&next) { break; }
                if step + 1 < max_new {
                    next = self.step_greedy_gpu_only(&[next], pos)?;
                    pos += 1;
                }
            }
            return Ok(generated);
        }
        for step in 0..max_new {
            let off = logits.len() - v;
            let last = &mut logits[off..];
            if let Some(ref mut proc_fn) = on_logits { proc_fn(last); }
            let next = helium_core::sample_token(last, &history, sampler, &mut rng) as u32;
            generated.push(next);
            history.push(next as i32);
            on_token(next);
            if stop_tokens.contains(&next) { break; }
            if step + 1 < max_new {
                logits = self.forward_with_cache_inner(&[next], None, pos, true)?;
                pos += 1;
            }
        }
        Ok(generated)
    }

    /// Multimodal generation with true embedding-level visual splicing (`inputs_embeds`):
    /// replaces token embeddings at each `(start_idx, visual_embeds)` span directly in the GPU
    /// hidden-state buffer before layer 0, then decodes autoregressively on GPU.
    #[allow(clippy::too_many_arguments)]
    pub fn generate_with_embeds(
        &mut self,
        prompt: &[u32],
        visual_spans: &[(usize, Vec<f32>)],
        max_new: usize,
        sampler: &SamplerConfig,
        seed: u64,
        stop_tokens: &[u32],
        mut on_logits: Option<&mut dyn FnMut(&mut [f32])>,
        mut on_token: impl FnMut(u32),
    ) -> BResult<Vec<u32>> {
        if prompt.is_empty() { return Err("gemma runner: empty prompt".into()); }
        if max_new == 0 { return Ok(Vec::new()); }
        self.be.set_device(0)?;
        self.ensure_dev_lora()?;
        let n_tok = prompt.len();
        let h = self.cfg.hidden_size;
        let v = self.cfg.vocab_size;
        let mut hidden = self.embed(prompt);
        for (start_idx, vis) in visual_spans {
            if vis.len() % h != 0 {
                return Err(format!("gemma visual_embeds length {} not divisible by hidden_size {h}", vis.len()));
            }
            let n_vis = vis.len() / h;
            if start_idx + n_vis > n_tok {
                return Err(format!("gemma visual span [{start_idx}..{}) exceeds prompt len {n_tok}", start_idx + n_vis));
            }
            hidden[start_idx * h..(start_idx + n_vis) * h].copy_from_slice(vis);
        }
        self.gpu_kv.reset();
        let d_ple_lm = match &self.ple {
            Some(p) => Some(compute_ple_layer_major_dev(&self.be, &mut self.scratch, &self.cfg, p, prompt, &hidden)?),
            None => None,
        };
        let lscale = self.lscale();
        let lora_sl = if self.lora_enabled { self.lora.as_ref().map(|l| l.layers.as_slice()) } else { None };
        let dev_lora_sl = if self.lora_enabled { self.dev_lora.as_ref().map(|l| l.layers.as_slice()) } else { None };
        let mut shared_kv: [Option<(Vec<f32>, Vec<f32>)>; 2] = [None, None];
        let d_h = gemma_run_layers_infer_dev(
            &self.be, &mut self.scratch, &self.cfg, &self.layers, 0, &hidden, d_ple_lm,
            n_tok, 0, lora_sl, dev_lora_sl, lscale, None, Some(&mut self.gpu_kv), &mut shared_kv, false,
        )?;
        let mut logits = gemma_head_forward_dev(
            &self.be, &mut self.scratch, d_h, self.d_norm, &self.d_lm_head,
            n_tok, true, h, v, self.cfg.rms_norm_eps, self.cfg.final_logit_softcapping,
        )?;
        let mut rng = Rng::new(seed);
        let mut history: Vec<i32> = prompt.iter().map(|&t| t as i32).collect();
        let mut pos = prompt.len();
        let mut generated = Vec::with_capacity(max_new);
        for step in 0..max_new {
            let off = logits.len() - v;
            let last = &mut logits[off..];
            if let Some(ref mut proc_fn) = on_logits { proc_fn(last); }
            let next = helium_core::sample_token(last, &history, sampler, &mut rng) as u32;
            generated.push(next);
            history.push(next as i32);
            on_token(next);
            if stop_tokens.contains(&next) { break; }
            if step + 1 < max_new {
                logits = self.forward_with_cache_inner(&[next], None, pos, true)?;
                pos += 1;
            }
        }
        Ok(generated)
    }

    /// True multi-sequence batched GPU decode (`B` concurrent requests in ONE forward pass):
    /// prefills each request into its own GPU KV cache, then decodes all active requests together
    /// in batched GPU GEMMs (amortizing weight HBM reads by `B×`), retiring each sequence
    /// immediately upon stop token, `max_new`, or client disconnect (`on_token` -> `false`).
    #[allow(clippy::too_many_arguments)]
    pub fn generate_batch_concurrent(
        &mut self,
        prompts: &[&[u32]],
        max_news: &[usize],
        samplers: &[SamplerConfig],
        seeds: &[u64],
        stop_lists: &[&[u32]],
        on_tokens: &mut [Box<dyn FnMut(u32) -> bool + '_>],
    ) -> BResult<Vec<Vec<u32>>> {
        let mut no_poll = || -> Option<GemmaBatchReq<'_>> { None };
        self.generate_batch_continuous_inner(prompts, max_news, samplers, seeds, stop_lists, on_tokens, prompts.len().max(1), &mut no_poll)
    }

    /// Iteration-level continuous batched GPU decode: like [`Self::generate_batch_concurrent`], but
    /// calls `poll_new()` between decode steps whenever `active.len() < max_batch` so newly arriving
    /// HTTP requests are prefilled and join the active `B > 1` GPU decode batch on the very next token.
    #[allow(clippy::too_many_arguments)]
    pub fn generate_batch_continuous<'a>(
        &mut self,
        prompts: &[&[u32]],
        max_news: &[usize],
        samplers: &[SamplerConfig],
        seeds: &[u64],
        stop_lists: &[&[u32]],
        on_tokens: &mut [Box<dyn FnMut(u32) -> bool + 'a>],
        max_batch: usize,
        poll_new: &mut dyn FnMut() -> Option<GemmaBatchReq<'a>>,
    ) -> BResult<Vec<Vec<u32>>> {
        self.generate_batch_continuous_inner(prompts, max_news, samplers, seeds, stop_lists, on_tokens, max_batch.max(1), poll_new)
    }

    #[allow(clippy::too_many_arguments)]
    fn generate_batch_continuous_inner<'a>(
        &mut self,
        prompts: &[&[u32]],
        max_news: &[usize],
        samplers: &[SamplerConfig],
        seeds: &[u64],
        stop_lists: &[&[u32]],
        on_tokens: &mut [Box<dyn FnMut(u32) -> bool + 'a>],
        max_batch: usize,
        poll_new: &mut dyn FnMut() -> Option<GemmaBatchReq<'a>>,
    ) -> BResult<Vec<Vec<u32>>> {
        let n_init = prompts.len();
        if n_init == 0 {
            return Ok(Vec::new());
        }
        self.be.set_device(0)?;
        self.ensure_dev_lora()?;
        let h = self.cfg.hidden_size;
        let v = self.cfg.vocab_size;
        let n_layers = self.layers.len();
        let lscale = self.lscale();

        struct DynSlot<'a> {
            kv: GemmaGpuKvCache,
            result: Vec<u32>,
            history: Vec<i32>,
            rng: Rng,
            pos: usize,
            last_tok: u32,
            max_new: usize,
            sampler: SamplerConfig,
            stops: Vec<u32>,
            on_token: Option<Box<dyn FnMut(u32) -> bool + 'a>>,
            on_done: Option<Box<dyn FnOnce(Result<(), String>) + 'a>>,
        }

        let mut slots: Vec<DynSlot<'a>> = Vec::with_capacity(n_init.max(max_batch));
        for i in 0..n_init {
            slots.push(DynSlot {
                kv: GemmaGpuKvCache::new(n_layers),
                result: Vec::new(),
                history: prompts[i].iter().map(|&t| t as i32).collect(),
                rng: Rng::new(seeds[i]),
                pos: prompts[i].len(),
                last_tok: 0,
                max_new: max_news[i],
                sampler: samplers[i].clone(),
                stops: stop_lists[i].to_vec(),
                on_token: None,
                on_done: None,
            });
        }
        let mut active: Vec<usize> = Vec::with_capacity(max_batch);

        let run_res: BResult<()> = (|| {
            // Prefill initial requests
            for i in 0..n_init {
                if prompts[i].is_empty() {
                    return Err("gemma batch: empty prompt".into());
                }
                if slots[i].max_new == 0 {
                    continue;
                }
                let hidden = self.embed(prompts[i]);
                let d_ple_lm = match &self.ple {
                    Some(p) => Some(compute_ple_layer_major_dev(&self.be, &mut self.scratch, &self.cfg, p, prompts[i], &hidden)?),
                    None => None,
                };
                let lora_sl = if self.lora_enabled { self.lora.as_ref().map(|l| l.layers.as_slice()) } else { None };
                let dev_lora_sl = if self.lora_enabled { self.dev_lora.as_ref().map(|l| l.layers.as_slice()) } else { None };
                let mut shared_kv: [Option<(Vec<f32>, Vec<f32>)>; 2] = [None, None];
                let d_h = gemma_run_layers_infer_dev(
                    &self.be, &mut self.scratch, &self.cfg, &self.layers, 0, &hidden, d_ple_lm,
                    prompts[i].len(), 0, lora_sl, dev_lora_sl, lscale, None, Some(&mut slots[i].kv), &mut shared_kv, false,
                )?;
                let mut logits = gemma_head_forward_dev(
                    &self.be, &mut self.scratch, d_h, self.d_norm, &self.d_lm_head,
                    prompts[i].len(), true, h, v, self.cfg.rms_norm_eps, self.cfg.final_logit_softcapping,
                )?;
                let s = &mut slots[i];
                let tok = helium_core::sample_token(&mut logits, &s.history, &s.sampler, &mut s.rng) as u32;
                s.result.push(tok);
                s.history.push(tok as i32);
                s.last_tok = tok;
                let keep = on_tokens[i](tok);
                if keep && !s.stops.contains(&tok) && s.result.len() < s.max_new {
                    active.push(i);
                } else {
                    s.kv.free_all(&self.be);
                }
            }

            while !active.is_empty() {
                // Mid-decode dynamic admission: pull newly arrived requests while slots remain!
                while active.len() < max_batch {
                    let Some(mut req) = poll_new() else { break };
                    if req.prompt.is_empty() || req.max_new == 0 {
                        if let Some(done) = req.on_done.take() {
                            done(if req.prompt.is_empty() { Err("gemma batch: empty prompt".into()) } else { Ok(()) });
                        }
                        continue;
                    }
                    let idx = slots.len();
                    let mut kv = GemmaGpuKvCache::new(n_layers);
                    let hidden = self.embed(&req.prompt);
                    let d_ple_lm = match &self.ple {
                        Some(p) => Some(compute_ple_layer_major_dev(&self.be, &mut self.scratch, &self.cfg, p, &req.prompt, &hidden)?),
                        None => None,
                    };
                    let lora_sl = if self.lora_enabled { self.lora.as_ref().map(|l| l.layers.as_slice()) } else { None };
                    let dev_lora_sl = if self.lora_enabled { self.dev_lora.as_ref().map(|l| l.layers.as_slice()) } else { None };
                    let mut shared_kv: [Option<(Vec<f32>, Vec<f32>)>; 2] = [None, None];
                    let d_h = gemma_run_layers_infer_dev(
                        &self.be, &mut self.scratch, &self.cfg, &self.layers, 0, &hidden, d_ple_lm,
                        req.prompt.len(), 0, lora_sl, dev_lora_sl, lscale, None, Some(&mut kv), &mut shared_kv, false,
                    )?;
                    let mut logits = gemma_head_forward_dev(
                        &self.be, &mut self.scratch, d_h, self.d_norm, &self.d_lm_head,
                        req.prompt.len(), true, h, v, self.cfg.rms_norm_eps, self.cfg.final_logit_softcapping,
                    )?;
                    let mut history: Vec<i32> = req.prompt.iter().map(|&t| t as i32).collect();
                    let mut rng = Rng::new(req.seed);
                    let tok = helium_core::sample_token(&mut logits, &history, &req.sampler, &mut rng) as u32;
                    history.push(tok as i32);
                    let keep = (req.on_token)(tok);
                    let finished = !keep || req.stops.contains(&tok) || req.max_new <= 1;
                    if finished {
                        kv.free_all(&self.be);
                        if let Some(done) = req.on_done.take() {
                            done(Ok(()));
                        }
                    } else {
                        slots.push(DynSlot {
                            kv,
                            result: vec![tok],
                            history,
                            rng,
                            pos: req.prompt.len(),
                            last_tok: tok,
                            max_new: req.max_new,
                            sampler: req.sampler,
                            stops: req.stops,
                            on_token: Some(req.on_token),
                            on_done: req.on_done,
                        });
                        active.push(idx);
                    }
                }

                let bsz = active.len();
                let cur_toks: Vec<u32> = active.iter().map(|&i| slots[i].last_tok).collect();
                let cur_pos: Vec<usize> = active.iter().map(|&i| slots[i].pos).collect();
                let hidden = self.embed(&cur_toks);
                let d_ple_lm = match &self.ple {
                    Some(p) => Some(compute_ple_layer_major_dev(&self.be, &mut self.scratch, &self.cfg, p, &cur_toks, &hidden)?),
                    None => None,
                };
                let lora_sl = if self.lora_enabled { self.lora.as_ref().map(|l| l.layers.as_slice()) } else { None };
                let dev_lora_sl = if self.lora_enabled { self.dev_lora.as_ref().map(|l| l.layers.as_slice()) } else { None };
                let mut active_kvs: Vec<GemmaGpuKvCache> = Vec::with_capacity(bsz);
                for &i in &active {
                    active_kvs.push(std::mem::replace(&mut slots[i].kv, GemmaGpuKvCache::new(n_layers)));
                }
                let step_res = gemma_run_layers_decode_batch_dev(
                    &self.be, &mut self.scratch, &self.cfg, &self.layers, 0, &hidden, d_ple_lm,
                    &cur_pos, lora_sl, dev_lora_sl, lscale, &mut active_kvs,
                );
                for (&i, kv) in active.iter().zip(active_kvs) {
                    slots[i].kv = kv;
                }
                let d_h = step_res?;
                let mut logits_all = gemma_head_forward_dev(
                    &self.be, &mut self.scratch, d_h, self.d_norm, &self.d_lm_head,
                    bsz, false, h, v, self.cfg.rms_norm_eps, self.cfg.final_logit_softcapping,
                )?;
                let mut next_active = Vec::with_capacity(bsz);
                for (slot, &i) in active.iter().enumerate() {
                    let s = &mut slots[i];
                    s.pos += 1;
                    let row = &mut logits_all[slot * v..(slot + 1) * v];
                    let tok = helium_core::sample_token(row, &s.history, &s.sampler, &mut s.rng) as u32;
                    s.result.push(tok);
                    s.history.push(tok as i32);
                    s.last_tok = tok;
                    let keep = if i < n_init {
                        on_tokens[i](tok)
                    } else if let Some(ref mut cb) = s.on_token {
                        cb(tok)
                    } else {
                        false
                    };
                    if keep && !s.stops.contains(&tok) && s.result.len() < s.max_new {
                        next_active.push(i);
                    } else {
                        s.kv.free_all(&self.be);
                        if let Some(done) = s.on_done.take() {
                            done(Ok(()));
                        }
                    }
                }
                active = next_active;
            }
            Ok(())
        })();

        for s in &mut slots {
            s.kv.free_all(&self.be);
            if let Err(ref e) = run_res {
                if let Some(done) = s.on_done.take() {
                    done(Err(e.clone()));
                }
            }
        }
        run_res?;
        Ok(slots.into_iter().take(n_init).map(|s| s.result).collect())
    }

    pub fn sft_step(&mut self, tokens: &[u32], targets: &[i32], lr: f32, weight_decay: f32) -> BResult<f32> {
        self.sft_step_batch(&[(tokens, targets)], lr, weight_decay)
    }

    pub fn sft_step_batch(&mut self, batch: &[(&[u32], &[i32])], lr: f32, weight_decay: f32) -> BResult<f32> {
        if self.lora.is_none() { return Err("gemma sft: call init_lora first".into()); }
        if batch.is_empty() { return Err("gemma sft: empty batch".into()); }
        self.be.set_device(0)?;
        self.ensure_dev_lora()?;
        let h = self.cfg.hidden_size;
        let v = self.cfg.vocab_size;
        let lscale = self.lora.as_ref().unwrap().scale();
        let mut grads = gemma_lora_layers_zeros_like(&self.lora.as_ref().unwrap().layers);
        let scale = 1.0 / batch.len() as f32;
        let mut loss_sum = 0.0f32;
        let gpu_ce = self.d_lm_head.is_device();

        for &(tokens, targets) in batch {
            let n_tok = tokens.len();
            let n_valid = targets.iter().filter(|&&t| t != -100 && t >= 0 && (t as usize) < v).count();
            if n_valid == 0 { continue; }
            let hidden = self.embed(tokens);
            let ple_all = match &self.ple {
                Some(p) => Some(compute_ple_on_dev(&self.be, &mut self.scratch, &self.cfg, p, tokens, &hidden)?),
                None => None,
            };
            let lora_sl = self.lora.as_ref().map(|l| l.layers.as_slice());
            let mut shared_kv: [Option<(Vec<f32>, Vec<f32>)>; 2] = [None, None];
            let (d_hidden, saved) = gemma_run_layers_train_dev(
                &self.be, &mut self.scratch, &self.cfg, &self.layers, 0, &hidden, ple_all.as_deref(),
                n_tok, lora_sl, lscale, &mut shared_kv,
            )?;

            let d_dh = if gpu_ce && targets.len() == n_tok {
                let d_h_copy = self.scratch.slot(&self.be, 73, n_tok * h * 4)?;
                self.be.copy_d2d(d_h_copy, d_hidden, n_tok * h * 4)?;
                let d_xn = self.scratch.slot(&self.be, 71, n_tok * h * 4)?;
                self.be.rmsnorm_fwd(d_hidden, self.d_norm, d_xn, n_tok, h, self.cfg.rms_norm_eps)?;
                let d_dhf = self.scratch.slot(&self.be, 72, n_tok * h * 4)?;
                let weights = vec![-scale / (n_valid as f32); n_tok];
                let logp = gemma_head_weighted_ce_bwd_dev(
                    &self.be, &mut self.scratch, d_xn, &self.d_lm_head,
                    targets, &weights, n_tok, h, v, self.cfg.final_logit_softcapping, d_dhf,
                )?;
                let loss = -logp.iter().map(|&x| x as f64).sum::<f64>() as f32 / (n_valid as f32);
                loss_sum += loss * scale;
                let d_dh = self.scratch.slot(&self.be, 70, n_tok * h * 4)?;
                self.be.rmsnorm_bwd(d_h_copy, self.d_norm, d_dhf, d_dh, n_tok, h, self.cfg.rms_norm_eps, false)?;
                d_dh
            } else {
                let hid_h: Vec<f32> = download(&self.be, d_hidden, n_tok * h)?;
                let d_xn = self.scratch.slot(&self.be, 71, n_tok * h * 4)?;
                self.be.rmsnorm_fwd(d_hidden, self.d_norm, d_xn, n_tok, h, self.cfg.rms_norm_eps)?;
                let xn_h: Vec<f32> = download(&self.be, d_xn, n_tok * h)?;
                let logits_pre = self.d_lm_head.forward(&self.be, &mut self.scratch, &xn_h, n_tok)?;
                let mut logits = logits_pre.clone();
                if let Some(cap) = self.cfg.final_logit_softcapping { apply_softcap_inplace(&mut logits, cap); }
                let (loss, mut dlogits) = cross_entropy(&logits, targets, v, -100);
                if batch.len() > 1 { for g in &mut dlogits { *g *= scale; } }
                if let Some(cap) = self.cfg.final_logit_softcapping {
                    let mut dp = vec![0.0f32; dlogits.len()];
                    softcap_bwd(&logits_pre, &dlogits, cap, &mut dp);
                    dlogits = dp;
                }
                loss_sum += loss * scale;
                let mut dhf = vec![0.0f32; n_tok * h];
                self.d_lm_head.backward_dx(&self.be, &mut self.scratch, &dlogits, n_tok, &mut dhf)?;
                let d_h_in = self.scratch.upload_slot(&self.be, 73, &hid_h)?;
                let d_dhf = self.scratch.upload_slot(&self.be, 72, &dhf)?;
                let d_dh = self.scratch.slot(&self.be, 70, n_tok * h * 4)?;
                self.be.rmsnorm_bwd(d_h_in, self.d_norm, d_dhf, d_dh, n_tok, h, self.cfg.rms_norm_eps, false)?;
                d_dh
            };

            let mut shared_dkv: [Option<(Vec<f32>, Vec<f32>)>; 2] = [None, None];
            gemma_run_layers_backward_dev(
                &self.be, &mut self.scratch, &self.cfg, &self.layers, 0, &saved, ple_all.as_deref(),
                d_dh, n_tok, lora_sl, Some(&mut grads), lscale, &mut shared_dkv,
            )?;
        }

        gemma_adam_update_layers(
            &mut self.lora.as_mut().unwrap().layers,
            &grads,
            self.adam.as_mut().unwrap(),
            lr,
            weight_decay,
        );
        self.dev_lora_dirty = true;
        self.gpu_kv.reset();
        Ok(loss_sum)
    }

    #[allow(clippy::type_complexity)]
    pub fn dpo_step_batch(
        &mut self,
        pairs: &[(&[u32], &[i32], &[u32], &[i32], f64, f64)],
        beta: f64,
        label_smoothing: f64,
        lr: f32,
        weight_decay: f32,
    ) -> BResult<DeepSeekDpoStats> {
        if self.lora.is_none() { return Err("gemma dpo: call init_lora first".into()); }
        if pairs.is_empty() { return Err("gemma dpo: empty pairs".into()); }
        self.be.set_device(0)?;
        self.ensure_dev_lora()?;
        let h = self.cfg.hidden_size;
        let v = self.cfg.vocab_size;
        let lscale = self.lora.as_ref().unwrap().scale();
        let mut grads = gemma_lora_layers_zeros_like(&self.lora.as_ref().unwrap().layers);
        let n_pairs = pairs.len() as f64;
        let mut st = DeepSeekDpoStats::default();
        let gpu_ce = self.d_lm_head.is_device();

        for &(c_toks, c_tgs, r_toks, r_tgs, ref_c, ref_r) in pairs {
            let lora_sl = self.lora.as_ref().map(|l| l.layers.as_slice());

            // Chosen forward
            let nc = c_toks.len();
            let emb_c = self.embed(c_toks);
            let ple_c = match &self.ple { Some(p) => Some(compute_ple_on_dev(&self.be, &mut self.scratch, &self.cfg, p, c_toks, &emb_c)?), None => None };
            let mut skv_c = [None, None];
            let (d_hc, sv_c) = gemma_run_layers_train_dev(&self.be, &mut self.scratch, &self.cfg, &self.layers, 0, &emb_c, ple_c.as_deref(), nc, lora_sl, lscale, &mut skv_c)?;
            let hid_c: Vec<f32> = download(&self.be, d_hc, nc * h)?;
            let lp_c = if gpu_ce {
                let d_xn = self.scratch.slot(&self.be, 71, nc * h * 4)?;
                self.be.rmsnorm_fwd(d_hc, self.d_norm, d_xn, nc, h, self.cfg.rms_norm_eps)?;
                gemma_head_logprobs_dev(&self.be, &mut self.scratch, d_xn, &self.d_lm_head, c_tgs, nc, h, v, self.cfg.final_logit_softcapping)?
            } else {
                let l = gemma_head_forward_dev(&self.be, &mut self.scratch, d_hc, self.d_norm, &self.d_lm_head, nc, false, h, v, self.cfg.rms_norm_eps, self.cfg.final_logit_softcapping)?;
                logprobs_from_logits(&l, c_tgs, v)
            };
            let pi_c: f64 = lp_c.iter().map(|&x| x as f64).sum();

            // Rejected forward
            let nr = r_toks.len();
            let emb_r = self.embed(r_toks);
            let ple_r = match &self.ple { Some(p) => Some(compute_ple_on_dev(&self.be, &mut self.scratch, &self.cfg, p, r_toks, &emb_r)?), None => None };
            let mut skv_r = [None, None];
            let (d_hr, sv_r) = gemma_run_layers_train_dev(&self.be, &mut self.scratch, &self.cfg, &self.layers, 0, &emb_r, ple_r.as_deref(), nr, lora_sl, lscale, &mut skv_r)?;
            let hid_r: Vec<f32> = download(&self.be, d_hr, nr * h)?;
            let lp_r = if gpu_ce {
                let d_xn = self.scratch.slot(&self.be, 71, nr * h * 4)?;
                self.be.rmsnorm_fwd(d_hr, self.d_norm, d_xn, nr, h, self.cfg.rms_norm_eps)?;
                gemma_head_logprobs_dev(&self.be, &mut self.scratch, d_xn, &self.d_lm_head, r_tgs, nr, h, v, self.cfg.final_logit_softcapping)?
            } else {
                let l = gemma_head_forward_dev(&self.be, &mut self.scratch, d_hr, self.d_norm, &self.d_lm_head, nr, false, h, v, self.cfg.rms_norm_eps, self.cfg.final_logit_softcapping)?;
                logprobs_from_logits(&l, r_tgs, v)
            };
            let pi_r: f64 = lp_r.iter().map(|&x| x as f64).sum();

            let (loss, gc, gr) = dpo_pair_loss(pi_c, pi_r, ref_c, ref_r, beta, label_smoothing);
            let gc_s = (gc / n_pairs) as f32;
            let gr_s = (gr / n_pairs) as f32;
            let w_c: Vec<f32> = c_tgs.iter().map(|&t| if t != -100 && t >= 0 { gc_s } else { 0.0 }).collect();
            let w_r: Vec<f32> = r_tgs.iter().map(|&t| if t != -100 && t >= 0 { gr_s } else { 0.0 }).collect();

            for (hid, sv, ple_s, tgs, wts, nt) in [
                (&hid_c, &sv_c, ple_c.as_deref(), c_tgs, &w_c, nc),
                (&hid_r, &sv_r, ple_r.as_deref(), r_tgs, &w_r, nr),
            ] {
                let d_h_in = self.scratch.upload_slot(&self.be, 73, hid)?;
                let d_xn = self.scratch.slot(&self.be, 71, nt * h * 4)?;
                self.be.rmsnorm_fwd(d_h_in, self.d_norm, d_xn, nt, h, self.cfg.rms_norm_eps)?;
                let d_dh = if gpu_ce {
                    let d_dhf = self.scratch.slot(&self.be, 72, nt * h * 4)?;
                    gemma_head_weighted_ce_bwd_dev(&self.be, &mut self.scratch, d_xn, &self.d_lm_head, tgs, wts, nt, h, v, self.cfg.final_logit_softcapping, d_dhf)?;
                    let d_out = self.scratch.slot(&self.be, 70, nt * h * 4)?;
                    self.be.rmsnorm_bwd(d_h_in, self.d_norm, d_dhf, d_out, nt, h, self.cfg.rms_norm_eps, false)?;
                    d_out
                } else {
                    let xn_h: Vec<f32> = download(&self.be, d_xn, nt * h)?;
                    let lpre = self.d_lm_head.forward(&self.be, &mut self.scratch, &xn_h, nt)?;
                    let mut l = lpre.clone();
                    if let Some(cap) = self.cfg.final_logit_softcapping { apply_softcap_inplace(&mut l, cap); }
                    let mut dl = dlogits_from_dlogp(&l, tgs, wts, v);
                    if let Some(cap) = self.cfg.final_logit_softcapping {
                        let mut dp = vec![0.0f32; dl.len()];
                        softcap_bwd(&lpre, &dl, cap, &mut dp);
                        dl = dp;
                    }
                    let mut dhf = vec![0.0f32; nt * h];
                    self.d_lm_head.backward_dx(&self.be, &mut self.scratch, &dl, nt, &mut dhf)?;
                    let d_dhf = self.scratch.upload_slot(&self.be, 72, &dhf)?;
                    let d_out = self.scratch.slot(&self.be, 70, nt * h * 4)?;
                    self.be.rmsnorm_bwd(d_h_in, self.d_norm, d_dhf, d_out, nt, h, self.cfg.rms_norm_eps, false)?;
                    d_out
                };
                let mut sdkv = [None, None];
                gemma_run_layers_backward_dev(&self.be, &mut self.scratch, &self.cfg, &self.layers, 0, sv, ple_s, d_dh, nt, lora_sl, Some(&mut grads), lscale, &mut sdkv)?;
            }

            let cr = beta * (pi_c - ref_c);
            let rjr = beta * (pi_r - ref_r);
            st.loss += loss / n_pairs;
            st.margin += (cr - rjr) / n_pairs;
            st.accuracy += if cr > rjr { 1.0 / n_pairs } else { 0.0 };
            st.chosen_reward += cr / n_pairs;
            st.rejected_reward += rjr / n_pairs;
        }
        gemma_adam_update_layers(&mut self.lora.as_mut().unwrap().layers, &grads, self.adam.as_mut().unwrap(), lr, weight_decay);
        self.dev_lora_dirty = true;
        self.gpu_kv.reset();
        Ok(st)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn grpo_step(
        &mut self,
        samples: &[DeepSeekGrpoSample<'_>],
        eps_lo: f64,
        eps_hi: f64,
        beta: f64,
        token_norm: bool,
        lr: f32,
        weight_decay: f32,
    ) -> BResult<DeepSeekGrpoStats> {
        if self.lora.is_none() { return Err("gemma grpo: call init_lora first".into()); }
        let h = self.cfg.hidden_size;
        let v = self.cfg.vocab_size;
        let denom = if token_norm {
            samples.iter().map(|s| s.targets.iter().filter(|&&t| t != -100 && t >= 0).count() as f64).sum::<f64>()
        } else {
            samples.iter().filter(|s| s.targets.iter().any(|&t| t != -100 && t >= 0)).count() as f64
        };
        if denom == 0.0 { return Ok(DeepSeekGrpoStats::default()); }
        self.be.set_device(0)?;
        let lscale = self.lora.as_ref().unwrap().scale();
        let mut grads = gemma_lora_layers_zeros_like(&self.lora.as_ref().unwrap().layers);
        let mut st = DeepSeekGrpoStats::default();
        let gpu_ce = self.d_lm_head.is_device();

        for smp in samples {
            let n_valid = smp.targets.iter().filter(|&&t| t != -100 && t >= 0).count();
            if n_valid == 0 { continue; }
            let nt = smp.tokens.len();
            let lora_sl = self.lora.as_ref().map(|l| l.layers.as_slice());
            let emb = self.embed(smp.tokens);
            let ple_s = match &self.ple { Some(p) => Some(compute_ple_on_dev(&self.be, &mut self.scratch, &self.cfg, p, smp.tokens, &emb)?), None => None };
            let mut skv = [None, None];
            let (d_hid, sv) = gemma_run_layers_train_dev(&self.be, &mut self.scratch, &self.cfg, &self.layers, 0, &emb, ple_s.as_deref(), nt, lora_sl, lscale, &mut skv)?;
            let hid_h: Vec<f32> = download(&self.be, d_hid, nt * h)?;
            let d_xn = self.scratch.slot(&self.be, 71, nt * h * 4)?;
            self.be.rmsnorm_fwd(d_hid, self.d_norm, d_xn, nt, h, self.cfg.rms_norm_eps)?;
            let lp = if gpu_ce {
                gemma_head_logprobs_dev(&self.be, &mut self.scratch, d_xn, &self.d_lm_head, smp.targets, nt, h, v, self.cfg.final_logit_softcapping)?
            } else {
                let l = gemma_head_forward_dev(&self.be, &mut self.scratch, d_hid, self.d_norm, &self.d_lm_head, nt, false, h, v, self.cfg.rms_norm_eps, self.cfg.final_logit_softcapping)?;
                logprobs_from_logits(&l, smp.targets, v)
            };

            let w_scale = if token_norm { 1.0 / denom } else { 1.0 / (denom * n_valid as f64) };
            let mut wts = vec![0.0f32; nt];
            for t in 0..nt {
                if smp.targets[t] == -100 || smp.targets[t] < 0 { continue; }
                let logp = lp[t] as f64;
                let old_lp = smp.old_logprobs.map_or(logp, |o| o[t] as f64);
                let ratio = (logp - old_lp).clamp(-20.0, 20.0).exp();
                let adv = smp.advantage as f64;
                let unclipped = ratio * adv;
                let clipped = ratio.clamp(1.0 - eps_lo, 1.0 + eps_hi) * adv;
                let use_clip = clipped < unclipped;
                let pg_loss = -unclipped.min(clipped);
                let d_pg_dlogp = if use_clip { 0.0 } else { -ratio * adv };
                let (kl, d_kl_dlogp) = if beta != 0.0 {
                    if let Some(rlp) = smp.ref_logprobs {
                        let d = (rlp[t] as f64 - logp).clamp(-20.0, 20.0);
                        let ed = d.exp();
                        (ed - d - 1.0, 1.0 - ed)
                    } else { (0.0, 0.0) }
                } else { (0.0, 0.0) };
                st.loss += w_scale * (pg_loss + beta * kl);
                st.kl_mean += kl;
                st.tokens += 1;
                if use_clip { st.clipped += 1; }
                wts[t] = (w_scale * (d_pg_dlogp + beta * d_kl_dlogp)) as f32;
            }
            if wts.iter().all(|&w| w == 0.0) { continue; }
            let d_h_in = self.scratch.upload_slot(&self.be, 73, &hid_h)?;
            let d_dh = if gpu_ce {
                let d_dhf = self.scratch.slot(&self.be, 72, nt * h * 4)?;
                gemma_head_weighted_ce_bwd_dev(&self.be, &mut self.scratch, d_xn, &self.d_lm_head, smp.targets, &wts, nt, h, v, self.cfg.final_logit_softcapping, d_dhf)?;
                let d_out = self.scratch.slot(&self.be, 70, nt * h * 4)?;
                self.be.rmsnorm_bwd(d_h_in, self.d_norm, d_dhf, d_out, nt, h, self.cfg.rms_norm_eps, false)?;
                d_out
            } else {
                let xn_h: Vec<f32> = download(&self.be, d_xn, nt * h)?;
                let lpre = self.d_lm_head.forward(&self.be, &mut self.scratch, &xn_h, nt)?;
                let mut l = lpre.clone();
                if let Some(cap) = self.cfg.final_logit_softcapping { apply_softcap_inplace(&mut l, cap); }
                let mut dl = dlogits_from_dlogp(&l, smp.targets, &wts, v);
                if let Some(cap) = self.cfg.final_logit_softcapping {
                    let mut dp = vec![0.0f32; dl.len()];
                    softcap_bwd(&lpre, &dl, cap, &mut dp);
                    dl = dp;
                }
                let mut dhf = vec![0.0f32; nt * h];
                self.d_lm_head.backward_dx(&self.be, &mut self.scratch, &dl, nt, &mut dhf)?;
                let d_dhf = self.scratch.upload_slot(&self.be, 72, &dhf)?;
                let d_out = self.scratch.slot(&self.be, 70, nt * h * 4)?;
                self.be.rmsnorm_bwd(d_h_in, self.d_norm, d_dhf, d_out, nt, h, self.cfg.rms_norm_eps, false)?;
                d_out
            };
            let mut sdkv = [None, None];
            gemma_run_layers_backward_dev(&self.be, &mut self.scratch, &self.cfg, &self.layers, 0, &sv, ple_s.as_deref(), d_dh, nt, lora_sl, Some(&mut grads), lscale, &mut sdkv)?;
        }
        if st.tokens > 0 { st.kl_mean /= st.tokens as f64; }
        gemma_adam_update_layers(&mut self.lora.as_mut().unwrap().layers, &grads, self.adam.as_mut().unwrap(), lr, weight_decay);
        self.dev_lora_dirty = true;
        self.gpu_kv.reset();
        Ok(st)
    }
}

#[inline]
fn gemma_argmax(logits: &[f32]) -> u32 {
    let mut best_i = 0usize;
    let mut best_v = f32::NEG_INFINITY;
    for (i, &v) in logits.iter().enumerate() {
        if v > best_v {
            best_v = v;
            best_i = i;
        }
    }
    best_i as u32
}

/// Convert raw logits to a normalized probability distribution honoring `temperature`, `top_k`, `top_p`, and `min_p`.
fn gemma_logits_to_probs(logits: &[f32], sampler: &SamplerConfig) -> Vec<f32> {
    let inv_t = 1.0 / sampler.temperature.max(1e-7);
    let max_l = logits.iter().map(|&x| x * inv_t).fold(f32::NEG_INFINITY, f32::max);
    let mut probs = vec![0.0f32; logits.len()];
    let mut sum = 0.0f64;
    for (p, &l) in probs.iter_mut().zip(logits.iter()) {
        let e = ((l * inv_t - max_l) as f64).exp();
        *p = e as f32;
        sum += e;
    }
    if sum > 0.0 {
        let inv_s = (1.0 / sum) as f32;
        for p in &mut probs {
            *p *= inv_s;
        }
    } else if !probs.is_empty() {
        probs[0] = 1.0;
        return probs;
    }

    let use_top_k = sampler.top_k > 0 && sampler.top_k < probs.len();
    let use_top_p = sampler.top_p > 0.0 && sampler.top_p < 1.0;
    let use_min_p = sampler.min_p > 0.0;
    if use_top_k || use_top_p || use_min_p {
        let mut order: Vec<(usize, f32)> = probs.iter().copied().enumerate().collect();
        order.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        if use_top_k {
            order.truncate(sampler.top_k);
        }
        if use_min_p && !order.is_empty() {
            let thresh = order[0].1 * sampler.min_p;
            let keep = order.iter().take_while(|&&(_, p)| p >= thresh).count().max(1);
            order.truncate(keep);
        }
        let mut kept = vec![0.0f32; logits.len()];
        let mut cum = 0.0f64;
        for (idx, p) in order {
            kept[idx] = p;
            cum += p as f64;
            if use_top_p && cum >= sampler.top_p as f64 {
                break;
            }
        }
        if cum > 0.0 {
            let inv_c = (1.0 / cum) as f32;
            for p in &mut kept {
                *p *= inv_c;
            }
            probs = kept;
        }
    }
    probs
}

fn gemma_sample_categorical(probs: &[f32], rng: &mut Rng) -> u32 {
    let u = rng.next_f32() as f64;
    let mut cdf = 0.0f64;
    let mut last_nz = 0usize;
    for (i, &p) in probs.iter().enumerate() {
        if p > 0.0 {
            last_nz = i;
            cdf += p as f64;
            if u < cdf {
                return i as u32;
            }
        }
    }
    last_nz as u32
}

/// Lossless KV-cached speculative decoding (Leviathan et al., 2023) for single-device Gemma 1/2/3/4.
///
/// Both `target` (e.g. `Gemma-4-31B-it` or `Gemma-4-26B-A4B`, with optional GPU-resident LoRA)
/// and `draft` (e.g. `Gemma-4-E2B`) keep persistent GPU KV caches and use CUDA Graph decode
/// during drafting, batched thin-GEMM verification on the target, and O(1) KV rollback on rejection.
/// Guarantees exact token-for-token parity for greedy decoding and exact distribution parity
/// via rejection + residual sampling for stochastic decoding.
#[allow(clippy::too_many_arguments)]
pub fn speculative_generate_gemma<B: Backend>(
    target: &mut GemmaBackendRunner<B>,
    draft: &mut GemmaBackendRunner<B>,
    prompt: &[u32],
    max_new: usize,
    draft_k: usize,
    sampler: &SamplerConfig,
    seed: u64,
    stop_tokens: &[u32],
    on_logits: Option<&mut dyn FnMut(&mut [f32])>,
    mut on_token: impl FnMut(u32),
) -> BResult<(Vec<u32>, SpeculativeStats)> {
    if prompt.is_empty() {
        return Err("speculative_generate_gemma: empty prompt".into());
    }
    if draft_k == 0 {
        return Err("speculative_generate_gemma: draft_k must be >= 1".into());
    }
    let v = target.cfg.vocab_size;
    if v != draft.cfg.vocab_size {
        return Err(format!(
            "speculative_generate_gemma: vocab mismatch (target {v} != draft {})",
            draft.cfg.vocab_size
        ));
    }
    if max_new == 0 {
        return Ok((Vec::new(), SpeculativeStats::default()));
    }

    // Grammar-constrained or repetition-penalty decoding falls back cleanly to standard target decoding.
    if on_logits.is_some() || (sampler.repetition_penalty - 1.0).abs() >= 1e-6 {
        let toks = target.generate_with_sampler(prompt, max_new, sampler, seed, stop_tokens, on_logits, on_token)?;
        let n = toks.len();
        return Ok((toks, SpeculativeStats { generated_tokens: n, target_steps: n, ..Default::default() }));
    }

    let is_greedy = sampler.temperature <= 0.0;
    let mut stats = SpeculativeStats::default();
    let mut generated = Vec::with_capacity(max_new);
    target.gpu_kv.reset();
    draft.gpu_kv.reset();

    if is_greedy {
        let first = target.step_greedy_gpu_only(prompt, 0)?;
        stats.target_steps += 1;
        generated.push(first);
        on_token(first);
        if stop_tokens.contains(&first) || generated.len() >= max_new {
            stats.generated_tokens = generated.len();
            return Ok((generated, stats));
        }

        // Populate draft GPU KV cache for the prompt once (skipping lm_head).
        draft.prefill_kv_only(prompt, 0)?;
        let mut cur_pos = prompt.len();
        let mut pending = first;

        while generated.len() < max_new {
            let remaining = max_new - generated.len();
            if remaining == 1 {
                let last = target.step_greedy_gpu_only(&[pending], cur_pos)?;
                stats.target_steps += 1;
                generated.push(last);
                on_token(last);
                break;
            }
            let m_cap = draft_k.min(remaining);

            // 1) Draft up to `m_cap` candidate tokens via CUDA Graph single-token decode.
            let mut draft_toks = Vec::with_capacity(m_cap);
            let mut d_in = pending;
            for j in 0..m_cap {
                let dt = draft.step_greedy_gpu_only(&[d_in], cur_pos + j)?;
                draft_toks.push(dt);
                d_in = dt;
                if stop_tokens.contains(&dt) {
                    break;
                }
            }
            let m = draft_toks.len();
            stats.draft_tokens_proposed += m;

            // 2) Target verifies `[pending, d_0, ..., d_{m-1}]` in a single batched pass (GPU argmax).
            let mut verify_in = Vec::with_capacity(m + 1);
            verify_in.push(pending);
            verify_in.extend_from_slice(&draft_toks);
            let t_preds = target.step_greedy_gpu_only_batch(&verify_in, cur_pos)?;
            stats.target_steps += 1;

            // 3) Greedy accept/reject.
            let mut accepted = 0usize;
            let mut next_tok = t_preds[m];
            for i in 0..m {
                if t_preds[i] == draft_toks[i] {
                    accepted += 1;
                } else {
                    next_tok = t_preds[i];
                    break;
                }
            }
            stats.draft_tokens_accepted += accepted;

            // 4) Emit accepted draft tokens + corrected/bonus token.
            let mut stopped = false;
            for &tok in &draft_toks[..accepted] {
                generated.push(tok);
                on_token(tok);
                if stop_tokens.contains(&tok) || generated.len() >= max_new {
                    stopped = true;
                    break;
                }
            }
            if !stopped && generated.len() < max_new {
                generated.push(next_tok);
                on_token(next_tok);
                if stop_tokens.contains(&next_tok) || generated.len() >= max_new {
                    stopped = true;
                }
            }
            if stopped {
                break;
            }

            // 5) O(1) KV cache alignment so both caches cover `[0..new_pos)`.
            let new_pos = cur_pos + 1 + accepted;
            target.rollback_kv(new_pos);
            if accepted == m {
                if draft.d_lm_head.is_device() {
                    let _ = draft.step_greedy_gpu_only(&[draft_toks[m - 1]], cur_pos + m)?;
                } else {
                    draft.prefill_kv_only(&[draft_toks[m - 1]], cur_pos + m)?;
                }
            } else {
                draft.rollback_kv(new_pos);
            }
            cur_pos = new_pos;
            pending = next_tok;
        }
    } else {
        let mut rng = Rng::new(seed);
        let first_logits = target.forward_with_cache_inner(prompt, None, 0, true)?;
        stats.target_steps += 1;
        let p0 = gemma_logits_to_probs(&first_logits[first_logits.len() - v..], sampler);
        let first = gemma_sample_categorical(&p0, &mut rng);
        generated.push(first);
        on_token(first);
        if stop_tokens.contains(&first) || generated.len() >= max_new {
            stats.generated_tokens = generated.len();
            return Ok((generated, stats));
        }

        draft.prefill_kv_only(prompt, 0)?;
        let mut cur_pos = prompt.len();
        let mut pending = first;

        while generated.len() < max_new {
            let remaining = max_new - generated.len();
            if remaining == 1 {
                let logits = target.forward_with_cache_inner(&[pending], None, cur_pos, true)?;
                stats.target_steps += 1;
                let p = gemma_logits_to_probs(&logits[logits.len() - v..], sampler);
                let last = gemma_sample_categorical(&p, &mut rng);
                generated.push(last);
                on_token(last);
                break;
            }
            let m_cap = draft_k.min(remaining);

            // 1) Draft up to `m_cap` tokens with cached probabilities.
            let mut draft_toks = Vec::with_capacity(m_cap);
            let mut draft_probs: Vec<Vec<f32>> = Vec::with_capacity(m_cap);
            let mut d_in = pending;
            for j in 0..m_cap {
                let d_logits = draft.forward_with_cache_inner(&[d_in], None, cur_pos + j, true)?;
                let q = gemma_logits_to_probs(&d_logits[d_logits.len() - v..], sampler);
                let dt = gemma_sample_categorical(&q, &mut rng);
                draft_toks.push(dt);
                draft_probs.push(q);
                d_in = dt;
                if stop_tokens.contains(&dt) {
                    break;
                }
            }
            let m = draft_toks.len();
            stats.draft_tokens_proposed += m;

            // 2) Batched target verification across `m + 1` positions.
            let mut verify_in = Vec::with_capacity(m + 1);
            verify_in.push(pending);
            verify_in.extend_from_slice(&draft_toks);
            let t_logits = target.forward_with_cache_inner(&verify_in, None, cur_pos, false)?;
            stats.target_steps += 1;

            // 3) Exact rejection sampling + residual distribution `normalize(max(0, p - q))`.
            let mut accepted = 0usize;
            let mut rejected_tok: Option<u32> = None;
            for i in 0..m {
                let row = &t_logits[i * v..(i + 1) * v];
                let p = gemma_logits_to_probs(row, sampler);
                let q = &draft_probs[i];
                let idx = draft_toks[i] as usize;
                let p_tok = p[idx];
                let q_tok = q[idx];
                let accept_prob = if q_tok <= 0.0 {
                    if p_tok > 0.0 { 1.0 } else { 0.0 }
                } else {
                    (p_tok / q_tok).min(1.0)
                };
                if rng.next_f32() < accept_prob {
                    accepted += 1;
                } else {
                    let mut residual = vec![0.0f32; v];
                    let mut rsum = 0.0f64;
                    for k in 0..v {
                        let d = (p[k] - q[k]).max(0.0);
                        residual[k] = d;
                        rsum += d as f64;
                    }
                    let corr = if rsum > 0.0 {
                        let inv = (1.0 / rsum) as f32;
                        for r in &mut residual {
                            *r *= inv;
                        }
                        gemma_sample_categorical(&residual, &mut rng)
                    } else {
                        gemma_sample_categorical(&p, &mut rng)
                    };
                    rejected_tok = Some(corr);
                    break;
                }
            }
            stats.draft_tokens_accepted += accepted;

            // 4) Emit accepted draft tokens + corrected/bonus token.
            let mut stopped = false;
            for &tok in &draft_toks[..accepted] {
                generated.push(tok);
                on_token(tok);
                if stop_tokens.contains(&tok) || generated.len() >= max_new {
                    stopped = true;
                    break;
                }
            }
            let next_tok = match rejected_tok {
                Some(t) => t,
                None => {
                    let bonus_p = gemma_logits_to_probs(&t_logits[m * v..(m + 1) * v], sampler);
                    gemma_sample_categorical(&bonus_p, &mut rng)
                }
            };
            if !stopped && generated.len() < max_new {
                generated.push(next_tok);
                on_token(next_tok);
                if stop_tokens.contains(&next_tok) || generated.len() >= max_new {
                    stopped = true;
                }
            }
            if stopped {
                break;
            }

            // 5) O(1) KV cache alignment.
            let new_pos = cur_pos + 1 + accepted;
            target.rollback_kv(new_pos);
            if accepted == m {
                draft.prefill_kv_only(&[draft_toks[m - 1]], cur_pos + m)?;
            } else {
                draft.rollback_kv(new_pos);
            }
            cur_pos = new_pos;
            pending = next_tok;
        }
    }

    stats.generated_tokens = generated.len();
    stats.acceptance_rate = if stats.draft_tokens_proposed > 0 {
        stats.draft_tokens_accepted as f32 / stats.draft_tokens_proposed as f32
    } else {
        0.0
    };
    Ok((generated, stats))
}

// ================================================================================================
// Multi-GPU GPipe GemmaPipeRunner<B>
// ================================================================================================

struct GemmaStage<B: Backend> {
    be: B,
    device_id: usize,
    range: Range<usize>,
    layers: Vec<DevGemmaLayer>,
    d_norm: Option<DPtr>,
    d_lm_head: Option<DevLinear>,
    allocs: Vec<DPtr>,
    scratch: DevScratch,
    gpu_kv: GemmaGpuKvCache,
    lora: Option<Vec<GemmaLoraLayer>>,
    adam: Option<GemmaAdamState>,
}

impl<B: Backend> Drop for GemmaStage<B> {
    fn drop(&mut self) {
        let _ = self.be.set_device(self.device_id);
        self.gpu_kv.free_all(&self.be);
        self.scratch.free_all(&self.be);
        for &p in &self.allocs {
            self.be.free(p);
        }
    }
}

/// Multi-GPU GPipe layer-sharded Gemma 1/2/3/4 runner (supports inference, prefix cache, multi-LoRA, SFT, DPO, GRPO).
pub struct GemmaPipeRunner<B: Backend> {
    pub cfg: GemmaConfig,
    pub linear_format: LinearFormat,
    embed_tokens_bf16: Vec<u16>,
    ple: Option<DevGemmaPleModel>,
    ple_allocs: Vec<DPtr>,
    stages: Vec<GemmaStage<B>>,
    lora_r: usize,
    lora_alpha: f32,
    lora_enabled: bool,
    lora_registry: GemmaLoraRegistry,
    prefix_cache: GemmaPrefixCache,
}

impl<B: Backend> Drop for GemmaPipeRunner<B> {
    fn drop(&mut self) {
        if let Some(st0) = self.stages.first() {
            let _ = st0.be.set_device(st0.device_id);
            for &p in &self.ple_allocs {
                st0.be.free(p);
            }
        }
    }
}

impl<B: Backend> GemmaPipeRunner<B> {
    #[allow(clippy::too_many_arguments)]
    pub fn from_hsfq_sharded_with_devices(
        path: &Path,
        backends: Vec<B>,
        devices: &[usize],
        split: Option<&[usize]>,
        lora_r: usize,
        lora_alpha: f32,
        include_mlp: bool,
        seed: u64,
    ) -> Result<Self, String> {
        if backends.is_empty() || backends.len() != devices.len() {
            return Err("gpipe gemma: backends and devices must be non-empty and equal length".into());
        }
        let f = StFile::open(path)?;
        if f.metadata.get("format").map(|s| s.as_str()) != Some(HSFQ_GEMMA_FORMAT) {
            return Err(format!("{}: not a Gemma hsfq file", path.display()));
        }
        let cfg = GemmaConfig::from_json_str(f.metadata.get("config_json").ok_or("gemma hsfq: missing config_json")?)?;
        let linear_format = LinearFormat::parse(f.metadata.get("linear_format").map(|s| s.as_str()).unwrap_or("nf4"))?;
        let ranges = ranges_from_split(cfg.num_hidden_layers, backends.len(), split)?;
        let add1 = cfg.norm_add_one;

        let embed_tokens_bf16 = read_bf16_u16_fast(&f, "model.embed_tokens.weight")?;

        let n_stages = backends.len();
        let mut stages = Vec::with_capacity(n_stages);
        let mut ple_allocs = Vec::new();
        let mut ple_opt = None;

        for (si, ((be, &dev), range)) in backends.into_iter().zip(devices.iter()).zip(ranges.into_iter()).enumerate() {
            be.set_device(dev)?;
            if si == 0 && cfg.hidden_size_per_layer_input > 0 {
                let pd = cfg.hidden_size_per_layer_input;
                let lpd = cfg.num_hidden_layers * pd;
                let ple_emb_bf16 = read_bf16_u16_fast(&f, "model.embed_tokens_per_layer.weight")?;
                let proj_lin = read_hsfq_linear(&f, "model.per_layer_model_projection.weight", lpd, cfg.hidden_size)?;
                let proj = DevLinear::upload(&be, &proj_lin, &mut ple_allocs)?;
                let pn = upload_f32_vec(&be, &adj_norm_vec(f.read_f32("model.per_layer_projection_norm.weight")?, add1), &mut ple_allocs)?;
                ple_opt = Some(DevGemmaPleModel {
                    embed_tokens_per_layer_bf16: ple_emb_bf16,
                    per_layer_model_projection: proj,
                    d_per_layer_projection_norm: pn,
                });
            }
            let mut allocs = Vec::new();
            let mut layers = Vec::with_capacity(range.len());
            for li in range.clone() {
                layers.push(load_dev_gemma_layer_hsfq(&be, &f, &cfg, li, &mut allocs)?);
            }
            let (d_norm, d_lm_head) = if si + 1 == n_stages {
                let dn = upload_f32_vec(&be, &adj_norm_vec(f.read_f32("model.norm.weight")?, add1), &mut allocs)?;
                let prefer_bf16 = !be.is_exact() && linear_format != LinearFormat::F32;
                let lm = if f.info("lm_head.weight").is_some() {
                    if prefer_bf16 {
                        let lm_bf16 = read_bf16_u16_fast(&f, "lm_head.weight")?;
                        DevLinear::from_bf16_slice(&be, &lm_bf16, cfg.vocab_size, cfg.hidden_size, &mut allocs)?
                    } else {
                        let lm_f32 = f.read_f32("lm_head.weight")?;
                        DevLinear::from_f32_dense(&be, &lm_f32, cfg.vocab_size, cfg.hidden_size, false, &mut allocs)?
                    }
                } else if prefer_bf16 {
                    DevLinear::from_bf16_slice(&be, &embed_tokens_bf16, cfg.vocab_size, cfg.hidden_size, &mut allocs)?
                } else {
                    let emb_f32 = f.read_f32("model.embed_tokens.weight")?;
                    DevLinear::from_f32_dense(&be, &emb_f32, cfg.vocab_size, cfg.hidden_size, false, &mut allocs)?
                };
                (Some(dn), Some(lm))
            } else {
                (None, None)
            };
            let nl = layers.len();
            stages.push(GemmaStage {
                be, device_id: dev, range, layers, d_norm, d_lm_head, allocs,
                scratch: DevScratch::new(), gpu_kv: GemmaGpuKvCache::new(nl), lora: None, adam: None,
            });
        }

        let mut runner = Self {
            cfg, linear_format, embed_tokens_bf16, ple: ple_opt, ple_allocs, stages,
            lora_r: 0, lora_alpha: 0.0, lora_enabled: true,
            lora_registry: GemmaLoraRegistry::new(),
            prefix_cache: GemmaPrefixCache::with_budget_mb(DEFAULT_PREFIX_CACHE_ENTRIES, DEFAULT_PREFIX_CACHE_MB),
        };
        if lora_r > 0 {
            runner.init_lora(lora_r, lora_alpha, include_mlp, seed);
        }
        Ok(runner)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn from_hf_dir_sharded_with_devices(
        dir: &Path,
        fmt: LinearFormat,
        backends: Vec<B>,
        devices: &[usize],
        split: Option<&[usize]>,
        lora_r: usize,
        lora_alpha: f32,
        include_mlp: bool,
        seed: u64,
    ) -> Result<Self, String> {
        if backends.is_empty() || backends.len() != devices.len() {
            return Err("gpipe gemma: backends and devices must be non-empty and equal length".into());
        }
        let model = GemmaModel::load_hf_dir(dir)?;
        let cfg = model.cfg.clone();
        let ranges = ranges_from_split(cfg.num_hidden_layers, backends.len(), split)?;
        let embed_tokens_bf16: Vec<u16> = model.embed_tokens.iter().map(|&x| f32_to_bf16(x)).collect();
        let n_stages = backends.len();
        let mut stages = Vec::with_capacity(n_stages);
        let mut ple_allocs = Vec::new();
        let mut ple_opt = None;

        for (si, ((be, &dev), range)) in backends.into_iter().zip(devices.iter()).zip(ranges.into_iter()).enumerate() {
            be.set_device(dev)?;
            if si == 0 {
                if let Some(p) = &model.ple {
                    let pd = cfg.hidden_size_per_layer_input;
                    let lpd = cfg.num_hidden_layers * pd;
                    let pe: Vec<u16> = p.embed_tokens_per_layer.iter().map(|&x| f32_to_bf16(x)).collect();
                    let proj = DevLinear::from_f32(&be, &p.per_layer_model_projection, lpd, cfg.hidden_size, fmt, &mut ple_allocs)?;
                    let pn = upload_f32_vec(&be, &p.per_layer_projection_norm, &mut ple_allocs)?;
                    ple_opt = Some(DevGemmaPleModel { embed_tokens_per_layer_bf16: pe, per_layer_model_projection: proj, d_per_layer_projection_norm: pn });
                }
            }
            let mut allocs = Vec::new();
            let mut layers = Vec::with_capacity(range.len());
            for li in range.clone() {
                layers.push(load_dev_gemma_layer_model(&be, &cfg, &model.layers[li], li, fmt, &mut allocs)?);
            }
            let (d_norm, d_lm_head) = if si + 1 == n_stages {
                let dn = upload_f32_vec(&be, &model.norm, &mut allocs)?;
                let prefer_bf16 = !be.is_exact() && fmt != LinearFormat::F32;
                let lm = DevLinear::from_f32_dense(&be, &model.lm_head, cfg.vocab_size, cfg.hidden_size, prefer_bf16, &mut allocs)?;
                (Some(dn), Some(lm))
            } else { (None, None) };
            let nl = layers.len();
            stages.push(GemmaStage {
                be, device_id: dev, range, layers, d_norm, d_lm_head, allocs,
                scratch: DevScratch::new(), gpu_kv: GemmaGpuKvCache::new(nl), lora: None, adam: None,
            });
        }
        let mut runner = Self {
            cfg, linear_format: fmt, embed_tokens_bf16, ple: ple_opt, ple_allocs, stages,
            lora_r: 0, lora_alpha: 0.0, lora_enabled: true,
            lora_registry: GemmaLoraRegistry::new(),
            prefix_cache: GemmaPrefixCache::with_budget_mb(DEFAULT_PREFIX_CACHE_ENTRIES, DEFAULT_PREFIX_CACHE_MB),
        };
        if lora_r > 0 { runner.init_lora(lora_r, lora_alpha, include_mlp, seed); }
        Ok(runner)
    }

    pub fn stage_ranges(&self) -> Vec<Range<usize>> { self.stages.iter().map(|s| s.range.clone()).collect() }
    pub fn set_prefix_cache_mb(&mut self, max_mb: usize) { self.prefix_cache.set_budget_mb(max_mb); }
    pub fn prefix_cache_stats(&self) -> DeepSeekPrefixCacheStats { self.prefix_cache.stats() }
    pub fn clear_prefix_cache(&mut self) { self.prefix_cache.clear(); }

    pub fn init_lora(&mut self, r: usize, alpha: f32, include_mlp: bool, seed: u64) {
        let mut rng = Rng::new(seed);
        let full = GemmaLoraSet::init(&self.cfg, r, alpha, include_mlp, &mut rng);
        self.lora_r = r;
        self.lora_alpha = alpha;
        self.lora_enabled = true;
        let id = self.lora_registry.allocate_ephemeral_id();
        self.lora_registry.set_active(id, None);
        for st in &mut self.stages {
            let sl = full.layers[st.range.clone()].to_vec();
            let total = gemma_lora_layers_numel(&sl);
            st.lora = Some(sl);
            st.adam = Some(GemmaAdamState::new(total));
            st.gpu_kv.reset();
        }
        self.prefix_cache.clear();
    }

    pub fn set_lora_enabled(&mut self, enabled: bool) {
        if self.lora_enabled != enabled {
            self.lora_enabled = enabled;
            for st in &mut self.stages { st.gpu_kv.reset(); }
        }
    }

    pub fn register_lora_adapter(&mut self, name: &str, path: &Path) -> Result<u64, String> {
        let set = load_gemma_lora_file(path, &self.cfg)?;
        self.lora_registry.register(name, set)
    }

    pub fn select_lora_adapter(&mut self, name: Option<&str>) -> Result<u64, String> {
        match name.map(str::trim).filter(|s| !s.is_empty()) {
            None | Some("base") => {
                self.lora_enabled = false;
                self.lora_registry.set_active(0, None);
                for st in &mut self.stages { st.gpu_kv.reset(); }
                Ok(0)
            }
            Some(n) => {
                let (id, adapter) = self.lora_registry.get(n).ok_or_else(|| format!("unknown Gemma pipe adapter '{n}'"))?;
                if self.lora_registry.active_id == id && self.lora_enabled && self.lora_r > 0 { return Ok(id); }
                let (r, alpha) = (adapter.r, adapter.alpha);
                let slices: Vec<Vec<GemmaLoraLayer>> = self.stages.iter().map(|s| adapter.layers[s.range.clone()].to_vec()).collect();
                self.lora_r = r;
                self.lora_alpha = alpha;
                self.lora_enabled = true;
                for (st, sl) in self.stages.iter_mut().zip(slices.into_iter()) {
                    st.lora = Some(sl);
                    st.gpu_kv.reset();
                }
                self.lora_registry.set_active(id, Some(n.to_string()));
                Ok(id)
            }
        }
    }

    pub fn registered_adapters(&self) -> Vec<String> { self.lora_registry.registered_names() }
    pub fn active_adapter_id(&self) -> u64 { if self.lora_enabled && self.lora_r > 0 { self.lora_registry.active_id } else { 0 } }
    pub fn active_adapter_name(&self) -> Option<&str> { if self.lora_enabled && self.lora_r > 0 { self.lora_registry.active_name.as_deref() } else { None } }

    pub fn lora_snapshot(&self) -> Option<GemmaLoraSet> {
        if self.lora_r == 0 || self.stages.iter().any(|s| s.lora.is_none()) { return None; }
        let mut layers = Vec::with_capacity(self.cfg.num_hidden_layers);
        for st in &self.stages { layers.extend_from_slice(st.lora.as_ref().unwrap()); }
        Some(GemmaLoraSet { r: self.lora_r, alpha: self.lora_alpha, layers })
    }

    pub fn set_lora_snapshot(&mut self, set: &GemmaLoraSet) -> Result<(), String> {
        if set.layers.len() != self.cfg.num_hidden_layers { return Err("gpipe gemma: lora layer mismatch".into()); }
        self.lora_r = set.r;
        self.lora_alpha = set.alpha;
        for st in &mut self.stages {
            let sl = set.layers[st.range.clone()].to_vec();
            let total = gemma_lora_layers_numel(&sl);
            if st.adam.as_ref().map_or(true, |a| a.m.len() != total) { st.adam = Some(GemmaAdamState::new(total)); }
            st.lora = Some(sl);
            st.gpu_kv.reset();
        }
        Ok(())
    }

    pub fn save_lora(&self, path: &Path) -> Result<(), String> {
        let snap = self.lora_snapshot().ok_or("gpipe gemma save_lora: LoRA not initialized")?;
        save_gemma_lora_file(path, &self.cfg, snap.r, snap.alpha, &snap.layers)
    }

    pub fn load_lora(&mut self, path: &Path) -> Result<(), String> {
        let set = load_gemma_lora_file(path, &self.cfg)?;
        self.lora_r = set.r;
        self.lora_alpha = set.alpha;
        self.lora_enabled = true;
        let id = self.lora_registry.allocate_ephemeral_id();
        self.lora_registry.set_active(id, None);
        for st in &mut self.stages {
            let sl = set.layers[st.range.clone()].to_vec();
            let total = gemma_lora_layers_numel(&sl);
            st.lora = Some(sl);
            st.adam = Some(GemmaAdamState::new(total));
            st.gpu_kv.reset();
        }
        self.prefix_cache.clear();
        Ok(())
    }

    fn lscale(&self) -> f32 { if self.lora_enabled && self.lora_r > 0 { self.lora_alpha / self.lora_r as f32 } else { 0.0 } }

    fn embed(&self, tokens: &[u32]) -> Vec<f32> {
        let h = self.cfg.hidden_size;
        let sc = self.cfg.embed_scale();
        let mut out = vec![0.0f32; tokens.len() * h];
        for (t, &tok) in tokens.iter().enumerate() {
            let tid = (tok as usize).min(self.cfg.vocab_size - 1);
            let src = &self.embed_tokens_bf16[tid * h..(tid + 1) * h];
            let dst = &mut out[t * h..(t + 1) * h];
            for (d, &s) in dst.iter_mut().zip(src.iter()) { *d = bf16_to_f32(s) * sc; }
        }
        out
    }

    fn compute_ple(&mut self, tokens: &[u32], hidden: &[f32]) -> BResult<Option<Vec<f32>>> {
        let Some(ref p) = self.ple else { return Ok(None); };
        let st0 = &mut self.stages[0];
        st0.be.set_device(st0.device_id)?;
        Ok(Some(compute_ple_on_dev(&st0.be, &mut st0.scratch, &self.cfg, p, tokens, hidden)?))
    }

    /// Compute layer-major PLE (`[L, n_tok, pd]`): kept directly in stage 0 slot 80, and only downloaded
    /// to host when there are multiple pipeline stages.
    fn compute_ple_lm(&mut self, tokens: &[u32], hidden: &[f32]) -> BResult<(Option<DPtr>, Option<Vec<f32>>)> {
        let Some(ref p) = self.ple else { return Ok((None, None)); };
        let n_stages = self.stages.len();
        let st0 = &mut self.stages[0];
        st0.be.set_device(st0.device_id)?;
        let d_ple = compute_ple_layer_major_dev(&st0.be, &mut st0.scratch, &self.cfg, p, tokens, hidden)?;
        if n_stages == 1 {
            Ok((Some(d_ple), None))
        } else {
            let n_elem = self.cfg.num_hidden_layers * tokens.len() * self.cfg.hidden_size_per_layer_input;
            let host_lm: Vec<f32> = download(&st0.be, d_ple, n_elem)?;
            Ok((Some(d_ple), Some(host_lm)))
        }
    }

    fn seed_gpu_kv_from_host(&mut self, cache: &GemmaKvCache) -> BResult {
        if cache.seq_len == 0 {
            return Ok(());
        }
        let modes = self.cfg.kv_sharing_modes();
        let seq = cache.seq_len;
        for st in &mut self.stages {
            if st.gpu_kv.seq_len >= seq {
                continue;
            }
            st.be.set_device(st.device_id)?;
            for (local_i, gi) in st.range.clone().enumerate() {
                if modes[gi] == KvShareMode::Reuse || cache.k[gi].is_empty() {
                    continue;
                }
                let hd = self.cfg.layer_head_dim(gi);
                let nkv = self.cfg.layer_n_kv_heads(gi);
                let (dk_buf, dv_buf) = st.gpu_kv.ensure_layer(&st.be, local_i, seq, 0, nkv, hd)?;
                upload(&st.be, dk_buf, &cache.k[gi][..seq * nkv * hd])?;
                upload(&st.be, dv_buf, &cache.v[gi][..seq * nkv * hd])?;
            }
            st.gpu_kv.seq_len = seq;
        }
        Ok(())
    }

    pub fn forward(&mut self, tokens: &[u32]) -> BResult<Vec<f32>> {
        let n_tok = tokens.len();
        let h = self.cfg.hidden_size;
        let pd = self.cfg.hidden_size_per_layer_input;
        let mut hidden = self.embed(tokens);
        let (d_ple_s0, ple_lm_host) = self.compute_ple_lm(tokens, &hidden)?;
        let lscale = self.lscale();
        let n_stages = self.stages.len();
        let mut shared_kv: [Option<(Vec<f32>, Vec<f32>)>; 2] = [None, None];
        for (si, st) in self.stages.iter_mut().enumerate() {
            st.be.set_device(st.device_id)?;
            let d_ple_stage = if si == 0 {
                d_ple_s0
            } else if let Some(ref lm) = ple_lm_host {
                let s0 = st.range.start * n_tok * pd;
                let s1 = st.range.end * n_tok * pd;
                Some(st.scratch.upload_slot(&st.be, 80, &lm[s0..s1])?)
            } else {
                None
            };
            let lora_sl = if self.lora_enabled { st.lora.as_deref() } else { None };
            let d_h = gemma_run_layers_infer_dev(
                &st.be, &mut st.scratch, &self.cfg, &st.layers, st.range.start, &hidden, d_ple_stage,
                n_tok, 0, lora_sl, None, lscale, None, None, &mut shared_kv, si + 1 < n_stages,
            )?;
            if si + 1 == n_stages {
                return gemma_head_forward_dev(
                    &st.be, &mut st.scratch, d_h, st.d_norm.unwrap(), st.d_lm_head.as_ref().unwrap(),
                    n_tok, false, h, self.cfg.vocab_size, self.cfg.rms_norm_eps, self.cfg.final_logit_softcapping,
                );
            }
            hidden = download(&st.be, d_h, n_tok * h)?;
        }
        Err("gpipe gemma: no stages".into())
    }

    pub fn forward_logits_and_logprobs(&mut self, tokens: &[u32], targets: &[i32]) -> BResult<(Vec<f32>, Vec<f32>)> {
        let logits = self.forward(tokens)?;
        let lp = logprobs_from_logits(&logits, targets, self.cfg.vocab_size);
        Ok((logits, lp))
    }

    pub fn forward_logprobs(&mut self, tokens: &[u32], targets: &[i32]) -> BResult<Vec<f32>> {
        let gpu_head = self.stages.last().and_then(|s| s.d_lm_head.as_ref()).is_some_and(|l| l.is_device());
        if !gpu_head { return Ok(self.forward_logits_and_logprobs(tokens, targets)?.1); }
        let n_tok = tokens.len();
        let h = self.cfg.hidden_size;
        let pd = self.cfg.hidden_size_per_layer_input;
        let mut hidden = self.embed(tokens);
        let (d_ple_s0, ple_lm_host) = self.compute_ple_lm(tokens, &hidden)?;
        let lscale = self.lscale();
        let n_stages = self.stages.len();
        let mut shared_kv: [Option<(Vec<f32>, Vec<f32>)>; 2] = [None, None];
        for (si, st) in self.stages.iter_mut().enumerate() {
            st.be.set_device(st.device_id)?;
            let d_ple_stage = if si == 0 {
                d_ple_s0
            } else if let Some(ref lm) = ple_lm_host {
                let s0 = st.range.start * n_tok * pd;
                let s1 = st.range.end * n_tok * pd;
                Some(st.scratch.upload_slot(&st.be, 80, &lm[s0..s1])?)
            } else {
                None
            };
            let lora_sl = if self.lora_enabled { st.lora.as_deref() } else { None };
            let d_h = gemma_run_layers_infer_dev(
                &st.be, &mut st.scratch, &self.cfg, &st.layers, st.range.start, &hidden, d_ple_stage,
                n_tok, 0, lora_sl, None, lscale, None, None, &mut shared_kv, si + 1 < n_stages,
            )?;
            if si + 1 == n_stages {
                let d_xn = st.scratch.slot(&st.be, 71, n_tok * h * 4)?;
                st.be.rmsnorm_fwd(d_h, st.d_norm.unwrap(), d_xn, n_tok, h, self.cfg.rms_norm_eps)?;
                return gemma_head_logprobs_dev(
                    &st.be, &mut st.scratch, d_xn, st.d_lm_head.as_ref().unwrap(), targets, n_tok, h,
                    self.cfg.vocab_size, self.cfg.final_logit_softcapping,
                );
            }
            hidden = download(&st.be, d_h, n_tok * h)?;
        }
        Err("gpipe gemma: no stages".into())
    }

    pub fn forward_with_cache(&mut self, tokens: &[u32], cache: &mut GemmaKvCache) -> BResult<Vec<f32>> {
        self.forward_with_cache_inner(tokens, Some(cache), 0, false)
    }

    fn forward_with_cache_inner(
        &mut self,
        tokens: &[u32],
        mut cache: Option<&mut GemmaKvCache>,
        gpu_only_start: usize,
        last_only: bool,
    ) -> BResult<Vec<f32>> {
        let n_tok = tokens.len();
        let h = self.cfg.hidden_size;
        let pd = self.cfg.hidden_size_per_layer_input;
        let start_pos = cache.as_ref().map_or(gpu_only_start, |c| c.seq_len);
        let mut hidden = self.embed(tokens);
        let (d_ple_s0, ple_lm_host) = self.compute_ple_lm(tokens, &hidden)?;
        let lscale = self.lscale();
        let n_stages = self.stages.len();
        let mut shared_kv: [Option<(Vec<f32>, Vec<f32>)>; 2] = [None, None];
        for (si, st) in self.stages.iter_mut().enumerate() {
            st.be.set_device(st.device_id)?;
            let d_ple_stage = if si == 0 {
                d_ple_s0
            } else if let Some(ref lm) = ple_lm_host {
                let s0 = st.range.start * n_tok * pd;
                let s1 = st.range.end * n_tok * pd;
                Some(st.scratch.upload_slot(&st.be, 80, &lm[s0..s1])?)
            } else {
                None
            };
            let lora_sl = if self.lora_enabled { st.lora.as_deref() } else { None };
            let d_h = gemma_run_layers_infer_dev(
                &st.be, &mut st.scratch, &self.cfg, &st.layers, st.range.start, &hidden, d_ple_stage,
                n_tok, start_pos, lora_sl, None, lscale, cache.as_deref_mut(), Some(&mut st.gpu_kv), &mut shared_kv, si + 1 < n_stages,
            )?;
            if si + 1 == n_stages {
                if let Some(c) = cache { c.seq_len += n_tok; }
                return gemma_head_forward_dev(
                    &st.be, &mut st.scratch, d_h, st.d_norm.unwrap(), st.d_lm_head.as_ref().unwrap(),
                    n_tok, last_only, h, self.cfg.vocab_size, self.cfg.rms_norm_eps, self.cfg.final_logit_softcapping,
                );
            }
            hidden = download(&st.be, d_h, n_tok * h)?;
        }
        Err("gpipe gemma: no stages".into())
    }

    fn step_greedy_gpu_only(&mut self, tokens: &[u32], start_pos: usize) -> BResult<u32> {
        let n_tok = tokens.len();
        let h = self.cfg.hidden_size;
        let v = self.cfg.vocab_size;
        let pd = self.cfg.hidden_size_per_layer_input;
        let mut hidden = self.embed(tokens);
        let (d_ple_s0, ple_lm_host) = self.compute_ple_lm(tokens, &hidden)?;
        let lscale = self.lscale();
        let n_stages = self.stages.len();
        let mut shared_kv: [Option<(Vec<f32>, Vec<f32>)>; 2] = [None, None];
        for (si, st) in self.stages.iter_mut().enumerate() {
            st.be.set_device(st.device_id)?;
            let d_ple_stage = if si == 0 {
                d_ple_s0
            } else if let Some(ref lm) = ple_lm_host {
                let s0 = st.range.start * n_tok * pd;
                let s1 = st.range.end * n_tok * pd;
                Some(st.scratch.upload_slot(&st.be, 80, &lm[s0..s1])?)
            } else {
                None
            };
            let lora_sl = if self.lora_enabled { st.lora.as_deref() } else { None };
            let d_h = gemma_run_layers_infer_dev(
                &st.be, &mut st.scratch, &self.cfg, &st.layers, st.range.start, &hidden, d_ple_stage,
                n_tok, start_pos, lora_sl, None, lscale, None, Some(&mut st.gpu_kv), &mut shared_kv, si + 1 < n_stages,
            )?;
            if si + 1 == n_stages {
                let d_last = d_h + ((n_tok - 1) * h * 4) as u64;
                let d_xn = st.scratch.slot(&st.be, 71, h * 4)?;
                st.be.rmsnorm_fwd(d_last, st.d_norm.unwrap(), d_xn, 1, h, self.cfg.rms_norm_eps)?;
                let d_logits = st.scratch.slot(&st.be, 55, v * 4)?;
                let bf16_sc = st.scratch.ensure_bf16(&st.be, h.max(v) * 2)?;
                st.d_lm_head.as_ref().unwrap().forward_dev(&st.be, bf16_sc, d_xn, d_logits, 1)?;
                let d_idx = st.scratch.slot(&st.be, 85, 4)?;
                st.be.ds_argmax(d_logits, d_idx, v)?;
                let idx: Vec<i32> = download(&st.be, d_idx, 1)?;
                return Ok(idx[0] as u32);
            }
            hidden = download(&st.be, d_h, n_tok * h)?;
        }
        Err("gpipe gemma: no stages".into())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn generate_with_sampler(
        &mut self,
        prompt: &[u32],
        max_new: usize,
        sampler: &SamplerConfig,
        seed: u64,
        stop_tokens: &[u32],
        mut on_logits: Option<&mut dyn FnMut(&mut [f32])>,
        mut on_token: impl FnMut(u32),
    ) -> BResult<Vec<u32>> {
        if prompt.is_empty() { return Err("gpipe gemma: empty prompt".into()); }
        if max_new == 0 { return Ok(Vec::new()); }
        let gpu_head = self.stages.last().and_then(|s| s.d_lm_head.as_ref()).is_some_and(|l| l.is_device());
        let fast_greedy = gpu_head
            && on_logits.is_none()
            && sampler.temperature <= 0.0
            && (sampler.repetition_penalty - 1.0).abs() < 1e-6;
        for st in &mut self.stages { st.gpu_kv.reset(); }
        if fast_greedy {
            let mut generated = Vec::with_capacity(max_new);
            let mut next = self.step_greedy_gpu_only(prompt, 0)?;
            let mut pos = prompt.len();
            for step in 0..max_new {
                generated.push(next);
                on_token(next);
                if stop_tokens.contains(&next) { break; }
                if step + 1 < max_new {
                    next = self.step_greedy_gpu_only(&[next], pos)?;
                    pos += 1;
                }
            }
            return Ok(generated);
        }
        let v = self.cfg.vocab_size;
        let mut rng = Rng::new(seed);
        let mut history: Vec<i32> = prompt.iter().map(|&t| t as i32).collect();
        let mut logits = self.forward_with_cache_inner(prompt, None, 0, true)?;
        let mut pos = prompt.len();
        let mut generated = Vec::with_capacity(max_new);
        for step in 0..max_new {
            let off = logits.len() - v;
            let last = &mut logits[off..];
            if let Some(ref mut proc_fn) = on_logits { proc_fn(last); }
            let next = helium_core::sample_token(last, &history, sampler, &mut rng) as u32;
            generated.push(next);
            history.push(next as i32);
            on_token(next);
            if stop_tokens.contains(&next) { break; }
            if step + 1 < max_new {
                logits = self.forward_with_cache_inner(&[next], None, pos, true)?;
                pos += 1;
            }
        }
        Ok(generated)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn generate_with_prefix_cache(
        &mut self,
        prompt: &[u32],
        max_new: usize,
        sampler: &SamplerConfig,
        seed: u64,
        stop_tokens: &[u32],
        mut on_logits: Option<&mut dyn FnMut(&mut [f32])>,
        mut on_token: impl FnMut(u32),
    ) -> BResult<Vec<u32>> {
        if prompt.is_empty() { return Err("gpipe gemma: empty prompt".into()); }
        if max_new == 0 { return Ok(Vec::new()); }
        let v = self.cfg.vocab_size;
        let adapter_id = self.active_adapter_id();
        for st in &mut self.stages { st.gpu_kv.reset(); }
        let (cache, mut logits) = match self.prefix_cache.longest_prefix_match(adapter_id, prompt) {
            Some((mlen, mut cached, exact)) => {
                if mlen == prompt.len() {
                    if let Some(l) = exact { (cached, l) } else {
                        let l = self.forward_with_cache_inner(&prompt[mlen - 1..], Some(&mut cached), 0, true)?;
                        (cached, l)
                    }
                } else {
                    let l = self.forward_with_cache_inner(&prompt[mlen..], Some(&mut cached), 0, true)?;
                    (cached, l)
                }
            }
            None => {
                let mut fresh = GemmaKvCache::new(&self.cfg);
                let l = self.forward_with_cache_inner(prompt, Some(&mut fresh), 0, true)?;
                (fresh, l)
            }
        };
        let prompt_last_logits = logits[logits.len() - v..].to_vec();
        self.prefix_cache.insert(adapter_id, prompt.to_vec(), cache.clone(), prompt_last_logits);
        self.seed_gpu_kv_from_host(&cache)?;

        let gpu_head = self.stages.last().and_then(|s| s.d_lm_head.as_ref()).is_some_and(|l| l.is_device());
        let fast_greedy = gpu_head
            && on_logits.is_none()
            && sampler.temperature <= 0.0
            && (sampler.repetition_penalty - 1.0).abs() < 1e-6;
        let mut rng = Rng::new(seed);
        let mut history: Vec<i32> = prompt.iter().map(|&t| t as i32).collect();
        let mut pos = prompt.len();
        let mut generated = Vec::with_capacity(max_new);
        if fast_greedy {
            let off = logits.len() - v;
            let mut next = helium_core::sample_token(&logits[off..], &history, sampler, &mut rng) as u32;
            for step in 0..max_new {
                generated.push(next);
                on_token(next);
                if stop_tokens.contains(&next) { break; }
                if step + 1 < max_new {
                    next = self.step_greedy_gpu_only(&[next], pos)?;
                    pos += 1;
                }
            }
            return Ok(generated);
        }
        for step in 0..max_new {
            let off = logits.len() - v;
            let last = &mut logits[off..];
            if let Some(ref mut proc_fn) = on_logits { proc_fn(last); }
            let next = helium_core::sample_token(last, &history, sampler, &mut rng) as u32;
            generated.push(next);
            history.push(next as i32);
            on_token(next);
            if stop_tokens.contains(&next) { break; }
            if step + 1 < max_new {
                logits = self.forward_with_cache_inner(&[next], None, pos, true)?;
                pos += 1;
            }
        }
        Ok(generated)
    }

    fn zero_stage_grads(&self) -> Result<Vec<Vec<GemmaLoraLayer>>, String> {
        let mut out = Vec::with_capacity(self.stages.len());
        for st in &self.stages {
            let l = st.lora.as_ref().ok_or("gpipe gemma: call init_lora first")?;
            out.push(gemma_lora_layers_zeros_like(l));
        }
        Ok(out)
    }

    fn apply_stage_adam(&mut self, stage_grads: &[Vec<GemmaLoraLayer>], lr: f32, weight_decay: f32) {
        for (st, g) in self.stages.iter_mut().zip(stage_grads.iter()) {
            gemma_adam_update_layers(st.lora.as_mut().unwrap(), g, st.adam.as_mut().unwrap(), lr, weight_decay);
            st.gpu_kv.reset();
        }
    }

    pub fn sft_step(&mut self, tokens: &[u32], targets: &[i32], lr: f32, weight_decay: f32) -> BResult<f32> {
        self.sft_step_batch(&[(tokens, targets)], lr, weight_decay)
    }

    pub fn sft_step_batch(&mut self, batch: &[(&[u32], &[i32])], lr: f32, weight_decay: f32) -> BResult<f32> {
        if batch.is_empty() { return Err("gpipe gemma sft: empty batch".into()); }
        let h = self.cfg.hidden_size;
        let v = self.cfg.vocab_size;
        let lscale = self.lora_alpha / self.lora_r as f32;
        let mut stage_grads = self.zero_stage_grads()?;
        let scale = 1.0 / batch.len() as f32;
        let mut loss_sum = 0.0f32;
        let n_stages = self.stages.len();
        let gpu_ce = self.stages.last().and_then(|s| s.d_lm_head.as_ref()).is_some_and(|l| l.is_device());

        for &(tokens, targets) in batch {
            let n_tok = tokens.len();
            let n_valid = targets.iter().filter(|&&t| t != -100 && t >= 0 && (t as usize) < v).count();
            if n_valid == 0 { continue; }
            let mut hidden = self.embed(tokens);
            let ple_all = self.compute_ple(tokens, &hidden)?;
            let mut stage_saved = Vec::with_capacity(n_stages);
            let mut shared_kv: [Option<(Vec<f32>, Vec<f32>)>; 2] = [None, None];
            let mut dh_host: Vec<f32> = Vec::new();
            let mut shared_dkv: [Option<(Vec<f32>, Vec<f32>)>; 2] = [None, None];

            for (si, st) in self.stages.iter_mut().enumerate() {
                st.be.set_device(st.device_id)?;
                let (d_h, sv) = gemma_run_layers_train_dev(
                    &st.be, &mut st.scratch, &self.cfg, &st.layers, st.range.start, &hidden, ple_all.as_deref(),
                    n_tok, st.lora.as_deref(), lscale, &mut shared_kv,
                )?;
                if si + 1 == n_stages {
                    let d_dh = if gpu_ce && targets.len() == n_tok {
                        let d_hc = st.scratch.slot(&st.be, 73, n_tok * h * 4)?;
                        st.be.copy_d2d(d_hc, d_h, n_tok * h * 4)?;
                        let d_xn = st.scratch.slot(&st.be, 71, n_tok * h * 4)?;
                        st.be.rmsnorm_fwd(d_h, st.d_norm.unwrap(), d_xn, n_tok, h, self.cfg.rms_norm_eps)?;
                        let d_dhf = st.scratch.slot(&st.be, 72, n_tok * h * 4)?;
                        let weights = vec![-scale / (n_valid as f32); n_tok];
                        let logp = gemma_head_weighted_ce_bwd_dev(
                            &st.be, &mut st.scratch, d_xn, st.d_lm_head.as_ref().unwrap(),
                            targets, &weights, n_tok, h, v, self.cfg.final_logit_softcapping, d_dhf,
                        )?;
                        let loss = -logp.iter().map(|&x| x as f64).sum::<f64>() as f32 / (n_valid as f32);
                        loss_sum += loss * scale;
                        let d_out = st.scratch.slot(&st.be, 70, n_tok * h * 4)?;
                        st.be.rmsnorm_bwd(d_hc, st.d_norm.unwrap(), d_dhf, d_out, n_tok, h, self.cfg.rms_norm_eps, false)?;
                        d_out
                    } else {
                        let hid_h: Vec<f32> = download(&st.be, d_h, n_tok * h)?;
                        let d_xn = st.scratch.slot(&st.be, 71, n_tok * h * 4)?;
                        st.be.rmsnorm_fwd(d_h, st.d_norm.unwrap(), d_xn, n_tok, h, self.cfg.rms_norm_eps)?;
                        let xn_h: Vec<f32> = download(&st.be, d_xn, n_tok * h)?;
                        let lm = st.d_lm_head.as_ref().unwrap();
                        let lpre = lm.forward(&st.be, &mut st.scratch, &xn_h, n_tok)?;
                        let mut l = lpre.clone();
                        if let Some(cap) = self.cfg.final_logit_softcapping { apply_softcap_inplace(&mut l, cap); }
                        let (loss, mut dl) = cross_entropy(&l, targets, v, -100);
                        if batch.len() > 1 { for g in &mut dl { *g *= scale; } }
                        if let Some(cap) = self.cfg.final_logit_softcapping {
                            let mut dp = vec![0.0f32; dl.len()];
                            softcap_bwd(&lpre, &dl, cap, &mut dp);
                            dl = dp;
                        }
                        loss_sum += loss * scale;
                        let mut dhf = vec![0.0f32; n_tok * h];
                        lm.backward_dx(&st.be, &mut st.scratch, &dl, n_tok, &mut dhf)?;
                        let d_hi = st.scratch.upload_slot(&st.be, 73, &hid_h)?;
                        let d_dhf = st.scratch.upload_slot(&st.be, 72, &dhf)?;
                        let d_out = st.scratch.slot(&st.be, 70, n_tok * h * 4)?;
                        st.be.rmsnorm_bwd(d_hi, st.d_norm.unwrap(), d_dhf, d_out, n_tok, h, self.cfg.rms_norm_eps, false)?;
                        d_out
                    };
                    let d_dh_out = gemma_run_layers_backward_dev(
                        &st.be, &mut st.scratch, &self.cfg, &st.layers, st.range.start, &sv, ple_all.as_deref(),
                        d_dh, n_tok, st.lora.as_deref(), Some(&mut stage_grads[si]), lscale, &mut shared_dkv,
                    )?;
                    if si > 0 { dh_host = download(&st.be, d_dh_out, n_tok * h)?; }
                } else {
                    hidden = download(&st.be, d_h, n_tok * h)?;
                    stage_saved.push(sv);
                }
            }
            for si in (0..n_stages.saturating_sub(1)).rev() {
                let st = &mut self.stages[si];
                st.be.set_device(st.device_id)?;
                let d_dh = st.scratch.upload_slot(&st.be, 70, &dh_host)?;
                let d_dh_out = gemma_run_layers_backward_dev(
                    &st.be, &mut st.scratch, &self.cfg, &st.layers, st.range.start, &stage_saved[si], ple_all.as_deref(),
                    d_dh, n_tok, st.lora.as_deref(), Some(&mut stage_grads[si]), lscale, &mut shared_dkv,
                )?;
                if si > 0 { dh_host = download(&st.be, d_dh_out, n_tok * h)?; }
            }
        }
        self.apply_stage_adam(&stage_grads, lr, weight_decay);
        Ok(loss_sum)
    }

    #[allow(clippy::type_complexity)]
    pub fn dpo_step_batch(
        &mut self,
        pairs: &[(&[u32], &[i32], &[u32], &[i32], f64, f64)],
        beta: f64,
        label_smoothing: f64,
        lr: f32,
        weight_decay: f32,
    ) -> BResult<DeepSeekDpoStats> {
        if pairs.is_empty() { return Err("gpipe gemma dpo: empty pairs".into()); }
        let h = self.cfg.hidden_size;
        let v = self.cfg.vocab_size;
        let lscale = self.lora_alpha / self.lora_r as f32;
        let mut stage_grads = self.zero_stage_grads()?;
        let n_pairs = pairs.len() as f64;
        let mut st = DeepSeekDpoStats::default();
        let n_stages = self.stages.len();
        let gpu_ce = self.stages.last().and_then(|s| s.d_lm_head.as_ref()).is_some_and(|l| l.is_device());

        for &(c_toks, c_tgs, r_toks, r_tgs, ref_c, ref_r) in pairs {
            // Chosen forward
            let nc = c_toks.len();
            let mut hid_c = self.embed(c_toks);
            let ple_c = self.compute_ple(c_toks, &hid_c)?;
            let mut sv_c = Vec::with_capacity(n_stages);
            let mut skv_c = [None, None];
            let mut lp_c = Vec::new();
            for (si, stg) in self.stages.iter_mut().enumerate() {
                stg.be.set_device(stg.device_id)?;
                let (d_h, sv) = gemma_run_layers_train_dev(&stg.be, &mut stg.scratch, &self.cfg, &stg.layers, stg.range.start, &hid_c, ple_c.as_deref(), nc, stg.lora.as_deref(), lscale, &mut skv_c)?;
                hid_c = download(&stg.be, d_h, nc * h)?;
                sv_c.push(sv);
                if si + 1 == n_stages {
                    lp_c = if gpu_ce {
                        let d_xn = stg.scratch.slot(&stg.be, 71, nc * h * 4)?;
                        stg.be.rmsnorm_fwd(d_h, stg.d_norm.unwrap(), d_xn, nc, h, self.cfg.rms_norm_eps)?;
                        gemma_head_logprobs_dev(&stg.be, &mut stg.scratch, d_xn, stg.d_lm_head.as_ref().unwrap(), c_tgs, nc, h, v, self.cfg.final_logit_softcapping)?
                    } else {
                        let l = gemma_head_forward_dev(&stg.be, &mut stg.scratch, d_h, stg.d_norm.unwrap(), stg.d_lm_head.as_ref().unwrap(), nc, false, h, v, self.cfg.rms_norm_eps, self.cfg.final_logit_softcapping)?;
                        logprobs_from_logits(&l, c_tgs, v)
                    };
                }
            }
            let pi_c: f64 = lp_c.iter().map(|&x| x as f64).sum();

            // Rejected forward
            let nr = r_toks.len();
            let mut hid_r = self.embed(r_toks);
            let ple_r = self.compute_ple(r_toks, &hid_r)?;
            let mut sv_r = Vec::with_capacity(n_stages);
            let mut skv_r = [None, None];
            let mut lp_r = Vec::new();
            for (si, stg) in self.stages.iter_mut().enumerate() {
                stg.be.set_device(stg.device_id)?;
                let (d_h, sv) = gemma_run_layers_train_dev(&stg.be, &mut stg.scratch, &self.cfg, &stg.layers, stg.range.start, &hid_r, ple_r.as_deref(), nr, stg.lora.as_deref(), lscale, &mut skv_r)?;
                hid_r = download(&stg.be, d_h, nr * h)?;
                sv_r.push(sv);
                if si + 1 == n_stages {
                    lp_r = if gpu_ce {
                        let d_xn = stg.scratch.slot(&stg.be, 71, nr * h * 4)?;
                        stg.be.rmsnorm_fwd(d_h, stg.d_norm.unwrap(), d_xn, nr, h, self.cfg.rms_norm_eps)?;
                        gemma_head_logprobs_dev(&stg.be, &mut stg.scratch, d_xn, stg.d_lm_head.as_ref().unwrap(), r_tgs, nr, h, v, self.cfg.final_logit_softcapping)?
                    } else {
                        let l = gemma_head_forward_dev(&stg.be, &mut stg.scratch, d_h, stg.d_norm.unwrap(), stg.d_lm_head.as_ref().unwrap(), nr, false, h, v, self.cfg.rms_norm_eps, self.cfg.final_logit_softcapping)?;
                        logprobs_from_logits(&l, r_tgs, v)
                    };
                }
            }
            let pi_r: f64 = lp_r.iter().map(|&x| x as f64).sum();

            let (loss, gc, gr) = dpo_pair_loss(pi_c, pi_r, ref_c, ref_r, beta, label_smoothing);
            let gc_s = (gc / n_pairs) as f32;
            let gr_s = (gr / n_pairs) as f32;
            let w_c: Vec<f32> = c_tgs.iter().map(|&t| if t != -100 && t >= 0 { gc_s } else { 0.0 }).collect();
            let w_r: Vec<f32> = r_tgs.iter().map(|&t| if t != -100 && t >= 0 { gr_s } else { 0.0 }).collect();

            for (hid, sv_all, ple_s, tgs, wts, nt) in [
                (&hid_c, &sv_c, ple_c.as_deref(), c_tgs, &w_c, nc),
                (&hid_r, &sv_r, ple_r.as_deref(), r_tgs, &w_r, nr),
            ] {
                let mut dh_host: Vec<f32> = Vec::new();
                let mut sdkv = [None, None];
                for si in (0..n_stages).rev() {
                    let stg = &mut self.stages[si];
                    stg.be.set_device(stg.device_id)?;
                    let d_dh = if si + 1 == n_stages {
                        let d_h = stg.scratch.upload_slot(&stg.be, 73, &hid[..nt * h])?;
                        let d_xn = stg.scratch.slot(&stg.be, 71, nt * h * 4)?;
                        stg.be.rmsnorm_fwd(d_h, stg.d_norm.unwrap(), d_xn, nt, h, self.cfg.rms_norm_eps)?;
                        if gpu_ce {
                            let d_dhf = stg.scratch.slot(&stg.be, 72, nt * h * 4)?;
                            gemma_head_weighted_ce_bwd_dev(&stg.be, &mut stg.scratch, d_xn, stg.d_lm_head.as_ref().unwrap(), tgs, wts, nt, h, v, self.cfg.final_logit_softcapping, d_dhf)?;
                            let d_out = stg.scratch.slot(&stg.be, 70, nt * h * 4)?;
                            stg.be.rmsnorm_bwd(d_h, stg.d_norm.unwrap(), d_dhf, d_out, nt, h, self.cfg.rms_norm_eps, false)?;
                            d_out
                        } else {
                            let xn_h: Vec<f32> = download(&stg.be, d_xn, nt * h)?;
                            let lm = stg.d_lm_head.as_ref().unwrap();
                            let lpre = lm.forward(&stg.be, &mut stg.scratch, &xn_h, nt)?;
                            let mut l = lpre.clone();
                            if let Some(cap) = self.cfg.final_logit_softcapping { apply_softcap_inplace(&mut l, cap); }
                            let mut dl = dlogits_from_dlogp(&l, tgs, wts, v);
                            if let Some(cap) = self.cfg.final_logit_softcapping {
                                let mut dp = vec![0.0f32; dl.len()];
                                softcap_bwd(&lpre, &dl, cap, &mut dp);
                                dl = dp;
                            }
                            let mut dhf = vec![0.0f32; nt * h];
                            lm.backward_dx(&stg.be, &mut stg.scratch, &dl, nt, &mut dhf)?;
                            let d_dhf = stg.scratch.upload_slot(&stg.be, 72, &dhf)?;
                            let d_out = stg.scratch.slot(&stg.be, 70, nt * h * 4)?;
                            stg.be.rmsnorm_bwd(d_h, stg.d_norm.unwrap(), d_dhf, d_out, nt, h, self.cfg.rms_norm_eps, false)?;
                            d_out
                        }
                    } else {
                        stg.scratch.upload_slot(&stg.be, 70, &dh_host)?
                    };
                    let d_dh_out = gemma_run_layers_backward_dev(&stg.be, &mut stg.scratch, &self.cfg, &stg.layers, stg.range.start, &sv_all[si], ple_s, d_dh, nt, stg.lora.as_deref(), Some(&mut stage_grads[si]), lscale, &mut sdkv)?;
                    if si > 0 { dh_host = download(&stg.be, d_dh_out, nt * h)?; }
                }
            }
            let cr = beta * (pi_c - ref_c);
            let rjr = beta * (pi_r - ref_r);
            st.loss += loss / n_pairs;
            st.margin += (cr - rjr) / n_pairs;
            st.accuracy += if cr > rjr { 1.0 / n_pairs } else { 0.0 };
            st.chosen_reward += cr / n_pairs;
            st.rejected_reward += rjr / n_pairs;
        }
        self.apply_stage_adam(&stage_grads, lr, weight_decay);
        Ok(st)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn grpo_step(
        &mut self,
        samples: &[DeepSeekGrpoSample<'_>],
        eps_lo: f64,
        eps_hi: f64,
        beta: f64,
        token_norm: bool,
        lr: f32,
        weight_decay: f32,
    ) -> BResult<DeepSeekGrpoStats> {
        let h = self.cfg.hidden_size;
        let v = self.cfg.vocab_size;
        let denom = if token_norm {
            samples.iter().map(|s| s.targets.iter().filter(|&&t| t != -100 && t >= 0).count() as f64).sum::<f64>()
        } else {
            samples.iter().filter(|s| s.targets.iter().any(|&t| t != -100 && t >= 0)).count() as f64
        };
        if denom == 0.0 { return Ok(DeepSeekGrpoStats::default()); }
        let lscale = self.lora_alpha / self.lora_r as f32;
        let mut stage_grads = self.zero_stage_grads()?;
        let mut st = DeepSeekGrpoStats::default();
        let n_stages = self.stages.len();
        let gpu_ce = self.stages.last().and_then(|s| s.d_lm_head.as_ref()).is_some_and(|l| l.is_device());

        for smp in samples {
            let n_valid = smp.targets.iter().filter(|&&t| t != -100 && t >= 0).count();
            if n_valid == 0 { continue; }
            let nt = smp.tokens.len();
            let mut hid = self.embed(smp.tokens);
            let ple_s = self.compute_ple(smp.tokens, &hid)?;
            let mut sv_all = Vec::with_capacity(n_stages);
            let mut skv = [None, None];
            let mut lp = Vec::new();
            for (si, stg) in self.stages.iter_mut().enumerate() {
                stg.be.set_device(stg.device_id)?;
                let (d_h, sv) = gemma_run_layers_train_dev(&stg.be, &mut stg.scratch, &self.cfg, &stg.layers, stg.range.start, &hid, ple_s.as_deref(), nt, stg.lora.as_deref(), lscale, &mut skv)?;
                hid = download(&stg.be, d_h, nt * h)?;
                sv_all.push(sv);
                if si + 1 == n_stages {
                    lp = if gpu_ce {
                        let d_xn = stg.scratch.slot(&stg.be, 71, nt * h * 4)?;
                        stg.be.rmsnorm_fwd(d_h, stg.d_norm.unwrap(), d_xn, nt, h, self.cfg.rms_norm_eps)?;
                        gemma_head_logprobs_dev(&stg.be, &mut stg.scratch, d_xn, stg.d_lm_head.as_ref().unwrap(), smp.targets, nt, h, v, self.cfg.final_logit_softcapping)?
                    } else {
                        let l = gemma_head_forward_dev(&stg.be, &mut stg.scratch, d_h, stg.d_norm.unwrap(), stg.d_lm_head.as_ref().unwrap(), nt, false, h, v, self.cfg.rms_norm_eps, self.cfg.final_logit_softcapping)?;
                        logprobs_from_logits(&l, smp.targets, v)
                    };
                }
            }
            let w_scale = if token_norm { 1.0 / denom } else { 1.0 / (denom * n_valid as f64) };
            let mut wts = vec![0.0f32; nt];
            for t in 0..nt {
                if smp.targets[t] == -100 || smp.targets[t] < 0 { continue; }
                let logp = lp[t] as f64;
                let old_lp = smp.old_logprobs.map_or(logp, |o| o[t] as f64);
                let ratio = (logp - old_lp).clamp(-20.0, 20.0).exp();
                let adv = smp.advantage as f64;
                let unclipped = ratio * adv;
                let clipped = ratio.clamp(1.0 - eps_lo, 1.0 + eps_hi) * adv;
                let use_clip = clipped < unclipped;
                let pg_loss = -unclipped.min(clipped);
                let d_pg_dlogp = if use_clip { 0.0 } else { -ratio * adv };
                let (kl, d_kl_dlogp) = if beta != 0.0 {
                    if let Some(rlp) = smp.ref_logprobs {
                        let d = (rlp[t] as f64 - logp).clamp(-20.0, 20.0);
                        let ed = d.exp();
                        (ed - d - 1.0, 1.0 - ed)
                    } else { (0.0, 0.0) }
                } else { (0.0, 0.0) };
                st.loss += w_scale * (pg_loss + beta * kl);
                st.kl_mean += kl;
                st.tokens += 1;
                if use_clip { st.clipped += 1; }
                wts[t] = (w_scale * (d_pg_dlogp + beta * d_kl_dlogp)) as f32;
            }
            if wts.iter().all(|&w| w == 0.0) { continue; }
            let mut dh_host: Vec<f32> = Vec::new();
            let mut sdkv = [None, None];
            for si in (0..n_stages).rev() {
                let stg = &mut self.stages[si];
                stg.be.set_device(stg.device_id)?;
                let d_dh = if si + 1 == n_stages {
                    let d_h = stg.scratch.upload_slot(&stg.be, 73, &hid[..nt * h])?;
                    let d_xn = stg.scratch.slot(&stg.be, 71, nt * h * 4)?;
                    stg.be.rmsnorm_fwd(d_h, stg.d_norm.unwrap(), d_xn, nt, h, self.cfg.rms_norm_eps)?;
                    if gpu_ce {
                        let d_dhf = stg.scratch.slot(&stg.be, 72, nt * h * 4)?;
                        gemma_head_weighted_ce_bwd_dev(&stg.be, &mut stg.scratch, d_xn, stg.d_lm_head.as_ref().unwrap(), smp.targets, &wts, nt, h, v, self.cfg.final_logit_softcapping, d_dhf)?;
                        let d_out = stg.scratch.slot(&stg.be, 70, nt * h * 4)?;
                        stg.be.rmsnorm_bwd(d_h, stg.d_norm.unwrap(), d_dhf, d_out, nt, h, self.cfg.rms_norm_eps, false)?;
                        d_out
                    } else {
                        let xn_h: Vec<f32> = download(&stg.be, d_xn, nt * h)?;
                        let lm = stg.d_lm_head.as_ref().unwrap();
                        let lpre = lm.forward(&stg.be, &mut stg.scratch, &xn_h, nt)?;
                        let mut l = lpre.clone();
                        if let Some(cap) = self.cfg.final_logit_softcapping { apply_softcap_inplace(&mut l, cap); }
                        let mut dl = dlogits_from_dlogp(&l, smp.targets, &wts, v);
                        if let Some(cap) = self.cfg.final_logit_softcapping {
                            let mut dp = vec![0.0f32; dl.len()];
                            softcap_bwd(&lpre, &dl, cap, &mut dp);
                            dl = dp;
                        }
                        let mut dhf = vec![0.0f32; nt * h];
                        lm.backward_dx(&stg.be, &mut stg.scratch, &dl, nt, &mut dhf)?;
                        let d_dhf = stg.scratch.upload_slot(&stg.be, 72, &dhf)?;
                        let d_out = stg.scratch.slot(&stg.be, 70, nt * h * 4)?;
                        stg.be.rmsnorm_bwd(d_h, stg.d_norm.unwrap(), d_dhf, d_out, nt, h, self.cfg.rms_norm_eps, false)?;
                        d_out
                    }
                } else {
                    stg.scratch.upload_slot(&stg.be, 70, &dh_host)?
                };
                let d_dh_out = gemma_run_layers_backward_dev(&stg.be, &mut stg.scratch, &self.cfg, &stg.layers, stg.range.start, &sv_all[si], ple_s.as_deref(), d_dh, nt, stg.lora.as_deref(), Some(&mut stage_grads[si]), lscale, &mut sdkv)?;
                if si > 0 { dh_host = download(&stg.be, d_dh_out, nt * h)?; }
            }
        }
        if st.tokens > 0 { st.kl_mean /= st.tokens as f64; }
        self.apply_stage_adam(&stage_grads, lr, weight_decay);
        Ok(st)
    }
}

// ================================================================================================
// Tests (HostBackend + live CudaBackend parity for Gemma kernels, .hsfq, single-GPU, GPipe, SFT/DPO/GRPO)
// ================================================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gpu::HostBackend;

    fn max_diff(a: &[f32], b: &[f32]) -> f32 {
        a.iter().zip(b.iter()).map(|(x, y)| (x - y).abs()).fold(0.0f32, f32::max)
    }

    fn verify_gemma_ops<B: Backend>(be: &B) {
        be.set_device(0).unwrap();
        let mut sc = DevScratch::new();
        // 1. GeGLU fwd + bwd
        let n = 64usize;
        let g: Vec<f32> = (0..n).map(|i| ((i as f32) * 0.17).sin() * 2.0).collect();
        let u: Vec<f32> = (0..n).map(|i| ((i as f32) * 0.23).cos() * 1.5).collect();
        let dact: Vec<f32> = (0..n).map(|i| ((i as f32) * 0.11).sin()).collect();
        let ref_act: Vec<f32> = g.iter().zip(u.iter()).map(|(&a, &b)| crate::gemma::gelu_tanh(a) * b).collect();
        let ref_dg: Vec<f32> = (0..n).map(|i| dact[i] * u[i] * crate::gemma::gelu_tanh_grad(g[i])).collect();
        let ref_du: Vec<f32> = (0..n).map(|i| dact[i] * crate::gemma::gelu_tanh(g[i])).collect();
        let dg_in = sc.upload_slot(be, 0, &g).unwrap();
        let du_in = sc.upload_slot(be, 1, &u).unwrap();
        let d_out = sc.slot(be, 2, n * 4).unwrap();
        be.gemma_geglu_fwd(dg_in, du_in, d_out, n).unwrap();
        assert!(max_diff(&download::<B, f32>(be, d_out, n).unwrap(), &ref_act) < 1e-4);
        let d_da = sc.upload_slot(be, 3, &dact).unwrap();
        let d_dg = sc.slot(be, 4, n * 4).unwrap();
        let d_du = sc.slot(be, 5, n * 4).unwrap();
        be.gemma_geglu_bwd(d_da, dg_in, du_in, d_dg, d_du, n).unwrap();
        assert!(max_diff(&download::<B, f32>(be, d_dg, n).unwrap(), &ref_dg) < 1e-4);
        assert!(max_diff(&download::<B, f32>(be, d_du, n).unwrap(), &ref_du) < 1e-4);

        // 2. Softcap fwd + bwd
        let mut ref_sc = g.clone();
        apply_softcap_inplace(&mut ref_sc, 30.0);
        let mut ref_dsc = vec![0.0f32; n];
        softcap_bwd(&g, &dact, 30.0, &mut ref_dsc);
        let d_x = sc.upload_slot(be, 6, &g).unwrap();
        be.gemma_softcap_fwd(d_x, n, 30.0).unwrap();
        assert!(max_diff(&download::<B, f32>(be, d_x, n).unwrap(), &ref_sc) < 1e-4);
        let d_dx = sc.slot(be, 7, n * 4).unwrap();
        be.gemma_softcap_bwd(dg_in, d_da, d_dx, n, 30.0).unwrap();
        assert!(max_diff(&download::<B, f32>(be, d_dx, n).unwrap(), &ref_dsc) < 1e-4);

        // 3. Sliding-window + softcap GQA attention fwd + bwd (testing head_dim=256 and 512!)
        for hd in [64usize, 256usize, 512usize] {
            let (nt, nh, nkv) = (5usize, 4usize, 2usize);
            let q: Vec<f32> = (0..nt * nh * hd).map(|i| ((i as f32) * 0.03).sin() * 0.4).collect();
            let k: Vec<f32> = (0..nt * nkv * hd).map(|i| ((i as f32) * 0.05).cos() * 0.4).collect();
            let v: Vec<f32> = (0..nt * nkv * hd).map(|i| ((i as f32) * 0.07).sin() * 0.4).collect();
            let dout: Vec<f32> = (0..nt * nh * hd).map(|i| ((i as f32) * 0.09).cos() * 0.3).collect();
            let scale = 1.0 / (hd as f32).sqrt();
            let ref_o = crate::gemma::gemma_attn_fwd_cpu(&q, &k, &v, nt, nt, 0, nh, nkv, hd, scale, 3, Some(50.0));
            let (ref_dq, ref_dk, ref_dv) = crate::gemma::gemma_attn_bwd_cpu(&q, &k, &v, &dout, nt, nh, nkv, hd, scale, 3, Some(50.0));
            let dq_d = sc.upload_slot(be, 10, &q).unwrap();
            let dk_d = sc.upload_slot(be, 11, &k).unwrap();
            let dv_d = sc.upload_slot(be, 12, &v).unwrap();
            let do_d = sc.slot(be, 13, ref_o.len() * 4).unwrap();
            let dlse = sc.slot(be, 14, nt * nh * 4).unwrap();
            be.gemma_attn_fwd(dq_d, dk_d, dv_d, do_d, dlse, nt, nt, 0, nh, nkv, hd, scale, 3, 50.0).unwrap();
            assert!(max_diff(&download::<B, f32>(be, do_d, ref_o.len()).unwrap(), &ref_o) < 1e-4, "attn fwd hd={hd}");
            let ddo = sc.upload_slot(be, 15, &dout).unwrap();
            let ddq = sc.slot(be, 16, ref_dq.len() * 4).unwrap();
            let ddk = sc.zero_slot(be, 17, ref_dk.len() * 4).unwrap();
            let ddv = sc.zero_slot(be, 18, ref_dv.len() * 4).unwrap();
            be.gemma_attn_bwd(dq_d, dk_d, dv_d, do_d, dlse, ddo, ddq, ddk, ddv, nt, nt, 0, nh, nkv, hd, scale, 3, 50.0).unwrap();
            assert!(max_diff(&download::<B, f32>(be, ddq, ref_dq.len()).unwrap(), &ref_dq) < 1e-3, "attn dq hd={hd}");
            assert!(max_diff(&download::<B, f32>(be, ddk, ref_dk.len()).unwrap(), &ref_dk) < 1e-3, "attn dk hd={hd}");
            assert!(max_diff(&download::<B, f32>(be, ddv, ref_dv.len()).unwrap(), &ref_dv) < 1e-3, "attn dv hd={hd}");
        }
        // 4. Multi-warp FlashDecoding single-token decode path (`n_q == 1, lse == 0, kv >= 32`)
        for (hd, win, cap) in [(256usize, 48usize, 50.0f32), (512usize, 0usize, 0.0f32)] {
            let (kv_len, nh, nkv) = (96usize, 8usize, 2usize);
            let q: Vec<f32> = (0..nh * hd).map(|i| ((i as f32) * 0.021).sin() * 0.5).collect();
            let k: Vec<f32> = (0..kv_len * nkv * hd).map(|i| ((i as f32) * 0.013).cos() * 0.5).collect();
            let v: Vec<f32> = (0..kv_len * nkv * hd).map(|i| ((i as f32) * 0.019).sin() * 0.5).collect();
            let scale = 1.0 / (hd as f32).sqrt();
            let softcap = if cap > 0.0 { Some(cap) } else { None };
            let ref_o = crate::gemma::gemma_attn_fwd_cpu(&q, &k, &v, 1, kv_len, kv_len - 1, nh, nkv, hd, scale, win, softcap);
            let dq_d = sc.upload_slot(be, 10, &q).unwrap();
            let dk_d = sc.upload_slot(be, 11, &k).unwrap();
            let dv_d = sc.upload_slot(be, 12, &v).unwrap();
            let do_d = sc.slot(be, 13, ref_o.len() * 4).unwrap();
            be.gemma_attn_fwd(dq_d, dk_d, dv_d, do_d, 0, 1, kv_len, kv_len - 1, nh, nkv, hd, scale, win, cap).unwrap();
            let got = download::<B, f32>(be, do_d, ref_o.len()).unwrap();
            assert!(max_diff(&got, &ref_o) < 1e-4, "decode attn fwd hd={hd} win={win} diff={}", max_diff(&got, &ref_o));
        }
        // 5. Fused RMSNorm + residual add + post_scale
        {
            let (rows, dim, eps, pscale) = (3usize, 128usize, 1e-6f32, 0.85f32);
            let x: Vec<f32> = (0..rows * dim).map(|i| ((i as f32) * 0.07).sin() * 1.2).collect();
            let w: Vec<f32> = (0..dim).map(|i| 0.8 + 0.4 * ((i as f32) * 0.11).cos()).collect();
            let res0: Vec<f32> = (0..rows * dim).map(|i| ((i as f32) * 0.05).cos() * 0.7).collect();
            let mut norm = vec![0.0f32; rows * dim];
            let mut inv = vec![0.0f32; rows];
            crate::model::rmsnorm_rows(&x, &w, rows, dim, eps, &mut norm, &mut inv);
            let ref_r: Vec<f32> = res0.iter().zip(norm.iter()).map(|(&r, &n)| (r + n) * pscale).collect();
            let dx = sc.upload_slot(be, 20, &x).unwrap();
            let dw = sc.upload_slot(be, 21, &w).unwrap();
            let dr = sc.upload_slot(be, 22, &res0).unwrap();
            be.gemma_rmsnorm_add_fwd(dx, dw, dr, rows, dim, eps, pscale).unwrap();
            let got = download::<B, f32>(be, dr, rows * dim).unwrap();
            assert!(max_diff(&got, &ref_r) < 1e-4, "rmsnorm_add diff={}", max_diff(&got, &ref_r));
        }
        // 6. Fused single-token MXFP4 gate+up+GeGLU
        {
            let (n_out, k_in) = (64usize, 128usize);
            let x: Vec<f32> = (0..k_in).map(|i| ((i as f32) * 0.13).sin() * 0.9).collect();
            let gw: Vec<f32> = (0..n_out * k_in).map(|i| ((i as f32) * 0.03).cos() * 0.5).collect();
            let uw: Vec<f32> = (0..n_out * k_in).map(|i| ((i as f32) * 0.04).sin() * 0.5).collect();
            let gq = MxFp4Tensor::quantize(&gw, n_out, k_in).unwrap();
            let uq = MxFp4Tensor::quantize(&uw, n_out, k_in).unwrap();
            let gd = gq.dequantize();
            let ud = uq.dequantize();
            let mut ref_y = vec![0.0f32; n_out];
            for r in 0..n_out {
                let dg: f32 = (0..k_in).map(|j| x[j] * gd[r * k_in + j]).sum();
                let du: f32 = (0..k_in).map(|j| x[j] * ud[r * k_in + j]).sum();
                ref_y[r] = crate::gemma::gelu_tanh(dg) * du;
            }
            let dx = sc.upload_slot(be, 23, &x).unwrap();
            let dgc = sc.upload_slot(be, 24, &gq.codes).unwrap();
            let dgs = sc.upload_slot(be, 25, &gq.scales).unwrap();
            let duc = sc.upload_slot(be, 26, &uq.codes).unwrap();
            let dus = sc.upload_slot(be, 27, &uq.scales).unwrap();
            let dout = sc.slot(be, 28, n_out * 4).unwrap();
            be.mxfp4_gate_up_geglu_fwd(dx, dgc, dgs, duc, dus, dout, 1, n_out, k_in).unwrap();
            let got = download::<B, f32>(be, dout, n_out).unwrap();
            assert!(max_diff(&got, &ref_y) < 1e-3, "mxfp4_gate_up_geglu diff={}", max_diff(&got, &ref_y));
            // Also verify small-M (m=5) fused MXFP4 gate+up+GeGLU!
            let xm: Vec<f32> = (0..5 * k_in).map(|i| ((i as f32) * 0.11).sin() * 0.8).collect();
            let mut ref_ym = vec![0.0f32; 5 * n_out];
            for r in 0..5 {
                for row in 0..n_out {
                    let dg: f32 = (0..k_in).map(|j| xm[r * k_in + j] * gd[row * k_in + j]).sum();
                    let du: f32 = (0..k_in).map(|j| xm[r * k_in + j] * ud[row * k_in + j]).sum();
                    ref_ym[r * n_out + row] = crate::gemma::gelu_tanh(dg) * du;
                }
            }
            let dxm = sc.upload_slot(be, 23, &xm).unwrap();
            let doutm = sc.slot(be, 28, 5 * n_out * 4).unwrap();
            be.mxfp4_gate_up_geglu_fwd(dxm, dgc, dgs, duc, dus, doutm, 5, n_out, k_in).unwrap();
            let gotm = download::<B, f32>(be, doutm, 5 * n_out).unwrap();
            assert!(max_diff(&gotm, &ref_ym) < 1e-3, "mxfp4_gate_up_geglu m=5 diff={}", max_diff(&gotm, &ref_ym));
        }
        // 7. GPU Gemma 4 router + packed multi-expert MXFP4 gate+up+GeGLU + down_reduce decode
        {
            let (ne, top_k, h_dim, ei) = (16usize, 4usize, 128usize, 64usize);
            let logits: Vec<f32> = (0..ne).map(|i| ((i as f32) * 0.73).sin() * 2.5).collect();
            let pes: Vec<f32> = (0..ne).map(|i| 0.7 + 0.5 * ((i as f32) * 0.31).cos()).collect();
            let (ref_idx, ref_w) = gemma4_topk_from_logits(&logits, &pes, 1, ne, top_k);
            let d_l = sc.upload_slot(be, 30, &logits).unwrap();
            let d_pes = sc.upload_slot(be, 31, &pes).unwrap();
            let d_idx = sc.slot(be, 32, top_k * 4).unwrap();
            let d_wt = sc.slot(be, 33, top_k * 4).unwrap();
            be.gemma_route_fwd(d_l, d_pes, d_idx, d_wt, 1, ne, top_k).unwrap();
            let got_idx: Vec<i32> = download(be, d_idx, top_k).unwrap();
            let got_w: Vec<f32> = download(be, d_wt, top_k).unwrap();
            assert_eq!(got_idx.iter().map(|&x| x as usize).collect::<Vec<_>>(), ref_idx, "gemma_route_fwd idx");
            assert!(max_diff(&got_w, &ref_w) < 1e-5, "gemma_route_fwd w diff={}", max_diff(&got_w, &ref_w));

            let x: Vec<f32> = (0..h_dim).map(|i| ((i as f32) * 0.11).sin() * 0.8).collect();
            let mut gc = Vec::new(); let mut gs = Vec::new();
            let mut uc = Vec::new(); let mut us = Vec::new();
            let mut dc = Vec::new(); let mut ds = Vec::new();
            let mut ref_y = vec![0.0f32; h_dim];
            for e in 0..ne {
                let gw: Vec<f32> = (0..ei * h_dim).map(|i| (((e * 131 + i) as f32) * 0.02).sin() * 0.4).collect();
                let uw: Vec<f32> = (0..ei * h_dim).map(|i| (((e * 197 + i) as f32) * 0.03).cos() * 0.4).collect();
                let dw: Vec<f32> = (0..h_dim * ei).map(|i| (((e * 251 + i) as f32) * 0.025).sin() * 0.4).collect();
                let gq = MxFp4Tensor::quantize(&gw, ei, h_dim).unwrap();
                let uq = MxFp4Tensor::quantize(&uw, ei, h_dim).unwrap();
                let dq = MxFp4Tensor::quantize(&dw, h_dim, ei).unwrap();
                if let Some(pos) = ref_idx.iter().position(|&id| id == e) {
                    let gd = gq.dequantize(); let ud = uq.dequantize(); let dd = dq.dequantize();
                    let mut act = vec![0.0f32; ei];
                    for r in 0..ei {
                        let dg: f32 = (0..h_dim).map(|j| x[j] * gd[r * h_dim + j]).sum();
                        let du: f32 = (0..h_dim).map(|j| x[j] * ud[r * h_dim + j]).sum();
                        act[r] = crate::gemma::gelu_tanh(dg) * du;
                    }
                    for r in 0..h_dim {
                        let dy: f32 = (0..ei).map(|j| act[j] * dd[r * ei + j]).sum();
                        ref_y[r] += ref_w[pos] * dy;
                    }
                }
                gc.extend_from_slice(&gq.codes); gs.extend_from_slice(&gq.scales);
                uc.extend_from_slice(&uq.codes); us.extend_from_slice(&uq.scales);
                dc.extend_from_slice(&dq.codes); ds.extend_from_slice(&dq.scales);
            }
            let dx = sc.upload_slot(be, 34, &x).unwrap();
            let dgc = sc.upload_slot(be, 35, &gc).unwrap();
            let dgs = sc.upload_slot(be, 36, &gs).unwrap();
            let duc = sc.upload_slot(be, 37, &uc).unwrap();
            let dus = sc.upload_slot(be, 38, &us).unwrap();
            let ddc = sc.upload_slot(be, 39, &dc).unwrap();
            let dds = sc.upload_slot(be, 40, &ds).unwrap();
            let dact = sc.slot(be, 41, top_k * ei * 4).unwrap();
            let dout = sc.slot(be, 42, h_dim * 4).unwrap();
            be.mxfp4_moe_gate_up_geglu_decode(dx, dgc, dgs, duc, dus, d_idx, dact, h_dim, ei, top_k).unwrap();
            be.mxfp4_moe_down_reduce_decode(dact, ddc, dds, d_idx, d_wt, dout, h_dim, ei, top_k, false).unwrap();
            let got_y: Vec<f32> = download(be, dout, h_dim).unwrap();
            assert!(max_diff(&got_y, &ref_y) < 1e-3, "packed moe decode diff={}", max_diff(&got_y, &ref_y));
        }
        // 8. Graph-capturable device-position KV scatter + decode attention (`hd = 64, 256, 512`)
        for (hd, win, cap) in [(64usize, 4usize, 30.0f32), (256usize, 8usize, 50.0f32), (512usize, 0usize, 0.0f32)] {
            let (kv_cap, nh, nkv) = (16usize, 4usize, 2usize);
            let k_all: Vec<f32> = (0..kv_cap * nkv * hd).map(|i| ((i as f32) * 0.017).cos() * 0.5).collect();
            let v_all: Vec<f32> = (0..kv_cap * nkv * hd).map(|i| ((i as f32) * 0.023).sin() * 0.5).collect();
            let dk_buf = sc.zero_slot(be, 50, kv_cap * nkv * hd * 4).unwrap();
            let dv_buf = sc.zero_slot(be, 51, kv_cap * nkv * hd * 4).unwrap();
            let d_pos = sc.slot(be, 52, 4).unwrap();
            let d_out = sc.slot(be, 53, nh * hd * 4).unwrap();
            let scale = 1.0 / (hd as f32).sqrt();
            let softcap = if cap > 0.0 { Some(cap) } else { None };
            for pos in 0..10usize {
                let k_row = &k_all[pos * nkv * hd..(pos + 1) * nkv * hd];
                let v_row = &v_all[pos * nkv * hd..(pos + 1) * nkv * hd];
                let q_row: Vec<f32> = (0..nh * hd).map(|i| (((pos * 97 + i) as f32) * 0.029).sin() * 0.4).collect();
                let dk_src = sc.upload_slot(be, 54, k_row).unwrap();
                let dv_src = sc.upload_slot(be, 55, v_row).unwrap();
                let dq = sc.upload_slot(be, 56, &q_row).unwrap();
                upload(be, d_pos, &[pos as i32]).unwrap();
                be.gemma_kv_scatter_pos(dk_src, dv_src, dk_buf, dv_buf, d_pos, nkv * hd).unwrap();
                be.gemma_attn_decode_pos(dq, dk_buf, dv_buf, d_out, d_pos, nh, nkv, hd, scale, win, cap).unwrap();
                let got: Vec<f32> = download(be, d_out, nh * hd).unwrap();
                let ref_o = crate::gemma::gemma_attn_fwd_cpu(
                    &q_row,
                    &k_all[..(pos + 1) * nkv * hd],
                    &v_all[..(pos + 1) * nkv * hd],
                    1,
                    pos + 1,
                    pos,
                    nh,
                    nkv,
                    hd,
                    scale,
                    win,
                    softcap,
                );
                assert!(
                    max_diff(&got, &ref_o) < 1e-4,
                    "decode_pos hd={hd} win={win} pos={pos} diff={}",
                    max_diff(&got, &ref_o)
                );
            }
        }
        sc.free_all(be);
    }

    #[test]
    fn gemma_gpu_ops_match_cpu_ref() {
        verify_gemma_ops(&HostBackend::new(1));
        #[cfg(feature = "cuda")]
        if let Ok(be) = crate::gpu::cuda::CudaBackend::new() {
            verify_gemma_ops(&be);
        }
    }

    #[test]
    fn gemma4_moe_and_ple_hsfq_gpipe_sft_dpo_grpo_and_prefix_cache() {
        let cfgs = [
            (
                "g4_moe",
                r#"{"model_type":"gemma4","text_config":{"model_type":"gemma4_text","vocab_size":64,"hidden_size":64,"intermediate_size":64,"num_hidden_layers":2,"num_attention_heads":4,"num_key_value_heads":2,"num_global_key_value_heads":1,"head_dim":32,"global_head_dim":64,"attention_k_eq_v":true,"enable_moe_block":true,"num_experts":4,"top_k_experts":2,"moe_intermediate_size":64,"final_logit_softcapping":30.0,"sliding_window":4,"layer_types":["sliding_attention","full_attention"],"rope_parameters":{"full_attention":{"partial_rotary_factor":0.25,"rope_theta":1000000.0,"rope_type":"proportional"},"sliding_attention":{"rope_theta":10000.0,"rope_type":"default"}},"tie_word_embeddings":true}}"#,
            ),
            (
                "g4_ple",
                r#"{"model_type":"gemma4","text_config":{"model_type":"gemma4_text","vocab_size":64,"hidden_size":64,"intermediate_size":64,"num_hidden_layers":4,"num_attention_heads":4,"num_key_value_heads":2,"head_dim":32,"global_head_dim":64,"attention_k_eq_v":false,"enable_moe_block":false,"num_kv_shared_layers":2,"use_double_wide_mlp":true,"hidden_size_per_layer_input":32,"vocab_size_per_layer_input":64,"final_logit_softcapping":30.0,"sliding_window":4,"layer_types":["sliding_attention","full_attention","sliding_attention","full_attention"],"rope_parameters":{"full_attention":{"partial_rotary_factor":0.25,"rope_theta":1000000.0,"rope_type":"proportional"},"sliding_attention":{"rope_theta":10000.0,"rope_type":"default"}},"tie_word_embeddings":true}}"#,
            ),
        ];

        for (tag, cfg_json) in cfgs {
            let cfg = GemmaConfig::from_json_str(cfg_json).unwrap();
            let model = GemmaModel::random_tiny(cfg, 321);
            let tmp = std::env::temp_dir().join(format!("helium_gemma_gpu_{tag}"));
            let _ = std::fs::remove_dir_all(&tmp);
            model.save_hf_dir(&tmp, false).unwrap();

            // Convert to MXFP4 .hsfq and verify detect_gemma_hsfq
            let hsfq = tmp.join("model.hsfq");
            convert_gemma_hf_to_hsfq(&tmp, &hsfq, LinearFormat::MxFp4).unwrap();
            assert!(detect_gemma_hsfq(&hsfq));

            let tokens = vec![1u32, 4, 9, 15, 22, 3];
            let targets = vec![-100i32, 9, 15, 22, 3, 7];

            // Single-GPU vs 2-stage GPipe parity on MXFP4 .hsfq
            let mut single = GemmaBackendRunner::load_hsfq(HostBackend::new(1), &hsfq).unwrap();
            let mut pipe = GemmaPipeRunner::from_hsfq_sharded_with_devices(
                &hsfq,
                vec![HostBackend::new(1), HostBackend::new(1)],
                &[0, 0],
                None,
                0,
                0.0,
                true,
                42,
            ).unwrap();
            let l_s = single.forward(&tokens).unwrap();
            let l_p = pipe.forward(&tokens).unwrap();
            assert!(max_diff(&l_s, &l_p) < 1e-4, "{tag}: pipe vs single fwd diff={}", max_diff(&l_s, &l_p));

            // Prefix cache parity
            let greedy = SamplerConfig { temperature: 0.0, top_k: 0, top_p: 1.0, min_p: 0.0, repetition_penalty: 1.0 };
            let g1 = single.generate_with_sampler(&tokens[..4], 4, &greedy, 1, &[], None, |_| {}).unwrap();
            let g2 = single.generate_with_prefix_cache(&tokens[..4], 4, &greedy, 1, &[], None, |_| {}).unwrap();
            assert_eq!(g1, g2, "{tag}: prefix cache mismatch");

            // QLoRA SFT (single vs 2-stage GPipe exact loss parity + loss decreases!)
            single.init_lora(4, 8.0, true, 77);
            pipe.init_lora(4, 8.0, true, 77);
            let loss_s0 = single.sft_step(&tokens, &targets, 1e-2, 0.0).unwrap();
            let loss_p0 = pipe.sft_step(&tokens, &targets, 1e-2, 0.0).unwrap();
            assert!((loss_s0 - loss_p0).abs() < 1e-4, "{tag}: sft loss_s={loss_s0} loss_p={loss_p0}");
            let mut last_loss = loss_s0;
            for _ in 0..4 {
                last_loss = single.sft_step(&tokens, &targets, 1e-2, 0.0).unwrap();
            }
            assert!(last_loss < loss_s0, "{tag}: sft loss did not decrease ({loss_s0} -> {last_loss})");

            // DPO + GRPO smoke + LoRA save/reload
            let ref_lp_c: f64 = single.forward_logprobs(&tokens, &targets).unwrap().iter().map(|&x| x as f64).sum();
            let r_tgs = vec![-100i32, 2, 5, 8, 1, 0];
            let ref_lp_r: f64 = single.forward_logprobs(&tokens, &r_tgs).unwrap().iter().map(|&x| x as f64).sum();
            let dpo_st = single.dpo_step_batch(&[(&tokens, &targets, &tokens, &r_tgs, ref_lp_c, ref_lp_r)], 0.1, 0.0, 1e-3, 0.0).unwrap();
            assert!(dpo_st.loss.is_finite());

            let grpo_smp = DeepSeekGrpoSample {
                tokens: &tokens,
                targets: &targets,
                advantage: 1.0,
                old_logprobs: None,
                ref_logprobs: None,
            };
            let grpo_st = single.grpo_step(&[grpo_smp], 0.2, 0.2, 0.0, true, 1e-3, 0.0).unwrap();
            assert!(grpo_st.loss.is_finite() && grpo_st.tokens > 0);

            let ad_path = tmp.join("lora/adapter_model.safetensors");
            single.save_lora(&ad_path).unwrap();
            let mut single2 = GemmaBackendRunner::load_hsfq(HostBackend::new(1), &hsfq).unwrap();
            single2.load_lora(&ad_path).unwrap();
            let l_a = single.forward(&tokens).unwrap();
            let l_b = single2.forward(&tokens).unwrap();
            assert!(max_diff(&l_a, &l_b) < 1e-5, "{tag}: lora save/reload mismatch");

            let _ = std::fs::remove_dir_all(&tmp);
        }
    }

    #[test]
    fn gemma4_speculative_decoding_lossless_parity() {
        let target_json = r#"{"model_type":"gemma4","text_config":{"model_type":"gemma4_text","vocab_size":64,"hidden_size":64,"intermediate_size":64,"num_hidden_layers":2,"num_attention_heads":4,"num_key_value_heads":2,"num_global_key_value_heads":1,"head_dim":32,"global_head_dim":64,"attention_k_eq_v":true,"enable_moe_block":true,"num_experts":4,"top_k_experts":2,"moe_intermediate_size":64,"final_logit_softcapping":30.0,"sliding_window":4,"layer_types":["sliding_attention","full_attention"],"rope_parameters":{"full_attention":{"partial_rotary_factor":0.25,"rope_theta":1000000.0,"rope_type":"proportional"},"sliding_attention":{"rope_theta":10000.0,"rope_type":"default"}},"tie_word_embeddings":true}}"#;
        let draft_json = r#"{"model_type":"gemma4","text_config":{"model_type":"gemma4_text","vocab_size":64,"hidden_size":64,"intermediate_size":64,"num_hidden_layers":4,"num_attention_heads":4,"num_key_value_heads":2,"head_dim":32,"global_head_dim":64,"attention_k_eq_v":false,"enable_moe_block":false,"num_kv_shared_layers":2,"use_double_wide_mlp":true,"hidden_size_per_layer_input":32,"vocab_size_per_layer_input":64,"final_logit_softcapping":30.0,"sliding_window":4,"layer_types":["sliding_attention","full_attention","sliding_attention","full_attention"],"rope_parameters":{"full_attention":{"partial_rotary_factor":0.25,"rope_theta":1000000.0,"rope_type":"proportional"},"sliding_attention":{"rope_theta":10000.0,"rope_type":"default"}},"tie_word_embeddings":true}}"#;

        let tmp = std::env::temp_dir().join("helium_gemma4_speculative_host");
        let _ = std::fs::remove_dir_all(&tmp);
        let t_dir = tmp.join("target");
        let d_dir = tmp.join("draft");
        GemmaModel::random_tiny(GemmaConfig::from_json_str(target_json).unwrap(), 101).save_hf_dir(&t_dir, false).unwrap();
        GemmaModel::random_tiny(GemmaConfig::from_json_str(draft_json).unwrap(), 202).save_hf_dir(&d_dir, false).unwrap();
        let t_hsfq = tmp.join("target.hsfq");
        let d_hsfq = tmp.join("draft.hsfq");
        convert_gemma_hf_to_hsfq(&t_dir, &t_hsfq, LinearFormat::MxFp4).unwrap();
        convert_gemma_hf_to_hsfq(&d_dir, &d_hsfq, LinearFormat::MxFp4).unwrap();

        let mut target = GemmaBackendRunner::load_hsfq(HostBackend::new(1), &t_hsfq).unwrap();
        let mut draft = GemmaBackendRunner::load_hsfq(HostBackend::new(1), &d_hsfq).unwrap();
        let mut self_draft = GemmaBackendRunner::load_hsfq(HostBackend::new(1), &t_hsfq).unwrap();

        let prompt = [1u32, 5, 11, 19, 27];
        let greedy = SamplerConfig { temperature: 0.0, top_k: 0, top_p: 1.0, min_p: 0.0, repetition_penalty: 1.0 };

        // 1. Cross-architecture greedy parity (PLE draft -> MoE target)
        let ref_toks = target.generate_with_sampler(&prompt, 14, &greedy, 0, &[], None, |_| {}).unwrap();
        let mut streamed = Vec::new();
        let (spec_toks, st) = speculative_generate_gemma(&mut target, &mut draft, &prompt, 14, 4, &greedy, 0, &[], None, |t| streamed.push(t)).unwrap();
        assert_eq!(spec_toks, ref_toks, "cross-arch speculative greedy mismatch");
        assert_eq!(streamed, ref_toks, "streamed tokens mismatch");
        assert_eq!(st.generated_tokens, 14);
        assert!(st.draft_tokens_proposed > 0);

        // 2. Self-drafting must achieve 100% acceptance and fewer target steps than tokens
        let (self_toks, self_st) = speculative_generate_gemma(&mut target, &mut self_draft, &prompt, 14, 4, &greedy, 0, &[], None, |_| {}).unwrap();
        assert_eq!(self_toks, ref_toks, "self-draft speculative greedy mismatch");
        assert_eq!(self_st.acceptance_rate, 1.0, "self-draft must have 100% acceptance");
        assert!(self_st.target_steps < 14, "expected target_steps ({}) < 14", self_st.target_steps);

        // 3. Target with active GPU-resident LoRA (non-zero B weights via sft_step) exact greedy parity!
        target.init_lora(4, 8.0, true, 55);
        let tgs = [5i32, 11, 19, 27, 31];
        let _ = target.sft_step(&prompt, &tgs, 5e-2, 0.0).unwrap();
        let ref_lora = target.generate_with_sampler(&prompt, 12, &greedy, 0, &[], None, |_| {}).unwrap();
        let (spec_lora, _) = speculative_generate_gemma(&mut target, &mut draft, &prompt, 12, 3, &greedy, 0, &[], None, |_| {}).unwrap();
        assert_eq!(spec_lora, ref_lora, "speculative greedy mismatch with active LoRA on target");

        // 4. Stochastic rejection sampling + stop tokens
        let stoch = SamplerConfig { temperature: 0.8, top_k: 16, top_p: 0.9, min_p: 0.0, repetition_penalty: 1.0 };
        let (st_toks, st_stats) = speculative_generate_gemma(&mut target, &mut draft, &prompt, 10, 3, &stoch, 123, &[], None, |_| {}).unwrap();
        assert_eq!(st_toks.len(), 10);
        assert!(st_toks.iter().all(|&t| (t as usize) < 64));
        assert!(st_stats.acceptance_rate >= 0.0 && st_stats.acceptance_rate <= 1.0);
        let stop_id = st_toks[3];
        let (stopped_toks, _) = speculative_generate_gemma(&mut target, &mut draft, &prompt, 10, 3, &stoch, 123, &[stop_id], None, |_| {}).unwrap();
        assert!(stopped_toks.len() <= 4 && *stopped_toks.last().unwrap() == stop_id);

        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[cfg(feature = "cuda")]
    #[test]
    fn gemma4_cuda_graph_decode_matches_eager() {
        let Ok(be_probe) = crate::gpu::cuda::CudaBackend::new() else { return; };
        if !be_probe.graphs_supported() {
            return;
        }
        drop(be_probe);
        let cfgs = [
            (
                "g4_moe_graph",
                r#"{"model_type":"gemma4","text_config":{"model_type":"gemma4_text","vocab_size":64,"hidden_size":64,"intermediate_size":64,"num_hidden_layers":2,"num_attention_heads":4,"num_key_value_heads":2,"num_global_key_value_heads":1,"head_dim":32,"global_head_dim":64,"attention_k_eq_v":true,"enable_moe_block":true,"num_experts":4,"top_k_experts":2,"moe_intermediate_size":64,"final_logit_softcapping":30.0,"sliding_window":4,"layer_types":["sliding_attention","full_attention"],"rope_parameters":{"full_attention":{"partial_rotary_factor":0.25,"rope_theta":1000000.0,"rope_type":"proportional"},"sliding_attention":{"rope_theta":10000.0,"rope_type":"default"}},"tie_word_embeddings":true}}"#,
            ),
            (
                "g4_ple_graph",
                r#"{"model_type":"gemma4","text_config":{"model_type":"gemma4_text","vocab_size":64,"hidden_size":64,"intermediate_size":64,"num_hidden_layers":4,"num_attention_heads":4,"num_key_value_heads":2,"head_dim":32,"global_head_dim":64,"attention_k_eq_v":false,"enable_moe_block":false,"num_kv_shared_layers":2,"use_double_wide_mlp":true,"hidden_size_per_layer_input":32,"vocab_size_per_layer_input":64,"final_logit_softcapping":30.0,"sliding_window":4,"layer_types":["sliding_attention","full_attention","sliding_attention","full_attention"],"rope_parameters":{"full_attention":{"partial_rotary_factor":0.25,"rope_theta":1000000.0,"rope_type":"proportional"},"sliding_attention":{"rope_theta":10000.0,"rope_type":"default"}},"tie_word_embeddings":true}}"#,
            ),
        ];
        let prompt = [1u32, 4, 9, 15, 22];
        let tgs = [4i32, 9, 15, 22, 31];
        let greedy = SamplerConfig { temperature: 0.0, top_k: 0, top_p: 1.0, min_p: 0.0, repetition_penalty: 1.0 };
        let sampled = SamplerConfig { temperature: 0.7, top_k: 16, top_p: 0.95, min_p: 0.0, repetition_penalty: 1.05 };
        for (tag, cfg_json) in cfgs {
            let cfg = GemmaConfig::from_json_str(cfg_json).unwrap();
            let model = GemmaModel::random_tiny(cfg, 456);
            let tmp = std::env::temp_dir().join(format!("helium_gemma_cuda_graph_{tag}"));
            let _ = std::fs::remove_dir_all(&tmp);
            model.save_hf_dir(&tmp, false).unwrap();
            let hsfq = tmp.join("model.hsfq");
            convert_gemma_hf_to_hsfq(&tmp, &hsfq, LinearFormat::MxFp4).unwrap();

            let mut runner = GemmaBackendRunner::load_hsfq(crate::gpu::cuda::CudaBackend::new().unwrap(), &hsfq).unwrap();
            let g_graph = runner.generate_with_sampler(&prompt, 8, &greedy, 1, &[], None, |_| {}).unwrap();
            assert!(runner.decode_graph_greedy.is_some() && !runner.graph_failed, "{tag}: greedy CUDA graph did not capture");
            let s_graph = runner.generate_with_sampler(&prompt, 8, &sampled, 7, &[], None, |_| {}).unwrap();
            assert!(runner.decode_graph_logits.is_some() && !runner.graph_failed, "{tag}: logits CUDA graph did not capture");

            // Force eager fallback and verify exact parity
            runner.clear_decode_graphs();
            runner.graph_failed = true;
            let g_eager = runner.generate_with_sampler(&prompt, 8, &greedy, 1, &[], None, |_| {}).unwrap();
            let s_eager = runner.generate_with_sampler(&prompt, 8, &sampled, 7, &[], None, |_| {}).unwrap();
            assert_eq!(g_graph, g_eager, "{tag}: CUDA graph greedy mismatch vs eager");
            assert_eq!(s_graph, s_eager, "{tag}: CUDA graph sampled mismatch vs eager");

            // Now enable non-zero GPU-resident LoRA (both Q/K/V/O and MLP) and verify CUDA Graph matches eager!
            runner.graph_failed = false;
            runner.init_lora(4, 8.0, true, 99);
            let _ = runner.sft_step(&prompt, &tgs, 5e-2, 0.0).unwrap();
            let g_lora_graph = runner.generate_with_sampler(&prompt, 8, &greedy, 1, &[], None, |_| {}).unwrap();
            assert!(runner.decode_graph_greedy.is_some() && !runner.graph_failed, "{tag}: LoRA greedy CUDA graph did not capture");
            let s_lora_graph = runner.generate_with_sampler(&prompt, 8, &sampled, 7, &[], None, |_| {}).unwrap();
            assert!(runner.decode_graph_logits.is_some() && !runner.graph_failed, "{tag}: LoRA logits CUDA graph did not capture");

            // Also verify speculative decoding on CUDA with active LoRA on target!
            let mut draft = GemmaBackendRunner::load_hsfq(crate::gpu::cuda::CudaBackend::new().unwrap(), &hsfq).unwrap();
            let (spec_cuda, spec_st) = speculative_generate_gemma(&mut runner, &mut draft, &prompt, 8, 4, &greedy, 1, &[], None, |_| {}).unwrap();
            assert_eq!(spec_cuda, g_lora_graph, "{tag}: CUDA speculative decode with LoRA mismatch");
            assert!(draft.decode_graph_greedy.is_some(), "{tag}: draft CUDA graph did not capture");
            assert!(spec_st.draft_tokens_proposed > 0);

            runner.clear_decode_graphs();
            runner.graph_failed = true;
            let g_lora_eager = runner.generate_with_sampler(&prompt, 8, &greedy, 1, &[], None, |_| {}).unwrap();
            let s_lora_eager = runner.generate_with_sampler(&prompt, 8, &sampled, 7, &[], None, |_| {}).unwrap();
            assert_eq!(g_lora_graph, g_lora_eager, "{tag}: LoRA CUDA graph greedy mismatch vs eager");
            assert_eq!(s_lora_graph, s_lora_eager, "{tag}: LoRA CUDA graph sampled mismatch vs eager");

            let _ = std::fs::remove_dir_all(&tmp);
        }
    }

    #[test]
    fn gemma4_true_batched_decode_and_vlm_embeds() {
        let cfgs = [
            ("gemma4-moe", r#"{"model_type":"gemma4","text_config":{"model_type":"gemma4_text","vocab_size":64,"hidden_size":64,"intermediate_size":64,"num_hidden_layers":2,"num_attention_heads":4,"num_key_value_heads":2,"num_global_key_value_heads":1,"head_dim":32,"global_head_dim":64,"attention_k_eq_v":true,"enable_moe_block":true,"num_experts":4,"top_k_experts":2,"moe_intermediate_size":64,"final_logit_softcapping":30.0,"sliding_window":4,"layer_types":["sliding_attention","full_attention"],"rope_parameters":{"full_attention":{"partial_rotary_factor":0.25,"rope_theta":1000000.0,"rope_type":"proportional"},"sliding_attention":{"rope_theta":10000.0,"rope_type":"default"}},"tie_word_embeddings":true}}"#),
            ("gemma4-ple", r#"{"model_type":"gemma4","text_config":{"model_type":"gemma4_text","vocab_size":64,"hidden_size":64,"intermediate_size":64,"num_hidden_layers":4,"num_attention_heads":4,"num_key_value_heads":2,"head_dim":32,"global_head_dim":64,"attention_k_eq_v":false,"enable_moe_block":false,"num_kv_shared_layers":2,"use_double_wide_mlp":true,"hidden_size_per_layer_input":32,"vocab_size_per_layer_input":64,"final_logit_softcapping":30.0,"sliding_window":4,"layer_types":["sliding_attention","full_attention","sliding_attention","full_attention"],"rope_parameters":{"full_attention":{"partial_rotary_factor":0.25,"rope_theta":1000000.0,"rope_type":"proportional"},"sliding_attention":{"rope_theta":10000.0,"rope_type":"default"}},"tie_word_embeddings":true}}"#),
        ];
        let greedy = SamplerConfig { temperature: 0.0, top_k: 0, top_p: 1.0, min_p: 0.0, repetition_penalty: 1.0 };
        let p0 = [1u32, 5, 9, 13];
        let p1 = [2u32, 7, 11, 17, 23, 29];
        let p2 = [3u32, 4, 8];
        for (tag, js) in cfgs {
            let cfg = GemmaConfig::from_json_str(js).unwrap();
            let model = GemmaModel::random_tiny(cfg.clone(), 41);
            let tmp = std::env::temp_dir().join(format!("helium_g4_batch_{tag}_{}", std::process::id()));
            let _ = std::fs::remove_dir_all(&tmp);
            model.save_hf_dir(&tmp, true).unwrap();
            let mut runner = GemmaBackendRunner::load_hf_dir(HostBackend::new(1), &tmp, LinearFormat::Bf16).unwrap();

            // 1. Reference single-sequence greedy outputs
            let r0 = runner.generate_with_sampler(&p0, 6, &greedy, 1, &[], None, |_| {}).unwrap();
            let r1 = runner.generate_with_sampler(&p1, 8, &greedy, 2, &[], None, |_| {}).unwrap();
            let r2 = runner.generate_with_sampler(&p2, 4, &greedy, 3, &[], None, |_| {}).unwrap();

            // 2. True B=3 batched GPU decode with staggered prompt lengths and max_new
            let prompts: [&[u32]; 3] = [&p0, &p1, &p2];
            let max_news = [6usize, 8, 4];
            let samplers = [greedy.clone(), greedy.clone(), greedy.clone()];
            let seeds = [1u64, 2, 3];
            let stops: [&[u32]; 3] = [&[], &[], &[]];
            let streamed = std::cell::RefCell::new(vec![Vec::new(); 3]);
            let mut cbs: Vec<Box<dyn FnMut(u32) -> bool>> = (0..3)
                .map(|i| {
                    let s = &streamed;
                    Box::new(move |tok: u32| {
                        s.borrow_mut()[i].push(tok);
                        true
                    }) as Box<dyn FnMut(u32) -> bool>
                })
                .collect();
            let batched = runner.generate_batch_concurrent(&prompts, &max_news, &samplers, &seeds, &stops, &mut cbs).unwrap();
            drop(cbs);
            assert_eq!(batched[0], r0, "{tag}: batched seq 0 mismatch vs single-seq");
            assert_eq!(batched[1], r1, "{tag}: batched seq 1 mismatch vs single-seq");
            assert_eq!(batched[2], r2, "{tag}: batched seq 2 mismatch vs single-seq");
            assert_eq!(*streamed.borrow(), batched, "{tag}: streamed callbacks must match returned tokens");

            // 3. True inputs_embeds VLM splicing with real VisionEncoder projections
            let mut vcfg = helium_core::vision::VisionConfig::tiny_fixture();
            vcfg.lm_hidden_size = cfg.hidden_size;
            let venc = helium_core::vision::VisionEncoder::new(vcfg, 7).unwrap();
            let red = helium_core::vision::RgbImage::new(32, 32, vec![255, 0, 0].repeat(32 * 32)).unwrap();
            let blue = helium_core::vision::RgbImage::new(32, 32, vec![0, 0, 255].repeat(32 * 32)).unwrap();
            let vis_red = venc.encode_image(&red).unwrap();
            let vis_blue = venc.encode_image(&blue).unwrap();
            let n_vis = vis_red.shape[0];
            let mut vprompt = vec![0u32; n_vis];
            vprompt.extend_from_slice(&p0);
            let out_red = runner.generate_with_embeds(&vprompt, &[(0, vis_red.data.clone())], 5, &greedy, 1, &[], None, |_| {}).unwrap();
            let out_red_2 = runner.generate_with_embeds(&vprompt, &[(0, vis_red.data)], 5, &greedy, 1, &[], None, |_| {}).unwrap();
            let out_blue = runner.generate_with_embeds(&vprompt, &[(0, vis_blue.data)], 5, &greedy, 1, &[], None, |_| {}).unwrap();
            assert_eq!(out_red, out_red_2, "{tag}: VLM inputs_embeds decode must be deterministic");
            assert_eq!(out_red.len(), 5);
            assert_eq!(out_blue.len(), 5);
            let _ = std::fs::remove_dir_all(&tmp);
        }
    }
}
