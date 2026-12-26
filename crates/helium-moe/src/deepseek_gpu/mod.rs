//! Quantized `.hsfq` (NF4 & MXFP4) conversion, inspection, and `Backend`-generic GPU/CPU execution
//! (inference + QLoRA SFT) for DeepSeek-V3/V2 and DeepSeek-V4.
//!
//! Every quantized 2D linear projection executes through `B::nf4_fwd` / `B::nf4_bwd` or
//! `B::mxfp4_fwd` / `B::mxfp4_bwd`, so the exact same code runs on `HostBackend` (macOS/CPU)
//! and `CudaBackend` (NVIDIA/Blackwell GPUs).
//!
//! Pure Rust, zero external crates.

use crate::deepseek::{
    route_group_limited, DeepSeekFfn, DeepSeekLoraSet, DeepSeekV3Config, DeepSeekV3Model,
    MlaKvCache, MlaLoraLayer, MlaQProj, RouteResult, ScoringFunc,
};
use crate::deepseek_v4::{
    fake_quant_fp4_e2m1_ue8m0, fake_quant_fp8_e4m3_ue8m0, hadamard_transform,
    rope_apply_interleaved, rope_apply_interleaved_bwd, rope_cs, sigmoid, silu,
    sqrtsoftplus, sqrtsoftplus_grad, v4_apply_attn_sink_fwd, v4_build_window_indices, v4_pick_name,
    v4_rope_inv_freq_layer, v4_select_indexer_topk, v4_select_indexer_topk_from_scores, v4_select_indexer_topk_prefill, CsaKvCache, CsaLoraLayer, DeepSeekV4Config,
    DeepSeekV4Lora, DeepSeekV4Model, HcHead, HcHeadSaved, HcSaved, HyperConnection, V4Compressor,
    V4CompressorSaved, V4ScoringFunc,
};
use crate::gpu::backend::{download, upload, Backend, BResult, DPtr, Pod};
use crate::lora::LoraAdapter;
use crate::model::{cross_entropy, rmsnorm_rows, rmsnorm_rows_bwd};
use crate::mxfp4::{MxFp4Tensor, MXFP4_BLOCK};
use crate::nf4::{Nf4Tensor, NF4_BLOCK};
use crate::st::{bytes_to_bf16, bytes_to_f32, f32_to_bf16, Dtype, StCollection, StFile, StWriter};
use crate::weights::{Linear, LinearFormat, WeightStore};
use helium_core::{Rng, SamplerConfig};
use helium_kernels::sgemm;
use std::cmp::Ordering;
use std::collections::BTreeMap;
use std::ops::Range;
use std::path::Path;

pub const HSFQ_DEEPSEEK_V3_FORMAT: &str = "helium-deepseek-v3-hsfq";
pub const HSFQ_DEEPSEEK_V4_FORMAT: &str = "helium-deepseek-v4-hsfq";


mod prefix_cache;
mod v3;
mod v4;
#[cfg(test)]
mod tests;

pub use prefix_cache::*;
pub use v3::*;
pub use v4::*;

use prefix_cache::{
    resolve_lora_safetensors_path, DEFAULT_PREFIX_CACHE_ENTRIES, DEFAULT_PREFIX_CACHE_MB,
};
use v3::{head_logprobs_dev, head_weighted_ce_bwd_dev};


// ----------------------------------------------------------------------------------------------- Inspection

/// Architecture parsed from a DeepSeek `.hsfq` file header.
#[derive(Clone, Debug)]
pub enum DeepSeekHsfqKind {
    V3(DeepSeekV3Config),
    V4(DeepSeekV4Config),
}

/// Summary metadata of a DeepSeek-V3 or DeepSeek-V4 `.hsfq` checkpoint.
#[derive(Clone, Debug)]
pub struct DeepSeekHsfqInfo {
    pub format: String,
    pub version: String,
    pub linear_format: LinearFormat,
    pub kind: DeepSeekHsfqKind,
    pub num_tensors: usize,
    pub file_bytes: u64,
}

/// Fast header-only check of an `.hsfq` file's `model_type` metadata (returns `None` if not an `.hsfq`).
pub fn detect_hsfq_model_type(path: &Path) -> Option<String> {
    if !path.is_file() {
        return None;
    }
    let f = StFile::open(path).ok()?;
    if let Some(mt) = f.metadata.get("model_type") {
        return Some(mt.clone());
    }
    match f.metadata.get("format").map(|s| s.as_str()) {
        Some(HSFQ_DEEPSEEK_V3_FORMAT) => Some("deepseek_v3".into()),
        Some(HSFQ_DEEPSEEK_V4_FORMAT) => Some("deepseek_v4".into()),
        _ => None,
    }
}

/// Inspect a DeepSeek-V3 or DeepSeek-V4 `.hsfq` header without reading tensor payloads.
pub fn inspect_deepseek_hsfq(path: &Path) -> Result<DeepSeekHsfqInfo, String> {
    let f = StFile::open(path)?;
    let format = f.metadata.get("format").cloned().unwrap_or_default();
    let version = f.metadata.get("version").cloned().unwrap_or_else(|| "1".into());
    let linear_format = LinearFormat::parse(
        f.metadata
            .get("linear_format")
            .map(|s| s.as_str())
            .unwrap_or("?"),
    )?;
    let cfg_json = f
        .metadata
        .get("config_json")
        .ok_or("hsfq: missing config_json")?;
    let kind = match format.as_str() {
        HSFQ_DEEPSEEK_V3_FORMAT => DeepSeekHsfqKind::V3(DeepSeekV3Config::from_json(cfg_json)?),
        HSFQ_DEEPSEEK_V4_FORMAT => DeepSeekHsfqKind::V4(DeepSeekV4Config::from_json_str(cfg_json)?),
        other => {
            return Err(format!(
                "{}: not a DeepSeek hsfq file (format='{other}')",
                path.display()
            ))
        }
    };
    let file_bytes = std::fs::metadata(path).map(|m| m.len()).unwrap_or(0);
    Ok(DeepSeekHsfqInfo {
        format,
        version,
        linear_format,
        kind,
        num_tensors: f.tensors.len(),
        file_bytes,
    })
}

// ----------------------------------------------------------------------------------------------- .hsfq Conversion

fn to_bf16_vec(v: &[f32]) -> Vec<u16> {
    v.iter().map(|&x| f32_to_bf16(x)).collect()
}

/// Quantize a 2D DeepSeek linear weight `[out, inp]`, falling back to BF16 when either dimension
/// is not a multiple of the GPU kernel tile size (64 for NF4, 32 for MXFP4).
fn quantize_deepseek_linear(w: &[f32], out: usize, inp: usize, fmt: LinearFormat) -> Result<Linear, String> {
    let eff = match fmt {
        LinearFormat::Nf4 if out % NF4_BLOCK == 0 && inp % NF4_BLOCK == 0 => LinearFormat::Nf4,
        LinearFormat::MxFp4 if out > 0 && inp > 0 && out % MXFP4_BLOCK == 0 && inp % MXFP4_BLOCK == 0 => {
            LinearFormat::MxFp4
        }
        LinearFormat::Nf4 | LinearFormat::MxFp4 => LinearFormat::Bf16,
        other => other,
    };
    Linear::from_f32(w, out, inp, eff)
}

/// Convert a HuggingFace MLA+MoE checkpoint directory (DeepSeek-V2/V3/R1, GLM-4.7-Flash, GLM-5/5.3,
/// Kimi-K2, Kimi-K2.5, Moonlight-16B) to a quantized `.hsfq` file (NF4 or MXFP4).
///
/// Streams tensor-by-tensor directly from safetensors (peak RAM is one tensor) so 30B–1T checkpoints
/// convert cleanly without materializing FP32 weights in host RAM. Transparently handles BF16/F16/F32,
/// FP8 E4M3FN block-128 (`weight_scale_inv`), `compressed-tensors` INT4 (`weight_packed` + `weight_scale`),
/// native MXFP4 lossless raw copy, and multimodal `language_model.` tensor prefixes (`kimi_k25`).
pub fn convert_deepseek_v3_to_hsfq(src_dir: &Path, out: &Path, fmt: LinearFormat) -> Result<u64, String> {
    let cfg = DeepSeekV3Config::from_file(&src_dir.join("config.json"))?;
    let st = StCollection::open_dir(src_dir)?;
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

    enum Task {
        Linear { dst: String, src: String, out: usize, inp: usize, eff: LinearFormat },
        F32 { dst: String, src: String },
        F32Vec { dst: String, data: Vec<f32> },
        Bf16 { dst: String, src: String },
    }

    let mut plan: Vec<(String, Dtype, Vec<usize>)> = Vec::new();
    let mut tasks: Vec<Task> = Vec::new();

    let push_lin = |plan: &mut Vec<(String, Dtype, Vec<usize>)>,
                    tasks: &mut Vec<Task>,
                    dst: String,
                    src: String,
                    out_d: usize,
                    in_d: usize,
                    req_fmt: LinearFormat| {
        let eff = effective_v4_linear_fmt(out_d, in_d, req_fmt);
        match eff {
            LinearFormat::Nf4 => {
                plan.push((format!("{dst}.nf4"), Dtype::U8, vec![out_d, in_d / 2]));
                plan.push((format!("{dst}.absmax"), Dtype::F32, vec![out_d, in_d / NF4_BLOCK]));
            }
            LinearFormat::MxFp4 => {
                plan.push((format!("{dst}.mxfp4"), Dtype::U8, vec![out_d, in_d / 2]));
                plan.push((format!("{dst}.e8m0"), Dtype::U8, vec![out_d, in_d / MXFP4_BLOCK]));
            }
            LinearFormat::Bf16 => plan.push((dst.clone(), Dtype::BF16, vec![out_d, in_d])),
            LinearFormat::F32 => plan.push((dst.clone(), Dtype::F32, vec![out_d, in_d])),
        }
        tasks.push(Task::Linear { dst, src, out: out_d, inp: in_d, eff });
    };
    let push_f32 = |plan: &mut Vec<(String, Dtype, Vec<usize>)>, tasks: &mut Vec<Task>, dst: String, src: String, shape: Vec<usize>| {
        plan.push((dst.clone(), Dtype::F32, shape));
        tasks.push(Task::F32 { dst, src });
    };
    let push_bf16 = |plan: &mut Vec<(String, Dtype, Vec<usize>)>, tasks: &mut Vec<Task>, dst: String, src: String, shape: Vec<usize>| {
        plan.push((dst.clone(), Dtype::BF16, shape));
        tasks.push(Task::Bf16 { dst, src });
    };

    push_bf16(
        &mut plan,
        &mut tasks,
        "model.embed_tokens.weight".into(),
        format!("{root_pfx}model.embed_tokens.weight"),
        vec![cfg.vocab_size, h],
    );

    for li in 0..cfg.num_hidden_layers {
        let p = format!("model.layers.{li}");
        let sp = format!("{root_pfx}model.layers.{li}");

        push_f32(&mut plan, &mut tasks, format!("{p}.input_layernorm.weight"), format!("{sp}.input_layernorm.weight"), vec![h]);
        if let Some(qr) = cfg.q_lora_rank {
            push_lin(&mut plan, &mut tasks, format!("{p}.self_attn.q_a_proj.weight"), format!("{sp}.self_attn.q_a_proj.weight"), qr, h, fmt);
            push_f32(&mut plan, &mut tasks, format!("{p}.self_attn.q_a_layernorm.weight"), format!("{sp}.self_attn.q_a_layernorm.weight"), vec![qr]);
            push_lin(&mut plan, &mut tasks, format!("{p}.self_attn.q_b_proj.weight"), format!("{sp}.self_attn.q_b_proj.weight"), nh * qk_d, qr, fmt);
        } else {
            push_lin(&mut plan, &mut tasks, format!("{p}.self_attn.q_proj.weight"), format!("{sp}.self_attn.q_proj.weight"), nh * qk_d, h, fmt);
        }
        push_lin(&mut plan, &mut tasks, format!("{p}.self_attn.kv_a_proj_with_mqa.weight"), format!("{sp}.self_attn.kv_a_proj_with_mqa.weight"), kv_a_out, h, fmt);
        push_f32(&mut plan, &mut tasks, format!("{p}.self_attn.kv_a_layernorm.weight"), format!("{sp}.self_attn.kv_a_layernorm.weight"), vec![cfg.kv_lora_rank]);
        push_lin(&mut plan, &mut tasks, format!("{p}.self_attn.kv_b_proj.weight"), format!("{sp}.self_attn.kv_b_proj.weight"), kv_b_out, cfg.kv_lora_rank, fmt);
        push_lin(&mut plan, &mut tasks, format!("{p}.self_attn.o_proj.weight"), format!("{sp}.self_attn.o_proj.weight"), h, o_in, fmt);
        push_f32(&mut plan, &mut tasks, format!("{p}.post_attention_layernorm.weight"), format!("{sp}.post_attention_layernorm.weight"), vec![h]);

        if !cfg.is_moe_layer(li) {
            let im = cfg.intermediate_size;
            push_lin(&mut plan, &mut tasks, format!("{p}.mlp.gate_proj.weight"), format!("{sp}.mlp.gate_proj.weight"), im, h, fmt);
            push_lin(&mut plan, &mut tasks, format!("{p}.mlp.up_proj.weight"), format!("{sp}.mlp.up_proj.weight"), im, h, fmt);
            push_lin(&mut plan, &mut tasks, format!("{p}.mlp.down_proj.weight"), format!("{sp}.mlp.down_proj.weight"), h, im, fmt);
        } else {
            let n_exp = cfg.n_routed_experts;
            let im = cfg.moe_intermediate_size;
            push_bf16(&mut plan, &mut tasks, format!("{p}.mlp.gate.weight"), format!("{sp}.mlp.gate.weight"), vec![n_exp, h]);
            let bias_src = format!("{sp}.mlp.gate.e_score_correction_bias");
            if st.has(&bias_src) {
                push_f32(&mut plan, &mut tasks, format!("{p}.mlp.gate.e_score_correction_bias"), bias_src, vec![n_exp]);
            } else {
                let dst = format!("{p}.mlp.gate.e_score_correction_bias");
                plan.push((dst.clone(), Dtype::F32, vec![n_exp]));
                tasks.push(Task::F32Vec { dst, data: vec![0.0; n_exp] });
            }
            if cfg.n_shared_experts > 0 {
                let sim = cfg.n_shared_experts * im;
                push_lin(&mut plan, &mut tasks, format!("{p}.mlp.shared_experts.gate_proj.weight"), format!("{sp}.mlp.shared_experts.gate_proj.weight"), sim, h, fmt);
                push_lin(&mut plan, &mut tasks, format!("{p}.mlp.shared_experts.up_proj.weight"), format!("{sp}.mlp.shared_experts.up_proj.weight"), sim, h, fmt);
                push_lin(&mut plan, &mut tasks, format!("{p}.mlp.shared_experts.down_proj.weight"), format!("{sp}.mlp.shared_experts.down_proj.weight"), h, sim, fmt);
            }
            for ei in 0..n_exp {
                push_lin(&mut plan, &mut tasks, format!("{p}.mlp.experts.{ei}.gate_proj.weight"), format!("{sp}.mlp.experts.{ei}.gate_proj.weight"), im, h, fmt);
                push_lin(&mut plan, &mut tasks, format!("{p}.mlp.experts.{ei}.up_proj.weight"), format!("{sp}.mlp.experts.{ei}.up_proj.weight"), im, h, fmt);
                push_lin(&mut plan, &mut tasks, format!("{p}.mlp.experts.{ei}.down_proj.weight"), format!("{sp}.mlp.experts.{ei}.down_proj.weight"), h, im, fmt);
            }
        }
    }

    push_f32(&mut plan, &mut tasks, "model.norm.weight".into(), format!("{root_pfx}model.norm.weight"), vec![h]);
    if !cfg.tie_word_embeddings {
        let head_src = if st.has(&format!("{root_pfx}lm_head.weight")) {
            format!("{root_pfx}lm_head.weight")
        } else {
            "lm_head.weight".into()
        };
        push_bf16(&mut plan, &mut tasks, "lm_head.weight".into(), head_src, vec![cfg.vocab_size, h]);
    }

    let mut meta = BTreeMap::new();
    meta.insert("format".into(), HSFQ_DEEPSEEK_V3_FORMAT.into());
    meta.insert("version".into(), "1".into());
    meta.insert("model_type".into(), cfg.model_type.clone());
    meta.insert("linear_format".into(), fmt.name().into());
    meta.insert("config_json".into(), cfg.to_json());
    let mut w = StWriter::create(out, plan, &meta)?;

    let mut raw_copied = 0usize;
    let total_tasks = tasks.len();
    for (ti, task) in tasks.into_iter().enumerate() {
        if ti > 0 && ti % 4000 == 0 {
            eprintln!("[convert-v3] {ti}/{total_tasks} tensors written ({raw_copied} raw MXFP4)...");
        }
        match task {
            Task::Linear { dst, src, out: out_d, inp: in_d, eff } => {
                if eff == LinearFormat::MxFp4 {
                    if let Some((codes, scales)) = st.read_mxfp4_raw(&src, out_d, in_d)? {
                        w.write(&format!("{dst}.mxfp4"), &codes)?;
                        w.write(&format!("{dst}.e8m0"), &scales)?;
                        raw_copied += 1;
                        continue;
                    }
                }
                let data = st.read_f32_linear(&src, out_d, in_d)?;
                let lin = Linear::from_f32(&data, out_d, in_d, eff)?;
                match lin.w {
                    WeightStore::Nf4(q) => {
                        w.write(&format!("{dst}.nf4"), &q.codes)?;
                        w.write_f32(&format!("{dst}.absmax"), &q.absmax)?;
                    }
                    WeightStore::MxFp4(q) => {
                        w.write(&format!("{dst}.mxfp4"), &q.codes)?;
                        w.write(&format!("{dst}.e8m0"), &q.scales)?;
                    }
                    WeightStore::Bf16(b) => w.write_u16(&dst, &b)?,
                    WeightStore::F32(f) => w.write_f32(&dst, &f)?,
                }
            }
            Task::F32 { dst, src } => {
                let v = st.file_of(&src)?.read_f32(&src)?;
                w.write_f32(&dst, &v)?;
            }
            Task::F32Vec { dst, data } => {
                w.write_f32(&dst, &data)?;
            }
            Task::Bf16 { dst, src } => {
                let f = st.file_of(&src)?;
                let info = f.info(&src).unwrap().clone();
                if info.dtype == Dtype::BF16 {
                    let raw = f.read_bytes(&src)?;
                    w.write(&dst, &raw)?;
                } else {
                    let v = f.read_f32(&src)?;
                    w.write_u16(&dst, &to_bf16_vec(&v))?;
                }
            }
        }
    }
    w.finish()?;
    if total_tasks > 1000 {
        eprintln!("[convert-v3] done: {total_tasks} tensors ({raw_copied} raw MXFP4 lossless copies)");
    }
    Ok(std::fs::metadata(out).map_err(|e| e.to_string())?.len())
}

fn effective_v4_linear_fmt(out: usize, inp: usize, fmt: LinearFormat) -> LinearFormat {
    match fmt {
        LinearFormat::Nf4 if out % NF4_BLOCK == 0 && inp % NF4_BLOCK == 0 => LinearFormat::Nf4,
        LinearFormat::MxFp4 if out > 0 && inp > 0 && out % MXFP4_BLOCK == 0 && inp % MXFP4_BLOCK == 0 => {
            LinearFormat::MxFp4
        }
        LinearFormat::Nf4 | LinearFormat::MxFp4 => LinearFormat::Bf16,
        other => other,
    }
}

/// Convert a HuggingFace DeepSeek-V4 checkpoint directory to a quantized `.hsfq` file (NF4 or MXFP4).
///
/// Streams tensor-by-tensor (peak RAM is one tensor) and performs a lossless raw-byte copy for
/// native packed MXFP4 (`I8` + `F8_E8M0`) experts when `fmt == LinearFormat::MxFp4`.
pub fn convert_deepseek_v4_to_hsfq(src_dir: &Path, out: &Path, fmt: LinearFormat) -> Result<u64, String> {
    let cfg = DeepSeekV4Config::from_file(&src_dir.join("config.json"))?;
    let st = StCollection::open_dir(src_dir)?;
    let h = cfg.hidden_size;
    let nh = cfg.num_attention_heads;
    let hd = cfg.head_dim;
    let qr = cfg.q_lora_rank;
    let hpg = nh / cfg.o_groups;
    let o_in = cfg.o_inner_dim();
    let m = cfg.hc_mult;
    let hc_dim = m * h;
    let pdim = HyperConnection::param_dim(m);

    enum Task {
        Linear { dst: String, src: String, out: usize, inp: usize, eff: LinearFormat },
        F32 { dst: String, src: String },
        F32Vec { dst: String, data: Vec<f32> },
        Bf16 { dst: String, src: String },
        I64 { dst: String, src: String },
    }

    let mut plan: Vec<(String, Dtype, Vec<usize>)> = Vec::new();
    let mut tasks: Vec<Task> = Vec::new();

    let push_lin = |plan: &mut Vec<(String, Dtype, Vec<usize>)>,
                    tasks: &mut Vec<Task>,
                    dst: String,
                    src: String,
                    out_d: usize,
                    in_d: usize,
                    req_fmt: LinearFormat| {
        let eff = effective_v4_linear_fmt(out_d, in_d, req_fmt);
        match eff {
            LinearFormat::Nf4 => {
                plan.push((format!("{dst}.nf4"), Dtype::U8, vec![out_d, in_d / 2]));
                plan.push((format!("{dst}.absmax"), Dtype::F32, vec![out_d, in_d / NF4_BLOCK]));
            }
            LinearFormat::MxFp4 => {
                plan.push((format!("{dst}.mxfp4"), Dtype::U8, vec![out_d, in_d / 2]));
                plan.push((format!("{dst}.e8m0"), Dtype::U8, vec![out_d, in_d / MXFP4_BLOCK]));
            }
            LinearFormat::Bf16 => plan.push((dst.clone(), Dtype::BF16, vec![out_d, in_d])),
            LinearFormat::F32 => plan.push((dst.clone(), Dtype::F32, vec![out_d, in_d])),
        }
        tasks.push(Task::Linear { dst, src, out: out_d, inp: in_d, eff });
    };
    let push_f32 = |plan: &mut Vec<(String, Dtype, Vec<usize>)>, tasks: &mut Vec<Task>, dst: String, src: String, shape: Vec<usize>| {
        plan.push((dst.clone(), Dtype::F32, shape));
        tasks.push(Task::F32 { dst, src });
    };
    let push_bf16 = |plan: &mut Vec<(String, Dtype, Vec<usize>)>, tasks: &mut Vec<Task>, dst: String, src: String, shape: Vec<usize>| {
        plan.push((dst.clone(), Dtype::BF16, shape));
        tasks.push(Task::Bf16 { dst, src });
    };

    let emb_src = v4_pick_name(&st, &["embed.weight".into(), "model.embed_tokens.weight".into()])?;
    push_bf16(&mut plan, &mut tasks, "model.embed_tokens.weight".into(), emb_src, vec![cfg.vocab_size, h]);

    let mut has_tid = vec![false; cfg.num_hidden_layers];
    for li in 0..cfg.num_hidden_layers {
        let p = format!("model.layers.{li}");
        let sp = format!("layers.{li}");

        for kind in ["attn", "ffn"] {
            let bn = v4_pick_name(&st, &[format!("{sp}.hc_{kind}_base"), format!("{p}.hc_{kind}_base"), format!("{p}.{kind}_hc.base")])?;
            let fn_n = v4_pick_name(&st, &[format!("{sp}.hc_{kind}_fn"), format!("{p}.hc_{kind}_fn"), format!("{p}.{kind}_hc.fn")])?;
            let sn = v4_pick_name(&st, &[format!("{sp}.hc_{kind}_scale"), format!("{p}.hc_{kind}_scale"), format!("{p}.{kind}_hc.scale")])?;
            push_f32(&mut plan, &mut tasks, format!("{p}.{kind}_hc.base"), bn, vec![pdim]);
            push_f32(&mut plan, &mut tasks, format!("{p}.{kind}_hc.fn"), fn_n, vec![pdim, hc_dim]);
            push_f32(&mut plan, &mut tasks, format!("{p}.{kind}_hc.scale"), sn, vec![3]);
        }

        let in_n = v4_pick_name(&st, &[format!("{sp}.attn_norm.weight"), format!("{p}.input_layernorm.weight")])?;
        push_f32(&mut plan, &mut tasks, format!("{p}.input_layernorm.weight"), in_n, vec![h]);
        let post_n = v4_pick_name(&st, &[format!("{sp}.ffn_norm.weight"), format!("{p}.post_attention_layernorm.weight")])?;
        push_f32(&mut plan, &mut tasks, format!("{p}.post_attention_layernorm.weight"), post_n, vec![h]);

        let sink_n = v4_pick_name(&st, &[format!("{sp}.attn.attn_sink"), format!("{p}.self_attn.attn_sink")])?;
        push_f32(&mut plan, &mut tasks, format!("{p}.self_attn.attn_sink"), sink_n, vec![nh]);

        let wqa = v4_pick_name(&st, &[format!("{sp}.attn.wq_a.weight"), format!("{p}.self_attn.q_a_proj.weight")])?;
        push_lin(&mut plan, &mut tasks, format!("{p}.self_attn.q_a_proj.weight"), wqa, qr, h, fmt);
        let qn = v4_pick_name(&st, &[format!("{sp}.attn.q_norm.weight"), format!("{p}.self_attn.q_a_layernorm.weight")])?;
        push_f32(&mut plan, &mut tasks, format!("{p}.self_attn.q_a_layernorm.weight"), qn, vec![qr]);
        let wqb = v4_pick_name(&st, &[format!("{sp}.attn.wq_b.weight"), format!("{p}.self_attn.q_b_proj.weight")])?;
        push_lin(&mut plan, &mut tasks, format!("{p}.self_attn.q_b_proj.weight"), wqb, nh * hd, qr, fmt);
        let wkv = v4_pick_name(&st, &[format!("{sp}.attn.wkv.weight"), format!("{p}.self_attn.kv_a_proj.weight")])?;
        push_lin(&mut plan, &mut tasks, format!("{p}.self_attn.kv_a_proj.weight"), wkv, hd, h, fmt);
        let kvn = v4_pick_name(&st, &[format!("{sp}.attn.kv_norm.weight"), format!("{p}.self_attn.kv_a_layernorm.weight")])?;
        push_f32(&mut plan, &mut tasks, format!("{p}.self_attn.kv_a_layernorm.weight"), kvn, vec![hd]);
        let woa = v4_pick_name(&st, &[format!("{sp}.attn.wo_a.weight"), format!("{p}.self_attn.o_a_proj.weight")])?;
        let woa_fmt = if matches!(fmt, LinearFormat::F32) { LinearFormat::F32 } else { LinearFormat::Bf16 };
        push_lin(&mut plan, &mut tasks, format!("{p}.self_attn.o_a_proj.weight"), woa, o_in, hpg * hd, woa_fmt);
        let wob = v4_pick_name(&st, &[format!("{sp}.attn.wo_b.weight"), format!("{p}.self_attn.o_b_proj.weight")])?;
        push_lin(&mut plan, &mut tasks, format!("{p}.self_attn.o_b_proj.weight"), wob, h, o_in, fmt);

        let cr = cfg.compress_ratio(li);
        if cr > 0 {
            let cd = if cr == 4 { 2 * hd } else { hd };
            let ape = v4_pick_name(&st, &[format!("{sp}.attn.compressor.ape"), format!("{p}.self_attn.compressor.ape")])?;
            let cwkv = v4_pick_name(&st, &[format!("{sp}.attn.compressor.wkv.weight"), format!("{p}.self_attn.compressor.wkv.weight")])?;
            let cwgate = v4_pick_name(&st, &[format!("{sp}.attn.compressor.wgate.weight"), format!("{p}.self_attn.compressor.wgate.weight")])?;
            let cnorm = v4_pick_name(&st, &[format!("{sp}.attn.compressor.norm.weight"), format!("{p}.self_attn.compressor.norm.weight")])?;
            push_f32(&mut plan, &mut tasks, format!("{p}.self_attn.compressor.ape"), ape, vec![cr, cd]);
            push_lin(&mut plan, &mut tasks, format!("{p}.self_attn.compressor.wkv.weight"), cwkv, cd, h, woa_fmt);
            push_lin(&mut plan, &mut tasks, format!("{p}.self_attn.compressor.wgate.weight"), cwgate, cd, h, woa_fmt);
            push_f32(&mut plan, &mut tasks, format!("{p}.self_attn.compressor.norm.weight"), cnorm, vec![hd]);
        }
        if cr == 4 {
            let id = cfg.index_head_dim;
            let ih = cfg.index_n_heads;
            let cd = 2 * id;
            let iwq = v4_pick_name(&st, &[format!("{sp}.attn.indexer.wq_b.weight"), format!("{p}.self_attn.indexer.wq_b.weight")])?;
            let iwp = v4_pick_name(&st, &[format!("{sp}.attn.indexer.weights_proj.weight"), format!("{p}.self_attn.indexer.weights_proj.weight")])?;
            push_lin(&mut plan, &mut tasks, format!("{p}.self_attn.indexer.wq_b.weight"), iwq, ih * id, qr, fmt);
            push_lin(&mut plan, &mut tasks, format!("{p}.self_attn.indexer.weights_proj.weight"), iwp, ih, h, woa_fmt);
            let ape = v4_pick_name(&st, &[format!("{sp}.attn.indexer.compressor.ape"), format!("{p}.self_attn.indexer.compressor.ape")])?;
            let cwkv = v4_pick_name(&st, &[format!("{sp}.attn.indexer.compressor.wkv.weight"), format!("{p}.self_attn.indexer.compressor.wkv.weight")])?;
            let cwgate = v4_pick_name(&st, &[format!("{sp}.attn.indexer.compressor.wgate.weight"), format!("{p}.self_attn.indexer.compressor.wgate.weight")])?;
            let cnorm = v4_pick_name(&st, &[format!("{sp}.attn.indexer.compressor.norm.weight"), format!("{p}.self_attn.indexer.compressor.norm.weight")])?;
            push_f32(&mut plan, &mut tasks, format!("{p}.self_attn.indexer.compressor.ape"), ape, vec![cr, cd]);
            push_lin(&mut plan, &mut tasks, format!("{p}.self_attn.indexer.compressor.wkv.weight"), cwkv, cd, h, woa_fmt);
            push_lin(&mut plan, &mut tasks, format!("{p}.self_attn.indexer.compressor.wgate.weight"), cwgate, cd, h, woa_fmt);
            push_f32(&mut plan, &mut tasks, format!("{p}.self_attn.indexer.compressor.norm.weight"), cnorm, vec![id]);
        }

        let gate_n = v4_pick_name(&st, &[format!("{sp}.ffn.gate.weight"), format!("{p}.mlp.gate.weight")])?;
        push_bf16(&mut plan, &mut tasks, format!("{p}.mlp.gate.weight"), gate_n, vec![cfg.n_routed_experts, h]);
        if let Ok(bn) = v4_pick_name(&st, &[format!("{sp}.ffn.gate.bias"), format!("{p}.mlp.gate.e_score_correction_bias")]) {
            push_f32(&mut plan, &mut tasks, format!("{p}.mlp.gate.e_score_correction_bias"), bn, vec![cfg.n_routed_experts]);
        } else {
            let dst = format!("{p}.mlp.gate.e_score_correction_bias");
            plan.push((dst.clone(), Dtype::F32, vec![cfg.n_routed_experts]));
            tasks.push(Task::F32Vec { dst, data: vec![0.0; cfg.n_routed_experts] });
        }
        if let Ok(tn) = v4_pick_name(&st, &[format!("{sp}.ffn.gate.tid2eid"), format!("{p}.mlp.tid2eid")]) {
            has_tid[li] = true;
            let dst = format!("{p}.mlp.tid2eid");
            plan.push((dst.clone(), Dtype::I64, vec![cfg.vocab_size, cfg.num_experts_per_tok]));
            tasks.push(Task::I64 { dst, src: tn });
        } else if cfg.is_hash_layer(li) {
            return Err(format!("deepseek_v4 convert: hash layer {li} missing tid2eid"));
        }

        if cfg.n_shared_experts > 0 {
            let sim = cfg.n_shared_experts * cfg.moe_intermediate_size;
            let w1 = v4_pick_name(&st, &[format!("{sp}.ffn.shared_experts.w1.weight"), format!("{p}.mlp.shared_experts.gate_proj.weight")])?;
            let w3 = v4_pick_name(&st, &[format!("{sp}.ffn.shared_experts.w3.weight"), format!("{p}.mlp.shared_experts.up_proj.weight")])?;
            let w2 = v4_pick_name(&st, &[format!("{sp}.ffn.shared_experts.w2.weight"), format!("{p}.mlp.shared_experts.down_proj.weight")])?;
            push_lin(&mut plan, &mut tasks, format!("{p}.mlp.shared_experts.gate_proj.weight"), w1, sim, h, fmt);
            push_lin(&mut plan, &mut tasks, format!("{p}.mlp.shared_experts.up_proj.weight"), w3, sim, h, fmt);
            push_lin(&mut plan, &mut tasks, format!("{p}.mlp.shared_experts.down_proj.weight"), w2, h, sim, fmt);
        }
        let im = cfg.moe_intermediate_size;
        for ei in 0..cfg.n_routed_experts {
            let w1 = v4_pick_name(&st, &[format!("{sp}.ffn.experts.{ei}.w1.weight"), format!("{p}.mlp.experts.{ei}.gate_proj.weight")])?;
            let w3 = v4_pick_name(&st, &[format!("{sp}.ffn.experts.{ei}.w3.weight"), format!("{p}.mlp.experts.{ei}.up_proj.weight")])?;
            let w2 = v4_pick_name(&st, &[format!("{sp}.ffn.experts.{ei}.w2.weight"), format!("{p}.mlp.experts.{ei}.down_proj.weight")])?;
            push_lin(&mut plan, &mut tasks, format!("{p}.mlp.experts.{ei}.gate_proj.weight"), w1, im, h, fmt);
            push_lin(&mut plan, &mut tasks, format!("{p}.mlp.experts.{ei}.up_proj.weight"), w3, im, h, fmt);
            push_lin(&mut plan, &mut tasks, format!("{p}.mlp.experts.{ei}.down_proj.weight"), w2, h, im, fmt);
        }
    }

    let norm_src = v4_pick_name(&st, &["norm.weight".into(), "model.norm.weight".into()])?;
    push_f32(&mut plan, &mut tasks, "model.norm.weight".into(), norm_src, vec![h]);
    let hcfn = v4_pick_name(&st, &["hc_head_fn".into(), "model.hc_head_fn".into()])?;
    let hcbase = v4_pick_name(&st, &["hc_head_base".into(), "model.hc_head_base".into()])?;
    let hcscale = v4_pick_name(&st, &["hc_head_scale".into(), "model.hc_head_scale".into()])?;
    push_f32(&mut plan, &mut tasks, "hc_head_fn".into(), hcfn, vec![m, hc_dim]);
    push_f32(&mut plan, &mut tasks, "hc_head_base".into(), hcbase, vec![m]);
    push_f32(&mut plan, &mut tasks, "hc_head_scale".into(), hcscale, vec![1]);
    if !cfg.tie_word_embeddings {
        let head_src = v4_pick_name(&st, &["head.weight".into(), "lm_head.weight".into()])?;
        push_bf16(&mut plan, &mut tasks, "lm_head.weight".into(), head_src, vec![cfg.vocab_size, h]);
    }

    let mut meta = BTreeMap::new();
    meta.insert("format".into(), HSFQ_DEEPSEEK_V4_FORMAT.into());
    meta.insert("version".into(), "2".into());
    meta.insert("model_type".into(), cfg.model_type.clone());
    meta.insert("linear_format".into(), fmt.name().into());
    meta.insert("config_json".into(), cfg.to_json_string());
    let mut w = StWriter::create(out, plan, &meta)?;

    let mut raw_copied = 0usize;
    let total_tasks = tasks.len();
    for (ti, task) in tasks.into_iter().enumerate() {
        if ti > 0 && ti % 4000 == 0 {
            eprintln!("[convert-v4] {ti}/{total_tasks} tensors written ({raw_copied} raw MXFP4)...");
        }
        match task {
            Task::Linear { dst, src, out: out_d, inp: in_d, eff } => {
                if eff == LinearFormat::MxFp4 {
                    if let Some((codes, scales)) = st.read_mxfp4_raw(&src, out_d, in_d)? {
                        w.write(&format!("{dst}.mxfp4"), &codes)?;
                        w.write(&format!("{dst}.e8m0"), &scales)?;
                        raw_copied += 1;
                        continue;
                    }
                }
                let data = st.read_f32_linear(&src, out_d, in_d)?;
                let lin = Linear::from_f32(&data, out_d, in_d, eff)?;
                match lin.w {
                    WeightStore::Nf4(q) => {
                        w.write(&format!("{dst}.nf4"), &q.codes)?;
                        w.write_f32(&format!("{dst}.absmax"), &q.absmax)?;
                    }
                    WeightStore::MxFp4(q) => {
                        w.write(&format!("{dst}.mxfp4"), &q.codes)?;
                        w.write(&format!("{dst}.e8m0"), &q.scales)?;
                    }
                    WeightStore::Bf16(b) => w.write_u16(&dst, &b)?,
                    WeightStore::F32(f) => w.write_f32(&dst, &f)?,
                }
            }
            Task::F32 { dst, src } => {
                let v = st.file_of(&src)?.read_f32(&src)?;
                w.write_f32(&dst, &v)?;
            }
            Task::F32Vec { dst, data } => {
                w.write_f32(&dst, &data)?;
            }
            Task::Bf16 { dst, src } => {
                let f = st.file_of(&src)?;
                let info = f.info(&src).unwrap().clone();
                if info.dtype == Dtype::BF16 {
                    let raw = f.read_bytes(&src)?;
                    w.write(&dst, &raw)?;
                } else {
                    let v = f.read_f32(&src)?;
                    w.write_u16(&dst, &to_bf16_vec(&v))?;
                }
            }
            Task::I64 { dst, src } => {
                let v = st.file_of(&src)?.read_i64(&src)?;
                w.write_i64(&dst, &v)?;
            }
        }
    }
    w.finish()?;
    if total_tasks > 1000 {
        eprintln!("[convert-v4] done: {total_tasks} tensors ({raw_copied} raw MXFP4 lossless copies)");
    }
    Ok(std::fs::metadata(out).map_err(|e| e.to_string())?.len())
}

// ----------------------------------------------------------------------------------------------- Device Linear + Scratch

pub(crate) fn read_hsfq_linear(f: &StFile, name: &str, out: usize, inp: usize) -> Result<Linear, String> {
    let nf = format!("{name}.nf4");
    if let Some(info) = f.info(&nf) {
        if info.shape != [out, inp / 2] {
            return Err(format!("hsfq {nf}: bad shape {:?}", info.shape));
        }
        let codes = f.read_bytes(&nf)?;
        let absmax = f.read_f32(&format!("{name}.absmax"))?;
        return Ok(Linear {
            out_dim: out,
            in_dim: inp,
            w: WeightStore::Nf4(Nf4Tensor {
                out_dim: out,
                in_dim: inp,
                codes,
                absmax,
            }),
            bias: None,
        });
    }
    let mx = format!("{name}.mxfp4");
    if let Some(info) = f.info(&mx) {
        if info.shape != [out, inp / 2] {
            return Err(format!("hsfq {mx}: bad shape {:?}", info.shape));
        }
        let codes = f.read_bytes(&mx)?;
        let scales = f.read_bytes(&format!("{name}.e8m0"))?;
        return Ok(Linear {
            out_dim: out,
            in_dim: inp,
            w: WeightStore::MxFp4(MxFp4Tensor {
                out_dim: out,
                in_dim: inp,
                codes,
                scales,
            }),
            bias: None,
        });
    }
    let info = f
        .info(name)
        .ok_or_else(|| format!("hsfq: missing tensor {name}"))?
        .clone();
    if info.shape != [out, inp] {
        return Err(format!("hsfq {name}: bad shape {:?}, expected [{out}, {inp}]", info.shape));
    }
    let raw = f.read_bytes(name)?;
    let w = match info.dtype {
        Dtype::BF16 => WeightStore::Bf16(bytes_to_bf16(&raw, Dtype::BF16)?),
        Dtype::F32 => WeightStore::F32(bytes_to_f32(&raw, Dtype::F32)?),
        d => return Err(format!("hsfq {name}: unexpected dtype {d:?}")),
    };
    Ok(Linear {
        out_dim: out,
        in_dim: inp,
        w,
        bias: None,
    })
}

enum DevStorage {
    Nf4 { codes: DPtr, scales: DPtr },
    MxFp4 { codes: DPtr, scales: DPtr },
    Bf16 { w: DPtr },
    F32(Vec<f32>),
}

/// Device-resident linear layer: executes NF4/MXFP4/BF16 via `Backend` and falls back to host `sgemm` for F32.
pub(crate) struct DevLinear {
    pub(crate) out_dim: usize,
    pub(crate) in_dim: usize,
    storage: DevStorage,
}

impl DevLinear {
    pub(crate) fn is_device(&self) -> bool {
        !matches!(self.storage, DevStorage::F32(_))
    }

    pub(crate) fn mxfp4_ptrs(&self) -> Option<(DPtr, DPtr)> {
        match self.storage {
            DevStorage::MxFp4 { codes, scales } => Some((codes, scales)),
            _ => None,
        }
    }

    /// Construct a non-owning MXFP4 view pointing into a contiguous packed expert buffer.
    pub(crate) fn from_mxfp4_view(codes: DPtr, scales: DPtr, out_dim: usize, in_dim: usize) -> Self {
        Self { storage: DevStorage::MxFp4 { codes, scales }, out_dim, in_dim }
    }

    pub(crate) fn upload<B: Backend>(be: &B, lin: &Linear, allocs: &mut Vec<DPtr>) -> BResult<Self> {
        let storage = match &lin.w {
            WeightStore::Nf4(q) if q.out_dim % NF4_BLOCK == 0 && q.in_dim % NF4_BLOCK == 0 => {
                let codes = be.alloc(q.codes.len())?;
                allocs.push(codes);
                be.h2d(codes, &q.codes)?;
                let scales = be.alloc(q.absmax.len() * 4)?;
                allocs.push(scales);
                upload(be, scales, &q.absmax)?;
                DevStorage::Nf4 { codes, scales }
            }
            WeightStore::MxFp4(q) if q.out_dim % MXFP4_BLOCK == 0 && q.in_dim % MXFP4_BLOCK == 0 => {
                let codes = be.alloc(q.codes.len())?;
                allocs.push(codes);
                be.h2d(codes, &q.codes)?;
                let scales = be.alloc(q.scales.len())?;
                allocs.push(scales);
                be.h2d(scales, &q.scales)?;
                DevStorage::MxFp4 { codes, scales }
            }
            WeightStore::Bf16(b) if !be.is_exact() && b.len() == lin.out_dim * lin.in_dim => {
                let w = be.alloc(b.len() * 2)?;
                allocs.push(w);
                upload(be, w, b)?;
                DevStorage::Bf16 { w }
            }
            WeightStore::Nf4(_) | WeightStore::MxFp4(_) | WeightStore::Bf16(_) | WeightStore::F32(_) => {
                DevStorage::F32(lin.to_f32())
            }
        };
        Ok(Self {
            out_dim: lin.out_dim,
            in_dim: lin.in_dim,
            storage,
        })
    }

    pub(crate) fn from_bf16_slice<B: Backend>(be: &B, b: &[u16], out: usize, inp: usize, allocs: &mut Vec<DPtr>) -> BResult<Self> {
        let storage = if !be.is_exact() && b.len() == out * inp {
            let w = be.alloc(b.len() * 2)?;
            allocs.push(w);
            upload(be, w, b)?;
            DevStorage::Bf16 { w }
        } else {
            let f: Vec<f32> = b.iter().map(|&u| f32::from_bits((u as u32) << 16)).collect();
            DevStorage::F32(f)
        };
        Ok(Self { out_dim: out, in_dim: inp, storage })
    }

    pub(crate) fn from_f32<B: Backend>(
        be: &B,
        w: &[f32],
        out: usize,
        inp: usize,
        fmt: LinearFormat,
        allocs: &mut Vec<DPtr>,
    ) -> BResult<Self> {
        let lin = quantize_deepseek_linear(w, out, inp, fmt)?;
        Self::upload(be, &lin, allocs)
    }

    pub(crate) fn from_f32_dense<B: Backend>(be: &B, w: &[f32], out: usize, inp: usize, prefer_bf16: bool, allocs: &mut Vec<DPtr>) -> BResult<Self> {
        if prefer_bf16 && !be.is_exact() && w.len() == out * inp {
            let b: Vec<u16> = w.iter().map(|&v| f32_to_bf16(v)).collect();
            Self::from_bf16_slice(be, &b, out, inp, allocs)
        } else {
            Ok(Self { out_dim: out, in_dim: inp, storage: DevStorage::F32(w[..out * inp].to_vec()) })
        }
    }

    pub(crate) fn forward_dev<B: Backend>(&self, be: &B, bf16_sc: DPtr, dx: DPtr, dy: DPtr, m: usize) -> BResult {
        match &self.storage {
            DevStorage::Nf4 { codes, scales } => be.nf4_fwd(dx, *codes, *scales, dy, m, self.in_dim, self.out_dim, false),
            DevStorage::MxFp4 { codes, scales } => be.mxfp4_fwd(dx, *codes, *scales, dy, m, self.in_dim, self.out_dim, false),
            DevStorage::Bf16 { w } => be.lm_logits(dx, *w, dy, bf16_sc, m, self.in_dim, self.out_dim),
            DevStorage::F32(w) => {
                let x: Vec<f32> = download(be, dx, m * self.in_dim)?;
                let mut y = vec![0.0f32; m * self.out_dim];
                sgemm(false, true, m, self.out_dim, self.in_dim, 1.0, &x, w, 0.0, &mut y);
                upload(be, dy, &y)
            }
        }
    }

    pub(crate) fn backward_dx_dev<B: Backend>(&self, be: &B, bf16_sc: DPtr, d_dy: DPtr, d_dx: DPtr, m: usize, acc: bool) -> BResult {
        match &self.storage {
            DevStorage::Nf4 { codes, scales } => be.nf4_bwd(d_dy, *codes, *scales, d_dx, m, self.in_dim, self.out_dim, acc),
            DevStorage::MxFp4 { codes, scales } => be.mxfp4_bwd(d_dy, *codes, *scales, d_dx, m, self.in_dim, self.out_dim, acc),
            DevStorage::Bf16 { w } => be.lm_dx(d_dy, *w, d_dx, bf16_sc, m, self.in_dim, self.out_dim, acc),
            DevStorage::F32(w) => {
                let dy_h: Vec<f32> = download(be, d_dy, m * self.out_dim)?;
                let mut dx_h = if acc {
                    download(be, d_dx, m * self.in_dim)?
                } else {
                    vec![0.0f32; m * self.in_dim]
                };
                sgemm(false, false, m, self.in_dim, self.out_dim, 1.0, &dy_h, w, if acc { 1.0 } else { 0.0 }, &mut dx_h);
                upload(be, d_dx, &dx_h)
            }
        }
    }

    pub(crate) fn forward<B: Backend>(&self, be: &B, scratch: &mut DevScratch, x: &[f32], m: usize) -> BResult<Vec<f32>> {
        if m == 0 {
            return Ok(Vec::new());
        }
        match &self.storage {
            DevStorage::Nf4 { codes, scales } => {
                let (dx, dy) = scratch.ensure(be, m * self.in_dim * 4, m * self.out_dim * 4)?;
                upload(be, dx, &x[..m * self.in_dim])?;
                be.nf4_fwd(dx, *codes, *scales, dy, m, self.in_dim, self.out_dim, false)?;
                download(be, dy, m * self.out_dim)
            }
            DevStorage::MxFp4 { codes, scales } => {
                let (dx, dy) = scratch.ensure(be, m * self.in_dim * 4, m * self.out_dim * 4)?;
                upload(be, dx, &x[..m * self.in_dim])?;
                be.mxfp4_fwd(dx, *codes, *scales, dy, m, self.in_dim, self.out_dim, false)?;
                download(be, dy, m * self.out_dim)
            }
            DevStorage::Bf16 { w } => {
                let (dx, dy) = scratch.ensure(be, m * self.in_dim * 4, m * self.out_dim * 4)?;
                let bf16_sc = scratch.ensure_bf16(be, m * self.in_dim.max(self.out_dim) * 2)?;
                upload(be, dx, &x[..m * self.in_dim])?;
                be.lm_logits(dx, *w, dy, bf16_sc, m, self.in_dim, self.out_dim)?;
                download(be, dy, m * self.out_dim)
            }
            DevStorage::F32(w) => {
                let mut y = vec![0.0f32; m * self.out_dim];
                sgemm(false, true, m, self.out_dim, self.in_dim, 1.0, &x[..m * self.in_dim], w, 0.0, &mut y);
                Ok(y)
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn forward_lora_dev<B: Backend>(
        &self,
        be: &B,
        scratch: &mut DevScratch,
        dx: DPtr,
        dy: DPtr,
        m: usize,
        adapter: Option<&LoraAdapter>,
        scale: f32,
    ) -> BResult {
        if m == 0 {
            return Ok(());
        }
        let bf16_sc = scratch.ensure_bf16(be, m * self.in_dim.max(self.out_dim) * 2)?;
        self.forward_dev(be, bf16_sc, dx, dy, m)?;
        if let Some(ad) = adapter {
            let d_a = scratch.upload_slot(be, 60, &ad.a)?;
            let d_b = scratch.upload_slot(be, 61, &ad.b)?;
            let d_tmp = scratch.slot(be, 62, m * ad.r * 4)?;
            be.lora_fwd(dx, d_a, d_b, d_tmp, dy, m, ad.in_dim, ad.out_dim, ad.r, scale)?;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn forward_lora_dev_tmp<B: Backend>(
        &self,
        be: &B,
        scratch: &mut DevScratch,
        dx: DPtr,
        dy: DPtr,
        m: usize,
        adapter: Option<&LoraAdapter>,
        scale: f32,
    ) -> BResult<Vec<f32>> {
        if m == 0 {
            return Ok(Vec::new());
        }
        let bf16_sc = scratch.ensure_bf16(be, m * self.in_dim.max(self.out_dim) * 2)?;
        self.forward_dev(be, bf16_sc, dx, dy, m)?;
        if let Some(ad) = adapter {
            let d_a = scratch.upload_slot(be, 60, &ad.a)?;
            let d_b = scratch.upload_slot(be, 61, &ad.b)?;
            let d_tmp = scratch.slot(be, 62, m * ad.r * 4)?;
            be.lora_fwd(dx, d_a, d_b, d_tmp, dy, m, ad.in_dim, ad.out_dim, ad.r, scale)?;
            return download(be, d_tmp, m * ad.r);
        }
        Ok(Vec::new())
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn backward_lora_dev<B: Backend>(
        &self,
        be: &B,
        scratch: &mut DevScratch,
        d_x: DPtr,
        d_dy: DPtr,
        d_dx: DPtr,
        m: usize,
        tmp_host: &[f32],
        adapter: Option<&LoraAdapter>,
        grad: Option<&mut LoraAdapter>,
        scale: f32,
        acc: bool,
    ) -> BResult {
        if m == 0 {
            return Ok(());
        }
        let bf16_sc = scratch.ensure_bf16(be, m * self.in_dim.max(self.out_dim) * 2)?;
        self.backward_dx_dev(be, bf16_sc, d_dy, d_dx, m, acc)?;
        if let (Some(ad), Some(g)) = (adapter, grad) {
            let d_a = scratch.upload_slot(be, 60, &ad.a)?;
            let d_b = scratch.upload_slot(be, 61, &ad.b)?;
            let d_tmp = scratch.upload_slot(be, 62, &tmp_host[..m * ad.r])?;
            let d_dtmp = scratch.slot(be, 64, m * ad.r * 4)?;
            let d_da = scratch.upload_slot(be, 65, &g.a)?;
            let d_db = scratch.upload_slot(be, 66, &g.b)?;
            be.lora_bwd(d_x, d_a, d_b, d_tmp, d_dy, d_dtmp, d_dx, d_da, d_db, m, ad.in_dim, ad.out_dim, ad.r, scale)?;
            g.a = download(be, d_da, g.a.len())?;
            g.b = download(be, d_db, g.b.len())?;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn backward_lora_recompute_dev<B: Backend>(
        &self,
        be: &B,
        scratch: &mut DevScratch,
        d_x: DPtr,
        d_dy: DPtr,
        d_dx: DPtr,
        m: usize,
        adapter: Option<&LoraAdapter>,
        grad: Option<&mut LoraAdapter>,
        scale: f32,
        acc: bool,
    ) -> BResult {
        if m == 0 {
            return Ok(());
        }
        let bf16_sc = scratch.ensure_bf16(be, m * self.in_dim.max(self.out_dim) * 2)?;
        self.backward_dx_dev(be, bf16_sc, d_dy, d_dx, m, acc)?;
        if let (Some(ad), Some(g)) = (adapter, grad) {
            let d_a = scratch.upload_slot(be, 60, &ad.a)?;
            let d_b = scratch.upload_slot(be, 61, &ad.b)?;
            let d_tmp = scratch.slot(be, 62, m * ad.r * 4)?;
            let d_dummy = scratch.zero_slot(be, 67, m * ad.out_dim * 4)?;
            be.lora_fwd(d_x, d_a, d_b, d_tmp, d_dummy, m, ad.in_dim, ad.out_dim, ad.r, 1.0)?;
            let d_dtmp = scratch.slot(be, 64, m * ad.r * 4)?;
            let d_da = scratch.upload_slot(be, 65, &g.a)?;
            let d_db = scratch.upload_slot(be, 66, &g.b)?;
            be.lora_bwd(d_x, d_a, d_b, d_tmp, d_dy, d_dtmp, d_dx, d_da, d_db, m, ad.in_dim, ad.out_dim, ad.r, scale)?;
            g.a = download(be, d_da, g.a.len())?;
            g.b = download(be, d_db, g.b.len())?;
        }
        Ok(())
    }

    fn forward_lora<B: Backend>(
        &self,
        be: &B,
        scratch: &mut DevScratch,
        x: &[f32],
        m: usize,
        adapter: Option<&LoraAdapter>,
        scale: f32,
    ) -> BResult<Vec<f32>> {
        let mut y = self.forward(be, scratch, x, m)?;
        if let Some(ad) = adapter {
            let mut h = vec![0.0f32; m * ad.r];
            sgemm(false, true, m, ad.r, ad.in_dim, 1.0, x, &ad.a, 0.0, &mut h);
            sgemm(false, true, m, ad.out_dim, ad.r, scale, &h, &ad.b, 1.0, &mut y);
        }
        Ok(y)
    }

    pub(crate) fn backward_dx<B: Backend>(
        &self,
        be: &B,
        scratch: &mut DevScratch,
        dy: &[f32],
        m: usize,
        dx: &mut [f32],
    ) -> BResult {
        if m == 0 {
            return Ok(());
        }
        match &self.storage {
            DevStorage::Nf4 { codes, scales } => {
                let (d_dy, d_dx) = scratch.ensure(be, m * self.out_dim * 4, m * self.in_dim * 4)?;
                upload(be, d_dy, &dy[..m * self.out_dim])?;
                be.nf4_bwd(d_dy, *codes, *scales, d_dx, m, self.in_dim, self.out_dim, false)?;
                let tmp: Vec<f32> = download(be, d_dx, m * self.in_dim)?;
                for (a, b) in dx[..m * self.in_dim].iter_mut().zip(tmp.iter()) {
                    *a += b;
                }
                Ok(())
            }
            DevStorage::MxFp4 { codes, scales } => {
                let (d_dy, d_dx) = scratch.ensure(be, m * self.out_dim * 4, m * self.in_dim * 4)?;
                upload(be, d_dy, &dy[..m * self.out_dim])?;
                be.mxfp4_bwd(d_dy, *codes, *scales, d_dx, m, self.in_dim, self.out_dim, false)?;
                let tmp: Vec<f32> = download(be, d_dx, m * self.in_dim)?;
                for (a, b) in dx[..m * self.in_dim].iter_mut().zip(tmp.iter()) {
                    *a += b;
                }
                Ok(())
            }
            DevStorage::Bf16 { w } => {
                let (d_dy, d_dx) = scratch.ensure(be, m * self.out_dim * 4, m * self.in_dim * 4)?;
                let bf16_sc = scratch.ensure_bf16(be, m * self.in_dim.max(self.out_dim) * 2)?;
                upload(be, d_dy, &dy[..m * self.out_dim])?;
                be.lm_dx(d_dy, *w, d_dx, bf16_sc, m, self.in_dim, self.out_dim, false)?;
                let tmp: Vec<f32> = download(be, d_dx, m * self.in_dim)?;
                for (a, b) in dx[..m * self.in_dim].iter_mut().zip(tmp.iter()) {
                    *a += b;
                }
                Ok(())
            }
            DevStorage::F32(w) => {
                sgemm(false, false, m, self.in_dim, self.out_dim, 1.0, &dy[..m * self.out_dim], w, 1.0, &mut dx[..m * self.in_dim]);
                Ok(())
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn backward_lora<B: Backend>(
        &self,
        be: &B,
        scratch: &mut DevScratch,
        x: &[f32],
        dy: &[f32],
        m: usize,
        adapter: Option<&LoraAdapter>,
        grad: Option<&mut LoraAdapter>,
        scale: f32,
        dx: &mut [f32],
    ) -> BResult {
        self.backward_dx(be, scratch, dy, m, dx)?;
        if let (Some(ad), Some(g)) = (adapter, grad) {
            let r = ad.r;
            let mut h = vec![0.0f32; m * r];
            sgemm(false, true, m, r, ad.in_dim, 1.0, x, &ad.a, 0.0, &mut h);
            sgemm(true, false, ad.out_dim, r, m, scale, dy, &h, 1.0, &mut g.b);
            let mut dh = vec![0.0f32; m * r];
            sgemm(false, false, m, r, ad.out_dim, scale, dy, &ad.b, 0.0, &mut dh);
            sgemm(true, false, r, ad.in_dim, m, 1.0, &dh, x, 1.0, &mut g.a);
            sgemm(false, false, m, ad.in_dim, r, 1.0, &dh, &ad.a, 1.0, dx);
        }
        Ok(())
    }
}

/// GPU-resident LoRA adapter `(A, B)` pair with static device pointers for zero-H2D eager and CUDA Graph decode.
pub(crate) struct DevLoraAdapter {
    pub(crate) d_a: DPtr,
    pub(crate) d_b: DPtr,
    pub(crate) in_dim: usize,
    pub(crate) out_dim: usize,
    pub(crate) r: usize,
}

impl DevLoraAdapter {
    pub(crate) fn upload_new<B: Backend>(be: &B, ad: &LoraAdapter, allocs: &mut Vec<DPtr>) -> BResult<Self> {
        let d_a = be.alloc(ad.a.len() * 4)?;
        allocs.push(d_a);
        upload(be, d_a, &ad.a)?;
        let d_b = be.alloc(ad.b.len() * 4)?;
        allocs.push(d_b);
        upload(be, d_b, &ad.b)?;
        Ok(Self {
            d_a,
            d_b,
            in_dim: ad.in_dim,
            out_dim: ad.out_dim,
            r: ad.r,
        })
    }

    pub(crate) fn apply_dev<B: Backend>(
        &self,
        be: &B,
        dx: DPtr,
        dy: DPtr,
        d_tmp: DPtr,
        m: usize,
        scale: f32,
    ) -> BResult {
        if scale == 0.0 || self.r == 0 || m == 0 {
            return Ok(());
        }
        be.lora_fwd(dx, self.d_a, self.d_b, d_tmp, dy, m, self.in_dim, self.out_dim, self.r, scale)
    }
}

pub(crate) struct DevScratch {
    a: DPtr,
    a_cap: usize,
    b: DPtr,
    b_cap: usize,
    bf16: DPtr,
    bf16_cap: usize,
    ones_cap: usize,
    slots: Vec<(DPtr, usize)>,
    alloc_epoch: u64,
}

impl DevScratch {
    pub(crate) fn new() -> Self {
        Self { a: 0, a_cap: 0, b: 0, b_cap: 0, bf16: 0, bf16_cap: 0, ones_cap: 0, slots: Vec::new(), alloc_epoch: 0 }
    }

    pub(crate) fn alloc_epoch(&self) -> u64 {
        self.alloc_epoch
    }

    pub(crate) fn ones<B: Backend>(&mut self, be: &B, n: usize) -> BResult<DPtr> {
        if n == 0 {
            return self.slot(be, 63, 4);
        }
        if n > self.ones_cap {
            let v = vec![1.0f32; n];
            self.upload_slot(be, 63, &v)?;
            self.ones_cap = n;
        }
        Ok(self.slots[63].0)
    }

    pub(crate) fn ensure_bf16<B: Backend>(&mut self, be: &B, bytes: usize) -> BResult<DPtr> {
        if bytes > self.bf16_cap {
            if self.bf16 != 0 {
                be.free(self.bf16);
            }
            let cap = bytes.max(1024);
            self.bf16 = be.alloc(cap)?;
            self.bf16_cap = cap;
            self.alloc_epoch += 1;
        }
        Ok(self.bf16)
    }

    pub(crate) fn slot<B: Backend>(&mut self, be: &B, idx: usize, bytes: usize) -> BResult<DPtr> {
        if idx >= self.slots.len() {
            self.slots.resize(idx + 1, (0, 0));
        }
        let need = bytes.max(4);
        if need > self.slots[idx].1 {
            if self.slots[idx].0 != 0 {
                be.free(self.slots[idx].0);
            }
            let p = be.alloc(need)?;
            self.slots[idx] = (p, need);
            self.alloc_epoch += 1;
        }
        Ok(self.slots[idx].0)
    }

    pub(crate) fn upload_slot<B: Backend, T: Pod>(&mut self, be: &B, idx: usize, data: &[T]) -> BResult<DPtr> {
        let p = self.slot(be, idx, std::mem::size_of_val(data))?;
        if !data.is_empty() {
            upload(be, p, data)?;
        }
        Ok(p)
    }

    pub(crate) fn zero_slot<B: Backend>(&mut self, be: &B, idx: usize, bytes: usize) -> BResult<DPtr> {
        let p = self.slot(be, idx, bytes)?;
        if bytes > 0 {
            be.memset0(p, bytes)?;
        }
        Ok(p)
    }

    fn ensure<B: Backend>(&mut self, be: &B, a_bytes: usize, b_bytes: usize) -> BResult<(DPtr, DPtr)> {
        if a_bytes > self.a_cap {
            if self.a != 0 {
                be.free(self.a);
            }
            let cap = a_bytes.max(1024);
            self.a = be.alloc(cap)?;
            self.a_cap = cap;
        }
        if b_bytes > self.b_cap {
            if self.b != 0 {
                be.free(self.b);
            }
            let cap = b_bytes.max(1024);
            self.b = be.alloc(cap)?;
            self.b_cap = cap;
        }
        Ok((self.a, self.b))
    }

    pub(crate) fn free_all<B: Backend>(&mut self, be: &B) {
        if self.a != 0 {
            be.free(self.a);
            self.a = 0;
            self.a_cap = 0;
        }
        if self.b != 0 {
            be.free(self.b);
            self.b = 0;
            self.b_cap = 0;
        }
        if self.bf16 != 0 {
            be.free(self.bf16);
            self.bf16 = 0;
            self.bf16_cap = 0;
        }
        self.ones_cap = 0;
        for &(p, _) in &self.slots {
            if p != 0 {
                be.free(p);
            }
        }
        self.slots.clear();
    }
}

/// RAII temporary device buffer pool for dispatching fused DeepSeek kernels through `Backend`.
struct DevArena<'a, B: Backend> {
    be: &'a B,
    ptrs: Vec<DPtr>,
}

impl<'a, B: Backend> DevArena<'a, B> {
    fn new(be: &'a B) -> Self {
        Self { be, ptrs: Vec::new() }
    }
    fn alloc_typed<T: Pod>(&mut self, n: usize) -> BResult<DPtr> {
        let p = self.be.alloc((n * std::mem::size_of::<T>()).max(4))?;
        self.ptrs.push(p);
        Ok(p)
    }
    fn upload_slice<T: Pod>(&mut self, data: &[T]) -> BResult<DPtr> {
        let p = self.alloc_typed::<T>(data.len())?;
        if !data.is_empty() {
            upload(self.be, p, data)?;
        }
        Ok(p)
    }
}

impl<B: Backend> Drop for DevArena<'_, B> {
    fn drop(&mut self) {
        for p in self.ptrs.drain(..) {
            self.be.free(p);
        }
    }
}

/// Dispatch DeepSeek-V4 mHC `pre_forward` (Sinkhorn–Knopp `H_res` + `H_pre` stream collapse) via `Backend`.
#[allow(dead_code)]
fn hc_pre_forward_be<B: Backend>(
    be: &B,
    hc: &HyperConnection,
    streams: &[f32],
    n_tok: usize,
) -> BResult<(Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>)> {
    let m = hc.hc_mult;
    let h = hc.hidden_size;
    let pdim = HyperConnection::param_dim(m);
    let inv_m = 1.0 / m as f32;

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
    rmsnorm_rows(&mean_x, &ones, n_tok, h, hc.hc_eps, &mut norm_x, &mut mean_inv);

    let mut proj = vec![0.0f32; n_tok * pdim];
    sgemm(false, true, n_tok, pdim, h, 1.0, &norm_x, &hc.fn_weight, 0.0, &mut proj);

    let mut arena = DevArena::new(be);
    let d_streams = arena.upload_slice(streams)?;
    let d_proj = arena.upload_slice(&proj)?;
    let d_base = arena.upload_slice(&hc.base)?;
    let d_sub_in = arena.alloc_typed::<f32>(n_tok * h)?;
    let d_h_pre = arena.alloc_typed::<f32>(n_tok * m)?;
    let d_h_post = arena.alloc_typed::<f32>(n_tok * m)?;
    let d_h_res = arena.alloc_typed::<f32>(n_tok * m * m)?;

    be.ds_sinkhorn_mhc_fwd(
        d_streams,
        d_proj,
        d_base,
        hc.scale,
        0,
        d_sub_in,
        0,
        d_h_pre,
        d_h_post,
        d_h_res,
        n_tok,
        m,
        h,
        hc.hc_sinkhorn_iters,
        hc.hc_eps,
    )?;

    let sub_in = download::<B, f32>(be, d_sub_in, n_tok * h)?;
    let h_pre = download::<B, f32>(be, d_h_pre, n_tok * m)?;
    let h_post = download::<B, f32>(be, d_h_post, n_tok * m)?;
    let h_res = download::<B, f32>(be, d_h_res, n_tok * m * m)?;
    Ok((sub_in, h_pre, h_post, h_res))
}

/// Dispatch DeepSeek-V4 mHC `post_forward` (`H_res` stream mix + `H_post` scatter) via `Backend`.
#[allow(dead_code)]
fn hc_post_forward_be<B: Backend>(
    be: &B,
    hc: &HyperConnection,
    streams: &[f32],
    y: &[f32],
    h_post: &[f32],
    h_res: &[f32],
    n_tok: usize,
) -> BResult<Vec<f32>> {
    let m = hc.hc_mult;
    let h = hc.hidden_size;
    let mut arena = DevArena::new(be);
    let d_streams = arena.upload_slice(streams)?;
    let d_y = arena.upload_slice(y)?;
    let d_h_post = arena.upload_slice(h_post)?;
    let d_h_res = arena.upload_slice(h_res)?;
    let d_out = arena.alloc_typed::<f32>(n_tok * m * h)?;

    be.ds_sinkhorn_mhc_fwd(
        d_streams,
        0,
        0,
        hc.scale,
        d_y,
        0,
        d_out,
        0,
        d_h_post,
        d_h_res,
        n_tok,
        m,
        h,
        hc.hc_sinkhorn_iters,
        hc.hc_eps,
    )?;

    download::<B, f32>(be, d_out, n_tok * m * h)
}

/// Dispatch DeepSeek-V4 mHC backward `dsub_out` (`sum_i H_post[t, i] * dstreams[t, i]`) via `Backend`.
#[allow(dead_code)]
fn hc_post_backward_dsub_be<B: Backend>(
    be: &B,
    hc: &HyperConnection,
    dstreams: &[f32],
    h_post: &[f32],
    n_tok: usize,
) -> BResult<Vec<f32>> {
    let m = hc.hc_mult;
    let h = hc.hidden_size;
    let mut arena = DevArena::new(be);
    let d_dstreams = arena.upload_slice(dstreams)?;
    let d_h_post = arena.upload_slice(h_post)?;
    let d_dsub_out = arena.alloc_typed::<f32>(n_tok * h)?;

    be.ds_sinkhorn_mhc_bwd(
        0,
        0,
        0,
        0,
        hc.scale,
        0,
        d_dstreams,
        0,
        0,
        d_h_post,
        0,
        0,
        d_dsub_out,
        0,
        0,
        0,
        0,
        n_tok,
        m,
        h,
        hc.hc_sinkhorn_iters,
        hc.hc_eps,
    )?;

    download::<B, f32>(be, d_dsub_out, n_tok * h)
}

/// Dispatch DeepSeek-V4 mHC backward `dx_streams` (`H_pre * dsub_in + H_res^T * dstreams`) via `Backend`.
#[allow(dead_code)]
fn hc_stream_backward_dx_be<B: Backend>(
    be: &B,
    hc: &HyperConnection,
    dstreams: &[f32],
    dsub_in: &[f32],
    h_pre: &[f32],
    h_res: &[f32],
    n_tok: usize,
) -> BResult<Vec<f32>> {
    let m = hc.hc_mult;
    let h = hc.hidden_size;
    let mut arena = DevArena::new(be);
    let d_dstreams = arena.upload_slice(dstreams)?;
    let d_dsub_in = arena.upload_slice(dsub_in)?;
    let d_h_pre = arena.upload_slice(h_pre)?;
    let d_h_res = arena.upload_slice(h_res)?;
    let d_dx = arena.alloc_typed::<f32>(n_tok * m * h)?;

    be.ds_sinkhorn_mhc_bwd(
        0,
        0,
        0,
        0,
        hc.scale,
        0,
        d_dstreams,
        d_dsub_in,
        d_h_pre,
        0,
        d_h_res,
        d_dx,
        0,
        0,
        0,
        0,
        0,
        n_tok,
        m,
        h,
        hc.hc_sinkhorn_iters,
        hc.hc_eps,
    )?;

    download::<B, f32>(be, d_dx, n_tok * m * h)
}

struct DevMlp {
    gate_proj: DevLinear,
    up_proj: DevLinear,
    down_proj: DevLinear,
}

impl DevMlp {
    fn is_device(&self) -> bool {
        self.gate_proj.is_device() && self.up_proj.is_device() && self.down_proj.is_device()
    }

    /// Fully on-device SwiGLU MLP forward: `d_y = down(swiglu_clamped(gate(d_x), up(d_x), lim))`.
    #[allow(clippy::too_many_arguments)]
    fn forward_clamped_dev<B: Backend>(
        &self, be: &B, bf16_sc: DPtr, d_x: DPtr, d_g: DPtr, d_u: DPtr, d_y: DPtr, n_tok: usize, lim: f32,
    ) -> BResult {
        let im = self.gate_proj.out_dim;
        self.gate_proj.forward_dev(be, bf16_sc, d_x, d_g, n_tok)?;
        self.up_proj.forward_dev(be, bf16_sc, d_x, d_u, n_tok)?;
        be.ds_swiglu_clamped_fwd(d_g, d_u, d_g, n_tok * im, lim)?;
        self.down_proj.forward_dev(be, bf16_sc, d_g, d_y, n_tok)
    }

    /// Fully on-device SwiGLU MLP backward writing or accumulating `d_dx (+)= dL/dx`.
    #[allow(clippy::too_many_arguments)]
    fn backward_clamped_dev<B: Backend>(
        &self, be: &B, bf16_sc: DPtr, d_x: DPtr, d_dout: DPtr, d_g: DPtr, d_u: DPtr, d_dact: DPtr, d_dg: DPtr, d_du: DPtr,
        d_dx: DPtr, n_tok: usize, lim: f32, acc: bool,
    ) -> BResult {
        let im = self.gate_proj.out_dim;
        self.gate_proj.forward_dev(be, bf16_sc, d_x, d_g, n_tok)?;
        self.up_proj.forward_dev(be, bf16_sc, d_x, d_u, n_tok)?;
        self.down_proj.backward_dx_dev(be, bf16_sc, d_dout, d_dact, n_tok, false)?;
        be.ds_swiglu_clamped_bwd(d_dact, d_g, d_u, d_dg, d_du, n_tok * im, lim)?;
        self.gate_proj.backward_dx_dev(be, bf16_sc, d_dg, d_dx, n_tok, acc)?;
        self.up_proj.backward_dx_dev(be, bf16_sc, d_du, d_dx, n_tok, true)
    }

    /// Fully on-device combined forward + backward reusing `d_g` and `d_u`.
    #[allow(clippy::too_many_arguments)]
    fn forward_and_backward_clamped_dev<B: Backend>(
        &self, be: &B, bf16_sc: DPtr, d_x: DPtr, d_dout: DPtr, d_g: DPtr, d_u: DPtr, d_act: DPtr,
        d_y: DPtr, d_dg: DPtr, d_du: DPtr, d_dx: DPtr, n_tok: usize, lim: f32,
    ) -> BResult {
        let im = self.gate_proj.out_dim;
        self.gate_proj.forward_dev(be, bf16_sc, d_x, d_g, n_tok)?;
        self.up_proj.forward_dev(be, bf16_sc, d_x, d_u, n_tok)?;
        be.ds_swiglu_clamped_fwd(d_g, d_u, d_act, n_tok * im, lim)?;
        self.down_proj.forward_dev(be, bf16_sc, d_act, d_y, n_tok)?;
        self.down_proj.backward_dx_dev(be, bf16_sc, d_dout, d_act, n_tok, false)?;
        be.ds_swiglu_clamped_bwd(d_act, d_g, d_u, d_dg, d_du, n_tok * im, lim)?;
        self.gate_proj.backward_dx_dev(be, bf16_sc, d_dg, d_dx, n_tok, false)?;
        self.up_proj.backward_dx_dev(be, bf16_sc, d_du, d_dx, n_tok, true)
    }

    /// Combined forward + backward reusing `d_g` and `d_u` (avoids recomputing gate/up and re-uploading `x`).
    /// Returns `(y, dx)`.
    #[allow(clippy::too_many_arguments)]
    fn forward_and_backward_clamped<B: Backend>(
        &self, be: &B, sc: &mut DevScratch, x: &[f32], dout: &[f32], n_tok: usize, lim: f32,
    ) -> BResult<(Vec<f32>, Vec<f32>)> {
        let h = self.gate_proj.in_dim;
        if n_tok == 0 {
            return Ok((Vec::new(), Vec::new()));
        }
        if self.is_device() {
            let im = self.gate_proj.out_dim;
            let d_x = sc.upload_slot(be, 20, &x[..n_tok * h])?;
            let d_dout = sc.upload_slot(be, 21, &dout[..n_tok * h])?;
            let d_g = sc.slot(be, 22, n_tok * im * 4)?;
            let d_u = sc.slot(be, 23, n_tok * im * 4)?;
            let d_act = sc.slot(be, 24, n_tok * im * 4)?;
            let d_y = sc.slot(be, 25, n_tok * h * 4)?;
            let d_dg = sc.slot(be, 26, n_tok * im * 4)?;
            let d_du = sc.slot(be, 27, n_tok * im * 4)?;
            let d_dx = sc.slot(be, 28, n_tok * h * 4)?;
            let bf16_sc = sc.ensure_bf16(be, n_tok * h.max(im) * 2)?;
            self.gate_proj.forward_dev(be, bf16_sc, d_x, d_g, n_tok)?;
            self.up_proj.forward_dev(be, bf16_sc, d_x, d_u, n_tok)?;
            be.ds_swiglu_clamped_fwd(d_g, d_u, d_act, n_tok * im, lim)?;
            self.down_proj.forward_dev(be, bf16_sc, d_act, d_y, n_tok)?;
            self.down_proj.backward_dx_dev(be, bf16_sc, d_dout, d_act, n_tok, false)?;
            be.ds_swiglu_clamped_bwd(d_act, d_g, d_u, d_dg, d_du, n_tok * im, lim)?;
            self.gate_proj.backward_dx_dev(be, bf16_sc, d_dg, d_dx, n_tok, false)?;
            self.up_proj.backward_dx_dev(be, bf16_sc, d_du, d_dx, n_tok, true)?;
            let y: Vec<f32> = download(be, d_y, n_tok * h)?;
            let dx: Vec<f32> = download(be, d_dx, n_tok * h)?;
            return Ok((y, dx));
        }
        let y = self.forward_clamped(be, sc, x, n_tok, lim)?;
        let mut dx = vec![0.0f32; n_tok * h];
        self.backward_clamped(be, sc, x, dout, n_tok, lim, &mut dx)?;
        Ok((y, dx))
    }

    fn forward_clamped<B: Backend>(&self, be: &B, sc: &mut DevScratch, x: &[f32], n_tok: usize, lim: f32) -> BResult<Vec<f32>> {
        if n_tok == 0 {
            return Ok(Vec::new());
        }
        if self.is_device() {
            let h = self.gate_proj.in_dim;
            let im = self.gate_proj.out_dim;
            let d_x = sc.upload_slot(be, 20, &x[..n_tok * h])?;
            let d_g = sc.slot(be, 21, n_tok * im * 4)?;
            let d_u = sc.slot(be, 22, n_tok * im * 4)?;
            let d_y = sc.slot(be, 23, n_tok * h * 4)?;
            let bf16_sc = sc.ensure_bf16(be, n_tok * h.max(im) * 2)?;
            self.forward_clamped_dev(be, bf16_sc, d_x, d_g, d_u, d_y, n_tok, lim)?;
            return download(be, d_y, n_tok * h);
        }
        let mut g = self.gate_proj.forward(be, sc, x, n_tok)?;
        let u = self.up_proj.forward(be, sc, x, n_tok)?;
        if lim > 0.0 {
            for (gv, uv) in g.iter_mut().zip(u.iter()) {
                *gv = silu((*gv).min(lim)) * (*uv).clamp(-lim, lim);
            }
        } else {
            for (gv, uv) in g.iter_mut().zip(u.iter()) {
                *gv = silu(*gv) * *uv;
            }
        }
        self.down_proj.forward(be, sc, &g, n_tok)
    }

    #[allow(clippy::too_many_arguments)]
    fn backward_clamped<B: Backend>(&self, be: &B, sc: &mut DevScratch, x: &[f32], dout: &[f32], n_tok: usize, lim: f32, dx: &mut [f32]) -> BResult {
        if n_tok == 0 {
            return Ok(());
        }
        let im = self.gate_proj.out_dim;
        if self.is_device() {
            let h = self.gate_proj.in_dim;
            let d_x = sc.upload_slot(be, 20, &x[..n_tok * h])?;
            let d_dout = sc.upload_slot(be, 21, &dout[..n_tok * h])?;
            let d_g = sc.slot(be, 22, n_tok * im * 4)?;
            let d_u = sc.slot(be, 23, n_tok * im * 4)?;
            let d_dact = sc.slot(be, 24, n_tok * im * 4)?;
            let d_dg = sc.slot(be, 25, n_tok * im * 4)?;
            let d_du = sc.slot(be, 26, n_tok * im * 4)?;
            let d_dx = sc.slot(be, 27, n_tok * h * 4)?;
            let bf16_sc = sc.ensure_bf16(be, n_tok * h.max(im) * 2)?;
            self.backward_clamped_dev(be, bf16_sc, d_x, d_dout, d_g, d_u, d_dact, d_dg, d_du, d_dx, n_tok, lim, false)?;
            let tmp: Vec<f32> = download(be, d_dx, n_tok * h)?;
            for (a, b) in dx[..n_tok * h].iter_mut().zip(tmp.iter()) {
                *a += b;
            }
            return Ok(());
        }
        let g = self.gate_proj.forward(be, sc, x, n_tok)?;
        let u = self.up_proj.forward(be, sc, x, n_tok)?;
        let mut dact = vec![0.0f32; n_tok * im];
        self.down_proj.backward_dx(be, sc, dout, n_tok, &mut dact)?;
        let mut dg = vec![0.0f32; n_tok * im];
        let mut du = vec![0.0f32; n_tok * im];
        for i in 0..n_tok * im {
            let (gv, g_ok) = if lim > 0.0 { (g[i].min(lim), g[i] <= lim) } else { (g[i], true) };
            let (uv, u_ok) = if lim > 0.0 { (u[i].clamp(-lim, lim), u[i] >= -lim && u[i] <= lim) } else { (u[i], true) };
            let s = sigmoid(gv);
            let si = gv * s;
            let dsi = s * (1.0 + gv * (1.0 - s));
            du[i] = if u_ok { dact[i] * si } else { 0.0 };
            dg[i] = if g_ok { dact[i] * uv * dsi } else { 0.0 };
        }
        self.gate_proj.backward_dx(be, sc, &dg, n_tok, dx)?;
        self.up_proj.backward_dx(be, sc, &du, n_tok, dx)?;
        Ok(())
    }
}

// Minimal AdamW state for QLoRA adapters
struct AdamState {
    step: usize,
    m: Vec<f32>,
    v: Vec<f32>,
}

impl AdamState {
    fn new(n: usize) -> Self {
        Self { step: 0, m: vec![0.0; n], v: vec![0.0; n] }
    }

    fn update_slice(p: &mut [f32], g: &[f32], m: &mut [f32], v: &mut [f32], lr: f32, wd: f32, bc1: f32, bc2: f32) {
        let (b1, b2, eps) = (0.9f32, 0.999f32, 1e-8f32);
        for i in 0..p.len() {
            m[i] = b1 * m[i] + (1.0 - b1) * g[i];
            v[i] = b2 * v[i] + (1.0 - b2) * g[i] * g[i];
            let mh = m[i] / bc1;
            let vh = v[i] / bc2;
            p[i] -= lr * (mh / (vh.sqrt() + eps) + wd * p[i]);
        }
    }
}

// ----------------------------------------------------------------------------------------------- Shared DPO / GRPO / GPipe Helpers

/// Result of one Bradley-Terry DPO optimization step.
#[derive(Clone, Copy, Debug, Default)]
pub struct DeepSeekDpoStats {
    pub loss: f64,
    pub margin: f64,
    pub accuracy: f64,
    pub chosen_reward: f64,
    pub rejected_reward: f64,
}

/// One rollout sample for `grpo_step`.
/// `targets` uses `-100` to mask prompt / tool-feedback tokens.
#[derive(Clone, Copy, Debug)]
pub struct DeepSeekGrpoSample<'a> {
    pub tokens: &'a [u32],
    pub targets: &'a [i32],
    pub advantage: f32,
    pub old_logprobs: Option<&'a [f32]>,
    pub ref_logprobs: Option<&'a [f32]>,
}

/// Result of one clipped GRPO optimization step.
#[derive(Clone, Copy, Debug, Default)]
pub struct DeepSeekGrpoStats {
    pub loss: f64,
    pub kl_mean: f64,
    pub clipped: usize,
    pub tokens: usize,
}

fn log_sigmoid_f64(x: f64) -> f64 {
    if x >= 0.0 {
        -(-x).exp().ln_1p()
    } else {
        x - x.exp().ln_1p()
    }
}

fn sigmoid_f64(x: f64) -> f64 {
    if x >= 0.0 {
        1.0 / (1.0 + (-x).exp())
    } else {
        let e = x.exp();
        e / (1.0 + e)
    }
}

/// Exact Bradley-Terry DPO loss + gradients w.r.t. `(pi_c, pi_r)` (with optional cDPO label smoothing).
pub(crate) fn dpo_pair_loss(
    pi_c: f64,
    pi_r: f64,
    ref_c: f64,
    ref_r: f64,
    beta: f64,
    label_smoothing: f64,
) -> (f64, f64, f64) {
    let z = beta * ((pi_c - ref_c) - (pi_r - ref_r));
    let eps = label_smoothing;
    let loss = -(1.0 - eps) * log_sigmoid_f64(z) - eps * log_sigmoid_f64(-z);
    let dz = -(1.0 - eps) * sigmoid_f64(-z) + eps * sigmoid_f64(z);
    (loss, beta * dz, -beta * dz)
}

/// Schulman's unbiased k3 KL estimator `exp(ref - logp) - (ref - logp) - 1` and its derivative w.r.t. `logp`.
fn kl_k3_f64(logp: f64, ref_logp: f64) -> (f64, f64) {
    let d = (ref_logp - logp).clamp(-30.0, 30.0);
    let e = d.exp();
    (e - d - 1.0, 1.0 - e)
}

/// Clipped PPO/GRPO per-token surrogate objective and derivative w.r.t. `logp`.
fn clipped_surrogate_f64(
    logp: f64,
    old_logp: f64,
    adv: f64,
    eps_lo: f64,
    eps_hi: f64,
) -> (f64, f64, bool) {
    let rho = (logp - old_logp).clamp(-30.0, 30.0).exp();
    let unclipped = rho * adv;
    let rc = rho.clamp(1.0 - eps_lo, 1.0 + eps_hi);
    let clipped = rc * adv;
    if clipped < unclipped {
        (clipped, 0.0, true)
    } else {
        (unclipped, unclipped, false)
    }
}

/// Compute per-token log-probabilities for `targets` (returns `0.0` at ignored `-100` positions).
pub(crate) fn logprobs_from_logits(logits: &[f32], targets: &[i32], vocab: usize) -> Vec<f32> {
    let n = targets.len();
    let mut out = vec![0.0f32; n];
    for t in 0..n {
        let tg = targets[t];
        if tg < 0 || (tg as usize) >= vocab {
            continue;
        }
        let row = &logits[t * vocab..(t + 1) * vocab];
        let mx = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let mut sum_e = 0.0f64;
        for &x in row {
            sum_e += ((x - mx) as f64).exp();
        }
        let lse = mx as f64 + sum_e.ln();
        out[t] = (row[tg as usize] as f64 - lse) as f32;
    }
    out
}

/// Backpropagate per-token `dloss/dlogp` to `dloss/dlogits` (`[n_tok, vocab]`).
/// Ignored targets (`-100`) or zero `dlogp` produce zero rows.
/// Group active GRPO sample indices that share identical `(tokens, targets)` so each unique
/// rollout sequence runs only one forward and backward pass (since `dlogits_from_dlogp` and
/// backward are linear in `dlogp`).
fn group_grpo_sample_indices(samples: &[DeepSeekGrpoSample<'_>], beta: f64) -> Vec<Vec<usize>> {
    let mut by_key: std::collections::HashMap<(&[u32], &[i32]), usize> = std::collections::HashMap::new();
    let mut groups: Vec<Vec<usize>> = Vec::new();
    for (idx, s) in samples.iter().enumerate() {
        if !s.targets.iter().any(|&t| t != -100 && t >= 0) {
            continue;
        }
        if beta == 0.0 && s.advantage == 0.0 {
            continue;
        }
        let key = (s.tokens, s.targets);
        if let Some(&gi) = by_key.get(&key) {
            groups[gi].push(idx);
        } else {
            let gi = groups.len();
            by_key.insert(key, gi);
            groups.push(vec![idx]);
        }
    }
    groups
}

pub(crate) fn dlogits_from_dlogp(logits: &[f32], targets: &[i32], dlogp: &[f32], vocab: usize) -> Vec<f32> {
    let n = targets.len();
    let mut dlogits = vec![0.0f32; n * vocab];
    for t in 0..n {
        let tg = targets[t];
        let g = dlogp[t];
        if tg < 0 || (tg as usize) >= vocab || g == 0.0 {
            continue;
        }
        let row = &logits[t * vocab..(t + 1) * vocab];
        let dst = &mut dlogits[t * vocab..(t + 1) * vocab];
        let mx = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let mut sum_e = 0.0f64;
        for &x in row {
            sum_e += ((x - mx) as f64).exp();
        }
        let inv_sum = 1.0 / sum_e;
        let gf = g as f64;
        for j in 0..vocab {
            let p = ((row[j] - mx) as f64).exp() * inv_sum;
            let ind = if j == tg as usize { 1.0 } else { 0.0 };
            dst[j] = (gf * (ind - p)) as f32;
        }
    }
    dlogits
}

/// Compute masked GRPO loss, KL sum, clip count, token count, and per-token `dloss/dlogp` for one sequence.
#[allow(clippy::too_many_arguments)]
fn grpo_sample_loss(
    targets: &[i32],
    adv: f32,
    logp: &[f32],
    old_logp: &[f32],
    ref_logp: &[f32],
    eps_lo: f64,
    eps_hi: f64,
    beta: f64,
    token_norm: bool,
    denom: f64,
) -> (f64, f64, usize, usize, Vec<f32>) {
    let n = targets.len().min(logp.len());
    let mut dlogp = vec![0.0f32; n];
    let n_valid = targets[..n].iter().filter(|&&t| t != -100 && t >= 0).count();
    if n_valid == 0 {
        return (0.0, 0.0, 0, 0, dlogp);
    }
    let w = if token_norm { 1.0 } else { 1.0 / n_valid as f64 } / denom;
    let mut loss = 0.0f64;
    let mut kl_sum = 0.0f64;
    let mut clipped = 0usize;
    for t in 0..n {
        if targets[t] == -100 || targets[t] < 0 {
            continue;
        }
        let (obj, dobj, is_clip) =
            clipped_surrogate_f64(logp[t] as f64, old_logp[t] as f64, adv as f64, eps_lo, eps_hi);
        let (mut k, mut dk) = (0.0, 0.0);
        if beta != 0.0 && t < ref_logp.len() {
            (k, dk) = kl_k3_f64(logp[t] as f64, ref_logp[t] as f64);
        }
        loss -= w * (obj - beta * k);
        dlogp[t] = (-w * (dobj - beta * dk)) as f32;
        kl_sum += k;
        clipped += usize::from(is_clip);
    }
    (loss, kl_sum, clipped, n_valid, dlogp)
}

/// Auto-balance `num_layers` evenly across `num_stages` GPipe stages.
pub fn balanced_layer_split(num_layers: usize, num_stages: usize) -> Result<Vec<Range<usize>>, String> {
    if num_stages == 0 {
        return Err("gpipe: need at least 1 backend stage".into());
    }
    let base = num_layers / num_stages;
    let rem = num_layers % num_stages;
    let mut ranges = Vec::with_capacity(num_stages);
    let mut start = 0usize;
    for i in 0..num_stages {
        let count = base + usize::from(i < rem);
        ranges.push(start..start + count);
        start += count;
    }
    Ok(ranges)
}

pub(crate) fn ranges_from_split(
    num_layers: usize,
    num_stages: usize,
    split: Option<&[usize]>,
) -> Result<Vec<Range<usize>>, String> {
    match split {
        None => balanced_layer_split(num_layers, num_stages),
        Some(counts) => {
            if counts.len() != num_stages {
                return Err(format!(
                    "gpipe: --split has {} entries but {} devices were provided",
                    counts.len(),
                    num_stages
                ));
            }
            let sum: usize = counts.iter().sum();
            if sum != num_layers {
                return Err(format!(
                    "gpipe: --split sums to {sum} layers, expected {num_layers}"
                ));
            }
            let mut ranges = Vec::with_capacity(num_stages);
            let mut start = 0usize;
            for &c in counts {
                ranges.push(start..start + c);
                start += c;
            }
            Ok(ranges)
        }
    }
}

fn v3_lora_layers_numel(layers: &[MlaLoraLayer]) -> usize {
    let mut n = 0;
    for l in layers {
        for ad in [&l.q_a, &l.q_b, &l.q_proj, &l.kv_a, &l.kv_b, &l.o_proj]
            .into_iter()
            .flatten()
        {
            n += ad.a.len() + ad.b.len();
        }
    }
    n
}

fn v3_lora_layers_zeros_like(layers: &[MlaLoraLayer]) -> Vec<MlaLoraLayer> {
    let z = |opt: &Option<LoraAdapter>| opt.as_ref().map(|a| LoraAdapter::zeros(a.r, a.in_dim, a.out_dim));
    layers
        .iter()
        .map(|l| MlaLoraLayer {
            q_a: z(&l.q_a),
            q_b: z(&l.q_b),
            q_proj: z(&l.q_proj),
            kv_a: z(&l.kv_a),
            kv_b: z(&l.kv_b),
            o_proj: z(&l.o_proj),
        })
        .collect()
}

fn v3_adam_update_layers(
    layers: &mut [MlaLoraLayer],
    grads: &[MlaLoraLayer],
    adam: &mut AdamState,
    lr: f32,
    weight_decay: f32,
) {
    adam.step += 1;
    let bc1 = 1.0 - 0.9f32.powi(adam.step as i32);
    let bc2 = 1.0 - 0.999f32.powi(adam.step as i32);
    let mut off = 0usize;
    for (lp, lg) in layers.iter_mut().zip(grads.iter()) {
        let pairs = [
            (&mut lp.q_a, &lg.q_a),
            (&mut lp.q_b, &lg.q_b),
            (&mut lp.q_proj, &lg.q_proj),
            (&mut lp.kv_a, &lg.kv_a),
            (&mut lp.kv_b, &lg.kv_b),
            (&mut lp.o_proj, &lg.o_proj),
        ];
        for (ap, ag) in pairs {
            if let (Some(p), Some(g)) = (ap.as_mut(), ag.as_ref()) {
                let na = p.a.len();
                AdamState::update_slice(
                    &mut p.a,
                    &g.a,
                    &mut adam.m[off..off + na],
                    &mut adam.v[off..off + na],
                    lr,
                    weight_decay,
                    bc1,
                    bc2,
                );
                off += na;
                let nb = p.b.len();
                AdamState::update_slice(
                    &mut p.b,
                    &g.b,
                    &mut adam.m[off..off + nb],
                    &mut adam.v[off..off + nb],
                    lr,
                    weight_decay,
                    bc1,
                    bc2,
                );
                off += nb;
            }
        }
    }
}

fn save_v3_lora_file(
    path: &Path,
    cfg: &DeepSeekV3Config,
    r: usize,
    alpha: f32,
    layers: &[MlaLoraLayer],
) -> Result<(), String> {
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent).map_err(|e| format!("{}: {e}", parent.display()))?;
        }
    }
    let mut plan: Vec<(String, Dtype, Vec<usize>)> = Vec::new();
    let mut data: Vec<(String, Vec<f32>)> = Vec::new();
    for (li, l) in layers.iter().enumerate() {
        let p = format!("model.layers.{li}.self_attn");
        for (sub, opt) in [
            ("q_a_proj", &l.q_a),
            ("q_b_proj", &l.q_b),
            ("q_proj", &l.q_proj),
            ("kv_a_proj_with_mqa", &l.kv_a),
            ("kv_b_proj", &l.kv_b),
            ("o_proj", &l.o_proj),
        ] {
            if let Some(ad) = opt {
                let na = format!("{p}.{sub}.lora_A.weight");
                let nb = format!("{p}.{sub}.lora_B.weight");
                plan.push((na.clone(), Dtype::F32, vec![ad.r, ad.in_dim]));
                plan.push((nb.clone(), Dtype::F32, vec![ad.out_dim, ad.r]));
                data.push((na, ad.a.clone()));
                data.push((nb, ad.b.clone()));
            }
        }
    }
    let mut meta = BTreeMap::new();
    meta.insert("format".into(), "helium-deepseek-v3-lora".into());
    meta.insert("model_type".into(), cfg.model_type.clone());
    meta.insert("r".into(), r.to_string());
    meta.insert("alpha".into(), format!("{alpha}"));
    meta.insert("num_hidden_layers".into(), cfg.num_hidden_layers.to_string());
    let mut w = StWriter::create(path, plan, &meta)?;
    for (name, vals) in &data {
        w.write_f32(name, vals)?;
    }
    w.finish()?;
    Ok(())
}

fn load_v3_lora_file(path: &Path, cfg: &DeepSeekV3Config) -> Result<DeepSeekLoraSet, String> {
    let resolved = resolve_lora_safetensors_path(path);
    let f = StFile::open(&resolved)?;
    let r: usize = f
        .metadata
        .get("r")
        .ok_or("lora: missing metadata 'r'")?
        .parse()
        .map_err(|_| "lora: bad 'r'")?;
    let alpha: f32 = f
        .metadata
        .get("alpha")
        .ok_or("lora: missing metadata 'alpha'")?
        .parse()
        .map_err(|_| "lora: bad 'alpha'")?;
    let mut rng = Rng::new(0);
    let mut set = DeepSeekLoraSet::init(cfg, r, alpha, &mut rng);
    for (li, l) in set.layers.iter_mut().enumerate() {
        let p = format!("model.layers.{li}.self_attn");
        for (sub, opt) in [
            ("q_a_proj", &mut l.q_a),
            ("q_b_proj", &mut l.q_b),
            ("q_proj", &mut l.q_proj),
            ("kv_a_proj_with_mqa", &mut l.kv_a),
            ("kv_b_proj", &mut l.kv_b),
            ("o_proj", &mut l.o_proj),
        ] {
            if let Some(ad) = opt.as_mut() {
                let na = format!("{p}.{sub}.lora_A.weight");
                let nb = format!("{p}.{sub}.lora_B.weight");
                ad.a = f.read_f32(&na)?;
                ad.b = f.read_f32(&nb)?;
            }
        }
    }
    Ok(set)
}

fn v4_lora_layers_numel(layers: &[CsaLoraLayer]) -> usize {
    let mut n = 0;
    for l in layers {
        for ad in [&l.q_a, &l.q_b, &l.kv_a, &l.o_b].into_iter().flatten() {
            n += ad.a.len() + ad.b.len();
        }
    }
    n
}

fn v4_lora_layers_zeros_like(layers: &[CsaLoraLayer]) -> Vec<CsaLoraLayer> {
    let z = |opt: &Option<LoraAdapter>| opt.as_ref().map(|a| LoraAdapter::zeros(a.r, a.in_dim, a.out_dim));
    layers
        .iter()
        .map(|l| CsaLoraLayer {
            q_a: z(&l.q_a),
            q_b: z(&l.q_b),
            kv_a: z(&l.kv_a),
            o_b: z(&l.o_b),
        })
        .collect()
}

fn v4_adam_update_layers(
    layers: &mut [CsaLoraLayer],
    grads: &[CsaLoraLayer],
    adam: &mut AdamState,
    lr: f32,
    weight_decay: f32,
) {
    adam.step += 1;
    let bc1 = 1.0 - 0.9f32.powi(adam.step as i32);
    let bc2 = 1.0 - 0.999f32.powi(adam.step as i32);
    let mut off = 0usize;
    for (lp, lg) in layers.iter_mut().zip(grads.iter()) {
        for (ap, ag) in [
            (&mut lp.q_a, &lg.q_a),
            (&mut lp.q_b, &lg.q_b),
            (&mut lp.kv_a, &lg.kv_a),
            (&mut lp.o_b, &lg.o_b),
        ] {
            if let (Some(p), Some(g)) = (ap.as_mut(), ag.as_ref()) {
                let na = p.a.len();
                AdamState::update_slice(
                    &mut p.a,
                    &g.a,
                    &mut adam.m[off..off + na],
                    &mut adam.v[off..off + na],
                    lr,
                    weight_decay,
                    bc1,
                    bc2,
                );
                off += na;
                let nb = p.b.len();
                AdamState::update_slice(
                    &mut p.b,
                    &g.b,
                    &mut adam.m[off..off + nb],
                    &mut adam.v[off..off + nb],
                    lr,
                    weight_decay,
                    bc1,
                    bc2,
                );
                off += nb;
            }
        }
    }
}

fn save_v4_lora_file(
    path: &Path,
    cfg: &DeepSeekV4Config,
    r: usize,
    alpha: f32,
    layers: &[CsaLoraLayer],
) -> Result<(), String> {
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent).map_err(|e| format!("{}: {e}", parent.display()))?;
        }
    }
    let mut plan: Vec<(String, Dtype, Vec<usize>)> = Vec::new();
    let mut data: Vec<(String, Vec<f32>)> = Vec::new();
    for (li, l) in layers.iter().enumerate() {
        let p = format!("model.layers.{li}.self_attn");
        for (sub, opt) in [
            ("q_a_proj", &l.q_a),
            ("q_b_proj", &l.q_b),
            ("kv_a_proj", &l.kv_a),
            ("o_b_proj", &l.o_b),
        ] {
            if let Some(ad) = opt {
                let na = format!("{p}.{sub}.lora_A.weight");
                let nb = format!("{p}.{sub}.lora_B.weight");
                plan.push((na.clone(), Dtype::F32, vec![ad.r, ad.in_dim]));
                plan.push((nb.clone(), Dtype::F32, vec![ad.out_dim, ad.r]));
                data.push((na, ad.a.clone()));
                data.push((nb, ad.b.clone()));
            }
        }
    }
    let mut meta = BTreeMap::new();
    meta.insert("format".into(), "helium-deepseek-v4-lora".into());
    meta.insert("model_type".into(), cfg.model_type.clone());
    meta.insert("r".into(), r.to_string());
    meta.insert("alpha".into(), format!("{alpha}"));
    meta.insert("num_hidden_layers".into(), cfg.num_hidden_layers.to_string());
    let mut w = StWriter::create(path, plan, &meta)?;
    for (name, vals) in &data {
        w.write_f32(name, vals)?;
    }
    w.finish()?;
    Ok(())
}

fn load_v4_lora_file(path: &Path, cfg: &DeepSeekV4Config) -> Result<DeepSeekV4Lora, String> {
    let resolved = resolve_lora_safetensors_path(path);
    let f = StFile::open(&resolved)?;
    let r: usize = f
        .metadata
        .get("r")
        .ok_or("lora: missing metadata 'r'")?
        .parse()
        .map_err(|_| "lora: bad 'r'")?;
    let alpha: f32 = f
        .metadata
        .get("alpha")
        .ok_or("lora: missing metadata 'alpha'")?
        .parse()
        .map_err(|_| "lora: bad 'alpha'")?;
    let mut rng = Rng::new(0);
    let mut set = DeepSeekV4Lora::init(cfg, r, alpha, &mut rng);
    for (li, l) in set.layers.iter_mut().enumerate() {
        let p = format!("model.layers.{li}.self_attn");
        for (sub, opt) in [
            ("q_a_proj", &mut l.q_a),
            ("q_b_proj", &mut l.q_b),
            ("kv_a_proj", &mut l.kv_a),
            ("o_b_proj", &mut l.o_b),
        ] {
            if let Some(ad) = opt.as_mut() {
                let na = format!("{p}.{sub}.lora_A.weight");
                let nb = format!("{p}.{sub}.lora_B.weight");
                ad.a = f.read_f32(&na)?;
                ad.b = f.read_f32(&nb)?;
            }
        }
    }
    Ok(set)
}

// ----------------------------------------------------------------------------------------------- DeepSeek-V3 Backend Runner

