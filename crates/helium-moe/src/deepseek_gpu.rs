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
    MlaKvCache, MlaQProj, RouteResult, ScoringFunc,
};
use crate::deepseek_v4::{
    rope_inv_freq_yarn, sigmoid, silu, sinkhorn_knopp, sqrtsoftplus, sqrtsoftplus_grad,
    CsaKvCache, DeepSeekV4Config, DeepSeekV4Lora, DeepSeekV4Model, HyperConnection, V4ScoringFunc,
};
use crate::gpu::backend::{download, upload, Backend, BResult, DPtr};
use crate::lora::LoraAdapter;
use crate::model::{cross_entropy, rmsnorm_rows, rmsnorm_rows_bwd, rope_apply, rope_apply_bwd};
use crate::mxfp4::{MxFp4Tensor, MXFP4_BLOCK};
use crate::nf4::{Nf4Tensor, NF4_BLOCK};
use crate::st::{bytes_to_bf16, bytes_to_f32, f32_to_bf16, Dtype, StFile, StWriter};
use crate::weights::{Linear, LinearFormat, WeightStore};
use helium_core::{Rng, SamplerConfig};
use helium_kernels::sgemm;
use std::cmp::Ordering;
use std::collections::BTreeMap;
use std::path::Path;

pub const HSFQ_DEEPSEEK_V3_FORMAT: &str = "helium-deepseek-v3-hsfq";
pub const HSFQ_DEEPSEEK_V4_FORMAT: &str = "helium-deepseek-v4-hsfq";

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

enum HsfqEntry {
    Linear(String, Linear),
    F32(String, Vec<usize>, Vec<f32>),
    Bf16(String, Vec<usize>, Vec<u16>),
    I64(String, Vec<usize>, Vec<i64>),
}

fn write_hsfq_entries(
    out: &Path,
    entries: &[HsfqEntry],
    meta: &BTreeMap<String, String>,
) -> Result<u64, String> {
    let mut plan: Vec<(String, Dtype, Vec<usize>)> = Vec::new();
    for e in entries {
        match e {
            HsfqEntry::Linear(name, l) => match &l.w {
                WeightStore::Nf4(_) => {
                    plan.push((format!("{name}.nf4"), Dtype::U8, vec![l.out_dim, l.in_dim / 2]));
                    plan.push((
                        format!("{name}.absmax"),
                        Dtype::F32,
                        vec![l.out_dim, l.in_dim / NF4_BLOCK],
                    ));
                }
                WeightStore::MxFp4(_) => {
                    plan.push((format!("{name}.mxfp4"), Dtype::U8, vec![l.out_dim, l.in_dim / 2]));
                    plan.push((
                        format!("{name}.e8m0"),
                        Dtype::U8,
                        vec![l.out_dim, l.in_dim / MXFP4_BLOCK],
                    ));
                }
                WeightStore::Bf16(_) => plan.push((name.clone(), Dtype::BF16, vec![l.out_dim, l.in_dim])),
                WeightStore::F32(_) => plan.push((name.clone(), Dtype::F32, vec![l.out_dim, l.in_dim])),
            },
            HsfqEntry::F32(name, shape, _) => plan.push((name.clone(), Dtype::F32, shape.clone())),
            HsfqEntry::Bf16(name, shape, _) => plan.push((name.clone(), Dtype::BF16, shape.clone())),
            HsfqEntry::I64(name, shape, _) => plan.push((name.clone(), Dtype::I64, shape.clone())),
        }
    }
    let mut w = StWriter::create(out, plan, meta)?;
    for e in entries {
        match e {
            HsfqEntry::Linear(name, l) => match &l.w {
                WeightStore::Nf4(q) => {
                    w.write(&format!("{name}.nf4"), &q.codes)?;
                    w.write_f32(&format!("{name}.absmax"), &q.absmax)?;
                }
                WeightStore::MxFp4(q) => {
                    w.write(&format!("{name}.mxfp4"), &q.codes)?;
                    w.write(&format!("{name}.e8m0"), &q.scales)?;
                }
                WeightStore::Bf16(b) => w.write_u16(name, b)?,
                WeightStore::F32(f) => w.write_f32(name, f)?,
            },
            HsfqEntry::F32(name, _, v) => w.write_f32(name, v)?,
            HsfqEntry::Bf16(name, _, v) => w.write_u16(name, v)?,
            HsfqEntry::I64(name, _, v) => w.write_i64(name, v)?,
        }
    }
    w.finish()?;
    Ok(std::fs::metadata(out).map_err(|e| e.to_string())?.len())
}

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

/// Convert a HuggingFace DeepSeek-V3 / V2 checkpoint directory to a quantized `.hsfq` file (NF4 or MXFP4).
pub fn convert_deepseek_v3_to_hsfq(src_dir: &Path, out: &Path, fmt: LinearFormat) -> Result<u64, String> {
    let model = DeepSeekV3Model::load_hf_dir(src_dir)?;
    let cfg = &model.cfg;
    let h = cfg.hidden_size;
    let nh = cfg.num_attention_heads;
    let qk_d = cfg.qk_head_dim();
    let kv_a_out = cfg.kv_lora_rank + cfg.qk_rope_head_dim;
    let kv_b_out = nh * (cfg.qk_nope_head_dim + cfg.v_head_dim);
    let o_in = nh * cfg.v_head_dim;

    let mut entries = Vec::new();
    entries.push(HsfqEntry::Bf16(
        "model.embed_tokens.weight".into(),
        vec![cfg.vocab_size, h],
        to_bf16_vec(&model.embed_tokens),
    ));

    for (li, layer) in model.layers.iter().enumerate() {
        let p = format!("model.layers.{li}");
        entries.push(HsfqEntry::F32(
            format!("{p}.input_layernorm.weight"),
            vec![h],
            layer.input_layernorm.clone(),
        ));
        match &layer.self_attn.q_path {
            MlaQProj::Lora {
                q_a_proj,
                q_a_layernorm,
                q_b_proj,
                q_lora_rank,
            } => {
                entries.push(HsfqEntry::Linear(
                    format!("{p}.self_attn.q_a_proj.weight"),
                    Linear::from_f32(q_a_proj, *q_lora_rank, h, fmt)?,
                ));
                entries.push(HsfqEntry::F32(
                    format!("{p}.self_attn.q_a_layernorm.weight"),
                    vec![*q_lora_rank],
                    q_a_layernorm.clone(),
                ));
                entries.push(HsfqEntry::Linear(
                    format!("{p}.self_attn.q_b_proj.weight"),
                    Linear::from_f32(q_b_proj, nh * qk_d, *q_lora_rank, fmt)?,
                ));
            }
            MlaQProj::Direct { q_proj } => {
                entries.push(HsfqEntry::Linear(
                    format!("{p}.self_attn.q_proj.weight"),
                    Linear::from_f32(q_proj, nh * qk_d, h, fmt)?,
                ));
            }
        }
        entries.push(HsfqEntry::Linear(
            format!("{p}.self_attn.kv_a_proj_with_mqa.weight"),
            Linear::from_f32(&layer.self_attn.kv_a_proj_with_mqa, kv_a_out, h, fmt)?,
        ));
        entries.push(HsfqEntry::F32(
            format!("{p}.self_attn.kv_a_layernorm.weight"),
            vec![cfg.kv_lora_rank],
            layer.self_attn.kv_a_layernorm.clone(),
        ));
        entries.push(HsfqEntry::Linear(
            format!("{p}.self_attn.kv_b_proj.weight"),
            Linear::from_f32(&layer.self_attn.kv_b_proj, kv_b_out, cfg.kv_lora_rank, fmt)?,
        ));
        entries.push(HsfqEntry::Linear(
            format!("{p}.self_attn.o_proj.weight"),
            Linear::from_f32(&layer.self_attn.o_proj, h, o_in, fmt)?,
        ));
        entries.push(HsfqEntry::F32(
            format!("{p}.post_attention_layernorm.weight"),
            vec![h],
            layer.post_attention_layernorm.clone(),
        ));

        match &layer.ffn {
            DeepSeekFfn::Dense(mlp) => {
                let im = mlp.intermediate_size;
                entries.push(HsfqEntry::Linear(
                    format!("{p}.mlp.gate_proj.weight"),
                    Linear::from_f32(&mlp.gate_proj, im, h, fmt)?,
                ));
                entries.push(HsfqEntry::Linear(
                    format!("{p}.mlp.up_proj.weight"),
                    Linear::from_f32(&mlp.up_proj, im, h, fmt)?,
                ));
                entries.push(HsfqEntry::Linear(
                    format!("{p}.mlp.down_proj.weight"),
                    Linear::from_f32(&mlp.down_proj, h, im, fmt)?,
                ));
            }
            DeepSeekFfn::Moe(moe) => {
                entries.push(HsfqEntry::Bf16(
                    format!("{p}.mlp.gate.weight"),
                    vec![moe.n_routed_experts, h],
                    to_bf16_vec(&moe.gate_weight),
                ));
                if let Some(ref b) = moe.e_score_correction_bias {
                    entries.push(HsfqEntry::F32(
                        format!("{p}.mlp.gate.e_score_correction_bias"),
                        vec![moe.n_routed_experts],
                        b.clone(),
                    ));
                }
                if let Some(ref sh) = moe.shared_experts {
                    let sim = sh.intermediate_size;
                    entries.push(HsfqEntry::Linear(
                        format!("{p}.mlp.shared_experts.gate_proj.weight"),
                        Linear::from_f32(&sh.gate_proj, sim, h, fmt)?,
                    ));
                    entries.push(HsfqEntry::Linear(
                        format!("{p}.mlp.shared_experts.up_proj.weight"),
                        Linear::from_f32(&sh.up_proj, sim, h, fmt)?,
                    ));
                    entries.push(HsfqEntry::Linear(
                        format!("{p}.mlp.shared_experts.down_proj.weight"),
                        Linear::from_f32(&sh.down_proj, h, sim, fmt)?,
                    ));
                }
                for (ei, ex) in moe.experts.iter().enumerate() {
                    let im = ex.intermediate_size;
                    entries.push(HsfqEntry::Linear(
                        format!("{p}.mlp.experts.{ei}.gate_proj.weight"),
                        Linear::from_f32(&ex.gate_proj, im, h, fmt)?,
                    ));
                    entries.push(HsfqEntry::Linear(
                        format!("{p}.mlp.experts.{ei}.up_proj.weight"),
                        Linear::from_f32(&ex.up_proj, im, h, fmt)?,
                    ));
                    entries.push(HsfqEntry::Linear(
                        format!("{p}.mlp.experts.{ei}.down_proj.weight"),
                        Linear::from_f32(&ex.down_proj, h, im, fmt)?,
                    ));
                }
            }
        }
    }

    entries.push(HsfqEntry::F32("model.norm.weight".into(), vec![h], model.norm.clone()));
    if !cfg.tie_word_embeddings {
        entries.push(HsfqEntry::Bf16(
            "lm_head.weight".into(),
            vec![cfg.vocab_size, h],
            to_bf16_vec(&model.lm_head),
        ));
    }

    let mut meta = BTreeMap::new();
    meta.insert("format".into(), HSFQ_DEEPSEEK_V3_FORMAT.into());
    meta.insert("version".into(), "1".into());
    meta.insert("model_type".into(), cfg.model_type.clone());
    meta.insert("linear_format".into(), fmt.name().into());
    meta.insert("config_json".into(), cfg.to_json());
    write_hsfq_entries(out, &entries, &meta)
}

/// Convert a HuggingFace DeepSeek-V4 checkpoint directory to a quantized `.hsfq` file (NF4 or MXFP4).
pub fn convert_deepseek_v4_to_hsfq(src_dir: &Path, out: &Path, fmt: LinearFormat) -> Result<u64, String> {
    let model = DeepSeekV4Model::load_hf_dir(src_dir)?;
    let cfg = &model.cfg;
    let h = cfg.hidden_size;
    let nh = cfg.num_attention_heads;
    let hd = cfg.head_dim;
    let rd = cfg.qk_rope_head_dim;
    let qk_d = cfg.qk_head_dim();
    let qr = cfg.q_lora_rank;
    let hpg = nh / cfg.o_groups;
    let pdim = HyperConnection::param_dim(cfg.hc_mult);

    let mut entries = Vec::new();
    entries.push(HsfqEntry::Bf16(
        "model.embed_tokens.weight".into(),
        vec![cfg.vocab_size, h],
        to_bf16_vec(&model.embed_tokens),
    ));

    for (li, layer) in model.layers.iter().enumerate() {
        let p = format!("model.layers.{li}");
        entries.push(HsfqEntry::F32(format!("{p}.attn_hc.base"), vec![pdim], layer.attn_hc.base.clone()));
        entries.push(HsfqEntry::F32(
            format!("{p}.attn_hc.fn"),
            vec![pdim, h],
            layer.attn_hc.fn_weight.clone(),
        ));
        entries.push(HsfqEntry::F32(
            format!("{p}.attn_hc.scale"),
            vec![3],
            layer.attn_hc.scale.to_vec(),
        ));
        entries.push(HsfqEntry::F32(
            format!("{p}.input_layernorm.weight"),
            vec![h],
            layer.input_layernorm.clone(),
        ));

        let a = &layer.self_attn;
        entries.push(HsfqEntry::Linear(
            format!("{p}.self_attn.q_a_proj.weight"),
            Linear::from_f32(&a.q_a_proj, qr, h, fmt)?,
        ));
        entries.push(HsfqEntry::F32(
            format!("{p}.self_attn.q_a_layernorm.weight"),
            vec![qr],
            a.q_a_layernorm.clone(),
        ));
        entries.push(HsfqEntry::Linear(
            format!("{p}.self_attn.q_b_proj.weight"),
            Linear::from_f32(&a.q_b_proj, nh * qk_d, qr, fmt)?,
        ));
        entries.push(HsfqEntry::Linear(
            format!("{p}.self_attn.kv_a_proj.weight"),
            Linear::from_f32(&a.kv_a_proj, hd + rd, h, fmt)?,
        ));
        entries.push(HsfqEntry::F32(
            format!("{p}.self_attn.kv_a_layernorm.weight"),
            vec![hd],
            a.kv_a_layernorm.clone(),
        ));
        entries.push(HsfqEntry::Linear(
            format!("{p}.self_attn.o_a_proj.weight"),
            Linear::from_f32(&a.o_a_proj, cfg.o_lora_rank, hpg * hd, fmt)?,
        ));
        entries.push(HsfqEntry::Linear(
            format!("{p}.self_attn.o_b_proj.weight"),
            Linear::from_f32(&a.o_b_proj, h, cfg.o_lora_rank, fmt)?,
        ));
        entries.push(HsfqEntry::Linear(
            format!("{p}.self_attn.indexer.wq.weight"),
            Linear::from_f32(&a.idx_wq, cfg.index_n_heads * cfg.index_head_dim, qr, fmt)?,
        ));
        entries.push(HsfqEntry::Linear(
            format!("{p}.self_attn.indexer.wk.weight"),
            Linear::from_f32(&a.idx_wk, cfg.index_head_dim, h, fmt)?,
        ));
        entries.push(HsfqEntry::Linear(
            format!("{p}.self_attn.indexer.weights_proj.weight"),
            Linear::from_f32(&a.idx_weights, cfg.index_n_heads, h, fmt)?,
        ));

        entries.push(HsfqEntry::F32(format!("{p}.ffn_hc.base"), vec![pdim], layer.ffn_hc.base.clone()));
        entries.push(HsfqEntry::F32(
            format!("{p}.ffn_hc.fn"),
            vec![pdim, h],
            layer.ffn_hc.fn_weight.clone(),
        ));
        entries.push(HsfqEntry::F32(
            format!("{p}.ffn_hc.scale"),
            vec![3],
            layer.ffn_hc.scale.to_vec(),
        ));
        entries.push(HsfqEntry::F32(
            format!("{p}.post_attention_layernorm.weight"),
            vec![h],
            layer.post_attention_layernorm.clone(),
        ));

        let m = &layer.mlp;
        entries.push(HsfqEntry::Bf16(
            format!("{p}.mlp.gate.weight"),
            vec![cfg.n_routed_experts, h],
            to_bf16_vec(&m.gate_weight),
        ));
        entries.push(HsfqEntry::F32(
            format!("{p}.mlp.gate.e_score_correction_bias"),
            vec![cfg.n_routed_experts],
            m.e_score_correction_bias.clone(),
        ));
        if let Some(ref tbl) = m.tid2eid {
            entries.push(HsfqEntry::I64(
                format!("{p}.mlp.tid2eid"),
                vec![cfg.vocab_size, cfg.num_experts_per_tok],
                tbl.clone(),
            ));
        }
        if let Some(ref sh) = m.shared_experts {
            let sim = sh.intermediate_size;
            entries.push(HsfqEntry::Linear(
                format!("{p}.mlp.shared_experts.gate_proj.weight"),
                Linear::from_f32(&sh.gate_proj, sim, h, fmt)?,
            ));
            entries.push(HsfqEntry::Linear(
                format!("{p}.mlp.shared_experts.up_proj.weight"),
                Linear::from_f32(&sh.up_proj, sim, h, fmt)?,
            ));
            entries.push(HsfqEntry::Linear(
                format!("{p}.mlp.shared_experts.down_proj.weight"),
                Linear::from_f32(&sh.down_proj, h, sim, fmt)?,
            ));
        }
        for (ei, ex) in m.experts.iter().enumerate() {
            let im = ex.intermediate_size;
            entries.push(HsfqEntry::Linear(
                format!("{p}.mlp.experts.{ei}.gate_proj.weight"),
                Linear::from_f32(&ex.gate_proj, im, h, fmt)?,
            ));
            entries.push(HsfqEntry::Linear(
                format!("{p}.mlp.experts.{ei}.up_proj.weight"),
                Linear::from_f32(&ex.up_proj, im, h, fmt)?,
            ));
            entries.push(HsfqEntry::Linear(
                format!("{p}.mlp.experts.{ei}.down_proj.weight"),
                Linear::from_f32(&ex.down_proj, h, im, fmt)?,
            ));
        }
    }

    entries.push(HsfqEntry::F32("model.norm.weight".into(), vec![h], model.norm.clone()));
    if !cfg.tie_word_embeddings {
        entries.push(HsfqEntry::Bf16(
            "lm_head.weight".into(),
            vec![cfg.vocab_size, h],
            to_bf16_vec(&model.lm_head),
        ));
    }

    let mut meta = BTreeMap::new();
    meta.insert("format".into(), HSFQ_DEEPSEEK_V4_FORMAT.into());
    meta.insert("version".into(), "1".into());
    meta.insert("model_type".into(), cfg.model_type.clone());
    meta.insert("linear_format".into(), fmt.name().into());
    meta.insert("config_json".into(), cfg.to_json_string());
    write_hsfq_entries(out, &entries, &meta)
}

// ----------------------------------------------------------------------------------------------- Device Linear + Scratch

fn read_hsfq_linear(f: &StFile, name: &str, out: usize, inp: usize) -> Result<Linear, String> {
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
    F32(Vec<f32>),
}

/// Device-resident linear layer: executes NF4/MXFP4 via `Backend::nf4_fwd`/`mxfp4_fwd` and `nf4_bwd`/`mxfp4_bwd`.
struct DevLinear {
    out_dim: usize,
    in_dim: usize,
    storage: DevStorage,
}

impl DevLinear {
    fn upload<B: Backend>(be: &B, lin: &Linear, allocs: &mut Vec<DPtr>) -> BResult<Self> {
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

    fn from_f32<B: Backend>(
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

    fn forward<B: Backend>(&self, be: &B, scratch: &mut DevScratch, x: &[f32], m: usize) -> BResult<Vec<f32>> {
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
            DevStorage::F32(w) => {
                let mut y = vec![0.0f32; m * self.out_dim];
                sgemm(false, true, m, self.out_dim, self.in_dim, 1.0, &x[..m * self.in_dim], w, 0.0, &mut y);
                Ok(y)
            }
        }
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

    fn backward_dx<B: Backend>(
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

struct DevScratch {
    a: DPtr,
    a_cap: usize,
    b: DPtr,
    b_cap: usize,
}

impl DevScratch {
    fn new() -> Self {
        Self { a: 0, a_cap: 0, b: 0, b_cap: 0 }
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

    fn free_all<B: Backend>(&mut self, be: &B) {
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
    }
}

struct DevMlp {
    gate_proj: DevLinear,
    up_proj: DevLinear,
    down_proj: DevLinear,
}

impl DevMlp {
    fn forward<B: Backend>(&self, be: &B, sc: &mut DevScratch, x: &[f32], n_tok: usize) -> BResult<Vec<f32>> {
        let mut g = self.gate_proj.forward(be, sc, x, n_tok)?;
        let u = self.up_proj.forward(be, sc, x, n_tok)?;
        for (gv, uv) in g.iter_mut().zip(u.iter()) {
            *gv = silu(*gv) * *uv;
        }
        self.down_proj.forward(be, sc, &g, n_tok)
    }

    fn backward<B: Backend>(&self, be: &B, sc: &mut DevScratch, x: &[f32], dout: &[f32], n_tok: usize, dx: &mut [f32]) -> BResult {
        let im = self.gate_proj.out_dim;
        let g = self.gate_proj.forward(be, sc, x, n_tok)?;
        let u = self.up_proj.forward(be, sc, x, n_tok)?;
        let mut dact = vec![0.0f32; n_tok * im];
        self.down_proj.backward_dx(be, sc, dout, n_tok, &mut dact)?;
        let mut dg = vec![0.0f32; n_tok * im];
        let mut du = vec![0.0f32; n_tok * im];
        for i in 0..n_tok * im {
            let s = sigmoid(g[i]);
            let si = g[i] * s;
            let dsi = s * (1.0 + g[i] * (1.0 - s));
            du[i] = dact[i] * si;
            dg[i] = dact[i] * u[i] * dsi;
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

fn rope_cs_simple(inv: &[f32], pos: usize, cos: &mut [f32], sin: &mut [f32]) {
    for (i, &f) in inv.iter().enumerate() {
        let a = (pos as f64) * (f as f64);
        cos[i] = a.cos() as f32;
        sin[i] = a.sin() as f32;
    }
}

// ----------------------------------------------------------------------------------------------- DeepSeek-V3 Backend Runner

enum DevMlaQ {
    Lora {
        q_a: DevLinear,
        q_a_norm: Vec<f32>,
        q_b: DevLinear,
        q_lora_rank: usize,
    },
    Direct {
        q_proj: DevLinear,
    },
}

enum DevV3Ffn {
    Dense(DevMlp),
    Moe {
        gate_weight: Vec<f32>,
        e_score_correction_bias: Option<Vec<f32>>,
        shared_experts: Option<DevMlp>,
        experts: Vec<DevMlp>,
    },
}

struct DevV3Layer {
    input_layernorm: Vec<f32>,
    q_path: DevMlaQ,
    kv_a_proj: DevLinear,
    kv_a_norm: Vec<f32>,
    kv_b_proj: DevLinear,
    o_proj: DevLinear,
    post_attention_layernorm: Vec<f32>,
    ffn: DevV3Ffn,
}

/// Quantized DeepSeek-V3 / V2 runner generic over any `Backend` (`HostBackend` or `CudaBackend`).
pub struct DeepSeekV3BackendRunner<B: Backend> {
    pub be: B,
    pub cfg: DeepSeekV3Config,
    pub linear_format: LinearFormat,
    embed_tokens: Vec<f32>,
    layers: Vec<DevV3Layer>,
    norm: Vec<f32>,
    lm_head: Vec<f32>,
    rope_inv_freq: Vec<f32>,
    allocs: Vec<DPtr>,
    scratch: DevScratch,
    pub lora: Option<DeepSeekLoraSet>,
    adam: Option<AdamState>,
}

impl<B: Backend> Drop for DeepSeekV3BackendRunner<B> {
    fn drop(&mut self) {
        self.scratch.free_all(&self.be);
        for &p in &self.allocs {
            self.be.free(p);
        }
    }
}

impl<B: Backend> DeepSeekV3BackendRunner<B> {
    /// Load a DeepSeek-V3/V2 `.hsfq` file onto `be` (device 0).
    pub fn load_hsfq(be: B, path: &Path) -> Result<Self, String> {
        be.set_device(0)?;
        let f = StFile::open(path)?;
        if f.metadata.get("format").map(|s| s.as_str()) != Some(HSFQ_DEEPSEEK_V3_FORMAT) {
            return Err(format!("{}: not a DeepSeek-V3 hsfq file", path.display()));
        }
        let cfg = DeepSeekV3Config::from_json(f.metadata.get("config_json").ok_or("hsfq: missing config_json")?)?;
        let linear_format = LinearFormat::parse(f.metadata.get("linear_format").map(|s| s.as_str()).unwrap_or("nf4"))?;
        let h = cfg.hidden_size;
        let nh = cfg.num_attention_heads;
        let qk_d = cfg.qk_head_dim();
        let kv_a_out = cfg.kv_lora_rank + cfg.qk_rope_head_dim;
        let kv_b_out = nh * (cfg.qk_nope_head_dim + cfg.v_head_dim);
        let o_in = nh * cfg.v_head_dim;

        let embed_tokens = f.read_f32("model.embed_tokens.weight")?;
        let norm = f.read_f32("model.norm.weight")?;
        let lm_head = if f.info("lm_head.weight").is_some() {
            f.read_f32("lm_head.weight")?
        } else {
            embed_tokens.clone()
        };

        let mut allocs = Vec::new();
        let mut layers = Vec::with_capacity(cfg.num_hidden_layers);
        for li in 0..cfg.num_hidden_layers {
            let p = format!("model.layers.{li}");
            let input_layernorm = f.read_f32(&format!("{p}.input_layernorm.weight"))?;
            let q_path = if let Some(qr) = cfg.q_lora_rank {
                let q_a = DevLinear::upload(&be, &read_hsfq_linear(&f, &format!("{p}.self_attn.q_a_proj.weight"), qr, h)?, &mut allocs)?;
                let q_a_norm = f.read_f32(&format!("{p}.self_attn.q_a_layernorm.weight"))?;
                let q_b = DevLinear::upload(&be, &read_hsfq_linear(&f, &format!("{p}.self_attn.q_b_proj.weight"), nh * qk_d, qr)?, &mut allocs)?;
                DevMlaQ::Lora { q_a, q_a_norm, q_b, q_lora_rank: qr }
            } else {
                let q_proj = DevLinear::upload(&be, &read_hsfq_linear(&f, &format!("{p}.self_attn.q_proj.weight"), nh * qk_d, h)?, &mut allocs)?;
                DevMlaQ::Direct { q_proj }
            };
            let kv_a_proj = DevLinear::upload(&be, &read_hsfq_linear(&f, &format!("{p}.self_attn.kv_a_proj_with_mqa.weight"), kv_a_out, h)?, &mut allocs)?;
            let kv_a_norm = f.read_f32(&format!("{p}.self_attn.kv_a_layernorm.weight"))?;
            let kv_b_proj = DevLinear::upload(&be, &read_hsfq_linear(&f, &format!("{p}.self_attn.kv_b_proj.weight"), kv_b_out, cfg.kv_lora_rank)?, &mut allocs)?;
            let o_proj = DevLinear::upload(&be, &read_hsfq_linear(&f, &format!("{p}.self_attn.o_proj.weight"), h, o_in)?, &mut allocs)?;
            let post_attention_layernorm = f.read_f32(&format!("{p}.post_attention_layernorm.weight"))?;

            let ffn = if cfg.is_moe_layer(li) {
                let gate_weight = f.read_f32(&format!("{p}.mlp.gate.weight"))?;
                let bias_name = format!("{p}.mlp.gate.e_score_correction_bias");
                let e_score_correction_bias = if f.info(&bias_name).is_some() {
                    Some(f.read_f32(&bias_name)?)
                } else {
                    None
                };
                let shared_experts = if cfg.n_shared_experts > 0 {
                    let sim = cfg.n_shared_experts * cfg.moe_intermediate_size;
                    Some(DevMlp {
                        gate_proj: DevLinear::upload(&be, &read_hsfq_linear(&f, &format!("{p}.mlp.shared_experts.gate_proj.weight"), sim, h)?, &mut allocs)?,
                        up_proj: DevLinear::upload(&be, &read_hsfq_linear(&f, &format!("{p}.mlp.shared_experts.up_proj.weight"), sim, h)?, &mut allocs)?,
                        down_proj: DevLinear::upload(&be, &read_hsfq_linear(&f, &format!("{p}.mlp.shared_experts.down_proj.weight"), h, sim)?, &mut allocs)?,
                    })
                } else {
                    None
                };
                let im = cfg.moe_intermediate_size;
                let mut experts = Vec::with_capacity(cfg.n_routed_experts);
                for ei in 0..cfg.n_routed_experts {
                    experts.push(DevMlp {
                        gate_proj: DevLinear::upload(&be, &read_hsfq_linear(&f, &format!("{p}.mlp.experts.{ei}.gate_proj.weight"), im, h)?, &mut allocs)?,
                        up_proj: DevLinear::upload(&be, &read_hsfq_linear(&f, &format!("{p}.mlp.experts.{ei}.up_proj.weight"), im, h)?, &mut allocs)?,
                        down_proj: DevLinear::upload(&be, &read_hsfq_linear(&f, &format!("{p}.mlp.experts.{ei}.down_proj.weight"), h, im)?, &mut allocs)?,
                    });
                }
                DevV3Ffn::Moe { gate_weight, e_score_correction_bias, shared_experts, experts }
            } else {
                let im = cfg.intermediate_size;
                DevV3Ffn::Dense(DevMlp {
                    gate_proj: DevLinear::upload(&be, &read_hsfq_linear(&f, &format!("{p}.mlp.gate_proj.weight"), im, h)?, &mut allocs)?,
                    up_proj: DevLinear::upload(&be, &read_hsfq_linear(&f, &format!("{p}.mlp.up_proj.weight"), im, h)?, &mut allocs)?,
                    down_proj: DevLinear::upload(&be, &read_hsfq_linear(&f, &format!("{p}.mlp.down_proj.weight"), h, im)?, &mut allocs)?,
                })
            };

            layers.push(DevV3Layer {
                input_layernorm,
                q_path,
                kv_a_proj,
                kv_a_norm,
                kv_b_proj,
                o_proj,
                post_attention_layernorm,
                ffn,
            });
        }

        let rope_inv_freq = rope_inv_freq_yarn(cfg.qk_rope_head_dim, cfg.rope_theta, 1.0, cfg.max_position_embeddings);
        Ok(Self {
            be,
            cfg,
            linear_format,
            embed_tokens,
            layers,
            norm,
            lm_head,
            rope_inv_freq,
            allocs,
            scratch: DevScratch::new(),
            lora: None,
            adam: None,
        })
    }

    /// Load a DeepSeek-V3/V2 HF directory directly onto `be`, quantizing linears on the fly.
    pub fn load_hf_dir(be: B, dir: &Path, fmt: LinearFormat) -> Result<Self, String> {
        be.set_device(0)?;
        let model = DeepSeekV3Model::load_hf_dir(dir)?;
        let cfg = model.cfg.clone();
        let h = cfg.hidden_size;
        let nh = cfg.num_attention_heads;
        let qk_d = cfg.qk_head_dim();
        let kv_a_out = cfg.kv_lora_rank + cfg.qk_rope_head_dim;
        let kv_b_out = nh * (cfg.qk_nope_head_dim + cfg.v_head_dim);
        let o_in = nh * cfg.v_head_dim;
        let mut allocs = Vec::new();
        let mut layers = Vec::with_capacity(cfg.num_hidden_layers);
        for layer in &model.layers {
            let q_path = match &layer.self_attn.q_path {
                MlaQProj::Lora { q_a_proj, q_a_layernorm, q_b_proj, q_lora_rank } => DevMlaQ::Lora {
                    q_a: DevLinear::from_f32(&be, q_a_proj, *q_lora_rank, h, fmt, &mut allocs)?,
                    q_a_norm: q_a_layernorm.clone(),
                    q_b: DevLinear::from_f32(&be, q_b_proj, nh * qk_d, *q_lora_rank, fmt, &mut allocs)?,
                    q_lora_rank: *q_lora_rank,
                },
                MlaQProj::Direct { q_proj } => DevMlaQ::Direct {
                    q_proj: DevLinear::from_f32(&be, q_proj, nh * qk_d, h, fmt, &mut allocs)?,
                },
            };
            let ffn = match &layer.ffn {
                DeepSeekFfn::Dense(m) => DevV3Ffn::Dense(DevMlp {
                    gate_proj: DevLinear::from_f32(&be, &m.gate_proj, m.intermediate_size, h, fmt, &mut allocs)?,
                    up_proj: DevLinear::from_f32(&be, &m.up_proj, m.intermediate_size, h, fmt, &mut allocs)?,
                    down_proj: DevLinear::from_f32(&be, &m.down_proj, h, m.intermediate_size, fmt, &mut allocs)?,
                }),
                DeepSeekFfn::Moe(moe) => {
                    let shared_experts = match &moe.shared_experts {
                        Some(sh) => Some(DevMlp {
                            gate_proj: DevLinear::from_f32(&be, &sh.gate_proj, sh.intermediate_size, h, fmt, &mut allocs)?,
                            up_proj: DevLinear::from_f32(&be, &sh.up_proj, sh.intermediate_size, h, fmt, &mut allocs)?,
                            down_proj: DevLinear::from_f32(&be, &sh.down_proj, h, sh.intermediate_size, fmt, &mut allocs)?,
                        }),
                        None => None,
                    };
                    let mut experts = Vec::with_capacity(moe.experts.len());
                    for ex in &moe.experts {
                        experts.push(DevMlp {
                            gate_proj: DevLinear::from_f32(&be, &ex.gate_proj, ex.intermediate_size, h, fmt, &mut allocs)?,
                            up_proj: DevLinear::from_f32(&be, &ex.up_proj, ex.intermediate_size, h, fmt, &mut allocs)?,
                            down_proj: DevLinear::from_f32(&be, &ex.down_proj, h, ex.intermediate_size, fmt, &mut allocs)?,
                        });
                    }
                    DevV3Ffn::Moe {
                        gate_weight: moe.gate_weight.clone(),
                        e_score_correction_bias: moe.e_score_correction_bias.clone(),
                        shared_experts,
                        experts,
                    }
                }
            };
            layers.push(DevV3Layer {
                input_layernorm: layer.input_layernorm.clone(),
                q_path,
                kv_a_proj: DevLinear::from_f32(&be, &layer.self_attn.kv_a_proj_with_mqa, kv_a_out, h, fmt, &mut allocs)?,
                kv_a_norm: layer.self_attn.kv_a_layernorm.clone(),
                kv_b_proj: DevLinear::from_f32(&be, &layer.self_attn.kv_b_proj, kv_b_out, cfg.kv_lora_rank, fmt, &mut allocs)?,
                o_proj: DevLinear::from_f32(&be, &layer.self_attn.o_proj, h, o_in, fmt, &mut allocs)?,
                post_attention_layernorm: layer.post_attention_layernorm.clone(),
                ffn,
            });
        }
        let rope_inv_freq = rope_inv_freq_yarn(cfg.qk_rope_head_dim, cfg.rope_theta, 1.0, cfg.max_position_embeddings);
        Ok(Self {
            be,
            cfg,
            linear_format: fmt,
            embed_tokens: model.embed_tokens,
            layers,
            norm: model.norm,
            lm_head: model.lm_head,
            rope_inv_freq,
            allocs,
            scratch: DevScratch::new(),
            lora: None,
            adam: None,
        })
    }

    /// Number of quantized (NF4 or MXFP4) device-resident linear layers currently loaded.
    pub fn quantized_linear_count(&self) -> usize {
        let is_q = |l: &DevLinear| matches!(l.storage, DevStorage::Nf4 { .. } | DevStorage::MxFp4 { .. });
        let mut n = 0;
        for l in &self.layers {
            match &l.q_path {
                DevMlaQ::Lora { q_a, q_b, .. } => {
                    n += usize::from(is_q(q_a)) + usize::from(is_q(q_b));
                }
                DevMlaQ::Direct { q_proj } => n += usize::from(is_q(q_proj)),
            }
            n += usize::from(is_q(&l.kv_a_proj)) + usize::from(is_q(&l.kv_b_proj)) + usize::from(is_q(&l.o_proj));
            match &l.ffn {
                DevV3Ffn::Dense(m) => {
                    n += usize::from(is_q(&m.gate_proj)) + usize::from(is_q(&m.up_proj)) + usize::from(is_q(&m.down_proj));
                }
                DevV3Ffn::Moe { shared_experts, experts, .. } => {
                    if let Some(sh) = shared_experts {
                        n += usize::from(is_q(&sh.gate_proj)) + usize::from(is_q(&sh.up_proj)) + usize::from(is_q(&sh.down_proj));
                    }
                    for ex in experts {
                        n += usize::from(is_q(&ex.gate_proj)) + usize::from(is_q(&ex.up_proj)) + usize::from(is_q(&ex.down_proj));
                    }
                }
            }
        }
        n
    }

    /// Initialize QLoRA adapters + AdamW optimizer state.
    pub fn init_lora(&mut self, r: usize, alpha: f32, seed: u64) {
        let mut rng = Rng::new(seed);
        let set = DeepSeekLoraSet::init(&self.cfg, r, alpha, &mut rng);
        let total = Self::lora_numel(&set);
        self.lora = Some(set);
        self.adam = Some(AdamState::new(total));
    }

    fn lora_numel(set: &DeepSeekLoraSet) -> usize {
        let mut n = 0;
        for l in &set.layers {
            for ad in [&l.q_a, &l.q_b, &l.q_proj, &l.kv_a, &l.kv_b, &l.o_proj].into_iter().flatten() {
                n += ad.a.len() + ad.b.len();
            }
        }
        n
    }

    fn embed(&self, tokens: &[u32]) -> Vec<f32> {
        let h = self.cfg.hidden_size;
        let mut out = vec![0.0f32; tokens.len() * h];
        for (t, &tok) in tokens.iter().enumerate() {
            let id = tok as usize;
            out[t * h..(t + 1) * h].copy_from_slice(&self.embed_tokens[id * h..(id + 1) * h]);
        }
        out
    }

    fn mla_forward(
        &mut self,
        li: usize,
        x: &[f32],
        n_tok: usize,
        cache: Option<&mut MlaKvCache>,
    ) -> BResult<Vec<f32>> {
        let nh = self.cfg.num_attention_heads;
        let nope = self.cfg.qk_nope_head_dim;
        let rd = self.cfg.qk_rope_head_dim;
        let vd = self.cfg.v_head_dim;
        let qk_d = nope + rd;
        let kvr = self.cfg.kv_lora_rank;
        let start_pos = cache.as_ref().map_or(0, |c| c.seq_len);
        let lscale = self.lora.as_ref().map_or(0.0, |l| l.scale());

        let q_full = match &self.layers[li].q_path {
            DevMlaQ::Lora { q_a, q_a_norm, q_b, q_lora_rank } => {
                let qa_ad = self.lora.as_ref().and_then(|l| l.layers[li].q_a.as_ref());
                let qb_ad = self.lora.as_ref().and_then(|l| l.layers[li].q_b.as_ref());
                let q_lat = q_a.forward_lora(&self.be, &mut self.scratch, x, n_tok, qa_ad, lscale)?;
                let mut q_lat_norm = vec![0.0f32; n_tok * *q_lora_rank];
                let mut inv = vec![0.0f32; n_tok];
                rmsnorm_rows(&q_lat, q_a_norm, n_tok, *q_lora_rank, self.cfg.rms_norm_eps, &mut q_lat_norm, &mut inv);
                q_b.forward_lora(&self.be, &mut self.scratch, &q_lat_norm, n_tok, qb_ad, lscale)?
            }
            DevMlaQ::Direct { q_proj } => {
                let qp_ad = self.lora.as_ref().and_then(|l| l.layers[li].q_proj.as_ref());
                q_proj.forward_lora(&self.be, &mut self.scratch, x, n_tok, qp_ad, lscale)?
            }
        };

        let mut q_nope = vec![0.0f32; n_tok * nh * nope];
        let mut q_rope = vec![0.0f32; n_tok * nh * rd];
        let mut cos = vec![0.0f32; rd / 2];
        let mut sin = vec![0.0f32; rd / 2];
        for t in 0..n_tok {
            rope_cs_simple(&self.rope_inv_freq, start_pos + t, &mut cos, &mut sin);
            for head in 0..nh {
                let src = &q_full[(t * nh + head) * qk_d..(t * nh + head + 1) * qk_d];
                q_nope[(t * nh + head) * nope..(t * nh + head + 1) * nope].copy_from_slice(&src[..nope]);
                let qr = &mut q_rope[(t * nh + head) * rd..(t * nh + head + 1) * rd];
                qr.copy_from_slice(&src[nope..]);
                rope_apply(qr, &cos, &sin);
            }
        }

        let kva_ad = self.lora.as_ref().and_then(|l| l.layers[li].kv_a.as_ref());
        let kv_a = self.layers[li].kv_a_proj.forward_lora(&self.be, &mut self.scratch, x, n_tok, kva_ad, lscale)?;
        let kv_out = kvr + rd;
        let mut c_kv_raw = vec![0.0f32; n_tok * kvr];
        let mut k_pe_new = vec![0.0f32; n_tok * rd];
        for t in 0..n_tok {
            rope_cs_simple(&self.rope_inv_freq, start_pos + t, &mut cos, &mut sin);
            c_kv_raw[t * kvr..(t + 1) * kvr].copy_from_slice(&kv_a[t * kv_out..t * kv_out + kvr]);
            let kp = &mut k_pe_new[t * rd..(t + 1) * rd];
            kp.copy_from_slice(&kv_a[t * kv_out + kvr..(t + 1) * kv_out]);
            rope_apply(kp, &cos, &sin);
        }
        let mut c_kv_new = vec![0.0f32; n_tok * kvr];
        let mut inv = vec![0.0f32; n_tok];
        rmsnorm_rows(&c_kv_raw, &self.layers[li].kv_a_norm, n_tok, kvr, self.cfg.rms_norm_eps, &mut c_kv_new, &mut inv);

        let (total_kv, c_kv_all, k_pe_all) = if let Some(c) = cache {
            let ed = c.entry_dim();
            let mut packed = vec![0.0f32; n_tok * ed];
            for t in 0..n_tok {
                packed[t * ed..t * ed + kvr].copy_from_slice(&c_kv_new[t * kvr..(t + 1) * kvr]);
                packed[t * ed + kvr..(t + 1) * ed].copy_from_slice(&k_pe_new[t * rd..(t + 1) * rd]);
            }
            c.append(li, &packed);
            let total = start_pos + n_tok;
            let buf = &c.layers[li];
            let mut ck = vec![0.0f32; total * kvr];
            let mut kp = vec![0.0f32; total * rd];
            for s in 0..total {
                ck[s * kvr..(s + 1) * kvr].copy_from_slice(&buf[s * ed..s * ed + kvr]);
                kp[s * rd..(s + 1) * rd].copy_from_slice(&buf[s * ed + kvr..(s + 1) * ed]);
            }
            (total, ck, kp)
        } else {
            (n_tok, c_kv_new, k_pe_new)
        };

        let kvb_ad = self.lora.as_ref().and_then(|l| l.layers[li].kv_b.as_ref());
        let kv_b = self.layers[li].kv_b_proj.forward_lora(&self.be, &mut self.scratch, &c_kv_all, total_kv, kvb_ad, lscale)?;
        let kv_b_stride = nope + vd;
        let attn_scale = 1.0 / (qk_d as f32).sqrt();
        let mut ctx = vec![0.0f32; n_tok * nh * vd];

        for t in 0..n_tok {
            let max_s = start_pos + t + 1;
            for head in 0..nh {
                let qn = &q_nope[(t * nh + head) * nope..(t * nh + head + 1) * nope];
                let qr = &q_rope[(t * nh + head) * rd..(t * nh + head + 1) * rd];
                let mut scores = vec![0.0f32; max_s];
                let mut mx = f32::NEG_INFINITY;
                for s in 0..max_s {
                    let kn = &kv_b[(s * nh + head) * kv_b_stride..(s * nh + head) * kv_b_stride + nope];
                    let kp = &k_pe_all[s * rd..(s + 1) * rd];
                    let mut dot = 0.0f32;
                    for d in 0..nope {
                        dot += qn[d] * kn[d];
                    }
                    for d in 0..rd {
                        dot += qr[d] * kp[d];
                    }
                    let sc = dot * attn_scale;
                    scores[s] = sc;
                    if sc > mx {
                        mx = sc;
                    }
                }
                let mut se = 0.0f32;
                for sc in &mut scores {
                    *sc = (*sc - mx).exp();
                    se += *sc;
                }
                let inv_e = 1.0 / se;
                let dst = &mut ctx[(t * nh + head) * vd..(t * nh + head + 1) * vd];
                for s in 0..max_s {
                    let p = scores[s] * inv_e;
                    let v = &kv_b[(s * nh + head) * kv_b_stride + nope..(s * nh + head + 1) * kv_b_stride];
                    for d in 0..vd {
                        dst[d] += p * v[d];
                    }
                }
            }
        }

        let o_ad = self.lora.as_ref().and_then(|l| l.layers[li].o_proj.as_ref());
        self.layers[li].o_proj.forward_lora(&self.be, &mut self.scratch, &ctx, n_tok, o_ad, lscale)
    }

    fn ffn_forward(&mut self, li: usize, x: &[f32], n_tok: usize) -> BResult<(Vec<f32>, Option<RouteResult>)> {
        let h = self.cfg.hidden_size;
        match &self.layers[li].ffn {
            DevV3Ffn::Dense(_) => {
                let y = match &self.layers[li].ffn {
                    DevV3Ffn::Dense(m) => m.forward(&self.be, &mut self.scratch, x, n_tok)?,
                    _ => unreachable!(),
                };
                Ok((y, None))
            }
            DevV3Ffn::Moe { gate_weight, e_score_correction_bias, .. } => {
                let e = self.cfg.n_routed_experts;
                let k = self.cfg.num_experts_per_tok;
                let mut logits = vec![0.0f32; n_tok * e];
                sgemm(false, true, n_tok, e, h, 1.0, x, gate_weight, 0.0, &mut logits);
                let route = route_group_limited(
                    &logits,
                    n_tok,
                    e,
                    k,
                    self.cfg.n_group,
                    self.cfg.topk_group,
                    self.cfg.scoring_func,
                    e_score_correction_bias.as_deref(),
                    self.cfg.norm_topk_prob,
                    self.cfg.routed_scaling_factor,
                );
                let mut out = match &self.layers[li].ffn {
                    DevV3Ffn::Moe { shared_experts: Some(sh), .. } => sh.forward(&self.be, &mut self.scratch, x, n_tok)?,
                    _ => vec![0.0f32; n_tok * h],
                };
                for t in 0..n_tok {
                    let xt = &x[t * h..(t + 1) * h];
                    for j in 0..k {
                        let eid = route.indices[t * k + j];
                        let w = route.weights[t * k + j];
                        let y = match &self.layers[li].ffn {
                            DevV3Ffn::Moe { experts, .. } => experts[eid].forward(&self.be, &mut self.scratch, xt, 1)?,
                            _ => unreachable!(),
                        };
                        for d in 0..h {
                            out[t * h + d] += w * y[d];
                        }
                    }
                }
                Ok((out, Some(route)))
            }
        }
    }

    /// Full-sequence quantized forward pass returning logits `[tokens.len(), vocab_size]`.
    pub fn forward(&mut self, tokens: &[u32]) -> BResult<Vec<f32>> {
        self.be.set_device(0)?;
        let n_tok = tokens.len();
        let h = self.cfg.hidden_size;
        let mut hidden = self.embed(tokens);
        let mut x_norm = vec![0.0f32; n_tok * h];
        let mut inv = vec![0.0f32; n_tok];
        for li in 0..self.cfg.num_hidden_layers {
            rmsnorm_rows(&hidden, &self.layers[li].input_layernorm, n_tok, h, self.cfg.rms_norm_eps, &mut x_norm, &mut inv);
            let attn = self.mla_forward(li, &x_norm, n_tok, None)?;
            for i in 0..n_tok * h {
                hidden[i] += attn[i];
            }
            rmsnorm_rows(&hidden, &self.layers[li].post_attention_layernorm, n_tok, h, self.cfg.rms_norm_eps, &mut x_norm, &mut inv);
            let (ffn_out, _) = self.ffn_forward(li, &x_norm, n_tok)?;
            for i in 0..n_tok * h {
                hidden[i] += ffn_out[i];
            }
        }
        rmsnorm_rows(&hidden, &self.norm, n_tok, h, self.cfg.rms_norm_eps, &mut x_norm, &mut inv);
        let mut logits = vec![0.0f32; n_tok * self.cfg.vocab_size];
        sgemm(false, true, n_tok, self.cfg.vocab_size, h, 1.0, &x_norm, &self.lm_head, 0.0, &mut logits);
        Ok(logits)
    }

    /// Incremental quantized forward pass with compressed `MlaKvCache`.
    pub fn forward_with_cache(&mut self, tokens: &[u32], cache: &mut MlaKvCache) -> BResult<Vec<f32>> {
        self.be.set_device(0)?;
        let n_tok = tokens.len();
        let h = self.cfg.hidden_size;
        let mut hidden = self.embed(tokens);
        let mut x_norm = vec![0.0f32; n_tok * h];
        let mut inv = vec![0.0f32; n_tok];
        for li in 0..self.cfg.num_hidden_layers {
            rmsnorm_rows(&hidden, &self.layers[li].input_layernorm, n_tok, h, self.cfg.rms_norm_eps, &mut x_norm, &mut inv);
            let attn = self.mla_forward(li, &x_norm, n_tok, Some(cache))?;
            for i in 0..n_tok * h {
                hidden[i] += attn[i];
            }
            rmsnorm_rows(&hidden, &self.layers[li].post_attention_layernorm, n_tok, h, self.cfg.rms_norm_eps, &mut x_norm, &mut inv);
            let (ffn_out, _) = self.ffn_forward(li, &x_norm, n_tok)?;
            for i in 0..n_tok * h {
                hidden[i] += ffn_out[i];
            }
        }
        cache.advance(n_tok);
        rmsnorm_rows(&hidden, &self.norm, n_tok, h, self.cfg.rms_norm_eps, &mut x_norm, &mut inv);
        let mut logits = vec![0.0f32; n_tok * self.cfg.vocab_size];
        sgemm(false, true, n_tok, self.cfg.vocab_size, h, 1.0, &x_norm, &self.lm_head, 0.0, &mut logits);
        Ok(logits)
    }

    /// Autoregressive quantized generation with optional logits processor (e.g. JSON schema constraint).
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
        if prompt.is_empty() {
            return Err("deepseek_v3 runner: empty prompt".into());
        }
        if max_new == 0 {
            return Ok(Vec::new());
        }
        let v = self.cfg.vocab_size;
        let mut cache = MlaKvCache::new(&self.cfg);
        let mut rng = Rng::new(seed);
        let mut history: Vec<i32> = prompt.iter().map(|&t| t as i32).collect();
        let mut logits = self.forward_with_cache(prompt, &mut cache)?;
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
                logits = self.forward_with_cache(&[next], &mut cache)?;
            }
        }
        Ok(generated)
    }

    /// Run one QLoRA SFT step (forward + quantized backward through `nf4_bwd`/`mxfp4_bwd` + AdamW update).
    pub fn sft_step(&mut self, tokens: &[u32], targets: &[i32], lr: f32, weight_decay: f32) -> BResult<f32> {
        self.be.set_device(0)?;
        if self.lora.is_none() {
            return Err("sft_step: call init_lora first".into());
        }
        let n_tok = tokens.len();
        let h = self.cfg.hidden_size;
        let v = self.cfg.vocab_size;
        let nh = self.cfg.num_attention_heads;
        let nope = self.cfg.qk_nope_head_dim;
        let rd = self.cfg.qk_rope_head_dim;
        let vd = self.cfg.v_head_dim;
        let qk_d = nope + rd;
        let kvr = self.cfg.kv_lora_rank;
        let lscale = self.lora.as_ref().unwrap().scale();

        struct V3Saved {
            h_in: Vec<f32>,
            inv1: Vec<f32>,
            x_norm1: Vec<f32>,
            q_lat: Vec<f32>,
            q_lat_inv: Vec<f32>,
            q_lat_norm: Vec<f32>,
            q_nope: Vec<f32>,
            q_rope: Vec<f32>,
            c_kv_raw: Vec<f32>,
            c_kv_inv: Vec<f32>,
            c_kv: Vec<f32>,
            k_pe: Vec<f32>,
            kv_b: Vec<f32>,
            probs: Vec<f32>,
            ctx: Vec<f32>,
            h_mid: Vec<f32>,
            inv2: Vec<f32>,
            x_norm2: Vec<f32>,
            route: Option<RouteResult>,
        }

        let mut hidden = self.embed(tokens);
        let mut saved = Vec::with_capacity(self.cfg.num_hidden_layers);
        let mut cos = vec![0.0f32; rd / 2];
        let mut sin = vec![0.0f32; rd / 2];

        for li in 0..self.cfg.num_hidden_layers {
            let h_in = hidden.clone();
            let mut x_norm1 = vec![0.0f32; n_tok * h];
            let mut inv1 = vec![0.0f32; n_tok];
            rmsnorm_rows(&h_in, &self.layers[li].input_layernorm, n_tok, h, self.cfg.rms_norm_eps, &mut x_norm1, &mut inv1);

            let (q_lat, q_lat_inv, q_lat_norm, q_full) = match &self.layers[li].q_path {
                DevMlaQ::Lora { q_a, q_a_norm, q_b, q_lora_rank } => {
                    let qa_ad = self.lora.as_ref().and_then(|l| l.layers[li].q_a.as_ref());
                    let qb_ad = self.lora.as_ref().and_then(|l| l.layers[li].q_b.as_ref());
                    let ql = q_a.forward_lora(&self.be, &mut self.scratch, &x_norm1, n_tok, qa_ad, lscale)?;
                    let mut qln = vec![0.0f32; n_tok * *q_lora_rank];
                    let mut qli = vec![0.0f32; n_tok];
                    rmsnorm_rows(&ql, q_a_norm, n_tok, *q_lora_rank, self.cfg.rms_norm_eps, &mut qln, &mut qli);
                    let qf = q_b.forward_lora(&self.be, &mut self.scratch, &qln, n_tok, qb_ad, lscale)?;
                    (ql, qli, qln, qf)
                }
                DevMlaQ::Direct { q_proj } => {
                    let qp_ad = self.lora.as_ref().and_then(|l| l.layers[li].q_proj.as_ref());
                    let qf = q_proj.forward_lora(&self.be, &mut self.scratch, &x_norm1, n_tok, qp_ad, lscale)?;
                    (Vec::new(), Vec::new(), Vec::new(), qf)
                }
            };

            let mut q_nope = vec![0.0f32; n_tok * nh * nope];
            let mut q_rope = vec![0.0f32; n_tok * nh * rd];
            for t in 0..n_tok {
                rope_cs_simple(&self.rope_inv_freq, t, &mut cos, &mut sin);
                for head in 0..nh {
                    let src = &q_full[(t * nh + head) * qk_d..(t * nh + head + 1) * qk_d];
                    q_nope[(t * nh + head) * nope..(t * nh + head + 1) * nope].copy_from_slice(&src[..nope]);
                    let qr = &mut q_rope[(t * nh + head) * rd..(t * nh + head + 1) * rd];
                    qr.copy_from_slice(&src[nope..]);
                    rope_apply(qr, &cos, &sin);
                }
            }

            let kva_ad = self.lora.as_ref().and_then(|l| l.layers[li].kv_a.as_ref());
            let kv_a = self.layers[li].kv_a_proj.forward_lora(&self.be, &mut self.scratch, &x_norm1, n_tok, kva_ad, lscale)?;
            let kv_out = kvr + rd;
            let mut c_kv_raw = vec![0.0f32; n_tok * kvr];
            let mut k_pe = vec![0.0f32; n_tok * rd];
            for t in 0..n_tok {
                rope_cs_simple(&self.rope_inv_freq, t, &mut cos, &mut sin);
                c_kv_raw[t * kvr..(t + 1) * kvr].copy_from_slice(&kv_a[t * kv_out..t * kv_out + kvr]);
                let kp = &mut k_pe[t * rd..(t + 1) * rd];
                kp.copy_from_slice(&kv_a[t * kv_out + kvr..(t + 1) * kv_out]);
                rope_apply(kp, &cos, &sin);
            }
            let mut c_kv = vec![0.0f32; n_tok * kvr];
            let mut c_kv_inv = vec![0.0f32; n_tok];
            rmsnorm_rows(&c_kv_raw, &self.layers[li].kv_a_norm, n_tok, kvr, self.cfg.rms_norm_eps, &mut c_kv, &mut c_kv_inv);

            let kvb_ad = self.lora.as_ref().and_then(|l| l.layers[li].kv_b.as_ref());
            let kv_b = self.layers[li].kv_b_proj.forward_lora(&self.be, &mut self.scratch, &c_kv, n_tok, kvb_ad, lscale)?;
            let kv_b_stride = nope + vd;
            let attn_scale = 1.0 / (qk_d as f32).sqrt();
            let mut probs = vec![0.0f32; nh * n_tok * n_tok];
            let mut ctx = vec![0.0f32; n_tok * nh * vd];
            for head in 0..nh {
                for t in 0..n_tok {
                    let qn = &q_nope[(t * nh + head) * nope..(t * nh + head + 1) * nope];
                    let qr = &q_rope[(t * nh + head) * rd..(t * nh + head + 1) * rd];
                    let pr = &mut probs[(head * n_tok + t) * n_tok..(head * n_tok + t + 1) * n_tok];
                    let mut mx = f32::NEG_INFINITY;
                    for s in 0..=t {
                        let kn = &kv_b[(s * nh + head) * kv_b_stride..(s * nh + head) * kv_b_stride + nope];
                        let kp = &k_pe[s * rd..(s + 1) * rd];
                        let mut dot = 0.0f32;
                        for d in 0..nope {
                            dot += qn[d] * kn[d];
                        }
                        for d in 0..rd {
                            dot += qr[d] * kp[d];
                        }
                        pr[s] = dot * attn_scale;
                        if pr[s] > mx {
                            mx = pr[s];
                        }
                    }
                    let mut se = 0.0f32;
                    for s in 0..=t {
                        pr[s] = (pr[s] - mx).exp();
                        se += pr[s];
                    }
                    let inv_e = 1.0 / se;
                    let dst = &mut ctx[(t * nh + head) * vd..(t * nh + head + 1) * vd];
                    for s in 0..=t {
                        pr[s] *= inv_e;
                        let v_s = &kv_b[(s * nh + head) * kv_b_stride + nope..(s * nh + head + 1) * kv_b_stride];
                        for d in 0..vd {
                            dst[d] += pr[s] * v_s[d];
                        }
                    }
                }
            }
            let o_ad = self.lora.as_ref().and_then(|l| l.layers[li].o_proj.as_ref());
            let attn_out = self.layers[li].o_proj.forward_lora(&self.be, &mut self.scratch, &ctx, n_tok, o_ad, lscale)?;
            for i in 0..n_tok * h {
                hidden[i] += attn_out[i];
            }
            let h_mid = hidden.clone();
            let mut x_norm2 = vec![0.0f32; n_tok * h];
            let mut inv2 = vec![0.0f32; n_tok];
            rmsnorm_rows(&h_mid, &self.layers[li].post_attention_layernorm, n_tok, h, self.cfg.rms_norm_eps, &mut x_norm2, &mut inv2);
            let (ffn_out, route) = self.ffn_forward(li, &x_norm2, n_tok)?;
            for i in 0..n_tok * h {
                hidden[i] += ffn_out[i];
            }
            saved.push(V3Saved {
                h_in, inv1, x_norm1, q_lat, q_lat_inv, q_lat_norm, q_nope, q_rope,
                c_kv_raw, c_kv_inv, c_kv, k_pe, kv_b, probs, ctx, h_mid, inv2, x_norm2, route,
            });
        }

        let mut h_final = vec![0.0f32; n_tok * h];
        let mut inv_final = vec![0.0f32; n_tok];
        rmsnorm_rows(&hidden, &self.norm, n_tok, h, self.cfg.rms_norm_eps, &mut h_final, &mut inv_final);
        let mut logits = vec![0.0f32; n_tok * v];
        sgemm(false, true, n_tok, v, h, 1.0, &h_final, &self.lm_head, 0.0, &mut logits);
        let (loss, dlogits) = cross_entropy(&logits, targets, v, -100);

        let mut dh_final = vec![0.0f32; n_tok * h];
        sgemm(false, false, n_tok, h, v, 1.0, &dlogits, &self.lm_head, 0.0, &mut dh_final);
        let mut dh = vec![0.0f32; n_tok * h];
        rmsnorm_rows_bwd(&hidden, &self.norm, &inv_final, &dh_final, n_tok, h, &mut dh);

        let mut grads = self.lora.as_ref().unwrap().zeros_like();
        let attn_scale = 1.0 / (qk_d as f32).sqrt();
        let kv_b_stride = nope + vd;

        for li in (0..self.cfg.num_hidden_layers).rev() {
            let s = &saved[li];
            let mut dx_norm2 = vec![0.0f32; n_tok * h];
            match &self.layers[li].ffn {
                DevV3Ffn::Dense(mlp) => mlp.backward(&self.be, &mut self.scratch, &s.x_norm2, &dh, n_tok, &mut dx_norm2)?,
                DevV3Ffn::Moe { gate_weight, shared_experts, experts, .. } => {
                    if let Some(sh) = shared_experts {
                        sh.backward(&self.be, &mut self.scratch, &s.x_norm2, &dh, n_tok, &mut dx_norm2)?;
                    }
                    let route = s.route.as_ref().unwrap();
                    let e = self.cfg.n_routed_experts;
                    let k = self.cfg.num_experts_per_tok;
                    let mut dgate_l = vec![0.0f32; n_tok * e];
                    let mut scaled_dout = vec![0.0f32; h];
                    let mut dw = vec![0.0f32; k];
                    let mut dsc = vec![0.0f32; k];
                    for t in 0..n_tok {
                        let xt = &s.x_norm2[t * h..(t + 1) * h];
                        let dxt = &mut dx_norm2[t * h..(t + 1) * h];
                        let dt = &dh[t * h..(t + 1) * h];
                        for j in 0..k {
                            let eid = route.indices[t * k + j];
                            let w = route.weights[t * k + j];
                            let y = experts[eid].forward(&self.be, &mut self.scratch, xt, 1)?;
                            let mut d = 0.0f32;
                            for i in 0..h {
                                d += dt[i] * y[i];
                                scaled_dout[i] = dt[i] * w;
                            }
                            dw[j] = d;
                            experts[eid].backward(&self.be, &mut self.scratch, xt, &scaled_dout, 1, dxt)?;
                        }
                        let sc_row = &route.scores[t * e..(t + 1) * e];
                        if self.cfg.norm_topk_prob && k > 1 {
                            let sum_s: f32 = (0..k).map(|j| sc_row[route.indices[t * k + j]]).sum();
                            let denom = sum_s + 1e-20;
                            let dot_ws: f32 = (0..k)
                                .map(|j| dw[j] * self.cfg.routed_scaling_factor * (sc_row[route.indices[t * k + j]] / denom))
                                .sum();
                            for j in 0..k {
                                dsc[j] = (dw[j] * self.cfg.routed_scaling_factor - dot_ws) / denom;
                            }
                        } else {
                            for j in 0..k {
                                dsc[j] = dw[j] * self.cfg.routed_scaling_factor;
                            }
                        }
                        let dl = &mut dgate_l[t * e..(t + 1) * e];
                        match self.cfg.scoring_func {
                            ScoringFunc::Sigmoid => {
                                for j in 0..k {
                                    let eid = route.indices[t * k + j];
                                    let sv = sc_row[eid];
                                    dl[eid] += dsc[j] * sv * (1.0 - sv);
                                }
                            }
                            ScoringFunc::Softmax => {
                                let dot_p: f32 = (0..k).map(|j| sc_row[route.indices[t * k + j]] * dsc[j]).sum();
                                for j in 0..k {
                                    let eid = route.indices[t * k + j];
                                    dl[eid] += sc_row[eid] * dsc[j];
                                }
                                for eid in 0..e {
                                    dl[eid] -= sc_row[eid] * dot_p;
                                }
                            }
                        }
                    }
                    sgemm(false, false, n_tok, h, e, 1.0, &dgate_l, gate_weight, 1.0, &mut dx_norm2);
                }
            }
            let mut dh_mid = dh;
            rmsnorm_rows_bwd(&s.h_mid, &self.layers[li].post_attention_layernorm, &s.inv2, &dx_norm2, n_tok, h, &mut dh_mid);

            // MLA backward
            let mut dctx = vec![0.0f32; n_tok * nh * vd];
            self.layers[li].o_proj.backward_lora(
                &self.be,
                &mut self.scratch,
                &s.ctx,
                &dh_mid,
                n_tok,
                self.lora.as_ref().and_then(|l| l.layers[li].o_proj.as_ref()),
                grads.layers[li].o_proj.as_mut(),
                lscale,
                &mut dctx,
            )?;

            let mut dq_nope = vec![0.0f32; n_tok * nh * nope];
            let mut dq_rope = vec![0.0f32; n_tok * nh * rd];
            let mut dkv_b = vec![0.0f32; n_tok * nh * kv_b_stride];
            let mut dk_pe = vec![0.0f32; n_tok * rd];
            for head in 0..nh {
                for t in 0..n_tok {
                    let pr = &s.probs[(head * n_tok + t) * n_tok..(head * n_tok + t + 1) * n_tok];
                    let dctx_h = &dctx[(t * nh + head) * vd..(t * nh + head + 1) * vd];
                    let mut dprobs = vec![0.0f32; t + 1];
                    let mut dot_pd = 0.0f32;
                    for ss in 0..=t {
                        let v_s = &s.kv_b[(ss * nh + head) * kv_b_stride + nope..(ss * nh + head + 1) * kv_b_stride];
                        let dv_s = &mut dkv_b[(ss * nh + head) * kv_b_stride + nope..(ss * nh + head + 1) * kv_b_stride];
                        let mut dp = 0.0f32;
                        for d in 0..vd {
                            dp += dctx_h[d] * v_s[d];
                            dv_s[d] += pr[ss] * dctx_h[d];
                        }
                        dprobs[ss] = dp;
                        dot_pd += pr[ss] * dp;
                    }
                    let qn = &s.q_nope[(t * nh + head) * nope..(t * nh + head + 1) * nope];
                    let qr = &s.q_rope[(t * nh + head) * rd..(t * nh + head + 1) * rd];
                    let dqn = &mut dq_nope[(t * nh + head) * nope..(t * nh + head + 1) * nope];
                    let dqr = &mut dq_rope[(t * nh + head) * rd..(t * nh + head + 1) * rd];
                    for ss in 0..=t {
                        let ds = pr[ss] * (dprobs[ss] - dot_pd) * attn_scale;
                        let kn = &s.kv_b[(ss * nh + head) * kv_b_stride..(ss * nh + head) * kv_b_stride + nope];
                        let dkn = &mut dkv_b[(ss * nh + head) * kv_b_stride..(ss * nh + head) * kv_b_stride + nope];
                        let kp = &s.k_pe[ss * rd..(ss + 1) * rd];
                        for d in 0..nope {
                            dqn[d] += ds * kn[d];
                            dkn[d] += ds * qn[d];
                        }
                        for d in 0..rd {
                            dqr[d] += ds * kp[d];
                            dk_pe[ss * rd + d] += ds * qr[d];
                        }
                    }
                }
            }

            let mut dc_kv = vec![0.0f32; n_tok * kvr];
            self.layers[li].kv_b_proj.backward_lora(
                &self.be,
                &mut self.scratch,
                &s.c_kv,
                &dkv_b,
                n_tok,
                self.lora.as_ref().and_then(|l| l.layers[li].kv_b.as_ref()),
                grads.layers[li].kv_b.as_mut(),
                lscale,
                &mut dc_kv,
            )?;
            let mut dc_kv_raw = vec![0.0f32; n_tok * kvr];
            rmsnorm_rows_bwd(&s.c_kv_raw, &self.layers[li].kv_a_norm, &s.c_kv_inv, &dc_kv, n_tok, kvr, &mut dc_kv_raw);
            let kv_out = kvr + rd;
            let mut dkv_a = vec![0.0f32; n_tok * kv_out];
            for t in 0..n_tok {
                rope_cs_simple(&self.rope_inv_freq, t, &mut cos, &mut sin);
                dkv_a[t * kv_out..t * kv_out + kvr].copy_from_slice(&dc_kv_raw[t * kvr..(t + 1) * kvr]);
                let dkp = &mut dk_pe[t * rd..(t + 1) * rd];
                rope_apply_bwd(dkp, &cos, &sin);
                dkv_a[t * kv_out + kvr..(t + 1) * kv_out].copy_from_slice(dkp);
            }
            let mut dx_norm1 = vec![0.0f32; n_tok * h];
            self.layers[li].kv_a_proj.backward_lora(
                &self.be,
                &mut self.scratch,
                &s.x_norm1,
                &dkv_a,
                n_tok,
                self.lora.as_ref().and_then(|l| l.layers[li].kv_a.as_ref()),
                grads.layers[li].kv_a.as_mut(),
                lscale,
                &mut dx_norm1,
            )?;

            let mut dq_full = vec![0.0f32; n_tok * nh * qk_d];
            for t in 0..n_tok {
                rope_cs_simple(&self.rope_inv_freq, t, &mut cos, &mut sin);
                for head in 0..nh {
                    let dqr = &mut dq_rope[(t * nh + head) * rd..(t * nh + head + 1) * rd];
                    rope_apply_bwd(dqr, &cos, &sin);
                    let dst = &mut dq_full[(t * nh + head) * qk_d..(t * nh + head + 1) * qk_d];
                    dst[..nope].copy_from_slice(&dq_nope[(t * nh + head) * nope..(t * nh + head + 1) * nope]);
                    dst[nope..].copy_from_slice(dqr);
                }
            }
            match &self.layers[li].q_path {
                DevMlaQ::Lora { q_a, q_a_norm, q_b, q_lora_rank } => {
                    let mut dq_lat_norm = vec![0.0f32; n_tok * *q_lora_rank];
                    q_b.backward_lora(
                        &self.be,
                        &mut self.scratch,
                        &s.q_lat_norm,
                        &dq_full,
                        n_tok,
                        self.lora.as_ref().and_then(|l| l.layers[li].q_b.as_ref()),
                        grads.layers[li].q_b.as_mut(),
                        lscale,
                        &mut dq_lat_norm,
                    )?;
                    let mut dq_lat = vec![0.0f32; n_tok * *q_lora_rank];
                    rmsnorm_rows_bwd(&s.q_lat, q_a_norm, &s.q_lat_inv, &dq_lat_norm, n_tok, *q_lora_rank, &mut dq_lat);
                    q_a.backward_lora(
                        &self.be,
                        &mut self.scratch,
                        &s.x_norm1,
                        &dq_lat,
                        n_tok,
                        self.lora.as_ref().and_then(|l| l.layers[li].q_a.as_ref()),
                        grads.layers[li].q_a.as_mut(),
                        lscale,
                        &mut dx_norm1,
                    )?;
                }
                DevMlaQ::Direct { q_proj } => {
                    q_proj.backward_lora(
                        &self.be,
                        &mut self.scratch,
                        &s.x_norm1,
                        &dq_full,
                        n_tok,
                        self.lora.as_ref().and_then(|l| l.layers[li].q_proj.as_ref()),
                        grads.layers[li].q_proj.as_mut(),
                        lscale,
                        &mut dx_norm1,
                    )?;
                }
            }
            dh = dh_mid;
            rmsnorm_rows_bwd(&s.h_in, &self.layers[li].input_layernorm, &s.inv1, &dx_norm1, n_tok, h, &mut dh);
        }

        // AdamW step on LoRA adapters
        let lora = self.lora.as_mut().unwrap();
        let adam = self.adam.as_mut().unwrap();
        adam.step += 1;
        let bc1 = 1.0 - 0.9f32.powi(adam.step as i32);
        let bc2 = 1.0 - 0.999f32.powi(adam.step as i32);
        let mut off = 0usize;
        for (lp, lg) in lora.layers.iter_mut().zip(grads.layers.iter()) {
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
                    AdamState::update_slice(&mut p.a, &g.a, &mut adam.m[off..off + na], &mut adam.v[off..off + na], lr, weight_decay, bc1, bc2);
                    off += na;
                    let nb = p.b.len();
                    AdamState::update_slice(&mut p.b, &g.b, &mut adam.m[off..off + nb], &mut adam.v[off..off + nb], lr, weight_decay, bc1, bc2);
                    off += nb;
                }
            }
        }
        Ok(loss)
    }
}

// ----------------------------------------------------------------------------------------------- DeepSeek-V4 Backend Runner

struct DevV4Layer {
    attn_hc: HyperConnection,
    input_layernorm: Vec<f32>,
    q_a_proj: DevLinear,
    q_a_norm: Vec<f32>,
    q_b_proj: DevLinear,
    kv_a_proj: DevLinear,
    kv_a_norm: Vec<f32>,
    o_a_proj: Vec<f32>, // grouped small blocks
    o_b_proj: DevLinear,
    idx_wq: DevLinear,
    idx_wk: DevLinear,
    idx_weights: DevLinear,
    ffn_hc: HyperConnection,
    post_attention_layernorm: Vec<f32>,
    gate_weight: Vec<f32>,
    e_score_correction_bias: Vec<f32>,
    tid2eid: Option<Vec<i64>>,
    shared_experts: Option<DevMlp>,
    experts: Vec<DevMlp>,
}

/// Quantized DeepSeek-V4 runner generic over any `Backend` (`HostBackend` or `CudaBackend`).
pub struct DeepSeekV4BackendRunner<B: Backend> {
    pub be: B,
    pub cfg: DeepSeekV4Config,
    pub linear_format: LinearFormat,
    embed_tokens: Vec<f32>,
    layers: Vec<DevV4Layer>,
    norm: Vec<f32>,
    lm_head: Vec<f32>,
    rope_inv_freq: Vec<f32>,
    allocs: Vec<DPtr>,
    scratch: DevScratch,
    pub lora: Option<DeepSeekV4Lora>,
    adam: Option<AdamState>,
}

impl<B: Backend> Drop for DeepSeekV4BackendRunner<B> {
    fn drop(&mut self) {
        self.scratch.free_all(&self.be);
        for &p in &self.allocs {
            self.be.free(p);
        }
    }
}

impl<B: Backend> DeepSeekV4BackendRunner<B> {
    /// Load a DeepSeek-V4 `.hsfq` file onto `be` (device 0).
    pub fn load_hsfq(be: B, path: &Path) -> Result<Self, String> {
        be.set_device(0)?;
        let f = StFile::open(path)?;
        if f.metadata.get("format").map(|s| s.as_str()) != Some(HSFQ_DEEPSEEK_V4_FORMAT) {
            return Err(format!("{}: not a DeepSeek-V4 hsfq file", path.display()));
        }
        let cfg = DeepSeekV4Config::from_json_str(f.metadata.get("config_json").ok_or("hsfq: missing config_json")?)?;
        let linear_format = LinearFormat::parse(f.metadata.get("linear_format").map(|s| s.as_str()).unwrap_or("nf4"))?;
        let h = cfg.hidden_size;
        let nh = cfg.num_attention_heads;
        let hd = cfg.head_dim;
        let rd = cfg.qk_rope_head_dim;
        let qk_d = cfg.qk_head_dim();
        let qr = cfg.q_lora_rank;
        let hpg = nh / cfg.o_groups;

        let embed_tokens = f.read_f32("model.embed_tokens.weight")?;
        let norm = f.read_f32("model.norm.weight")?;
        let lm_head = if f.info("lm_head.weight").is_some() {
            f.read_f32("lm_head.weight")?
        } else {
            embed_tokens.clone()
        };

        let mut allocs = Vec::new();
        let mut layers = Vec::with_capacity(cfg.num_hidden_layers);
        for li in 0..cfg.num_hidden_layers {
            let p = format!("model.layers.{li}");
            let read_hc = |sub: &str| -> Result<HyperConnection, String> {
                let sc = f.read_f32(&format!("{p}.{sub}.scale"))?;
                Ok(HyperConnection {
                    hc_mult: cfg.hc_mult,
                    hidden_size: h,
                    hc_eps: cfg.hc_eps,
                    hc_sinkhorn_iters: cfg.hc_sinkhorn_iters,
                    base: f.read_f32(&format!("{p}.{sub}.base"))?,
                    fn_weight: f.read_f32(&format!("{p}.{sub}.fn"))?,
                    scale: [sc[0], sc[1], sc[2]],
                })
            };
            let attn_hc = read_hc("attn_hc")?;
            let input_layernorm = f.read_f32(&format!("{p}.input_layernorm.weight"))?;
            let q_a_proj = DevLinear::upload(&be, &read_hsfq_linear(&f, &format!("{p}.self_attn.q_a_proj.weight"), qr, h)?, &mut allocs)?;
            let q_a_norm = f.read_f32(&format!("{p}.self_attn.q_a_layernorm.weight"))?;
            let q_b_proj = DevLinear::upload(&be, &read_hsfq_linear(&f, &format!("{p}.self_attn.q_b_proj.weight"), nh * qk_d, qr)?, &mut allocs)?;
            let kv_a_proj = DevLinear::upload(&be, &read_hsfq_linear(&f, &format!("{p}.self_attn.kv_a_proj.weight"), hd + rd, h)?, &mut allocs)?;
            let kv_a_norm = f.read_f32(&format!("{p}.self_attn.kv_a_layernorm.weight"))?;
            let o_a_proj = read_hsfq_linear(&f, &format!("{p}.self_attn.o_a_proj.weight"), cfg.o_lora_rank, hpg * hd)?.to_f32();
            let o_b_proj = DevLinear::upload(&be, &read_hsfq_linear(&f, &format!("{p}.self_attn.o_b_proj.weight"), h, cfg.o_lora_rank)?, &mut allocs)?;
            let idx_wq = DevLinear::upload(&be, &read_hsfq_linear(&f, &format!("{p}.self_attn.indexer.wq.weight"), cfg.index_n_heads * cfg.index_head_dim, qr)?, &mut allocs)?;
            let idx_wk = DevLinear::upload(&be, &read_hsfq_linear(&f, &format!("{p}.self_attn.indexer.wk.weight"), cfg.index_head_dim, h)?, &mut allocs)?;
            let idx_weights = DevLinear::upload(&be, &read_hsfq_linear(&f, &format!("{p}.self_attn.indexer.weights_proj.weight"), cfg.index_n_heads, h)?, &mut allocs)?;
            let ffn_hc = read_hc("ffn_hc")?;
            let post_attention_layernorm = f.read_f32(&format!("{p}.post_attention_layernorm.weight"))?;
            let gate_weight = f.read_f32(&format!("{p}.mlp.gate.weight"))?;
            let e_score_correction_bias = f.read_f32(&format!("{p}.mlp.gate.e_score_correction_bias"))?;
            let tid_name = format!("{p}.mlp.tid2eid");
            let tid2eid = if f.info(&tid_name).is_some() {
                Some(f.read_i64(&tid_name)?)
            } else {
                None
            };
            let shared_experts = if cfg.n_shared_experts > 0 {
                let sim = cfg.n_shared_experts * cfg.moe_intermediate_size;
                Some(DevMlp {
                    gate_proj: DevLinear::upload(&be, &read_hsfq_linear(&f, &format!("{p}.mlp.shared_experts.gate_proj.weight"), sim, h)?, &mut allocs)?,
                    up_proj: DevLinear::upload(&be, &read_hsfq_linear(&f, &format!("{p}.mlp.shared_experts.up_proj.weight"), sim, h)?, &mut allocs)?,
                    down_proj: DevLinear::upload(&be, &read_hsfq_linear(&f, &format!("{p}.mlp.shared_experts.down_proj.weight"), h, sim)?, &mut allocs)?,
                })
            } else {
                None
            };
            let im = cfg.moe_intermediate_size;
            let mut experts = Vec::with_capacity(cfg.n_routed_experts);
            for ei in 0..cfg.n_routed_experts {
                experts.push(DevMlp {
                    gate_proj: DevLinear::upload(&be, &read_hsfq_linear(&f, &format!("{p}.mlp.experts.{ei}.gate_proj.weight"), im, h)?, &mut allocs)?,
                    up_proj: DevLinear::upload(&be, &read_hsfq_linear(&f, &format!("{p}.mlp.experts.{ei}.up_proj.weight"), im, h)?, &mut allocs)?,
                    down_proj: DevLinear::upload(&be, &read_hsfq_linear(&f, &format!("{p}.mlp.experts.{ei}.down_proj.weight"), h, im)?, &mut allocs)?,
                });
            }
            layers.push(DevV4Layer {
                attn_hc, input_layernorm, q_a_proj, q_a_norm, q_b_proj, kv_a_proj, kv_a_norm,
                o_a_proj, o_b_proj, idx_wq, idx_wk, idx_weights, ffn_hc, post_attention_layernorm,
                gate_weight, e_score_correction_bias, tid2eid, shared_experts, experts,
            });
        }

        let rope_inv_freq = rope_inv_freq_yarn(
            rd,
            cfg.rope_theta,
            cfg.rope_yarn_factor,
            cfg.rope_original_max_position_embeddings,
        );
        Ok(Self {
            be,
            cfg,
            linear_format,
            embed_tokens,
            layers,
            norm,
            lm_head,
            rope_inv_freq,
            allocs,
            scratch: DevScratch::new(),
            lora: None,
            adam: None,
        })
    }

    /// Number of quantized (NF4 or MXFP4) device-resident linear layers currently loaded.
    pub fn quantized_linear_count(&self) -> usize {
        let is_q = |l: &DevLinear| matches!(l.storage, DevStorage::Nf4 { .. } | DevStorage::MxFp4 { .. });
        let mut n = 0;
        for l in &self.layers {
            n += usize::from(is_q(&l.q_a_proj))
                + usize::from(is_q(&l.q_b_proj))
                + usize::from(is_q(&l.kv_a_proj))
                + usize::from(is_q(&l.o_b_proj))
                + usize::from(is_q(&l.idx_wq))
                + usize::from(is_q(&l.idx_wk))
                + usize::from(is_q(&l.idx_weights));
            if let Some(ref sh) = l.shared_experts {
                n += usize::from(is_q(&sh.gate_proj)) + usize::from(is_q(&sh.up_proj)) + usize::from(is_q(&sh.down_proj));
            }
            for ex in &l.experts {
                n += usize::from(is_q(&ex.gate_proj)) + usize::from(is_q(&ex.up_proj)) + usize::from(is_q(&ex.down_proj));
            }
        }
        n
    }

    /// Initialize QLoRA adapters + AdamW optimizer state for DeepSeek-V4.
    pub fn init_lora(&mut self, r: usize, alpha: f32, seed: u64) {
        let mut rng = Rng::new(seed);
        let set = DeepSeekV4Lora::init(&self.cfg, r, alpha, &mut rng);
        let mut total = 0;
        for l in &set.layers {
            for ad in [&l.q_a, &l.q_b, &l.kv_a, &l.o_b].into_iter().flatten() {
                total += ad.a.len() + ad.b.len();
            }
        }
        self.lora = Some(set);
        self.adam = Some(AdamState::new(total));
    }

    fn embed_streams(&self, tokens: &[u32]) -> Vec<f32> {
        let h = self.cfg.hidden_size;
        let m = self.cfg.hc_mult;
        let mut out = vec![0.0f32; tokens.len() * m * h];
        for (t, &tok) in tokens.iter().enumerate() {
            let emb = &self.embed_tokens[tok as usize * h..(tok as usize + 1) * h];
            for s in 0..m {
                out[(t * m + s) * h..(t * m + s + 1) * h].copy_from_slice(emb);
            }
        }
        out
    }

    fn collapse_streams(&self, streams: &[f32], n_tok: usize) -> Vec<f32> {
        let h = self.cfg.hidden_size;
        let m = self.cfg.hc_mult;
        let inv_m = 1.0 / m as f32;
        let mut out = vec![0.0f32; n_tok * h];
        for t in 0..n_tok {
            let dst = &mut out[t * h..(t + 1) * h];
            for s in 0..m {
                let src = &streams[(t * m + s) * h..(t * m + s + 1) * h];
                for d in 0..h {
                    dst[d] += src[d] * inv_m;
                }
            }
        }
        out
    }

    fn select_topk(&self, q_idx_row: &[f32], w_idx_row: &[f32], k_idx_all: &[f32], pos_q: usize) -> Vec<usize> {
        let causal_len = pos_q + 1;
        if self.cfg.index_topk == 0 || causal_len <= self.cfg.index_topk {
            return (0..causal_len).collect();
        }
        let ih = self.cfg.index_n_heads;
        let id = self.cfg.index_head_dim;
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
        scores.truncate(self.cfg.index_topk);
        let mut sel: Vec<usize> = scores.into_iter().map(|(s, _)| s).collect();
        sel.sort_unstable();
        sel
    }

    fn csa_forward(&mut self, li: usize, x: &[f32], n_tok: usize, cache: Option<&mut CsaKvCache>) -> BResult<Vec<f32>> {
        let nh = self.cfg.num_attention_heads;
        let hd = self.cfg.head_dim;
        let rd = self.cfg.qk_rope_head_dim;
        let qk_d = hd + rd;
        let qr = self.cfg.q_lora_rank;
        let start_pos = cache.as_ref().map_or(0, |c| c.seq_len);
        let lscale = self.lora.as_ref().map_or(0.0, |l| l.scale());

        let qa_ad = self.lora.as_ref().and_then(|l| l.layers[li].q_a.as_ref());
        let qb_ad = self.lora.as_ref().and_then(|l| l.layers[li].q_b.as_ref());
        let kva_ad = self.lora.as_ref().and_then(|l| l.layers[li].kv_a.as_ref());
        let ob_ad = self.lora.as_ref().and_then(|l| l.layers[li].o_b.as_ref());

        let q_lat = self.layers[li].q_a_proj.forward_lora(&self.be, &mut self.scratch, x, n_tok, qa_ad, lscale)?;
        let mut q_lat_norm = vec![0.0f32; n_tok * qr];
        let mut inv = vec![0.0f32; n_tok];
        rmsnorm_rows(&q_lat, &self.layers[li].q_a_norm, n_tok, qr, self.cfg.rms_norm_eps, &mut q_lat_norm, &mut inv);
        let q_full = self.layers[li].q_b_proj.forward_lora(&self.be, &mut self.scratch, &q_lat_norm, n_tok, qb_ad, lscale)?;

        let mut q_nope = vec![0.0f32; n_tok * nh * hd];
        let mut q_rope = vec![0.0f32; n_tok * nh * rd];
        let mut cos = vec![0.0f32; rd / 2];
        let mut sin = vec![0.0f32; rd / 2];
        for t in 0..n_tok {
            rope_cs_simple(&self.rope_inv_freq, start_pos + t, &mut cos, &mut sin);
            for head in 0..nh {
                let src = &q_full[(t * nh + head) * qk_d..(t * nh + head + 1) * qk_d];
                q_nope[(t * nh + head) * hd..(t * nh + head + 1) * hd].copy_from_slice(&src[..hd]);
                let qrv = &mut q_rope[(t * nh + head) * rd..(t * nh + head + 1) * rd];
                qrv.copy_from_slice(&src[hd..]);
                rope_apply(qrv, &cos, &sin);
            }
        }

        let kv_a = self.layers[li].kv_a_proj.forward_lora(&self.be, &mut self.scratch, x, n_tok, kva_ad, lscale)?;
        let kv_out = hd + rd;
        let mut c_kv_raw = vec![0.0f32; n_tok * hd];
        let mut k_pe_new = vec![0.0f32; n_tok * rd];
        for t in 0..n_tok {
            rope_cs_simple(&self.rope_inv_freq, start_pos + t, &mut cos, &mut sin);
            c_kv_raw[t * hd..(t + 1) * hd].copy_from_slice(&kv_a[t * kv_out..t * kv_out + hd]);
            let kp = &mut k_pe_new[t * rd..(t + 1) * rd];
            kp.copy_from_slice(&kv_a[t * kv_out + hd..(t + 1) * kv_out]);
            rope_apply(kp, &cos, &sin);
        }
        let mut c_kv_new = vec![0.0f32; n_tok * hd];
        rmsnorm_rows(&c_kv_raw, &self.layers[li].kv_a_norm, n_tok, hd, self.cfg.rms_norm_eps, &mut c_kv_new, &mut inv);

        let q_idx = self.layers[li].idx_wq.forward(&self.be, &mut self.scratch, &q_lat_norm, n_tok)?;
        let k_idx_new = self.layers[li].idx_wk.forward(&self.be, &mut self.scratch, x, n_tok)?;
        let w_idx = self.layers[li].idx_weights.forward(&self.be, &mut self.scratch, x, n_tok)?;

        let (c_kv_all, k_pe_all, k_idx_all) = if let Some(c) = cache {
            let ed = c.entry_dim();
            let id = self.cfg.index_head_dim;
            let mut packed = vec![0.0f32; n_tok * ed];
            for t in 0..n_tok {
                let row = &mut packed[t * ed..(t + 1) * ed];
                row[..hd].copy_from_slice(&c_kv_new[t * hd..(t + 1) * hd]);
                row[hd..hd + rd].copy_from_slice(&k_pe_new[t * rd..(t + 1) * rd]);
                row[hd + rd..].copy_from_slice(&k_idx_new[t * id..(t + 1) * id]);
            }
            c.append(li, &packed);
            let total = start_pos + n_tok;
            let buf = &c.layers[li];
            let mut ck = vec![0.0f32; total * hd];
            let mut kp = vec![0.0f32; total * rd];
            let mut ki = vec![0.0f32; total * id];
            for s in 0..total {
                let row = &buf[s * ed..(s + 1) * ed];
                ck[s * hd..(s + 1) * hd].copy_from_slice(&row[..hd]);
                kp[s * rd..(s + 1) * rd].copy_from_slice(&row[hd..hd + rd]);
                ki[s * id..(s + 1) * id].copy_from_slice(&row[hd + rd..]);
            }
            (ck, kp, ki)
        } else {
            (c_kv_new, k_pe_new, k_idx_new)
        };

        let attn_scale = 1.0 / (qk_d as f32).sqrt();
        let mut ctx = vec![0.0f32; n_tok * nh * hd];
        let ih = self.cfg.index_n_heads;
        let id = self.cfg.index_head_dim;
        for t in 0..n_tok {
            let sel = self.select_topk(
                &q_idx[t * ih * id..(t + 1) * ih * id],
                &w_idx[t * ih..(t + 1) * ih],
                &k_idx_all,
                start_pos + t,
            );
            for head in 0..nh {
                let qn = &q_nope[(t * nh + head) * hd..(t * nh + head + 1) * hd];
                let qrv = &q_rope[(t * nh + head) * rd..(t * nh + head + 1) * rd];
                let mut scores = vec![0.0f32; sel.len()];
                let mut mx = f32::NEG_INFINITY;
                for (idx, &s) in sel.iter().enumerate() {
                    let kv_s = &c_kv_all[s * hd..(s + 1) * hd];
                    let kp_s = &k_pe_all[s * rd..(s + 1) * rd];
                    let mut dot = 0.0f32;
                    for d in 0..hd {
                        dot += qn[d] * kv_s[d];
                    }
                    for d in 0..rd {
                        dot += qrv[d] * kp_s[d];
                    }
                    let sc = dot * attn_scale;
                    scores[idx] = sc;
                    if sc > mx {
                        mx = sc;
                    }
                }
                let mut se = 0.0f32;
                for sc in &mut scores {
                    *sc = (*sc - mx).exp();
                    se += *sc;
                }
                let inv_e = 1.0 / se;
                let dst = &mut ctx[(t * nh + head) * hd..(t * nh + head + 1) * hd];
                for (idx, &s) in sel.iter().enumerate() {
                    let p = scores[idx] * inv_e;
                    let kv_s = &c_kv_all[s * hd..(s + 1) * hd];
                    for d in 0..hd {
                        dst[d] += p * kv_s[d];
                    }
                }
            }
        }

        let g = self.cfg.o_groups;
        let hpg = nh / g;
        let g_in = hpg * hd;
        let g_rank = self.cfg.o_lora_rank / g;
        let mut o_lat = vec![0.0f32; n_tok * self.cfg.o_lora_rank];
        for grp in 0..g {
            let mut x_grp = vec![0.0f32; n_tok * g_in];
            for t in 0..n_tok {
                x_grp[t * g_in..(t + 1) * g_in]
                    .copy_from_slice(&ctx[t * nh * hd + grp * g_in..t * nh * hd + (grp + 1) * g_in]);
            }
            let w_grp = &self.layers[li].o_a_proj[grp * g_rank * g_in..(grp + 1) * g_rank * g_in];
            let mut y_grp = vec![0.0f32; n_tok * g_rank];
            sgemm(false, true, n_tok, g_rank, g_in, 1.0, &x_grp, w_grp, 0.0, &mut y_grp);
            for t in 0..n_tok {
                o_lat[t * self.cfg.o_lora_rank + grp * g_rank..t * self.cfg.o_lora_rank + (grp + 1) * g_rank]
                    .copy_from_slice(&y_grp[t * g_rank..(t + 1) * g_rank]);
            }
        }
        self.layers[li].o_b_proj.forward_lora(&self.be, &mut self.scratch, &o_lat, n_tok, ob_ad, lscale)
    }

    fn moe_forward(&mut self, li: usize, x: &[f32], tokens: &[u32], n_tok: usize) -> BResult<(Vec<f32>, Vec<usize>, Vec<f32>, Vec<f32>, Vec<f32>)> {
        let h = self.cfg.hidden_size;
        let e = self.cfg.n_routed_experts;
        let k = self.cfg.num_experts_per_tok;
        let mut raw_logits = vec![0.0f32; n_tok * e];
        sgemm(false, true, n_tok, e, h, 1.0, x, &self.layers[li].gate_weight, 0.0, &mut raw_logits);
        let mut scores = vec![0.0f32; n_tok * e];
        for t in 0..n_tok {
            let lr = &raw_logits[t * e..(t + 1) * e];
            let sr = &mut scores[t * e..(t + 1) * e];
            match self.cfg.scoring_func {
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
                    let mx = lr.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                    let mut se = 0.0f32;
                    for i in 0..e {
                        sr[i] = (lr[i] - mx).exp();
                        se += sr[i];
                    }
                    let inv = 1.0 / se;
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
            if let Some(ref tbl) = self.layers[li].tid2eid {
                let tid = tokens[t] as usize;
                for j in 0..k {
                    let eid = (tbl[tid * k + j].rem_euclid(e as i64)) as usize;
                    indices[t * k + j] = eid;
                    weights[t * k + j] = sr[eid];
                }
            } else {
                let mut cands: Vec<(usize, f32)> = (0..e)
                    .map(|i| (i, sr[i] + self.layers[li].e_score_correction_bias[i]))
                    .collect();
                cands.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(Ordering::Equal).then(a.0.cmp(&b.0)));
                for j in 0..k {
                    let eid = cands[j].0;
                    indices[t * k + j] = eid;
                    weights[t * k + j] = sr[eid];
                }
            }
            if self.cfg.norm_topk_prob && k > 1 {
                let sum: f32 = weights[t * k..(t + 1) * k].iter().sum();
                let denom = sum + 1e-20;
                for j in 0..k {
                    weights[t * k + j] = (weights[t * k + j] / denom) * self.cfg.routed_scaling_factor;
                }
            } else {
                for j in 0..k {
                    weights[t * k + j] *= self.cfg.routed_scaling_factor;
                }
            }
        }

        let mut out = if let Some(ref sh) = self.layers[li].shared_experts {
            sh.forward(&self.be, &mut self.scratch, x, n_tok)?
        } else {
            vec![0.0f32; n_tok * h]
        };
        for t in 0..n_tok {
            let xt = &x[t * h..(t + 1) * h];
            for j in 0..k {
                let eid = indices[t * k + j];
                let w = weights[t * k + j];
                let y = self.layers[li].experts[eid].forward(&self.be, &mut self.scratch, xt, 1)?;
                for d in 0..h {
                    out[t * h + d] += w * y[d];
                }
            }
        }
        Ok((out, indices, weights, raw_logits, scores))
    }

    /// Full-sequence quantized forward pass returning logits `[tokens.len(), vocab_size]`.
    pub fn forward(&mut self, tokens: &[u32]) -> BResult<Vec<f32>> {
        self.be.set_device(0)?;
        let n_tok = tokens.len();
        let h = self.cfg.hidden_size;
        let mut streams = self.embed_streams(tokens);
        let mut x_norm = vec![0.0f32; n_tok * h];
        let mut inv = vec![0.0f32; n_tok];

        for li in 0..self.cfg.num_hidden_layers {
            let (attn_in, _, h_post1, h_res1) = self.layers[li].attn_hc.pre_forward(&streams, n_tok);
            rmsnorm_rows(&attn_in, &self.layers[li].input_layernorm, n_tok, h, self.cfg.rms_norm_eps, &mut x_norm, &mut inv);
            let attn_out = self.csa_forward(li, &x_norm, n_tok, None)?;
            streams = self.layers[li].attn_hc.post_forward(&streams, &attn_out, &h_post1, &h_res1, n_tok);

            let (ffn_in, _, h_post2, h_res2) = self.layers[li].ffn_hc.pre_forward(&streams, n_tok);
            rmsnorm_rows(&ffn_in, &self.layers[li].post_attention_layernorm, n_tok, h, self.cfg.rms_norm_eps, &mut x_norm, &mut inv);
            let (ffn_out, _, _, _, _) = self.moe_forward(li, &x_norm, tokens, n_tok)?;
            streams = self.layers[li].ffn_hc.post_forward(&streams, &ffn_out, &h_post2, &h_res2, n_tok);
        }

        let hidden = self.collapse_streams(&streams, n_tok);
        rmsnorm_rows(&hidden, &self.norm, n_tok, h, self.cfg.rms_norm_eps, &mut x_norm, &mut inv);
        let mut logits = vec![0.0f32; n_tok * self.cfg.vocab_size];
        sgemm(false, true, n_tok, self.cfg.vocab_size, h, 1.0, &x_norm, &self.lm_head, 0.0, &mut logits);
        Ok(logits)
    }

    /// Incremental quantized forward pass using compressed `CsaKvCache`.
    pub fn forward_with_cache(&mut self, tokens: &[u32], cache: &mut CsaKvCache) -> BResult<Vec<f32>> {
        self.be.set_device(0)?;
        let n_tok = tokens.len();
        let h = self.cfg.hidden_size;
        let mut streams = self.embed_streams(tokens);
        let mut x_norm = vec![0.0f32; n_tok * h];
        let mut inv = vec![0.0f32; n_tok];

        for li in 0..self.cfg.num_hidden_layers {
            let (attn_in, _, h_post1, h_res1) = self.layers[li].attn_hc.pre_forward(&streams, n_tok);
            rmsnorm_rows(&attn_in, &self.layers[li].input_layernorm, n_tok, h, self.cfg.rms_norm_eps, &mut x_norm, &mut inv);
            let attn_out = self.csa_forward(li, &x_norm, n_tok, Some(cache))?;
            streams = self.layers[li].attn_hc.post_forward(&streams, &attn_out, &h_post1, &h_res1, n_tok);

            let (ffn_in, _, h_post2, h_res2) = self.layers[li].ffn_hc.pre_forward(&streams, n_tok);
            rmsnorm_rows(&ffn_in, &self.layers[li].post_attention_layernorm, n_tok, h, self.cfg.rms_norm_eps, &mut x_norm, &mut inv);
            let (ffn_out, _, _, _, _) = self.moe_forward(li, &x_norm, tokens, n_tok)?;
            streams = self.layers[li].ffn_hc.post_forward(&streams, &ffn_out, &h_post2, &h_res2, n_tok);
        }
        cache.advance(n_tok);

        let hidden = self.collapse_streams(&streams, n_tok);
        rmsnorm_rows(&hidden, &self.norm, n_tok, h, self.cfg.rms_norm_eps, &mut x_norm, &mut inv);
        let mut logits = vec![0.0f32; n_tok * self.cfg.vocab_size];
        sgemm(false, true, n_tok, self.cfg.vocab_size, h, 1.0, &x_norm, &self.lm_head, 0.0, &mut logits);
        Ok(logits)
    }

    /// Autoregressive quantized generation with optional logits processor (e.g. JSON schema constraint).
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
        if prompt.is_empty() {
            return Err("deepseek_v4 runner: empty prompt".into());
        }
        if max_new == 0 {
            return Ok(Vec::new());
        }
        let v = self.cfg.vocab_size;
        let mut cache = CsaKvCache::new(&self.cfg);
        let mut rng = Rng::new(seed);
        let mut history: Vec<i32> = prompt.iter().map(|&t| t as i32).collect();
        let mut logits = self.forward_with_cache(prompt, &mut cache)?;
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
                logits = self.forward_with_cache(&[next], &mut cache)?;
            }
        }
        Ok(generated)
    }

    /// Run one DeepSeek-V4 QLoRA SFT step (quantized forward + backward via `nf4_bwd`/`mxfp4_bwd` + AdamW).
    pub fn sft_step(&mut self, tokens: &[u32], targets: &[i32], lr: f32, weight_decay: f32) -> BResult<f32> {
        self.be.set_device(0)?;
        if self.lora.is_none() {
            return Err("sft_step: call init_lora first".into());
        }
        let n_tok = tokens.len();
        let h = self.cfg.hidden_size;
        let m = self.cfg.hc_mult;
        let v = self.cfg.vocab_size;
        let nh = self.cfg.num_attention_heads;
        let hd = self.cfg.head_dim;
        let rd = self.cfg.qk_rope_head_dim;
        let qk_d = hd + rd;
        let qr = self.cfg.q_lora_rank;
        let lscale = self.lora.as_ref().unwrap().scale();

        struct V4Saved {
            h_pre1: Vec<f32>,
            h_post1: Vec<f32>,
            h_res1: Vec<f32>,
            attn_in: Vec<f32>,
            inv1: Vec<f32>,
            x_norm1: Vec<f32>,
            q_lat: Vec<f32>,
            q_lat_inv: Vec<f32>,
            q_lat_norm: Vec<f32>,
            q_nope: Vec<f32>,
            q_rope: Vec<f32>,
            c_kv_raw: Vec<f32>,
            c_kv_inv: Vec<f32>,
            c_kv: Vec<f32>,
            k_pe: Vec<f32>,
            selected: Vec<Vec<usize>>,
            probs: Vec<Vec<f32>>,
            o_lat: Vec<f32>,
            h_pre2: Vec<f32>,
            h_post2: Vec<f32>,
            h_res2: Vec<f32>,
            ffn_in: Vec<f32>,
            inv2: Vec<f32>,
            x_norm2: Vec<f32>,
            indices: Vec<usize>,
            weights: Vec<f32>,
            raw_logits: Vec<f32>,
            scores: Vec<f32>,
        }

        let mut streams = self.embed_streams(tokens);
        let mut saved = Vec::with_capacity(self.cfg.num_hidden_layers);
        let mut cos = vec![0.0f32; rd / 2];
        let mut sin = vec![0.0f32; rd / 2];
        let attn_scale = 1.0 / (qk_d as f32).sqrt();
        let g = self.cfg.o_groups;
        let hpg = nh / g;
        let g_in = hpg * hd;
        let g_rank = self.cfg.o_lora_rank / g;

        for li in 0..self.cfg.num_hidden_layers {
            let (attn_in, h_pre1, h_post1, h_res1) = self.layers[li].attn_hc.pre_forward(&streams, n_tok);
            let mut x_norm1 = vec![0.0f32; n_tok * h];
            let mut inv1 = vec![0.0f32; n_tok];
            rmsnorm_rows(&attn_in, &self.layers[li].input_layernorm, n_tok, h, self.cfg.rms_norm_eps, &mut x_norm1, &mut inv1);

            let qa_ad = self.lora.as_ref().and_then(|l| l.layers[li].q_a.as_ref());
            let qb_ad = self.lora.as_ref().and_then(|l| l.layers[li].q_b.as_ref());
            let kva_ad = self.lora.as_ref().and_then(|l| l.layers[li].kv_a.as_ref());
            let ob_ad = self.lora.as_ref().and_then(|l| l.layers[li].o_b.as_ref());

            let q_lat = self.layers[li].q_a_proj.forward_lora(&self.be, &mut self.scratch, &x_norm1, n_tok, qa_ad, lscale)?;
            let mut q_lat_norm = vec![0.0f32; n_tok * qr];
            let mut q_lat_inv = vec![0.0f32; n_tok];
            rmsnorm_rows(&q_lat, &self.layers[li].q_a_norm, n_tok, qr, self.cfg.rms_norm_eps, &mut q_lat_norm, &mut q_lat_inv);
            let q_full = self.layers[li].q_b_proj.forward_lora(&self.be, &mut self.scratch, &q_lat_norm, n_tok, qb_ad, lscale)?;

            let mut q_nope = vec![0.0f32; n_tok * nh * hd];
            let mut q_rope = vec![0.0f32; n_tok * nh * rd];
            for t in 0..n_tok {
                rope_cs_simple(&self.rope_inv_freq, t, &mut cos, &mut sin);
                for head in 0..nh {
                    let src = &q_full[(t * nh + head) * qk_d..(t * nh + head + 1) * qk_d];
                    q_nope[(t * nh + head) * hd..(t * nh + head + 1) * hd].copy_from_slice(&src[..hd]);
                    let qrv = &mut q_rope[(t * nh + head) * rd..(t * nh + head + 1) * rd];
                    qrv.copy_from_slice(&src[hd..]);
                    rope_apply(qrv, &cos, &sin);
                }
            }

            let kv_a = self.layers[li].kv_a_proj.forward_lora(&self.be, &mut self.scratch, &x_norm1, n_tok, kva_ad, lscale)?;
            let kv_out = hd + rd;
            let mut c_kv_raw = vec![0.0f32; n_tok * hd];
            let mut k_pe = vec![0.0f32; n_tok * rd];
            for t in 0..n_tok {
                rope_cs_simple(&self.rope_inv_freq, t, &mut cos, &mut sin);
                c_kv_raw[t * hd..(t + 1) * hd].copy_from_slice(&kv_a[t * kv_out..t * kv_out + hd]);
                let kp = &mut k_pe[t * rd..(t + 1) * rd];
                kp.copy_from_slice(&kv_a[t * kv_out + hd..(t + 1) * kv_out]);
                rope_apply(kp, &cos, &sin);
            }
            let mut c_kv = vec![0.0f32; n_tok * hd];
            let mut c_kv_inv = vec![0.0f32; n_tok];
            rmsnorm_rows(&c_kv_raw, &self.layers[li].kv_a_norm, n_tok, hd, self.cfg.rms_norm_eps, &mut c_kv, &mut c_kv_inv);

            let q_idx = self.layers[li].idx_wq.forward(&self.be, &mut self.scratch, &q_lat_norm, n_tok)?;
            let k_idx = self.layers[li].idx_wk.forward(&self.be, &mut self.scratch, &x_norm1, n_tok)?;
            let w_idx = self.layers[li].idx_weights.forward(&self.be, &mut self.scratch, &x_norm1, n_tok)?;

            let mut ctx = vec![0.0f32; n_tok * nh * hd];
            let mut selected = Vec::with_capacity(n_tok);
            let mut probs = Vec::with_capacity(n_tok * nh);
            let ih = self.cfg.index_n_heads;
            let id = self.cfg.index_head_dim;
            for t in 0..n_tok {
                let sel = self.select_topk(&q_idx[t * ih * id..(t + 1) * ih * id], &w_idx[t * ih..(t + 1) * ih], &k_idx, t);
                for head in 0..nh {
                    let qn = &q_nope[(t * nh + head) * hd..(t * nh + head + 1) * hd];
                    let qrv = &q_rope[(t * nh + head) * rd..(t * nh + head + 1) * rd];
                    let mut scs = vec![0.0f32; sel.len()];
                    let mut mx = f32::NEG_INFINITY;
                    for (idx, &ss) in sel.iter().enumerate() {
                        let kv_s = &c_kv[ss * hd..(ss + 1) * hd];
                        let kp_s = &k_pe[ss * rd..(ss + 1) * rd];
                        let mut dot = 0.0f32;
                        for d in 0..hd {
                            dot += qn[d] * kv_s[d];
                        }
                        for d in 0..rd {
                            dot += qrv[d] * kp_s[d];
                        }
                        scs[idx] = dot * attn_scale;
                        if scs[idx] > mx {
                            mx = scs[idx];
                        }
                    }
                    let mut se = 0.0f32;
                    for sc in &mut scs {
                        *sc = (*sc - mx).exp();
                        se += *sc;
                    }
                    let inv_e = 1.0 / se;
                    for sc in &mut scs {
                        *sc *= inv_e;
                    }
                    let dst = &mut ctx[(t * nh + head) * hd..(t * nh + head + 1) * hd];
                    for (idx, &ss) in sel.iter().enumerate() {
                        let p = scs[idx];
                        let kv_s = &c_kv[ss * hd..(ss + 1) * hd];
                        for d in 0..hd {
                            dst[d] += p * kv_s[d];
                        }
                    }
                    probs.push(scs);
                }
                selected.push(sel);
            }

            let mut o_lat = vec![0.0f32; n_tok * self.cfg.o_lora_rank];
            for grp in 0..g {
                let mut x_grp = vec![0.0f32; n_tok * g_in];
                for t in 0..n_tok {
                    x_grp[t * g_in..(t + 1) * g_in].copy_from_slice(&ctx[t * nh * hd + grp * g_in..t * nh * hd + (grp + 1) * g_in]);
                }
                let w_grp = &self.layers[li].o_a_proj[grp * g_rank * g_in..(grp + 1) * g_rank * g_in];
                let mut y_grp = vec![0.0f32; n_tok * g_rank];
                sgemm(false, true, n_tok, g_rank, g_in, 1.0, &x_grp, w_grp, 0.0, &mut y_grp);
                for t in 0..n_tok {
                    o_lat[t * self.cfg.o_lora_rank + grp * g_rank..t * self.cfg.o_lora_rank + (grp + 1) * g_rank]
                        .copy_from_slice(&y_grp[t * g_rank..(t + 1) * g_rank]);
                }
            }
            let attn_out = self.layers[li].o_b_proj.forward_lora(&self.be, &mut self.scratch, &o_lat, n_tok, ob_ad, lscale)?;
            streams = self.layers[li].attn_hc.post_forward(&streams, &attn_out, &h_post1, &h_res1, n_tok);

            let (ffn_in, h_pre2, h_post2, h_res2) = self.layers[li].ffn_hc.pre_forward(&streams, n_tok);
            let mut x_norm2 = vec![0.0f32; n_tok * h];
            let mut inv2 = vec![0.0f32; n_tok];
            rmsnorm_rows(&ffn_in, &self.layers[li].post_attention_layernorm, n_tok, h, self.cfg.rms_norm_eps, &mut x_norm2, &mut inv2);
            let (ffn_out, indices, weights, raw_logits, scores) = self.moe_forward(li, &x_norm2, tokens, n_tok)?;
            streams = self.layers[li].ffn_hc.post_forward(&streams, &ffn_out, &h_post2, &h_res2, n_tok);

            saved.push(V4Saved {
                h_pre1, h_post1, h_res1, attn_in, inv1, x_norm1, q_lat, q_lat_inv, q_lat_norm,
                q_nope, q_rope, c_kv_raw, c_kv_inv, c_kv, k_pe, selected, probs, o_lat,
                h_pre2, h_post2, h_res2, ffn_in, inv2, x_norm2, indices, weights, raw_logits, scores,
            });
        }

        let hidden = self.collapse_streams(&streams, n_tok);
        let mut h_final = vec![0.0f32; n_tok * h];
        let mut inv_final = vec![0.0f32; n_tok];
        rmsnorm_rows(&hidden, &self.norm, n_tok, h, self.cfg.rms_norm_eps, &mut h_final, &mut inv_final);
        let mut logits = vec![0.0f32; n_tok * v];
        sgemm(false, true, n_tok, v, h, 1.0, &h_final, &self.lm_head, 0.0, &mut logits);
        let (loss, dlogits) = cross_entropy(&logits, targets, v, -100);

        let mut dh_final = vec![0.0f32; n_tok * h];
        sgemm(false, false, n_tok, h, v, 1.0, &dlogits, &self.lm_head, 0.0, &mut dh_final);
        let mut dh = vec![0.0f32; n_tok * h];
        rmsnorm_rows_bwd(&hidden, &self.norm, &inv_final, &dh_final, n_tok, h, &mut dh);

        let inv_m = 1.0 / m as f32;
        let mut dstreams = vec![0.0f32; n_tok * m * h];
        for t in 0..n_tok {
            for s in 0..m {
                for d in 0..h {
                    dstreams[(t * m + s) * h + d] = dh[t * h + d] * inv_m;
                }
            }
        }

        let mut grads = self.lora.as_ref().unwrap().zeros_like();
        let e = self.cfg.n_routed_experts;
        let k = self.cfg.num_experts_per_tok;

        for li in (0..self.cfg.num_hidden_layers).rev() {
            let s = &saved[li];
            // FFN dy from mHC post
            let mut dffn_out = vec![0.0f32; n_tok * h];
            for t in 0..n_tok {
                for i in 0..m {
                    let wp = s.h_post2[t * m + i];
                    let dso = &dstreams[(t * m + i) * h..(t * m + i + 1) * h];
                    for d in 0..h {
                        dffn_out[t * h + d] += wp * dso[d];
                    }
                }
            }
            let mut dx_norm2 = vec![0.0f32; n_tok * h];
            if let Some(ref sh) = self.layers[li].shared_experts {
                sh.backward(&self.be, &mut self.scratch, &s.x_norm2, &dffn_out, n_tok, &mut dx_norm2)?;
            }
            let mut dgate_l = vec![0.0f32; n_tok * e];
            let mut scaled_dout = vec![0.0f32; h];
            let mut dw = vec![0.0f32; k];
            let mut dsc = vec![0.0f32; k];
            for t in 0..n_tok {
                let xt = &s.x_norm2[t * h..(t + 1) * h];
                let dxt = &mut dx_norm2[t * h..(t + 1) * h];
                let dt = &dffn_out[t * h..(t + 1) * h];
                for j in 0..k {
                    let eid = s.indices[t * k + j];
                    let w = s.weights[t * k + j];
                    let y = self.layers[li].experts[eid].forward(&self.be, &mut self.scratch, xt, 1)?;
                    let mut d = 0.0f32;
                    for i in 0..h {
                        d += dt[i] * y[i];
                        scaled_dout[i] = dt[i] * w;
                    }
                    dw[j] = d;
                    self.layers[li].experts[eid].backward(&self.be, &mut self.scratch, xt, &scaled_dout, 1, dxt)?;
                }
                let sc_row = &s.scores[t * e..(t + 1) * e];
                let lr_row = &s.raw_logits[t * e..(t + 1) * e];
                if self.cfg.norm_topk_prob && k > 1 {
                    let sum_s: f32 = (0..k).map(|j| sc_row[s.indices[t * k + j]]).sum();
                    let denom = sum_s + 1e-20;
                    let dot_ws: f32 = (0..k)
                        .map(|j| dw[j] * self.cfg.routed_scaling_factor * (sc_row[s.indices[t * k + j]] / denom))
                        .sum();
                    for j in 0..k {
                        dsc[j] = (dw[j] * self.cfg.routed_scaling_factor - dot_ws) / denom;
                    }
                } else {
                    for j in 0..k {
                        dsc[j] = dw[j] * self.cfg.routed_scaling_factor;
                    }
                }
                let dl = &mut dgate_l[t * e..(t + 1) * e];
                match self.cfg.scoring_func {
                    V4ScoringFunc::SqrtSoftplus => {
                        for j in 0..k {
                            let eid = s.indices[t * k + j];
                            dl[eid] += dsc[j] * sqrtsoftplus_grad(lr_row[eid]);
                        }
                    }
                    V4ScoringFunc::Sigmoid => {
                        for j in 0..k {
                            let eid = s.indices[t * k + j];
                            let sv = sc_row[eid];
                            dl[eid] += dsc[j] * sv * (1.0 - sv);
                        }
                    }
                    V4ScoringFunc::Softmax => {
                        let dot_p: f32 = (0..k).map(|j| sc_row[s.indices[t * k + j]] * dsc[j]).sum();
                        for j in 0..k {
                            let eid = s.indices[t * k + j];
                            dl[eid] += sc_row[eid] * dsc[j];
                        }
                        for eid in 0..e {
                            dl[eid] -= sc_row[eid] * dot_p;
                        }
                    }
                }
            }
            sgemm(false, false, n_tok, h, e, 1.0, &dgate_l, &self.layers[li].gate_weight, 1.0, &mut dx_norm2);
            let mut dffn_in = vec![0.0f32; n_tok * h];
            rmsnorm_rows_bwd(&s.ffn_in, &self.layers[li].post_attention_layernorm, &s.inv2, &dx_norm2, n_tok, h, &mut dffn_in);

            // Propagate through FFN mHC residual (linear part through H_res2^T and H_pre2)
            let mut dstreams_mid = vec![0.0f32; n_tok * m * h];
            for t in 0..n_tok {
                for j in 0..m {
                    let dst = &mut dstreams_mid[(t * m + j) * h..(t * m + j + 1) * h];
                    let wp = s.h_pre2[t * m + j];
                    for d in 0..h {
                        dst[d] = wp * dffn_in[t * h + d];
                    }
                    for i in 0..m {
                        let wr = s.h_res2[t * m * m + i * m + j];
                        let dso = &dstreams[(t * m + i) * h..(t * m + i + 1) * h];
                        for d in 0..h {
                            dst[d] += wr * dso[d];
                        }
                    }
                }
            }

            // CSA dy from mHC post
            let mut dattn_out = vec![0.0f32; n_tok * h];
            for t in 0..n_tok {
                for i in 0..m {
                    let wp = s.h_post1[t * m + i];
                    let dso = &dstreams_mid[(t * m + i) * h..(t * m + i + 1) * h];
                    for d in 0..h {
                        dattn_out[t * h + d] += wp * dso[d];
                    }
                }
            }

            // o_b_proj backward
            let mut do_lat = vec![0.0f32; n_tok * self.cfg.o_lora_rank];
            self.layers[li].o_b_proj.backward_lora(
                &self.be,
                &mut self.scratch,
                &s.o_lat,
                &dattn_out,
                n_tok,
                self.lora.as_ref().and_then(|l| l.layers[li].o_b.as_ref()),
                grads.layers[li].o_b.as_mut(),
                lscale,
                &mut do_lat,
            )?;

            // Grouped o_a_proj backward
            let mut dctx = vec![0.0f32; n_tok * nh * hd];
            for grp in 0..g {
                let mut dy_grp = vec![0.0f32; n_tok * g_rank];
                for t in 0..n_tok {
                    dy_grp[t * g_rank..(t + 1) * g_rank]
                        .copy_from_slice(&do_lat[t * self.cfg.o_lora_rank + grp * g_rank..t * self.cfg.o_lora_rank + (grp + 1) * g_rank]);
                }
                let w_grp = &self.layers[li].o_a_proj[grp * g_rank * g_in..(grp + 1) * g_rank * g_in];
                let mut dx_grp = vec![0.0f32; n_tok * g_in];
                sgemm(false, false, n_tok, g_in, g_rank, 1.0, &dy_grp, w_grp, 0.0, &mut dx_grp);
                for t in 0..n_tok {
                    dctx[t * nh * hd + grp * g_in..t * nh * hd + (grp + 1) * g_in].copy_from_slice(&dx_grp[t * g_in..(t + 1) * g_in]);
                }
            }

            // Sparse/Dense CSA attention backward
            let mut dq_nope = vec![0.0f32; n_tok * nh * hd];
            let mut dq_rope = vec![0.0f32; n_tok * nh * rd];
            let mut dc_kv = vec![0.0f32; n_tok * hd];
            let mut dk_pe = vec![0.0f32; n_tok * rd];
            for t in 0..n_tok {
                let sel = &s.selected[t];
                for head in 0..nh {
                    let pr = &s.probs[t * nh + head];
                    let dctx_h = &dctx[(t * nh + head) * hd..(t * nh + head + 1) * hd];
                    let mut dprobs = vec![0.0f32; sel.len()];
                    let mut dot_pd = 0.0f32;
                    for (idx, &ss) in sel.iter().enumerate() {
                        let kv_s = &s.c_kv[ss * hd..(ss + 1) * hd];
                        let mut dp = 0.0f32;
                        for d in 0..hd {
                            dp += dctx_h[d] * kv_s[d];
                            dc_kv[ss * hd + d] += pr[idx] * dctx_h[d];
                        }
                        dprobs[idx] = dp;
                        dot_pd += pr[idx] * dp;
                    }
                    let qn = &s.q_nope[(t * nh + head) * hd..(t * nh + head + 1) * hd];
                    let qrv = &s.q_rope[(t * nh + head) * rd..(t * nh + head + 1) * rd];
                    let dqn = &mut dq_nope[(t * nh + head) * hd..(t * nh + head + 1) * hd];
                    let dqr = &mut dq_rope[(t * nh + head) * rd..(t * nh + head + 1) * rd];
                    for (idx, &ss) in sel.iter().enumerate() {
                        let ds = pr[idx] * (dprobs[idx] - dot_pd) * attn_scale;
                        let kv_s = &s.c_kv[ss * hd..(ss + 1) * hd];
                        let kp_s = &s.k_pe[ss * rd..(ss + 1) * rd];
                        for d in 0..hd {
                            dqn[d] += ds * kv_s[d];
                            dc_kv[ss * hd + d] += ds * qn[d];
                        }
                        for d in 0..rd {
                            dqr[d] += ds * kp_s[d];
                            dk_pe[ss * rd + d] += ds * qrv[d];
                        }
                    }
                }
            }

            let mut dc_kv_raw = vec![0.0f32; n_tok * hd];
            rmsnorm_rows_bwd(&s.c_kv_raw, &self.layers[li].kv_a_norm, &s.c_kv_inv, &dc_kv, n_tok, hd, &mut dc_kv_raw);
            let kv_out = hd + rd;
            let mut dkv_a = vec![0.0f32; n_tok * kv_out];
            for t in 0..n_tok {
                rope_cs_simple(&self.rope_inv_freq, t, &mut cos, &mut sin);
                dkv_a[t * kv_out..t * kv_out + hd].copy_from_slice(&dc_kv_raw[t * hd..(t + 1) * hd]);
                let dkp = &mut dk_pe[t * rd..(t + 1) * rd];
                rope_apply_bwd(dkp, &cos, &sin);
                dkv_a[t * kv_out + hd..(t + 1) * kv_out].copy_from_slice(dkp);
            }
            let mut dx_norm1 = vec![0.0f32; n_tok * h];
            self.layers[li].kv_a_proj.backward_lora(
                &self.be,
                &mut self.scratch,
                &s.x_norm1,
                &dkv_a,
                n_tok,
                self.lora.as_ref().and_then(|l| l.layers[li].kv_a.as_ref()),
                grads.layers[li].kv_a.as_mut(),
                lscale,
                &mut dx_norm1,
            )?;

            let mut dq_full = vec![0.0f32; n_tok * nh * qk_d];
            for t in 0..n_tok {
                rope_cs_simple(&self.rope_inv_freq, t, &mut cos, &mut sin);
                for head in 0..nh {
                    let dqr = &mut dq_rope[(t * nh + head) * rd..(t * nh + head + 1) * rd];
                    rope_apply_bwd(dqr, &cos, &sin);
                    let dst = &mut dq_full[(t * nh + head) * qk_d..(t * nh + head + 1) * qk_d];
                    dst[..hd].copy_from_slice(&dq_nope[(t * nh + head) * hd..(t * nh + head + 1) * hd]);
                    dst[hd..].copy_from_slice(dqr);
                }
            }
            let mut dq_lat_norm = vec![0.0f32; n_tok * qr];
            self.layers[li].q_b_proj.backward_lora(
                &self.be,
                &mut self.scratch,
                &s.q_lat_norm,
                &dq_full,
                n_tok,
                self.lora.as_ref().and_then(|l| l.layers[li].q_b.as_ref()),
                grads.layers[li].q_b.as_mut(),
                lscale,
                &mut dq_lat_norm,
            )?;
            let mut dq_lat = vec![0.0f32; n_tok * qr];
            rmsnorm_rows_bwd(&s.q_lat, &self.layers[li].q_a_norm, &s.q_lat_inv, &dq_lat_norm, n_tok, qr, &mut dq_lat);
            self.layers[li].q_a_proj.backward_lora(
                &self.be,
                &mut self.scratch,
                &s.x_norm1,
                &dq_lat,
                n_tok,
                self.lora.as_ref().and_then(|l| l.layers[li].q_a.as_ref()),
                grads.layers[li].q_a.as_mut(),
                lscale,
                &mut dx_norm1,
            )?;

            let mut dattn_in = vec![0.0f32; n_tok * h];
            rmsnorm_rows_bwd(&s.attn_in, &self.layers[li].input_layernorm, &s.inv1, &dx_norm1, n_tok, h, &mut dattn_in);

            let mut dstreams_prev = vec![0.0f32; n_tok * m * h];
            for t in 0..n_tok {
                for j in 0..m {
                    let dst = &mut dstreams_prev[(t * m + j) * h..(t * m + j + 1) * h];
                    let wp = s.h_pre1[t * m + j];
                    for d in 0..h {
                        dst[d] = wp * dattn_in[t * h + d];
                    }
                    for i in 0..m {
                        let wr = s.h_res1[t * m * m + i * m + j];
                        let dso = &dstreams_mid[(t * m + i) * h..(t * m + i + 1) * h];
                        for d in 0..h {
                            dst[d] += wr * dso[d];
                        }
                    }
                }
            }
            dstreams = dstreams_prev;
        }

        // AdamW step on LoRA adapters
        let lora = self.lora.as_mut().unwrap();
        let adam = self.adam.as_mut().unwrap();
        adam.step += 1;
        let bc1 = 1.0 - 0.9f32.powi(adam.step as i32);
        let bc2 = 1.0 - 0.999f32.powi(adam.step as i32);
        let mut off = 0usize;
        for (lp, lg) in lora.layers.iter_mut().zip(grads.layers.iter()) {
            for (ap, ag) in [(&mut lp.q_a, &lg.q_a), (&mut lp.q_b, &lg.q_b), (&mut lp.kv_a, &lg.kv_a), (&mut lp.o_b, &lg.o_b)] {
                if let (Some(p), Some(g)) = (ap.as_mut(), ag.as_ref()) {
                    let na = p.a.len();
                    AdamState::update_slice(&mut p.a, &g.a, &mut adam.m[off..off + na], &mut adam.v[off..off + na], lr, weight_decay, bc1, bc2);
                    off += na;
                    let nb = p.b.len();
                    AdamState::update_slice(&mut p.b, &g.b, &mut adam.m[off..off + nb], &mut adam.v[off..off + nb], lr, weight_decay, bc1, bc2);
                    off += nb;
                }
            }
        }
        let _ = sinkhorn_knopp; // keep import clean
        Ok(loss)
    }
}

// ----------------------------------------------------------------------------------------------- Tests

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gpu::HostBackend;

    fn tiny_v3_cfg() -> DeepSeekV3Config {
        DeepSeekV3Config {
            model_type: "deepseek_v3".into(),
            vocab_size: 128,
            hidden_size: 64,
            num_hidden_layers: 2,
            intermediate_size: 64,
            moe_intermediate_size: 64,
            num_attention_heads: 4,
            num_key_value_heads: 4,
            q_lora_rank: Some(64),
            kv_lora_rank: 64,
            qk_nope_head_dim: 16,
            qk_rope_head_dim: 8,
            v_head_dim: 16,
            n_routed_experts: 4,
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
            max_position_embeddings: 512,
            tie_word_embeddings: false,
        }
    }

    fn cosine_sim(a: &[f32], b: &[f32]) -> f32 {
        let mut dot = 0.0f64;
        let mut na = 0.0f64;
        let mut nb = 0.0f64;
        for (&x, &y) in a.iter().zip(b.iter()) {
            dot += (x as f64) * (y as f64);
            na += (x as f64) * (x as f64);
            nb += (y as f64) * (y as f64);
        }
        (dot / (na.sqrt() * nb.sqrt() + 1e-12)) as f32
    }

    #[test]
    fn deepseek_v3_hsfq_nf4_and_mxfp4_parity_and_qlora_sft() {
        let cfg = tiny_v3_cfg();
        let fp32 = DeepSeekV3Model::random_tiny(cfg, 11);
        let dir = std::env::temp_dir().join(format!("helium_dsv3_gpu_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        fp32.save_hf_dir(&dir, Dtype::F32).unwrap();

        let tokens = [3u32, 9, 14, 2, 7];
        let targets = [9i32, 14, 2, 7, 11];
        let ref_logits = fp32.forward(&tokens, None);

        for fmt in [LinearFormat::Nf4, LinearFormat::MxFp4] {
            let hsfq = dir.join(format!("v3_{}.hsfq", fmt.name()));
            let bytes = convert_deepseek_v3_to_hsfq(&dir, &hsfq, fmt).unwrap();
            assert!(bytes > 0);
            let info = inspect_deepseek_hsfq(&hsfq).unwrap();
            assert_eq!(info.linear_format, fmt);
            assert_eq!(detect_hsfq_model_type(&hsfq).as_deref(), Some("deepseek_v3"));

            let mut runner = DeepSeekV3BackendRunner::load_hsfq(HostBackend::new(1), &hsfq).unwrap();
            assert!(runner.quantized_linear_count() > 10, "V3 {} should have device-quantized linears", fmt.name());
            let q_logits = runner.forward(&tokens).unwrap();
            let sim = cosine_sim(&ref_logits, &q_logits);
            assert!(sim > 0.90, "V3 {} cosine sim too low: {sim}", fmt.name());

            // Cached decode parity
            let mut cache = MlaKvCache::new(&runner.cfg);
            let mut c_out = runner.forward_with_cache(&tokens[..3], &mut cache).unwrap();
            c_out.extend_from_slice(&runner.forward_with_cache(&tokens[3..], &mut cache).unwrap());
            let max_err = c_out.iter().zip(q_logits.iter()).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
            assert!(max_err < 1e-4, "V3 {} cache parity err {max_err}", fmt.name());

            // QLoRA SFT loss decreases
            runner.init_lora(4, 8.0, 21);
            let loss0 = runner.sft_step(&tokens, &targets, 2e-2, 0.0).unwrap();
            let mut last_loss = loss0;
            for _ in 0..5 {
                last_loss = runner.sft_step(&tokens, &targets, 2e-2, 0.0).unwrap();
            }
            assert!(last_loss < loss0, "V3 {} QLoRA loss did not decrease: {loss0} -> {last_loss}", fmt.name());
        }

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn deepseek_v4_hsfq_nf4_and_mxfp4_parity_and_qlora_sft() {
        let mut cfg = DeepSeekV4Config::tiny_fixture();
        // Make moe_intermediate_size=64 so both NF4 (64) and MXFP4 (32) quantize experts on device
        cfg.moe_intermediate_size = 64;
        let fp32 = DeepSeekV4Model::init_random(cfg, 33);
        let dir = std::env::temp_dir().join(format!("helium_dsv4_gpu_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        fp32.save_hf_dir(&dir, Dtype::F32).unwrap();

        let tokens = [4u32, 12, 8, 19, 5];
        let targets = [12i32, 8, 19, 5, 22];
        let ref_logits = fp32.forward(&tokens, None);

        for fmt in [LinearFormat::Nf4, LinearFormat::MxFp4] {
            let hsfq = dir.join(format!("v4_{}.hsfq", fmt.name()));
            let bytes = convert_deepseek_v4_to_hsfq(&dir, &hsfq, fmt).unwrap();
            assert!(bytes > 0);
            let info = inspect_deepseek_hsfq(&hsfq).unwrap();
            assert_eq!(info.linear_format, fmt);
            assert_eq!(detect_hsfq_model_type(&hsfq).as_deref(), Some("deepseek_v4"));

            let mut runner = DeepSeekV4BackendRunner::load_hsfq(HostBackend::new(1), &hsfq).unwrap();
            assert!(runner.quantized_linear_count() > 0, "V4 {} should have device-quantized linears", fmt.name());
            let q_logits = runner.forward(&tokens).unwrap();
            let sim = cosine_sim(&ref_logits, &q_logits);
            assert!(sim > 0.88, "V4 {} cosine sim too low: {sim}", fmt.name());

            // Cached decode parity
            let mut cache = CsaKvCache::new(&runner.cfg);
            let mut c_out = runner.forward_with_cache(&tokens[..3], &mut cache).unwrap();
            c_out.extend_from_slice(&runner.forward_with_cache(&tokens[3..], &mut cache).unwrap());
            let max_err = c_out.iter().zip(q_logits.iter()).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
            assert!(max_err < 1e-4, "V4 {} cache parity err {max_err}", fmt.name());

            // QLoRA SFT loss decreases
            runner.init_lora(4, 8.0, 44);
            let loss0 = runner.sft_step(&tokens, &targets, 2e-2, 0.0).unwrap();
            let mut last_loss = loss0;
            for _ in 0..5 {
                last_loss = runner.sft_step(&tokens, &targets, 2e-2, 0.0).unwrap();
            }
            assert!(last_loss < loss0, "V4 {} QLoRA loss did not decrease: {loss0} -> {last_loss}", fmt.name());
        }

        let _ = std::fs::remove_dir_all(&dir);
    }
}
