//! Streaming weight feed from a Helium `.hsfq` file (see docs/moe_qlora_design.md): the GPU trainer pulls one
//! decoder layer at a time, so uploading Qwen3-235B needs ~1.5 GB of host RAM per layer instead of the whole
//! ~130 GB NF4 model. Only NF4 `.hsfq` files are accepted (the GPU path needs NF4 linears).

use super::backend::BResult;
use super::trainer::WeightFeed;
use crate::config::Qwen3MoeConfig;
use crate::mxfp4::{MxFp4Tensor, MXFP4_BLOCK};
use crate::nf4::Nf4Tensor;
use crate::st::{bytes_to_bf16, Dtype, StFile};
use crate::weights::{AttnWeights, FfnWeights, LayerWeights, Linear, MlpWeights, MoeWeights, WeightQuantFormat, WeightStore, HSFQ_FORMAT};
use std::borrow::Cow;
use std::path::Path;

/// `.hsfq` reader implementing [`WeightFeed`] (supports both NF4 and MXFP4 `.hsfq` files).
pub struct HsfqFeed {
    f: StFile,
    cfg: Qwen3MoeConfig,
    quant: WeightQuantFormat,
}

impl HsfqFeed {
    pub fn open(path: &Path) -> BResult<Self> {
        let f = StFile::open(path)?;
        if f.metadata.get("format").map(|s| s.as_str()) != Some(HSFQ_FORMAT) {
            return Err(format!("{}: not a helium hsfq file", path.display()));
        }
        let quant = match f.metadata.get("linear_format").map(|s| s.as_str()) {
            Some("nf4") => WeightQuantFormat::Nf4,
            Some("mxfp4") => WeightQuantFormat::MxFp4,
            _ => return Err(format!("{}: GPU runtime needs an NF4 or MXFP4 .hsfq (convert with --quant nf4|mxfp4)", path.display())),
        };
        let cfg = Qwen3MoeConfig::from_json_str(f.metadata.get("config_json").ok_or("hsfq: missing config_json")?)?;
        Ok(Self { f, cfg, quant })
    }

    pub fn quant_format(&self) -> WeightQuantFormat {
        self.quant
    }

    fn f32v(&self, name: &str, len: usize) -> BResult<Vec<f32>> {
        let v = self.f.read_f32(name)?;
        if v.len() != len {
            return Err(format!("hsfq {name}: length {} != {len}", v.len()));
        }
        Ok(v)
    }

    fn bf16(&self, name: &str, rows: usize, cols: usize) -> BResult<Vec<u16>> {
        let info = self.f.info(name).ok_or_else(|| format!("hsfq: tensor {name} missing"))?;
        if info.shape != [rows, cols] || info.dtype != Dtype::BF16 {
            return Err(format!("hsfq {name}: expected BF16 [{rows}, {cols}]"));
        }
        bytes_to_bf16(&self.f.read_bytes(name)?, Dtype::BF16)
    }

    fn linear(&self, name: &str, out: usize, inp: usize, bias: bool) -> BResult<Linear> {
        let b = if bias { Some(self.f32v(&format!("{name}.bias"), out)?) } else { None };
        match self.quant {
            WeightQuantFormat::Nf4 => {
                let nf = format!("{name}.weight.nf4");
                let info = self.f.info(&nf).ok_or_else(|| format!("hsfq: {nf} missing (GPU training needs NF4 linears with in % 64 == 0)"))?;
                if info.shape != [out, inp / 2] {
                    return Err(format!("hsfq {nf}: bad shape {:?}", info.shape));
                }
                let codes = self.f.read_bytes(&nf)?;
                let absmax = self.f32v(&format!("{name}.weight.absmax"), out * inp / 64)?;
                Ok(Linear { out_dim: out, in_dim: inp, w: WeightStore::Nf4(Nf4Tensor { out_dim: out, in_dim: inp, codes, absmax }), bias: b })
            }
            WeightQuantFormat::MxFp4 => {
                let mx = format!("{name}.weight.mxfp4");
                let info = self.f.info(&mx).ok_or_else(|| format!("hsfq: {mx} missing (GPU runtime needs MXFP4 linears with in % 32 == 0)"))?;
                if info.shape != [out, inp / 2] {
                    return Err(format!("hsfq {mx}: bad shape {:?}", info.shape));
                }
                let codes = self.f.read_bytes(&mx)?;
                let sc_name = format!("{name}.weight.e8m0");
                let sc_info = self.f.info(&sc_name).ok_or_else(|| format!("hsfq: {sc_name} missing"))?;
                if sc_info.shape != [out, inp / MXFP4_BLOCK] || sc_info.dtype != Dtype::U8 {
                    return Err(format!("hsfq {sc_name}: bad shape/dtype {:?} {:?}", sc_info.shape, sc_info.dtype));
                }
                let scales = self.f.read_bytes(&sc_name)?;
                Ok(Linear { out_dim: out, in_dim: inp, w: WeightStore::MxFp4(MxFp4Tensor { out_dim: out, in_dim: inp, codes, scales }), bias: b })
            }
        }
    }
}

impl WeightFeed for HsfqFeed {
    fn config(&self) -> &Qwen3MoeConfig {
        &self.cfg
    }

    fn quant(&self) -> WeightQuantFormat {
        self.quant
    }

    fn layer(&mut self, i: usize) -> BResult<Cow<'_, LayerWeights>> {
        let c = &self.cfg;
        let (h, p, qkv_b, o_b) = (c.hidden_size, format!("model.layers.{i}"), c.has_qkv_bias(), c.has_o_bias());
        let attn = AttnWeights {
            q_proj: self.linear(&format!("{p}.self_attn.q_proj"), c.q_dim(), h, qkv_b)?,
            k_proj: self.linear(&format!("{p}.self_attn.k_proj"), c.kv_dim(), h, qkv_b)?,
            v_proj: self.linear(&format!("{p}.self_attn.v_proj"), c.kv_dim(), h, qkv_b)?,
            o_proj: self.linear(&format!("{p}.self_attn.o_proj"), h, c.q_dim(), o_b)?,
            q_norm: if c.has_qk_norm { Some(self.f32v(&format!("{p}.self_attn.q_norm.weight"), c.head_dim)?) } else { None },
            k_norm: if c.has_qk_norm { Some(self.f32v(&format!("{p}.self_attn.k_norm.weight"), c.head_dim)?) } else { None },
        };
        let ffn = if c.is_sparse_layer(i) {
            let im = c.moe_intermediate_size;
            let mut experts = Vec::with_capacity(c.num_experts);
            for e in 0..c.num_experts {
                let q = format!("{p}.mlp.experts.{e}");
                experts.push(MlpWeights {
                    gate_proj: self.linear(&format!("{q}.gate_proj"), im, h, false)?,
                    up_proj: self.linear(&format!("{q}.up_proj"), im, h, false)?,
                    down_proj: self.linear(&format!("{q}.down_proj"), h, im, false)?,
                });
            }
            let rw = self.bf16(&format!("{p}.mlp.gate.weight"), c.num_experts, h)?;
            FfnWeights::Moe(MoeWeights {
                router: Linear { out_dim: c.num_experts, in_dim: h, w: WeightStore::Bf16(rw), bias: None },
                experts,
            })
        } else {
            let im = c.intermediate_size;
            FfnWeights::Dense(MlpWeights {
                gate_proj: self.linear(&format!("{p}.mlp.gate_proj"), im, h, false)?,
                up_proj: self.linear(&format!("{p}.mlp.up_proj"), im, h, false)?,
                down_proj: self.linear(&format!("{p}.mlp.down_proj"), h, im, false)?,
            })
        };
        Ok(Cow::Owned(LayerWeights {
            input_layernorm: self.f32v(&format!("{p}.input_layernorm.weight"), h)?,
            post_attention_layernorm: self.f32v(&format!("{p}.post_attention_layernorm.weight"), h)?,
            attn,
            ffn,
        }))
    }

    fn embed(&mut self) -> BResult<Cow<'_, [u16]>> {
        Ok(Cow::Owned(self.bf16("model.embed_tokens.weight", self.cfg.vocab_size, self.cfg.hidden_size)?))
    }

    fn norm(&mut self) -> BResult<Cow<'_, [f32]>> {
        Ok(Cow::Owned(self.f32v("model.norm.weight", self.cfg.hidden_size)?))
    }

    fn lm_head(&mut self) -> BResult<Option<Cow<'_, [u16]>>> {
        if self.cfg.tie_word_embeddings {
            return Ok(None);
        }
        Ok(Some(Cow::Owned(self.bf16("lm_head.weight", self.cfg.vocab_size, self.cfg.hidden_size)?)))
    }
}
