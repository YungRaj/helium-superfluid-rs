use super::*;

enum DevMlaQ {
    Lora {
        q_a: DevLinear,
        d_q_a_norm: DPtr,
        q_b: DevLinear,
        q_lora_rank: usize,
    },
    Direct {
        q_proj: DevLinear,
    },
}

struct PackedMxfp4V3Experts {
    gate_codes: DPtr,
    gate_scales: DPtr,
    up_codes: DPtr,
    up_scales: DPtr,
    down_codes: DPtr,
    down_scales: DPtr,
    inter: usize,
}

enum DevV3Ffn {
    Dense(DevMlp),
    Moe {
        gate_weight: DevLinear,
        e_score_correction_bias: Option<Vec<f32>>,
        d_bias: DPtr,
        shared_experts: Option<DevMlp>,
        experts: Vec<DevMlp>,
        packed: Option<PackedMxfp4V3Experts>,
    },
}

struct DevV3Layer {
    d_input_ln: DPtr,
    q_path: DevMlaQ,
    kv_a_proj: DevLinear,
    d_kv_a_norm: DPtr,
    kv_b_proj: DevLinear,
    o_proj: DevLinear,
    d_post_ln: DPtr,
    ffn: DevV3Ffn,
}

/// GPU-resident expanded MLA KV cache per local layer (`[cap, nh * nope]`, `[cap, rd]`, `[cap, nh * vd]`)
/// so autoregressive decode projects ONLY the 1 new token through `kv_b_proj` (O(1) instead of O(seq))
/// with zero PCIe roundtrips per decode step.
struct V3GpuKvLayer {
    d_k_nope: DPtr,
    d_k_pe: DPtr,
    d_v: DPtr,
    cap: usize,
}

struct V3GpuKvCache {
    layers: Vec<V3GpuKvLayer>,
    seq_len: usize,
    /// Fingerprint of `(adapter_id, host_prefix_hash)` to detect prefix-cache swaps cleanly.
    sync_tag: u64,
    /// Incremented whenever any layer's KV device buffer reallocates (invalidates captured CUDA Graphs).
    cap_epoch: u64,
}

impl V3GpuKvCache {
    fn new(n_layers: usize) -> Self {
        Self {
            layers: (0..n_layers)
                .map(|_| V3GpuKvLayer { d_k_nope: 0, d_k_pe: 0, d_v: 0, cap: 0 })
                .collect(),
            seq_len: 0,
            sync_tag: 0,
            cap_epoch: 0,
        }
    }

    fn reset(&mut self) {
        self.seq_len = 0;
        self.sync_tag = 0;
    }

    pub(crate) fn free_all<B: Backend>(&mut self, be: &B) {
        for l in &mut self.layers {
            if l.d_k_nope != 0 { be.free(l.d_k_nope); l.d_k_nope = 0; }
            if l.d_k_pe != 0 { be.free(l.d_k_pe); l.d_k_pe = 0; }
            if l.d_v != 0 { be.free(l.d_v); l.d_v = 0; }
            l.cap = 0;
        }
        self.seq_len = 0;
        self.sync_tag = 0;
    }

    #[allow(clippy::too_many_arguments)]
    fn ensure_layer_cap<B: Backend>(
        &mut self,
        be: &B,
        local_li: usize,
        need_len: usize,
        valid_len: usize,
        nh: usize,
        nope: usize,
        rd: usize,
        vd: usize,
    ) -> BResult<(DPtr, DPtr, DPtr)> {
        let l = &mut self.layers[local_li];
        if need_len > l.cap {
            let new_cap = need_len.max(512).next_power_of_two();
            let kn_row = nh * nope * 4;
            let kp_row = rd * 4;
            let v_row = nh * vd * 4;
            let new_kn = be.alloc(new_cap * kn_row)?;
            let new_kp = if rd > 0 { be.alloc(new_cap * kp_row)? } else { 0 };
            let new_v = be.alloc(new_cap * v_row)?;
            if valid_len > 0 && l.cap > 0 {
                let copy_n = valid_len.min(l.cap);
                be.copy_d2d(new_kn, l.d_k_nope, copy_n * kn_row)?;
                if rd > 0 && l.d_k_pe != 0 {
                    be.copy_d2d(new_kp, l.d_k_pe, copy_n * kp_row)?;
                }
                be.copy_d2d(new_v, l.d_v, copy_n * v_row)?;
            }
            if l.d_k_nope != 0 { be.free(l.d_k_nope); }
            if l.d_k_pe != 0 { be.free(l.d_k_pe); }
            if l.d_v != 0 { be.free(l.d_v); }
            l.d_k_nope = new_kn;
            l.d_k_pe = new_kp;
            l.d_v = new_v;
            l.cap = new_cap;
            self.cap_epoch = self.cap_epoch.wrapping_add(1);
        }
        Ok((l.d_k_nope, l.d_k_pe, l.d_v))
    }
}

fn v3_host_cache_tag(cache: &MlaKvCache, first_global_li: usize, adapter_id: u64) -> u64 {
    let mut h = adapter_id ^ 0x9e37_79b9_7f4a_7c15u64;
    if cache.seq_len == 0 {
        return h;
    }
    let buf = &cache.layers[first_global_li];
    let ed = cache.entry_dim();
    let sample_idxs = [0usize, (cache.seq_len - 1) * ed, buf.len().saturating_sub(1)];
    for idx in sample_idxs {
        if let Some(&v) = buf.get(idx) {
            h = h.wrapping_mul(0xbf58_476d_1ce4_e5b9).wrapping_add(v.to_bits() as u64);
        }
    }
    h
}

fn alloc_upload_f32<B: Backend>(be: &B, data: &[f32], allocs: &mut Vec<DPtr>) -> BResult<DPtr> {
    if data.is_empty() {
        return Ok(0);
    }
    let p = be.alloc(data.len() * 4)?;
    allocs.push(p);
    upload(be, p, data)?;
    Ok(p)
}

fn load_v3_layer_hsfq<B: Backend>(
    be: &B,
    f: &StFile,
    cfg: &DeepSeekV3Config,
    li: usize,
    allocs: &mut Vec<DPtr>,
) -> Result<DevV3Layer, String> {
    let h = cfg.hidden_size;
    let nh = cfg.num_attention_heads;
    let qk_d = cfg.qk_head_dim();
    let kv_a_out = cfg.kv_lora_rank + cfg.qk_rope_head_dim;
    let kv_b_out = nh * (cfg.qk_nope_head_dim + cfg.v_head_dim);
    let o_in = nh * cfg.v_head_dim;
    let p = format!("model.layers.{li}");
    let input_layernorm = f.read_f32(&format!("{p}.input_layernorm.weight"))?;
    let d_input_ln = alloc_upload_f32(be, &input_layernorm, allocs)?;
    let q_path = if let Some(qr) = cfg.q_lora_rank {
        let q_a = DevLinear::upload(be, &read_hsfq_linear(f, &format!("{p}.self_attn.q_a_proj.weight"), qr, h)?, allocs)?;
        let q_a_norm = f.read_f32(&format!("{p}.self_attn.q_a_layernorm.weight"))?;
        let d_q_a_norm = alloc_upload_f32(be, &q_a_norm, allocs)?;
        let q_b = DevLinear::upload(be, &read_hsfq_linear(f, &format!("{p}.self_attn.q_b_proj.weight"), nh * qk_d, qr)?, allocs)?;
        DevMlaQ::Lora { q_a, d_q_a_norm, q_b, q_lora_rank: qr }
    } else {
        let q_proj = DevLinear::upload(be, &read_hsfq_linear(f, &format!("{p}.self_attn.q_proj.weight"), nh * qk_d, h)?, allocs)?;
        DevMlaQ::Direct { q_proj }
    };
    let kv_a_proj = DevLinear::upload(be, &read_hsfq_linear(f, &format!("{p}.self_attn.kv_a_proj_with_mqa.weight"), kv_a_out, h)?, allocs)?;
    let kv_a_norm = f.read_f32(&format!("{p}.self_attn.kv_a_layernorm.weight"))?;
    let d_kv_a_norm = alloc_upload_f32(be, &kv_a_norm, allocs)?;
    let kv_b_proj = DevLinear::upload(be, &read_hsfq_linear(f, &format!("{p}.self_attn.kv_b_proj.weight"), kv_b_out, cfg.kv_lora_rank)?, allocs)?;
    let o_proj = DevLinear::upload(be, &read_hsfq_linear(f, &format!("{p}.self_attn.o_proj.weight"), h, o_in)?, allocs)?;
    let post_attention_layernorm = f.read_f32(&format!("{p}.post_attention_layernorm.weight"))?;
    let d_post_ln = alloc_upload_f32(be, &post_attention_layernorm, allocs)?;

    let ffn = if cfg.is_moe_layer(li) {
        let gw_f32 = f.read_f32(&format!("{p}.mlp.gate.weight"))?;
        let gate_weight = DevLinear::from_f32_dense(be, &gw_f32, cfg.n_routed_experts, h, true, allocs)?;
        let bias_name = format!("{p}.mlp.gate.e_score_correction_bias");
        let e_score_correction_bias = if f.info(&bias_name).is_some() {
            Some(f.read_f32(&bias_name)?)
        } else {
            None
        };
        let d_bias = match &e_score_correction_bias {
            Some(b) => alloc_upload_f32(be, b, allocs)?,
            None => 0,
        };
        let shared_experts = if cfg.n_shared_experts > 0 {
            let sim = cfg.n_shared_experts * cfg.moe_intermediate_size;
            Some(DevMlp {
                gate_proj: DevLinear::upload(be, &read_hsfq_linear(f, &format!("{p}.mlp.shared_experts.gate_proj.weight"), sim, h)?, allocs)?,
                up_proj: DevLinear::upload(be, &read_hsfq_linear(f, &format!("{p}.mlp.shared_experts.up_proj.weight"), sim, h)?, allocs)?,
                down_proj: DevLinear::upload(be, &read_hsfq_linear(f, &format!("{p}.mlp.shared_experts.down_proj.weight"), h, sim)?, allocs)?,
            })
        } else {
            None
        };
        let im = cfg.moe_intermediate_size;
        let ne = cfg.n_routed_experts;
        let mut raw_g = Vec::with_capacity(ne);
        let mut raw_u = Vec::with_capacity(ne);
        let mut raw_d = Vec::with_capacity(ne);
        let mut all_mxfp4 = ne > 0 && h % MXFP4_BLOCK == 0 && im % MXFP4_BLOCK == 0;
        for ei in 0..ne {
            let gl = read_hsfq_linear(f, &format!("{p}.mlp.experts.{ei}.gate_proj.weight"), im, h)?;
            let ul = read_hsfq_linear(f, &format!("{p}.mlp.experts.{ei}.up_proj.weight"), im, h)?;
            let dl = read_hsfq_linear(f, &format!("{p}.mlp.experts.{ei}.down_proj.weight"), h, im)?;
            if !matches!((&gl.w, &ul.w, &dl.w), (WeightStore::MxFp4(_), WeightStore::MxFp4(_), WeightStore::MxFp4(_))) {
                all_mxfp4 = false;
            }
            raw_g.push(gl);
            raw_u.push(ul);
            raw_d.push(dl);
        }
        let (experts, packed) = if all_mxfp4 {
            let gu_c_stride = im * (h / 2);
            let gu_s_stride = im * (h / MXFP4_BLOCK);
            let dn_c_stride = h * (im / 2);
            let dn_s_stride = h * (im / MXFP4_BLOCK);
            let mut gc_all = Vec::with_capacity(ne * gu_c_stride);
            let mut gs_all = Vec::with_capacity(ne * gu_s_stride);
            let mut uc_all = Vec::with_capacity(ne * gu_c_stride);
            let mut us_all = Vec::with_capacity(ne * gu_s_stride);
            let mut dc_all = Vec::with_capacity(ne * dn_c_stride);
            let mut ds_all = Vec::with_capacity(ne * dn_s_stride);
            for ei in 0..ne {
                if let (WeightStore::MxFp4(gq), WeightStore::MxFp4(uq), WeightStore::MxFp4(dq)) =
                    (&raw_g[ei].w, &raw_u[ei].w, &raw_d[ei].w)
                {
                    gc_all.extend_from_slice(&gq.codes);
                    gs_all.extend_from_slice(&gq.scales);
                    uc_all.extend_from_slice(&uq.codes);
                    us_all.extend_from_slice(&uq.scales);
                    dc_all.extend_from_slice(&dq.codes);
                    ds_all.extend_from_slice(&dq.scales);
                }
            }
            let gate_codes = be.alloc(gc_all.len())?; allocs.push(gate_codes); upload(be, gate_codes, &gc_all)?;
            let gate_scales = be.alloc(gs_all.len())?; allocs.push(gate_scales); upload(be, gate_scales, &gs_all)?;
            let up_codes = be.alloc(uc_all.len())?; allocs.push(up_codes); upload(be, up_codes, &uc_all)?;
            let up_scales = be.alloc(us_all.len())?; allocs.push(up_scales); upload(be, up_scales, &us_all)?;
            let down_codes = be.alloc(dc_all.len())?; allocs.push(down_codes); upload(be, down_codes, &dc_all)?;
            let down_scales = be.alloc(ds_all.len())?; allocs.push(down_scales); upload(be, down_scales, &ds_all)?;
            let mut experts = Vec::with_capacity(ne);
            for ei in 0..ne {
                experts.push(DevMlp {
                    gate_proj: DevLinear::from_mxfp4_view(
                        gate_codes + (ei * gu_c_stride) as u64,
                        gate_scales + (ei * gu_s_stride) as u64,
                        im, h,
                    ),
                    up_proj: DevLinear::from_mxfp4_view(
                        up_codes + (ei * gu_c_stride) as u64,
                        up_scales + (ei * gu_s_stride) as u64,
                        im, h,
                    ),
                    down_proj: DevLinear::from_mxfp4_view(
                        down_codes + (ei * dn_c_stride) as u64,
                        down_scales + (ei * dn_s_stride) as u64,
                        h, im,
                    ),
                });
            }
            (experts, Some(PackedMxfp4V3Experts { gate_codes, gate_scales, up_codes, up_scales, down_codes, down_scales, inter: im }))
        } else {
            let mut experts = Vec::with_capacity(ne);
            for ei in 0..ne {
                experts.push(DevMlp {
                    gate_proj: DevLinear::upload(be, &raw_g[ei], allocs)?,
                    up_proj: DevLinear::upload(be, &raw_u[ei], allocs)?,
                    down_proj: DevLinear::upload(be, &raw_d[ei], allocs)?,
                });
            }
            (experts, None)
        };
        DevV3Ffn::Moe { gate_weight, e_score_correction_bias, d_bias, shared_experts, experts, packed }
    } else {
        let im = cfg.intermediate_size;
        DevV3Ffn::Dense(DevMlp {
            gate_proj: DevLinear::upload(be, &read_hsfq_linear(f, &format!("{p}.mlp.gate_proj.weight"), im, h)?, allocs)?,
            up_proj: DevLinear::upload(be, &read_hsfq_linear(f, &format!("{p}.mlp.up_proj.weight"), im, h)?, allocs)?,
            down_proj: DevLinear::upload(be, &read_hsfq_linear(f, &format!("{p}.mlp.down_proj.weight"), h, im)?, allocs)?,
        })
    };

    Ok(DevV3Layer {
        d_input_ln,
        q_path,
        kv_a_proj,
        d_kv_a_norm,
        kv_b_proj,
        o_proj,
        d_post_ln,
        ffn,
    })
}

fn load_v3_layer_model<B: Backend>(
    be: &B,
    cfg: &DeepSeekV3Config,
    layer: &crate::deepseek::DeepSeekDecoderLayer,
    fmt: LinearFormat,
    allocs: &mut Vec<DPtr>,
) -> Result<DevV3Layer, String> {
    let h = cfg.hidden_size;
    let nh = cfg.num_attention_heads;
    let qk_d = cfg.qk_head_dim();
    let kv_a_out = cfg.kv_lora_rank + cfg.qk_rope_head_dim;
    let kv_b_out = nh * (cfg.qk_nope_head_dim + cfg.v_head_dim);
    let o_in = nh * cfg.v_head_dim;
    let d_input_ln = alloc_upload_f32(be, &layer.input_layernorm, allocs)?;
    let q_path = match &layer.self_attn.q_path {
        MlaQProj::Lora { q_a_proj, q_a_layernorm, q_b_proj, q_lora_rank } => DevMlaQ::Lora {
            q_a: DevLinear::from_f32(be, q_a_proj, *q_lora_rank, h, fmt, allocs)?,
            d_q_a_norm: alloc_upload_f32(be, q_a_layernorm, allocs)?,
            q_b: DevLinear::from_f32(be, q_b_proj, nh * qk_d, *q_lora_rank, fmt, allocs)?,
            q_lora_rank: *q_lora_rank,
        },
        MlaQProj::Direct { q_proj } => DevMlaQ::Direct {
            q_proj: DevLinear::from_f32(be, q_proj, nh * qk_d, h, fmt, allocs)?,
        },
    };
    let d_kv_a_norm = alloc_upload_f32(be, &layer.self_attn.kv_a_layernorm, allocs)?;
    let d_post_ln = alloc_upload_f32(be, &layer.post_attention_layernorm, allocs)?;
    let ffn = match &layer.ffn {
        DeepSeekFfn::Dense(m) => DevV3Ffn::Dense(DevMlp {
            gate_proj: DevLinear::from_f32(be, &m.gate_proj, m.intermediate_size, h, fmt, allocs)?,
            up_proj: DevLinear::from_f32(be, &m.up_proj, m.intermediate_size, h, fmt, allocs)?,
            down_proj: DevLinear::from_f32(be, &m.down_proj, h, m.intermediate_size, fmt, allocs)?,
        }),
        DeepSeekFfn::Moe(moe) => {
            let shared_experts = match &moe.shared_experts {
                Some(sh) => Some(DevMlp {
                    gate_proj: DevLinear::from_f32(be, &sh.gate_proj, sh.intermediate_size, h, fmt, allocs)?,
                    up_proj: DevLinear::from_f32(be, &sh.up_proj, sh.intermediate_size, h, fmt, allocs)?,
                    down_proj: DevLinear::from_f32(be, &sh.down_proj, h, sh.intermediate_size, fmt, allocs)?,
                }),
                None => None,
            };
            let mut experts = Vec::with_capacity(moe.experts.len());
            for ex in &moe.experts {
                experts.push(DevMlp {
                    gate_proj: DevLinear::from_f32(be, &ex.gate_proj, ex.intermediate_size, h, fmt, allocs)?,
                    up_proj: DevLinear::from_f32(be, &ex.up_proj, ex.intermediate_size, h, fmt, allocs)?,
                    down_proj: DevLinear::from_f32(be, &ex.down_proj, h, ex.intermediate_size, fmt, allocs)?,
                });
            }
            let gate_weight = DevLinear::from_f32_dense(be, &moe.gate_weight, cfg.n_routed_experts, h, true, allocs)?;
            let d_bias = match &moe.e_score_correction_bias {
                Some(b) => alloc_upload_f32(be, b, allocs)?,
                None => 0,
            };
            DevV3Ffn::Moe {
                gate_weight,
                e_score_correction_bias: moe.e_score_correction_bias.clone(),
                d_bias,
                shared_experts,
                experts,
                packed: None,
            }
        }
    };
    Ok(DevV3Layer {
        d_input_ln,
        q_path,
        kv_a_proj: DevLinear::from_f32(be, &layer.self_attn.kv_a_proj_with_mqa, kv_a_out, h, fmt, allocs)?,
        d_kv_a_norm,
        kv_b_proj: DevLinear::from_f32(be, &layer.self_attn.kv_b_proj, kv_b_out, cfg.kv_lora_rank, fmt, allocs)?,
        o_proj: DevLinear::from_f32(be, &layer.self_attn.o_proj, h, o_in, fmt, allocs)?,
        d_post_ln,
        ffn,
    })
}

fn count_v3_quantized_layers(layers: &[DevV3Layer]) -> usize {
    let is_q = |l: &DevLinear| matches!(l.storage, DevStorage::Nf4 { .. } | DevStorage::MxFp4 { .. });
    let mut n = 0;
    for l in layers {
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

struct V3Saved {
    h_in: Vec<f32>,
    h_mid: Vec<f32>,
    lse: Vec<f32>,
    ctx: Vec<f32>,
    route: Option<RouteResult>,
    tmp_qa: Vec<f32>,
    tmp_qb: Vec<f32>,
    tmp_qp: Vec<f32>,
    tmp_kva: Vec<f32>,
    tmp_kvb: Vec<f32>,
    tmp_o: Vec<f32>,
}

/// GPU-resident V3 FFN / MoE forward (`d_x [n_tok, h]` -> `d_out [n_tok, h]`).
/// Uses single-token fused `ds_axpy` accumulation for `n_tok == 1` decode and expert-grouped
/// `ds_gather_rows` + batched Tensor-Core GEMMs + `ds_scatter_add_rows` for `n_tok > 1` prefill/training.
#[allow(clippy::too_many_arguments)]
fn v3_ffn_forward_dev<B: Backend>(
    be: &B,
    scratch: &mut DevScratch,
    cfg: &DeepSeekV3Config,
    layer: &DevV3Layer,
    d_x: DPtr,
    d_out: DPtr,
    n_tok: usize,
) -> BResult<Option<RouteResult>> {
    let h = cfg.hidden_size;
    match &layer.ffn {
        DevV3Ffn::Dense(m) => {
            let im = m.gate_proj.out_dim;
            let d_g = scratch.slot(be, 22, n_tok * im * 4)?;
            let d_u = scratch.slot(be, 23, n_tok * im * 4)?;
            let bf16_sc = scratch.ensure_bf16(be, n_tok * h.max(im) * 2)?;
            m.forward_clamped_dev(be, bf16_sc, d_x, d_g, d_u, d_out, n_tok, 0.0)?;
            Ok(None)
        }
        DevV3Ffn::Moe { gate_weight, e_score_correction_bias, d_bias, shared_experts, experts, packed } => {
            let e = cfg.n_routed_experts;
            let k = cfg.num_experts_per_tok;
            // Fast 100% GPU-resident zero-sync packed MXFP4 decode path (n_tok == 1)
            if n_tok == 1 && gate_weight.is_device() {
                if let Some(pk) = packed {
                    let d_logits = scratch.slot(be, 33, e * 4)?;
                    let d_topk_idx = scratch.slot(be, 34, k * 4)?;
                    let d_topk_w = scratch.slot(be, 35, k * 4)?;
                    let d_act = scratch.slot(be, 36, k * pk.inter * 4)?;
                    let max_im = shared_experts.as_ref().map_or(0, |s| s.gate_proj.out_dim).max(pk.inter);
                    let bf16_sc = scratch.ensure_bf16(be, h.max(e).max(max_im) * 2)?;
                    gate_weight.forward_dev(be, bf16_sc, d_x, d_logits, 1)?;
                    let scoring_id = match cfg.scoring_func {
                        ScoringFunc::Sigmoid => 0,
                        ScoringFunc::Softmax => 1,
                    };
                    be.ds_v3_route(
                        d_logits, *d_bias, d_topk_idx, d_topk_w, 1, e, k,
                        cfg.n_group, cfg.topk_group, scoring_id, cfg.norm_topk_prob, cfg.routed_scaling_factor,
                    )?;
                    let has_shared = if let Some(sh) = shared_experts {
                        let sim = sh.gate_proj.out_dim;
                        let d_g = scratch.slot(be, 22, sim * 4)?;
                        let d_u = scratch.slot(be, 23, sim * 4)?;
                        sh.forward_clamped_dev(be, bf16_sc, d_x, d_g, d_u, d_out, 1, 0.0)?;
                        true
                    } else {
                        false
                    };
                    be.mxfp4_moe_gate_up_swiglu_decode(
                        d_x, pk.gate_codes, pk.gate_scales, pk.up_codes, pk.up_scales,
                        d_topk_idx, d_act, h, pk.inter, k, 0.0,
                    )?;
                    be.mxfp4_moe_down_reduce_decode(
                        d_act, pk.down_codes, pk.down_scales, d_topk_idx, d_topk_w,
                        d_out, h, pk.inter, k, has_shared,
                    )?;
                    return Ok(None);
                }
            }
            let logits = if gate_weight.is_device() {
                let d_logits = scratch.slot(be, 33, n_tok * e * 4)?;
                let bf16_sc = scratch.ensure_bf16(be, n_tok * h.max(e) * 2)?;
                gate_weight.forward_dev(be, bf16_sc, d_x, d_logits, n_tok)?;
                download(be, d_logits, n_tok * e)?
            } else {
                let x_host: Vec<f32> = download(be, d_x, n_tok * h)?;
                gate_weight.forward(be, scratch, &x_host, n_tok)?
            };
            let route = route_group_limited(
                &logits,
                n_tok,
                e,
                k,
                cfg.n_group,
                cfg.topk_group,
                cfg.scoring_func,
                e_score_correction_bias.as_deref(),
                cfg.norm_topk_prob,
                cfg.routed_scaling_factor,
            );
            let max_im = shared_experts
                .as_ref()
                .map_or(0, |s| s.gate_proj.out_dim)
                .max(experts[0].gate_proj.out_dim);

            if n_tok == 1 {
                let d_g = scratch.slot(be, 22, max_im * 4)?;
                let d_u = scratch.slot(be, 23, max_im * 4)?;
                let d_y = scratch.slot(be, 27, h * 4)?;
                let bf16_sc = scratch.ensure_bf16(be, h.max(max_im) * 2)?;
                if let Some(sh) = shared_experts {
                    sh.forward_clamped_dev(be, bf16_sc, d_x, d_g, d_u, d_out, 1, 0.0)?;
                } else {
                    be.memset0(d_out, h * 4)?;
                }
                for j in 0..k {
                    let eid = route.indices[j];
                    let w = route.weights[j];
                    experts[eid].forward_clamped_dev(be, bf16_sc, d_x, d_g, d_u, d_y, 1, 0.0)?;
                    be.ds_axpy(d_y, d_out, h, w)?;
                }
                return Ok(Some(route));
            }

            // Batched expert-grouped path for n_tok > 1 (prefill & training)
            let mut buckets: Vec<Vec<(usize, f32)>> = vec![Vec::new(); e];
            for t in 0..n_tok {
                for j in 0..k {
                    buckets[route.indices[t * k + j]].push((t, route.weights[t * k + j]));
                }
            }
            let mut flat_idx: Vec<i32> = Vec::with_capacity(n_tok * k);
            let mut flat_w: Vec<f32> = Vec::with_capacity(n_tok * k);
            let mut spans: Vec<(usize, usize, usize)> = Vec::new();
            let mut max_m_b = 0usize;
            for (eid, items) in buckets.iter().enumerate() {
                if items.is_empty() {
                    continue;
                }
                let start = flat_idx.len();
                max_m_b = max_m_b.max(items.len());
                for &(t, w) in items {
                    flat_idx.push(t as i32);
                    flat_w.push(w);
                }
                spans.push((eid, start, items.len()));
            }
            let total_routed = flat_idx.len();
            let work_m = n_tok.max(max_m_b);
            let d_g = scratch.slot(be, 22, work_m * max_im * 4)?;
            let d_u = scratch.slot(be, 23, work_m * max_im * 4)?;
            let bf16_sc = scratch.ensure_bf16(be, work_m * h.max(max_im) * 2)?;
            if let Some(sh) = shared_experts {
                sh.forward_clamped_dev(be, bf16_sc, d_x, d_g, d_u, d_out, n_tok, 0.0)?;
            } else {
                be.memset0(d_out, n_tok * h * 4)?;
            }
            if total_routed > 0 {
                let d_tok_idx = scratch.upload_slot(be, 37, &flat_idx)?;
                let d_tok_w = scratch.upload_slot(be, 38, &flat_w)?;
                let d_x_pack = scratch.slot(be, 50, total_routed * h * 4)?;
                let d_y_pack = scratch.slot(be, 51, total_routed * h * 4)?;
                be.ds_gather_rows(d_x, d_tok_idx, 0, d_x_pack, total_routed, h)?;
                for (eid, start, m_b) in spans {
                    let off = (start * h * 4) as u64;
                    experts[eid].forward_clamped_dev(
                        be, bf16_sc, d_x_pack + off, d_g, d_u, d_y_pack + off, m_b, 0.0,
                    )?;
                }
                be.ds_scatter_add_rows(d_y_pack, d_tok_idx, d_tok_w, d_out, total_routed, h)?;
            }
            Ok(Some(route))
        }
    }
}

/// GPU-resident V3 MLA forward (`d_x [n_tok, h]` -> `d_out [n_tok, h]`).
/// When `gpu_kv` is provided, maintains an O(1)-append expanded KV cache on GPU so each decode
/// token projects ONLY `n_tok = 1` row through `kv_b_proj` with zero CPU copies.
#[allow(clippy::too_many_arguments)]
fn v3_mla_forward_infer_dev<B: Backend>(
    be: &B,
    scratch: &mut DevScratch,
    cfg: &DeepSeekV3Config,
    d_inv_freq: DPtr,
    layer: &DevV3Layer,
    local_li: usize,
    global_li: usize,
    d_x: DPtr,
    d_out: DPtr,
    n_tok: usize,
    start_pos: usize,
    lora: Option<&MlaLoraLayer>,
    lscale: f32,
    gpu_kv: Option<&mut V3GpuKvCache>,
    host_cache: Option<&mut MlaKvCache>,
    need_repopulate_gpu_kv: bool,
) -> BResult {
    let nh = cfg.num_attention_heads;
    let nope = cfg.qk_nope_head_dim;
    let rd = cfg.qk_rope_head_dim;
    let vd = cfg.v_head_dim;
    let qk_d = nope + rd;
    let kvr = cfg.kv_lora_rank;
    let cs_scale = cfg.rope_cos_sin_scale();
    let attn_scale = cfg.attn_scale();

    // 1. Q path on GPU
    let d_q_full = scratch.slot(be, 2, n_tok * nh * qk_d * 4)?;
    match &layer.q_path {
        DevMlaQ::Lora { q_a, d_q_a_norm, q_b, q_lora_rank, .. } => {
            let qr = *q_lora_rank;
            let d_q_lat = scratch.slot(be, 0, n_tok * qr * 4)?;
            let d_q_lat_norm = scratch.slot(be, 1, n_tok * qr * 4)?;
            q_a.forward_lora_dev(be, scratch, d_x, d_q_lat, n_tok, lora.and_then(|l| l.q_a.as_ref()), lscale)?;
            be.rmsnorm_fwd(d_q_lat, *d_q_a_norm, d_q_lat_norm, n_tok, qr, cfg.rms_norm_eps)?;
            q_b.forward_lora_dev(be, scratch, d_q_lat_norm, d_q_full, n_tok, lora.and_then(|l| l.q_b.as_ref()), lscale)?;
        }
        DevMlaQ::Direct { q_proj } => {
            q_proj.forward_lora_dev(be, scratch, d_x, d_q_full, n_tok, lora.and_then(|l| l.q_proj.as_ref()), lscale)?;
        }
    }
    let d_qn = scratch.slot(be, 3, n_tok * nh * nope * 4)?;
    let d_qr = if rd > 0 { scratch.slot(be, 4, n_tok * nh * rd * 4)? } else { 0 };
    be.ds_rope_interleaved_split(d_q_full, d_inv_freq, d_qn, d_qr, n_tok, nh, nope, rd, start_pos)?;
    if rd > 0 && cs_scale != 1.0 {
        be.ds_axpy(d_qr, d_qr, n_tok * nh * rd, cs_scale - 1.0)?;
    }

    // 2. KV latent compression + RoPE on k_pe + RMSNorm on c_kv (100% GPU)
    let kv_out = kvr + rd;
    let d_kv_a = scratch.slot(be, 5, n_tok * kv_out * 4)?;
    layer.kv_a_proj.forward_lora_dev(be, scratch, d_x, d_kv_a, n_tok, lora.and_then(|l| l.kv_a.as_ref()), lscale)?;
    let d_c_kv_raw = scratch.slot(be, 6, n_tok * kvr * 4)?;
    let d_k_pe_new = if rd > 0 { scratch.slot(be, 7, n_tok * rd * 4)? } else { 0 };
    be.ds_rope_interleaved_split(d_kv_a, d_inv_freq, d_c_kv_raw, d_k_pe_new, n_tok, 1, kvr, rd, start_pos)?;
    if rd > 0 && cs_scale != 1.0 {
        be.ds_axpy(d_k_pe_new, d_k_pe_new, n_tok * rd, cs_scale - 1.0)?;
    }
    let d_c_kv_new = scratch.slot(be, 8, n_tok * kvr * 4)?;
    be.rmsnorm_fwd(d_c_kv_raw, layer.d_kv_a_norm, d_c_kv_new, n_tok, kvr, cfg.rms_norm_eps)?;

    // 3. Expand K/V & update cache
    let total_kv = start_pos + n_tok;
    let kv_b_stride = nope + vd;
    let kvb_ad = lora.and_then(|l| l.kv_b.as_ref());

    let (d_kn_all, d_kp_all, d_v_all) = if let Some(gkv) = gpu_kv {
        // Optional host MlaKvCache sync (needed for prefix cache / forward_with_cache callers)
        if let Some(hc) = host_cache {
            if need_repopulate_gpu_kv && start_pos > 0 {
                // One-time GPU batch expansion of restored prefix [0..start_pos]
                let ed = hc.entry_dim();
                let buf = &hc.layers[global_li];
                let mut ck_pre = vec![0.0f32; start_pos * kvr];
                let mut kp_pre = vec![0.0f32; start_pos * rd];
                for s in 0..start_pos {
                    ck_pre[s * kvr..(s + 1) * kvr].copy_from_slice(&buf[s * ed..s * ed + kvr]);
                    if rd > 0 {
                        kp_pre[s * rd..(s + 1) * rd].copy_from_slice(&buf[s * ed + kvr..(s + 1) * ed]);
                    }
                }
                let (d_kn_buf, d_kp_buf, d_v_buf) =
                    gkv.ensure_layer_cap(be, local_li, total_kv, 0, nh, nope, rd, vd)?;
                let d_ck_pre = scratch.upload_slot(be, 10, &ck_pre)?;
                let d_kvb_pre = scratch.slot(be, 9, start_pos * nh * kv_b_stride * 4)?;
                layer.kv_b_proj.forward_lora_dev(be, scratch, d_ck_pre, d_kvb_pre, start_pos, kvb_ad, lscale)?;
                be.ds_rope_interleaved_split(d_kvb_pre, 0, d_kn_buf, d_v_buf, start_pos, nh, nope, vd, 0)?;
                if rd > 0 {
                    upload(be, d_kp_buf, &kp_pre)?;
                }
            }
            // Append only the n_tok new compressed rows to host MlaKvCache
            let c_new_h: Vec<f32> = download(be, d_c_kv_new, n_tok * kvr)?;
            let kp_new_h: Vec<f32> = if rd > 0 { download(be, d_k_pe_new, n_tok * rd)? } else { Vec::new() };
            let ed = hc.entry_dim();
            let mut packed = vec![0.0f32; n_tok * ed];
            for t in 0..n_tok {
                packed[t * ed..t * ed + kvr].copy_from_slice(&c_new_h[t * kvr..(t + 1) * kvr]);
                if rd > 0 {
                    packed[t * ed + kvr..(t + 1) * ed].copy_from_slice(&kp_new_h[t * rd..(t + 1) * rd]);
                }
            }
            hc.append(global_li, &packed);
        }
        let valid_before = if need_repopulate_gpu_kv { start_pos } else { gkv.seq_len.min(start_pos) };
        let (d_kn_buf, d_kp_buf, d_v_buf) =
            gkv.ensure_layer_cap(be, local_li, total_kv, valid_before, nh, nope, rd, vd)?;
        // Project ONLY the n_tok new tokens through kv_b_proj and write directly into GPU KV cache at offset start_pos!
        let d_kvb_new = scratch.slot(be, 9, n_tok * nh * kv_b_stride * 4)?;
        layer.kv_b_proj.forward_lora_dev(be, scratch, d_c_kv_new, d_kvb_new, n_tok, kvb_ad, lscale)?;
        let kn_dst = d_kn_buf + (start_pos * nh * nope * 4) as u64;
        let v_dst = d_v_buf + (start_pos * nh * vd * 4) as u64;
        be.ds_rope_interleaved_split(d_kvb_new, 0, kn_dst, v_dst, n_tok, nh, nope, vd, 0)?;
        if rd > 0 {
            let kp_dst = d_kp_buf + (start_pos * rd * 4) as u64;
            be.copy_d2d(kp_dst, d_k_pe_new, n_tok * rd * 4)?;
        }
        (d_kn_buf, d_kp_buf, d_v_buf)
    } else {
        // Non-cached full forward pass (n_tok == total_kv, start_pos == 0)
        let d_kv_b = scratch.slot(be, 9, n_tok * nh * kv_b_stride * 4)?;
        layer.kv_b_proj.forward_lora_dev(be, scratch, d_c_kv_new, d_kv_b, n_tok, kvb_ad, lscale)?;
        let d_kn = scratch.slot(be, 10, n_tok * nh * nope * 4)?;
        let d_v = scratch.slot(be, 11, n_tok * nh * vd * 4)?;
        be.ds_rope_interleaved_split(d_kv_b, 0, d_kn, d_v, n_tok, nh, nope, vd, 0)?;
        (d_kn, d_k_pe_new, d_v)
    };

    // 4. Causal attention + output projection (100% GPU)
    let d_ctx = scratch.slot(be, 12, n_tok * nh * vd * 4)?;
    be.ds_csa_attn_fwd(
        d_qn, d_qr, d_kn_all, d_kp_all, d_v_all, 0, 0, d_ctx, 0,
        n_tok, total_kv, start_pos, nh, nh, nope, rd, vd, 0, attn_scale,
    )?;
    layer.o_proj.forward_lora_dev(be, scratch, d_ctx, d_out, n_tok, lora.and_then(|l| l.o_proj.as_ref()), lscale)
}

/// Run a contiguous slice of V3 layers 100% GPU-resident (`d_hidden` stays in slot `70` across all layers).
#[allow(clippy::too_many_arguments)]
fn v3_run_layers_infer_dev<B: Backend>(
    be: &B,
    scratch: &mut DevScratch,
    cfg: &DeepSeekV3Config,
    d_inv_freq: DPtr,
    layers: &[DevV3Layer],
    global_start: usize,
    hidden_in: &[f32],
    n_tok: usize,
    start_pos: usize,
    lora: Option<&[MlaLoraLayer]>,
    lscale: f32,
    mut gpu_kv: Option<&mut V3GpuKvCache>,
    mut host_cache: Option<&mut MlaKvCache>,
    need_repopulate_gpu_kv: bool,
) -> BResult<DPtr> {
    let h = cfg.hidden_size;
    let d_hidden = scratch.upload_slot(be, 70, &hidden_in[..n_tok * h])?;
    let d_x_norm = scratch.slot(be, 71, n_tok * h * 4)?;
    let d_sub_out = scratch.slot(be, 72, n_tok * h * 4)?;

    for (local_i, layer) in layers.iter().enumerate() {
        let global_li = global_start + local_i;
        let lora_l = lora.map(|s| &s[local_i]);
        be.rmsnorm_fwd(d_hidden, layer.d_input_ln, d_x_norm, n_tok, h, cfg.rms_norm_eps)?;
        v3_mla_forward_infer_dev(
            be,
            scratch,
            cfg,
            d_inv_freq,
            layer,
            local_i,
            global_li,
            d_x_norm,
            d_sub_out,
            n_tok,
            start_pos,
            lora_l,
            lscale,
            gpu_kv.as_deref_mut(),
            host_cache.as_deref_mut(),
            need_repopulate_gpu_kv,
        )?;
        be.ds_axpy(d_sub_out, d_hidden, n_tok * h, 1.0)?;

        be.rmsnorm_fwd(d_hidden, layer.d_post_ln, d_x_norm, n_tok, h, cfg.rms_norm_eps)?;
        v3_ffn_forward_dev(be, scratch, cfg, layer, d_x_norm, d_sub_out, n_tok)?;
        be.ds_axpy(d_sub_out, d_hidden, n_tok * h, 1.0)?;
    }
    if let Some(gkv) = gpu_kv {
        gkv.seq_len = start_pos + n_tok;
    }
    Ok(d_hidden)
}

/// True multi-sequence batched GPU decode step for DeepSeek-V3 / GLM / Kimi (`B = positions.len()`
/// concurrent sequences in ONE forward pass): all linear projections (Q, KV_a, KV_b, O, Dense/MoE FFN)
/// run batched across all `B` sequences (amortizing weight HBM reads by `B×`), while per-sequence
/// RoPE, KV cache append, and MLA attention operate on each sequence's `batch_kvs[b]` at `positions[b]`.
#[allow(clippy::too_many_arguments)]
fn v3_run_layers_decode_batch_dev<B: Backend>(
    be: &B,
    scratch: &mut DevScratch,
    cfg: &DeepSeekV3Config,
    d_inv_freq: DPtr,
    layers: &[DevV3Layer],
    hidden_in: &[f32],
    positions: &[usize],
    lora: Option<&[MlaLoraLayer]>,
    lscale: f32,
    batch_kvs: &mut [V3GpuKvCache],
) -> BResult<DPtr> {
    let bsz = positions.len();
    let h = cfg.hidden_size;
    let nh = cfg.num_attention_heads;
    let nope = cfg.qk_nope_head_dim;
    let rd = cfg.qk_rope_head_dim;
    let vd = cfg.v_head_dim;
    let qk_d = nope + rd;
    let kvr = cfg.kv_lora_rank;
    let kv_out = kvr + rd;
    let kv_b_stride = nope + vd;
    let cs_scale = cfg.rope_cos_sin_scale();
    let attn_scale = cfg.attn_scale();

    let d_hidden = scratch.upload_slot(be, 70, &hidden_in[..bsz * h])?;
    let d_x_norm = scratch.slot(be, 71, bsz * h * 4)?;
    let d_sub_out = scratch.slot(be, 72, bsz * h * 4)?;

    for (local_i, layer) in layers.iter().enumerate() {
        let lora_l = lora.map(|s| &s[local_i]);
        be.rmsnorm_fwd(d_hidden, layer.d_input_ln, d_x_norm, bsz, h, cfg.rms_norm_eps)?;

        // 1. Batched Q projection across all B sequences
        let d_q_full = scratch.slot(be, 2, bsz * nh * qk_d * 4)?;
        match &layer.q_path {
            DevMlaQ::Lora { q_a, d_q_a_norm, q_b, q_lora_rank, .. } => {
                let qr = *q_lora_rank;
                let d_q_lat = scratch.slot(be, 0, bsz * qr * 4)?;
                let d_q_lat_norm = scratch.slot(be, 1, bsz * qr * 4)?;
                q_a.forward_lora_dev(be, scratch, d_x_norm, d_q_lat, bsz, lora_l.and_then(|l| l.q_a.as_ref()), lscale)?;
                be.rmsnorm_fwd(d_q_lat, *d_q_a_norm, d_q_lat_norm, bsz, qr, cfg.rms_norm_eps)?;
                q_b.forward_lora_dev(be, scratch, d_q_lat_norm, d_q_full, bsz, lora_l.and_then(|l| l.q_b.as_ref()), lscale)?;
            }
            DevMlaQ::Direct { q_proj } => {
                q_proj.forward_lora_dev(be, scratch, d_x_norm, d_q_full, bsz, lora_l.and_then(|l| l.q_proj.as_ref()), lscale)?;
            }
        }
        let d_qn = scratch.slot(be, 3, bsz * nh * nope * 4)?;
        let d_qr = if rd > 0 { scratch.slot(be, 4, bsz * nh * rd * 4)? } else { 0 };
        for (b, &pos) in positions.iter().enumerate() {
            let q_off = (b * nh * qk_d * 4) as u64;
            let qn_off = (b * nh * nope * 4) as u64;
            let qr_off = if rd > 0 { (b * nh * rd * 4) as u64 } else { 0 };
            be.ds_rope_interleaved_split(
                d_q_full + q_off, d_inv_freq, d_qn + qn_off, if rd > 0 { d_qr + qr_off } else { 0 },
                1, nh, nope, rd, pos,
            )?;
        }
        if rd > 0 && cs_scale != 1.0 {
            be.ds_axpy(d_qr, d_qr, bsz * nh * rd, cs_scale - 1.0)?;
        }

        // 2. Batched KV latent compression + per-sequence RoPE + batched RMSNorm + batched kv_b_proj
        let d_kv_a = scratch.slot(be, 5, bsz * kv_out * 4)?;
        layer.kv_a_proj.forward_lora_dev(be, scratch, d_x_norm, d_kv_a, bsz, lora_l.and_then(|l| l.kv_a.as_ref()), lscale)?;
        let d_c_kv_raw = scratch.slot(be, 6, bsz * kvr * 4)?;
        let d_k_pe_new = if rd > 0 { scratch.slot(be, 7, bsz * rd * 4)? } else { 0 };
        for (b, &pos) in positions.iter().enumerate() {
            let kva_off = (b * kv_out * 4) as u64;
            let ckv_off = (b * kvr * 4) as u64;
            let kp_off = if rd > 0 { (b * rd * 4) as u64 } else { 0 };
            be.ds_rope_interleaved_split(
                d_kv_a + kva_off, d_inv_freq, d_c_kv_raw + ckv_off, if rd > 0 { d_k_pe_new + kp_off } else { 0 },
                1, 1, kvr, rd, pos,
            )?;
        }
        if rd > 0 && cs_scale != 1.0 {
            be.ds_axpy(d_k_pe_new, d_k_pe_new, bsz * rd, cs_scale - 1.0)?;
        }
        let d_c_kv_new = scratch.slot(be, 8, bsz * kvr * 4)?;
        be.rmsnorm_fwd(d_c_kv_raw, layer.d_kv_a_norm, d_c_kv_new, bsz, kvr, cfg.rms_norm_eps)?;

        let d_kvb_new = scratch.slot(be, 9, bsz * nh * kv_b_stride * 4)?;
        layer.kv_b_proj.forward_lora_dev(be, scratch, d_c_kv_new, d_kvb_new, bsz, lora_l.and_then(|l| l.kv_b.as_ref()), lscale)?;

        // 3. Per-sequence KV append + MLA attention
        let d_ctx = scratch.slot(be, 12, bsz * nh * vd * 4)?;
        for (b, &pos) in positions.iter().enumerate() {
            let total_kv = pos + 1;
            let valid_before = batch_kvs[b].seq_len.min(pos);
            let (d_kn_buf, d_kp_buf, d_v_buf) =
                batch_kvs[b].ensure_layer_cap(be, local_i, total_kv, valid_before, nh, nope, rd, vd)?;
            let kn_dst = d_kn_buf + (pos * nh * nope * 4) as u64;
            let v_dst = d_v_buf + (pos * nh * vd * 4) as u64;
            be.ds_rope_interleaved_split(
                d_kvb_new + (b * nh * kv_b_stride * 4) as u64, 0, kn_dst, v_dst, 1, nh, nope, vd, 0,
            )?;
            if rd > 0 {
                be.copy_d2d(d_kp_buf + (pos * rd * 4) as u64, d_k_pe_new + (b * rd * 4) as u64, rd * 4)?;
            }
            be.ds_csa_attn_fwd(
                d_qn + (b * nh * nope * 4) as u64,
                if rd > 0 { d_qr + (b * nh * rd * 4) as u64 } else { 0 },
                d_kn_buf,
                d_kp_buf,
                d_v_buf,
                0,
                0,
                d_ctx + (b * nh * vd * 4) as u64,
                0,
                1,
                total_kv,
                pos,
                nh,
                nh,
                nope,
                rd,
                vd,
                0,
                attn_scale,
            )?;
        }

        // 4. Batched O proj + residual + post_ln + batched Dense/MoE FFN + residual
        layer.o_proj.forward_lora_dev(be, scratch, d_ctx, d_sub_out, bsz, lora_l.and_then(|l| l.o_proj.as_ref()), lscale)?;
        be.ds_axpy(d_sub_out, d_hidden, bsz * h, 1.0)?;

        be.rmsnorm_fwd(d_hidden, layer.d_post_ln, d_x_norm, bsz, h, cfg.rms_norm_eps)?;
        v3_ffn_forward_dev(be, scratch, cfg, layer, d_x_norm, d_sub_out, bsz)?;
        be.ds_axpy(d_sub_out, d_hidden, bsz * h, 1.0)?;
    }

    for (b, &pos) in positions.iter().enumerate() {
        batch_kvs[b].seq_len = pos + 1;
    }
    Ok(d_hidden)
}

/// GPU-resident final RMSNorm + `lm_head` projection (`last_only` computes only the final row).
#[allow(clippy::too_many_arguments)]
fn v3_head_forward_dev<B: Backend>(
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
        download(be, d_logits, m_out * vocab)
    } else {
        let x_norm: Vec<f32> = download(be, d_x_norm, m_out * h)?;
        d_lm_head.forward(be, scratch, &x_norm, m_out)
    }
}

/// Chunked GPU-resident `lm_head` + `ce_rows` returning only per-token target log-probabilities
/// (`[targets.len()]`, `4 B/tok`) without downloading `[n_tok, vocab]` logits to CPU.
#[allow(clippy::too_many_arguments)]
pub(super) fn head_logprobs_dev<B: Backend>(
    be: &B,
    scratch: &mut DevScratch,
    d_x_norm: DPtr,
    d_lm_head: &DevLinear,
    targets: &[i32],
    n_tok: usize,
    h: usize,
    vocab: usize,
) -> BResult<Vec<f32>> {
    let m_tg = targets.len().min(n_tok);
    if m_tg == 0 {
        return Ok(vec![0.0f32; targets.len()]);
    }
    let chunk_rows = (64 * 1024 * 1024 / vocab.max(1)).clamp(1, m_tg);
    let d_logits = scratch.slot(be, 55, chunk_rows * vocab * 4)?;
    let bf16_sc = scratch.ensure_bf16(be, chunk_rows * h.max(vocab) * 2)?;
    let d_targets = scratch.upload_slot(be, 95, &targets[..m_tg])?;
    let d_logp = scratch.slot(be, 97, m_tg * 4)?;
    for c0 in (0..m_tg).step_by(chunk_rows) {
        let m = (m_tg - c0).min(chunk_rows);
        d_lm_head.forward_dev(be, bf16_sc, d_x_norm + (c0 * h * 4) as u64, d_logits, m)?;
        be.ce_rows(
            d_logits,
            d_targets + (c0 * 4) as u64,
            0,
            0,
            d_logp + (c0 * 4) as u64,
            m,
            vocab,
            false,
        )?;
    }
    let mut lp: Vec<f32> = download(be, d_logp, m_tg)?;
    lp.resize(targets.len(), 0.0);
    Ok(lp)
}

/// Chunked GPU-resident `lm_head` forward + in-place `ce_rows` gradient + `lm_head` backward.
/// Computes `d_dh_final = dlogits @ W_lm_head` directly on GPU (bounded to <= 256 MiB logits scratch)
/// and returns per-token target `logp` (`[n_tok]`).
/// Sign convention matches `be.ce_rows`: `dlogits[r, j] = weights[r] * (1_{j==t} - softmax(logits)[r, j])`.
#[allow(clippy::too_many_arguments)]
pub(super) fn head_weighted_ce_bwd_dev<B: Backend>(
    be: &B,
    scratch: &mut DevScratch,
    d_x_norm: DPtr,
    d_lm_head: &DevLinear,
    targets: &[i32],
    weights: &[f32],
    n_tok: usize,
    h: usize,
    vocab: usize,
    d_dh_final: DPtr,
) -> BResult<Vec<f32>> {
    if n_tok == 0 {
        return Ok(Vec::new());
    }
    let chunk_rows = (64 * 1024 * 1024 / vocab.max(1)).clamp(1, n_tok);
    let d_logits = scratch.slot(be, 55, chunk_rows * vocab * 4)?;
    let bf16_sc = scratch.ensure_bf16(be, chunk_rows * h.max(vocab) * 2)?;
    let d_targets = scratch.upload_slot(be, 95, &targets[..n_tok])?;
    let d_weights = scratch.upload_slot(be, 96, &weights[..n_tok])?;
    let d_logp = scratch.slot(be, 97, n_tok * 4)?;
    for c0 in (0..n_tok).step_by(chunk_rows) {
        let m = (n_tok - c0).min(chunk_rows);
        d_lm_head.forward_dev(be, bf16_sc, d_x_norm + (c0 * h * 4) as u64, d_logits, m)?;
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
        d_lm_head.backward_dx_dev(
            be,
            bf16_sc,
            d_logits,
            d_dh_final + (c0 * h * 4) as u64,
            m,
            false,
        )?;
    }
    download(be, d_logp, n_tok)
}

/// GPU-resident V3 training forward pass across a contiguous slice of layers.
/// Saves only compact `V3Saved` (`h_in`, `h_mid`, `lse`, `ctx`, `route`, tiny `[n_tok, r]` LoRA intermediates)
/// and recomputes Q/K/V/norm intermediates on GPU during backward to slash PCIe traffic.
#[allow(clippy::too_many_arguments)]
fn v3_run_layers_train_dev<B: Backend>(
    be: &B,
    scratch: &mut DevScratch,
    cfg: &DeepSeekV3Config,
    d_inv_freq: DPtr,
    layers: &[DevV3Layer],
    hidden_in: &[f32],
    n_tok: usize,
    lora: Option<&[MlaLoraLayer]>,
    lscale: f32,
) -> BResult<(DPtr, Vec<V3Saved>)> {
    let h = cfg.hidden_size;
    let nh = cfg.num_attention_heads;
    let nope = cfg.qk_nope_head_dim;
    let rd = cfg.qk_rope_head_dim;
    let vd = cfg.v_head_dim;
    let qk_d = nope + rd;
    let kvr = cfg.kv_lora_rank;
    let kv_b_stride = nope + vd;
    let cs_scale = cfg.rope_cos_sin_scale();
    let attn_scale = cfg.attn_scale();

    let d_hidden = scratch.upload_slot(be, 70, &hidden_in[..n_tok * h])?;
    let d_x_norm = scratch.slot(be, 71, n_tok * h * 4)?;
    let d_sub_out = scratch.slot(be, 72, n_tok * h * 4)?;
    let mut saved = Vec::with_capacity(layers.len());

    for (local_i, layer) in layers.iter().enumerate() {
        let lora_l = lora.map(|s| &s[local_i]);
        let h_in: Vec<f32> = download(be, d_hidden, n_tok * h)?;
        be.rmsnorm_fwd(d_hidden, layer.d_input_ln, d_x_norm, n_tok, h, cfg.rms_norm_eps)?;

        // 1. Q path + save tiny LoRA tmp
        let d_q_full = scratch.slot(be, 2, n_tok * nh * qk_d * 4)?;
        let (tmp_qa, tmp_qb, tmp_qp) = match &layer.q_path {
            DevMlaQ::Lora { q_a, d_q_a_norm, q_b, q_lora_rank, .. } => {
                let qr = *q_lora_rank;
                let d_q_lat = scratch.slot(be, 0, n_tok * qr * 4)?;
                let d_q_lat_norm = scratch.slot(be, 1, n_tok * qr * 4)?;
                let tqa = q_a.forward_lora_dev_tmp(be, scratch, d_x_norm, d_q_lat, n_tok, lora_l.and_then(|l| l.q_a.as_ref()), lscale)?;
                be.rmsnorm_fwd(d_q_lat, *d_q_a_norm, d_q_lat_norm, n_tok, qr, cfg.rms_norm_eps)?;
                let tqb = q_b.forward_lora_dev_tmp(be, scratch, d_q_lat_norm, d_q_full, n_tok, lora_l.and_then(|l| l.q_b.as_ref()), lscale)?;
                (tqa, tqb, Vec::new())
            }
            DevMlaQ::Direct { q_proj } => {
                let tqp = q_proj.forward_lora_dev_tmp(be, scratch, d_x_norm, d_q_full, n_tok, lora_l.and_then(|l| l.q_proj.as_ref()), lscale)?;
                (Vec::new(), Vec::new(), tqp)
            }
        };
        let d_qn = scratch.slot(be, 3, n_tok * nh * nope * 4)?;
        let d_qr = if rd > 0 { scratch.slot(be, 4, n_tok * nh * rd * 4)? } else { 0 };
        be.ds_rope_interleaved_split(d_q_full, d_inv_freq, d_qn, d_qr, n_tok, nh, nope, rd, 0)?;
        if rd > 0 && cs_scale != 1.0 {
            be.ds_axpy(d_qr, d_qr, n_tok * nh * rd, cs_scale - 1.0)?;
        }

        // 2. KV path
        let kv_out = kvr + rd;
        let d_kv_a = scratch.slot(be, 5, n_tok * kv_out * 4)?;
        let tmp_kva = layer.kv_a_proj.forward_lora_dev_tmp(be, scratch, d_x_norm, d_kv_a, n_tok, lora_l.and_then(|l| l.kv_a.as_ref()), lscale)?;
        let d_c_kv_raw = scratch.slot(be, 6, n_tok * kvr * 4)?;
        let d_k_pe = if rd > 0 { scratch.slot(be, 7, n_tok * rd * 4)? } else { 0 };
        be.ds_rope_interleaved_split(d_kv_a, d_inv_freq, d_c_kv_raw, d_k_pe, n_tok, 1, kvr, rd, 0)?;
        if rd > 0 && cs_scale != 1.0 {
            be.ds_axpy(d_k_pe, d_k_pe, n_tok * rd, cs_scale - 1.0)?;
        }
        let d_c_kv = scratch.slot(be, 8, n_tok * kvr * 4)?;
        be.rmsnorm_fwd(d_c_kv_raw, layer.d_kv_a_norm, d_c_kv, n_tok, kvr, cfg.rms_norm_eps)?;
        let d_kv_b = scratch.slot(be, 9, n_tok * nh * kv_b_stride * 4)?;
        let tmp_kvb = layer.kv_b_proj.forward_lora_dev_tmp(be, scratch, d_c_kv, d_kv_b, n_tok, lora_l.and_then(|l| l.kv_b.as_ref()), lscale)?;
        let d_kn = scratch.slot(be, 10, n_tok * nh * nope * 4)?;
        let d_v = scratch.slot(be, 11, n_tok * nh * vd * 4)?;
        be.ds_rope_interleaved_split(d_kv_b, 0, d_kn, d_v, n_tok, nh, nope, vd, 0)?;

        // 3. Causal attention + o_proj
        let d_ctx = scratch.slot(be, 12, n_tok * nh * vd * 4)?;
        let d_lse = scratch.slot(be, 13, n_tok * nh * 4)?;
        be.ds_csa_attn_fwd(
            d_qn, d_qr, d_kn, d_k_pe, d_v, 0, 0, d_ctx, d_lse,
            n_tok, n_tok, 0, nh, nh, nope, rd, vd, 0, attn_scale,
        )?;
        let ctx: Vec<f32> = download(be, d_ctx, n_tok * nh * vd)?;
        let lse: Vec<f32> = download(be, d_lse, n_tok * nh)?;
        let tmp_o = layer.o_proj.forward_lora_dev_tmp(be, scratch, d_ctx, d_sub_out, n_tok, lora_l.and_then(|l| l.o_proj.as_ref()), lscale)?;
        be.ds_axpy(d_sub_out, d_hidden, n_tok * h, 1.0)?;

        // 4. FFN / MoE on GPU
        let h_mid: Vec<f32> = download(be, d_hidden, n_tok * h)?;
        be.rmsnorm_fwd(d_hidden, layer.d_post_ln, d_x_norm, n_tok, h, cfg.rms_norm_eps)?;
        let route = v3_ffn_forward_dev(be, scratch, cfg, layer, d_x_norm, d_sub_out, n_tok)?;
        be.ds_axpy(d_sub_out, d_hidden, n_tok * h, 1.0)?;

        saved.push(V3Saved { h_in, h_mid, lse, ctx, route, tmp_qa, tmp_qb, tmp_qp, tmp_kva, tmp_kvb, tmp_o });
    }
    Ok((d_hidden, saved))
}

/// GPU-resident V3 training backward pass across a contiguous slice of layers (`d_dh` stays on GPU in slot `70`).
#[allow(clippy::too_many_arguments)]
fn v3_run_layers_backward_train_dev<B: Backend>(
    be: &B,
    scratch: &mut DevScratch,
    cfg: &DeepSeekV3Config,
    d_inv_freq: DPtr,
    layers: &[DevV3Layer],
    saved: &[V3Saved],
    d_dh: DPtr,
    n_tok: usize,
    lora: Option<&[MlaLoraLayer]>,
    mut grads: Option<&mut [MlaLoraLayer]>,
    lscale: f32,
) -> BResult<DPtr> {
    let h = cfg.hidden_size;
    let nh = cfg.num_attention_heads;
    let nope = cfg.qk_nope_head_dim;
    let rd = cfg.qk_rope_head_dim;
    let vd = cfg.v_head_dim;
    let qk_d = nope + rd;
    let kvr = cfg.kv_lora_rank;
    let kv_b_stride = nope + vd;
    let cs_scale = cfg.rope_cos_sin_scale();
    let attn_scale = cfg.attn_scale();

    for local_i in (0..layers.len()).rev() {
        let layer = &layers[local_i];
        let s = &saved[local_i];
        let lora_l = lora.map(|sl| &sl[local_i]);
        let mut grad_l = grads.as_deref_mut().map(|g| &mut g[local_i]);

        // 1. FFN / MoE backward on GPU (batched expert-grouped!)
        let d_h_mid = scratch.upload_slot(be, 73, &s.h_mid)?;
        let d_x_norm2 = scratch.slot(be, 71, n_tok * h * 4)?;
        be.rmsnorm_fwd(d_h_mid, layer.d_post_ln, d_x_norm2, n_tok, h, cfg.rms_norm_eps)?;
        let d_dx_norm2 = scratch.slot(be, 34, n_tok * h * 4)?;

        match &layer.ffn {
            DevV3Ffn::Dense(mlp) => {
                let im = mlp.gate_proj.out_dim;
                let d_g = scratch.slot(be, 22, n_tok * im * 4)?;
                let d_u = scratch.slot(be, 23, n_tok * im * 4)?;
                let d_act = scratch.slot(be, 24, n_tok * im * 4)?;
                let d_dg = scratch.slot(be, 25, n_tok * im * 4)?;
                let d_du = scratch.slot(be, 26, n_tok * im * 4)?;
                let bf16_sc = scratch.ensure_bf16(be, n_tok * h.max(im) * 2)?;
                mlp.backward_clamped_dev(be, bf16_sc, d_x_norm2, d_dh, d_g, d_u, d_act, d_dg, d_du, d_dx_norm2, n_tok, 0.0, false)?;
            }
            DevV3Ffn::Moe { gate_weight, shared_experts, experts, .. } => {
                let route = s.route.as_ref().unwrap();
                let e = cfg.n_routed_experts;
                let k = cfg.num_experts_per_tok;
                let mut buckets: Vec<Vec<(usize, usize, f32)>> = vec![Vec::new(); e];
                for t in 0..n_tok {
                    for j in 0..k {
                        buckets[route.indices[t * k + j]].push((t, j, route.weights[t * k + j]));
                    }
                }
                let mut flat_tok: Vec<i32> = Vec::with_capacity(n_tok * k);
                let mut flat_w: Vec<f32> = Vec::with_capacity(n_tok * k);
                let mut flat_slot: Vec<usize> = Vec::with_capacity(n_tok * k);
                let mut spans: Vec<(usize, usize, usize)> = Vec::new();
                let mut max_m_b = 0usize;
                for (eid, items) in buckets.iter().enumerate() {
                    if items.is_empty() {
                        continue;
                    }
                    let start = flat_tok.len();
                    max_m_b = max_m_b.max(items.len());
                    for &(t, j, w) in items {
                        flat_tok.push(t as i32);
                        flat_w.push(w);
                        flat_slot.push(t * k + j);
                    }
                    spans.push((eid, start, items.len()));
                }
                let total_routed = flat_tok.len();
                let max_im = shared_experts.as_ref().map_or(0, |sh| sh.gate_proj.out_dim).max(experts[0].gate_proj.out_dim);
                let work_m = n_tok.max(max_m_b);
                let d_g = scratch.slot(be, 22, work_m * max_im * 4)?;
                let d_u = scratch.slot(be, 23, work_m * max_im * 4)?;
                let d_act = scratch.slot(be, 24, work_m * max_im * 4)?;
                let d_dg = scratch.slot(be, 25, work_m * max_im * 4)?;
                let d_du = scratch.slot(be, 26, work_m * max_im * 4)?;
                let bf16_sc = scratch.ensure_bf16(be, work_m * h.max(max_im) * 2)?;
                if let Some(sh) = shared_experts {
                    sh.backward_clamped_dev(be, bf16_sc, d_x_norm2, d_dh, d_g, d_u, d_act, d_dg, d_du, d_dx_norm2, n_tok, 0.0, false)?;
                } else {
                    be.memset0(d_dx_norm2, n_tok * h * 4)?;
                }
                let mut dw_all = vec![0.0f32; n_tok * k];
                if total_routed > 0 {
                    let d_tok_idx = scratch.upload_slot(be, 37, &flat_tok)?;
                    let d_tok_w = scratch.upload_slot(be, 38, &flat_w)?;
                    let d_dw = scratch.slot(be, 39, total_routed * 4)?;
                    let d_x_pack = scratch.slot(be, 50, total_routed * h * 4)?;
                    let d_sd_pack = scratch.slot(be, 51, total_routed * h * 4)?;
                    let d_y_tmp = scratch.slot(be, 27, max_m_b * h * 4)?;
                    let d_dx_tmp = scratch.slot(be, 28, max_m_b * h * 4)?;
                    be.ds_gather_rows(d_x_norm2, d_tok_idx, 0, d_x_pack, total_routed, h)?;
                    be.ds_gather_rows(d_dh, d_tok_idx, d_tok_w, d_sd_pack, total_routed, h)?;
                    for (eid, start, m_b) in spans {
                        let row_off = (start * h * 4) as u64;
                        let idx_off = (start * 4) as u64;
                        experts[eid].forward_and_backward_clamped_dev(
                            be, bf16_sc, d_x_pack + row_off, d_sd_pack + row_off,
                            d_g, d_u, d_act, d_y_tmp, d_dg, d_du, d_dx_tmp, m_b, 0.0,
                        )?;
                        be.ds_row_dot_gather(d_dh, d_tok_idx + idx_off, d_y_tmp, d_dw + idx_off, m_b, h)?;
                        be.ds_scatter_add_rows(d_dx_tmp, d_tok_idx + idx_off, 0, d_dx_norm2, m_b, h)?;
                    }
                    let dw_flat: Vec<f32> = download(be, d_dw, total_routed)?;
                    for (i, &slot) in flat_slot.iter().enumerate() {
                        dw_all[slot] = dw_flat[i];
                    }
                }
                let mut dgate_l = vec![0.0f32; n_tok * e];
                let mut dsc = vec![0.0f32; k];
                for t in 0..n_tok {
                    let dw = &dw_all[t * k..(t + 1) * k];
                    let sc_row = &route.scores[t * e..(t + 1) * e];
                    if cfg.norm_topk_prob && k > 1 {
                        let sum_s: f32 = (0..k).map(|j| sc_row[route.indices[t * k + j]]).sum();
                        let denom = sum_s + 1e-20;
                        let dot_ws: f32 = (0..k)
                            .map(|j| dw[j] * cfg.routed_scaling_factor * (sc_row[route.indices[t * k + j]] / denom))
                            .sum();
                        for j in 0..k {
                            dsc[j] = (dw[j] * cfg.routed_scaling_factor - dot_ws) / denom;
                        }
                    } else {
                        for j in 0..k {
                            dsc[j] = dw[j] * cfg.routed_scaling_factor;
                        }
                    }
                    let dl = &mut dgate_l[t * e..(t + 1) * e];
                    match cfg.scoring_func {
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
                if gate_weight.is_device() {
                    let d_dgl = scratch.upload_slot(be, 33, &dgate_l)?;
                    let bf16_sc = scratch.ensure_bf16(be, n_tok * h.max(e) * 2)?;
                    gate_weight.backward_dx_dev(be, bf16_sc, d_dgl, d_dx_norm2, n_tok, true)?;
                } else {
                    let mut dx_gate = vec![0.0f32; n_tok * h];
                    gate_weight.backward_dx(be, scratch, &dgate_l, n_tok, &mut dx_gate)?;
                    let d_dxg = scratch.upload_slot(be, 33, &dx_gate)?;
                    be.ds_axpy(d_dxg, d_dx_norm2, n_tok * h, 1.0)?;
                }
            }
        }
        // Residual + post_attention_layernorm backward: d_dh += rmsnorm_bwd(h_mid, post_ln, dx_norm2)
        be.rmsnorm_bwd(d_h_mid, layer.d_post_ln, d_dx_norm2, d_dh, n_tok, h, cfg.rms_norm_eps, true)?;

        // 2. o_proj backward on GPU
        let d_ctx = scratch.upload_slot(be, 12, &s.ctx)?;
        let d_dctx = scratch.slot(be, 14, n_tok * nh * vd * 4)?;
        layer.o_proj.backward_lora_dev(
            be, scratch, d_ctx, d_dh, d_dctx, n_tok, &s.tmp_o,
            lora_l.and_then(|l| l.o_proj.as_ref()),
            grad_l.as_deref_mut().and_then(|g| g.o_proj.as_mut()),
            lscale, false,
        )?;

        // 3. Recompute MLA Q/K/V intermediates on GPU from h_in (eliminating large PCIe transfers!)
        let d_h_in = scratch.upload_slot(be, 73, &s.h_in)?;
        let d_x_norm1 = scratch.slot(be, 71, n_tok * h * 4)?;
        be.rmsnorm_fwd(d_h_in, layer.d_input_ln, d_x_norm1, n_tok, h, cfg.rms_norm_eps)?;

        let d_q_full = scratch.slot(be, 2, n_tok * nh * qk_d * 4)?;
        match &layer.q_path {
            DevMlaQ::Lora { q_a, d_q_a_norm, q_b, q_lora_rank, .. } => {
                let qr = *q_lora_rank;
                let d_q_lat = scratch.slot(be, 0, n_tok * qr * 4)?;
                let d_q_lat_norm = scratch.slot(be, 1, n_tok * qr * 4)?;
                q_a.forward_lora_dev(be, scratch, d_x_norm1, d_q_lat, n_tok, lora_l.and_then(|l| l.q_a.as_ref()), lscale)?;
                be.rmsnorm_fwd(d_q_lat, *d_q_a_norm, d_q_lat_norm, n_tok, qr, cfg.rms_norm_eps)?;
                q_b.forward_lora_dev(be, scratch, d_q_lat_norm, d_q_full, n_tok, lora_l.and_then(|l| l.q_b.as_ref()), lscale)?;
            }
            DevMlaQ::Direct { q_proj } => {
                q_proj.forward_lora_dev(be, scratch, d_x_norm1, d_q_full, n_tok, lora_l.and_then(|l| l.q_proj.as_ref()), lscale)?;
            }
        }
        let d_qn = scratch.slot(be, 3, n_tok * nh * nope * 4)?;
        let d_qr = if rd > 0 { scratch.slot(be, 4, n_tok * nh * rd * 4)? } else { 0 };
        be.ds_rope_interleaved_split(d_q_full, d_inv_freq, d_qn, d_qr, n_tok, nh, nope, rd, 0)?;
        if rd > 0 && cs_scale != 1.0 {
            be.ds_axpy(d_qr, d_qr, n_tok * nh * rd, cs_scale - 1.0)?;
        }

        let kv_out = kvr + rd;
        let d_kv_a = scratch.slot(be, 5, n_tok * kv_out * 4)?;
        layer.kv_a_proj.forward_lora_dev(be, scratch, d_x_norm1, d_kv_a, n_tok, lora_l.and_then(|l| l.kv_a.as_ref()), lscale)?;
        let d_c_kv_raw = scratch.slot(be, 6, n_tok * kvr * 4)?;
        let d_k_pe = if rd > 0 { scratch.slot(be, 7, n_tok * rd * 4)? } else { 0 };
        be.ds_rope_interleaved_split(d_kv_a, d_inv_freq, d_c_kv_raw, d_k_pe, n_tok, 1, kvr, rd, 0)?;
        if rd > 0 && cs_scale != 1.0 {
            be.ds_axpy(d_k_pe, d_k_pe, n_tok * rd, cs_scale - 1.0)?;
        }
        let d_c_kv = scratch.slot(be, 8, n_tok * kvr * 4)?;
        be.rmsnorm_fwd(d_c_kv_raw, layer.d_kv_a_norm, d_c_kv, n_tok, kvr, cfg.rms_norm_eps)?;
        let d_kv_b = scratch.slot(be, 9, n_tok * nh * kv_b_stride * 4)?;
        layer.kv_b_proj.forward_lora_dev(be, scratch, d_c_kv, d_kv_b, n_tok, lora_l.and_then(|l| l.kv_b.as_ref()), lscale)?;
        let d_kn = scratch.slot(be, 10, n_tok * nh * nope * 4)?;
        let d_v = scratch.slot(be, 11, n_tok * nh * vd * 4)?;
        be.ds_rope_interleaved_split(d_kv_b, 0, d_kn, d_v, n_tok, nh, nope, vd, 0)?;

        // 4. Attention backward on GPU
        let d_lse = scratch.upload_slot(be, 13, &s.lse)?;
        let d_dqn = scratch.slot(be, 15, n_tok * nh * nope * 4)?;
        let d_dqr = if rd > 0 { scratch.slot(be, 16, n_tok * nh * rd * 4)? } else { 0 };
        let d_dkn = scratch.slot(be, 17, n_tok * nh * nope * 4)?;
        let d_dkp = if rd > 0 { scratch.slot(be, 18, n_tok * rd * 4)? } else { 0 };
        let d_dv = scratch.slot(be, 19, n_tok * nh * vd * 4)?;
        be.memset0(d_dkn, n_tok * nh * nope * 4)?;
        if rd > 0 {
            be.memset0(d_dkp, n_tok * rd * 4)?;
        }
        be.memset0(d_dv, n_tok * nh * vd * 4)?;
        be.ds_csa_attn_bwd(
            d_qn, d_qr, d_kn, d_k_pe, d_v, d_ctx, d_lse, d_dctx, 0, 0,
            d_dqn, d_dqr, d_dkn, d_dkp, d_dv,
            n_tok, n_tok, 0, nh, nh, nope, rd, vd, 0, attn_scale,
        )?;

        // 5. Pack [dk_nope, dv] -> dkv_b -> kv_b backward -> kv_a_norm bwd -> pack [dc_kv_raw, inv_rope(dk_pe)] -> kv_a backward
        let d_dkv_b = scratch.slot(be, 20, n_tok * nh * kv_b_stride * 4)?;
        be.ds_rope_interleaved_merge(d_dkn, d_dv, 0, d_dkv_b, n_tok, nh, nope, vd, 0, false, false)?;
        let d_dc_kv = scratch.slot(be, 21, n_tok * kvr * 4)?;
        layer.kv_b_proj.backward_lora_dev(
            be, scratch, d_c_kv, d_dkv_b, d_dc_kv, n_tok, &s.tmp_kvb,
            lora_l.and_then(|l| l.kv_b.as_ref()),
            grad_l.as_deref_mut().and_then(|g| g.kv_b.as_mut()),
            lscale, false,
        )?;
        let d_dc_kv_raw = scratch.slot(be, 17, n_tok * kvr * 4)?;
        be.rmsnorm_bwd(d_c_kv_raw, layer.d_kv_a_norm, d_dc_kv, d_dc_kv_raw, n_tok, kvr, cfg.rms_norm_eps, false)?;
        if rd > 0 && cs_scale != 1.0 {
            be.ds_axpy(d_dkp, d_dkp, n_tok * rd, cs_scale - 1.0)?;
        }
        let d_dkv_a = scratch.slot(be, 20, n_tok * kv_out * 4)?;
        be.ds_rope_interleaved_merge(d_dc_kv_raw, d_dkp, d_inv_freq, d_dkv_a, n_tok, 1, kvr, rd, 0, true, false)?;
        let d_dx_norm1 = scratch.slot(be, 29, n_tok * h * 4)?;
        layer.kv_a_proj.backward_lora_dev(
            be, scratch, d_x_norm1, d_dkv_a, d_dx_norm1, n_tok, &s.tmp_kva,
            lora_l.and_then(|l| l.kv_a.as_ref()),
            grad_l.as_deref_mut().and_then(|g| g.kv_a.as_mut()),
            lscale, false,
        )?;

        // 6. Pack [dq_nope, inv_rope(dq_rope)] -> dq_full -> Q path backward (accumulating into d_dx_norm1)
        if rd > 0 && cs_scale != 1.0 {
            be.ds_axpy(d_dqr, d_dqr, n_tok * nh * rd, cs_scale - 1.0)?;
        }
        let d_dq_full = scratch.slot(be, 20, n_tok * nh * qk_d * 4)?;
        be.ds_rope_interleaved_merge(d_dqn, d_dqr, d_inv_freq, d_dq_full, n_tok, nh, nope, rd, 0, true, false)?;
        match &layer.q_path {
            DevMlaQ::Lora { q_a, d_q_a_norm, q_b, q_lora_rank, .. } => {
                let qr = *q_lora_rank;
                let d_q_lat = scratch.slot(be, 0, n_tok * qr * 4)?;
                let d_q_lat_norm = scratch.slot(be, 1, n_tok * qr * 4)?;
                let d_dq_lat_norm = scratch.slot(be, 21, n_tok * qr * 4)?;
                q_b.backward_lora_dev(
                    be, scratch, d_q_lat_norm, d_dq_full, d_dq_lat_norm, n_tok, &s.tmp_qb,
                    lora_l.and_then(|l| l.q_b.as_ref()),
                    grad_l.as_deref_mut().and_then(|g| g.q_b.as_mut()),
                    lscale, false,
                )?;
                let d_dq_lat = scratch.slot(be, 17, n_tok * qr * 4)?;
                be.rmsnorm_bwd(d_q_lat, *d_q_a_norm, d_dq_lat_norm, d_dq_lat, n_tok, qr, cfg.rms_norm_eps, false)?;
                q_a.backward_lora_dev(
                    be, scratch, d_x_norm1, d_dq_lat, d_dx_norm1, n_tok, &s.tmp_qa,
                    lora_l.and_then(|l| l.q_a.as_ref()),
                    grad_l.as_deref_mut().and_then(|g| g.q_a.as_mut()),
                    lscale, true,
                )?;
            }
            DevMlaQ::Direct { q_proj } => {
                q_proj.backward_lora_dev(
                    be, scratch, d_x_norm1, d_dq_full, d_dx_norm1, n_tok, &s.tmp_qp,
                    lora_l.and_then(|l| l.q_proj.as_ref()),
                    grad_l.as_deref_mut().and_then(|g| g.q_proj.as_mut()),
                    lscale, true,
                )?;
            }
        }

        // 7. Residual + input_layernorm backward: d_dh += rmsnorm_bwd(h_in, input_ln, dx_norm1)
        be.rmsnorm_bwd(d_h_in, layer.d_input_ln, d_dx_norm1, d_dh, n_tok, h, cfg.rms_norm_eps, true)?;
    }
    Ok(d_dh)
}

struct DevV3LoraLayer {
    q_a: Option<DevLoraAdapter>,
    q_b: Option<DevLoraAdapter>,
    q_proj: Option<DevLoraAdapter>,
    kv_a: Option<DevLoraAdapter>,
    kv_b: Option<DevLoraAdapter>,
    o_proj: Option<DevLoraAdapter>,
}

struct DevV3LoraSet {
    layers: Vec<DevV3LoraLayer>,
    allocs: Vec<DPtr>,
    max_r: usize,
    synced_epoch: u64,
}

impl DevV3LoraSet {
    fn upload_from<B: Backend>(be: &B, set: &DeepSeekLoraSet, epoch: u64) -> BResult<Self> {
        let mut allocs = Vec::new();
        let mut layers = Vec::with_capacity(set.layers.len());
        let mut max_r = set.r.max(1);
        for l in &set.layers {
            let mut up = |opt: &Option<LoraAdapter>| -> BResult<Option<DevLoraAdapter>> {
                match opt {
                    Some(ad) => {
                        max_r = max_r.max(ad.r);
                        Ok(Some(DevLoraAdapter::upload_new(be, ad, &mut allocs)?))
                    }
                    None => Ok(None),
                }
            };
            layers.push(DevV3LoraLayer {
                q_a: up(&l.q_a)?,
                q_b: up(&l.q_b)?,
                q_proj: up(&l.q_proj)?,
                kv_a: up(&l.kv_a)?,
                kv_b: up(&l.kv_b)?,
                o_proj: up(&l.o_proj)?,
            });
        }
        Ok(Self { layers, allocs, max_r, synced_epoch: epoch })
    }

    fn free_all<B: Backend>(&mut self, be: &B) {
        for &p in &self.allocs {
            be.free(p);
        }
        self.allocs.clear();
        self.layers.clear();
    }
}

/// Quantized DeepSeek-V3 / V2 / GLM / Kimi runner generic over any `Backend` (`HostBackend` or `CudaBackend`).
/// Request admitted dynamically mid-decode into [`DeepSeekV3BackendRunner::generate_batch_continuous`].
pub struct V3BatchReq<'a> {
    pub prompt: Vec<u32>,
    pub max_new: usize,
    pub sampler: SamplerConfig,
    pub seed: u64,
    pub stops: Vec<u32>,
    pub on_token: Box<dyn FnMut(u32) -> bool + 'a>,
    pub on_done: Option<Box<dyn FnOnce(Result<(), String>) + 'a>>,
}

pub struct DeepSeekV3BackendRunner<B: Backend> {
    pub be: B,
    pub cfg: DeepSeekV3Config,
    pub linear_format: LinearFormat,
    embed_tokens: Vec<f32>,
    layers: Vec<DevV3Layer>,
    d_norm: DPtr,
    d_lm_head: DevLinear,
    d_rope_inv_freq: DPtr,
    allocs: Vec<DPtr>,
    scratch: DevScratch,
    gpu_kv: V3GpuKvCache,
    pub(super) decode_graph_greedy: Option<(u64, u64, u64, u64)>, // (kv_epoch, scratch_epoch, lora_epoch, exec_handle)
    decode_graph_logits: Option<(u64, u64, u64, u64)>, // (kv_epoch, scratch_epoch, lora_epoch, exec_handle)
    pub(super) graph_failed: bool,
    pub lora: Option<DeepSeekLoraSet>,
    lora_enabled: bool,
    lora_epoch: u64,
    lora_dev: Option<DevV3LoraSet>,
    lora_registry: DsLoraRegistry<DeepSeekLoraSet>,
    adam: Option<AdamState>,
    prefix_cache: DeepSeekPrefixCache,
}

impl<B: Backend> Drop for DeepSeekV3BackendRunner<B> {
    fn drop(&mut self) {
        self.clear_decode_graphs();
        if let Some(mut ld) = self.lora_dev.take() {
            ld.free_all(&self.be);
        }
        self.gpu_kv.free_all(&self.be);
        self.scratch.free_all(&self.be);
        for &p in &self.allocs {
            self.be.free(p);
        }
    }
}

impl<B: Backend> DeepSeekV3BackendRunner<B> {
    /// Load a DeepSeek-V3/V2/GLM/Kimi `.hsfq` file onto `be` (device 0).
    pub fn load_hsfq(be: B, path: &Path) -> Result<Self, String> {
        be.set_device(0)?;
        let f = StFile::open(path)?;
        if f.metadata.get("format").map(|s| s.as_str()) != Some(HSFQ_DEEPSEEK_V3_FORMAT) {
            return Err(format!("{}: not a DeepSeek-V3 hsfq file", path.display()));
        }
        let cfg = DeepSeekV3Config::from_json(f.metadata.get("config_json").ok_or("hsfq: missing config_json")?)?;
        let linear_format = LinearFormat::parse(f.metadata.get("linear_format").map(|s| s.as_str()).unwrap_or("nf4"))?;

        let embed_tokens = f.read_f32("model.embed_tokens.weight")?;
        let norm = f.read_f32("model.norm.weight")?;
        let lm_head_f32 = if f.info("lm_head.weight").is_some() {
            f.read_f32("lm_head.weight")?
        } else {
            embed_tokens.clone()
        };

        let mut allocs = Vec::new();
        let d_norm = alloc_upload_f32(&be, &norm, &mut allocs)?;
        let d_lm_head = DevLinear::from_f32_dense(&be, &lm_head_f32, cfg.vocab_size, cfg.hidden_size, true, &mut allocs)?;
        let mut layers = Vec::with_capacity(cfg.num_hidden_layers);
        for li in 0..cfg.num_hidden_layers {
            layers.push(load_v3_layer_hsfq(&be, &f, &cfg, li, &mut allocs)?);
        }

        let rope_inv_freq = cfg.rope_inv_freq();
        let d_rope_inv_freq = alloc_upload_f32(&be, &rope_inv_freq, &mut allocs)?;
        let n_layers = cfg.num_hidden_layers;
        Ok(Self {
            be,
            cfg,
            linear_format,
            embed_tokens,
            layers,
            d_norm,
            d_lm_head,
            d_rope_inv_freq,
            allocs,
            scratch: DevScratch::new(),
            gpu_kv: V3GpuKvCache::new(n_layers),
            decode_graph_greedy: None,
            decode_graph_logits: None,
            graph_failed: false,
            lora: None,
            lora_enabled: true,
            lora_epoch: 0,
            lora_dev: None,
            lora_registry: DsLoraRegistry::new(),
            adam: None,
            prefix_cache: DeepSeekPrefixCache::with_budget_mb(DEFAULT_PREFIX_CACHE_ENTRIES, DEFAULT_PREFIX_CACHE_MB),
        })
    }

    /// Load a DeepSeek-V3/V2/GLM/Kimi HF directory directly onto `be`, quantizing linears on the fly.
    pub fn load_hf_dir(be: B, dir: &Path, fmt: LinearFormat) -> Result<Self, String> {
        be.set_device(0)?;
        let model = DeepSeekV3Model::load_hf_dir(dir)?;
        let cfg = model.cfg.clone();
        let mut allocs = Vec::new();
        let d_norm = alloc_upload_f32(&be, &model.norm, &mut allocs)?;
        let d_lm_head = DevLinear::from_f32_dense(&be, &model.lm_head, cfg.vocab_size, cfg.hidden_size, true, &mut allocs)?;
        let mut layers = Vec::with_capacity(cfg.num_hidden_layers);
        for layer in &model.layers {
            layers.push(load_v3_layer_model(&be, &cfg, layer, fmt, &mut allocs)?);
        }
        let rope_inv_freq = cfg.rope_inv_freq();
        let d_rope_inv_freq = alloc_upload_f32(&be, &rope_inv_freq, &mut allocs)?;
        let n_layers = cfg.num_hidden_layers;
        Ok(Self {
            be,
            cfg,
            linear_format: fmt,
            embed_tokens: model.embed_tokens,
            layers,
            d_norm,
            d_lm_head,
            d_rope_inv_freq,
            allocs,
            scratch: DevScratch::new(),
            gpu_kv: V3GpuKvCache::new(n_layers),
            decode_graph_greedy: None,
            decode_graph_logits: None,
            graph_failed: false,
            lora: None,
            lora_enabled: true,
            lora_epoch: 0,
            lora_dev: None,
            lora_registry: DsLoraRegistry::new(),
            adam: None,
            prefix_cache: DeepSeekPrefixCache::with_budget_mb(DEFAULT_PREFIX_CACHE_ENTRIES, DEFAULT_PREFIX_CACHE_MB),
        })
    }

    /// Number of quantized (NF4 or MXFP4) device-resident linear layers currently loaded.
    pub fn quantized_linear_count(&self) -> usize {
        count_v3_quantized_layers(&self.layers)
    }

    /// Initialize QLoRA adapters + AdamW optimizer state.
    pub fn init_lora(&mut self, r: usize, alpha: f32, seed: u64) {
        let mut rng = Rng::new(seed);
        let set = DeepSeekLoraSet::init(&self.cfg, r, alpha, &mut rng);
        let total = v3_lora_layers_numel(&set.layers);
        self.lora = Some(set);
        self.lora_enabled = true;
        let id = self.lora_registry.allocate_ephemeral_id();
        self.lora_registry.set_active(id, None);
        self.adam = Some(AdamState::new(total));
        self.invalidate_lora_dev();
        self.prefix_cache.clear();
        self.gpu_kv.reset();
    }

    /// Temporarily enable or disable LoRA adapters (e.g. for frozen base reference logprobs).
    pub fn set_lora_enabled(&mut self, enabled: bool) {
        if self.lora_enabled != enabled {
            self.lora_enabled = enabled;
            self.invalidate_lora_dev();
            self.gpu_kv.reset();
        }
    }

    /// Register a named LoRA adapter in memory for zero-reload hot-swapping.
    pub fn register_lora_adapter(&mut self, name: &str, path: &Path) -> Result<u64, String> {
        let set = load_v3_lora_file(path, &self.cfg)?;
        self.lora_registry.register(name, set)
    }

    /// Hot-swap the active LoRA adapter in memory (`None` or `Some("base")` disables LoRA with `adapter_id = 0`).
    /// Preserves prefix KV-cache entries across adapters via `adapter_id` tagging.
    pub fn select_lora_adapter(&mut self, name: Option<&str>) -> Result<u64, String> {
        match name.map(str::trim).filter(|s| !s.is_empty()) {
            None | Some("base") => {
                if self.lora_enabled || self.lora_registry.active_id() != 0 {
                    self.gpu_kv.reset();
                }
                self.lora_enabled = false;
                self.lora_registry.set_active(0, None);
                self.invalidate_lora_dev();
                Ok(0)
            }
            Some(n) => {
                let (id, adapter) = self
                    .lora_registry
                    .get(n)
                    .ok_or_else(|| format!("unknown DeepSeek-V3 LoRA adapter '{n}'"))?;
                if self.lora_registry.active_id() == id && self.lora_enabled && self.lora.is_some() {
                    return Ok(id);
                }
                let cloned = adapter.clone();
                self.lora = Some(cloned);
                self.lora_enabled = true;
                self.lora_registry.set_active(id, Some(n.to_string()));
                self.invalidate_lora_dev();
                self.gpu_kv.reset();
                Ok(id)
            }
        }
    }

    /// Return all registered LoRA adapter names.
    pub fn registered_adapters(&self) -> Vec<String> {
        self.lora_registry.registered_names()
    }

    /// Return the currently active `adapter_id` (`0` when base model / LoRA disabled).
    pub fn active_adapter_id(&self) -> u64 {
        if self.lora_enabled && self.lora.is_some() {
            self.lora_registry.active_id()
        } else {
            0
        }
    }

    /// Return the currently active registered adapter name, if any.
    pub fn active_adapter_name(&self) -> Option<&str> {
        if self.lora_enabled && self.lora.is_some() {
            self.lora_registry.active_name()
        } else {
            None
        }
    }

    /// Configure the LRU prefix KV-cache memory budget in MiB (`0` disables caching).
    pub fn set_prefix_cache_mb(&mut self, max_mb: usize) {
        self.prefix_cache.set_budget_mb(max_mb);
    }

    /// Snapshot current prefix KV-cache statistics (`hits`, `misses`, `saved_prefill_tokens`).
    pub fn prefix_cache_stats(&self) -> DeepSeekPrefixCacheStats {
        self.prefix_cache.stats()
    }

    /// Clear all cached prefix KV states.
    pub fn clear_prefix_cache(&mut self) {
        self.prefix_cache.clear();
        self.gpu_kv.reset();
    }

    /// Save LoRA adapters to a safetensors file.
    pub fn save_lora(&self, path: &Path) -> Result<(), String> {
        let lora = self.lora.as_ref().ok_or("save_lora: LoRA not initialized")?;
        save_v3_lora_file(path, &self.cfg, lora.r, lora.alpha, &lora.layers)
    }

    /// Load LoRA adapters from a safetensors file and reset AdamW state.
    pub fn load_lora(&mut self, path: &Path) -> Result<(), String> {
        let set = load_v3_lora_file(path, &self.cfg)?;
        let total = v3_lora_layers_numel(&set.layers);
        self.lora = Some(set);
        self.lora_enabled = true;
        let id = self.lora_registry.allocate_ephemeral_id();
        self.lora_registry.set_active(id, None);
        self.adam = Some(AdamState::new(total));
        self.invalidate_lora_dev();
        self.prefix_cache.clear();
        self.gpu_kv.reset();
        Ok(())
    }

    pub(super) fn invalidate_lora_dev(&mut self) {
        self.lora_epoch = self.lora_epoch.wrapping_add(1);
        self.clear_decode_graphs();
        if let Some(mut ld) = self.lora_dev.take() {
            ld.free_all(&self.be);
        }
    }

    fn sync_lora_dev(&mut self) -> BResult {
        let lscale = if self.lora_enabled { self.lora.as_ref().map_or(0.0, |l| l.scale()) } else { 0.0 };
        if lscale == 0.0 {
            return Ok(());
        }
        if self.lora_dev.as_ref().is_some_and(|ld| ld.synced_epoch == self.lora_epoch) {
            return Ok(());
        }
        if let Some(mut old) = self.lora_dev.take() {
            old.free_all(&self.be);
        }
        if let Some(ref set) = self.lora {
            self.be.set_device(0)?;
            let uploaded = DevV3LoraSet::upload_from(&self.be, set, self.lora_epoch)?;
            self.lora_dev = Some(uploaded);
        }
        Ok(())
    }

    pub(super) fn clear_decode_graphs(&mut self) {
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
        if self.cfg.qk_nope_head_dim > 256 || self.cfg.qk_rope_head_dim > 128 || self.cfg.v_head_dim > 256 {
            return false;
        }
        for layer in &self.layers {
            match &layer.q_path {
                DevMlaQ::Lora { q_a, q_b, .. } => {
                    if !q_a.is_device() || !q_b.is_device() { return false; }
                }
                DevMlaQ::Direct { q_proj } => {
                    if !q_proj.is_device() { return false; }
                }
            }
            if !layer.kv_a_proj.is_device() || !layer.kv_b_proj.is_device() || !layer.o_proj.is_device() {
                return false;
            }
            match &layer.ffn {
                DevV3Ffn::Dense(m) => {
                    if !m.gate_proj.is_device() || !m.up_proj.is_device() || !m.down_proj.is_device() {
                        return false;
                    }
                }
                DevV3Ffn::Moe { gate_weight, shared_experts, packed, .. } => {
                    if !gate_weight.is_device() || packed.is_none() {
                        return false;
                    }
                    if let Some(sh) = shared_experts {
                        if !sh.gate_proj.is_device() || !sh.up_proj.is_device() || !sh.down_proj.is_device() {
                            return false;
                        }
                    }
                }
            }
        }
        true
    }

    /// Execute one single-token GPU decode step via CUDA Graph capture & replay (0 CPU launch bubbles!).
    fn try_run_decode_graph(&mut self, token: u32, pos: usize, greedy: bool) -> BResult<bool> {
        if !self.can_capture_decode_graph() {
            return Ok(false);
        }
        self.be.set_device(0)?;
        let h = self.cfg.hidden_size;
        let nh = self.cfg.num_attention_heads;
        let nope = self.cfg.qk_nope_head_dim;
        let rd = self.cfg.qk_rope_head_dim;
        let vd = self.cfg.v_head_dim;
        let qk_d = nope + rd;
        let kvr = self.cfg.kv_lora_rank;
        let kv_out = kvr + rd;
        let kv_b_stride = nope + vd;
        let v = self.cfg.vocab_size;
        let eps = self.cfg.rms_norm_eps;
        let cs_scale = self.cfg.rope_cos_sin_scale();
        let attn_scale = self.cfg.attn_scale();
        let e = self.cfg.n_routed_experts;
        let k = self.cfg.num_experts_per_tok;
        let scoring_id = match self.cfg.scoring_func {
            ScoringFunc::Sigmoid => 0,
            ScoringFunc::Softmax => 1,
        };
        let total_kv = pos + 1;
        let valid_before = if pos == 0 { 0 } else { self.gpu_kv.seq_len.min(pos) };

        // 1. Pre-ensure ALL persistent GPU KV buffers and scratch slots BEFORE graph capture / epoch check.
        let mut kv_ptrs: Vec<(DPtr, DPtr, DPtr)> = Vec::with_capacity(self.layers.len());
        let mut max_im = self.cfg.intermediate_size.max(self.cfg.moe_intermediate_size);
        if self.cfg.n_shared_experts > 0 {
            max_im = max_im.max(self.cfg.n_shared_experts * self.cfg.moe_intermediate_size);
        }
        for li in 0..self.layers.len() {
            kv_ptrs.push(self.gpu_kv.ensure_layer_cap(&self.be, li, total_kv, valid_before, nh, nope, rd, vd)?);
        }

        let max_qr = self.cfg.q_lora_rank.unwrap_or(1).max(1);
        let max_bf16_dim = h
            .max(v)
            .max(nh * qk_d)
            .max(nh * kv_b_stride)
            .max(nh * vd)
            .max(kv_out)
            .max(max_qr)
            .max(max_im)
            .max(e);

        let d_hidden = self.scratch.slot(&self.be, 70, h * 4)?;
        let d_x_norm = self.scratch.slot(&self.be, 71, h * 4)?;
        let d_sub_out = self.scratch.slot(&self.be, 72, h * 4)?;
        let d_q_lat = self.scratch.slot(&self.be, 0, max_qr * 4)?;
        let d_q_lat_norm = self.scratch.slot(&self.be, 1, max_qr * 4)?;
        let d_q_full = self.scratch.slot(&self.be, 2, nh * qk_d * 4)?;
        let d_qn = self.scratch.slot(&self.be, 3, nh * nope * 4)?;
        let d_qr = if rd > 0 { self.scratch.slot(&self.be, 4, nh * rd * 4)? } else { 0 };
        let d_kv_a = self.scratch.slot(&self.be, 5, kv_out * 4)?;
        let d_c_kv_raw = self.scratch.slot(&self.be, 6, kvr * 4)?;
        let d_k_pe_new = if rd > 0 { self.scratch.slot(&self.be, 7, rd * 4)? } else { 0 };
        let d_c_kv_new = self.scratch.slot(&self.be, 8, kvr * 4)?;
        let d_kvb_new = self.scratch.slot(&self.be, 9, nh * kv_b_stride * 4)?;
        let d_ctx = self.scratch.slot(&self.be, 12, nh * vd * 4)?;
        let d_g = self.scratch.slot(&self.be, 22, max_im.max(1) * 4)?;
        let d_u = self.scratch.slot(&self.be, 23, max_im.max(1) * 4)?;
        let d_r_logits = self.scratch.slot(&self.be, 33, e.max(1) * 4)?;
        let d_topk_idx = self.scratch.slot(&self.be, 34, k.max(1) * 4)?;
        let d_topk_w = self.scratch.slot(&self.be, 35, k.max(1) * 4)?;
        let d_act = self.scratch.slot(&self.be, 36, (k.max(1) * self.cfg.moe_intermediate_size.max(1)) * 4)?;
        let d_logits = self.scratch.slot(&self.be, 55, v * 4)?;
        let d_pos = self.scratch.slot(&self.be, 84, 4)?;
        let d_idx = self.scratch.slot(&self.be, 85, 4)?;
        let lscale = if self.lora_enabled { self.lora.as_ref().map_or(0.0, |l| l.scale()) } else { 0.0 };
        if lscale != 0.0 {
            self.sync_lora_dev()?;
        }
        let max_lora_r = self.lora_dev.as_ref().map_or(1, |ld| ld.max_r).max(1);
        let d_lora_tmp = if lscale != 0.0 {
            self.scratch.slot(&self.be, 86, max_lora_r * 4)?
        } else {
            0
        };
        let bf16_sc = self.scratch.ensure_bf16(&self.be, max_bf16_dim * 2)?;

        // 2. Upload per-step dynamic inputs (embedding + position) OUTSIDE the graph.
        let hidden = self.embed(&[token]);
        upload(&self.be, d_hidden, &hidden)?;
        upload(&self.be, d_pos, &[pos as i32])?;

        // 3. Check cached graph against (kv_epoch, scratch_epoch, lora_epoch).
        let kv_ep = self.gpu_kv.cap_epoch;
        let sc_ep = self.scratch.alloc_epoch();
        let lr_ep = self.lora_epoch;
        let cached = if greedy { self.decode_graph_greedy } else { self.decode_graph_logits };
        let exec_g = if let Some((ck, cs, cl, g)) = cached {
            if ck == kv_ep && cs == sc_ep && cl == lr_ep {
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
            let lora_layers_dev = if lscale != 0.0 { self.lora_dev.as_ref().map(|ld| ld.layers.as_slice()) } else { None };
            let cap_res: BResult = (|| {
                for (li, layer) in self.layers.iter().enumerate() {
                    let ll_dev = lora_layers_dev.and_then(|ls| ls.get(li));
                    self.be.rmsnorm_fwd(d_hidden, layer.d_input_ln, d_x_norm, 1, h, eps)?;
                    match &layer.q_path {
                        DevMlaQ::Lora { q_a, d_q_a_norm, q_b, q_lora_rank } => {
                            q_a.forward_dev(&self.be, bf16_sc, d_x_norm, d_q_lat, 1)?;
                            if let Some(ad) = ll_dev.and_then(|ll| ll.q_a.as_ref()) {
                                ad.apply_dev(&self.be, d_x_norm, d_q_lat, d_lora_tmp, 1, lscale)?;
                            }
                            self.be.rmsnorm_fwd(d_q_lat, *d_q_a_norm, d_q_lat_norm, 1, *q_lora_rank, eps)?;
                            q_b.forward_dev(&self.be, bf16_sc, d_q_lat_norm, d_q_full, 1)?;
                            if let Some(ad) = ll_dev.and_then(|ll| ll.q_b.as_ref()) {
                                ad.apply_dev(&self.be, d_q_lat_norm, d_q_full, d_lora_tmp, 1, lscale)?;
                            }
                        }
                        DevMlaQ::Direct { q_proj } => {
                            q_proj.forward_dev(&self.be, bf16_sc, d_x_norm, d_q_full, 1)?;
                            if let Some(ad) = ll_dev.and_then(|ll| ll.q_proj.as_ref()) {
                                ad.apply_dev(&self.be, d_x_norm, d_q_full, d_lora_tmp, 1, lscale)?;
                            }
                        }
                    }
                    self.be.ds_rope_interleaved_split_pos(
                        d_q_full, self.d_rope_inv_freq, d_qn, d_qr, nh, nope, rd, d_pos, cs_scale,
                    )?;

                    layer.kv_a_proj.forward_dev(&self.be, bf16_sc, d_x_norm, d_kv_a, 1)?;
                    if let Some(ad) = ll_dev.and_then(|ll| ll.kv_a.as_ref()) {
                        ad.apply_dev(&self.be, d_x_norm, d_kv_a, d_lora_tmp, 1, lscale)?;
                    }
                    self.be.ds_rope_interleaved_split_pos(
                        d_kv_a, self.d_rope_inv_freq, d_c_kv_raw, d_k_pe_new, 1, kvr, rd, d_pos, cs_scale,
                    )?;
                    self.be.rmsnorm_fwd(d_c_kv_raw, layer.d_kv_a_norm, d_c_kv_new, 1, kvr, eps)?;
                    layer.kv_b_proj.forward_dev(&self.be, bf16_sc, d_c_kv_new, d_kvb_new, 1)?;
                    if let Some(ad) = ll_dev.and_then(|ll| ll.kv_b.as_ref()) {
                        ad.apply_dev(&self.be, d_c_kv_new, d_kvb_new, d_lora_tmp, 1, lscale)?;
                    }
                    let (d_kn_buf, d_kp_buf, d_v_buf) = kv_ptrs[li];
                    self.be.ds_mla_kv_scatter_pos(
                        d_kvb_new, d_k_pe_new, d_kn_buf, d_kp_buf, d_v_buf, d_pos, nh, nope, rd, vd,
                    )?;
                    self.be.ds_mla_attn_decode_pos(
                        d_qn, d_qr, d_kn_buf, d_kp_buf, d_v_buf, d_ctx, d_pos, nh, nh, nope, rd, vd, attn_scale,
                    )?;
                    layer.o_proj.forward_dev(&self.be, bf16_sc, d_ctx, d_sub_out, 1)?;
                    if let Some(ad) = ll_dev.and_then(|ll| ll.o_proj.as_ref()) {
                        ad.apply_dev(&self.be, d_ctx, d_sub_out, d_lora_tmp, 1, lscale)?;
                    }
                    self.be.ds_axpy(d_sub_out, d_hidden, h, 1.0)?;

                    self.be.rmsnorm_fwd(d_hidden, layer.d_post_ln, d_x_norm, 1, h, eps)?;
                    match &layer.ffn {
                        DevV3Ffn::Dense(m) => {
                            m.forward_clamped_dev(&self.be, bf16_sc, d_x_norm, d_g, d_u, d_sub_out, 1, 0.0)?;
                        }
                        DevV3Ffn::Moe { gate_weight, d_bias, shared_experts, packed, .. } => {
                            let pk = packed.as_ref().unwrap();
                            gate_weight.forward_dev(&self.be, bf16_sc, d_x_norm, d_r_logits, 1)?;
                            self.be.ds_v3_route(
                                d_r_logits, *d_bias, d_topk_idx, d_topk_w, 1, e, k,
                                self.cfg.n_group, self.cfg.topk_group, scoring_id,
                                self.cfg.norm_topk_prob, self.cfg.routed_scaling_factor,
                            )?;
                            let has_shared = if let Some(sh) = shared_experts {
                                sh.forward_clamped_dev(&self.be, bf16_sc, d_x_norm, d_g, d_u, d_sub_out, 1, 0.0)?;
                                true
                            } else {
                                false
                            };
                            self.be.mxfp4_moe_gate_up_swiglu_decode(
                                d_x_norm, pk.gate_codes, pk.gate_scales, pk.up_codes, pk.up_scales,
                                d_topk_idx, d_act, h, pk.inter, k, 0.0,
                            )?;
                            self.be.mxfp4_moe_down_reduce_decode(
                                d_act, pk.down_codes, pk.down_scales, d_topk_idx, d_topk_w,
                                d_sub_out, h, pk.inter, k, has_shared,
                            )?;
                        }
                    }
                    self.be.ds_axpy(d_sub_out, d_hidden, h, 1.0)?;
                }

                // Final norm + LM head + optional greedy argmax
                self.be.rmsnorm_fwd(d_hidden, self.d_norm, d_x_norm, 1, h, eps)?;
                self.d_lm_head.forward_dev(&self.be, bf16_sc, d_x_norm, d_logits, 1)?;
                if greedy {
                    self.be.ds_argmax(d_logits, d_idx, v)?;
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
                self.decode_graph_greedy = Some((kv_ep, sc_ep, lr_ep, g));
            } else {
                self.decode_graph_logits = Some((kv_ep, sc_ep, lr_ep, g));
            }
            g
        };

        // 4. Replay the captured CUDA Graph and advance GPU KV position.
        self.be.graph_launch(exec_g)?;
        self.gpu_kv.seq_len = total_kv;
        Ok(true)
    }

    fn forward_step_gpu_greedy(&mut self, token: u32, start_pos: usize) -> BResult<u32> {
        if self.try_run_decode_graph(token, start_pos, true)? {
            let d_idx = self.scratch.slot(&self.be, 85, 4)?;
            let idx: Vec<i32> = download(&self.be, d_idx, 1)?;
            return Ok(idx[0] as u32);
        }
        let logits = self.forward_with_cache_inner(&[token], None, start_pos, true)?;
        let mut best_i = 0usize;
        let mut best_v = f32::NEG_INFINITY;
        for (i, &val) in logits.iter().enumerate() {
            if val > best_v {
                best_v = val;
                best_i = i;
            }
        }
        Ok(best_i as u32)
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

    /// Full-sequence quantized forward pass returning logits `[tokens.len(), vocab_size]`.
    pub fn forward(&mut self, tokens: &[u32]) -> BResult<Vec<f32>> {
        self.be.set_device(0)?;
        let n_tok = tokens.len();
        let h = self.cfg.hidden_size;
        let hidden = self.embed(tokens);
        let lscale = if self.lora_enabled {
            self.lora.as_ref().map_or(0.0, |l| l.scale())
        } else {
            0.0
        };
        let lora_sl = if self.lora_enabled { self.lora.as_ref().map(|l| l.layers.as_slice()) } else { None };
        let d_hidden = v3_run_layers_infer_dev(
            &self.be, &mut self.scratch, &self.cfg, self.d_rope_inv_freq, &self.layers, 0,
            &hidden, n_tok, 0, lora_sl, lscale, None, None, false,
        )?;
        v3_head_forward_dev(
            &self.be, &mut self.scratch, d_hidden, self.d_norm, &self.d_lm_head,
            n_tok, false, h, self.cfg.vocab_size, self.cfg.rms_norm_eps,
        )
    }

    /// Mean-pooled, L2-normalized final hidden states before `lm_head` (`[hidden_size]`).
    pub fn forward_hidden_pooled(&self, tokens: &[u32]) -> Result<Vec<f32>, String> {
        if tokens.is_empty() {
            return Err("deepseek_v3 forward_hidden_pooled: empty tokens".into());
        }
        self.be.set_device(0)?;
        let n_tok = tokens.len();
        let h = self.cfg.hidden_size;
        let hidden = self.embed(tokens);
        let lscale = if self.lora_enabled {
            self.lora.as_ref().map_or(0.0, |l| l.scale())
        } else {
            0.0
        };
        let lora_sl = if self.lora_enabled { self.lora.as_ref().map(|l| l.layers.as_slice()) } else { None };
        let mut scratch = DevScratch::new();
        let x_norm_res: BResult<Vec<f32>> = (|| {
            let d_hidden = v3_run_layers_infer_dev(
                &self.be, &mut scratch, &self.cfg, self.d_rope_inv_freq, &self.layers, 0,
                &hidden, n_tok, 0, lora_sl, lscale, None, None, false,
            )?;
            let d_x_norm = scratch.slot(&self.be, 71, n_tok * h * 4)?;
            self.be.rmsnorm_fwd(d_hidden, self.d_norm, d_x_norm, n_tok, h, self.cfg.rms_norm_eps)?;
            download(&self.be, d_x_norm, n_tok * h)
        })();
        scratch.free_all(&self.be);
        let x_norm = x_norm_res?;
        Ok(mean_pool_l2_normalize(&x_norm, n_tok, h))
    }

    /// Forward pass returning `(logits [n_tok, vocab], target_logprobs [targets.len()])`.
    pub fn forward_logits_and_logprobs(&mut self, tokens: &[u32], targets: &[i32]) -> BResult<(Vec<f32>, Vec<f32>)> {
        let logits = self.forward(tokens)?;
        let lp = logprobs_from_logits(&logits, targets, self.cfg.vocab_size);
        Ok((logits, lp))
    }

    /// Forward pass returning only per-token target log-probabilities (on-GPU `ce_rows`, zero logits D2H).
    pub fn forward_logprobs(&mut self, tokens: &[u32], targets: &[i32]) -> BResult<Vec<f32>> {
        if !self.d_lm_head.is_device() {
            return Ok(self.forward_logits_and_logprobs(tokens, targets)?.1);
        }
        self.be.set_device(0)?;
        let n_tok = tokens.len();
        let h = self.cfg.hidden_size;
        let hidden = self.embed(tokens);
        let lscale = if self.lora_enabled {
            self.lora.as_ref().map_or(0.0, |l| l.scale())
        } else {
            0.0
        };
        let lora_sl = if self.lora_enabled { self.lora.as_ref().map(|l| l.layers.as_slice()) } else { None };
        let d_hidden = v3_run_layers_infer_dev(
            &self.be, &mut self.scratch, &self.cfg, self.d_rope_inv_freq, &self.layers, 0,
            &hidden, n_tok, 0, lora_sl, lscale, None, None, false,
        )?;
        let d_x_norm = self.scratch.slot(&self.be, 71, n_tok * h * 4)?;
        self.be.rmsnorm_fwd(d_hidden, self.d_norm, d_x_norm, n_tok, h, self.cfg.rms_norm_eps)?;
        head_logprobs_dev(&self.be, &mut self.scratch, d_x_norm, &self.d_lm_head, targets, n_tok, h, self.cfg.vocab_size)
    }

    /// Incremental quantized forward pass with compressed `MlaKvCache` + O(1) GPU KV cache.
    pub fn forward_with_cache(&mut self, tokens: &[u32], cache: &mut MlaKvCache) -> BResult<Vec<f32>> {
        self.forward_with_cache_inner(tokens, Some(cache), 0, false)
    }

    fn forward_with_cache_inner(
        &mut self,
        tokens: &[u32],
        mut cache: Option<&mut MlaKvCache>,
        gpu_only_start_pos: usize,
        last_only: bool,
    ) -> BResult<Vec<f32>> {
        if tokens.len() == 1 && cache.is_none() && last_only {
            if self.try_run_decode_graph(tokens[0], gpu_only_start_pos, false)? {
                let d_logits = self.scratch.slot(&self.be, 55, self.cfg.vocab_size * 4)?;
                return download(&self.be, d_logits, self.cfg.vocab_size);
            }
        }
        self.be.set_device(0)?;
        let n_tok = tokens.len();
        let h = self.cfg.hidden_size;
        let hidden = self.embed(tokens);
        let lscale = if self.lora_enabled {
            self.lora.as_ref().map_or(0.0, |l| l.scale())
        } else {
            0.0
        };
        let lora_sl = if self.lora_enabled { self.lora.as_ref().map(|l| l.layers.as_slice()) } else { None };
        let adapter_id = self.active_adapter_id();
        let (start_pos, need_repopulate) = match cache.as_deref() {
            Some(c) => {
                let tag = v3_host_cache_tag(c, 0, adapter_id);
                let repop = c.seq_len > 0 && (self.gpu_kv.seq_len != c.seq_len || self.gpu_kv.sync_tag != tag);
                if c.seq_len == 0 {
                    self.gpu_kv.reset();
                }
                (c.seq_len, repop)
            }
            None => {
                if gpu_only_start_pos == 0 {
                    self.gpu_kv.reset();
                }
                (gpu_only_start_pos, false)
            }
        };
        let d_hidden = v3_run_layers_infer_dev(
            &self.be, &mut self.scratch, &self.cfg, self.d_rope_inv_freq, &self.layers, 0,
            &hidden, n_tok, start_pos, lora_sl, lscale, Some(&mut self.gpu_kv), cache.as_deref_mut(), need_repopulate,
        )?;
        if let Some(c) = cache {
            c.advance(n_tok);
            self.gpu_kv.sync_tag = v3_host_cache_tag(c, 0, adapter_id);
        } else {
            self.gpu_kv.sync_tag = adapter_id ^ 0x517c_c1b7_2722_0a95u64;
        }
        v3_head_forward_dev(
            &self.be, &mut self.scratch, d_hidden, self.d_norm, &self.d_lm_head,
            n_tok, last_only, h, self.cfg.vocab_size, self.cfg.rms_norm_eps,
        )
    }

    /// Autoregressive quantized generation with optional logits processor (e.g. JSON schema constraint).
    /// Runs 100% GPU-resident with O(1) GPU KV cache and single-row `lm_head` projection.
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
        let greedy_gpu = sampler.temperature <= 0.0 && on_logits.is_none();
        let mut rng = Rng::new(seed);
        let mut history: Vec<i32> = prompt.iter().map(|&t| t as i32).collect();
        let mut pos = 0usize;
        let mut logits = self.forward_with_cache_inner(prompt, None, pos, true)?;
        pos += prompt.len();
        let mut generated = Vec::with_capacity(max_new);
        let mut next = {
            if let Some(ref mut proc_fn) = on_logits {
                proc_fn(&mut logits);
            }
            helium_core::sample_token(&logits, &history, sampler, &mut rng) as u32
        };
        for step in 0..max_new {
            generated.push(next);
            history.push(next as i32);
            on_token(next);
            if stop_tokens.contains(&next) || step + 1 >= max_new {
                break;
            }
            if greedy_gpu {
                next = self.forward_step_gpu_greedy(next, pos)?;
                pos += 1;
            } else {
                logits = self.forward_with_cache_inner(&[next], None, pos, true)?;
                pos += 1;
                if let Some(ref mut proc_fn) = on_logits {
                    proc_fn(&mut logits);
                }
                next = helium_core::sample_token(&logits, &history, sampler, &mut rng) as u32;
            }
        }
        Ok(generated)
    }

    /// Autoregressive quantized generation with LRU prefix KV-cache reuse: restores the longest
    /// matching cached `MlaKvCache` prefix and only prefills new suffix tokens.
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
        if prompt.is_empty() {
            return Err("deepseek_v3 runner: empty prompt".into());
        }
        if max_new == 0 {
            return Ok(Vec::new());
        }
        let v = self.cfg.vocab_size;
        let adapter_id = self.active_adapter_id();
        let (cache, mut logits) = match self.prefix_cache.longest_prefix_match_for(adapter_id, prompt) {
            Some((matched_len, DeepSeekPrefixState::V3(mut cached), exact_logits)) => {
                if matched_len == prompt.len() {
                    if let Some(last_l) = exact_logits {
                        (cached, last_l)
                    } else {
                        let l = self.forward_with_cache_inner(&prompt[matched_len - 1..], Some(&mut cached), 0, true)?;
                        (cached, l)
                    }
                } else {
                    let l = self.forward_with_cache_inner(&prompt[matched_len..], Some(&mut cached), 0, true)?;
                    (cached, l)
                }
            }
            _ => {
                let mut fresh = MlaKvCache::new(&self.cfg);
                let l = self.forward_with_cache_inner(prompt, Some(&mut fresh), 0, true)?;
                (fresh, l)
            }
        };
        let prompt_last_logits = logits[logits.len() - v..].to_vec();
        self.prefix_cache.insert_for(
            adapter_id,
            prompt.to_vec(),
            DeepSeekPrefixState::V3(cache.clone()),
            prompt_last_logits,
        );
        // Ensure GPU KV holds the cached prompt (only expands on an exact prefix-cache hit) so decode is 100% GPU-only & graph-captured!
        let tag = v3_host_cache_tag(&cache, 0, adapter_id);
        if cache.seq_len > 0 && (self.gpu_kv.seq_len != cache.seq_len || self.gpu_kv.sync_tag != tag) {
            self.be.set_device(0)?;
            let nh = self.cfg.num_attention_heads;
            let nope = self.cfg.qk_nope_head_dim;
            let rd = self.cfg.qk_rope_head_dim;
            let vd = self.cfg.v_head_dim;
            let kvr = self.cfg.kv_lora_rank;
            let kv_b_stride = nope + vd;
            let ed = cache.entry_dim();
            let seq = cache.seq_len;
            let lscale = if self.lora_enabled { self.lora.as_ref().map_or(0.0, |l| l.scale()) } else { 0.0 };
            let lora_sl = if self.lora_enabled { self.lora.as_ref().map(|l| l.layers.as_slice()) } else { None };
            for (li, layer) in self.layers.iter().enumerate() {
                let buf = &cache.layers[li];
                let mut ck_pre = vec![0.0f32; seq * kvr];
                let mut kp_pre = vec![0.0f32; seq * rd];
                for s in 0..seq {
                    ck_pre[s * kvr..(s + 1) * kvr].copy_from_slice(&buf[s * ed..s * ed + kvr]);
                    if rd > 0 {
                        kp_pre[s * rd..(s + 1) * rd].copy_from_slice(&buf[s * ed + kvr..(s + 1) * ed]);
                    }
                }
                let (d_kn_buf, d_kp_buf, d_v_buf) =
                    self.gpu_kv.ensure_layer_cap(&self.be, li, seq, 0, nh, nope, rd, vd)?;
                let d_ck_pre = self.scratch.upload_slot(&self.be, 10, &ck_pre)?;
                let d_kvb_pre = self.scratch.slot(&self.be, 9, seq * nh * kv_b_stride * 4)?;
                let kvb_ad = lora_sl.and_then(|ls| ls[li].kv_b.as_ref());
                layer.kv_b_proj.forward_lora_dev(&self.be, &mut self.scratch, d_ck_pre, d_kvb_pre, seq, kvb_ad, lscale)?;
                self.be.ds_rope_interleaved_split(d_kvb_pre, 0, d_kn_buf, d_v_buf, seq, nh, nope, vd, 0)?;
                if rd > 0 {
                    upload(&self.be, d_kp_buf, &kp_pre)?;
                }
            }
            self.gpu_kv.seq_len = seq;
            self.gpu_kv.sync_tag = tag;
        }

        let greedy_gpu = sampler.temperature <= 0.0
            && on_logits.is_none()
            && (sampler.repetition_penalty - 1.0).abs() < 1e-6;
        let mut rng = Rng::new(seed);
        let mut history: Vec<i32> = prompt.iter().map(|&t| t as i32).collect();
        let mut pos = prompt.len();
        let mut generated = Vec::with_capacity(max_new);
        if greedy_gpu {
            let start = logits.len() - v;
            let mut next = helium_core::sample_token(&logits[start..], &history, sampler, &mut rng) as u32;
            for step in 0..max_new {
                generated.push(next);
                on_token(next);
                if stop_tokens.contains(&next) {
                    break;
                }
                if step + 1 < max_new {
                    next = self.forward_step_gpu_greedy(next, pos)?;
                    pos += 1;
                }
            }
            return Ok(generated);
        }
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
        if prompt.is_empty() { return Err("v3 runner: empty prompt".into()); }
        if max_new == 0 { return Ok(Vec::new()); }
        self.be.set_device(0)?;
        let n_tok = prompt.len();
        let h = self.cfg.hidden_size;
        let v = self.cfg.vocab_size;
        let mut hidden = self.embed(prompt);
        for (start_idx, vis) in visual_spans {
            if vis.len() % h != 0 {
                return Err(format!("v3 visual_embeds length {} not divisible by hidden_size {h}", vis.len()));
            }
            let n_vis = vis.len() / h;
            if start_idx + n_vis > n_tok {
                return Err(format!("v3 visual span [{start_idx}..{}) exceeds prompt len {n_tok}", start_idx + n_vis));
            }
            hidden[start_idx * h..(start_idx + n_vis) * h].copy_from_slice(vis);
        }
        self.gpu_kv.reset();
        let lscale = if self.lora_enabled { self.lora.as_ref().map_or(0.0, |l| l.scale()) } else { 0.0 };
        let lora_sl = if self.lora_enabled { self.lora.as_ref().map(|l| l.layers.as_slice()) } else { None };
        let d_h = v3_run_layers_infer_dev(
            &self.be, &mut self.scratch, &self.cfg, self.d_rope_inv_freq, &self.layers, 0,
            &hidden, n_tok, 0, lora_sl, lscale, Some(&mut self.gpu_kv), None, false,
        )?;
        let mut logits = v3_head_forward_dev(
            &self.be, &mut self.scratch, d_h, self.d_norm, &self.d_lm_head,
            n_tok, true, h, v, self.cfg.rms_norm_eps,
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
        let mut no_poll = || -> Option<V3BatchReq<'_>> { None };
        self.generate_batch_continuous_inner(prompts, max_news, samplers, seeds, stop_lists, on_tokens, prompts.len().max(1), &mut no_poll)
    }

    /// Iteration-level continuous batched GPU decode: calls `poll_new()` between decode steps
    /// whenever `active.len() < max_batch` so newly arriving HTTP requests join the active `B > 1`
    /// GPU decode batch on the very next token.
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
        poll_new: &mut dyn FnMut() -> Option<V3BatchReq<'a>>,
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
        poll_new: &mut dyn FnMut() -> Option<V3BatchReq<'a>>,
    ) -> BResult<Vec<Vec<u32>>> {
        let n_init = prompts.len();
        if n_init == 0 {
            return Ok(Vec::new());
        }
        self.be.set_device(0)?;
        let h = self.cfg.hidden_size;
        let v = self.cfg.vocab_size;
        let n_layers = self.layers.len();
        let lscale = if self.lora_enabled { self.lora.as_ref().map_or(0.0, |l| l.scale()) } else { 0.0 };

        struct DynSlot<'a> {
            kv: V3GpuKvCache,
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
                kv: V3GpuKvCache::new(n_layers),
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
            for i in 0..n_init {
                if prompts[i].is_empty() {
                    return Err("v3 batch: empty prompt".into());
                }
                if slots[i].max_new == 0 {
                    continue;
                }
                let hidden = self.embed(prompts[i]);
                let lora_sl = if self.lora_enabled { self.lora.as_ref().map(|l| l.layers.as_slice()) } else { None };
                let d_h = v3_run_layers_infer_dev(
                    &self.be, &mut self.scratch, &self.cfg, self.d_rope_inv_freq, &self.layers, 0,
                    &hidden, prompts[i].len(), 0, lora_sl, lscale, Some(&mut slots[i].kv), None, false,
                )?;
                let mut logits = v3_head_forward_dev(
                    &self.be, &mut self.scratch, d_h, self.d_norm, &self.d_lm_head,
                    prompts[i].len(), true, h, v, self.cfg.rms_norm_eps,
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
                while active.len() < max_batch {
                    let Some(mut req) = poll_new() else { break };
                    if req.prompt.is_empty() || req.max_new == 0 {
                        if let Some(done) = req.on_done.take() {
                            done(if req.prompt.is_empty() { Err("v3 batch: empty prompt".into()) } else { Ok(()) });
                        }
                        continue;
                    }
                    let idx = slots.len();
                    let mut kv = V3GpuKvCache::new(n_layers);
                    let hidden = self.embed(&req.prompt);
                    let lora_sl = if self.lora_enabled { self.lora.as_ref().map(|l| l.layers.as_slice()) } else { None };
                    let d_h = v3_run_layers_infer_dev(
                        &self.be, &mut self.scratch, &self.cfg, self.d_rope_inv_freq, &self.layers, 0,
                        &hidden, req.prompt.len(), 0, lora_sl, lscale, Some(&mut kv), None, false,
                    )?;
                    let mut logits = v3_head_forward_dev(
                        &self.be, &mut self.scratch, d_h, self.d_norm, &self.d_lm_head,
                        req.prompt.len(), true, h, v, self.cfg.rms_norm_eps,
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
                let lora_sl = if self.lora_enabled { self.lora.as_ref().map(|l| l.layers.as_slice()) } else { None };
                let mut active_kvs: Vec<V3GpuKvCache> = Vec::with_capacity(bsz);
                for &i in &active {
                    active_kvs.push(std::mem::replace(&mut slots[i].kv, V3GpuKvCache::new(n_layers)));
                }
                let step_res = v3_run_layers_decode_batch_dev(
                    &self.be, &mut self.scratch, &self.cfg, self.d_rope_inv_freq, &self.layers,
                    &hidden, &cur_pos, lora_sl, lscale, &mut active_kvs,
                );
                for (&i, kv) in active.iter().zip(active_kvs) {
                    slots[i].kv = kv;
                }
                let d_h = step_res?;
                let mut logits_all = v3_head_forward_dev(
                    &self.be, &mut self.scratch, d_h, self.d_norm, &self.d_lm_head,
                    bsz, false, h, v, self.cfg.rms_norm_eps,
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

    /// Batched generation across multiple prompts using true `B > 1` multi-sequence GPU decode.
    pub fn generate_batch(
        &mut self,
        prompts: &[&[u32]],
        max_new: usize,
        sampler: &SamplerConfig,
        seed: u64,
        stop_tokens: &[u32],
    ) -> BResult<Vec<Vec<u32>>> {
        if prompts.len() <= 1 {
            let mut results = Vec::with_capacity(prompts.len());
            for (i, &p) in prompts.iter().enumerate() {
                let s = seed.wrapping_add((i as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15));
                let toks = self.generate_with_prefix_cache(p, max_new, sampler, s, stop_tokens, None, |_| {})?;
                results.push(toks);
            }
            return Ok(results);
        }
        let n = prompts.len();
        let max_news = vec![max_new; n];
        let samplers = vec![sampler.clone(); n];
        let seeds: Vec<u64> = (0..n).map(|i| seed.wrapping_add((i as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15))).collect();
        let stop_lists = vec![stop_tokens; n];
        let mut cbs: Vec<Box<dyn FnMut(u32) -> bool>> = (0..n).map(|_| Box::new(|_: u32| true) as Box<dyn FnMut(u32) -> bool>).collect();
        self.generate_batch_concurrent(prompts, &max_news, &samplers, &seeds, &stop_lists, &mut cbs)
    }

    /// Lossless speculative decoding for DeepSeek-V3 / Kimi / GLM using a smaller draft runner with
    /// exact target verification & rejection sampling.
    #[allow(clippy::too_many_arguments)]
    pub fn generate_speculative(
        &mut self,
        draft: &mut DeepSeekV3BackendRunner<B>,
        prompt: &[u32],
        max_new: usize,
        spec_k: usize,
        sampler: &SamplerConfig,
        seed: u64,
        stop_tokens: &[u32],
        mut on_token: impl FnMut(u32),
    ) -> BResult<(Vec<u32>, crate::gpu::SpeculativeStats)> {
        if prompt.is_empty() {
            return Err("deepseek_v3 speculative: empty prompt".into());
        }
        if max_new == 0 {
            return Ok((Vec::new(), crate::gpu::SpeculativeStats::default()));
        }
        let k = spec_k.max(1);
        let v = self.cfg.vocab_size;
        let mut rng = Rng::new(seed);
        let mut history: Vec<i32> = prompt.iter().map(|&t| t as i32).collect();
        let mut target_cache = MlaKvCache::new(&self.cfg);
        let mut draft_cache = MlaKvCache::new(&draft.cfg);

        let mut target_logits = self.forward_with_cache(prompt, &mut target_cache)?;
        let _ = draft.forward_with_cache(prompt, &mut draft_cache)?;
        let mut stats = crate::gpu::SpeculativeStats { target_steps: 1, ..Default::default() };

        let mut generated = Vec::with_capacity(max_new);
        let first = helium_core::sample_token(&target_logits[target_logits.len() - v..], &history, sampler, &mut rng) as u32;
        generated.push(first);
        history.push(first as i32);
        on_token(first);
        stats.generated_tokens += 1;
        if stop_tokens.contains(&first) || generated.len() >= max_new {
            return Ok((generated, stats));
        }

        let mut last_tok = first;
        let greedy = sampler.temperature <= 0.0;

        while generated.len() < max_new {
            let rem = max_new - generated.len();
            let step_k = k.min(rem);
            let mut draft_toks = Vec::with_capacity(step_k);
            let mut d_in = last_tok;
            let mut d_hist = history.clone();
            for _ in 0..step_k {
                let draft_logits = draft.forward_with_cache(&[d_in], &mut draft_cache)?;
                let dl = &draft_logits[draft_logits.len() - v..];
                let tok = helium_core::sample_token(dl, &d_hist, sampler, &mut rng) as u32;
                draft_toks.push(tok);
                d_hist.push(tok as i32);
                d_in = tok;
                if stop_tokens.contains(&tok) {
                    break;
                }
            }
            let n_prop = draft_toks.len();
            stats.draft_tokens_proposed += n_prop;

            let mut verify_in = Vec::with_capacity(1 + n_prop);
            verify_in.push(last_tok);
            verify_in.extend_from_slice(&draft_toks);
            let target_base_len = target_cache.seq_len;
            target_logits = self.forward_with_cache(&verify_in, &mut target_cache)?;
            stats.target_steps += 1;

            let mut accepted = 0usize;
            let mut stopped = false;
            for i in 0..n_prop {
                let tl = &target_logits[i * v..(i + 1) * v];
                let cand = draft_toks[i];
                let t_arg = helium_core::sample_token(tl, &history, sampler, &mut rng) as u32;
                if greedy && t_arg == cand {
                    accepted += 1;
                    stats.draft_tokens_accepted += 1;
                    generated.push(cand);
                    history.push(cand as i32);
                    on_token(cand);
                    stats.generated_tokens += 1;
                    last_tok = cand;
                    if stop_tokens.contains(&cand) || generated.len() >= max_new {
                        stopped = true;
                        break;
                    }
                } else {
                    generated.push(t_arg);
                    history.push(t_arg as i32);
                    on_token(t_arg);
                    stats.generated_tokens += 1;
                    last_tok = t_arg;
                    if stop_tokens.contains(&t_arg) || generated.len() >= max_new {
                        stopped = true;
                    }
                    break;
                }
            }

            if !stopped && accepted == n_prop && generated.len() < max_new {
                // Bring draft_cache up to date with the last accepted draft token before bonus token.
                let _ = draft.forward_with_cache(&[draft_toks[n_prop - 1]], &mut draft_cache)?;
                let bonus_l = &target_logits[n_prop * v..(n_prop + 1) * v];
                let bonus = helium_core::sample_token(bonus_l, &history, sampler, &mut rng) as u32;
                generated.push(bonus);
                history.push(bonus as i32);
                on_token(bonus);
                stats.generated_tokens += 1;
                last_tok = bonus;
                if stop_tokens.contains(&bonus) || generated.len() >= max_new {
                    stopped = true;
                }
            }

            let keep_len = target_base_len + 1 + accepted;
            let ed_t = target_cache.entry_dim();
            for l in &mut target_cache.layers { l.truncate(keep_len * ed_t); }
            target_cache.seq_len = keep_len.min(target_cache.seq_len);
            let ed_d = draft_cache.entry_dim();
            let draft_keep = keep_len.min(draft_cache.seq_len);
            for l in &mut draft_cache.layers { l.truncate(draft_keep * ed_d); }
            draft_cache.seq_len = draft_keep;
            self.gpu_kv.reset();
            draft.gpu_kv.reset();
            if stopped {
                break;
            }
        }
        if stats.draft_tokens_proposed > 0 {
            stats.acceptance_rate = stats.draft_tokens_accepted as f32 / stats.draft_tokens_proposed as f32;
        }
        Ok((generated, stats))
    }

    fn forward_train(&mut self, tokens: &[u32]) -> BResult<(Vec<f32>, Vec<f32>, Vec<V3Saved>)> {
        self.be.set_device(0)?;
        let n_tok = tokens.len();
        let h = self.cfg.hidden_size;
        let v = self.cfg.vocab_size;
        let lscale = self.lora.as_ref().ok_or("call init_lora first")?.scale();
        let hidden_in = self.embed(tokens);
        let lora_sl = self.lora.as_ref().map(|l| l.layers.as_slice());
        let (d_hidden, saved) = v3_run_layers_train_dev(
            &self.be, &mut self.scratch, &self.cfg, self.d_rope_inv_freq, &self.layers,
            &hidden_in, n_tok, lora_sl, lscale,
        )?;
        let hidden_out: Vec<f32> = download(&self.be, d_hidden, n_tok * h)?;
        let logits = v3_head_forward_dev(
            &self.be, &mut self.scratch, d_hidden, self.d_norm, &self.d_lm_head,
            n_tok, false, h, v, self.cfg.rms_norm_eps,
        )?;
        Ok((logits, hidden_out, saved))
    }

    fn backward_from_dlogits(
        &mut self,
        hidden: &[f32],
        saved: &[V3Saved],
        dlogits: &[f32],
        n_tok: usize,
        grads: &mut [MlaLoraLayer],
    ) -> BResult {
        self.be.set_device(0)?;
        let h = self.cfg.hidden_size;
        let v = self.cfg.vocab_size;
        let lscale = self.lora.as_ref().ok_or("call init_lora first")?.scale();

        let d_dlogits = self.scratch.upload_slot(&self.be, 55, &dlogits[..n_tok * v])?;
        let d_dh_final = self.scratch.slot(&self.be, 71, n_tok * h * 4)?;
        let bf16_sc = self.scratch.ensure_bf16(&self.be, n_tok * h.max(v) * 2)?;
        self.d_lm_head.backward_dx_dev(&self.be, bf16_sc, d_dlogits, d_dh_final, n_tok, false)?;
        let d_hidden = self.scratch.upload_slot(&self.be, 73, &hidden[..n_tok * h])?;
        let d_dh = self.scratch.slot(&self.be, 70, n_tok * h * 4)?;
        self.be.rmsnorm_bwd(d_hidden, self.d_norm, d_dh_final, d_dh, n_tok, h, self.cfg.rms_norm_eps, false)?;

        let lora_sl = self.lora.as_ref().map(|l| l.layers.as_slice());
        v3_run_layers_backward_train_dev(
            &self.be, &mut self.scratch, &self.cfg, self.d_rope_inv_freq, &self.layers,
            saved, d_dh, n_tok, lora_sl, Some(grads), lscale,
        )?;
        Ok(())
    }

    /// Run one QLoRA SFT step (forward + quantized backward through `nf4_bwd`/`mxfp4_bwd` + AdamW update).
    pub fn sft_step(&mut self, tokens: &[u32], targets: &[i32], lr: f32, weight_decay: f32) -> BResult<f32> {
        self.sft_step_batch(&[(tokens, targets)], lr, weight_decay)
    }

    /// Run one QLoRA SFT step accumulating gradients across a micro-batch of `(tokens, targets)` sequences.
    pub fn sft_step_batch(&mut self, batch: &[(&[u32], &[i32])], lr: f32, weight_decay: f32) -> BResult<f32> {
        if self.lora.is_none() {
            return Err("sft_step: call init_lora first".into());
        }
        if batch.is_empty() {
            return Err("sft_step_batch: empty batch".into());
        }
        let h = self.cfg.hidden_size;
        let v = self.cfg.vocab_size;
        let lscale = self.lora.as_ref().unwrap().scale();
        let mut grads = v3_lora_layers_zeros_like(&self.lora.as_ref().unwrap().layers);
        let scale = 1.0 / batch.len() as f32;
        let mut loss_sum = 0.0f32;
        let gpu_ce = self.d_lm_head.is_device();
        for &(tokens, targets) in batch {
            if gpu_ce && targets.len() == tokens.len() {
                self.be.set_device(0)?;
                let n_tok = tokens.len();
                let n_valid = targets.iter().filter(|&&t| t != -100 && t >= 0 && (t as usize) < v).count();
                if n_valid == 0 {
                    continue;
                }
                let hidden = self.embed(tokens);
                let lora_sl = self.lora.as_ref().map(|l| l.layers.as_slice());
                let (d_hidden, saved) = v3_run_layers_train_dev(
                    &self.be, &mut self.scratch, &self.cfg, self.d_rope_inv_freq, &self.layers,
                    &hidden, n_tok, lora_sl, lscale,
                )?;
                let d_hidden_copy = self.scratch.slot(&self.be, 73, n_tok * h * 4)?;
                self.be.copy_d2d(d_hidden_copy, d_hidden, n_tok * h * 4)?;
                let d_x_norm = self.scratch.slot(&self.be, 71, n_tok * h * 4)?;
                self.be.rmsnorm_fwd(d_hidden, self.d_norm, d_x_norm, n_tok, h, self.cfg.rms_norm_eps)?;
                let d_dh_final = self.scratch.slot(&self.be, 72, n_tok * h * 4)?;
                let w = -scale / (n_valid as f32);
                let weights = vec![w; n_tok];
                let logp = head_weighted_ce_bwd_dev(
                    &self.be, &mut self.scratch, d_x_norm, &self.d_lm_head,
                    targets, &weights, n_tok, h, v, d_dh_final,
                )?;
                let loss = -logp.iter().map(|&x| x as f64).sum::<f64>() as f32 / (n_valid as f32);
                loss_sum += loss * scale;
                let d_dh = self.scratch.slot(&self.be, 70, n_tok * h * 4)?;
                self.be.rmsnorm_bwd(d_hidden_copy, self.d_norm, d_dh_final, d_dh, n_tok, h, self.cfg.rms_norm_eps, false)?;
                v3_run_layers_backward_train_dev(
                    &self.be, &mut self.scratch, &self.cfg, self.d_rope_inv_freq, &self.layers,
                    &saved, d_dh, n_tok, lora_sl, Some(&mut grads), lscale,
                )?;
            } else {
                let (logits, hidden, saved) = self.forward_train(tokens)?;
                let (loss, mut dlogits) = cross_entropy(&logits, targets, v, -100);
                if batch.len() > 1 {
                    for g in &mut dlogits {
                        *g *= scale;
                    }
                }
                loss_sum += loss * scale;
                self.backward_from_dlogits(&hidden, &saved, &dlogits, tokens.len(), &mut grads)?;
            }
        }
        v3_adam_update_layers(
            &mut self.lora.as_mut().unwrap().layers,
            &grads,
            self.adam.as_mut().unwrap(),
            lr,
            weight_decay,
        );
        self.invalidate_lora_dev();
        self.gpu_kv.reset();
        Ok(loss_sum)
    }

    /// Exact Bradley-Terry DPO step on one `(chosen, rejected)` pair with frozen reference log-probs.
    #[allow(clippy::too_many_arguments)]
    pub fn dpo_step(
        &mut self,
        chosen_tokens: &[u32],
        chosen_targets: &[i32],
        rejected_tokens: &[u32],
        rejected_targets: &[i32],
        ref_chosen_logp: f64,
        ref_rejected_logp: f64,
        beta: f64,
        label_smoothing: f64,
        lr: f32,
        weight_decay: f32,
    ) -> BResult<DeepSeekDpoStats> {
        self.dpo_step_batch(
            &[(
                chosen_tokens,
                chosen_targets,
                rejected_tokens,
                rejected_targets,
                ref_chosen_logp,
                ref_rejected_logp,
            )],
            beta,
            label_smoothing,
            lr,
            weight_decay,
        )
    }

    /// Exact Bradley-Terry DPO step accumulating gradients over a batch of `(chosen, rejected, ref_c, ref_r)` tuples.
    #[allow(clippy::type_complexity)]
    pub fn dpo_step_batch(
        &mut self,
        pairs: &[(&[u32], &[i32], &[u32], &[i32], f64, f64)],
        beta: f64,
        label_smoothing: f64,
        lr: f32,
        weight_decay: f32,
    ) -> BResult<DeepSeekDpoStats> {
        if self.lora.is_none() {
            return Err("dpo_step: call init_lora first".into());
        }
        if pairs.is_empty() {
            return Err("dpo_step_batch: empty pairs".into());
        }
        let h = self.cfg.hidden_size;
        let v = self.cfg.vocab_size;
        let lscale = self.lora.as_ref().unwrap().scale();
        let mut grads = v3_lora_layers_zeros_like(&self.lora.as_ref().unwrap().layers);
        let n_pairs = pairs.len() as f64;
        let mut st = DeepSeekDpoStats::default();
        let gpu_ce = self.d_lm_head.is_device();
        for &(c_toks, c_tgs, r_toks, r_tgs, ref_c, ref_r) in pairs {
            if gpu_ce && c_tgs.len() == c_toks.len() && r_tgs.len() == r_toks.len() {
                self.be.set_device(0)?;
                let lora_sl = self.lora.as_ref().map(|l| l.layers.as_slice());

                let nc = c_toks.len();
                let emb_c = self.embed(c_toks);
                let (d_hc, saved_c) = v3_run_layers_train_dev(
                    &self.be, &mut self.scratch, &self.cfg, self.d_rope_inv_freq, &self.layers,
                    &emb_c, nc, lora_sl, lscale,
                )?;
                let hidden_c: Vec<f32> = download(&self.be, d_hc, nc * h)?;
                let d_xnc = self.scratch.slot(&self.be, 71, nc * h * 4)?;
                self.be.rmsnorm_fwd(d_hc, self.d_norm, d_xnc, nc, h, self.cfg.rms_norm_eps)?;
                let lp_c = head_logprobs_dev(&self.be, &mut self.scratch, d_xnc, &self.d_lm_head, c_tgs, nc, h, v)?;
                let pi_c: f64 = lp_c.iter().map(|&x| x as f64).sum();

                let nr = r_toks.len();
                let emb_r = self.embed(r_toks);
                let (d_hr, saved_r) = v3_run_layers_train_dev(
                    &self.be, &mut self.scratch, &self.cfg, self.d_rope_inv_freq, &self.layers,
                    &emb_r, nr, lora_sl, lscale,
                )?;
                let hidden_r: Vec<f32> = download(&self.be, d_hr, nr * h)?;
                let d_xnr = self.scratch.slot(&self.be, 71, nr * h * 4)?;
                self.be.rmsnorm_fwd(d_hr, self.d_norm, d_xnr, nr, h, self.cfg.rms_norm_eps)?;
                let lp_r = head_logprobs_dev(&self.be, &mut self.scratch, d_xnr, &self.d_lm_head, r_tgs, nr, h, v)?;
                let pi_r: f64 = lp_r.iter().map(|&x| x as f64).sum();

                let (loss, gc, gr) = dpo_pair_loss(pi_c, pi_r, ref_c, ref_r, beta, label_smoothing);
                let gc_s = (gc / n_pairs) as f32;
                let gr_s = (gr / n_pairs) as f32;
                let w_c: Vec<f32> = c_tgs.iter().map(|&t| if t != -100 && t >= 0 { gc_s } else { 0.0 }).collect();
                let w_r: Vec<f32> = r_tgs.iter().map(|&t| if t != -100 && t >= 0 { gr_s } else { 0.0 }).collect();

                // Backward chosen
                let d_hc_b = self.scratch.upload_slot(&self.be, 73, &hidden_c)?;
                let d_xnc_b = self.scratch.slot(&self.be, 71, nc * h * 4)?;
                self.be.rmsnorm_fwd(d_hc_b, self.d_norm, d_xnc_b, nc, h, self.cfg.rms_norm_eps)?;
                let d_dhfc = self.scratch.slot(&self.be, 72, nc * h * 4)?;
                head_weighted_ce_bwd_dev(&self.be, &mut self.scratch, d_xnc_b, &self.d_lm_head, c_tgs, &w_c, nc, h, v, d_dhfc)?;
                let d_dhc = self.scratch.slot(&self.be, 70, nc * h * 4)?;
                self.be.rmsnorm_bwd(d_hc_b, self.d_norm, d_dhfc, d_dhc, nc, h, self.cfg.rms_norm_eps, false)?;
                v3_run_layers_backward_train_dev(
                    &self.be, &mut self.scratch, &self.cfg, self.d_rope_inv_freq, &self.layers,
                    &saved_c, d_dhc, nc, lora_sl, Some(&mut grads), lscale,
                )?;

                // Backward rejected
                let d_hr_b = self.scratch.upload_slot(&self.be, 73, &hidden_r)?;
                let d_xnr_b = self.scratch.slot(&self.be, 71, nr * h * 4)?;
                self.be.rmsnorm_fwd(d_hr_b, self.d_norm, d_xnr_b, nr, h, self.cfg.rms_norm_eps)?;
                let d_dhfr = self.scratch.slot(&self.be, 72, nr * h * 4)?;
                head_weighted_ce_bwd_dev(&self.be, &mut self.scratch, d_xnr_b, &self.d_lm_head, r_tgs, &w_r, nr, h, v, d_dhfr)?;
                let d_dhr = self.scratch.slot(&self.be, 70, nr * h * 4)?;
                self.be.rmsnorm_bwd(d_hr_b, self.d_norm, d_dhfr, d_dhr, nr, h, self.cfg.rms_norm_eps, false)?;
                v3_run_layers_backward_train_dev(
                    &self.be, &mut self.scratch, &self.cfg, self.d_rope_inv_freq, &self.layers,
                    &saved_r, d_dhr, nr, lora_sl, Some(&mut grads), lscale,
                )?;

                let cr = beta * (pi_c - ref_c);
                let rjr = beta * (pi_r - ref_r);
                st.loss += loss / n_pairs;
                st.margin += (cr - rjr) / n_pairs;
                st.accuracy += if cr > rjr { 1.0 / n_pairs } else { 0.0 };
                st.chosen_reward += cr / n_pairs;
                st.rejected_reward += rjr / n_pairs;
            } else {
                let (logits_c, hidden_c, saved_c) = self.forward_train(c_toks)?;
                let lp_c = logprobs_from_logits(&logits_c, c_tgs, v);
                let pi_c: f64 = lp_c.iter().map(|&x| x as f64).sum();

                let (logits_r, hidden_r, saved_r) = self.forward_train(r_toks)?;
                let lp_r = logprobs_from_logits(&logits_r, r_tgs, v);
                let pi_r: f64 = lp_r.iter().map(|&x| x as f64).sum();

                let (loss, gc, gr) = dpo_pair_loss(pi_c, pi_r, ref_c, ref_r, beta, label_smoothing);
                let gc_s = (gc / n_pairs) as f32;
                let gr_s = (gr / n_pairs) as f32;
                let dlogp_c: Vec<f32> = c_tgs.iter().map(|&t| if t != -100 && t >= 0 { gc_s } else { 0.0 }).collect();
                let dlogp_r: Vec<f32> = r_tgs.iter().map(|&t| if t != -100 && t >= 0 { gr_s } else { 0.0 }).collect();

                let dlogits_c = dlogits_from_dlogp(&logits_c, c_tgs, &dlogp_c, v);
                self.backward_from_dlogits(&hidden_c, &saved_c, &dlogits_c, c_toks.len(), &mut grads)?;

                let dlogits_r = dlogits_from_dlogp(&logits_r, r_tgs, &dlogp_r, v);
                self.backward_from_dlogits(&hidden_r, &saved_r, &dlogits_r, r_toks.len(), &mut grads)?;

                let cr = beta * (pi_c - ref_c);
                let rjr = beta * (pi_r - ref_r);
                st.loss += loss / n_pairs;
                st.margin += (cr - rjr) / n_pairs;
                st.accuracy += if cr > rjr { 1.0 / n_pairs } else { 0.0 };
                st.chosen_reward += cr / n_pairs;
                st.rejected_reward += rjr / n_pairs;
            }
        }
        v3_adam_update_layers(
            &mut self.lora.as_mut().unwrap().layers,
            &grads,
            self.adam.as_mut().unwrap(),
            lr,
            weight_decay,
        );
        self.invalidate_lora_dev();
        self.gpu_kv.reset();
        Ok(st)
    }

    /// Exact clipped GRPO / masked policy-gradient step over grouped completions with `-100` prompt/tool masking.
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
        if self.lora.is_none() {
            return Err("grpo_step: call init_lora first".into());
        }
        let v = self.cfg.vocab_size;
        let denom = if token_norm {
            samples
                .iter()
                .map(|s| s.targets.iter().filter(|&&t| t != -100 && t >= 0).count() as f64)
                .sum::<f64>()
        } else {
            samples
                .iter()
                .filter(|s| s.targets.iter().any(|&t| t != -100 && t >= 0))
                .count() as f64
        }
        .max(1.0);

        let mut grads = v3_lora_layers_zeros_like(&self.lora.as_ref().unwrap().layers);
        let mut loss_sum = 0.0f64;
        let mut kl_sum = 0.0f64;
        let mut clipped = 0usize;
        let mut total_tokens = 0usize;

        for idxs in group_grpo_sample_indices(samples, beta) {
            let s0 = &samples[idxs[0]];
            let (logits, hidden, saved) = self.forward_train(s0.tokens)?;
            let lp = logprobs_from_logits(&logits, s0.targets, v);
            let mut dlogp_sum = vec![0.0f32; s0.targets.len()];
            let mut grp_tokens = 0usize;
            for idx in idxs {
                let s = &samples[idx];
                let old_lp = s.old_logprobs.unwrap_or(&lp);
                let ref_lp = s.ref_logprobs.unwrap_or(&[]);
                let (sl, sk, sc, st, dlogp) = grpo_sample_loss(
                    s.targets,
                    s.advantage,
                    &lp,
                    old_lp,
                    ref_lp,
                    eps_lo,
                    eps_hi,
                    beta,
                    token_norm,
                    denom,
                );
                if st > 0 {
                    for (dst, &src) in dlogp_sum.iter_mut().zip(&dlogp) {
                        *dst += src;
                    }
                    loss_sum += sl;
                    kl_sum += sk;
                    clipped += sc;
                    grp_tokens += st;
                }
            }
            if grp_tokens > 0 {
                if dlogp_sum.iter().any(|&g| g != 0.0) {
                    let dlogits = dlogits_from_dlogp(&logits, s0.targets, &dlogp_sum, v);
                    self.backward_from_dlogits(&hidden, &saved, &dlogits, s0.tokens.len(), &mut grads)?;
                }
                total_tokens += grp_tokens;
            }
        }
        if total_tokens > 0 {
            v3_adam_update_layers(
                &mut self.lora.as_mut().unwrap().layers,
                &grads,
                self.adam.as_mut().unwrap(),
                lr,
                weight_decay,
            );
            self.invalidate_lora_dev();
        }
        Ok(DeepSeekGrpoStats {
            loss: loss_sum,
            kl_mean: if total_tokens > 0 { kl_sum / total_tokens as f64 } else { 0.0 },
            clipped,
            tokens: total_tokens,
        })
    }
}

// ----------------------------------------------------------------------------------------------- DeepSeek-V3 Multi-GPU GPipe Runner

struct DeepSeekV3Stage<B: Backend> {
    be: B,
    device_id: usize,
    range: Range<usize>,
    layers: Vec<DevV3Layer>,
    d_rope_inv_freq: DPtr,
    d_norm: Option<DPtr>,
    d_lm_head: Option<DevLinear>,
    allocs: Vec<DPtr>,
    scratch: DevScratch,
    gpu_kv: V3GpuKvCache,
    lora: Option<Vec<MlaLoraLayer>>,
    adam: Option<AdamState>,
}

impl<B: Backend> Drop for DeepSeekV3Stage<B> {
    fn drop(&mut self) {
        let _ = self.be.set_device(self.device_id);
        self.gpu_kv.free_all(&self.be);
        self.scratch.free_all(&self.be);
        for &p in &self.allocs {
            self.be.free(p);
        }
    }
}

/// Multi-GPU GPipe layer-sharded runner for DeepSeek-V3 / R1 / V2-Lite / GLM / Kimi.
/// Each pipeline stage owns only its slice of quantized NF4/MXFP4 layers and LoRA weights on its assigned `Backend`.
pub struct DeepSeekV3PipeRunner<B: Backend> {
    pub cfg: DeepSeekV3Config,
    pub linear_format: LinearFormat,
    embed_tokens: Vec<f32>,
    stages: Vec<DeepSeekV3Stage<B>>,
    lora_r: usize,
    lora_alpha: f32,
    lora_enabled: bool,
    lora_registry: DsLoraRegistry<DeepSeekLoraSet>,
    prefix_cache: DeepSeekPrefixCache,
}

impl<B: Backend> DeepSeekV3PipeRunner<B> {
    /// Load a DeepSeek-V3/V2 `.hsfq` sharded evenly across `backends` (one backend per GPipe stage).
    pub fn from_hsfq_sharded(
        path: &Path,
        backends: Vec<B>,
        lora_r: usize,
        lora_alpha: f32,
    ) -> Result<Self, String> {
        let devices: Vec<usize> = backends
            .iter()
            .enumerate()
            .map(|(i, b)| if i < b.device_count() { i } else { 0 })
            .collect();
        Self::from_hsfq_sharded_with_devices(path, backends, &devices, None, lora_r, lora_alpha, 42)
    }

    /// Load a DeepSeek-V3/V2 `.hsfq` sharded across explicit `devices` and optional `split` layer counts.
    pub fn from_hsfq_sharded_with_devices(
        path: &Path,
        backends: Vec<B>,
        devices: &[usize],
        split: Option<&[usize]>,
        lora_r: usize,
        lora_alpha: f32,
        seed: u64,
    ) -> Result<Self, String> {
        if backends.is_empty() || backends.len() != devices.len() {
            return Err("gpipe v3: backends and devices must be non-empty and equal length".into());
        }
        let f = StFile::open(path)?;
        if f.metadata.get("format").map(|s| s.as_str()) != Some(HSFQ_DEEPSEEK_V3_FORMAT) {
            return Err(format!("{}: not a DeepSeek-V3 hsfq file", path.display()));
        }
        let cfg = DeepSeekV3Config::from_json(f.metadata.get("config_json").ok_or("hsfq: missing config_json")?)?;
        let linear_format = LinearFormat::parse(f.metadata.get("linear_format").map(|s| s.as_str()).unwrap_or("nf4"))?;
        let ranges = ranges_from_split(cfg.num_hidden_layers, backends.len(), split)?;

        let embed_tokens = f.read_f32("model.embed_tokens.weight")?;
        let norm = f.read_f32("model.norm.weight")?;
        let lm_head = if f.info("lm_head.weight").is_some() {
            f.read_f32("lm_head.weight")?
        } else {
            embed_tokens.clone()
        };

        let rope_inv_freq = cfg.rope_inv_freq();
        let n_stages = backends.len();
        let mut stages = Vec::with_capacity(n_stages);
        for (si, ((be, &dev), range)) in backends.into_iter().zip(devices.iter()).zip(ranges.into_iter()).enumerate() {
            be.set_device(dev)?;
            let mut allocs = Vec::new();
            let n_loc = range.len();
            let mut layers = Vec::with_capacity(n_loc);
            for li in range.clone() {
                layers.push(load_v3_layer_hsfq(&be, &f, &cfg, li, &mut allocs)?);
            }
            let d_rope_inv_freq = alloc_upload_f32(&be, &rope_inv_freq, &mut allocs)?;
            let (d_norm, d_lm_head) = if si + 1 == n_stages {
                let dn = alloc_upload_f32(&be, &norm, &mut allocs)?;
                let dl = DevLinear::from_f32_dense(&be, &lm_head, cfg.vocab_size, cfg.hidden_size, true, &mut allocs)?;
                (Some(dn), Some(dl))
            } else {
                (None, None)
            };
            stages.push(DeepSeekV3Stage {
                be,
                device_id: dev,
                range,
                layers,
                d_rope_inv_freq,
                d_norm,
                d_lm_head,
                allocs,
                scratch: DevScratch::new(),
                gpu_kv: V3GpuKvCache::new(n_loc),
                lora: None,
                adam: None,
            });
        }

        let mut runner = Self {
            cfg,
            linear_format,
            embed_tokens,
            stages,
            lora_r: 0,
            lora_alpha: 0.0,
            lora_enabled: true,
            lora_registry: DsLoraRegistry::new(),
            prefix_cache: DeepSeekPrefixCache::with_budget_mb(DEFAULT_PREFIX_CACHE_ENTRIES, DEFAULT_PREFIX_CACHE_MB),
        };
        if lora_r > 0 {
            runner.init_lora(lora_r, lora_alpha, seed);
        }
        Ok(runner)
    }

    /// Load a DeepSeek-V3/V2 HF directory directly, quantizing and sharding evenly across `backends`.
    pub fn from_hf_dir_sharded(
        dir: &Path,
        fmt: LinearFormat,
        backends: Vec<B>,
        lora_r: usize,
        lora_alpha: f32,
    ) -> Result<Self, String> {
        let devices: Vec<usize> = backends
            .iter()
            .enumerate()
            .map(|(i, b)| if i < b.device_count() { i } else { 0 })
            .collect();
        Self::from_hf_dir_sharded_with_devices(dir, fmt, backends, &devices, None, lora_r, lora_alpha, 42)
    }

    /// Load a DeepSeek-V3/V2 HF directory sharded across explicit `devices` and optional `split` layer counts.
    #[allow(clippy::too_many_arguments)]
    pub fn from_hf_dir_sharded_with_devices(
        dir: &Path,
        fmt: LinearFormat,
        backends: Vec<B>,
        devices: &[usize],
        split: Option<&[usize]>,
        lora_r: usize,
        lora_alpha: f32,
        seed: u64,
    ) -> Result<Self, String> {
        if backends.is_empty() || backends.len() != devices.len() {
            return Err("gpipe v3: backends and devices must be non-empty and equal length".into());
        }
        let model = DeepSeekV3Model::load_hf_dir(dir)?;
        let cfg = model.cfg.clone();
        let ranges = ranges_from_split(cfg.num_hidden_layers, backends.len(), split)?;

        let rope_inv_freq = cfg.rope_inv_freq();
        let n_stages = backends.len();
        let mut stages = Vec::with_capacity(n_stages);
        for (si, ((be, &dev), range)) in backends.into_iter().zip(devices.iter()).zip(ranges.into_iter()).enumerate() {
            be.set_device(dev)?;
            let mut allocs = Vec::new();
            let n_loc = range.len();
            let mut layers = Vec::with_capacity(n_loc);
            for li in range.clone() {
                layers.push(load_v3_layer_model(&be, &cfg, &model.layers[li], fmt, &mut allocs)?);
            }
            let d_rope_inv_freq = alloc_upload_f32(&be, &rope_inv_freq, &mut allocs)?;
            let (d_norm, d_lm_head) = if si + 1 == n_stages {
                let dn = alloc_upload_f32(&be, &model.norm, &mut allocs)?;
                let dl = DevLinear::from_f32_dense(&be, &model.lm_head, cfg.vocab_size, cfg.hidden_size, true, &mut allocs)?;
                (Some(dn), Some(dl))
            } else {
                (None, None)
            };
            stages.push(DeepSeekV3Stage {
                be,
                device_id: dev,
                range,
                layers,
                d_rope_inv_freq,
                d_norm,
                d_lm_head,
                allocs,
                scratch: DevScratch::new(),
                gpu_kv: V3GpuKvCache::new(n_loc),
                lora: None,
                adam: None,
            });
        }

        let mut runner = Self {
            cfg,
            linear_format: fmt,
            embed_tokens: model.embed_tokens,
            stages,
            lora_r: 0,
            lora_alpha: 0.0,
            lora_enabled: true,
            lora_registry: DsLoraRegistry::new(),
            prefix_cache: DeepSeekPrefixCache::with_budget_mb(DEFAULT_PREFIX_CACHE_ENTRIES, DEFAULT_PREFIX_CACHE_MB),
        };
        if lora_r > 0 {
            runner.init_lora(lora_r, lora_alpha, seed);
        }
        Ok(runner)
    }

    /// Return the layer range owned by each pipeline stage.
    pub fn stage_ranges(&self) -> Vec<Range<usize>> {
        self.stages.iter().map(|s| s.range.clone()).collect()
    }

    /// Configure the LRU prefix KV-cache memory budget in MiB (`0` disables caching).
    pub fn set_prefix_cache_mb(&mut self, max_mb: usize) {
        self.prefix_cache.set_budget_mb(max_mb);
    }

    /// Snapshot current prefix KV-cache statistics (`hits`, `misses`, `saved_prefill_tokens`).
    pub fn prefix_cache_stats(&self) -> DeepSeekPrefixCacheStats {
        self.prefix_cache.stats()
    }

    /// Clear all cached prefix KV states.
    pub fn clear_prefix_cache(&mut self) {
        self.prefix_cache.clear();
        for st in &mut self.stages {
            st.gpu_kv.reset();
        }
    }

    /// Total quantized linear layers across all stages.
    pub fn quantized_linear_count(&self) -> usize {
        self.stages.iter().map(|s| count_v3_quantized_layers(&s.layers)).sum()
    }

    /// Initialize QLoRA adapters + per-stage AdamW state (identical RNG order to single-device runner).
    pub fn init_lora(&mut self, r: usize, alpha: f32, seed: u64) {
        let mut rng = Rng::new(seed);
        let full = DeepSeekLoraSet::init(&self.cfg, r, alpha, &mut rng);
        self.lora_r = r;
        self.lora_alpha = alpha;
        self.lora_enabled = true;
        let id = self.lora_registry.allocate_ephemeral_id();
        self.lora_registry.set_active(id, None);
        for st in &mut self.stages {
            let slice = full.layers[st.range.clone()].to_vec();
            let total = v3_lora_layers_numel(&slice);
            st.lora = Some(slice);
            st.adam = Some(AdamState::new(total));
            st.gpu_kv.reset();
        }
        self.prefix_cache.clear();
    }

    pub fn set_lora_enabled(&mut self, enabled: bool) {
        if self.lora_enabled != enabled {
            self.lora_enabled = enabled;
            for st in &mut self.stages {
                st.gpu_kv.reset();
            }
        }
    }

    /// Register a named LoRA adapter in memory for zero-reload hot-swapping across all GPipe stages.
    pub fn register_lora_adapter(&mut self, name: &str, path: &Path) -> Result<u64, String> {
        let set = load_v3_lora_file(path, &self.cfg)?;
        self.lora_registry.register(name, set)
    }

    /// Hot-swap the active LoRA adapter in memory across all GPipe stages (`None` / `"base"` disables LoRA with `adapter_id = 0`).
    pub fn select_lora_adapter(&mut self, name: Option<&str>) -> Result<u64, String> {
        match name.map(str::trim).filter(|s| !s.is_empty()) {
            None | Some("base") => {
                if self.lora_enabled || self.lora_registry.active_id() != 0 {
                    for st in &mut self.stages {
                        st.gpu_kv.reset();
                    }
                }
                self.lora_enabled = false;
                self.lora_registry.set_active(0, None);
                Ok(0)
            }
            Some(n) => {
                let (id, adapter) = self
                    .lora_registry
                    .get(n)
                    .ok_or_else(|| format!("unknown DeepSeek-V3 pipe LoRA adapter '{n}'"))?;
                if self.lora_registry.active_id() == id && self.lora_enabled && self.lora_r > 0 {
                    return Ok(id);
                }
                let r = adapter.r;
                let alpha = adapter.alpha;
                let stage_slices: Vec<Vec<MlaLoraLayer>> = self
                    .stages
                    .iter()
                    .map(|st| adapter.layers[st.range.clone()].to_vec())
                    .collect();
                self.lora_r = r;
                self.lora_alpha = alpha;
                self.lora_enabled = true;
                for (st, slice) in self.stages.iter_mut().zip(stage_slices.into_iter()) {
                    st.lora = Some(slice);
                    st.gpu_kv.reset();
                }
                self.lora_registry.set_active(id, Some(n.to_string()));
                Ok(id)
            }
        }
    }

    /// Return all registered LoRA adapter names.
    pub fn registered_adapters(&self) -> Vec<String> {
        self.lora_registry.registered_names()
    }

    /// Return the currently active `adapter_id` (`0` when base model / LoRA disabled).
    pub fn active_adapter_id(&self) -> u64 {
        if self.lora_enabled && self.lora_r > 0 {
            self.lora_registry.active_id()
        } else {
            0
        }
    }

    /// Return the currently active registered adapter name, if any.
    pub fn active_adapter_name(&self) -> Option<&str> {
        if self.lora_enabled && self.lora_r > 0 {
            self.lora_registry.active_name()
        } else {
            None
        }
    }

    pub fn lora_snapshot(&self) -> Option<DeepSeekLoraSet> {
        if self.lora_r == 0 || self.stages.iter().any(|s| s.lora.is_none()) {
            return None;
        }
        let mut layers = Vec::with_capacity(self.cfg.num_hidden_layers);
        for st in &self.stages {
            layers.extend_from_slice(st.lora.as_ref().unwrap());
        }
        Some(DeepSeekLoraSet { r: self.lora_r, alpha: self.lora_alpha, layers })
    }

    pub fn set_lora_snapshot(&mut self, set: &DeepSeekLoraSet) -> Result<(), String> {
        if set.layers.len() != self.cfg.num_hidden_layers {
            return Err("gpipe v3: lora snapshot layer count mismatch".into());
        }
        self.lora_r = set.r;
        self.lora_alpha = set.alpha;
        for st in &mut self.stages {
            let slice = set.layers[st.range.clone()].to_vec();
            let total = v3_lora_layers_numel(&slice);
            if st.adam.as_ref().map_or(true, |a| a.m.len() != total) {
                st.adam = Some(AdamState::new(total));
            }
            st.lora = Some(slice);
            st.gpu_kv.reset();
        }
        Ok(())
    }

    pub fn save_lora(&self, path: &Path) -> Result<(), String> {
        let snap = self.lora_snapshot().ok_or("save_lora: LoRA not initialized")?;
        save_v3_lora_file(path, &self.cfg, snap.r, snap.alpha, &snap.layers)
    }

    pub fn load_lora(&mut self, path: &Path) -> Result<(), String> {
        let set = load_v3_lora_file(path, &self.cfg)?;
        self.lora_r = set.r;
        self.lora_alpha = set.alpha;
        self.lora_enabled = true;
        let id = self.lora_registry.allocate_ephemeral_id();
        self.lora_registry.set_active(id, None);
        for st in &mut self.stages {
            let slice = set.layers[st.range.clone()].to_vec();
            let total = v3_lora_layers_numel(&slice);
            st.lora = Some(slice);
            st.adam = Some(AdamState::new(total));
            st.gpu_kv.reset();
        }
        self.prefix_cache.clear();
        Ok(())
    }

    fn lora_scale(&self) -> f32 {
        if self.lora_enabled && self.lora_r > 0 {
            self.lora_alpha / self.lora_r as f32
        } else {
            0.0
        }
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

    /// Full-sequence sharded forward pass across all GPipe stages (100% GPU-resident within each stage).
    pub fn forward(&mut self, tokens: &[u32]) -> BResult<Vec<f32>> {
        let n_tok = tokens.len();
        let h = self.cfg.hidden_size;
        let mut hidden = self.embed(tokens);
        let lscale = self.lora_scale();
        let n_stages = self.stages.len();
        for (si, st) in self.stages.iter_mut().enumerate() {
            st.be.set_device(st.device_id)?;
            let lora_sl = if self.lora_enabled { st.lora.as_deref() } else { None };
            let d_h = v3_run_layers_infer_dev(
                &st.be, &mut st.scratch, &self.cfg, st.d_rope_inv_freq, &st.layers, st.range.start,
                &hidden, n_tok, 0, lora_sl, lscale, None, None, false,
            )?;
            if si + 1 == n_stages {
                return v3_head_forward_dev(
                    &st.be, &mut st.scratch, d_h, st.d_norm.unwrap(), st.d_lm_head.as_ref().unwrap(),
                    n_tok, false, h, self.cfg.vocab_size, self.cfg.rms_norm_eps,
                );
            }
            hidden = download(&st.be, d_h, n_tok * h)?;
        }
        Err("gpipe v3: no stages".into())
    }

    /// Sharded forward pass returning `(logits [n_tok, vocab], target_logprobs [targets.len()])`.
    pub fn forward_logits_and_logprobs(&mut self, tokens: &[u32], targets: &[i32]) -> BResult<(Vec<f32>, Vec<f32>)> {
        let logits = self.forward(tokens)?;
        let lp = logprobs_from_logits(&logits, targets, self.cfg.vocab_size);
        Ok((logits, lp))
    }

    /// Sharded forward pass returning only per-token target log-probabilities (on-GPU `ce_rows`, zero logits D2H).
    pub fn forward_logprobs(&mut self, tokens: &[u32], targets: &[i32]) -> BResult<Vec<f32>> {
        let gpu_head = self.stages.last().and_then(|s| s.d_lm_head.as_ref()).is_some_and(|l| l.is_device());
        if !gpu_head {
            return Ok(self.forward_logits_and_logprobs(tokens, targets)?.1);
        }
        let n_tok = tokens.len();
        let h = self.cfg.hidden_size;
        let mut hidden = self.embed(tokens);
        let lscale = self.lora_scale();
        let n_stages = self.stages.len();
        for (si, st) in self.stages.iter_mut().enumerate() {
            st.be.set_device(st.device_id)?;
            let lora_sl = if self.lora_enabled { st.lora.as_deref() } else { None };
            let d_h = v3_run_layers_infer_dev(
                &st.be, &mut st.scratch, &self.cfg, st.d_rope_inv_freq, &st.layers, st.range.start,
                &hidden, n_tok, 0, lora_sl, lscale, None, None, false,
            )?;
            if si + 1 == n_stages {
                let d_x_norm = st.scratch.slot(&st.be, 71, n_tok * h * 4)?;
                st.be.rmsnorm_fwd(d_h, st.d_norm.unwrap(), d_x_norm, n_tok, h, self.cfg.rms_norm_eps)?;
                return head_logprobs_dev(
                    &st.be, &mut st.scratch, d_x_norm, st.d_lm_head.as_ref().unwrap(),
                    targets, n_tok, h, self.cfg.vocab_size,
                );
            }
            hidden = download(&st.be, d_h, n_tok * h)?;
        }
        Err("gpipe v3: no stages".into())
    }

    /// Incremental sharded forward pass with compressed `MlaKvCache` + per-stage O(1) GPU KV cache.
    pub fn forward_with_cache(&mut self, tokens: &[u32], cache: &mut MlaKvCache) -> BResult<Vec<f32>> {
        self.forward_with_cache_inner(tokens, Some(cache), 0, false)
    }

    fn forward_with_cache_inner(
        &mut self,
        tokens: &[u32],
        mut cache: Option<&mut MlaKvCache>,
        gpu_only_start_pos: usize,
        last_only: bool,
    ) -> BResult<Vec<f32>> {
        let n_tok = tokens.len();
        let h = self.cfg.hidden_size;
        let mut hidden = self.embed(tokens);
        let lscale = self.lora_scale();
        let adapter_id = self.active_adapter_id();
        let n_stages = self.stages.len();
        for (si, st) in self.stages.iter_mut().enumerate() {
            st.be.set_device(st.device_id)?;
            let lora_sl = if self.lora_enabled { st.lora.as_deref() } else { None };
            let (start_pos, need_repop) = match cache.as_deref() {
                Some(c) => {
                    let tag = v3_host_cache_tag(c, st.range.start, adapter_id);
                    let repop = c.seq_len > 0 && (st.gpu_kv.seq_len != c.seq_len || st.gpu_kv.sync_tag != tag);
                    if c.seq_len == 0 {
                        st.gpu_kv.reset();
                    }
                    (c.seq_len, repop)
                }
                None => {
                    if gpu_only_start_pos == 0 {
                        st.gpu_kv.reset();
                    }
                    (gpu_only_start_pos, false)
                }
            };
            let d_h = v3_run_layers_infer_dev(
                &st.be, &mut st.scratch, &self.cfg, st.d_rope_inv_freq, &st.layers, st.range.start,
                &hidden, n_tok, start_pos, lora_sl, lscale, Some(&mut st.gpu_kv), cache.as_deref_mut(), need_repop,
            )?;
            if si + 1 == n_stages {
                if let Some(c) = cache.as_deref_mut() {
                    c.advance(n_tok);
                }
                for st_u in &mut self.stages {
                    if let Some(c) = cache.as_deref() {
                        st_u.gpu_kv.sync_tag = v3_host_cache_tag(c, st_u.range.start, adapter_id);
                    } else {
                        st_u.gpu_kv.sync_tag = adapter_id ^ 0x517c_c1b7_2722_0a95u64;
                    }
                }
                let last = &mut self.stages[n_stages - 1];
                return v3_head_forward_dev(
                    &last.be, &mut last.scratch, d_h, last.d_norm.unwrap(), last.d_lm_head.as_ref().unwrap(),
                    n_tok, last_only, h, self.cfg.vocab_size, self.cfg.rms_norm_eps,
                );
            }
            hidden = download(&st.be, d_h, n_tok * h)?;
        }
        Err("gpipe v3: no stages".into())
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
        if prompt.is_empty() {
            return Err("deepseek_v3 pipe runner: empty prompt".into());
        }
        if max_new == 0 {
            return Ok(Vec::new());
        }
        let greedy_gpu = sampler.temperature <= 0.0 && on_logits.is_none();
        let mut rng = Rng::new(seed);
        let mut history: Vec<i32> = prompt.iter().map(|&t| t as i32).collect();
        let mut pos = 0usize;
        let mut logits = self.forward_with_cache_inner(prompt, None, pos, true)?;
        pos += prompt.len();
        let mut generated = Vec::with_capacity(max_new);
        let mut next = {
            if let Some(ref mut proc_fn) = on_logits {
                proc_fn(&mut logits);
            }
            helium_core::sample_token(&logits, &history, sampler, &mut rng) as u32
        };
        for step in 0..max_new {
            generated.push(next);
            history.push(next as i32);
            on_token(next);
            if stop_tokens.contains(&next) || step + 1 >= max_new {
                break;
            }
            if greedy_gpu {
                let step_logits = self.forward_with_cache_inner(&[next], None, pos, true)?;
                let mut best_i = 0usize;
                let mut best_v = f32::NEG_INFINITY;
                for (i, &val) in step_logits.iter().enumerate() {
                    if val > best_v {
                        best_v = val;
                        best_i = i;
                    }
                }
                next = best_i as u32;
                pos += 1;
            } else {
                logits = self.forward_with_cache_inner(&[next], None, pos, true)?;
                pos += 1;
                if let Some(ref mut proc_fn) = on_logits {
                    proc_fn(&mut logits);
                }
                next = helium_core::sample_token(&logits, &history, sampler, &mut rng) as u32;
            }
        }
        Ok(generated)
    }

    /// Autoregressive multi-stage generation with LRU prefix KV-cache reuse.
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
        if prompt.is_empty() {
            return Err("deepseek_v3 pipe runner: empty prompt".into());
        }
        if max_new == 0 {
            return Ok(Vec::new());
        }
        let v = self.cfg.vocab_size;
        let adapter_id = self.active_adapter_id();
        let (mut cache, mut logits) = match self.prefix_cache.longest_prefix_match_for(adapter_id, prompt) {
            Some((matched_len, DeepSeekPrefixState::V3(mut cached), exact_logits)) => {
                if matched_len == prompt.len() {
                    if let Some(last_l) = exact_logits {
                        (cached, last_l)
                    } else {
                        let l = self.forward_with_cache_inner(&prompt[matched_len - 1..], Some(&mut cached), 0, true)?;
                        (cached, l)
                    }
                } else {
                    let l = self.forward_with_cache_inner(&prompt[matched_len..], Some(&mut cached), 0, true)?;
                    (cached, l)
                }
            }
            _ => {
                let mut fresh = MlaKvCache::new(&self.cfg);
                let l = self.forward_with_cache_inner(prompt, Some(&mut fresh), 0, true)?;
                (fresh, l)
            }
        };
        let prompt_last_logits = logits[logits.len() - v..].to_vec();
        self.prefix_cache.insert_for(
            adapter_id,
            prompt.to_vec(),
            DeepSeekPrefixState::V3(cache.clone()),
            prompt_last_logits,
        );
        // Ensure GPU KV holds the cached prompt on each pipe stage, then run decode step-by-step.
        let mut rng = Rng::new(seed);
        let mut history: Vec<i32> = prompt.iter().map(|&t| t as i32).collect();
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
                logits = self.forward_with_cache_inner(&[next], Some(&mut cache), 0, true)?;
            }
        }
        if cache.seq_len > prompt.len() {
            let extra = cache.seq_len - prompt.len();
            let mut full_tokens = Vec::with_capacity(cache.seq_len);
            full_tokens.extend_from_slice(prompt);
            full_tokens.extend_from_slice(&generated[..extra]);
            let end_last_logits = logits[logits.len() - v..].to_vec();
            self.prefix_cache.insert_for(
                adapter_id,
                full_tokens,
                DeepSeekPrefixState::V3(cache),
                end_last_logits,
            );
        }
        Ok(generated)
    }


    fn forward_train_stages(&mut self, tokens: &[u32]) -> BResult<(Vec<f32>, Vec<f32>, Vec<Vec<V3Saved>>)> {
        if self.lora_r == 0 {
            return Err("gpipe v3: call init_lora first".into());
        }
        let n_tok = tokens.len();
        let h = self.cfg.hidden_size;
        let v = self.cfg.vocab_size;
        let lscale = self.lora_alpha / self.lora_r as f32;
        let mut hidden = self.embed(tokens);
        let n_stages = self.stages.len();
        let mut stage_saved = Vec::with_capacity(n_stages);
        for (si, st) in self.stages.iter_mut().enumerate() {
            st.be.set_device(st.device_id)?;
            let lora_sl = st.lora.as_deref();
            let (d_h, saved) = v3_run_layers_train_dev(
                &st.be, &mut st.scratch, &self.cfg, st.d_rope_inv_freq, &st.layers,
                &hidden, n_tok, lora_sl, lscale,
            )?;
            hidden = download(&st.be, d_h, n_tok * h)?;
            stage_saved.push(saved);
            if si + 1 == n_stages {
                let logits = v3_head_forward_dev(
                    &st.be, &mut st.scratch, d_h, st.d_norm.unwrap(), st.d_lm_head.as_ref().unwrap(),
                    n_tok, false, h, v, self.cfg.rms_norm_eps,
                )?;
                return Ok((logits, hidden, stage_saved));
            }
        }
        Err("gpipe v3: no stages".into())
    }

    fn backward_train_stages(
        &mut self,
        hidden: &[f32],
        stage_saved: &[Vec<V3Saved>],
        dlogits: &[f32],
        n_tok: usize,
        stage_grads: &mut [Vec<MlaLoraLayer>],
    ) -> BResult {
        let h = self.cfg.hidden_size;
        let v = self.cfg.vocab_size;
        let lscale = self.lora_alpha / self.lora_r as f32;
        let n_stages = self.stages.len();
        let mut dh_host: Vec<f32> = Vec::new();

        for si in (0..n_stages).rev() {
            let st = &mut self.stages[si];
            st.be.set_device(st.device_id)?;
            let d_dh = if si + 1 == n_stages {
                let d_dl = st.scratch.upload_slot(&st.be, 55, &dlogits[..n_tok * v])?;
                let d_dh_final = st.scratch.slot(&st.be, 71, n_tok * h * 4)?;
                let bf16_sc = st.scratch.ensure_bf16(&st.be, n_tok * h.max(v) * 2)?;
                st.d_lm_head.as_ref().unwrap().backward_dx_dev(&st.be, bf16_sc, d_dl, d_dh_final, n_tok, false)?;
                let d_h = st.scratch.upload_slot(&st.be, 73, &hidden[..n_tok * h])?;
                let d_out = st.scratch.slot(&st.be, 70, n_tok * h * 4)?;
                st.be.rmsnorm_bwd(d_h, st.d_norm.unwrap(), d_dh_final, d_out, n_tok, h, self.cfg.rms_norm_eps, false)?;
                d_out
            } else {
                st.scratch.upload_slot(&st.be, 70, &dh_host)?
            };
            let lora_sl = st.lora.as_deref();
            let d_dh_out = v3_run_layers_backward_train_dev(
                &st.be, &mut st.scratch, &self.cfg, st.d_rope_inv_freq, &st.layers,
                &stage_saved[si], d_dh, n_tok, lora_sl, Some(&mut stage_grads[si]), lscale,
            )?;
            if si > 0 {
                dh_host = download(&st.be, d_dh_out, n_tok * h)?;
            }
        }
        Ok(())
    }

    fn zero_stage_grads(&self) -> Result<Vec<Vec<MlaLoraLayer>>, String> {
        let mut out = Vec::with_capacity(self.stages.len());
        for st in &self.stages {
            let l = st.lora.as_ref().ok_or("gpipe v3: call init_lora first")?;
            out.push(v3_lora_layers_zeros_like(l));
        }
        Ok(out)
    }

    fn apply_stage_adam(&mut self, stage_grads: &[Vec<MlaLoraLayer>], lr: f32, weight_decay: f32) {
        for (st, g) in self.stages.iter_mut().zip(stage_grads.iter()) {
            v3_adam_update_layers(
                st.lora.as_mut().unwrap(),
                g,
                st.adam.as_mut().unwrap(),
                lr,
                weight_decay,
            );
            st.gpu_kv.reset();
        }
    }

    /// Run one GPipe sharded SFT step.
    pub fn sft_step(&mut self, tokens: &[u32], targets: &[i32], lr: f32, weight_decay: f32) -> BResult<f32> {
        self.sft_step_batch(&[(tokens, targets)], lr, weight_decay)
    }

    /// Run one GPipe sharded SFT step with micro-batch gradient accumulation across stages.
    pub fn sft_step_batch(&mut self, batch: &[(&[u32], &[i32])], lr: f32, weight_decay: f32) -> BResult<f32> {
        if batch.is_empty() {
            return Err("gpipe v3 sft_step_batch: empty batch".into());
        }
        let h = self.cfg.hidden_size;
        let v = self.cfg.vocab_size;
        let lscale = self.lora_alpha / self.lora_r as f32;
        let mut stage_grads = self.zero_stage_grads()?;
        let scale = 1.0 / batch.len() as f32;
        let mut loss_sum = 0.0f32;
        let n_stages = self.stages.len();
        let gpu_ce = self.stages.last().and_then(|s| s.d_lm_head.as_ref()).is_some_and(|l| l.is_device());
        for &(tokens, targets) in batch {
            if gpu_ce && targets.len() == tokens.len() {
                let n_tok = tokens.len();
                let n_valid = targets.iter().filter(|&&t| t != -100 && t >= 0 && (t as usize) < v).count();
                if n_valid == 0 {
                    continue;
                }
                let mut hidden = self.embed(tokens);
                let mut stage_saved = Vec::with_capacity(n_stages);
                let mut dh_host: Vec<f32> = Vec::new();
                for (si, st) in self.stages.iter_mut().enumerate() {
                    st.be.set_device(st.device_id)?;
                    let lora_sl = st.lora.as_deref();
                    let (d_h, saved) = v3_run_layers_train_dev(
                        &st.be, &mut st.scratch, &self.cfg, st.d_rope_inv_freq, &st.layers,
                        &hidden, n_tok, lora_sl, lscale,
                    )?;
                    if si + 1 == n_stages {
                        let d_h_copy = st.scratch.slot(&st.be, 73, n_tok * h * 4)?;
                        st.be.copy_d2d(d_h_copy, d_h, n_tok * h * 4)?;
                        let d_x_norm = st.scratch.slot(&st.be, 71, n_tok * h * 4)?;
                        st.be.rmsnorm_fwd(d_h, st.d_norm.unwrap(), d_x_norm, n_tok, h, self.cfg.rms_norm_eps)?;
                        let d_dh_final = st.scratch.slot(&st.be, 72, n_tok * h * 4)?;
                        let w = -scale / (n_valid as f32);
                        let weights = vec![w; n_tok];
                        let logp = head_weighted_ce_bwd_dev(
                            &st.be, &mut st.scratch, d_x_norm, st.d_lm_head.as_ref().unwrap(),
                            targets, &weights, n_tok, h, v, d_dh_final,
                        )?;
                        let loss = -logp.iter().map(|&x| x as f64).sum::<f64>() as f32 / (n_valid as f32);
                        loss_sum += loss * scale;
                        let d_dh = st.scratch.slot(&st.be, 70, n_tok * h * 4)?;
                        st.be.rmsnorm_bwd(d_h_copy, st.d_norm.unwrap(), d_dh_final, d_dh, n_tok, h, self.cfg.rms_norm_eps, false)?;
                        let d_dh_out = v3_run_layers_backward_train_dev(
                            &st.be, &mut st.scratch, &self.cfg, st.d_rope_inv_freq, &st.layers,
                            &saved, d_dh, n_tok, lora_sl, Some(&mut stage_grads[si]), lscale,
                        )?;
                        if si > 0 {
                            dh_host = download(&st.be, d_dh_out, n_tok * h)?;
                        }
                    } else {
                        hidden = download(&st.be, d_h, n_tok * h)?;
                        stage_saved.push(saved);
                    }
                }
                for si in (0..n_stages.saturating_sub(1)).rev() {
                    let st = &mut self.stages[si];
                    st.be.set_device(st.device_id)?;
                    let d_dh = st.scratch.upload_slot(&st.be, 70, &dh_host)?;
                    let lora_sl = st.lora.as_deref();
                    let d_dh_out = v3_run_layers_backward_train_dev(
                        &st.be, &mut st.scratch, &self.cfg, st.d_rope_inv_freq, &st.layers,
                        &stage_saved[si], d_dh, n_tok, lora_sl, Some(&mut stage_grads[si]), lscale,
                    )?;
                    if si > 0 {
                        dh_host = download(&st.be, d_dh_out, n_tok * h)?;
                    }
                }
            } else {
                let (logits, hidden, stage_saved) = self.forward_train_stages(tokens)?;
                let (loss, mut dlogits) = cross_entropy(&logits, targets, v, -100);
                if batch.len() > 1 {
                    for g in &mut dlogits {
                        *g *= scale;
                    }
                }
                loss_sum += loss * scale;
                self.backward_train_stages(&hidden, &stage_saved, &dlogits, tokens.len(), &mut stage_grads)?;
            }
        }
        self.apply_stage_adam(&stage_grads, lr, weight_decay);
        Ok(loss_sum)
    }

    /// Run one GPipe sharded Bradley-Terry DPO step.
    #[allow(clippy::too_many_arguments)]
    pub fn dpo_step(
        &mut self,
        chosen_tokens: &[u32],
        chosen_targets: &[i32],
        rejected_tokens: &[u32],
        rejected_targets: &[i32],
        ref_chosen_logp: f64,
        ref_rejected_logp: f64,
        beta: f64,
        label_smoothing: f64,
        lr: f32,
        weight_decay: f32,
    ) -> BResult<DeepSeekDpoStats> {
        self.dpo_step_batch(
            &[(
                chosen_tokens,
                chosen_targets,
                rejected_tokens,
                rejected_targets,
                ref_chosen_logp,
                ref_rejected_logp,
            )],
            beta,
            label_smoothing,
            lr,
            weight_decay,
        )
    }

    /// Run one GPipe sharded Bradley-Terry DPO step with micro-batch gradient accumulation across stages.
    #[allow(clippy::type_complexity)]
    pub fn dpo_step_batch(
        &mut self,
        pairs: &[(&[u32], &[i32], &[u32], &[i32], f64, f64)],
        beta: f64,
        label_smoothing: f64,
        lr: f32,
        weight_decay: f32,
    ) -> BResult<DeepSeekDpoStats> {
        if pairs.is_empty() {
            return Err("gpipe v3 dpo_step_batch: empty pairs".into());
        }
        let h = self.cfg.hidden_size;
        let v = self.cfg.vocab_size;
        let lscale = self.lora_alpha / self.lora_r as f32;
        let mut stage_grads = self.zero_stage_grads()?;
        let n_pairs = pairs.len() as f64;
        let mut st = DeepSeekDpoStats::default();
        let n_stages = self.stages.len();
        let gpu_ce = self.stages.last().and_then(|s| s.d_lm_head.as_ref()).is_some_and(|l| l.is_device());
        for &(c_toks, c_tgs, r_toks, r_tgs, ref_c, ref_r) in pairs {
            if gpu_ce && c_tgs.len() == c_toks.len() && r_tgs.len() == r_toks.len() {
                // Forward chosen (logp only, no logits D2H)
                let nc = c_toks.len();
                let mut hidden_c = self.embed(c_toks);
                let mut saved_c = Vec::with_capacity(n_stages);
                let mut lp_c = Vec::new();
                for (si, stg) in self.stages.iter_mut().enumerate() {
                    stg.be.set_device(stg.device_id)?;
                    let (d_h, sv) = v3_run_layers_train_dev(
                        &stg.be, &mut stg.scratch, &self.cfg, stg.d_rope_inv_freq, &stg.layers,
                        &hidden_c, nc, stg.lora.as_deref(), lscale,
                    )?;
                    hidden_c = download(&stg.be, d_h, nc * h)?;
                    saved_c.push(sv);
                    if si + 1 == n_stages {
                        let d_xn = stg.scratch.slot(&stg.be, 71, nc * h * 4)?;
                        stg.be.rmsnorm_fwd(d_h, stg.d_norm.unwrap(), d_xn, nc, h, self.cfg.rms_norm_eps)?;
                        lp_c = head_logprobs_dev(&stg.be, &mut stg.scratch, d_xn, stg.d_lm_head.as_ref().unwrap(), c_tgs, nc, h, v)?;
                    }
                }
                let pi_c: f64 = lp_c.iter().map(|&x| x as f64).sum();

                // Forward rejected (logp only, no logits D2H)
                let nr = r_toks.len();
                let mut hidden_r = self.embed(r_toks);
                let mut saved_r = Vec::with_capacity(n_stages);
                let mut lp_r = Vec::new();
                for (si, stg) in self.stages.iter_mut().enumerate() {
                    stg.be.set_device(stg.device_id)?;
                    let (d_h, sv) = v3_run_layers_train_dev(
                        &stg.be, &mut stg.scratch, &self.cfg, stg.d_rope_inv_freq, &stg.layers,
                        &hidden_r, nr, stg.lora.as_deref(), lscale,
                    )?;
                    hidden_r = download(&stg.be, d_h, nr * h)?;
                    saved_r.push(sv);
                    if si + 1 == n_stages {
                        let d_xn = stg.scratch.slot(&stg.be, 71, nr * h * 4)?;
                        stg.be.rmsnorm_fwd(d_h, stg.d_norm.unwrap(), d_xn, nr, h, self.cfg.rms_norm_eps)?;
                        lp_r = head_logprobs_dev(&stg.be, &mut stg.scratch, d_xn, stg.d_lm_head.as_ref().unwrap(), r_tgs, nr, h, v)?;
                    }
                }
                let pi_r: f64 = lp_r.iter().map(|&x| x as f64).sum();

                let (loss, gc, gr) = dpo_pair_loss(pi_c, pi_r, ref_c, ref_r, beta, label_smoothing);
                let gc_s = (gc / n_pairs) as f32;
                let gr_s = (gr / n_pairs) as f32;
                let w_c: Vec<f32> = c_tgs.iter().map(|&t| if t != -100 && t >= 0 { gc_s } else { 0.0 }).collect();
                let w_r: Vec<f32> = r_tgs.iter().map(|&t| if t != -100 && t >= 0 { gr_s } else { 0.0 }).collect();

                // Backward chosen & rejected using GPU head_weighted_ce_bwd_dev
                for (hid, sv_all, tgs, wts, nt) in [
                    (&hidden_c, &saved_c, c_tgs, &w_c, nc),
                    (&hidden_r, &saved_r, r_tgs, &w_r, nr),
                ] {
                    let mut dh_host: Vec<f32> = Vec::new();
                    for si in (0..n_stages).rev() {
                        let stg = &mut self.stages[si];
                        stg.be.set_device(stg.device_id)?;
                        let d_dh = if si + 1 == n_stages {
                            let d_h = stg.scratch.upload_slot(&stg.be, 73, &hid[..nt * h])?;
                            let d_xn = stg.scratch.slot(&stg.be, 71, nt * h * 4)?;
                            stg.be.rmsnorm_fwd(d_h, stg.d_norm.unwrap(), d_xn, nt, h, self.cfg.rms_norm_eps)?;
                            let d_dhf = stg.scratch.slot(&stg.be, 72, nt * h * 4)?;
                            head_weighted_ce_bwd_dev(&stg.be, &mut stg.scratch, d_xn, stg.d_lm_head.as_ref().unwrap(), tgs, wts, nt, h, v, d_dhf)?;
                            let d_out = stg.scratch.slot(&stg.be, 70, nt * h * 4)?;
                            stg.be.rmsnorm_bwd(d_h, stg.d_norm.unwrap(), d_dhf, d_out, nt, h, self.cfg.rms_norm_eps, false)?;
                            d_out
                        } else {
                            stg.scratch.upload_slot(&stg.be, 70, &dh_host)?
                        };
                        let d_dh_out = v3_run_layers_backward_train_dev(
                            &stg.be, &mut stg.scratch, &self.cfg, stg.d_rope_inv_freq, &stg.layers,
                            &sv_all[si], d_dh, nt, stg.lora.as_deref(), Some(&mut stage_grads[si]), lscale,
                        )?;
                        if si > 0 {
                            dh_host = download(&stg.be, d_dh_out, nt * h)?;
                        }
                    }
                }

                let cr = beta * (pi_c - ref_c);
                let rjr = beta * (pi_r - ref_r);
                st.loss += loss / n_pairs;
                st.margin += (cr - rjr) / n_pairs;
                st.accuracy += if cr > rjr { 1.0 / n_pairs } else { 0.0 };
                st.chosen_reward += cr / n_pairs;
                st.rejected_reward += rjr / n_pairs;
            } else {
                let (logits_c, hidden_c, saved_c) = self.forward_train_stages(c_toks)?;
                let lp_c = logprobs_from_logits(&logits_c, c_tgs, v);
                let pi_c: f64 = lp_c.iter().map(|&x| x as f64).sum();

                let (logits_r, hidden_r, saved_r) = self.forward_train_stages(r_toks)?;
                let lp_r = logprobs_from_logits(&logits_r, r_tgs, v);
                let pi_r: f64 = lp_r.iter().map(|&x| x as f64).sum();

                let (loss, gc, gr) = dpo_pair_loss(pi_c, pi_r, ref_c, ref_r, beta, label_smoothing);
                let gc_s = (gc / n_pairs) as f32;
                let gr_s = (gr / n_pairs) as f32;
                let dlogp_c: Vec<f32> = c_tgs.iter().map(|&t| if t != -100 && t >= 0 { gc_s } else { 0.0 }).collect();
                let dlogp_r: Vec<f32> = r_tgs.iter().map(|&t| if t != -100 && t >= 0 { gr_s } else { 0.0 }).collect();

                let dlogits_c = dlogits_from_dlogp(&logits_c, c_tgs, &dlogp_c, v);
                self.backward_train_stages(&hidden_c, &saved_c, &dlogits_c, c_toks.len(), &mut stage_grads)?;

                let dlogits_r = dlogits_from_dlogp(&logits_r, r_tgs, &dlogp_r, v);
                self.backward_train_stages(&hidden_r, &saved_r, &dlogits_r, r_toks.len(), &mut stage_grads)?;

                let cr = beta * (pi_c - ref_c);
                let rjr = beta * (pi_r - ref_r);
                st.loss += loss / n_pairs;
                st.margin += (cr - rjr) / n_pairs;
                st.accuracy += if cr > rjr { 1.0 / n_pairs } else { 0.0 };
                st.chosen_reward += cr / n_pairs;
                st.rejected_reward += rjr / n_pairs;
            }
        }
        self.apply_stage_adam(&stage_grads, lr, weight_decay);
        Ok(st)
    }

    /// Run one GPipe sharded clipped GRPO step across grouped completions.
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
        let v = self.cfg.vocab_size;
        let denom = if token_norm {
            samples
                .iter()
                .map(|s| s.targets.iter().filter(|&&t| t != -100 && t >= 0).count() as f64)
                .sum::<f64>()
        } else {
            samples
                .iter()
                .filter(|s| s.targets.iter().any(|&t| t != -100 && t >= 0))
                .count() as f64
        }
        .max(1.0);

        let mut stage_grads = self.zero_stage_grads()?;
        let mut loss_sum = 0.0f64;
        let mut kl_sum = 0.0f64;
        let mut clipped = 0usize;
        let mut total_tokens = 0usize;

        for idxs in group_grpo_sample_indices(samples, beta) {
            let s0 = &samples[idxs[0]];
            let (logits, hidden, saved) = self.forward_train_stages(s0.tokens)?;
            let lp = logprobs_from_logits(&logits, s0.targets, v);
            let mut dlogp_sum = vec![0.0f32; s0.targets.len()];
            let mut grp_tokens = 0usize;
            for idx in idxs {
                let s = &samples[idx];
                let old_lp = s.old_logprobs.unwrap_or(&lp);
                let ref_lp = s.ref_logprobs.unwrap_or(&[]);
                let (sl, sk, sc, st, dlogp) = grpo_sample_loss(
                    s.targets,
                    s.advantage,
                    &lp,
                    old_lp,
                    ref_lp,
                    eps_lo,
                    eps_hi,
                    beta,
                    token_norm,
                    denom,
                );
                if st > 0 {
                    for (dst, &src) in dlogp_sum.iter_mut().zip(&dlogp) {
                        *dst += src;
                    }
                    loss_sum += sl;
                    kl_sum += sk;
                    clipped += sc;
                    grp_tokens += st;
                }
            }
            if grp_tokens > 0 {
                if dlogp_sum.iter().any(|&g| g != 0.0) {
                    let dlogits = dlogits_from_dlogp(&logits, s0.targets, &dlogp_sum, v);
                    self.backward_train_stages(&hidden, &saved, &dlogits, s0.tokens.len(), &mut stage_grads)?;
                }
                total_tokens += grp_tokens;
            }
        }
        if total_tokens > 0 {
            self.apply_stage_adam(&stage_grads, lr, weight_decay);
        }
        Ok(DeepSeekGrpoStats {
            loss: loss_sum,
            kl_mean: if total_tokens > 0 { kl_sum / total_tokens as f64 } else { 0.0 },
            clipped,
            tokens: total_tokens,
        })
    }
}

