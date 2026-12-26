use super::*;

// ----------------------------------------------------------------------------------------------- DeepSeek-V4 Backend Runner

struct DevV4Compressor {
    comp: V4Compressor,
    wkv: DevLinear,
    wgate: DevLinear,
}

impl DevV4Compressor {
    fn from_model<B: Backend>(be: &B, comp: V4Compressor, prefer_bf16: bool, allocs: &mut Vec<DPtr>) -> Result<Self, String> {
        let out_d = if comp.overlap { 2 * comp.head_dim } else { comp.head_dim };
        let wkv = DevLinear::from_f32_dense(be, &comp.wkv, out_d, comp.dim, prefer_bf16, allocs)?;
        let wgate = DevLinear::from_f32_dense(be, &comp.wgate, out_d, comp.dim, prefer_bf16, allocs)?;
        Ok(Self { comp, wkv, wgate })
    }

    #[allow(clippy::too_many_arguments)]
    fn forward_prefill_dev<B: Backend>(
        &self,
        be: &B,
        scratch: &mut DevScratch,
        d_x: DPtr,
        x_host: &[f32],
        n_tok: usize,
        rope_inv: &[f32],
        quant_sim: bool,
        state: Option<&mut crate::deepseek_v4::V4CompressorState>,
        save: bool,
    ) -> BResult<(Vec<f32>, usize, Option<V4CompressorSaved>)> {
        if self.wkv.is_device() && self.wgate.is_device() && d_x != 0 {
            let out_d = self.wkv.out_dim;
            let d_kv = scratch.slot(be, 41, n_tok * out_d * 4)?;
            let d_sc = scratch.slot(be, 42, n_tok * out_d * 4)?;
            let bf16_sc = scratch.ensure_bf16(be, n_tok * self.wkv.in_dim.max(out_d) * 2)?;
            self.wkv.forward_dev(be, bf16_sc, d_x, d_kv, n_tok)?;
            self.wgate.forward_dev(be, bf16_sc, d_x, d_sc, n_tok)?;
            let kv_raw: Vec<f32> = download(be, d_kv, n_tok * out_d)?;
            let score_raw: Vec<f32> = download(be, d_sc, n_tok * out_d)?;
            return Ok(self.comp.forward_prefill_with_proj(kv_raw, score_raw, n_tok, rope_inv, quant_sim, state, save));
        }
        if x_host.is_empty() && d_x != 0 {
            let xh: Vec<f32> = download(be, d_x, n_tok * self.wkv.in_dim)?;
            return self.forward_prefill(be, scratch, &xh, n_tok, rope_inv, quant_sim, state, save);
        }
        self.forward_prefill(be, scratch, x_host, n_tok, rope_inv, quant_sim, state, save)
    }

    #[allow(clippy::too_many_arguments)]
    fn forward_step_dev<B: Backend>(
        &self,
        be: &B,
        scratch: &mut DevScratch,
        d_x: DPtr,
        x_row: &[f32],
        pos: usize,
        rope_inv: &[f32],
        quant_sim: bool,
        st: &mut crate::deepseek_v4::V4CompressorState,
    ) -> BResult<Option<Vec<f32>>> {
        if self.wkv.is_device() && self.wgate.is_device() && d_x != 0 {
            let out_d = self.wkv.out_dim;
            let d_kv = scratch.slot(be, 41, out_d * 4)?;
            let d_sc = scratch.slot(be, 42, out_d * 4)?;
            let bf16_sc = scratch.ensure_bf16(be, self.wkv.in_dim.max(out_d) * 2)?;
            self.wkv.forward_dev(be, bf16_sc, d_x, d_kv, 1)?;
            self.wgate.forward_dev(be, bf16_sc, d_x, d_sc, 1)?;
            let kv: Vec<f32> = download(be, d_kv, out_d)?;
            let mut sc: Vec<f32> = download(be, d_sc, out_d)?;
            return Ok(self.comp.forward_step_with_proj(&kv, &mut sc, pos, rope_inv, quant_sim, st));
        }
        if x_row.is_empty() && d_x != 0 {
            let xh: Vec<f32> = download(be, d_x, self.wkv.in_dim)?;
            return self.forward_step(be, scratch, &xh, pos, rope_inv, quant_sim, st);
        }
        self.forward_step(be, scratch, x_row, pos, rope_inv, quant_sim, st)
    }

    #[allow(clippy::too_many_arguments)]
    fn forward_prefill<B: Backend>(
        &self,
        be: &B,
        scratch: &mut DevScratch,
        x: &[f32],
        n_tok: usize,
        rope_inv: &[f32],
        quant_sim: bool,
        state: Option<&mut crate::deepseek_v4::V4CompressorState>,
        save: bool,
    ) -> BResult<(Vec<f32>, usize, Option<V4CompressorSaved>)> {
        if self.wkv.is_device() && self.wgate.is_device() {
            let kv_raw = self.wkv.forward(be, scratch, x, n_tok)?;
            let score_raw = self.wgate.forward(be, scratch, x, n_tok)?;
            return Ok(self.comp.forward_prefill_with_proj(kv_raw, score_raw, n_tok, rope_inv, quant_sim, state, save));
        }
        Ok(self.comp.forward_prefill(x, n_tok, rope_inv, quant_sim, state, save))
    }

    #[allow(clippy::too_many_arguments)]
    fn forward_step<B: Backend>(
        &self,
        be: &B,
        scratch: &mut DevScratch,
        x_row: &[f32],
        pos: usize,
        rope_inv: &[f32],
        quant_sim: bool,
        st: &mut crate::deepseek_v4::V4CompressorState,
    ) -> BResult<Option<Vec<f32>>> {
        if self.wkv.is_device() && self.wgate.is_device() {
            let out_d = self.wkv.out_dim;
            let d_x = scratch.upload_slot(be, 40, &x_row[..self.wkv.in_dim])?;
            let d_kv = scratch.slot(be, 41, out_d * 4)?;
            let d_sc = scratch.slot(be, 42, out_d * 4)?;
            let bf16_sc = scratch.ensure_bf16(be, self.wkv.in_dim.max(out_d) * 2)?;
            self.wkv.forward_dev(be, bf16_sc, d_x, d_kv, 1)?;
            self.wgate.forward_dev(be, bf16_sc, d_x, d_sc, 1)?;
            let kv: Vec<f32> = download(be, d_kv, out_d)?;
            let mut sc: Vec<f32> = download(be, d_sc, out_d)?;
            return Ok(self.comp.forward_step_with_proj(&kv, &mut sc, pos, rope_inv, quant_sim, st));
        }
        Ok(self.comp.forward_step(x_row, pos, rope_inv, quant_sim, st))
    }

    fn backward<B: Backend>(
        &self,
        be: &B,
        scratch: &mut DevScratch,
        saved: &V4CompressorSaved,
        dout: &[f32],
        rope_inv: &[f32],
        dx: &mut [f32],
    ) -> BResult {
        if let Some((dkv_raw, dscore_raw)) = self.comp.backward_to_proj(saved, dout, rope_inv) {
            if self.wkv.is_device() && self.wgate.is_device() {
                self.wkv.backward_dx(be, scratch, &dkv_raw, saved.n_tok, dx)?;
                self.wgate.backward_dx(be, scratch, &dscore_raw, saved.n_tok, dx)?;
            } else {
                let out_d = self.wkv.out_dim;
                sgemm(false, false, saved.n_tok, self.comp.dim, out_d, 1.0, &dkv_raw, &self.comp.wkv, 1.0, dx);
                sgemm(false, false, saved.n_tok, self.comp.dim, out_d, 1.0, &dscore_raw, &self.comp.wgate, 1.0, dx);
            }
        }
        Ok(())
    }

    fn backward_dev<B: Backend>(
        &self,
        be: &B,
        scratch: &mut DevScratch,
        saved: &V4CompressorSaved,
        dout: &[f32],
        rope_inv: &[f32],
        d_dx: DPtr,
        acc: bool,
    ) -> BResult {
        let n_tok = saved.n_tok;
        if let Some((dkv_raw, dscore_raw)) = self.comp.backward_to_proj(saved, dout, rope_inv) {
            if self.wkv.is_device() && self.wgate.is_device() {
                let out_d = self.wkv.out_dim;
                let d_dkv = scratch.upload_slot(be, 40, &dkv_raw)?;
                let d_dsc = scratch.upload_slot(be, 41, &dscore_raw)?;
                let bf16_sc = scratch.ensure_bf16(be, n_tok * self.comp.dim.max(out_d) * 2)?;
                self.wkv.backward_dx_dev(be, bf16_sc, d_dkv, d_dx, n_tok, acc)?;
                self.wgate.backward_dx_dev(be, bf16_sc, d_dsc, d_dx, n_tok, true)?;
                return Ok(());
            }
            let mut dx = if acc { download(be, d_dx, n_tok * self.comp.dim)? } else { vec![0.0f32; n_tok * self.comp.dim] };
            let out_d = self.wkv.out_dim;
            sgemm(false, false, n_tok, self.comp.dim, out_d, 1.0, &dkv_raw, &self.comp.wkv, 1.0, &mut dx);
            sgemm(false, false, n_tok, self.comp.dim, out_d, 1.0, &dscore_raw, &self.comp.wgate, 1.0, &mut dx);
            upload(be, d_dx, &dx)?;
            return Ok(());
        }
        if !acc {
            be.memset0(d_dx, n_tok * self.comp.dim * 4)?;
        }
        Ok(())
    }
}

struct DevV4Layer {
    compress_ratio: usize,
    attn_hc: HyperConnection,
    attn_hc_fn: DevLinear,
    input_layernorm: Vec<f32>,
    d_input_ln: DPtr,
    attn_sink: Vec<f32>,
    d_attn_sink: DPtr,
    q_a_proj: DevLinear,
    q_a_norm: Vec<f32>,
    d_q_a_norm: DPtr,
    q_b_proj: DevLinear,
    kv_a_proj: DevLinear,
    kv_a_norm: Vec<f32>,
    d_kv_a_norm: DPtr,
    o_a_proj: Vec<DevLinear>, // `o_groups` blocks of `[o_lora_rank, (nh / o_groups) * hd]`
    o_b_proj: DevLinear,
    compressor: Option<DevV4Compressor>,
    idx_wq: Option<DevLinear>,
    idx_weights: Option<DevLinear>,
    idx_compressor: Option<DevV4Compressor>,
    ffn_hc: HyperConnection,
    ffn_hc_fn: DevLinear,
    post_attention_layernorm: Vec<f32>,
    d_post_ln: DPtr,
    gate_weight: DevLinear,
    e_score_correction_bias: Vec<f32>,
    tid2eid: Option<Vec<i64>>,
    shared_experts: Option<DevMlp>,
    experts: Vec<DevMlp>,
}

impl DevV4Layer {
    fn is_full_dev(&self) -> bool {
        self.attn_hc_fn.is_device()
            && self.ffn_hc_fn.is_device()
            && self.q_a_proj.is_device()
            && self.q_b_proj.is_device()
            && self.kv_a_proj.is_device()
            && self.o_a_proj.iter().all(|l| l.is_device())
            && self.o_b_proj.is_device()
            && !self.experts.is_empty()
            && self.experts[0].is_device()
            && self.shared_experts.as_ref().is_none_or(|s| s.is_device())
    }
}

fn read_hsfq_hc_head(f: &StFile, cfg: &DeepSeekV4Config) -> Result<HcHead, String> {
    let sc = f.read_f32("hc_head_scale")?;
    Ok(HcHead {
        hc_mult: cfg.hc_mult,
        hidden_size: cfg.hidden_size,
        norm_eps: cfg.rms_norm_eps,
        hc_eps: cfg.hc_eps,
        fn_weight: f.read_f32("hc_head_fn")?,
        base: f.read_f32("hc_head_base")?,
        scale: sc[0],
    })
}

fn read_hsfq_compressor<B: Backend>(
    be: &B,
    f: &StFile,
    prefix: &str,
    cfg: &DeepSeekV4Config,
    compress_ratio: usize,
    head_dim: usize,
    rotate: bool,
    allocs: &mut Vec<DPtr>,
) -> Result<DevV4Compressor, String> {
    let overlap = compress_ratio == 4;
    let cd = if overlap { 2 * head_dim } else { head_dim };
    let wkv_lin = read_hsfq_linear(f, &format!("{prefix}.wkv.weight"), cd, cfg.hidden_size)?;
    let wgate_lin = read_hsfq_linear(f, &format!("{prefix}.wgate.weight"), cd, cfg.hidden_size)?;
    let wkv = DevLinear::upload(be, &wkv_lin, allocs)?;
    let wgate = DevLinear::upload(be, &wgate_lin, allocs)?;
    let comp = V4Compressor {
        dim: cfg.hidden_size,
        head_dim,
        rope_head_dim: cfg.qk_rope_head_dim,
        compress_ratio,
        overlap,
        rotate,
        norm_eps: cfg.rms_norm_eps,
        ape: f.read_f32(&format!("{prefix}.ape"))?,
        wkv: if wkv.is_device() { Vec::new() } else { wkv_lin.to_f32() },
        wgate: if wgate.is_device() { Vec::new() } else { wgate_lin.to_f32() },
        norm: f.read_f32(&format!("{prefix}.norm.weight"))?,
    };
    Ok(DevV4Compressor { comp, wkv, wgate })
}

fn load_v4_layer_hsfq<B: Backend>(
    be: &B,
    f: &StFile,
    cfg: &DeepSeekV4Config,
    li: usize,
    allocs: &mut Vec<DPtr>,
) -> Result<DevV4Layer, String> {
    let h = cfg.hidden_size;
    let nh = cfg.num_attention_heads;
    let hd = cfg.head_dim;
    let qr = cfg.q_lora_rank;
    let hpg = nh / cfg.o_groups;
    let o_in = cfg.o_inner_dim();
    let cr = cfg.compress_ratio(li);
    let p = format!("model.layers.{li}");
    let read_hc = |sub: &str| -> Result<HyperConnection, String> {
        let sc = f.read_f32(&format!("{p}.{sub}.scale"))?;
        Ok(HyperConnection {
            hc_mult: cfg.hc_mult,
            hidden_size: h,
            norm_eps: cfg.rms_norm_eps,
            hc_eps: cfg.hc_eps,
            hc_sinkhorn_iters: cfg.hc_sinkhorn_iters,
            base: f.read_f32(&format!("{p}.{sub}.base"))?,
            fn_weight: f.read_f32(&format!("{p}.{sub}.fn"))?,
            scale: [sc[0], sc[1], sc[2]],
        })
    };
    let attn_hc = read_hc("attn_hc")?;
    let input_layernorm = f.read_f32(&format!("{p}.input_layernorm.weight"))?;
    let attn_sink = f.read_f32(&format!("{p}.self_attn.attn_sink"))?;
    let q_a_proj = DevLinear::upload(be, &read_hsfq_linear(f, &format!("{p}.self_attn.q_a_proj.weight"), qr, h)?, allocs)?;
    let q_a_norm = f.read_f32(&format!("{p}.self_attn.q_a_layernorm.weight"))?;
    let q_b_proj = DevLinear::upload(be, &read_hsfq_linear(f, &format!("{p}.self_attn.q_b_proj.weight"), nh * hd, qr)?, allocs)?;
    let kv_a_proj = DevLinear::upload(be, &read_hsfq_linear(f, &format!("{p}.self_attn.kv_a_proj.weight"), hd, h)?, allocs)?;
    let kv_a_norm = f.read_f32(&format!("{p}.self_attn.kv_a_layernorm.weight"))?;
    let o_a_raw = read_hsfq_linear(f, &format!("{p}.self_attn.o_a_proj.weight"), o_in, hpg * hd)?;
    let o_a_proj = split_o_a_proj(be, &o_a_raw, cfg.o_groups, cfg.o_lora_rank, hpg * hd, allocs)?;
    let o_b_proj = DevLinear::upload(be, &read_hsfq_linear(f, &format!("{p}.self_attn.o_b_proj.weight"), h, o_in)?, allocs)?;
    let compressor = if cr > 0 {
        Some(read_hsfq_compressor(be, f, &format!("{p}.self_attn.compressor"), cfg, cr, hd, false, allocs)?)
    } else {
        None
    };
    let (idx_wq, idx_weights, idx_compressor) = if cr == 4 {
        (
            Some(DevLinear::upload(be, &read_hsfq_linear(f, &format!("{p}.self_attn.indexer.wq_b.weight"), cfg.index_n_heads * cfg.index_head_dim, qr)?, allocs)?),
            Some(DevLinear::upload(be, &read_hsfq_linear(f, &format!("{p}.self_attn.indexer.weights_proj.weight"), cfg.index_n_heads, h)?, allocs)?),
            Some(read_hsfq_compressor(be, f, &format!("{p}.self_attn.indexer.compressor"), cfg, cr, cfg.index_head_dim, true, allocs)?),
        )
    } else {
        (None, None, None)
    };
    let ffn_hc = read_hc("ffn_hc")?;
    let post_attention_layernorm = f.read_f32(&format!("{p}.post_attention_layernorm.weight"))?;
    let gate_f32 = f.read_f32(&format!("{p}.mlp.gate.weight"))?;
    let gate_is_f32 = f.metadata.get("linear_format").map(|s| s.as_str()) == Some("f32");
    let gate_weight = DevLinear::from_f32_dense(be, &gate_f32, cfg.n_routed_experts, h, !gate_is_f32, allocs)?;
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
            gate_proj: DevLinear::upload(be, &read_hsfq_linear(f, &format!("{p}.mlp.shared_experts.gate_proj.weight"), sim, h)?, allocs)?,
            up_proj: DevLinear::upload(be, &read_hsfq_linear(f, &format!("{p}.mlp.shared_experts.up_proj.weight"), sim, h)?, allocs)?,
            down_proj: DevLinear::upload(be, &read_hsfq_linear(f, &format!("{p}.mlp.shared_experts.down_proj.weight"), h, sim)?, allocs)?,
        })
    } else {
        None
    };
    let im = cfg.moe_intermediate_size;
    let mut experts = Vec::with_capacity(cfg.n_routed_experts);
    for ei in 0..cfg.n_routed_experts {
        experts.push(DevMlp {
            gate_proj: DevLinear::upload(be, &read_hsfq_linear(f, &format!("{p}.mlp.experts.{ei}.gate_proj.weight"), im, h)?, allocs)?,
            up_proj: DevLinear::upload(be, &read_hsfq_linear(f, &format!("{p}.mlp.experts.{ei}.up_proj.weight"), im, h)?, allocs)?,
            down_proj: DevLinear::upload(be, &read_hsfq_linear(f, &format!("{p}.mlp.experts.{ei}.down_proj.weight"), h, im)?, allocs)?,
        });
    }
    let upload_vec = |v: &[f32], allocs: &mut Vec<DPtr>| -> Result<DPtr, String> {
        let ptr = be.alloc((v.len() * 4).max(4))?;
        allocs.push(ptr);
        if !v.is_empty() {
            upload(be, ptr, v)?;
        }
        Ok(ptr)
    };
    let d_attn_sink = upload_vec(&attn_sink, allocs)?;
    let d_q_a_norm = upload_vec(&q_a_norm, allocs)?;
    let d_kv_a_norm = upload_vec(&kv_a_norm, allocs)?;
    let d_input_ln = upload_vec(&input_layernorm, allocs)?;
    let d_post_ln = upload_vec(&post_attention_layernorm, allocs)?;
    let hc_pdim = HyperConnection::param_dim(cfg.hc_mult);
    let hc_dim = cfg.hc_mult * h;
    let attn_hc_fn = DevLinear::from_f32_dense(be, &attn_hc.fn_weight, hc_pdim, hc_dim, !be.is_exact(), allocs)?;
    let ffn_hc_fn = DevLinear::from_f32_dense(be, &ffn_hc.fn_weight, hc_pdim, hc_dim, !be.is_exact(), allocs)?;
    Ok(DevV4Layer {
        compress_ratio: cr,
        attn_hc, attn_hc_fn, input_layernorm, d_input_ln, attn_sink, d_attn_sink, q_a_proj, q_a_norm, d_q_a_norm, q_b_proj, kv_a_proj, kv_a_norm, d_kv_a_norm,
        o_a_proj, o_b_proj, compressor, idx_wq, idx_weights, idx_compressor,
        ffn_hc, ffn_hc_fn, post_attention_layernorm, d_post_ln, gate_weight, e_score_correction_bias, tid2eid,
        shared_experts, experts,
    })
}

fn load_v4_layer_model<B: Backend>(
    be: &B,
    cfg: &DeepSeekV4Config,
    layer: &crate::deepseek_v4::DeepSeekV4DecoderLayer,
    fmt: LinearFormat,
    allocs: &mut Vec<DPtr>,
) -> Result<DevV4Layer, String> {
    let h = cfg.hidden_size;
    let nh = cfg.num_attention_heads;
    let hd = cfg.head_dim;
    let qr = cfg.q_lora_rank;
    let o_in = cfg.o_inner_dim();
    let a = &layer.self_attn;
    let m = &layer.mlp;
    let shared_experts = match &m.shared_experts {
        Some(sh) => Some(DevMlp {
            gate_proj: DevLinear::from_f32(be, &sh.gate_proj, sh.intermediate_size, h, fmt, allocs)?,
            up_proj: DevLinear::from_f32(be, &sh.up_proj, sh.intermediate_size, h, fmt, allocs)?,
            down_proj: DevLinear::from_f32(be, &sh.down_proj, h, sh.intermediate_size, fmt, allocs)?,
        }),
        None => None,
    };
    let mut experts = Vec::with_capacity(m.experts.len());
    for ex in &m.experts {
        experts.push(DevMlp {
            gate_proj: DevLinear::from_f32(be, &ex.gate_proj, ex.intermediate_size, h, fmt, allocs)?,
            up_proj: DevLinear::from_f32(be, &ex.up_proj, ex.intermediate_size, h, fmt, allocs)?,
            down_proj: DevLinear::from_f32(be, &ex.down_proj, h, ex.intermediate_size, fmt, allocs)?,
        });
    }
    let idx_wq = match &a.idx_wq {
        Some(w) => Some(DevLinear::from_f32(be, w, cfg.index_n_heads * cfg.index_head_dim, qr, fmt, allocs)?),
        None => None,
    };
    let idx_weights = match &a.idx_weights {
        Some(w) => Some(DevLinear::from_f32(be, w, cfg.index_n_heads, h, LinearFormat::F32, allocs)?),
        None => None,
    };
    let prefer_bf16 = !be.is_exact() && fmt != LinearFormat::F32;
    let hpg = nh / cfg.o_groups;
    let g_in = hpg * hd;
    let g_rank = cfg.o_lora_rank;
    let mut o_a_proj = Vec::with_capacity(cfg.o_groups);
    for grp in 0..cfg.o_groups {
        let sl = &a.o_a_proj[grp * g_rank * g_in..(grp + 1) * g_rank * g_in];
        o_a_proj.push(DevLinear::from_f32_dense(be, sl, g_rank, g_in, prefer_bf16, allocs)?);
    }
    let gate_weight = DevLinear::from_f32_dense(be, &m.gate_weight, cfg.n_routed_experts, h, prefer_bf16, allocs)?;
    let compressor = match &a.compressor {
        Some(c) => Some(DevV4Compressor::from_model(be, c.clone(), prefer_bf16, allocs)?),
        None => None,
    };
    let idx_compressor = match &a.idx_compressor {
        Some(c) => Some(DevV4Compressor::from_model(be, c.clone(), prefer_bf16, allocs)?),
        None => None,
    };
    let upload_vec = |v: &[f32], allocs: &mut Vec<DPtr>| -> Result<DPtr, String> {
        let ptr = be.alloc((v.len() * 4).max(4))?;
        allocs.push(ptr);
        if !v.is_empty() {
            upload(be, ptr, v)?;
        }
        Ok(ptr)
    };
    let d_attn_sink = upload_vec(&a.attn_sink, allocs)?;
    let d_q_a_norm = upload_vec(&a.q_a_layernorm, allocs)?;
    let d_kv_a_norm = upload_vec(&a.kv_a_layernorm, allocs)?;
    let d_input_ln = upload_vec(&layer.input_layernorm, allocs)?;
    let d_post_ln = upload_vec(&layer.post_attention_layernorm, allocs)?;
    let hc_pdim = HyperConnection::param_dim(cfg.hc_mult);
    let hc_dim = cfg.hc_mult * h;
    let attn_hc_fn = DevLinear::from_f32_dense(be, &layer.attn_hc.fn_weight, hc_pdim, hc_dim, prefer_bf16, allocs)?;
    let ffn_hc_fn = DevLinear::from_f32_dense(be, &layer.ffn_hc.fn_weight, hc_pdim, hc_dim, prefer_bf16, allocs)?;
    Ok(DevV4Layer {
        compress_ratio: a.compress_ratio,
        attn_hc: layer.attn_hc.clone(),
        attn_hc_fn,
        input_layernorm: layer.input_layernorm.clone(),
        d_input_ln,
        attn_sink: a.attn_sink.clone(),
        d_attn_sink,
        q_a_proj: DevLinear::from_f32(be, &a.q_a_proj, qr, h, fmt, allocs)?,
        q_a_norm: a.q_a_layernorm.clone(),
        d_q_a_norm,
        q_b_proj: DevLinear::from_f32(be, &a.q_b_proj, nh * hd, qr, fmt, allocs)?,
        kv_a_proj: DevLinear::from_f32(be, &a.kv_a_proj, hd, h, fmt, allocs)?,
        kv_a_norm: a.kv_a_layernorm.clone(),
        d_kv_a_norm,
        o_a_proj,
        o_b_proj: DevLinear::from_f32(be, &a.o_b_proj, h, o_in, fmt, allocs)?,
        compressor,
        idx_wq,
        idx_weights,
        idx_compressor,
        ffn_hc: layer.ffn_hc.clone(),
        ffn_hc_fn,
        post_attention_layernorm: layer.post_attention_layernorm.clone(),
        d_post_ln,
        gate_weight,
        e_score_correction_bias: m.e_score_correction_bias.clone(),
        tid2eid: m.tid2eid.clone(),
        shared_experts,
        experts,
    })
}

fn count_v4_quantized_layers(layers: &[DevV4Layer]) -> usize {
    let is_q = |l: &DevLinear| matches!(l.storage, DevStorage::Nf4 { .. } | DevStorage::MxFp4 { .. });
    let mut n = 0;
    for l in layers {
        n += usize::from(is_q(&l.q_a_proj))
            + usize::from(is_q(&l.q_b_proj))
            + usize::from(is_q(&l.kv_a_proj))
            + usize::from(is_q(&l.o_b_proj));
        if let Some(ref w) = l.idx_wq {
            n += usize::from(is_q(w));
        }
        if let Some(ref w) = l.idx_weights {
            n += usize::from(is_q(w));
        }
        if let Some(ref sh) = l.shared_experts {
            n += usize::from(is_q(&sh.gate_proj)) + usize::from(is_q(&sh.up_proj)) + usize::from(is_q(&sh.down_proj));
        }
        for ex in &l.experts {
            n += usize::from(is_q(&ex.gate_proj)) + usize::from(is_q(&ex.up_proj)) + usize::from(is_q(&ex.down_proj));
        }
    }
    n
}

fn pack_v4_sparse_indices(sels: &[Vec<usize>]) -> (Vec<i32>, Vec<i32>, usize) {
    let max_k = sels.iter().map(|s| s.len()).max().unwrap_or(0).max(1);
    let mut sidx = vec![-1i32; sels.len() * max_k];
    let mut slen = vec![0i32; sels.len()];
    for (t, sel) in sels.iter().enumerate() {
        slen[t] = sel.len() as i32;
        for (j, &s) in sel.iter().enumerate() {
            sidx[t * max_k + j] = s as i32;
        }
    }
    (sidx, slen, max_k)
}

#[allow(clippy::too_many_arguments)]
fn split_o_a_proj<B: Backend>(
    be: &B,
    lin: &Linear,
    o_groups: usize,
    g_rank: usize,
    g_in: usize,
    allocs: &mut Vec<DPtr>,
) -> Result<Vec<DevLinear>, String> {
    let mut out = Vec::with_capacity(o_groups);
    let stride = g_rank * g_in;
    match &lin.w {
        WeightStore::Bf16(b) if !be.is_exact() => {
            for grp in 0..o_groups {
                out.push(DevLinear::from_bf16_slice(be, &b[grp * stride..(grp + 1) * stride], g_rank, g_in, allocs)?);
            }
        }
        _ => {
            let f = lin.to_f32();
            for grp in 0..o_groups {
                out.push(DevLinear::from_f32_dense(be, &f[grp * stride..(grp + 1) * stride], g_rank, g_in, false, allocs)?);
            }
        }
    }
    Ok(out)
}

#[allow(clippy::too_many_arguments)]
fn v4_csa_attn_be_fwd<B: Backend>(
    be: &B,
    scratch: &mut DevScratch,
    q_rot: &[f32],
    kv_all: &[f32],
    attn_sink: &[f32],
    sidx: &[i32],
    slen: &[i32],
    max_k: usize,
    n_tok: usize,
    total_kv: usize,
    nh: usize,
    hd: usize,
    rd: usize,
    attn_scale: f32,
) -> BResult<(Vec<f32>, Vec<f32>)> {
    let nope = hd - rd;
    let mut q_nope = vec![0.0f32; n_tok * nh * nope];
    let mut q_rope = vec![0.0f32; n_tok * nh * rd];
    for row in 0..n_tok * nh {
        q_nope[row * nope..(row + 1) * nope].copy_from_slice(&q_rot[row * hd..row * hd + nope]);
        if rd > 0 {
            q_rope[row * rd..(row + 1) * rd].copy_from_slice(&q_rot[row * hd + nope..(row + 1) * hd]);
        }
    }
    let mut k_nope = vec![0.0f32; total_kv * nope];
    let mut k_pe = vec![0.0f32; total_kv * rd];
    for s in 0..total_kv {
        k_nope[s * nope..(s + 1) * nope].copy_from_slice(&kv_all[s * hd..s * hd + nope]);
        if rd > 0 {
            k_pe[s * rd..(s + 1) * rd].copy_from_slice(&kv_all[s * hd + nope..(s + 1) * hd]);
        }
    }
    let (mut ctx, mut lse) = {
        let d_qn = scratch.upload_slot(be, 0, &q_nope)?;
        let d_qr = if rd > 0 { scratch.upload_slot(be, 1, &q_rope)? } else { 0 };
        let d_kn = scratch.upload_slot(be, 2, &k_nope)?;
        let d_kp = if rd > 0 { scratch.upload_slot(be, 3, &k_pe)? } else { 0 };
        let d_v = scratch.upload_slot(be, 4, kv_all)?;
        let d_si = scratch.upload_slot(be, 5, sidx)?;
        let d_sl = scratch.upload_slot(be, 6, slen)?;
        let d_out = scratch.slot(be, 7, n_tok * nh * hd * 4)?;
        let d_lse = scratch.slot(be, 8, n_tok * nh * 4)?;
        be.ds_csa_attn_fwd(
            d_qn, d_qr, d_kn, d_kp, d_v, d_si, d_sl, d_out, d_lse,
            n_tok, total_kv, 0, nh, 1, nope, rd, hd, max_k, attn_scale,
        )?;
        (
            download::<B, f32>(be, d_out, n_tok * nh * hd)?,
            download::<B, f32>(be, d_lse, n_tok * nh)?,
        )
    };
    v4_apply_attn_sink_fwd(&mut ctx, &mut lse, attn_sink, n_tok, nh, hd);
    Ok((ctx, lse))
}

#[allow(clippy::too_many_arguments)]
fn v4_csa_forward_infer<B: Backend>(
    be: &B,
    scratch: &mut DevScratch,
    cfg: &DeepSeekV4Config,
    rope_inv_freq: &[f32],
    layer: &DevV4Layer,
    global_li: usize,
    x: &[f32],
    n_tok: usize,
    lora: Option<&CsaLoraLayer>,
    lscale: f32,
    cache: Option<&mut CsaKvCache>,
) -> BResult<Vec<f32>> {
    v4_csa_forward_infer_inner(be, scratch, cfg, rope_inv_freq, layer, global_li, x, 0, 0, n_tok, lora, lscale, cache)
}

#[allow(clippy::too_many_arguments)]
fn v4_csa_forward_infer_inner<B: Backend>(
    be: &B,
    scratch: &mut DevScratch,
    cfg: &DeepSeekV4Config,
    rope_inv_freq: &[f32],
    layer: &DevV4Layer,
    global_li: usize,
    x: &[f32],
    d_x_in: DPtr,
    d_out_dst: DPtr,
    n_tok: usize,
    lora: Option<&CsaLoraLayer>,
    lscale: f32,
    mut cache: Option<&mut CsaKvCache>,
) -> BResult<Vec<f32>> {
    if n_tok == 0 {
        return Ok(Vec::new());
    }
    let h = cfg.hidden_size;
    let nh = cfg.num_attention_heads;
    let hd = cfg.head_dim;
    let rd = cfg.qk_rope_head_dim;
    let nope = hd - rd;
    let qr = cfg.q_lora_rank;
    let win = cfg.sliding_window;
    let cr = layer.compress_ratio;
    let start_pos = cache.as_ref().map_or(0, |c| c.seq_len);
    let is_decode = start_pos > 0;
    let qsim = cfg.quant_act_sim;
    let mut cos = vec![0.0f32; rd / 2];
    let mut sin = vec![0.0f32; rd / 2];

    let all_csa_dev = layer.q_a_proj.is_device()
        && layer.q_b_proj.is_device()
        && layer.kv_a_proj.is_device()
        && layer.o_a_proj.iter().all(|l| l.is_device())
        && layer.o_b_proj.is_device();

    let (d_x, d_q_lat_norm, d_qn, d_qr, d_inv_freq, q_rot_host, q_lat_norm_host, mut kv_new) = if all_csa_dev {
        let d_x = if d_x_in != 0 { d_x_in } else { scratch.upload_slot(be, 52, &x[..n_tok * h])? };
        let d_inv_freq = if rd > 0 {
            scratch.upload_slot(be, 59, &rope_inv_freq[..rd / 2])?
        } else {
            0
        };
        let d_q_lat = scratch.slot(be, 53, n_tok * qr * 4)?;
        let d_q_lat_norm = scratch.slot(be, 54, n_tok * qr * 4)?;
        layer.q_a_proj.forward_lora_dev(be, scratch, d_x, d_q_lat, n_tok, lora.and_then(|l| l.q_a.as_ref()), lscale)?;
        be.rmsnorm_fwd(d_q_lat, layer.d_q_a_norm, d_q_lat_norm, n_tok, qr, cfg.rms_norm_eps)?;

        let d_q_raw = scratch.slot(be, 50, n_tok * nh * hd * 4)?;
        let d_q_norm = scratch.slot(be, 51, n_tok * nh * hd * 4)?;
        layer.q_b_proj.forward_lora_dev(be, scratch, d_q_lat_norm, d_q_raw, n_tok, lora.and_then(|l| l.q_b.as_ref()), lscale)?;
        let d_ones = scratch.ones(be, hd)?;
        be.rmsnorm_fwd(d_q_raw, d_ones, d_q_norm, n_tok * nh, hd, cfg.rms_norm_eps)?;
        let d_qn = scratch.slot(be, 0, n_tok * nh * nope * 4)?;
        let d_qr = if rd > 0 { scratch.slot(be, 1, n_tok * nh * rd * 4)? } else { 0 };
        be.ds_rope_interleaved_split(d_q_norm, d_inv_freq, d_qn, d_qr, n_tok, nh, nope, rd, start_pos)?;

        let d_kv_raw = scratch.slot(be, 55, n_tok * hd * 4)?;
        let d_kv_norm = scratch.slot(be, 57, n_tok * hd * 4)?;
        layer.kv_a_proj.forward_lora_dev(be, scratch, d_x, d_kv_raw, n_tok, lora.and_then(|l| l.kv_a.as_ref()), lscale)?;
        be.rmsnorm_fwd(d_kv_raw, layer.d_kv_a_norm, d_kv_norm, n_tok, hd, cfg.rms_norm_eps)?;
        let kv_new: Vec<f32> = download(be, d_kv_norm, n_tok * hd)?;
        (d_x, d_q_lat_norm, d_qn, d_qr, d_inv_freq, Vec::new(), Vec::new(), kv_new)
    } else {
        let q_lat = layer.q_a_proj.forward_lora(be, scratch, x, n_tok, lora.and_then(|l| l.q_a.as_ref()), lscale)?;
        let mut q_lat_norm = vec![0.0f32; n_tok * qr];
        let mut inv = vec![0.0f32; n_tok];
        rmsnorm_rows(&q_lat, &layer.q_a_norm, n_tok, qr, cfg.rms_norm_eps, &mut q_lat_norm, &mut inv);
        let q_raw = layer.q_b_proj.forward_lora(be, scratch, &q_lat_norm, n_tok, lora.and_then(|l| l.q_b.as_ref()), lscale)?;
        let ones_hd = vec![1.0f32; hd];
        let mut q_rot = vec![0.0f32; n_tok * nh * hd];
        let mut q_inv = vec![0.0f32; n_tok * nh];
        rmsnorm_rows(&q_raw, &ones_hd, n_tok * nh, hd, cfg.rms_norm_eps, &mut q_rot, &mut q_inv);
        for t in 0..n_tok {
            rope_cs(rope_inv_freq, start_pos + t, &mut cos, &mut sin);
            for head in 0..nh {
                rope_apply_interleaved(&mut q_rot[(t * nh + head) * hd + nope..(t * nh + head + 1) * hd], &cos, &sin);
            }
        }
        let kv_raw = layer.kv_a_proj.forward_lora(be, scratch, x, n_tok, lora.and_then(|l| l.kv_a.as_ref()), lscale)?;
        let mut kv_new = vec![0.0f32; n_tok * hd];
        rmsnorm_rows(&kv_raw, &layer.kv_a_norm, n_tok, hd, cfg.rms_norm_eps, &mut kv_new, &mut inv);
        (0, 0, 0, 0, 0, q_rot, q_lat_norm, kv_new)
    };
    for t in 0..n_tok {
        rope_cs(rope_inv_freq, start_pos + t, &mut cos, &mut sin);
        rope_apply_interleaved(&mut kv_new[t * hd + nope..(t + 1) * hd], &cos, &sin);
        if qsim && nope % 64 == 0 {
            fake_quant_fp8_e4m3_ue8m0(&mut kv_new[t * hd..t * hd + nope], 64);
        }
    }

    let (kv_all, sels) = if !is_decode {
        let kv_comp = if let Some(ref comp) = layer.compressor {
            let st = cache.as_deref_mut().and_then(|c| c.layers[global_li].comp_state.as_mut());
            comp.forward_prefill_dev(be, scratch, d_x, x, n_tok, rope_inv_freq, qsim, st, false)?.0
        } else {
            Vec::new()
        };
        let (q_idx, w_idx, gpu_scores, k_idx_all) = if let (Some(wq), Some(wp), Some(icomp)) =
            (&layer.idx_wq, &layer.idx_weights, &layer.idx_compressor)
        {
            let ih = cfg.index_n_heads;
            let id = cfg.index_head_dim;
            let ist = cache.as_deref_mut().and_then(|c| c.layers[global_li].idx_comp_state.as_mut());
            let (ki, n_ic, _) = icomp.forward_prefill_dev(be, scratch, d_x, x, n_tok, rope_inv_freq, qsim, ist, false)?;
            let wscale = (id as f32).sqrt().recip() * (ih as f32).sqrt().recip();
            if cfg.index_topk > 0 && n_ic > cfg.index_topk {
                let t_start = (cfg.index_topk + 1).saturating_mul(cr).saturating_sub(1).min(n_tok);
                let n_active = n_tok - t_start;
                if all_csa_dev && wq.is_device() && wp.is_device() && id.is_power_of_two() && id <= 1024 && n_active > 0 {
                    let d_qi = scratch.slot(be, 51, n_active * ih * id * 4)?;
                    let bf16_sc = scratch.ensure_bf16(be, n_active * qr.max(ih * id).max(h) * 2)?;
                    wq.forward_dev(be, bf16_sc, d_q_lat_norm + (t_start * qr * 4) as u64, d_qi, n_active)?;
                    be.ds_indexer_q_prep(d_qi, d_inv_freq, n_active, ih, id, rd, t_start, qsim)?;
                    let d_wi = scratch.slot(be, 57, n_active * ih * 4)?;
                    wp.forward_dev(be, bf16_sc, d_x + (t_start * h * 4) as u64, d_wi, n_active)?;
                    let d_ki = scratch.upload_slot(be, 43, &ki[..n_ic * id])?;
                    let d_sc = scratch.slot(be, 44, n_active * n_ic * 4)?;
                    be.ds_indexer_scores(d_qi, d_wi, d_ki, d_sc, t_start, n_tok, cr, ih, id, n_ic, wscale)?;
                    let sc: Vec<f32> = download(be, d_sc, n_active * n_ic)?;
                    (None, None, Some((sc, t_start, n_ic)), ki)
                } else {
                    let mut qi = if all_csa_dev && wq.is_device() {
                        let d_qi = scratch.slot(be, 51, n_tok * ih * id * 4)?;
                        let bf16_sc = scratch.ensure_bf16(be, n_tok * qr.max(ih * id) * 2)?;
                        wq.forward_dev(be, bf16_sc, d_q_lat_norm, d_qi, n_tok)?;
                        download(be, d_qi, n_tok * ih * id)?
                    } else if all_csa_dev {
                        let qln: Vec<f32> = download(be, d_q_lat_norm, n_tok * qr)?;
                        wq.forward(be, scratch, &qln, n_tok)?
                    } else {
                        wq.forward(be, scratch, &q_lat_norm_host, n_tok)?
                    };
                    for t in 0..n_tok {
                        rope_cs(rope_inv_freq, t, &mut cos, &mut sin);
                        for head in 0..ih {
                            let row = &mut qi[(t * ih + head) * id..(t * ih + head + 1) * id];
                            rope_apply_interleaved(&mut row[id - rd..], &cos, &sin);
                            hadamard_transform(row);
                        }
                    }
                    if qsim && id % 32 == 0 {
                        fake_quant_fp4_e2m1_ue8m0(&mut qi);
                    }
                    let mut wi = if all_csa_dev && wp.is_device() {
                        let d_wi = scratch.slot(be, 57, n_tok * ih * 4)?;
                        let bf16_sc = scratch.ensure_bf16(be, n_tok * h.max(ih) * 2)?;
                        wp.forward_dev(be, bf16_sc, d_x, d_wi, n_tok)?;
                        download(be, d_wi, n_tok * ih)?
                    } else if x.is_empty() && d_x != 0 {
                        let xh: Vec<f32> = download(be, d_x, n_tok * h)?;
                        wp.forward(be, scratch, &xh, n_tok)?
                    } else {
                        wp.forward(be, scratch, x, n_tok)?
                    };
                    for v in &mut wi {
                        *v *= wscale;
                    }
                    (Some(qi), Some(wi), None, ki)
                }
            } else {
                (None, None, None, ki)
            }
        } else {
            (None, None, None, Vec::new())
        };
        if let Some(ref mut c) = cache {
            let lc = &mut c.layers[global_li];
            let keep = n_tok.saturating_sub(win);
            for t in keep..n_tok {
                let slot = t % win;
                lc.win_kv[slot * hd..(slot + 1) * hd].copy_from_slice(&kv_new[t * hd..(t + 1) * hd]);
            }
            lc.compress_kv = kv_comp.clone();
            if layer.idx_compressor.is_some() {
                lc.idx_kv = k_idx_all.clone();
            }
        }
        let off = n_tok;
        let mut kv_cat = kv_new;
        kv_cat.extend_from_slice(&kv_comp);
        let has_idx = gpu_scores.is_some() || (q_idx.is_some() && w_idx.is_some());
        let mut sels = Vec::with_capacity(n_tok);
        for t in 0..n_tok {
            let mut sel = Vec::new();
            v4_build_window_indices(win, t, false, &mut sel);
            if cr > 0 && !has_idx {
                let avail = (t + 1) / cr;
                sel.extend(off..off + avail);
            }
            sels.push(sel);
        }
        if cr > 0 {
            if let Some((ref sc, t_start, max_comp)) = gpu_scores {
                v4_select_indexer_topk_from_scores(sc, t_start, cr, max_comp, cfg.index_topk, off, &mut sels);
            } else if let (Some(qi), Some(wi)) = (&q_idx, &w_idx) {
                v4_select_indexer_topk_prefill(
                    qi, wi, &k_idx_all, cr, cfg.index_n_heads, cfg.index_head_dim, cfg.index_topk, off, &mut sels,
                );
            }
        }
        (kv_cat, sels)
    } else {
        debug_assert_eq!(n_tok, 1);
        let pos = start_pos;
        let c = cache.ok_or("v4 decode requires CsaKvCache")?;
        let lc = &mut c.layers[global_li];
        let slot = pos % win;
        lc.win_kv[slot * hd..(slot + 1) * hd].copy_from_slice(&kv_new[..hd]);
        if let Some(ref comp) = layer.compressor {
            if let Some(nc) = comp.forward_step_dev(be, scratch, d_x, x, pos, rope_inv_freq, qsim, lc.comp_state.as_mut().unwrap())? {
                lc.compress_kv.extend_from_slice(&nc);
            }
        }
        let avail = if cr > 0 { (pos + 1) / cr } else { 0 };
        let mut sel = Vec::new();
        v4_build_window_indices(win, pos, true, &mut sel);
        let off = win;
        if cr > 0 {
            if let (Some(wq), Some(wp), Some(icomp)) =
                (&layer.idx_wq, &layer.idx_weights, &layer.idx_compressor)
            {
                let ih = cfg.index_n_heads;
                let id = cfg.index_head_dim;
                if let Some(nic) = icomp.forward_step_dev(be, scratch, d_x, x, pos, rope_inv_freq, qsim, lc.idx_comp_state.as_mut().unwrap())? {
                    lc.idx_kv.extend_from_slice(&nic);
                }
                if cfg.index_topk > 0 && avail > cfg.index_topk {
                    let mut qi = if all_csa_dev && wq.is_device() {
                        let d_qi = scratch.slot(be, 51, ih * id * 4)?;
                        let bf16_sc = scratch.ensure_bf16(be, qr.max(ih * id) * 2)?;
                        wq.forward_dev(be, bf16_sc, d_q_lat_norm, d_qi, 1)?;
                        download(be, d_qi, ih * id)?
                    } else if all_csa_dev {
                        let qln: Vec<f32> = download(be, d_q_lat_norm, qr)?;
                        wq.forward(be, scratch, &qln, 1)?
                    } else {
                        wq.forward(be, scratch, &q_lat_norm_host, 1)?
                    };
                    rope_cs(rope_inv_freq, pos, &mut cos, &mut sin);
                    for head in 0..ih {
                        let row = &mut qi[head * id..(head + 1) * id];
                        rope_apply_interleaved(&mut row[id - rd..], &cos, &sin);
                        hadamard_transform(row);
                    }
                    if qsim && id % 32 == 0 {
                        fake_quant_fp4_e2m1_ue8m0(&mut qi);
                    }
                    let mut wi = if all_csa_dev && wp.is_device() {
                        let d_wi = scratch.slot(be, 57, ih * 4)?;
                        let bf16_sc = scratch.ensure_bf16(be, h.max(ih) * 2)?;
                        wp.forward_dev(be, bf16_sc, d_x, d_wi, 1)?;
                        download(be, d_wi, ih)?
                    } else if x.is_empty() && d_x != 0 {
                        let xh: Vec<f32> = download(be, d_x, h)?;
                        wp.forward(be, scratch, &xh, 1)?
                    } else {
                        wp.forward(be, scratch, x, 1)?
                    };
                    let wscale = (id as f32).sqrt().recip() * (ih as f32).sqrt().recip();
                    for v in &mut wi {
                        *v *= wscale;
                    }
                    v4_select_indexer_topk(&qi, &wi, &lc.idx_kv, avail, ih, id, cfg.index_topk, off, &mut sel);
                } else {
                    for c_i in 0..avail {
                        sel.push(off + c_i);
                    }
                }
            } else {
                for c_i in 0..avail {
                    sel.push(off + c_i);
                }
            }
        }
        let mut kv_cat = lc.win_kv.clone();
        kv_cat.extend_from_slice(&lc.compress_kv[..avail * hd]);
        (kv_cat, vec![sel])
    };

    let total_kv = kv_all.len() / hd;
    let (sidx, slen, max_k) = pack_v4_sparse_indices(&sels);
    let attn_scale = 1.0 / (hd as f32).sqrt();
    let g = cfg.o_groups;
    let hpg = nh / g;
    let g_in = hpg * hd;
    let g_rank = cfg.o_lora_rank;
    let o_in = g * g_rank;

    if all_csa_dev {
        let d_kv_all = scratch.upload_slot(be, 4, &kv_all)?;
        let d_kn = scratch.slot(be, 2, total_kv * nope * 4)?;
        let d_kp = if rd > 0 { scratch.slot(be, 3, total_kv * rd * 4)? } else { 0 };
        be.ds_rope_interleaved_split(d_kv_all, 0, d_kn, d_kp, total_kv, 1, nope, rd, 0)?;
        let d_si = scratch.upload_slot(be, 5, &sidx)?;
        let d_sl = scratch.upload_slot(be, 6, &slen)?;
        let d_ctx = scratch.slot(be, 50, n_tok * nh * hd * 4)?;
        let d_lse = scratch.slot(be, 8, n_tok * nh * 4)?;
        be.ds_csa_attn_fwd(
            d_qn, d_qr, d_kn, d_kp, d_kv_all, d_si, d_sl, d_ctx, d_lse,
            n_tok, total_kv, 0, nh, 1, nope, rd, hd, max_k, attn_scale,
        )?;
        be.ds_attn_sink_rope_bwd(d_ctx, d_lse, layer.d_attn_sink, d_inv_freq, n_tok, nh, nope, rd, start_pos)?;
        let d_o_lat = scratch.slot(be, 56, n_tok * o_in * 4)?;
        let bf16_sc = scratch.ensure_bf16(be, n_tok * g_in.max(g_rank) * 2)?;
        if n_tok == 1 || g == 1 {
            for grp in 0..g {
                layer.o_a_proj[grp].forward_dev(
                    be,
                    bf16_sc,
                    d_ctx + (grp * g_in * 4) as u64,
                    d_o_lat + (grp * g_rank * 4) as u64,
                    n_tok,
                )?;
            }
        } else {
            let d_x_grp = scratch.slot(be, 51, n_tok * g_in * 4)?;
            let d_y_grp = scratch.slot(be, 57, n_tok * g_rank * 4)?;
            for grp in 0..g {
                be.ds_copy_2d(d_ctx + (grp * g_in * 4) as u64, d_x_grp, n_tok, g_in, nh * hd, g_in)?;
                layer.o_a_proj[grp].forward_dev(be, bf16_sc, d_x_grp, d_y_grp, n_tok)?;
                be.ds_copy_2d(d_y_grp, d_o_lat + (grp * g_rank * 4) as u64, n_tok, g_rank, g_rank, o_in)?;
            }
        }
        let d_attn_out = if d_out_dst != 0 { d_out_dst } else { scratch.slot(be, 58, n_tok * h * 4)? };
        layer.o_b_proj.forward_lora_dev(be, scratch, d_o_lat, d_attn_out, n_tok, lora.and_then(|l| l.o_b.as_ref()), lscale)?;
        return if d_out_dst != 0 { Ok(Vec::new()) } else { download(be, d_attn_out, n_tok * h) };
    }

    let (mut ctx, _lse) = v4_csa_attn_be_fwd(
        be, scratch, &q_rot_host, &kv_all, &layer.attn_sink, &sidx, &slen, max_k, n_tok, total_kv, nh, hd, rd, attn_scale,
    )?;
    for t in 0..n_tok {
        rope_cs(rope_inv_freq, start_pos + t, &mut cos, &mut sin);
        for head in 0..nh {
            rope_apply_interleaved_bwd(&mut ctx[(t * nh + head) * hd + nope..(t * nh + head + 1) * hd], &cos, &sin);
        }
    }
    let mut o_lat = vec![0.0f32; n_tok * o_in];
    for grp in 0..g {
        let mut x_grp = vec![0.0f32; n_tok * g_in];
        for t in 0..n_tok {
            x_grp[t * g_in..(t + 1) * g_in]
                .copy_from_slice(&ctx[t * nh * hd + grp * g_in..t * nh * hd + (grp + 1) * g_in]);
        }
        let y_grp = layer.o_a_proj[grp].forward(be, scratch, &x_grp, n_tok)?;
        for t in 0..n_tok {
            o_lat[t * o_in + grp * g_rank..t * o_in + (grp + 1) * g_rank]
                .copy_from_slice(&y_grp[t * g_rank..(t + 1) * g_rank]);
        }
    }
    layer.o_b_proj.forward_lora(be, scratch, &o_lat, n_tok, lora.and_then(|l| l.o_b.as_ref()), lscale)
}

#[allow(clippy::type_complexity)]
fn v4_moe_forward<B: Backend>(
    be: &B,
    scratch: &mut DevScratch,
    cfg: &DeepSeekV4Config,
    layer: &DevV4Layer,
    x: &[f32],
    tokens: &[u32],
    n_tok: usize,
) -> BResult<(Vec<f32>, Vec<usize>, Vec<f32>, Vec<f32>, Vec<f32>)> {
    v4_moe_forward_inner(be, scratch, cfg, layer, x, 0, 0, tokens, n_tok)
}

#[allow(clippy::type_complexity, clippy::too_many_arguments)]
fn v4_moe_forward_inner<B: Backend>(
    be: &B,
    scratch: &mut DevScratch,
    cfg: &DeepSeekV4Config,
    layer: &DevV4Layer,
    x: &[f32],
    d_x_in: DPtr,
    d_out_dst: DPtr,
    tokens: &[u32],
    n_tok: usize,
) -> BResult<(Vec<f32>, Vec<usize>, Vec<f32>, Vec<f32>, Vec<f32>)> {
    if n_tok == 0 {
        return Ok((Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new()));
    }
    let h = cfg.hidden_size;
    let e = cfg.n_routed_experts;
    let k = cfg.num_experts_per_tok;
    let all_dev = !layer.experts.is_empty()
        && layer.experts[0].is_device()
        && layer.shared_experts.as_ref().is_none_or(|s| s.is_device());
    let d_x_pre = if d_x_in != 0 {
        d_x_in
    } else if all_dev && layer.gate_weight.is_device() {
        scratch.upload_slot(be, 30, &x[..n_tok * h])?
    } else {
        0
    };
    let raw_logits = if d_x_pre != 0 && layer.gate_weight.is_device() {
        let d_logits = scratch.slot(be, 33, n_tok * e * 4)?;
        let bf16_sc = scratch.ensure_bf16(be, n_tok * h.max(e) * 2)?;
        layer.gate_weight.forward_dev(be, bf16_sc, d_x_pre, d_logits, n_tok)?;
        download(be, d_logits, n_tok * e)?
    } else if x.is_empty() && d_x_pre != 0 {
        let xh: Vec<f32> = download(be, d_x_pre, n_tok * h)?;
        layer.gate_weight.forward(be, scratch, &xh, n_tok)?
    } else {
        layer.gate_weight.forward(be, scratch, x, n_tok)?
    };

    // Route on CPU (no per-layer cudaMalloc or 6.2 MB tid2eid H2D upload); e=256 takes <1 us/tok.
    let mut scores = vec![0.0f32; n_tok * e];
    for t in 0..n_tok {
        let lr = &raw_logits[t * e..(t + 1) * e];
        let sr = &mut scores[t * e..(t + 1) * e];
        match cfg.scoring_func {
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
        if let Some(ref tbl) = layer.tid2eid {
            let tid = tokens[t] as usize;
            for j in 0..k {
                let eid = (tbl[tid * k + j].rem_euclid(e as i64)) as usize;
                indices[t * k + j] = eid;
                weights[t * k + j] = sr[eid];
            }
        } else {
            let mut cands: Vec<(usize, f32)> = (0..e)
                .map(|i| (i, sr[i] + layer.e_score_correction_bias[i]))
                .collect();
            cands.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(Ordering::Equal).then(a.0.cmp(&b.0)));
            for j in 0..k {
                let eid = cands[j].0;
                indices[t * k + j] = eid;
                weights[t * k + j] = sr[eid];
            }
        }
        if cfg.norm_topk_prob && k > 1 {
            let sum: f32 = weights[t * k..(t + 1) * k].iter().sum();
            let denom = sum + 1e-20;
            for j in 0..k {
                weights[t * k + j] = (weights[t * k + j] / denom) * cfg.routed_scaling_factor;
            }
        } else {
            for j in 0..k {
                weights[t * k + j] *= cfg.routed_scaling_factor;
            }
        }
    }

    if n_tok == 1 && all_dev {
        let max_im = layer
            .shared_experts
            .as_ref()
            .map_or(0, |s| s.gate_proj.out_dim)
            .max(layer.experts[0].gate_proj.out_dim);
        let d_x = if d_x_pre != 0 { d_x_pre } else { scratch.upload_slot(be, 30, &x[..h])? };
        let d_g = scratch.slot(be, 31, max_im * 4)?;
        let d_u = scratch.slot(be, 32, max_im * 4)?;
        let d_y = scratch.slot(be, 33, h * 4)?;
        let d_out = if d_out_dst != 0 { d_out_dst } else { scratch.slot(be, 34, h * 4)? };
        let bf16_sc = scratch.ensure_bf16(be, h.max(max_im) * 2)?;
        if let Some(ref sh) = layer.shared_experts {
            sh.forward_clamped_dev(be, bf16_sc, d_x, d_g, d_u, d_out, 1, cfg.swiglu_limit)?;
        } else {
            be.memset0(d_out, h * 4)?;
        }
        for j in 0..k {
            let eid = indices[j];
            let w = weights[j];
            layer.experts[eid].forward_clamped_dev(be, bf16_sc, d_x, d_g, d_u, d_y, 1, cfg.swiglu_limit)?;
            be.ds_axpy(d_y, d_out, h, w)?;
        }
        if d_out_dst != 0 {
            return Ok((Vec::new(), indices, weights, raw_logits, scores));
        }
        let out = download(be, d_out, h)?;
        return Ok((out, indices, weights, raw_logits, scores));
    }

    if n_tok > 1 && all_dev {
        let mut buckets: Vec<Vec<(usize, f32)>> = vec![Vec::new(); e];
        for t in 0..n_tok {
            for j in 0..k {
                buckets[indices[t * k + j]].push((t, weights[t * k + j]));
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
        let max_im = layer
            .shared_experts
            .as_ref()
            .map_or(0, |s| s.gate_proj.out_dim)
            .max(layer.experts[0].gate_proj.out_dim);
        let d_x = if d_x_pre != 0 { d_x_pre } else { scratch.upload_slot(be, 30, &x[..n_tok * h])? };
        let d_out = if d_out_dst != 0 { d_out_dst } else { scratch.slot(be, 34, n_tok * h * 4)? };
        let d_g = scratch.slot(be, 31, n_tok.max(max_m_b) * max_im * 4)?;
        let d_u = scratch.slot(be, 32, n_tok.max(max_m_b) * max_im * 4)?;
        let bf16_sc = scratch.ensure_bf16(be, n_tok.max(max_m_b) * h.max(max_im) * 2)?;
        if let Some(ref sh) = layer.shared_experts {
            sh.forward_clamped_dev(be, bf16_sc, d_x, d_g, d_u, d_out, n_tok, cfg.swiglu_limit)?;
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
                layer.experts[eid].forward_clamped_dev(
                    be, bf16_sc, d_x_pack + off, d_g, d_u, d_y_pack + off, m_b, cfg.swiglu_limit,
                )?;
            }
            be.ds_scatter_add_rows(d_y_pack, d_tok_idx, d_tok_w, d_out, total_routed, h)?;
        }
        if d_out_dst != 0 {
            return Ok((Vec::new(), indices, weights, raw_logits, scores));
        }
        let out = download(be, d_out, n_tok * h)?;
        return Ok((out, indices, weights, raw_logits, scores));
    }

    let mut out = if let Some(ref sh) = layer.shared_experts {
        sh.forward_clamped(be, scratch, x, n_tok, cfg.swiglu_limit)?
    } else {
        vec![0.0f32; n_tok * h]
    };
    if n_tok == 1 {
        let xt = &x[..h];
        for j in 0..k {
            let eid = indices[j];
            let w = weights[j];
            let y = layer.experts[eid].forward_clamped(be, scratch, xt, 1, cfg.swiglu_limit)?;
            for d in 0..h {
                out[d] += w * y[d];
            }
        }
    } else {
        let mut buckets: Vec<Vec<(usize, f32)>> = vec![Vec::new(); e];
        for t in 0..n_tok {
            for j in 0..k {
                buckets[indices[t * k + j]].push((t, weights[t * k + j]));
            }
        }
        let mut x_pack = Vec::new();
        for (eid, items) in buckets.iter().enumerate() {
            if items.is_empty() {
                continue;
            }
            let m_b = items.len();
            x_pack.clear();
            x_pack.reserve(m_b * h);
            for &(t, _) in items {
                x_pack.extend_from_slice(&x[t * h..(t + 1) * h]);
            }
            let y_pack = layer.experts[eid].forward_clamped(be, scratch, &x_pack, m_b, cfg.swiglu_limit)?;
            for (bi, &(t, w)) in items.iter().enumerate() {
                let yr = &y_pack[bi * h..(bi + 1) * h];
                let or = &mut out[t * h..(t + 1) * h];
                for d in 0..h {
                    or[d] += w * yr[d];
                }
            }
        }
    }
    Ok((out, indices, weights, raw_logits, scores))
}

#[allow(clippy::too_many_arguments)]
fn v4_run_layers_infer<B: Backend>(
    be: &B,
    scratch: &mut DevScratch,
    cfg: &DeepSeekV4Config,
    rope_inv_freqs: &[Vec<f32>],
    layers: &[DevV4Layer],
    range_start: usize,
    mut streams: Vec<f32>,
    tokens: &[u32],
    n_tok: usize,
    lora: Option<&[CsaLoraLayer]>,
    lscale: f32,
    mut cache: Option<&mut CsaKvCache>,
) -> BResult<Vec<f32>> {
    if n_tok == 0 || layers.is_empty() {
        return Ok(streams);
    }
    if layers.iter().all(|l| l.is_full_dev()) {
        let h = cfg.hidden_size;
        let m = cfg.hc_mult;
        let hc_dim = m * h;
        let pdim = HyperConnection::param_dim(m);
        let mut d_cur = scratch.upload_slot(be, 70, &streams[..n_tok * hc_dim])?;
        let mut d_nxt = scratch.slot(be, 71, n_tok * hc_dim * 4)?;
        let d_sub_in = scratch.slot(be, 72, n_tok * h * 4)?;
        let d_x_norm = scratch.slot(be, 52, n_tok * h * 4)?;
        let d_sub_out = scratch.slot(be, 58, n_tok * h * 4)?;
        let d_proj = scratch.slot(be, 73, n_tok * pdim * 4)?;
        for (local_i, layer) in layers.iter().enumerate() {
            let global_li = range_start + local_i;
            let lora_l = lora.map(|v| &v[local_i]);

            // Attention mHC + RMSNorm + CSA
            let d_ones_hc = scratch.ones(be, hc_dim)?;
            be.rmsnorm_fwd(d_cur, d_ones_hc, d_nxt, n_tok, hc_dim, layer.attn_hc.norm_eps)?;
            let bf16_sc = scratch.ensure_bf16(be, n_tok * hc_dim.max(pdim) * 2)?;
            layer.attn_hc_fn.forward_dev(be, bf16_sc, d_nxt, d_proj, n_tok)?;
            let proj: Vec<f32> = download(be, d_proj, n_tok * pdim)?;
            let (h_pre, h_post, h_res) = layer.attn_hc.compute_gates(&proj, n_tok);
            let d_h_pre = scratch.upload_slot(be, 74, &h_pre)?;
            let d_h_post = scratch.upload_slot(be, 75, &h_post)?;
            let d_h_res = scratch.upload_slot(be, 76, &h_res)?;
            be.ds_mhc_mix(d_cur, d_h_pre, 0, 0, 0, d_sub_in, 0, n_tok, m, h)?;
            be.rmsnorm_fwd(d_sub_in, layer.d_input_ln, d_x_norm, n_tok, h, cfg.rms_norm_eps)?;
            v4_csa_forward_infer_inner(
                be, scratch, cfg, &rope_inv_freqs[global_li], layer, global_li,
                &[], d_x_norm, d_sub_out, n_tok, lora_l, lscale, cache.as_deref_mut(),
            )?;
            be.ds_mhc_mix(d_cur, 0, d_h_post, d_h_res, d_sub_out, 0, d_nxt, n_tok, m, h)?;
            std::mem::swap(&mut d_cur, &mut d_nxt);

            // FFN mHC + RMSNorm + MoE
            let d_ones_hc = scratch.ones(be, hc_dim)?;
            be.rmsnorm_fwd(d_cur, d_ones_hc, d_nxt, n_tok, hc_dim, layer.ffn_hc.norm_eps)?;
            let bf16_sc = scratch.ensure_bf16(be, n_tok * hc_dim.max(pdim) * 2)?;
            layer.ffn_hc_fn.forward_dev(be, bf16_sc, d_nxt, d_proj, n_tok)?;
            let proj: Vec<f32> = download(be, d_proj, n_tok * pdim)?;
            let (h_pre, h_post, h_res) = layer.ffn_hc.compute_gates(&proj, n_tok);
            let d_h_pre = scratch.upload_slot(be, 74, &h_pre)?;
            let d_h_post = scratch.upload_slot(be, 75, &h_post)?;
            let d_h_res = scratch.upload_slot(be, 76, &h_res)?;
            be.ds_mhc_mix(d_cur, d_h_pre, 0, 0, 0, d_sub_in, 0, n_tok, m, h)?;
            be.rmsnorm_fwd(d_sub_in, layer.d_post_ln, d_x_norm, n_tok, h, cfg.rms_norm_eps)?;
            v4_moe_forward_inner(be, scratch, cfg, layer, &[], d_x_norm, d_sub_out, tokens, n_tok)?;
            be.ds_mhc_mix(d_cur, 0, d_h_post, d_h_res, d_sub_out, 0, d_nxt, n_tok, m, h)?;
            std::mem::swap(&mut d_cur, &mut d_nxt);
        }
        return download(be, d_cur, n_tok * hc_dim);
    }
    for (local_i, layer) in layers.iter().enumerate() {
        let global_li = range_start + local_i;
        streams = v4_layer_forward_infer(
            be, scratch, cfg, &rope_inv_freqs[global_li], layer, global_li,
            streams, tokens, n_tok, lora.map(|v| &v[local_i]), lscale, cache.as_deref_mut(),
        )?;
    }
    Ok(streams)
}

#[allow(clippy::too_many_arguments)]
fn v4_layer_forward_infer<B: Backend>(
    be: &B,
    scratch: &mut DevScratch,
    cfg: &DeepSeekV4Config,
    rope_inv_freq: &[f32],
    layer: &DevV4Layer,
    global_li: usize,
    streams: Vec<f32>,
    tokens: &[u32],
    n_tok: usize,
    lora: Option<&CsaLoraLayer>,
    lscale: f32,
    cache: Option<&mut CsaKvCache>,
) -> BResult<Vec<f32>> {
    let h = cfg.hidden_size;
    let mut x_norm = vec![0.0f32; n_tok * h];
    let mut inv = vec![0.0f32; n_tok];

    let (attn_in, _, h_post1, h_res1) = layer.attn_hc.pre_forward(&streams, n_tok);
    rmsnorm_rows(&attn_in, &layer.input_layernorm, n_tok, h, cfg.rms_norm_eps, &mut x_norm, &mut inv);
    let attn_out = v4_csa_forward_infer(be, scratch, cfg, rope_inv_freq, layer, global_li, &x_norm, n_tok, lora, lscale, cache)?;
    let streams = layer.attn_hc.post_forward(&streams, &attn_out, &h_post1, &h_res1, n_tok);

    let (ffn_in, _, h_post2, h_res2) = layer.ffn_hc.pre_forward(&streams, n_tok);
    rmsnorm_rows(&ffn_in, &layer.post_attention_layernorm, n_tok, h, cfg.rms_norm_eps, &mut x_norm, &mut inv);
    let (ffn_out, _, _, _, _) = v4_moe_forward(be, scratch, cfg, layer, &x_norm, tokens, n_tok)?;
    Ok(layer.ffn_hc.post_forward(&streams, &ffn_out, &h_post2, &h_res2, n_tok))
}

struct V4Saved {
    attn_hc: HcSaved,
    attn_in: Vec<f32>,
    inv1: Vec<f32>,
    x_norm1: Vec<f32>,
    q_lat: Vec<f32>,
    q_lat_inv: Vec<f32>,
    q_lat_norm: Vec<f32>,
    q_raw: Vec<f32>,
    q_head_inv: Vec<f32>,
    q_rot: Vec<f32>,
    kv_raw: Vec<f32>,
    kv_inv: Vec<f32>,
    kv_all: Vec<f32>,
    n_comp: usize,
    comp_saved: Option<V4CompressorSaved>,
    sparse_idx: Vec<i32>,
    sparse_len: Vec<i32>,
    max_k: usize,
    ctx_sink: Vec<f32>,
    lse_sink: Vec<f32>,
    o_lat: Vec<f32>,
    ffn_hc: HcSaved,
    ffn_in: Vec<f32>,
    inv2: Vec<f32>,
    x_norm2: Vec<f32>,
    indices: Vec<usize>,
    weights: Vec<f32>,
    raw_logits: Vec<f32>,
    scores: Vec<f32>,
    lora_tmp_qa: Vec<f32>,
    lora_tmp_qb: Vec<f32>,
    lora_tmp_kva: Vec<f32>,
    lora_tmp_ob: Vec<f32>,
}

struct V4TrainSaved {
    hc_head: HcHeadSaved,
    layers: Vec<V4Saved>,
}

struct V4PipeSaved {
    hc_head: HcHeadSaved,
    stages: Vec<Vec<V4Saved>>,
}

#[inline]
fn v4_logaddexp_f32(a: f32, b: f32) -> f32 {
    if a == f32::NEG_INFINITY {
        return b;
    }
    if b == f32::NEG_INFINITY {
        return a;
    }
    let m = a.max(b);
    m + ((a - m).exp() + (b - m).exp()).ln()
}

#[allow(clippy::too_many_arguments)]
fn v4_hc_backward_dev<B: Backend>(
    be: &B,
    scratch: &mut DevScratch,
    hc: &HyperConnection,
    fn_dev: &DevLinear,
    saved: &HcSaved,
    d_streams_in: DPtr,
    d_y: DPtr,
    d_dstreams_out: DPtr,
    d_dsub_in: DPtr,
    d_dstreams_in: DPtr,
    n_tok: usize,
) -> BResult {
    let m = hc.hc_mult;
    let h = hc.hidden_size;
    let hc_dim = m * h;
    let pdim = HyperConnection::param_dim(m);
    let d_h_pre = scratch.upload_slot(be, 74, &saved.h_pre)?;
    let d_h_res = scratch.upload_slot(be, 76, &saved.h_res)?;
    let d_dh_pre = scratch.slot(be, 77, n_tok * m * 4)?;
    let d_dh_post = scratch.slot(be, 78, n_tok * m * 4)?;
    let d_dh_res = scratch.slot(be, 79, n_tok * m * m * 4)?;
    be.ds_mhc_bwd_mix(
        d_streams_in, d_y, d_dstreams_out, d_dsub_in, d_h_pre, d_h_res, d_dstreams_in,
        d_dh_pre, d_dh_post, d_dh_res, n_tok, m, h,
    )?;
    let dh_pre: Vec<f32> = download(be, d_dh_pre, n_tok * m)?;
    let dh_post: Vec<f32> = download(be, d_dh_post, n_tok * m)?;
    let dh_res: Vec<f32> = download(be, d_dh_res, n_tok * m * m)?;
    let dproj = hc.compute_dproj(saved, &dh_pre, &dh_post, &dh_res, n_tok);
    let d_dproj = scratch.upload_slot(be, 73, &dproj)?;
    let d_dnorm_x = scratch.slot(be, 95, n_tok * hc_dim * 4)?;
    let bf16_sc = scratch.ensure_bf16(be, n_tok * hc_dim.max(pdim) * 2)?;
    fn_dev.backward_dx_dev(be, bf16_sc, d_dproj, d_dnorm_x, n_tok, false)?;
    let d_ones_hc = scratch.ones(be, hc_dim)?;
    be.rmsnorm_bwd(d_streams_in, d_ones_hc, d_dnorm_x, d_dstreams_in, n_tok, hc_dim, hc.norm_eps, true)
}

#[allow(clippy::too_many_arguments)]
fn v4_layer_forward_train_dev<B: Backend>(
    be: &B,
    scratch: &mut DevScratch,
    cfg: &DeepSeekV4Config,
    rope_inv_freq: &[f32],
    layer: &DevV4Layer,
    d_cur: DPtr,
    d_nxt: DPtr,
    streams_in_host: Vec<f32>,
    tokens: &[u32],
    n_tok: usize,
    lora: Option<&CsaLoraLayer>,
    lscale: f32,
) -> BResult<V4Saved> {
    let h = cfg.hidden_size;
    let m = cfg.hc_mult;
    let hc_dim = m * h;
    let pdim = HyperConnection::param_dim(m);
    let nh = cfg.num_attention_heads;
    let hd = cfg.head_dim;
    let rd = cfg.qk_rope_head_dim;
    let nope = hd - rd;
    let qr = cfg.q_lora_rank;
    let win = cfg.sliding_window;
    let cr = layer.compress_ratio;
    let attn_scale = 1.0 / (hd as f32).sqrt();
    let g = cfg.o_groups;
    let hpg = nh / g;
    let g_in = hpg * hd;
    let g_rank = cfg.o_lora_rank;
    let o_in = g * g_rank;

    let d_mid = scratch.slot(be, 96, n_tok * hc_dim * 4)?;
    let d_sub_in = scratch.slot(be, 72, n_tok * h * 4)?;
    let d_x_norm = scratch.slot(be, 52, n_tok * h * 4)?;
    let d_sub_out = scratch.slot(be, 58, n_tok * h * 4)?;
    let d_proj = scratch.slot(be, 73, n_tok * pdim * 4)?;
    let d_inv_freq = if rd > 0 { scratch.upload_slot(be, 59, &rope_inv_freq[..rd / 2])? } else { 0 };

    // 1. Attention mHC pre + RMSNorm
    let d_ones_hc = scratch.ones(be, hc_dim)?;
    be.rmsnorm_fwd(d_cur, d_ones_hc, d_nxt, n_tok, hc_dim, layer.attn_hc.norm_eps)?;
    let bf16_sc = scratch.ensure_bf16(be, n_tok * hc_dim.max(pdim) * 2)?;
    layer.attn_hc_fn.forward_dev(be, bf16_sc, d_nxt, d_proj, n_tok)?;
    let proj1: Vec<f32> = download(be, d_proj, n_tok * pdim)?;
    let (h_pre1, h_post1, h_res1, tr1) = layer.attn_hc.compute_gates_with_trace(&proj1, n_tok);
    let d_h_pre1 = scratch.upload_slot(be, 74, &h_pre1)?;
    let d_h_post1 = scratch.upload_slot(be, 75, &h_post1)?;
    let d_h_res1 = scratch.upload_slot(be, 76, &h_res1)?;
    be.ds_mhc_mix(d_cur, d_h_pre1, 0, 0, 0, d_sub_in, 0, n_tok, m, h)?;
    be.rmsnorm_fwd(d_sub_in, layer.d_input_ln, d_x_norm, n_tok, h, cfg.rms_norm_eps)?;

    // 2. Q / KV projections + RMSNorm + RoPE on GPU
    let d_q_lat = scratch.slot(be, 53, n_tok * qr * 4)?;
    let d_q_lat_norm = scratch.slot(be, 54, n_tok * qr * 4)?;
    let lora_tmp_qa = layer.q_a_proj.forward_lora_dev_tmp(be, scratch, d_x_norm, d_q_lat, n_tok, lora.and_then(|l| l.q_a.as_ref()), lscale)?;
    let q_lat: Vec<f32> = download(be, d_q_lat, n_tok * qr)?;
    be.rmsnorm_fwd(d_q_lat, layer.d_q_a_norm, d_q_lat_norm, n_tok, qr, cfg.rms_norm_eps)?;

    let d_q_raw = scratch.slot(be, 50, n_tok * nh * hd * 4)?;
    let d_q_norm = scratch.slot(be, 51, n_tok * nh * hd * 4)?;
    let lora_tmp_qb = layer.q_b_proj.forward_lora_dev_tmp(be, scratch, d_q_lat_norm, d_q_raw, n_tok, lora.and_then(|l| l.q_b.as_ref()), lscale)?;
    let d_ones_hd = scratch.ones(be, hd)?;
    be.rmsnorm_fwd(d_q_raw, d_ones_hd, d_q_norm, n_tok * nh, hd, cfg.rms_norm_eps)?;
    let d_qn = scratch.slot(be, 0, n_tok * nh * nope * 4)?;
    let d_qr = if rd > 0 { scratch.slot(be, 1, n_tok * nh * rd * 4)? } else { 0 };
    be.ds_rope_interleaved_split(d_q_norm, d_inv_freq, d_qn, d_qr, n_tok, nh, nope, rd, 0)?;

    let d_kv_raw = scratch.slot(be, 55, n_tok * hd * 4)?;
    let d_kv_norm = scratch.slot(be, 57, n_tok * hd * 4)?;
    let lora_tmp_kva = layer.kv_a_proj.forward_lora_dev_tmp(be, scratch, d_x_norm, d_kv_raw, n_tok, lora.and_then(|l| l.kv_a.as_ref()), lscale)?;
    let kv_raw: Vec<f32> = download(be, d_kv_raw, n_tok * hd)?;
    be.rmsnorm_fwd(d_kv_raw, layer.d_kv_a_norm, d_kv_norm, n_tok, hd, cfg.rms_norm_eps)?;
    be.ds_rope_interleaved_merge(0, 0, d_inv_freq, d_kv_norm, n_tok, 1, nope, rd, 0, false, false)?;
    let kv_new: Vec<f32> = download(be, d_kv_norm, n_tok * hd)?;

    // 3. Compressor + Lightning Indexer
    let (kv_comp, n_comp, comp_saved) = if let Some(ref comp) = layer.compressor {
        let xh = if comp.wkv.is_device() && comp.wgate.is_device() { Vec::new() } else { download(be, d_x_norm, n_tok * h)? };
        comp.forward_prefill_dev(be, scratch, d_x_norm, &xh, n_tok, rope_inv_freq, false, None, true)?
    } else {
        (Vec::new(), 0, None)
    };
    let (q_idx, w_idx, gpu_scores, k_idx_all) = if let (Some(wq), Some(wp), Some(icomp)) =
        (&layer.idx_wq, &layer.idx_weights, &layer.idx_compressor)
    {
        let ih = cfg.index_n_heads;
        let id = cfg.index_head_dim;
        if cfg.index_topk > 0 && n_comp > cfg.index_topk {
            let xh = if icomp.wkv.is_device() && icomp.wgate.is_device() { Vec::new() } else { download(be, d_x_norm, n_tok * h)? };
            let (ki, n_ic, _) = icomp.forward_prefill_dev(be, scratch, d_x_norm, &xh, n_tok, rope_inv_freq, false, None, false)?;
            let wscale = (id as f32).sqrt().recip() * (ih as f32).sqrt().recip();
            let t_start = (cfg.index_topk + 1).saturating_mul(cr).saturating_sub(1).min(n_tok);
            let n_active = n_tok - t_start;
            if wq.is_device() && wp.is_device() && id.is_power_of_two() && id <= 1024 && n_active > 0 {
                let d_qi = scratch.slot(be, 51, n_active * ih * id * 4)?;
                let bf16_i = scratch.ensure_bf16(be, n_active * qr.max(ih * id).max(h) * 2)?;
                wq.forward_dev(be, bf16_i, d_q_lat_norm + (t_start * qr * 4) as u64, d_qi, n_active)?;
                be.ds_indexer_q_prep(d_qi, d_inv_freq, n_active, ih, id, rd, t_start, false)?;
                let d_wi = scratch.slot(be, 57, n_active * ih * 4)?;
                wp.forward_dev(be, bf16_i, d_x_norm + (t_start * h * 4) as u64, d_wi, n_active)?;
                let d_ki = scratch.upload_slot(be, 43, &ki[..n_ic * id])?;
                let d_sc = scratch.slot(be, 44, n_active * n_ic * 4)?;
                be.ds_indexer_scores(d_qi, d_wi, d_ki, d_sc, t_start, n_tok, cr, ih, id, n_ic, wscale)?;
                let sc: Vec<f32> = download(be, d_sc, n_active * n_ic)?;
                (None, None, Some((sc, t_start, n_ic)), ki)
            } else {
                let qln: Vec<f32> = download(be, d_q_lat_norm, n_tok * qr)?;
                let mut qi = wq.forward(be, scratch, &qln, n_tok)?;
                let (mut cos, mut sin) = (vec![0.0f32; rd / 2], vec![0.0f32; rd / 2]);
                for t in 0..n_tok {
                    rope_cs(rope_inv_freq, t, &mut cos, &mut sin);
                    for head in 0..ih {
                        let row = &mut qi[(t * ih + head) * id..(t * ih + head + 1) * id];
                        rope_apply_interleaved(&mut row[id - rd..], &cos, &sin);
                        hadamard_transform(row);
                    }
                }
                let xh = if xh.is_empty() { download(be, d_x_norm, n_tok * h)? } else { xh };
                let mut wi = wp.forward(be, scratch, &xh, n_tok)?;
                for v in &mut wi {
                    *v *= wscale;
                }
                (Some(qi), Some(wi), None, ki)
            }
        } else {
            (None, None, None, Vec::new())
        }
    } else {
        (None, None, None, Vec::new())
    };
    let off = n_tok;
    let mut kv_all = kv_new;
    kv_all.extend_from_slice(&kv_comp);
    let has_idx = gpu_scores.is_some() || (q_idx.is_some() && w_idx.is_some());
    let mut sels = Vec::with_capacity(n_tok);
    for t in 0..n_tok {
        let mut sel = Vec::new();
        v4_build_window_indices(win, t, false, &mut sel);
        if cr > 0 && !has_idx {
            let avail = (t + 1) / cr;
            sel.extend(off..off + avail);
        }
        sels.push(sel);
    }
    if cr > 0 {
        if let Some((ref sc, t_start, max_comp)) = gpu_scores {
            v4_select_indexer_topk_from_scores(sc, t_start, cr, max_comp, cfg.index_topk, off, &mut sels);
        } else if let (Some(qi), Some(wi)) = (&q_idx, &w_idx) {
            v4_select_indexer_topk_prefill(qi, wi, &k_idx_all, cr, cfg.index_n_heads, cfg.index_head_dim, cfg.index_topk, off, &mut sels);
        }
    }
    let (sparse_idx, sparse_len, max_k) = pack_v4_sparse_indices(&sels);
    let total_kv = n_tok + n_comp;

    // 4. CSA attention + sink + inv RoPE + O proj on GPU
    let d_kv_all = scratch.upload_slot(be, 4, &kv_all)?;
    let d_kn = scratch.slot(be, 2, total_kv * nope * 4)?;
    let d_kp = if rd > 0 { scratch.slot(be, 3, total_kv * rd * 4)? } else { 0 };
    be.ds_rope_interleaved_split(d_kv_all, 0, d_kn, d_kp, total_kv, 1, nope, rd, 0)?;
    let d_si = scratch.upload_slot(be, 5, &sparse_idx)?;
    let d_sl = scratch.upload_slot(be, 6, &sparse_len)?;
    let d_ctx = scratch.slot(be, 50, n_tok * nh * hd * 4)?;
    let d_lse = scratch.slot(be, 8, n_tok * nh * 4)?;
    be.ds_csa_attn_fwd(
        d_qn, d_qr, d_kn, d_kp, d_kv_all, d_si, d_sl, d_ctx, d_lse,
        n_tok, total_kv, 0, nh, 1, nope, rd, hd, max_k, attn_scale,
    )?;
    be.ds_attn_sink_rope_bwd(d_ctx, d_lse, layer.d_attn_sink, d_inv_freq, n_tok, nh, nope, rd, 0)?;
    let mut lse_sink: Vec<f32> = download(be, d_lse, n_tok * nh)?;
    for t in 0..n_tok {
        for head in 0..nh {
            lse_sink[t * nh + head] = v4_logaddexp_f32(lse_sink[t * nh + head], layer.attn_sink[head]);
        }
    }
    let d_o_lat = scratch.slot(be, 56, n_tok * o_in * 4)?;
    let bf16_o = scratch.ensure_bf16(be, n_tok * g_in.max(g_rank) * 2)?;
    if n_tok == 1 || g == 1 {
        for grp in 0..g {
            layer.o_a_proj[grp].forward_dev(be, bf16_o, d_ctx + (grp * g_in * 4) as u64, d_o_lat + (grp * g_rank * 4) as u64, n_tok)?;
        }
    } else {
        let d_x_grp = scratch.slot(be, 51, n_tok * g_in * 4)?;
        let d_y_grp = scratch.slot(be, 57, n_tok * g_rank * 4)?;
        for grp in 0..g {
            be.ds_copy_2d(d_ctx + (grp * g_in * 4) as u64, d_x_grp, n_tok, g_in, nh * hd, g_in)?;
            layer.o_a_proj[grp].forward_dev(be, bf16_o, d_x_grp, d_y_grp, n_tok)?;
            be.ds_copy_2d(d_y_grp, d_o_lat + (grp * g_rank * 4) as u64, n_tok, g_rank, g_rank, o_in)?;
        }
    }
    let lora_tmp_ob = layer.o_b_proj.forward_lora_dev_tmp(be, scratch, d_o_lat, d_sub_out, n_tok, lora.and_then(|l| l.o_b.as_ref()), lscale)?;
    let attn_out_host: Vec<f32> = download(be, d_sub_out, n_tok * h)?;
    be.ds_mhc_mix(d_cur, 0, d_h_post1, d_h_res1, d_sub_out, 0, d_mid, n_tok, m, h)?;
    let attn_hc_saved = HcSaved::from_gpu(streams_in_host, h_pre1, h_post1, h_res1, tr1, attn_out_host);

    // 5. FFN mHC pre + RMSNorm + MoE + post on GPU
    let d_ones_hc = scratch.ones(be, hc_dim)?;
    be.rmsnorm_fwd(d_mid, d_ones_hc, d_nxt, n_tok, hc_dim, layer.ffn_hc.norm_eps)?;
    let bf16_sc = scratch.ensure_bf16(be, n_tok * hc_dim.max(pdim) * 2)?;
    layer.ffn_hc_fn.forward_dev(be, bf16_sc, d_nxt, d_proj, n_tok)?;
    let proj2: Vec<f32> = download(be, d_proj, n_tok * pdim)?;
    let (h_pre2, h_post2, h_res2, tr2) = layer.ffn_hc.compute_gates_with_trace(&proj2, n_tok);
    let d_h_pre2 = scratch.upload_slot(be, 74, &h_pre2)?;
    let d_h_post2 = scratch.upload_slot(be, 75, &h_post2)?;
    let d_h_res2 = scratch.upload_slot(be, 76, &h_res2)?;
    be.ds_mhc_mix(d_mid, d_h_pre2, 0, 0, 0, d_sub_in, 0, n_tok, m, h)?;
    be.rmsnorm_fwd(d_sub_in, layer.d_post_ln, d_x_norm, n_tok, h, cfg.rms_norm_eps)?;
    let (_, indices, weights, raw_logits, scores) = v4_moe_forward_inner(be, scratch, cfg, layer, &[], d_x_norm, d_sub_out, tokens, n_tok)?;
    let ffn_out_host: Vec<f32> = download(be, d_sub_out, n_tok * h)?;
    be.ds_mhc_mix(d_mid, 0, d_h_post2, d_h_res2, d_sub_out, 0, d_nxt, n_tok, m, h)?;
    // Leave large/cheap-to-recompute tensors empty; backward recomputes them on GPU.
    let ffn_hc_saved = HcSaved::from_gpu(Vec::new(), h_pre2, h_post2, h_res2, tr2, ffn_out_host);

    Ok(V4Saved {
        attn_hc: attn_hc_saved,
        attn_in: Vec::new(), inv1: Vec::new(), x_norm1: Vec::new(),
        q_lat, q_lat_inv: Vec::new(), q_lat_norm: Vec::new(),
        q_raw: Vec::new(), q_head_inv: Vec::new(), q_rot: Vec::new(),
        kv_raw, kv_inv: Vec::new(), kv_all, n_comp, comp_saved,
        sparse_idx, sparse_len, max_k, ctx_sink: Vec::new(), lse_sink, o_lat: Vec::new(),
        ffn_hc: ffn_hc_saved,
        ffn_in: Vec::new(), inv2: Vec::new(), x_norm2: Vec::new(),
        indices, weights, raw_logits, scores,
        lora_tmp_qa, lora_tmp_qb, lora_tmp_kva, lora_tmp_ob,
    })
}

#[allow(clippy::too_many_arguments)]
fn v4_layer_backward_train_dev<B: Backend>(
    be: &B,
    scratch: &mut DevScratch,
    cfg: &DeepSeekV4Config,
    rope_inv_freq: &[f32],
    layer: &DevV4Layer,
    s: &V4Saved,
    d_dstreams_out: DPtr,
    d_dstreams_in: DPtr,
    n_tok: usize,
    lora: Option<&CsaLoraLayer>,
    mut grad: Option<&mut CsaLoraLayer>,
    lscale: f32,
) -> BResult {
    let h = cfg.hidden_size;
    let m = cfg.hc_mult;
    let hc_dim = m * h;
    let nh = cfg.num_attention_heads;
    let hd = cfg.head_dim;
    let rd = cfg.qk_rope_head_dim;
    let nope = hd - rd;
    let qr = cfg.q_lora_rank;
    let e = cfg.n_routed_experts;
    let k = cfg.num_experts_per_tok;
    let attn_scale = 1.0 / (hd as f32).sqrt();
    let g = cfg.o_groups;
    let hpg = nh / g;
    let g_in = hpg * hd;
    let g_rank = cfg.o_lora_rank;
    let o_in = g * g_rank;
    let total_kv = n_tok + s.n_comp;

    let d_inv_freq = if rd > 0 { scratch.upload_slot(be, 59, &rope_inv_freq[..rd / 2])? } else { 0 };
    let d_st1 = scratch.upload_slot(be, 80, &s.attn_hc.streams_in)?;
    let d_attn_out = scratch.upload_slot(be, 83, &s.attn_hc.sublayer_out)?;
    let d_h_post1 = scratch.upload_slot(be, 75, &s.attn_hc.h_post)?;
    let d_h_res1 = scratch.upload_slot(be, 76, &s.attn_hc.h_res)?;
    let d_st2 = scratch.slot(be, 70, n_tok * hc_dim * 4)?;
    be.ds_mhc_mix(d_st1, 0, d_h_post1, d_h_res1, d_attn_out, 0, d_st2, n_tok, m, h)?;

    // 1. FFN / MoE backward on GPU
    let d_h_pre2 = scratch.upload_slot(be, 74, &s.ffn_hc.h_pre)?;
    let d_h_post2 = scratch.upload_slot(be, 75, &s.ffn_hc.h_post)?;
    let d_ffn_out = scratch.upload_slot(be, 71, &s.ffn_hc.sublayer_out)?;
    let d_dsub_out = scratch.slot(be, 85, n_tok * h * 4)?;
    let d_sub_in = scratch.slot(be, 72, n_tok * h * 4)?;
    let d_x_norm2 = scratch.slot(be, 52, n_tok * h * 4)?;
    be.ds_mhc_mix(d_dstreams_out, d_h_post2, 0, 0, 0, d_dsub_out, 0, n_tok, m, h)?;
    be.ds_mhc_mix(d_st2, d_h_pre2, 0, 0, 0, d_sub_in, 0, n_tok, m, h)?;
    be.rmsnorm_fwd(d_sub_in, layer.d_post_ln, d_x_norm2, n_tok, h, cfg.rms_norm_eps)?;

    let mut buckets: Vec<Vec<(usize, usize, f32)>> = vec![Vec::new(); e];
    for t in 0..n_tok {
        for j in 0..k {
            buckets[s.indices[t * k + j]].push((t, j, s.weights[t * k + j]));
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
    let max_im = layer.shared_experts.as_ref().map_or(0, |sh| sh.gate_proj.out_dim).max(layer.experts[0].gate_proj.out_dim);
    let d_dx_norm2 = scratch.slot(be, 34, n_tok * h * 4)?;
    let work_m = n_tok.max(max_m_b);
    let d_g = scratch.slot(be, 22, work_m * max_im * 4)?;
    let d_u = scratch.slot(be, 23, work_m * max_im * 4)?;
    let d_act = scratch.slot(be, 24, work_m * max_im * 4)?;
    let d_dg = scratch.slot(be, 25, work_m * max_im * 4)?;
    let d_du = scratch.slot(be, 26, work_m * max_im * 4)?;
    let bf16_sc = scratch.ensure_bf16(be, work_m * h.max(max_im) * 2)?;
    if let Some(ref sh) = layer.shared_experts {
        sh.backward_clamped_dev(be, bf16_sc, d_x_norm2, d_dsub_out, d_g, d_u, d_act, d_dg, d_du, d_dx_norm2, n_tok, cfg.swiglu_limit, false)?;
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
        be.ds_gather_rows(d_dsub_out, d_tok_idx, d_tok_w, d_sd_pack, total_routed, h)?;
        for (eid, start, m_b) in spans {
            let row_off = (start * h * 4) as u64;
            let idx_off = (start * 4) as u64;
            layer.experts[eid].forward_and_backward_clamped_dev(
                be, bf16_sc, d_x_pack + row_off, d_sd_pack + row_off,
                d_g, d_u, d_act, d_y_tmp, d_dg, d_du, d_dx_tmp, m_b, cfg.swiglu_limit,
            )?;
            be.ds_row_dot_gather(d_dsub_out, d_tok_idx + idx_off, d_y_tmp, d_dw + idx_off, m_b, h)?;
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
        let sc_row = &s.scores[t * e..(t + 1) * e];
        let lr_row = &s.raw_logits[t * e..(t + 1) * e];
        if cfg.norm_topk_prob && k > 1 {
            let sum_s: f32 = (0..k).map(|j| sc_row[s.indices[t * k + j]]).sum();
            let denom = sum_s + 1e-20;
            let dot_ws: f32 = (0..k).map(|j| dw[j] * cfg.routed_scaling_factor * (sc_row[s.indices[t * k + j]] / denom)).sum();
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
    if layer.gate_weight.is_device() {
        let d_dgate_l = scratch.upload_slot(be, 94, &dgate_l)?;
        let bf16_g = scratch.ensure_bf16(be, n_tok * h.max(e) * 2)?;
        layer.gate_weight.backward_dx_dev(be, bf16_g, d_dgate_l, d_dx_norm2, n_tok, true)?;
    } else {
        let mut dx2: Vec<f32> = download(be, d_dx_norm2, n_tok * h)?;
        layer.gate_weight.backward_dx(be, scratch, &dgate_l, n_tok, &mut dx2)?;
        upload(be, d_dx_norm2, &dx2)?;
    }
    let d_dsub_in = scratch.slot(be, 84, n_tok * h * 4)?;
    be.rmsnorm_bwd(d_sub_in, layer.d_post_ln, d_dx_norm2, d_dsub_in, n_tok, h, cfg.rms_norm_eps, false)?;
    let d_dstreams_mid = scratch.slot(be, 82, n_tok * hc_dim * 4)?;
    v4_hc_backward_dev(be, scratch, &layer.ffn_hc, &layer.ffn_hc_fn, &s.ffn_hc, d_st2, d_ffn_out, d_dstreams_out, d_dsub_in, d_dstreams_mid, n_tok)?;

    // 2. Recompute CSA activations on GPU (avoids saving/transferring multi-GB q_raw/q_rot/ctx_sink/o_lat)
    let d_h_pre1 = scratch.upload_slot(be, 74, &s.attn_hc.h_pre)?;
    let d_h_post1 = scratch.upload_slot(be, 75, &s.attn_hc.h_post)?;
    be.ds_mhc_mix(d_dstreams_mid, d_h_post1, 0, 0, 0, d_dsub_out, 0, n_tok, m, h)?;
    be.ds_mhc_mix(d_st1, d_h_pre1, 0, 0, 0, d_sub_in, 0, n_tok, m, h)?;
    let d_x_norm1 = scratch.slot(be, 86, n_tok * h * 4)?;
    be.rmsnorm_fwd(d_sub_in, layer.d_input_ln, d_x_norm1, n_tok, h, cfg.rms_norm_eps)?;
    let d_q_lat = scratch.upload_slot(be, 87, &s.q_lat)?;
    let d_q_lat_norm = scratch.slot(be, 88, n_tok * qr * 4)?;
    be.rmsnorm_fwd(d_q_lat, layer.d_q_a_norm, d_q_lat_norm, n_tok, qr, cfg.rms_norm_eps)?;
    let d_q_raw = scratch.slot(be, 89, n_tok * nh * hd * 4)?;
    layer.q_b_proj.forward_lora_dev(be, scratch, d_q_lat_norm, d_q_raw, n_tok, lora.and_then(|l| l.q_b.as_ref()), lscale)?;
    let d_q_norm = scratch.slot(be, 51, n_tok * nh * hd * 4)?;
    let d_ones_hd = scratch.ones(be, hd)?;
    be.rmsnorm_fwd(d_q_raw, d_ones_hd, d_q_norm, n_tok * nh, hd, cfg.rms_norm_eps)?;
    let d_qn = scratch.slot(be, 0, n_tok * nh * nope * 4)?;
    let d_qr = if rd > 0 { scratch.slot(be, 1, n_tok * nh * rd * 4)? } else { 0 };
    be.ds_rope_interleaved_split(d_q_norm, d_inv_freq, d_qn, d_qr, n_tok, nh, nope, rd, 0)?;

    let d_kv_all = scratch.upload_slot(be, 4, &s.kv_all)?;
    let d_kn = scratch.slot(be, 2, total_kv * nope * 4)?;
    let d_kp = if rd > 0 { scratch.slot(be, 3, total_kv * rd * 4)? } else { 0 };
    be.ds_rope_interleaved_split(d_kv_all, 0, d_kn, d_kp, total_kv, 1, nope, rd, 0)?;
    let d_si = scratch.upload_slot(be, 8, &s.sparse_idx)?;
    let d_sl = scratch.upload_slot(be, 9, &s.sparse_len)?;
    let d_ctx_sink = scratch.slot(be, 15, n_tok * nh * hd * 4)?;
    let d_lse_raw = scratch.slot(be, 5, n_tok * nh * 4)?;
    be.ds_csa_attn_fwd(
        d_qn, d_qr, d_kn, d_kp, d_kv_all, d_si, d_sl, d_ctx_sink, d_lse_raw,
        n_tok, total_kv, 0, nh, 1, nope, rd, hd, s.max_k, attn_scale,
    )?;
    be.ds_attn_sink_rope_bwd(d_ctx_sink, d_lse_raw, layer.d_attn_sink, 0, n_tok, nh, nope, rd, 0)?;
    let d_ctx = scratch.slot(be, 50, n_tok * nh * hd * 4)?;
    be.ds_copy_2d(d_ctx_sink, d_ctx, n_tok * nh, hd, hd, hd)?;
    be.ds_rope_interleaved_merge(0, 0, d_inv_freq, d_ctx, n_tok, nh, nope, rd, 0, true, false)?;
    let d_o_lat = scratch.slot(be, 93, n_tok * o_in * 4)?;
    let bf16_o = scratch.ensure_bf16(be, n_tok * g_in.max(g_rank) * 2)?;
    if n_tok == 1 || g == 1 {
        for grp in 0..g {
            layer.o_a_proj[grp].forward_dev(be, bf16_o, d_ctx + (grp * g_in * 4) as u64, d_o_lat + (grp * g_rank * 4) as u64, n_tok)?;
        }
    } else {
        let d_x_grp = scratch.slot(be, 51, n_tok * g_in * 4)?;
        let d_y_grp = scratch.slot(be, 57, n_tok * g_rank * 4)?;
        for grp in 0..g {
            be.ds_copy_2d(d_ctx + (grp * g_in * 4) as u64, d_x_grp, n_tok, g_in, nh * hd, g_in)?;
            layer.o_a_proj[grp].forward_dev(be, bf16_o, d_x_grp, d_y_grp, n_tok)?;
            be.ds_copy_2d(d_y_grp, d_o_lat + (grp * g_rank * 4) as u64, n_tok, g_rank, g_rank, o_in)?;
        }
    }

    // 3. O proj + CSA attention + KV/Q proj backward on GPU
    let d_do_lat = scratch.slot(be, 92, n_tok * o_in * 4)?;
    layer.o_b_proj.backward_lora_dev(
        be, scratch, d_o_lat, d_dsub_out, d_do_lat, n_tok, &s.lora_tmp_ob,
        lora.and_then(|l| l.o_b.as_ref()),
        grad.as_deref_mut().and_then(|g| g.o_b.as_mut()),
        lscale, false,
    )?;
    let d_dctx = scratch.slot(be, 91, n_tok * nh * hd * 4)?;
    let bf16_o = scratch.ensure_bf16(be, n_tok * g_in.max(g_rank) * 2)?;
    if n_tok == 1 || g == 1 {
        for grp in 0..g {
            layer.o_a_proj[grp].backward_dx_dev(be, bf16_o, d_do_lat + (grp * g_rank * 4) as u64, d_dctx + (grp * g_in * 4) as u64, n_tok, false)?;
        }
    } else {
        let d_y_grp = scratch.slot(be, 57, n_tok * g_rank * 4)?;
        let d_x_grp = scratch.slot(be, 51, n_tok * g_in * 4)?;
        for grp in 0..g {
            be.ds_copy_2d(d_do_lat + (grp * g_rank * 4) as u64, d_y_grp, n_tok, g_rank, o_in, g_rank)?;
            layer.o_a_proj[grp].backward_dx_dev(be, bf16_o, d_y_grp, d_x_grp, n_tok, false)?;
            be.ds_copy_2d(d_x_grp, d_dctx + (grp * g_in * 4) as u64, n_tok, g_in, g_in, nh * hd)?;
        }
    }
    be.ds_rope_interleaved_merge(0, 0, d_inv_freq, d_dctx, n_tok, nh, nope, rd, 0, false, false)?;

    let d_lse_sink = scratch.upload_slot(be, 6, &s.lse_sink)?;
    let d_dqn = scratch.slot(be, 10, n_tok * nh * nope * 4)?;
    let d_dqr = if rd > 0 { scratch.slot(be, 11, n_tok * nh * rd * 4)? } else { 0 };
    let d_dkn = scratch.zero_slot(be, 12, total_kv * nope * 4)?;
    let d_dkp = if rd > 0 { scratch.zero_slot(be, 13, total_kv * rd * 4)? } else { 0 };
    let d_dv = scratch.zero_slot(be, 14, total_kv * hd * 4)?;
    be.ds_csa_attn_bwd(
        d_qn, d_qr, d_kn, d_kp, d_kv_all, d_ctx_sink, d_lse_sink, d_dctx, d_si, d_sl,
        d_dqn, d_dqr, d_dkn, d_dkp, d_dv,
        n_tok, total_kv, 0, nh, 1, nope, rd, hd, s.max_k, attn_scale,
    )?;
    be.ds_rope_interleaved_merge(d_dkn, d_dkp, 0, d_dv, total_kv, 1, nope, rd, 0, false, true)?;

    let d_dx_norm1 = scratch.slot(be, 90, n_tok * h * 4)?;
    if let (Some(comp), Some(cs)) = (&layer.compressor, &s.comp_saved) {
        let dkv_comp: Vec<f32> = if s.n_comp > 0 {
            download(be, d_dv + (n_tok * hd * 4) as u64, s.n_comp * hd)?
        } else {
            Vec::new()
        };
        comp.backward_dev(be, scratch, cs, &dkv_comp, rope_inv_freq, d_dx_norm1, false)?;
    } else {
        be.memset0(d_dx_norm1, n_tok * h * 4)?;
    }
    be.ds_rope_interleaved_merge(0, 0, d_inv_freq, d_dv, n_tok, 1, nope, rd, 0, true, false)?;
    let d_kv_raw = scratch.upload_slot(be, 55, &s.kv_raw)?;
    let d_dkv_raw = scratch.slot(be, 57, n_tok * hd * 4)?;
    be.rmsnorm_bwd(d_kv_raw, layer.d_kv_a_norm, d_dv, d_dkv_raw, n_tok, hd, cfg.rms_norm_eps, false)?;
    layer.kv_a_proj.backward_lora_dev(
        be, scratch, d_x_norm1, d_dkv_raw, d_dx_norm1, n_tok, &s.lora_tmp_kva,
        lora.and_then(|l| l.kv_a.as_ref()),
        grad.as_deref_mut().and_then(|g| g.kv_a.as_mut()),
        lscale, true,
    )?;

    let d_dq_rot = scratch.slot(be, 50, n_tok * nh * hd * 4)?;
    let d_dq_raw = scratch.slot(be, 51, n_tok * nh * hd * 4)?;
    be.ds_rope_interleaved_merge(d_dqn, d_dqr, d_inv_freq, d_dq_rot, n_tok, nh, nope, rd, 0, true, false)?;
    let d_ones_hd = scratch.ones(be, hd)?;
    be.rmsnorm_bwd(d_q_raw, d_ones_hd, d_dq_rot, d_dq_raw, n_tok * nh, hd, cfg.rms_norm_eps, false)?;
    let d_dq_lat_norm = scratch.slot(be, 54, n_tok * qr * 4)?;
    layer.q_b_proj.backward_lora_dev(
        be, scratch, d_q_lat_norm, d_dq_raw, d_dq_lat_norm, n_tok, &s.lora_tmp_qb,
        lora.and_then(|l| l.q_b.as_ref()),
        grad.as_deref_mut().and_then(|g| g.q_b.as_mut()),
        lscale, false,
    )?;
    let d_dq_lat = scratch.slot(be, 53, n_tok * qr * 4)?;
    be.rmsnorm_bwd(d_q_lat, layer.d_q_a_norm, d_dq_lat_norm, d_dq_lat, n_tok, qr, cfg.rms_norm_eps, false)?;
    layer.q_a_proj.backward_lora_dev(
        be, scratch, d_x_norm1, d_dq_lat, d_dx_norm1, n_tok, &s.lora_tmp_qa,
        lora.and_then(|l| l.q_a.as_ref()),
        grad.as_deref_mut().and_then(|g| g.q_a.as_mut()),
        lscale, true,
    )?;

    be.rmsnorm_bwd(d_sub_in, layer.d_input_ln, d_dx_norm1, d_dsub_in, n_tok, h, cfg.rms_norm_eps, false)?;
    v4_hc_backward_dev(be, scratch, &layer.attn_hc, &layer.attn_hc_fn, &s.attn_hc, d_st1, d_attn_out, d_dstreams_mid, d_dsub_in, d_dstreams_in, n_tok)
}

#[allow(clippy::too_many_arguments)]
fn v4_run_layers_train<B: Backend>(
    be: &B,
    scratch: &mut DevScratch,
    cfg: &DeepSeekV4Config,
    rope_inv_freqs: &[Vec<f32>],
    layers: &[DevV4Layer],
    range_start: usize,
    mut streams: Vec<f32>,
    tokens: &[u32],
    n_tok: usize,
    lora: Option<&[CsaLoraLayer]>,
    lscale: f32,
) -> BResult<(Vec<f32>, Vec<V4Saved>)> {
    let mut saved = Vec::with_capacity(layers.len());
    if n_tok == 0 || layers.is_empty() {
        return Ok((streams, saved));
    }
    if layers.iter().all(|l| l.is_full_dev()) {
        let hc_dim = cfg.hc_mult * cfg.hidden_size;
        let mut d_cur = scratch.upload_slot(be, 70, &streams[..n_tok * hc_dim])?;
        let mut d_nxt = scratch.slot(be, 71, n_tok * hc_dim * 4)?;
        let mut cur_host = streams;
        for (local_i, layer) in layers.iter().enumerate() {
            let global_li = range_start + local_i;
            let s = v4_layer_forward_train_dev(
                be, scratch, cfg, &rope_inv_freqs[global_li], layer,
                d_cur, d_nxt, cur_host, tokens, n_tok, lora.map(|v| &v[local_i]), lscale,
            )?;
            saved.push(s);
            cur_host = download(be, d_nxt, n_tok * hc_dim)?;
            std::mem::swap(&mut d_cur, &mut d_nxt);
        }
        return Ok((cur_host, saved));
    }
    for (local_i, layer) in layers.iter().enumerate() {
        let global_li = range_start + local_i;
        let (st_out, s) = v4_layer_forward_train(
            be, scratch, cfg, &rope_inv_freqs[global_li], layer,
            streams, tokens, n_tok, lora.map(|v| &v[local_i]), lscale,
        )?;
        streams = st_out;
        saved.push(s);
    }
    Ok((streams, saved))
}

#[allow(clippy::too_many_arguments)]
fn v4_run_layers_backward_train<B: Backend>(
    be: &B,
    scratch: &mut DevScratch,
    cfg: &DeepSeekV4Config,
    rope_inv_freqs: &[Vec<f32>],
    layers: &[DevV4Layer],
    range_start: usize,
    saved: &[V4Saved],
    mut dstreams: Vec<f32>,
    n_tok: usize,
    lora: Option<&[CsaLoraLayer]>,
    grads: &mut [CsaLoraLayer],
    lscale: f32,
    need_out: bool,
) -> BResult<Vec<f32>> {
    if n_tok == 0 || layers.is_empty() {
        return Ok(dstreams);
    }
    if layers.iter().all(|l| l.is_full_dev()) {
        let hc_dim = cfg.hc_mult * cfg.hidden_size;
        let d_ds = scratch.upload_slot(be, 81, &dstreams[..n_tok * hc_dim])?;
        for local_i in (0..layers.len()).rev() {
            let global_li = range_start + local_i;
            v4_layer_backward_train_dev(
                be, scratch, cfg, &rope_inv_freqs[global_li], &layers[local_i],
                &saved[local_i], d_ds, d_ds, n_tok,
                lora.map(|v| &v[local_i]), Some(&mut grads[local_i]), lscale,
            )?;
        }
        return if need_out { download(be, d_ds, n_tok * hc_dim) } else { Ok(Vec::new()) };
    }
    for local_i in (0..layers.len()).rev() {
        let global_li = range_start + local_i;
        dstreams = v4_layer_backward_train(
            be, scratch, cfg, &rope_inv_freqs[global_li], &layers[local_i],
            &saved[local_i], &dstreams, n_tok,
            lora.map(|v| &v[local_i]), Some(&mut grads[local_i]), lscale,
        )?;
    }
    Ok(dstreams)
}

#[allow(clippy::too_many_arguments)]
fn v4_layer_forward_train<B: Backend>(
    be: &B,
    scratch: &mut DevScratch,
    cfg: &DeepSeekV4Config,
    rope_inv_freq: &[f32],
    layer: &DevV4Layer,
    streams: Vec<f32>,
    tokens: &[u32],
    n_tok: usize,
    lora: Option<&CsaLoraLayer>,
    lscale: f32,
) -> BResult<(Vec<f32>, V4Saved)> {
    let h = cfg.hidden_size;
    let nh = cfg.num_attention_heads;
    let hd = cfg.head_dim;
    let rd = cfg.qk_rope_head_dim;
    let nope = hd - rd;
    let qr = cfg.q_lora_rank;
    let win = cfg.sliding_window;
    let cr = layer.compress_ratio;
    let attn_scale = 1.0 / (hd as f32).sqrt();
    let g = cfg.o_groups;
    let hpg = nh / g;
    let g_in = hpg * hd;
    let g_rank = cfg.o_lora_rank;
    let o_in = g * g_rank;
    let mut cos = vec![0.0f32; rd / 2];
    let mut sin = vec![0.0f32; rd / 2];

    let (attn_in, _, h_post1, h_res1, attn_hc_opt) = layer.attn_hc.pre_forward_inner(&streams, n_tok, true);
    let mut attn_hc_saved = attn_hc_opt.unwrap();
    let mut x_norm1 = vec![0.0f32; n_tok * h];
    let mut inv1 = vec![0.0f32; n_tok];
    rmsnorm_rows(&attn_in, &layer.input_layernorm, n_tok, h, cfg.rms_norm_eps, &mut x_norm1, &mut inv1);

    let q_lat = layer.q_a_proj.forward_lora(be, scratch, &x_norm1, n_tok, lora.and_then(|l| l.q_a.as_ref()), lscale)?;
    let mut q_lat_norm = vec![0.0f32; n_tok * qr];
    let mut q_lat_inv = vec![0.0f32; n_tok];
    rmsnorm_rows(&q_lat, &layer.q_a_norm, n_tok, qr, cfg.rms_norm_eps, &mut q_lat_norm, &mut q_lat_inv);
    let q_raw = layer.q_b_proj.forward_lora(be, scratch, &q_lat_norm, n_tok, lora.and_then(|l| l.q_b.as_ref()), lscale)?;
    let ones_hd = vec![1.0f32; hd];
    let mut q_rot = vec![0.0f32; n_tok * nh * hd];
    let mut q_head_inv = vec![0.0f32; n_tok * nh];
    rmsnorm_rows(&q_raw, &ones_hd, n_tok * nh, hd, cfg.rms_norm_eps, &mut q_rot, &mut q_head_inv);
    for t in 0..n_tok {
        rope_cs(rope_inv_freq, t, &mut cos, &mut sin);
        for head in 0..nh {
            rope_apply_interleaved(&mut q_rot[(t * nh + head) * hd + nope..(t * nh + head + 1) * hd], &cos, &sin);
        }
    }

    let kv_raw = layer.kv_a_proj.forward_lora(be, scratch, &x_norm1, n_tok, lora.and_then(|l| l.kv_a.as_ref()), lscale)?;
    let mut kv_new = vec![0.0f32; n_tok * hd];
    let mut kv_inv = vec![0.0f32; n_tok];
    rmsnorm_rows(&kv_raw, &layer.kv_a_norm, n_tok, hd, cfg.rms_norm_eps, &mut kv_new, &mut kv_inv);
    for t in 0..n_tok {
        rope_cs(rope_inv_freq, t, &mut cos, &mut sin);
        rope_apply_interleaved(&mut kv_new[t * hd + nope..(t + 1) * hd], &cos, &sin);
    }

    let (kv_comp, n_comp, comp_saved) = if let Some(ref comp) = layer.compressor {
        comp.forward_prefill(be, scratch, &x_norm1, n_tok, rope_inv_freq, false, None, true)?
    } else {
        (Vec::new(), 0, None)
    };
    let (q_idx, w_idx, k_idx_all) = if let (Some(wq), Some(wp), Some(icomp)) =
        (&layer.idx_wq, &layer.idx_weights, &layer.idx_compressor)
    {
        let ih = cfg.index_n_heads;
        let id = cfg.index_head_dim;
        if cfg.index_topk > 0 && n_comp > cfg.index_topk {
            let mut qi = wq.forward(be, scratch, &q_lat_norm, n_tok)?;
            for t in 0..n_tok {
                rope_cs(rope_inv_freq, t, &mut cos, &mut sin);
                for head in 0..ih {
                    let row = &mut qi[(t * ih + head) * id..(t * ih + head + 1) * id];
                    rope_apply_interleaved(&mut row[id - rd..], &cos, &sin);
                    hadamard_transform(row);
                }
            }
            let (ki, _, _) = icomp.forward_prefill(be, scratch, &x_norm1, n_tok, rope_inv_freq, false, None, false)?;
            let mut wi = wp.forward(be, scratch, &x_norm1, n_tok)?;
            let wscale = (id as f32).sqrt().recip() * (ih as f32).sqrt().recip();
            for v in &mut wi {
                *v *= wscale;
            }
            (Some(qi), Some(wi), ki)
        } else {
            (None, None, Vec::new())
        }
    } else {
        (None, None, Vec::new())
    };
    let off = n_tok;
    let mut kv_all = kv_new;
    kv_all.extend_from_slice(&kv_comp);
    let mut sels = Vec::with_capacity(n_tok);
    for t in 0..n_tok {
        let mut sel = Vec::new();
        v4_build_window_indices(win, t, false, &mut sel);
        if cr > 0 && (q_idx.is_none() || w_idx.is_none()) {
            let avail = (t + 1) / cr;
            sel.extend(off..off + avail);
        }
        sels.push(sel);
    }
    if cr > 0 {
        if let (Some(qi), Some(wi)) = (&q_idx, &w_idx) {
            v4_select_indexer_topk_prefill(
                qi, wi, &k_idx_all, cr, cfg.index_n_heads, cfg.index_head_dim, cfg.index_topk, off, &mut sels,
            );
        }
    }
    let (sparse_idx, sparse_len, max_k) = pack_v4_sparse_indices(&sels);
    let total_kv = n_tok + n_comp;
    let (ctx_sink, lse_sink) = v4_csa_attn_be_fwd(
        be, scratch, &q_rot, &kv_all, &layer.attn_sink, &sparse_idx, &sparse_len, max_k, n_tok, total_kv, nh, hd, rd, attn_scale,
    )?;
    let mut ctx = ctx_sink.clone();
    for t in 0..n_tok {
        rope_cs(rope_inv_freq, t, &mut cos, &mut sin);
        for head in 0..nh {
            rope_apply_interleaved_bwd(&mut ctx[(t * nh + head) * hd + nope..(t * nh + head + 1) * hd], &cos, &sin);
        }
    }

    let mut o_lat = vec![0.0f32; n_tok * o_in];
    for grp in 0..g {
        let mut x_grp = vec![0.0f32; n_tok * g_in];
        for t in 0..n_tok {
            x_grp[t * g_in..(t + 1) * g_in].copy_from_slice(&ctx[t * nh * hd + grp * g_in..t * nh * hd + (grp + 1) * g_in]);
        }
        let y_grp = layer.o_a_proj[grp].forward(be, scratch, &x_grp, n_tok)?;
        for t in 0..n_tok {
            o_lat[t * o_in + grp * g_rank..t * o_in + (grp + 1) * g_rank]
                .copy_from_slice(&y_grp[t * g_rank..(t + 1) * g_rank]);
        }
    }
    let attn_out = layer.o_b_proj.forward_lora(be, scratch, &o_lat, n_tok, lora.and_then(|l| l.o_b.as_ref()), lscale)?;
    attn_hc_saved.sublayer_out = attn_out.clone();
    let streams = layer.attn_hc.post_forward(&streams, &attn_out, &h_post1, &h_res1, n_tok);

    let (ffn_in, _, h_post2, h_res2, ffn_hc_opt) = layer.ffn_hc.pre_forward_inner(&streams, n_tok, true);
    let mut ffn_hc_saved = ffn_hc_opt.unwrap();
    let mut x_norm2 = vec![0.0f32; n_tok * h];
    let mut inv2 = vec![0.0f32; n_tok];
    rmsnorm_rows(&ffn_in, &layer.post_attention_layernorm, n_tok, h, cfg.rms_norm_eps, &mut x_norm2, &mut inv2);
    let (ffn_out, indices, weights, raw_logits, scores) = v4_moe_forward(be, scratch, cfg, layer, &x_norm2, tokens, n_tok)?;
    ffn_hc_saved.sublayer_out = ffn_out.clone();
    let streams_out = layer.ffn_hc.post_forward(&streams, &ffn_out, &h_post2, &h_res2, n_tok);

    Ok((streams_out, V4Saved {
        attn_hc: attn_hc_saved, attn_in, inv1, x_norm1,
        q_lat, q_lat_inv, q_lat_norm, q_raw, q_head_inv, q_rot,
        kv_raw, kv_inv, kv_all, n_comp, comp_saved,
        sparse_idx, sparse_len, max_k, ctx_sink, lse_sink, o_lat,
        ffn_hc: ffn_hc_saved, ffn_in, inv2, x_norm2,
        indices, weights, raw_logits, scores,
        lora_tmp_qa: Vec::new(), lora_tmp_qb: Vec::new(), lora_tmp_kva: Vec::new(), lora_tmp_ob: Vec::new(),
    }))
}

#[allow(clippy::too_many_arguments)]
fn v4_layer_backward_train<B: Backend>(
    be: &B,
    scratch: &mut DevScratch,
    cfg: &DeepSeekV4Config,
    rope_inv_freq: &[f32],
    layer: &DevV4Layer,
    s: &V4Saved,
    dstreams: &[f32],
    n_tok: usize,
    lora: Option<&CsaLoraLayer>,
    mut grad: Option<&mut CsaLoraLayer>,
    lscale: f32,
) -> BResult<Vec<f32>> {
    let h = cfg.hidden_size;
    let nh = cfg.num_attention_heads;
    let hd = cfg.head_dim;
    let rd = cfg.qk_rope_head_dim;
    let nope = hd - rd;
    let qr = cfg.q_lora_rank;
    let e = cfg.n_routed_experts;
    let k = cfg.num_experts_per_tok;
    let attn_scale = 1.0 / (hd as f32).sqrt();
    let g = cfg.o_groups;
    let hpg = nh / g;
    let g_in = hpg * hd;
    let g_rank = cfg.o_lora_rank;
    let o_in = g * g_rank;
    let total_kv = n_tok + s.n_comp;
    let mut cos = vec![0.0f32; rd / 2];
    let mut sin = vec![0.0f32; rd / 2];

    let dffn_out = layer.ffn_hc.post_backward_dy(&s.ffn_hc, dstreams, n_tok);
    let mut dgate_l = vec![0.0f32; n_tok * e];
    let mut dw_all = vec![0.0f32; n_tok * k];
    let mut buckets: Vec<Vec<(usize, usize, f32)>> = vec![Vec::new(); e];
    for t in 0..n_tok {
        for j in 0..k {
            buckets[s.indices[t * k + j]].push((t, j, s.weights[t * k + j]));
        }
    }
    let all_moe_dev = !layer.experts.is_empty()
        && layer.experts[0].is_device()
        && layer.shared_experts.as_ref().is_none_or(|sh| sh.is_device());
    let mut dx_norm2 = if all_moe_dev && n_tok > 0 {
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
        let max_im = layer
            .shared_experts
            .as_ref()
            .map_or(0, |sh| sh.gate_proj.out_dim)
            .max(layer.experts[0].gate_proj.out_dim);
        let d_x = scratch.upload_slot(be, 30, &s.x_norm2[..n_tok * h])?;
        let d_dout = scratch.upload_slot(be, 33, &dffn_out[..n_tok * h])?;
        let d_dx = scratch.slot(be, 34, n_tok * h * 4)?;
        let work_m = n_tok.max(max_m_b);
        let d_g = scratch.slot(be, 22, work_m * max_im * 4)?;
        let d_u = scratch.slot(be, 23, work_m * max_im * 4)?;
        let d_act = scratch.slot(be, 24, work_m * max_im * 4)?;
        let d_dg = scratch.slot(be, 25, work_m * max_im * 4)?;
        let d_du = scratch.slot(be, 26, work_m * max_im * 4)?;
        let bf16_sc = scratch.ensure_bf16(be, work_m * h.max(max_im) * 2)?;
        if let Some(ref sh) = layer.shared_experts {
            sh.backward_clamped_dev(be, bf16_sc, d_x, d_dout, d_g, d_u, d_act, d_dg, d_du, d_dx, n_tok, cfg.swiglu_limit, false)?;
        } else {
            be.memset0(d_dx, n_tok * h * 4)?;
        }
        if total_routed > 0 {
            let d_tok_idx = scratch.upload_slot(be, 37, &flat_tok)?;
            let d_tok_w = scratch.upload_slot(be, 38, &flat_w)?;
            let d_dw = scratch.slot(be, 39, total_routed * 4)?;
            let d_x_pack = scratch.slot(be, 50, total_routed * h * 4)?;
            let d_sd_pack = scratch.slot(be, 51, total_routed * h * 4)?;
            let d_y_tmp = scratch.slot(be, 27, max_m_b * h * 4)?;
            let d_dx_tmp = scratch.slot(be, 28, max_m_b * h * 4)?;
            be.ds_gather_rows(d_x, d_tok_idx, 0, d_x_pack, total_routed, h)?;
            be.ds_gather_rows(d_dout, d_tok_idx, d_tok_w, d_sd_pack, total_routed, h)?;
            for (eid, start, m_b) in spans {
                let row_off = (start * h * 4) as u64;
                let idx_off = (start * 4) as u64;
                layer.experts[eid].forward_and_backward_clamped_dev(
                    be, bf16_sc, d_x_pack + row_off, d_sd_pack + row_off,
                    d_g, d_u, d_act, d_y_tmp, d_dg, d_du, d_dx_tmp, m_b, cfg.swiglu_limit,
                )?;
                be.ds_row_dot_gather(d_dout, d_tok_idx + idx_off, d_y_tmp, d_dw + idx_off, m_b, h)?;
                be.ds_scatter_add_rows(d_dx_tmp, d_tok_idx + idx_off, 0, d_dx, m_b, h)?;
            }
            let dw_flat: Vec<f32> = download(be, d_dw, total_routed)?;
            for (i, &slot) in flat_slot.iter().enumerate() {
                dw_all[slot] = dw_flat[i];
            }
        }
        download(be, d_dx, n_tok * h)?
    } else {
        let mut dx_norm2 = vec![0.0f32; n_tok * h];
        if let Some(ref sh) = layer.shared_experts {
            sh.backward_clamped(be, scratch, &s.x_norm2, &dffn_out, n_tok, cfg.swiglu_limit, &mut dx_norm2)?;
        }
        let mut x_pack = Vec::new();
        let mut sd_pack = Vec::new();
        for (eid, items) in buckets.iter().enumerate() {
            if items.is_empty() {
                continue;
            }
            let m_b = items.len();
            x_pack.clear();
            sd_pack.clear();
            x_pack.reserve(m_b * h);
            sd_pack.reserve(m_b * h);
            for &(t, _, w) in items {
                x_pack.extend_from_slice(&s.x_norm2[t * h..(t + 1) * h]);
                let dt = &dffn_out[t * h..(t + 1) * h];
                for i in 0..h {
                    sd_pack.push(dt[i] * w);
                }
            }
            let (y_pack, dx_pack) = layer.experts[eid].forward_and_backward_clamped(be, scratch, &x_pack, &sd_pack, m_b, cfg.swiglu_limit)?;
            for (bi, &(t, j, _)) in items.iter().enumerate() {
                let dt = &dffn_out[t * h..(t + 1) * h];
                let yr = &y_pack[bi * h..(bi + 1) * h];
                let mut d = 0.0f32;
                for i in 0..h {
                    d += dt[i] * yr[i];
                }
                dw_all[t * k + j] = d;
                let dxr = &dx_pack[bi * h..(bi + 1) * h];
                let dxt = &mut dx_norm2[t * h..(t + 1) * h];
                for i in 0..h {
                    dxt[i] += dxr[i];
                }
            }
        }
        dx_norm2
    };
    let mut dsc = vec![0.0f32; k];
    for t in 0..n_tok {
        let dw = &dw_all[t * k..(t + 1) * k];
        let sc_row = &s.scores[t * e..(t + 1) * e];
        let lr_row = &s.raw_logits[t * e..(t + 1) * e];
        if cfg.norm_topk_prob && k > 1 {
            let sum_s: f32 = (0..k).map(|j| sc_row[s.indices[t * k + j]]).sum();
            let denom = sum_s + 1e-20;
            let dot_ws: f32 = (0..k)
                .map(|j| dw[j] * cfg.routed_scaling_factor * (sc_row[s.indices[t * k + j]] / denom))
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
    layer.gate_weight.backward_dx(be, scratch, &dgate_l, n_tok, &mut dx_norm2)?;
    let mut dffn_in = vec![0.0f32; n_tok * h];
    rmsnorm_rows_bwd(&s.ffn_in, &layer.post_attention_layernorm, &s.inv2, &dx_norm2, n_tok, h, &mut dffn_in);

    let dstreams_mid = layer.ffn_hc.backward(&s.ffn_hc, dstreams, &dffn_in, n_tok);
    let dattn_out = layer.attn_hc.post_backward_dy(&s.attn_hc, &dstreams_mid, n_tok);

    let mut do_lat = vec![0.0f32; n_tok * o_in];
    layer.o_b_proj.backward_lora(
        be, scratch, &s.o_lat, &dattn_out, n_tok,
        lora.and_then(|l| l.o_b.as_ref()),
        grad.as_deref_mut().and_then(|g| g.o_b.as_mut()),
        lscale, &mut do_lat,
    )?;

    let mut dctx = vec![0.0f32; n_tok * nh * hd];
    for grp in 0..g {
        let mut dy_grp = vec![0.0f32; n_tok * g_rank];
        for t in 0..n_tok {
            dy_grp[t * g_rank..(t + 1) * g_rank]
                .copy_from_slice(&do_lat[t * o_in + grp * g_rank..t * o_in + (grp + 1) * g_rank]);
        }
        let mut dx_grp = vec![0.0f32; n_tok * g_in];
        layer.o_a_proj[grp].backward_dx(be, scratch, &dy_grp, n_tok, &mut dx_grp)?;
        for t in 0..n_tok {
            dctx[t * nh * hd + grp * g_in..t * nh * hd + (grp + 1) * g_in].copy_from_slice(&dx_grp[t * g_in..(t + 1) * g_in]);
        }
    }
    for t in 0..n_tok {
        rope_cs(rope_inv_freq, t, &mut cos, &mut sin);
        for head in 0..nh {
            rope_apply_interleaved(&mut dctx[(t * nh + head) * hd + nope..(t * nh + head + 1) * hd], &cos, &sin);
        }
    }

    let mut q_nope = vec![0.0f32; n_tok * nh * nope];
    let mut q_rope = vec![0.0f32; n_tok * nh * rd];
    for row in 0..n_tok * nh {
        q_nope[row * nope..(row + 1) * nope].copy_from_slice(&s.q_rot[row * hd..row * hd + nope]);
        if rd > 0 {
            q_rope[row * rd..(row + 1) * rd].copy_from_slice(&s.q_rot[row * hd + nope..(row + 1) * hd]);
        }
    }
    let mut k_nope = vec![0.0f32; total_kv * nope];
    let mut k_pe = vec![0.0f32; total_kv * rd];
    for idx in 0..total_kv {
        k_nope[idx * nope..(idx + 1) * nope].copy_from_slice(&s.kv_all[idx * hd..idx * hd + nope]);
        if rd > 0 {
            k_pe[idx * rd..(idx + 1) * rd].copy_from_slice(&s.kv_all[idx * hd + nope..(idx + 1) * hd]);
        }
    }

    let (dq_nope, dq_rope, dk_nope, dk_pe, mut dkv_all) = {
        let d_qn = scratch.upload_slot(be, 0, &q_nope)?;
        let d_qr = if rd > 0 { scratch.upload_slot(be, 1, &q_rope)? } else { 0 };
        let d_kn = scratch.upload_slot(be, 2, &k_nope)?;
        let d_kp = if rd > 0 { scratch.upload_slot(be, 3, &k_pe)? } else { 0 };
        let d_v = scratch.upload_slot(be, 4, &s.kv_all)?;
        let d_out = scratch.upload_slot(be, 5, &s.ctx_sink)?;
        let d_lse = scratch.upload_slot(be, 6, &s.lse_sink)?;
        let d_dout = scratch.upload_slot(be, 7, &dctx)?;
        let d_si = scratch.upload_slot(be, 8, &s.sparse_idx)?;
        let d_sl = scratch.upload_slot(be, 9, &s.sparse_len)?;
        let d_dqn = scratch.slot(be, 10, n_tok * nh * nope * 4)?;
        let d_dqr = if rd > 0 { scratch.slot(be, 11, n_tok * nh * rd * 4)? } else { 0 };
        let d_dkn = scratch.zero_slot(be, 12, total_kv * nope * 4)?;
        let d_dkp = if rd > 0 { scratch.zero_slot(be, 13, total_kv * rd * 4)? } else { 0 };
        let d_dv = scratch.zero_slot(be, 14, total_kv * hd * 4)?;
        be.ds_csa_attn_bwd(
            d_qn, d_qr, d_kn, d_kp, d_v, d_out, d_lse, d_dout, d_si, d_sl,
            d_dqn, d_dqr, d_dkn, d_dkp, d_dv,
            n_tok, total_kv, 0, nh, 1, nope, rd, hd, s.max_k, attn_scale,
        )?;
        (
            download::<B, f32>(be, d_dqn, n_tok * nh * nope)?,
            if rd > 0 { download::<B, f32>(be, d_dqr, n_tok * nh * rd)? } else { Vec::new() },
            download::<B, f32>(be, d_dkn, total_kv * nope)?,
            if rd > 0 { download::<B, f32>(be, d_dkp, total_kv * rd)? } else { Vec::new() },
            download::<B, f32>(be, d_dv, total_kv * hd)?,
        )
    };
    for idx in 0..total_kv {
        for d in 0..nope {
            dkv_all[idx * hd + d] += dk_nope[idx * nope + d];
        }
        for d in 0..rd {
            dkv_all[idx * hd + nope + d] += dk_pe[idx * rd + d];
        }
    }

    let mut dx_norm1 = vec![0.0f32; n_tok * h];
    if let (Some(comp), Some(cs)) = (&layer.compressor, &s.comp_saved) {
        comp.backward(be, scratch, cs, &dkv_all[n_tok * hd..], rope_inv_freq, &mut dx_norm1)?;
    }
    for t in 0..n_tok {
        rope_cs(rope_inv_freq, t, &mut cos, &mut sin);
        rope_apply_interleaved_bwd(&mut dkv_all[t * hd + nope..(t + 1) * hd], &cos, &sin);
    }
    let mut dkv_raw = vec![0.0f32; n_tok * hd];
    rmsnorm_rows_bwd(&s.kv_raw, &layer.kv_a_norm, &s.kv_inv, &dkv_all[..n_tok * hd], n_tok, hd, &mut dkv_raw);
    layer.kv_a_proj.backward_lora(
        be, scratch, &s.x_norm1, &dkv_raw, n_tok,
        lora.and_then(|l| l.kv_a.as_ref()),
        grad.as_deref_mut().and_then(|g| g.kv_a.as_mut()),
        lscale, &mut dx_norm1,
    )?;

    let mut dq_rot = vec![0.0f32; n_tok * nh * hd];
    for t in 0..n_tok {
        rope_cs(rope_inv_freq, t, &mut cos, &mut sin);
        for head in 0..nh {
            let row_i = t * nh + head;
            let dst = &mut dq_rot[row_i * hd..(row_i + 1) * hd];
            dst[..nope].copy_from_slice(&dq_nope[row_i * nope..(row_i + 1) * nope]);
            if rd > 0 {
                dst[nope..].copy_from_slice(&dq_rope[row_i * rd..(row_i + 1) * rd]);
                rope_apply_interleaved_bwd(&mut dst[nope..], &cos, &sin);
            }
        }
    }
    let ones_hd = vec![1.0f32; hd];
    let mut dq_raw = vec![0.0f32; n_tok * nh * hd];
    rmsnorm_rows_bwd(&s.q_raw, &ones_hd, &s.q_head_inv, &dq_rot, n_tok * nh, hd, &mut dq_raw);
    let mut dq_lat_norm = vec![0.0f32; n_tok * qr];
    layer.q_b_proj.backward_lora(
        be, scratch, &s.q_lat_norm, &dq_raw, n_tok,
        lora.and_then(|l| l.q_b.as_ref()),
        grad.as_deref_mut().and_then(|g| g.q_b.as_mut()),
        lscale, &mut dq_lat_norm,
    )?;
    let mut dq_lat = vec![0.0f32; n_tok * qr];
    rmsnorm_rows_bwd(&s.q_lat, &layer.q_a_norm, &s.q_lat_inv, &dq_lat_norm, n_tok, qr, &mut dq_lat);
    layer.q_a_proj.backward_lora(
        be, scratch, &s.x_norm1, &dq_lat, n_tok,
        lora.and_then(|l| l.q_a.as_ref()),
        grad.as_deref_mut().and_then(|g| g.q_a.as_mut()),
        lscale, &mut dx_norm1,
    )?;

    let mut dattn_in = vec![0.0f32; n_tok * h];
    rmsnorm_rows_bwd(&s.attn_in, &layer.input_layernorm, &s.inv1, &dx_norm1, n_tok, h, &mut dattn_in);

    Ok(layer.attn_hc.backward(&s.attn_hc, &dstreams_mid, &dattn_in, n_tok))
}

/// Quantized DeepSeek-V4 runner generic over any `Backend` (`HostBackend` or `CudaBackend`).
pub struct DeepSeekV4BackendRunner<B: Backend> {
    pub be: B,
    pub cfg: DeepSeekV4Config,
    pub linear_format: LinearFormat,
    embed_tokens: Vec<f32>,
    layers: Vec<DevV4Layer>,
    norm: Vec<f32>,
    hc_head: HcHead,
    lm_head: Vec<f32>,
    lm_head_dev: Option<DevLinear>,
    rope_inv_freqs: Vec<Vec<f32>>,
    allocs: Vec<DPtr>,
    scratch: DevScratch,
    pub lora: Option<DeepSeekV4Lora>,
    lora_enabled: bool,
    lora_registry: DsLoraRegistry<DeepSeekV4Lora>,
    adam: Option<AdamState>,
    prefix_cache: DeepSeekPrefixCache,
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

        let embed_tokens = f.read_f32("model.embed_tokens.weight")?;
        let norm = f.read_f32("model.norm.weight")?;
        let hc_head = read_hsfq_hc_head(&f, &cfg)?;

        let mut allocs = Vec::new();
        let mut layers = Vec::with_capacity(cfg.num_hidden_layers);
        for li in 0..cfg.num_hidden_layers {
            layers.push(load_v4_layer_hsfq(&be, &f, &cfg, li, &mut allocs)?);
        }
        let (lm_head, lm_head_dev) = if f.info("lm_head.weight").is_some() {
            if !be.is_exact() && linear_format != LinearFormat::F32 {
                let lin = read_hsfq_linear(&f, "lm_head.weight", cfg.vocab_size, cfg.hidden_size)?;
                let dev = DevLinear::upload(&be, &lin, &mut allocs)?;
                if dev.is_device() {
                    (Vec::new(), Some(dev))
                } else {
                    (lin.to_f32(), None)
                }
            } else {
                (f.read_f32("lm_head.weight")?, None)
            }
        } else if !be.is_exact() && linear_format != LinearFormat::F32 {
            let dev = DevLinear::from_f32_dense(&be, &embed_tokens, cfg.vocab_size, cfg.hidden_size, true, &mut allocs)?;
            (Vec::new(), Some(dev))
        } else {
            (embed_tokens.clone(), None)
        };

        let rope_inv_freqs: Vec<Vec<f32>> = (0..cfg.num_hidden_layers).map(|li| v4_rope_inv_freq_layer(&cfg, li)).collect();
        Ok(Self {
            be,
            cfg,
            linear_format,
            embed_tokens,
            layers,
            norm,
            hc_head,
            lm_head,
            lm_head_dev,
            rope_inv_freqs,
            allocs,
            scratch: DevScratch::new(),
            lora: None,
            lora_enabled: true,
            lora_registry: DsLoraRegistry::new(),
            adam: None,
            prefix_cache: DeepSeekPrefixCache::with_budget_mb(DEFAULT_PREFIX_CACHE_ENTRIES, DEFAULT_PREFIX_CACHE_MB),
        })
    }

    /// Load a DeepSeek-V4 HF directory directly onto `be`, quantizing linears on the fly.
    pub fn load_hf_dir(be: B, dir: &Path, fmt: LinearFormat) -> Result<Self, String> {
        be.set_device(0)?;
        let model = DeepSeekV4Model::load_hf_dir(dir)?;
        let cfg = model.cfg.clone();
        let mut allocs = Vec::new();
        let mut layers = Vec::with_capacity(cfg.num_hidden_layers);
        for layer in &model.layers {
            layers.push(load_v4_layer_model(&be, &cfg, layer, fmt, &mut allocs)?);
        }
        let (lm_head, lm_head_dev) = if !be.is_exact() && fmt != LinearFormat::F32 {
            let dev = DevLinear::from_f32_dense(&be, &model.lm_head, cfg.vocab_size, cfg.hidden_size, true, &mut allocs)?;
            (Vec::new(), Some(dev))
        } else {
            (model.lm_head, None)
        };
        let rope_inv_freqs: Vec<Vec<f32>> = (0..cfg.num_hidden_layers).map(|li| v4_rope_inv_freq_layer(&cfg, li)).collect();
        Ok(Self {
            be,
            cfg,
            linear_format: fmt,
            embed_tokens: model.embed_tokens,
            layers,
            norm: model.norm,
            hc_head: model.hc_head,
            lm_head,
            lm_head_dev,
            rope_inv_freqs,
            allocs,
            scratch: DevScratch::new(),
            lora: None,
            lora_enabled: true,
            lora_registry: DsLoraRegistry::new(),
            adam: None,
            prefix_cache: DeepSeekPrefixCache::with_budget_mb(DEFAULT_PREFIX_CACHE_ENTRIES, DEFAULT_PREFIX_CACHE_MB),
        })
    }

    /// Number of quantized (NF4 or MXFP4) device-resident linear layers currently loaded.
    pub fn quantized_linear_count(&self) -> usize {
        count_v4_quantized_layers(&self.layers)
    }

    /// Initialize QLoRA adapters + AdamW optimizer state for DeepSeek-V4.
    pub fn init_lora(&mut self, r: usize, alpha: f32, seed: u64) {
        let mut rng = Rng::new(seed);
        let set = DeepSeekV4Lora::init(&self.cfg, r, alpha, &mut rng);
        let total = v4_lora_layers_numel(&set.layers);
        self.lora = Some(set);
        self.lora_enabled = true;
        let id = self.lora_registry.allocate_ephemeral_id();
        self.lora_registry.set_active(id, None);
        self.adam = Some(AdamState::new(total));
        self.prefix_cache.clear();
    }

    /// Temporarily enable or disable LoRA adapters (e.g. for frozen base reference logprobs).
    pub fn set_lora_enabled(&mut self, enabled: bool) {
        self.lora_enabled = enabled;
    }

    /// Register a named LoRA adapter in memory for zero-reload hot-swapping.
    pub fn register_lora_adapter(&mut self, name: &str, path: &Path) -> Result<u64, String> {
        let set = load_v4_lora_file(path, &self.cfg)?;
        self.lora_registry.register(name, set)
    }

    /// Hot-swap the active LoRA adapter in memory (`None` or `Some("base")` disables LoRA with `adapter_id = 0`).
    /// Preserves prefix KV-cache entries across adapters via `adapter_id` tagging.
    pub fn select_lora_adapter(&mut self, name: Option<&str>) -> Result<u64, String> {
        match name.map(str::trim).filter(|s| !s.is_empty()) {
            None | Some("base") => {
                self.lora_enabled = false;
                self.lora_registry.set_active(0, None);
                Ok(0)
            }
            Some(n) => {
                let (id, adapter) = self
                    .lora_registry
                    .get(n)
                    .ok_or_else(|| format!("unknown DeepSeek-V4 LoRA adapter '{n}'"))?;
                if self.lora_registry.active_id() == id && self.lora_enabled && self.lora.is_some() {
                    return Ok(id);
                }
                let cloned = adapter.clone();
                self.lora = Some(cloned);
                self.lora_enabled = true;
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
    }

    /// Save LoRA adapters to a safetensors file.
    pub fn save_lora(&self, path: &Path) -> Result<(), String> {
        let lora = self.lora.as_ref().ok_or("save_lora: LoRA not initialized")?;
        save_v4_lora_file(path, &self.cfg, lora.r, lora.alpha, &lora.layers)
    }

    /// Load LoRA adapters from a safetensors file and reset AdamW state.
    pub fn load_lora(&mut self, path: &Path) -> Result<(), String> {
        let set = load_v4_lora_file(path, &self.cfg)?;
        let total = v4_lora_layers_numel(&set.layers);
        self.lora = Some(set);
        self.lora_enabled = true;
        let id = self.lora_registry.allocate_ephemeral_id();
        self.lora_registry.set_active(id, None);
        self.adam = Some(AdamState::new(total));
        self.prefix_cache.clear();
        Ok(())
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
        self.hc_head.forward(streams, n_tok)
    }

    fn lm_head_fwd(&mut self, x_norm: &[f32], m: usize) -> BResult<Vec<f32>> {
        if let Some(ref dev) = self.lm_head_dev {
            self.be.set_device(0)?;
            return dev.forward(&self.be, &mut self.scratch, x_norm, m);
        }
        let mut logits = vec![0.0f32; m * self.cfg.vocab_size];
        sgemm(false, true, m, self.cfg.vocab_size, self.cfg.hidden_size, 1.0, x_norm, &self.lm_head, 0.0, &mut logits);
        Ok(logits)
    }

    fn lm_head_bwd(&mut self, dlogits: &[f32], m: usize) -> BResult<Vec<f32>> {
        let h = self.cfg.hidden_size;
        let mut dh = vec![0.0f32; m * h];
        if let Some(ref dev) = self.lm_head_dev {
            self.be.set_device(0)?;
            dev.backward_dx(&self.be, &mut self.scratch, dlogits, m, &mut dh)?;
            return Ok(dh);
        }
        sgemm(false, false, m, h, self.cfg.vocab_size, 1.0, dlogits, &self.lm_head, 0.0, &mut dh);
        Ok(dh)
    }

    /// Full-sequence quantized forward pass returning logits `[tokens.len(), vocab_size]`.
    pub fn forward(&mut self, tokens: &[u32]) -> BResult<Vec<f32>> {
        self.be.set_device(0)?;
        let n_tok = tokens.len();
        let h = self.cfg.hidden_size;
        let streams = self.embed_streams(tokens);
        let lscale = if self.lora_enabled {
            self.lora.as_ref().map_or(0.0, |l| l.scale())
        } else {
            0.0
        };
        let lora_sl = if self.lora_enabled { self.lora.as_ref().map(|l| l.layers.as_slice()) } else { None };
        let streams = v4_run_layers_infer(
            &self.be, &mut self.scratch, &self.cfg, &self.rope_inv_freqs, &self.layers, 0,
            streams, tokens, n_tok, lora_sl, lscale, None,
        )?;
        let hidden = self.collapse_streams(&streams, n_tok);
        let mut x_norm = vec![0.0f32; n_tok * h];
        let mut inv = vec![0.0f32; n_tok];
        rmsnorm_rows(&hidden, &self.norm, n_tok, h, self.cfg.rms_norm_eps, &mut x_norm, &mut inv);
        self.lm_head_fwd(&x_norm, n_tok)
    }

    /// Mean-pooled, L2-normalized final hidden states before `lm_head` (`[hidden_size]`).
    pub fn forward_hidden_pooled(&self, tokens: &[u32]) -> Result<Vec<f32>, String> {
        if tokens.is_empty() {
            return Err("deepseek_v4 forward_hidden_pooled: empty tokens".into());
        }
        self.be.set_device(0)?;
        let n_tok = tokens.len();
        let h = self.cfg.hidden_size;
        let streams = self.embed_streams(tokens);
        let lscale = if self.lora_enabled {
            self.lora.as_ref().map_or(0.0, |l| l.scale())
        } else {
            0.0
        };
        let mut scratch = DevScratch::new();
        let lora_sl = if self.lora_enabled { self.lora.as_ref().map(|l| l.layers.as_slice()) } else { None };
        let layer_res = v4_run_layers_infer(
            &self.be, &mut scratch, &self.cfg, &self.rope_inv_freqs, &self.layers, 0,
            streams, tokens, n_tok, lora_sl, lscale, None,
        );
        scratch.free_all(&self.be);
        let streams = layer_res?;
        let hidden = self.collapse_streams(&streams, n_tok);
        let mut x_norm = vec![0.0f32; n_tok * h];
        let mut inv = vec![0.0f32; n_tok];
        rmsnorm_rows(&hidden, &self.norm, n_tok, h, self.cfg.rms_norm_eps, &mut x_norm, &mut inv);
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
        if self.lm_head_dev.is_none() {
            return Ok(self.forward_logits_and_logprobs(tokens, targets)?.1);
        }
        self.be.set_device(0)?;
        let n_tok = tokens.len();
        let h = self.cfg.hidden_size;
        let streams = self.embed_streams(tokens);
        let lscale = if self.lora_enabled {
            self.lora.as_ref().map_or(0.0, |l| l.scale())
        } else {
            0.0
        };
        let lora_sl = if self.lora_enabled { self.lora.as_ref().map(|l| l.layers.as_slice()) } else { None };
        let streams = v4_run_layers_infer(
            &self.be, &mut self.scratch, &self.cfg, &self.rope_inv_freqs, &self.layers, 0,
            streams, tokens, n_tok, lora_sl, lscale, None,
        )?;
        let hidden = self.collapse_streams(&streams, n_tok);
        let mut x_norm = vec![0.0f32; n_tok * h];
        let mut inv = vec![0.0f32; n_tok];
        rmsnorm_rows(&hidden, &self.norm, n_tok, h, self.cfg.rms_norm_eps, &mut x_norm, &mut inv);
        let d_x_norm = self.scratch.upload_slot(&self.be, 71, &x_norm)?;
        let dev = self.lm_head_dev.as_ref().unwrap();
        head_logprobs_dev(&self.be, &mut self.scratch, d_x_norm, dev, targets, n_tok, h, self.cfg.vocab_size)
    }

    /// Incremental quantized forward pass using compressed `CsaKvCache`.
    pub fn forward_with_cache(&mut self, tokens: &[u32], cache: &mut CsaKvCache) -> BResult<Vec<f32>> {
        self.forward_with_cache_inner(tokens, cache, false)
    }

    fn forward_with_cache_inner(&mut self, tokens: &[u32], cache: &mut CsaKvCache, last_only: bool) -> BResult<Vec<f32>> {
        self.be.set_device(0)?;
        let n_tok = tokens.len();
        if n_tok == 0 {
            return Ok(Vec::new());
        }
        if cache.seq_len > 0 && n_tok > 1 {
            let mut out = if last_only { Vec::new() } else { Vec::with_capacity(n_tok * self.cfg.vocab_size) };
            for i in 0..n_tok {
                let want = !last_only || i + 1 == n_tok;
                let step = self.forward_with_cache_inner(&tokens[i..i + 1], cache, want)?;
                if want {
                    if last_only {
                        out = step;
                    } else {
                        out.extend_from_slice(&step);
                    }
                }
            }
            return Ok(out);
        }
        let h = self.cfg.hidden_size;
        let streams = self.embed_streams(tokens);
        let lscale = if self.lora_enabled {
            self.lora.as_ref().map_or(0.0, |l| l.scale())
        } else {
            0.0
        };
        let lora_sl = if self.lora_enabled { self.lora.as_ref().map(|l| l.layers.as_slice()) } else { None };
        let streams = v4_run_layers_infer(
            &self.be, &mut self.scratch, &self.cfg, &self.rope_inv_freqs, &self.layers, 0,
            streams, tokens, n_tok, lora_sl, lscale, Some(cache),
        )?;
        cache.advance(n_tok);
        let hidden = self.collapse_streams(&streams, n_tok);
        let (rows_h, m_out) = if last_only {
            (&hidden[(n_tok - 1) * h..], 1usize)
        } else {
            (hidden.as_slice(), n_tok)
        };
        let mut x_norm = vec![0.0f32; m_out * h];
        let mut inv = vec![0.0f32; m_out];
        rmsnorm_rows(rows_h, &self.norm, m_out, h, self.cfg.rms_norm_eps, &mut x_norm, &mut inv);
        self.lm_head_fwd(&x_norm, m_out)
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
        let mut logits = self.forward_with_cache_inner(prompt, &mut cache, true)?;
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

    /// Autoregressive quantized generation with LRU prefix KV-cache reuse: restores the longest
    /// matching cached `CsaKvCache` (+ Engram decode state) prefix and only prefills new suffix tokens.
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
            return Err("deepseek_v4 runner: empty prompt".into());
        }
        if max_new == 0 {
            return Ok(Vec::new());
        }
        let v = self.cfg.vocab_size;
        let adapter_id = self.active_adapter_id();
        let (mut cache, mut logits) = match self.prefix_cache.longest_prefix_match_for(adapter_id, prompt) {
            Some((matched_len, DeepSeekPrefixState::V4(mut cached), exact_logits)) => {
                if matched_len == prompt.len() {
                    if let Some(last_l) = exact_logits {
                        (cached, last_l)
                    } else {
                        let l = self.forward_with_cache_inner(&prompt[matched_len - 1..], &mut cached, true)?;
                        (cached, l)
                    }
                } else {
                    let l = self.forward_with_cache_inner(&prompt[matched_len..], &mut cached, true)?;
                    (cached, l)
                }
            }
            _ => {
                let mut fresh = CsaKvCache::new(&self.cfg);
                let l = self.forward_with_cache_inner(prompt, &mut fresh, true)?;
                (fresh, l)
            }
        };
        let prompt_last_logits = logits[logits.len() - v..].to_vec();
        self.prefix_cache.insert_for(
            adapter_id,
            prompt.to_vec(),
            DeepSeekPrefixState::V4(cache.clone()),
            prompt_last_logits,
        );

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
                logits = self.forward_with_cache(&[next], &mut cache)?;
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
                DeepSeekPrefixState::V4(cache),
                end_last_logits,
            );
        }
        Ok(generated)
    }

    /// Concurrent multi-sequence generation for DeepSeek-V4 (mHC + Engram + DSA):
    /// maintains an independent `CsaKvCache` per active sequence and advances all active sequences
    /// step-by-step in lockstep with immediate retirement on stop token, `max_new`, or client disconnect.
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
        let n_req = prompts.len();
        if n_req == 0 {
            return Ok(Vec::new());
        }
        let v = self.cfg.vocab_size;
        let mut caches: Vec<CsaKvCache> = (0..n_req).map(|_| CsaKvCache::new(&self.cfg)).collect();
        let mut results: Vec<Vec<u32>> = vec![Vec::new(); n_req];
        let mut histories: Vec<Vec<i32>> = prompts.iter().map(|p| p.iter().map(|&t| t as i32).collect()).collect();
        let mut rngs: Vec<Rng> = seeds.iter().map(|&s| Rng::new(s)).collect();
        let mut last_toks: Vec<u32> = vec![0u32; n_req];
        let mut active: Vec<usize> = Vec::with_capacity(n_req);

        for i in 0..n_req {
            if prompts[i].is_empty() {
                return Err("deepseek_v4 batch: empty prompt".into());
            }
            if max_news[i] == 0 {
                continue;
            }
            let mut logits = self.forward_with_cache_inner(prompts[i], &mut caches[i], true)?;
            let start = logits.len() - v;
            let tok = helium_core::sample_token(&mut logits[start..], &histories[i], &samplers[i], &mut rngs[i]) as u32;
            results[i].push(tok);
            histories[i].push(tok as i32);
            last_toks[i] = tok;
            let keep = on_tokens[i](tok);
            if keep && !stop_lists[i].contains(&tok) && results[i].len() < max_news[i] {
                active.push(i);
            }
        }

        while !active.is_empty() {
            let mut next_active = Vec::with_capacity(active.len());
            for &i in &active {
                let mut logits = self.forward_with_cache_inner(&[last_toks[i]], &mut caches[i], true)?;
                let start = logits.len() - v;
                let tok = helium_core::sample_token(&mut logits[start..], &histories[i], &samplers[i], &mut rngs[i]) as u32;
                results[i].push(tok);
                histories[i].push(tok as i32);
                last_toks[i] = tok;
                let keep = on_tokens[i](tok);
                if keep && !stop_lists[i].contains(&tok) && results[i].len() < max_news[i] {
                    next_active.push(i);
                }
            }
            active = next_active;
        }
        Ok(results)
    }

    fn forward_train(&mut self, tokens: &[u32]) -> BResult<(Vec<f32>, Vec<f32>, Vec<f32>, V4TrainSaved)> {
        self.be.set_device(0)?;
        let n_tok = tokens.len();
        let h = self.cfg.hidden_size;
        let v = self.cfg.vocab_size;
        let lscale = self.lora.as_ref().ok_or("call init_lora first")?.scale();
        let streams = self.embed_streams(tokens);
        let (streams, saved) = v4_run_layers_train(
            &self.be,
            &mut self.scratch,
            &self.cfg,
            &self.rope_inv_freqs,
            &self.layers,
            0,
            streams,
            tokens,
            n_tok,
            self.lora.as_ref().map(|l| l.layers.as_slice()),
            lscale,
        )?;
        let (hidden, hc_head_saved) = self.hc_head.forward_inner(&streams, n_tok, true);
        let mut h_final = vec![0.0f32; n_tok * h];
        let mut inv_final = vec![0.0f32; n_tok];
        rmsnorm_rows(&hidden, &self.norm, n_tok, h, self.cfg.rms_norm_eps, &mut h_final, &mut inv_final);
        let logits = self.lm_head_fwd(&h_final, n_tok)?;
        let _ = v;
        Ok((logits, hidden, inv_final, V4TrainSaved { hc_head: hc_head_saved.unwrap(), layers: saved }))
    }

    fn backward_from_dlogits(
        &mut self,
        hidden: &[f32],
        inv_final: &[f32],
        saved: &V4TrainSaved,
        dlogits: &[f32],
        n_tok: usize,
        grads: &mut [CsaLoraLayer],
    ) -> BResult {
        self.be.set_device(0)?;
        let h = self.cfg.hidden_size;
        let lscale = self.lora.as_ref().ok_or("call init_lora first")?.scale();
        let dh_final = self.lm_head_bwd(dlogits, n_tok)?;
        let mut dh = vec![0.0f32; n_tok * h];
        rmsnorm_rows_bwd(hidden, &self.norm, inv_final, &dh_final, n_tok, h, &mut dh);

        let dstreams = self.hc_head.backward(&saved.hc_head, &dh, n_tok);
        let _ = v4_run_layers_backward_train(
            &self.be,
            &mut self.scratch,
            &self.cfg,
            &self.rope_inv_freqs,
            &self.layers,
            0,
            &saved.layers,
            dstreams,
            n_tok,
            self.lora.as_ref().map(|l| l.layers.as_slice()),
            grads,
            lscale,
            false,
        )?;
        Ok(())
    }

    /// Run one DeepSeek-V4 QLoRA SFT step (quantized forward + backward via `nf4_bwd`/`mxfp4_bwd` + AdamW).
    pub fn sft_step(&mut self, tokens: &[u32], targets: &[i32], lr: f32, weight_decay: f32) -> BResult<f32> {
        self.sft_step_batch(&[(tokens, targets)], lr, weight_decay)
    }

    /// Run one DeepSeek-V4 QLoRA SFT step accumulating gradients across a micro-batch.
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
        let mut grads = v4_lora_layers_zeros_like(&self.lora.as_ref().unwrap().layers);
        let scale = 1.0 / batch.len() as f32;
        let mut loss_sum = 0.0f32;
        let gpu_ce = self.lm_head_dev.is_some();
        for &(tokens, targets) in batch {
            if gpu_ce && targets.len() == tokens.len() {
                self.be.set_device(0)?;
                let n_tok = tokens.len();
                let n_valid = targets.iter().filter(|&&t| t != -100 && t >= 0 && (t as usize) < v).count();
                if n_valid == 0 {
                    continue;
                }
                let streams = self.embed_streams(tokens);
                let lora_sl = self.lora.as_ref().map(|l| l.layers.as_slice());
                let (streams, saved) = v4_run_layers_train(
                    &self.be, &mut self.scratch, &self.cfg, &self.rope_inv_freqs, &self.layers, 0,
                    streams, tokens, n_tok, lora_sl, lscale,
                )?;
                let (hidden, hc_head_saved) = self.hc_head.forward_inner(&streams, n_tok, true);
                let mut h_final = vec![0.0f32; n_tok * h];
                let mut inv_final = vec![0.0f32; n_tok];
                rmsnorm_rows(&hidden, &self.norm, n_tok, h, self.cfg.rms_norm_eps, &mut h_final, &mut inv_final);
                let d_x_norm = self.scratch.upload_slot(&self.be, 71, &h_final)?;
                let d_dh_final = self.scratch.slot(&self.be, 72, n_tok * h * 4)?;
                let w = -scale / (n_valid as f32);
                let weights = vec![w; n_tok];
                let logp = head_weighted_ce_bwd_dev(
                    &self.be, &mut self.scratch, d_x_norm, self.lm_head_dev.as_ref().unwrap(),
                    targets, &weights, n_tok, h, v, d_dh_final,
                )?;
                let loss = -logp.iter().map(|&x| x as f64).sum::<f64>() as f32 / (n_valid as f32);
                loss_sum += loss * scale;
                let dh_final: Vec<f32> = download(&self.be, d_dh_final, n_tok * h)?;
                let mut dh = vec![0.0f32; n_tok * h];
                rmsnorm_rows_bwd(&hidden, &self.norm, &inv_final, &dh_final, n_tok, h, &mut dh);
                let dstreams = self.hc_head.backward(hc_head_saved.as_ref().unwrap(), &dh, n_tok);
                let _ = v4_run_layers_backward_train(
                    &self.be, &mut self.scratch, &self.cfg, &self.rope_inv_freqs, &self.layers, 0,
                    &saved, dstreams, n_tok, lora_sl, &mut grads, lscale, false,
                )?;
            } else {
                let (logits, hidden, h_norm, saved) = self.forward_train(tokens)?;
                let (loss, mut dlogits) = cross_entropy(&logits, targets, v, -100);
                if batch.len() > 1 {
                    for g in &mut dlogits {
                        *g *= scale;
                    }
                }
                loss_sum += loss * scale;
                self.backward_from_dlogits(&hidden, &h_norm, &saved, &dlogits, tokens.len(), &mut grads)?;
            }
        }
        v4_adam_update_layers(
            &mut self.lora.as_mut().unwrap().layers,
            &grads,
            self.adam.as_mut().unwrap(),
            lr,
            weight_decay,
        );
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

    /// Exact Bradley-Terry DPO step accumulating gradients over a batch of preference pairs.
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
        let mut grads = v4_lora_layers_zeros_like(&self.lora.as_ref().unwrap().layers);
        let n_pairs = pairs.len() as f64;
        let mut st = DeepSeekDpoStats::default();
        let gpu_ce = self.lm_head_dev.is_some();
        for &(c_toks, c_tgs, r_toks, r_tgs, ref_c, ref_r) in pairs {
            if gpu_ce && c_tgs.len() == c_toks.len() && r_tgs.len() == r_toks.len() {
                self.be.set_device(0)?;
                let lora_sl = self.lora.as_ref().map(|l| l.layers.as_slice());

                // Forward chosen
                let nc = c_toks.len();
                let st_c = self.embed_streams(c_toks);
                let (st_c, sv_c) = v4_run_layers_train(
                    &self.be, &mut self.scratch, &self.cfg, &self.rope_inv_freqs, &self.layers, 0,
                    st_c, c_toks, nc, lora_sl, lscale,
                )?;
                let (hidden_c, hc_c) = self.hc_head.forward_inner(&st_c, nc, true);
                let mut hf_c = vec![0.0f32; nc * h];
                let mut inv_c = vec![0.0f32; nc];
                rmsnorm_rows(&hidden_c, &self.norm, nc, h, self.cfg.rms_norm_eps, &mut hf_c, &mut inv_c);
                let d_xnc = self.scratch.upload_slot(&self.be, 71, &hf_c)?;
                let lp_c = head_logprobs_dev(&self.be, &mut self.scratch, d_xnc, self.lm_head_dev.as_ref().unwrap(), c_tgs, nc, h, v)?;
                let pi_c: f64 = lp_c.iter().map(|&x| x as f64).sum();

                // Forward rejected
                let nr = r_toks.len();
                let st_r = self.embed_streams(r_toks);
                let (st_r, sv_r) = v4_run_layers_train(
                    &self.be, &mut self.scratch, &self.cfg, &self.rope_inv_freqs, &self.layers, 0,
                    st_r, r_toks, nr, lora_sl, lscale,
                )?;
                let (hidden_r, hc_r) = self.hc_head.forward_inner(&st_r, nr, true);
                let mut hf_r = vec![0.0f32; nr * h];
                let mut inv_r = vec![0.0f32; nr];
                rmsnorm_rows(&hidden_r, &self.norm, nr, h, self.cfg.rms_norm_eps, &mut hf_r, &mut inv_r);
                let d_xnr = self.scratch.upload_slot(&self.be, 71, &hf_r)?;
                let lp_r = head_logprobs_dev(&self.be, &mut self.scratch, d_xnr, self.lm_head_dev.as_ref().unwrap(), r_tgs, nr, h, v)?;
                let pi_r: f64 = lp_r.iter().map(|&x| x as f64).sum();

                let (loss, gc, gr) = dpo_pair_loss(pi_c, pi_r, ref_c, ref_r, beta, label_smoothing);
                let gc_s = (gc / n_pairs) as f32;
                let gr_s = (gr / n_pairs) as f32;
                let w_c: Vec<f32> = c_tgs.iter().map(|&t| if t != -100 && t >= 0 { gc_s } else { 0.0 }).collect();
                let w_r: Vec<f32> = r_tgs.iter().map(|&t| if t != -100 && t >= 0 { gr_s } else { 0.0 }).collect();

                for (hf, hid, inv, hc_sv, sv, tgs, wts, nt) in [
                    (&hf_c, &hidden_c, &inv_c, hc_c.as_ref().unwrap(), &sv_c, c_tgs, &w_c, nc),
                    (&hf_r, &hidden_r, &inv_r, hc_r.as_ref().unwrap(), &sv_r, r_tgs, &w_r, nr),
                ] {
                    let d_xn = self.scratch.upload_slot(&self.be, 71, hf)?;
                    let d_dhf = self.scratch.slot(&self.be, 72, nt * h * 4)?;
                    head_weighted_ce_bwd_dev(&self.be, &mut self.scratch, d_xn, self.lm_head_dev.as_ref().unwrap(), tgs, wts, nt, h, v, d_dhf)?;
                    let dh_final: Vec<f32> = download(&self.be, d_dhf, nt * h)?;
                    let mut dh = vec![0.0f32; nt * h];
                    rmsnorm_rows_bwd(hid, &self.norm, inv, &dh_final, nt, h, &mut dh);
                    let dstreams = self.hc_head.backward(hc_sv, &dh, nt);
                    let _ = v4_run_layers_backward_train(
                        &self.be, &mut self.scratch, &self.cfg, &self.rope_inv_freqs, &self.layers, 0,
                        sv, dstreams, nt, lora_sl, &mut grads, lscale, false,
                    )?;
                }

                let cr = beta * (pi_c - ref_c);
                let rjr = beta * (pi_r - ref_r);
                st.loss += loss / n_pairs;
                st.margin += (cr - rjr) / n_pairs;
                st.accuracy += if cr > rjr { 1.0 / n_pairs } else { 0.0 };
                st.chosen_reward += cr / n_pairs;
                st.rejected_reward += rjr / n_pairs;
            } else {
                let (logits_c, hidden_c, h_norm_c, saved_c) = self.forward_train(c_toks)?;
                let lp_c = logprobs_from_logits(&logits_c, c_tgs, v);
                let pi_c: f64 = lp_c.iter().map(|&x| x as f64).sum();

                let (logits_r, hidden_r, h_norm_r, saved_r) = self.forward_train(r_toks)?;
                let lp_r = logprobs_from_logits(&logits_r, r_tgs, v);
                let pi_r: f64 = lp_r.iter().map(|&x| x as f64).sum();

                let (loss, gc, gr) = dpo_pair_loss(pi_c, pi_r, ref_c, ref_r, beta, label_smoothing);
                let gc_s = (gc / n_pairs) as f32;
                let gr_s = (gr / n_pairs) as f32;
                let dlogp_c: Vec<f32> = c_tgs.iter().map(|&t| if t != -100 && t >= 0 { gc_s } else { 0.0 }).collect();
                let dlogp_r: Vec<f32> = r_tgs.iter().map(|&t| if t != -100 && t >= 0 { gr_s } else { 0.0 }).collect();

                let dlogits_c = dlogits_from_dlogp(&logits_c, c_tgs, &dlogp_c, v);
                self.backward_from_dlogits(&hidden_c, &h_norm_c, &saved_c, &dlogits_c, c_toks.len(), &mut grads)?;

                let dlogits_r = dlogits_from_dlogp(&logits_r, r_tgs, &dlogp_r, v);
                self.backward_from_dlogits(&hidden_r, &h_norm_r, &saved_r, &dlogits_r, r_toks.len(), &mut grads)?;

                let cr = beta * (pi_c - ref_c);
                let rjr = beta * (pi_r - ref_r);
                st.loss += loss / n_pairs;
                st.margin += (cr - rjr) / n_pairs;
                st.accuracy += if cr > rjr { 1.0 / n_pairs } else { 0.0 };
                st.chosen_reward += cr / n_pairs;
                st.rejected_reward += rjr / n_pairs;
            }
        }
        v4_adam_update_layers(
            &mut self.lora.as_mut().unwrap().layers,
            &grads,
            self.adam.as_mut().unwrap(),
            lr,
            weight_decay,
        );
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

        let mut grads = v4_lora_layers_zeros_like(&self.lora.as_ref().unwrap().layers);
        let mut loss_sum = 0.0f64;
        let mut kl_sum = 0.0f64;
        let mut clipped = 0usize;
        let mut total_tokens = 0usize;

        for idxs in group_grpo_sample_indices(samples, beta) {
            let s0 = &samples[idxs[0]];
            let (logits, hidden, h_norm, saved) = self.forward_train(s0.tokens)?;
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
                    self.backward_from_dlogits(&hidden, &h_norm, &saved, &dlogits, s0.tokens.len(), &mut grads)?;
                }
                total_tokens += grp_tokens;
            }
        }
        if total_tokens > 0 {
            v4_adam_update_layers(
                &mut self.lora.as_mut().unwrap().layers,
                &grads,
                self.adam.as_mut().unwrap(),
                lr,
                weight_decay,
            );
        }
        Ok(DeepSeekGrpoStats {
            loss: loss_sum,
            kl_mean: if total_tokens > 0 { kl_sum / total_tokens as f64 } else { 0.0 },
            clipped,
            tokens: total_tokens,
        })
    }
}

// ----------------------------------------------------------------------------------------------- DeepSeek-V4 Multi-GPU GPipe Runner

struct DeepSeekV4Stage<B: Backend> {
    be: B,
    device_id: usize,
    range: Range<usize>,
    layers: Vec<DevV4Layer>,
    allocs: Vec<DPtr>,
    scratch: DevScratch,
    lora: Option<Vec<CsaLoraLayer>>,
    adam: Option<AdamState>,
}

impl<B: Backend> Drop for DeepSeekV4Stage<B> {
    fn drop(&mut self) {
        let _ = self.be.set_device(self.device_id);
        self.scratch.free_all(&self.be);
        for &p in &self.allocs {
            self.be.free(p);
        }
    }
}

/// Multi-GPU GPipe layer-sharded runner for DeepSeek-V4 (passing mHC streams across stage boundaries).
pub struct DeepSeekV4PipeRunner<B: Backend> {
    pub cfg: DeepSeekV4Config,
    pub linear_format: LinearFormat,
    embed_tokens: Vec<f32>,
    stages: Vec<DeepSeekV4Stage<B>>,
    norm: Vec<f32>,
    hc_head: HcHead,
    lm_head: Vec<f32>,
    lm_head_dev: Option<DevLinear>,
    rope_inv_freqs: Vec<Vec<f32>>,
    lora_r: usize,
    lora_alpha: f32,
    lora_enabled: bool,
    lora_registry: DsLoraRegistry<DeepSeekV4Lora>,
    prefix_cache: DeepSeekPrefixCache,
}

impl<B: Backend> DeepSeekV4PipeRunner<B> {
    /// Load a DeepSeek-V4 `.hsfq` sharded evenly across `backends` (one backend per GPipe stage).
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

    /// Load a DeepSeek-V4 `.hsfq` sharded across explicit `devices` and optional `split` layer counts.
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
            return Err("gpipe v4: backends and devices must be non-empty and equal length".into());
        }
        let f = StFile::open(path)?;
        if f.metadata.get("format").map(|s| s.as_str()) != Some(HSFQ_DEEPSEEK_V4_FORMAT) {
            return Err(format!("{}: not a DeepSeek-V4 hsfq file", path.display()));
        }
        let cfg = DeepSeekV4Config::from_json_str(f.metadata.get("config_json").ok_or("hsfq: missing config_json")?)?;
        let linear_format = LinearFormat::parse(f.metadata.get("linear_format").map(|s| s.as_str()).unwrap_or("nf4"))?;
        let ranges = ranges_from_split(cfg.num_hidden_layers, backends.len(), split)?;

        let embed_tokens = f.read_f32("model.embed_tokens.weight")?;
        let norm = f.read_f32("model.norm.weight")?;
        let hc_head = read_hsfq_hc_head(&f, &cfg)?;

        let mut stages = Vec::with_capacity(backends.len());
        for ((be, &dev), range) in backends.into_iter().zip(devices.iter()).zip(ranges.into_iter()) {
            be.set_device(dev)?;
            let mut allocs = Vec::new();
            let mut layers = Vec::with_capacity(range.len());
            for li in range.clone() {
                layers.push(load_v4_layer_hsfq(&be, &f, &cfg, li, &mut allocs)?);
            }
            stages.push(DeepSeekV4Stage {
                be,
                device_id: dev,
                range,
                layers,
                allocs,
                scratch: DevScratch::new(),
                lora: None,
                adam: None,
            });
        }
        let last = stages.last_mut().ok_or("gpipe v4: no stages")?;
        last.be.set_device(last.device_id)?;
        let (lm_head, lm_head_dev) = if f.info("lm_head.weight").is_some() {
            if !last.be.is_exact() && linear_format != LinearFormat::F32 {
                let lin = read_hsfq_linear(&f, "lm_head.weight", cfg.vocab_size, cfg.hidden_size)?;
                let dev = DevLinear::upload(&last.be, &lin, &mut last.allocs)?;
                if dev.is_device() {
                    (Vec::new(), Some(dev))
                } else {
                    (lin.to_f32(), None)
                }
            } else {
                (f.read_f32("lm_head.weight")?, None)
            }
        } else if !last.be.is_exact() && linear_format != LinearFormat::F32 {
            let dev = DevLinear::from_f32_dense(&last.be, &embed_tokens, cfg.vocab_size, cfg.hidden_size, true, &mut last.allocs)?;
            (Vec::new(), Some(dev))
        } else {
            (embed_tokens.clone(), None)
        };

        let rope_inv_freqs: Vec<Vec<f32>> = (0..cfg.num_hidden_layers).map(|li| v4_rope_inv_freq_layer(&cfg, li)).collect();
        let mut runner = Self {
            cfg,
            linear_format,
            embed_tokens,
            stages,
            norm,
            hc_head,
            lm_head,
            lm_head_dev,
            rope_inv_freqs,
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

    /// Load a DeepSeek-V4 HF directory directly, quantizing and sharding evenly across `backends`.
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

    /// Load a DeepSeek-V4 HF directory sharded across explicit `devices` and optional `split` layer counts.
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
            return Err("gpipe v4: backends and devices must be non-empty and equal length".into());
        }
        let model = DeepSeekV4Model::load_hf_dir(dir)?;
        let cfg = model.cfg.clone();
        let ranges = ranges_from_split(cfg.num_hidden_layers, backends.len(), split)?;

        let mut stages = Vec::with_capacity(backends.len());
        for ((be, &dev), range) in backends.into_iter().zip(devices.iter()).zip(ranges.into_iter()) {
            be.set_device(dev)?;
            let mut allocs = Vec::new();
            let mut layers = Vec::with_capacity(range.len());
            for li in range.clone() {
                layers.push(load_v4_layer_model(&be, &cfg, &model.layers[li], fmt, &mut allocs)?);
            }
            stages.push(DeepSeekV4Stage {
                be,
                device_id: dev,
                range,
                layers,
                allocs,
                scratch: DevScratch::new(),
                lora: None,
                adam: None,
            });
        }

        let last = stages.last_mut().ok_or("gpipe v4: no stages")?;
        last.be.set_device(last.device_id)?;
        let (lm_head, lm_head_dev) = if !last.be.is_exact() && fmt != LinearFormat::F32 {
            let dev = DevLinear::from_f32_dense(&last.be, &model.lm_head, cfg.vocab_size, cfg.hidden_size, true, &mut last.allocs)?;
            (Vec::new(), Some(dev))
        } else {
            (model.lm_head, None)
        };
        let rope_inv_freqs: Vec<Vec<f32>> = (0..cfg.num_hidden_layers).map(|li| v4_rope_inv_freq_layer(&cfg, li)).collect();
        let mut runner = Self {
            cfg,
            linear_format: fmt,
            embed_tokens: model.embed_tokens,
            stages,
            norm: model.norm,
            hc_head: model.hc_head,
            lm_head,
            lm_head_dev,
            rope_inv_freqs,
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
    }

    /// Total quantized linear layers across all stages.
    pub fn quantized_linear_count(&self) -> usize {
        self.stages.iter().map(|s| count_v4_quantized_layers(&s.layers)).sum()
    }

    /// Initialize QLoRA adapters + per-stage AdamW state (identical RNG order to single-device runner).
    pub fn init_lora(&mut self, r: usize, alpha: f32, seed: u64) {
        let mut rng = Rng::new(seed);
        let full = DeepSeekV4Lora::init(&self.cfg, r, alpha, &mut rng);
        self.lora_r = r;
        self.lora_alpha = alpha;
        self.lora_enabled = true;
        let id = self.lora_registry.allocate_ephemeral_id();
        self.lora_registry.set_active(id, None);
        for st in &mut self.stages {
            let slice = full.layers[st.range.clone()].to_vec();
            let total = v4_lora_layers_numel(&slice);
            st.lora = Some(slice);
            st.adam = Some(AdamState::new(total));
        }
        self.prefix_cache.clear();
    }

    pub fn set_lora_enabled(&mut self, enabled: bool) {
        self.lora_enabled = enabled;
    }

    /// Register a named LoRA adapter in memory for zero-reload hot-swapping across all GPipe stages.
    pub fn register_lora_adapter(&mut self, name: &str, path: &Path) -> Result<u64, String> {
        let set = load_v4_lora_file(path, &self.cfg)?;
        self.lora_registry.register(name, set)
    }

    /// Hot-swap the active LoRA adapter in memory across all GPipe stages (`None` / `"base"` disables LoRA with `adapter_id = 0`).
    pub fn select_lora_adapter(&mut self, name: Option<&str>) -> Result<u64, String> {
        match name.map(str::trim).filter(|s| !s.is_empty()) {
            None | Some("base") => {
                self.lora_enabled = false;
                self.lora_registry.set_active(0, None);
                Ok(0)
            }
            Some(n) => {
                let (id, adapter) = self
                    .lora_registry
                    .get(n)
                    .ok_or_else(|| format!("unknown DeepSeek-V4 pipe LoRA adapter '{n}'"))?;
                if self.lora_registry.active_id() == id && self.lora_enabled && self.lora_r > 0 {
                    return Ok(id);
                }
                let r = adapter.r;
                let alpha = adapter.alpha;
                let stage_slices: Vec<Vec<CsaLoraLayer>> = self
                    .stages
                    .iter()
                    .map(|st| adapter.layers[st.range.clone()].to_vec())
                    .collect();
                self.lora_r = r;
                self.lora_alpha = alpha;
                self.lora_enabled = true;
                for (st, slice) in self.stages.iter_mut().zip(stage_slices.into_iter()) {
                    st.lora = Some(slice);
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

    pub fn lora_snapshot(&self) -> Option<DeepSeekV4Lora> {
        if self.lora_r == 0 || self.stages.iter().any(|s| s.lora.is_none()) {
            return None;
        }
        let mut layers = Vec::with_capacity(self.cfg.num_hidden_layers);
        for st in &self.stages {
            layers.extend_from_slice(st.lora.as_ref().unwrap());
        }
        Some(DeepSeekV4Lora { r: self.lora_r, alpha: self.lora_alpha, layers })
    }

    pub fn set_lora_snapshot(&mut self, set: &DeepSeekV4Lora) -> Result<(), String> {
        if set.layers.len() != self.cfg.num_hidden_layers {
            return Err("gpipe v4: lora snapshot layer count mismatch".into());
        }
        self.lora_r = set.r;
        self.lora_alpha = set.alpha;
        for st in &mut self.stages {
            let slice = set.layers[st.range.clone()].to_vec();
            let total = v4_lora_layers_numel(&slice);
            if st.adam.as_ref().map_or(true, |a| a.m.len() != total) {
                st.adam = Some(AdamState::new(total));
            }
            st.lora = Some(slice);
        }
        Ok(())
    }

    pub fn save_lora(&self, path: &Path) -> Result<(), String> {
        let snap = self.lora_snapshot().ok_or("save_lora: LoRA not initialized")?;
        save_v4_lora_file(path, &self.cfg, snap.r, snap.alpha, &snap.layers)
    }

    pub fn load_lora(&mut self, path: &Path) -> Result<(), String> {
        let set = load_v4_lora_file(path, &self.cfg)?;
        self.lora_r = set.r;
        self.lora_alpha = set.alpha;
        self.lora_enabled = true;
        let id = self.lora_registry.allocate_ephemeral_id();
        self.lora_registry.set_active(id, None);
        for st in &mut self.stages {
            let slice = set.layers[st.range.clone()].to_vec();
            let total = v4_lora_layers_numel(&slice);
            st.lora = Some(slice);
            st.adam = Some(AdamState::new(total));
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
        self.hc_head.forward(streams, n_tok)
    }

    fn lm_head_fwd(&mut self, x_norm: &[f32], m: usize) -> BResult<Vec<f32>> {
        if let Some(ref dev) = self.lm_head_dev {
            let last = self.stages.last_mut().ok_or("gpipe v4: no stages")?;
            last.be.set_device(last.device_id)?;
            return dev.forward(&last.be, &mut last.scratch, x_norm, m);
        }
        let mut logits = vec![0.0f32; m * self.cfg.vocab_size];
        sgemm(false, true, m, self.cfg.vocab_size, self.cfg.hidden_size, 1.0, x_norm, &self.lm_head, 0.0, &mut logits);
        Ok(logits)
    }

    fn lm_head_bwd(&mut self, dlogits: &[f32], m: usize) -> BResult<Vec<f32>> {
        let h = self.cfg.hidden_size;
        let mut dh = vec![0.0f32; m * h];
        if let Some(ref dev) = self.lm_head_dev {
            let last = self.stages.last_mut().ok_or("gpipe v4: no stages")?;
            last.be.set_device(last.device_id)?;
            dev.backward_dx(&last.be, &mut last.scratch, dlogits, m, &mut dh)?;
            return Ok(dh);
        }
        sgemm(false, false, m, h, self.cfg.vocab_size, 1.0, dlogits, &self.lm_head, 0.0, &mut dh);
        Ok(dh)
    }

    /// Full-sequence sharded forward pass across all GPipe stages (passing mHC streams across boundaries).
    pub fn forward(&mut self, tokens: &[u32]) -> BResult<Vec<f32>> {
        let n_tok = tokens.len();
        let h = self.cfg.hidden_size;
        let mut streams = self.embed_streams(tokens);
        let lscale = self.lora_scale();
        for st in &mut self.stages {
            st.be.set_device(st.device_id)?;
            let lora_sl = if self.lora_enabled { st.lora.as_deref() } else { None };
            streams = v4_run_layers_infer(
                &st.be, &mut st.scratch, &self.cfg, &self.rope_inv_freqs, &st.layers, st.range.start,
                streams, tokens, n_tok, lora_sl, lscale, None,
            )?;
        }
        let hidden = self.collapse_streams(&streams, n_tok);
        let mut x_norm = vec![0.0f32; n_tok * h];
        let mut inv = vec![0.0f32; n_tok];
        rmsnorm_rows(&hidden, &self.norm, n_tok, h, self.cfg.rms_norm_eps, &mut x_norm, &mut inv);
        let mut logits = self.lm_head_fwd(&x_norm, n_tok)?;
        let _ = &mut logits;
        Ok(logits)
    }

    /// Sharded forward pass returning `(logits [n_tok, vocab], target_logprobs [targets.len()])`.
    pub fn forward_logits_and_logprobs(&mut self, tokens: &[u32], targets: &[i32]) -> BResult<(Vec<f32>, Vec<f32>)> {
        let logits = self.forward(tokens)?;
        let lp = logprobs_from_logits(&logits, targets, self.cfg.vocab_size);
        Ok((logits, lp))
    }

    /// Sharded forward pass returning only per-token target log-probabilities (on-GPU `ce_rows`, zero logits D2H).
    pub fn forward_logprobs(&mut self, tokens: &[u32], targets: &[i32]) -> BResult<Vec<f32>> {
        if self.lm_head_dev.is_none() {
            return Ok(self.forward_logits_and_logprobs(tokens, targets)?.1);
        }
        let n_tok = tokens.len();
        let h = self.cfg.hidden_size;
        let mut streams = self.embed_streams(tokens);
        let lscale = self.lora_scale();
        for st in &mut self.stages {
            st.be.set_device(st.device_id)?;
            let lora_sl = if self.lora_enabled { st.lora.as_deref() } else { None };
            streams = v4_run_layers_infer(
                &st.be, &mut st.scratch, &self.cfg, &self.rope_inv_freqs, &st.layers, st.range.start,
                streams, tokens, n_tok, lora_sl, lscale, None,
            )?;
        }
        let hidden = self.collapse_streams(&streams, n_tok);
        let mut x_norm = vec![0.0f32; n_tok * h];
        let mut inv = vec![0.0f32; n_tok];
        rmsnorm_rows(&hidden, &self.norm, n_tok, h, self.cfg.rms_norm_eps, &mut x_norm, &mut inv);
        let last = self.stages.last_mut().ok_or("gpipe v4: no stages")?;
        last.be.set_device(last.device_id)?;
        let d_x_norm = last.scratch.upload_slot(&last.be, 71, &x_norm)?;
        let dev = self.lm_head_dev.as_ref().unwrap();
        head_logprobs_dev(&last.be, &mut last.scratch, d_x_norm, dev, targets, n_tok, h, self.cfg.vocab_size)
    }

    /// Incremental sharded forward pass using compressed `CsaKvCache`.
    pub fn forward_with_cache(&mut self, tokens: &[u32], cache: &mut CsaKvCache) -> BResult<Vec<f32>> {
        self.forward_with_cache_inner(tokens, cache, false)
    }

    fn forward_with_cache_inner(&mut self, tokens: &[u32], cache: &mut CsaKvCache, last_only: bool) -> BResult<Vec<f32>> {
        let n_tok = tokens.len();
        if n_tok == 0 {
            return Ok(Vec::new());
        }
        if cache.seq_len > 0 && n_tok > 1 {
            let mut out = if last_only { Vec::new() } else { Vec::with_capacity(n_tok * self.cfg.vocab_size) };
            for i in 0..n_tok {
                let want = !last_only || i + 1 == n_tok;
                let step = self.forward_with_cache_inner(&tokens[i..i + 1], cache, want)?;
                if want {
                    if last_only {
                        out = step;
                    } else {
                        out.extend_from_slice(&step);
                    }
                }
            }
            return Ok(out);
        }
        let h = self.cfg.hidden_size;
        let mut streams = self.embed_streams(tokens);
        let lscale = self.lora_scale();
        for st in &mut self.stages {
            st.be.set_device(st.device_id)?;
            let lora_sl = if self.lora_enabled { st.lora.as_deref() } else { None };
            streams = v4_run_layers_infer(
                &st.be, &mut st.scratch, &self.cfg, &self.rope_inv_freqs, &st.layers, st.range.start,
                streams, tokens, n_tok, lora_sl, lscale, Some(cache),
            )?;
        }
        cache.advance(n_tok);
        let hidden = self.collapse_streams(&streams, n_tok);
        let (rows_h, m_out) = if last_only {
            (&hidden[(n_tok - 1) * h..], 1usize)
        } else {
            (hidden.as_slice(), n_tok)
        };
        let mut x_norm = vec![0.0f32; m_out * h];
        let mut inv = vec![0.0f32; m_out];
        rmsnorm_rows(rows_h, &self.norm, m_out, h, self.cfg.rms_norm_eps, &mut x_norm, &mut inv);
        let logits = self.lm_head_fwd(&x_norm, m_out)?;
        Ok(logits)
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
            return Err("deepseek_v4 pipe runner: empty prompt".into());
        }
        if max_new == 0 {
            return Ok(Vec::new());
        }
        let v = self.cfg.vocab_size;
        let mut cache = CsaKvCache::new(&self.cfg);
        let mut rng = Rng::new(seed);
        let mut history: Vec<i32> = prompt.iter().map(|&t| t as i32).collect();
        let mut logits = self.forward_with_cache_inner(prompt, &mut cache, true)?;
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
            return Err("deepseek_v4 pipe runner: empty prompt".into());
        }
        if max_new == 0 {
            return Ok(Vec::new());
        }
        let v = self.cfg.vocab_size;
        let adapter_id = self.active_adapter_id();
        let (mut cache, mut logits) = match self.prefix_cache.longest_prefix_match_for(adapter_id, prompt) {
            Some((matched_len, DeepSeekPrefixState::V4(mut cached), exact_logits)) => {
                if matched_len == prompt.len() {
                    if let Some(last_l) = exact_logits {
                        (cached, last_l)
                    } else {
                        let l = self.forward_with_cache_inner(&prompt[matched_len - 1..], &mut cached, true)?;
                        (cached, l)
                    }
                } else {
                    let l = self.forward_with_cache_inner(&prompt[matched_len..], &mut cached, true)?;
                    (cached, l)
                }
            }
            _ => {
                let mut fresh = CsaKvCache::new(&self.cfg);
                let l = self.forward_with_cache_inner(prompt, &mut fresh, true)?;
                (fresh, l)
            }
        };
        let prompt_last_logits = logits[logits.len() - v..].to_vec();
        self.prefix_cache.insert_for(
            adapter_id,
            prompt.to_vec(),
            DeepSeekPrefixState::V4(cache.clone()),
            prompt_last_logits,
        );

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
                logits = self.forward_with_cache(&[next], &mut cache)?;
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
                DeepSeekPrefixState::V4(cache),
                end_last_logits,
            );
        }
        Ok(generated)
    }

    fn forward_train_stages(&mut self, tokens: &[u32]) -> BResult<(Vec<f32>, Vec<f32>, Vec<f32>, V4PipeSaved)> {
        if self.lora_r == 0 {
            return Err("gpipe v4: call init_lora first".into());
        }
        let n_tok = tokens.len();
        let h = self.cfg.hidden_size;
        let v = self.cfg.vocab_size;
        let lscale = self.lora_alpha / self.lora_r as f32;
        let mut streams = self.embed_streams(tokens);
        let mut stage_saved = Vec::with_capacity(self.stages.len());
        for st in &mut self.stages {
            st.be.set_device(st.device_id)?;
            let (st_out, saved) = v4_run_layers_train(
                &st.be,
                &mut st.scratch,
                &self.cfg,
                &self.rope_inv_freqs,
                &st.layers,
                st.range.start,
                streams,
                tokens,
                n_tok,
                st.lora.as_deref(),
                lscale,
            )?;
            streams = st_out;
            stage_saved.push(saved);
        }
        let (hidden, hc_head_saved) = self.hc_head.forward_inner(&streams, n_tok, true);
        let mut h_final = vec![0.0f32; n_tok * h];
        let mut inv_final = vec![0.0f32; n_tok];
        rmsnorm_rows(&hidden, &self.norm, n_tok, h, self.cfg.rms_norm_eps, &mut h_final, &mut inv_final);
        let logits = self.lm_head_fwd(&h_final, n_tok)?;
        let _ = v;
        Ok((logits, hidden, inv_final, V4PipeSaved { hc_head: hc_head_saved.unwrap(), stages: stage_saved }))
    }

    fn backward_train_stages(
        &mut self,
        hidden: &[f32],
        inv_final: &[f32],
        stage_saved: &V4PipeSaved,
        dlogits: &[f32],
        n_tok: usize,
        stage_grads: &mut [Vec<CsaLoraLayer>],
    ) -> BResult {
        let h = self.cfg.hidden_size;
        let v = self.cfg.vocab_size;
        let _ = v;
        let lscale = self.lora_alpha / self.lora_r as f32;
        let dh_final = self.lm_head_bwd(dlogits, n_tok)?;
        let mut dh = vec![0.0f32; n_tok * h];
        rmsnorm_rows_bwd(hidden, &self.norm, inv_final, &dh_final, n_tok, h, &mut dh);

        let mut dstreams = self.hc_head.backward(&stage_saved.hc_head, &dh, n_tok);

        for si in (0..self.stages.len()).rev() {
            let st = &mut self.stages[si];
            st.be.set_device(st.device_id)?;
            dstreams = v4_run_layers_backward_train(
                &st.be,
                &mut st.scratch,
                &self.cfg,
                &self.rope_inv_freqs,
                &st.layers,
                st.range.start,
                &stage_saved.stages[si],
                dstreams,
                n_tok,
                st.lora.as_deref(),
                &mut stage_grads[si],
                lscale,
                si > 0,
            )?;
        }
        Ok(())
    }

    fn zero_stage_grads(&self) -> Result<Vec<Vec<CsaLoraLayer>>, String> {
        let mut out = Vec::with_capacity(self.stages.len());
        for st in &self.stages {
            let l = st.lora.as_ref().ok_or("gpipe v4: call init_lora first")?;
            out.push(v4_lora_layers_zeros_like(l));
        }
        Ok(out)
    }

    fn apply_stage_adam(&mut self, stage_grads: &[Vec<CsaLoraLayer>], lr: f32, weight_decay: f32) {
        for (st, g) in self.stages.iter_mut().zip(stage_grads.iter()) {
            v4_adam_update_layers(
                st.lora.as_mut().unwrap(),
                g,
                st.adam.as_mut().unwrap(),
                lr,
                weight_decay,
            );
        }
    }

    /// Run one GPipe sharded DeepSeek-V4 SFT step.
    pub fn sft_step(&mut self, tokens: &[u32], targets: &[i32], lr: f32, weight_decay: f32) -> BResult<f32> {
        self.sft_step_batch(&[(tokens, targets)], lr, weight_decay)
    }

    /// Run one GPipe sharded DeepSeek-V4 SFT step with micro-batch gradient accumulation across stages.
    pub fn sft_step_batch(&mut self, batch: &[(&[u32], &[i32])], lr: f32, weight_decay: f32) -> BResult<f32> {
        if batch.is_empty() {
            return Err("gpipe v4 sft_step_batch: empty batch".into());
        }
        let h = self.cfg.hidden_size;
        let v = self.cfg.vocab_size;
        let lscale = self.lora_alpha / self.lora_r as f32;
        let mut stage_grads = self.zero_stage_grads()?;
        let scale = 1.0 / batch.len() as f32;
        let mut loss_sum = 0.0f32;
        let gpu_ce = self.lm_head_dev.is_some();
        for &(tokens, targets) in batch {
            if gpu_ce && targets.len() == tokens.len() {
                let n_tok = tokens.len();
                let n_valid = targets.iter().filter(|&&t| t != -100 && t >= 0 && (t as usize) < v).count();
                if n_valid == 0 {
                    continue;
                }
                let mut streams = self.embed_streams(tokens);
                let mut stage_saved = Vec::with_capacity(self.stages.len());
                for st in &mut self.stages {
                    st.be.set_device(st.device_id)?;
                    let (st_out, saved) = v4_run_layers_train(
                        &st.be, &mut st.scratch, &self.cfg, &self.rope_inv_freqs, &st.layers,
                        st.range.start, streams, tokens, n_tok, st.lora.as_deref(), lscale,
                    )?;
                    streams = st_out;
                    stage_saved.push(saved);
                }
                let (hidden, hc_head_saved) = self.hc_head.forward_inner(&streams, n_tok, true);
                let mut h_final = vec![0.0f32; n_tok * h];
                let mut inv_final = vec![0.0f32; n_tok];
                rmsnorm_rows(&hidden, &self.norm, n_tok, h, self.cfg.rms_norm_eps, &mut h_final, &mut inv_final);
                let last = self.stages.last_mut().ok_or("gpipe v4: no stages")?;
                last.be.set_device(last.device_id)?;
                let d_x_norm = last.scratch.upload_slot(&last.be, 71, &h_final)?;
                let d_dh_final = last.scratch.slot(&last.be, 72, n_tok * h * 4)?;
                let w = -scale / (n_valid as f32);
                let weights = vec![w; n_tok];
                let logp = head_weighted_ce_bwd_dev(
                    &last.be, &mut last.scratch, d_x_norm, self.lm_head_dev.as_ref().unwrap(),
                    targets, &weights, n_tok, h, v, d_dh_final,
                )?;
                let loss = -logp.iter().map(|&x| x as f64).sum::<f64>() as f32 / (n_valid as f32);
                loss_sum += loss * scale;
                let dh_final: Vec<f32> = download(&last.be, d_dh_final, n_tok * h)?;
                let mut dh = vec![0.0f32; n_tok * h];
                rmsnorm_rows_bwd(&hidden, &self.norm, &inv_final, &dh_final, n_tok, h, &mut dh);
                let mut dstreams = self.hc_head.backward(hc_head_saved.as_ref().unwrap(), &dh, n_tok);
                for si in (0..self.stages.len()).rev() {
                    let st = &mut self.stages[si];
                    st.be.set_device(st.device_id)?;
                    dstreams = v4_run_layers_backward_train(
                        &st.be, &mut st.scratch, &self.cfg, &self.rope_inv_freqs, &st.layers,
                        st.range.start, &stage_saved[si], dstreams, n_tok, st.lora.as_deref(),
                        &mut stage_grads[si], lscale, si > 0,
                    )?;
                }
            } else {
                let (logits, hidden, h_norm, stage_saved) = self.forward_train_stages(tokens)?;
                let (loss, mut dlogits) = cross_entropy(&logits, targets, v, -100);
                if batch.len() > 1 {
                    for g in &mut dlogits {
                        *g *= scale;
                    }
                }
                loss_sum += loss * scale;
                self.backward_train_stages(&hidden, &h_norm, &stage_saved, &dlogits, tokens.len(), &mut stage_grads)?;
            }
        }
        self.apply_stage_adam(&stage_grads, lr, weight_decay);
        Ok(loss_sum)
    }

    /// Run one GPipe sharded DeepSeek-V4 Bradley-Terry DPO step.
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

    /// Run one GPipe sharded DeepSeek-V4 Bradley-Terry DPO step with micro-batch gradient accumulation.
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
            return Err("gpipe v4 dpo_step_batch: empty pairs".into());
        }
        let h = self.cfg.hidden_size;
        let v = self.cfg.vocab_size;
        let lscale = self.lora_alpha / self.lora_r as f32;
        let mut stage_grads = self.zero_stage_grads()?;
        let n_pairs = pairs.len() as f64;
        let mut st = DeepSeekDpoStats::default();
        let gpu_ce = self.lm_head_dev.is_some();
        for &(c_toks, c_tgs, r_toks, r_tgs, ref_c, ref_r) in pairs {
            if gpu_ce && c_tgs.len() == c_toks.len() && r_tgs.len() == r_toks.len() {
                // Forward chosen (logp only, no logits D2H)
                let nc = c_toks.len();
                let mut st_c = self.embed_streams(c_toks);
                let mut sv_c = Vec::with_capacity(self.stages.len());
                for stg in &mut self.stages {
                    stg.be.set_device(stg.device_id)?;
                    let (out, sv) = v4_run_layers_train(
                        &stg.be, &mut stg.scratch, &self.cfg, &self.rope_inv_freqs, &stg.layers,
                        stg.range.start, st_c, c_toks, nc, stg.lora.as_deref(), lscale,
                    )?;
                    st_c = out;
                    sv_c.push(sv);
                }
                let (hidden_c, hc_c) = self.hc_head.forward_inner(&st_c, nc, true);
                let mut hf_c = vec![0.0f32; nc * h];
                let mut inv_c = vec![0.0f32; nc];
                rmsnorm_rows(&hidden_c, &self.norm, nc, h, self.cfg.rms_norm_eps, &mut hf_c, &mut inv_c);
                let lp_c = {
                    let last = self.stages.last_mut().ok_or("gpipe v4: no stages")?;
                    last.be.set_device(last.device_id)?;
                    let d_xn = last.scratch.upload_slot(&last.be, 71, &hf_c)?;
                    head_logprobs_dev(&last.be, &mut last.scratch, d_xn, self.lm_head_dev.as_ref().unwrap(), c_tgs, nc, h, v)?
                };
                let pi_c: f64 = lp_c.iter().map(|&x| x as f64).sum();

                // Forward rejected (logp only, no logits D2H)
                let nr = r_toks.len();
                let mut st_r = self.embed_streams(r_toks);
                let mut sv_r = Vec::with_capacity(self.stages.len());
                for stg in &mut self.stages {
                    stg.be.set_device(stg.device_id)?;
                    let (out, sv) = v4_run_layers_train(
                        &stg.be, &mut stg.scratch, &self.cfg, &self.rope_inv_freqs, &stg.layers,
                        stg.range.start, st_r, r_toks, nr, stg.lora.as_deref(), lscale,
                    )?;
                    st_r = out;
                    sv_r.push(sv);
                }
                let (hidden_r, hc_r) = self.hc_head.forward_inner(&st_r, nr, true);
                let mut hf_r = vec![0.0f32; nr * h];
                let mut inv_r = vec![0.0f32; nr];
                rmsnorm_rows(&hidden_r, &self.norm, nr, h, self.cfg.rms_norm_eps, &mut hf_r, &mut inv_r);
                let lp_r = {
                    let last = self.stages.last_mut().ok_or("gpipe v4: no stages")?;
                    last.be.set_device(last.device_id)?;
                    let d_xn = last.scratch.upload_slot(&last.be, 71, &hf_r)?;
                    head_logprobs_dev(&last.be, &mut last.scratch, d_xn, self.lm_head_dev.as_ref().unwrap(), r_tgs, nr, h, v)?
                };
                let pi_r: f64 = lp_r.iter().map(|&x| x as f64).sum();

                let (loss, gc, gr) = dpo_pair_loss(pi_c, pi_r, ref_c, ref_r, beta, label_smoothing);
                let gc_s = (gc / n_pairs) as f32;
                let gr_s = (gr / n_pairs) as f32;
                let w_c: Vec<f32> = c_tgs.iter().map(|&t| if t != -100 && t >= 0 { gc_s } else { 0.0 }).collect();
                let w_r: Vec<f32> = r_tgs.iter().map(|&t| if t != -100 && t >= 0 { gr_s } else { 0.0 }).collect();

                for (hf, hid, inv, hc_sv, sv_all, tgs, wts, nt) in [
                    (&hf_c, &hidden_c, &inv_c, hc_c.as_ref().unwrap(), &sv_c, c_tgs, &w_c, nc),
                    (&hf_r, &hidden_r, &inv_r, hc_r.as_ref().unwrap(), &sv_r, r_tgs, &w_r, nr),
                ] {
                    let dh_final: Vec<f32> = {
                        let last = self.stages.last_mut().ok_or("gpipe v4: no stages")?;
                        last.be.set_device(last.device_id)?;
                        let d_xn = last.scratch.upload_slot(&last.be, 71, hf)?;
                        let d_dhf = last.scratch.slot(&last.be, 72, nt * h * 4)?;
                        head_weighted_ce_bwd_dev(&last.be, &mut last.scratch, d_xn, self.lm_head_dev.as_ref().unwrap(), tgs, wts, nt, h, v, d_dhf)?;
                        download(&last.be, d_dhf, nt * h)?
                    };
                    let mut dh = vec![0.0f32; nt * h];
                    rmsnorm_rows_bwd(hid, &self.norm, inv, &dh_final, nt, h, &mut dh);
                    let mut dstreams = self.hc_head.backward(hc_sv, &dh, nt);
                    for si in (0..self.stages.len()).rev() {
                        let stg = &mut self.stages[si];
                        stg.be.set_device(stg.device_id)?;
                        dstreams = v4_run_layers_backward_train(
                            &stg.be, &mut stg.scratch, &self.cfg, &self.rope_inv_freqs, &stg.layers,
                            stg.range.start, &sv_all[si], dstreams, nt, stg.lora.as_deref(),
                            &mut stage_grads[si], lscale, si > 0,
                        )?;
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
                let (logits_c, hidden_c, h_norm_c, saved_c) = self.forward_train_stages(c_toks)?;
                let lp_c = logprobs_from_logits(&logits_c, c_tgs, v);
                let pi_c: f64 = lp_c.iter().map(|&x| x as f64).sum();

                let (logits_r, hidden_r, h_norm_r, saved_r) = self.forward_train_stages(r_toks)?;
                let lp_r = logprobs_from_logits(&logits_r, r_tgs, v);
                let pi_r: f64 = lp_r.iter().map(|&x| x as f64).sum();

                let (loss, gc, gr) = dpo_pair_loss(pi_c, pi_r, ref_c, ref_r, beta, label_smoothing);
                let gc_s = (gc / n_pairs) as f32;
                let gr_s = (gr / n_pairs) as f32;
                let dlogp_c: Vec<f32> = c_tgs.iter().map(|&t| if t != -100 && t >= 0 { gc_s } else { 0.0 }).collect();
                let dlogp_r: Vec<f32> = r_tgs.iter().map(|&t| if t != -100 && t >= 0 { gr_s } else { 0.0 }).collect();

                let dlogits_c = dlogits_from_dlogp(&logits_c, c_tgs, &dlogp_c, v);
                self.backward_train_stages(&hidden_c, &h_norm_c, &saved_c, &dlogits_c, c_toks.len(), &mut stage_grads)?;

                let dlogits_r = dlogits_from_dlogp(&logits_r, r_tgs, &dlogp_r, v);
                self.backward_train_stages(&hidden_r, &h_norm_r, &saved_r, &dlogits_r, r_toks.len(), &mut stage_grads)?;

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

    /// Run one GPipe sharded DeepSeek-V4 clipped GRPO step across grouped completions.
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
            let (logits, hidden, h_norm, saved) = self.forward_train_stages(s0.tokens)?;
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
                    self.backward_train_stages(&hidden, &h_norm, &saved, &dlogits, s0.tokens.len(), &mut stage_grads)?;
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

