//! Native CUDA kernels and pure-Rust CPU reference implementations for DeepSeek-V3 (MLA)
//! and DeepSeek-V4 (mHC Sinkhorn–Knopp, `sqrtsoftplus` + `tid2eid` Hash-Routing MoE,
//! CSA + Lightning Indexer sparse causal attention).
//!
//! C ABI: `cpp/helium_deepseek_api.h`, CUDA implementation: `cpp/helium_deepseek.cu` +
//! `cpp/helium_deepseek.cuh`. Without the `cuda` feature (or with `HSF_CUDA_STUBS=1`), the C
//! entry points link against C++ stubs returning `0` ("unsupported").

use std::cmp::Ordering;

#[cfg(feature = "cuda")]
use crate::qlora::{ql_check_len, ql_rc, CudaBuf, CudaScalar};

unsafe extern "C" {
    pub fn hsf_ds_sinkhorn_mhc_fwd(
        streams: *const f32,
        proj: *const f32,
        base: *const f32,
        scale_pre: f32,
        scale_post: f32,
        scale_res: f32,
        sublayer_out: *const f32,
        sub_in_out: *mut f32,
        streams_out: *mut f32,
        h_pre_out: *mut f32,
        h_post_inout: *mut f32,
        h_res_inout: *mut f32,
        seq: i32,
        hc_mult: i32,
        hidden: i32,
        sinkhorn_iters: i32,
        eps: f32,
    ) -> i32;

    pub fn hsf_ds_route_sqrtsoftplus(
        logits: *const f32,
        bias: *const f32,
        scores_out: *mut f32,
        topk_idx: *mut i32,
        topk_weights: *mut f32,
        tokens: i32,
        n_experts: i32,
        top_k: i32,
        norm_topk_prob: i32,
        routed_scaling_factor: f32,
    ) -> i32;

    pub fn hsf_ds_route_hash(
        logits: *const f32,
        token_ids: *const i32,
        tid2eid: *const i64,
        scores_out: *mut f32,
        topk_idx: *mut i32,
        topk_weights: *mut f32,
        tokens: i32,
        vocab_size: i32,
        n_experts: i32,
        top_k: i32,
        norm_topk_prob: i32,
        routed_scaling_factor: f32,
    ) -> i32;

    pub fn hsf_ds_csa_attn_fwd(
        q_nope: *const f32,
        q_rope: *const f32,
        k_nope: *const f32,
        k_pe: *const f32,
        v: *const f32,
        sparse_idx: *const i32,
        sparse_len: *const i32,
        out: *mut f32,
        lse_out: *mut f32,
        n_q: i32,
        total_kv: i32,
        start_pos: i32,
        n_heads: i32,
        n_kv_heads: i32,
        nope_dim: i32,
        rope_dim: i32,
        v_dim: i32,
        index_topk: i32,
        scale: f32,
    ) -> i32;

    pub fn hsf_ds_sinkhorn_mhc_bwd(
        streams: *const f32,
        proj: *const f32,
        base: *const f32,
        norm_x: *const f32,
        scale_pre: f32,
        scale_post: f32,
        scale_res: f32,
        sublayer_out: *const f32,
        dstreams_out: *const f32,
        dsub_in: *const f32,
        h_pre_in: *const f32,
        h_post_in: *const f32,
        h_res_in: *const f32,
        dx_streams: *mut f32,
        dsub_out: *mut f32,
        dproj_out: *mut f32,
        dbase: *mut f32,
        dfn: *mut f32,
        dscale: *mut f32,
        seq: i32,
        hc_mult: i32,
        hidden: i32,
        sinkhorn_iters: i32,
        eps: f32,
    ) -> i32;

    pub fn hsf_ds_csa_attn_bwd(
        q_nope: *const f32,
        q_rope: *const f32,
        k_nope: *const f32,
        k_pe: *const f32,
        v: *const f32,
        out: *const f32,
        lse: *const f32,
        dout: *const f32,
        sparse_idx: *const i32,
        sparse_len: *const i32,
        dq_nope: *mut f32,
        dq_rope: *mut f32,
        dk_nope: *mut f32,
        dk_pe: *mut f32,
        dv: *mut f32,
        n_q: i32,
        total_kv: i32,
        start_pos: i32,
        n_heads: i32,
        n_kv_heads: i32,
        nope_dim: i32,
        rope_dim: i32,
        v_dim: i32,
        index_topk: i32,
        scale: f32,
    ) -> i32;

    pub fn hsf_ds_swiglu_clamped_fwd(g: *const f32, u: *const f32, out: *mut f32, n: i64, limit: f32) -> i32;
    pub fn hsf_ds_swiglu_clamped_bwd(dact: *const f32, g: *const f32, u: *const f32, dg: *mut f32, du: *mut f32, n: i64, limit: f32) -> i32;
    pub fn hsf_ds_axpy(x: *const f32, y: *mut f32, n: i64, alpha: f32) -> i32;
    pub fn hsf_ds_rope_interleaved_split(
        src: *const f32, inv_freq: *const f32, nope_out: *mut f32, rope_out: *mut f32,
        n_tok: i32, n_heads: i32, nope_dim: i32, rope_dim: i32, start_pos: i32,
    ) -> i32;
    pub fn hsf_ds_attn_sink_rope_bwd(
        ctx: *mut f32, lse: *const f32, attn_sink: *const f32, inv_freq: *const f32,
        n_tok: i32, n_heads: i32, nope_dim: i32, rope_dim: i32, start_pos: i32,
    ) -> i32;
    pub fn hsf_ds_copy_2d(
        src: *const f32, dst: *mut f32, rows: i32, cols: i32, src_stride: i32, dst_stride: i32,
    ) -> i32;
    pub fn hsf_ds_gather_rows(
        src: *const f32, indices: *const i32, weights: *const f32, dst: *mut f32, n_out: i32, dim: i32,
    ) -> i32;
    pub fn hsf_ds_scatter_add_rows(
        src: *const f32, indices: *const i32, weights: *const f32, dst: *mut f32, n_in: i32, dim: i32,
    ) -> i32;
    pub fn hsf_ds_row_dot_gather(
        a: *const f32, indices: *const i32, b: *const f32, out: *mut f32, n_in: i32, dim: i32,
    ) -> i32;
    pub fn hsf_ds_mhc_mix(
        streams: *const f32, h_pre: *const f32, h_post: *const f32, h_res: *const f32,
        y: *const f32, sub_in: *mut f32, streams_out: *mut f32, n_tok: i32, m: i32, hidden: i32,
    ) -> i32;
    pub fn hsf_ds_indexer_q_prep(
        qi: *mut f32, inv_freq: *const f32, n_tok: i32, ih: i32, id: i32, rope_dim: i32, start_pos: i32, qsim: i32,
    ) -> i32;
    pub fn hsf_ds_indexer_scores(
        qi: *const f32, wi: *const f32, k_idx: *const f32, scores_out: *mut f32,
        t_start: i32, n_tok: i32, cr: i32, ih: i32, id: i32, max_comp: i32, wscale: f32,
    ) -> i32;
    pub fn hsf_ds_mhc_bwd_mix(
        streams: *const f32, y: *const f32, dstreams_out: *const f32, dsub_in: *const f32,
        h_pre: *const f32, h_res: *const f32, dstreams_in: *mut f32,
        dh_pre: *mut f32, dh_post: *mut f32, dh_res: *mut f32, n_tok: i32, m: i32, hidden: i32,
    ) -> i32;
    pub fn hsf_ds_rope_interleaved_merge(
        nope: *const f32, rope: *const f32, inv_freq: *const f32, dst: *mut f32,
        n_tok: i32, n_heads: i32, nope_dim: i32, rope_dim: i32, start_pos: i32, inverse: i32, acc: i32,
    ) -> i32;
    pub fn hsf_ds_v3_route(
        logits: *const f32, bias: *const f32, topk_idx: *mut i32, topk_weights: *mut f32,
        tokens: i32, n_experts: i32, top_k: i32, n_group: i32, topk_group: i32,
        scoring: i32, norm_topk_prob: i32, routed_scaling_factor: f32,
    ) -> i32;
    pub fn hsf_ds_argmax(logits: *const f32, out_idx: *mut i32, vocab: i32) -> i32;
    pub fn hsf_gemma_geglu_fwd(g: *const f32, u: *const f32, out: *mut f32, n: i64) -> i32;
    pub fn hsf_gemma_geglu_bwd(dact: *const f32, g: *const f32, u: *const f32, dg: *mut f32, du: *mut f32, n: i64) -> i32;
    pub fn hsf_gemma_softcap_fwd(x: *mut f32, n: i64, cap: f32) -> i32;
    pub fn hsf_gemma_softcap_bwd(pre_cap: *const f32, dy: *const f32, dx: *mut f32, n: i64, cap: f32) -> i32;
    pub fn hsf_gemma_attn_fwd(
        q: *const f32, k: *const f32, v: *const f32, out: *mut f32, lse_out: *mut f32,
        n_q: i32, total_kv: i32, start_pos: i32, n_heads: i32, n_kv_heads: i32, head_dim: i32,
        scale: f32, sliding_window: i32, softcap: f32,
    ) -> i32;
    pub fn hsf_gemma_attn_bwd(
        q: *const f32, k: *const f32, v: *const f32, out: *const f32, lse: *const f32, dout: *const f32,
        dq: *mut f32, dk: *mut f32, dv: *mut f32,
        n_q: i32, total_kv: i32, start_pos: i32, n_heads: i32, n_kv_heads: i32, head_dim: i32,
        scale: f32, sliding_window: i32, softcap: f32,
    ) -> i32;
    pub fn hsf_gemma_rmsnorm_add_fwd(
        x: *const f32, w: *const f32, residual: *mut f32, rows: i32, dim: i32, eps: f32, post_scale: f32,
    ) -> i32;
    pub fn hsf_gemma_route_fwd(
        logits: *const f32, per_expert_scale: *const f32, topk_idx: *mut i32, topk_weights: *mut f32,
        tokens: i32, n_experts: i32, top_k: i32,
    ) -> i32;
    pub fn hsf_gemma_kv_scatter_pos(
        k_src: *const f32, v_src: *const f32, k_cache: *mut f32, v_cache: *mut f32, d_pos: *const i32, row_elems: i32,
    ) -> i32;
    pub fn hsf_gemma_attn_decode_pos(
        q: *const f32, k_cache: *const f32, v_cache: *const f32, out: *mut f32, d_pos: *const i32,
        n_heads: i32, n_kv_heads: i32, head_dim: i32, scale: f32, sliding_window: i32, softcap: f32,
    ) -> i32;
    pub fn hsf_ds_rope_interleaved_split_pos(
        src: *const f32, inv_freq: *const f32, nope_out: *mut f32, rope_out: *mut f32,
        n_heads: i32, nope_dim: i32, rope_dim: i32, d_pos: *const i32, cs_scale: f32,
    ) -> i32;
    pub fn hsf_ds_mla_kv_scatter_pos(
        kvb_src: *const f32, k_pe_src: *const f32, kn_cache: *mut f32, kp_cache: *mut f32, v_cache: *mut f32,
        d_pos: *const i32, n_heads: i32, nope_dim: i32, rope_dim: i32, v_dim: i32,
    ) -> i32;
    pub fn hsf_ds_mla_attn_decode_pos(
        q_nope: *const f32, q_rope: *const f32, k_nope: *const f32, k_pe: *const f32, v: *const f32,
        out: *mut f32, d_pos: *const i32, n_heads: i32, n_kv_heads: i32,
        nope_dim: i32, rope_dim: i32, v_dim: i32, scale: f32,
    ) -> i32;
    pub fn hsf_kv_f32_to_fp8_scatter_pos(
        k_src: *const f32, v_src: *const f32, k_fp8_cache: *mut u8, v_fp8_cache: *mut u8,
        d_pos: *const i32, row_elems: i32,
    ) -> i32;
    pub fn hsf_gemma_attn_decode_pos_fp8(
        q: *const f32, k_fp8_cache: *const u8, v_fp8_cache: *const u8, out: *mut f32, d_pos: *const i32,
        n_heads: i32, n_kv_heads: i32, head_dim: i32, scale: f32, sliding_window: i32, softcap: f32,
    ) -> i32;
}

// ------------------------------------------------------------------ Safe CUDA wrappers ----

#[cfg(feature = "cuda")]
fn opt_ptr<T: CudaScalar>(b: Option<&CudaBuf<T>>) -> *const T {
    b.map_or(std::ptr::null(), |x| x.as_ptr())
}

#[cfg(feature = "cuda")]
fn opt_mut<T: CudaScalar>(b: Option<&mut CudaBuf<T>>) -> *mut T {
    b.map_or(std::ptr::null_mut(), |x| x.as_mut_ptr())
}

/// Safe CUDA wrapper for `hsf_ds_sinkhorn_mhc_fwd`.
#[cfg(feature = "cuda")]
#[allow(clippy::too_many_arguments)]
pub fn ds_sinkhorn_mhc_fwd_cuda(
    streams: &CudaBuf<f32>,
    proj: Option<&CudaBuf<f32>>,
    base: Option<&CudaBuf<f32>>,
    scale: [f32; 3],
    sublayer_out: Option<&CudaBuf<f32>>,
    sub_in_out: Option<&mut CudaBuf<f32>>,
    streams_out: Option<&mut CudaBuf<f32>>,
    h_pre_out: Option<&mut CudaBuf<f32>>,
    h_post_inout: Option<&mut CudaBuf<f32>>,
    h_res_inout: Option<&mut CudaBuf<f32>>,
    seq: usize,
    hc_mult: usize,
    hidden: usize,
    sinkhorn_iters: usize,
    eps: f32,
) -> Result<(), String> {
    let pdim = 2 * hc_mult + hc_mult * hc_mult;
    ql_check_len(streams, seq * hc_mult * hidden, "ds_sinkhorn streams")?;
    if let Some(pr) = proj {
        ql_check_len(pr, seq * pdim, "ds_sinkhorn proj")?;
    }
    if let Some(ba) = base {
        ql_check_len(ba, pdim, "ds_sinkhorn base")?;
    }
    if let Some(y) = sublayer_out {
        ql_check_len(y, seq * hidden, "ds_sinkhorn sublayer_out")?;
    }
    if let Some(si) = sub_in_out.as_deref() {
        ql_check_len(si, seq * hidden, "ds_sinkhorn sub_in_out")?;
    }
    if let Some(so) = streams_out.as_deref() {
        ql_check_len(so, seq * hc_mult * hidden, "ds_sinkhorn streams_out")?;
    }
    if let Some(hp) = h_pre_out.as_deref() {
        ql_check_len(hp, seq * hc_mult, "ds_sinkhorn h_pre_out")?;
    }
    if let Some(hpo) = h_post_inout.as_deref() {
        ql_check_len(hpo, seq * hc_mult, "ds_sinkhorn h_post_inout")?;
    }
    if let Some(hr) = h_res_inout.as_deref() {
        ql_check_len(hr, seq * hc_mult * hc_mult, "ds_sinkhorn h_res_inout")?;
    }
    ql_rc(
        unsafe {
            hsf_ds_sinkhorn_mhc_fwd(
                streams.as_ptr(),
                opt_ptr(proj),
                opt_ptr(base),
                scale[0],
                scale[1],
                scale[2],
                opt_ptr(sublayer_out),
                opt_mut(sub_in_out),
                opt_mut(streams_out),
                opt_mut(h_pre_out),
                opt_mut(h_post_inout),
                opt_mut(h_res_inout),
                seq as i32,
                hc_mult as i32,
                hidden as i32,
                sinkhorn_iters as i32,
                eps,
            )
        },
        "hsf_ds_sinkhorn_mhc_fwd",
    )
}

/// Safe CUDA wrapper for `hsf_ds_route_sqrtsoftplus`.
#[cfg(feature = "cuda")]
#[allow(clippy::too_many_arguments)]
pub fn ds_route_sqrtsoftplus_cuda(
    logits: &CudaBuf<f32>,
    bias: Option<&CudaBuf<f32>>,
    scores_out: Option<&mut CudaBuf<f32>>,
    topk_idx: &mut CudaBuf<i32>,
    topk_weights: &mut CudaBuf<f32>,
    tokens: usize,
    n_experts: usize,
    top_k: usize,
    norm_topk_prob: bool,
    routed_scaling_factor: f32,
) -> Result<(), String> {
    ql_check_len(logits, tokens * n_experts, "ds_route_sqrtsoftplus logits")?;
    if let Some(b) = bias {
        ql_check_len(b, n_experts, "ds_route_sqrtsoftplus bias")?;
    }
    if let Some(s) = scores_out.as_deref() {
        ql_check_len(s, tokens * n_experts, "ds_route_sqrtsoftplus scores_out")?;
    }
    ql_check_len(topk_idx, tokens * top_k, "ds_route_sqrtsoftplus topk_idx")?;
    ql_check_len(topk_weights, tokens * top_k, "ds_route_sqrtsoftplus topk_weights")?;
    ql_rc(
        unsafe {
            hsf_ds_route_sqrtsoftplus(
                logits.as_ptr(),
                opt_ptr(bias),
                opt_mut(scores_out),
                topk_idx.as_mut_ptr(),
                topk_weights.as_mut_ptr(),
                tokens as i32,
                n_experts as i32,
                top_k as i32,
                norm_topk_prob as i32,
                routed_scaling_factor,
            )
        },
        "hsf_ds_route_sqrtsoftplus",
    )
}

/// Safe CUDA wrapper for `hsf_ds_route_hash`.
/// `tid2eid_bytes` holds `[vocab_size, top_k]` little-endian `i64` entries (`vocab_size * top_k * 8` bytes).
#[cfg(feature = "cuda")]
#[allow(clippy::too_many_arguments)]
pub fn ds_route_hash_cuda(
    logits: &CudaBuf<f32>,
    token_ids: &CudaBuf<i32>,
    tid2eid_bytes: &CudaBuf<u8>,
    scores_out: Option<&mut CudaBuf<f32>>,
    topk_idx: &mut CudaBuf<i32>,
    topk_weights: &mut CudaBuf<f32>,
    tokens: usize,
    vocab_size: usize,
    n_experts: usize,
    top_k: usize,
    norm_topk_prob: bool,
    routed_scaling_factor: f32,
) -> Result<(), String> {
    ql_check_len(logits, tokens * n_experts, "ds_route_hash logits")?;
    ql_check_len(token_ids, tokens, "ds_route_hash token_ids")?;
    ql_check_len(tid2eid_bytes, vocab_size * top_k * std::mem::size_of::<i64>(), "ds_route_hash tid2eid")?;
    if let Some(s) = scores_out.as_deref() {
        ql_check_len(s, tokens * n_experts, "ds_route_hash scores_out")?;
    }
    ql_check_len(topk_idx, tokens * top_k, "ds_route_hash topk_idx")?;
    ql_check_len(topk_weights, tokens * top_k, "ds_route_hash topk_weights")?;
    ql_rc(
        unsafe {
            hsf_ds_route_hash(
                logits.as_ptr(),
                token_ids.as_ptr(),
                tid2eid_bytes.as_ptr() as *const i64,
                opt_mut(scores_out),
                topk_idx.as_mut_ptr(),
                topk_weights.as_mut_ptr(),
                tokens as i32,
                vocab_size as i32,
                n_experts as i32,
                top_k as i32,
                norm_topk_prob as i32,
                routed_scaling_factor,
            )
        },
        "hsf_ds_route_hash",
    )
}

/// Safe CUDA wrapper for `hsf_ds_csa_attn_fwd`.
#[cfg(feature = "cuda")]
#[allow(clippy::too_many_arguments)]
pub fn ds_csa_attn_fwd_cuda(
    q_nope: &CudaBuf<f32>,
    q_rope: Option<&CudaBuf<f32>>,
    k_nope: &CudaBuf<f32>,
    k_pe: Option<&CudaBuf<f32>>,
    v: &CudaBuf<f32>,
    sparse_idx: Option<&CudaBuf<i32>>,
    sparse_len: Option<&CudaBuf<i32>>,
    out: &mut CudaBuf<f32>,
    lse_out: Option<&mut CudaBuf<f32>>,
    n_q: usize,
    total_kv: usize,
    start_pos: usize,
    n_heads: usize,
    n_kv_heads: usize,
    nope_dim: usize,
    rope_dim: usize,
    v_dim: usize,
    index_topk: usize,
    scale: f32,
) -> Result<(), String> {
    ql_check_len(q_nope, n_q * n_heads * nope_dim, "ds_csa q_nope")?;
    if rope_dim > 0 {
        let qr = q_rope.ok_or("ds_csa: rope_dim > 0 requires q_rope")?;
        let kp = k_pe.ok_or("ds_csa: rope_dim > 0 requires k_pe")?;
        ql_check_len(qr, n_q * n_heads * rope_dim, "ds_csa q_rope")?;
        ql_check_len(kp, total_kv * rope_dim, "ds_csa k_pe")?;
    }
    ql_check_len(k_nope, total_kv * n_kv_heads * nope_dim, "ds_csa k_nope")?;
    ql_check_len(v, total_kv * n_kv_heads * v_dim, "ds_csa v")?;
    if let Some(si) = sparse_idx {
        ql_check_len(si, n_q * index_topk, "ds_csa sparse_idx")?;
    }
    if let Some(sl) = sparse_len {
        ql_check_len(sl, n_q, "ds_csa sparse_len")?;
    }
    ql_check_len(out, n_q * n_heads * v_dim, "ds_csa out")?;
    if let Some(l) = lse_out.as_deref() {
        ql_check_len(l, n_q * n_heads, "ds_csa lse_out")?;
    }
    ql_rc(
        unsafe {
            hsf_ds_csa_attn_fwd(
                q_nope.as_ptr(),
                opt_ptr(q_rope),
                k_nope.as_ptr(),
                opt_ptr(k_pe),
                v.as_ptr(),
                opt_ptr(sparse_idx),
                opt_ptr(sparse_len),
                out.as_mut_ptr(),
                opt_mut(lse_out),
                n_q as i32,
                total_kv as i32,
                start_pos as i32,
                n_heads as i32,
                n_kv_heads as i32,
                nope_dim as i32,
                rope_dim as i32,
                v_dim as i32,
                index_topk as i32,
                scale,
            )
        },
        "hsf_ds_csa_attn_fwd",
    )
}

/// Safe CUDA wrapper for `hsf_ds_sinkhorn_mhc_bwd`.
#[cfg(feature = "cuda")]
#[allow(clippy::too_many_arguments)]
pub fn ds_sinkhorn_mhc_bwd_cuda(
    streams: Option<&CudaBuf<f32>>,
    proj: Option<&CudaBuf<f32>>,
    base: Option<&CudaBuf<f32>>,
    norm_x: Option<&CudaBuf<f32>>,
    scale: [f32; 3],
    sublayer_out: Option<&CudaBuf<f32>>,
    dstreams_out: Option<&CudaBuf<f32>>,
    dsub_in: Option<&CudaBuf<f32>>,
    h_pre_in: Option<&CudaBuf<f32>>,
    h_post_in: Option<&CudaBuf<f32>>,
    h_res_in: Option<&CudaBuf<f32>>,
    dx_streams: Option<&mut CudaBuf<f32>>,
    dsub_out: Option<&mut CudaBuf<f32>>,
    dproj_out: Option<&mut CudaBuf<f32>>,
    dbase: Option<&mut CudaBuf<f32>>,
    dfn: Option<&mut CudaBuf<f32>>,
    dscale: Option<&mut CudaBuf<f32>>,
    seq: usize,
    hc_mult: usize,
    hidden: usize,
    sinkhorn_iters: usize,
    eps: f32,
) -> Result<(), String> {
    let pdim = 2 * hc_mult + hc_mult * hc_mult;
    if let Some(st) = streams {
        ql_check_len(st, seq * hc_mult * hidden, "ds_sinkhorn_bwd streams")?;
    }
    if let Some(pr) = proj {
        ql_check_len(pr, seq * pdim, "ds_sinkhorn_bwd proj")?;
    }
    if let Some(ba) = base {
        ql_check_len(ba, pdim, "ds_sinkhorn_bwd base")?;
    }
    if let Some(nx) = norm_x {
        ql_check_len(nx, seq * hidden, "ds_sinkhorn_bwd norm_x")?;
    }
    if let Some(y) = sublayer_out {
        ql_check_len(y, seq * hidden, "ds_sinkhorn_bwd sublayer_out")?;
    }
    if let Some(do_) = dstreams_out {
        ql_check_len(do_, seq * hc_mult * hidden, "ds_sinkhorn_bwd dstreams_out")?;
    }
    if let Some(dsi) = dsub_in {
        ql_check_len(dsi, seq * hidden, "ds_sinkhorn_bwd dsub_in")?;
    }
    if let Some(hp) = h_pre_in {
        ql_check_len(hp, seq * hc_mult, "ds_sinkhorn_bwd h_pre_in")?;
    }
    if let Some(hpo) = h_post_in {
        ql_check_len(hpo, seq * hc_mult, "ds_sinkhorn_bwd h_post_in")?;
    }
    if let Some(hr) = h_res_in {
        ql_check_len(hr, seq * hc_mult * hc_mult, "ds_sinkhorn_bwd h_res_in")?;
    }
    if let Some(dx) = dx_streams.as_deref() {
        ql_check_len(dx, seq * hc_mult * hidden, "ds_sinkhorn_bwd dx_streams")?;
    }
    if let Some(dy) = dsub_out.as_deref() {
        ql_check_len(dy, seq * hidden, "ds_sinkhorn_bwd dsub_out")?;
    }
    if let Some(dp) = dproj_out.as_deref() {
        ql_check_len(dp, seq * pdim, "ds_sinkhorn_bwd dproj_out")?;
    }
    if let Some(db) = dbase.as_deref() {
        ql_check_len(db, pdim, "ds_sinkhorn_bwd dbase")?;
    }
    if let Some(df) = dfn.as_deref() {
        ql_check_len(df, pdim * hidden, "ds_sinkhorn_bwd dfn")?;
    }
    if let Some(ds) = dscale.as_deref() {
        ql_check_len(ds, 3, "ds_sinkhorn_bwd dscale")?;
    }
    ql_rc(
        unsafe {
            hsf_ds_sinkhorn_mhc_bwd(
                opt_ptr(streams),
                opt_ptr(proj),
                opt_ptr(base),
                opt_ptr(norm_x),
                scale[0],
                scale[1],
                scale[2],
                opt_ptr(sublayer_out),
                opt_ptr(dstreams_out),
                opt_ptr(dsub_in),
                opt_ptr(h_pre_in),
                opt_ptr(h_post_in),
                opt_ptr(h_res_in),
                opt_mut(dx_streams),
                opt_mut(dsub_out),
                opt_mut(dproj_out),
                opt_mut(dbase),
                opt_mut(dfn),
                opt_mut(dscale),
                seq as i32,
                hc_mult as i32,
                hidden as i32,
                sinkhorn_iters as i32,
                eps,
            )
        },
        "hsf_ds_sinkhorn_mhc_bwd",
    )
}

/// Safe CUDA wrapper for `hsf_ds_csa_attn_bwd`.
#[cfg(feature = "cuda")]
#[allow(clippy::too_many_arguments)]
pub fn ds_csa_attn_bwd_cuda(
    q_nope: &CudaBuf<f32>,
    q_rope: Option<&CudaBuf<f32>>,
    k_nope: &CudaBuf<f32>,
    k_pe: Option<&CudaBuf<f32>>,
    v: &CudaBuf<f32>,
    out: &CudaBuf<f32>,
    lse: Option<&CudaBuf<f32>>,
    dout: &CudaBuf<f32>,
    sparse_idx: Option<&CudaBuf<i32>>,
    sparse_len: Option<&CudaBuf<i32>>,
    dq_nope: &mut CudaBuf<f32>,
    dq_rope: Option<&mut CudaBuf<f32>>,
    dk_nope: &mut CudaBuf<f32>,
    dk_pe: Option<&mut CudaBuf<f32>>,
    dv: &mut CudaBuf<f32>,
    n_q: usize,
    total_kv: usize,
    start_pos: usize,
    n_heads: usize,
    n_kv_heads: usize,
    nope_dim: usize,
    rope_dim: usize,
    v_dim: usize,
    index_topk: usize,
    scale: f32,
) -> Result<(), String> {
    ql_check_len(q_nope, n_q * n_heads * nope_dim, "ds_csa_bwd q_nope")?;
    if rope_dim > 0 {
        let qr = q_rope.ok_or("ds_csa_bwd: rope_dim > 0 requires q_rope")?;
        let kp = k_pe.ok_or("ds_csa_bwd: rope_dim > 0 requires k_pe")?;
        let dqr = dq_rope.as_deref().ok_or("ds_csa_bwd: rope_dim > 0 requires dq_rope")?;
        let dkp = dk_pe.as_deref().ok_or("ds_csa_bwd: rope_dim > 0 requires dk_pe")?;
        ql_check_len(qr, n_q * n_heads * rope_dim, "ds_csa_bwd q_rope")?;
        ql_check_len(kp, total_kv * rope_dim, "ds_csa_bwd k_pe")?;
        ql_check_len(dqr, n_q * n_heads * rope_dim, "ds_csa_bwd dq_rope")?;
        ql_check_len(dkp, total_kv * rope_dim, "ds_csa_bwd dk_pe")?;
    }
    ql_check_len(k_nope, total_kv * n_kv_heads * nope_dim, "ds_csa_bwd k_nope")?;
    ql_check_len(v, total_kv * n_kv_heads * v_dim, "ds_csa_bwd v")?;
    ql_check_len(out, n_q * n_heads * v_dim, "ds_csa_bwd out")?;
    if let Some(l) = lse {
        ql_check_len(l, n_q * n_heads, "ds_csa_bwd lse")?;
    }
    ql_check_len(dout, n_q * n_heads * v_dim, "ds_csa_bwd dout")?;
    if let Some(si) = sparse_idx {
        ql_check_len(si, n_q * index_topk, "ds_csa_bwd sparse_idx")?;
    }
    if let Some(sl) = sparse_len {
        ql_check_len(sl, n_q, "ds_csa_bwd sparse_len")?;
    }
    ql_check_len(dq_nope, n_q * n_heads * nope_dim, "ds_csa_bwd dq_nope")?;
    ql_check_len(dk_nope, total_kv * n_kv_heads * nope_dim, "ds_csa_bwd dk_nope")?;
    ql_check_len(dv, total_kv * n_kv_heads * v_dim, "ds_csa_bwd dv")?;
    ql_rc(
        unsafe {
            hsf_ds_csa_attn_bwd(
                q_nope.as_ptr(),
                opt_ptr(q_rope),
                k_nope.as_ptr(),
                opt_ptr(k_pe),
                v.as_ptr(),
                out.as_ptr(),
                opt_ptr(lse),
                dout.as_ptr(),
                opt_ptr(sparse_idx),
                opt_ptr(sparse_len),
                dq_nope.as_mut_ptr(),
                opt_mut(dq_rope),
                dk_nope.as_mut_ptr(),
                opt_mut(dk_pe),
                dv.as_mut_ptr(),
                n_q as i32,
                total_kv as i32,
                start_pos as i32,
                n_heads as i32,
                n_kv_heads as i32,
                nope_dim as i32,
                rope_dim as i32,
                v_dim as i32,
                index_topk as i32,
                scale,
            )
        },
        "hsf_ds_csa_attn_bwd",
    )
}

// ------------------------------------------------------------------ Pure-Rust CPU reference kernels ----

/// Numerically stable sigmoid `1 / (1 + exp(-x))`.
#[inline]
pub fn ds_sigmoid_f32(x: f32) -> f32 {
    if x >= 0.0 {
        1.0 / (1.0 + (-x).exp())
    } else {
        let e = x.exp();
        e / (1.0 + e)
    }
}

/// Numerically stable `sqrt(ln(1 + exp(x)))` over the full FP32 range (`-inf..+inf`).
#[inline]
pub fn ds_sqrtsoftplus_f32(x: f32) -> f32 {
    let sp = if x > 20.0 {
        x
    } else if x < -20.0 {
        x.exp()
    } else {
        x.exp().ln_1p()
    };
    sp.max(0.0).sqrt()
}

/// Pure-Rust CPU reference for `hsf_ds_sinkhorn_mhc_fwd`.
///
/// Mirrors the exact CUDA kernel semantics across pre-sublayer, post-sublayer, and full-fused modes.
#[allow(clippy::too_many_arguments)]
pub fn ds_sinkhorn_mhc_fwd_cpu(
    streams: &[f32],
    proj: Option<&[f32]>,
    base: Option<&[f32]>,
    scale: [f32; 3],
    sublayer_out: Option<&[f32]>,
    mut sub_in_out: Option<&mut [f32]>,
    mut streams_out: Option<&mut [f32]>,
    mut h_pre_out: Option<&mut [f32]>,
    mut h_post_inout: Option<&mut [f32]>,
    mut h_res_inout: Option<&mut [f32]>,
    seq: usize,
    hc_mult: usize,
    hidden: usize,
    sinkhorn_iters: usize,
    eps: f32,
) -> Result<(), String> {
    if hc_mult == 0 || hidden == 0 {
        return Err("ds_sinkhorn_mhc_fwd_cpu: hc_mult and hidden must be > 0".into());
    }
    if streams.len() < seq * hc_mult * hidden {
        return Err("ds_sinkhorn_mhc_fwd_cpu: streams buffer too small".into());
    }
    let m = hc_mult;
    let pdim = 2 * m + m * m;
    let mut cur_pre = vec![0.0f32; m];
    let mut cur_post = vec![0.0f32; m];
    let mut cur_res = vec![0.0f32; m * m];

    for t in 0..seq {
        if let Some(pr_all) = proj {
            let b = base.ok_or("ds_sinkhorn_mhc_fwd_cpu: proj requires base")?;
            if pr_all.len() < seq * pdim || b.len() < pdim {
                return Err("ds_sinkhorn_mhc_fwd_cpu: proj/base buffer too small".into());
            }
            let pr = &pr_all[t * pdim..(t + 1) * pdim];
            for i in 0..m {
                cur_pre[i] = ds_sigmoid_f32(b[i] + scale[0] * pr[i]);
                cur_post[i] = 2.0 * ds_sigmoid_f32(b[m + i] + scale[1] * pr[m + i]);
            }
            let mut max_v = f32::NEG_INFINITY;
            for k in 0..m * m {
                let r = b[2 * m + k] + scale[2] * pr[2 * m + k];
                cur_res[k] = r;
                if r > max_v {
                    max_v = r;
                }
            }
            for v in &mut cur_res {
                *v = (*v - max_v).exp();
            }
            for _ in 0..sinkhorn_iters {
                for i in 0..m {
                    let mut s = 0.0f32;
                    for j in 0..m {
                        s += cur_res[i * m + j];
                    }
                    let inv = 1.0 / (s + eps);
                    for j in 0..m {
                        cur_res[i * m + j] *= inv;
                    }
                }
                for j in 0..m {
                    let mut s = 0.0f32;
                    for i in 0..m {
                        s += cur_res[i * m + j];
                    }
                    let inv = 1.0 / (s + eps);
                    for i in 0..m {
                        cur_res[i * m + j] *= inv;
                    }
                }
            }
            if let Some(hp) = h_pre_out.as_deref_mut() {
                hp[t * m..(t + 1) * m].copy_from_slice(&cur_pre);
            }
            if let Some(hpo) = h_post_inout.as_deref_mut() {
                hpo[t * m..(t + 1) * m].copy_from_slice(&cur_post);
            }
            if let Some(hr) = h_res_inout.as_deref_mut() {
                hr[t * m * m..(t + 1) * m * m].copy_from_slice(&cur_res);
            }
        } else {
            let hpo = h_post_inout.as_deref().ok_or("ds_sinkhorn_mhc_fwd_cpu: post-only mode requires h_post_inout")?;
            let hr = h_res_inout.as_deref().ok_or("ds_sinkhorn_mhc_fwd_cpu: post-only mode requires h_res_inout")?;
            cur_post.copy_from_slice(&hpo[t * m..(t + 1) * m]);
            cur_res.copy_from_slice(&hr[t * m * m..(t + 1) * m * m]);
        }

        if proj.is_some() {
            if let Some(si) = sub_in_out.as_deref_mut() {
                let dst = &mut si[t * hidden..(t + 1) * hidden];
                dst.fill(0.0);
                for s in 0..m {
                    let w = cur_pre[s];
                    let src = &streams[(t * m + s) * hidden..(t * m + s + 1) * hidden];
                    for d in 0..hidden {
                        dst[d] += w * src[d];
                    }
                }
            }
        }

        if let (Some(so), Some(y_all)) = (streams_out.as_deref_mut(), sublayer_out) {
            let yt = &y_all[t * hidden..(t + 1) * hidden];
            for i in 0..m {
                let dst = &mut so[(t * m + i) * hidden..(t * m + i + 1) * hidden];
                let wp = cur_post[i];
                for d in 0..hidden {
                    dst[d] = wp * yt[d];
                }
                for j in 0..m {
                    let wr = cur_res[i * m + j];
                    let src = &streams[(t * m + j) * hidden..(t * m + j + 1) * hidden];
                    for d in 0..hidden {
                        dst[d] += wr * src[d];
                    }
                }
            }
        }
    }
    Ok(())
}

/// Pure-Rust CPU reference for `hsf_ds_route_sqrtsoftplus`.
#[allow(clippy::too_many_arguments)]
pub fn ds_route_sqrtsoftplus_cpu(
    logits: &[f32],
    bias: Option<&[f32]>,
    mut scores_out: Option<&mut [f32]>,
    topk_idx: &mut [i32],
    topk_weights: &mut [f32],
    tokens: usize,
    n_experts: usize,
    top_k: usize,
    norm_topk_prob: bool,
    routed_scaling_factor: f32,
) -> Result<(), String> {
    if n_experts == 0 || top_k == 0 || top_k > n_experts {
        return Err("ds_route_sqrtsoftplus_cpu: invalid n_experts / top_k".into());
    }
    if logits.len() < tokens * n_experts || topk_idx.len() < tokens * top_k || topk_weights.len() < tokens * top_k {
        return Err("ds_route_sqrtsoftplus_cpu: buffer too small".into());
    }
    if let Some(b) = bias {
        if b.len() < n_experts {
            return Err("ds_route_sqrtsoftplus_cpu: bias buffer too small".into());
        }
    }
    let mut row_scores = vec![0.0f32; n_experts];
    let mut cands = Vec::with_capacity(n_experts);
    for t in 0..tokens {
        let lr = &logits[t * n_experts..(t + 1) * n_experts];
        cands.clear();
        for e in 0..n_experts {
            let sc = ds_sqrtsoftplus_f32(lr[e]);
            row_scores[e] = sc;
            let b = bias.map_or(0.0, |bv| bv[e]);
            cands.push((e, sc + b));
        }
        if let Some(so) = scores_out.as_deref_mut() {
            so[t * n_experts..(t + 1) * n_experts].copy_from_slice(&row_scores);
        }
        cands.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(Ordering::Equal).then(a.0.cmp(&b.0)));
        for j in 0..top_k {
            let eid = cands[j].0;
            topk_idx[t * top_k + j] = eid as i32;
            topk_weights[t * top_k + j] = row_scores[eid];
        }
        let wt = &mut topk_weights[t * top_k..(t + 1) * top_k];
        if norm_topk_prob && top_k > 1 {
            let sum: f32 = wt.iter().sum();
            let inv = routed_scaling_factor / (sum + 1e-20);
            for w in wt.iter_mut() {
                *w *= inv;
            }
        } else {
            for w in wt.iter_mut() {
                *w *= routed_scaling_factor;
            }
        }
    }
    Ok(())
}

/// Pure-Rust CPU reference for `hsf_ds_route_hash`.
#[allow(clippy::too_many_arguments)]
pub fn ds_route_hash_cpu(
    logits: &[f32],
    token_ids: &[i32],
    tid2eid: &[i64],
    mut scores_out: Option<&mut [f32]>,
    topk_idx: &mut [i32],
    topk_weights: &mut [f32],
    tokens: usize,
    vocab_size: usize,
    n_experts: usize,
    top_k: usize,
    norm_topk_prob: bool,
    routed_scaling_factor: f32,
) -> Result<(), String> {
    if vocab_size == 0 || n_experts == 0 || top_k == 0 {
        return Err("ds_route_hash_cpu: invalid vocab_size / n_experts / top_k".into());
    }
    if logits.len() < tokens * n_experts
        || token_ids.len() < tokens
        || tid2eid.len() < vocab_size * top_k
        || topk_idx.len() < tokens * top_k
        || topk_weights.len() < tokens * top_k
    {
        return Err("ds_route_hash_cpu: buffer too small".into());
    }
    for t in 0..tokens {
        let lr = &logits[t * n_experts..(t + 1) * n_experts];
        if let Some(so) = scores_out.as_deref_mut() {
            let dst = &mut so[t * n_experts..(t + 1) * n_experts];
            for e in 0..n_experts {
                dst[e] = ds_sqrtsoftplus_f32(lr[e]);
            }
        }
        let mut tok = token_ids[t];
        if tok < 0 || (tok as usize) >= vocab_size {
            tok = 0;
        }
        let tid = tok as usize;
        for j in 0..top_k {
            let eid = tid2eid[tid * top_k + j].rem_euclid(n_experts as i64) as usize;
            topk_idx[t * top_k + j] = eid as i32;
            topk_weights[t * top_k + j] = ds_sqrtsoftplus_f32(lr[eid]);
        }
        let wt = &mut topk_weights[t * top_k..(t + 1) * top_k];
        if norm_topk_prob && top_k > 1 {
            let sum: f32 = wt.iter().sum();
            let inv = routed_scaling_factor / (sum + 1e-20);
            for w in wt.iter_mut() {
                *w *= inv;
            }
        } else {
            for w in wt.iter_mut() {
                *w *= routed_scaling_factor;
            }
        }
    }
    Ok(())
}

/// Pure-Rust CPU reference for `hsf_ds_csa_attn_fwd` (online softmax in FP32).
#[allow(clippy::too_many_arguments)]
pub fn ds_csa_attn_fwd_cpu(
    q_nope: &[f32],
    q_rope: Option<&[f32]>,
    k_nope: &[f32],
    k_pe: Option<&[f32]>,
    v: &[f32],
    sparse_idx: Option<&[i32]>,
    sparse_len: Option<&[i32]>,
    out: &mut [f32],
    mut lse_out: Option<&mut [f32]>,
    n_q: usize,
    total_kv: usize,
    start_pos: usize,
    n_heads: usize,
    n_kv_heads: usize,
    nope_dim: usize,
    rope_dim: usize,
    v_dim: usize,
    index_topk: usize,
    scale: f32,
) -> Result<(), String> {
    if total_kv == 0 || n_heads == 0 || n_kv_heads == 0 || n_heads % n_kv_heads != 0 || nope_dim == 0 || v_dim == 0 {
        return Err("ds_csa_attn_fwd_cpu: invalid dimensions".into());
    }
    if rope_dim > 0 && (q_rope.is_none() || k_pe.is_none()) {
        return Err("ds_csa_attn_fwd_cpu: rope_dim > 0 requires q_rope and k_pe".into());
    }
    if sparse_idx.is_some() && index_topk == 0 {
        return Err("ds_csa_attn_fwd_cpu: sparse_idx requires index_topk > 0".into());
    }
    let rep = n_heads / n_kv_heads;
    let mut acc = vec![0.0f32; v_dim];
    for t in 0..n_q {
        let causal_len = (start_pos + t + 1).min(total_kv);
        let n_keys = if sparse_idx.is_some() {
            if let Some(sl) = sparse_len {
                (sl[t].max(0) as usize).min(index_topk)
            } else {
                index_topk.min(causal_len)
            }
        } else {
            causal_len
        };

        for head in 0..n_heads {
            let kv_head = head / rep;
            let qn = &q_nope[(t * n_heads + head) * nope_dim..(t * n_heads + head + 1) * nope_dim];
            let qr = q_rope.map(|b| &b[(t * n_heads + head) * rope_dim..(t * n_heads + head + 1) * rope_dim]);

            acc.fill(0.0);
            let mut m = f32::NEG_INFINITY;
            let mut l = 0.0f32;

            for idx in 0..n_keys {
                let s_i32 = if let Some(si) = sparse_idx {
                    si[t * index_topk + idx]
                } else {
                    idx as i32
                };
                if s_i32 < 0 || (s_i32 as usize) >= total_kv {
                    continue;
                }
                let s = s_i32 as usize;
                let kn = &k_nope[(s * n_kv_heads + kv_head) * nope_dim..(s * n_kv_heads + kv_head + 1) * nope_dim];
                let mut dot = 0.0f32;
                for d in 0..nope_dim {
                    dot += qn[d] * kn[d];
                }
                if rope_dim > 0 {
                    let qrv = qr.unwrap();
                    let kp = &k_pe.unwrap()[s * rope_dim..(s + 1) * rope_dim];
                    for d in 0..rope_dim {
                        dot += qrv[d] * kp[d];
                    }
                }
                let sc = dot * scale;
                let m_new = m.max(sc);
                let alpha = if m == f32::NEG_INFINITY { 0.0 } else { (m - m_new).exp() };
                let p = (sc - m_new).exp();
                l = l * alpha + p;
                m = m_new;

                let vs = &v[(s * n_kv_heads + kv_head) * v_dim..(s * n_kv_heads + kv_head + 1) * v_dim];
                for d in 0..v_dim {
                    acc[d] = acc[d] * alpha + p * vs[d];
                }
            }

            let inv_l = if l > 0.0 { 1.0 / l } else { 0.0 };
            let dst = &mut out[(t * n_heads + head) * v_dim..(t * n_heads + head + 1) * v_dim];
            for d in 0..v_dim {
                dst[d] = acc[d] * inv_l;
            }
            if let Some(lo) = lse_out.as_deref_mut() {
                lo[t * n_heads + head] = if l > 0.0 { m + l.ln() } else { f32::NEG_INFINITY };
            }
        }
    }
    Ok(())
}

/// Pure-Rust CPU reference for `hsf_ds_sinkhorn_mhc_bwd`.
///
/// Exact backward pass through `sinkhorn_iters` Sinkhorn–Knopp iterations and `H_pre`/`H_post`/`H_res`
/// stream mixing. `dx_streams`, `dsub_out`, and `dproj_out` are overwritten; `dbase`, `dfn`, and
/// `dscale` are accumulated (`+=`).
#[allow(clippy::too_many_arguments)]
pub fn ds_sinkhorn_mhc_bwd_cpu(
    streams: Option<&[f32]>,
    proj: Option<&[f32]>,
    base: Option<&[f32]>,
    norm_x: Option<&[f32]>,
    scale: [f32; 3],
    sublayer_out: Option<&[f32]>,
    dstreams_out: Option<&[f32]>,
    dsub_in: Option<&[f32]>,
    h_pre_in: Option<&[f32]>,
    h_post_in: Option<&[f32]>,
    h_res_in: Option<&[f32]>,
    mut dx_streams: Option<&mut [f32]>,
    mut dsub_out: Option<&mut [f32]>,
    mut dproj_out: Option<&mut [f32]>,
    mut dbase: Option<&mut [f32]>,
    mut dfn: Option<&mut [f32]>,
    mut dscale: Option<&mut [f32]>,
    seq: usize,
    hc_mult: usize,
    hidden: usize,
    sinkhorn_iters: usize,
    eps: f32,
) -> Result<(), String> {
    if hc_mult == 0 || hidden == 0 {
        return Err("ds_sinkhorn_mhc_bwd_cpu: hc_mult and hidden must be > 0".into());
    }
    let m = hc_mult;
    let pdim = 2 * m + m * m;
    if proj.is_some() && base.is_none() {
        return Err("ds_sinkhorn_mhc_bwd_cpu: proj requires base".into());
    }
    if dfn.is_some() && (proj.is_none() || norm_x.is_none()) {
        return Err("ds_sinkhorn_mhc_bwd_cpu: dfn requires proj and norm_x".into());
    }

    let need_param_grads = proj.is_some()
        && (dproj_out.is_some() || dbase.is_some() || dfn.is_some() || dscale.is_some());

    let mut cur_pre = vec![0.0f32; m];
    let mut cur_post = vec![0.0f32; m];
    let mut cur_res = vec![0.0f32; m * m];
    let mut r_sums = vec![0.0f32; sinkhorn_iters * m];
    let mut c_sums = vec![0.0f32; sinkhorn_iters * m];
    let mut dh_pre = vec![0.0f32; m];
    let mut dh_post = vec![0.0f32; m];
    let mut dh_res = vec![0.0f32; m * m];
    let mut dr = vec![0.0f32; pdim];

    for t in 0..seq {
        let mut argmax = 0usize;
        if let Some(pr_all) = proj {
            let b = base.unwrap();
            let pr = &pr_all[t * pdim..(t + 1) * pdim];
            for i in 0..m {
                cur_pre[i] = ds_sigmoid_f32(b[i] + scale[0] * pr[i]);
                cur_post[i] = 2.0 * ds_sigmoid_f32(b[m + i] + scale[1] * pr[m + i]);
            }
            let mut max_v = f32::NEG_INFINITY;
            for k in 0..m * m {
                let r = b[2 * m + k] + scale[2] * pr[2 * m + k];
                cur_res[k] = r;
                if r > max_v {
                    max_v = r;
                    argmax = k;
                }
            }
            for v in &mut cur_res {
                *v = (*v - max_v).exp();
            }
            for it in 0..sinkhorn_iters {
                for i in 0..m {
                    let mut s = 0.0f32;
                    for j in 0..m {
                        s += cur_res[i * m + j];
                    }
                    let rs = s + eps;
                    r_sums[it * m + i] = rs;
                    let inv = 1.0 / rs;
                    for j in 0..m {
                        cur_res[i * m + j] *= inv;
                    }
                }
                for j in 0..m {
                    let mut s = 0.0f32;
                    for i in 0..m {
                        s += cur_res[i * m + j];
                    }
                    let cs = s + eps;
                    c_sums[it * m + j] = cs;
                    let inv = 1.0 / cs;
                    for i in 0..m {
                        cur_res[i * m + j] *= inv;
                    }
                }
            }
        } else {
            if let Some(hp) = h_pre_in {
                cur_pre.copy_from_slice(&hp[t * m..(t + 1) * m]);
            } else {
                cur_pre.fill(0.0);
            }
            if let Some(hpo) = h_post_in {
                cur_post.copy_from_slice(&hpo[t * m..(t + 1) * m]);
            } else {
                cur_post.fill(0.0);
            }
            if let Some(hr) = h_res_in {
                cur_res.copy_from_slice(&hr[t * m * m..(t + 1) * m * m]);
            } else {
                cur_res.fill(0.0);
            }
        }

        if let (Some(dy_all), Some(do_all)) = (dsub_out.as_deref_mut(), dstreams_out) {
            let dst = &mut dy_all[t * hidden..(t + 1) * hidden];
            dst.fill(0.0);
            for i in 0..m {
                let wp = cur_post[i];
                let doi = &do_all[(t * m + i) * hidden..(t * m + i + 1) * hidden];
                for d in 0..hidden {
                    dst[d] += wp * doi[d];
                }
            }
        }

        if let Some(dx_all) = dx_streams.as_deref_mut() {
            for j in 0..m {
                let dst = &mut dx_all[(t * m + j) * hidden..(t * m + j + 1) * hidden];
                if let Some(dsi_all) = dsub_in {
                    let wp = cur_pre[j];
                    let dsi = &dsi_all[t * hidden..(t + 1) * hidden];
                    for d in 0..hidden {
                        dst[d] = wp * dsi[d];
                    }
                } else {
                    dst.fill(0.0);
                }
                if let Some(do_all) = dstreams_out {
                    for i in 0..m {
                        let wr = cur_res[i * m + j];
                        let doi = &do_all[(t * m + i) * hidden..(t * m + i + 1) * hidden];
                        for d in 0..hidden {
                            dst[d] += wr * doi[d];
                        }
                    }
                }
            }
        }

        if !need_param_grads {
            continue;
        }

        dh_pre.fill(0.0);
        dh_post.fill(0.0);
        dh_res.fill(0.0);

        if let (Some(dsi_all), Some(st_all)) = (dsub_in, streams) {
            let dsi = &dsi_all[t * hidden..(t + 1) * hidden];
            for j in 0..m {
                let xj = &st_all[(t * m + j) * hidden..(t * m + j + 1) * hidden];
                let mut acc = 0.0f32;
                for d in 0..hidden {
                    acc += dsi[d] * xj[d];
                }
                dh_pre[j] = acc;
            }
        }
        if let (Some(do_all), Some(y_all)) = (dstreams_out, sublayer_out) {
            let yrow = &y_all[t * hidden..(t + 1) * hidden];
            for i in 0..m {
                let doi = &do_all[(t * m + i) * hidden..(t * m + i + 1) * hidden];
                let mut acc = 0.0f32;
                for d in 0..hidden {
                    acc += doi[d] * yrow[d];
                }
                dh_post[i] = acc;
            }
        }
        if let (Some(do_all), Some(st_all)) = (dstreams_out, streams) {
            for i in 0..m {
                let doi = &do_all[(t * m + i) * hidden..(t * m + i + 1) * hidden];
                for j in 0..m {
                    let xj = &st_all[(t * m + j) * hidden..(t * m + j + 1) * hidden];
                    let mut acc = 0.0f32;
                    for d in 0..hidden {
                        acc += doi[d] * xj[d];
                    }
                    dh_res[i * m + j] = acc;
                }
            }
        }

        for i in 0..m {
            dr[i] = dh_pre[i] * cur_pre[i] * (1.0 - cur_pre[i]);
            dr[m + i] = dh_post[i] * cur_post[i] * (1.0 - 0.5 * cur_post[i]);
        }

        // Exact backward through sinkhorn_iters Sinkhorn–Knopp iterations.
        for it in (0..sinkhorn_iters).rev() {
            for j in 0..m {
                let mut dot = 0.0f32;
                for i in 0..m {
                    dot += cur_res[i * m + j] * dh_res[i * m + j];
                }
                let cj = c_sums[it * m + j];
                let inv_c = 1.0 / cj;
                for i in 0..m {
                    dh_res[i * m + j] = (dh_res[i * m + j] - dot) * inv_c;
                    cur_res[i * m + j] *= cj;
                }
            }
            for i in 0..m {
                let mut dot = 0.0f32;
                for j in 0..m {
                    dot += cur_res[i * m + j] * dh_res[i * m + j];
                }
                let ri = r_sums[it * m + i];
                let inv_r = 1.0 / ri;
                for j in 0..m {
                    dh_res[i * m + j] = (dh_res[i * m + j] - dot) * inv_r;
                    cur_res[i * m + j] *= ri;
                }
            }
        }

        let mut sum_ad = 0.0f32;
        for k in 0..m * m {
            let ad = cur_res[k] * dh_res[k];
            dr[2 * m + k] = ad;
            sum_ad += ad;
        }
        dr[2 * m + argmax] -= sum_ad;

        let pr = &proj.unwrap()[t * pdim..(t + 1) * pdim];
        for k in 0..pdim {
            let drk = dr[k];
            let sc = if k < m {
                scale[0]
            } else if k < 2 * m {
                scale[1]
            } else {
                scale[2]
            };
            let dpk = sc * drk;
            if let Some(dp_all) = dproj_out.as_deref_mut() {
                dp_all[t * pdim + k] = dpk;
            }
            if let Some(db) = dbase.as_deref_mut() {
                db[k] += drk;
            }
            if let Some(ds) = dscale.as_deref_mut() {
                if k < m {
                    ds[0] += drk * pr[k];
                } else if k < 2 * m {
                    ds[1] += drk * pr[k];
                } else {
                    ds[2] += drk * pr[k];
                }
            }
            if let (Some(df), Some(nx_all)) = (dfn.as_deref_mut(), norm_x) {
                let nx = &nx_all[t * hidden..(t + 1) * hidden];
                let row = &mut df[k * hidden..(k + 1) * hidden];
                for d in 0..hidden {
                    row[d] += dpk * nx[d];
                }
            }
        }
    }
    Ok(())
}

/// Pure-Rust CPU reference for `hsf_ds_csa_attn_bwd`.
///
/// Overwrites `dq_nope` / `dq_rope` and accumulates (`+=`) into `dk_nope`, `dk_pe`, and `dv`.
#[allow(clippy::too_many_arguments)]
pub fn ds_csa_attn_bwd_cpu(
    q_nope: &[f32],
    q_rope: Option<&[f32]>,
    k_nope: &[f32],
    k_pe: Option<&[f32]>,
    v: &[f32],
    out: &[f32],
    lse: Option<&[f32]>,
    dout: &[f32],
    sparse_idx: Option<&[i32]>,
    sparse_len: Option<&[i32]>,
    dq_nope: &mut [f32],
    mut dq_rope: Option<&mut [f32]>,
    dk_nope: &mut [f32],
    mut dk_pe: Option<&mut [f32]>,
    dv: &mut [f32],
    n_q: usize,
    total_kv: usize,
    start_pos: usize,
    n_heads: usize,
    n_kv_heads: usize,
    nope_dim: usize,
    rope_dim: usize,
    v_dim: usize,
    index_topk: usize,
    scale: f32,
) -> Result<(), String> {
    if total_kv == 0 || n_heads == 0 || n_kv_heads == 0 || n_heads % n_kv_heads != 0 || nope_dim == 0 || v_dim == 0 {
        return Err("ds_csa_attn_bwd_cpu: invalid dimensions".into());
    }
    if rope_dim > 0 && (q_rope.is_none() || k_pe.is_none() || dq_rope.is_none() || dk_pe.is_none()) {
        return Err("ds_csa_attn_bwd_cpu: rope_dim > 0 requires q_rope, k_pe, dq_rope, dk_pe".into());
    }
    if sparse_idx.is_some() && index_topk == 0 {
        return Err("ds_csa_attn_bwd_cpu: sparse_idx requires index_topk > 0".into());
    }
    let rep = n_heads / n_kv_heads;

    for t in 0..n_q {
        let causal_len = (start_pos + t + 1).min(total_kv);
        let n_keys = if sparse_idx.is_some() {
            if let Some(sl) = sparse_len {
                (sl[t].max(0) as usize).min(index_topk)
            } else {
                index_topk.min(causal_len)
            }
        } else {
            causal_len
        };

        for head in 0..n_heads {
            let kv_head = head / rep;
            let qn = &q_nope[(t * n_heads + head) * nope_dim..(t * n_heads + head + 1) * nope_dim];
            let qr = q_rope.map(|b| &b[(t * n_heads + head) * rope_dim..(t * n_heads + head + 1) * rope_dim]);
            let o_row = &out[(t * n_heads + head) * v_dim..(t * n_heads + head + 1) * v_dim];
            let do_row = &dout[(t * n_heads + head) * v_dim..(t * n_heads + head + 1) * v_dim];

            let mut dsum = 0.0f32;
            for d in 0..v_dim {
                dsum += do_row[d] * o_row[d];
            }

            let lse_val = if let Some(l_buf) = lse {
                l_buf[t * n_heads + head]
            } else {
                let mut m = f32::NEG_INFINITY;
                let mut l = 0.0f32;
                for idx in 0..n_keys {
                    let s_i32 = if let Some(si) = sparse_idx {
                        si[t * index_topk + idx]
                    } else {
                        idx as i32
                    };
                    if s_i32 < 0 || (s_i32 as usize) >= total_kv {
                        continue;
                    }
                    let s = s_i32 as usize;
                    let kn = &k_nope[(s * n_kv_heads + kv_head) * nope_dim..(s * n_kv_heads + kv_head + 1) * nope_dim];
                    let mut dot = 0.0f32;
                    for d in 0..nope_dim {
                        dot += qn[d] * kn[d];
                    }
                    if rope_dim > 0 {
                        let qrv = qr.unwrap();
                        let kp = &k_pe.unwrap()[s * rope_dim..(s + 1) * rope_dim];
                        for d in 0..rope_dim {
                            dot += qrv[d] * kp[d];
                        }
                    }
                    let sc = dot * scale;
                    let m_new = m.max(sc);
                    let alpha = if m == f32::NEG_INFINITY { 0.0 } else { (m - m_new).exp() };
                    l = l * alpha + (sc - m_new).exp();
                    m = m_new;
                }
                if l > 0.0 { m + l.ln() } else { f32::NEG_INFINITY }
            };

            let dqn = &mut dq_nope[(t * n_heads + head) * nope_dim..(t * n_heads + head + 1) * nope_dim];
            dqn.fill(0.0);
            if let Some(dqr_all) = dq_rope.as_deref_mut() {
                if rope_dim > 0 {
                    dqr_all[(t * n_heads + head) * rope_dim..(t * n_heads + head + 1) * rope_dim].fill(0.0);
                }
            }

            if !lse_val.is_finite() {
                continue;
            }

            for idx in 0..n_keys {
                let s_i32 = if let Some(si) = sparse_idx {
                    si[t * index_topk + idx]
                } else {
                    idx as i32
                };
                if s_i32 < 0 || (s_i32 as usize) >= total_kv {
                    continue;
                }
                let s = s_i32 as usize;
                let kn = &k_nope[(s * n_kv_heads + kv_head) * nope_dim..(s * n_kv_heads + kv_head + 1) * nope_dim];
                let vs = &v[(s * n_kv_heads + kv_head) * v_dim..(s * n_kv_heads + kv_head + 1) * v_dim];
                let mut dot = 0.0f32;
                for d in 0..nope_dim {
                    dot += qn[d] * kn[d];
                }
                if rope_dim > 0 {
                    let qrv = qr.unwrap();
                    let kp = &k_pe.unwrap()[s * rope_dim..(s + 1) * rope_dim];
                    for d in 0..rope_dim {
                        dot += qrv[d] * kp[d];
                    }
                }
                let mut dp = 0.0f32;
                for d in 0..v_dim {
                    dp += do_row[d] * vs[d];
                }
                let p = (dot * scale - lse_val).exp();
                let ds = p * (dp - dsum) * scale;

                let dkn = &mut dk_nope[(s * n_kv_heads + kv_head) * nope_dim..(s * n_kv_heads + kv_head + 1) * nope_dim];
                for d in 0..nope_dim {
                    dqn[d] += ds * kn[d];
                    dkn[d] += ds * qn[d];
                }
                if rope_dim > 0 {
                    let qrv = qr.unwrap();
                    let kp = &k_pe.unwrap()[s * rope_dim..(s + 1) * rope_dim];
                    let dqr = &mut dq_rope.as_deref_mut().unwrap()[(t * n_heads + head) * rope_dim..(t * n_heads + head + 1) * rope_dim];
                    let dkp = &mut dk_pe.as_deref_mut().unwrap()[s * rope_dim..(s + 1) * rope_dim];
                    for d in 0..rope_dim {
                        dqr[d] += ds * kp[d];
                        dkp[d] += ds * qrv[d];
                    }
                }
                let dvs = &mut dv[(s * n_kv_heads + kv_head) * v_dim..(s * n_kv_heads + kv_head + 1) * v_dim];
                for d in 0..v_dim {
                    dvs[d] += p * do_row[d];
                }
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sinkhorn_mhc_doubly_stochastic_and_fused_vs_split() {
        let seq = 4;
        let m = 4;
        let h = 16;
        let pdim = 2 * m + m * m;
        let streams: Vec<f32> = (0..seq * m * h).map(|i| ((i as f32) * 0.13).sin()).collect();
        let proj: Vec<f32> = (0..seq * pdim).map(|i| ((i as f32) * 0.27).cos() * 2.0).collect();
        let base: Vec<f32> = (0..pdim).map(|i| ((i as f32) * 0.31 - 3.0) * 0.5).collect();
        let sub_y: Vec<f32> = (0..seq * h).map(|i| ((i as f32) * 0.19).sin() * 0.7).collect();
        let scale = [0.2f32, 0.3, 0.4];

        // Single-call fused mode
        let mut sub_in_fused = vec![0.0f32; seq * h];
        let mut streams_out_fused = vec![0.0f32; seq * m * h];
        let mut h_pre = vec![0.0f32; seq * m];
        let mut h_post = vec![0.0f32; seq * m];
        let mut h_res = vec![0.0f32; seq * m * m];
        ds_sinkhorn_mhc_fwd_cpu(
            &streams,
            Some(&proj),
            Some(&base),
            scale,
            Some(&sub_y),
            Some(&mut sub_in_fused),
            Some(&mut streams_out_fused),
            Some(&mut h_pre),
            Some(&mut h_post),
            Some(&mut h_res),
            seq,
            m,
            h,
            20,
            1e-6,
        )
        .unwrap();

        // Verify H_res is doubly stochastic (every row sum == 1 and every col sum == 1)
        for t in 0..seq {
            let mat = &h_res[t * m * m..(t + 1) * m * m];
            for &v in mat {
                assert!(v >= 0.0 && v <= 1.0 + 1e-4, "H_res entry out of [0,1]: {v}");
            }
            for i in 0..m {
                let rsum: f32 = (0..m).map(|j| mat[i * m + j]).sum();
                assert!((rsum - 1.0).abs() < 1e-4, "token {t} row {i} sum {rsum} != 1");
            }
            for j in 0..m {
                let csum: f32 = (0..m).map(|i| mat[i * m + j]).sum();
                assert!((csum - 1.0).abs() < 1e-4, "token {t} col {j} sum {csum} != 1");
            }
        }

        // Split pre-only + post-only must match fused bit-for-bit
        let mut sub_in_split = vec![0.0f32; seq * h];
        let mut h_post_s = vec![0.0f32; seq * m];
        let mut h_res_s = vec![0.0f32; seq * m * m];
        ds_sinkhorn_mhc_fwd_cpu(
            &streams,
            Some(&proj),
            Some(&base),
            scale,
            None,
            Some(&mut sub_in_split),
            None,
            None,
            Some(&mut h_post_s),
            Some(&mut h_res_s),
            seq,
            m,
            h,
            20,
            1e-6,
        )
        .unwrap();
        let mut streams_out_split = vec![0.0f32; seq * m * h];
        ds_sinkhorn_mhc_fwd_cpu(
            &streams,
            None,
            None,
            scale,
            Some(&sub_y),
            None,
            Some(&mut streams_out_split),
            None,
            Some(&mut h_post_s),
            Some(&mut h_res_s),
            seq,
            m,
            h,
            20,
            1e-6,
        )
        .unwrap();

        assert_eq!(sub_in_fused, sub_in_split);
        assert_eq!(streams_out_fused, streams_out_split);
    }

    #[test]
    fn sqrtsoftplus_extreme_logits_and_routing() {
        // Extreme logits -100..+100: finite, monotonic, accurate asymptotics
        let mut prev = -1.0f32;
        for xi in -100..=100 {
            let x = xi as f32;
            let y = ds_sqrtsoftplus_f32(x);
            assert!(y.is_finite() && y >= 0.0, "non-finite/negative at x={x}: {y}");
            assert!(y >= prev - 1e-7, "non-monotonic at x={x}: {prev} -> {y}");
            prev = y;
        }
        assert!((ds_sqrtsoftplus_f32(100.0) - 10.0).abs() < 1e-5);
        assert!(ds_sqrtsoftplus_f32(-100.0) < 1e-10);
        assert!((ds_sqrtsoftplus_f32(0.0) - 2.0f32.ln().sqrt()).abs() < 1e-6);

        // Route 2 tokens over 6 experts, top-2 with bias + norm_topk_prob + scaling
        let logits = [
            -100.0, 0.0, 2.0, 100.0, -50.0, 5.0,
            1.0, 1.0, 1.0, 1.0, 1.0, 1.0, // tie-break test
        ];
        let bias = [0.0, 0.0, 0.0, 0.0, 20.0, 0.0]; // pushes expert 4 to #1 for both tokens
        let mut scores = vec![0.0f32; 12];
        let mut idx = vec![0i32; 4];
        let mut wts = vec![0.0f32; 4];
        ds_route_sqrtsoftplus_cpu(
            &logits,
            Some(&bias),
            Some(&mut scores),
            &mut idx,
            &mut wts,
            2,
            6,
            2,
            true,
            2.5,
        )
        .unwrap();
        // Token 0: expert 4 wins via bias (+20), then expert 3 (score=10)
        assert_eq!(&idx[0..2], &[4, 3]);
        assert!((wts[0] + wts[1] - 2.5).abs() < 1e-5, "normalized weights should sum to scaling factor 2.5");
        // Token 1: expert 4 wins via bias, then expert 0 wins tie-break among equal scores
        assert_eq!(&idx[2..4], &[4, 0]);
        assert!((wts[2] + wts[3] - 2.5).abs() < 1e-5);
    }

    #[test]
    fn hash_routing_tid2eid_and_normalization() {
        let vocab = 5;
        let n_experts = 4;
        let top_k = 2;
        // Include negative entries to test Euclidean modulo
        let tid2eid: Vec<i64> = vec![
            0, 1,
            -1, 6,  // rem_euclid(4) -> 3, 2
            2, 3,
            7, -5,  // rem_euclid(4) -> 3, 3
            1, 0,
        ];
        let token_ids = [1i32, 3i32];
        let logits = [
            0.5f32, -1.0, 2.0, 4.0,
            -2.0, 1.0, 0.0, 3.0,
        ];
        let mut scores = vec![0.0f32; 8];
        let mut idx = vec![0i32; 4];
        let mut wts = vec![0.0f32; 4];
        ds_route_hash_cpu(
            &logits,
            &token_ids,
            &tid2eid,
            Some(&mut scores),
            &mut idx,
            &mut wts,
            2,
            vocab,
            n_experts,
            top_k,
            true,
            2.5,
        )
        .unwrap();

        assert_eq!(&idx[0..2], &[3, 2]);
        assert_eq!(&idx[2..4], &[3, 3]);
        assert!((wts[0] + wts[1] - 2.5).abs() < 1e-5);
        assert!((wts[2] - 1.25).abs() < 1e-5 && (wts[3] - 1.25).abs() < 1e-5);
        // Unnormalized check
        let mut wts_raw = vec![0.0f32; 4];
        ds_route_hash_cpu(
            &logits,
            &token_ids,
            &tid2eid,
            None,
            &mut idx,
            &mut wts_raw,
            2,
            vocab,
            n_experts,
            top_k,
            false,
            1.0,
        )
        .unwrap();
        assert!((wts_raw[0] - ds_sqrtsoftplus_f32(4.0)).abs() < 1e-6);
        assert!((wts_raw[1] - ds_sqrtsoftplus_f32(2.0)).abs() < 1e-6);
    }

    #[test]
    fn csa_attn_sparse_topk_matches_dense_and_subsets() {
        let n_q = 6;
        let total_kv = 6;
        let n_heads = 4;
        let n_kv_heads = 1; // CSA single compressed KV head
        let nope_dim = 8;
        let rope_dim = 4;
        let v_dim = 8;
        let scale = 1.0 / ((nope_dim + rope_dim) as f32).sqrt();

        let q_nope: Vec<f32> = (0..n_q * n_heads * nope_dim).map(|i| ((i as f32) * 0.17).sin()).collect();
        let q_rope: Vec<f32> = (0..n_q * n_heads * rope_dim).map(|i| ((i as f32) * 0.23).cos()).collect();
        let c_kv: Vec<f32> = (0..total_kv * n_kv_heads * nope_dim).map(|i| ((i as f32) * 0.11).sin()).collect();
        let k_pe: Vec<f32> = (0..total_kv * rope_dim).map(|i| ((i as f32) * 0.29).cos()).collect();

        // 1. Dense causal
        let mut out_dense = vec![0.0f32; n_q * n_heads * v_dim];
        let mut lse_dense = vec![0.0f32; n_q * n_heads];
        ds_csa_attn_fwd_cpu(
            &q_nope,
            Some(&q_rope),
            &c_kv,
            Some(&k_pe),
            &c_kv,
            None,
            None,
            &mut out_dense,
            Some(&mut lse_dense),
            n_q,
            total_kv,
            0,
            n_heads,
            n_kv_heads,
            nope_dim,
            rope_dim,
            v_dim,
            0,
            scale,
        )
        .unwrap();

        // 2. Sparse with full causal indices (index_topk == total_kv) must match dense < 1e-6
        let mut full_idx = vec![-1i32; n_q * total_kv];
        let mut full_len = vec![0i32; n_q];
        for t in 0..n_q {
            full_len[t] = (t + 1) as i32;
            for s in 0..=t {
                full_idx[t * total_kv + s] = s as i32;
            }
        }
        let mut out_sparse_full = vec![0.0f32; n_q * n_heads * v_dim];
        let mut lse_sparse_full = vec![0.0f32; n_q * n_heads];
        ds_csa_attn_fwd_cpu(
            &q_nope,
            Some(&q_rope),
            &c_kv,
            Some(&k_pe),
            &c_kv,
            Some(&full_idx),
            Some(&full_len),
            &mut out_sparse_full,
            Some(&mut lse_sparse_full),
            n_q,
            total_kv,
            0,
            n_heads,
            n_kv_heads,
            nope_dim,
            rope_dim,
            v_dim,
            total_kv,
            scale,
        )
        .unwrap();

        let max_err = out_dense
            .iter()
            .zip(out_sparse_full.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(max_err < 1e-6, "full sparse vs dense err {max_err}");
        let lse_err = lse_dense
            .iter()
            .zip(lse_sparse_full.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(lse_err < 1e-6, "full sparse vs dense lse err {lse_err}");

        // 3. Sparse with top-1 selecting only position 0: output must equal c_kv[0] exactly!
        let top1_idx = vec![0i32; n_q];
        let top1_len = vec![1i32; n_q];
        let mut out_top1 = vec![0.0f32; n_q * n_heads * v_dim];
        ds_csa_attn_fwd_cpu(
            &q_nope,
            Some(&q_rope),
            &c_kv,
            Some(&k_pe),
            &c_kv,
            Some(&top1_idx),
            Some(&top1_len),
            &mut out_top1,
            None,
            n_q,
            total_kv,
            0,
            n_heads,
            n_kv_heads,
            nope_dim,
            rope_dim,
            v_dim,
            1,
            scale,
        )
        .unwrap();
        for t in 0..n_q {
            for head in 0..n_heads {
                let got = &out_top1[(t * n_heads + head) * v_dim..(t * n_heads + head + 1) * v_dim];
                let expected = &c_kv[0..v_dim];
                for d in 0..v_dim {
                    assert!((got[d] - expected[d]).abs() < 1e-6);
                }
            }
        }
    }

    fn rel_err_slice(analytic: &[f32], numeric: &[f32]) -> f32 {
        let mut diff_sq = 0.0f64;
        let mut a_sq = 0.0f64;
        let mut n_sq = 0.0f64;
        for (&a, &n) in analytic.iter().zip(numeric.iter()) {
            let d = (a as f64) - (n as f64);
            diff_sq += d * d;
            a_sq += (a as f64) * (a as f64);
            n_sq += (n as f64) * (n as f64);
        }
        let denom = a_sq.sqrt().max(n_sq.sqrt()).max(1e-6);
        (diff_sq.sqrt() / denom) as f32
    }

    #[test]
    fn sinkhorn_mhc_bwd_finite_diff_gradient_check() {
        let seq = 3;
        let m = 4;
        let h = 6;
        let pdim = 2 * m + m * m;
        let sinkhorn_iters = 8;
        let eps = 1e-6f32;

        let streams: Vec<f32> = (0..seq * m * h).map(|i| ((i as f32) * 0.17 + 0.1).sin() * 0.6).collect();
        let norm_x: Vec<f32> = (0..seq * h).map(|i| ((i as f32) * 0.23 - 0.3).cos() * 0.5).collect();
        let fn_w: Vec<f32> = (0..pdim * h).map(|i| ((i as f32) * 0.11 + 0.2).sin() * 0.3).collect();
        let base: Vec<f32> = (0..pdim).map(|i| ((i as f32) * 0.29 - 1.0) * 0.25).collect();
        let sub_y: Vec<f32> = (0..seq * h).map(|i| ((i as f32) * 0.19).cos() * 0.7).collect();
        let scale = [0.35f32, 0.45, 0.55];

        let dstreams_out: Vec<f32> = (0..seq * m * h).map(|i| ((i as f32) * 0.31 + 0.4).sin() * 0.5).collect();
        let dsub_in: Vec<f32> = (0..seq * h).map(|i| ((i as f32) * 0.37 - 0.2).cos() * 0.5).collect();

        let compute_proj = |nx: &[f32], fw: &[f32]| -> Vec<f32> {
            let mut pr = vec![0.0f32; seq * pdim];
            for t in 0..seq {
                for k in 0..pdim {
                    let mut acc = 0.0f32;
                    for d in 0..h {
                        acc += nx[t * h + d] * fw[k * h + d];
                    }
                    pr[t * pdim + k] = acc;
                }
            }
            pr
        };

        let eval_loss = |st: &[f32], pr: &[f32], ba: &[f32], sc: [f32; 3], sy: &[f32]| -> f64 {
            let mut si = vec![0.0f32; seq * h];
            let mut so = vec![0.0f32; seq * m * h];
            ds_sinkhorn_mhc_fwd_cpu(
                st,
                Some(pr),
                Some(ba),
                sc,
                Some(sy),
                Some(&mut si),
                Some(&mut so),
                None,
                None,
                None,
                seq,
                m,
                h,
                sinkhorn_iters,
                eps,
            )
            .unwrap();
            let mut loss = 0.0f64;
            for i in 0..seq * m * h {
                loss += (so[i] as f64) * (dstreams_out[i] as f64);
            }
            for i in 0..seq * h {
                loss += (si[i] as f64) * (dsub_in[i] as f64);
            }
            loss
        };

        let proj = compute_proj(&norm_x, &fn_w);
        let mut h_pre = vec![0.0f32; seq * m];
        let mut h_post = vec![0.0f32; seq * m];
        let mut h_res = vec![0.0f32; seq * m * m];
        let mut sub_in_f = vec![0.0f32; seq * h];
        let mut streams_out_f = vec![0.0f32; seq * m * h];
        ds_sinkhorn_mhc_fwd_cpu(
            &streams,
            Some(&proj),
            Some(&base),
            scale,
            Some(&sub_y),
            Some(&mut sub_in_f),
            Some(&mut streams_out_f),
            Some(&mut h_pre),
            Some(&mut h_post),
            Some(&mut h_res),
            seq,
            m,
            h,
            sinkhorn_iters,
            eps,
        )
        .unwrap();

        let mut dx_streams = vec![0.0f32; seq * m * h];
        let mut dsub_out = vec![0.0f32; seq * h];
        let mut dproj_out = vec![0.0f32; seq * pdim];
        let mut dbase = vec![0.0f32; pdim];
        let mut dfn = vec![0.0f32; pdim * h];
        let mut dscale = [0.0f32; 3];
        ds_sinkhorn_mhc_bwd_cpu(
            Some(&streams),
            Some(&proj),
            Some(&base),
            Some(&norm_x),
            scale,
            Some(&sub_y),
            Some(&dstreams_out),
            Some(&dsub_in),
            None,
            None,
            None,
            Some(&mut dx_streams),
            Some(&mut dsub_out),
            Some(&mut dproj_out),
            Some(&mut dbase),
            Some(&mut dfn),
            Some(&mut dscale),
            seq,
            m,
            h,
            sinkhorn_iters,
            eps,
        )
        .unwrap();

        // Stream-only mode (proj = None) must match full mode dx_streams & dsub_out bit-for-bit.
        let mut dx_only = vec![0.0f32; seq * m * h];
        let mut dy_only = vec![0.0f32; seq * h];
        ds_sinkhorn_mhc_bwd_cpu(
            None,
            None,
            None,
            None,
            scale,
            None,
            Some(&dstreams_out),
            Some(&dsub_in),
            Some(&h_pre),
            Some(&h_post),
            Some(&h_res),
            Some(&mut dx_only),
            Some(&mut dy_only),
            None,
            None,
            None,
            None,
            seq,
            m,
            h,
            sinkhorn_iters,
            eps,
        )
        .unwrap();
        assert_eq!(dx_streams, dx_only);
        assert_eq!(dsub_out, dy_only);

        let delta = 3e-3f32;

        // 1. dx_streams
        let mut num_dx = vec![0.0f32; streams.len()];
        for idx in 0..streams.len() {
            let mut st_p = streams.clone();
            let mut st_m = streams.clone();
            st_p[idx] += delta;
            st_m[idx] -= delta;
            num_dx[idx] = ((eval_loss(&st_p, &proj, &base, scale, &sub_y) - eval_loss(&st_m, &proj, &base, scale, &sub_y))
                / (2.0 * delta as f64)) as f32;
        }
        let err_dx = rel_err_slice(&dx_streams, &num_dx);
        assert!(err_dx < 1e-3, "dx_streams rel err {err_dx}");

        // 2. dsub_out
        let mut num_dy = vec![0.0f32; sub_y.len()];
        for idx in 0..sub_y.len() {
            let mut sy_p = sub_y.clone();
            let mut sy_m = sub_y.clone();
            sy_p[idx] += delta;
            sy_m[idx] -= delta;
            num_dy[idx] = ((eval_loss(&streams, &proj, &base, scale, &sy_p) - eval_loss(&streams, &proj, &base, scale, &sy_m))
                / (2.0 * delta as f64)) as f32;
        }
        let err_dy = rel_err_slice(&dsub_out, &num_dy);
        assert!(err_dy < 1e-3, "dsub_out rel err {err_dy}");

        // 3. dbase
        let mut num_db = vec![0.0f32; base.len()];
        for idx in 0..base.len() {
            let mut b_p = base.clone();
            let mut b_m = base.clone();
            b_p[idx] += delta;
            b_m[idx] -= delta;
            num_db[idx] = ((eval_loss(&streams, &proj, &b_p, scale, &sub_y) - eval_loss(&streams, &proj, &b_m, scale, &sub_y))
                / (2.0 * delta as f64)) as f32;
        }
        let err_db = rel_err_slice(&dbase, &num_db);
        assert!(err_db < 1e-3, "dbase rel err {err_db}");

        // 4. dscale
        let mut num_ds = [0.0f32; 3];
        for idx in 0..3 {
            let mut s_p = scale;
            let mut s_m = scale;
            s_p[idx] += delta;
            s_m[idx] -= delta;
            num_ds[idx] = ((eval_loss(&streams, &proj, &base, s_p, &sub_y) - eval_loss(&streams, &proj, &base, s_m, &sub_y))
                / (2.0 * delta as f64)) as f32;
        }
        let err_ds = rel_err_slice(&dscale, &num_ds);
        assert!(err_ds < 1e-3, "dscale rel err {err_ds}");

        // 5. dfn
        let mut num_dfn = vec![0.0f32; fn_w.len()];
        for idx in 0..fn_w.len() {
            let mut f_p = fn_w.clone();
            let mut f_m = fn_w.clone();
            f_p[idx] += delta;
            f_m[idx] -= delta;
            let pr_p = compute_proj(&norm_x, &f_p);
            let pr_m = compute_proj(&norm_x, &f_m);
            num_dfn[idx] = ((eval_loss(&streams, &pr_p, &base, scale, &sub_y) - eval_loss(&streams, &pr_m, &base, scale, &sub_y))
                / (2.0 * delta as f64)) as f32;
        }
        let err_dfn = rel_err_slice(&dfn, &num_dfn);
        assert!(err_dfn < 1e-3, "dfn rel err {err_dfn}");
    }

    #[test]
    fn csa_attn_bwd_finite_diff_dense_and_sparse() {
        // Test 1: Dense causal MLA (n_kv_heads == n_heads, v_dim != nope_dim, rope_dim > 0)
        {
            let n_q = 4;
            let total_kv = 4;
            let n_heads = 2;
            let n_kv_heads = 2;
            let nope_dim = 5;
            let rope_dim = 4;
            let v_dim = 6;
            let scale = 1.0 / ((nope_dim + rope_dim) as f32).sqrt();

            let q_nope: Vec<f32> = (0..n_q * n_heads * nope_dim).map(|i| ((i as f32) * 0.13 + 0.2).sin() * 0.7).collect();
            let q_rope: Vec<f32> = (0..n_q * n_heads * rope_dim).map(|i| ((i as f32) * 0.19 - 0.1).cos() * 0.7).collect();
            let k_nope: Vec<f32> = (0..total_kv * n_kv_heads * nope_dim).map(|i| ((i as f32) * 0.23 + 0.3).cos() * 0.6).collect();
            let k_pe: Vec<f32> = (0..total_kv * rope_dim).map(|i| ((i as f32) * 0.29 - 0.2).sin() * 0.6).collect();
            let v: Vec<f32> = (0..total_kv * n_kv_heads * v_dim).map(|i| ((i as f32) * 0.31 + 0.1).sin() * 0.8).collect();
            let dout: Vec<f32> = (0..n_q * n_heads * v_dim).map(|i| ((i as f32) * 0.37 - 0.3).cos() * 0.5).collect();

            let mut out = vec![0.0f32; n_q * n_heads * v_dim];
            let mut lse = vec![0.0f32; n_q * n_heads];
            ds_csa_attn_fwd_cpu(
                &q_nope, Some(&q_rope), &k_nope, Some(&k_pe), &v, None, None, &mut out, Some(&mut lse),
                n_q, total_kv, 0, n_heads, n_kv_heads, nope_dim, rope_dim, v_dim, 0, scale,
            ).unwrap();

            let mut dq_nope = vec![0.0f32; q_nope.len()];
            let mut dq_rope = vec![0.0f32; q_rope.len()];
            let mut dk_nope = vec![0.0f32; k_nope.len()];
            let mut dk_pe = vec![0.0f32; k_pe.len()];
            let mut dv = vec![0.0f32; v.len()];
            ds_csa_attn_bwd_cpu(
                &q_nope, Some(&q_rope), &k_nope, Some(&k_pe), &v, &out, Some(&lse), &dout, None, None,
                &mut dq_nope, Some(&mut dq_rope), &mut dk_nope, Some(&mut dk_pe), &mut dv,
                n_q, total_kv, 0, n_heads, n_kv_heads, nope_dim, rope_dim, v_dim, 0, scale,
            ).unwrap();

            let eval = |qn: &[f32], qr: &[f32], kn: &[f32], kp: &[f32], vv: &[f32]| -> f64 {
                let mut o = vec![0.0f32; n_q * n_heads * v_dim];
                ds_csa_attn_fwd_cpu(
                    qn, Some(qr), kn, Some(kp), vv, None, None, &mut o, None,
                    n_q, total_kv, 0, n_heads, n_kv_heads, nope_dim, rope_dim, v_dim, 0, scale,
                ).unwrap();
                o.iter().zip(dout.iter()).map(|(&a, &b)| (a as f64) * (b as f64)).sum()
            };

            let delta = 3e-3f32;
            let mut num = vec![0.0f32; q_nope.len()];
            for i in 0..q_nope.len() {
                let (mut a, mut b) = (q_nope.clone(), q_nope.clone());
                a[i] += delta; b[i] -= delta;
                num[i] = ((eval(&a, &q_rope, &k_nope, &k_pe, &v) - eval(&b, &q_rope, &k_nope, &k_pe, &v)) / (2.0 * delta as f64)) as f32;
            }
            assert!(rel_err_slice(&dq_nope, &num) < 1e-3, "dense dq_nope err {}", rel_err_slice(&dq_nope, &num));

            let mut num = vec![0.0f32; q_rope.len()];
            for i in 0..q_rope.len() {
                let (mut a, mut b) = (q_rope.clone(), q_rope.clone());
                a[i] += delta; b[i] -= delta;
                num[i] = ((eval(&q_nope, &a, &k_nope, &k_pe, &v) - eval(&q_nope, &b, &k_nope, &k_pe, &v)) / (2.0 * delta as f64)) as f32;
            }
            assert!(rel_err_slice(&dq_rope, &num) < 1e-3, "dense dq_rope err {}", rel_err_slice(&dq_rope, &num));

            let mut num = vec![0.0f32; k_nope.len()];
            for i in 0..k_nope.len() {
                let (mut a, mut b) = (k_nope.clone(), k_nope.clone());
                a[i] += delta; b[i] -= delta;
                num[i] = ((eval(&q_nope, &q_rope, &a, &k_pe, &v) - eval(&q_nope, &q_rope, &b, &k_pe, &v)) / (2.0 * delta as f64)) as f32;
            }
            assert!(rel_err_slice(&dk_nope, &num) < 1e-3, "dense dk_nope err {}", rel_err_slice(&dk_nope, &num));

            let mut num = vec![0.0f32; k_pe.len()];
            for i in 0..k_pe.len() {
                let (mut a, mut b) = (k_pe.clone(), k_pe.clone());
                a[i] += delta; b[i] -= delta;
                num[i] = ((eval(&q_nope, &q_rope, &k_nope, &a, &v) - eval(&q_nope, &q_rope, &k_nope, &b, &v)) / (2.0 * delta as f64)) as f32;
            }
            assert!(rel_err_slice(&dk_pe, &num) < 1e-3, "dense dk_pe err {}", rel_err_slice(&dk_pe, &num));

            let mut num = vec![0.0f32; v.len()];
            for i in 0..v.len() {
                let (mut a, mut b) = (v.clone(), v.clone());
                a[i] += delta; b[i] -= delta;
                num[i] = ((eval(&q_nope, &q_rope, &k_nope, &k_pe, &a) - eval(&q_nope, &q_rope, &k_nope, &k_pe, &b)) / (2.0 * delta as f64)) as f32;
            }
            assert!(rel_err_slice(&dv, &num) < 1e-3, "dense dv err {}", rel_err_slice(&dv, &num));
        }

        // Test 2: Sparse Lightning Indexer CSA (n_kv_heads == 1, v == c_kv, lse == None recomputed on the fly)
        {
            let n_q = 5;
            let total_kv = 5;
            let n_heads = 3;
            let n_kv_heads = 1;
            let hd = 6;
            let rope_dim = 4;
            let index_topk = 3;
            let scale = 1.0 / ((hd + rope_dim) as f32).sqrt();

            let q_nope: Vec<f32> = (0..n_q * n_heads * hd).map(|i| ((i as f32) * 0.11 + 0.1).sin() * 0.6).collect();
            let q_rope: Vec<f32> = (0..n_q * n_heads * rope_dim).map(|i| ((i as f32) * 0.17 - 0.2).cos() * 0.6).collect();
            let c_kv: Vec<f32> = (0..total_kv * hd).map(|i| ((i as f32) * 0.21 + 0.2).cos() * 0.7).collect();
            let k_pe: Vec<f32> = (0..total_kv * rope_dim).map(|i| ((i as f32) * 0.27 - 0.1).sin() * 0.7).collect();
            let dout: Vec<f32> = (0..n_q * n_heads * hd).map(|i| ((i as f32) * 0.33 + 0.3).sin() * 0.5).collect();

            // Sparse Lightning Indexer selection (causal subsets of size <= index_topk)
            let sparse_idx: Vec<i32> = vec![
                0, -1, -1,
                0, 1, -1,
                0, 2, -1,
                0, 1, 3,
                1, 2, 4,
            ];
            let sparse_len: Vec<i32> = vec![1, 2, 2, 3, 3];

            let mut out = vec![0.0f32; n_q * n_heads * hd];
            ds_csa_attn_fwd_cpu(
                &q_nope, Some(&q_rope), &c_kv, Some(&k_pe), &c_kv, Some(&sparse_idx), Some(&sparse_len),
                &mut out, None, n_q, total_kv, 0, n_heads, n_kv_heads, hd, rope_dim, hd, index_topk, scale,
            ).unwrap();

            let mut dq_nope = vec![0.0f32; q_nope.len()];
            let mut dq_rope = vec![0.0f32; q_rope.len()];
            let mut dk_nope = vec![0.0f32; c_kv.len()];
            let mut dk_pe = vec![0.0f32; k_pe.len()];
            let mut dv = vec![0.0f32; c_kv.len()];
            ds_csa_attn_bwd_cpu(
                &q_nope, Some(&q_rope), &c_kv, Some(&k_pe), &c_kv, &out, None, &dout,
                Some(&sparse_idx), Some(&sparse_len),
                &mut dq_nope, Some(&mut dq_rope), &mut dk_nope, Some(&mut dk_pe), &mut dv,
                n_q, total_kv, 0, n_heads, n_kv_heads, hd, rope_dim, hd, index_topk, scale,
            ).unwrap();
            let dc_kv: Vec<f32> = dk_nope.iter().zip(dv.iter()).map(|(a, b)| a + b).collect();

            let eval = |qn: &[f32], qr: &[f32], ckv: &[f32], kp: &[f32]| -> f64 {
                let mut o = vec![0.0f32; n_q * n_heads * hd];
                ds_csa_attn_fwd_cpu(
                    qn, Some(qr), ckv, Some(kp), ckv, Some(&sparse_idx), Some(&sparse_len),
                    &mut o, None, n_q, total_kv, 0, n_heads, n_kv_heads, hd, rope_dim, hd, index_topk, scale,
                ).unwrap();
                o.iter().zip(dout.iter()).map(|(&a, &b)| (a as f64) * (b as f64)).sum()
            };

            let delta = 3e-3f32;
            let mut num = vec![0.0f32; q_nope.len()];
            for i in 0..q_nope.len() {
                let (mut a, mut b) = (q_nope.clone(), q_nope.clone());
                a[i] += delta; b[i] -= delta;
                num[i] = ((eval(&a, &q_rope, &c_kv, &k_pe) - eval(&b, &q_rope, &c_kv, &k_pe)) / (2.0 * delta as f64)) as f32;
            }
            assert!(rel_err_slice(&dq_nope, &num) < 1e-3, "sparse dq_nope err {}", rel_err_slice(&dq_nope, &num));

            let mut num = vec![0.0f32; q_rope.len()];
            for i in 0..q_rope.len() {
                let (mut a, mut b) = (q_rope.clone(), q_rope.clone());
                a[i] += delta; b[i] -= delta;
                num[i] = ((eval(&q_nope, &a, &c_kv, &k_pe) - eval(&q_nope, &b, &c_kv, &k_pe)) / (2.0 * delta as f64)) as f32;
            }
            assert!(rel_err_slice(&dq_rope, &num) < 1e-3, "sparse dq_rope err {}", rel_err_slice(&dq_rope, &num));

            let mut num = vec![0.0f32; c_kv.len()];
            for i in 0..c_kv.len() {
                let (mut a, mut b) = (c_kv.clone(), c_kv.clone());
                a[i] += delta; b[i] -= delta;
                num[i] = ((eval(&q_nope, &q_rope, &a, &k_pe) - eval(&q_nope, &q_rope, &b, &k_pe)) / (2.0 * delta as f64)) as f32;
            }
            assert!(rel_err_slice(&dc_kv, &num) < 1e-3, "sparse dc_kv err {}", rel_err_slice(&dc_kv, &num));

            let mut num = vec![0.0f32; k_pe.len()];
            for i in 0..k_pe.len() {
                let (mut a, mut b) = (k_pe.clone(), k_pe.clone());
                a[i] += delta; b[i] -= delta;
                num[i] = ((eval(&q_nope, &q_rope, &c_kv, &a) - eval(&q_nope, &q_rope, &c_kv, &b)) / (2.0 * delta as f64)) as f32;
            }
            assert!(rel_err_slice(&dk_pe, &num) < 1e-3, "sparse dk_pe err {}", rel_err_slice(&dk_pe, &num));
        }
    }
}
