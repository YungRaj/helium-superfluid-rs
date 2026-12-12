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
}
