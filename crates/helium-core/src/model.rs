//! SOTA Decoder-Only Transformer for Helium Superfluid:
//! - Pre-RMSNorm
//! - Grouped-Query Attention (GQA) with optional QK-Norm
//! - Rotary Position Embeddings (RoPE)
//! - Online-softmax Causal Attention (forward + backward)
//! - SwiGLU Feed-Forward Network
//! - KV-Cache autoregressive inference

use crate::config::{ActFn, ModelConfig};
use crate::moe::MoeLayer;
use crate::tensor::{Rng, Tensor};

/// Assign monotonically increasing document IDs to a flat token sequence, incrementing
/// `doc_id` immediately after each `eos_id` token so packed documents never cross-attend.
pub fn compute_doc_ids(tokens: &[usize], eos_id: usize) -> Vec<u32> {
    let mut out = Vec::with_capacity(tokens.len());
    let mut doc_id = 0u32;
    for &tok in tokens {
        out.push(doc_id);
        if tok == eos_id {
            doc_id = doc_id.saturating_add(1);
        }
    }
    out
}

/// Compute per-position document IDs for a `[batch, seq_len]` packed `i32` token batch,
/// resetting `doc_id = 0` at the start of each sequence and incrementing right after `eos_id`.
pub fn compute_doc_ids_batch(tokens: &[i32], batch: usize, seq_len: usize, eos_id: i32) -> Vec<u32> {
    debug_assert_eq!(tokens.len(), batch * seq_len);
    let mut out = Vec::with_capacity(tokens.len());
    for b in 0..batch {
        let mut doc_id = 0u32;
        let row = &tokens[b * seq_len..(b + 1) * seq_len];
        for &tok in row {
            out.push(doc_id);
            if tok == eos_id {
                doc_id = doc_id.saturating_add(1);
            }
        }
    }
    out
}

/// Pure-Rust causal GQA forward with optional document-boundary masking, sliding window, and tanh logit softcapping.
#[allow(clippy::too_many_arguments)]
pub(crate) fn gemma_causal_gqa_fwd(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    out: &mut [f32],
    mut lse: Option<&mut [f32]>,
    doc_ids: Option<&[u32]>,
    batch: usize,
    seq_q: usize,
    seq_kv: usize,
    pos_offset: usize,
    n_heads: usize,
    n_kv_heads: usize,
    head_dim: usize,
    scale: f32,
    window: usize,
    softcap: Option<f32>,
) {
    let gqa_group = n_heads / n_kv_heads;
    let q_stride = n_heads * head_dim;
    let kv_stride = n_kv_heads * head_dim;
    let mut scores = vec![0.0f32; seq_kv];

    for b in 0..batch {
        let doc_row = doc_ids.map(|d| &d[b * seq_q..(b + 1) * seq_q]);
        for h in 0..n_heads {
            let kvh = h / gqa_group;
            for t in 0..seq_q {
                let abs_t = pos_offset + t;
                let s_start = if window > 0 { abs_t.saturating_sub(window - 1) } else { 0 };
                let s_end = abs_t.min(seq_kv - 1);
                let q_doc = doc_row.map(|r| r[t]);
                let q_off = (b * seq_q + t) * q_stride + h * head_dim;
                let q_vec = &q[q_off..q_off + head_dim];

                let mut max_score = f32::NEG_INFINITY;
                for s in s_start..=s_end {
                    if let (Some(qd), Some(dr)) = (q_doc, doc_row) {
                        if dr[s] != qd {
                            continue;
                        }
                    }
                    let k_off = (b * seq_kv + s) * kv_stride + kvh * head_dim;
                    let k_vec = &k[k_off..k_off + head_dim];
                    let mut dot = 0.0f32;
                    for d in 0..head_dim {
                        dot += q_vec[d] * k_vec[d];
                    }
                    let mut sc = dot * scale;
                    if let Some(cap) = softcap {
                        sc = cap * (sc / cap).tanh();
                    }
                    scores[s] = sc;
                    if sc > max_score {
                        max_score = sc;
                    }
                }

                let mut sum_exp = 0.0f32;
                let out_slice = &mut out[q_off..q_off + head_dim];
                out_slice.fill(0.0);

                for s in s_start..=s_end {
                    if let (Some(qd), Some(dr)) = (q_doc, doc_row) {
                        if dr[s] != qd {
                            continue;
                        }
                    }
                    let e = (scores[s] - max_score).exp();
                    sum_exp += e;
                    let v_off = (b * seq_kv + s) * kv_stride + kvh * head_dim;
                    let v_vec = &v[v_off..v_off + head_dim];
                    for d in 0..head_dim {
                        out_slice[d] += e * v_vec[d];
                    }
                }

                let inv_sum = 1.0 / sum_exp.max(1e-30);
                for d in 0..head_dim {
                    out_slice[d] *= inv_sum;
                }
                if let Some(ref mut lse_buf) = lse {
                    lse_buf[(b * n_heads + h) * seq_q + t] = max_score + sum_exp.max(1e-30).ln();
                }
            }
        }
    }
}

/// Pure-Rust causal GQA backward with optional document-boundary masking, sliding window, and tanh logit softcapping.
#[allow(clippy::too_many_arguments)]
fn gemma_causal_gqa_bwd(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    out: &[f32],
    lse: &[f32],
    dout: &[f32],
    dq: &mut [f32],
    dk: &mut [f32],
    dv: &mut [f32],
    doc_ids: Option<&[u32]>,
    batch: usize,
    seq_len: usize,
    n_heads: usize,
    n_kv_heads: usize,
    head_dim: usize,
    scale: f32,
    window: usize,
    softcap: Option<f32>,
) {
    let gqa_group = n_heads / n_kv_heads;
    let q_stride = n_heads * head_dim;
    let kv_stride = n_kv_heads * head_dim;

    for b in 0..batch {
        let doc_row = doc_ids.map(|d| &d[b * seq_len..(b + 1) * seq_len]);
        for h in 0..n_heads {
            let kvh = h / gqa_group;
            for t in 0..seq_len {
                let s_start = if window > 0 { t.saturating_sub(window - 1) } else { 0 };
                let q_doc = doc_row.map(|r| r[t]);
                let q_off = (b * seq_len + t) * q_stride + h * head_dim;
                let q_vec = &q[q_off..q_off + head_dim];
                let o_vec = &out[q_off..q_off + head_dim];
                let do_vec = &dout[q_off..q_off + head_dim];
                let lse_val = lse[(b * n_heads + h) * seq_len + t];

                let mut d_val = 0.0f32;
                for d in 0..head_dim {
                    d_val += do_vec[d] * o_vec[d];
                }

                for s in s_start..=t {
                    if let (Some(qd), Some(dr)) = (q_doc, doc_row) {
                        if dr[s] != qd {
                            continue;
                        }
                    }
                    let kv_off = (b * seq_len + s) * kv_stride + kvh * head_dim;
                    let k_vec = &k[kv_off..kv_off + head_dim];
                    let v_vec = &v[kv_off..kv_off + head_dim];

                    let mut dot = 0.0f32;
                    let mut dp = 0.0f32;
                    for d in 0..head_dim {
                        dot += q_vec[d] * k_vec[d];
                        dp += do_vec[d] * v_vec[d];
                    }
                    let raw = dot * scale;
                    let (sc, cap_deriv) = if let Some(cap) = softcap {
                        let th = (raw / cap).tanh();
                        (cap * th, 1.0 - th * th)
                    } else {
                        (raw, 1.0)
                    };
                    let p = (sc - lse_val).exp();
                    let ds_sc = p * (dp - d_val) * cap_deriv * scale;

                    for d in 0..head_dim {
                        dv[kv_off + d] += p * do_vec[d];
                        dq[q_off + d] += ds_sc * k_vec[d];
                        dk[kv_off + d] += ds_sc * q_vec[d];
                    }
                }
            }
        }
    }
}

/// Apply `cap * tanh(x / cap)` in-place.
#[inline]
pub(crate) fn apply_softcap_inplace(x: &mut [f32], cap: f32) {
    let inv = 1.0 / cap;
    for v in x.iter_mut() {
        *v = cap * (*v * inv).tanh();
    }
}

/// Backward of `y = cap * tanh(x / cap)` in-place on `dy` given `pre_cap`.
#[inline]
fn apply_softcap_bwd_inplace(pre_cap: &[f32], dy: &mut [f32], cap: f32) {
    let inv = 1.0 / cap;
    for (&x, g) in pre_cap.iter().zip(dy.iter_mut()) {
        let th = (x * inv).tanh();
        *g *= 1.0 - th * th;
    }
}

/// Pure-Rust causal GQA forward with document-boundary masking (`k <= q` AND `doc_ids[q] == doc_ids[k]`).
#[allow(clippy::too_many_arguments)]
fn masked_causal_gqa_fwd(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    out: &mut [f32],
    mut lse: Option<&mut [f32]>,
    doc_ids: &[u32],
    batch: usize,
    seq_len: usize,
    n_heads: usize,
    n_kv_heads: usize,
    head_dim: usize,
    scale: f32,
) {
    let gqa_group = n_heads / n_kv_heads;
    let q_stride = n_heads * head_dim;
    let kv_stride = n_kv_heads * head_dim;
    let mut scores = vec![0.0f32; seq_len];

    for b in 0..batch {
        let doc_row = &doc_ids[b * seq_len..(b + 1) * seq_len];
        for h in 0..n_heads {
            let kvh = h / gqa_group;
            for t in 0..seq_len {
                let q_doc = doc_row[t];
                let q_off = (b * seq_len + t) * q_stride + h * head_dim;
                let q_vec = &q[q_off..q_off + head_dim];

                let mut max_score = f32::NEG_INFINITY;
                for s in 0..=t {
                    if doc_row[s] != q_doc {
                        continue;
                    }
                    let k_off = (b * seq_len + s) * kv_stride + kvh * head_dim;
                    let k_vec = &k[k_off..k_off + head_dim];
                    let mut dot = 0.0f32;
                    for d in 0..head_dim {
                        dot += q_vec[d] * k_vec[d];
                    }
                    let sc = dot * scale;
                    scores[s] = sc;
                    if sc > max_score {
                        max_score = sc;
                    }
                }

                let mut sum_exp = 0.0f32;
                let out_slice = &mut out[q_off..q_off + head_dim];
                out_slice.fill(0.0);

                for s in 0..=t {
                    if doc_row[s] != q_doc {
                        continue;
                    }
                    let e = (scores[s] - max_score).exp();
                    sum_exp += e;
                    let v_off = (b * seq_len + s) * kv_stride + kvh * head_dim;
                    let v_vec = &v[v_off..v_off + head_dim];
                    for d in 0..head_dim {
                        out_slice[d] += e * v_vec[d];
                    }
                }

                let inv_sum = 1.0 / sum_exp;
                for d in 0..head_dim {
                    out_slice[d] *= inv_sum;
                }
                if let Some(ref mut lse_buf) = lse {
                    lse_buf[(b * n_heads + h) * seq_len + t] = max_score + sum_exp.ln();
                }
            }
        }
    }
}

/// Pure-Rust causal GQA backward with document-boundary masking (`k <= q` AND `doc_ids[q] == doc_ids[k]`).
#[allow(clippy::too_many_arguments)]
fn masked_causal_gqa_bwd(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    out: &[f32],
    lse: &[f32],
    dout: &[f32],
    dq: &mut [f32],
    dk: &mut [f32],
    dv: &mut [f32],
    doc_ids: &[u32],
    batch: usize,
    seq_len: usize,
    n_heads: usize,
    n_kv_heads: usize,
    head_dim: usize,
    scale: f32,
) {
    let gqa_group = n_heads / n_kv_heads;
    let q_stride = n_heads * head_dim;
    let kv_stride = n_kv_heads * head_dim;

    for b in 0..batch {
        let doc_row = &doc_ids[b * seq_len..(b + 1) * seq_len];
        for h in 0..n_heads {
            let kvh = h / gqa_group;
            for t in 0..seq_len {
                let q_doc = doc_row[t];
                let q_off = (b * seq_len + t) * q_stride + h * head_dim;
                let q_vec = &q[q_off..q_off + head_dim];
                let out_vec = &out[q_off..q_off + head_dim];
                let dout_vec = &dout[q_off..q_off + head_dim];
                let lse_val = lse[(b * n_heads + h) * seq_len + t];

                let mut d_dot = 0.0f32;
                for d in 0..head_dim {
                    d_dot += dout_vec[d] * out_vec[d];
                }

                for s in 0..=t {
                    if doc_row[s] != q_doc {
                        continue;
                    }
                    let kv_off = (b * seq_len + s) * kv_stride + kvh * head_dim;
                    let k_vec = &k[kv_off..kv_off + head_dim];
                    let v_vec = &v[kv_off..kv_off + head_dim];

                    let mut dot = 0.0f32;
                    for d in 0..head_dim {
                        dot += q_vec[d] * k_vec[d];
                    }
                    let p = (dot * scale - lse_val).exp();

                    let mut dp = 0.0f32;
                    for d in 0..head_dim {
                        dv[kv_off + d] += p * dout_vec[d];
                        dp += dout_vec[d] * v_vec[d];
                    }
                    let ds = p * (dp - d_dot) * scale;
                    for d in 0..head_dim {
                        dq[q_off + d] += ds * k_vec[d];
                        dk[kv_off + d] += ds * q_vec[d];
                    }
                }
            }
        }
    }
}

/// Flat parameter-vector indices for a single transformer layer.
#[derive(Clone, Copy, Debug)]
pub struct LayerParamIndices {
    /// Index of pre-attention RMSNorm weight.
    pub attn_norm: usize,
    /// Index of query projection weight `wq`.
    pub wq: usize,
    /// Index of key projection weight `wk`.
    pub wk: usize,
    /// Index of value projection weight `wv`.
    pub wv: usize,
    /// Index of output projection weight `wo`.
    pub wo: usize,
    /// Optional index of query projection bias `bq`.
    pub bq: Option<usize>,
    /// Optional index of key projection bias `bk`.
    pub bk: Option<usize>,
    /// Optional index of value projection bias `bv`.
    pub bv: Option<usize>,
    /// Optional index of per-head query RMSNorm weight `q_norm`.
    pub q_norm: Option<usize>,
    /// Optional index of per-head key RMSNorm weight `k_norm`.
    pub k_norm: Option<usize>,
    /// Optional index of post-attention RMSNorm weight `post_attn_norm` (Gemma 2/3/4).
    pub post_attn_norm: Option<usize>,
    /// Index of pre-FFN RMSNorm weight.
    pub ffn_norm: usize,
    /// Index of SwiGLU/GeGLU gate projection weight `w_gate`.
    pub w_gate: usize,
    /// Index of up projection weight `w_up`.
    pub w_up: usize,
    /// Index of down projection weight `w_down`.
    pub w_down: usize,
    /// Optional index of post-FFN RMSNorm weight `post_ffn_norm` (Gemma 2/3/4).
    pub post_ffn_norm: Option<usize>,
}

/// Computes the flat parameter indices for `layer_idx` given `cfg`.
pub fn layer_param_indices(cfg: &ModelConfig, layer_idx: usize) -> LayerParamIndices {
    let base = 1 + layer_idx * cfg.per_layer_params();
    let mut cur = base + 5;
    let (bq, bk, bv) = if cfg.qkv_bias {
        let idx = (Some(cur), Some(cur + 1), Some(cur + 2));
        cur += 3;
        idx
    } else {
        (None, None, None)
    };
    let (q_norm, k_norm) = if cfg.qk_norm {
        let idx = (Some(cur), Some(cur + 1));
        cur += 2;
        idx
    } else {
        (None, None)
    };
    let post_attn_norm = if cfg.gemma_post_norms() {
        let idx = Some(cur);
        cur += 1;
        idx
    } else {
        None
    };
    let ffn_norm = cur;
    let w_gate = cur + 1;
    let w_up = cur + 2;
    let w_down = cur + 3;
    let post_ffn_norm = if cfg.gemma_post_norms() {
        Some(cur + 4)
    } else {
        None
    };
    LayerParamIndices {
        attn_norm: base,
        wq: base + 1,
        wk: base + 2,
        wv: base + 3,
        wo: base + 4,
        bq,
        bk,
        bv,
        q_norm,
        k_norm,
        post_attn_norm,
        ffn_norm,
        w_gate,
        w_up,
        w_down,
        post_ffn_norm,
    }
}

/// Applies gated activation (`act(gate) * up`) elementwise into `out`.
#[inline]
pub fn gated_act_fwd(act: ActFn, gate: &[f32], up: &[f32], out: &mut [f32]) {
    match act {
        ActFn::Silu => helium_kernels::swiglu_fwd(gate, up, out),
        ActFn::GeluTanh => {
            const K: f32 = 0.797_884_6; // sqrt(2 / pi)
            const C: f32 = 0.044_715;
            for i in 0..gate.len() {
                let g = gate[i];
                let z = K * (g + C * g * g * g);
                let gelu = 0.5 * g * (1.0 + z.tanh());
                out[i] = gelu * up[i];
            }
        }
    }
}

/// Computes backward gradients `dgate` and `dup` for [`gated_act_fwd`].
#[inline]
pub fn gated_act_bwd(
    act: ActFn,
    dout: &[f32],
    gate: &[f32],
    up: &[f32],
    dgate: &mut [f32],
    dup: &mut [f32],
) {
    match act {
        ActFn::Silu => helium_kernels::swiglu_bwd(dout, gate, up, dgate, dup),
        ActFn::GeluTanh => {
            const K: f32 = 0.797_884_6; // sqrt(2 / pi)
            const C: f32 = 0.044_715;
            for i in 0..dout.len() {
                let g = gate[i];
                let u = up[i];
                let dy = dout[i];
                let g2 = g * g;
                let z = K * (g + C * g2 * g);
                let t = z.tanh();
                let gelu = 0.5 * g * (1.0 + t);
                let dgelu = 0.5 * (1.0 + t) + 0.5 * g * (1.0 - t * t) * K * (1.0 + 3.0 * C * g2);
                dup[i] = dy * gelu;
                dgate[i] = dy * u * dgelu;
            }
        }
    }
}

#[inline]
fn add_bias_rows(mat: &mut [f32], bias: Option<&Tensor>, rows: usize, cols: usize) {
    if let Some(b) = bias {
        for r in 0..rows {
            let row = &mut mat[r * cols..(r + 1) * cols];
            for c in 0..cols {
                row[c] += b.data[c];
            }
        }
    }
}

#[inline]
fn accum_bias_grad(dmat: &[f32], dbias: &mut [f32], rows: usize, cols: usize) {
    for r in 0..rows {
        let row = &dmat[r * cols..(r + 1) * cols];
        for c in 0..cols {
            dbias[c] += row[c];
        }
    }
}

#[inline]
fn embed_lookup(tokens: &[i32], emb: &[f32], x: &mut [f32], vocab_size: usize, dim: usize, scale: bool) {
    let s = if scale { (dim as f32).sqrt() } else { 1.0 };
    for (i, &tok) in tokens.iter().enumerate() {
        let tid = (tok.max(0) as usize).min(vocab_size - 1);
        let src = &emb[tid * dim..(tid + 1) * dim];
        let dst = &mut x[i * dim..(i + 1) * dim];
        if scale {
            for d in 0..dim {
                dst[d] = src[d] * s;
            }
        } else {
            dst.copy_from_slice(src);
        }
    }
}

#[inline]
fn embed_scatter_grad(tokens: &[i32], dx: &[f32], emb_grad: &mut [f32], vocab_size: usize, dim: usize, scale: bool) {
    let s = if scale { (dim as f32).sqrt() } else { 1.0 };
    for (i, &tok) in tokens.iter().enumerate() {
        let tid = (tok.max(0) as usize).min(vocab_size - 1);
        let dst = &mut emb_grad[tid * dim..(tid + 1) * dim];
        let src = &dx[i * dim..(i + 1) * dim];
        for d in 0..dim {
            dst[d] += s * src[d];
        }
    }
}

/// Splice visual token embeddings into a sequence of text token embeddings by replacing each
/// occurrence of `image_pad_id` in `tokens` with the next `[num_visual_tokens, dim]` slice from
/// `visual_embeds`.
///
/// - `tok_embeds`: flat `[tokens.len(), dim]` text embeddings
/// - `tokens`: token IDs of length `N`
/// - `image_pad_id`: placeholder token ID marking where each image's embeddings should be expanded
/// - `visual_embeds`: slice of flat `[num_visual_tokens_i * dim]` embeddings, one per image
/// - `dim`: model hidden dimension
pub fn splice_visual_embeddings(
    tok_embeds: &[f32],
    tokens: &[usize],
    image_pad_id: usize,
    visual_embeds: &[&[f32]],
    dim: usize,
) -> Vec<f32> {
    let extra_floats: usize = visual_embeds.iter().map(|v| v.len()).sum();
    let mut out = Vec::with_capacity(tok_embeds.len() + extra_floats);
    let mut img_idx = 0usize;
    for (i, &tok) in tokens.iter().enumerate() {
        if tok == image_pad_id && img_idx < visual_embeds.len() {
            out.extend_from_slice(visual_embeds[img_idx]);
            img_idx += 1;
        } else {
            out.extend_from_slice(&tok_embeds[i * dim..(i + 1) * dim]);
        }
    }
    out
}

/// Trainable weights for a single decoder transformer block (attention + FFN/MoE).
#[derive(Clone, Debug)]
pub struct BlockWeights {
    /// Pre-attention RMSNorm scale `[dim]`.
    pub attn_norm: Tensor,        // [dim]
    /// Query projection `[q_dim, dim]`.
    pub wq: Tensor,               // [q_dim, dim]
    /// Key projection `[kv_dim, dim]`.
    pub wk: Tensor,               // [kv_dim, dim]
    /// Value projection `[kv_dim, dim]`.
    pub wv: Tensor,               // [kv_dim, dim]
    /// Attention output projection `[dim, q_dim]`.
    pub wo: Tensor,               // [dim, q_dim]
    /// Optional query bias `[q_dim]`.
    pub bq: Option<Tensor>,       // [q_dim]
    /// Optional key bias `[kv_dim]`.
    pub bk: Option<Tensor>,       // [kv_dim]
    /// Optional value bias `[kv_dim]`.
    pub bv: Option<Tensor>,       // [kv_dim]
    /// Optional per-head query RMSNorm `[head_dim]`.
    pub q_norm: Option<Tensor>,   // [head_dim]
    /// Optional per-head key RMSNorm `[head_dim]`.
    pub k_norm: Option<Tensor>,   // [head_dim]
    /// Optional post-attention RMSNorm `[dim]` (Gemma 2/3/4).
    pub post_attn_norm: Option<Tensor>,
    /// Pre-FFN RMSNorm scale `[dim]`.
    pub ffn_norm: Tensor,         // [dim]
    /// Gated FFN gate projection `[hidden_dim, dim]`.
    pub w_gate: Tensor,           // [hidden_dim, dim]
    /// Gated FFN up projection `[hidden_dim, dim]`.
    pub w_up: Tensor,             // [hidden_dim, dim]
    /// Gated FFN down projection `[dim, hidden_dim]`.
    pub w_down: Tensor,           // [dim, hidden_dim]
    /// Optional post-FFN RMSNorm `[dim]` (Gemma 2/3/4).
    pub post_ffn_norm: Option<Tensor>,
    /// Optional sparse Mixture-of-Experts layer replacing dense FFN.
    pub moe: Option<MoeLayer>,    // Optional Sparse MoE experts
}

/// Decoder-only transformer model holding embeddings, layers, final norm, and optional LM head.
#[derive(Clone, Debug)]
pub struct Transformer {
    /// Model architecture hyperparameters.
    pub config: ModelConfig,
    /// Token embedding table `[vocab_size, dim]`.
    pub tok_embeddings: Tensor,   // [vocab_size, dim]
    /// Ordered stack of transformer decoder blocks.
    pub layers: Vec<BlockWeights>,
    /// Final RMSNorm scale `[dim]` before the LM head.
    pub norm: Tensor,             // [dim]
    /// Untied output projection `[vocab_size, dim]` when `tie_word_embeddings` is false.
    pub lm_head: Option<Tensor>,  // [vocab_size, dim] if !tie_word_embeddings
}

/// Grow-on-demand key/value cache for autoregressive decoding across all layers.
#[derive(Clone, Debug)]
pub struct KvCache {
    /// Per-layer cached keys: `[cap, kv_dim]` where `cap <= max_seq_len`.
    pub k: Vec<Vec<f32>>,
    /// Per-layer cached values: `[cap, kv_dim]` where `cap <= max_seq_len`.
    pub v: Vec<Vec<f32>>,
    /// Current number of cached sequence positions.
    pub len: usize,
    /// Maximum sequence length capacity of this cache.
    pub max_seq_len: usize,
    /// Key/value hidden width (`n_kv_heads * head_dim`).
    pub kv_dim: usize,
}

impl KvCache {
    /// Initial sequence-position capacity before growing on demand.
    pub const INIT_SEQ_CAP: usize = 1024;

    /// Allocates an empty KV cache sized for `config`, starting at
    /// `min(config.max_seq_len, 1024)` slots and growing on demand up to `max_seq_len`.
    pub fn new(config: &ModelConfig) -> Self {
        let kv_dim = config.n_kv_heads * config.head_dim;
        let init_seq_cap = config.max_seq_len.min(Self::INIT_SEQ_CAP);
        let cap = init_seq_cap * kv_dim;
        Self {
            k: (0..config.n_layers).map(|_| vec![0.0; cap]).collect(),
            v: (0..config.n_layers).map(|_| vec![0.0; cap]).collect(),
            len: 0,
            max_seq_len: config.max_seq_len,
            kv_dim,
        }
    }

    /// Current allocated sequence-position capacity (`<= max_seq_len`).
    pub fn capacity(&self) -> usize {
        if self.kv_dim == 0 || self.k.is_empty() {
            return 0;
        }
        self.k[0].len() / self.kv_dim
    }

    /// Ensures the backing K/V buffers can hold at least `needed_seq` sequence
    /// positions (capped at `self.max_seq_len`), doubling capacity on demand
    /// while preserving all previously cached prefix values.
    pub fn ensure_capacity(&mut self, needed_seq: usize) {
        if self.kv_dim == 0 || self.k.is_empty() {
            return;
        }
        let target = needed_seq.min(self.max_seq_len);
        let cur_cap = self.capacity();
        if target <= cur_cap {
            return;
        }
        let doubled = cur_cap.saturating_mul(2).max(1);
        let new_cap = doubled.max(target).min(self.max_seq_len);
        let new_elems = new_cap * self.kv_dim;
        for buf in &mut self.k {
            if buf.len() < new_elems {
                buf.resize(new_elems, 0.0);
            }
        }
        for buf in &mut self.v {
            if buf.len() < new_elems {
                buf.resize(new_elems, 0.0);
            }
        }
    }

    /// Total heap memory in bytes currently allocated for all K/V buffers.
    pub fn memory_bytes(&self) -> usize {
        let k_bytes: usize = self.k.iter().map(|b| b.len() * std::mem::size_of::<f32>()).sum();
        let v_bytes: usize = self.v.iter().map(|b| b.len() * std::mem::size_of::<f32>()).sum();
        k_bytes + v_bytes
    }

    /// Resets the cached token count to zero without reallocating buffers.
    pub fn clear(&mut self) {
        self.len = 0;
    }
}

struct BlockActivations {
    x_in: Vec<f32>,
    attn_norm_out: Vec<f32>,
    attn_inv_rms: Vec<f32>,
    q_raw: Vec<f32>,
    k_raw: Vec<f32>,
    q_norm_inv_rms: Vec<f32>,
    k_norm_inv_rms: Vec<f32>,
    q_rope: Vec<f32>,
    k_rope: Vec<f32>,
    v: Vec<f32>,
    attn_out: Vec<f32>,
    lse: Vec<f32>,
    attn_proj_pre_norm: Vec<f32>,
    post_attn_inv_rms: Vec<f32>,
    x_mid: Vec<f32>,
    ffn_norm_out: Vec<f32>,
    ffn_inv_rms: Vec<f32>,
    gate: Vec<f32>,
    up: Vec<f32>,
    swiglu_out: Vec<f32>,
    ffn_proj_pre_norm: Vec<f32>,
    post_ffn_inv_rms: Vec<f32>,
}

impl Transformer {
    /// Initializes a randomly weighted [`Transformer`] from `config` and `seed`.
    pub fn new(config: ModelConfig, seed: u64) -> Result<Self, String> {
        config.validate()?;
        let mut rng = Rng::new(seed);
        let std_base = 0.02f32;
        let resid_scale = 1.0 / (2.0 * config.n_layers as f32).sqrt();

        let tok_embeddings = Tensor::randn(&[config.vocab_size, config.dim], std_base, &mut rng);
        let q_dim = config.n_heads * config.head_dim;
        let kv_dim = config.n_kv_heads * config.head_dim;

        let mut layers = Vec::with_capacity(config.n_layers);
        for _ in 0..config.n_layers {
            layers.push(BlockWeights {
                attn_norm: Tensor::ones(&[config.dim]),
                wq: Tensor::randn(&[q_dim, config.dim], std_base, &mut rng),
                wk: Tensor::randn(&[kv_dim, config.dim], std_base, &mut rng),
                wv: Tensor::randn(&[kv_dim, config.dim], std_base, &mut rng),
                wo: Tensor::randn(&[config.dim, q_dim], std_base * resid_scale, &mut rng),
                bq: if config.qkv_bias {
                    Some(Tensor::zeros(&[q_dim]))
                } else {
                    None
                },
                bk: if config.qkv_bias {
                    Some(Tensor::zeros(&[kv_dim]))
                } else {
                    None
                },
                bv: if config.qkv_bias {
                    Some(Tensor::zeros(&[kv_dim]))
                } else {
                    None
                },
                q_norm: if config.qk_norm {
                    Some(Tensor::ones(&[config.head_dim]))
                } else {
                    None
                },
                k_norm: if config.qk_norm {
                    Some(Tensor::ones(&[config.head_dim]))
                } else {
                    None
                },
                post_attn_norm: if config.gemma_post_norms() {
                    Some(Tensor::ones(&[config.dim]))
                } else {
                    None
                },
                ffn_norm: Tensor::ones(&[config.dim]),
                w_gate: Tensor::randn(&[config.hidden_dim, config.dim], std_base, &mut rng),
                w_up: Tensor::randn(&[config.hidden_dim, config.dim], std_base, &mut rng),
                w_down: Tensor::randn(&[config.dim, config.hidden_dim], std_base * resid_scale, &mut rng),
                post_ffn_norm: if config.gemma_post_norms() {
                    Some(Tensor::ones(&[config.dim]))
                } else {
                    None
                },
                moe: if config.n_experts > 1 {
                    Some(MoeLayer::new(
                        config.dim,
                        config.hidden_dim,
                        config.n_experts,
                        config.n_experts_per_tok,
                        &mut rng,
                    ))
                } else {
                    None
                },
            });
        }

        let norm = Tensor::ones(&[config.dim]);
        let lm_head = if config.tie_word_embeddings {
            None
        } else {
            Some(Tensor::randn(&[config.vocab_size, config.dim], std_base, &mut rng))
        };

        Ok(Self {
            config,
            tok_embeddings,
            layers,
            norm,
            lm_head,
        })
    }

    /// Flat mutable view of all parameters in deterministic order (for optimizer & checkpointing).
    pub fn params_mut(&mut self) -> Vec<&mut Tensor> {
        let mut out = Vec::new();
        out.push(&mut self.tok_embeddings);
        for l in &mut self.layers {
            out.push(&mut l.attn_norm);
            out.push(&mut l.wq);
            out.push(&mut l.wk);
            out.push(&mut l.wv);
            out.push(&mut l.wo);
            if let Some(bq) = &mut l.bq {
                out.push(bq);
            }
            if let Some(bk) = &mut l.bk {
                out.push(bk);
            }
            if let Some(bv) = &mut l.bv {
                out.push(bv);
            }
            if let Some(qn) = &mut l.q_norm {
                out.push(qn);
            }
            if let Some(kn) = &mut l.k_norm {
                out.push(kn);
            }
            if let Some(pan) = &mut l.post_attn_norm {
                out.push(pan);
            }
            out.push(&mut l.ffn_norm);
            out.push(&mut l.w_gate);
            out.push(&mut l.w_up);
            out.push(&mut l.w_down);
            if let Some(pfn) = &mut l.post_ffn_norm {
                out.push(pfn);
            }
            if let Some(moe) = &mut l.moe {
                out.push(&mut moe.router);
                for exp in &mut moe.experts {
                    out.push(&mut exp.w_gate);
                    out.push(&mut exp.w_up);
                    out.push(&mut exp.w_down);
                }
            }
        }
        out.push(&mut self.norm);
        if let Some(head) = &mut self.lm_head {
            out.push(head);
        }
        out
    }

    /// Returns immutable references to all trainable parameter tensors in canonical order.
    pub fn params(&self) -> Vec<&Tensor> {
        let mut out = Vec::new();
        out.push(&self.tok_embeddings);
        for l in &self.layers {
            out.push(&l.attn_norm);
            out.push(&l.wq);
            out.push(&l.wk);
            out.push(&l.wv);
            out.push(&l.wo);
            if let Some(bq) = &l.bq {
                out.push(bq);
            }
            if let Some(bk) = &l.bk {
                out.push(bk);
            }
            if let Some(bv) = &l.bv {
                out.push(bv);
            }
            if let Some(qn) = &l.q_norm {
                out.push(qn);
            }
            if let Some(kn) = &l.k_norm {
                out.push(kn);
            }
            if let Some(pan) = &l.post_attn_norm {
                out.push(pan);
            }
            out.push(&l.ffn_norm);
            out.push(&l.w_gate);
            out.push(&l.w_up);
            out.push(&l.w_down);
            if let Some(pfn) = &l.post_ffn_norm {
                out.push(pfn);
            }
            if let Some(moe) = &l.moe {
                out.push(&moe.router);
                for exp in &moe.experts {
                    out.push(&exp.w_gate);
                    out.push(&exp.w_up);
                    out.push(&exp.w_down);
                }
            }
        }
        out.push(&self.norm);
        if let Some(head) = &self.lm_head {
            out.push(head);
        }
        out
    }

    /// Allocate zeroed gradient buffers matching `params()`.
    pub fn alloc_grads(&self) -> Vec<Tensor> {
        self.params().into_iter().map(|p| Tensor::zeros(&p.shape)).collect()
    }

    /// Look up (and optionally scale) token embeddings `[tokens.len(), dim]`.
    pub fn embed_tokens(&self, tokens: &[i32]) -> Vec<f32> {
        let cfg = &self.config;
        let mut x = vec![0.0f32; tokens.len() * cfg.dim];
        embed_lookup(tokens, &self.tok_embeddings.data, &mut x, cfg.vocab_size, cfg.dim, cfg.embed_scale);
        x
    }

    /// Build a combined multimodal embedding sequence by looking up text token embeddings and
    /// splicing each `[num_visual_tokens, dim]` visual slice at every `image_pad_id` placeholder.
    ///
    /// Returns `(embeddings, total_seq_len)` where `embeddings.len() == total_seq_len * config.dim`.
    pub fn build_multimodal_embeddings(
        &self,
        tokens: &[usize],
        image_pad_id: usize,
        visual_embeds: &[&[f32]],
    ) -> Result<(Vec<f32>, usize), String> {
        let dim = self.config.dim;
        for (idx, ve) in visual_embeds.iter().enumerate() {
            if ve.len() % dim != 0 {
                return Err(format!(
                    "visual_embeds[{idx}] length {} is not divisible by model dim {dim}",
                    ve.len()
                ));
            }
        }
        let i32_tokens: Vec<i32> = tokens
            .iter()
            .map(|&t| if t == image_pad_id { 0 } else { t as i32 })
            .collect();
        let tok_embeds = self.embed_tokens(&i32_tokens);
        let spliced = splice_visual_embeddings(&tok_embeds, tokens, image_pad_id, visual_embeds, dim);
        let seq_len = spliced.len() / dim;
        Ok((spliced, seq_len))
    }

    /// Fast inference forward pass with KV-cache.
    /// `tokens` has length `seq_q` (batch = 1). Returns logits for the LAST token `[vocab_size]`.
    pub fn forward_infer(&self, tokens: &[i32], kv_cache: &mut KvCache) -> Result<Vec<f32>, String> {
        let seq_q = tokens.len();
        if seq_q == 0 {
            return Err("Empty token slice".into());
        }
        let x = self.embed_tokens(tokens);
        self.forward_infer_embeddings(&x, seq_q, kv_cache)
    }

    /// Fast inference forward pass with KV-cache starting from pre-assembled `[seq_len, dim]`
    /// embeddings (e.g. text token embeddings spliced with visual token embeddings from `VisionEncoder`).
    /// Returns logits for the LAST position `[vocab_size]`.
    pub fn forward_infer_embeddings(
        &self,
        hidden_embeds: &[f32],
        seq_len: usize,
        kv_cache: &mut KvCache,
    ) -> Result<Vec<f32>, String> {
        let seq_q = seq_len;
        if seq_q == 0 {
            return Err("Empty embedding sequence".into());
        }
        let cfg = &self.config;
        let dim = cfg.dim;
        if hidden_embeds.len() != seq_q * dim {
            return Err(format!(
                "Embedding buffer length {} does not match seq_len ({seq_q}) * dim ({dim})",
                hidden_embeds.len()
            ));
        }
        let pos_offset = kv_cache.len;
        let seq_kv = pos_offset + seq_q;
        if seq_kv > kv_cache.max_seq_len {
            return Err(format!(
                "Sequence length {seq_kv} exceeds max_seq_len {}",
                kv_cache.max_seq_len
            ));
        }
        kv_cache.ensure_capacity(seq_kv);

        let q_dim = cfg.n_heads * cfg.head_dim;
        let kv_dim = cfg.n_kv_heads * cfg.head_dim;
        let scale = cfg.layer_attn_scale();
        let rope_freqs = cfg.rope_inv_freq_f32();
        let attn_cap = cfg.attn_logit_softcapping();

        let mut x = hidden_embeds.to_vec();

        let mut norm_buf = vec![0.0f32; seq_q * dim];
        let mut q = vec![0.0f32; seq_q * q_dim];
        let mut k = vec![0.0f32; seq_q * kv_dim];
        let mut v = vec![0.0f32; seq_q * kv_dim];
        let mut attn_out = vec![0.0f32; seq_q * q_dim];
        let mut proj_out = vec![0.0f32; seq_q * dim];
        let mut gate = vec![0.0f32; seq_q * cfg.hidden_dim];
        let mut up = vec![0.0f32; seq_q * cfg.hidden_dim];
        let mut swiglu = vec![0.0f32; seq_q * cfg.hidden_dim];

        for (layer_idx, l) in self.layers.iter().enumerate() {
            helium_kernels::rmsnorm_fwd(&x, &l.attn_norm.data, &mut norm_buf, None, seq_q, dim, cfg.rms_norm_eps);

            // Q, K, V projections: [seq_q, dim] @ [out_dim, dim]^T
            helium_kernels::sgemm(false, true, seq_q, q_dim, dim, 1.0, &norm_buf, &l.wq.data, 0.0, &mut q);
            helium_kernels::sgemm(false, true, seq_q, kv_dim, dim, 1.0, &norm_buf, &l.wk.data, 0.0, &mut k);
            helium_kernels::sgemm(false, true, seq_q, kv_dim, dim, 1.0, &norm_buf, &l.wv.data, 0.0, &mut v);

            if let Some(bq) = &l.bq {
                for s in 0..seq_q {
                    for d in 0..q_dim {
                        q[s * q_dim + d] += bq.data[d];
                    }
                }
            }
            if let Some(bk) = &l.bk {
                for s in 0..seq_q {
                    for d in 0..kv_dim {
                        k[s * kv_dim + d] += bk.data[d];
                    }
                }
            }
            if let Some(bv) = &l.bv {
                for s in 0..seq_q {
                    for d in 0..kv_dim {
                        v[s * kv_dim + d] += bv.data[d];
                    }
                }
            }

            if let Some(qn) = &l.q_norm {
                let mut qn_out = vec![0.0f32; q.len()];
                helium_kernels::rmsnorm_fwd(&q, &qn.data, &mut qn_out, None, seq_q * cfg.n_heads, cfg.head_dim, cfg.rms_norm_eps);
                q.copy_from_slice(&qn_out);
            }
            if let Some(kn) = &l.k_norm {
                let mut kn_out = vec![0.0f32; k.len()];
                helium_kernels::rmsnorm_fwd(&k, &kn.data, &mut kn_out, None, seq_q * cfg.n_kv_heads, cfg.head_dim, cfg.rms_norm_eps);
                k.copy_from_slice(&kn_out);
            }

            let layer_theta = cfg.layer_rope_theta(layer_idx);
            let layer_freqs = if cfg.gemma_is_sliding(layer_idx) && cfg.gemma.as_ref().and_then(|g| g.rope_local_theta).is_some() {
                None
            } else {
                rope_freqs.as_deref()
            };
            helium_kernels::rope_fwd_freqs(
                &mut q,
                Some(&mut k),
                1,
                seq_q,
                cfg.n_heads,
                cfg.n_kv_heads,
                cfg.head_dim,
                pos_offset,
                layer_theta,
                layer_freqs,
            );

            // Write K, V into cache
            let cache_off = pos_offset * kv_dim;
            kv_cache.k[layer_idx][cache_off..cache_off + seq_q * kv_dim].copy_from_slice(&k);
            kv_cache.v[layer_idx][cache_off..cache_off + seq_q * kv_dim].copy_from_slice(&v);

            let win = cfg.layer_sliding_window(layer_idx);
            if win > 0 || attn_cap.is_some() {
                gemma_causal_gqa_fwd(
                    &q,
                    &kv_cache.k[layer_idx][..seq_kv * kv_dim],
                    &kv_cache.v[layer_idx][..seq_kv * kv_dim],
                    &mut attn_out,
                    None,
                    None,
                    1,
                    seq_q,
                    seq_kv,
                    pos_offset,
                    cfg.n_heads,
                    cfg.n_kv_heads,
                    cfg.head_dim,
                    scale,
                    win,
                    attn_cap,
                );
            } else {
                helium_kernels::causal_gqa_fwd(
                    &q,
                    &kv_cache.k[layer_idx][..seq_kv * kv_dim],
                    &kv_cache.v[layer_idx][..seq_kv * kv_dim],
                    &mut attn_out,
                    None,
                    1,
                    seq_q,
                    seq_kv,
                    cfg.n_heads,
                    cfg.n_kv_heads,
                    cfg.head_dim,
                    pos_offset,
                    scale,
                );
            }

            // Wo + optional post_attn_norm + residual
            helium_kernels::sgemm(false, true, seq_q, dim, q_dim, 1.0, &attn_out, &l.wo.data, 0.0, &mut proj_out);
            if let Some(pan) = &l.post_attn_norm {
                helium_kernels::rmsnorm_fwd(&proj_out, &pan.data, &mut norm_buf, None, seq_q, dim, cfg.rms_norm_eps);
                helium_kernels::vec_axpy(1.0, &norm_buf, &mut x);
            } else {
                helium_kernels::vec_axpy(1.0, &proj_out, &mut x);
            }

            // FFN (Dense SwiGLU/GeGLU or Sparse MoE)
            helium_kernels::rmsnorm_fwd(&x, &l.ffn_norm.data, &mut norm_buf, None, seq_q, dim, cfg.rms_norm_eps);
            if let Some(moe) = &l.moe {
                let (moe_out, _) = moe.forward(&norm_buf, seq_q, dim, cfg.hidden_dim);
                helium_kernels::vec_axpy(1.0, &moe_out, &mut x);
            } else {
                helium_kernels::sgemm(false, true, seq_q, cfg.hidden_dim, dim, 1.0, &norm_buf, &l.w_gate.data, 0.0, &mut gate);
                helium_kernels::sgemm(false, true, seq_q, cfg.hidden_dim, dim, 1.0, &norm_buf, &l.w_up.data, 0.0, &mut up);
                gated_act_fwd(cfg.act_fn, &gate, &up, &mut swiglu);
                helium_kernels::sgemm(false, true, seq_q, dim, cfg.hidden_dim, 1.0, &swiglu, &l.w_down.data, 0.0, &mut proj_out);
                if let Some(pfn) = &l.post_ffn_norm {
                    helium_kernels::rmsnorm_fwd(&proj_out, &pfn.data, &mut norm_buf, None, seq_q, dim, cfg.rms_norm_eps);
                    helium_kernels::vec_axpy(1.0, &norm_buf, &mut x);
                } else {
                    helium_kernels::vec_axpy(1.0, &proj_out, &mut x);
                }
            }
        }

        kv_cache.len = seq_kv;

        // Final norm + logits only for the last token
        let last_x = &x[(seq_q - 1) * dim..seq_q * dim];
        let mut last_norm = vec![0.0f32; dim];
        helium_kernels::rmsnorm_fwd(last_x, &self.norm.data, &mut last_norm, None, 1, dim, cfg.rms_norm_eps);

        let head_w = self.lm_head.as_ref().unwrap_or(&self.tok_embeddings);
        let mut logits = vec![0.0f32; cfg.vocab_size];
        helium_kernels::sgemm(false, true, 1, cfg.vocab_size, dim, 1.0, &last_norm, &head_w.data, 0.0, &mut logits);
        if let Some(cap) = cfg.final_logit_softcapping() {
            apply_softcap_inplace(&mut logits, cap);
        }
        Ok(logits)
    }

    /// Run Transformer layers + final RMSNorm (skipping `lm_head`), mean-pool across all sequence
    /// positions, and L2-normalize to a unit-norm `[dim]` embedding vector.
    pub fn forward_hidden_pooled(&self, tokens: &[usize]) -> Result<Vec<f32>, String> {
        let seq_q = tokens.len();
        if seq_q == 0 {
            return Err("Empty token slice".into());
        }
        let cfg = &self.config;
        if seq_q > cfg.max_seq_len {
            return Err(format!(
                "Sequence length {seq_q} exceeds max_seq_len {}",
                cfg.max_seq_len
            ));
        }

        let dim = cfg.dim;
        let q_dim = cfg.n_heads * cfg.head_dim;
        let kv_dim = cfg.n_kv_heads * cfg.head_dim;
        let scale = cfg.layer_attn_scale();
        let rope_freqs = cfg.rope_inv_freq_f32();
        let attn_cap = cfg.attn_logit_softcapping();

        let i32_tokens: Vec<i32> = tokens.iter().map(|&t| t as i32).collect();
        let mut x = self.embed_tokens(&i32_tokens);

        let mut norm_buf = vec![0.0f32; seq_q * dim];
        let mut q = vec![0.0f32; seq_q * q_dim];
        let mut k = vec![0.0f32; seq_q * kv_dim];
        let mut v = vec![0.0f32; seq_q * kv_dim];
        let mut attn_out = vec![0.0f32; seq_q * q_dim];
        let mut proj_out = vec![0.0f32; seq_q * dim];
        let mut gate = vec![0.0f32; seq_q * cfg.hidden_dim];
        let mut up = vec![0.0f32; seq_q * cfg.hidden_dim];
        let mut swiglu = vec![0.0f32; seq_q * cfg.hidden_dim];

        for (layer_idx, l) in self.layers.iter().enumerate() {
            helium_kernels::rmsnorm_fwd(&x, &l.attn_norm.data, &mut norm_buf, None, seq_q, dim, cfg.rms_norm_eps);

            helium_kernels::sgemm(false, true, seq_q, q_dim, dim, 1.0, &norm_buf, &l.wq.data, 0.0, &mut q);
            helium_kernels::sgemm(false, true, seq_q, kv_dim, dim, 1.0, &norm_buf, &l.wk.data, 0.0, &mut k);
            helium_kernels::sgemm(false, true, seq_q, kv_dim, dim, 1.0, &norm_buf, &l.wv.data, 0.0, &mut v);

            add_bias_rows(&mut q, l.bq.as_ref(), seq_q, q_dim);
            add_bias_rows(&mut k, l.bk.as_ref(), seq_q, kv_dim);
            add_bias_rows(&mut v, l.bv.as_ref(), seq_q, kv_dim);

            if let Some(qn) = &l.q_norm {
                let mut tmp = vec![0.0f32; q.len()];
                helium_kernels::rmsnorm_fwd(&q, &qn.data, &mut tmp, None, seq_q * cfg.n_heads, cfg.head_dim, cfg.rms_norm_eps);
                q.copy_from_slice(&tmp);
            }
            if let Some(kn) = &l.k_norm {
                let mut tmp = vec![0.0f32; k.len()];
                helium_kernels::rmsnorm_fwd(&k, &kn.data, &mut tmp, None, seq_q * cfg.n_kv_heads, cfg.head_dim, cfg.rms_norm_eps);
                k.copy_from_slice(&tmp);
            }

            let layer_theta = cfg.layer_rope_theta(layer_idx);
            let layer_freqs = if cfg.gemma_is_sliding(layer_idx) && cfg.gemma.as_ref().and_then(|g| g.rope_local_theta).is_some() {
                None
            } else {
                rope_freqs.as_deref()
            };
            helium_kernels::rope_fwd_freqs(&mut q, Some(&mut k), 1, seq_q, cfg.n_heads, cfg.n_kv_heads, cfg.head_dim, 0, layer_theta, layer_freqs);
            let win = cfg.layer_sliding_window(layer_idx);
            if win > 0 || attn_cap.is_some() {
                gemma_causal_gqa_fwd(&q, &k, &v, &mut attn_out, None, None, 1, seq_q, seq_q, 0, cfg.n_heads, cfg.n_kv_heads, cfg.head_dim, scale, win, attn_cap);
            } else {
                helium_kernels::causal_gqa_fwd(&q, &k, &v, &mut attn_out, None, 1, seq_q, seq_q, cfg.n_heads, cfg.n_kv_heads, cfg.head_dim, 0, scale);
            }

            helium_kernels::sgemm(false, true, seq_q, dim, q_dim, 1.0, &attn_out, &l.wo.data, 0.0, &mut proj_out);
            if let Some(pan) = &l.post_attn_norm {
                helium_kernels::rmsnorm_fwd(&proj_out, &pan.data, &mut norm_buf, None, seq_q, dim, cfg.rms_norm_eps);
                helium_kernels::vec_axpy(1.0, &norm_buf, &mut x);
            } else {
                helium_kernels::vec_axpy(1.0, &proj_out, &mut x);
            }

            helium_kernels::rmsnorm_fwd(&x, &l.ffn_norm.data, &mut norm_buf, None, seq_q, dim, cfg.rms_norm_eps);
            if let Some(moe) = &l.moe {
                let (moe_out, _) = moe.forward(&norm_buf, seq_q, dim, cfg.hidden_dim);
                helium_kernels::vec_axpy(1.0, &moe_out, &mut x);
            } else {
                helium_kernels::sgemm(false, true, seq_q, cfg.hidden_dim, dim, 1.0, &norm_buf, &l.w_gate.data, 0.0, &mut gate);
                helium_kernels::sgemm(false, true, seq_q, cfg.hidden_dim, dim, 1.0, &norm_buf, &l.w_up.data, 0.0, &mut up);
                gated_act_fwd(cfg.act_fn, &gate, &up, &mut swiglu);
                helium_kernels::sgemm(false, true, seq_q, dim, cfg.hidden_dim, 1.0, &swiglu, &l.w_down.data, 0.0, &mut proj_out);
                if let Some(pfn) = &l.post_ffn_norm {
                    helium_kernels::rmsnorm_fwd(&proj_out, &pfn.data, &mut norm_buf, None, seq_q, dim, cfg.rms_norm_eps);
                    helium_kernels::vec_axpy(1.0, &norm_buf, &mut x);
                } else {
                    helium_kernels::vec_axpy(1.0, &proj_out, &mut x);
                }
            }
        }

        // Final RMSNorm over all sequence positions (skipping lm_head)
        helium_kernels::rmsnorm_fwd(&x, &self.norm.data, &mut norm_buf, None, seq_q, dim, cfg.rms_norm_eps);

        // Mean-pool over sequence positions
        let mut pooled = vec![0.0f32; dim];
        let inv_seq = 1.0 / (seq_q as f32);
        for s in 0..seq_q {
            let row = &norm_buf[s * dim..(s + 1) * dim];
            for d in 0..dim {
                pooled[d] += row[d];
            }
        }
        for v in &mut pooled {
            *v *= inv_seq;
        }

        // L2-normalize to unit norm
        let norm = pooled.iter().map(|v| v * v).sum::<f32>().sqrt();
        if norm > 1e-12 {
            let inv_norm = 1.0 / norm;
            for v in &mut pooled {
                *v *= inv_norm;
            }
        }

        Ok(pooled)
    }

    /// Evaluation-only forward logits `[batch * seq_len, vocab_size]` with optional document-boundary mask.
    pub fn forward_logits_masked(
        &self,
        tokens: &[i32],
        batch: usize,
        seq_len: usize,
        doc_ids: Option<&[u32]>,
    ) -> Vec<f32> {
        let cfg = &self.config;
        let rows = batch * seq_len;
        let dim = cfg.dim;
        let q_dim = cfg.n_heads * cfg.head_dim;
        let kv_dim = cfg.n_kv_heads * cfg.head_dim;
        let scale = cfg.layer_attn_scale();
        let rope_freqs = cfg.rope_inv_freq_f32();
        let attn_cap = cfg.attn_logit_softcapping();

        let mut x = vec![0.0f32; rows * dim];
        embed_lookup(tokens, &self.tok_embeddings.data, &mut x, cfg.vocab_size, dim, cfg.embed_scale);

        let mut norm_buf = vec![0.0f32; rows * dim];
        let mut q = vec![0.0f32; rows * q_dim];
        let mut k = vec![0.0f32; rows * kv_dim];
        let mut v = vec![0.0f32; rows * kv_dim];
        let mut attn_out = vec![0.0f32; rows * q_dim];
        let mut proj_out = vec![0.0f32; rows * dim];
        let mut gate = vec![0.0f32; rows * cfg.hidden_dim];
        let mut up = vec![0.0f32; rows * cfg.hidden_dim];
        let mut swiglu = vec![0.0f32; rows * cfg.hidden_dim];

        for (layer_idx, l) in self.layers.iter().enumerate() {
            helium_kernels::rmsnorm_fwd(&x, &l.attn_norm.data, &mut norm_buf, None, rows, dim, cfg.rms_norm_eps);
            helium_kernels::sgemm(false, true, rows, q_dim, dim, 1.0, &norm_buf, &l.wq.data, 0.0, &mut q);
            helium_kernels::sgemm(false, true, rows, kv_dim, dim, 1.0, &norm_buf, &l.wk.data, 0.0, &mut k);
            helium_kernels::sgemm(false, true, rows, kv_dim, dim, 1.0, &norm_buf, &l.wv.data, 0.0, &mut v);
            add_bias_rows(&mut q, l.bq.as_ref(), rows, q_dim);
            add_bias_rows(&mut k, l.bk.as_ref(), rows, kv_dim);
            add_bias_rows(&mut v, l.bv.as_ref(), rows, kv_dim);

            if let Some(qn) = &l.q_norm {
                let mut tmp = vec![0.0f32; q.len()];
                helium_kernels::rmsnorm_fwd(&q, &qn.data, &mut tmp, None, rows * cfg.n_heads, cfg.head_dim, cfg.rms_norm_eps);
                q.copy_from_slice(&tmp);
            }
            if let Some(kn) = &l.k_norm {
                let mut tmp = vec![0.0f32; k.len()];
                helium_kernels::rmsnorm_fwd(&k, &kn.data, &mut tmp, None, rows * cfg.n_kv_heads, cfg.head_dim, cfg.rms_norm_eps);
                k.copy_from_slice(&tmp);
            }

            let layer_theta = cfg.layer_rope_theta(layer_idx);
            let layer_freqs = if cfg.gemma_is_sliding(layer_idx) && cfg.gemma.as_ref().and_then(|g| g.rope_local_theta).is_some() {
                None
            } else {
                rope_freqs.as_deref()
            };
            helium_kernels::rope_fwd_freqs(&mut q, Some(&mut k), batch, seq_len, cfg.n_heads, cfg.n_kv_heads, cfg.head_dim, 0, layer_theta, layer_freqs);
            let win = cfg.layer_sliding_window(layer_idx);
            if win > 0 || attn_cap.is_some() {
                gemma_causal_gqa_fwd(&q, &k, &v, &mut attn_out, None, doc_ids, batch, seq_len, seq_len, 0, cfg.n_heads, cfg.n_kv_heads, cfg.head_dim, scale, win, attn_cap);
            } else if let Some(ids) = doc_ids {
                masked_causal_gqa_fwd(&q, &k, &v, &mut attn_out, None, ids, batch, seq_len, cfg.n_heads, cfg.n_kv_heads, cfg.head_dim, scale);
            } else {
                helium_kernels::causal_gqa_fwd(&q, &k, &v, &mut attn_out, None, batch, seq_len, seq_len, cfg.n_heads, cfg.n_kv_heads, cfg.head_dim, 0, scale);
            }
            helium_kernels::sgemm(false, true, rows, dim, q_dim, 1.0, &attn_out, &l.wo.data, 0.0, &mut proj_out);
            if let Some(pan) = &l.post_attn_norm {
                helium_kernels::rmsnorm_fwd(&proj_out, &pan.data, &mut norm_buf, None, rows, dim, cfg.rms_norm_eps);
                helium_kernels::vec_axpy(1.0, &norm_buf, &mut x);
            } else {
                helium_kernels::vec_axpy(1.0, &proj_out, &mut x);
            }

            helium_kernels::rmsnorm_fwd(&x, &l.ffn_norm.data, &mut norm_buf, None, rows, dim, cfg.rms_norm_eps);
            if let Some(moe) = &l.moe {
                let (moe_out, _) = moe.forward(&norm_buf, rows, dim, cfg.hidden_dim);
                helium_kernels::vec_axpy(1.0, &moe_out, &mut x);
            } else {
                helium_kernels::sgemm(false, true, rows, cfg.hidden_dim, dim, 1.0, &norm_buf, &l.w_gate.data, 0.0, &mut gate);
                helium_kernels::sgemm(false, true, rows, cfg.hidden_dim, dim, 1.0, &norm_buf, &l.w_up.data, 0.0, &mut up);
                gated_act_fwd(cfg.act_fn, &gate, &up, &mut swiglu);
                helium_kernels::sgemm(false, true, rows, dim, cfg.hidden_dim, 1.0, &swiglu, &l.w_down.data, 0.0, &mut proj_out);
                if let Some(pfn) = &l.post_ffn_norm {
                    helium_kernels::rmsnorm_fwd(&proj_out, &pfn.data, &mut norm_buf, None, rows, dim, cfg.rms_norm_eps);
                    helium_kernels::vec_axpy(1.0, &norm_buf, &mut x);
                } else {
                    helium_kernels::vec_axpy(1.0, &proj_out, &mut x);
                }
            }
        }

        helium_kernels::rmsnorm_fwd(&x, &self.norm.data, &mut norm_buf, None, rows, dim, cfg.rms_norm_eps);
        let head_w = self.lm_head.as_ref().unwrap_or(&self.tok_embeddings);
        let mut logits = vec![0.0f32; rows * cfg.vocab_size];
        helium_kernels::sgemm(false, true, rows, cfg.vocab_size, dim, 1.0, &norm_buf, &head_w.data, 0.0, &mut logits);
        if let Some(cap) = cfg.final_logit_softcapping() {
            apply_softcap_inplace(&mut logits, cap);
        }
        logits
    }

    /// Evaluation-only forward loss (no backward pass, low memory) with optional document-boundary mask.
    pub fn forward_loss_masked(
        &self,
        tokens: &[i32],
        targets: &[i32],
        batch: usize,
        seq_len: usize,
        ignore_index: i32,
        doc_ids: Option<&[u32]>,
    ) -> (f32, usize) {
        let rows = batch * seq_len;
        let logits = self.forward_logits_masked(tokens, batch, seq_len, doc_ids);
        helium_kernels::cross_entropy_fwd_bwd(&logits, targets, None, rows, self.config.vocab_size, ignore_index)
    }

    /// Evaluation-only forward loss (no backward pass, low memory).
    pub fn forward_loss(
        &self,
        tokens: &[i32],
        targets: &[i32],
        batch: usize,
        seq_len: usize,
        ignore_index: i32,
    ) -> (f32, usize) {
        self.forward_loss_masked(tokens, targets, batch, seq_len, ignore_index, None)
    }

    /// Full Forward + Analytical Backward pass, accumulating gradients into `grads`.
    /// `grads` must have the exact layout returned by `alloc_grads()`.
    pub fn forward_backward(
        &self,
        tokens: &[i32],
        targets: &[i32],
        batch: usize,
        seq_len: usize,
        ignore_index: i32,
        grads: &mut [Tensor],
    ) -> (f32, usize) {
        self.forward_train_masked(tokens, targets, batch, seq_len, ignore_index, None, grads)
    }

    /// Full Forward + Analytical Backward pass with optional document-boundary attention masking.
    /// When `doc_ids` is `Some`, attention weights are blocked whenever `doc_ids[q] != doc_ids[k]`
    /// in addition to the causal `k <= q` mask.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_train_masked(
        &self,
        tokens: &[i32],
        targets: &[i32],
        batch: usize,
        seq_len: usize,
        ignore_index: i32,
        doc_ids: Option<&[u32]>,
        grads: &mut [Tensor],
    ) -> (f32, usize) {
        let cfg = &self.config;
        let rows = batch * seq_len;
        let dim = cfg.dim;
        let q_dim = cfg.n_heads * cfg.head_dim;
        let kv_dim = cfg.n_kv_heads * cfg.head_dim;
        let scale = cfg.layer_attn_scale();
        let attn_cap = cfg.attn_logit_softcapping();

        let mut x = vec![0.0f32; rows * dim];
        embed_lookup(tokens, &self.tok_embeddings.data, &mut x, cfg.vocab_size, dim, cfg.embed_scale);

        let mut acts = Vec::with_capacity(cfg.n_layers);

        for (layer_idx, l) in self.layers.iter().enumerate() {
            let (next_x, act) = self.forward_single_layer(l, layer_idx, x, batch, seq_len, doc_ids);
            x = next_x;
            acts.push(act);
        }

        // Final norm + logits + optional softcap + cross-entropy
        let mut final_norm_out = vec![0.0f32; rows * dim];
        let mut final_inv_rms = vec![0.0f32; rows];
        helium_kernels::rmsnorm_fwd(
            &x,
            &self.norm.data,
            &mut final_norm_out,
            Some(&mut final_inv_rms),
            rows,
            dim,
            cfg.rms_norm_eps,
        );

        let head_w = self.lm_head.as_ref().unwrap_or(&self.tok_embeddings);
        let mut logits = vec![0.0f32; rows * cfg.vocab_size];
        helium_kernels::sgemm(false, true, rows, cfg.vocab_size, dim, 1.0, &final_norm_out, &head_w.data, 0.0, &mut logits);
        let logits_pre_cap = if let Some(cap) = cfg.final_logit_softcapping() {
            let pre = logits.clone();
            apply_softcap_inplace(&mut logits, cap);
            Some(pre)
        } else {
            None
        };

        let mut dlogits = vec![0.0f32; rows * cfg.vocab_size];
        let (loss, valid_count) = helium_kernels::cross_entropy_fwd_bwd(
            &logits,
            targets,
            Some(&mut dlogits),
            rows,
            cfg.vocab_size,
            ignore_index,
        );
        if valid_count == 0 {
            return (0.0, 0);
        }
        if let (Some(cap), Some(pre)) = (cfg.final_logit_softcapping(), logits_pre_cap.as_deref()) {
            apply_softcap_bwd_inplace(pre, &mut dlogits, cap);
        }

        // Compute parameter index offsets
        let per_layer_params = cfg.per_layer_params();
        let norm_grad_idx = 1 + cfg.n_layers * per_layer_params;
        let lm_head_grad_idx = if cfg.tie_word_embeddings { 0 } else { norm_grad_idx + 1 };

        // Backward through lm_head: d_final_norm_out = dlogits @ head_w; d_head_w += dlogits^T @ final_norm_out
        let mut d_final_norm_out = vec![0.0f32; rows * dim];
        helium_kernels::sgemm(false, false, rows, dim, cfg.vocab_size, 1.0, &dlogits, &head_w.data, 0.0, &mut d_final_norm_out);
        helium_kernels::sgemm(true, false, cfg.vocab_size, dim, rows, 1.0, &dlogits, &final_norm_out, 1.0, &mut grads[lm_head_grad_idx].data);

        // Backward through final RMSNorm
        let mut dx = vec![0.0f32; rows * dim];
        helium_kernels::rmsnorm_bwd(
            &d_final_norm_out,
            &x,
            &self.norm.data,
            &final_inv_rms,
            &mut dx,
            &mut grads[norm_grad_idx].data,
            rows,
            dim,
        );

        // Reusable scratch buffers for backward
        let mut d_swiglu = vec![0.0f32; rows * cfg.hidden_dim];
        let mut d_gate = vec![0.0f32; rows * cfg.hidden_dim];
        let mut d_up = vec![0.0f32; rows * cfg.hidden_dim];
        let mut d_ffn_norm_out = vec![0.0f32; rows * dim];
        let mut d_attn_out = vec![0.0f32; rows * q_dim];
        let mut dq_rope = vec![0.0f32; rows * q_dim];
        let mut dk_rope = vec![0.0f32; rows * kv_dim];
        let mut dv = vec![0.0f32; rows * kv_dim];
        let mut dq_raw = vec![0.0f32; rows * q_dim];
        let mut dk_raw = vec![0.0f32; rows * kv_dim];
        let mut d_attn_norm_out = vec![0.0f32; rows * dim];

        for layer_idx in (0..cfg.n_layers).rev() {
            let l = &self.layers[layer_idx];
            let a = &acts[layer_idx];
            let p_idx = layer_param_indices(cfg, layer_idx);

            // FFN backward: dx is gradient wrt x_out (= x_mid + post_ffn_norm(ffn_proj))
            let mut d_ffn_proj = vec![0.0f32; rows * dim];
            let d_ffn_ref: &[f32] = if let (Some(pfn), Some(ipfn)) = (&l.post_ffn_norm, p_idx.post_ffn_norm) {
                helium_kernels::rmsnorm_bwd(
                    &dx,
                    &a.ffn_proj_pre_norm,
                    &pfn.data,
                    &a.post_ffn_inv_rms,
                    &mut d_ffn_proj,
                    &mut grads[ipfn].data,
                    rows,
                    dim,
                );
                &d_ffn_proj
            } else {
                &dx
            };
            helium_kernels::sgemm(false, false, rows, cfg.hidden_dim, dim, 1.0, d_ffn_ref, &l.w_down.data, 0.0, &mut d_swiglu);
            helium_kernels::sgemm(true, false, dim, cfg.hidden_dim, rows, 1.0, d_ffn_ref, &a.swiglu_out, 1.0, &mut grads[p_idx.w_down].data);

            gated_act_bwd(cfg.act_fn, &d_swiglu, &a.gate, &a.up, &mut d_gate, &mut d_up);

            // d_ffn_norm_out = d_gate @ w_gate + d_up @ w_up
            helium_kernels::sgemm(false, false, rows, dim, cfg.hidden_dim, 1.0, &d_gate, &l.w_gate.data, 0.0, &mut d_ffn_norm_out);
            helium_kernels::sgemm(false, false, rows, dim, cfg.hidden_dim, 1.0, &d_up, &l.w_up.data, 1.0, &mut d_ffn_norm_out);
            helium_kernels::sgemm(true, false, cfg.hidden_dim, dim, rows, 1.0, &d_gate, &a.ffn_norm_out, 1.0, &mut grads[p_idx.w_gate].data);
            helium_kernels::sgemm(true, false, cfg.hidden_dim, dim, rows, 1.0, &d_up, &a.ffn_norm_out, 1.0, &mut grads[p_idx.w_up].data);

            // Residual into dx_mid (dx already holds residual from x_out -> x_mid)
            let mut dx_mid = dx.clone();
            helium_kernels::rmsnorm_bwd(
                &d_ffn_norm_out,
                &a.x_mid,
                &l.ffn_norm.data,
                &a.ffn_inv_rms,
                &mut dx_mid,
                &mut grads[p_idx.ffn_norm].data,
                rows,
                dim,
            );

            // Attention backward (with optional post_attn_norm)
            let mut d_attn_proj = vec![0.0f32; rows * dim];
            let d_attn_ref: &[f32] = if let (Some(pan), Some(ipan)) = (&l.post_attn_norm, p_idx.post_attn_norm) {
                helium_kernels::rmsnorm_bwd(
                    &dx_mid,
                    &a.attn_proj_pre_norm,
                    &pan.data,
                    &a.post_attn_inv_rms,
                    &mut d_attn_proj,
                    &mut grads[ipan].data,
                    rows,
                    dim,
                );
                &d_attn_proj
            } else {
                &dx_mid
            };
            helium_kernels::sgemm(false, false, rows, q_dim, dim, 1.0, d_attn_ref, &l.wo.data, 0.0, &mut d_attn_out);
            helium_kernels::sgemm(true, false, dim, q_dim, rows, 1.0, d_attn_ref, &a.attn_out, 1.0, &mut grads[p_idx.wo].data);

            dq_rope.fill(0.0);
            dk_rope.fill(0.0);
            dv.fill(0.0);
            let win = cfg.layer_sliding_window(layer_idx);
            if win > 0 || attn_cap.is_some() {
                gemma_causal_gqa_bwd(
                    &a.q_rope,
                    &a.k_rope,
                    &a.v,
                    &a.attn_out,
                    &a.lse,
                    &d_attn_out,
                    &mut dq_rope,
                    &mut dk_rope,
                    &mut dv,
                    doc_ids,
                    batch,
                    seq_len,
                    cfg.n_heads,
                    cfg.n_kv_heads,
                    cfg.head_dim,
                    scale,
                    win,
                    attn_cap,
                );
            } else if let Some(ids) = doc_ids {
                masked_causal_gqa_bwd(
                    &a.q_rope,
                    &a.k_rope,
                    &a.v,
                    &a.attn_out,
                    &a.lse,
                    &d_attn_out,
                    &mut dq_rope,
                    &mut dk_rope,
                    &mut dv,
                    ids,
                    batch,
                    seq_len,
                    cfg.n_heads,
                    cfg.n_kv_heads,
                    cfg.head_dim,
                    scale,
                );
            } else {
                helium_kernels::causal_gqa_bwd(
                    &a.q_rope,
                    &a.k_rope,
                    &a.v,
                    &a.attn_out,
                    &a.lse,
                    &d_attn_out,
                    &mut dq_rope,
                    &mut dk_rope,
                    &mut dv,
                    batch,
                    seq_len,
                    seq_len,
                    cfg.n_heads,
                    cfg.n_kv_heads,
                    cfg.head_dim,
                    0,
                    scale,
                );
            }

            helium_kernels::rope_bwd(
                &mut dq_rope,
                Some(&mut dk_rope),
                batch,
                seq_len,
                cfg.n_heads,
                cfg.n_kv_heads,
                cfg.head_dim,
                0,
                cfg.layer_rope_theta(layer_idx),
            );

            if let (Some(qn), Some(iqn)) = (&l.q_norm, p_idx.q_norm) {
                dq_raw.fill(0.0);
                helium_kernels::rmsnorm_bwd(
                    &dq_rope,
                    &a.q_raw,
                    &qn.data,
                    &a.q_norm_inv_rms,
                    &mut dq_raw,
                    &mut grads[iqn].data,
                    rows * cfg.n_heads,
                    cfg.head_dim,
                );
            } else {
                dq_raw.copy_from_slice(&dq_rope);
            }

            if let (Some(kn), Some(ikn)) = (&l.k_norm, p_idx.k_norm) {
                dk_raw.fill(0.0);
                helium_kernels::rmsnorm_bwd(
                    &dk_rope,
                    &a.k_raw,
                    &kn.data,
                    &a.k_norm_inv_rms,
                    &mut dk_raw,
                    &mut grads[ikn].data,
                    rows * cfg.n_kv_heads,
                    cfg.head_dim,
                );
            } else {
                dk_raw.copy_from_slice(&dk_rope);
            }

            if let Some(ibq) = p_idx.bq {
                accum_bias_grad(&dq_raw, &mut grads[ibq].data, rows, q_dim);
            }
            if let Some(ibk) = p_idx.bk {
                accum_bias_grad(&dk_raw, &mut grads[ibk].data, rows, kv_dim);
            }
            if let Some(ibv) = p_idx.bv {
                accum_bias_grad(&dv, &mut grads[ibv].data, rows, kv_dim);
            }

            // d_attn_norm_out = dq_raw @ wq + dk_raw @ wk + dv @ wv
            helium_kernels::sgemm(false, false, rows, dim, q_dim, 1.0, &dq_raw, &l.wq.data, 0.0, &mut d_attn_norm_out);
            helium_kernels::sgemm(false, false, rows, dim, kv_dim, 1.0, &dk_raw, &l.wk.data, 1.0, &mut d_attn_norm_out);
            helium_kernels::sgemm(false, false, rows, dim, kv_dim, 1.0, &dv, &l.wv.data, 1.0, &mut d_attn_norm_out);

            helium_kernels::sgemm(true, false, q_dim, dim, rows, 1.0, &dq_raw, &a.attn_norm_out, 1.0, &mut grads[p_idx.wq].data);
            helium_kernels::sgemm(true, false, kv_dim, dim, rows, 1.0, &dk_raw, &a.attn_norm_out, 1.0, &mut grads[p_idx.wk].data);
            helium_kernels::sgemm(true, false, kv_dim, dim, rows, 1.0, &dv, &a.attn_norm_out, 1.0, &mut grads[p_idx.wv].data);

            // Residual into dx (= dx_mid + d_attn_norm)
            dx = dx_mid;
            helium_kernels::rmsnorm_bwd(
                &d_attn_norm_out,
                &a.x_in,
                &l.attn_norm.data,
                &a.attn_inv_rms,
                &mut dx,
                &mut grads[p_idx.attn_norm].data,
                rows,
                dim,
            );
        }

        // Embedding backward scatter-add
        embed_scatter_grad(tokens, &dx, &mut grads[0].data, cfg.vocab_size, dim, cfg.embed_scale);

        (loss, valid_count)
    }

    fn forward_single_layer(
        &self,
        l: &BlockWeights,
        layer_idx: usize,
        x_in: Vec<f32>,
        batch: usize,
        seq_len: usize,
        doc_ids: Option<&[u32]>,
    ) -> (Vec<f32>, BlockActivations) {
        let cfg = &self.config;
        let rows = batch * seq_len;
        let dim = cfg.dim;
        let q_dim = cfg.n_heads * cfg.head_dim;
        let kv_dim = cfg.n_kv_heads * cfg.head_dim;
        let scale = cfg.layer_attn_scale();
        let rope_freqs = cfg.rope_inv_freq_f32();
        let attn_cap = cfg.attn_logit_softcapping();

        let mut attn_norm_out = vec![0.0f32; rows * dim];
        let mut attn_inv_rms = vec![0.0f32; rows];
        helium_kernels::rmsnorm_fwd(
            &x_in,
            &l.attn_norm.data,
            &mut attn_norm_out,
            Some(&mut attn_inv_rms),
            rows,
            dim,
            cfg.rms_norm_eps,
        );

        let mut q_raw = vec![0.0f32; rows * q_dim];
        let mut k_raw = vec![0.0f32; rows * kv_dim];
        let mut v = vec![0.0f32; rows * kv_dim];
        helium_kernels::sgemm(false, true, rows, q_dim, dim, 1.0, &attn_norm_out, &l.wq.data, 0.0, &mut q_raw);
        helium_kernels::sgemm(false, true, rows, kv_dim, dim, 1.0, &attn_norm_out, &l.wk.data, 0.0, &mut k_raw);
        helium_kernels::sgemm(false, true, rows, kv_dim, dim, 1.0, &attn_norm_out, &l.wv.data, 0.0, &mut v);
        add_bias_rows(&mut q_raw, l.bq.as_ref(), rows, q_dim);
        add_bias_rows(&mut k_raw, l.bk.as_ref(), rows, kv_dim);
        add_bias_rows(&mut v, l.bv.as_ref(), rows, kv_dim);

        let mut q_rope = vec![0.0f32; rows * q_dim];
        let mut k_rope = vec![0.0f32; rows * kv_dim];
        let mut q_norm_inv_rms = Vec::new();
        let mut k_norm_inv_rms = Vec::new();

        if let Some(qn) = &l.q_norm {
            q_norm_inv_rms.resize(rows * cfg.n_heads, 0.0);
            helium_kernels::rmsnorm_fwd(
                &q_raw,
                &qn.data,
                &mut q_rope,
                Some(&mut q_norm_inv_rms),
                rows * cfg.n_heads,
                cfg.head_dim,
                cfg.rms_norm_eps,
            );
        } else {
            q_rope.copy_from_slice(&q_raw);
        }

        if let Some(kn) = &l.k_norm {
            k_norm_inv_rms.resize(rows * cfg.n_kv_heads, 0.0);
            helium_kernels::rmsnorm_fwd(
                &k_raw,
                &kn.data,
                &mut k_rope,
                Some(&mut k_norm_inv_rms),
                rows * cfg.n_kv_heads,
                cfg.head_dim,
                cfg.rms_norm_eps,
            );
        } else {
            k_rope.copy_from_slice(&k_raw);
        }

        let layer_theta = cfg.layer_rope_theta(layer_idx);
        let layer_freqs = if cfg.gemma_is_sliding(layer_idx) && cfg.gemma.as_ref().and_then(|g| g.rope_local_theta).is_some() {
            None
        } else {
            rope_freqs.as_deref()
        };
        helium_kernels::rope_fwd_freqs(
            &mut q_rope,
            Some(&mut k_rope),
            batch,
            seq_len,
            cfg.n_heads,
            cfg.n_kv_heads,
            cfg.head_dim,
            0,
            layer_theta,
            layer_freqs,
        );

        let mut attn_out = vec![0.0f32; rows * q_dim];
        let mut lse = vec![0.0f32; batch * cfg.n_heads * seq_len];
        let win = cfg.layer_sliding_window(layer_idx);
        if win > 0 || attn_cap.is_some() {
            gemma_causal_gqa_fwd(
                &q_rope,
                &k_rope,
                &v,
                &mut attn_out,
                Some(&mut lse),
                doc_ids,
                batch,
                seq_len,
                seq_len,
                0,
                cfg.n_heads,
                cfg.n_kv_heads,
                cfg.head_dim,
                scale,
                win,
                attn_cap,
            );
        } else if let Some(ids) = doc_ids {
            masked_causal_gqa_fwd(
                &q_rope,
                &k_rope,
                &v,
                &mut attn_out,
                Some(&mut lse),
                ids,
                batch,
                seq_len,
                cfg.n_heads,
                cfg.n_kv_heads,
                cfg.head_dim,
                scale,
            );
        } else {
            helium_kernels::causal_gqa_fwd(
                &q_rope,
                &k_rope,
                &v,
                &mut attn_out,
                Some(&mut lse),
                batch,
                seq_len,
                seq_len,
                cfg.n_heads,
                cfg.n_kv_heads,
                cfg.head_dim,
                0,
                scale,
            );
        }

        let mut proj_out = vec![0.0f32; rows * dim];
        helium_kernels::sgemm(false, true, rows, dim, q_dim, 1.0, &attn_out, &l.wo.data, 0.0, &mut proj_out);
        let mut attn_proj_pre_norm = Vec::new();
        let mut post_attn_inv_rms = Vec::new();
        let mut x_mid = x_in.clone();
        if let Some(pan) = &l.post_attn_norm {
            attn_proj_pre_norm = proj_out.clone();
            post_attn_inv_rms.resize(rows, 0.0);
            helium_kernels::rmsnorm_fwd(
                &attn_proj_pre_norm,
                &pan.data,
                &mut proj_out,
                Some(&mut post_attn_inv_rms),
                rows,
                dim,
                cfg.rms_norm_eps,
            );
        }
        helium_kernels::vec_axpy(1.0, &proj_out, &mut x_mid);

        let mut ffn_norm_out = vec![0.0f32; rows * dim];
        let mut ffn_inv_rms = vec![0.0f32; rows];
        helium_kernels::rmsnorm_fwd(
            &x_mid,
            &l.ffn_norm.data,
            &mut ffn_norm_out,
            Some(&mut ffn_inv_rms),
            rows,
            dim,
            cfg.rms_norm_eps,
        );

        let mut gate = vec![0.0f32; rows * cfg.hidden_dim];
        let mut up = vec![0.0f32; rows * cfg.hidden_dim];
        helium_kernels::sgemm(false, true, rows, cfg.hidden_dim, dim, 1.0, &ffn_norm_out, &l.w_gate.data, 0.0, &mut gate);
        helium_kernels::sgemm(false, true, rows, cfg.hidden_dim, dim, 1.0, &ffn_norm_out, &l.w_up.data, 0.0, &mut up);

        let mut swiglu_out = vec![0.0f32; rows * cfg.hidden_dim];
        gated_act_fwd(cfg.act_fn, &gate, &up, &mut swiglu_out);

        let mut ffn_proj = vec![0.0f32; rows * dim];
        helium_kernels::sgemm(false, true, rows, dim, cfg.hidden_dim, 1.0, &swiglu_out, &l.w_down.data, 0.0, &mut ffn_proj);
        let mut ffn_proj_pre_norm = Vec::new();
        let mut post_ffn_inv_rms = Vec::new();
        let mut x_out = x_mid.clone();
        if let Some(pfn) = &l.post_ffn_norm {
            ffn_proj_pre_norm = ffn_proj.clone();
            post_ffn_inv_rms.resize(rows, 0.0);
            helium_kernels::rmsnorm_fwd(
                &ffn_proj_pre_norm,
                &pfn.data,
                &mut ffn_proj,
                Some(&mut post_ffn_inv_rms),
                rows,
                dim,
                cfg.rms_norm_eps,
            );
        }
        helium_kernels::vec_axpy(1.0, &ffn_proj, &mut x_out);

        let act = BlockActivations {
            x_in,
            attn_norm_out,
            attn_inv_rms,
            q_raw,
            k_raw,
            q_norm_inv_rms,
            k_norm_inv_rms,
            q_rope,
            k_rope,
            v,
            attn_out,
            lse,
            attn_proj_pre_norm,
            post_attn_inv_rms,
            x_mid,
            ffn_norm_out,
            ffn_inv_rms,
            gate,
            up,
            swiglu_out,
            ffn_proj_pre_norm,
            post_ffn_inv_rms,
        };
        (x_out, act)
    }

    /// Activation-checkpointed forward + backward pass:
    /// Stores only each layer's input `x_in` (`[rows, dim]`) and recomputes layer activations during backward,
    /// reducing peak activation memory by ~10x for long-sequence training.
    pub fn forward_backward_checkpointed(
        &self,
        tokens: &[i32],
        targets: &[i32],
        batch: usize,
        seq_len: usize,
        ignore_index: i32,
        grads: &mut [Tensor],
    ) -> (f32, usize) {
        self.forward_backward_checkpointed_masked(tokens, targets, batch, seq_len, ignore_index, None, grads)
    }

    /// Activation-checkpointed forward + backward pass with optional document-boundary attention masking.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_backward_checkpointed_masked(
        &self,
        tokens: &[i32],
        targets: &[i32],
        batch: usize,
        seq_len: usize,
        ignore_index: i32,
        doc_ids: Option<&[u32]>,
        grads: &mut [Tensor],
    ) -> (f32, usize) {
        let cfg = &self.config;
        let rows = batch * seq_len;
        let dim = cfg.dim;
        let q_dim = cfg.n_heads * cfg.head_dim;
        let kv_dim = cfg.n_kv_heads * cfg.head_dim;
        let scale = cfg.layer_attn_scale();
        let attn_cap = cfg.attn_logit_softcapping();

        let mut x = vec![0.0f32; rows * dim];
        embed_lookup(tokens, &self.tok_embeddings.data, &mut x, cfg.vocab_size, dim, cfg.embed_scale);

        let mut layer_inputs = Vec::with_capacity(cfg.n_layers);
        for (layer_idx, l) in self.layers.iter().enumerate() {
            layer_inputs.push(x.clone());
            let (next_x, _) = self.forward_single_layer(l, layer_idx, x, batch, seq_len, doc_ids);
            x = next_x;
        }

        let mut final_norm_out = vec![0.0f32; rows * dim];
        let mut final_inv_rms = vec![0.0f32; rows];
        helium_kernels::rmsnorm_fwd(
            &x,
            &self.norm.data,
            &mut final_norm_out,
            Some(&mut final_inv_rms),
            rows,
            dim,
            cfg.rms_norm_eps,
        );

        let head_w = self.lm_head.as_ref().unwrap_or(&self.tok_embeddings);
        let mut logits = vec![0.0f32; rows * cfg.vocab_size];
        helium_kernels::sgemm(false, true, rows, cfg.vocab_size, dim, 1.0, &final_norm_out, &head_w.data, 0.0, &mut logits);
        let logits_pre_cap = if let Some(cap) = cfg.final_logit_softcapping() {
            let pre = logits.clone();
            apply_softcap_inplace(&mut logits, cap);
            Some(pre)
        } else {
            None
        };

        let mut dlogits = vec![0.0f32; rows * cfg.vocab_size];
        let (loss, valid_count) = helium_kernels::cross_entropy_fwd_bwd(
            &logits,
            targets,
            Some(&mut dlogits),
            rows,
            cfg.vocab_size,
            ignore_index,
        );
        if valid_count == 0 {
            return (0.0, 0);
        }
        if let (Some(cap), Some(pre)) = (cfg.final_logit_softcapping(), logits_pre_cap.as_deref()) {
            apply_softcap_bwd_inplace(pre, &mut dlogits, cap);
        }

        let per_layer_params = cfg.per_layer_params();
        let norm_grad_idx = 1 + cfg.n_layers * per_layer_params;
        let lm_head_grad_idx = if cfg.tie_word_embeddings { 0 } else { norm_grad_idx + 1 };

        let mut d_final_norm_out = vec![0.0f32; rows * dim];
        helium_kernels::sgemm(false, false, rows, dim, cfg.vocab_size, 1.0, &dlogits, &head_w.data, 0.0, &mut d_final_norm_out);
        helium_kernels::sgemm(true, false, cfg.vocab_size, dim, rows, 1.0, &dlogits, &final_norm_out, 1.0, &mut grads[lm_head_grad_idx].data);

        let mut dx = vec![0.0f32; rows * dim];
        helium_kernels::rmsnorm_bwd(
            &d_final_norm_out,
            &x,
            &self.norm.data,
            &final_inv_rms,
            &mut dx,
            &mut grads[norm_grad_idx].data,
            rows,
            dim,
        );

        let mut d_swiglu = vec![0.0f32; rows * cfg.hidden_dim];
        let mut d_gate = vec![0.0f32; rows * cfg.hidden_dim];
        let mut d_up = vec![0.0f32; rows * cfg.hidden_dim];
        let mut d_ffn_norm_out = vec![0.0f32; rows * dim];
        let mut d_attn_out = vec![0.0f32; rows * q_dim];
        let mut dq_rope = vec![0.0f32; rows * q_dim];
        let mut dk_rope = vec![0.0f32; rows * kv_dim];
        let mut dv = vec![0.0f32; rows * kv_dim];
        let mut dq_raw = vec![0.0f32; rows * q_dim];
        let mut dk_raw = vec![0.0f32; rows * kv_dim];
        let mut d_attn_norm_out = vec![0.0f32; rows * dim];

        for layer_idx in (0..cfg.n_layers).rev() {
            let l = &self.layers[layer_idx];
            // Recompute this layer's activations from its checkpointed input
            let x_in = std::mem::take(&mut layer_inputs[layer_idx]);
            let (_, a) = self.forward_single_layer(l, layer_idx, x_in, batch, seq_len, doc_ids);
            let p_idx = layer_param_indices(cfg, layer_idx);

            let mut d_ffn_proj = vec![0.0f32; rows * dim];
            let d_ffn_ref: &[f32] = if let (Some(pfn), Some(ipfn)) = (&l.post_ffn_norm, p_idx.post_ffn_norm) {
                helium_kernels::rmsnorm_bwd(&dx, &a.ffn_proj_pre_norm, &pfn.data, &a.post_ffn_inv_rms, &mut d_ffn_proj, &mut grads[ipfn].data, rows, dim);
                &d_ffn_proj
            } else {
                &dx
            };
            helium_kernels::sgemm(false, false, rows, cfg.hidden_dim, dim, 1.0, d_ffn_ref, &l.w_down.data, 0.0, &mut d_swiglu);
            helium_kernels::sgemm(true, false, dim, cfg.hidden_dim, rows, 1.0, d_ffn_ref, &a.swiglu_out, 1.0, &mut grads[p_idx.w_down].data);
            gated_act_bwd(cfg.act_fn, &d_swiglu, &a.gate, &a.up, &mut d_gate, &mut d_up);

            helium_kernels::sgemm(false, false, rows, dim, cfg.hidden_dim, 1.0, &d_gate, &l.w_gate.data, 0.0, &mut d_ffn_norm_out);
            helium_kernels::sgemm(false, false, rows, dim, cfg.hidden_dim, 1.0, &d_up, &l.w_up.data, 1.0, &mut d_ffn_norm_out);
            helium_kernels::sgemm(true, false, cfg.hidden_dim, dim, rows, 1.0, &d_gate, &a.ffn_norm_out, 1.0, &mut grads[p_idx.w_gate].data);
            helium_kernels::sgemm(true, false, cfg.hidden_dim, dim, rows, 1.0, &d_up, &a.ffn_norm_out, 1.0, &mut grads[p_idx.w_up].data);

            let mut dx_mid = dx.clone();
            helium_kernels::rmsnorm_bwd(&d_ffn_norm_out, &a.x_mid, &l.ffn_norm.data, &a.ffn_inv_rms, &mut dx_mid, &mut grads[p_idx.ffn_norm].data, rows, dim);

            let mut d_attn_proj = vec![0.0f32; rows * dim];
            let d_attn_ref: &[f32] = if let (Some(pan), Some(ipan)) = (&l.post_attn_norm, p_idx.post_attn_norm) {
                helium_kernels::rmsnorm_bwd(&dx_mid, &a.attn_proj_pre_norm, &pan.data, &a.post_attn_inv_rms, &mut d_attn_proj, &mut grads[ipan].data, rows, dim);
                &d_attn_proj
            } else {
                &dx_mid
            };
            helium_kernels::sgemm(false, false, rows, q_dim, dim, 1.0, d_attn_ref, &l.wo.data, 0.0, &mut d_attn_out);
            helium_kernels::sgemm(true, false, dim, q_dim, rows, 1.0, d_attn_ref, &a.attn_out, 1.0, &mut grads[p_idx.wo].data);

            dq_rope.fill(0.0);
            dk_rope.fill(0.0);
            dv.fill(0.0);
            let win = cfg.layer_sliding_window(layer_idx);
            if win > 0 || attn_cap.is_some() {
                gemma_causal_gqa_bwd(&a.q_rope, &a.k_rope, &a.v, &a.attn_out, &a.lse, &d_attn_out, &mut dq_rope, &mut dk_rope, &mut dv, doc_ids, batch, seq_len, cfg.n_heads, cfg.n_kv_heads, cfg.head_dim, scale, win, attn_cap);
            } else if let Some(ids) = doc_ids {
                masked_causal_gqa_bwd(&a.q_rope, &a.k_rope, &a.v, &a.attn_out, &a.lse, &d_attn_out, &mut dq_rope, &mut dk_rope, &mut dv, ids, batch, seq_len, cfg.n_heads, cfg.n_kv_heads, cfg.head_dim, scale);
            } else {
                helium_kernels::causal_gqa_bwd(&a.q_rope, &a.k_rope, &a.v, &a.attn_out, &a.lse, &d_attn_out, &mut dq_rope, &mut dk_rope, &mut dv, batch, seq_len, seq_len, cfg.n_heads, cfg.n_kv_heads, cfg.head_dim, 0, scale);
            }
            helium_kernels::rope_bwd(&mut dq_rope, Some(&mut dk_rope), batch, seq_len, cfg.n_heads, cfg.n_kv_heads, cfg.head_dim, 0, cfg.layer_rope_theta(layer_idx));

            if let (Some(qn), Some(iqn)) = (&l.q_norm, p_idx.q_norm) {
                dq_raw.fill(0.0);
                helium_kernels::rmsnorm_bwd(&dq_rope, &a.q_raw, &qn.data, &a.q_norm_inv_rms, &mut dq_raw, &mut grads[iqn].data, rows * cfg.n_heads, cfg.head_dim);
            } else {
                dq_raw.copy_from_slice(&dq_rope);
            }
            if let (Some(kn), Some(ikn)) = (&l.k_norm, p_idx.k_norm) {
                dk_raw.fill(0.0);
                helium_kernels::rmsnorm_bwd(&dk_rope, &a.k_raw, &kn.data, &a.k_norm_inv_rms, &mut dk_raw, &mut grads[ikn].data, rows * cfg.n_kv_heads, cfg.head_dim);
            } else {
                dk_raw.copy_from_slice(&dk_rope);
            }

            if let Some(ibq) = p_idx.bq {
                accum_bias_grad(&dq_raw, &mut grads[ibq].data, rows, q_dim);
            }
            if let Some(ibk) = p_idx.bk {
                accum_bias_grad(&dk_raw, &mut grads[ibk].data, rows, kv_dim);
            }
            if let Some(ibv) = p_idx.bv {
                accum_bias_grad(&dv, &mut grads[ibv].data, rows, kv_dim);
            }

            helium_kernels::sgemm(false, false, rows, dim, q_dim, 1.0, &dq_raw, &l.wq.data, 0.0, &mut d_attn_norm_out);
            helium_kernels::sgemm(false, false, rows, dim, kv_dim, 1.0, &dk_raw, &l.wk.data, 1.0, &mut d_attn_norm_out);
            helium_kernels::sgemm(false, false, rows, dim, kv_dim, 1.0, &dv, &l.wv.data, 1.0, &mut d_attn_norm_out);
            helium_kernels::sgemm(true, false, q_dim, dim, rows, 1.0, &dq_raw, &a.attn_norm_out, 1.0, &mut grads[p_idx.wq].data);
            helium_kernels::sgemm(true, false, kv_dim, dim, rows, 1.0, &dk_raw, &a.attn_norm_out, 1.0, &mut grads[p_idx.wk].data);
            helium_kernels::sgemm(true, false, kv_dim, dim, rows, 1.0, &dv, &a.attn_norm_out, 1.0, &mut grads[p_idx.wv].data);

            dx = dx_mid;
            helium_kernels::rmsnorm_bwd(&d_attn_norm_out, &a.x_in, &l.attn_norm.data, &a.attn_inv_rms, &mut dx, &mut grads[p_idx.attn_norm].data, rows, dim);
        }

        embed_scatter_grad(tokens, &dx, &mut grads[0].data, cfg.vocab_size, dim, cfg.embed_scale);

        (loss, valid_count)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::quantized::QuantizedTransformer;
    use crate::InferModel;

    #[test]
    fn test_forward_hidden_pooled_unit_norm_fp32_and_quantized() {
        let cfg = ModelConfig {
            vocab_size: 64,
            dim: 32,
            hidden_dim: 64,
            n_layers: 2,
            n_heads: 4,
            n_kv_heads: 2,
            head_dim: 8,
            max_seq_len: 32,
            rope_theta: 10_000.0,
            rope_scaling: Default::default(),
            rms_norm_eps: 1e-5,
            qk_norm: true,
            tie_word_embeddings: false,
            n_experts: 1,
            n_experts_per_tok: 1,
            qkv_bias: false,
            act_fn: ActFn::Silu,
            embed_scale: false,
            gemma: None,
        };
        let tf = Transformer::new(cfg.clone(), 77).expect("init transformer");
        let q8 = QuantizedTransformer::from_transformer(&tf);
        let q4 = QuantizedTransformer::from_transformer_q4(&tf);

        let tokens = [3usize, 11, 27, 5, 42];
        let v_fp32 = tf.forward_hidden_pooled(&tokens).expect("fp32 pooled");
        let v_q8 = q8.forward_hidden_pooled(&tokens).expect("q8 pooled");
        let v_q4 = q4.forward_hidden_pooled(&tokens).expect("q4 pooled");

        for (label, v) in [("fp32", &v_fp32), ("q8", &v_q8), ("q4", &v_q4)] {
            assert_eq!(v.len(), cfg.dim, "{label} embedding dim mismatch");
            assert!(v.iter().all(|x| x.is_finite()), "{label} non-finite values");
            let norm = v.iter().map(|x| x * x).sum::<f32>().sqrt();
            assert!(
                (norm - 1.0).abs() < 1e-5,
                "{label} expected unit norm, got {norm}"
            );
        }

        // Q8_0 embedding should closely align with FP32 embedding (high cosine similarity)
        let cos_fp32_q8: f32 = v_fp32.iter().zip(v_q8.iter()).map(|(a, b)| a * b).sum();
        assert!(
            cos_fp32_q8 > 0.95,
            "expected FP32 vs Q8_0 pooled embedding cosine > 0.95, got {cos_fp32_q8}"
        );

        // Verify InferModel trait dispatch matches direct calls
        let v_trait_fp32 = InferModel::forward_hidden_pooled(&tf, &tokens).unwrap();
        let v_trait_q8 = InferModel::forward_hidden_pooled(&q8, &tokens).unwrap();
        assert_eq!(v_fp32, v_trait_fp32);
        assert_eq!(v_q8, v_trait_q8);

        // Empty token slice returns Err
        assert!(tf.forward_hidden_pooled(&[]).is_err());
        assert!(q8.forward_hidden_pooled(&[]).is_err());
    }

    #[test]
    fn test_kv_cache_grow_on_demand_saves_memory_on_large_context() {
        let cfg = ModelConfig {
            vocab_size: 64,
            dim: 64,
            hidden_dim: 128,
            n_layers: 8,
            n_heads: 4,
            n_kv_heads: 2,
            head_dim: 16,
            max_seq_len: 131_072,
            rope_theta: 10_000.0,
            rope_scaling: Default::default(),
            rms_norm_eps: 1e-5,
            qk_norm: false,
            tie_word_embeddings: false,
            n_experts: 1,
            n_experts_per_tok: 1,
            qkv_bias: false,
            act_fn: ActFn::Silu,
            embed_scale: false,
            gemma: None,
        };
        let mut kv = KvCache::new(&cfg);
        let full_bytes =
            2 * cfg.n_layers * cfg.max_seq_len * (cfg.n_kv_heads * cfg.head_dim) * std::mem::size_of::<f32>();

        // Initial allocation should be min(max_seq_len, 1024) = 1024 slots (< 1% of 131,072).
        assert_eq!(kv.capacity(), 1024);
        assert_eq!(kv.len, 0);
        assert!(
            kv.memory_bytes() * 20 < full_bytes,
            "expected initial KvCache ({} bytes) < 5% of full 131k allocation ({} bytes)",
            kv.memory_bytes(),
            full_bytes
        );

        // Seed prefix values across all layers and verify they survive capacity growth.
        let kv_dim = kv.kv_dim;
        for layer in 0..cfg.n_layers {
            for pos in 0..1024 {
                let val_k = (layer as f32) * 10_000.0 + pos as f32 + 0.25;
                let val_v = -val_k;
                kv.k[layer][pos * kv_dim] = val_k;
                kv.v[layer][pos * kv_dim] = val_v;
            }
        }
        kv.len = 1024;

        // Growing past 1024 doubles capacity to 2048 and preserves all prefix entries.
        kv.ensure_capacity(1025);
        assert_eq!(kv.capacity(), 2048);
        assert_eq!(kv.k[0].len(), 2048 * kv_dim);
        assert_eq!(kv.v[0].len(), 2048 * kv_dim);
        for layer in 0..cfg.n_layers {
            for pos in 0..1024 {
                let expected_k = (layer as f32) * 10_000.0 + pos as f32 + 0.25;
                assert_eq!(kv.k[layer][pos * kv_dim], expected_k);
                assert_eq!(kv.v[layer][pos * kv_dim], -expected_k);
            }
            // Newly grown tail is zero-initialized.
            assert_eq!(kv.k[layer][1024 * kv_dim], 0.0);
            assert_eq!(kv.v[layer][1024 * kv_dim], 0.0);
        }

        // Requesting a jump beyond 2x grows directly to needed_seq (capped at max_seq_len).
        kv.ensure_capacity(5000);
        assert_eq!(kv.capacity(), 5000);
        kv.ensure_capacity(200_000);
        assert_eq!(kv.capacity(), cfg.max_seq_len);
    }
}
