/* C ABI of Helium Superfluid's native CUDA kernels for DeepSeek-V3 & DeepSeek-V4:
 *   - hsf_ds_sinkhorn_mhc_fwd: fused per-token Sinkhorn-Knopp doubly-stochastic H_res projection +
 *     H_pre stream collapse + H_post/H_res stream scatter over [seq, hc_mult, hidden].
 *   - hsf_ds_route_sqrtsoftplus: fused numerically-stable sqrt(ln(1 + exp(x))) +
 *     e_score_correction_bias + top-k selection + optional normalization + scaling.
 *   - hsf_ds_route_hash: fused int64_t tid2eid static hash-routing lookup + sqrtsoftplus score
 *     gathering + optional normalization + scaling.
 *   - hsf_ds_csa_attn_fwd: fused causal attention for DeepSeek-V3 MLA and DeepSeek-V4 CSA
 *     (single compressed KV head or multi-head KV + optional Lightning Indexer top-k sparse
 *     selection mask, online softmax in FP32).
 *
 * All tensor pointers are DEVICE pointers on the CURRENT CUDA device (selected via
 * hsf_mo_set_device). All launches execute on the calling thread's current stream
 * (hsf_get_stream()). Return codes: 1 = ok, 0 = unsupported (no CUDA / stubs), -1 = invalid
 * arguments or CUDA error. */
#pragma once
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Fused DeepSeek-V4 mHC Sinkhorn-Knopp + stream collapse / scatter.
 *
 * Modes:
 *   - Pre-sublayer (proj != NULL, sub_in_out != NULL, sublayer_out == NULL): computes H_pre,
 *     H_post, and Sinkhorn-Knopp H_res from proj + base + scale, writes optional h_pre_out /
 *     h_post_inout / h_res_inout, and collapses streams [seq, M, H] -> sub_in_out [seq, H].
 *   - Post-sublayer (proj == NULL, sublayer_out != NULL, streams_out != NULL): reads h_post_inout
 *     [seq, M] and h_res_inout [seq, M, M], mixes streams and scatters sublayer_out -> streams_out.
 *   - Full fused (proj != NULL, sublayer_out != NULL, sub_in_out != NULL, streams_out != NULL):
 *     performs Sinkhorn-Knopp + collapse + scatter in one launch.
 *
 * Supports hc_mult in [1, 16]. */
int32_t hsf_ds_sinkhorn_mhc_fwd(
    const float* streams,
    const float* proj,
    const float* base,
    float scale_pre,
    float scale_post,
    float scale_res,
    const float* sublayer_out,
    float* sub_in_out,
    float* streams_out,
    float* h_pre_out,
    float* h_post_inout,
    float* h_res_inout,
    int32_t seq,
    int32_t hc_mult,
    int32_t hidden,
    int32_t sinkhorn_iters,
    float eps);

/* Fused DeepSeek-V4 sqrtsoftplus dynamic MoE routing:
 *   scores[t, e] = sqrt(ln(1 + exp(logits[t, e])))
 *   select top_k experts by descending (scores[t, e] + bias[e]) (tie-break: smaller expert id)
 *   optional norm_topk_prob (when != 0 && top_k > 1): w /= (sum(w) + 1e-20)
 *   w *= routed_scaling_factor
 *
 * bias may be NULL (zero bias). scores_out [tokens, n_experts] may be NULL.
 * Supports top_k in [1, 64]. */
int32_t hsf_ds_route_sqrtsoftplus(
    const float* logits,
    const float* bias,
    float* scores_out,
    int32_t* topk_idx,
    float* topk_weights,
    int32_t tokens,
    int32_t n_experts,
    int32_t top_k,
    int32_t norm_topk_prob,
    float routed_scaling_factor);

/* Fused DeepSeek-V4 static hash-routing MoE (tid2eid):
 *   eid = rem_euclid(tid2eid[token_ids[t] * top_k + j], n_experts)
 *   w[j] = sqrtsoftplus(logits[t, eid])
 *   optional norm_topk_prob (when != 0 && top_k > 1): w /= (sum(w) + 1e-20)
 *   w *= routed_scaling_factor
 *
 * scores_out [tokens, n_experts] may be NULL. Supports top_k in [1, 64]. */
int32_t hsf_ds_route_hash(
    const float* logits,
    const int32_t* token_ids,
    const int64_t* tid2eid,
    float* scores_out,
    int32_t* topk_idx,
    float* topk_weights,
    int32_t tokens,
    int32_t vocab_size,
    int32_t n_experts,
    int32_t top_k,
    int32_t norm_topk_prob,
    float routed_scaling_factor);

/* Fused causal attention for DeepSeek-V3 MLA and DeepSeek-V4 CSA (online softmax in FP32):
 *   q_nope:     [n_q, n_heads, nope_dim]
 *   q_rope:     [n_q, n_heads, rope_dim] (may be NULL if rope_dim == 0)
 *   k_nope:     [total_kv, n_kv_heads, nope_dim]  (n_kv_heads == 1 for CSA, or n_heads for MLA)
 *   k_pe:       [total_kv, rope_dim] shared across KV heads (may be NULL if rope_dim == 0)
 *   v:          [total_kv, n_kv_heads, v_dim]     (may alias k_nope when v_dim == nope_dim in CSA)
 *   sparse_idx: optional [n_q, index_topk] selected KV indices from Lightning Indexer (NULL = dense causal)
 *   sparse_len: optional [n_q] valid count per query token (NULL = min(index_topk, start_pos + t + 1))
 *   out:        [n_q, n_heads, v_dim]
 *   lse_out:    optional [n_q, n_heads] log-sum-exp (may be NULL) */
int32_t hsf_ds_csa_attn_fwd(
    const float* q_nope,
    const float* q_rope,
    const float* k_nope,
    const float* k_pe,
    const float* v,
    const int32_t* sparse_idx,
    const int32_t* sparse_len,
    float* out,
    float* lse_out,
    int32_t n_q,
    int32_t total_kv,
    int32_t start_pos,
    int32_t n_heads,
    int32_t n_kv_heads,
    int32_t nope_dim,
    int32_t rope_dim,
    int32_t v_dim,
    int32_t index_topk,
    float scale);

/* Exact backward pass for DeepSeek-V4 mHC Sinkhorn-Knopp + H_pre/H_post/H_res stream mixing.
 *
 * Modes:
 *   - Full (proj != NULL && base != NULL): recomputes H_pre, H_post, and Sinkhorn-Knopp H_res,
 *     writes dx_streams / dsub_out / dproj_out (all optional, overwritten), and accumulates (+=)
 *     parameter gradients into dbase [pdim], dfn [pdim, hidden] (requires norm_x != NULL), and
 *     dscale [3] via atomicAdd.
 *   - Stream-only (proj == NULL): reads precomputed h_pre_in [seq, M], h_post_in [seq, M],
 *     h_res_in [seq, M, M] and writes dx_streams [seq, M, hidden] and/or dsub_out [seq, hidden].
 *
 * Supports hc_mult in [1, 16]. */
int32_t hsf_ds_sinkhorn_mhc_bwd(
    const float* streams,
    const float* proj,
    const float* base,
    const float* norm_x,
    float scale_pre,
    float scale_post,
    float scale_res,
    const float* sublayer_out,
    const float* dstreams_out,
    const float* dsub_in,
    const float* h_pre_in,
    const float* h_post_in,
    const float* h_res_in,
    float* dx_streams,
    float* dsub_out,
    float* dproj_out,
    float* dbase,
    float* dfn,
    float* dscale,
    int32_t seq,
    int32_t hc_mult,
    int32_t hidden,
    int32_t sinkhorn_iters,
    float eps);

/* Exact backward pass for DeepSeek-V3 MLA / DeepSeek-V4 CSA causal attention (dense or sparse
 * Lightning Indexer mask).
 *   out:        [n_q, n_heads, v_dim] forward attention output
 *   lse:        optional [n_q, n_heads] log-sum-exp from forward (recomputed on the fly if NULL)
 *   dout:       [n_q, n_heads, v_dim] upstream gradient
 *   dq_nope:    [n_q, n_heads, nope_dim] (overwritten)
 *   dq_rope:    [n_q, n_heads, rope_dim] (overwritten; may be NULL if rope_dim == 0)
 *   dk_nope:    [total_kv, n_kv_heads, nope_dim] (accumulated via atomicAdd; caller must zero)
 *   dk_pe:      [total_kv, rope_dim] (accumulated via atomicAdd; may be NULL if rope_dim == 0)
 *   dv:         [total_kv, n_kv_heads, v_dim] (accumulated via atomicAdd; may alias dk_nope in CSA) */
int32_t hsf_ds_csa_attn_bwd(
    const float* q_nope,
    const float* q_rope,
    const float* k_nope,
    const float* k_pe,
    const float* v,
    const float* out,
    const float* lse,
    const float* dout,
    const int32_t* sparse_idx,
    const int32_t* sparse_len,
    float* dq_nope,
    float* dq_rope,
    float* dk_nope,
    float* dk_pe,
    float* dv,
    int32_t n_q,
    int32_t total_kv,
    int32_t start_pos,
    int32_t n_heads,
    int32_t n_kv_heads,
    int32_t nope_dim,
    int32_t rope_dim,
    int32_t v_dim,
    int32_t index_topk,
    float scale);

/* Clamped SwiGLU forward: out[i] = silu(min(g[i], limit)) * clamp(u[i], -limit, limit) when limit > 0,
 * else silu(g[i]) * u[i]. `out` may alias `g`. */
int32_t hsf_ds_swiglu_clamped_fwd(const float* g, const float* u, float* out, int64_t n, float limit);
/* Clamped SwiGLU backward matching `hsf_ds_swiglu_clamped_fwd`. */
int32_t hsf_ds_swiglu_clamped_bwd(const float* dact, const float* g, const float* u, float* dg, float* du, int64_t n, float limit);
/* Scaled in-place add: y[i] += alpha * x[i]. */
int32_t hsf_ds_axpy(const float* x, float* y, int64_t n, float alpha);
/* Split [n_tok, n_heads, nope_dim + rope_dim] into contiguous nope_out and rope_out,
 * applying interleaved complex-pair RoPE to rope_out when inv_freq != NULL. */
int32_t hsf_ds_rope_interleaved_split(
    const float* src, const float* inv_freq, float* nope_out, float* rope_out,
    int32_t n_tok, int32_t n_heads, int32_t nope_dim, int32_t rope_dim, int32_t start_pos);
/* In-place attention sink scaling (sigmoid(lse - attn_sink)) + inverse interleaved RoPE
 * on the last rope_dim elements of ctx[n_tok, n_heads, nope_dim + rope_dim]. */
int32_t hsf_ds_attn_sink_rope_bwd(
    float* ctx, const float* lse, const float* attn_sink, const float* inv_freq,
    int32_t n_tok, int32_t n_heads, int32_t nope_dim, int32_t rope_dim, int32_t start_pos);
/* Strided 2D copy: dst[r * dst_stride + c] = src[r * src_stride + c]. */
int32_t hsf_ds_copy_2d(
    const float* src, float* dst, int32_t rows, int32_t cols, int32_t src_stride, int32_t dst_stride);
/* Gather rows with optional per-row weight: dst[i, d] = (weights ? weights[i] : 1) * src[indices[i], d]. */
int32_t hsf_ds_gather_rows(
    const float* src, const int32_t* indices, const float* weights, float* dst, int32_t n_out, int32_t dim);
/* Scatter-add rows with optional per-row weight: dst[indices[i], d] += (weights ? weights[i] : 1) * src[i, d]. */
int32_t hsf_ds_scatter_add_rows(
    const float* src, const int32_t* indices, const float* weights, float* dst, int32_t n_in, int32_t dim);
/* Row dot product with gathered LHS: out[i] = sum_d a[indices[i], d] * b[i, d]. */
int32_t hsf_ds_row_dot_gather(
    const float* a, const int32_t* indices, const float* b, float* out, int32_t n_in, int32_t dim);
/* mHC stream collapse/scatter matching HyperConnection:
 * if sub_in != NULL: sub_in[t, d] = sum_s h_pre[t, s] * streams[t, s, d].
 * if streams_out != NULL: streams_out[t, i, d] = h_post[t, i] * y[t, d] + sum_j h_res[t, j*m + i] * streams[t, j, d]. */
int32_t hsf_ds_mhc_mix(
    const float* streams, const float* h_pre, const float* h_post, const float* h_res,
    const float* y, float* sub_in, float* streams_out, int32_t n_tok, int32_t m, int32_t hidden);
/* In-place interleaved RoPE on last rope_dim elements + normalized Walsh-Hadamard transform
 * (+ optional block-32 FP4 E2M1/UE8M0 fake-quant when qsim != 0) on qi[n_tok, ih, id] (id pow2 <= 1024). */
int32_t hsf_ds_indexer_q_prep(
    float* qi, const float* inv_freq, int32_t n_tok, int32_t ih, int32_t id, int32_t rope_dim, int32_t start_pos, int32_t qsim);
/* Compute Lightning Indexer scores for active tokens t in [t_start, n_tok):
 * scores_out[(t - t_start) * max_comp + c] = wscale * sum_h wi[t - t_start, h] * max(0, dot(qi[t - t_start, h], k_idx[c]))
 * for c < (t + 1) / cr, else -INFINITY. */
int32_t hsf_ds_indexer_scores(
    const float* qi, const float* wi, const float* k_idx, float* scores_out,
    int32_t t_start, int32_t n_tok, int32_t cr, int32_t ih, int32_t id, int32_t max_comp, float wscale);
/* mHC backward stream mix + gate dot-product reductions matching HyperConnection::backward. */
int32_t hsf_ds_mhc_bwd_mix(
    const float* streams, const float* y, const float* dstreams_out, const float* dsub_in,
    const float* h_pre, const float* h_res, float* dstreams_in,
    float* dh_pre, float* dh_post, float* dh_res, int32_t n_tok, int32_t m, int32_t hidden);
/* Merge optional nope [rows, nope_dim] and rope [rows, rope_dim] (with optional fwd/inv interleaved RoPE)
 * into dst [rows, nope_dim + rope_dim], overwriting (acc == 0) or accumulating (acc != 0).
 * When nope == NULL, dst[..nope_dim] is untouched; when rope == NULL, reads dst[nope_dim..] in-place. */
int32_t hsf_ds_rope_interleaved_merge(
    const float* nope, const float* rope, const float* inv_freq, float* dst,
    int32_t n_tok, int32_t n_heads, int32_t nope_dim, int32_t rope_dim, int32_t start_pos, int32_t inverse, int32_t acc);
/* DeepSeek-V3 / Moonlight / GLM / Kimi group-limited MoE router:
 * scoring: 0 = Sigmoid, 1 = Softmax; optional bias [n_experts] (NULL if unused).
 * Writes topk_idx [tokens, top_k] and topk_weights [tokens, top_k] on device (zero D2H sync). */
int32_t hsf_ds_v3_route(
    const float* logits, const float* bias, int32_t* topk_idx, float* topk_weights,
    int32_t tokens, int32_t n_experts, int32_t top_k, int32_t n_group, int32_t topk_group,
    int32_t scoring, int32_t norm_topk_prob, float routed_scaling_factor);
/* Greedy argmax over logits[vocab] -> *out_idx (tie-break lower index). */
int32_t hsf_ds_argmax(const float* logits, int32_t* out_idx, int32_t vocab);

/* ---- Gemma 1 / 2 / 3 / 4 GPU kernels ---- */
/* GeGLU forward: out[i] = gelu_pytorch_tanh(g[i]) * u[i] (`out` may alias `g`). */
int32_t hsf_gemma_geglu_fwd(const float* g, const float* u, float* out, int64_t n);
/* GeGLU backward: dg[i] = dact[i] * u[i] * gelu_tanh'(g[i]), du[i] = dact[i] * gelu_tanh(g[i]). */
int32_t hsf_gemma_geglu_bwd(const float* dact, const float* g, const float* u, float* dg, float* du, int64_t n);
/* In-place soft-capping: x[i] = cap * tanh(x[i] / cap). */
int32_t hsf_gemma_softcap_fwd(float* x, int64_t n, float cap);
/* Backward of soft-capping: dx[i] = dy[i] * (1 - tanh(pre_cap[i] / cap)^2). */
int32_t hsf_gemma_softcap_bwd(const float* pre_cap, const float* dy, float* dx, int64_t n, float cap);
/* Causal GQA attention with optional sliding window (<= 0 = full causal), optional logit soft-capping
 * (<= 0 = disabled), and arbitrary head_dim <= 512 (register-resident warp-level online softmax). */
int32_t hsf_gemma_attn_fwd(
    const float* q, const float* k, const float* v, float* out, float* lse_out,
    int32_t n_q, int32_t total_kv, int32_t start_pos, int32_t n_heads, int32_t n_kv_heads, int32_t head_dim,
    float scale, int32_t sliding_window, float softcap);
/* Exact backward pass for hsf_gemma_attn_fwd. `dq` overwritten; `dk`/`dv` accumulated via atomicAdd (caller zeros). */
int32_t hsf_gemma_attn_bwd(
    const float* q, const float* k, const float* v, const float* out, const float* lse, const float* dout,
    float* dq, float* dk, float* dv,
    int32_t n_q, int32_t total_kv, int32_t start_pos, int32_t n_heads, int32_t n_kv_heads, int32_t head_dim,
    float scale, int32_t sliding_window, float softcap);
/* Fused RMSNorm + residual add + optional post-scale:
 * residual[r, d] = (residual[r, d] + rmsnorm(x[r], w)[d]) * post_scale (w may be NULL for unit norm). */
int32_t hsf_gemma_rmsnorm_add_fwd(
    const float* x, const float* w, float* residual, int32_t rows, int32_t dim, float eps, float post_scale);
/* GPU-resident Gemma 4 MoE router: softmax(logits[t, 0..E]) -> top_k (tie-break lower id) ->
 * renormalize top_k probs -> multiply by per_expert_scale[eid] (NULL -> 1.0). Zero D2H sync. */
int32_t hsf_gemma_route_fwd(
    const float* logits, const float* per_expert_scale, int32_t* topk_idx, float* topk_weights,
    int32_t tokens, int32_t n_experts, int32_t top_k);
/* Graph-capturable KV scatter: writes k_src/v_src [row_elems] into k_cache/v_cache at row *d_pos. */
int32_t hsf_gemma_kv_scatter_pos(
    const float* k_src, const float* v_src, float* k_cache, float* v_cache, const int32_t* d_pos, int32_t row_elems);
/* Graph-capturable single-token FlashDecoding reading position *d_pos on device (kv_end = *d_pos + 1). */
int32_t hsf_gemma_attn_decode_pos(
    const float* q, const float* k_cache, const float* v_cache, float* out, const int32_t* d_pos,
    int32_t n_heads, int32_t n_kv_heads, int32_t head_dim, float scale, int32_t sliding_window, float softcap);

/* ---- DeepSeek-V3/V4 / Kimi / GLM graph-capturable device-position decode kernels ---- */
/* Single-token interleaved RoPE split reading *d_pos on device + fused cs_scale multiply. */
int32_t hsf_ds_rope_interleaved_split_pos(
    const float* src, const float* inv_freq, float* nope_out, float* rope_out,
    int32_t n_heads, int32_t nope_dim, int32_t rope_dim, const int32_t* d_pos, float cs_scale);
/* Single-token fused MLA KV scatter at row *d_pos: splits kvb_src [n_heads, nope+v_dim] into
 * kn_cache[*d_pos] / v_cache[*d_pos] and copies k_pe_src [rope_dim] into kp_cache[*d_pos]. */
int32_t hsf_ds_mla_kv_scatter_pos(
    const float* kvb_src, const float* k_pe_src, float* kn_cache, float* kp_cache, float* v_cache,
    const int32_t* d_pos, int32_t n_heads, int32_t nope_dim, int32_t rope_dim, int32_t v_dim);
/* Graph-capturable single-token MLA/CSA FlashDecoding reading *d_pos on device (kv_end = *d_pos + 1). */
int32_t hsf_ds_mla_attn_decode_pos(
    const float* q_nope, const float* q_rope, const float* k_nope, const float* k_pe, const float* v,
    float* out, const int32_t* d_pos, int32_t n_heads, int32_t n_kv_heads,
    int32_t nope_dim, int32_t rope_dim, int32_t v_dim, float scale);

/* ---- FP8 E4M3FN KV-cache scatter & FlashDecoding kernels ---- */
/* Graph-capturable FP8 E4M3FN KV scatter: quantizes k_src/v_src [row_elems] -> uint8_t E4M3FN at row *d_pos. */
int32_t hsf_kv_f32_to_fp8_scatter_pos(
    const float* k_src, const float* v_src, uint8_t* k_fp8_cache, uint8_t* v_fp8_cache,
    const int32_t* d_pos, int32_t row_elems);
/* Graph-capturable single-token Gemma FlashDecoding over FP8 E4M3FN KV cache reading *d_pos on device. */
int32_t hsf_gemma_attn_decode_pos_fp8(
    const float* q, const uint8_t* k_fp8_cache, const uint8_t* v_fp8_cache, float* out, const int32_t* d_pos,
    int32_t n_heads, int32_t n_kv_heads, int32_t head_dim, float scale, int32_t sliding_window, float softcap);

#ifdef __cplusplus
}
#endif
