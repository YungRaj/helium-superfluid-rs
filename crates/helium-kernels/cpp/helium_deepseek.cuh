// Native CUDA kernels for DeepSeek-V3 (MLA) and DeepSeek-V4 (mHC Sinkhorn-Knopp,
// sqrtsoftplus + tid2eid hash-routing MoE, CSA + Lightning Indexer sparse causal attention).
#pragma once
#include "helium_gpu_compat.h"
#include <math.h>
#include <stdint.h>

namespace helium_ds {

constexpr int DS_MAX_HC_MULT = 16;
constexpr int DS_MAX_TOPK = 64;

__device__ __forceinline__ float ds_sigmoid(float x) {
    if (x >= 0.0f) {
        return 1.0f / (1.0f + expf(-x));
    }
    const float e = expf(x);
    return e / (1.0f + e);
}

__device__ __forceinline__ float ds_sqrtsoftplus(float x) {
    float sp;
    if (x > 20.0f) {
        sp = x;
    } else if (x < -20.0f) {
        sp = expf(x);
    } else {
        sp = log1pf(expf(x));
    }
    return sqrtf(sp > 0.0f ? sp : 0.0f);
}

// ------------------------------------------------------------------ 1. Sinkhorn-Knopp mHC ----
// One block per token (grid = seq, block = 256).
__global__ void ds_sinkhorn_mhc_fwd_kernel(
    const float* __restrict__ streams,
    const float* __restrict__ proj,
    const float* __restrict__ base,
    float scale_pre,
    float scale_post,
    float scale_res,
    const float* __restrict__ sublayer_out,
    float* __restrict__ sub_in_out,
    float* __restrict__ streams_out,
    float* __restrict__ h_pre_out,
    float* __restrict__ h_post_inout,
    float* __restrict__ h_res_inout,
    int seq,
    int m,
    int hidden,
    int sinkhorn_iters,
    float eps) {
    const int t = static_cast<int>(blockIdx.x);
    if (t >= seq) return;
    const int tid = static_cast<int>(threadIdx.x);

    __shared__ float s_h_pre[DS_MAX_HC_MULT];
    __shared__ float s_h_post[DS_MAX_HC_MULT];
    __shared__ float s_h_res[DS_MAX_HC_MULT * DS_MAX_HC_MULT];

    if (proj != nullptr) {
        if (tid == 0) {
            const int pdim = 2 * m + m * m;
            const float* pr = proj + static_cast<int64_t>(t) * pdim;
            for (int i = 0; i < m; ++i) {
                const float raw_pre = base[i] + scale_pre * pr[i];
                const float hp = ds_sigmoid(raw_pre);
                s_h_pre[i] = hp;
                if (h_pre_out != nullptr) {
                    h_pre_out[static_cast<int64_t>(t) * m + i] = hp;
                }
                const float raw_post = base[m + i] + scale_post * pr[m + i];
                const float hpo = 2.0f * ds_sigmoid(raw_post);
                s_h_post[i] = hpo;
                if (h_post_inout != nullptr) {
                    h_post_inout[static_cast<int64_t>(t) * m + i] = hpo;
                }
            }
            float max_v = -INFINITY;
            for (int k = 0; k < m * m; ++k) {
                const float r = base[2 * m + k] + scale_res * pr[2 * m + k];
                s_h_res[k] = r;
                if (r > max_v) max_v = r;
            }
            for (int k = 0; k < m * m; ++k) {
                s_h_res[k] = expf(s_h_res[k] - max_v);
            }
            for (int it = 0; it < sinkhorn_iters; ++it) {
                // Row normalize
                for (int i = 0; i < m; ++i) {
                    float sum = 0.0f;
                    for (int j = 0; j < m; ++j) sum += s_h_res[i * m + j];
                    const float inv = 1.0f / (sum + eps);
                    for (int j = 0; j < m; ++j) s_h_res[i * m + j] *= inv;
                }
                // Column normalize
                for (int j = 0; j < m; ++j) {
                    float sum = 0.0f;
                    for (int i = 0; i < m; ++i) sum += s_h_res[i * m + j];
                    const float inv = 1.0f / (sum + eps);
                    for (int i = 0; i < m; ++i) s_h_res[i * m + j] *= inv;
                }
            }
            if (h_res_inout != nullptr) {
                float* dst = h_res_inout + static_cast<int64_t>(t) * m * m;
                for (int k = 0; k < m * m; ++k) dst[k] = s_h_res[k];
            }
        }
    } else {
        if (tid < m && h_post_inout != nullptr) {
            s_h_post[tid] = h_post_inout[static_cast<int64_t>(t) * m + tid];
        }
        if (tid < m * m && h_res_inout != nullptr) {
            s_h_res[tid] = h_res_inout[static_cast<int64_t>(t) * m * m + tid];
        }
    }
    __syncthreads();

    const int64_t token_stream_base = static_cast<int64_t>(t) * m * hidden;

    if (sub_in_out != nullptr && proj != nullptr) {
        float* dst_in = sub_in_out + static_cast<int64_t>(t) * hidden;
        for (int d = tid; d < hidden; d += static_cast<int>(blockDim.x)) {
            float acc = 0.0f;
            for (int s = 0; s < m; ++s) {
                acc += s_h_pre[s] * streams[token_stream_base + static_cast<int64_t>(s) * hidden + d];
            }
            dst_in[d] = acc;
        }
    }

    if (streams_out != nullptr && sublayer_out != nullptr) {
        const float* y_row = sublayer_out + static_cast<int64_t>(t) * hidden;
        for (int d = tid; d < hidden; d += static_cast<int>(blockDim.x)) {
            const float yv = y_row[d];
            for (int i = 0; i < m; ++i) {
                float acc = s_h_post[i] * yv;
                for (int j = 0; j < m; ++j) {
                    acc += s_h_res[i * m + j] * streams[token_stream_base + static_cast<int64_t>(j) * hidden + d];
                }
                streams_out[token_stream_base + static_cast<int64_t>(i) * hidden + d] = acc;
            }
        }
    }
}

// ------------------------------------------------------------------ 2. sqrtsoftplus Routing ----
// One block per token (grid = tokens, block = 256), dynamic shared mem = 2 * n_experts * sizeof(float).
__global__ void ds_route_sqrtsoftplus_kernel(
    const float* __restrict__ logits,
    const float* __restrict__ bias,
    float* __restrict__ scores_out,
    int32_t* __restrict__ topk_idx,
    float* __restrict__ topk_weights,
    int tokens,
    int n_experts,
    int top_k,
    int norm_topk_prob,
    float routed_scaling_factor) {
    const int t = static_cast<int>(blockIdx.x);
    if (t >= tokens) return;
    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int nwarps = static_cast<int>(blockDim.x) >> 5;

    extern __shared__ float smem[];
    float* s_scores = smem;
    float* s_biased = smem + n_experts;

    __shared__ float s_wval[8];
    __shared__ int32_t s_widx[8];
    __shared__ int32_t s_sel_idx[DS_MAX_TOPK];
    __shared__ float s_sel_w[DS_MAX_TOPK];

    const float* lr = logits + static_cast<int64_t>(t) * n_experts;
    float* sr_out = scores_out != nullptr ? (scores_out + static_cast<int64_t>(t) * n_experts) : nullptr;

    for (int e = tid; e < n_experts; e += static_cast<int>(blockDim.x)) {
        const float sc = ds_sqrtsoftplus(lr[e]);
        s_scores[e] = sc;
        s_biased[e] = sc + (bias != nullptr ? bias[e] : 0.0f);
        if (sr_out != nullptr) sr_out[e] = sc;
    }
    __syncthreads();

    for (int j = 0; j < top_k; ++j) {
        float best_v = -INFINITY;
        int32_t best_i = n_experts;
        for (int e = tid; e < n_experts; e += static_cast<int>(blockDim.x)) {
            const float v = s_biased[e];
            if (v > best_v || (v == best_v && e < best_i)) {
                best_v = v;
                best_i = e;
            }
        }
        // Warp reduction
        for (int off = 16; off > 0; off >>= 1) {
            const float ov = __shfl_down_sync(0xffffffffu, best_v, off);
            const int32_t oi = __shfl_down_sync(0xffffffffu, best_i, off);
            if (ov > best_v || (ov == best_v && oi < best_i)) {
                best_v = ov;
                best_i = oi;
            }
        }
        if (lane == 0) {
            s_wval[warp] = best_v;
            s_widx[warp] = best_i;
        }
        __syncthreads();

        if (tid == 0) {
            float gv = -INFINITY;
            int32_t gi = 0;
            for (int w = 0; w < nwarps; ++w) {
                const float v = s_wval[w];
                const int32_t idx = s_widx[w];
                if (idx < n_experts && (v > gv || (v == gv && idx < gi))) {
                    gv = v;
                    gi = idx;
                }
            }
            s_sel_idx[j] = gi;
            s_sel_w[j] = s_scores[gi];
            s_biased[gi] = -INFINITY;
        }
        __syncthreads();
    }

    if (tid == 0) {
        if (norm_topk_prob != 0 && top_k > 1) {
            float sum = 0.0f;
            for (int j = 0; j < top_k; ++j) sum += s_sel_w[j];
            const float inv = routed_scaling_factor / (sum + 1e-20f);
            for (int j = 0; j < top_k; ++j) s_sel_w[j] *= inv;
        } else {
            for (int j = 0; j < top_k; ++j) s_sel_w[j] *= routed_scaling_factor;
        }
        int32_t* idx_dst = topk_idx + static_cast<int64_t>(t) * top_k;
        float* w_dst = topk_weights + static_cast<int64_t>(t) * top_k;
        for (int j = 0; j < top_k; ++j) {
            idx_dst[j] = s_sel_idx[j];
            w_dst[j] = s_sel_w[j];
        }
    }
}

// ------------------------------------------------------------------ 3. Hash Routing (tid2eid) ----
// One block per token (grid = tokens, block = 256).
__global__ void ds_route_hash_kernel(
    const float* __restrict__ logits,
    const int32_t* __restrict__ token_ids,
    const int64_t* __restrict__ tid2eid,
    float* __restrict__ scores_out,
    int32_t* __restrict__ topk_idx,
    float* __restrict__ topk_weights,
    int tokens,
    int vocab_size,
    int n_experts,
    int top_k,
    int norm_topk_prob,
    float routed_scaling_factor) {
    const int t = static_cast<int>(blockIdx.x);
    if (t >= tokens) return;
    const int tid = static_cast<int>(threadIdx.x);

    const float* lr = logits + static_cast<int64_t>(t) * n_experts;
    if (scores_out != nullptr) {
        float* sr_out = scores_out + static_cast<int64_t>(t) * n_experts;
        for (int e = tid; e < n_experts; e += static_cast<int>(blockDim.x)) {
            sr_out[e] = ds_sqrtsoftplus(lr[e]);
        }
    }

    if (tid == 0) {
        int32_t tok = token_ids[t];
        if (tok < 0 || tok >= vocab_size) tok = 0;
        const int64_t* row = tid2eid + static_cast<int64_t>(tok) * top_k;
        float w_buf[DS_MAX_TOPK];
        int32_t* idx_dst = topk_idx + static_cast<int64_t>(t) * top_k;
        float* w_dst = topk_weights + static_cast<int64_t>(t) * top_k;

        for (int j = 0; j < top_k; ++j) {
            const int64_t raw = row[j];
            const int64_t rem = ((raw % n_experts) + n_experts) % n_experts;
            const int32_t eid = static_cast<int32_t>(rem);
            idx_dst[j] = eid;
            w_buf[j] = ds_sqrtsoftplus(lr[eid]);
        }
        if (norm_topk_prob != 0 && top_k > 1) {
            float sum = 0.0f;
            for (int j = 0; j < top_k; ++j) sum += w_buf[j];
            const float inv = routed_scaling_factor / (sum + 1e-20f);
            for (int j = 0; j < top_k; ++j) w_dst[j] = w_buf[j] * inv;
        } else {
            for (int j = 0; j < top_k; ++j) w_dst[j] = w_buf[j] * routed_scaling_factor;
        }
    }
}

// ------------------------------------------------------------------ 4. MLA / CSA Causal Attention ----
// Grid: dim3(n_q, n_heads), Block: 128 threads, dynamic shared mem: v_dim * sizeof(float).
__global__ void ds_csa_attn_fwd_kernel(
    const float* __restrict__ q_nope,
    const float* __restrict__ q_rope,
    const float* __restrict__ k_nope,
    const float* __restrict__ k_pe,
    const float* __restrict__ v,
    const int32_t* __restrict__ sparse_idx,
    const int32_t* __restrict__ sparse_len,
    float* __restrict__ out,
    float* __restrict__ lse_out,
    int n_q,
    int total_kv,
    int start_pos,
    int n_heads,
    int n_kv_heads,
    int nope_dim,
    int rope_dim,
    int v_dim,
    int index_topk,
    float scale) {
    const int t = static_cast<int>(blockIdx.x);
    const int head = static_cast<int>(blockIdx.y);
    if (t >= n_q || head >= n_heads) return;

    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;
    constexpr int NWARPS = 4;

    const int kv_head = head / (n_heads / n_kv_heads);
    const int causal_len = min(start_pos + t + 1, total_kv);
    int n_keys = causal_len;
    if (sparse_idx != nullptr) {
        if (sparse_len != nullptr) {
            n_keys = min(sparse_len[t], index_topk);
        } else {
            n_keys = min(index_topk, causal_len);
        }
    }

    const int qn_stride = (nope_dim + 3) & ~3;
    const int qr_stride = (rope_dim + 3) & ~3;
    const int v_stride = (v_dim + 3) & ~3;
    extern __shared__ float smem[];
    float* s_qn = smem;
    float* s_qr = s_qn + qn_stride;
    float* s_wout = s_qr + qr_stride;  // [NWARPS, v_stride]
    __shared__ float s_wm[NWARPS];
    __shared__ float s_wl[NWARPS];

    const float* qn = q_nope + (static_cast<int64_t>(t) * n_heads + head) * nope_dim;
    const float* qr = (rope_dim > 0 && q_rope != nullptr)
        ? (q_rope + (static_cast<int64_t>(t) * n_heads + head) * rope_dim)
        : nullptr;

    for (int d = tid; d < nope_dim; d += static_cast<int>(blockDim.x)) {
        s_qn[d] = qn[d];
    }
    if (qr != nullptr) {
        for (int d = tid; d < rope_dim; d += static_cast<int>(blockDim.x)) {
            s_qr[d] = qr[d];
        }
    }
    float* w_out = s_wout + static_cast<size_t>(warp) * v_stride;
    for (int d = lane; d < v_dim; d += 32) {
        w_out[d] = 0.0f;
    }
    __syncthreads();

    float m_w = -INFINITY;
    float l_w = 0.0f;

    const bool vec_nope = ((nope_dim & 3) == 0);
    const bool vec_rope = ((rope_dim & 3) == 0);
    const bool vec_v = ((v_dim & 3) == 0);
    const int nope4 = nope_dim >> 2;
    const int rope4 = rope_dim >> 2;
    const int v4 = v_dim >> 2;

    // Each warp independently processes strided KV positions with zero __syncthreads() in loop.
    for (int idx = warp; idx < n_keys; idx += NWARPS) {
        const int32_t s = (sparse_idx != nullptr)
            ? sparse_idx[static_cast<int64_t>(t) * index_topk + idx]
            : idx;
        if (s < 0 || s >= total_kv) continue;

        const float* kn = k_nope + (static_cast<int64_t>(s) * n_kv_heads + kv_head) * nope_dim;
        const float* kp = (rope_dim > 0 && k_pe != nullptr)
            ? (k_pe + static_cast<int64_t>(s) * rope_dim)
            : nullptr;

        float dot = 0.0f;
        if (vec_nope && ((reinterpret_cast<uintptr_t>(kn) & 15u) == 0u)) {
            const float4* qn4 = reinterpret_cast<const float4*>(s_qn);
            const float4* kn4 = reinterpret_cast<const float4*>(kn);
            for (int d = lane; d < nope4; d += 32) {
                const float4 qv = qn4[d];
                const float4 kv = __ldg(&kn4[d]);
                dot = fmaf(qv.x, kv.x, dot);
                dot = fmaf(qv.y, kv.y, dot);
                dot = fmaf(qv.z, kv.z, dot);
                dot = fmaf(qv.w, kv.w, dot);
            }
        } else {
            for (int d = lane; d < nope_dim; d += 32) {
                dot = fmaf(s_qn[d], __ldg(&kn[d]), dot);
            }
        }
        if (qr != nullptr && kp != nullptr) {
            if (vec_rope && ((reinterpret_cast<uintptr_t>(kp) & 15u) == 0u)) {
                const float4* qr4 = reinterpret_cast<const float4*>(s_qr);
                const float4* kp4 = reinterpret_cast<const float4*>(kp);
                for (int d = lane; d < rope4; d += 32) {
                    const float4 qv = qr4[d];
                    const float4 kv = __ldg(&kp4[d]);
                    dot = fmaf(qv.x, kv.x, dot);
                    dot = fmaf(qv.y, kv.y, dot);
                    dot = fmaf(qv.z, kv.z, dot);
                    dot = fmaf(qv.w, kv.w, dot);
                }
            } else {
                for (int d = lane; d < rope_dim; d += 32) {
                    dot = fmaf(s_qr[d], __ldg(&kp[d]), dot);
                }
            }
        }
        for (int off = 16; off > 0; off >>= 1) {
            dot += __shfl_xor_sync(0xffffffffu, dot, off);
        }

        const float sc = dot * scale;
        const float m_new = fmaxf(m_w, sc);
        const float alpha = (m_w == -INFINITY) ? 0.0f : expf(m_w - m_new);
        const float p = expf(sc - m_new);
        l_w = l_w * alpha + p;
        m_w = m_new;

        const float* vs = v + (static_cast<int64_t>(s) * n_kv_heads + kv_head) * v_dim;
        if (vec_v && ((reinterpret_cast<uintptr_t>(vs) & 15u) == 0u)) {
            float4* wo4 = reinterpret_cast<float4*>(w_out);
            const float4* vs4 = reinterpret_cast<const float4*>(vs);
            for (int d = lane; d < v4; d += 32) {
                const float4 ov = wo4[d];
                const float4 vv = __ldg(&vs4[d]);
                wo4[d] = make_float4(
                    fmaf(ov.x, alpha, p * vv.x),
                    fmaf(ov.y, alpha, p * vv.y),
                    fmaf(ov.z, alpha, p * vv.z),
                    fmaf(ov.w, alpha, p * vv.w));
            }
        } else {
            for (int d = lane; d < v_dim; d += 32) {
                w_out[d] = fmaf(w_out[d], alpha, p * __ldg(&vs[d]));
            }
        }
    }

    if (lane == 0) {
        s_wm[warp] = m_w;
        s_wl[warp] = l_w;
    }
    __syncthreads();

    float m_all = -INFINITY;
    #pragma unroll
    for (int w = 0; w < NWARPS; ++w) {
        if (s_wl[w] > 0.0f) m_all = fmaxf(m_all, s_wm[w]);
    }
    float ws[NWARPS];
    float l_all = 0.0f;
    #pragma unroll
    for (int w = 0; w < NWARPS; ++w) {
        ws[w] = (s_wl[w] > 0.0f) ? expf(s_wm[w] - m_all) : 0.0f;
        l_all += s_wl[w] * ws[w];
    }

    const float inv_l = (l_all > 0.0f) ? (1.0f / l_all) : 0.0f;
    float* o_dst = out + (static_cast<int64_t>(t) * n_heads + head) * v_dim;
    for (int d = tid; d < v_dim; d += static_cast<int>(blockDim.x)) {
        float acc = 0.0f;
        #pragma unroll
        for (int w = 0; w < NWARPS; ++w) {
            acc = fmaf(ws[w], s_wout[static_cast<size_t>(w) * v_stride + d], acc);
        }
        o_dst[d] = acc * inv_l;
    }
    if (lse_out != nullptr && tid == 0) {
        lse_out[static_cast<int64_t>(t) * n_heads + head] = (l_all > 0.0f) ? (m_all + logf(l_all)) : -INFINITY;
    }
}

__device__ __forceinline__ float ds_block_reduce_sum(float val, float* s_warp) {
    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int nwarps = static_cast<int>(blockDim.x) >> 5;
    for (int off = 16; off > 0; off >>= 1) {
        val += __shfl_down_sync(0xffffffffu, val, off);
    }
    if (lane == 0) s_warp[warp] = val;
    __syncthreads();
    float out = 0.0f;
    if (tid == 0) {
        for (int w = 0; w < nwarps; ++w) out += s_warp[w];
    }
    return out;
}

// ------------------------------------------------------------------ 5. Sinkhorn-Knopp mHC Backward ----
// One block per token (grid = seq, block = 256).
// Dynamic shared mem: 2 * sinkhorn_iters * m * sizeof(float) when computing parameter grads, else 0.
__global__ void ds_sinkhorn_mhc_bwd_kernel(
    const float* __restrict__ streams,
    const float* __restrict__ proj,
    const float* __restrict__ base,
    const float* __restrict__ norm_x,
    float scale_pre,
    float scale_post,
    float scale_res,
    const float* __restrict__ sublayer_out,
    const float* __restrict__ dstreams_out,
    const float* __restrict__ dsub_in,
    const float* __restrict__ h_pre_in,
    const float* __restrict__ h_post_in,
    const float* __restrict__ h_res_in,
    float* __restrict__ dx_streams,
    float* __restrict__ dsub_out,
    float* __restrict__ dproj_out,
    float* __restrict__ dbase,
    float* __restrict__ dfn,
    float* __restrict__ dscale,
    int seq,
    int m,
    int hidden,
    int sinkhorn_iters,
    float eps) {
    const int t = static_cast<int>(blockIdx.x);
    if (t >= seq) return;
    const int tid = static_cast<int>(threadIdx.x);
    const int pdim = 2 * m + m * m;
    const bool need_param_grads =
        (proj != nullptr) && (dproj_out != nullptr || dbase != nullptr || dfn != nullptr || dscale != nullptr);

    extern __shared__ float smem[];
    float* s_R = smem;
    float* s_C = smem + sinkhorn_iters * m;

    __shared__ float s_h_pre[DS_MAX_HC_MULT];
    __shared__ float s_h_post[DS_MAX_HC_MULT];
    __shared__ float s_h_res[DS_MAX_HC_MULT * DS_MAX_HC_MULT];
    __shared__ float s_dh_pre[DS_MAX_HC_MULT];
    __shared__ float s_dh_post[DS_MAX_HC_MULT];
    __shared__ float s_dh_res[DS_MAX_HC_MULT * DS_MAX_HC_MULT];
    __shared__ float s_dr[2 * DS_MAX_HC_MULT + DS_MAX_HC_MULT * DS_MAX_HC_MULT];
    __shared__ float s_warp[8];
    __shared__ int s_argmax;

    if (proj != nullptr) {
        if (tid == 0) {
            const float* pr = proj + static_cast<int64_t>(t) * pdim;
            for (int i = 0; i < m; ++i) {
                s_h_pre[i] = ds_sigmoid(base[i] + scale_pre * pr[i]);
                s_h_post[i] = 2.0f * ds_sigmoid(base[m + i] + scale_post * pr[m + i]);
            }
            float max_v = -INFINITY;
            int argmax = 0;
            for (int k = 0; k < m * m; ++k) {
                const float r = base[2 * m + k] + scale_res * pr[2 * m + k];
                s_h_res[k] = r;
                if (r > max_v) {
                    max_v = r;
                    argmax = k;
                }
            }
            s_argmax = argmax;
            for (int k = 0; k < m * m; ++k) {
                s_h_res[k] = expf(s_h_res[k] - max_v);
            }
            for (int it = 0; it < sinkhorn_iters; ++it) {
                for (int i = 0; i < m; ++i) {
                    float sum = 0.0f;
                    for (int j = 0; j < m; ++j) sum += s_h_res[i * m + j];
                    const float rsum = sum + eps;
                    if (need_param_grads) s_R[it * m + i] = rsum;
                    const float inv = 1.0f / rsum;
                    for (int j = 0; j < m; ++j) s_h_res[i * m + j] *= inv;
                }
                for (int j = 0; j < m; ++j) {
                    float sum = 0.0f;
                    for (int i = 0; i < m; ++i) sum += s_h_res[i * m + j];
                    const float csum = sum + eps;
                    if (need_param_grads) s_C[it * m + j] = csum;
                    const float inv = 1.0f / csum;
                    for (int i = 0; i < m; ++i) s_h_res[i * m + j] *= inv;
                }
            }
        }
    } else {
        if (tid < m) {
            s_h_pre[tid] = (h_pre_in != nullptr) ? h_pre_in[static_cast<int64_t>(t) * m + tid] : 0.0f;
            s_h_post[tid] = (h_post_in != nullptr) ? h_post_in[static_cast<int64_t>(t) * m + tid] : 0.0f;
        }
        if (tid < m * m) {
            s_h_res[tid] = (h_res_in != nullptr) ? h_res_in[static_cast<int64_t>(t) * m * m + tid] : 0.0f;
        }
    }
    __syncthreads();

    const int64_t token_stream_base = static_cast<int64_t>(t) * m * hidden;

    if (dsub_out != nullptr && dstreams_out != nullptr) {
        float* dst = dsub_out + static_cast<int64_t>(t) * hidden;
        for (int d = tid; d < hidden; d += static_cast<int>(blockDim.x)) {
            float acc = 0.0f;
            for (int i = 0; i < m; ++i) {
                acc += s_h_post[i] * dstreams_out[token_stream_base + static_cast<int64_t>(i) * hidden + d];
            }
            dst[d] = acc;
        }
    }

    if (dx_streams != nullptr) {
        const float* dsi = (dsub_in != nullptr) ? (dsub_in + static_cast<int64_t>(t) * hidden) : nullptr;
        for (int d = tid; d < hidden; d += static_cast<int>(blockDim.x)) {
            const float dsi_d = (dsi != nullptr) ? dsi[d] : 0.0f;
            for (int j = 0; j < m; ++j) {
                float acc = (dsi != nullptr) ? (s_h_pre[j] * dsi_d) : 0.0f;
                if (dstreams_out != nullptr) {
                    for (int i = 0; i < m; ++i) {
                        acc += s_h_res[i * m + j] *
                               dstreams_out[token_stream_base + static_cast<int64_t>(i) * hidden + d];
                    }
                }
                dx_streams[token_stream_base + static_cast<int64_t>(j) * hidden + d] = acc;
            }
        }
    }

    if (!need_param_grads) return;

    // Reduce dH_pre, dH_post, dH_res across hidden.
    for (int j = 0; j < m; ++j) {
        float acc = 0.0f;
        if (dsub_in != nullptr && streams != nullptr) {
            const float* dsi = dsub_in + static_cast<int64_t>(t) * hidden;
            const float* xj = streams + token_stream_base + static_cast<int64_t>(j) * hidden;
            for (int d = tid; d < hidden; d += static_cast<int>(blockDim.x)) {
                acc += dsi[d] * xj[d];
            }
        }
        const float sum = ds_block_reduce_sum(acc, s_warp);
        if (tid == 0) s_dh_pre[j] = sum;
        __syncthreads();
    }

    for (int i = 0; i < m; ++i) {
        float acc = 0.0f;
        if (dstreams_out != nullptr && sublayer_out != nullptr) {
            const float* doi = dstreams_out + token_stream_base + static_cast<int64_t>(i) * hidden;
            const float* yrow = sublayer_out + static_cast<int64_t>(t) * hidden;
            for (int d = tid; d < hidden; d += static_cast<int>(blockDim.x)) {
                acc += doi[d] * yrow[d];
            }
        }
        const float sum = ds_block_reduce_sum(acc, s_warp);
        if (tid == 0) s_dh_post[i] = sum;
        __syncthreads();
    }

    for (int i = 0; i < m; ++i) {
        for (int j = 0; j < m; ++j) {
            float acc = 0.0f;
            if (dstreams_out != nullptr && streams != nullptr) {
                const float* doi = dstreams_out + token_stream_base + static_cast<int64_t>(i) * hidden;
                const float* xj = streams + token_stream_base + static_cast<int64_t>(j) * hidden;
                for (int d = tid; d < hidden; d += static_cast<int>(blockDim.x)) {
                    acc += doi[d] * xj[d];
                }
            }
            const float sum = ds_block_reduce_sum(acc, s_warp);
            if (tid == 0) s_dh_res[i * m + j] = sum;
            __syncthreads();
        }
    }

    if (tid == 0) {
        for (int i = 0; i < m; ++i) {
            s_dr[i] = s_dh_pre[i] * s_h_pre[i] * (1.0f - s_h_pre[i]);
            s_dr[m + i] = s_dh_post[i] * s_h_post[i] * (1.0f - 0.5f * s_h_post[i]);
        }

        // Exact backward through sinkhorn_iters Sinkhorn-Knopp iterations.
        for (int it = sinkhorn_iters - 1; it >= 0; --it) {
            // Backward through column normalization and invert to recover B^{(it)}.
            for (int j = 0; j < m; ++j) {
                float dot = 0.0f;
                for (int i = 0; i < m; ++i) {
                    dot += s_h_res[i * m + j] * s_dh_res[i * m + j];
                }
                const float cj = s_C[it * m + j];
                const float inv_c = 1.0f / cj;
                for (int i = 0; i < m; ++i) {
                    s_dh_res[i * m + j] = (s_dh_res[i * m + j] - dot) * inv_c;
                    s_h_res[i * m + j] *= cj;
                }
            }
            // Backward through row normalization and invert to recover A^{(it)}.
            for (int i = 0; i < m; ++i) {
                float dot = 0.0f;
                for (int j = 0; j < m; ++j) {
                    dot += s_h_res[i * m + j] * s_dh_res[i * m + j];
                }
                const float ri = s_R[it * m + i];
                const float inv_r = 1.0f / ri;
                for (int j = 0; j < m; ++j) {
                    s_dh_res[i * m + j] = (s_dh_res[i * m + j] - dot) * inv_r;
                    s_h_res[i * m + j] *= ri;
                }
            }
        }

        float sum_ad = 0.0f;
        for (int k = 0; k < m * m; ++k) {
            const float ad = s_h_res[k] * s_dh_res[k];
            s_dr[2 * m + k] = ad;
            sum_ad += ad;
        }
        s_dr[2 * m + s_argmax] -= sum_ad;

        const float* pr = proj + static_cast<int64_t>(t) * pdim;
        float ds0 = 0.0f;
        float ds1 = 0.0f;
        float ds2 = 0.0f;
        for (int k = 0; k < pdim; ++k) {
            const float drk = s_dr[k];
            const float sc = (k < m) ? scale_pre : ((k < 2 * m) ? scale_post : scale_res);
            if (dproj_out != nullptr) {
                dproj_out[static_cast<int64_t>(t) * pdim + k] = sc * drk;
            }
            if (dbase != nullptr) {
                atomicAdd(&dbase[k], drk);
            }
            if (k < m) {
                ds0 += drk * pr[k];
            } else if (k < 2 * m) {
                ds1 += drk * pr[k];
            } else {
                ds2 += drk * pr[k];
            }
        }
        if (dscale != nullptr) {
            atomicAdd(&dscale[0], ds0);
            atomicAdd(&dscale[1], ds1);
            atomicAdd(&dscale[2], ds2);
        }
    }
    __syncthreads();

    if (dfn != nullptr && norm_x != nullptr) {
        const float* nx = norm_x + static_cast<int64_t>(t) * hidden;
        for (int k = 0; k < pdim; ++k) {
            const float sc = (k < m) ? scale_pre : ((k < 2 * m) ? scale_post : scale_res);
            const float dpk = sc * s_dr[k];
            float* dfn_row = dfn + static_cast<int64_t>(k) * hidden;
            for (int d = tid; d < hidden; d += static_cast<int>(blockDim.x)) {
                atomicAdd(&dfn_row[d], dpk * nx[d]);
            }
        }
    }
}

// ------------------------------------------------------------------ 6. MLA / CSA Causal Attention Backward ----
// Grid: dim3(n_q, n_heads), Block: 128 threads, dynamic shared mem: (nope_dim + rope_dim) * sizeof(float).
__global__ void ds_csa_attn_bwd_kernel(
    const float* __restrict__ q_nope,
    const float* __restrict__ q_rope,
    const float* __restrict__ k_nope,
    const float* __restrict__ k_pe,
    const float* __restrict__ v,
    const float* __restrict__ out,
    const float* __restrict__ lse,
    const float* __restrict__ dout,
    const int32_t* __restrict__ sparse_idx,
    const int32_t* __restrict__ sparse_len,
    float* __restrict__ dq_nope,
    float* __restrict__ dq_rope,
    float* dk_nope,
    float* dk_pe,
    float* dv,
    int n_q,
    int total_kv,
    int start_pos,
    int n_heads,
    int n_kv_heads,
    int nope_dim,
    int rope_dim,
    int v_dim,
    int index_topk,
    float scale) {
    const int t = static_cast<int>(blockIdx.x);
    const int head = static_cast<int>(blockIdx.y);
    if (t >= n_q || head >= n_heads) return;

    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;
    constexpr int NWARPS = 4;

    const int kv_head = head / (n_heads / n_kv_heads);
    const int causal_len = min(start_pos + t + 1, total_kv);
    int n_keys = causal_len;
    if (sparse_idx != nullptr) {
        if (sparse_len != nullptr) {
            n_keys = min(sparse_len[t], index_topk);
        } else {
            n_keys = min(index_topk, causal_len);
        }
    }

    const int qn_stride = (nope_dim + 3) & ~3;
    const int qr_stride = (rope_dim + 3) & ~3;
    const int v_stride = (v_dim + 3) & ~3;
    extern __shared__ float smem[];
    float* s_qn = smem;
    float* s_qr = s_qn + qn_stride;
    float* s_do = s_qr + qr_stride;
    float* s_wdq_nope = s_do + v_stride;                          // [NWARPS, qn_stride]
    float* s_wdq_rope = s_wdq_nope + static_cast<size_t>(NWARPS) * qn_stride;  // [NWARPS, qr_stride]
    __shared__ float s_warp[NWARPS];
    __shared__ float s_wm[NWARPS];
    __shared__ float s_wl[NWARPS];
    __shared__ float s_dsum;
    __shared__ float s_lse;

    const float* qn = q_nope + (static_cast<int64_t>(t) * n_heads + head) * nope_dim;
    const float* qr = (rope_dim > 0 && q_rope != nullptr)
        ? (q_rope + (static_cast<int64_t>(t) * n_heads + head) * rope_dim)
        : nullptr;
    const float* o_row = out + (static_cast<int64_t>(t) * n_heads + head) * v_dim;
    const float* do_row = dout + (static_cast<int64_t>(t) * n_heads + head) * v_dim;

    for (int d = tid; d < nope_dim; d += static_cast<int>(blockDim.x)) s_qn[d] = qn[d];
    if (qr != nullptr) {
        for (int d = tid; d < rope_dim; d += static_cast<int>(blockDim.x)) s_qr[d] = qr[d];
    }
    float dsum_part = 0.0f;
    for (int d = tid; d < v_dim; d += static_cast<int>(blockDim.x)) {
        const float dv_i = do_row[d];
        s_do[d] = dv_i;
        dsum_part = fmaf(dv_i, o_row[d], dsum_part);
    }
    float* w_dqn = s_wdq_nope + static_cast<size_t>(warp) * qn_stride;
    float* w_dqr = s_wdq_rope + static_cast<size_t>(warp) * qr_stride;
    for (int d = lane; d < nope_dim; d += 32) w_dqn[d] = 0.0f;
    for (int d = lane; d < rope_dim; d += 32) w_dqr[d] = 0.0f;

    for (int off = 16; off > 0; off >>= 1) dsum_part += __shfl_down_sync(0xffffffffu, dsum_part, off);
    if (lane == 0) s_warp[warp] = dsum_part;
    __syncthreads();

    if (tid == 0) {
        float tot = 0.0f;
        #pragma unroll
        for (int w = 0; w < NWARPS; ++w) tot += s_warp[w];
        s_dsum = tot;
        if (lse != nullptr) {
            s_lse = lse[static_cast<int64_t>(t) * n_heads + head];
        }
    }
    __syncthreads();

    const bool vec_nope = ((nope_dim & 3) == 0);
    const bool vec_rope = ((rope_dim & 3) == 0);
    const bool vec_v = ((v_dim & 3) == 0);
    const int nope4 = nope_dim >> 2;
    const int rope4 = rope_dim >> 2;
    const int v4 = v_dim >> 2;

    if (lse == nullptr) {
        float m_w = -INFINITY;
        float l_w = 0.0f;
        for (int idx = warp; idx < n_keys; idx += NWARPS) {
            const int32_t s = (sparse_idx != nullptr)
                ? sparse_idx[static_cast<int64_t>(t) * index_topk + idx]
                : idx;
            if (s < 0 || s >= total_kv) continue;
            const float* kn = k_nope + (static_cast<int64_t>(s) * n_kv_heads + kv_head) * nope_dim;
            const float* kp = (rope_dim > 0 && k_pe != nullptr)
                ? (k_pe + static_cast<int64_t>(s) * rope_dim)
                : nullptr;
            float dot = 0.0f;
            for (int d = lane; d < nope_dim; d += 32) dot = fmaf(s_qn[d], __ldg(&kn[d]), dot);
            if (qr != nullptr && kp != nullptr) {
                for (int d = lane; d < rope_dim; d += 32) dot = fmaf(s_qr[d], __ldg(&kp[d]), dot);
            }
            for (int off = 16; off > 0; off >>= 1) dot += __shfl_xor_sync(0xffffffffu, dot, off);
            const float sc = dot * scale;
            const float m_new = fmaxf(m_w, sc);
            const float alpha = (m_w == -INFINITY) ? 0.0f : expf(m_w - m_new);
            l_w = l_w * alpha + expf(sc - m_new);
            m_w = m_new;
        }
        if (lane == 0) { s_wm[warp] = m_w; s_wl[warp] = l_w; }
        __syncthreads();
        if (tid == 0) {
            float m_all = -INFINITY;
            for (int w = 0; w < NWARPS; ++w) if (s_wl[w] > 0.0f) m_all = fmaxf(m_all, s_wm[w]);
            float l_all = 0.0f;
            for (int w = 0; w < NWARPS; ++w) if (s_wl[w] > 0.0f) l_all += s_wl[w] * expf(s_wm[w] - m_all);
            s_lse = (l_all > 0.0f) ? (m_all + logf(l_all)) : -INFINITY;
        }
        __syncthreads();
    }

    const float lse_val = s_lse;
    const float dsum_val = s_dsum;

    if (isfinite(lse_val)) {
        // 4 warps independently process strided keys with ZERO __syncthreads() in loop!
        for (int idx = warp; idx < n_keys; idx += NWARPS) {
            const int32_t s = (sparse_idx != nullptr)
                ? sparse_idx[static_cast<int64_t>(t) * index_topk + idx]
                : idx;
            if (s < 0 || s >= total_kv) continue;

            const float* kn = k_nope + (static_cast<int64_t>(s) * n_kv_heads + kv_head) * nope_dim;
            const float* kp = (rope_dim > 0 && k_pe != nullptr)
                ? (k_pe + static_cast<int64_t>(s) * rope_dim)
                : nullptr;
            const float* vs = v + (static_cast<int64_t>(s) * n_kv_heads + kv_head) * v_dim;

            float dot = 0.0f;
            if (vec_nope && ((reinterpret_cast<uintptr_t>(kn) & 15u) == 0u)) {
                const float4* qn4 = reinterpret_cast<const float4*>(s_qn);
                const float4* kn4 = reinterpret_cast<const float4*>(kn);
                for (int d = lane; d < nope4; d += 32) {
                    const float4 qv = qn4[d];
                    const float4 kv = __ldg(&kn4[d]);
                    dot = fmaf(qv.x, kv.x, dot);
                    dot = fmaf(qv.y, kv.y, dot);
                    dot = fmaf(qv.z, kv.z, dot);
                    dot = fmaf(qv.w, kv.w, dot);
                }
            } else {
                for (int d = lane; d < nope_dim; d += 32) dot = fmaf(s_qn[d], __ldg(&kn[d]), dot);
            }
            if (qr != nullptr && kp != nullptr) {
                if (vec_rope && ((reinterpret_cast<uintptr_t>(kp) & 15u) == 0u)) {
                    const float4* qr4 = reinterpret_cast<const float4*>(s_qr);
                    const float4* kp4 = reinterpret_cast<const float4*>(kp);
                    for (int d = lane; d < rope4; d += 32) {
                        const float4 qv = qr4[d];
                        const float4 kv = __ldg(&kp4[d]);
                        dot = fmaf(qv.x, kv.x, dot);
                        dot = fmaf(qv.y, kv.y, dot);
                        dot = fmaf(qv.z, kv.z, dot);
                        dot = fmaf(qv.w, kv.w, dot);
                    }
                } else {
                    for (int d = lane; d < rope_dim; d += 32) dot = fmaf(s_qr[d], __ldg(&kp[d]), dot);
                }
            }
            float dp = 0.0f;
            if (vec_v && ((reinterpret_cast<uintptr_t>(vs) & 15u) == 0u)) {
                const float4* do4 = reinterpret_cast<const float4*>(s_do);
                const float4* vs4 = reinterpret_cast<const float4*>(vs);
                for (int d = lane; d < v4; d += 32) {
                    const float4 dv4 = do4[d];
                    const float4 vv = __ldg(&vs4[d]);
                    dp = fmaf(dv4.x, vv.x, dp);
                    dp = fmaf(dv4.y, vv.y, dp);
                    dp = fmaf(dv4.z, vv.z, dp);
                    dp = fmaf(dv4.w, vv.w, dp);
                }
            } else {
                for (int d = lane; d < v_dim; d += 32) dp = fmaf(s_do[d], __ldg(&vs[d]), dp);
            }
            for (int off = 16; off > 0; off >>= 1) {
                dot += __shfl_xor_sync(0xffffffffu, dot, off);
                dp += __shfl_xor_sync(0xffffffffu, dp, off);
            }

            const float p = expf(dot * scale - lse_val);
            const float ds = p * (dp - dsum_val) * scale;

            float* dkn = dk_nope + (static_cast<int64_t>(s) * n_kv_heads + kv_head) * nope_dim;
            for (int d = lane; d < nope_dim; d += 32) {
                w_dqn[d] = fmaf(ds, __ldg(&kn[d]), w_dqn[d]);
                atomicAdd(&dkn[d], ds * s_qn[d]);
            }
            if (rope_dim > 0 && qr != nullptr && kp != nullptr) {
                float* dkp = (dk_pe != nullptr) ? (dk_pe + static_cast<int64_t>(s) * rope_dim) : nullptr;
                for (int d = lane; d < rope_dim; d += 32) {
                    w_dqr[d] = fmaf(ds, __ldg(&kp[d]), w_dqr[d]);
                    if (dkp != nullptr) atomicAdd(&dkp[d], ds * s_qr[d]);
                }
            }
            float* dvs = dv + (static_cast<int64_t>(s) * n_kv_heads + kv_head) * v_dim;
            for (int d = lane; d < v_dim; d += 32) {
                atomicAdd(&dvs[d], p * s_do[d]);
            }
        }
    }
    __syncthreads();

    float* dqn_dst = dq_nope + (static_cast<int64_t>(t) * n_heads + head) * nope_dim;
    for (int d = tid; d < nope_dim; d += static_cast<int>(blockDim.x)) {
        float acc = 0.0f;
        #pragma unroll
        for (int w = 0; w < NWARPS; ++w) acc += s_wdq_nope[static_cast<size_t>(w) * qn_stride + d];
        dqn_dst[d] = acc;
    }
    if (rope_dim > 0 && dq_rope != nullptr) {
        float* dqr_dst = dq_rope + (static_cast<int64_t>(t) * n_heads + head) * rope_dim;
        for (int d = tid; d < rope_dim; d += static_cast<int>(blockDim.x)) {
            float acc = 0.0f;
            #pragma unroll
            for (int w = 0; w < NWARPS; ++w) acc += s_wdq_rope[static_cast<size_t>(w) * qr_stride + d];
            dqr_dst[d] = acc;
        }
    }
}

// ------------------------------------------------------------------ 7. DeepSeek-V3 / Moonlight / GLM / Kimi Router ----
// One block per token (grid = tokens, block = 256). Dynamic smem: 2 * n_experts * sizeof(float).
__global__ void ds_v3_route_kernel(
    const float* __restrict__ logits,
    const float* __restrict__ bias,
    int32_t* __restrict__ topk_idx,
    float* __restrict__ topk_weights,
    int tokens,
    int n_experts,
    int top_k,
    int n_group,
    int topk_group,
    int scoring,
    int norm_topk_prob,
    float routed_scaling_factor) {
    const int t = static_cast<int>(blockIdx.x);
    if (t >= tokens) return;
    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int nwarps = static_cast<int>(blockDim.x) >> 5;

    extern __shared__ float smem[];
    float* s_scores = smem;
    float* s_choice = smem + n_experts;

    __shared__ float s_wval[8];
    __shared__ int32_t s_widx[8];
    __shared__ int32_t s_sel_idx[DS_MAX_TOPK];
    __shared__ float s_sel_w[DS_MAX_TOPK];
    __shared__ float s_gscore[64];
    __shared__ uint8_t s_gkeep[64];

    const float* lr = logits + static_cast<int64_t>(t) * n_experts;

    if (scoring == 0) {
        // Sigmoid
        for (int e = tid; e < n_experts; e += static_cast<int>(blockDim.x)) {
            const float x = lr[e];
            const float sc = 1.0f / (1.0f + expf(-x));
            s_scores[e] = sc;
            s_choice[e] = sc + (bias != nullptr ? bias[e] : 0.0f);
        }
        __syncthreads();
    } else {
        // Softmax
        float lmax = -INFINITY;
        for (int e = tid; e < n_experts; e += static_cast<int>(blockDim.x)) {
            lmax = fmaxf(lmax, lr[e]);
        }
        for (int off = 16; off > 0; off >>= 1) {
            lmax = fmaxf(lmax, __shfl_xor_sync(0xffffffffu, lmax, off));
        }
        if (lane == 0) s_wval[warp] = lmax;
        __syncthreads();
        if (tid == 0) {
            float m = -INFINITY;
            for (int w = 0; w < nwarps; ++w) m = fmaxf(m, s_wval[w]);
            s_wval[0] = m;
        }
        __syncthreads();
        const float max_v = s_wval[0];

        float lsum = 0.0f;
        for (int e = tid; e < n_experts; e += static_cast<int>(blockDim.x)) {
            const float ex = expf(lr[e] - max_v);
            s_scores[e] = ex;
            lsum += ex;
        }
        for (int off = 16; off > 0; off >>= 1) {
            lsum += __shfl_xor_sync(0xffffffffu, lsum, off);
        }
        if (lane == 0) s_wval[warp] = lsum;
        __syncthreads();
        if (tid == 0) {
            float s = 0.0f;
            for (int w = 0; w < nwarps; ++w) s += s_wval[w];
            s_wval[0] = 1.0f / s;
        }
        __syncthreads();
        const float inv_s = s_wval[0];
        for (int e = tid; e < n_experts; e += static_cast<int>(blockDim.x)) {
            const float sc = s_scores[e] * inv_s;
            s_scores[e] = sc;
            s_choice[e] = sc + (bias != nullptr ? bias[e] : 0.0f);
        }
        __syncthreads();
    }

    // Group-limited masking when n_group > 1 && topk_group < n_group
    if (n_group > 1 && topk_group < n_group && n_group <= 64) {
        const int gsize = n_experts / n_group;
        if (tid < n_group) {
            const int start = tid * gsize;
            float gs = -INFINITY;
            if (scoring == 0 && gsize >= 2) {
                float top1 = -INFINITY;
                float top2 = -INFINITY;
                for (int i = 0; i < gsize; ++i) {
                    const float v = s_choice[start + i];
                    if (v > top1) {
                        top2 = top1;
                        top1 = v;
                    } else if (v > top2) {
                        top2 = v;
                    }
                }
                gs = top1 + top2;
            } else {
                for (int i = 0; i < gsize; ++i) {
                    gs = fmaxf(gs, s_choice[start + i]);
                }
            }
            s_gscore[tid] = gs;
            s_gkeep[tid] = 0;
        }
        __syncthreads();
        if (tid == 0) {
            for (int k = 0; k < topk_group; ++k) {
                float bv = -INFINITY;
                int bg = 0;
                for (int g = 0; g < n_group; ++g) {
                    if (!s_gkeep[g] && s_gscore[g] > bv) {
                        bv = s_gscore[g];
                        bg = g;
                    }
                }
                s_gkeep[bg] = 1;
            }
        }
        __syncthreads();
        for (int e = tid; e < n_experts; e += static_cast<int>(blockDim.x)) {
            if (!s_gkeep[e / gsize]) s_choice[e] = -INFINITY;
        }
        __syncthreads();
    }

    for (int j = 0; j < top_k; ++j) {
        float best_v = -INFINITY;
        int32_t best_i = n_experts;
        for (int e = tid; e < n_experts; e += static_cast<int>(blockDim.x)) {
            const float v = s_choice[e];
            if (v > best_v || (v == best_v && e < best_i)) {
                best_v = v;
                best_i = e;
            }
        }
        for (int off = 16; off > 0; off >>= 1) {
            const float ov = __shfl_down_sync(0xffffffffu, best_v, off);
            const int32_t oi = __shfl_down_sync(0xffffffffu, best_i, off);
            if (ov > best_v || (ov == best_v && oi < best_i)) {
                best_v = ov;
                best_i = oi;
            }
        }
        if (lane == 0) {
            s_wval[warp] = best_v;
            s_widx[warp] = best_i;
        }
        __syncthreads();

        if (tid == 0) {
            float gv = -INFINITY;
            int32_t gi = 0;
            for (int w = 0; w < nwarps; ++w) {
                const float v = s_wval[w];
                const int32_t idx = s_widx[w];
                if (idx < n_experts && (v > gv || (v == gv && idx < gi))) {
                    gv = v;
                    gi = idx;
                }
            }
            s_sel_idx[j] = gi;
            s_sel_w[j] = s_scores[gi];
            s_choice[gi] = -INFINITY;
        }
        __syncthreads();
    }

    if (tid == 0) {
        if (norm_topk_prob != 0 && top_k > 1) {
            float sum = 0.0f;
            for (int j = 0; j < top_k; ++j) sum += s_sel_w[j];
            const float inv = routed_scaling_factor / (sum + 1e-20f);
            for (int j = 0; j < top_k; ++j) s_sel_w[j] *= inv;
        } else {
            for (int j = 0; j < top_k; ++j) s_sel_w[j] *= routed_scaling_factor;
        }
        int32_t* idx_dst = topk_idx + static_cast<int64_t>(t) * top_k;
        float* w_dst = topk_weights + static_cast<int64_t>(t) * top_k;
        for (int j = 0; j < top_k; ++j) {
            idx_dst[j] = s_sel_idx[j];
            w_dst[j] = s_sel_w[j];
        }
    }
}

// ------------------------------------------------------------------ 8. Fast Greedy Argmax ----
// Single block of 256 threads reduces logits[vocab] -> *out_idx (tie-break lower index).
__global__ void ds_argmax_kernel(const float* __restrict__ logits, int32_t* __restrict__ out_idx, int vocab) {
    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int nwarps = static_cast<int>(blockDim.x) >> 5;
    __shared__ float s_val[32];
    __shared__ int32_t s_idx[32];

    float best_v = -INFINITY;
    int32_t best_i = 0;
    const int v4 = vocab >> 2;
    const float4* l4 = reinterpret_cast<const float4*>(logits);
    for (int i4 = tid; i4 < v4; i4 += static_cast<int>(blockDim.x)) {
        const float4 v = __ldg(&l4[i4]);
        const int base = i4 << 2;
        if (v.x > best_v || (v.x == best_v && base < best_i)) { best_v = v.x; best_i = base; }
        if (v.y > best_v || (v.y == best_v && base + 1 < best_i)) { best_v = v.y; best_i = base + 1; }
        if (v.z > best_v || (v.z == best_v && base + 2 < best_i)) { best_v = v.z; best_i = base + 2; }
        if (v.w > best_v || (v.w == best_v && base + 3 < best_i)) { best_v = v.w; best_i = base + 3; }
    }
    for (int i = (v4 << 2) + tid; i < vocab; i += static_cast<int>(blockDim.x)) {
        const float v = __ldg(&logits[i]);
        if (v > best_v || (v == best_v && i < best_i)) {
            best_v = v;
            best_i = i;
        }
    }
    for (int off = 16; off > 0; off >>= 1) {
        const float ov = __shfl_down_sync(0xffffffffu, best_v, off);
        const int32_t oi = __shfl_down_sync(0xffffffffu, best_i, off);
        if (ov > best_v || (ov == best_v && oi < best_i)) {
            best_v = ov;
            best_i = oi;
        }
    }
    if (lane == 0) {
        s_val[warp] = best_v;
        s_idx[warp] = best_i;
    }
    __syncthreads();
    if (tid == 0) {
        float gv = s_val[0];
        int32_t gi = s_idx[0];
        for (int w = 1; w < nwarps; ++w) {
            if (s_val[w] > gv || (s_val[w] == gv && s_idx[w] < gi)) {
                gv = s_val[w];
                gi = s_idx[w];
            }
        }
        *out_idx = gi;
    }
}

}  // namespace helium_ds
