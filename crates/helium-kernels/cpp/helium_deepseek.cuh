// Native CUDA kernels for DeepSeek-V3 (MLA) and DeepSeek-V4 (mHC Sinkhorn-Knopp,
// sqrtsoftplus + tid2eid hash-routing MoE, CSA + Lightning Indexer sparse causal attention).
#pragma once
#include <cuda_runtime.h>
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
    const int nwarps = static_cast<int>(blockDim.x) >> 5;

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

    extern __shared__ float s_out[];
    __shared__ float s_warp[8];
    __shared__ float s_score;

    for (int d = tid; d < v_dim; d += static_cast<int>(blockDim.x)) {
        s_out[d] = 0.0f;
    }
    __syncthreads();

    const float* qn = q_nope + (static_cast<int64_t>(t) * n_heads + head) * nope_dim;
    const float* qr = (rope_dim > 0 && q_rope != nullptr)
        ? (q_rope + (static_cast<int64_t>(t) * n_heads + head) * rope_dim)
        : nullptr;

    float m = -INFINITY;
    float l = 0.0f;

    for (int idx = 0; idx < n_keys; ++idx) {
        const int32_t s = (sparse_idx != nullptr)
            ? sparse_idx[static_cast<int64_t>(t) * index_topk + idx]
            : idx;
        if (s < 0 || s >= total_kv) continue;

        const float* kn = k_nope + (static_cast<int64_t>(s) * n_kv_heads + kv_head) * nope_dim;
        const float* kp = (rope_dim > 0 && k_pe != nullptr)
            ? (k_pe + static_cast<int64_t>(s) * rope_dim)
            : nullptr;

        float dot = 0.0f;
        for (int d = tid; d < nope_dim; d += static_cast<int>(blockDim.x)) {
            dot += qn[d] * kn[d];
        }
        if (qr != nullptr && kp != nullptr) {
            for (int d = tid; d < rope_dim; d += static_cast<int>(blockDim.x)) {
                dot += qr[d] * kp[d];
            }
        }
        // Warp reduction
        for (int off = 16; off > 0; off >>= 1) {
            dot += __shfl_down_sync(0xffffffffu, dot, off);
        }
        if (lane == 0) s_warp[warp] = dot;
        __syncthreads();

        if (tid == 0) {
            float total = 0.0f;
            for (int w = 0; w < nwarps; ++w) total += s_warp[w];
            s_score = total * scale;
        }
        __syncthreads();

        const float sc = s_score;
        const float m_new = fmaxf(m, sc);
        const float alpha = (m == -INFINITY) ? 0.0f : expf(m - m_new);
        const float p = expf(sc - m_new);
        l = l * alpha + p;
        m = m_new;

        const float* vs = v + (static_cast<int64_t>(s) * n_kv_heads + kv_head) * v_dim;
        for (int d = tid; d < v_dim; d += static_cast<int>(blockDim.x)) {
            s_out[d] = s_out[d] * alpha + p * vs[d];
        }
        __syncthreads();
    }

    const float inv_l = (l > 0.0f) ? (1.0f / l) : 0.0f;
    float* o_dst = out + (static_cast<int64_t>(t) * n_heads + head) * v_dim;
    for (int d = tid; d < v_dim; d += static_cast<int>(blockDim.x)) {
        o_dst[d] = s_out[d] * inv_l;
    }
    if (lse_out != nullptr && tid == 0) {
        lse_out[static_cast<int64_t>(t) * n_heads + head] = (l > 0.0f) ? (m + logf(l)) : -INFINITY;
    }
}

}  // namespace helium_ds
