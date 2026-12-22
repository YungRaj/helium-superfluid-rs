// Helium Superfluid DeepSeek-V3 / DeepSeek-V4 native CUDA kernels translation unit.
// C ABI: helium_deepseek_api.h.
// Compiled by build.rs with nvcc when `cuda` is enabled without HSF_CUDA_STUBS=1, or as a C++20
// stub TU (HSF_CUDA_STUBS=1 or non-CUDA builds) returning 0 ("unsupported") with zero warnings.

#include "helium_deepseek_api.h"

#if defined(HSF_CUDA_STUBS) || !defined(__CUDACC__)

extern "C" {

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
    float eps) {
    (void)streams; (void)proj; (void)base;
    (void)scale_pre; (void)scale_post; (void)scale_res;
    (void)sublayer_out; (void)sub_in_out; (void)streams_out;
    (void)h_pre_out; (void)h_post_inout; (void)h_res_inout;
    (void)seq; (void)hc_mult; (void)hidden; (void)sinkhorn_iters; (void)eps;
    return 0;
}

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
    float routed_scaling_factor) {
    (void)logits; (void)bias; (void)scores_out; (void)topk_idx; (void)topk_weights;
    (void)tokens; (void)n_experts; (void)top_k; (void)norm_topk_prob; (void)routed_scaling_factor;
    return 0;
}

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
    float routed_scaling_factor) {
    (void)logits; (void)token_ids; (void)tid2eid; (void)scores_out;
    (void)topk_idx; (void)topk_weights;
    (void)tokens; (void)vocab_size; (void)n_experts; (void)top_k;
    (void)norm_topk_prob; (void)routed_scaling_factor;
    return 0;
}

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
    float scale) {
    (void)q_nope; (void)q_rope; (void)k_nope; (void)k_pe; (void)v;
    (void)sparse_idx; (void)sparse_len; (void)out; (void)lse_out;
    (void)n_q; (void)total_kv; (void)start_pos; (void)n_heads; (void)n_kv_heads;
    (void)nope_dim; (void)rope_dim; (void)v_dim; (void)index_topk; (void)scale;
    return 0;
}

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
    float eps) {
    (void)streams; (void)proj; (void)base; (void)norm_x;
    (void)scale_pre; (void)scale_post; (void)scale_res;
    (void)sublayer_out; (void)dstreams_out; (void)dsub_in;
    (void)h_pre_in; (void)h_post_in; (void)h_res_in;
    (void)dx_streams; (void)dsub_out; (void)dproj_out;
    (void)dbase; (void)dfn; (void)dscale;
    (void)seq; (void)hc_mult; (void)hidden; (void)sinkhorn_iters; (void)eps;
    return 0;
}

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
    float scale) {
    (void)q_nope; (void)q_rope; (void)k_nope; (void)k_pe; (void)v;
    (void)out; (void)lse; (void)dout; (void)sparse_idx; (void)sparse_len;
    (void)dq_nope; (void)dq_rope; (void)dk_nope; (void)dk_pe; (void)dv;
    (void)n_q; (void)total_kv; (void)start_pos; (void)n_heads; (void)n_kv_heads;
    (void)nope_dim; (void)rope_dim; (void)v_dim; (void)index_topk; (void)scale;
    return 0;
}

int32_t hsf_ds_swiglu_clamped_fwd(const float* g, const float* u, float* out, int64_t n, float limit) {
    (void)g; (void)u; (void)out; (void)n; (void)limit;
    return 0;
}

int32_t hsf_ds_swiglu_clamped_bwd(const float* dact, const float* g, const float* u, float* dg, float* du, int64_t n, float limit) {
    (void)dact; (void)g; (void)u; (void)dg; (void)du; (void)n; (void)limit;
    return 0;
}

int32_t hsf_ds_axpy(const float* x, float* y, int64_t n, float alpha) {
    (void)x; (void)y; (void)n; (void)alpha;
    return 0;
}

int32_t hsf_ds_rope_interleaved_split(
    const float* src, const float* inv_freq, float* nope_out, float* rope_out,
    int32_t n_tok, int32_t n_heads, int32_t nope_dim, int32_t rope_dim, int32_t start_pos) {
    (void)src; (void)inv_freq; (void)nope_out; (void)rope_out;
    (void)n_tok; (void)n_heads; (void)nope_dim; (void)rope_dim; (void)start_pos;
    return 0;
}

int32_t hsf_ds_attn_sink_rope_bwd(
    float* ctx, const float* lse, const float* attn_sink, const float* inv_freq,
    int32_t n_tok, int32_t n_heads, int32_t nope_dim, int32_t rope_dim, int32_t start_pos) {
    (void)ctx; (void)lse; (void)attn_sink; (void)inv_freq;
    (void)n_tok; (void)n_heads; (void)nope_dim; (void)rope_dim; (void)start_pos;
    return 0;
}

int32_t hsf_ds_copy_2d(
    const float* src, float* dst, int32_t rows, int32_t cols, int32_t src_stride, int32_t dst_stride) {
    (void)src; (void)dst; (void)rows; (void)cols; (void)src_stride; (void)dst_stride;
    return 0;
}

int32_t hsf_ds_gather_rows(
    const float* src, const int32_t* indices, const float* weights, float* dst, int32_t n_out, int32_t dim) {
    (void)src; (void)indices; (void)weights; (void)dst; (void)n_out; (void)dim;
    return 0;
}

int32_t hsf_ds_scatter_add_rows(
    const float* src, const int32_t* indices, const float* weights, float* dst, int32_t n_in, int32_t dim) {
    (void)src; (void)indices; (void)weights; (void)dst; (void)n_in; (void)dim;
    return 0;
}

int32_t hsf_ds_row_dot_gather(
    const float* a, const int32_t* indices, const float* b, float* out, int32_t n_in, int32_t dim) {
    (void)a; (void)indices; (void)b; (void)out; (void)n_in; (void)dim;
    return 0;
}

int32_t hsf_ds_mhc_mix(
    const float* streams, const float* h_pre, const float* h_post, const float* h_res,
    const float* y, float* sub_in, float* streams_out, int32_t n_tok, int32_t m, int32_t hidden) {
    (void)streams; (void)h_pre; (void)h_post; (void)h_res;
    (void)y; (void)sub_in; (void)streams_out; (void)n_tok; (void)m; (void)hidden;
    return 0;
}

int32_t hsf_ds_indexer_q_prep(
    float* qi, const float* inv_freq, int32_t n_tok, int32_t ih, int32_t id, int32_t rope_dim, int32_t start_pos, int32_t qsim) {
    (void)qi; (void)inv_freq; (void)n_tok; (void)ih; (void)id; (void)rope_dim; (void)start_pos; (void)qsim;
    return 0;
}

int32_t hsf_ds_indexer_scores(
    const float* qi, const float* wi, const float* k_idx, float* scores_out,
    int32_t t_start, int32_t n_tok, int32_t cr, int32_t ih, int32_t id, int32_t max_comp, float wscale) {
    (void)qi; (void)wi; (void)k_idx; (void)scores_out;
    (void)t_start; (void)n_tok; (void)cr; (void)ih; (void)id; (void)max_comp; (void)wscale;
    return 0;
}

int32_t hsf_ds_mhc_bwd_mix(
    const float* streams, const float* y, const float* dstreams_out, const float* dsub_in,
    const float* h_pre, const float* h_res, float* dstreams_in,
    float* dh_pre, float* dh_post, float* dh_res, int32_t n_tok, int32_t m, int32_t hidden) {
    (void)streams; (void)y; (void)dstreams_out; (void)dsub_in;
    (void)h_pre; (void)h_res; (void)dstreams_in;
    (void)dh_pre; (void)dh_post; (void)dh_res; (void)n_tok; (void)m; (void)hidden;
    return 0;
}

int32_t hsf_ds_rope_interleaved_merge(
    const float* nope, const float* rope, const float* inv_freq, float* dst,
    int32_t n_tok, int32_t n_heads, int32_t nope_dim, int32_t rope_dim, int32_t start_pos, int32_t inverse, int32_t acc) {
    (void)nope; (void)rope; (void)inv_freq; (void)dst;
    (void)n_tok; (void)n_heads; (void)nope_dim; (void)rope_dim; (void)start_pos; (void)inverse; (void)acc;
    return 0;
}

int32_t hsf_ds_v3_route(
    const float* logits, const float* bias, int32_t* topk_idx, float* topk_weights,
    int32_t tokens, int32_t n_experts, int32_t top_k, int32_t n_group, int32_t topk_group,
    int32_t scoring, int32_t norm_topk_prob, float routed_scaling_factor) {
    (void)logits; (void)bias; (void)topk_idx; (void)topk_weights;
    (void)tokens; (void)n_experts; (void)top_k; (void)n_group; (void)topk_group;
    (void)scoring; (void)norm_topk_prob; (void)routed_scaling_factor;
    return 0;
}

int32_t hsf_ds_argmax(const float* logits, int32_t* out_idx, int32_t vocab) {
    (void)logits; (void)out_idx; (void)vocab;
    return 0;
}

}  // extern "C"

#else

#include <cuda_runtime.h>
#include "helium_deepseek.cuh"
#include "helium_stream.h"

namespace {
bool ds_has_device() {
    int n = 0;
    return cudaGetDeviceCount(&n) == cudaSuccess && n > 0;
}
int32_t ds_status() {
    return cudaGetLastError() == cudaSuccess ? 1 : -1;
}
cudaStream_t ds_stream() {
    return static_cast<cudaStream_t>(hsf_get_stream());
}

__global__ void ds_swiglu_clamped_fwd_kernel(const float* __restrict__ g, const float* __restrict__ u,
                                             float* __restrict__ out, int64_t n, float limit) {
    const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float gv = g[i];
    float uv = u[i];
    if (limit > 0.0f) {
        gv = fminf(gv, limit);
        uv = fminf(fmaxf(uv, -limit), limit);
    }
    const float s = 1.0f / (1.0f + expf(-gv));
    out[i] = (gv * s) * uv;
}

__global__ void ds_swiglu_clamped_bwd_kernel(const float* __restrict__ dact, const float* __restrict__ g,
                                             const float* __restrict__ u, float* __restrict__ dg,
                                             float* __restrict__ du, int64_t n, float limit) {
    const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float g0 = g[i];
    const float u0 = u[i];
    const bool has_lim = limit > 0.0f;
    const bool g_ok = !has_lim || g0 <= limit;
    const bool u_ok = !has_lim || (u0 >= -limit && u0 <= limit);
    const float gv = has_lim ? fminf(g0, limit) : g0;
    const float uv = has_lim ? fminf(fmaxf(u0, -limit), limit) : u0;
    const float s = 1.0f / (1.0f + expf(-gv));
    const float si = gv * s;
    const float dsi = s * (1.0f + gv * (1.0f - s));
    const float da = dact[i];
    du[i] = u_ok ? (da * si) : 0.0f;
    dg[i] = g_ok ? (da * uv * dsi) : 0.0f;
}

__global__ void ds_axpy_kernel(const float* __restrict__ x, float* __restrict__ y, int64_t n, float alpha) {
    const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;
    y[i] += alpha * x[i];
}

__global__ void ds_rope_interleaved_split_kernel(
    const float* __restrict__ src, const float* __restrict__ inv_freq,
    float* __restrict__ nope_out, float* __restrict__ rope_out,
    int32_t n_heads, int32_t nope_dim, int32_t rope_dim, int32_t start_pos) {
    const int64_t row = static_cast<int64_t>(blockIdx.x);
    const int32_t hd = nope_dim + rope_dim;
    const float* s = src + row * hd;
    float* no = nope_out + row * nope_dim;
    for (int32_t d = threadIdx.x; d < nope_dim; d += blockDim.x) {
        no[d] = s[d];
    }
    if (rope_dim > 0) {
        const float* sr = s + nope_dim;
        float* ro = rope_out + row * rope_dim;
        const int32_t half = rope_dim >> 1;
        if (inv_freq != nullptr) {
            const double pos = static_cast<double>(start_pos + static_cast<int32_t>(row / n_heads));
            for (int32_t i = threadIdx.x; i < half; i += blockDim.x) {
                const double a = pos * static_cast<double>(inv_freq[i]);
                const float c = static_cast<float>(cos(a));
                const float sn = static_cast<float>(sin(a));
                const float re = sr[2 * i];
                const float im = sr[2 * i + 1];
                ro[2 * i] = re * c - im * sn;
                ro[2 * i + 1] = re * sn + im * c;
            }
        } else {
            for (int32_t d = threadIdx.x; d < rope_dim; d += blockDim.x) {
                ro[d] = sr[d];
            }
        }
    }
}

__global__ void ds_attn_sink_rope_bwd_kernel(
    float* __restrict__ ctx, const float* __restrict__ lse,
    const float* __restrict__ attn_sink, const float* __restrict__ inv_freq,
    int32_t n_heads, int32_t nope_dim, int32_t rope_dim, int32_t start_pos) {
    const int64_t row = static_cast<int64_t>(blockIdx.x);
    const int32_t t = static_cast<int32_t>(row / n_heads);
    const int32_t h = static_cast<int32_t>(row % n_heads);
    const float lv = lse[row];
    const float sv = attn_sink[h];
    float alpha = 0.0f;
    if (isfinite(lv)) {
        const float d = lv - sv;
        if (d >= 0.0f) {
            alpha = 1.0f / (1.0f + expf(-d));
        } else {
            const float e = expf(d);
            alpha = e / (1.0f + e);
        }
    }
    const int32_t hd = nope_dim + rope_dim;
    float* r = ctx + row * hd;
    for (int32_t d = threadIdx.x; d < nope_dim; d += blockDim.x) {
        r[d] *= alpha;
    }
    if (rope_dim > 0) {
        float* rr = r + nope_dim;
        const int32_t half = rope_dim >> 1;
        if (inv_freq != nullptr) {
            const double pos = static_cast<double>(start_pos + t);
            for (int32_t i = threadIdx.x; i < half; i += blockDim.x) {
                const double a = pos * static_cast<double>(inv_freq[i]);
                const float c = static_cast<float>(cos(a));
                const float sn = static_cast<float>(sin(a));
                const float re = rr[2 * i] * alpha;
                const float im = rr[2 * i + 1] * alpha;
                rr[2 * i] = re * c + im * sn;
                rr[2 * i + 1] = -re * sn + im * c;
            }
        } else {
            for (int32_t d = threadIdx.x; d < rope_dim; d += blockDim.x) {
                rr[d] *= alpha;
            }
        }
    }
}

__global__ void ds_copy_2d_kernel(
    const float* __restrict__ src, float* __restrict__ dst,
    int32_t cols, int32_t src_stride, int32_t dst_stride) {
    const int64_t r = static_cast<int64_t>(blockIdx.x);
    const float* s = src + r * src_stride;
    float* d = dst + r * dst_stride;
    for (int32_t c = threadIdx.x; c < cols; c += blockDim.x) {
        d[c] = s[c];
    }
}

__global__ void ds_gather_rows_kernel(
    const float* __restrict__ src, const int32_t* __restrict__ indices,
    const float* __restrict__ weights, float* __restrict__ dst, int32_t dim) {
    const int64_t i = static_cast<int64_t>(blockIdx.x);
    const int64_t si = static_cast<int64_t>(indices[i]);
    const float w = (weights != nullptr) ? weights[i] : 1.0f;
    const float* s = src + si * dim;
    float* o = dst + i * dim;
    for (int32_t d = threadIdx.x; d < dim; d += blockDim.x) {
        o[d] = w * s[d];
    }
}

__global__ void ds_scatter_add_rows_kernel(
    const float* __restrict__ src, const int32_t* __restrict__ indices,
    const float* __restrict__ weights, float* __restrict__ dst, int32_t dim) {
    const int64_t i = static_cast<int64_t>(blockIdx.x);
    const int64_t di = static_cast<int64_t>(indices[i]);
    const float w = (weights != nullptr) ? weights[i] : 1.0f;
    const float* s = src + i * dim;
    float* o = dst + di * dim;
    for (int32_t d = threadIdx.x; d < dim; d += blockDim.x) {
        atomicAdd(&o[d], w * s[d]);
    }
}

__global__ void ds_row_dot_gather_kernel(
    const float* __restrict__ a, const int32_t* __restrict__ indices,
    const float* __restrict__ b, float* __restrict__ out, int32_t dim) {
    const int64_t i = static_cast<int64_t>(blockIdx.x);
    const int64_t ai = static_cast<int64_t>(indices[i]);
    const float* ar = a + ai * dim;
    const float* br = b + i * dim;
    float acc = 0.0f;
    for (int32_t d = threadIdx.x; d < dim; d += blockDim.x) {
        acc += ar[d] * br[d];
    }
    for (int off = 16; off > 0; off >>= 1) {
        acc += __shfl_down_sync(0xffffffffu, acc, off);
    }
    __shared__ float s_warp[8];
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    if (lane == 0) s_warp[warp] = acc;
    __syncthreads();
    if (threadIdx.x == 0) {
        float tot = 0.0f;
        for (int w = 0; w < 8; ++w) tot += s_warp[w];
        out[i] = tot;
    }
}
__global__ void ds_mhc_mix_kernel(
    const float* __restrict__ streams, const float* __restrict__ h_pre,
    const float* __restrict__ h_post, const float* __restrict__ h_res,
    const float* __restrict__ y, float* __restrict__ sub_in,
    float* __restrict__ streams_out, int32_t m, int32_t hidden) {
    const int64_t t = static_cast<int64_t>(blockIdx.x);
    const float* st = streams + t * m * hidden;
    if (sub_in != nullptr) {
        const float* hp = h_pre + t * m;
        float* dst = sub_in + t * hidden;
        for (int32_t d = threadIdx.x; d < hidden; d += blockDim.x) {
            float acc = 0.0f;
            for (int32_t s = 0; s < m; ++s) {
                acc += hp[s] * st[static_cast<int64_t>(s) * hidden + d];
            }
            dst[d] = acc;
        }
    }
    if (streams_out != nullptr) {
        const float* hpo = h_post + t * m;
        const float* hr = h_res + t * m * m;
        const float* yt = y + t * hidden;
        float* so = streams_out + t * m * hidden;
        for (int32_t d = threadIdx.x; d < hidden; d += blockDim.x) {
            const float yv = yt[d];
            for (int32_t i = 0; i < m; ++i) {
                float acc = hpo[i] * yv;
                for (int32_t j = 0; j < m; ++j) {
                    acc += hr[j * m + i] * st[static_cast<int64_t>(j) * hidden + d];
                }
                so[static_cast<int64_t>(i) * hidden + d] = acc;
            }
        }
    }
}
__device__ __forceinline__ float ds_block_sum_256(float v, float* sm) {
    const unsigned mask = 0xffffffffu;
    for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(mask, v, off);
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    if (lane == 0) sm[warp] = v;
    __syncthreads();
    if (warp == 0) {
        float w = (lane < 8) ? sm[lane] : 0.0f;
        for (int off = 4; off > 0; off >>= 1) w += __shfl_down_sync(mask, w, off);
        if (lane == 0) sm[0] = w;
    }
    __syncthreads();
    return sm[0];
}

__global__ void ds_mhc_bwd_mix_kernel(
    const float* __restrict__ streams, const float* __restrict__ y,
    const float* __restrict__ dstreams_out, const float* __restrict__ dsub_in,
    const float* __restrict__ h_pre, const float* __restrict__ h_res,
    float* __restrict__ dstreams_in,
    float* __restrict__ dh_pre, float* __restrict__ dh_post, float* __restrict__ dh_res,
    int32_t m, int32_t hidden) {
    __shared__ float sm[32];
    const int64_t t = static_cast<int64_t>(blockIdx.x);
    const float* st = streams + t * m * hidden;
    const float* yt = y + t * hidden;
    const float* dso = dstreams_out + t * m * hidden;
    const float* dsub = dsub_in + t * hidden;
    const float* hp = h_pre + t * m;
    const float* hr = h_res + t * m * m;
    float* dsi = dstreams_in + t * m * hidden;

    for (int32_t d = threadIdx.x; d < hidden; d += blockDim.x) {
        const float ds = dsub[d];
        for (int32_t j = 0; j < m; ++j) {
            float acc = hp[j] * ds;
            for (int32_t i = 0; i < m; ++i) {
                acc += hr[j * m + i] * dso[static_cast<int64_t>(i) * hidden + d];
            }
            dsi[static_cast<int64_t>(j) * hidden + d] = acc;
        }
    }
    for (int32_t s = 0; s < m; ++s) {
        const float* src = st + static_cast<int64_t>(s) * hidden;
        float sum = 0.0f;
        for (int32_t d = threadIdx.x; d < hidden; d += blockDim.x) sum += dsub[d] * src[d];
        float tot = ds_block_sum_256(sum, sm);
        if (threadIdx.x == 0) dh_pre[t * m + s] = tot;
    }
    for (int32_t i = 0; i < m; ++i) {
        const float* dsoi = dso + static_cast<int64_t>(i) * hidden;
        float sum = 0.0f;
        for (int32_t d = threadIdx.x; d < hidden; d += blockDim.x) sum += dsoi[d] * yt[d];
        float tot = ds_block_sum_256(sum, sm);
        if (threadIdx.x == 0) dh_post[t * m + i] = tot;
    }
    for (int32_t j = 0; j < m; ++j) {
        const float* srcj = st + static_cast<int64_t>(j) * hidden;
        for (int32_t i = 0; i < m; ++i) {
            const float* dsoi = dso + static_cast<int64_t>(i) * hidden;
            float sum = 0.0f;
            for (int32_t d = threadIdx.x; d < hidden; d += blockDim.x) sum += dsoi[d] * srcj[d];
            float tot = ds_block_sum_256(sum, sm);
            if (threadIdx.x == 0) dh_res[t * m * m + j * m + i] = tot;
        }
    }
}

__global__ void ds_rope_interleaved_merge_kernel(
    const float* __restrict__ nope, const float* __restrict__ rope,
    const float* __restrict__ inv_freq, float* __restrict__ dst,
    int32_t n_heads, int32_t nope_dim, int32_t rope_dim, int32_t start_pos, int32_t inverse, int32_t acc) {
    const int64_t row = static_cast<int64_t>(blockIdx.x);
    const int32_t hd = nope_dim + rope_dim;
    float* out = dst + row * hd;
    if (nope != nullptr) {
        const float* np = nope + row * nope_dim;
        if (acc) {
            for (int32_t d = threadIdx.x; d < nope_dim; d += blockDim.x) out[d] += np[d];
        } else {
            for (int32_t d = threadIdx.x; d < nope_dim; d += blockDim.x) out[d] = np[d];
        }
    }
    if (rope_dim > 0) {
        float* orp = out + nope_dim;
        const float* rp = (rope != nullptr) ? (rope + row * rope_dim) : orp;
        const int32_t half = rope_dim >> 1;
        if (inv_freq != nullptr) {
            const double pos = static_cast<double>(start_pos + static_cast<int32_t>(row / n_heads));
            for (int32_t i = threadIdx.x; i < half; i += blockDim.x) {
                const double a = pos * static_cast<double>(inv_freq[i]);
                const float c = static_cast<float>(cos(a));
                const float sn = static_cast<float>(sin(a));
                const float re = rp[2 * i];
                const float im = rp[2 * i + 1];
                const float o_re = inverse ? (re * c + im * sn) : (re * c - im * sn);
                const float o_im = inverse ? (-re * sn + im * c) : (re * sn + im * c);
                if (acc) {
                    orp[2 * i] += o_re;
                    orp[2 * i + 1] += o_im;
                } else {
                    orp[2 * i] = o_re;
                    orp[2 * i + 1] = o_im;
                }
            }
        } else if (rope != nullptr) {
            if (acc) {
                for (int32_t d = threadIdx.x; d < rope_dim; d += blockDim.x) orp[d] += rp[d];
            } else {
                for (int32_t d = threadIdx.x; d < rope_dim; d += blockDim.x) orp[d] = rp[d];
            }
        }
    }
}

__device__ __forceinline__ float ds_fq_e2m1(float x) {
    const float ax = fabsf(x);
    float mag;
    if (ax <= 0.25f) mag = 0.0f;
    else if (ax < 0.75f) mag = 0.5f;
    else if (ax <= 1.25f) mag = 1.0f;
    else if (ax < 1.75f) mag = 1.5f;
    else if (ax <= 2.5f) mag = 2.0f;
    else if (ax < 3.5f) mag = 3.0f;
    else if (ax <= 5.0f) mag = 4.0f;
    else mag = 6.0f;
    return signbit(x) ? -mag : mag;
}

__global__ void ds_indexer_q_prep_kernel(
    float* __restrict__ qi, const float* __restrict__ inv_freq,
    int32_t ih, int32_t id, int32_t rope_dim, int32_t start_pos, int32_t qsim) {
    extern __shared__ float sm[];
    const int64_t row = static_cast<int64_t>(blockIdx.x);
    const int32_t t = static_cast<int32_t>(row / ih);
    float* r = qi + row * id;
    for (int32_t d = threadIdx.x; d < id; d += blockDim.x) {
        sm[d] = r[d];
    }
    __syncthreads();
    if (rope_dim > 0 && inv_freq != nullptr) {
        const int32_t off = id - rope_dim;
        const int32_t half = rope_dim >> 1;
        const double pos = static_cast<double>(start_pos + t);
        for (int32_t i = threadIdx.x; i < half; i += blockDim.x) {
            const double a = pos * static_cast<double>(inv_freq[i]);
            const float c = static_cast<float>(cos(a));
            const float sn = static_cast<float>(sin(a));
            const float re = sm[off + 2 * i];
            const float im = sm[off + 2 * i + 1];
            sm[off + 2 * i] = re * c - im * sn;
            sm[off + 2 * i + 1] = re * sn + im * c;
        }
        __syncthreads();
    }
    // Normalized Sylvester Walsh-Hadamard transform (in-place, id is power of 2).
    const int32_t pairs = id >> 1;
    for (int32_t h = 1; h < id; h <<= 1) {
        for (int32_t p = threadIdx.x; p < pairs; p += blockDim.x) {
            const int32_t blk = p / h;
            const int32_t j = blk * (h << 1) + (p % h);
            const float u = sm[j];
            const float v = sm[j + h];
            sm[j] = u + v;
            sm[j + h] = u - v;
        }
        __syncthreads();
    }
    const float scale = rsqrtf(static_cast<float>(id));
    if (qsim && (id % 32 == 0)) {
        const int32_t lane = threadIdx.x & 31;
        const int32_t warp = threadIdx.x >> 5;
        const int32_t nwarps = static_cast<int32_t>(blockDim.x) >> 5;
        const int32_t nblks = id >> 5;
        for (int32_t b = warp; b < nblks; b += nwarps) {
            const int32_t d = (b << 5) + lane;
            const float val = sm[d] * scale;
            float amax = fabsf(val);
            for (int off = 16; off > 0; off >>= 1) {
                amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
            }
            const float s_raw = amax / 6.0f;
            uint32_t e = 1u;
            if (s_raw > 0.0f) {
                const uint32_t bits = __float_as_uint(s_raw);
                const uint32_t exp = (bits >> 23) & 0xFFu;
                const uint32_t mant = bits & 0x7FFFFFu;
                if (exp >= 255u) e = 254u;
                else if (exp > 0u) {
                    const uint32_t ce = exp + (mant != 0u ? 1u : 0u);
                    e = ce < 1u ? 1u : (ce > 254u ? 254u : ce);
                }
            }
            const float s = __uint_as_float(e << 23);
            const float inv_s = (s > 0.0f) ? (1.0f / s) : 0.0f;
            r[d] = ds_fq_e2m1(fminf(fmaxf(val * inv_s, -6.0f), 6.0f)) * s;
        }
    } else {
        for (int32_t d = threadIdx.x; d < id; d += blockDim.x) {
            r[d] = sm[d] * scale;
        }
    }
}

__global__ void ds_indexer_scores_kernel(
    const float* __restrict__ qi, const float* __restrict__ wi,
    const float* __restrict__ k_idx, float* __restrict__ scores_out,
    int32_t t_start, int32_t cr, int32_t ih, int32_t id, int32_t max_comp, float wscale) {
    const int32_t lane = threadIdx.x & 31;
    const int32_t warp = threadIdx.x >> 5;
    const int32_t c = static_cast<int32_t>(blockIdx.x) * 8 + warp;
    const int32_t lt = static_cast<int32_t>(blockIdx.y);
    if (c >= max_comp) return;
    const int32_t t = t_start + lt;
    const int32_t avail = (t + 1) / cr;
    if (c >= avail) {
        if (lane == 0) scores_out[static_cast<int64_t>(lt) * max_comp + c] = -INFINITY;
        return;
    }
    float k_reg[16];
    const float* kc = k_idx + static_cast<int64_t>(c) * id;
    int32_t n_reg = 0;
    for (int32_t d = lane; d < id && n_reg < 16; d += 32) {
        k_reg[n_reg++] = kc[d];
    }
    const float* qt = qi + static_cast<int64_t>(lt) * ih * id;
    const float* wt = wi + static_cast<int64_t>(lt) * ih;
    float acc = 0.0f;
    for (int32_t h = 0; h < ih; ++h) {
        const float* qh = qt + static_cast<int64_t>(h) * id;
        float dot = 0.0f;
        int32_t j = 0;
        for (int32_t d = lane; d < id; d += 32) {
            const float kv = (j < 16) ? k_reg[j++] : kc[d];
            dot += qh[d] * kv;
        }
        for (int off = 16; off > 0; off >>= 1) {
            dot += __shfl_down_sync(0xffffffffu, dot, off);
        }
        if (lane == 0 && dot > 0.0f) {
            acc += wt[h] * dot;
        }
    }
    if (lane == 0) {
        scores_out[static_cast<int64_t>(lt) * max_comp + c] = acc * wscale;
    }
}
}  // namespace

extern "C" {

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
    float eps) {
    if (seq < 0 || hc_mult <= 0 || hc_mult > helium_ds::DS_MAX_HC_MULT || hidden <= 0 || sinkhorn_iters < 0 || !streams) {
        return -1;
    }
    if (proj != nullptr && base == nullptr) return -1;
    if (proj == nullptr && (h_post_inout == nullptr || h_res_inout == nullptr)) return -1;
    if (!ds_has_device()) return 0;
    if (seq == 0) return 1;

    helium_ds::ds_sinkhorn_mhc_fwd_kernel<<<static_cast<unsigned>(seq), 256, 0, ds_stream()>>>(
        streams, proj, base, scale_pre, scale_post, scale_res,
        sublayer_out, sub_in_out, streams_out, h_pre_out, h_post_inout, h_res_inout,
        seq, hc_mult, hidden, sinkhorn_iters, eps);
    return ds_status();
}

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
    float routed_scaling_factor) {
    if (tokens < 0 || n_experts <= 0 || top_k <= 0 || top_k > n_experts || top_k > helium_ds::DS_MAX_TOPK) {
        return -1;
    }
    if (!logits || !topk_idx || !topk_weights) return -1;
    if (!ds_has_device()) return 0;
    if (tokens == 0) return 1;

    const size_t smem = static_cast<size_t>(n_experts) * 2 * sizeof(float);
    helium_ds::ds_route_sqrtsoftplus_kernel<<<static_cast<unsigned>(tokens), 256, smem, ds_stream()>>>(
        logits, bias, scores_out, topk_idx, topk_weights,
        tokens, n_experts, top_k, norm_topk_prob, routed_scaling_factor);
    return ds_status();
}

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
    float routed_scaling_factor) {
    if (tokens < 0 || vocab_size <= 0 || n_experts <= 0 || top_k <= 0 || top_k > helium_ds::DS_MAX_TOPK) {
        return -1;
    }
    if (!logits || !token_ids || !tid2eid || !topk_idx || !topk_weights) return -1;
    if (!ds_has_device()) return 0;
    if (tokens == 0) return 1;

    helium_ds::ds_route_hash_kernel<<<static_cast<unsigned>(tokens), 256, 0, ds_stream()>>>(
        logits, token_ids, tid2eid, scores_out, topk_idx, topk_weights,
        tokens, vocab_size, n_experts, top_k, norm_topk_prob, routed_scaling_factor);
    return ds_status();
}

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
    float scale) {
    if (n_q < 0 || total_kv <= 0 || start_pos < 0 || n_heads <= 0 || n_kv_heads <= 0 || (n_heads % n_kv_heads) != 0) {
        return -1;
    }
    if (nope_dim <= 0 || rope_dim < 0 || v_dim <= 0 || index_topk < 0) return -1;
    if (!q_nope || !k_nope || !v || !out) return -1;
    if (rope_dim > 0 && (!q_rope || !k_pe)) return -1;
    if (sparse_idx != nullptr && index_topk <= 0) return -1;
    if (!ds_has_device()) return 0;
    if (n_q == 0) return 1;

    const dim3 grid(static_cast<unsigned>(n_q), static_cast<unsigned>(n_heads));
    const size_t qn_stride = static_cast<size_t>((nope_dim + 3) & ~3);
    const size_t qr_stride = static_cast<size_t>((rope_dim + 3) & ~3);
    const size_t v_stride = static_cast<size_t>((v_dim + 3) & ~3);
    const size_t smem = (qn_stride + qr_stride + 4 * v_stride) * sizeof(float);
    helium_ds::ds_csa_attn_fwd_kernel<<<grid, 128, smem, ds_stream()>>>(
        q_nope, q_rope, k_nope, k_pe, v, sparse_idx, sparse_len, out, lse_out,
        n_q, total_kv, start_pos, n_heads, n_kv_heads, nope_dim, rope_dim, v_dim, index_topk, scale);
    return ds_status();
}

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
    float eps) {
    if (seq < 0 || hc_mult <= 0 || hc_mult > helium_ds::DS_MAX_HC_MULT || hidden <= 0 || sinkhorn_iters < 0) {
        return -1;
    }
    if (proj != nullptr && base == nullptr) return -1;
    if (dfn != nullptr && (proj == nullptr || norm_x == nullptr)) return -1;
    if (!ds_has_device()) return 0;
    if (seq == 0) return 1;

    const bool need_param_grads =
        (proj != nullptr) && (dproj_out != nullptr || dbase != nullptr || dfn != nullptr || dscale != nullptr);
    const size_t smem = need_param_grads
        ? (static_cast<size_t>(2) * static_cast<size_t>(sinkhorn_iters) * static_cast<size_t>(hc_mult) * sizeof(float))
        : 0;
    helium_ds::ds_sinkhorn_mhc_bwd_kernel<<<static_cast<unsigned>(seq), 256, smem, ds_stream()>>>(
        streams, proj, base, norm_x, scale_pre, scale_post, scale_res,
        sublayer_out, dstreams_out, dsub_in, h_pre_in, h_post_in, h_res_in,
        dx_streams, dsub_out, dproj_out, dbase, dfn, dscale,
        seq, hc_mult, hidden, sinkhorn_iters, eps);
    return ds_status();
}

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
    float scale) {
    if (n_q < 0 || total_kv <= 0 || start_pos < 0 || n_heads <= 0 || n_kv_heads <= 0 || (n_heads % n_kv_heads) != 0) {
        return -1;
    }
    if (nope_dim <= 0 || rope_dim < 0 || v_dim <= 0 || index_topk < 0) return -1;
    if (!q_nope || !k_nope || !v || !out || !dout || !dq_nope || !dk_nope || !dv) return -1;
    if (rope_dim > 0 && (!q_rope || !k_pe || !dq_rope || !dk_pe)) return -1;
    if (sparse_idx != nullptr && index_topk <= 0) return -1;
    if (!ds_has_device()) return 0;
    if (n_q == 0) return 1;

    const dim3 grid(static_cast<unsigned>(n_q), static_cast<unsigned>(n_heads));
    const size_t qn_stride = static_cast<size_t>((nope_dim + 3) & ~3);
    const size_t qr_stride = static_cast<size_t>((rope_dim + 3) & ~3);
    const size_t v_stride = static_cast<size_t>((v_dim + 3) & ~3);
    const size_t smem = (5 * qn_stride + 5 * qr_stride + v_stride) * sizeof(float);
    helium_ds::ds_csa_attn_bwd_kernel<<<grid, 128, smem, ds_stream()>>>(
        q_nope, q_rope, k_nope, k_pe, v, out, lse, dout, sparse_idx, sparse_len,
        dq_nope, dq_rope, dk_nope, dk_pe, dv,
        n_q, total_kv, start_pos, n_heads, n_kv_heads, nope_dim, rope_dim, v_dim, index_topk, scale);
    return ds_status();
}

int32_t hsf_ds_swiglu_clamped_fwd(const float* g, const float* u, float* out, int64_t n, float limit) {
    if (!g || !u || !out || n < 0) return -1;
    if (!ds_has_device()) return 0;
    if (n == 0) return 1;
    const unsigned blocks = static_cast<unsigned>((n + 255) / 256);
    ds_swiglu_clamped_fwd_kernel<<<blocks, 256, 0, ds_stream()>>>(g, u, out, n, limit);
    return ds_status();
}

int32_t hsf_ds_swiglu_clamped_bwd(const float* dact, const float* g, const float* u, float* dg, float* du, int64_t n, float limit) {
    if (!dact || !g || !u || !dg || !du || n < 0) return -1;
    if (!ds_has_device()) return 0;
    if (n == 0) return 1;
    const unsigned blocks = static_cast<unsigned>((n + 255) / 256);
    ds_swiglu_clamped_bwd_kernel<<<blocks, 256, 0, ds_stream()>>>(dact, g, u, dg, du, n, limit);
    return ds_status();
}

int32_t hsf_ds_axpy(const float* x, float* y, int64_t n, float alpha) {
    if (!x || !y || n < 0) return -1;
    if (!ds_has_device()) return 0;
    if (n == 0 || alpha == 0.0f) return 1;
    const unsigned blocks = static_cast<unsigned>((n + 255) / 256);
    ds_axpy_kernel<<<blocks, 256, 0, ds_stream()>>>(x, y, n, alpha);
    return ds_status();
}

int32_t hsf_ds_rope_interleaved_split(
    const float* src, const float* inv_freq, float* nope_out, float* rope_out,
    int32_t n_tok, int32_t n_heads, int32_t nope_dim, int32_t rope_dim, int32_t start_pos) {
    if (!src || !nope_out || n_tok < 0 || n_heads <= 0 || nope_dim < 0 || rope_dim < 0 || (rope_dim & 1)) return -1;
    if (rope_dim > 0 && !rope_out) return -1;
    if (!ds_has_device()) return 0;
    const int64_t rows = static_cast<int64_t>(n_tok) * n_heads;
    if (rows == 0) return 1;
    ds_rope_interleaved_split_kernel<<<static_cast<unsigned>(rows), 256, 0, ds_stream()>>>(
        src, inv_freq, nope_out, rope_out, n_heads, nope_dim, rope_dim, start_pos);
    return ds_status();
}

int32_t hsf_ds_attn_sink_rope_bwd(
    float* ctx, const float* lse, const float* attn_sink, const float* inv_freq,
    int32_t n_tok, int32_t n_heads, int32_t nope_dim, int32_t rope_dim, int32_t start_pos) {
    if (!ctx || !lse || !attn_sink || n_tok < 0 || n_heads <= 0 || nope_dim < 0 || rope_dim < 0 || (rope_dim & 1)) return -1;
    if (!ds_has_device()) return 0;
    const int64_t rows = static_cast<int64_t>(n_tok) * n_heads;
    if (rows == 0) return 1;
    ds_attn_sink_rope_bwd_kernel<<<static_cast<unsigned>(rows), 256, 0, ds_stream()>>>(
        ctx, lse, attn_sink, inv_freq, n_heads, nope_dim, rope_dim, start_pos);
    return ds_status();
}

int32_t hsf_ds_copy_2d(
    const float* src, float* dst, int32_t rows, int32_t cols, int32_t src_stride, int32_t dst_stride) {
    if (!src || !dst || rows < 0 || cols < 0 || src_stride < cols || dst_stride < cols) return -1;
    if (!ds_has_device()) return 0;
    if (rows == 0 || cols == 0) return 1;
    ds_copy_2d_kernel<<<static_cast<unsigned>(rows), 256, 0, ds_stream()>>>(
        src, dst, cols, src_stride, dst_stride);
    return ds_status();
}

int32_t hsf_ds_gather_rows(
    const float* src, const int32_t* indices, const float* weights, float* dst, int32_t n_out, int32_t dim) {
    if (!src || !indices || !dst || n_out < 0 || dim < 0) return -1;
    if (!ds_has_device()) return 0;
    if (n_out == 0 || dim == 0) return 1;
    ds_gather_rows_kernel<<<static_cast<unsigned>(n_out), 256, 0, ds_stream()>>>(
        src, indices, weights, dst, dim);
    return ds_status();
}

int32_t hsf_ds_scatter_add_rows(
    const float* src, const int32_t* indices, const float* weights, float* dst, int32_t n_in, int32_t dim) {
    if (!src || !indices || !dst || n_in < 0 || dim < 0) return -1;
    if (!ds_has_device()) return 0;
    if (n_in == 0 || dim == 0) return 1;
    ds_scatter_add_rows_kernel<<<static_cast<unsigned>(n_in), 256, 0, ds_stream()>>>(
        src, indices, weights, dst, dim);
    return ds_status();
}

int32_t hsf_ds_row_dot_gather(
    const float* a, const int32_t* indices, const float* b, float* out, int32_t n_in, int32_t dim) {
    if (!a || !indices || !b || !out || n_in < 0 || dim < 0) return -1;
    if (!ds_has_device()) return 0;
    if (n_in == 0) return 1;
    ds_row_dot_gather_kernel<<<static_cast<unsigned>(n_in), 256, 0, ds_stream()>>>(
        a, indices, b, out, dim);
    return ds_status();
}

int32_t hsf_ds_mhc_mix(
    const float* streams, const float* h_pre, const float* h_post, const float* h_res,
    const float* y, float* sub_in, float* streams_out, int32_t n_tok, int32_t m, int32_t hidden) {
    if (!streams || n_tok < 0 || m <= 0 || hidden < 0) return -1;
    if (sub_in != nullptr && !h_pre) return -1;
    if (streams_out != nullptr && (!h_post || !h_res || !y)) return -1;
    if (!ds_has_device()) return 0;
    if (n_tok == 0 || hidden == 0) return 1;
    ds_mhc_mix_kernel<<<static_cast<unsigned>(n_tok), 256, 0, ds_stream()>>>(
        streams, h_pre, h_post, h_res, y, sub_in, streams_out, m, hidden);
    return ds_status();
}

int32_t hsf_ds_indexer_q_prep(
    float* qi, const float* inv_freq, int32_t n_tok, int32_t ih, int32_t id, int32_t rope_dim, int32_t start_pos, int32_t qsim) {
    if (!qi || n_tok < 0 || ih <= 0 || id <= 0 || id > 1024 || (id & (id - 1)) != 0 || rope_dim < 0 || rope_dim > id || (rope_dim & 1)) {
        return -1;
    }
    if (!ds_has_device()) return 0;
    const int64_t rows = static_cast<int64_t>(n_tok) * ih;
    if (rows == 0) return 1;
    unsigned block = 32;
    while (block < static_cast<unsigned>(id) && block < 256) block <<= 1;
    const size_t smem = static_cast<size_t>(id) * sizeof(float);
    ds_indexer_q_prep_kernel<<<static_cast<unsigned>(rows), block, smem, ds_stream()>>>(
        qi, inv_freq, ih, id, rope_dim, start_pos, qsim);
    return ds_status();
}

int32_t hsf_ds_indexer_scores(
    const float* qi, const float* wi, const float* k_idx, float* scores_out,
    int32_t t_start, int32_t n_tok, int32_t cr, int32_t ih, int32_t id, int32_t max_comp, float wscale) {
    if (!qi || !wi || !k_idx || !scores_out || t_start < 0 || n_tok < t_start || cr <= 0 || ih <= 0 || id <= 0 || max_comp < 0) {
        return -1;
    }
    if (!ds_has_device()) return 0;
    const int32_t n_active = n_tok - t_start;
    if (n_active == 0 || max_comp == 0) return 1;
    const dim3 grid(static_cast<unsigned>((max_comp + 7) / 8), static_cast<unsigned>(n_active));
    ds_indexer_scores_kernel<<<grid, 256, 0, ds_stream()>>>(
        qi, wi, k_idx, scores_out, t_start, cr, ih, id, max_comp, wscale);
    return ds_status();
}

int32_t hsf_ds_mhc_bwd_mix(
    const float* streams, const float* y, const float* dstreams_out, const float* dsub_in,
    const float* h_pre, const float* h_res, float* dstreams_in,
    float* dh_pre, float* dh_post, float* dh_res, int32_t n_tok, int32_t m, int32_t hidden) {
    if (!streams || !y || !dstreams_out || !dsub_in || !h_pre || !h_res || !dstreams_in || !dh_pre || !dh_post || !dh_res
        || n_tok < 0 || m <= 0 || hidden < 0) return -1;
    if (!ds_has_device()) return 0;
    if (n_tok == 0) return 1;
    ds_mhc_bwd_mix_kernel<<<static_cast<unsigned>(n_tok), 256, 0, ds_stream()>>>(
        streams, y, dstreams_out, dsub_in, h_pre, h_res, dstreams_in, dh_pre, dh_post, dh_res, m, hidden);
    return ds_status();
}

int32_t hsf_ds_rope_interleaved_merge(
    const float* nope, const float* rope, const float* inv_freq, float* dst,
    int32_t n_tok, int32_t n_heads, int32_t nope_dim, int32_t rope_dim, int32_t start_pos, int32_t inverse, int32_t acc) {
    if (!dst || n_tok < 0 || n_heads <= 0 || nope_dim < 0 || rope_dim < 0 || (rope_dim & 1)) return -1;
    if (!ds_has_device()) return 0;
    const int64_t rows = static_cast<int64_t>(n_tok) * n_heads;
    if (rows == 0) return 1;
    ds_rope_interleaved_merge_kernel<<<static_cast<unsigned>(rows), 256, 0, ds_stream()>>>(
        nope, rope, inv_freq, dst, n_heads, nope_dim, rope_dim, start_pos, inverse, acc);
    return ds_status();
}

int32_t hsf_ds_v3_route(
    const float* logits, const float* bias, int32_t* topk_idx, float* topk_weights,
    int32_t tokens, int32_t n_experts, int32_t top_k, int32_t n_group, int32_t topk_group,
    int32_t scoring, int32_t norm_topk_prob, float routed_scaling_factor) {
    if (!logits || !topk_idx || !topk_weights || tokens < 0 || n_experts <= 0 || top_k <= 0
        || top_k > n_experts || top_k > helium_ds::DS_MAX_TOPK || n_group <= 0
        || (n_experts % n_group) != 0 || topk_group <= 0 || topk_group > n_group || n_group > 64) {
        return -1;
    }
    if (!ds_has_device()) return 0;
    if (tokens == 0) return 1;
    const size_t smem = static_cast<size_t>(n_experts) * 2 * sizeof(float);
    helium_ds::ds_v3_route_kernel<<<static_cast<unsigned>(tokens), 256, smem, ds_stream()>>>(
        logits, bias, topk_idx, topk_weights, tokens, n_experts, top_k, n_group, topk_group,
        scoring, norm_topk_prob, routed_scaling_factor);
    return ds_status();
}

int32_t hsf_ds_argmax(const float* logits, int32_t* out_idx, int32_t vocab) {
    if (!logits || !out_idx || vocab <= 0) return -1;
    if (!ds_has_device()) return 0;
    helium_ds::ds_argmax_kernel<<<1, 256, 0, ds_stream()>>>(logits, out_idx, vocab);
    return ds_status();
}

}  // extern "C"

#endif
