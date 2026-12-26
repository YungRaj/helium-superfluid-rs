// Helium Superfluid DeepSeek-V3 / DeepSeek-V4 native CUDA kernels translation unit.
// C ABI: helium_deepseek_api.h.
// Compiled by build.rs with nvcc when `cuda` is enabled without HSF_CUDA_STUBS=1, or as a C++20
// stub TU (HSF_CUDA_STUBS=1 or non-CUDA builds) returning 0 ("unsupported") with zero warnings.

#include "helium_deepseek_api.h"

#if defined(HSF_CUDA_STUBS) || (!defined(__CUDACC__) && !defined(__HIPCC__))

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

int32_t hsf_gemma_geglu_fwd(const float* g, const float* u, float* out, int64_t n) {
    (void)g; (void)u; (void)out; (void)n; return 0;
}
int32_t hsf_gemma_geglu_bwd(const float* dact, const float* g, const float* u, float* dg, float* du, int64_t n) {
    (void)dact; (void)g; (void)u; (void)dg; (void)du; (void)n; return 0;
}
int32_t hsf_gemma_softcap_fwd(float* x, int64_t n, float cap) {
    (void)x; (void)n; (void)cap; return 0;
}
int32_t hsf_gemma_softcap_bwd(const float* pre_cap, const float* dy, float* dx, int64_t n, float cap) {
    (void)pre_cap; (void)dy; (void)dx; (void)n; (void)cap; return 0;
}
int32_t hsf_gemma_attn_fwd(
    const float* q, const float* k, const float* v, float* out, float* lse_out,
    int32_t n_q, int32_t total_kv, int32_t start_pos, int32_t n_heads, int32_t n_kv_heads, int32_t head_dim,
    float scale, int32_t sliding_window, float softcap) {
    (void)q; (void)k; (void)v; (void)out; (void)lse_out; (void)n_q; (void)total_kv; (void)start_pos;
    (void)n_heads; (void)n_kv_heads; (void)head_dim; (void)scale; (void)sliding_window; (void)softcap;
    return 0;
}
int32_t hsf_gemma_attn_bwd(
    const float* q, const float* k, const float* v, const float* out, const float* lse, const float* dout,
    float* dq, float* dk, float* dv,
    int32_t n_q, int32_t total_kv, int32_t start_pos, int32_t n_heads, int32_t n_kv_heads, int32_t head_dim,
    float scale, int32_t sliding_window, float softcap) {
    (void)q; (void)k; (void)v; (void)out; (void)lse; (void)dout; (void)dq; (void)dk; (void)dv;
    (void)n_q; (void)total_kv; (void)start_pos; (void)n_heads; (void)n_kv_heads; (void)head_dim;
    (void)scale; (void)sliding_window; (void)softcap;
    return 0;
}
int32_t hsf_gemma_rmsnorm_add_fwd(
    const float* x, const float* w, float* residual, int32_t rows, int32_t dim, float eps, float post_scale) {
    (void)x; (void)w; (void)residual; (void)rows; (void)dim; (void)eps; (void)post_scale;
    return 0;
}
int32_t hsf_gemma_route_fwd(
    const float* logits, const float* per_expert_scale, int32_t* topk_idx, float* topk_weights,
    int32_t tokens, int32_t n_experts, int32_t top_k) {
    (void)logits; (void)per_expert_scale; (void)topk_idx; (void)topk_weights;
    (void)tokens; (void)n_experts; (void)top_k;
    return 0;
}
int32_t hsf_gemma_kv_scatter_pos(
    const float* k_src, const float* v_src, float* k_cache, float* v_cache, const int32_t* d_pos, int32_t row_elems) {
    (void)k_src; (void)v_src; (void)k_cache; (void)v_cache; (void)d_pos; (void)row_elems;
    return 0;
}
int32_t hsf_gemma_attn_decode_pos(
    const float* q, const float* k_cache, const float* v_cache, float* out, const int32_t* d_pos,
    int32_t n_heads, int32_t n_kv_heads, int32_t head_dim, float scale, int32_t sliding_window, float softcap) {
    (void)q; (void)k_cache; (void)v_cache; (void)out; (void)d_pos;
    (void)n_heads; (void)n_kv_heads; (void)head_dim; (void)scale; (void)sliding_window; (void)softcap;
    return 0;
}
int32_t hsf_ds_rope_interleaved_split_pos(
    const float* src, const float* inv_freq, float* nope_out, float* rope_out,
    int32_t n_heads, int32_t nope_dim, int32_t rope_dim, const int32_t* d_pos, float cs_scale) {
    (void)src; (void)inv_freq; (void)nope_out; (void)rope_out;
    (void)n_heads; (void)nope_dim; (void)rope_dim; (void)d_pos; (void)cs_scale;
    return 0;
}
int32_t hsf_ds_mla_kv_scatter_pos(
    const float* kvb_src, const float* k_pe_src, float* kn_cache, float* kp_cache, float* v_cache,
    const int32_t* d_pos, int32_t n_heads, int32_t nope_dim, int32_t rope_dim, int32_t v_dim) {
    (void)kvb_src; (void)k_pe_src; (void)kn_cache; (void)kp_cache; (void)v_cache;
    (void)d_pos; (void)n_heads; (void)nope_dim; (void)rope_dim; (void)v_dim;
    return 0;
}
int32_t hsf_ds_mla_attn_decode_pos(
    const float* q_nope, const float* q_rope, const float* k_nope, const float* k_pe, const float* v,
    float* out, const int32_t* d_pos, int32_t n_heads, int32_t n_kv_heads,
    int32_t nope_dim, int32_t rope_dim, int32_t v_dim, float scale) {
    (void)q_nope; (void)q_rope; (void)k_nope; (void)k_pe; (void)v; (void)out; (void)d_pos;
    (void)n_heads; (void)n_kv_heads; (void)nope_dim; (void)rope_dim; (void)v_dim; (void)scale;
    return 0;
}
int32_t hsf_kv_f32_to_fp8_scatter_pos(
    const float* k_src, const float* v_src, uint8_t* k_fp8_cache, uint8_t* v_fp8_cache,
    const int32_t* d_pos, int32_t row_elems) {
    (void)k_src; (void)v_src; (void)k_fp8_cache; (void)v_fp8_cache; (void)d_pos; (void)row_elems;
    return 0;
}
int32_t hsf_gemma_attn_decode_pos_fp8(
    const float* q, const uint8_t* k_fp8_cache, const uint8_t* v_fp8_cache, float* out, const int32_t* d_pos,
    int32_t n_heads, int32_t n_kv_heads, int32_t head_dim, float scale, int32_t sliding_window, float softcap) {
    (void)q; (void)k_fp8_cache; (void)v_fp8_cache; (void)out; (void)d_pos;
    (void)n_heads; (void)n_kv_heads; (void)head_dim; (void)scale; (void)sliding_window; (void)softcap;
    return 0;
}

}  // extern "C"

#else

#include "helium_gpu_compat.h"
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
    helium_ds::ds_argmax_kernel<<<1, 1024, 0, ds_stream()>>>(logits, out_idx, vocab);
    return ds_status();
}

}  // extern "C"

namespace {

__global__ void gemma_geglu_fwd_kernel(const float* __restrict__ g, const float* __restrict__ u, float* __restrict__ out, int64_t n) {
    const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;
    constexpr float SQRT_2_OVER_PI = 0.7978845608028654f;
    const float gv = g[i];
    const float inner = SQRT_2_OVER_PI * (gv + 0.044715f * gv * gv * gv);
    out[i] = 0.5f * gv * (1.0f + tanhf(inner)) * u[i];
}

__global__ void gemma_geglu_bwd_kernel(const float* __restrict__ dact, const float* __restrict__ g, const float* __restrict__ u,
                                       float* __restrict__ dg, float* __restrict__ du, int64_t n) {
    const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;
    constexpr float SQRT_2_OVER_PI = 0.7978845608028654f;
    const float gv = g[i];
    const float uv = u[i];
    const float d = dact[i];
    const float inner = SQRT_2_OVER_PI * (gv + 0.044715f * gv * gv * gv);
    const float t = tanhf(inner);
    const float gelu = 0.5f * gv * (1.0f + t);
    const float dgelu = 0.5f * (1.0f + t) + 0.5f * gv * (1.0f - t * t) * SQRT_2_OVER_PI * (1.0f + 3.0f * 0.044715f * gv * gv);
    dg[i] = d * uv * dgelu;
    du[i] = d * gelu;
}

__global__ void gemma_softcap_fwd_kernel(float* __restrict__ x, int64_t n, float cap, float inv_cap) {
    const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;
    x[i] = cap * tanhf(x[i] * inv_cap);
}

__global__ void gemma_softcap_bwd_kernel(const float* __restrict__ pre_cap, const float* __restrict__ dy, float* __restrict__ dx,
                                         int64_t n, float inv_cap) {
    const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float t = tanhf(pre_cap[i] * inv_cap);
    dx[i] = dy[i] * (1.0f - t * t);
}

__device__ __forceinline__ float gemma_warp_sum(float v) {
    for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffffu, v, off);
    return __shfl_sync(0xffffffffu, v, 0);
}

// Multi-warp FlashDecoding kernel for single-token decode (n_q == 1, kv_len >= 32, head_dim <= 512):
// 8 warps/block (256 threads), 1 block per query head; warps split the KV sequence in parallel and merge
// via exact online softmax in shared memory (16 KiB/block).
__global__ void gemma_attn_decode_kernel(
    const float* __restrict__ q, const float* __restrict__ k, const float* __restrict__ v,
    float* __restrict__ out,
    int32_t total_kv, int32_t start_pos, int32_t n_heads, int32_t n_kv_heads, int32_t head_dim,
    float scale, int32_t sliding_window, float softcap) {
    const int head = static_cast<int>(blockIdx.x);
    const int qi = static_cast<int>(blockIdx.y);
    if (head >= n_heads) return;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int groups = n_heads / n_kv_heads;
    const int kvh = head / groups;
    const int q_pos = start_pos + qi;
    const int kv_end = (q_pos + 1 < total_kv) ? (q_pos + 1) : total_kv;
    const int kv_start = (sliding_window > 0 && kv_end > sliding_window) ? (kv_end - sliding_window) : 0;

    const size_t q_off = (static_cast<size_t>(qi) * n_heads + head) * head_dim;
    const float* qr = q + q_off;
    float q_reg[16];
    float acc[16];
    const int n_iters = (head_dim + 31) >> 5;
    #pragma unroll
    for (int r = 0; r < 16; ++r) {
        if (r < n_iters) {
            const int d = r * 32 + lane;
            q_reg[r] = (d < head_dim) ? qr[d] : 0.0f;
            acc[r] = 0.0f;
        }
    }

    float m = -INFINITY;
    float l = 0.0f;
    const float inv_cap = (softcap > 0.0f) ? (1.0f / softcap) : 0.0f;

    for (int j = kv_start + warp; j < kv_end; j += 8) {
        const size_t kv_off = (static_cast<size_t>(j) * n_kv_heads + kvh) * head_dim;
        const float* kr = k + kv_off;
        const float* vr = v + kv_off;
        float dot = 0.0f;
        #pragma unroll
        for (int r = 0; r < 16; ++r) {
            if (r < n_iters) {
                const int d = r * 32 + lane;
                if (d < head_dim) dot += q_reg[r] * kr[d];
            }
        }
        float s = gemma_warp_sum(dot) * scale;
        if (softcap > 0.0f) s = softcap * tanhf(s * inv_cap);
        const float m_new = fmaxf(m, s);
        const float alpha = (m == -INFINITY) ? 0.0f : expf(m - m_new);
        const float p = expf(s - m_new);
        l = l * alpha + p;
        m = m_new;
        #pragma unroll
        for (int r = 0; r < 16; ++r) {
            if (r < n_iters) {
                const int d = r * 32 + lane;
                if (d < head_dim) acc[r] = acc[r] * alpha + p * vr[d];
            }
        }
    }

    __shared__ float sm_m[8];
    __shared__ float sm_l[8];
    __shared__ float sm_acc[8 * 512];
    if (lane == 0) {
        sm_m[warp] = m;
        sm_l[warp] = l;
    }
    #pragma unroll
    for (int r = 0; r < 16; ++r) {
        if (r < n_iters) {
            const int d = r * 32 + lane;
            if (d < head_dim) sm_acc[warp * 512 + d] = acc[r];
        }
    }
    __syncthreads();

    if (warp == 0) {
        float m_all = -INFINITY;
        #pragma unroll
        for (int w = 0; w < 8; ++w) m_all = fmaxf(m_all, sm_m[w]);
        float w_scale[8];
        float l_all = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) {
            const float sc = (sm_m[w] == -INFINITY) ? 0.0f : expf(sm_m[w] - m_all);
            w_scale[w] = sc;
            l_all += sm_l[w] * sc;
        }
        const float inv_l = (l_all > 0.0f) ? (1.0f / l_all) : 0.0f;
        float* orow = out + q_off;
        #pragma unroll
        for (int r = 0; r < 16; ++r) {
            if (r < n_iters) {
                const int d = r * 32 + lane;
                if (d < head_dim) {
                    float sum_v = 0.0f;
                    #pragma unroll
                    for (int w = 0; w < 8; ++w) sum_v += sm_acc[w * 512 + d] * w_scale[w];
                    orow[d] = sum_v * inv_l;
                }
            }
        }
    }
}

// Vectorized float4 multi-warp FlashDecoding for Gemma head_dim in {256, 512}:
// 1 block per query head, NWARPS warps split KV positions with coalesced 128-bit float4 loads.
template <int HD, int NWARPS>
__global__ void __launch_bounds__(NWARPS * 32) gemma_attn_decode_kernel_vec(
    const float* __restrict__ q, const float* __restrict__ k, const float* __restrict__ v,
    float* __restrict__ out,
    int32_t total_kv, int32_t start_pos, int32_t n_heads, int32_t n_kv_heads,
    float scale, int32_t sliding_window, float softcap) {
    constexpr int VEC = HD / 128;  // 2 for HD=256, 4 for HD=512
    const int head = static_cast<int>(blockIdx.x);
    const int qi = static_cast<int>(blockIdx.y);
    if (head >= n_heads) return;
    const int warp = static_cast<int>(threadIdx.x >> 5);
    const int lane = static_cast<int>(threadIdx.x & 31);
    const int groups = n_heads / n_kv_heads;
    const int kvh = head / groups;
    const int q_pos = start_pos + qi;
    const int kv_end = (q_pos + 1 < total_kv) ? (q_pos + 1) : total_kv;
    const int kv_start = (sliding_window > 0 && kv_end > sliding_window) ? (kv_end - sliding_window) : 0;

    const size_t q_off = (static_cast<size_t>(qi) * n_heads + head) * HD;
    const float4* q4 = reinterpret_cast<const float4*>(q + q_off);
    float4 q_reg[VEC];
    float4 acc[VEC];
    #pragma unroll
    for (int r = 0; r < VEC; ++r) {
        q_reg[r] = __ldg(&q4[r * 32 + lane]);
        acc[r] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    }

    float m = -INFINITY;
    float l = 0.0f;
    const float inv_cap = (softcap > 0.0f) ? (1.0f / softcap) : 0.0f;

    for (int j = kv_start + warp; j < kv_end; j += NWARPS) {
        const size_t kv_off = (static_cast<size_t>(j) * n_kv_heads + kvh) * HD;
        const float4* k4 = reinterpret_cast<const float4*>(k + kv_off);
        const float4* v4 = reinterpret_cast<const float4*>(v + kv_off);
        float dot = 0.0f;
        #pragma unroll
        for (int r = 0; r < VEC; ++r) {
            const float4 kv = __ldg(&k4[r * 32 + lane]);
            dot = fmaf(q_reg[r].x, kv.x, dot);
            dot = fmaf(q_reg[r].y, kv.y, dot);
            dot = fmaf(q_reg[r].z, kv.z, dot);
            dot = fmaf(q_reg[r].w, kv.w, dot);
        }
        float s = gemma_warp_sum(dot) * scale;
        if (softcap > 0.0f) s = softcap * tanhf(s * inv_cap);
        const float m_new = fmaxf(m, s);
        const float alpha = (m == -INFINITY) ? 0.0f : expf(m - m_new);
        const float p = expf(s - m_new);
        l = l * alpha + p;
        m = m_new;
        #pragma unroll
        for (int r = 0; r < VEC; ++r) {
            const float4 vv = __ldg(&v4[r * 32 + lane]);
            acc[r].x = fmaf(p, vv.x, acc[r].x * alpha);
            acc[r].y = fmaf(p, vv.y, acc[r].y * alpha);
            acc[r].z = fmaf(p, vv.z, acc[r].z * alpha);
            acc[r].w = fmaf(p, vv.w, acc[r].w * alpha);
        }
    }

    __shared__ float sm_m[NWARPS];
    __shared__ float sm_l[NWARPS];
    __shared__ float4 sm_acc[NWARPS * (HD / 4)];
    if (lane == 0) {
        sm_m[warp] = m;
        sm_l[warp] = l;
    }
    #pragma unroll
    for (int r = 0; r < VEC; ++r) {
        sm_acc[warp * (HD / 4) + r * 32 + lane] = acc[r];
    }
    __syncthreads();

    if (warp == 0) {
        float m_all = -INFINITY;
        #pragma unroll
        for (int w = 0; w < NWARPS; ++w) m_all = fmaxf(m_all, sm_m[w]);
        float w_scale[NWARPS];
        float l_all = 0.0f;
        #pragma unroll
        for (int w = 0; w < NWARPS; ++w) {
            const float sc = (sm_m[w] == -INFINITY) ? 0.0f : expf(sm_m[w] - m_all);
            w_scale[w] = sc;
            l_all += sm_l[w] * sc;
        }
        const float inv_l = (l_all > 0.0f) ? (1.0f / l_all) : 0.0f;
        float4* out4 = reinterpret_cast<float4*>(out + q_off);
        #pragma unroll
        for (int r = 0; r < VEC; ++r) {
            float4 sv = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            #pragma unroll
            for (int w = 0; w < NWARPS; ++w) {
                const float4 a = sm_acc[w * (HD / 4) + r * 32 + lane];
                const float sc = w_scale[w];
                sv.x = fmaf(a.x, sc, sv.x);
                sv.y = fmaf(a.y, sc, sv.y);
                sv.z = fmaf(a.z, sc, sv.z);
                sv.w = fmaf(a.w, sc, sv.w);
            }
            out4[r * 32 + lane] = make_float4(sv.x * inv_l, sv.y * inv_l, sv.z * inv_l, sv.w * inv_l);
        }
    }
}

// Fused RMSNorm + residual add + optional post-scale:
// residual[r, d] = (residual[r, d] + rmsnorm(x[r], w)[d]) * post_scale.
__global__ void __launch_bounds__(256) gemma_rmsnorm_add_fwd_kernel(
    const float* __restrict__ x, const float* __restrict__ w, float* __restrict__ residual,
    int32_t rows, int32_t dim, float eps, float post_scale) {
    const int row = static_cast<int>(blockIdx.x);
    if (row >= rows) return;
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const float* xr = x + static_cast<size_t>(row) * dim;
    float* rr = residual + static_cast<size_t>(row) * dim;

    float sum_sq = 0.0f;
    if ((dim & 3) == 0) {
        const int dim4 = dim >> 2;
        const float4* x4 = reinterpret_cast<const float4*>(xr);
        for (int i = tid; i < dim4; i += 256) {
            const float4 v = __ldg(&x4[i]);
            sum_sq = fmaf(v.x, v.x, sum_sq);
            sum_sq = fmaf(v.y, v.y, sum_sq);
            sum_sq = fmaf(v.z, v.z, sum_sq);
            sum_sq = fmaf(v.w, v.w, sum_sq);
        }
    } else {
        for (int i = tid; i < dim; i += 256) {
            const float v = __ldg(&xr[i]);
            sum_sq = fmaf(v, v, sum_sq);
        }
    }
    sum_sq = gemma_warp_sum(sum_sq);
    __shared__ float sm[8];
    if (lane == 0) sm[warp] = sum_sq;
    __syncthreads();
    if (warp == 0) {
        float tot = (lane < 8) ? sm[lane] : 0.0f;
        tot = gemma_warp_sum(tot);
        if (lane == 0) sm[0] = rsqrtf(tot / static_cast<float>(dim) + eps);
    }
    __syncthreads();
    const float inv_rms = sm[0];

    if ((dim & 3) == 0) {
        const int dim4 = dim >> 2;
        const float4* x4 = reinterpret_cast<const float4*>(xr);
        const float4* w4 = w ? reinterpret_cast<const float4*>(w) : nullptr;
        float4* r4 = reinterpret_cast<float4*>(rr);
        for (int i = tid; i < dim4; i += 256) {
            const float4 xv = __ldg(&x4[i]);
            const float4 wv = w4 ? __ldg(&w4[i]) : make_float4(1.0f, 1.0f, 1.0f, 1.0f);
            const float4 rv = r4[i];
            r4[i] = make_float4(
                (rv.x + xv.x * inv_rms * wv.x) * post_scale,
                (rv.y + xv.y * inv_rms * wv.y) * post_scale,
                (rv.z + xv.z * inv_rms * wv.z) * post_scale,
                (rv.w + xv.w * inv_rms * wv.w) * post_scale);
        }
    } else {
        for (int i = tid; i < dim; i += 256) {
            const float wv = w ? __ldg(&w[i]) : 1.0f;
            rr[i] = (rr[i] + __ldg(&xr[i]) * inv_rms * wv) * post_scale;
        }
    }
}

// GPU-resident Gemma 4 MoE router: 1 warp (32 threads) per token, zero D2H sync.
// Supports n_experts <= 512, top_k <= 32.
__global__ void __launch_bounds__(32) gemma_route_fwd_kernel(
    const float* __restrict__ logits, const float* __restrict__ per_expert_scale,
    int32_t* __restrict__ topk_idx, float* __restrict__ topk_weights,
    int32_t tokens, int32_t n_experts, int32_t top_k) {
    const int t = static_cast<int>(blockIdx.x);
    if (t >= tokens) return;
    const int lane = static_cast<int>(threadIdx.x & 31);
    const float* row = logits + static_cast<size_t>(t) * n_experts;

    __shared__ float sm_p[512];
    __shared__ int32_t sm_sel_idx[32];
    __shared__ float sm_sel_p[32];

    float mx = -INFINITY;
    for (int e = lane; e < n_experts; e += 32) {
        mx = fmaxf(mx, __ldg(&row[e]));
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, off));
    }

    float sum = 0.0f;
    for (int e = lane; e < n_experts; e += 32) {
        const float p = expf(__ldg(&row[e]) - mx);
        sm_p[e] = p;
        sum += p;
    }
    sum = gemma_warp_sum(sum);
    const float inv_sum = (sum > 0.0f) ? (1.0f / sum) : 0.0f;
    for (int e = lane; e < n_experts; e += 32) {
        sm_p[e] *= inv_sum;
    }
    __syncwarp();

    float top_sum = 0.0f;
    for (int k = 0; k < top_k; ++k) {
        float best_v = -1.0f;
        int best_e = n_experts;
        for (int e = lane; e < n_experts; e += 32) {
            const float v = sm_p[e];
            if (v > best_v || (v == best_v && e < best_e)) {
                best_v = v;
                best_e = e;
            }
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, best_v, off);
            const int oe = __shfl_xor_sync(0xffffffffu, best_e, off);
            if (ov > best_v || (ov == best_v && oe < best_e)) {
                best_v = ov;
                best_e = oe;
            }
        }
        if (lane == 0) {
            sm_sel_idx[k] = best_e;
            sm_sel_p[k] = best_v;
            sm_p[best_e] = -2.0f;
            top_sum += best_v;
        }
        __syncwarp();
    }
    top_sum = __shfl_sync(0xffffffffu, top_sum, 0);
    const float inv_top = 1.0f / fmaxf(top_sum, 1e-20f);
    if (lane < top_k) {
        const int32_t eid = sm_sel_idx[lane];
        const float esc = per_expert_scale ? __ldg(&per_expert_scale[eid]) : 1.0f;
        topk_idx[static_cast<size_t>(t) * top_k + lane] = eid;
        topk_weights[static_cast<size_t>(t) * top_k + lane] = (sm_sel_p[lane] * inv_top) * esc;
    }
}

// Graph-capturable KV scatter: writes k_src/v_src [row_elems] into k_cache/v_cache at row *d_pos.
__global__ void __launch_bounds__(256) gemma_kv_scatter_pos_kernel(
    const float* __restrict__ k_src, const float* __restrict__ v_src,
    float* __restrict__ k_cache, float* __restrict__ v_cache,
    const int32_t* __restrict__ d_pos, int32_t row_elems) {
    const int pos = *d_pos;
    const size_t base = static_cast<size_t>(pos) * static_cast<size_t>(row_elems);
    const int idx = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    if ((row_elems & 3) == 0) {
        const int n4 = row_elems >> 2;
        if (idx < n4) {
            reinterpret_cast<float4*>(k_cache + base)[idx] = __ldg(&reinterpret_cast<const float4*>(k_src)[idx]);
            reinterpret_cast<float4*>(v_cache + base)[idx] = __ldg(&reinterpret_cast<const float4*>(v_src)[idx]);
        }
    } else if (idx < row_elems) {
        k_cache[base + idx] = __ldg(&k_src[idx]);
        v_cache[base + idx] = __ldg(&v_src[idx]);
    }
}

// Graph-capturable vectorized float4 FlashDecoding reading position *d_pos on device (kv_end = *d_pos + 1).
template <int HD, int NWARPS>
__global__ void __launch_bounds__(NWARPS * 32) gemma_attn_decode_pos_kernel_vec(
    const float* __restrict__ q, const float* __restrict__ k, const float* __restrict__ v,
    float* __restrict__ out, const int32_t* __restrict__ d_pos,
    int32_t n_heads, int32_t n_kv_heads, float scale, int32_t sliding_window, float softcap) {
    constexpr int VEC = HD / 128;
    const int head = static_cast<int>(blockIdx.x);
    if (head >= n_heads) return;
    const int warp = static_cast<int>(threadIdx.x >> 5);
    const int lane = static_cast<int>(threadIdx.x & 31);
    const int groups = n_heads / n_kv_heads;
    const int kvh = head / groups;
    const int kv_end = (*d_pos) + 1;
    const int kv_start = (sliding_window > 0 && kv_end > sliding_window) ? (kv_end - sliding_window) : 0;

    const float4* q4 = reinterpret_cast<const float4*>(q + static_cast<size_t>(head) * HD);
    float4 q_reg[VEC];
    float4 acc[VEC];
    #pragma unroll
    for (int r = 0; r < VEC; ++r) {
        q_reg[r] = __ldg(&q4[r * 32 + lane]);
        acc[r] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    }

    float m = -INFINITY;
    float l = 0.0f;
    const float inv_cap = (softcap > 0.0f) ? (1.0f / softcap) : 0.0f;

    for (int j = kv_start + warp; j < kv_end; j += NWARPS) {
        const size_t kv_off = (static_cast<size_t>(j) * n_kv_heads + kvh) * HD;
        const float4* k4 = reinterpret_cast<const float4*>(k + kv_off);
        const float4* v4 = reinterpret_cast<const float4*>(v + kv_off);
        float dot = 0.0f;
        #pragma unroll
        for (int r = 0; r < VEC; ++r) {
            const float4 kv = __ldg(&k4[r * 32 + lane]);
            dot = fmaf(q_reg[r].x, kv.x, dot);
            dot = fmaf(q_reg[r].y, kv.y, dot);
            dot = fmaf(q_reg[r].z, kv.z, dot);
            dot = fmaf(q_reg[r].w, kv.w, dot);
        }
        float s = gemma_warp_sum(dot) * scale;
        if (softcap > 0.0f) s = softcap * tanhf(s * inv_cap);
        const float m_new = fmaxf(m, s);
        const float alpha = (m == -INFINITY) ? 0.0f : expf(m - m_new);
        const float p = expf(s - m_new);
        l = l * alpha + p;
        m = m_new;
        #pragma unroll
        for (int r = 0; r < VEC; ++r) {
            const float4 vv = __ldg(&v4[r * 32 + lane]);
            acc[r].x = fmaf(p, vv.x, acc[r].x * alpha);
            acc[r].y = fmaf(p, vv.y, acc[r].y * alpha);
            acc[r].z = fmaf(p, vv.z, acc[r].z * alpha);
            acc[r].w = fmaf(p, vv.w, acc[r].w * alpha);
        }
    }

    __shared__ float sm_m[NWARPS];
    __shared__ float sm_l[NWARPS];
    __shared__ float4 sm_acc[NWARPS * (HD / 4)];
    if (lane == 0) {
        sm_m[warp] = m;
        sm_l[warp] = l;
    }
    #pragma unroll
    for (int r = 0; r < VEC; ++r) {
        sm_acc[warp * (HD / 4) + r * 32 + lane] = acc[r];
    }
    __syncthreads();

    if (warp == 0) {
        float m_all = -INFINITY;
        #pragma unroll
        for (int w = 0; w < NWARPS; ++w) m_all = fmaxf(m_all, sm_m[w]);
        float w_scale[NWARPS];
        float l_all = 0.0f;
        #pragma unroll
        for (int w = 0; w < NWARPS; ++w) {
            const float sc = (sm_m[w] == -INFINITY) ? 0.0f : expf(sm_m[w] - m_all);
            w_scale[w] = sc;
            l_all += sm_l[w] * sc;
        }
        const float inv_l = (l_all > 0.0f) ? (1.0f / l_all) : 0.0f;
        float4* out4 = reinterpret_cast<float4*>(out + static_cast<size_t>(head) * HD);
        #pragma unroll
        for (int r = 0; r < VEC; ++r) {
            float4 sv = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            #pragma unroll
            for (int w = 0; w < NWARPS; ++w) {
                const float4 a = sm_acc[w * (HD / 4) + r * 32 + lane];
                const float sc = w_scale[w];
                sv.x = fmaf(a.x, sc, sv.x);
                sv.y = fmaf(a.y, sc, sv.y);
                sv.z = fmaf(a.z, sc, sv.z);
                sv.w = fmaf(a.w, sc, sv.w);
            }
            out4[r * 32 + lane] = make_float4(sv.x * inv_l, sv.y * inv_l, sv.z * inv_l, sv.w * inv_l);
        }
    }
}

__global__ void __launch_bounds__(256) gemma_attn_decode_pos_kernel(
    const float* __restrict__ q, const float* __restrict__ k, const float* __restrict__ v,
    float* __restrict__ out, const int32_t* __restrict__ d_pos,
    int32_t n_heads, int32_t n_kv_heads, int32_t head_dim, float scale, int32_t sliding_window, float softcap) {
    const int head = static_cast<int>(blockIdx.x);
    if (head >= n_heads) return;
    const int warp = static_cast<int>(threadIdx.x >> 5);
    const int lane = static_cast<int>(threadIdx.x & 31);
    const int groups = n_heads / n_kv_heads;
    const int kvh = head / groups;
    const int kv_end = (*d_pos) + 1;
    const int kv_start = (sliding_window > 0 && kv_end > sliding_window) ? (kv_end - sliding_window) : 0;

    const float* qr = q + static_cast<size_t>(head) * head_dim;
    float q_reg[16];
    float acc[16];
    const int n_iters = (head_dim + 31) >> 5;
    #pragma unroll
    for (int r = 0; r < 16; ++r) {
        if (r < n_iters) {
            const int d = r * 32 + lane;
            q_reg[r] = (d < head_dim) ? __ldg(&qr[d]) : 0.0f;
            acc[r] = 0.0f;
        }
    }
    float m = -INFINITY;
    float l = 0.0f;
    const float inv_cap = (softcap > 0.0f) ? (1.0f / softcap) : 0.0f;
    for (int j = kv_start + warp; j < kv_end; j += 8) {
        const size_t kv_off = (static_cast<size_t>(j) * n_kv_heads + kvh) * head_dim;
        const float* kr = k + kv_off;
        const float* vr = v + kv_off;
        float dot = 0.0f;
        #pragma unroll
        for (int r = 0; r < 16; ++r) {
            if (r < n_iters) {
                const int d = r * 32 + lane;
                if (d < head_dim) dot += q_reg[r] * __ldg(&kr[d]);
            }
        }
        float s = gemma_warp_sum(dot) * scale;
        if (softcap > 0.0f) s = softcap * tanhf(s * inv_cap);
        const float m_new = fmaxf(m, s);
        const float alpha = (m == -INFINITY) ? 0.0f : expf(m - m_new);
        const float p = expf(s - m_new);
        l = l * alpha + p;
        m = m_new;
        #pragma unroll
        for (int r = 0; r < 16; ++r) {
            if (r < n_iters) {
                const int d = r * 32 + lane;
                if (d < head_dim) acc[r] = acc[r] * alpha + p * __ldg(&vr[d]);
            }
        }
    }
    __shared__ float sm_m[8];
    __shared__ float sm_l[8];
    __shared__ float sm_acc[8 * 512];
    if (lane == 0) { sm_m[warp] = m; sm_l[warp] = l; }
    #pragma unroll
    for (int r = 0; r < 16; ++r) {
        if (r < n_iters) {
            const int d = r * 32 + lane;
            if (d < head_dim) sm_acc[warp * 512 + d] = acc[r];
        }
    }
    __syncthreads();
    if (warp == 0) {
        float m_all = -INFINITY;
        #pragma unroll
        for (int w = 0; w < 8; ++w) m_all = fmaxf(m_all, sm_m[w]);
        float w_scale[8];
        float l_all = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) {
            const float sc = (sm_m[w] == -INFINITY) ? 0.0f : expf(sm_m[w] - m_all);
            w_scale[w] = sc;
            l_all += sm_l[w] * sc;
        }
        const float inv_l = (l_all > 0.0f) ? (1.0f / l_all) : 0.0f;
        float* orow = out + static_cast<size_t>(head) * head_dim;
        #pragma unroll
        for (int r = 0; r < 16; ++r) {
            if (r < n_iters) {
                const int d = r * 32 + lane;
                if (d < head_dim) {
                    float sum_v = 0.0f;
                    #pragma unroll
                    for (int w = 0; w < 8; ++w) sum_v += sm_acc[w * 512 + d] * w_scale[w];
                    orow[d] = sum_v * inv_l;
                }
            }
        }
    }
}

// 4 warps/block (128 threads), 1 warp per (q_tok, head), register-resident for head_dim <= 512.
__global__ void gemma_attn_fwd_kernel(
    const float* __restrict__ q, const float* __restrict__ k, const float* __restrict__ v,
    float* __restrict__ out, float* __restrict__ lse_out,
    int32_t n_q, int32_t total_kv, int32_t start_pos, int32_t n_heads, int32_t n_kv_heads, int32_t head_dim,
    float scale, int32_t sliding_window, float softcap) {
    const int warp_in_blk = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * 4 + warp_in_blk;
    if (row >= n_q * n_heads) return;
    const int t = row / n_heads;
    const int head = row % n_heads;
    const int groups = n_heads / n_kv_heads;
    const int kvh = head / groups;
    const int qpos = start_pos + t;
    const int kv_end = (qpos + 1 < total_kv) ? (qpos + 1) : total_kv;
    const int kv_start = (sliding_window > 0 && kv_end > sliding_window) ? (kv_end - sliding_window) : 0;

    const float* qr = q + static_cast<size_t>(row) * head_dim;
    float q_reg[16];
    float acc[16];
    const int n_iters = (head_dim + 31) >> 5;
    #pragma unroll
    for (int r = 0; r < 16; ++r) {
        if (r < n_iters) {
            const int d = r * 32 + lane;
            q_reg[r] = (d < head_dim) ? qr[d] : 0.0f;
            acc[r] = 0.0f;
        }
    }

    float m = -INFINITY;
    float l = 0.0f;
    const float inv_cap = (softcap > 0.0f) ? (1.0f / softcap) : 0.0f;

    for (int j = kv_start; j < kv_end; ++j) {
        const size_t kv_off = (static_cast<size_t>(j) * n_kv_heads + kvh) * head_dim;
        const float* kr = k + kv_off;
        const float* vr = v + kv_off;
        float dot = 0.0f;
        #pragma unroll
        for (int r = 0; r < 16; ++r) {
            if (r < n_iters) {
                const int d = r * 32 + lane;
                if (d < head_dim) dot += q_reg[r] * kr[d];
            }
        }
        float s = gemma_warp_sum(dot) * scale;
        if (softcap > 0.0f) s = softcap * tanhf(s * inv_cap);
        const float m_new = fmaxf(m, s);
        const float alpha = (m == -INFINITY) ? 0.0f : expf(m - m_new);
        const float p = expf(s - m_new);
        l = l * alpha + p;
        m = m_new;
        #pragma unroll
        for (int r = 0; r < 16; ++r) {
            if (r < n_iters) {
                const int d = r * 32 + lane;
                if (d < head_dim) acc[r] = acc[r] * alpha + p * vr[d];
            }
        }
    }

    const float inv_l = (l > 0.0f) ? (1.0f / l) : 0.0f;
    float* orow = out + static_cast<size_t>(row) * head_dim;
    #pragma unroll
    for (int r = 0; r < 16; ++r) {
        if (r < n_iters) {
            const int d = r * 32 + lane;
            if (d < head_dim) orow[d] = acc[r] * inv_l;
        }
    }
    if (lse_out && lane == 0) {
        lse_out[row] = (l > 0.0f) ? (m + logf(l)) : -INFINITY;
    }
}

__global__ void gemma_attn_bwd_kernel(
    const float* __restrict__ q, const float* __restrict__ k, const float* __restrict__ v,
    const float* __restrict__ out, const float* __restrict__ lse, const float* __restrict__ dout,
    float* __restrict__ dq, float* __restrict__ dk, float* __restrict__ dv,
    int32_t n_q, int32_t total_kv, int32_t start_pos, int32_t n_heads, int32_t n_kv_heads, int32_t head_dim,
    float scale, int32_t sliding_window, float softcap) {
    const int warp_in_blk = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * 4 + warp_in_blk;
    if (row >= n_q * n_heads) return;
    const int t = row / n_heads;
    const int head = row % n_heads;
    const int groups = n_heads / n_kv_heads;
    const int kvh = head / groups;
    const int qpos = start_pos + t;
    const int kv_end = (qpos + 1 < total_kv) ? (qpos + 1) : total_kv;
    const int kv_start = (sliding_window > 0 && kv_end > sliding_window) ? (kv_end - sliding_window) : 0;

    const size_t q_off = static_cast<size_t>(row) * head_dim;
    const float* qr = q + q_off;
    const float* orow = out + q_off;
    const float* dor = dout + q_off;
    float q_reg[16];
    float do_reg[16];
    float dq_reg[16];
    const int n_iters = (head_dim + 31) >> 5;
    float dot_o = 0.0f;
    #pragma unroll
    for (int r = 0; r < 16; ++r) {
        if (r < n_iters) {
            const int d = r * 32 + lane;
            const float qv = (d < head_dim) ? qr[d] : 0.0f;
            const float dov = (d < head_dim) ? dor[d] : 0.0f;
            const float ov = (d < head_dim) ? orow[d] : 0.0f;
            q_reg[r] = qv;
            do_reg[r] = dov;
            dq_reg[r] = 0.0f;
            dot_o += dov * ov;
        }
    }
    const float D = gemma_warp_sum(dot_o);
    const float inv_cap = (softcap > 0.0f) ? (1.0f / softcap) : 0.0f;

    float lse_val = 0.0f;
    if (lse) {
        lse_val = lse[row];
    } else {
        float m = -INFINITY;
        float sum = 0.0f;
        for (int j = kv_start; j < kv_end; ++j) {
            const float* kr = k + (static_cast<size_t>(j) * n_kv_heads + kvh) * head_dim;
            float dot = 0.0f;
            #pragma unroll
            for (int r = 0; r < 16; ++r) {
                if (r < n_iters) {
                    const int d = r * 32 + lane;
                    if (d < head_dim) dot += q_reg[r] * kr[d];
                }
            }
            float s = gemma_warp_sum(dot) * scale;
            if (softcap > 0.0f) s = softcap * tanhf(s * inv_cap);
            const float m_new = fmaxf(m, s);
            sum = sum * ((m == -INFINITY) ? 0.0f : expf(m - m_new)) + expf(s - m_new);
            m = m_new;
        }
        lse_val = (sum > 0.0f) ? (m + logf(sum)) : -INFINITY;
    }

    for (int j = kv_start; j < kv_end; ++j) {
        const size_t kv_off = (static_cast<size_t>(j) * n_kv_heads + kvh) * head_dim;
        const float* kr = k + kv_off;
        const float* vr = v + kv_off;
        float dot_qk = 0.0f;
        float dot_dv = 0.0f;
        #pragma unroll
        for (int r = 0; r < 16; ++r) {
            if (r < n_iters) {
                const int d = r * 32 + lane;
                if (d < head_dim) {
                    dot_qk += q_reg[r] * kr[d];
                    dot_dv += do_reg[r] * vr[d];
                }
            }
        }
        const float s_raw = gemma_warp_sum(dot_qk) * scale;
        const float dp = gemma_warp_sum(dot_dv);
        const float s = (softcap > 0.0f) ? (softcap * tanhf(s_raw * inv_cap)) : s_raw;
        const float p = expf(s - lse_val);
        float ds = p * (dp - D);
        if (softcap > 0.0f) {
            const float th = tanhf(s_raw * inv_cap);
            ds *= (1.0f - th * th);
        }
        const float ds_sc = ds * scale;
        float* dkr = dk + kv_off;
        float* dvr = dv + kv_off;
        #pragma unroll
        for (int r = 0; r < 16; ++r) {
            if (r < n_iters) {
                const int d = r * 32 + lane;
                if (d < head_dim) {
                    dq_reg[r] += ds_sc * kr[d];
                    atomicAdd(&dkr[d], ds_sc * q_reg[r]);
                    atomicAdd(&dvr[d], p * do_reg[r]);
                }
            }
        }
    }

    float* dqr = dq + q_off;
    #pragma unroll
    for (int r = 0; r < 16; ++r) {
        if (r < n_iters) {
            const int d = r * 32 + lane;
            if (d < head_dim) dqr[d] = dq_reg[r];
        }
    }
}

__global__ void ds_rope_interleaved_split_pos_kernel(
    const float* __restrict__ src,
    const float* __restrict__ inv_freq,
    float* __restrict__ nope_out,
    float* __restrict__ rope_out,
    int n_heads,
    int nope_dim,
    int rope_dim,
    const int32_t* __restrict__ d_pos,
    float cs_scale) {
    const int h = blockIdx.x;
    if (h >= n_heads) return;
    const int pos = *d_pos;
    const int stride = nope_dim + rope_dim;
    const float* s = src + h * stride;
    if (nope_out && nope_dim > 0) {
        float* n_dst = nope_out + h * nope_dim;
        for (int d = threadIdx.x; d < nope_dim; d += blockDim.x) {
            n_dst[d] = s[d];
        }
    }
    if (rope_out && rope_dim > 0) {
        float* r_dst = rope_out + h * rope_dim;
        const float* r_src = s + nope_dim;
        const int half = rope_dim >> 1;
        if (inv_freq) {
            for (int i = threadIdx.x; i < half; i += blockDim.x) {
                const float ang = static_cast<float>(pos) * inv_freq[i];
                const float c = cosf(ang) * cs_scale;
                const float sn = sinf(ang) * cs_scale;
                const float x0 = r_src[2 * i];
                const float x1 = r_src[2 * i + 1];
                r_dst[2 * i] = x0 * c - x1 * sn;
                r_dst[2 * i + 1] = x0 * sn + x1 * c;
            }
        } else {
            for (int d = threadIdx.x; d < rope_dim; d += blockDim.x) {
                r_dst[d] = r_src[d] * cs_scale;
            }
        }
    }
}

__global__ void ds_mla_kv_scatter_pos_kernel(
    const float* __restrict__ kvb_src,
    const float* __restrict__ k_pe_src,
    float* __restrict__ kn_cache,
    float* __restrict__ kp_cache,
    float* __restrict__ v_cache,
    const int32_t* __restrict__ d_pos,
    int n_heads,
    int nope_dim,
    int rope_dim,
    int v_dim) {
    const int64_t pos = static_cast<int64_t>(*d_pos);
    const int tid = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    const int kn_total = n_heads * nope_dim;
    const int v_total = n_heads * v_dim;
    const int stride = nope_dim + v_dim;
    if (tid < kn_total) {
        const int h = tid / nope_dim;
        const int d = tid - h * nope_dim;
        kn_cache[pos * kn_total + tid] = kvb_src[h * stride + d];
    } else if (tid < kn_total + v_total) {
        const int idx = tid - kn_total;
        const int h = idx / v_dim;
        const int d = idx - h * v_dim;
        v_cache[pos * v_total + idx] = kvb_src[h * stride + nope_dim + d];
    } else if (k_pe_src && kp_cache && rope_dim > 0) {
        const int d = tid - kn_total - v_total;
        if (d < rope_dim) {
            kp_cache[pos * rope_dim + d] = k_pe_src[d];
        }
    }
}

__global__ void ds_mla_attn_decode_pos_kernel(
    const float* __restrict__ q_nope,
    const float* __restrict__ q_rope,
    const float* __restrict__ k_nope,
    const float* __restrict__ k_pe,
    const float* __restrict__ v,
    float* __restrict__ out,
    const int32_t* __restrict__ d_pos,
    int n_heads,
    int n_kv_heads,
    int nope_dim,
    int rope_dim,
    int v_dim,
    float scale) {
    const int h = blockIdx.x;
    if (h >= n_heads) return;
    const int kv_end = (*d_pos) + 1;
    const int kvh = (n_kv_heads == n_heads) ? h : (h / (n_heads / n_kv_heads));
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    constexpr int NWARPS = 8;

    const float* qn_row = q_nope + static_cast<int64_t>(h) * nope_dim;
    const float* qr_row = (q_rope && rope_dim > 0) ? (q_rope + static_cast<int64_t>(h) * rope_dim) : nullptr;

    float qn_reg[8];
    float qr_reg[4];
    float acc[8];
    const int n_nope_it = (nope_dim + 31) >> 5;
    const int n_rope_it = (rope_dim + 31) >> 5;
    const int n_v_it = (v_dim + 31) >> 5;
    #pragma unroll
    for (int r = 0; r < 8; ++r) {
        const int d = r * 32 + lane;
        qn_reg[r] = (r < n_nope_it && d < nope_dim) ? qn_row[d] : 0.0f;
        acc[r] = 0.0f;
    }
    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        const int d = r * 32 + lane;
        qr_reg[r] = (qr_row && r < n_rope_it && d < rope_dim) ? qr_row[d] : 0.0f;
    }

    float m_w = -INFINITY;
    float l_w = 0.0f;
    const int64_t kn_stride = static_cast<int64_t>(n_kv_heads) * nope_dim;
    const int64_t v_stride = static_cast<int64_t>(n_kv_heads) * v_dim;

    for (int kv = warp; kv < kv_end; kv += NWARPS) {
        const float* kn_r = k_nope + static_cast<int64_t>(kv) * kn_stride + static_cast<int64_t>(kvh) * nope_dim;
        float dot = 0.0f;
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            if (r < n_nope_it) {
                const int d = r * 32 + lane;
                if (d < nope_dim) dot += qn_reg[r] * kn_r[d];
            }
        }
        if (qr_row && k_pe && rope_dim > 0) {
            const float* kp_r = k_pe + static_cast<int64_t>(kv) * rope_dim;
            #pragma unroll
            for (int r = 0; r < 4; ++r) {
                if (r < n_rope_it) {
                    const int d = r * 32 + lane;
                    if (d < rope_dim) dot += qr_reg[r] * kp_r[d];
                }
            }
        }
        const float s = gemma_warp_sum(dot) * scale;
        const float m_new = fmaxf(m_w, s);
        const float alpha = (m_w == -INFINITY) ? 0.0f : expf(m_w - m_new);
        const float p = expf(s - m_new);
        l_w = l_w * alpha + p;
        m_w = m_new;
        const float* vr = v + static_cast<int64_t>(kv) * v_stride + static_cast<int64_t>(kvh) * v_dim;
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            if (r < n_v_it) {
                const int d = r * 32 + lane;
                if (d < v_dim) acc[r] = acc[r] * alpha + p * vr[d];
            }
        }
    }

    __shared__ float sm_m[NWARPS];
    __shared__ float sm_l[NWARPS];
    __shared__ float sm_o[NWARPS][256];
    if (lane == 0) {
        sm_m[warp] = m_w;
        sm_l[warp] = l_w;
    }
    #pragma unroll
    for (int r = 0; r < 8; ++r) {
        if (r < n_v_it) {
            const int d = r * 32 + lane;
            if (d < v_dim) sm_o[warp][d] = acc[r];
        }
    }
    __syncthreads();

    if (warp == 0) {
        float m_tot = -INFINITY;
        #pragma unroll
        for (int w = 0; w < NWARPS; ++w) m_tot = fmaxf(m_tot, sm_m[w]);
        float l_tot = 0.0f;
        float w_scale[NWARPS];
        #pragma unroll
        for (int w = 0; w < NWARPS; ++w) {
            w_scale[w] = (sm_l[w] > 0.0f) ? expf(sm_m[w] - m_tot) : 0.0f;
            l_tot += sm_l[w] * w_scale[w];
        }
        const float inv_l = (l_tot > 0.0f) ? (1.0f / l_tot) : 0.0f;
        float* o_row = out + static_cast<int64_t>(h) * v_dim;
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            if (r < n_v_it) {
                const int d = r * 32 + lane;
                if (d < v_dim) {
                    float sum = 0.0f;
                    #pragma unroll
                    for (int w = 0; w < NWARPS; ++w) sum += sm_o[w][d] * w_scale[w];
                    o_row[d] = sum * inv_l;
                }
            }
        }
    }
}

__device__ __forceinline__ uint8_t ds_f32_to_e4m3fn(float x) {
    if (isnan(x)) return 0x7fu;
    const uint8_t sign = (x < 0.0f) ? 0x80u : 0x00u;
    float ax = fabsf(x);
    if (ax > 448.0f) ax = 448.0f;
    if (ax < 1.953125e-3f) {  // < 2^-9 -> subnormal (step 2^-9)
        int m = __float2int_rn(ax * 512.0f);
        if (m < 0) m = 0;
        if (m > 7) m = 7;
        return sign | static_cast<uint8_t>(m);
    }
    uint32_t bits = __float_as_uint(ax);
    int exp = static_cast<int>((bits >> 23) & 0xffu) - 127;
    int e_biased = exp + 7;
    if (e_biased <= 0) {
        int m = __float2int_rn(ax * 512.0f);
        if (m > 7) return sign | 0x08u;
        return sign | static_cast<uint8_t>(m);
    }
    uint32_t mant = (bits >> 20) & 0x7u;
    uint32_t rem = bits & 0xfffffu;
    if (rem > 0x80000u || (rem == 0x80000u && (mant & 1u))) {
        mant += 1u;
        if (mant == 8u) {
            mant = 0u;
            e_biased += 1;
        }
    }
    if (e_biased > 15 || (e_biased == 15 && mant > 6u)) {
        return sign | 0x7eu;  // 448.0
    }
    return sign | static_cast<uint8_t>((e_biased << 3) | mant);
}

__device__ __forceinline__ float ds_e4m3fn_to_f32(uint8_t b) {
    const uint32_t sign = (b & 0x80u) ? 0x80000000u : 0u;
    const uint32_t exp = (b >> 3) & 0xfu;
    const uint32_t mant = b & 0x7u;
    if (exp == 0u) {
        const float v = static_cast<float>(mant) * (1.0f / 512.0f);
        return sign ? -v : v;
    }
    if (exp == 15u && mant == 7u) return 0.0f;
    const uint32_t f32_exp = (exp + 120u) << 23;
    const uint32_t f32_mant = mant << 20;
    return __uint_as_float(sign | f32_exp | f32_mant);
}

__global__ void kv_f32_to_fp8_scatter_pos_kernel(
    const float* __restrict__ k_src,
    const float* __restrict__ v_src,
    uint8_t* __restrict__ k_fp8_cache,
    uint8_t* __restrict__ v_fp8_cache,
    const int32_t* __restrict__ d_pos,
    int row_elems) {
    const int64_t base = static_cast<int64_t>(*d_pos) * row_elems;
    const int i = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (i < row_elems) {
        k_fp8_cache[base + i] = ds_f32_to_e4m3fn(k_src[i]);
        v_fp8_cache[base + i] = ds_f32_to_e4m3fn(v_src[i]);
    }
}

__global__ void gemma_attn_decode_pos_fp8_kernel(
    const float* __restrict__ q,
    const uint8_t* __restrict__ k_cache,
    const uint8_t* __restrict__ v_cache,
    float* __restrict__ out,
    const int32_t* __restrict__ d_pos,
    int n_heads,
    int n_kv_heads,
    int head_dim,
    float scale,
    int sliding_window,
    float softcap) {
    const int h = blockIdx.x;
    if (h >= n_heads) return;
    const int kv_end = (*d_pos) + 1;
    const int kv_start = (sliding_window > 0 && kv_end > sliding_window) ? (kv_end - sliding_window) : 0;
    const int group = n_heads / n_kv_heads;
    const int kvh = h / group;
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    constexpr int NWARPS = 8;

    const float* qr = q + static_cast<int64_t>(h) * head_dim;
    float q_reg[16];
    float acc[16];
    const int n_iters = (head_dim + 31) >> 5;
    #pragma unroll
    for (int r = 0; r < 16; ++r) {
        const int d = r * 32 + lane;
        q_reg[r] = (r < n_iters && d < head_dim) ? qr[d] : 0.0f;
        acc[r] = 0.0f;
    }

    float m_w = -INFINITY;
    float l_w = 0.0f;
    const float inv_cap = (softcap > 0.0f) ? (1.0f / softcap) : 0.0f;
    const int64_t kv_row_stride = static_cast<int64_t>(n_kv_heads) * head_dim;

    for (int kv = kv_start + warp; kv < kv_end; kv += NWARPS) {
        const int64_t off = static_cast<int64_t>(kv) * kv_row_stride + static_cast<int64_t>(kvh) * head_dim;
        const uint8_t* kr = k_cache + off;
        const uint8_t* vr = v_cache + off;
        float dot = 0.0f;
        #pragma unroll
        for (int r = 0; r < 16; ++r) {
            if (r < n_iters) {
                const int d = r * 32 + lane;
                if (d < head_dim) dot += q_reg[r] * ds_e4m3fn_to_f32(kr[d]);
            }
        }
        float s = gemma_warp_sum(dot) * scale;
        if (softcap > 0.0f) s = softcap * tanhf(s * inv_cap);
        const float m_new = fmaxf(m_w, s);
        const float alpha = (m_w == -INFINITY) ? 0.0f : expf(m_w - m_new);
        const float p = expf(s - m_new);
        l_w = l_w * alpha + p;
        m_w = m_new;
        #pragma unroll
        for (int r = 0; r < 16; ++r) {
            if (r < n_iters) {
                const int d = r * 32 + lane;
                if (d < head_dim) acc[r] = acc[r] * alpha + p * ds_e4m3fn_to_f32(vr[d]);
            }
        }
    }

    __shared__ float sm_m[NWARPS];
    __shared__ float sm_l[NWARPS];
    __shared__ float sm_o[NWARPS][512];
    if (lane == 0) {
        sm_m[warp] = m_w;
        sm_l[warp] = l_w;
    }
    #pragma unroll
    for (int r = 0; r < 16; ++r) {
        if (r < n_iters) {
            const int d = r * 32 + lane;
            if (d < head_dim) sm_o[warp][d] = acc[r];
        }
    }
    __syncthreads();

    if (warp == 0) {
        float m_tot = -INFINITY;
        #pragma unroll
        for (int w = 0; w < NWARPS; ++w) m_tot = fmaxf(m_tot, sm_m[w]);
        float l_tot = 0.0f;
        float w_scale[NWARPS];
        #pragma unroll
        for (int w = 0; w < NWARPS; ++w) {
            w_scale[w] = (sm_l[w] > 0.0f) ? expf(sm_m[w] - m_tot) : 0.0f;
            l_tot += sm_l[w] * w_scale[w];
        }
        const float inv_l = (l_tot > 0.0f) ? (1.0f / l_tot) : 0.0f;
        float* o_row = out + static_cast<int64_t>(h) * head_dim;
        #pragma unroll
        for (int r = 0; r < 16; ++r) {
            if (r < n_iters) {
                const int d = r * 32 + lane;
                if (d < head_dim) {
                    float sum = 0.0f;
                    #pragma unroll
                    for (int w = 0; w < NWARPS; ++w) sum += sm_o[w][d] * w_scale[w];
                    o_row[d] = sum * inv_l;
                }
            }
        }
    }
}

}  // namespace

extern "C" {

int32_t hsf_gemma_geglu_fwd(const float* g, const float* u, float* out, int64_t n) {
    if (!g || !u || !out || n < 0) return -1;
    if (!ds_has_device()) return 0;
    if (n == 0) return 1;
    const unsigned blocks = static_cast<unsigned>((n + 255) / 256);
    gemma_geglu_fwd_kernel<<<blocks, 256, 0, ds_stream()>>>(g, u, out, n);
    return ds_status();
}

int32_t hsf_gemma_geglu_bwd(const float* dact, const float* g, const float* u, float* dg, float* du, int64_t n) {
    if (!dact || !g || !u || !dg || !du || n < 0) return -1;
    if (!ds_has_device()) return 0;
    if (n == 0) return 1;
    const unsigned blocks = static_cast<unsigned>((n + 255) / 256);
    gemma_geglu_bwd_kernel<<<blocks, 256, 0, ds_stream()>>>(dact, g, u, dg, du, n);
    return ds_status();
}

int32_t hsf_gemma_softcap_fwd(float* x, int64_t n, float cap) {
    if (!x || n < 0 || cap <= 0.0f) return -1;
    if (!ds_has_device()) return 0;
    if (n == 0) return 1;
    const unsigned blocks = static_cast<unsigned>((n + 255) / 256);
    gemma_softcap_fwd_kernel<<<blocks, 256, 0, ds_stream()>>>(x, n, cap, 1.0f / cap);
    return ds_status();
}

int32_t hsf_gemma_softcap_bwd(const float* pre_cap, const float* dy, float* dx, int64_t n, float cap) {
    if (!pre_cap || !dy || !dx || n < 0 || cap <= 0.0f) return -1;
    if (!ds_has_device()) return 0;
    if (n == 0) return 1;
    const unsigned blocks = static_cast<unsigned>((n + 255) / 256);
    gemma_softcap_bwd_kernel<<<blocks, 256, 0, ds_stream()>>>(pre_cap, dy, dx, n, 1.0f / cap);
    return ds_status();
}

int32_t hsf_gemma_attn_fwd(
    const float* q, const float* k, const float* v, float* out, float* lse_out,
    int32_t n_q, int32_t total_kv, int32_t start_pos, int32_t n_heads, int32_t n_kv_heads, int32_t head_dim,
    float scale, int32_t sliding_window, float softcap) {
    if (!q || !k || !v || !out || n_q < 0 || total_kv < 0 || n_heads <= 0 || n_kv_heads <= 0
        || (n_heads % n_kv_heads) != 0 || head_dim <= 0 || head_dim > 512) return -1;
    if (!ds_has_device()) return 0;
    if (n_q == 0) return 1;
    if (lse_out == nullptr && n_q <= 65535) {
        const int last_pos = start_pos + n_q - 1;
        const int kv_end = (last_pos + 1 < total_kv) ? (last_pos + 1) : total_kv;
        const int kv_start = (sliding_window > 0 && kv_end > sliding_window) ? (kv_end - sliding_window) : 0;
        const int kv_len = kv_end - kv_start;
        const dim3 grid(static_cast<unsigned>(n_heads), static_cast<unsigned>(n_q));
        if (head_dim == 256 && kv_len >= 4) {
            if (kv_len < 128) {
                gemma_attn_decode_kernel_vec<256, 4><<<grid, 128, 0, ds_stream()>>>(
                    q, k, v, out, total_kv, start_pos, n_heads, n_kv_heads, scale, sliding_window, softcap);
            } else {
                gemma_attn_decode_kernel_vec<256, 8><<<grid, 256, 0, ds_stream()>>>(
                    q, k, v, out, total_kv, start_pos, n_heads, n_kv_heads, scale, sliding_window, softcap);
            }
            return ds_status();
        }
        if (head_dim == 512 && kv_len >= 4) {
            if (kv_len < 128) {
                gemma_attn_decode_kernel_vec<512, 4><<<grid, 128, 0, ds_stream()>>>(
                    q, k, v, out, total_kv, start_pos, n_heads, n_kv_heads, scale, sliding_window, softcap);
            } else {
                gemma_attn_decode_kernel_vec<512, 8><<<grid, 256, 0, ds_stream()>>>(
                    q, k, v, out, total_kv, start_pos, n_heads, n_kv_heads, scale, sliding_window, softcap);
            }
            return ds_status();
        }
        if (kv_len >= 16) {
            gemma_attn_decode_kernel<<<grid, 256, 0, ds_stream()>>>(
                q, k, v, out, total_kv, start_pos, n_heads, n_kv_heads, head_dim, scale, sliding_window, softcap);
            return ds_status();
        }
    }
    const int total_rows = n_q * n_heads;
    const unsigned blocks = static_cast<unsigned>((total_rows + 3) / 4);
    gemma_attn_fwd_kernel<<<blocks, 128, 0, ds_stream()>>>(
        q, k, v, out, lse_out, n_q, total_kv, start_pos, n_heads, n_kv_heads, head_dim, scale, sliding_window, softcap);
    return ds_status();
}

int32_t hsf_gemma_attn_bwd(
    const float* q, const float* k, const float* v, const float* out, const float* lse, const float* dout,
    float* dq, float* dk, float* dv,
    int32_t n_q, int32_t total_kv, int32_t start_pos, int32_t n_heads, int32_t n_kv_heads, int32_t head_dim,
    float scale, int32_t sliding_window, float softcap) {
    if (!q || !k || !v || !out || !dout || !dq || !dk || !dv || n_q < 0 || total_kv < 0
        || n_heads <= 0 || n_kv_heads <= 0 || (n_heads % n_kv_heads) != 0 || head_dim <= 0 || head_dim > 512) return -1;
    if (!ds_has_device()) return 0;
    if (n_q == 0) return 1;
    const int total_rows = n_q * n_heads;
    const unsigned blocks = static_cast<unsigned>((total_rows + 3) / 4);
    gemma_attn_bwd_kernel<<<blocks, 128, 0, ds_stream()>>>(
        q, k, v, out, lse, dout, dq, dk, dv, n_q, total_kv, start_pos, n_heads, n_kv_heads, head_dim, scale, sliding_window, softcap);
    return ds_status();
}

int32_t hsf_gemma_rmsnorm_add_fwd(
    const float* x, const float* w, float* residual, int32_t rows, int32_t dim, float eps, float post_scale) {
    if (!x || !residual || rows < 0 || dim <= 0) return -1;
    if (!ds_has_device()) return 0;
    if (rows == 0) return 1;
    gemma_rmsnorm_add_fwd_kernel<<<static_cast<unsigned>(rows), 256, 0, ds_stream()>>>(
        x, w, residual, rows, dim, eps, post_scale);
    return ds_status();
}

int32_t hsf_gemma_route_fwd(
    const float* logits, const float* per_expert_scale, int32_t* topk_idx, float* topk_weights,
    int32_t tokens, int32_t n_experts, int32_t top_k) {
    if (!logits || !topk_idx || !topk_weights || tokens < 0 || n_experts <= 0 || n_experts > 512 || top_k <= 0 || top_k > 32 || top_k > n_experts) {
        return -1;
    }
    if (!ds_has_device()) return 0;
    if (tokens == 0) return 1;
    gemma_route_fwd_kernel<<<static_cast<unsigned>(tokens), 32, 0, ds_stream()>>>(
        logits, per_expert_scale, topk_idx, topk_weights, tokens, n_experts, top_k);
    return ds_status();
}

int32_t hsf_gemma_kv_scatter_pos(
    const float* k_src, const float* v_src, float* k_cache, float* v_cache, const int32_t* d_pos, int32_t row_elems) {
    if (!k_src || !v_src || !k_cache || !v_cache || !d_pos || row_elems <= 0) return -1;
    if (!ds_has_device()) return 0;
    const int n_work = ((row_elems & 3) == 0) ? (row_elems >> 2) : row_elems;
    const unsigned blocks = static_cast<unsigned>((n_work + 255) / 256);
    gemma_kv_scatter_pos_kernel<<<blocks, 256, 0, ds_stream()>>>(k_src, v_src, k_cache, v_cache, d_pos, row_elems);
    return ds_status();
}

int32_t hsf_gemma_attn_decode_pos(
    const float* q, const float* k_cache, const float* v_cache, float* out, const int32_t* d_pos,
    int32_t n_heads, int32_t n_kv_heads, int32_t head_dim, float scale, int32_t sliding_window, float softcap) {
    if (!q || !k_cache || !v_cache || !out || !d_pos || n_heads <= 0 || n_kv_heads <= 0
        || (n_heads % n_kv_heads) != 0 || head_dim <= 0 || head_dim > 512) return -1;
    if (!ds_has_device()) return 0;
    if (head_dim == 256) {
        gemma_attn_decode_pos_kernel_vec<256, 8><<<static_cast<unsigned>(n_heads), 256, 0, ds_stream()>>>(
            q, k_cache, v_cache, out, d_pos, n_heads, n_kv_heads, scale, sliding_window, softcap);
    } else if (head_dim == 512) {
        gemma_attn_decode_pos_kernel_vec<512, 8><<<static_cast<unsigned>(n_heads), 256, 0, ds_stream()>>>(
            q, k_cache, v_cache, out, d_pos, n_heads, n_kv_heads, scale, sliding_window, softcap);
    } else {
        gemma_attn_decode_pos_kernel<<<static_cast<unsigned>(n_heads), 256, 0, ds_stream()>>>(
            q, k_cache, v_cache, out, d_pos, n_heads, n_kv_heads, head_dim, scale, sliding_window, softcap);
    }
    return ds_status();
}

int32_t hsf_ds_rope_interleaved_split_pos(
    const float* src, const float* inv_freq, float* nope_out, float* rope_out,
    int32_t n_heads, int32_t nope_dim, int32_t rope_dim, const int32_t* d_pos, float cs_scale) {
    if (!src || !d_pos || n_heads <= 0 || nope_dim < 0 || rope_dim < 0 || (rope_dim & 1) != 0) return -1;
    if (!ds_has_device()) return 0;
    ds_rope_interleaved_split_pos_kernel<<<static_cast<unsigned>(n_heads), 128, 0, ds_stream()>>>(
        src, inv_freq, nope_out, rope_out, n_heads, nope_dim, rope_dim, d_pos, cs_scale);
    return ds_status();
}

int32_t hsf_ds_mla_kv_scatter_pos(
    const float* kvb_src, const float* k_pe_src, float* kn_cache, float* kp_cache, float* v_cache,
    const int32_t* d_pos, int32_t n_heads, int32_t nope_dim, int32_t rope_dim, int32_t v_dim) {
    if (!kvb_src || !kn_cache || !v_cache || !d_pos || n_heads <= 0 || nope_dim <= 0 || v_dim <= 0 || rope_dim < 0) return -1;
    if (!ds_has_device()) return 0;
    const int total = n_heads * (nope_dim + v_dim) + rope_dim;
    const unsigned blocks = static_cast<unsigned>((total + 255) / 256);
    ds_mla_kv_scatter_pos_kernel<<<blocks, 256, 0, ds_stream()>>>(
        kvb_src, k_pe_src, kn_cache, kp_cache, v_cache, d_pos, n_heads, nope_dim, rope_dim, v_dim);
    return ds_status();
}

int32_t hsf_ds_mla_attn_decode_pos(
    const float* q_nope, const float* q_rope, const float* k_nope, const float* k_pe, const float* v,
    float* out, const int32_t* d_pos, int32_t n_heads, int32_t n_kv_heads,
    int32_t nope_dim, int32_t rope_dim, int32_t v_dim, float scale) {
    if (!q_nope || !k_nope || !v || !out || !d_pos || n_heads <= 0 || n_kv_heads <= 0
        || (n_heads % n_kv_heads) != 0 || nope_dim <= 0 || nope_dim > 256 || rope_dim < 0 || rope_dim > 128
        || v_dim <= 0 || v_dim > 256) return -1;
    if (!ds_has_device()) return 0;
    ds_mla_attn_decode_pos_kernel<<<static_cast<unsigned>(n_heads), 256, 0, ds_stream()>>>(
        q_nope, q_rope, k_nope, k_pe, v, out, d_pos, n_heads, n_kv_heads, nope_dim, rope_dim, v_dim, scale);
    return ds_status();
}

int32_t hsf_kv_f32_to_fp8_scatter_pos(
    const float* k_src, const float* v_src, uint8_t* k_fp8_cache, uint8_t* v_fp8_cache,
    const int32_t* d_pos, int32_t row_elems) {
    if (!k_src || !v_src || !k_fp8_cache || !v_fp8_cache || !d_pos || row_elems <= 0) return -1;
    if (!ds_has_device()) return 0;
    const unsigned blocks = static_cast<unsigned>((row_elems + 255) / 256);
    kv_f32_to_fp8_scatter_pos_kernel<<<blocks, 256, 0, ds_stream()>>>(
        k_src, v_src, k_fp8_cache, v_fp8_cache, d_pos, row_elems);
    return ds_status();
}

int32_t hsf_gemma_attn_decode_pos_fp8(
    const float* q, const uint8_t* k_fp8_cache, const uint8_t* v_fp8_cache, float* out, const int32_t* d_pos,
    int32_t n_heads, int32_t n_kv_heads, int32_t head_dim, float scale, int32_t sliding_window, float softcap) {
    if (!q || !k_fp8_cache || !v_fp8_cache || !out || !d_pos || n_heads <= 0 || n_kv_heads <= 0
        || (n_heads % n_kv_heads) != 0 || head_dim <= 0 || head_dim > 512) return -1;
    if (!ds_has_device()) return 0;
    gemma_attn_decode_pos_fp8_kernel<<<static_cast<unsigned>(n_heads), 256, 0, ds_stream()>>>(
        q, k_fp8_cache, v_fp8_cache, out, d_pos, n_heads, n_kv_heads, head_dim, scale, sliding_window, softcap);
    return ds_status();
}

}  // extern "C"

#endif
