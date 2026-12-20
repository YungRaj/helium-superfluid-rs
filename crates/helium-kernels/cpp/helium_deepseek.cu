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
    const size_t smem = static_cast<size_t>(v_dim) * sizeof(float);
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
    const size_t smem = static_cast<size_t>(nope_dim + rope_dim) * sizeof(float);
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

}  // extern "C"

#endif
