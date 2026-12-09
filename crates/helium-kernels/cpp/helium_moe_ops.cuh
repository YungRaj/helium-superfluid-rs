// Helium Qwen3-MoE GPU training runtime: small CUDA kernels used by the trainer in
// crates/helium-moe/src/gpu (spec: docs/moe_qlora_design.md, section "GPU QLoRA training runtime").
//
// Included by helium_moe_ops.cu (inside an anonymous namespace, after helium_attn_mma.cuh and
// helium_qlora.cuh, whose bf16 helpers / QL_LAUNCH / ql_sgemm / QlDevBuf it reuses) and by the CPU
// warp simulator cuda_check/moe_ops_sim.cpp (HSF_ATTN_SIM), which runs the SAME kernels and the same
// self-test body (mo_selftest_body) as hsf_mo_selftest on a GPU. Device code therefore only uses
// threadIdx/blockIdx/blockDim, __syncthreads, __shfl_xor_sync and dynamic shared memory
// (HSF_MMA_DYN_SMEM); host code launches through QL_LAUNCH and touches memory through
// ql_dmalloc / ql_dfree / ql_h2d / ql_d2h.
//
// Kernels (all fp32 activations, row-major):
//  * mo_embed_kernel          x[n, H] = bf16 table[tokens[n], H] (out-of-range id -> zero row)
//  * mo_rmsnorm_fwd/bwd       y = w * x / sqrt(mean(x^2) + eps) per row; bwd dx (+)= (frozen w)
//  * mo_headnorm_rope_fwd/bwd Qwen3 per-head RMSNorm (weight [hd], optional) followed by rotate-half
//                             RoPE (cos/sin tables [seq, hd/2], optional); one warp per (token, head).
//                             Layout [tokens, heads, hd] == [B, T, H, hd]; position = token % seq.
//  * mo_add_bias              y[r, :] += b
//  * mo_swiglu_fwd/bwd        act = silu(g) * u and its backward
//  * mo_f32_to_bf16           RNE conversion (lm_head cuBLAS path)
//  * mo_ce_rows_kernel        per row: lse = logsumexp(logits), logp = logits[t] - lse (t < 0 -> 0);
//                             optionally overwrites the row with d loss / d logits =
//                             w_row * (onehot(t) - softmax) where w_row = d loss / d logp_row.
//                             Mean cross-entropy is w_row = -1 / n_valid.
//  * mo_sumsq_*               deterministic sum of squares (fp64 partials) for grad-norm clipping
//  * mo_adamw_kernel          AdamW identical to helium_moe::LoraAdamW::step (+ grad scale for clipping)
// The lm_head GEMMs (logits = hn W^T, dhn = dlogits W with W bf16 [V, H]) use cuBLAS GemmEx in
// helium_moe_ops.cu; mo_lm_*_simt is the FP32 SIMT fallback (and the path the simulator runs).

constexpr int MO_THREADS = 256;
constexpr int MO_HN_MAXP = 8;          // rotate-half pairs per lane -> head_dim <= 512
constexpr int MO_SUMSQ_BLOCKS = 1024;  // partial sums of mo_sumsq

// ------------------------------------------------------------------------------- reductions ----
// Block-wide sum / max (every thread gets the result). red: >= 32 floats of shared memory.
__device__ __forceinline__ float mo_block_sum(float v, float* red) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    if (lane == 0) red[warp] = v;
    __syncthreads();
    float s = 0.0f;
    const int nw = static_cast<int>(blockDim.x >> 5);
    for (int i = 0; i < nw; ++i) s += red[i];
    __syncthreads();
    return s;
}
__device__ __forceinline__ float mo_block_max(float v, float* red) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, off));
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    if (lane == 0) red[warp] = v;
    __syncthreads();
    float s = -INFINITY;
    const int nw = static_cast<int>(blockDim.x >> 5);
    for (int i = 0; i < nw; ++i) s = fmaxf(s, red[i]);
    __syncthreads();
    return s;
}
__device__ __forceinline__ float mo_warp_sum(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
    return v;
}

// ---------------------------------------------------------------------------------- kernels ----
__global__ void mo_embed_kernel(const uint16_t* __restrict__ table, const int* __restrict__ tokens, float* __restrict__ x,
                                int n, int H, int V) {
    const long long idx = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= static_cast<long long>(n) * H) return;
    const int r = static_cast<int>(idx / H), c = static_cast<int>(idx % H);
    const int t = tokens[r];
    x[idx] = (t >= 0 && t < V) ? ql_bf2f(table[static_cast<size_t>(t) * H + c]) : 0.0f;
}

// One block per row.
__global__ void mo_rmsnorm_fwd_kernel(const float* __restrict__ x, const float* __restrict__ w, float* __restrict__ y,
                                      int dim, float eps) {
    HSF_MMA_DYN_SMEM(mo_smem);
    float* red = reinterpret_cast<float*>(mo_smem);
    const size_t row = blockIdx.x;
    const float* xr = x + row * dim;
    float ss = 0.0f;
    for (int i = threadIdx.x; i < dim; i += blockDim.x) ss += xr[i] * xr[i];
    ss = mo_block_sum(ss, red);
    const float iv = 1.0f / sqrtf(ss / static_cast<float>(dim) + eps);
    float* yr = y + row * dim;
    for (int i = threadIdx.x; i < dim; i += blockDim.x) yr[i] = w[i] * (xr[i] * iv);
}

// dx (+)= d/dx [w * x * inv_rms(x)] . dy (frozen w). One block per row; dx must not alias x / dy.
__global__ void mo_rmsnorm_bwd_kernel(const float* __restrict__ x, const float* __restrict__ w, const float* __restrict__ dy,
                                      float* __restrict__ dx, int dim, float eps, int accumulate) {
    HSF_MMA_DYN_SMEM(mo_smem);
    float* red = reinterpret_cast<float*>(mo_smem);
    const size_t row = blockIdx.x;
    const float* xr = x + row * dim;
    const float* dr = dy + row * dim;
    float ss = 0.0f, dot = 0.0f;
    for (int i = threadIdx.x; i < dim; i += blockDim.x) {
        ss += xr[i] * xr[i];
        dot += dr[i] * w[i] * xr[i];
    }
    ss = mo_block_sum(ss, red);
    dot = mo_block_sum(dot, red);
    const float iv = 1.0f / sqrtf(ss / static_cast<float>(dim) + eps);
    const float c = dot / static_cast<float>(dim) * iv * iv * iv;
    float* o = dx + row * dim;
    for (int i = threadIdx.x; i < dim; i += blockDim.x) {
        const float g = dr[i] * w[i] * iv - xr[i] * c;
        o[i] = accumulate ? o[i] + g : g;
    }
}

// Per-head RMSNorm (w != nullptr) then rotate-half RoPE (cs != nullptr). rows = tokens * heads.
__global__ void mo_headnorm_rope_fwd_kernel(const float* __restrict__ raw, const float* __restrict__ w,
                                            const float* __restrict__ cs, const float* __restrict__ sn, float* __restrict__ out,
                                            int rows, int heads, int hd, int seq, float eps) {
    const int r = static_cast<int>((static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x) >> 5);
    const int lane = threadIdx.x & 31;
    if (r >= rows) return;  // warp-uniform
    const int half = hd / 2, pos = (r / heads) % seq;
    const float* xr = raw + static_cast<size_t>(r) * hd;
    float a[MO_HN_MAXP], b[MO_HN_MAXP];
    float ss = 0.0f;
    #pragma unroll
    for (int j = 0; j < MO_HN_MAXP; ++j) {
        const int i = lane + 32 * j;
        a[j] = b[j] = 0.0f;
        if (i < half) { a[j] = xr[i]; b[j] = xr[i + half]; ss += a[j] * a[j] + b[j] * b[j]; }
    }
    ss = mo_warp_sum(ss);
    const float iv = w ? 1.0f / sqrtf(ss / static_cast<float>(hd) + eps) : 1.0f;
    float* orow = out + static_cast<size_t>(r) * hd;
    #pragma unroll
    for (int j = 0; j < MO_HN_MAXP; ++j) {
        const int i = lane + 32 * j;
        if (i >= half) continue;
        const float na = w ? w[i] * (a[j] * iv) : a[j];
        const float nb = w ? w[i + half] * (b[j] * iv) : b[j];
        if (cs) {
            const float c = cs[static_cast<size_t>(pos) * half + i], s = sn[static_cast<size_t>(pos) * half + i];
            orow[i] = na * c - nb * s;
            orow[i + half] = nb * c + na * s;
        } else {
            orow[i] = na;
            orow[i + half] = nb;
        }
    }
}

// draw = d out / d raw ^T . dout (overwrites draw; draw must not alias raw / dout).
__global__ void mo_headnorm_rope_bwd_kernel(const float* __restrict__ raw, const float* __restrict__ w,
                                            const float* __restrict__ cs, const float* __restrict__ sn,
                                            const float* __restrict__ dout, float* __restrict__ draw,
                                            int rows, int heads, int hd, int seq, float eps) {
    const int r = static_cast<int>((static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x) >> 5);
    const int lane = threadIdx.x & 31;
    if (r >= rows) return;
    const int half = hd / 2, pos = (r / heads) % seq;
    const float* xr = raw + static_cast<size_t>(r) * hd;
    const float* dr = dout + static_cast<size_t>(r) * hd;
    float a[MO_HN_MAXP], b[MO_HN_MAXP], da[MO_HN_MAXP], db[MO_HN_MAXP];
    float ss = 0.0f, dot = 0.0f;
    #pragma unroll
    for (int j = 0; j < MO_HN_MAXP; ++j) {
        const int i = lane + 32 * j;
        a[j] = b[j] = da[j] = db[j] = 0.0f;
        if (i >= half) continue;
        a[j] = xr[i]; b[j] = xr[i + half];
        float ga = dr[i], gb = dr[i + half];
        if (cs) {  // transpose of the rotation
            const float c = cs[static_cast<size_t>(pos) * half + i], s = sn[static_cast<size_t>(pos) * half + i];
            const float ta = ga * c + gb * s, tb = gb * c - ga * s;
            ga = ta; gb = tb;
        }
        da[j] = ga; db[j] = gb;
        ss += a[j] * a[j] + b[j] * b[j];
        if (w) dot += ga * w[i] * a[j] + gb * w[i + half] * b[j];
    }
    float* o = draw + static_cast<size_t>(r) * hd;
    if (!w) {
        #pragma unroll
        for (int j = 0; j < MO_HN_MAXP; ++j) {
            const int i = lane + 32 * j;
            if (i < half) { o[i] = da[j]; o[i + half] = db[j]; }
        }
        return;
    }
    ss = mo_warp_sum(ss);
    dot = mo_warp_sum(dot);
    const float iv = 1.0f / sqrtf(ss / static_cast<float>(hd) + eps);
    const float c3 = dot / static_cast<float>(hd) * iv * iv * iv;
    #pragma unroll
    for (int j = 0; j < MO_HN_MAXP; ++j) {
        const int i = lane + 32 * j;
        if (i >= half) continue;
        o[i] = da[j] * w[i] * iv - a[j] * c3;
        o[i + half] = db[j] * w[i + half] * iv - b[j] * c3;
    }
}

__global__ void mo_add_bias_kernel(float* __restrict__ y, const float* __restrict__ b, int rows, int dim) {
    const long long idx = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= static_cast<long long>(rows) * dim) return;
    y[idx] += b[idx % dim];
}

__global__ void mo_swiglu_fwd_kernel(const float* __restrict__ g, const float* __restrict__ u, float* __restrict__ act, long long n) {
    const long long i = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float x = g[i];
    act[i] = x / (1.0f + expf(-x)) * u[i];
}

__global__ void mo_swiglu_bwd_kernel(const float* __restrict__ dact, const float* __restrict__ g, const float* __restrict__ u,
                                     float* __restrict__ dg, float* __restrict__ du, long long n) {
    const long long i = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float x = g[i], d = dact[i];
    const float sg = 1.0f / (1.0f + expf(-x));
    du[i] = d * x * sg;
    dg[i] = d * u[i] * sg * (1.0f + x * (1.0f - sg));
}

__global__ void mo_f32_to_bf16_kernel(const float* __restrict__ src, uint16_t* __restrict__ dst, long long n) {
    const long long i = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;
    dst[i] = static_cast<uint16_t>(mma_f2bf(src[i]));
}

// One block per row. See header comment. weights == nullptr -> zero gradient rows.
__global__ void mo_ce_rows_kernel(float* __restrict__ logits, const int* __restrict__ targets, const float* __restrict__ weights,
                                  float* __restrict__ lse_out, float* __restrict__ logp_out, int V, int write_grad) {
    HSF_MMA_DYN_SMEM(mo_smem);
    float* red = reinterpret_cast<float*>(mo_smem);
    const size_t row = blockIdx.x;
    float* l = logits + row * V;
    float m = -INFINITY;
    for (int i = threadIdx.x; i < V; i += blockDim.x) m = fmaxf(m, l[i]);
    m = mo_block_max(m, red);
    float s = 0.0f;
    for (int i = threadIdx.x; i < V; i += blockDim.x) s += expf(l[i] - m);
    s = mo_block_sum(s, red);
    const float lse = m + logf(s);
    const int t = targets[row];
    const bool valid = t >= 0 && t < V;
    const float lt = valid ? l[t] : 0.0f;
    __syncthreads();  // everybody has read l[t] before the row is overwritten
    if (threadIdx.x == 0) {
        if (lse_out) lse_out[row] = lse;
        if (logp_out) logp_out[row] = valid ? lt - lse : 0.0f;
    }
    if (!write_grad) return;
    const float g = (valid && weights) ? weights[row] : 0.0f;
    for (int i = threadIdx.x; i < V; i += blockDim.x) {
        const float p = expf(l[i] - lse);
        l[i] = g * ((i == t ? 1.0f : 0.0f) - p);
    }
}

// Partial sums of squares (fp64) over a grid-stride range; partial[blockIdx.x]. blockDim 256.
__global__ void mo_sumsq_partial_kernel(const float* __restrict__ x, long long n, int nblocks, double* __restrict__ partial) {
    HSF_MMA_DYN_SMEM(mo_smem);
    double* red = reinterpret_cast<double*>(mo_smem);
    double s = 0.0;
    for (long long i = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x; i < n;
         i += static_cast<long long>(nblocks) * blockDim.x) {
        const double v = x[i];
        s += v * v;
    }
    red[threadIdx.x] = s;
    __syncthreads();
    for (int st = static_cast<int>(blockDim.x) / 2; st > 0; st >>= 1) {
        if (static_cast<int>(threadIdx.x) < st) red[threadIdx.x] += red[threadIdx.x + st];
        __syncthreads();
    }
    if (threadIdx.x == 0) partial[blockIdx.x] = red[0];
}

// out[0] = sum(partial[0..np)). One block of 256 threads.
__global__ void mo_sumsq_final_kernel(const double* __restrict__ partial, int np, double* __restrict__ out) {
    HSF_MMA_DYN_SMEM(mo_smem);
    double* red = reinterpret_cast<double*>(mo_smem);
    double s = 0.0;
    for (int i = threadIdx.x; i < np; i += blockDim.x) s += partial[i];
    red[threadIdx.x] = s;
    __syncthreads();
    for (int st = static_cast<int>(blockDim.x) / 2; st > 0; st >>= 1) {
        if (static_cast<int>(threadIdx.x) < st) red[threadIdx.x] += red[threadIdx.x + st];
        __syncthreads();
    }
    if (threadIdx.x == 0) out[0] = red[0];
}

// AdamW (decoupled weight decay, bias-corrected), identical to helium_moe::LoraAdamW::step with
// g = grad * gscale (gscale = clip coefficient).
__global__ void mo_adamw_kernel(float* __restrict__ p, const float* __restrict__ grad, float* __restrict__ m, float* __restrict__ v,
                                long long n, float lr, float b1, float b2, float eps, float wd, float bc1, float bc2, float gscale) {
    const long long i = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float g = grad[i] * gscale;
    const float mi = b1 * m[i] + (1.0f - b1) * g;
    const float vi = b2 * v[i] + (1.0f - b2) * g * g;
    m[i] = mi;
    v[i] = vi;
    const float upd = (mi / bc1) / (sqrtf(vi / bc2) + eps);
    p[i] -= lr * (upd + wd * p[i]);
}

// ------------------------------------------------------------------------------ host side ----
inline unsigned mo_blocks(long long n, int threads = MO_THREADS) { return static_cast<unsigned>((n + threads - 1) / threads); }

inline void mo_embed(const uint16_t* table, const int* tokens, float* x, int n, int H, int V) {
    if (n <= 0) return;
    QL_LAUNCH(mo_embed_kernel, dim3(mo_blocks(static_cast<long long>(n) * H)), MO_THREADS, 0, table, tokens, x, n, H, V);
}
inline void mo_rmsnorm_fwd(const float* x, const float* w, float* y, int rows, int dim, float eps) {
    if (rows <= 0) return;
    QL_LAUNCH(mo_rmsnorm_fwd_kernel, dim3(rows), MO_THREADS, 32 * sizeof(float), x, w, y, dim, eps);
}
inline void mo_rmsnorm_bwd(const float* x, const float* w, const float* dy, float* dx, int rows, int dim, float eps, int accumulate) {
    if (rows <= 0) return;
    QL_LAUNCH(mo_rmsnorm_bwd_kernel, dim3(rows), MO_THREADS, 32 * sizeof(float), x, w, dy, dx, dim, eps, accumulate);
}
inline void mo_headnorm_rope_fwd(const float* raw, const float* w, const float* cs, const float* sn, float* out,
                                 int tokens, int heads, int hd, int seq, float eps) {
    const int rows = tokens * heads;
    if (rows <= 0) return;
    QL_LAUNCH(mo_headnorm_rope_fwd_kernel, dim3(mo_blocks(static_cast<long long>(rows) * 32)), MO_THREADS, 0,
              raw, w, cs, sn, out, rows, heads, hd, seq, eps);
}
inline void mo_headnorm_rope_bwd(const float* raw, const float* w, const float* cs, const float* sn, const float* dout, float* draw,
                                 int tokens, int heads, int hd, int seq, float eps) {
    const int rows = tokens * heads;
    if (rows <= 0) return;
    QL_LAUNCH(mo_headnorm_rope_bwd_kernel, dim3(mo_blocks(static_cast<long long>(rows) * 32)), MO_THREADS, 0,
              raw, w, cs, sn, dout, draw, rows, heads, hd, seq, eps);
}
inline void mo_add_bias(float* y, const float* b, int rows, int dim) {
    if (rows <= 0) return;
    QL_LAUNCH(mo_add_bias_kernel, dim3(mo_blocks(static_cast<long long>(rows) * dim)), MO_THREADS, 0, y, b, rows, dim);
}
inline void mo_swiglu_fwd(const float* g, const float* u, float* act, long long n) {
    if (n <= 0) return;
    QL_LAUNCH(mo_swiglu_fwd_kernel, dim3(mo_blocks(n)), MO_THREADS, 0, g, u, act, n);
}
inline void mo_swiglu_bwd(const float* dact, const float* g, const float* u, float* dg, float* du, long long n) {
    if (n <= 0) return;
    QL_LAUNCH(mo_swiglu_bwd_kernel, dim3(mo_blocks(n)), MO_THREADS, 0, dact, g, u, dg, du, n);
}
inline void mo_f32_to_bf16(const float* src, uint16_t* dst, long long n) {
    if (n <= 0) return;
    QL_LAUNCH(mo_f32_to_bf16_kernel, dim3(mo_blocks(n)), MO_THREADS, 0, src, dst, n);
}
inline void mo_ce_rows(float* logits, const int* targets, const float* weights, float* lse, float* logp, int rows, int V, int write_grad) {
    if (rows <= 0) return;
    QL_LAUNCH(mo_ce_rows_kernel, dim3(rows), MO_THREADS, 32 * sizeof(float), logits, targets, weights, lse, logp, V, write_grad);
}
// scratch: >= MO_SUMSQ_BLOCKS + 1 doubles of device memory; result in scratch[MO_SUMSQ_BLOCKS].
inline void mo_sumsq(const float* x, long long n, double* scratch) {
    long long nb = (n + MO_THREADS - 1) / MO_THREADS;
    const int blocks = static_cast<int>(nb < 1 ? 1 : (nb > MO_SUMSQ_BLOCKS ? MO_SUMSQ_BLOCKS : nb));
    QL_LAUNCH(mo_sumsq_partial_kernel, dim3(blocks), MO_THREADS, MO_THREADS * sizeof(double), x, n, blocks, scratch);
    QL_LAUNCH(mo_sumsq_final_kernel, dim3(1), MO_THREADS, MO_THREADS * sizeof(double), scratch, blocks, scratch + MO_SUMSQ_BLOCKS);
}
inline void mo_adamw(float* p, const float* g, float* m, float* v, long long n, float lr, float b1, float b2, float eps, float wd,
                     float bc1, float bc2, float gscale) {
    if (n <= 0) return;
    QL_LAUNCH(mo_adamw_kernel, dim3(mo_blocks(n)), MO_THREADS, 0, p, g, m, v, n, lr, b1, b2, eps, wd, bc1, bc2, gscale);
}
// FP32 SIMT lm_head GEMMs (W bf16 [V, H]): logits[C, V] = hn W^T; dhn[C, H] (+)= dlogits W.
inline void mo_lm_logits_simt(const float* hn, const uint16_t* w, float* logits, int C, int H, int V) {
    ql_sgemm<false, true, uint16_t>(C, V, H, 1.0f, hn, H, w, H, 0.0f, logits, V);
}
inline void mo_lm_dx_simt(const float* dlogits, const uint16_t* w, float* dhn, int C, int H, int V, int accumulate) {
    ql_sgemm<false, false, uint16_t>(C, H, V, 1.0f, dlogits, V, w, H, accumulate ? 1.0f : 0.0f, dhn, H);
}

// Dispatch hooks for the lm_head GEMMs (helium_moe_ops.cu points them at cuBLAS with SIMT fallback).
#ifndef MO_LM_LOGITS
#define MO_LM_LOGITS(hn, w, logits, scratch, C, H, V) mo_lm_logits_simt(hn, w, logits, C, H, V)
#define MO_LM_DX(dl, w, dhn, scratch, C, H, V, acc) mo_lm_dx_simt(dl, w, dhn, C, H, V, acc)
#endif

// --------------------------------------------------------------------------- self-test ----
// Shared by hsf_mo_selftest (GPU) and the CPU simulator: every kernel above on random data against
// an fp64 host reference (whose backward formulas are themselves checked by central differences).
enum {
    MO_ST_EMBED = 0,        // exact (max abs)
    MO_ST_RMS_FWD = 1,      // rel
    MO_ST_RMS_BWD = 2,      // rel (accumulate into a non-zero dx)
    MO_ST_HN_FWD = 3,       // headnorm + rope fwd, hd 64 and 128
    MO_ST_HN_BWD = 4,
    MO_ST_ROPE_ONLY = 5,    // w == nullptr: rope fwd + bwd only (max of both)
    MO_ST_SWIGLU = 6,       // fwd + bwd (max)
    MO_ST_LM_LOGITS = 7,    // vs unrounded fp32 ref (cuBLAS path rounds inputs to bf16)
    MO_ST_LM_DX = 8,
    MO_ST_CE_LOGP = 9,      // lse + logp, rows with ignored targets
    MO_ST_CE_GRAD = 10,
    MO_ST_SUMSQ = 11,
    MO_ST_ADAMW = 12,
    MO_ST_BIAS = 13,
    MO_ST_FD = 14,          // reference backward vs central finite differences (rmsnorm, headnorm+rope)
    MO_ST_ALL_PASS = 15,
    MO_ST_N = 16
};
static const float MO_ST_TOL[MO_ST_N - 1] = {1e-6f, 1e-5f, 1e-4f, 1e-5f, 1e-4f, 1e-5f, 1e-5f, 2e-2f, 2e-2f, 1e-5f, 1e-4f,
                                              1e-6f, 1e-5f, 1e-6f, 1e-5f};

namespace mo_ref {
inline std::vector<double> rmsnorm(const std::vector<float>& x, const std::vector<float>& w, int rows, int dim, double eps) {
    std::vector<double> y(x.size());
    for (int r = 0; r < rows; ++r) {
        double ss = 0;
        for (int i = 0; i < dim; ++i) ss += static_cast<double>(x[r * dim + i]) * x[r * dim + i];
        const double iv = 1.0 / std::sqrt(ss / dim + eps);
        for (int i = 0; i < dim; ++i) y[r * dim + i] = w[i] * (x[r * dim + i] * iv);
    }
    return y;
}
// dx = J^T dy (no accumulation)
inline std::vector<double> rmsnorm_bwd(const std::vector<float>& x, const std::vector<float>& w, const std::vector<float>& dy,
                                       int rows, int dim, double eps) {
    std::vector<double> dx(x.size());
    for (int r = 0; r < rows; ++r) {
        double ss = 0, dot = 0;
        for (int i = 0; i < dim; ++i) {
            ss += static_cast<double>(x[r * dim + i]) * x[r * dim + i];
            dot += static_cast<double>(dy[r * dim + i]) * w[i] * x[r * dim + i];
        }
        const double iv = 1.0 / std::sqrt(ss / dim + eps), c = dot / dim * iv * iv * iv;
        for (int i = 0; i < dim; ++i) dx[r * dim + i] = static_cast<double>(dy[r * dim + i]) * w[i] * iv - x[r * dim + i] * c;
    }
    return dx;
}
inline void rope_tables(int seq, int hd, double theta, std::vector<float>& cs, std::vector<float>& sn) {
    const int half = hd / 2;
    cs.resize(static_cast<size_t>(seq) * half);
    sn.resize(cs.size());
    for (int p = 0; p < seq; ++p)
        for (int i = 0; i < half; ++i) {
            const float f = 1.0f / std::pow(static_cast<float>(theta), static_cast<float>(2 * i) / hd);
            const float a = static_cast<float>(p) * f;
            cs[static_cast<size_t>(p) * half + i] = static_cast<float>(std::cos(static_cast<double>(a)));
            sn[static_cast<size_t>(p) * half + i] = static_cast<float>(std::sin(static_cast<double>(a)));
        }
}
// fwd in double on double inputs (for FD) -> out
inline void headnorm_rope(const std::vector<double>& x, const float* w, const float* cs, const float* sn, int tokens, int heads,
                          int hd, int seq, double eps, std::vector<double>& out) {
    const int half = hd / 2;
    out.assign(x.size(), 0.0);
    for (int r = 0; r < tokens * heads; ++r) {
        const int pos = (r / heads) % seq;
        const double* xr = &x[static_cast<size_t>(r) * hd];
        double ss = 0;
        for (int i = 0; i < hd; ++i) ss += xr[i] * xr[i];
        const double iv = w ? 1.0 / std::sqrt(ss / hd + eps) : 1.0;
        std::vector<double> nrm(hd);
        for (int i = 0; i < hd; ++i) nrm[i] = w ? w[i] * (xr[i] * iv) : xr[i];
        double* o = &out[static_cast<size_t>(r) * hd];
        for (int i = 0; i < half; ++i) {
            if (cs) {
                const double c = cs[static_cast<size_t>(pos) * half + i], s = sn[static_cast<size_t>(pos) * half + i];
                o[i] = nrm[i] * c - nrm[i + half] * s;
                o[i + half] = nrm[i + half] * c + nrm[i] * s;
            } else {
                o[i] = nrm[i];
                o[i + half] = nrm[i + half];
            }
        }
    }
}
inline std::vector<double> headnorm_rope_bwd(const std::vector<double>& x, const float* w, const float* cs, const float* sn,
                                             const std::vector<double>& dout, int tokens, int heads, int hd, int seq, double eps) {
    const int half = hd / 2;
    std::vector<double> dx(x.size());
    for (int r = 0; r < tokens * heads; ++r) {
        const int pos = (r / heads) % seq;
        const double* xr = &x[static_cast<size_t>(r) * hd];
        const double* dr = &dout[static_cast<size_t>(r) * hd];
        std::vector<double> dn(hd);
        for (int i = 0; i < half; ++i) {
            double ga = dr[i], gb = dr[i + half];
            if (cs) {
                const double c = cs[static_cast<size_t>(pos) * half + i], s = sn[static_cast<size_t>(pos) * half + i];
                dn[i] = ga * c + gb * s;
                dn[i + half] = gb * c - ga * s;
            } else {
                dn[i] = ga;
                dn[i + half] = gb;
            }
        }
        double* o = &dx[static_cast<size_t>(r) * hd];
        if (!w) { for (int i = 0; i < hd; ++i) o[i] = dn[i]; continue; }
        double ss = 0, dot = 0;
        for (int i = 0; i < hd; ++i) { ss += xr[i] * xr[i]; dot += dn[i] * w[i] * xr[i]; }
        const double iv = 1.0 / std::sqrt(ss / hd + eps), c3 = dot / hd * iv * iv * iv;
        for (int i = 0; i < hd; ++i) o[i] = dn[i] * w[i] * iv - xr[i] * c3;
    }
    return dx;
}
inline std::vector<double> to_d(const std::vector<float>& v) { return std::vector<double>(v.begin(), v.end()); }
}  // namespace mo_ref

// FD check of the reference backward of f (vector -> vector) at a few coordinates: max rel error of
// <dout, J e_i> (central differences, h = 1e-5 in fp64) vs analytic dx[i].
template <class F>
inline double mo_fd_check(const std::vector<double>& x, const std::vector<double>& dout, const std::vector<double>& dx, F f, int probes) {
    double worst = 0;
    std::vector<double> xp = x, yp, ym;
    const size_t stride = x.size() / static_cast<size_t>(probes) + 1;
    for (size_t i = 0; i < x.size(); i += stride) {
        const double h = 1e-5;
        xp[i] = x[i] + h; f(xp, yp);
        xp[i] = x[i] - h; f(xp, ym);
        xp[i] = x[i];
        double num = 0;
        for (size_t j = 0; j < yp.size(); ++j) num += dout[j] * (yp[j] - ym[j]) / (2 * h);
        worst = std::max(worst, std::fabs(num - dx[i]) / std::max(1.0, std::fabs(dx[i])));
    }
    return worst;
}

inline double mo_rel(const std::vector<float>& got, const std::vector<double>& ref) { return hsfq_ref::rel_err(got.data(), nullptr, ref); }

// Fills errs[MO_ST_N]; returns false on allocation failure.
inline bool mo_selftest_body(uint64_t seed, float* errs) {
    using namespace hsfq_ref;
    Rng rng(seed);
    double e[MO_ST_N];
    for (int i = 0; i < MO_ST_N; ++i) e[i] = 0.0;
    const double eps = 1e-6;
    bool alloc_ok = true;
    auto chk = [&](const void* p) { if (!p) alloc_ok = false; };

    // ---- embedding (bf16 table, one out-of-range id -> zeros) ----
    {
        const int V = 37, H = 64, n = 9;
        std::vector<uint16_t> tab(static_cast<size_t>(V) * H);
        for (auto& t : tab) t = f2bf_bits(rng.next());
        std::vector<int> tok = {0, 5, 36, 5, 12, 40, 1, 2, 3};
        QlDevBuf bt, bk, bx;
        const uint16_t* dt = bt.up(tab); const int* dk = bk.up(tok); float* dx = bx.alloc<float>(static_cast<size_t>(n) * H);
        chk(dt); chk(dk); chk(dx);
        if (alloc_ok) {
            mo_embed(dt, dk, dx, n, H, V);
            std::vector<float> x = ql_down(dx, static_cast<size_t>(n) * H);
            double mx = 0;
            for (int r = 0; r < n; ++r)
                for (int c = 0; c < H; ++c) {
                    const float want = (tok[r] < V) ? bf_bits2f(tab[static_cast<size_t>(tok[r]) * H + c]) : 0.0f;
                    mx = std::max(mx, static_cast<double>(std::fabs(x[static_cast<size_t>(r) * H + c] - want)));
                }
            e[MO_ST_EMBED] = mx;
        }
    }
    // ---- rmsnorm fwd/bwd (dim not a multiple of the block, accumulate) ----
    {
        const int rows = 5, dim = 320;
        std::vector<float> x = rng.vec(static_cast<size_t>(rows) * dim, 2.0f), w = rng.vec(dim, 1.0f), dy = rng.vec(x.size(), 1.0f);
        std::vector<float> dx0 = rng.vec(x.size(), 1.0f);
        for (auto& v : w) v += 1.0f;
        QlDevBuf bx, bw, by, bdy, bdx;
        const float* dxp = bx.up(x); const float* dwp = bw.up(w); float* dyo = by.alloc<float>(x.size());
        const float* ddy = bdy.up(dy); float* ddx = bdx.up(dx0);
        chk(dxp); chk(dwp); chk(dyo); chk(ddy); chk(ddx);
        if (alloc_ok) {
            mo_rmsnorm_fwd(dxp, dwp, dyo, rows, dim, static_cast<float>(eps));
            mo_rmsnorm_bwd(dxp, dwp, ddy, ddx, rows, dim, static_cast<float>(eps), 1);
            std::vector<float> y = ql_down(dyo, x.size()), dxg = ql_down(ddx, x.size());
            e[MO_ST_RMS_FWD] = mo_rel(y, mo_ref::rmsnorm(x, w, rows, dim, eps));
            std::vector<double> r = mo_ref::rmsnorm_bwd(x, w, dy, rows, dim, eps);
            e[MO_ST_RMS_BWD] = rel_err(dxg.data(), dx0.data(), r);
            // FD of the reference backward
            auto f = [&](const std::vector<double>& xd, std::vector<double>& out) {
                out.assign(xd.size(), 0.0);
                for (int rr = 0; rr < rows; ++rr) {
                    double ss = 0;
                    for (int i = 0; i < dim; ++i) ss += xd[rr * dim + i] * xd[rr * dim + i];
                    const double iv = 1.0 / std::sqrt(ss / dim + eps);
                    for (int i = 0; i < dim; ++i) out[rr * dim + i] = w[i] * xd[rr * dim + i] * iv;
                }
            };
            e[MO_ST_FD] = std::max(e[MO_ST_FD], mo_fd_check(mo_ref::to_d(x), mo_ref::to_d(dy), r, f, 24));
        }
    }
    // ---- headnorm + rope (hd 64 and 128, seq < tokens so positions wrap per batch row) ----
    for (int hd : {64, 128}) {
        const int heads = 3, seq = 5, tokens = 10;  // batch 2 x seq 5
        const size_t N = static_cast<size_t>(tokens) * heads * hd;
        std::vector<float> x = rng.vec(N, 1.5f), w = rng.vec(hd, 0.5f), dout = rng.vec(N, 1.0f), cs, sn;
        for (auto& v : w) v += 1.0f;
        mo_ref::rope_tables(seq, hd, 10000.0, cs, sn);
        QlDevBuf bx, bw, bc, bs, bo, bdo, bdx, bo2, bdx2;
        const float* dxp = bx.up(x); const float* dwp = bw.up(w); const float* dcs = bc.up(cs); const float* dsn = bs.up(sn);
        float* dop = bo.alloc<float>(N); const float* ddo = bdo.up(dout); float* ddx = bdx.alloc<float>(N);
        float* dop2 = bo2.alloc<float>(N); float* ddx2 = bdx2.alloc<float>(N);
        chk(dxp); chk(dwp); chk(dcs); chk(dsn); chk(dop); chk(ddo); chk(ddx); chk(dop2); chk(ddx2);
        if (!alloc_ok) break;
        mo_headnorm_rope_fwd(dxp, dwp, dcs, dsn, dop, tokens, heads, hd, seq, static_cast<float>(eps));
        mo_headnorm_rope_bwd(dxp, dwp, dcs, dsn, ddo, ddx, tokens, heads, hd, seq, static_cast<float>(eps));
        mo_headnorm_rope_fwd(dxp, nullptr, dcs, dsn, dop2, tokens, heads, hd, seq, static_cast<float>(eps));
        mo_headnorm_rope_bwd(dxp, nullptr, dcs, dsn, ddo, ddx2, tokens, heads, hd, seq, static_cast<float>(eps));
        std::vector<double> xd = mo_ref::to_d(x), dd = mo_ref::to_d(dout), ref, ref2;
        mo_ref::headnorm_rope(xd, w.data(), cs.data(), sn.data(), tokens, heads, hd, seq, eps, ref);
        mo_ref::headnorm_rope(xd, nullptr, cs.data(), sn.data(), tokens, heads, hd, seq, eps, ref2);
        std::vector<double> rb = mo_ref::headnorm_rope_bwd(xd, w.data(), cs.data(), sn.data(), dd, tokens, heads, hd, seq, eps);
        std::vector<double> rb2 = mo_ref::headnorm_rope_bwd(xd, nullptr, cs.data(), sn.data(), dd, tokens, heads, hd, seq, eps);
        e[MO_ST_HN_FWD] = std::max(e[MO_ST_HN_FWD], mo_rel(ql_down(dop, N), ref));
        e[MO_ST_HN_BWD] = std::max(e[MO_ST_HN_BWD], mo_rel(ql_down(ddx, N), rb));
        e[MO_ST_ROPE_ONLY] = std::max({e[MO_ST_ROPE_ONLY], mo_rel(ql_down(dop2, N), ref2), mo_rel(ql_down(ddx2, N), rb2)});
        auto f = [&](const std::vector<double>& xx, std::vector<double>& out) {
            mo_ref::headnorm_rope(xx, w.data(), cs.data(), sn.data(), tokens, heads, hd, seq, eps, out);
        };
        e[MO_ST_FD] = std::max(e[MO_ST_FD], mo_fd_check(xd, dd, rb, f, 40));
    }
    // ---- swiglu ----
    {
        const long long n = 1000;
        std::vector<float> g = rng.vec(n, 4.0f), u = rng.vec(n, 2.0f), da = rng.vec(n, 1.0f);
        QlDevBuf bg, bu, ba, bda, bdg, bdu;
        const float* dg = bg.up(g); const float* du = bu.up(u); float* dact = ba.alloc<float>(n);
        const float* dda = bda.up(da); float* ddg = bdg.alloc<float>(n); float* ddu = bdu.alloc<float>(n);
        chk(dg); chk(du); chk(dact); chk(dda); chk(ddg); chk(ddu);
        if (alloc_ok) {
            mo_swiglu_fwd(dg, du, dact, n);
            mo_swiglu_bwd(dda, dg, du, ddg, ddu, n);
            std::vector<double> ra(n), rg(n), ru(n);
            for (long long i = 0; i < n; ++i) {
                const double x = g[i], s = 1.0 / (1.0 + std::exp(-x));
                ra[i] = x * s * u[i];
                ru[i] = da[i] * x * s;
                rg[i] = da[i] * u[i] * s * (1.0 + x * (1.0 - s));
            }
            e[MO_ST_SWIGLU] = std::max({mo_rel(ql_down(dact, n), ra), mo_rel(ql_down(ddg, n), rg), mo_rel(ql_down(ddu, n), ru)});
        }
    }
    // ---- lm_head GEMMs + CE rows (V not a multiple of anything, ignored targets) ----
    {
        const int C = 7, H = 128, V = 333;
        std::vector<float> hn = rng.vec(static_cast<size_t>(C) * H, 1.0f), dl = rng.vec(static_cast<size_t>(C) * V, 1.0f);
        std::vector<uint16_t> W(static_cast<size_t>(V) * H);
        for (auto& x : W) x = f2bf_bits(rng.next() * 0.2f);
        std::vector<float> dhn0 = rng.vec(static_cast<size_t>(C) * H, 1.0f);
        std::vector<int> tg = {3, -100, 332, 0, 17, -100, 100};
        std::vector<float> wts = {-0.2f, -0.2f, -0.2f, 0.5f, -0.2f, 1.0f, 0.25f};
        QlDevBuf bh, bw, bl, bs, bdl, bdh, bt, bwt, blse, blp;
        const size_t scr = static_cast<size_t>(C) * (H > V ? H : V);
        const float* dh = bh.up(hn); const uint16_t* dw = bw.up(W); float* dlog = bl.alloc<float>(static_cast<size_t>(C) * V);
        uint16_t* dscr = bs.alloc<uint16_t>(scr); float* ddl = bdl.up(dl); float* ddh = bdh.up(dhn0);
        const int* dtg = bt.up(tg); const float* dwt = bwt.up(wts); float* dlse = blse.alloc<float>(C); float* dlp = blp.alloc<float>(C);
        chk(dh); chk(dw); chk(dlog); chk(dscr); chk(ddl); chk(ddh); chk(dtg); chk(dwt); chk(dlse); chk(dlp);
        if (alloc_ok) {
            MO_LM_LOGITS(dh, dw, dlog, dscr, C, H, V);
            MO_LM_DX(ddl, dw, ddh, dscr, C, H, V, 1);
            std::vector<float> lg = ql_down(dlog, static_cast<size_t>(C) * V), dhg = ql_down(ddh, static_cast<size_t>(C) * H);
            std::vector<double> rl(static_cast<size_t>(C) * V, 0.0), rd(static_cast<size_t>(C) * H, 0.0);
            for (int r = 0; r < C; ++r)
                for (int v = 0; v < V; ++v) {
                    double s = 0;
                    for (int k = 0; k < H; ++k) s += static_cast<double>(hn[r * H + k]) * bf_bits2f(W[static_cast<size_t>(v) * H + k]);
                    rl[static_cast<size_t>(r) * V + v] = s;
                }
            for (int r = 0; r < C; ++r)
                for (int k = 0; k < H; ++k) {
                    double s = 0;
                    for (int v = 0; v < V; ++v) s += static_cast<double>(dl[static_cast<size_t>(r) * V + v]) * bf_bits2f(W[static_cast<size_t>(v) * H + k]);
                    rd[static_cast<size_t>(r) * H + k] = s;
                }
            e[MO_ST_LM_LOGITS] = mo_rel(lg, rl);
            e[MO_ST_LM_DX] = rel_err(dhg.data(), dhn0.data(), rd);
            // CE on the kernel's logits (exactly what the trainer does)
            mo_ce_rows(dlog, dtg, dwt, dlse, dlp, C, V, 1);
            std::vector<float> lse = ql_down(dlse, C), lp = ql_down(dlp, C), gr = ql_down(dlog, static_cast<size_t>(C) * V);
            std::vector<double> rlse(C), rlp(C), rgr(static_cast<size_t>(C) * V, 0.0);
            double mx = 0, ma = 0;
            for (int r = 0; r < C; ++r) {
                const float* l = &lg[static_cast<size_t>(r) * V];
                double m = -1e300, s = 0;
                for (int v = 0; v < V; ++v) m = std::max(m, static_cast<double>(l[v]));
                for (int v = 0; v < V; ++v) s += std::exp(l[v] - m);
                rlse[r] = m + std::log(s);
                const bool valid = tg[r] >= 0 && tg[r] < V;
                rlp[r] = valid ? l[tg[r]] - rlse[r] : 0.0;
                const double g = valid ? wts[r] : 0.0;
                for (int v = 0; v < V; ++v) rgr[static_cast<size_t>(r) * V + v] = g * ((v == tg[r] ? 1.0 : 0.0) - std::exp(l[v] - rlse[r]));
                mx = std::max({mx, std::fabs(lse[r] - rlse[r]), std::fabs(lp[r] - rlp[r])});
                ma = std::max(ma, std::fabs(rlse[r]));
            }
            e[MO_ST_CE_LOGP] = mx / std::max(ma, 1.0);
            e[MO_ST_CE_GRAD] = mo_rel(gr, rgr);
        }
    }
    // ---- sumsq + adamw + bias ----
    {
        const long long n = 300000;  // > 256 * 1024: exercises the grid-stride loop
        std::vector<float> x = rng.vec(n, 1.0f);
        QlDevBuf bx, bs;
        const float* dx = bx.up(x); double* ds = bs.alloc<double>(MO_SUMSQ_BLOCKS + 1);
        chk(dx); chk(ds);
        if (alloc_ok) {
            mo_sumsq(dx, n, ds);
            double got = 0;
            ql_d2h(&got, ds + MO_SUMSQ_BLOCKS, sizeof(double));
            double ref = 0;
            for (float v : x) ref += static_cast<double>(v) * v;
            e[MO_ST_SUMSQ] = std::fabs(got - ref) / ref;
        }
        const long long na = 777;
        std::vector<float> p = rng.vec(na, 1.0f), g = rng.vec(na, 0.1f), m = rng.vec(na, 0.01f), v = rng.vec(na, 0.01f);
        for (auto& q : v) q = std::fabs(q);
        QlDevBuf bp, bg, bm, bv;
        float* dp = bp.up(p); const float* dg = bg.up(g); float* dm = bm.up(m); float* dv = bv.up(v);
        chk(dp); chk(dg); chk(dm); chk(dv);
        if (alloc_ok) {
            const float lr = 1e-3f, b1 = 0.9f, b2 = 0.999f, ep = 1e-8f, wd = 0.01f, bc1 = 1 - 0.9f * 0.9f, bc2 = 1 - 0.999f * 0.999f, gs = 0.7f;
            mo_adamw(dp, dg, dm, dv, na, lr, b1, b2, ep, wd, bc1, bc2, gs);
            std::vector<float> pg = ql_down(dp, na);
            std::vector<double> rp(na);
            for (long long i = 0; i < na; ++i) {
                const float gg = g[i] * gs;
                const float mi = b1 * m[i] + (1 - b1) * gg, vi = b2 * v[i] + (1 - b2) * gg * gg;
                const float upd = (mi / bc1) / (std::sqrt(vi / bc2) + ep);
                rp[i] = p[i] - lr * (upd + wd * p[i]);
            }
            e[MO_ST_ADAMW] = mo_rel(pg, rp);
        }
        const int rows = 6, dim = 96;
        std::vector<float> y = rng.vec(static_cast<size_t>(rows) * dim, 1.0f), b = rng.vec(dim, 1.0f);
        QlDevBuf by, bb;
        float* dy = by.up(y); const float* db = bb.up(b);
        chk(dy); chk(db);
        if (alloc_ok) {
            mo_add_bias(dy, db, rows, dim);
            std::vector<float> yg = ql_down(dy, y.size());
            std::vector<double> ry(y.size());
            for (size_t i = 0; i < y.size(); ++i) ry[i] = static_cast<double>(y[i]) + b[i % dim];
            e[MO_ST_BIAS] = mo_rel(yg, ry);
        }
    }
    bool pass = alloc_ok;
    for (int i = 0; i < MO_ST_N - 1; ++i) {
        errs[i] = static_cast<float>(e[i]);
        if (!(e[i] < MO_ST_TOL[i])) pass = false;
    }
    errs[MO_ST_ALL_PASS] = pass ? 1.0f : 0.0f;
    return alloc_ok;
}

// ============================================================================ expert LoRA ====
// LoRA on the MoE experts' gate / up / down projections, composed around the grouped NF4 kernels of
// helium_qlora.cuh (same router / permutation / grouped GEMMs as ql_moe_forward / ql_moe_backward):
//   forward : g|u = x Wg|Wu^T (fused grouped GEMM) + s (x A^T) B^T per expert -> h = silu(g) u
//             yp  = h Wd^T (grouped) + s (h Ad^T) Bd^T -> combine
//   backward: dw = <dy, yp>; dh = (w dy) Wd (fused dSwiGLU on a saved copy of g|u) + LoRA-down dh;
//             dSwiGLU of the LoRA part added; dxp = dg Wg + du Wu (grouped) + LoRA gate/up dx;
//             LoRA grads dA/dB per expert (deterministic per-expert reductions, no atomics); router path.
// Grouped LoRA kernels are FP32 SIMT over expert-contiguous rows (expert of a row from `offsets`).

struct MoGl {
    const float* A; long long astride;   // expert e: A + e * astride, [r, in]
    const float* B; long long bstride;   // expert e: B + e * bstride, [out, r]
    int in, out, r; float s;
    const int* offsets; int E; int P;
};

__device__ __forceinline__ int mo_expert_of(const int* off, int E, int row) {
    int lo = 0, hi = E - 1;
    while (lo < hi) {  // largest e with off[e] <= row (that expert is non-empty and owns the row)
        const int mid = (lo + hi + 1) >> 1;
        if (off[mid] <= row) lo = mid; else hi = mid - 1;
    }
    return lo;
}

// tmp[row, k] = sum_i X[xrow(row), i] A_e[k, i]
__global__ void mo_gl_tmp_kernel(MoGl g, const float* __restrict__ X, int ldx, const int* __restrict__ xrows, float* __restrict__ tmp) {
    const long long idx = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= static_cast<long long>(g.offsets[g.E]) * g.r) return;
    const int row = static_cast<int>(idx / g.r), k = static_cast<int>(idx % g.r);
    const int e = mo_expert_of(g.offsets, g.E, row);
    const float* x = X + static_cast<size_t>(xrows ? xrows[row] : row) * ldx;
    const float* a = g.A + e * g.astride + static_cast<size_t>(k) * g.in;
    float s = 0.0f;
    for (int i = 0; i < g.in; ++i) s += x[i] * a[i];
    tmp[static_cast<size_t>(row) * g.r + k] = s;
}

// Y[row, j] += s * sum_k tmp[row, k] B_e[j, k]
__global__ void mo_gl_out_kernel(MoGl g, const float* __restrict__ tmp, float* __restrict__ Y, int ldy) {
    const long long idx = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= static_cast<long long>(g.offsets[g.E]) * g.out) return;
    const int row = static_cast<int>(idx / g.out), j = static_cast<int>(idx % g.out);
    const int e = mo_expert_of(g.offsets, g.E, row);
    const float* b = g.B + e * g.bstride + static_cast<size_t>(j) * g.r;
    const float* t = tmp + static_cast<size_t>(row) * g.r;
    float s = 0.0f;
    for (int k = 0; k < g.r; ++k) s += t[k] * b[k];
    Y[static_cast<size_t>(row) * ldy + j] += g.s * s;
}

// dtmp[row, k] = s * scale(row) * sum_j DY[dyrow(row), j] B_e[j, k]
__global__ void mo_gl_dtmp_kernel(MoGl g, const float* __restrict__ DY, int lddy, const int* __restrict__ dyrows, const float* __restrict__ dyscale,
                                  float* __restrict__ dtmp) {
    const long long idx = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= static_cast<long long>(g.offsets[g.E]) * g.r) return;
    const int row = static_cast<int>(idx / g.r), k = static_cast<int>(idx % g.r);
    const int e = mo_expert_of(g.offsets, g.E, row);
    const float* dy = DY + static_cast<size_t>(dyrows ? dyrows[row] : row) * lddy;
    const float* b = g.B + e * g.bstride + k;
    float s = 0.0f;
    for (int j = 0; j < g.out; ++j) s += dy[j] * b[static_cast<size_t>(j) * g.r];
    dtmp[static_cast<size_t>(row) * g.r + k] = g.s * (dyscale ? dyscale[row] : 1.0f) * s;
}

// DX[row, i] (+)= sum_k dtmp[row, k] A_e[k, i]
__global__ void mo_gl_dx_kernel(MoGl g, const float* __restrict__ dtmp, float* __restrict__ DX, int lddx, int accumulate) {
    const long long idx = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= static_cast<long long>(g.offsets[g.E]) * g.in) return;
    const int row = static_cast<int>(idx / g.in), i = static_cast<int>(idx % g.in);
    const int e = mo_expert_of(g.offsets, g.E, row);
    const float* a = g.A + e * g.astride + i;
    const float* t = dtmp + static_cast<size_t>(row) * g.r;
    float s = 0.0f;
    for (int k = 0; k < g.r; ++k) s += t[k] * a[static_cast<size_t>(k) * g.in];
    float* o = DX + static_cast<size_t>(row) * lddx + i;
    *o = accumulate ? *o + s : s;
}

// dA_e[k, i] += sum_{rows of e} dtmp[row, k] X[xrow(row), i]. Thread per (e, k, i).
__global__ void mo_gl_da_kernel(MoGl g, const float* __restrict__ dtmp, const float* __restrict__ X, int ldx, const int* __restrict__ xrows,
                                float* __restrict__ dA) {
    const long long idx = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
    const long long per = static_cast<long long>(g.r) * g.in;
    if (idx >= per * g.E) return;
    const int e = static_cast<int>(idx / per), k = static_cast<int>((idx % per) / g.in), i = static_cast<int>(idx % g.in);
    float s = 0.0f;
    for (int row = g.offsets[e]; row < g.offsets[e + 1]; ++row)
        s += dtmp[static_cast<size_t>(row) * g.r + k] * X[static_cast<size_t>(xrows ? xrows[row] : row) * ldx + i];
    dA[e * g.astride + static_cast<size_t>(k) * g.in + i] += s;
}

// dB_e[j, k] += s * sum_{rows of e} scale(row) DY[dyrow(row), j] tmp[row, k]. Thread per (e, j, k).
__global__ void mo_gl_db_kernel(MoGl g, const float* __restrict__ tmp, const float* __restrict__ DY, int lddy, const int* __restrict__ dyrows,
                                const float* __restrict__ dyscale, float* __restrict__ dB) {
    const long long idx = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
    const long long per = static_cast<long long>(g.out) * g.r;
    if (idx >= per * g.E) return;
    const int e = static_cast<int>(idx / per), j = static_cast<int>((idx % per) / g.r), k = static_cast<int>(idx % g.r);
    float s = 0.0f;
    for (int row = g.offsets[e]; row < g.offsets[e + 1]; ++row)
        s += (dyscale ? dyscale[row] : 1.0f) * DY[static_cast<size_t>(dyrows ? dyrows[row] : row) * lddy + j] * tmp[static_cast<size_t>(row) * g.r + k];
    dB[e * g.bstride + static_cast<size_t>(j) * g.r + k] += g.s * s;
}

// h[row, i] = silu(g) * u from gu = [rows, 2I] (g | u).
__global__ void mo_gu_swiglu_kernel(const float* __restrict__ gu, float* __restrict__ h, long long P, int I) {
    const long long idx = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= P * I) return;
    const long long row = idx / I;
    const int i = static_cast<int>(idx % I);
    const float g = gu[row * 2 * I + i], u = gu[row * 2 * I + I + i];
    h[idx] = g / (1.0f + expf(-g)) * u;
}

// dgu (dg | du) += dSwiGLU(dh; g, u from gu_save).
__global__ void mo_gu_dswiglu_add_kernel(const float* __restrict__ dh, const float* __restrict__ gu_save, float* __restrict__ dgu, long long P, int I) {
    const long long idx = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= P * I) return;
    const long long row = idx / I;
    const int i = static_cast<int>(idx % I);
    const float g = gu_save[row * 2 * I + i], u = gu_save[row * 2 * I + I + i], d = dh[idx];
    const float sg = 1.0f / (1.0f + expf(-g));
    dgu[row * 2 * I + i] += d * u * sg * (1.0f + g * (1.0f - sg));
    dgu[row * 2 * I + I + i] += d * g * sg;
}

__global__ void mo_copy_kernel(const float* __restrict__ src, float* __restrict__ dst, long long n) {
    const long long i = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = src[i];
}

// ---- host launchers (P = upper bound of rows; kernels read the true count from offsets[E])
inline void mo_gl_tmp(const MoGl& g, const float* X, int ldx, const int* xrows, float* tmp) {
    QL_LAUNCH(mo_gl_tmp_kernel, dim3(mo_blocks(static_cast<long long>(g.P) * g.r)), MO_THREADS, 0, g, X, ldx, xrows, tmp);
}
inline void mo_gl_out(const MoGl& g, const float* tmp, float* Y, int ldy) {
    QL_LAUNCH(mo_gl_out_kernel, dim3(mo_blocks(static_cast<long long>(g.P) * g.out)), MO_THREADS, 0, g, tmp, Y, ldy);
}
inline void mo_gl_dtmp(const MoGl& g, const float* DY, int lddy, const int* dyrows, const float* dyscale, float* dtmp) {
    QL_LAUNCH(mo_gl_dtmp_kernel, dim3(mo_blocks(static_cast<long long>(g.P) * g.r)), MO_THREADS, 0, g, DY, lddy, dyrows, dyscale, dtmp);
}
inline void mo_gl_dx(const MoGl& g, const float* dtmp, float* DX, int lddx, int accumulate) {
    QL_LAUNCH(mo_gl_dx_kernel, dim3(mo_blocks(static_cast<long long>(g.P) * g.in)), MO_THREADS, 0, g, dtmp, DX, lddx, accumulate);
}
inline void mo_gl_da(const MoGl& g, const float* dtmp, const float* X, int ldx, const int* xrows, float* dA) {
    QL_LAUNCH(mo_gl_da_kernel, dim3(mo_blocks(static_cast<long long>(g.E) * g.r * g.in)), MO_THREADS, 0, g, dtmp, X, ldx, xrows, dA);
}
inline void mo_gl_db(const MoGl& g, const float* tmp, const float* DY, int lddy, const int* dyrows, const float* dyscale, float* dB) {
    QL_LAUNCH(mo_gl_db_kernel, dim3(mo_blocks(static_cast<long long>(g.E) * g.out * g.r)), MO_THREADS, 0, g, tmp, DY, lddy, dyrows, dyscale, dB);
}

// Extra per-layer workspace of the expert-LoRA MoE path.
struct MoLoraWs {
    float* tmp[3];   // [P, r] x A^T of gate / up / down (saved for backward)
    float* dtmp;     // [P, r]
    float* gu_save;  // [P, 2I]
    float* dh;       // [P, I]
};
inline size_t mo_moe_lora_ws_layout(int T, int k, int I, int r, char* base, MoLoraWs* ws) {
    const size_t P = static_cast<size_t>(T) * k;
    size_t off = 0;
    auto take = [&](size_t bytes) -> char* {
        char* p = base ? base + off : nullptr;
        off += (bytes + 255) & ~static_cast<size_t>(255);
        return p;
    };
    MoLoraWs l{};
    for (auto& t : l.tmp) t = reinterpret_cast<float*>(take(P * r * 4));
    l.dtmp = reinterpret_cast<float*>(take(P * r * 4));
    l.gu_save = reinterpret_cast<float*>(take(P * 2 * I * 4));
    l.dh = reinterpret_cast<float*>(take(P * I * 4));
    if (ws) *ws = l;
    return off;
}

inline MoGl mo_gl_of(const HsfMoeWeights& w, const HsfMoeWorkspace& ws, const HsfMoeLora& L, int j, int P) {
    MoGl g{};
    g.A = L.a[j]; g.astride = L.a_stride[j]; g.B = L.b[j]; g.bstride = L.b_stride[j];
    g.in = j == 2 ? w.inter : w.hidden;
    g.out = j == 2 ? w.hidden : w.inter;
    g.r = L.rank; g.s = L.scale; g.offsets = ws.offsets; g.E = w.n_experts; g.P = P;
    return g;
}

inline void mo_moe_route(const HsfMoeWeights& w, const HsfMoeWorkspace& ws, const float* x, int T) {
    const int H = w.hidden, E = w.n_experts, k = w.top_k, P = T * k;
    ql_sgemm<false, true, uint16_t>(T, E, H, 1.0f, x, H, w.router_w, H, 0.0f, ws.logits, E);
    QL_LAUNCH(moe_router_topk_kernel, dim3((T + 7) / 8), 256, 0, ws.logits, ws.probs, ws.topk_idx, ws.topk_w, T, E, k, w.norm_topk);
    QL_LAUNCH(moe_count_kernel, dim3(E), 256, 8 * sizeof(int), ws.topk_idx, P, ws.counts);
    QL_LAUNCH(moe_offsets_kernel, dim3(1), 32, 0, ws.counts, E, QL_GROUP_BM, ws.offsets, ws.tile_offsets);
    QL_LAUNCH(moe_scatter_kernel, dim3(E), 256, 8 * sizeof(int), ws.topk_idx, ws.topk_w, P, k, ws.offsets, ws.perm_token, ws.perm_w, ws.inv);
}

// y[T, H] (+)= MoE with expert LoRA (x). Fills ws and lw for the backward.
inline void mo_moe_lora_forward(const HsfMoeWeights& w, const HsfMoeWorkspace& ws, const HsfMoeLora& L, const MoLoraWs& lw,
                                const float* x, float* y, int T, int accumulate) {
    const int H = w.hidden, I = w.inter, E = w.n_experts, k = w.top_k, P = T * k;
    if (T <= 0) return;
    mo_moe_route(w, ws, x, T);
    const int tiles = (P + QL_GROUP_BM - 1) / QL_GROUP_BM + E;
    QlGemmArgs a = ql_moe_args(w, ws);
    a.A = x; a.lda = H; a.a_rows = ws.perm_token;
    a.w0 = w.gate_codes; a.s0 = w.gate_scales; a.w1 = w.up_codes; a.s1 = w.up_scales;
    a.w_estride = static_cast<long long>(I) * H / 2; a.s_estride = static_cast<long long>(I) * H / 64;
    a.w_in = H; a.Kr = H; a.Nc = I; a.C = ws.h; a.ldc = I; a.gu_out = ws.gu;
    ql_gemm_launch_t<QL_GROUP_BM, QL_FWD_SWIGLU, true>(a, tiles);
    const MoGl gg = mo_gl_of(w, ws, L, 0, P), gu = mo_gl_of(w, ws, L, 1, P), gd = mo_gl_of(w, ws, L, 2, P);
    mo_gl_tmp(gg, x, H, ws.perm_token, lw.tmp[0]);
    mo_gl_out(gg, lw.tmp[0], ws.gu, 2 * I);
    mo_gl_tmp(gu, x, H, ws.perm_token, lw.tmp[1]);
    mo_gl_out(gu, lw.tmp[1], ws.gu + I, 2 * I);
    QL_LAUNCH(mo_gu_swiglu_kernel, dim3(mo_blocks(static_cast<long long>(P) * I)), MO_THREADS, 0, ws.gu, ws.h, static_cast<long long>(P), I);
    QlGemmArgs d = ql_moe_args(w, ws);
    d.A = ws.h; d.lda = I;
    d.w0 = w.down_codes; d.s0 = w.down_scales;
    d.w_estride = static_cast<long long>(H) * I / 2; d.s_estride = static_cast<long long>(H) * I / 64;
    d.w_in = I; d.Kr = I; d.Nc = H; d.C = ws.yp; d.ldc = H;
    ql_gemm_launch_t<QL_GROUP_BM, QL_FWD, true>(d, tiles);
    mo_gl_tmp(gd, ws.h, I, nullptr, lw.tmp[2]);
    mo_gl_out(gd, lw.tmp[2], ws.yp, H);
    const long long n4 = static_cast<long long>(T) * (H / 4);
    QL_LAUNCH(moe_combine_kernel, dim3(static_cast<unsigned>((n4 + 255) / 256)), 256, 0, ws.yp, ws.inv, ws.topk_w, y, T, H, k, accumulate);
}

// dx[T, H] (+)= d MoE / dx, and LoRA grads (+=) into L.ga / L.gb (NULL = skip that grad).
inline void mo_moe_lora_backward(const HsfMoeWeights& w, const HsfMoeWorkspace& ws, const HsfMoeLora& L, const MoLoraWs& lw,
                                 const float* x, const float* dy, float* dx, int T, int accumulate) {
    const int H = w.hidden, I = w.inter, E = w.n_experts, k = w.top_k, P = T * k;
    if (T <= 0) return;
    QL_LAUNCH(moe_dweight_kernel, dim3((P + 7) / 8), 256, 0, dy, ws.yp, ws.inv, ws.dw, P, H, k);
    QL_LAUNCH(mo_copy_kernel, dim3(mo_blocks(static_cast<long long>(P) * 2 * I)), MO_THREADS, 0, ws.gu, lw.gu_save, static_cast<long long>(P) * 2 * I);
    const int tiles = (P + QL_GROUP_BM - 1) / QL_GROUP_BM + E;
    QlGemmArgs a = ql_moe_args(w, ws);
    a.A = dy; a.lda = H; a.a_rows = ws.perm_token; a.a_scale = ws.perm_w;
    a.w0 = w.down_codes; a.s0 = w.down_scales;
    a.w_estride = static_cast<long long>(H) * I / 2; a.s_estride = static_cast<long long>(H) * I / 64;
    a.w_in = I; a.Kr = H; a.Nc = I; a.C = ws.gu; a.ldc = 2 * I; a.gu_in = ws.gu;
    ql_gemm_launch_t<QL_GROUP_BM, QL_BWD_DSWIGLU, true>(a, tiles);
    const MoGl gg = mo_gl_of(w, ws, L, 0, P), gu = mo_gl_of(w, ws, L, 1, P), gd = mo_gl_of(w, ws, L, 2, P);
    // LoRA down: dh_lora, grads
    mo_gl_dtmp(gd, dy, H, ws.perm_token, ws.perm_w, lw.dtmp);
    mo_gl_dx(gd, lw.dtmp, lw.dh, I, 0);
    if (L.ga[2]) mo_gl_da(gd, lw.dtmp, ws.h, I, nullptr, L.ga[2]);
    if (L.gb[2]) mo_gl_db(gd, lw.tmp[2], dy, H, ws.perm_token, ws.perm_w, L.gb[2]);
    QL_LAUNCH(mo_gu_dswiglu_add_kernel, dim3(mo_blocks(static_cast<long long>(P) * I)), MO_THREADS, 0, lw.dh, lw.gu_save, ws.gu, static_cast<long long>(P), I);
    // dxp = dg Wg + du Wu
    QlGemmArgs b = ql_moe_args(w, ws);
    b.A = ws.gu; b.lda = 2 * I;
    b.w0 = w.gate_codes; b.s0 = w.gate_scales; b.w1 = w.up_codes; b.s1 = w.up_scales;
    b.w_estride = static_cast<long long>(I) * H / 2; b.s_estride = static_cast<long long>(I) * H / 64;
    b.w_in = H; b.Kr = 2 * I; b.Nc = H; b.C = ws.dxp; b.ldc = H;
    ql_gemm_launch_t<QL_GROUP_BM, QL_BWD_GU, true>(b, tiles);
    // LoRA gate / up: dx and grads
    for (int j = 0; j < 2; ++j) {
        const MoGl& g = j == 0 ? gg : gu;
        const float* dgu = ws.gu + j * I;
        mo_gl_dtmp(g, dgu, 2 * I, nullptr, nullptr, lw.dtmp);
        mo_gl_dx(g, lw.dtmp, ws.dxp, H, 1);
        if (L.ga[j]) mo_gl_da(g, lw.dtmp, x, H, ws.perm_token, L.ga[j]);
        if (L.gb[j]) mo_gl_db(g, lw.tmp[j], dgu, 2 * I, nullptr, nullptr, L.gb[j]);
    }
    const long long n4 = static_cast<long long>(T) * (H / 4);
    QL_LAUNCH(moe_combine_kernel, dim3(static_cast<unsigned>((n4 + 255) / 256)), 256, 0, ws.dxp, ws.inv, static_cast<const float*>(nullptr), dx, T, H, k, accumulate);
    QL_LAUNCH(moe_router_bwd_kernel, dim3((T + 7) / 8), 256, 0, ws.probs, ws.topk_idx, ws.topk_w, ws.dw, ws.dlogits, T, E, k, w.norm_topk);
    ql_sgemm<false, false, uint16_t>(T, H, E, 1.0f, ws.dlogits, E, w.router_w, H, 1.0f, dx, H);
}

// ---- self-test of the expert-LoRA path (shared by hsf_mo_moe_lora_selftest and the simulator)
enum {
    MO_LST_GL_FWD = 0,    // grouped LoRA tmp + out vs fp64 (rel)               (< 1e-5)
    MO_LST_GL_BWD = 1,    // grouped LoRA dtmp / dx / dA / dB vs fp64 (max rel) (< 1e-5)
    MO_LST_ZERO_B = 2,    // MoE+LoRA with B = 0 vs the plain MoE kernels         (< 1e-5)
    MO_LST_Y = 3,         // MoE+LoRA y vs fp64 (bf16 GEMMs inside)              (< 3e-2)
    MO_LST_DX = 4,        // dx (experts + LoRA + router)                         (< 5e-2)
    MO_LST_GRADS = 5,     // max over the 6 LoRA grads                            (< 5e-2)
    MO_LST_ALL_PASS = 6,
    MO_LST_N = 7
};
static const float MO_LST_TOL[MO_LST_N - 1] = {1e-5f, 1e-5f, 1e-5f, 3e-2f, 5e-2f, 5e-2f};

inline bool mo_moe_lora_selftest_body(uint64_t seed, float* errs) {
    using namespace hsfq_ref;
    Rng rng(seed);
    double e[MO_LST_N];
    for (double& v : e) v = 0.0;
    bool ok = true;
    auto chk = [&](const void* p) { if (!p) ok = false; };
    // ---------- grouped LoRA kernels on synthetic expert-contiguous rows (with an empty expert)
    {
        const int E = 4, r = 3, in = 40, out = 24;
        std::vector<int> off = {0, 5, 5, 12, 17};  // expert 1 empty
        const int P = off[E];
        std::vector<int> xrows(P);
        for (int i = 0; i < P; ++i) xrows[i] = (i * 7) % 9;  // gather from 9 source rows
        const long long as = r * in + 8, bs = out * r + 4;   // padded strides
        std::vector<float> X = rng.vec(9 * in, 1.0f), A = rng.vec(E * as, 0.5f), B = rng.vec(E * bs, 0.5f), Y0 = rng.vec(P * out, 1.0f);
        std::vector<float> DY = rng.vec(9 * out, 1.0f), sc = rng.vec(P, 1.0f), DX0 = rng.vec(P * in, 1.0f);
        std::vector<float> dA0 = rng.vec(E * as, 0.1f), dB0 = rng.vec(E * bs, 0.1f);
        QlDevBuf bo, bxr, bX, bA, bB, bY, bt, bDY, bsc, bdt, bDX, bdA, bdB;
        const int* doff = bo.up(off); const int* dxr = bxr.up(xrows); const float* dX = bX.up(X); const float* dAp = bA.up(A); const float* dBp = bB.up(B);
        float* dY = bY.up(Y0); float* dt = bt.alloc<float>(P * r); const float* dDY = bDY.up(DY); const float* dsc = bsc.up(sc);
        float* ddt = bdt.alloc<float>(P * r); float* dDX = bDX.up(DX0); float* ddA = bdA.up(dA0); float* ddB = bdB.up(dB0);
        for (const void* p : {(const void*)doff, (const void*)dxr, (const void*)dX, (const void*)dAp, (const void*)dBp, (const void*)dY, (const void*)dt,
                              (const void*)dDY, (const void*)dsc, (const void*)ddt, (const void*)dDX, (const void*)ddA, (const void*)ddB})
            chk(p);
        if (ok) {
            MoGl g{dAp, as, dBp, bs, in, out, r, 1.7f, doff, E, P + 3};
            mo_gl_tmp(g, dX, in, dxr, dt);
            mo_gl_out(g, dt, dY, out);
            mo_gl_dtmp(g, dDY, out, dxr, dsc, ddt);
            mo_gl_dx(g, ddt, dDX, in, 1);
            mo_gl_da(g, ddt, dX, in, dxr, ddA);
            mo_gl_db(g, dt, dDY, out, dxr, dsc, ddB);
            std::vector<float> tg = ql_down(dt, P * r), yg = ql_down(dY, P * out), dtg = ql_down(ddt, P * r), dxg = ql_down(dDX, P * in);
            std::vector<float> dag = ql_down(ddA, E * as), dbg = ql_down(ddB, E * bs);
            std::vector<double> rt(P * r), ry(P * out), rdt(P * r), rdx(P * in), rda(E * as, 0.0), rdb(E * bs, 0.0);
            for (int ex = 0; ex < E; ++ex)
                for (int row = off[ex]; row < off[ex + 1]; ++row) {
                    const float* x = &X[xrows[row] * in];
                    const float* dy = &DY[xrows[row] * out];
                    for (int kk = 0; kk < r; ++kk) {
                        double s = 0, sd = 0;
                        for (int i = 0; i < in; ++i) s += (double)x[i] * A[ex * as + kk * in + i];
                        for (int j = 0; j < out; ++j) sd += (double)dy[j] * B[ex * bs + j * r + kk];
                        rt[row * r + kk] = s;
                        rdt[row * r + kk] = 1.7 * sc[row] * sd;
                    }
                    for (int j = 0; j < out; ++j) {
                        double s = 0;
                        for (int kk = 0; kk < r; ++kk) s += rt[row * r + kk] * B[ex * bs + j * r + kk];
                        ry[row * out + j] = 1.7 * s;
                    }
                    for (int i = 0; i < in; ++i) {
                        double s = 0;
                        for (int kk = 0; kk < r; ++kk) s += rdt[row * r + kk] * A[ex * as + kk * in + i];
                        rdx[row * in + i] = s;
                    }
                    for (int kk = 0; kk < r; ++kk)
                        for (int i = 0; i < in; ++i) rda[ex * as + kk * in + i] += rdt[row * r + kk] * x[i];
                    for (int j = 0; j < out; ++j)
                        for (int kk = 0; kk < r; ++kk) rdb[ex * bs + j * r + kk] += 1.7 * sc[row] * dy[j] * rt[row * r + kk];
                }
            e[MO_LST_GL_FWD] = std::max(mo_rel(tg, rt), rel_err(yg.data(), Y0.data(), ry));
            e[MO_LST_GL_BWD] = std::max({mo_rel(dtg, rdt), rel_err(dxg.data(), DX0.data(), rdx), rel_err(dag.data(), dA0.data(), rda), rel_err(dbg.data(), dB0.data(), rdb)});
        }
    }
    // ---------- full MoE + expert LoRA vs fp64 (and B = 0 vs the plain MoE kernels)
    {
        const int T = 37, H = 128, I = 64, E = 6, k = 2, r = 4;
        const float s = 1.5f;
        HsfMoeWeights w{};
        w.hidden = H; w.inter = I; w.n_experts = E; w.top_k = k; w.norm_topk = 1;
        std::vector<float> Wr = rng.vec(E * H, 0.3f), Wg = rng.vec((size_t)E * I * H, 0.1f), Wu = rng.vec((size_t)E * I * H, 0.1f), Wd = rng.vec((size_t)E * H * I, 0.1f);
        std::vector<uint16_t> Wr16(E * H);
        for (int i = 0; i < E * H; ++i) { Wr16[i] = f2bf_bits(Wr[i]); Wr[i] = bf_bits2f(Wr16[i]); }
        auto quant = [&](std::vector<float>& W, int rows, int cols, std::vector<uint8_t>& c, std::vector<float>& sc) {
            c.assign((size_t)E * rows * cols / 2, 0); sc.assign((size_t)E * rows * cols / 64, 0.0f);
            for (int ex = 0; ex < E; ++ex) {
                nf4_quantize(&W[(size_t)ex * rows * cols], rows, cols, &c[(size_t)ex * rows * cols / 2], &sc[(size_t)ex * rows * cols / 64]);
                std::vector<float> dq = nf4_dequant(&c[(size_t)ex * rows * cols / 2], &sc[(size_t)ex * rows * cols / 64], rows, cols);
                std::copy(dq.begin(), dq.end(), W.begin() + (size_t)ex * rows * cols);
            }
        };
        std::vector<uint8_t> cg, cu, cd; std::vector<float> sg, su, sd;
        quant(Wg, I, H, cg, sg); quant(Wu, I, H, cu, su); quant(Wd, H, I, cd, sd);
        const long long ast[3] = {(long long)r * H, (long long)r * H, (long long)r * I}, bst[3] = {(long long)I * r, (long long)I * r, (long long)H * r};
        std::vector<float> La[3], Lb[3];
        for (int j = 0; j < 3; ++j) { La[j] = rng.vec(E * ast[j], 0.2f); Lb[j] = rng.vec(E * bst[j], 0.2f); }
        std::vector<float> x = rng.vec((size_t)T * H, 1.0f), dy = rng.vec((size_t)T * H, 1.0f);
        QlDevBuf bWr, bcg, bsg, bcu, bsu, bcd, bsd, bws, blw, bx, by, by0, bdy, bdx, bLa[3], bLb[3], bga[3], bgb[3], bzero;
        w.router_w = bWr.up(Wr16); w.gate_codes = bcg.up(cg); w.gate_scales = bsg.up(sg); w.up_codes = bcu.up(cu); w.up_scales = bsu.up(su);
        w.down_codes = bcd.up(cd); w.down_scales = bsd.up(sd);
        HsfMoeWorkspace ws{};
        MoLoraWs lw{};
        char* wsb = bws.alloc<char>(ql_moe_ws_layout(w, T, nullptr, nullptr));
        char* lwb = blw.alloc<char>(mo_moe_lora_ws_layout(T, k, I, r, nullptr, nullptr));
        chk(wsb); chk(lwb); chk(w.router_w); chk(w.gate_codes); chk(w.down_scales);
        if (!ok) goto done;
        ql_moe_ws_layout(w, T, wsb, &ws);
        mo_moe_lora_ws_layout(T, k, I, r, lwb, &lw);
        {
            HsfMoeLora L{};
            L.rank = r; L.scale = s;
            for (int j = 0; j < 3; ++j) {
                L.a[j] = bLa[j].up(La[j]); L.b[j] = bLb[j].up(Lb[j]);
                L.ga[j] = bga[j].alloc<float>(E * ast[j]); L.gb[j] = bgb[j].alloc<float>(E * bst[j]);
                L.a_stride[j] = ast[j]; L.b_stride[j] = bst[j];
                chk(L.a[j]); chk(L.b[j]); chk(L.ga[j]); chk(L.gb[j]);
            }
            const float* dxp = bx.up(x); float* dyo = by.alloc<float>((size_t)T * H); float* dyo0 = by0.alloc<float>((size_t)T * H);
            const float* ddy = bdy.up(dy); float* ddx = bdx.alloc<float>((size_t)T * H);
            chk(dxp); chk(dyo); chk(dyo0); chk(ddy); chk(ddx);
            if (!ok) goto done;
            for (int j = 0; j < 3; ++j) {
                std::vector<float> z0a(E * ast[j], 0.0f), z0b(E * bst[j], 0.0f);
                ql_h2d(L.ga[j], z0a.data(), z0a.size() * 4); ql_h2d(L.gb[j], z0b.data(), z0b.size() * 4);
            }
            // B = 0: must reproduce the plain MoE kernels
            HsfMoeLora L0 = L;
            std::vector<float> zb(E * bst[2] > E * bst[0] ? E * bst[2] : E * bst[0], 0.0f);
            float* dzero = bzero.up(zb);
            chk(dzero);
            if (!ok) goto done;
            for (int j = 0; j < 3; ++j) L0.b[j] = dzero;
            mo_moe_lora_forward(w, ws, L0, lw, dxp, dyo0, T, 0);
            std::vector<float> yl0 = ql_down(dyo0, (size_t)T * H);
            ql_moe_forward(w, ws, dxp, dyo0, T, 0);
            std::vector<float> yb = ql_down(dyo0, (size_t)T * H);
            e[MO_LST_ZERO_B] = mo_rel(yl0, std::vector<double>(yb.begin(), yb.end()));
            // full forward / backward
            mo_moe_lora_forward(w, ws, L, lw, dxp, dyo, T, 0);
            std::vector<float> yg = ql_down(dyo, (size_t)T * H);
            std::vector<int> topk = ql_down(ws.topk_idx, (size_t)T * k);
            mo_moe_lora_backward(w, ws, L, lw, dxp, ddy, ddx, T, 0);
            std::vector<float> dxg = ql_down(ddx, (size_t)T * H);
            // fp64 reference with the kernel's expert selection
            std::vector<double> ry((size_t)T * H, 0.0), rdx((size_t)T * H, 0.0), rga[3], rgb[3];
            for (int j = 0; j < 3; ++j) { rga[j].assign(E * ast[j], 0.0); rgb[j].assign(E * bst[j], 0.0); }
            for (int t = 0; t < T; ++t) {
                std::vector<double> lg(E), p(E);
                double mx = -1e300;
                for (int ex = 0; ex < E; ++ex) { double a = 0; for (int c = 0; c < H; ++c) a += (double)x[t * H + c] * Wr[ex * H + c]; lg[ex] = a; mx = std::max(mx, a); }
                double se = 0; for (int ex = 0; ex < E; ++ex) se += std::exp(lg[ex] - mx);
                for (int ex = 0; ex < E; ++ex) p[ex] = std::exp(lg[ex] - mx) / se;
                double ssel = 0; for (int j = 0; j < k; ++j) ssel += p[topk[t * k + j]];
                std::vector<double> wt(k), dwt(k);
                const float* xt = &x[t * H];
                const float* dyt = &dy[t * H];
                for (int j = 0; j < k; ++j) {
                    const int ex = topk[t * k + j];
                    wt[j] = p[ex] / ssel;
                    const float* wg = &Wg[(size_t)ex * I * H]; const float* wu = &Wu[(size_t)ex * I * H]; const float* wd = &Wd[(size_t)ex * H * I];
                    const float* ag = &La[0][ex * ast[0]]; const float* au = &La[1][ex * ast[1]]; const float* ad = &La[2][ex * ast[2]];
                    const float* bg = &Lb[0][ex * bst[0]]; const float* bu = &Lb[1][ex * bst[1]]; const float* bd = &Lb[2][ex * bst[2]];
                    std::vector<double> tg(r), tu(r), td(r), g(I), u(I), h(I), ye(H);
                    for (int kk = 0; kk < r; ++kk) { double a = 0, b = 0; for (int c = 0; c < H; ++c) { a += (double)xt[c] * ag[kk * H + c]; b += (double)xt[c] * au[kk * H + c]; } tg[kk] = a; tu[kk] = b; }
                    for (int i = 0; i < I; ++i) {
                        double a = 0, b = 0;
                        for (int c = 0; c < H; ++c) { a += (double)xt[c] * wg[i * H + c]; b += (double)xt[c] * wu[i * H + c]; }
                        for (int kk = 0; kk < r; ++kk) { a += s * tg[kk] * bg[i * r + kk]; b += s * tu[kk] * bu[i * r + kk]; }
                        g[i] = a; u[i] = b; h[i] = silu(a) * b;
                    }
                    for (int kk = 0; kk < r; ++kk) { double a = 0; for (int i = 0; i < I; ++i) a += h[i] * ad[kk * I + i]; td[kk] = a; }
                    double dwv = 0;
                    for (int c = 0; c < H; ++c) {
                        double a = 0; for (int i = 0; i < I; ++i) a += h[i] * wd[c * I + i];
                        for (int kk = 0; kk < r; ++kk) a += s * td[kk] * bd[c * r + kk];
                        ye[c] = a; ry[t * H + c] += wt[j] * a; dwv += dyt[c] * a;
                    }
                    dwt[j] = dwv;
                    // backward through the expert
                    std::vector<double> dye(H), dtd(r, 0.0), dh(I, 0.0), dg(I), du(I), dtg(r, 0.0), dtu(r, 0.0);
                    for (int c = 0; c < H; ++c) dye[c] = wt[j] * dyt[c];
                    for (int kk = 0; kk < r; ++kk) { double a = 0; for (int c = 0; c < H; ++c) a += dye[c] * bd[c * r + kk]; dtd[kk] = s * a; }
                    for (int i = 0; i < I; ++i) {
                        double a = 0; for (int c = 0; c < H; ++c) a += dye[c] * wd[c * I + i];
                        for (int kk = 0; kk < r; ++kk) a += dtd[kk] * ad[kk * I + i];
                        dh[i] = a;
                    }
                    for (int kk = 0; kk < r; ++kk) for (int i = 0; i < I; ++i) rga[2][ex * ast[2] + kk * I + i] += dtd[kk] * h[i];
                    for (int c = 0; c < H; ++c) for (int kk = 0; kk < r; ++kk) rgb[2][ex * bst[2] + c * r + kk] += s * dye[c] * td[kk];
                    for (int i = 0; i < I; ++i) {
                        const double sgm = 1.0 / (1.0 + std::exp(-g[i]));
                        dg[i] = dh[i] * u[i] * sgm * (1.0 + g[i] * (1.0 - sgm));
                        du[i] = dh[i] * g[i] * sgm;
                    }
                    for (int kk = 0; kk < r; ++kk) {
                        double a = 0, b = 0; for (int i = 0; i < I; ++i) { a += dg[i] * bg[i * r + kk]; b += du[i] * bu[i * r + kk]; }
                        dtg[kk] = s * a; dtu[kk] = s * b;
                    }
                    for (int c = 0; c < H; ++c) {
                        double a = 0;
                        for (int i = 0; i < I; ++i) a += dg[i] * wg[i * H + c] + du[i] * wu[i * H + c];
                        for (int kk = 0; kk < r; ++kk) a += dtg[kk] * ag[kk * H + c] + dtu[kk] * au[kk * H + c];
                        rdx[t * H + c] += a;
                    }
                    for (int kk = 0; kk < r; ++kk) for (int c = 0; c < H; ++c) { rga[0][ex * ast[0] + kk * H + c] += dtg[kk] * xt[c]; rga[1][ex * ast[1] + kk * H + c] += dtu[kk] * xt[c]; }
                    for (int i = 0; i < I; ++i) for (int kk = 0; kk < r; ++kk) { rgb[0][ex * bst[0] + i * r + kk] += s * dg[i] * tg[kk]; rgb[1][ex * bst[1] + i * r + kk] += s * du[i] * tu[kk]; }
                }
                // router path (renormalized top-k)
                double cdot = 0; for (int j = 0; j < k; ++j) cdot += dwt[j] * wt[j];
                std::vector<double> dp(E, 0.0);
                for (int j = 0; j < k; ++j) dp[topk[t * k + j]] += (dwt[j] - cdot) / ssel;
                double sdp = 0; for (int ex = 0; ex < E; ++ex) sdp += dp[ex] * p[ex];
                for (int ex = 0; ex < E; ++ex) {
                    const double dl = p[ex] * (dp[ex] - sdp);
                    for (int c = 0; c < H; ++c) rdx[t * H + c] += dl * Wr[ex * H + c];
                }
            }
            e[MO_LST_Y] = mo_rel(yg, ry);
            e[MO_LST_DX] = mo_rel(dxg, rdx);
            for (int j = 0; j < 3; ++j) {
                e[MO_LST_GRADS] = std::max(e[MO_LST_GRADS], mo_rel(ql_down(L.ga[j], E * ast[j]), rga[j]));
                e[MO_LST_GRADS] = std::max(e[MO_LST_GRADS], mo_rel(ql_down(L.gb[j], E * bst[j]), rgb[j]));
            }
        }
    }
done:
    bool pass = ok;
    for (int i = 0; i < MO_LST_N - 1; ++i) {
        errs[i] = static_cast<float>(e[i]);
        if (!(e[i] < MO_LST_TOL[i])) pass = false;
    }
    errs[MO_LST_ALL_PASS] = pass ? 1.0f : 0.0f;
    return ok;
}
