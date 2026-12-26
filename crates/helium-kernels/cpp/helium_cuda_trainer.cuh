// GPU-resident Transformer training engine (zero per-op host<->device copies).
// Included at the bottom of helium_cuda.cu.

#include <vector>
#include <cstdlib>

#if defined(__has_include) && !defined(__HIP_PLATFORM_AMD__) && !defined(HELIUM_USE_ROCM)
#  if __has_include(<cublasLt.h>)
#    include <cublasLt.h>
#    define HSF_HAS_CUBLASLT 1
#  endif
#elif defined(HSF_USE_HIPBLASLT)
#  define HSF_HAS_CUBLASLT 1
#endif

#if !defined(HSF_HAS_CUBLASLT)
// Minimal cuBLASLt + atomicMax stubs for scripts/check_cuda.sh (clang check without CUDA toolkit).
typedef struct cublasLtContext* cublasLtHandle_t;
typedef struct cublasLtMatmulDescStruct* cublasLtMatmulDesc_t;
typedef struct cublasLtMatrixLayoutStruct* cublasLtMatrixLayout_t;
typedef struct cublasLtMatmulPreferenceStruct* cublasLtMatmulPreference_t;
typedef enum {
    CUBLASLT_MATMUL_DESC_TRANSA = 3,
    CUBLASLT_MATMUL_DESC_TRANSB = 4,
    CUBLASLT_MATMUL_DESC_A_SCALE_POINTER = 17,
    CUBLASLT_MATMUL_DESC_B_SCALE_POINTER = 18,
    CUBLASLT_MATMUL_DESC_FAST_ACCUM = 23
} cublasLtMatmulDescAttributes_t;
typedef enum {
    CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES = 1
} cublasLtMatmulPreferenceAttributes_t;
typedef struct { uint64_t data[8]; } cublasLtMatmulAlgo_t;
typedef struct {
    cublasLtMatmulAlgo_t algo;
    size_t workspaceSize;
    cublasStatus_t state;
    float wavesCount;
    int reserved[4];
} cublasLtMatmulHeuristicResult_t;
#ifndef CUDA_R_8F_E4M3
#define CUDA_R_8F_E4M3 ((cudaDataType)28)
#endif
static inline cublasStatus_t cublasLtCreate(cublasLtHandle_t* lightHandle) {
    if (lightHandle) *lightHandle = nullptr;
    return (cublasStatus_t)1;
}
static inline cublasStatus_t cublasLtDestroy(cublasLtHandle_t) { return CUBLAS_STATUS_SUCCESS; }
static inline cublasStatus_t cublasLtMatmulDescCreate(cublasLtMatmulDesc_t* d, cublasComputeType_t, cudaDataType) {
    if (d) *d = nullptr;
    return (cublasStatus_t)1;
}
static inline cublasStatus_t cublasLtMatmulDescDestroy(cublasLtMatmulDesc_t) { return CUBLAS_STATUS_SUCCESS; }
static inline cublasStatus_t cublasLtMatmulDescSetAttribute(cublasLtMatmulDesc_t, cublasLtMatmulDescAttributes_t, const void*, size_t) {
    return (cublasStatus_t)1;
}
static inline cublasStatus_t cublasLtMatrixLayoutCreate(cublasLtMatrixLayout_t* l, cudaDataType, uint64_t, uint64_t, int64_t) {
    if (l) *l = nullptr;
    return (cublasStatus_t)1;
}
static inline cublasStatus_t cublasLtMatrixLayoutDestroy(cublasLtMatrixLayout_t) { return CUBLAS_STATUS_SUCCESS; }
static inline cublasStatus_t cublasLtMatmulPreferenceCreate(cublasLtMatmulPreference_t* p) {
    if (p) *p = nullptr;
    return (cublasStatus_t)1;
}
static inline cublasStatus_t cublasLtMatmulPreferenceDestroy(cublasLtMatmulPreference_t) { return CUBLAS_STATUS_SUCCESS; }
static inline cublasStatus_t cublasLtMatmulPreferenceSetAttribute(cublasLtMatmulPreference_t, cublasLtMatmulPreferenceAttributes_t, const void*, size_t) {
    return (cublasStatus_t)1;
}
static inline cublasStatus_t cublasLtMatmulAlgoGetHeuristic(cublasLtHandle_t, cublasLtMatmulDesc_t, cublasLtMatrixLayout_t, cublasLtMatrixLayout_t, cublasLtMatrixLayout_t, cublasLtMatrixLayout_t, cublasLtMatmulPreference_t, int, cublasLtMatmulHeuristicResult_t*, int* returnAlgoCount) {
    if (returnAlgoCount) *returnAlgoCount = 0;
    return (cublasStatus_t)1;
}
static inline cublasStatus_t cublasLtMatmul(cublasLtHandle_t, cublasLtMatmulDesc_t, const void*, const void*, cublasLtMatrixLayout_t, const void*, cublasLtMatrixLayout_t, const void*, const void*, cublasLtMatrixLayout_t, void*, cublasLtMatrixLayout_t, const cublasLtMatmulAlgo_t*, void*, size_t, cudaStream_t) {
    return (cublasStatus_t)1;
}
#if !defined(__HIP_PLATFORM_AMD__) && !defined(HELIUM_USE_ROCM)
__device__ unsigned int atomicMax(unsigned int*, unsigned int);
#endif
#endif

namespace {

// Opt-in per-phase GPU timing for the CUDA trainer (set HSF_CUDA_PROFILE=1). Uses CUDA events, so
// it measures device time per phase; prints averages every 50 micro-steps (first 5 reports only). Use it to find the hot
// spot (GEMMs vs attention vs cross-entropy) before optimizing kernels.
struct TrainerProfiler {
    bool enabled = false;
    bool active = false;   // true only inside forward_backward (not eval)
    int calls = 0;
    // phase events: 0 start, 1 after forward, 2 after cross-entropy, 3 after backward
    cudaEvent_t ph[4];
    std::vector<cudaEvent_t> attn_f0, attn_f1, attn_b0, attn_b1;
    double acc_fwd = 0, acc_ce = 0, acc_bwd = 0, acc_attn_f = 0, acc_attn_b = 0;
    const char* attn_name = "";

    void init(int n_layers) {
        enabled = std::getenv("HSF_CUDA_PROFILE") != nullptr;
        if (!enabled) return;
        for (auto& e : ph) cudaEventCreate(&e);
        for (auto* v : {&attn_f0, &attn_f1, &attn_b0, &attn_b1}) {
            v->resize(n_layers);
            for (auto& e : *v) cudaEventCreate(&e);
        }
    }
    void mark(int i) { if (enabled && active) cudaEventRecord(ph[i]); }
    void mark_attn(std::vector<cudaEvent_t>& v, int l) { if (enabled && active) cudaEventRecord(v[l]); }
    static double ms(cudaEvent_t a, cudaEvent_t b) { float t = 0.0f; cudaEventElapsedTime(&t, a, b); return t; }
    void finish(int n_layers) {
        if (!enabled || !active) return;
        active = false;
        cudaEventSynchronize(ph[3]);
        acc_fwd += ms(ph[0], ph[1]);
        acc_ce += ms(ph[1], ph[2]);
        acc_bwd += ms(ph[2], ph[3]);
        for (int l = 0; l < n_layers; ++l) {
            acc_attn_f += ms(attn_f0[l], attn_f1[l]);
            acc_attn_b += ms(attn_b0[l], attn_b1[l]);
        }
        if (++calls % 50 == 0) {
            double n = 50.0;
            std::printf("[cuda-profile] avg ms/micro-step: forward %.2f (attention %.2f) | cross-entropy %.2f | backward %.2f (attention %.2f) | total %.2f [attn=%s]\n",
                acc_fwd / n, acc_attn_f / n, acc_ce / n, acc_bwd / n, acc_attn_b / n, (acc_fwd + acc_ce + acc_bwd) / n, attn_name);
            std::fflush(stdout);
            acc_fwd = acc_ce = acc_bwd = acc_attn_f = acc_attn_b = 0;
            if (calls >= 250) enabled = false; // 5 reports are enough; stop adding event overhead
        }
    }
};

__global__ void embed_fwd_kernel(const int32_t* tokens, const float* emb, float* out, int rows, int dim) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = rows * dim;
    if (idx >= total) return;
    int r = idx / dim;
    int d = idx % dim;
    int tok = tokens[r];
    out[idx] = (tok >= 0) ? emb[static_cast<size_t>(tok) * dim + d] : 0.0f;
}

__global__ void embed_bwd_kernel(const int32_t* tokens, const float* dx, float* g_emb, int rows, int dim) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = rows * dim;
    if (idx >= total) return;
    int r = idx / dim;
    int d = idx % dim;
    int tok = tokens[r];
    if (tok >= 0) {
        atomicAdd(&g_emb[static_cast<size_t>(tok) * dim + d], dx[idx]);
    }
}

__global__ void add_inplace_kernel(float* dst, const float* src, size_t n) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx < n) dst[idx] += src[idx];
}

__global__ void add_bias_kernel(float* __restrict__ out, const float* __restrict__ bias, int rows, int cols) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = rows * cols;
    if (idx < total) out[idx] += bias[idx % cols];
}

__global__ void bias_bwd_kernel(const float* __restrict__ dout, float* __restrict__ dbias, int rows, int cols) {
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= cols) return;
    float sum = 0.0f;
    for (int r = 0; r < rows; ++r) {
        sum += dout[static_cast<size_t>(r) * cols + c];
    }
    dbias[c] += sum;
}

__global__ void scale_kernel(float* x, float s, size_t n) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx < n) x[idx] *= s;
}

__global__ void sum_sq_kernel(const float* x, size_t n, float* out_sum) {
    __shared__ double sdata[256];
    int tid = threadIdx.x;
    double sum = 0.0;
    for (size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + tid; i < n; i += static_cast<size_t>(gridDim.x) * blockDim.x) {
        double v = static_cast<double>(x[i]);
        sum += v * v;
    }
    sdata[tid] = sum;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (tid < s) sdata[tid] += sdata[tid + s];
        __syncthreads();
    }
    if (tid == 0) atomicAdd(out_sum, static_cast<float>(sdata[0]));
}

__global__ void f32_to_bf16_kernel(const float* __restrict__ src, uint16_t* __restrict__ dst, size_t n) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx < n) dst[idx] = static_cast<uint16_t>(mma_f2bf(src[idx]));
}

inline void launch_f32_to_bf16(const float* src, uint16_t* dst, size_t n) {
    if (n == 0) return;
    f32_to_bf16_kernel<<<static_cast<unsigned>((n + 255) / 256), 256>>>(src, dst, n);
}

__global__ void bf16_to_f32_kernel(const uint16_t* __restrict__ src, float* __restrict__ dst, size_t n) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx < n) {
        uint32_t bits = static_cast<uint32_t>(src[idx]) << 16;
        dst[idx] = __uint_as_float(bits);
    }
}

__global__ void add_bf16_to_f32_kernel(float* __restrict__ dst, const uint16_t* __restrict__ src, size_t n) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx < n) {
        uint32_t bits = static_cast<uint32_t>(src[idx]) << 16;
        dst[idx] += __uint_as_float(bits);
    }
}

// Fused RMSNorm forward with optional BF16 shadow output in a single pass over x.
// Uses warp-shuffle block_sum and caches up to 16 floats/thread (dim <= 4096 at 256 threads)
// in registers to avoid a second HBM read of x and eliminate a separate f32_to_bf16 launch.
__global__ void rmsnorm_bf16_fwd_kernel(
    const float* __restrict__ x,
    const float* __restrict__ w,
    float* __restrict__ norm_out,
    float* __restrict__ inv_rms,
    uint16_t* __restrict__ bf16_out,
    int rows, int dim, float eps
) {
    int r = blockIdx.x;
    if (r >= rows) return;
    size_t row_off = static_cast<size_t>(r) * dim;
    const float* xr = x + row_off;
    float* out = norm_out + row_off;
    uint16_t* bf_out = bf16_out ? (bf16_out + row_off) : nullptr;

    __shared__ float red[32];
    float reg[16];
    float local = 0.0f;
    int k = 0;
    for (int d = threadIdx.x; d < dim; d += blockDim.x, ++k) {
        float val = xr[d];
        if (k < 16) reg[k] = val;
        local += val * val;
    }
    float sum_sq = block_sum(local, red);
    float inv = rsqrtf(sum_sq / static_cast<float>(dim) + eps);
    if (inv_rms && threadIdx.x == 0) inv_rms[r] = inv;

    k = 0;
    for (int d = threadIdx.x; d < dim; d += blockDim.x, ++k) {
        float val = (k < 16) ? reg[k] : xr[d];
        float y = val * inv * w[d];
        out[d] = y;
        if (bf_out) bf_out[d] = static_cast<uint16_t>(mma_f2bf(y));
    }
}

// Fused residual add (x_mid += x_in) + RMSNorm forward + optional BF16 shadow output.
// Eliminates one full [rows, dim] HBM round-trip and the separate f32_to_bf16 launch per layer.
__global__ void add_rmsnorm_fwd_kernel(
    float* __restrict__ x_mid,
    const float* __restrict__ x_in,
    const float* __restrict__ w,
    float* __restrict__ norm_out,
    float* __restrict__ inv_rms,
    uint16_t* __restrict__ bf16_out,
    int rows, int dim, float eps
) {
    int r = blockIdx.x;
    if (r >= rows) return;
    size_t row_off = static_cast<size_t>(r) * dim;
    float* xm = x_mid + row_off;
    const float* xi = x_in + row_off;
    float* out = norm_out + row_off;
    uint16_t* bf_out = bf16_out ? (bf16_out + row_off) : nullptr;

    __shared__ float red[32];
    float reg[16];
    float local = 0.0f;
    int k = 0;
    for (int d = threadIdx.x; d < dim; d += blockDim.x, ++k) {
        float val = xm[d] + xi[d];
        xm[d] = val;
        if (k < 16) reg[k] = val;
        local += val * val;
    }
    float sum_sq = block_sum(local, red);
    float inv = rsqrtf(sum_sq / static_cast<float>(dim) + eps);
    if (inv_rms && threadIdx.x == 0) inv_rms[r] = inv;

    k = 0;
    for (int d = threadIdx.x; d < dim; d += blockDim.x, ++k) {
        float val = (k < 16) ? reg[k] : xm[d];
        float y = val * inv * w[d];
        out[d] = y;
        if (bf_out) bf_out[d] = static_cast<uint16_t>(mma_f2bf(y));
    }
}

// Warp-per-head fused QK-Norm + RoPE forward (4 warps / 128 threads per block).
// Uses warp-shuffle reductions with zero shared memory and zero __syncthreads(), and matches
// rope_kernel's exact (i, i + head_dim / 2) pairing and frequency math. When w == nullptr,
// skips RMSNorm and performs copy + RoPE in a single pass.
__global__ void qk_norm_rope_fwd_kernel(
    const float* __restrict__ x_in,
    const float* __restrict__ w,
    float* __restrict__ x_out,
    float* __restrict__ inv_rms,
    int rows, int seq_len, int n_heads, int head_dim,
    float eps, float theta
) {
    int warp_in_block = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int head_idx = (blockIdx.x << 2) + warp_in_block;
    int total_heads = rows * n_heads;
    if (head_idx >= total_heads) return;

    int r = head_idx / n_heads;
    int s = r % seq_len;
    float pos = static_cast<float>(s);
    int half = head_dim >> 1;

    size_t off = static_cast<size_t>(head_idx) * head_dim;
    const float* in_h = x_in + off;
    float* out_h = x_out + off;

    float r0[4], r1[4];
    float inv = 1.0f;
    if (w) {
        float local = 0.0f;
        int k = 0;
        for (int i = lane; i < half; i += 32, ++k) {
            float v0 = in_h[i];
            float v1 = in_h[i + half];
            if (k < 4) { r0[k] = v0; r1[k] = v1; }
            local += v0 * v0 + v1 * v1;
        }
        if ((head_dim & 1) && lane == 0) {
            float vt = in_h[head_dim - 1];
            local += vt * vt;
        }
        float sum_sq = warp_sum_bcast(local);
        inv = rsqrtf(sum_sq / static_cast<float>(head_dim) + eps);
        if (inv_rms && lane == 0) inv_rms[head_idx] = inv;
    }

    int k = 0;
    for (int i = lane; i < half; i += 32, ++k) {
        float x0 = (w && k < 4) ? r0[k] : in_h[i];
        float x1 = (w && k < 4) ? r1[k] : in_h[i + half];
        if (w) {
            x0 = x0 * inv * w[i];
            x1 = x1 * inv * w[i + half];
        }
        float freq = 1.0f / powf(theta, static_cast<float>(2 * i) / static_cast<float>(head_dim));
        float angle = pos * freq;
        float c = cosf(angle);
        float sn = sinf(angle);
        out_h[i] = x0 * c - x1 * sn;
        out_h[i + half] = x0 * sn + x1 * c;
    }
    if ((head_dim & 1) && lane == 0) {
        float vt = in_h[head_dim - 1];
        out_h[head_dim - 1] = w ? (vt * inv * w[head_dim - 1]) : vt;
    }
}

// RMSNorm backward launcher sized to small head_dim (32/64/128) for QK-Norm to avoid idle threads.
inline void launch_qk_rmsnorm_bwd(
    const float* dout, const float* x, const float* w, const float* inv_rms,
    float* dx, float* dweight, int rows, int dim
) {
    int blocks = rows < 1024 ? rows : 1024;
    if (blocks <= 0) return;
    int threads = (dim <= 32) ? 32 : ((dim <= 64) ? 64 : ((dim <= 128) ? 128 : 256));
    rmsnorm_bwd_kernel<<<blocks, threads, static_cast<size_t>(dim) * sizeof(float)>>>(
        dout, x, w, inv_rms, dx, dweight, rows, dim);
}

// Exact OCP FP8 E4M3FN conversion (round-to-nearest-even, saturate finite to 448.0f, no infinities).
__device__ __forceinline__ uint8_t f32_to_fp8_e4m3fn(float x) {
    uint32_t bits = __float_as_uint(x);
    uint8_t sign = static_cast<uint8_t>((bits >> 24) & 0x80u);
    uint32_t mag = bits & 0x7FFFFFFFu;
    if (mag > 0x7F800000u) return static_cast<uint8_t>(sign | 0x7Fu); // NaN
    if (mag >= 0x43E00000u) return static_cast<uint8_t>(sign | 0x7Eu); // Saturate >= 448.0f (incl. +Inf)
    int exp = static_cast<int>((mag >> 23) & 0xFFu) - 127;
    uint32_t mant = mag & 0x7FFFFFu;
    if (exp >= -6) {
        int e8 = exp + 7;
        uint32_t m3 = mant >> 20;
        uint32_t rem = mant & 0xFFFFFu;
        if (rem > 0x80000u || (rem == 0x80000u && (m3 & 1u))) {
            m3 += 1u;
            if (m3 == 8u) {
                m3 = 0u;
                e8 += 1;
            }
        }
        if (e8 > 15 || (e8 == 15 && m3 >= 7u)) {
            return static_cast<uint8_t>(sign | 0x7Eu);
        }
        return static_cast<uint8_t>(sign | (static_cast<uint32_t>(e8) << 3) | m3);
    }
    if (exp < -10) {
        return sign;
    }
    uint32_t full_mant = 0x800000u | mant;
    int shift = 14 - exp; // 21..24 for exp in -7..-10
    uint32_t m3 = full_mant >> shift;
    uint32_t half = 1u << (shift - 1);
    uint32_t rem = full_mant & ((1u << shift) - 1u);
    if (rem > half || (rem == half && (m3 & 1u))) {
        m3 += 1u;
    }
    return static_cast<uint8_t>(sign | m3);
}

__global__ void absmax_kernel(const float* __restrict__ src, size_t n, float* __restrict__ d_absmax) {
    __shared__ float smem[256];
    int tid = threadIdx.x;
    float local_max = 0.0f;
    for (size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + tid;
         i < n;
         i += static_cast<size_t>(gridDim.x) * blockDim.x) {
        float v = fabsf(src[i]);
        if (v > local_max) local_max = v;
    }
    smem[tid] = local_max;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (tid < s) {
            float other = smem[tid + s];
            if (other > smem[tid]) smem[tid] = other;
        }
        __syncthreads();
    }
    if (tid == 0) {
        // IEEE-754 non-negative float bit patterns preserve numerical order under unsigned max.
        atomicMax(reinterpret_cast<unsigned int*>(d_absmax), __float_as_uint(smem[0]));
    }
}

__global__ void f32_to_fp8_e4m3_scaled_kernel(
    const float* __restrict__ src,
    uint8_t* __restrict__ dst,
    const float* __restrict__ d_absmax,
    float* __restrict__ d_scale_out,
    size_t n
) {
    float scale = fmaxf((*d_absmax) * (1.0f / 448.0f), 1e-12f);
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        *d_scale_out = scale;
    }
    float inv_scale = 1.0f / scale;
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx < n) {
        dst[idx] = f32_to_fp8_e4m3fn(src[idx] * inv_scale);
    }
}

inline void launch_f32_to_fp8_e4m3(
    const float* src, uint8_t* dst, float* d_absmax_scratch, float* d_scale_out, size_t n
) {
    if (n == 0) return;
    cudaMemsetAsync(d_absmax_scratch, 0, sizeof(float));
    int abs_blocks = static_cast<int>(std::min<size_t>((n + 255) / 256, 2048));
    absmax_kernel<<<abs_blocks, 256>>>(src, n, d_absmax_scratch);
    f32_to_fp8_e4m3_scaled_kernel<<<static_cast<unsigned>((n + 255) / 256), 256>>>(
        src, dst, d_absmax_scratch, d_scale_out, n);
}

inline void dev_sgemm(
    cublasHandle_t cublas,
    bool trans_a, bool trans_b,
    int M, int N, int K,
    float alpha, const float* dA, const float* dB,
    float beta, float* dC
) {
    cublasOperation_t opB = trans_b ? CUBLAS_OP_T : CUBLAS_OP_N;
    cublasOperation_t opA = trans_a ? CUBLAS_OP_T : CUBLAS_OP_N;
    int ldb = trans_b ? K : N;
    int lda = trans_a ? M : K;
    cublasGemmEx(
        cublas, opB, opA,
        N, M, K,
        &alpha,
        dB, CUDA_R_32F, ldb,
        dA, CUDA_R_32F, lda,
        &beta,
        dC, CUDA_R_32F, N,
        CUBLAS_COMPUTE_32F_FAST_16BF,
        CUBLAS_GEMM_DEFAULT_TENSOR_OP
    );
}

// True BF16 Tensor-Core GEMM: A and B are BF16 (uint16_t bits), C is FP32, FP32 accumulation.
inline void dev_bgemm(
    cublasHandle_t cublas,
    bool trans_a, bool trans_b,
    int M, int N, int K,
    float alpha, const uint16_t* dA, const uint16_t* dB,
    float beta, float* dC
) {
    cublasOperation_t opB = trans_b ? CUBLAS_OP_T : CUBLAS_OP_N;
    cublasOperation_t opA = trans_a ? CUBLAS_OP_T : CUBLAS_OP_N;
    int ldb = trans_b ? K : N;
    int lda = trans_a ? M : K;
    cublasGemmEx(
        cublas, opB, opA,
        N, M, K,
        &alpha,
        dB, CUDA_R_16BF, ldb,
        dA, CUDA_R_16BF, lda,
        &beta,
        dC, CUDA_R_32F, N,
        CUBLAS_COMPUTE_32F,
        CUBLAS_GEMM_DEFAULT_TENSOR_OP
    );
}

inline bool fp8_gemm_shape_ok(bool trans_a, bool trans_b, int M, int N, int K) {
    // cuBLASLt FP8 Tensor Cores require op(lt_A)=T, op(lt_B)=N in column-major (row-major A @ B^T)
    // and M, N, K multiples of 16.
    return !trans_a && trans_b && M > 0 && N > 0 && K > 0 &&
           (M % 16 == 0) && (N % 16 == 0) && (K % 16 == 0);
}

struct Fp8PlanEntry {
    int M = 0, N = 0, K = 0;
    bool valid = false;
    cublasLtMatmulDesc_t desc = nullptr;
    cublasLtMatrixLayout_t a_desc = nullptr;
    cublasLtMatrixLayout_t b_desc = nullptr;
    cublasLtMatrixLayout_t c_desc = nullptr;
    cublasLtMatmulAlgo_t algo{};
};

inline void fp8_plan_cache_clear(std::vector<Fp8PlanEntry>& cache) {
    for (auto& e : cache) {
        if (e.c_desc) cublasLtMatrixLayoutDestroy(e.c_desc);
        if (e.b_desc) cublasLtMatrixLayoutDestroy(e.b_desc);
        if (e.a_desc) cublasLtMatrixLayoutDestroy(e.a_desc);
        if (e.desc) cublasLtMatmulDescDestroy(e.desc);
    }
    cache.clear();
}

// FP8 (E4M3) Tensor-Core GEMM via cuBLASLt with per-shape (M, N, K) descriptor & heuristic caching:
// Row-major C[M, N] = alpha * (scale_a * A[M, K]) @ (scale_b * B[N, K])^T + beta * C[M, N]
// Exact FP32 accumulation (FAST_ACCUM = 0) for training stability. Returns false if unsupported
// so callers cleanly fall back to BF16/FP32 GEMM.
inline bool dev_fp8_gemm(
    cublasLtHandle_t cublas_lt,
    std::vector<Fp8PlanEntry>& plan_cache,
    void* workspace, size_t workspace_bytes,
    bool trans_a, bool trans_b,
    int M, int N, int K,
    float alpha,
    const uint8_t* dA, const float* d_scale_a,
    const uint8_t* dB, const float* d_scale_b,
    float beta, float* dC
) {
    if (!cublas_lt || !fp8_gemm_shape_ok(trans_a, trans_b, M, N, K)) return false;

    Fp8PlanEntry* plan = nullptr;
    for (auto& e : plan_cache) {
        if (e.M == M && e.N == N && e.K == K) {
            plan = &e;
            break;
        }
    }
    if (!plan) {
        Fp8PlanEntry entry{};
        entry.M = M;
        entry.N = N;
        entry.K = K;
        cublasLtMatmulPreference_t pref = nullptr;
        auto cleanup_fail = [&]() {
            if (pref) cublasLtMatmulPreferenceDestroy(pref);
            if (entry.c_desc) { cublasLtMatrixLayoutDestroy(entry.c_desc); entry.c_desc = nullptr; }
            if (entry.b_desc) { cublasLtMatrixLayoutDestroy(entry.b_desc); entry.b_desc = nullptr; }
            if (entry.a_desc) { cublasLtMatrixLayoutDestroy(entry.a_desc); entry.a_desc = nullptr; }
            if (entry.desc) { cublasLtMatmulDescDestroy(entry.desc); entry.desc = nullptr; }
        };
        cublasOperation_t op_a = CUBLAS_OP_T;
        cublasOperation_t op_b = CUBLAS_OP_N;
        int8_t fast_accum = 0;
        const void* scale_lt_a = static_cast<const void*>(d_scale_b);
        const void* scale_lt_b = static_cast<const void*>(d_scale_a);
        uint64_t max_ws = static_cast<uint64_t>(workspace_bytes);
        cublasLtMatmulHeuristicResult_t heuristic{};
        int returned = 0;
        if (cublasLtMatmulDescCreate(&entry.desc, CUBLAS_COMPUTE_32F, CUDA_R_32F) == CUBLAS_STATUS_SUCCESS &&
            cublasLtMatmulDescSetAttribute(entry.desc, CUBLASLT_MATMUL_DESC_TRANSA, &op_a, sizeof(op_a)) == CUBLAS_STATUS_SUCCESS &&
            cublasLtMatmulDescSetAttribute(entry.desc, CUBLASLT_MATMUL_DESC_TRANSB, &op_b, sizeof(op_b)) == CUBLAS_STATUS_SUCCESS &&
            cublasLtMatmulDescSetAttribute(entry.desc, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &scale_lt_a, sizeof(scale_lt_a)) == CUBLAS_STATUS_SUCCESS &&
            cublasLtMatmulDescSetAttribute(entry.desc, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &scale_lt_b, sizeof(scale_lt_b)) == CUBLAS_STATUS_SUCCESS &&
            cublasLtMatmulDescSetAttribute(entry.desc, CUBLASLT_MATMUL_DESC_FAST_ACCUM, &fast_accum, sizeof(fast_accum)) == CUBLAS_STATUS_SUCCESS &&
            cublasLtMatrixLayoutCreate(&entry.a_desc, CUDA_R_8F_E4M3, static_cast<uint64_t>(K), static_cast<uint64_t>(N), static_cast<int64_t>(K)) == CUBLAS_STATUS_SUCCESS &&
            cublasLtMatrixLayoutCreate(&entry.b_desc, CUDA_R_8F_E4M3, static_cast<uint64_t>(K), static_cast<uint64_t>(M), static_cast<int64_t>(K)) == CUBLAS_STATUS_SUCCESS &&
            cublasLtMatrixLayoutCreate(&entry.c_desc, CUDA_R_32F, static_cast<uint64_t>(N), static_cast<uint64_t>(M), static_cast<int64_t>(N)) == CUBLAS_STATUS_SUCCESS &&
            cublasLtMatmulPreferenceCreate(&pref) == CUBLAS_STATUS_SUCCESS &&
            cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &max_ws, sizeof(max_ws)) == CUBLAS_STATUS_SUCCESS &&
            cublasLtMatmulAlgoGetHeuristic(cublas_lt, entry.desc, entry.a_desc, entry.b_desc, entry.c_desc, entry.c_desc, pref, 1, &heuristic, &returned) == CUBLAS_STATUS_SUCCESS &&
            returned > 0) {
            cublasLtMatmulPreferenceDestroy(pref);
            entry.algo = heuristic.algo;
            entry.valid = true;
        } else {
            cleanup_fail();
            entry.valid = false;
        }
        plan_cache.push_back(entry);
        plan = &plan_cache.back();
    }
    if (!plan->valid) return false;

    const void* scale_lt_a = static_cast<const void*>(d_scale_b);
    const void* scale_lt_b = static_cast<const void*>(d_scale_a);
    if (cublasLtMatmulDescSetAttribute(plan->desc, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &scale_lt_a, sizeof(scale_lt_a)) != CUBLAS_STATUS_SUCCESS ||
        cublasLtMatmulDescSetAttribute(plan->desc, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &scale_lt_b, sizeof(scale_lt_b)) != CUBLAS_STATUS_SUCCESS) {
        return false;
    }

    cublasStatus_t st = cublasLtMatmul(
        cublas_lt, plan->desc,
        &alpha,
        dB, plan->a_desc,
        dA, plan->b_desc,
        &beta,
        dC, plan->c_desc,
        dC, plan->c_desc,
        &plan->algo,
        workspace, workspace_bytes,
        nullptr
    );
    return st == CUBLAS_STATUS_SUCCESS;
}

struct DeviceLayerActs {
    float* x_in = nullptr;
    float* attn_norm_out = nullptr;
    float* attn_inv_rms = nullptr;
    float* q_raw = nullptr;
    float* k_raw = nullptr;
    float* q_rope = nullptr;
    float* k_rope = nullptr;
    float* v = nullptr;
    float* q_inv_rms = nullptr;
    float* k_inv_rms = nullptr;
    float* attn_out = nullptr;
    float* lse = nullptr;
    float* x_mid = nullptr;
    float* ffn_norm_out = nullptr;
    float* ffn_inv_rms = nullptr;
    float* gate = nullptr;
    float* up = nullptr;
    float* swiglu_out = nullptr;
};

enum { ATTN_KERNEL_NAIVE = 0, ATTN_KERNEL_TILED = 1, ATTN_KERNEL_MMA = 2 };

inline const char* attn_kernel_name(int kind) {
    switch (kind) {
        case ATTN_KERNEL_MMA: return "mma (tensor-core BF16 flash-attention)";
        case ATTN_KERNEL_TILED: return "tiled (shared-memory FP32)";
        default: return "naive (warp-per-query FP32)";
    }
}

// Pick the attention kernels for `head_dim`. Override with HSF_ATTN_KERNEL=mma|tiled|naive
// (HSF_ATTN_NAIVE=1 is still honoured). Unsupported requests fall back: mma -> tiled -> naive.
inline int select_attn_kernel(int head_dim) {
    const char* env = std::getenv("HSF_ATTN_KERNEL");
    int want = ATTN_KERNEL_MMA;
    if (std::getenv("HSF_ATTN_NAIVE") != nullptr) want = ATTN_KERNEL_NAIVE;
    if (env && *env) {
        if (std::strcmp(env, "mma") == 0) want = ATTN_KERNEL_MMA;
        else if (std::strcmp(env, "tiled") == 0) want = ATTN_KERNEL_TILED;
        else if (std::strcmp(env, "naive") == 0) want = ATTN_KERNEL_NAIVE;
        else std::printf("[cuda-trainer] unknown HSF_ATTN_KERNEL=%s (expected mma|tiled|naive); using default\n", env);
    }
    if (want == ATTN_KERNEL_MMA && !attn_mma_supported(head_dim)) want = ATTN_KERNEL_TILED;
    if (want == ATTN_KERNEL_TILED && head_dim > ATTN_MAX_HD) want = ATTN_KERNEL_NAIVE;
    return want;
}

// Causal GQA attention forward for training (seq_q == seq_kv, pos_offset 0): out, lse.
inline void attn_train_fwd(int kind, const float* q, const float* k, const float* v, float* out, float* lse,
                           int batch, int seq, int n_heads, int n_kv_heads, int head_dim, float scale,
                           const int32_t* doc_ids = nullptr) {
    if (kind == ATTN_KERNEL_MMA) {
        launch_attn_fwd_mma(q, k, v, out, lse, batch, seq, n_heads, n_kv_heads, head_dim, scale, doc_ids);
    } else if (kind == ATTN_KERNEL_TILED) {
        int qblocks = (seq + ATTN_QB - 1) / ATTN_QB;
        attn_fwd_tiled_kernel<<<batch * n_heads * qblocks, 32 * ATTN_QB, attn_fwd_smem(head_dim)>>>(
            q, k, v, out, lse, batch, seq, n_heads, n_kv_heads, head_dim, scale, doc_ids);
    } else {
        causal_gqa_fwd_kernel<<<batch * seq * n_heads, 32>>>(
            q, k, v, out, lse, batch, seq, seq, n_heads, n_kv_heads, head_dim, 0, scale, doc_ids);
    }
}

// Causal GQA attention backward for training: dq/dk/dv are accumulated (+=). d_buf: [B, H, T] scratch.
inline void attn_train_bwd(int kind, const float* q, const float* k, const float* v, const float* out, const float* lse,
                           const float* dout, float* dq, float* dk, float* dv, float* d_buf,
                           int batch, int seq, int n_heads, int n_kv_heads, int head_dim, float scale,
                           const int32_t* doc_ids = nullptr) {
    if (kind == ATTN_KERNEL_MMA) {
        launch_attn_bwd_mma(q, k, v, out, lse, dout, dq, dk, dv, d_buf, batch, seq, n_heads, n_kv_heads, head_dim, scale, doc_ids);
    } else if (kind == ATTN_KERNEL_TILED) {
        int blocks = (seq + ATTN_QB - 1) / ATTN_QB;
        attn_bwd_dq_tiled_kernel<<<batch * n_heads * blocks, 32 * ATTN_QB, attn_dq_smem(head_dim)>>>(
            q, k, v, out, lse, dout, dq, d_buf, batch, seq, n_heads, n_kv_heads, head_dim, scale, doc_ids);
        attn_bwd_dkv_tiled_kernel<<<batch * n_kv_heads * blocks, 32 * ATTN_QB, attn_dkv_smem(head_dim)>>>(
            q, k, v, lse, dout, d_buf, dk, dv, batch, seq, n_heads, n_kv_heads, head_dim, scale, doc_ids);
    } else {
        causal_gqa_bwd_dq_kernel<<<batch * seq * n_heads, 32>>>(
            q, k, v, out, lse, dout, dq, batch, seq, seq, n_heads, n_kv_heads, head_dim, 0, scale, d_buf, doc_ids);
        causal_gqa_bwd_dkv_kernel<<<batch * seq * n_kv_heads, 32>>>(
            q, k, v, out, lse, dout, dk, dv, batch, seq, seq, n_heads, n_kv_heads, head_dim, 0, scale, d_buf, doc_ids);
    }
}

// ------------------------------------------------------------------------------------------
// GPU-native Muon optimizer kernels (5-step quintic Newton–Schulz orthogonalization via cuBLAS).
// ------------------------------------------------------------------------------------------

__global__ void muon_nesterov_kernel(
    const float* __restrict__ grad,
    float* __restrict__ m_buf,
    float* __restrict__ nesterov,
    float clip_scale,
    float muon_beta,
    size_t n
) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx < n) {
        float g = grad[idx] * clip_scale;
        float b = muon_beta * m_buf[idx] + g;
        m_buf[idx] = b;
        nesterov[idx] = g + muon_beta * b;
    }
}

__global__ void muon_prep_x_kernel(
    const float* __restrict__ nesterov,
    const float* __restrict__ d_sq_sum,
    float* __restrict__ x_out,
    int rows, int cols, int transposed
) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t total = static_cast<size_t>(rows) * cols;
    if (idx >= total) return;
    float inv_norm = 1.0f / (sqrtf(*d_sq_sum) + 1e-7f);
    if (transposed) {
        int r = static_cast<int>(idx / cols);
        int c = static_cast<int>(idx % cols);
        x_out[static_cast<size_t>(c) * rows + r] = nesterov[idx] * inv_norm;
    } else {
        x_out[idx] = nesterov[idx] * inv_norm;
    }
}

__global__ void muon_poly_b_kernel(
    const float* __restrict__ a_mat,
    const float* __restrict__ a2_mat,
    float* __restrict__ b_mat,
    float b_coeff, float c_coeff,
    size_t n
) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx < n) {
        b_mat[idx] = b_coeff * a_mat[idx] + c_coeff * a2_mat[idx];
    }
}

__global__ void muon_axpy_update_kernel(
    float* __restrict__ x_mat,
    const float* __restrict__ bx_mat,
    float a_coeff,
    size_t n
) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx < n) {
        x_mat[idx] = a_coeff * x_mat[idx] + bx_mat[idx];
    }
}

__global__ void muon_apply_update_kernel(
    float* __restrict__ param,
    const float* __restrict__ x_ortho,
    float decay_factor,
    float step_lr,
    int rows, int cols, int transposed
) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t total = static_cast<size_t>(rows) * cols;
    if (idx >= total) return;
    float o;
    if (transposed) {
        int r = static_cast<int>(idx / cols);
        int c = static_cast<int>(idx % cols);
        o = x_ortho[static_cast<size_t>(c) * rows + r];
    } else {
        o = x_ortho[idx];
    }
    param[idx] = param[idx] * decay_factor - step_lr * o;
}

// Run one GPU-native Muon step on a 2D row-major matrix [rows, cols] using cuBLAS Sgemm.
// All pointers are device pointers; scratch buffers must hold:
//   d_nesterov, d_x, d_bx >= rows * cols floats; d_a, d_a2, d_b >= min(rows, cols)^2 floats.
inline void launch_gpu_muon_matrix_step(
    cublasHandle_t cublas,
    float* d_param,
    const float* d_grad,
    float* d_m,
    float* d_nesterov,
    float* d_x,
    float* d_bx,
    float* d_a,
    float* d_a2,
    float* d_b,
    float* d_sq_sum,
    int rows, int cols,
    float clip_scale,
    float muon_lr,
    float muon_beta,
    float weight_decay
) {
    if (rows <= 0 || cols <= 0) return;
    const size_t total = static_cast<size_t>(rows) * cols;
    const unsigned blocks = static_cast<unsigned>((total + 255) / 256);

    // 1. Nesterov momentum update: buf = beta * buf + g; nesterov = g + beta * buf.
    muon_nesterov_kernel<<<blocks, 256>>>(d_grad, d_m, d_nesterov, clip_scale, muon_beta, total);

    // 2. Frobenius norm + normalize (+ auto-transpose when rows > cols so m <= n).
    cudaMemsetAsync(d_sq_sum, 0, sizeof(float));
    int sum_blocks = static_cast<int>(std::min<size_t>(blocks, 2048));
    sum_sq_kernel<<<sum_blocks, 256>>>(d_nesterov, total, d_sq_sum);

    const bool transposed = (rows > cols);
    const int m = transposed ? cols : rows;
    const int n = transposed ? rows : cols;
    muon_prep_x_kernel<<<blocks, 256>>>(d_nesterov, d_sq_sum, d_x, rows, cols, transposed ? 1 : 0);

    // 3. 5-step quintic Newton–Schulz orthogonalization via cublasSgemm:
    //    A = X X^T, B = b A + c A^2, X = a X + B X
    constexpr float NS_A = 3.4445f;
    constexpr float NS_B = -4.7750f;
    constexpr float NS_C = 2.0315f;
    const float one = 1.0f;
    const float zero = 0.0f;
    const size_t mm = static_cast<size_t>(m) * m;
    const unsigned mm_blocks = static_cast<unsigned>((mm + 255) / 256);

    for (int iter = 0; iter < 5; ++iter) {
        // Row-major A[m, m] = X[m, n] @ X[m, n]^T
        cublasSgemm(cublas, CUBLAS_OP_T, CUBLAS_OP_N, m, m, n, &one, d_x, n, d_x, n, &zero, d_a, m);
        // Row-major A^2[m, m] = A[m, m] @ A[m, m]
        cublasSgemm(cublas, CUBLAS_OP_N, CUBLAS_OP_N, m, m, m, &one, d_a, m, d_a, m, &zero, d_a2, m);
        // B = b*A + c*A^2
        muon_poly_b_kernel<<<mm_blocks, 256>>>(d_a, d_a2, d_b, NS_B, NS_C, mm);
        // Row-major BX[m, n] = B[m, m] @ X[m, n]  <=> col-major (BX)^T[n, m] = X^T[n, m] @ B^T[m, m]
        cublasSgemm(cublas, CUBLAS_OP_N, CUBLAS_OP_N, n, m, m, &one, d_x, n, d_b, m, &zero, d_bx, n);
        // X = a*X + BX
        muon_axpy_update_kernel<<<blocks, 256>>>(d_x, d_bx, NS_A, total);
    }

    // 4. RMS aspect scaling sqrt(max(1, rows / cols)) + decoupled weight decay + un-transpose.
    const float aspect = sqrtf(fmaxf(1.0f, static_cast<float>(rows) / static_cast<float>(cols)));
    const float step_lr = muon_lr * aspect;
    const float decay_factor = 1.0f - muon_lr * weight_decay;
    muon_apply_update_kernel<<<blocks, 256>>>(
        d_param, d_x, decay_factor, step_lr, rows, cols, transposed ? 1 : 0);
}

struct CudaTrainerState {
    int device_id = 0;
    int vocab_size, dim, hidden_dim, n_layers, n_heads, n_kv_heads, head_dim;
    int q_dim, kv_dim, max_rows;
    int lm_chunk = 512;
    float rope_theta, rms_norm_eps;
    float z_loss_weight = 0.0f;
    bool qk_norm, qkv_bias, tie_word_embeddings;
    bool use_bf16_gemm = true;
    // lm_head (incl. tied input embeddings) GEMMs in BF16. Off by default: the logits / softmax
    // cross-entropy path and, with tied embeddings, the embedding gradient are precision-sensitive,
    // so they run in FP32/TF32. Opt in with HSF_LM_HEAD_BF16=1.
    bool lm_head_bf16 = false;
    bool use_fp8_gemm = false;
    bool grad_checkpoint = false;
    cublasHandle_t cublas = nullptr;
    cublasLtHandle_t cublas_lt = nullptr;
    void* d_lt_workspace = nullptr;
    size_t lt_workspace_bytes = 32ULL * 1024ULL * 1024ULL; // 32 MB cuBLASLt workspace

    std::vector<float*> d_params;
    std::vector<uint16_t*> d_params_bf16;
    std::vector<uint8_t*> d_params_fp8;
    std::vector<float*> d_param_fp8_scale;
    std::vector<float*> d_grads;
    std::vector<float*> d_m;
    std::vector<float*> d_v;
    std::vector<size_t> param_sizes;
    // 1 = apply decoupled weight decay, 0 = exempt (RMSNorm gains and biases), matching the host AdamW.
    std::vector<uint8_t> decay;
    // 2D hidden projection dimensions for GPU-native Muon (0 = non-Muon / AdamW parameter).
    std::vector<int> param_rows;
    std::vector<int> param_cols;

    // GPU-resident ZeRO-1 optimizer state sharding metadata.
    // When zero_world_size > 1, d_m[i] and d_v[i] are ONLY allocated on GPU for parameters
    // where owner_rank[i] == zero_rank (non-owned parameters hold nullptr = 0 bytes VRAM).
    int zero_rank = 0;
    int zero_world_size = 1;
    std::vector<int> owner_rank;
    size_t zero_opt_bytes = 0;

    // Reusable Muon Newton–Schulz scratch buffers (allocated lazily on first Muon step).
    float* d_muon_nesterov = nullptr;
    float* d_muon_x = nullptr;
    float* d_muon_bx = nullptr;
    float* d_muon_a = nullptr;
    float* d_muon_a2 = nullptr;
    float* d_muon_b = nullptr;
    bool muon_scratch_ready = false;

    // Reusable BF16 scratch buffers for activation/gradient casts before dev_bgemm.
    uint16_t* d_bf16_a = nullptr;
    uint16_t* d_bf16_b = nullptr;

    // Reusable FP8 (E4M3) activation scratch buffers and per-tensor device scales.
    uint8_t* d_fp8_a = nullptr;
    uint8_t* d_fp8_b = nullptr;
    float* d_fp8_scale_a = nullptr;
    float* d_fp8_scale_b = nullptr;
    float* d_fp8_absmax = nullptr;
    std::vector<Fp8PlanEntry> fp8_plans;

    std::vector<DeviceLayerActs> acts;
    DeviceLayerActs recompute_acts; // shared layer workspace when grad_checkpoint == true
    float* d_x_last = nullptr;
    float* d_final_norm_out = nullptr;
    float* d_final_inv_rms = nullptr;
    float* d_logits_chunk = nullptr; // [lm_chunk, vocab_size] reused for logits + in-place dlogits
    float* d_row_losses = nullptr;

    // Backward scratch buffers (reused across layers)
    float* d_dx = nullptr;
    float* d_dx_mid = nullptr;
    float* d_dfinal_norm_out = nullptr;
    float* d_dswiglu = nullptr;
    float* d_dgate = nullptr;
    float* d_dup = nullptr;
    float* d_dffn_norm_out = nullptr;
    float* d_dattn_out = nullptr;
    float* d_dq_rope = nullptr;
    float* d_dk_rope = nullptr;
    float* d_dv = nullptr;
    float* d_dq_raw = nullptr;
    float* d_dk_raw = nullptr;
    float* d_dattn_norm_out = nullptr;
    float* d_attn_D = nullptr; // <o_i, do_i> per (row, head), shared by attention dq/dkv kernels

    // Reusable multi-GPU gradient allreduce staging buffers (allocated lazily on device 0).
    float* d_allreduce_buf = nullptr;
    size_t allreduce_buf_elems = 0;
    float* h_allreduce_buf = nullptr;
    size_t h_allreduce_buf_elems = 0;

    int32_t* d_tokens = nullptr;
    int32_t* d_targets = nullptr;
    int32_t* d_doc_ids = nullptr;
    float* d_norm_acc = nullptr;
    float* h_row_losses = nullptr;
    TrainerProfiler prof;
    // Attention kernel family (see select_attn_kernel): tensor-core mma (default on sm_80+ with
    // head_dim 64/128), shared-memory tiled FP32, or the original warp-per-query kernels.
    int attn_kernel = ATTN_KERNEL_TILED;
};

static float* dev_alloc(size_t count) {
    float* p = nullptr;
    if (count == 0) count = 1;
    if (cudaMalloc(&p, count * sizeof(float)) != cudaSuccess) return nullptr;
    return p;
}

static uint16_t* dev_alloc_bf16(size_t count) {
    uint16_t* p = nullptr;
    if (count == 0) count = 1;
    if (cudaMalloc(&p, count * sizeof(uint16_t)) != cudaSuccess) return nullptr;
    return p;
}

static uint8_t* dev_alloc_fp8(size_t count) {
    uint8_t* p = nullptr;
    if (count == 0) count = 1;
    if (cudaMalloc(&p, count * sizeof(uint8_t)) != cudaSuccess) return nullptr;
    return p;
}

static void dev_free(void* p) {
    if (p) cudaFree(p);
}

static bool alloc_layer_acts(
    DeviceLayerActs& a, size_t r,
    int dim, int q_dim, int kv_dim, int n_heads, int n_kv_heads, int hidden_dim,
    bool qk_norm, bool alloc_x_in
) {
    if (alloc_x_in) a.x_in = dev_alloc(r * dim);
    a.attn_norm_out = dev_alloc(r * dim);
    a.attn_inv_rms = dev_alloc(r);
    a.q_raw = dev_alloc(r * q_dim);
    a.k_raw = dev_alloc(r * kv_dim);
    a.q_rope = dev_alloc(r * q_dim);
    a.k_rope = dev_alloc(r * kv_dim);
    a.v = dev_alloc(r * kv_dim);
    if (qk_norm) {
        a.q_inv_rms = dev_alloc(r * n_heads);
        a.k_inv_rms = dev_alloc(r * n_kv_heads);
    }
    a.attn_out = dev_alloc(r * q_dim);
    a.lse = dev_alloc(r * n_heads);
    a.x_mid = dev_alloc(r * dim);
    a.ffn_norm_out = dev_alloc(r * dim);
    a.ffn_inv_rms = dev_alloc(r);
    a.gate = dev_alloc(r * hidden_dim);
    a.up = dev_alloc(r * hidden_dim);
    a.swiglu_out = dev_alloc(r * hidden_dim);
    bool ok = (!alloc_x_in || a.x_in) && a.attn_norm_out && a.attn_inv_rms &&
              a.q_raw && a.k_raw && a.q_rope && a.k_rope && a.v &&
              (!qk_norm || (a.q_inv_rms && a.k_inv_rms)) &&
              a.attn_out && a.lse && a.x_mid && a.ffn_norm_out && a.ffn_inv_rms &&
              a.gate && a.up && a.swiglu_out;
    return ok;
}

static void free_layer_acts(DeviceLayerActs& a) {
    dev_free(a.x_in); dev_free(a.attn_norm_out); dev_free(a.attn_inv_rms);
    dev_free(a.q_raw); dev_free(a.k_raw); dev_free(a.q_rope); dev_free(a.k_rope); dev_free(a.v);
    dev_free(a.q_inv_rms); dev_free(a.k_inv_rms); dev_free(a.attn_out); dev_free(a.lse);
    dev_free(a.x_mid); dev_free(a.ffn_norm_out); dev_free(a.ffn_inv_rms);
    dev_free(a.gate); dev_free(a.up); dev_free(a.swiglu_out);
    a = DeviceLayerActs{};
}

// Deterministically partition parameters across `world_size` ranks using greedy LPT
// load balancing weighted by each parameter's optimizer state size (1x for Muon 2D hidden
// matrices when v_ptrs[i] == nullptr, 2x for AdamW parameters), matching
// `helium_core::optim::partition_params` identically.
static std::vector<int> compute_zero1_owners(
    const std::vector<size_t>& param_sizes,
    const std::vector<int>& param_rows,
    const std::vector<int>& param_cols,
    const float* const* v_ptrs,
    int world_size
) {
    size_t n = param_sizes.size();
    std::vector<int> owners(n, 0);
    if (world_size <= 1 || n == 0) return owners;

    std::vector<std::pair<size_t, size_t>> indexed;
    indexed.reserve(n);
    for (size_t i = 0; i < n; ++i) {
        bool muon_only = (v_ptrs && !v_ptrs[i] && param_rows[i] > 0 && param_cols[i] > 0);
        size_t mult = muon_only ? 1ULL : 2ULL;
        indexed.push_back({i, param_sizes[i] * mult});
    }
    std::sort(indexed.begin(), indexed.end(), [](const auto& a, const auto& b) {
        if (a.second != b.second) return a.second > b.second;
        return a.first < b.first;
    });

    std::vector<size_t> rank_loads(static_cast<size_t>(world_size), 0);
    for (const auto& item : indexed) {
        int best_rank = 0;
        size_t best_load = rank_loads[0];
        for (int r = 1; r < world_size; ++r) {
            if (rank_loads[static_cast<size_t>(r)] < best_load) {
                best_load = rank_loads[static_cast<size_t>(r)];
                best_rank = r;
            }
        }
        owners[item.first] = best_rank;
        rank_loads[static_cast<size_t>(best_rank)] += item.second;
    }
    return owners;
}

static void refresh_bf16_weights(CudaTrainerState* st) {
    if (!st->use_bf16_gemm) return;
    for (size_t i = 0; i < st->d_params_bf16.size(); ++i) {
        if (st->d_params_bf16[i]) {
            launch_f32_to_bf16(st->d_params[i], st->d_params_bf16[i], st->param_sizes[i]);
        }
    }
}

static void refresh_fp8_weights(CudaTrainerState* st) {
    if (!st->use_fp8_gemm) return;
    for (size_t i = 0; i < st->d_params_fp8.size(); ++i) {
        if (st->d_params_fp8[i]) {
            launch_f32_to_fp8_e4m3(
                st->d_params[i], st->d_params_fp8[i],
                st->d_fp8_absmax, st->d_param_fp8_scale[i],
                st->param_sizes[i]);
        }
    }
}

// Forward linear projection out[M, N] = x[M, K] @ W[N, K]^T using pre-quantized FP8 activation
// when available, with automatic fallback to BF16 or FP32 GEMM.
static void trainer_fwd_gemm_prequant(
    CudaTrainerState* st,
    int M, int N, int K,
    const float* x_f32,
    bool x_fp8_ready,
    size_t w_idx,
    float* out_f32
) {
    if (x_fp8_ready && st->d_params_fp8[w_idx] &&
        dev_fp8_gemm(
            st->cublas_lt, st->fp8_plans, st->d_lt_workspace, st->lt_workspace_bytes,
            false, true, M, N, K,
            1.0f,
            st->d_fp8_a, st->d_fp8_scale_a,
            st->d_params_fp8[w_idx], st->d_param_fp8_scale[w_idx],
            0.0f, out_f32)) {
        return;
    }
    if (st->use_bf16_gemm) {
        launch_f32_to_bf16(x_f32, st->d_bf16_a, static_cast<size_t>(M) * K);
        dev_bgemm(st->cublas, false, true, M, N, K, 1.0f, st->d_bf16_a, st->d_params_bf16[w_idx], 0.0f, out_f32);
    } else {
        dev_sgemm(st->cublas, false, true, M, N, K, 1.0f, x_f32, st->d_params[w_idx], 0.0f, out_f32);
    }
}

// Run one Transformer layer forward from `x_in`, storing intermediates into `a`.
// When `x_next != nullptr`, also computes `x_next = w_down(swiglu_out) + x_mid`.
// When `x_next == nullptr` (during activation-checkpointed backward recompute), skips the final
// `w_down` GEMM and residual add since backward only needs `swiglu_out` and earlier activations.
static void run_layer_forward(
    CudaTrainerState* st, int l, DeviceLayerActs& a,
    float* x_in, float* x_next, int batch, int seq_len, bool profile_attn,
    const int32_t* d_doc_ids = nullptr
) {
    int rows = batch * seq_len;
    int dim = st->dim;
    int q_dim = st->q_dim;
    int kv_dim = st->kv_dim;
    int hdim = st->hidden_dim;
    float scale = 1.0f / sqrtf(static_cast<float>(st->head_dim));
    size_t bias_cnt = st->qkv_bias ? 3 : 0;
    size_t qk_cnt = st->qk_norm ? 2 : 0;
    size_t per_layer = 9 + bias_cnt + qk_cnt;

    size_t base = 1 + static_cast<size_t>(l) * per_layer;
    float* w_anorm = st->d_params[base + 0];
    size_t qk_off = base + 5 + bias_cnt;
    size_t ffn_off = qk_off + qk_cnt;
    float* w_fnorm = st->d_params[ffn_off + 0];

    bool qkv_fp8 = st->use_fp8_gemm &&
        (fp8_gemm_shape_ok(false, true, rows, q_dim, dim) || fp8_gemm_shape_ok(false, true, rows, kv_dim, dim));
    uint16_t* attn_bf16 = (!qkv_fp8 && st->use_bf16_gemm) ? st->d_bf16_a : nullptr;
    rmsnorm_bf16_fwd_kernel<<<rows, 256>>>(
        x_in, w_anorm, a.attn_norm_out, a.attn_inv_rms, attn_bf16,
        rows, dim, st->rms_norm_eps);
    if (qkv_fp8) {
        // Quantize attn_norm_out to FP8 once and reuse across Q, K, V projections.
        launch_f32_to_fp8_e4m3(a.attn_norm_out, st->d_fp8_a, st->d_fp8_absmax, st->d_fp8_scale_a, static_cast<size_t>(rows) * dim);
        trainer_fwd_gemm_prequant(st, rows, q_dim, dim, a.attn_norm_out, true, base + 1, a.q_raw);
        trainer_fwd_gemm_prequant(st, rows, kv_dim, dim, a.attn_norm_out, true, base + 2, a.k_raw);
        trainer_fwd_gemm_prequant(st, rows, kv_dim, dim, a.attn_norm_out, true, base + 3, a.v);
    } else if (st->use_bf16_gemm) {
        // st->d_bf16_a was populated in-place by rmsnorm_bf16_fwd_kernel; reuse across Q, K, V.
        dev_bgemm(st->cublas, false, true, rows, q_dim, dim, 1.0f, st->d_bf16_a, st->d_params_bf16[base + 1], 0.0f, a.q_raw);
        dev_bgemm(st->cublas, false, true, rows, kv_dim, dim, 1.0f, st->d_bf16_a, st->d_params_bf16[base + 2], 0.0f, a.k_raw);
        dev_bgemm(st->cublas, false, true, rows, kv_dim, dim, 1.0f, st->d_bf16_a, st->d_params_bf16[base + 3], 0.0f, a.v);
    } else {
        dev_sgemm(st->cublas, false, true, rows, q_dim, dim, 1.0f, a.attn_norm_out, st->d_params[base + 1], 0.0f, a.q_raw);
        dev_sgemm(st->cublas, false, true, rows, kv_dim, dim, 1.0f, a.attn_norm_out, st->d_params[base + 2], 0.0f, a.k_raw);
        dev_sgemm(st->cublas, false, true, rows, kv_dim, dim, 1.0f, a.attn_norm_out, st->d_params[base + 3], 0.0f, a.v);
    }
    if (st->qkv_bias) {
        add_bias_kernel<<<(rows * q_dim + 255) / 256, 256>>>(a.q_raw, st->d_params[base + 5], rows, q_dim);
        add_bias_kernel<<<(rows * kv_dim + 255) / 256, 256>>>(a.k_raw, st->d_params[base + 6], rows, kv_dim);
        add_bias_kernel<<<(rows * kv_dim + 255) / 256, 256>>>(a.v, st->d_params[base + 7], rows, kv_dim);
    }

    {
        int q_heads_total = rows * st->n_heads;
        int k_heads_total = rows * st->n_kv_heads;
        qk_norm_rope_fwd_kernel<<<(q_heads_total + 3) / 4, 128>>>(
            a.q_raw, st->qk_norm ? st->d_params[qk_off + 0] : nullptr,
            a.q_rope, st->qk_norm ? a.q_inv_rms : nullptr,
            rows, seq_len, st->n_heads, st->head_dim, st->rms_norm_eps, st->rope_theta);
        qk_norm_rope_fwd_kernel<<<(k_heads_total + 3) / 4, 128>>>(
            a.k_raw, st->qk_norm ? st->d_params[qk_off + 1] : nullptr,
            a.k_rope, st->qk_norm ? a.k_inv_rms : nullptr,
            rows, seq_len, st->n_kv_heads, st->head_dim, st->rms_norm_eps, st->rope_theta);
    }

    if (profile_attn) st->prof.mark_attn(st->prof.attn_f0, l);
    attn_train_fwd(st->attn_kernel, a.q_rope, a.k_rope, a.v, a.attn_out, a.lse,
                   batch, seq_len, st->n_heads, st->n_kv_heads, st->head_dim, scale, d_doc_ids);
    if (profile_attn) st->prof.mark_attn(st->prof.attn_f1, l);

    if (st->use_fp8_gemm && fp8_gemm_shape_ok(false, true, rows, dim, q_dim)) {
        launch_f32_to_fp8_e4m3(a.attn_out, st->d_fp8_a, st->d_fp8_absmax, st->d_fp8_scale_a, static_cast<size_t>(rows) * q_dim);
        trainer_fwd_gemm_prequant(st, rows, dim, q_dim, a.attn_out, true, base + 4, a.x_mid);
    } else if (st->use_bf16_gemm) {
        launch_f32_to_bf16(a.attn_out, st->d_bf16_a, static_cast<size_t>(rows) * q_dim);
        dev_bgemm(st->cublas, false, true, rows, dim, q_dim, 1.0f, st->d_bf16_a, st->d_params_bf16[base + 4], 0.0f, a.x_mid);
    } else {
        dev_sgemm(st->cublas, false, true, rows, dim, q_dim, 1.0f, a.attn_out, st->d_params[base + 4], 0.0f, a.x_mid);
    }

    bool ffn_fp8 = st->use_fp8_gemm && fp8_gemm_shape_ok(false, true, rows, hdim, dim);
    uint16_t* ffn_bf16 = (!ffn_fp8 && st->use_bf16_gemm) ? st->d_bf16_a : nullptr;
    add_rmsnorm_fwd_kernel<<<rows, 256>>>(
        a.x_mid, x_in, w_fnorm, a.ffn_norm_out, a.ffn_inv_rms, ffn_bf16,
        rows, dim, st->rms_norm_eps);
    if (ffn_fp8) {
        // Quantize ffn_norm_out to FP8 once and reuse across gate and up projections.
        launch_f32_to_fp8_e4m3(a.ffn_norm_out, st->d_fp8_a, st->d_fp8_absmax, st->d_fp8_scale_a, static_cast<size_t>(rows) * dim);
        trainer_fwd_gemm_prequant(st, rows, hdim, dim, a.ffn_norm_out, true, ffn_off + 1, a.gate);
        trainer_fwd_gemm_prequant(st, rows, hdim, dim, a.ffn_norm_out, true, ffn_off + 2, a.up);
    } else if (st->use_bf16_gemm) {
        // st->d_bf16_a was populated in-place by add_rmsnorm_fwd_kernel; reuse across gate and up.
        dev_bgemm(st->cublas, false, true, rows, hdim, dim, 1.0f, st->d_bf16_a, st->d_params_bf16[ffn_off + 1], 0.0f, a.gate);
        dev_bgemm(st->cublas, false, true, rows, hdim, dim, 1.0f, st->d_bf16_a, st->d_params_bf16[ffn_off + 2], 0.0f, a.up);
    } else {
        dev_sgemm(st->cublas, false, true, rows, hdim, dim, 1.0f, a.ffn_norm_out, st->d_params[ffn_off + 1], 0.0f, a.gate);
        dev_sgemm(st->cublas, false, true, rows, hdim, dim, 1.0f, a.ffn_norm_out, st->d_params[ffn_off + 2], 0.0f, a.up);
    }
    swiglu_fwd_kernel<<<(static_cast<size_t>(rows) * hdim + 255) / 256, 256>>>(a.gate, a.up, a.swiglu_out, rows * hdim);

    if (x_next) {
        if (st->use_fp8_gemm && fp8_gemm_shape_ok(false, true, rows, dim, hdim)) {
            launch_f32_to_fp8_e4m3(a.swiglu_out, st->d_fp8_a, st->d_fp8_absmax, st->d_fp8_scale_a, static_cast<size_t>(rows) * hdim);
            trainer_fwd_gemm_prequant(st, rows, dim, hdim, a.swiglu_out, true, ffn_off + 3, x_next);
        } else if (st->use_bf16_gemm) {
            launch_f32_to_bf16(a.swiglu_out, st->d_bf16_a, static_cast<size_t>(rows) * hdim);
            dev_bgemm(st->cublas, false, true, rows, dim, hdim, 1.0f, st->d_bf16_a, st->d_params_bf16[ffn_off + 3], 0.0f, x_next);
        } else {
            dev_sgemm(st->cublas, false, true, rows, dim, hdim, 1.0f, a.swiglu_out, st->d_params[ffn_off + 3], 0.0f, x_next);
        }
        add_inplace_kernel<<<(static_cast<size_t>(rows) * dim + 255) / 256, 256>>>(x_next, a.x_mid, static_cast<size_t>(rows) * dim);
    }
}

static void trainer_forward_to_final_norm(
    CudaTrainerState* st, int batch, int seq_len, const int32_t* d_doc_ids = nullptr
) {
    int rows = batch * seq_len;
    int dim = st->dim;
    size_t bias_cnt = st->qkv_bias ? 3 : 0;
    size_t qk_cnt = st->qk_norm ? 2 : 0;
    size_t per_layer = 9 + bias_cnt + qk_cnt;

    embed_fwd_kernel<<<(rows * dim + 255) / 256, 256>>>(st->d_tokens, st->d_params[0], st->acts[0].x_in, rows, dim);

    for (int l = 0; l < st->n_layers; ++l) {
        DeviceLayerActs& a = st->grad_checkpoint ? st->recompute_acts : st->acts[l];
        float* x_in = st->acts[l].x_in;
        float* x_next = (l + 1 < st->n_layers) ? st->acts[l + 1].x_in : st->d_x_last;
        run_layer_forward(st, l, a, x_in, x_next, batch, seq_len, true, d_doc_ids);
    }

    size_t norm_idx = 1 + static_cast<size_t>(st->n_layers) * per_layer;
    uint16_t* final_bf16 = (!st->use_fp8_gemm && st->use_bf16_gemm) ? st->d_bf16_a : nullptr;
    rmsnorm_bf16_fwd_kernel<<<rows, 256>>>(
        st->d_x_last, st->d_params[norm_idx], st->d_final_norm_out, st->d_final_inv_rms,
        final_bf16, rows, dim, st->rms_norm_eps);
}

} // namespace

extern "C" {

void hsf_cuda_trainer_destroy(void* handle);

void* hsf_cuda_trainer_create_zero1(
    int32_t vocab_size, int32_t dim, int32_t hidden_dim, int32_t n_layers,
    int32_t n_heads, int32_t n_kv_heads, int32_t head_dim,
    float rope_theta, float rms_norm_eps,
    int32_t qk_norm, int32_t qkv_bias, int32_t tie_word_embeddings,
    int32_t max_rows,
    const float* const* param_ptrs, const int64_t* param_sizes,
    const float* const* m_ptrs, const float* const* v_ptrs,
    int32_t n_params,
    int32_t device_id,
    int32_t grad_checkpoint,
    int32_t zero_rank,
    int32_t zero_world_size
) {
    if (zero_world_size < 1) zero_world_size = 1;
    if (zero_rank < 0 || zero_rank >= zero_world_size) return nullptr;
    if (cudaSetDevice(device_id) != cudaSuccess) return nullptr;

    auto* st = new CudaTrainerState();
    st->device_id = device_id;
    st->zero_rank = zero_rank;
    st->zero_world_size = zero_world_size;
    st->zero_opt_bytes = 0;
    st->vocab_size = vocab_size;
    st->dim = dim;
    st->hidden_dim = hidden_dim;
    st->n_layers = n_layers;
    st->n_heads = n_heads;
    st->n_kv_heads = n_kv_heads;
    st->head_dim = head_dim;
    st->q_dim = n_heads * head_dim;
    st->kv_dim = n_kv_heads * head_dim;
    st->max_rows = max_rows;
    st->rope_theta = rope_theta;
    st->rms_norm_eps = rms_norm_eps;
    st->qk_norm = (qk_norm != 0);
    st->qkv_bias = (qkv_bias != 0);
    st->tie_word_embeddings = (tie_word_embeddings != 0);
    st->grad_checkpoint = (grad_checkpoint != 0);

    st->z_loss_weight = 0.0f;
    if (const char* z_env = std::getenv("HSF_Z_LOSS")) {
        float zv = std::strtof(z_env, nullptr);
        if (zv > 0.0f && std::isfinite(zv)) st->z_loss_weight = zv;
    }

    // Chunk size for lm_head + fused cross-entropy (default 512, overridable via HSF_LM_CHUNK).
    st->lm_chunk = 512;
    if (const char* chunk_env = std::getenv("HSF_LM_CHUNK")) {
        int v = std::atoi(chunk_env);
        if (v >= 1) st->lm_chunk = v;
    }
    if (st->lm_chunk > max_rows) st->lm_chunk = max_rows;
    if (st->lm_chunk < 1) st->lm_chunk = 1;

    // True BF16 mixed-precision GEMMs: default ON on sm_80+, disableable via HSF_BF16_GEMM=0.
    const char* bf16_env = std::getenv("HSF_BF16_GEMM");
    st->use_bf16_gemm = !(bf16_env && std::strcmp(bf16_env, "0") == 0);
    // Opt-in FP8 (E4M3) mixed-precision GEMMs via cuBLASLt on sm_89+ (Ada/Hopper/Blackwell).
    const char* fp8_env = std::getenv("HSF_FP8_GEMM");
    st->use_fp8_gemm = (fp8_env && std::strcmp(fp8_env, "1") == 0);
    {
        int major = 0, minor = 0;
        if (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, device_id) == cudaSuccess) {
            cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, device_id);
            if (major < 8) {
                st->use_bf16_gemm = false;
            }
            if (major < 8 || (major == 8 && minor < 9)) {
                st->use_fp8_gemm = false;
            }
        } else {
            st->use_fp8_gemm = false;
        }
    }
    {
        const char* lmh_env = std::getenv("HSF_LM_HEAD_BF16");
        st->lm_head_bf16 = st->use_bf16_gemm && lmh_env && std::strcmp(lmh_env, "1") == 0;
    }

    if (cublasCreate(&st->cublas) != CUBLAS_STATUS_SUCCESS) {
        hsf_cuda_trainer_destroy(st);
        return nullptr;
    }
    cublasSetMathMode(st->cublas, CUBLAS_TF32_TENSOR_OP_MATH);

    if (st->use_fp8_gemm) {
        if (cublasLtCreate(&st->cublas_lt) != CUBLAS_STATUS_SUCCESS ||
            cudaMalloc(&st->d_lt_workspace, st->lt_workspace_bytes) != cudaSuccess) {
            hsf_cuda_trainer_destroy(st);
            return nullptr;
        }
    }

    st->d_params.resize(n_params, nullptr);
    st->d_params_bf16.resize(n_params, nullptr);
    st->d_params_fp8.resize(n_params, nullptr);
    st->d_param_fp8_scale.resize(n_params, nullptr);
    st->d_grads.resize(n_params, nullptr);
    st->d_m.resize(n_params, nullptr);
    st->d_v.resize(n_params, nullptr);
    st->param_sizes.resize(n_params, 0);
    for (int i = 0; i < n_params; ++i) {
        st->param_sizes[i] = static_cast<size_t>(param_sizes[i]);
    }

    // Weight-decay mask, 2D Muon shapes, and BF16/FP8 shadow buffers mirroring Transformer::params() layout:
    // [embed] + n_layers * [attn_norm, wq, wk, wv, wo, (bq, bk, bv), (q_norm, k_norm), ffn_norm, gate, up, down] + [norm] + [(lm_head)]
    {
        st->decay.assign(static_cast<size_t>(n_params), 1);
        st->param_rows.assign(static_cast<size_t>(n_params), 0);
        st->param_cols.assign(static_cast<size_t>(n_params), 0);
        size_t bias_cnt = st->qkv_bias ? 3 : 0;
        size_t qk_cnt = st->qk_norm ? 2 : 0;
        size_t per_layer = 9 + bias_cnt + qk_cnt;
        auto exempt = [&](size_t idx) { if (idx < st->decay.size()) st->decay[idx] = 0; };
        auto mark_muon = [&](size_t idx, int rows, int cols) {
            if (idx < st->param_rows.size() && static_cast<size_t>(rows) * cols == st->param_sizes[idx]) {
                st->param_rows[idx] = rows;
                st->param_cols[idx] = cols;
            }
        };
        auto alloc_bf16_shadow = [&](size_t idx) -> bool {
            if (idx >= st->d_params_bf16.size()) return true;
            if (st->use_bf16_gemm && !st->d_params_bf16[idx]) {
                st->d_params_bf16[idx] = dev_alloc_bf16(st->param_sizes[idx]);
                if (!st->d_params_bf16[idx]) return false;
            }
            if (st->use_fp8_gemm && !st->d_params_fp8[idx]) {
                st->d_params_fp8[idx] = dev_alloc_fp8(st->param_sizes[idx]);
                st->d_param_fp8_scale[idx] = dev_alloc(1);
                if (!st->d_params_fp8[idx] || !st->d_param_fp8_scale[idx]) return false;
            }
            return true;
        };
        for (int l = 0; l < n_layers; ++l) {
            size_t base = 1 + static_cast<size_t>(l) * per_layer;
            exempt(base + 0);                                             // attn_norm
            mark_muon(base + 1, st->q_dim, dim);                          // wq
            mark_muon(base + 2, st->kv_dim, dim);                         // wk
            mark_muon(base + 3, st->kv_dim, dim);                         // wv
            mark_muon(base + 4, dim, st->q_dim);                          // wo
            for (size_t b = 0; b < bias_cnt; ++b) exempt(base + 5 + b);   // q/k/v biases
            size_t qk_off = base + 5 + bias_cnt;
            for (size_t q = 0; q < qk_cnt; ++q) exempt(qk_off + q);       // q_norm / k_norm
            size_t ffn_off = qk_off + qk_cnt;
            exempt(ffn_off + 0);                                          // ffn_norm
            mark_muon(ffn_off + 1, hidden_dim, dim);                      // w_gate
            mark_muon(ffn_off + 2, hidden_dim, dim);                      // w_up
            mark_muon(ffn_off + 3, dim, hidden_dim);                      // w_down
            if (!alloc_bf16_shadow(base + 1) || !alloc_bf16_shadow(base + 2) ||
                !alloc_bf16_shadow(base + 3) || !alloc_bf16_shadow(base + 4) ||
                !alloc_bf16_shadow(ffn_off + 1) || !alloc_bf16_shadow(ffn_off + 2) ||
                !alloc_bf16_shadow(ffn_off + 3)) {
                hsf_cuda_trainer_destroy(st);
                return nullptr;
            }
        }
        size_t norm_idx = 1 + static_cast<size_t>(n_layers) * per_layer;
        exempt(norm_idx);                                                 // final norm
        size_t head_idx = st->tie_word_embeddings ? 0 : (norm_idx + 1);
        if (!alloc_bf16_shadow(head_idx)) {
            hsf_cuda_trainer_destroy(st);
            return nullptr;
        }
    }

    // Compute deterministic LPT ZeRO-1 parameter ownership across zero_world_size GPUs.
    st->owner_rank = compute_zero1_owners(
        st->param_sizes, st->param_rows, st->param_cols, v_ptrs, st->zero_world_size
    );

    // Allocate weights & gradients on all ranks; allocate optimizer state (d_m, d_v) ONLY on
    // the owning rank (real GPU VRAM reduction: non-owned params hold nullptr = 0 bytes!).
    for (int i = 0; i < n_params; ++i) {
        size_t sz = st->param_sizes[i];
        st->d_params[i] = dev_alloc(sz);
        st->d_grads[i] = dev_alloc(sz);
        if (!st->d_params[i] || !st->d_grads[i]) {
            hsf_cuda_trainer_destroy(st);
            return nullptr;
        }
        cudaMemcpy(st->d_params[i], param_ptrs[i], sz * sizeof(float), cudaMemcpyHostToDevice);
        cudaMemset(st->d_grads[i], 0, sz * sizeof(float));

        bool owned = (st->zero_world_size <= 1) || (st->owner_rank[i] == st->zero_rank);
        if (owned) {
            st->d_m[i] = dev_alloc(sz);
            if (!st->d_m[i]) {
                hsf_cuda_trainer_destroy(st);
                return nullptr;
            }
            st->zero_opt_bytes += sz * sizeof(float);
            if (m_ptrs && m_ptrs[i]) cudaMemcpy(st->d_m[i], m_ptrs[i], sz * sizeof(float), cudaMemcpyHostToDevice);
            else cudaMemset(st->d_m[i], 0, sz * sizeof(float));

            // For Muon 2D hidden matrices where host passed v_ptrs[i] == nullptr, skip d_v allocation
            // (Muon only needs first moment m); for all AdamW params allocate d_v as well.
            bool skip_v_for_muon = (v_ptrs != nullptr && v_ptrs[i] == nullptr &&
                                    st->param_rows[i] > 0 && st->param_cols[i] > 0);
            if (!skip_v_for_muon) {
                st->d_v[i] = dev_alloc(sz);
                if (!st->d_v[i]) {
                    hsf_cuda_trainer_destroy(st);
                    return nullptr;
                }
                st->zero_opt_bytes += sz * sizeof(float);
                if (v_ptrs && v_ptrs[i]) cudaMemcpy(st->d_v[i], v_ptrs[i], sz * sizeof(float), cudaMemcpyHostToDevice);
                else cudaMemset(st->d_v[i], 0, sz * sizeof(float));
            }
        }
    }

    size_t r = static_cast<size_t>(max_rows);
    if (st->use_bf16_gemm) {
        size_t max_act_dim = static_cast<size_t>(std::max({dim, st->q_dim, st->kv_dim, hidden_dim}));
        size_t bf16_a_elems = r * max_act_dim;
        size_t bf16_b_elems = std::max(r * max_act_dim, static_cast<size_t>(st->lm_chunk) * vocab_size);
        st->d_bf16_a = dev_alloc_bf16(bf16_a_elems);
        st->d_bf16_b = dev_alloc_bf16(bf16_b_elems);
        if (!st->d_bf16_a || !st->d_bf16_b) {
            hsf_cuda_trainer_destroy(st);
            return nullptr;
        }
        refresh_bf16_weights(st);
    }
    if (st->use_fp8_gemm) {
        size_t max_act_dim = static_cast<size_t>(std::max({dim, st->q_dim, st->kv_dim, hidden_dim}));
        size_t fp8_a_elems = r * max_act_dim;
        size_t fp8_b_elems = std::max(r * max_act_dim, static_cast<size_t>(st->lm_chunk) * vocab_size);
        st->d_fp8_a = dev_alloc_fp8(fp8_a_elems);
        st->d_fp8_b = dev_alloc_fp8(fp8_b_elems);
        st->d_fp8_scale_a = dev_alloc(1);
        st->d_fp8_scale_b = dev_alloc(1);
        st->d_fp8_absmax = dev_alloc(1);
        if (!st->d_fp8_a || !st->d_fp8_b || !st->d_fp8_scale_a || !st->d_fp8_scale_b || !st->d_fp8_absmax) {
            hsf_cuda_trainer_destroy(st);
            return nullptr;
        }
        refresh_fp8_weights(st);
    }

    st->acts.resize(n_layers);
    if (st->grad_checkpoint) {
        for (int l = 0; l < n_layers; ++l) {
            st->acts[l].x_in = dev_alloc(r * dim);
            if (!st->acts[l].x_in) {
                hsf_cuda_trainer_destroy(st);
                return nullptr;
            }
        }
        if (!alloc_layer_acts(st->recompute_acts, r, dim, st->q_dim, st->kv_dim, n_heads, n_kv_heads, hidden_dim, st->qk_norm, false)) {
            hsf_cuda_trainer_destroy(st);
            return nullptr;
        }
    } else {
        for (int l = 0; l < n_layers; ++l) {
            if (!alloc_layer_acts(st->acts[l], r, dim, st->q_dim, st->kv_dim, n_heads, n_kv_heads, hidden_dim, st->qk_norm, true)) {
                hsf_cuda_trainer_destroy(st);
                return nullptr;
            }
        }
    }

    st->d_x_last = dev_alloc(r * dim);
    st->d_final_norm_out = dev_alloc(r * dim);
    st->d_final_inv_rms = dev_alloc(r);
    st->d_logits_chunk = dev_alloc(static_cast<size_t>(st->lm_chunk) * vocab_size);
    st->d_row_losses = dev_alloc(r);

    st->d_dx = dev_alloc(r * dim);
    st->d_dx_mid = dev_alloc(r * dim);
    st->d_dfinal_norm_out = dev_alloc(r * dim);
    st->d_dswiglu = dev_alloc(r * hidden_dim);
    st->d_dgate = dev_alloc(r * hidden_dim);
    st->d_dup = dev_alloc(r * hidden_dim);
    st->d_dffn_norm_out = dev_alloc(r * dim);
    st->d_dattn_out = dev_alloc(r * st->q_dim);
    st->d_dq_rope = dev_alloc(r * st->q_dim);
    st->d_dk_rope = dev_alloc(r * st->kv_dim);
    st->d_dv = dev_alloc(r * st->kv_dim);
    st->d_dq_raw = dev_alloc(r * st->q_dim);
    st->d_dk_raw = dev_alloc(r * st->kv_dim);
    st->d_dattn_norm_out = dev_alloc(r * dim);
    st->d_attn_D = dev_alloc(r * n_heads);

    cudaMalloc(&st->d_tokens, r * sizeof(int32_t));
    cudaMalloc(&st->d_targets, r * sizeof(int32_t));
    cudaMalloc(&st->d_doc_ids, r * sizeof(int32_t));
    cudaMalloc(&st->d_norm_acc, sizeof(float));
    if (!st->d_x_last || !st->d_final_norm_out || !st->d_final_inv_rms || !st->d_logits_chunk || !st->d_row_losses ||
        !st->d_dx || !st->d_dx_mid || !st->d_dfinal_norm_out || !st->d_dswiglu || !st->d_dgate || !st->d_dup ||
        !st->d_dffn_norm_out || !st->d_dattn_out || !st->d_dq_rope || !st->d_dk_rope || !st->d_dv ||
        !st->d_dq_raw || !st->d_dk_raw || !st->d_dattn_norm_out || !st->d_attn_D ||
        !st->d_tokens || !st->d_targets || !st->d_doc_ids || !st->d_norm_acc) {
        hsf_cuda_trainer_destroy(st);
        return nullptr;
    }

    st->h_row_losses = new float[r];
    st->prof.init(n_layers);
    st->attn_kernel = select_attn_kernel(head_dim);
    if (st->attn_kernel == ATTN_KERNEL_MMA) {
        if (head_dim == 64) attn_mma_set_smem_attrs<64>();
        else attn_mma_set_smem_attrs<128>();
    }
    st->prof.attn_name = attn_kernel_name(st->attn_kernel);
    std::printf(
        "[cuda-trainer dev=%d] attention: %s | gemm: %s | lm_head: %s | lm_chunk: %d | grad_ckpt: %s | zero1: rank %d/%d (opt_vram=%.2f MB)\n",
        device_id,
        attn_kernel_name(st->attn_kernel),
        st->use_fp8_gemm ? "fp8 (cublasLt E4M3)" : (st->use_bf16_gemm ? "bf16" : "fp32"),
        st->use_fp8_gemm ? "fp8" : (st->lm_head_bf16 ? "bf16" : "fp32"),
        st->lm_chunk,
        st->grad_checkpoint ? "on" : "off",
        st->zero_rank,
        st->zero_world_size,
        static_cast<double>(st->zero_opt_bytes) / (1024.0 * 1024.0)
    );
    return st;
}

void* hsf_cuda_trainer_create_on_device(
    int32_t vocab_size, int32_t dim, int32_t hidden_dim, int32_t n_layers,
    int32_t n_heads, int32_t n_kv_heads, int32_t head_dim,
    float rope_theta, float rms_norm_eps,
    int32_t qk_norm, int32_t qkv_bias, int32_t tie_word_embeddings,
    int32_t max_rows,
    const float* const* param_ptrs, const int64_t* param_sizes,
    const float* const* m_ptrs, const float* const* v_ptrs,
    int32_t n_params,
    int32_t device_id,
    int32_t grad_checkpoint
) {
    return hsf_cuda_trainer_create_zero1(
        vocab_size, dim, hidden_dim, n_layers, n_heads, n_kv_heads, head_dim,
        rope_theta, rms_norm_eps, qk_norm, qkv_bias, tie_word_embeddings, max_rows,
        param_ptrs, param_sizes, m_ptrs, v_ptrs, n_params, device_id, grad_checkpoint, 0, 1
    );
}

size_t hsf_cuda_trainer_opt_bytes(void* handle) {
    if (!handle) return 0;
    auto* st = static_cast<CudaTrainerState*>(handle);
    return st->zero_opt_bytes;
}

void* hsf_cuda_trainer_create(
    int32_t vocab_size, int32_t dim, int32_t hidden_dim, int32_t n_layers,
    int32_t n_heads, int32_t n_kv_heads, int32_t head_dim,
    float rope_theta, float rms_norm_eps,
    int32_t qk_norm, int32_t qkv_bias, int32_t tie_word_embeddings,
    int32_t max_rows,
    const float* const* param_ptrs, const int64_t* param_sizes,
    const float* const* m_ptrs, const float* const* v_ptrs,
    int32_t n_params
) {
    return hsf_cuda_trainer_create_on_device(
        vocab_size, dim, hidden_dim, n_layers, n_heads, n_kv_heads, head_dim,
        rope_theta, rms_norm_eps, qk_norm, qkv_bias, tie_word_embeddings, max_rows,
        param_ptrs, param_sizes, m_ptrs, v_ptrs, n_params, 0, 0
    );
}

void hsf_cuda_trainer_destroy(void* handle) {
    if (!handle) return;
    auto* st = static_cast<CudaTrainerState*>(handle);
    cudaSetDevice(st->device_id);
    if (st->cublas) cublasDestroy(st->cublas);
    fp8_plan_cache_clear(st->fp8_plans);
    if (st->cublas_lt) cublasLtDestroy(st->cublas_lt);
    dev_free(st->d_lt_workspace);
    for (auto p : st->d_params) dev_free(p);
    for (auto p : st->d_params_bf16) dev_free(p);
    for (auto p : st->d_params_fp8) dev_free(p);
    for (auto p : st->d_param_fp8_scale) dev_free(p);
    for (auto p : st->d_grads) dev_free(p);
    for (auto p : st->d_m) dev_free(p);
    for (auto p : st->d_v) dev_free(p);
    dev_free(st->d_bf16_a);
    dev_free(st->d_bf16_b);
    dev_free(st->d_fp8_a);
    dev_free(st->d_fp8_b);
    dev_free(st->d_fp8_scale_a);
    dev_free(st->d_fp8_scale_b);
    dev_free(st->d_fp8_absmax);
    for (auto& a : st->acts) free_layer_acts(a);
    free_layer_acts(st->recompute_acts);
    dev_free(st->d_x_last); dev_free(st->d_final_norm_out); dev_free(st->d_final_inv_rms);
    dev_free(st->d_logits_chunk); dev_free(st->d_row_losses);
    dev_free(st->d_dx); dev_free(st->d_dx_mid); dev_free(st->d_dfinal_norm_out);
    dev_free(st->d_dswiglu); dev_free(st->d_dgate); dev_free(st->d_dup);
    dev_free(st->d_dffn_norm_out); dev_free(st->d_dattn_out);
    dev_free(st->d_dq_rope); dev_free(st->d_dk_rope); dev_free(st->d_dv);
    dev_free(st->d_dq_raw); dev_free(st->d_dk_raw); dev_free(st->d_dattn_norm_out); dev_free(st->d_attn_D);
    dev_free(st->d_allreduce_buf);
    if (st->h_allreduce_buf) cudaFreeHost(st->h_allreduce_buf);
    dev_free(st->d_muon_nesterov);
    dev_free(st->d_muon_x);
    dev_free(st->d_muon_bx);
    dev_free(st->d_muon_a);
    dev_free(st->d_muon_a2);
    dev_free(st->d_muon_b);
    dev_free(st->d_tokens); dev_free(st->d_targets); dev_free(st->d_doc_ids); dev_free(st->d_norm_acc);
    delete[] st->h_row_losses;
    delete st;
}

void hsf_cuda_trainer_zero_grad(void* handle) {
    auto* st = static_cast<CudaTrainerState*>(handle);
    cudaSetDevice(st->device_id);
    for (size_t i = 0; i < st->d_grads.size(); ++i) {
        cudaMemsetAsync(st->d_grads[i], 0, st->param_sizes[i] * sizeof(float));
    }
}

int32_t hsf_cuda_trainer_eval_loss_masked(
    void* handle,
    const int32_t* tokens, const int32_t* targets, const int32_t* doc_ids,
    int32_t batch, int32_t seq_len, int32_t ignore_index,
    float* loss_out, int32_t* valid_out
) {
    auto* st = static_cast<CudaTrainerState*>(handle);
    cudaSetDevice(st->device_id);
    int rows = batch * seq_len;
    if (rows > st->max_rows) return 0;

    int32_t valid_count = 0;
    for (int r = 0; r < rows; ++r) {
        if (targets[r] != ignore_index && targets[r] >= 0 && targets[r] < st->vocab_size) valid_count++;
    }
    if (valid_out) *valid_out = valid_count;
    if (valid_count == 0) {
        if (loss_out) *loss_out = 0.0f;
        return 1;
    }

    cudaMemcpyAsync(st->d_tokens, tokens, rows * sizeof(int32_t), cudaMemcpyHostToDevice);
    cudaMemcpyAsync(st->d_targets, targets, rows * sizeof(int32_t), cudaMemcpyHostToDevice);
    const int32_t* d_doc = nullptr;
    if (doc_ids) {
        cudaMemcpyAsync(st->d_doc_ids, doc_ids, rows * sizeof(int32_t), cudaMemcpyHostToDevice);
        d_doc = st->d_doc_ids;
    }
    trainer_forward_to_final_norm(st, batch, seq_len, d_doc);

    size_t bias_cnt = st->qkv_bias ? 3 : 0;
    size_t qk_cnt = st->qk_norm ? 2 : 0;
    size_t per_layer = 9 + bias_cnt + qk_cnt;
    size_t norm_idx = 1 + static_cast<size_t>(st->n_layers) * per_layer;
    size_t head_idx = st->tie_word_embeddings ? 0 : (norm_idx + 1);
    float inv_valid = 1.0f / static_cast<float>(valid_count);

    for (int r0 = 0; r0 < rows; r0 += st->lm_chunk) {
        int c = std::min(st->lm_chunk, rows - r0);
        const float* h_chunk = st->d_final_norm_out + static_cast<size_t>(r0) * st->dim;
        if (st->use_fp8_gemm && fp8_gemm_shape_ok(false, true, c, st->vocab_size, st->dim)) {
            launch_f32_to_fp8_e4m3(h_chunk, st->d_fp8_a, st->d_fp8_absmax, st->d_fp8_scale_a, static_cast<size_t>(c) * st->dim);
            trainer_fwd_gemm_prequant(st, c, st->vocab_size, st->dim, h_chunk, true, head_idx, st->d_logits_chunk);
        } else if (st->lm_head_bf16) {
            const uint16_t* h_bf16 = st->d_bf16_a + static_cast<size_t>(r0) * st->dim;
            if (st->use_fp8_gemm) {
                launch_f32_to_bf16(h_chunk, st->d_bf16_a, static_cast<size_t>(c) * st->dim);
                h_bf16 = st->d_bf16_a;
            }
            dev_bgemm(st->cublas, false, true, c, st->vocab_size, st->dim, 1.0f, h_bf16, st->d_params_bf16[head_idx], 0.0f, st->d_logits_chunk);
        } else {
            dev_sgemm(st->cublas, false, true, c, st->vocab_size, st->dim, 1.0f, h_chunk, st->d_params[head_idx], 0.0f, st->d_logits_chunk);
        }
        cross_entropy_kernel<<<c, 256>>>(st->d_logits_chunk, st->d_targets + r0, nullptr, st->d_row_losses + r0, c, st->vocab_size, ignore_index, inv_valid);
    }

    cudaMemcpy(st->h_row_losses, st->d_row_losses, rows * sizeof(float), cudaMemcpyDeviceToHost);
    double sum_loss = 0.0;
    for (int r = 0; r < rows; ++r) sum_loss += st->h_row_losses[r];
    if (loss_out) *loss_out = static_cast<float>(sum_loss / static_cast<double>(valid_count));
    return 1;
}

int32_t hsf_cuda_trainer_eval_loss(
    void* handle,
    const int32_t* tokens, const int32_t* targets,
    int32_t batch, int32_t seq_len, int32_t ignore_index,
    float* loss_out, int32_t* valid_out
) {
    return hsf_cuda_trainer_eval_loss_masked(
        handle, tokens, targets, nullptr, batch, seq_len, ignore_index, loss_out, valid_out);
}

int32_t hsf_cuda_trainer_forward_backward_masked(
    void* handle,
    const int32_t* tokens, const int32_t* targets, const int32_t* doc_ids,
    int32_t batch, int32_t seq_len, int32_t ignore_index,
    float* loss_out, int32_t* valid_out
) {
    auto* st = static_cast<CudaTrainerState*>(handle);
    cudaSetDevice(st->device_id);
    int rows = batch * seq_len;
    if (rows > st->max_rows) return 0;

    int32_t valid_count = 0;
    for (int r = 0; r < rows; ++r) {
        if (targets[r] != ignore_index && targets[r] >= 0 && targets[r] < st->vocab_size) valid_count++;
    }
    if (valid_out) *valid_out = valid_count;
    if (valid_count == 0) {
        if (loss_out) *loss_out = 0.0f;
        return 1;
    }

    cudaMemcpyAsync(st->d_tokens, tokens, rows * sizeof(int32_t), cudaMemcpyHostToDevice);
    cudaMemcpyAsync(st->d_targets, targets, rows * sizeof(int32_t), cudaMemcpyHostToDevice);
    const int32_t* d_doc = nullptr;
    if (doc_ids) {
        cudaMemcpyAsync(st->d_doc_ids, doc_ids, rows * sizeof(int32_t), cudaMemcpyHostToDevice);
        d_doc = st->d_doc_ids;
    }
    st->prof.active = st->prof.enabled;
    st->prof.mark(0);
    trainer_forward_to_final_norm(st, batch, seq_len, d_doc);
    st->prof.mark(1);

    int dim = st->dim;
    int q_dim = st->q_dim;
    int kv_dim = st->kv_dim;
    int hdim = st->hidden_dim;
    float scale = 1.0f / sqrtf(static_cast<float>(st->head_dim));
    size_t bias_cnt = st->qkv_bias ? 3 : 0;
    size_t qk_cnt = st->qk_norm ? 2 : 0;
    size_t per_layer = 9 + bias_cnt + qk_cnt;
    size_t norm_idx = 1 + static_cast<size_t>(st->n_layers) * per_layer;
    size_t head_idx = st->tie_word_embeddings ? 0 : (norm_idx + 1);
    float inv_valid = 1.0f / static_cast<float>(valid_count);

    // Chunked lm_head forward + in-place fused cross-entropy + lm_head backward while logits chunk is hot in L2.
    for (int r0 = 0; r0 < rows; r0 += st->lm_chunk) {
        int c = std::min(st->lm_chunk, rows - r0);
        const float* h_chunk = st->d_final_norm_out + static_cast<size_t>(r0) * dim;
        float* dh_chunk = st->d_dfinal_norm_out + static_cast<size_t>(r0) * dim;
        if (st->use_fp8_gemm && fp8_gemm_shape_ok(false, true, c, st->vocab_size, dim)) {
            launch_f32_to_fp8_e4m3(h_chunk, st->d_fp8_a, st->d_fp8_absmax, st->d_fp8_scale_a, static_cast<size_t>(c) * dim);
            trainer_fwd_gemm_prequant(st, c, st->vocab_size, dim, h_chunk, true, head_idx, st->d_logits_chunk);
            cross_entropy_kernel<<<c, 256>>>(st->d_logits_chunk, st->d_targets + r0, st->d_logits_chunk, st->d_row_losses + r0, c, st->vocab_size, ignore_index, inv_valid, st->z_loss_weight);
            if (st->lm_head_bf16) {
                launch_f32_to_bf16(h_chunk, st->d_bf16_a, static_cast<size_t>(c) * dim);
                launch_f32_to_bf16(st->d_logits_chunk, st->d_bf16_b, static_cast<size_t>(c) * st->vocab_size);
                dev_bgemm(st->cublas, false, false, c, dim, st->vocab_size, 1.0f, st->d_bf16_b, st->d_params_bf16[head_idx], 0.0f, dh_chunk);
                dev_bgemm(st->cublas, true, false, st->vocab_size, dim, c, 1.0f, st->d_bf16_b, st->d_bf16_a, 1.0f, st->d_grads[head_idx]);
            } else {
                dev_sgemm(st->cublas, false, false, c, dim, st->vocab_size, 1.0f, st->d_logits_chunk, st->d_params[head_idx], 0.0f, dh_chunk);
                dev_sgemm(st->cublas, true, false, st->vocab_size, dim, c, 1.0f, st->d_logits_chunk, h_chunk, 1.0f, st->d_grads[head_idx]);
            }
        } else if (st->lm_head_bf16) {
            const uint16_t* h_bf16 = st->d_bf16_a + static_cast<size_t>(r0) * dim;
            if (st->use_fp8_gemm) {
                launch_f32_to_bf16(h_chunk, st->d_bf16_a, static_cast<size_t>(c) * dim);
                h_bf16 = st->d_bf16_a;
            }
            dev_bgemm(st->cublas, false, true, c, st->vocab_size, dim, 1.0f, h_bf16, st->d_params_bf16[head_idx], 0.0f, st->d_logits_chunk);
            cross_entropy_kernel<<<c, 256>>>(st->d_logits_chunk, st->d_targets + r0, st->d_logits_chunk, st->d_row_losses + r0, c, st->vocab_size, ignore_index, inv_valid, st->z_loss_weight);
            launch_f32_to_bf16(st->d_logits_chunk, st->d_bf16_b, static_cast<size_t>(c) * st->vocab_size);
            dev_bgemm(st->cublas, false, false, c, dim, st->vocab_size, 1.0f, st->d_bf16_b, st->d_params_bf16[head_idx], 0.0f, dh_chunk);
            dev_bgemm(st->cublas, true, false, st->vocab_size, dim, c, 1.0f, st->d_bf16_b, h_bf16, 1.0f, st->d_grads[head_idx]);
        } else {
            dev_sgemm(st->cublas, false, true, c, st->vocab_size, dim, 1.0f, h_chunk, st->d_params[head_idx], 0.0f, st->d_logits_chunk);
            cross_entropy_kernel<<<c, 256>>>(st->d_logits_chunk, st->d_targets + r0, st->d_logits_chunk, st->d_row_losses + r0, c, st->vocab_size, ignore_index, inv_valid, st->z_loss_weight);
            dev_sgemm(st->cublas, false, false, c, dim, st->vocab_size, 1.0f, st->d_logits_chunk, st->d_params[head_idx], 0.0f, dh_chunk);
            dev_sgemm(st->cublas, true, false, st->vocab_size, dim, c, 1.0f, st->d_logits_chunk, h_chunk, 1.0f, st->d_grads[head_idx]);
        }
    }
    st->prof.mark(2);

    cudaMemsetAsync(st->d_dx, 0, static_cast<size_t>(rows) * dim * sizeof(float));
    launch_rmsnorm_bwd(st->d_dfinal_norm_out, st->d_x_last, st->d_params[norm_idx], st->d_final_inv_rms, st->d_dx, st->d_grads[norm_idx], rows, dim);

    for (int l = st->n_layers - 1; l >= 0; --l) {
        size_t base = 1 + static_cast<size_t>(l) * per_layer;
        size_t qk_off = base + 5 + bias_cnt;
        size_t ffn_off = qk_off + qk_cnt;
        float* x_in = st->acts[l].x_in;
        DeviceLayerActs& a = st->grad_checkpoint ? st->recompute_acts : st->acts[l];
        if (st->grad_checkpoint) {
            run_layer_forward(st, l, a, x_in, nullptr, batch, seq_len, false, d_doc);
        }

        if (st->use_bf16_gemm) {
            launch_f32_to_bf16(st->d_dx, st->d_bf16_a, static_cast<size_t>(rows) * dim);
            launch_f32_to_bf16(a.swiglu_out, st->d_bf16_b, static_cast<size_t>(rows) * hdim);
            dev_bgemm(st->cublas, false, false, rows, hdim, dim, 1.0f, st->d_bf16_a, st->d_params_bf16[ffn_off + 3], 0.0f, st->d_dswiglu);
            dev_bgemm(st->cublas, true, false, dim, hdim, rows, 1.0f, st->d_bf16_a, st->d_bf16_b, 1.0f, st->d_grads[ffn_off + 3]);
        } else {
            dev_sgemm(st->cublas, false, false, rows, hdim, dim, 1.0f, st->d_dx, st->d_params[ffn_off + 3], 0.0f, st->d_dswiglu);
            dev_sgemm(st->cublas, true, false, dim, hdim, rows, 1.0f, st->d_dx, a.swiglu_out, 1.0f, st->d_grads[ffn_off + 3]);
        }

        swiglu_bwd_kernel<<<(static_cast<size_t>(rows) * hdim + 255) / 256, 256>>>(st->d_dswiglu, a.gate, a.up, st->d_dgate, st->d_dup, rows * hdim);

        if (st->use_bf16_gemm) {
            launch_f32_to_bf16(a.ffn_norm_out, st->d_bf16_b, static_cast<size_t>(rows) * dim);
            launch_f32_to_bf16(st->d_dgate, st->d_bf16_a, static_cast<size_t>(rows) * hdim);
            dev_bgemm(st->cublas, false, false, rows, dim, hdim, 1.0f, st->d_bf16_a, st->d_params_bf16[ffn_off + 1], 0.0f, st->d_dffn_norm_out);
            dev_bgemm(st->cublas, true, false, hdim, dim, rows, 1.0f, st->d_bf16_a, st->d_bf16_b, 1.0f, st->d_grads[ffn_off + 1]);
            launch_f32_to_bf16(st->d_dup, st->d_bf16_a, static_cast<size_t>(rows) * hdim);
            dev_bgemm(st->cublas, false, false, rows, dim, hdim, 1.0f, st->d_bf16_a, st->d_params_bf16[ffn_off + 2], 1.0f, st->d_dffn_norm_out);
            dev_bgemm(st->cublas, true, false, hdim, dim, rows, 1.0f, st->d_bf16_a, st->d_bf16_b, 1.0f, st->d_grads[ffn_off + 2]);
        } else {
            dev_sgemm(st->cublas, false, false, rows, dim, hdim, 1.0f, st->d_dgate, st->d_params[ffn_off + 1], 0.0f, st->d_dffn_norm_out);
            dev_sgemm(st->cublas, false, false, rows, dim, hdim, 1.0f, st->d_dup, st->d_params[ffn_off + 2], 1.0f, st->d_dffn_norm_out);
            dev_sgemm(st->cublas, true, false, hdim, dim, rows, 1.0f, st->d_dgate, a.ffn_norm_out, 1.0f, st->d_grads[ffn_off + 1]);
            dev_sgemm(st->cublas, true, false, hdim, dim, rows, 1.0f, st->d_dup, a.ffn_norm_out, 1.0f, st->d_grads[ffn_off + 2]);
        }

        cudaMemcpyAsync(st->d_dx_mid, st->d_dx, static_cast<size_t>(rows) * dim * sizeof(float), cudaMemcpyDeviceToDevice);
        launch_rmsnorm_bwd(st->d_dffn_norm_out, a.x_mid, st->d_params[ffn_off + 0], a.ffn_inv_rms, st->d_dx_mid, st->d_grads[ffn_off + 0], rows, dim);

        if (st->use_bf16_gemm) {
            launch_f32_to_bf16(st->d_dx_mid, st->d_bf16_a, static_cast<size_t>(rows) * dim);
            launch_f32_to_bf16(a.attn_out, st->d_bf16_b, static_cast<size_t>(rows) * q_dim);
            dev_bgemm(st->cublas, false, false, rows, q_dim, dim, 1.0f, st->d_bf16_a, st->d_params_bf16[base + 4], 0.0f, st->d_dattn_out);
            dev_bgemm(st->cublas, true, false, dim, q_dim, rows, 1.0f, st->d_bf16_a, st->d_bf16_b, 1.0f, st->d_grads[base + 4]);
        } else {
            dev_sgemm(st->cublas, false, false, rows, q_dim, dim, 1.0f, st->d_dx_mid, st->d_params[base + 4], 0.0f, st->d_dattn_out);
            dev_sgemm(st->cublas, true, false, dim, q_dim, rows, 1.0f, st->d_dx_mid, a.attn_out, 1.0f, st->d_grads[base + 4]);
        }

        cudaMemsetAsync(st->d_dq_rope, 0, static_cast<size_t>(rows) * q_dim * sizeof(float));
        cudaMemsetAsync(st->d_dk_rope, 0, static_cast<size_t>(rows) * kv_dim * sizeof(float));
        cudaMemsetAsync(st->d_dv, 0, static_cast<size_t>(rows) * kv_dim * sizeof(float));

        st->prof.mark_attn(st->prof.attn_b0, l);
        attn_train_bwd(st->attn_kernel, a.q_rope, a.k_rope, a.v, a.attn_out, a.lse, st->d_dattn_out,
                       st->d_dq_rope, st->d_dk_rope, st->d_dv, st->d_attn_D,
                       batch, seq_len, st->n_heads, st->n_kv_heads, st->head_dim, scale, d_doc);
        st->prof.mark_attn(st->prof.attn_b1, l);

        dim3 rblock(32, 4);
        rope_kernel<<<rows, rblock>>>(st->d_dq_rope, st->d_dk_rope, rows, seq_len, st->n_heads, st->n_kv_heads, st->head_dim, 0, st->rope_theta, 1);

        if (st->qk_norm) {
            cudaMemsetAsync(st->d_dq_raw, 0, static_cast<size_t>(rows) * q_dim * sizeof(float));
            cudaMemsetAsync(st->d_dk_raw, 0, static_cast<size_t>(rows) * kv_dim * sizeof(float));
            launch_qk_rmsnorm_bwd(st->d_dq_rope, a.q_raw, st->d_params[qk_off + 0], a.q_inv_rms, st->d_dq_raw, st->d_grads[qk_off + 0], rows * st->n_heads, st->head_dim);
            launch_qk_rmsnorm_bwd(st->d_dk_rope, a.k_raw, st->d_params[qk_off + 1], a.k_inv_rms, st->d_dk_raw, st->d_grads[qk_off + 1], rows * st->n_kv_heads, st->head_dim);
        } else {
            cudaMemcpyAsync(st->d_dq_raw, st->d_dq_rope, static_cast<size_t>(rows) * q_dim * sizeof(float), cudaMemcpyDeviceToDevice);
            cudaMemcpyAsync(st->d_dk_raw, st->d_dk_rope, static_cast<size_t>(rows) * kv_dim * sizeof(float), cudaMemcpyDeviceToDevice);
        }

        if (st->qkv_bias) {
            bias_bwd_kernel<<<(q_dim + 255) / 256, 256>>>(st->d_dq_raw, st->d_grads[base + 5], rows, q_dim);
            bias_bwd_kernel<<<(kv_dim + 255) / 256, 256>>>(st->d_dk_raw, st->d_grads[base + 6], rows, kv_dim);
            bias_bwd_kernel<<<(kv_dim + 255) / 256, 256>>>(st->d_dv, st->d_grads[base + 7], rows, kv_dim);
        }

        if (st->use_bf16_gemm) {
            launch_f32_to_bf16(a.attn_norm_out, st->d_bf16_b, static_cast<size_t>(rows) * dim);
            launch_f32_to_bf16(st->d_dq_raw, st->d_bf16_a, static_cast<size_t>(rows) * q_dim);
            dev_bgemm(st->cublas, false, false, rows, dim, q_dim, 1.0f, st->d_bf16_a, st->d_params_bf16[base + 1], 0.0f, st->d_dattn_norm_out);
            dev_bgemm(st->cublas, true, false, q_dim, dim, rows, 1.0f, st->d_bf16_a, st->d_bf16_b, 1.0f, st->d_grads[base + 1]);
            launch_f32_to_bf16(st->d_dk_raw, st->d_bf16_a, static_cast<size_t>(rows) * kv_dim);
            dev_bgemm(st->cublas, false, false, rows, dim, kv_dim, 1.0f, st->d_bf16_a, st->d_params_bf16[base + 2], 1.0f, st->d_dattn_norm_out);
            dev_bgemm(st->cublas, true, false, kv_dim, dim, rows, 1.0f, st->d_bf16_a, st->d_bf16_b, 1.0f, st->d_grads[base + 2]);
            launch_f32_to_bf16(st->d_dv, st->d_bf16_a, static_cast<size_t>(rows) * kv_dim);
            dev_bgemm(st->cublas, false, false, rows, dim, kv_dim, 1.0f, st->d_bf16_a, st->d_params_bf16[base + 3], 1.0f, st->d_dattn_norm_out);
            dev_bgemm(st->cublas, true, false, kv_dim, dim, rows, 1.0f, st->d_bf16_a, st->d_bf16_b, 1.0f, st->d_grads[base + 3]);
        } else {
            dev_sgemm(st->cublas, false, false, rows, dim, q_dim, 1.0f, st->d_dq_raw, st->d_params[base + 1], 0.0f, st->d_dattn_norm_out);
            dev_sgemm(st->cublas, false, false, rows, dim, kv_dim, 1.0f, st->d_dk_raw, st->d_params[base + 2], 1.0f, st->d_dattn_norm_out);
            dev_sgemm(st->cublas, false, false, rows, dim, kv_dim, 1.0f, st->d_dv, st->d_params[base + 3], 1.0f, st->d_dattn_norm_out);

            dev_sgemm(st->cublas, true, false, q_dim, dim, rows, 1.0f, st->d_dq_raw, a.attn_norm_out, 1.0f, st->d_grads[base + 1]);
            dev_sgemm(st->cublas, true, false, kv_dim, dim, rows, 1.0f, st->d_dk_raw, a.attn_norm_out, 1.0f, st->d_grads[base + 2]);
            dev_sgemm(st->cublas, true, false, kv_dim, dim, rows, 1.0f, st->d_dv, a.attn_norm_out, 1.0f, st->d_grads[base + 3]);
        }

        cudaMemcpyAsync(st->d_dx, st->d_dx_mid, static_cast<size_t>(rows) * dim * sizeof(float), cudaMemcpyDeviceToDevice);
        launch_rmsnorm_bwd(st->d_dattn_norm_out, x_in, st->d_params[base + 0], a.attn_inv_rms, st->d_dx, st->d_grads[base + 0], rows, dim);
    }

    embed_bwd_kernel<<<(rows * dim + 255) / 256, 256>>>(st->d_tokens, st->d_dx, st->d_grads[0], rows, dim);
    st->prof.mark(3);
    st->prof.finish(st->n_layers);
    // Copy per-row losses only after the whole backward pass is queued: a D2H copy into pageable
    // memory blocks the host, which previously stalled kernel submission between fwd and bwd.
    cudaMemcpy(st->h_row_losses, st->d_row_losses, rows * sizeof(float), cudaMemcpyDeviceToHost);
    double sum_loss = 0.0;
    for (int r = 0; r < rows; ++r) sum_loss += st->h_row_losses[r];
    if (loss_out) *loss_out = static_cast<float>(sum_loss / static_cast<double>(valid_count));
    return 1;
}

int32_t hsf_cuda_trainer_forward_backward(
    void* handle,
    const int32_t* tokens, const int32_t* targets,
    int32_t batch, int32_t seq_len, int32_t ignore_index,
    float* loss_out, int32_t* valid_out
) {
    return hsf_cuda_trainer_forward_backward_masked(
        handle, tokens, targets, nullptr, batch, seq_len, ignore_index, loss_out, valid_out);
}

int32_t hsf_cuda_trainer_adamw_step(
    void* handle,
    float grad_scale,
    float lr, float beta1, float beta2, float eps, float weight_decay,
    float grad_clip, int32_t step_num,
    float* gnorm_out
) {
    auto* st = static_cast<CudaTrainerState*>(handle);
    cudaSetDevice(st->device_id);
    if (grad_scale != 1.0f) {
        for (size_t i = 0; i < st->d_grads.size(); ++i) {
            size_t n = st->param_sizes[i];
            scale_kernel<<<(n + 255) / 256, 256>>>(st->d_grads[i], grad_scale, n);
        }
    }

    cudaMemsetAsync(st->d_norm_acc, 0, sizeof(float));
    for (size_t i = 0; i < st->d_grads.size(); ++i) {
        size_t n = st->param_sizes[i];
        int blocks = static_cast<int>(std::min<size_t>((n + 255) / 256, 2048));
        sum_sq_kernel<<<blocks, 256>>>(st->d_grads[i], n, st->d_norm_acc);
    }
    float h_norm_sq = 0.0f;
    cudaMemcpy(&h_norm_sq, st->d_norm_acc, sizeof(float), cudaMemcpyDeviceToHost);
    float gnorm = sqrtf(h_norm_sq);
    if (gnorm_out) *gnorm_out = gnorm;

    float clip_scale = (grad_clip > 0.0f && gnorm > grad_clip) ? (grad_clip / gnorm) : 1.0f;
    float bc1 = 1.0f - powf(beta1, static_cast<float>(step_num));
    float bc2 = 1.0f - powf(beta2, static_cast<float>(step_num));

    for (size_t i = 0; i < st->d_params.size(); ++i) {
        if (st->zero_world_size > 1 && i < st->owner_rank.size() && st->owner_rank[i] != st->zero_rank) {
            continue;
        }
        size_t n = st->param_sizes[i];
        if (!st->d_v[i]) {
            st->d_v[i] = dev_alloc(n);
            if (!st->d_v[i]) return 0;
            cudaMemsetAsync(st->d_v[i], 0, n * sizeof(float));
            st->zero_opt_bytes += n * sizeof(float);
        }
        adamw_kernel<<<(n + 255) / 256, 256>>>(
            st->d_params[i], st->d_grads[i], st->d_m[i], st->d_v[i],
            static_cast<int32_t>(n), lr, beta1, beta2, eps,
            (i < st->decay.size() && !st->decay[i]) ? 0.0f : weight_decay, bc1, bc2, clip_scale
        );
    }
    // Under ZeRO-1 (zero_world_size > 1), hsf_cuda_ddp_allgather_weights refreshes BF16/FP8 shadows
    // after gathering all updated parameter shards onto every GPU.
    if (st->zero_world_size <= 1) {
        refresh_bf16_weights(st);
        refresh_fp8_weights(st);
    }
    return 1;
}

// GPU-native Hybrid Muon + AdamW optimizer step:
// - 2D hidden projection matrices (wq, wk, wv, wo, w_gate, w_up, w_down): Nesterov momentum +
//   5-step Newton–Schulz orthogonalization via cublasSgemm + RMS aspect scaling + weight decay.
// - 1D norms/biases, embeddings, and lm_head: GPU AdamW.
int32_t hsf_cuda_trainer_muon_step(
    void* handle,
    float grad_scale,
    float lr, float muon_lr, float muon_momentum,
    float beta1, float beta2, float eps, float weight_decay,
    float grad_clip, int32_t step_num,
    float* gnorm_out
) {
    auto* st = static_cast<CudaTrainerState*>(handle);
    cudaSetDevice(st->device_id);

    // Lazily allocate Muon Newton–Schulz scratch buffers on first Muon step.
    if (!st->muon_scratch_ready) {
        size_t max_elems = 0;
        size_t max_m = 0;
        for (size_t i = 0; i < st->param_rows.size(); ++i) {
            if (st->zero_world_size > 1 && i < st->owner_rank.size() && st->owner_rank[i] != st->zero_rank) {
                continue;
            }
            int r = st->param_rows[i];
            int c = st->param_cols[i];
            if (r > 0 && c > 0) {
                max_elems = std::max(max_elems, static_cast<size_t>(r) * c);
                max_m = std::max(max_m, static_cast<size_t>(std::min(r, c)));
            }
        }
        if (max_elems > 0 && max_m > 0) {
            size_t mm = max_m * max_m;
            st->d_muon_nesterov = dev_alloc(max_elems);
            st->d_muon_x = dev_alloc(max_elems);
            st->d_muon_bx = dev_alloc(max_elems);
            st->d_muon_a = dev_alloc(mm);
            st->d_muon_a2 = dev_alloc(mm);
            st->d_muon_b = dev_alloc(mm);
            if (!st->d_muon_nesterov || !st->d_muon_x || !st->d_muon_bx ||
                !st->d_muon_a || !st->d_muon_a2 || !st->d_muon_b) {
                return 0;
            }
        }
        st->muon_scratch_ready = true;
    }

    if (grad_scale != 1.0f) {
        for (size_t i = 0; i < st->d_grads.size(); ++i) {
            size_t n = st->param_sizes[i];
            scale_kernel<<<(n + 255) / 256, 256>>>(st->d_grads[i], grad_scale, n);
        }
    }

    cudaMemsetAsync(st->d_norm_acc, 0, sizeof(float));
    for (size_t i = 0; i < st->d_grads.size(); ++i) {
        size_t n = st->param_sizes[i];
        int blocks = static_cast<int>(std::min<size_t>((n + 255) / 256, 2048));
        sum_sq_kernel<<<blocks, 256>>>(st->d_grads[i], n, st->d_norm_acc);
    }
    float h_norm_sq = 0.0f;
    cudaMemcpy(&h_norm_sq, st->d_norm_acc, sizeof(float), cudaMemcpyDeviceToHost);
    float gnorm = sqrtf(h_norm_sq);
    if (gnorm_out) *gnorm_out = gnorm;

    float clip_scale = (grad_clip > 0.0f && gnorm > grad_clip) ? (grad_clip / (gnorm + 1e-6f)) : 1.0f;
    float bc1 = 1.0f - powf(beta1, static_cast<float>(step_num));
    float bc2 = 1.0f - powf(beta2, static_cast<float>(step_num));

    for (size_t i = 0; i < st->d_params.size(); ++i) {
        if (st->zero_world_size > 1 && i < st->owner_rank.size() && st->owner_rank[i] != st->zero_rank) {
            continue;
        }
        int rows = (i < st->param_rows.size()) ? st->param_rows[i] : 0;
        int cols = (i < st->param_cols.size()) ? st->param_cols[i] : 0;
        if (rows > 0 && cols > 0) {
            launch_gpu_muon_matrix_step(
                st->cublas,
                st->d_params[i], st->d_grads[i], st->d_m[i],
                st->d_muon_nesterov, st->d_muon_x, st->d_muon_bx,
                st->d_muon_a, st->d_muon_a2, st->d_muon_b,
                st->d_norm_acc,
                rows, cols,
                clip_scale, muon_lr, muon_momentum, weight_decay
            );
        } else {
            size_t n = st->param_sizes[i];
            if (!st->d_v[i]) {
                st->d_v[i] = dev_alloc(n);
                if (!st->d_v[i]) return 0;
                cudaMemsetAsync(st->d_v[i], 0, n * sizeof(float));
                st->zero_opt_bytes += n * sizeof(float);
            }
            adamw_kernel<<<(n + 255) / 256, 256>>>(
                st->d_params[i], st->d_grads[i], st->d_m[i], st->d_v[i],
                static_cast<int32_t>(n), lr, beta1, beta2, eps,
                (i < st->decay.size() && !st->decay[i]) ? 0.0f : weight_decay, bc1, bc2, clip_scale
            );
        }
    }
    if (st->zero_world_size <= 1) {
        refresh_bf16_weights(st);
        refresh_fp8_weights(st);
    }
    return 1;
}

// Standalone GPU Muon update on a single host-resident 2D matrix [rows, cols].
int32_t hsf_cuda_muon_step(
    float* param, const float* grad, float* m_buf,
    int32_t rows, int32_t cols,
    float muon_lr, float muon_momentum, float weight_decay, float grad_scale
) {
    if (!param || !grad || !m_buf || rows <= 0 || cols <= 0) return 0;
    auto& ws = cuda_ws();
    std::lock_guard<std::mutex> lk(ws.mu);
    ws.init_cublas();

    const size_t total = static_cast<size_t>(rows) * cols;
    const size_t m_dim = static_cast<size_t>(std::min(rows, cols));
    const size_t mm = m_dim * m_dim;

    float* d_param = ws.get<float>(0, total);
    float* d_grad = ws.get<float>(1, total);
    float* d_m = ws.get<float>(2, total);
    float* d_nesterov = ws.get<float>(3, total);
    float* d_x = ws.get<float>(4, total);
    float* d_bx = ws.get<float>(5, total);
    float* d_a = ws.get<float>(6, mm);
    float* d_a2 = ws.get<float>(7, mm);
    float* d_b = ws.get<float>(8, mm);
    float* d_sq = ws.get<float>(9, 1);
    if (!d_param || !d_grad || !d_m || !d_nesterov || !d_x || !d_bx || !d_a || !d_a2 || !d_b || !d_sq) {
        return 0;
    }

    cudaMemcpy(d_param, param, total * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_grad, grad, total * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_m, m_buf, total * sizeof(float), cudaMemcpyHostToDevice);

    launch_gpu_muon_matrix_step(
        ws.cublas, d_param, d_grad, d_m,
        d_nesterov, d_x, d_bx, d_a, d_a2, d_b, d_sq,
        rows, cols, grad_scale, muon_lr, muon_momentum, weight_decay
    );

    cudaMemcpy(param, d_param, total * sizeof(float), cudaMemcpyDeviceToHost);
    cudaMemcpy(m_buf, d_m, total * sizeof(float), cudaMemcpyDeviceToHost);
    return 1;
}

void hsf_cuda_trainer_sync_to_host(
    void* handle,
    float* const* param_ptrs,
    float* const* m_ptrs,
    float* const* v_ptrs,
    int32_t n_params
) {
    auto* st = static_cast<CudaTrainerState*>(handle);
    cudaSetDevice(st->device_id);
    cudaDeviceSynchronize();
    for (int i = 0; i < n_params && i < static_cast<int32_t>(st->d_params.size()); ++i) {
        size_t bytes = st->param_sizes[i] * sizeof(float);
        if (param_ptrs && param_ptrs[i] && st->d_params[i]) cudaMemcpy(param_ptrs[i], st->d_params[i], bytes, cudaMemcpyDeviceToHost);
        if (m_ptrs && m_ptrs[i] && st->d_m[i]) cudaMemcpy(m_ptrs[i], st->d_m[i], bytes, cudaMemcpyDeviceToHost);
        if (v_ptrs && v_ptrs[i] && st->d_v[i]) cudaMemcpy(v_ptrs[i], st->d_v[i], bytes, cudaMemcpyDeviceToHost);
    }
}

// Average FP32 gradients across `n_devices` trainers (sum into device 0, scale by 1/n_devices,
// Bulk flat-buffer multi-GPU gradient allreduce (averages gradients across all devices).
// Packs all parameter gradients into a single contiguous staging buffer per GPU (BF16 when
// mixed-precision GEMMs are active for 2x lower PCIe/P2P bandwidth; override with
// HSF_FP32_ALLREDUCE=1 for FP32), turning hundreds of per-tensor PCIe transfers into 2 bulk bursts.
// Returns 1 on success, 0 on failure.
int32_t hsf_cuda_trainer_allreduce_grads(void* const* handles, int32_t n_devices) {
    if (n_devices <= 1) return 1;
    if (!handles) return 0;
    std::vector<CudaTrainerState*> sts(static_cast<size_t>(n_devices), nullptr);
    for (int d = 0; d < n_devices; ++d) {
        if (!handles[d]) return 0;
        sts[d] = static_cast<CudaTrainerState*>(handles[d]);
    }
    CudaTrainerState* st0 = sts[0];
    size_t n_params = st0->d_grads.size();
    for (int d = 1; d < n_devices; ++d) {
        if (sts[d]->d_grads.size() != n_params) return 0;
    }

    size_t total_elems = 0;
    for (size_t i = 0; i < n_params; ++i) {
        total_elems += st0->param_sizes[i];
    }
    if (total_elems == 0) return 1;

    const char* fp32_env = std::getenv("HSF_FP32_ALLREDUCE");
    bool use_bf16_comm = (st0->use_bf16_gemm || st0->use_fp8_gemm) &&
                         !(fp32_env && std::strcmp(fp32_env, "1") == 0);
    size_t elem_bytes = use_bf16_comm ? sizeof(uint16_t) : sizeof(float);
    size_t total_bytes = total_elems * elem_bytes;
    size_t buf_floats = (total_bytes + sizeof(float) - 1) / sizeof(float);

    // Check/enable P2P between device 0 and each peer device.
    std::vector<bool> p2p(static_cast<size_t>(n_devices), false);
    bool need_host_fallback = false;
    for (int d = 1; d < n_devices; ++d) {
        int can01 = 0, can10 = 0;
        cudaDeviceCanAccessPeer(&can01, st0->device_id, sts[d]->device_id);
        cudaDeviceCanAccessPeer(&can10, sts[d]->device_id, st0->device_id);
        if (can01 && can10) {
            cudaSetDevice(st0->device_id);
            cudaError_t e1 = cudaDeviceEnablePeerAccess(sts[d]->device_id, 0);
            if (e1 == cudaErrorPeerAccessAlreadyEnabled) cudaGetLastError();
            cudaSetDevice(sts[d]->device_id);
            cudaError_t e2 = cudaDeviceEnablePeerAccess(st0->device_id, 0);
            if (e2 == cudaErrorPeerAccessAlreadyEnabled) cudaGetLastError();
            p2p[d] = ((e1 == cudaSuccess || e1 == cudaErrorPeerAccessAlreadyEnabled) &&
                      (e2 == cudaSuccess || e2 == cudaErrorPeerAccessAlreadyEnabled));
        }
        if (!p2p[d]) need_host_fallback = true;
    }

    // Ensure every GPU has a flat contiguous staging buffer large enough for `total_bytes`.
    for (int d = 0; d < n_devices; ++d) {
        cudaSetDevice(sts[d]->device_id);
        if (sts[d]->allreduce_buf_elems < buf_floats) {
            dev_free(sts[d]->d_allreduce_buf);
            sts[d]->d_allreduce_buf = dev_alloc(buf_floats);
            if (!sts[d]->d_allreduce_buf) {
                sts[d]->allreduce_buf_elems = 0;
                return 0;
            }
            sts[d]->allreduce_buf_elems = buf_floats;
        }
    }
    if (need_host_fallback && st0->h_allreduce_buf_elems < buf_floats) {
        cudaSetDevice(st0->device_id);
        if (st0->h_allreduce_buf) {
            cudaFreeHost(st0->h_allreduce_buf);
            st0->h_allreduce_buf = nullptr;
            st0->h_allreduce_buf_elems = 0;
        }
        if (cudaHostAlloc(reinterpret_cast<void**>(&st0->h_allreduce_buf), buf_floats * sizeof(float), cudaHostAllocDefault) != cudaSuccess) {
            st0->h_allreduce_buf = nullptr;
            return 0;
        }
        st0->h_allreduce_buf_elems = buf_floats;
    }

    // 1. Pack gradients on peer GPUs 1..n_devices-1 asynchronously on each GPU's default stream.
    for (int d = 1; d < n_devices; ++d) {
        cudaSetDevice(sts[d]->device_id);
        size_t off = 0;
        if (use_bf16_comm) {
            auto* dst_bf16 = reinterpret_cast<uint16_t*>(sts[d]->d_allreduce_buf);
            for (size_t i = 0; i < n_params; ++i) {
                size_t n = sts[d]->param_sizes[i];
                if (n > 0) launch_f32_to_bf16(sts[d]->d_grads[i], dst_bf16 + off, n);
                off += n;
            }
        } else {
            float* dst_f32 = sts[d]->d_allreduce_buf;
            for (size_t i = 0; i < n_params; ++i) {
                size_t n = sts[d]->param_sizes[i];
                if (n > 0) cudaMemcpyAsync(dst_f32 + off, sts[d]->d_grads[i], n * sizeof(float), cudaMemcpyDeviceToDevice, 0);
                off += n;
            }
        }
    }

    // Ensure all GPUs have finished backward (and peer packing) before cross-GPU transfers.
    for (int d = 0; d < n_devices; ++d) {
        cudaSetDevice(sts[d]->device_id);
        cudaDeviceSynchronize();
    }

    // 2. Bulk reduce-to-0: 1 bulk transfer per peer + on-GPU accumulation into st0->d_grads[i].
    for (int d = 1; d < n_devices; ++d) {
        if (p2p[d]) {
            cudaSetDevice(st0->device_id);
            cudaMemcpyPeerAsync(st0->d_allreduce_buf, st0->device_id, sts[d]->d_allreduce_buf, sts[d]->device_id, total_bytes, 0);
        } else {
            cudaSetDevice(sts[d]->device_id);
            cudaMemcpy(st0->h_allreduce_buf, sts[d]->d_allreduce_buf, total_bytes, cudaMemcpyDeviceToHost);
            cudaSetDevice(st0->device_id);
            cudaMemcpyAsync(st0->d_allreduce_buf, st0->h_allreduce_buf, total_bytes, cudaMemcpyHostToDevice, 0);
        }
        cudaSetDevice(st0->device_id);
        size_t off = 0;
        if (use_bf16_comm) {
            const auto* src_bf16 = reinterpret_cast<const uint16_t*>(st0->d_allreduce_buf);
            for (size_t i = 0; i < n_params; ++i) {
                size_t n = st0->param_sizes[i];
                if (n > 0) {
                    add_bf16_to_f32_kernel<<<static_cast<unsigned>((n + 255) / 256), 256>>>(st0->d_grads[i], src_bf16 + off, n);
                }
                off += n;
            }
        } else {
            const float* src_f32 = st0->d_allreduce_buf;
            for (size_t i = 0; i < n_params; ++i) {
                size_t n = st0->param_sizes[i];
                if (n > 0) {
                    add_inplace_kernel<<<static_cast<unsigned>((n + 255) / 256), 256>>>(st0->d_grads[i], src_f32 + off, n);
                }
                off += n;
            }
        }
    }

    // 3. Scale averaged gradients on device 0 and pack into st0->d_allreduce_buf for bulk broadcast.
    cudaSetDevice(st0->device_id);
    float inv_n = 1.0f / static_cast<float>(n_devices);
    size_t off = 0;
    for (size_t i = 0; i < n_params; ++i) {
        size_t n = st0->param_sizes[i];
        if (n > 0) {
            scale_kernel<<<static_cast<unsigned>((n + 255) / 256), 256>>>(st0->d_grads[i], inv_n, n);
            if (use_bf16_comm) {
                launch_f32_to_bf16(st0->d_grads[i], reinterpret_cast<uint16_t*>(st0->d_allreduce_buf) + off, n);
            } else {
                cudaMemcpyAsync(st0->d_allreduce_buf + off, st0->d_grads[i], n * sizeof(float), cudaMemcpyDeviceToDevice, 0);
            }
        }
        off += n;
    }
    cudaDeviceSynchronize();

    // 4. Bulk broadcast from device 0 to peers 1..n_devices-1, then unpack asynchronously on each peer.
    bool host_staged = false;
    for (int d = 1; d < n_devices; ++d) {
        if (p2p[d]) {
            cudaSetDevice(sts[d]->device_id);
            cudaMemcpyPeerAsync(sts[d]->d_allreduce_buf, sts[d]->device_id, st0->d_allreduce_buf, st0->device_id, total_bytes, 0);
        } else {
            if (!host_staged) {
                cudaSetDevice(st0->device_id);
                cudaMemcpy(st0->h_allreduce_buf, st0->d_allreduce_buf, total_bytes, cudaMemcpyDeviceToHost);
                host_staged = true;
            }
            cudaSetDevice(sts[d]->device_id);
            cudaMemcpyAsync(sts[d]->d_allreduce_buf, st0->h_allreduce_buf, total_bytes, cudaMemcpyHostToDevice, 0);
        }
        cudaSetDevice(sts[d]->device_id);
        size_t uoff = 0;
        if (use_bf16_comm) {
            const auto* src_bf16 = reinterpret_cast<const uint16_t*>(sts[d]->d_allreduce_buf);
            for (size_t i = 0; i < n_params; ++i) {
                size_t n = sts[d]->param_sizes[i];
                if (n > 0) {
                    bf16_to_f32_kernel<<<static_cast<unsigned>((n + 255) / 256), 256>>>(src_bf16 + uoff, sts[d]->d_grads[i], n);
                }
                uoff += n;
            }
        } else {
            const float* src_f32 = sts[d]->d_allreduce_buf;
            for (size_t i = 0; i < n_params; ++i) {
                size_t n = sts[d]->param_sizes[i];
                if (n > 0) {
                    cudaMemcpyAsync(sts[d]->d_grads[i], src_f32 + uoff, n * sizeof(float), cudaMemcpyDeviceToDevice, 0);
                }
                uoff += n;
            }
        }
    }

    for (int d = 0; d < n_devices; ++d) {
        cudaSetDevice(sts[d]->device_id);
        cudaDeviceSynchronize();
    }
    return 1;
}

// ZeRO-1 Parameter All-Gather across `num_gpus` CUDA trainers:
// For each parameter `i`, copies the updated FP32 weight `d_params[i]` from its owner rank
// `handles[owner_rank[i]]` to all other GPUs via P2P `cudaMemcpyPeerAsync` (when enabled) or
// pinned-host staging fallback, then refreshes every GPU's BF16/FP8 weight shadows.
// Returns 1 on success, 0 on failure.
int32_t hsf_cuda_ddp_allgather_weights(void* const* handles, int32_t num_gpus) {
    if (num_gpus <= 0) return 1;
    if (!handles) return 0;
    if (num_gpus == 1) {
        if (!handles[0]) return 0;
        auto* st0 = static_cast<CudaTrainerState*>(handles[0]);
        cudaSetDevice(st0->device_id);
        refresh_bf16_weights(st0);
        refresh_fp8_weights(st0);
        return 1;
    }

    std::vector<CudaTrainerState*> sts(static_cast<size_t>(num_gpus), nullptr);
    for (int d = 0; d < num_gpus; ++d) {
        if (!handles[d]) return 0;
        sts[d] = static_cast<CudaTrainerState*>(handles[d]);
    }
    CudaTrainerState* st0 = sts[0];
    size_t n_params = st0->d_params.size();
    for (int d = 1; d < num_gpus; ++d) {
        if (sts[d]->d_params.size() != n_params) return 0;
    }

    // Ensure all ranks have finished their sharded optimizer step before reading updated weights.
    for (int d = 0; d < num_gpus; ++d) {
        cudaSetDevice(sts[d]->device_id);
        cudaDeviceSynchronize();
    }

    // Compute per-owner shard sizes so each owner broadcasts its updated FP32 shard in ONE bulk transfer.
    std::vector<size_t> shard_elems(static_cast<size_t>(num_gpus), 0);
    for (size_t i = 0; i < n_params; ++i) {
        int owner = (i < st0->owner_rank.size()) ? st0->owner_rank[i] : 0;
        if (owner < 0 || owner >= num_gpus) return 0;
        shard_elems[static_cast<size_t>(owner)] += st0->param_sizes[i];
    }
    size_t max_shard_elems = 0;
    for (size_t s : shard_elems) {
        if (s > max_shard_elems) max_shard_elems = s;
    }
    if (max_shard_elems == 0) return 1;

    // Check/enable P2P access for every ordered (src, dst) pair.
    std::vector<uint8_t> p2p(static_cast<size_t>(num_gpus) * static_cast<size_t>(num_gpus), 0);
    bool need_host_fallback = false;
    for (int src = 0; src < num_gpus; ++src) {
        for (int dst = 0; dst < num_gpus; ++dst) {
            if (src == dst) continue;
            int src_dev = sts[src]->device_id;
            int dst_dev = sts[dst]->device_id;
            if (src_dev == dst_dev) {
                p2p[static_cast<size_t>(src) * num_gpus + dst] = 1;
                continue;
            }
            int can = 0;
            cudaDeviceCanAccessPeer(&can, dst_dev, src_dev);
            if (can) {
                cudaSetDevice(dst_dev);
                cudaError_t err = cudaDeviceEnablePeerAccess(src_dev, 0);
                if (err == cudaErrorPeerAccessAlreadyEnabled) cudaGetLastError();
                if (err == cudaSuccess || err == cudaErrorPeerAccessAlreadyEnabled) {
                    p2p[static_cast<size_t>(src) * num_gpus + dst] = 1;
                    continue;
                }
            }
            need_host_fallback = true;
        }
    }

    for (int d = 0; d < num_gpus; ++d) {
        cudaSetDevice(sts[d]->device_id);
        if (sts[d]->allreduce_buf_elems < max_shard_elems) {
            dev_free(sts[d]->d_allreduce_buf);
            sts[d]->d_allreduce_buf = dev_alloc(max_shard_elems);
            if (!sts[d]->d_allreduce_buf) {
                sts[d]->allreduce_buf_elems = 0;
                return 0;
            }
            sts[d]->allreduce_buf_elems = max_shard_elems;
        }
    }
    if (need_host_fallback && st0->h_allreduce_buf_elems < max_shard_elems) {
        cudaSetDevice(st0->device_id);
        if (st0->h_allreduce_buf) {
            cudaFreeHost(st0->h_allreduce_buf);
            st0->h_allreduce_buf = nullptr;
            st0->h_allreduce_buf_elems = 0;
        }
        if (cudaHostAlloc(reinterpret_cast<void**>(&st0->h_allreduce_buf), max_shard_elems * sizeof(float), cudaHostAllocDefault) != cudaSuccess) {
            st0->h_allreduce_buf = nullptr;
            return 0;
        }
        st0->h_allreduce_buf_elems = max_shard_elems;
    }

    // Bulk shard broadcast: each owner packs its owned FP32 params into one contiguous buffer,
    // sends 1 bulk transfer to each peer, and each peer unpacks asynchronously via D2D.
    for (int owner = 0; owner < num_gpus; ++owner) {
        size_t n_shard = shard_elems[static_cast<size_t>(owner)];
        if (n_shard == 0) continue;
        size_t bytes = n_shard * sizeof(float);
        int owner_dev = sts[owner]->device_id;

        cudaSetDevice(owner_dev);
        size_t off = 0;
        for (size_t i = 0; i < n_params; ++i) {
            int p_owner = (i < st0->owner_rank.size()) ? st0->owner_rank[i] : 0;
            if (p_owner != owner) continue;
            size_t n = sts[owner]->param_sizes[i];
            if (n > 0) {
                cudaMemcpyAsync(sts[owner]->d_allreduce_buf + off, sts[owner]->d_params[i], n * sizeof(float), cudaMemcpyDeviceToDevice, 0);
            }
            off += n;
        }
        cudaDeviceSynchronize();

        bool staged_on_host = false;
        for (int r = 0; r < num_gpus; ++r) {
            if (r == owner) continue;
            int dst_dev = sts[r]->device_id;
            if (dst_dev == owner_dev) {
                cudaSetDevice(dst_dev);
                cudaMemcpyAsync(sts[r]->d_allreduce_buf, sts[owner]->d_allreduce_buf, bytes, cudaMemcpyDeviceToDevice, 0);
            } else if (p2p[static_cast<size_t>(owner) * num_gpus + r]) {
                cudaSetDevice(dst_dev);
                cudaMemcpyPeerAsync(sts[r]->d_allreduce_buf, dst_dev, sts[owner]->d_allreduce_buf, owner_dev, bytes, 0);
            } else {
                if (!staged_on_host) {
                    cudaSetDevice(owner_dev);
                    cudaMemcpy(st0->h_allreduce_buf, sts[owner]->d_allreduce_buf, bytes, cudaMemcpyDeviceToHost);
                    staged_on_host = true;
                }
                cudaSetDevice(dst_dev);
                cudaMemcpyAsync(sts[r]->d_allreduce_buf, st0->h_allreduce_buf, bytes, cudaMemcpyHostToDevice, 0);
            }
            cudaSetDevice(dst_dev);
            size_t uoff = 0;
            for (size_t i = 0; i < n_params; ++i) {
                int p_owner = (i < st0->owner_rank.size()) ? st0->owner_rank[i] : 0;
                if (p_owner != owner) continue;
                size_t n = sts[r]->param_sizes[i];
                if (n > 0) {
                    cudaMemcpyAsync(sts[r]->d_params[i], sts[r]->d_allreduce_buf + uoff, n * sizeof(float), cudaMemcpyDeviceToDevice, 0);
                }
                uoff += n;
            }
        }
        // Synchronize peers before the next owner reuses its staging buffer.
        for (int r = 0; r < num_gpus; ++r) {
            if (r == owner) continue;
            cudaSetDevice(sts[r]->device_id);
            cudaDeviceSynchronize();
        }
    }

    // Synchronize all weight copies, then refresh each GPU's BF16/FP8 weight shadows.
    for (int d = 0; d < num_gpus; ++d) {
        cudaSetDevice(sts[d]->device_id);
        cudaDeviceSynchronize();
        refresh_bf16_weights(sts[d]);
        refresh_fp8_weights(sts[d]);
    }
    for (int d = 0; d < num_gpus; ++d) {
        cudaSetDevice(sts[d]->device_id);
        cudaDeviceSynchronize();
    }
    return 1;
}

} // extern "C"

// ------------------------------------------------------------------------------------------
// Attention kernel A/B tooling (used by `helium cuda-selftest` and `helium cuda-attn-bench`).
// ------------------------------------------------------------------------------------------

namespace {
struct AttnTestBufs {
    size_t nq = 0, nkv = 0, nl = 0;
    float *q = nullptr, *k = nullptr, *v = nullptr, *dout = nullptr, *dbuf = nullptr;
    float *out[2] = {nullptr, nullptr}, *lse[2] = {nullptr, nullptr};
    float *dq[2] = {nullptr, nullptr}, *dk[2] = {nullptr, nullptr}, *dv[2] = {nullptr, nullptr};
    std::vector<float> h_dq0, h_dk0, h_dv0;

    bool init(int batch, int seq, int n_heads, int n_kv_heads, int head_dim, uint64_t seed) {
        nq = static_cast<size_t>(batch) * seq * n_heads * head_dim;
        nkv = static_cast<size_t>(batch) * seq * n_kv_heads * head_dim;
        nl = static_cast<size_t>(batch) * n_heads * seq;
        q = dev_alloc(nq); k = dev_alloc(nkv); v = dev_alloc(nkv); dout = dev_alloc(nq); dbuf = dev_alloc(nl);
        bool ok = q && k && v && dout && dbuf;
        for (int i = 0; i < 2; ++i) {
            out[i] = dev_alloc(nq); lse[i] = dev_alloc(nl); dq[i] = dev_alloc(nq); dk[i] = dev_alloc(nkv); dv[i] = dev_alloc(nkv);
            ok = ok && out[i] && lse[i] && dq[i] && dk[i] && dv[i];
        }
        if (!ok) return false;
        uint64_t st = seed * 6364136223846793005ULL + 1442695040888963407ULL;
        auto fill = [&](std::vector<float>& h, size_t n, float amp) {
            h.resize(n);
            for (auto& x : h) {
                st = st * 6364136223846793005ULL + 1442695040888963407ULL;
                x = amp * (static_cast<float>((st >> 40) & 0xFFFFFF) / 8388608.0f - 1.0f);
            }
        };
        std::vector<float> h;
        fill(h, nq, 1.5f); cudaMemcpy(q, h.data(), nq * sizeof(float), cudaMemcpyHostToDevice);
        fill(h, nkv, 1.5f); cudaMemcpy(k, h.data(), nkv * sizeof(float), cudaMemcpyHostToDevice);
        fill(h, nkv, 1.0f); cudaMemcpy(v, h.data(), nkv * sizeof(float), cudaMemcpyHostToDevice);
        fill(h, nq, 1.0f); cudaMemcpy(dout, h.data(), nq * sizeof(float), cudaMemcpyHostToDevice);
        // Non-zero initial gradients check the += accumulation contract.
        fill(h_dq0, nq, 0.1f); fill(h_dk0, nkv, 0.1f); fill(h_dv0, nkv, 0.1f);
        reset_grads();
        return true;
    }
    void reset_grads() {
        for (int i = 0; i < 2; ++i) {
            cudaMemcpy(dq[i], h_dq0.data(), nq * sizeof(float), cudaMemcpyHostToDevice);
            cudaMemcpy(dk[i], h_dk0.data(), nkv * sizeof(float), cudaMemcpyHostToDevice);
            cudaMemcpy(dv[i], h_dv0.data(), nkv * sizeof(float), cudaMemcpyHostToDevice);
        }
    }
    ~AttnTestBufs() {
        dev_free(q); dev_free(k); dev_free(v); dev_free(dout); dev_free(dbuf);
        for (int i = 0; i < 2; ++i) { dev_free(out[i]); dev_free(lse[i]); dev_free(dq[i]); dev_free(dk[i]); dev_free(dv[i]); }
    }
};

// max |a - b| / max |b - base| over n elements (base = initial accumulator, may be empty).
inline float attn_rel_err(const float* d_a, const float* d_b, size_t n, const std::vector<float>* base) {
    std::vector<float> a(n), b(n);
    cudaMemcpy(a.data(), d_a, n * sizeof(float), cudaMemcpyDeviceToHost);
    cudaMemcpy(b.data(), d_b, n * sizeof(float), cudaMemcpyDeviceToHost);
    double mx = 0.0, ref = 0.0;
    for (size_t i = 0; i < n; ++i) {
        double d = std::fabs(static_cast<double>(a[i]) - b[i]);
        if (!(d == d)) return INFINITY;  // NaN
        mx = std::max(mx, d);
        ref = std::max(ref, std::fabs(static_cast<double>(b[i]) - (base ? (*base)[i] : 0.0f)));
    }
    return static_cast<float>(mx / std::max(ref, 1e-12));
}
inline float attn_abs_err(const float* d_a, const float* d_b, size_t n) {
    std::vector<float> a(n), b(n);
    cudaMemcpy(a.data(), d_a, n * sizeof(float), cudaMemcpyDeviceToHost);
    cudaMemcpy(b.data(), d_b, n * sizeof(float), cudaMemcpyDeviceToHost);
    double mx = 0.0;
    for (size_t i = 0; i < n; ++i) {
        double d = std::fabs(static_cast<double>(a[i]) - b[i]);
        if (!(d == d)) return INFINITY;
        mx = std::max(mx, d);
    }
    return static_cast<float>(mx);
}
} // namespace

extern "C" {

// Cross-check the tensor-core (mma) attention kernels against the FP32 tiled kernels on random
// inputs. errs_out[5] = { out rel, lse abs, dq rel, dk rel, dv rel } (rel = max abs diff / max
// |tiled value|, gradients measured on the accumulated delta). Returns 1 if the comparison ran,
// 0 if the mma path is unsupported here (device < sm_80 or head_dim not 64/128), -1 on failure.
int32_t hsf_cuda_attn_selftest(int32_t batch, int32_t seq, int32_t n_heads, int32_t n_kv_heads, int32_t head_dim,
                               uint64_t seed, float* errs_out) {
    if (batch <= 0 || seq <= 0 || n_kv_heads <= 0 || n_heads % n_kv_heads != 0) return -1;
    if (!attn_mma_supported(head_dim) || head_dim > ATTN_MAX_HD) return 0;
    AttnTestBufs t;
    if (!t.init(batch, seq, n_heads, n_kv_heads, head_dim, seed)) return -1;
    const float scale = 1.0f / sqrtf(static_cast<float>(head_dim));
    const int kinds[2] = {ATTN_KERNEL_TILED, ATTN_KERNEL_MMA};
    for (int i = 0; i < 2; ++i) {
        attn_train_fwd(kinds[i], t.q, t.k, t.v, t.out[i], t.lse[i], batch, seq, n_heads, n_kv_heads, head_dim, scale);
        attn_train_bwd(kinds[i], t.q, t.k, t.v, t.out[i], t.lse[i], t.dout, t.dq[i], t.dk[i], t.dv[i], t.dbuf,
                       batch, seq, n_heads, n_kv_heads, head_dim, scale);
    }
    if (cudaDeviceSynchronize() != cudaSuccess || cudaGetLastError() != cudaSuccess) return -1;
    errs_out[0] = attn_rel_err(t.out[1], t.out[0], t.nq, nullptr);
    errs_out[1] = attn_abs_err(t.lse[1], t.lse[0], t.nl);
    errs_out[2] = attn_rel_err(t.dq[1], t.dq[0], t.nq, &t.h_dq0);
    errs_out[3] = attn_rel_err(t.dk[1], t.dk[0], t.nkv, &t.h_dk0);
    errs_out[4] = attn_rel_err(t.dv[1], t.dv[0], t.nkv, &t.h_dv0);
    return 1;
}

// Time attention forward and backward (ms per call, averaged over `iters` after one warm-up) for
// each kernel family: ms_out[6] = { naive fwd, naive bwd, tiled fwd, tiled bwd, mma fwd, mma bwd };
// unsupported families report -1. Returns 1 on success, -1 on failure.
int32_t hsf_cuda_attn_bench(int32_t batch, int32_t seq, int32_t n_heads, int32_t n_kv_heads, int32_t head_dim,
                            int32_t iters, int32_t include_naive, float* ms_out) {
    if (batch <= 0 || seq <= 0 || n_kv_heads <= 0 || n_heads % n_kv_heads != 0 || iters <= 0) return -1;
    AttnTestBufs t;
    if (!t.init(batch, seq, n_heads, n_kv_heads, head_dim, 7)) return -1;
    const float scale = 1.0f / sqrtf(static_cast<float>(head_dim));
    cudaEvent_t e0, e1, e2;
    cudaEventCreate(&e0); cudaEventCreate(&e1); cudaEventCreate(&e2);
    for (int kind = ATTN_KERNEL_NAIVE; kind <= ATTN_KERNEL_MMA; ++kind) {
        bool ok = (kind == ATTN_KERNEL_NAIVE) ? (include_naive != 0)
                : (kind == ATTN_KERNEL_TILED) ? (head_dim <= ATTN_MAX_HD) : attn_mma_supported(head_dim);
        ms_out[2 * kind] = ms_out[2 * kind + 1] = -1.0f;
        if (!ok) continue;
        double f = 0.0, b = 0.0;
        for (int it = 0; it <= iters; ++it) {
            cudaEventRecord(e0);
            attn_train_fwd(kind, t.q, t.k, t.v, t.out[0], t.lse[0], batch, seq, n_heads, n_kv_heads, head_dim, scale);
            cudaEventRecord(e1);
            attn_train_bwd(kind, t.q, t.k, t.v, t.out[0], t.lse[0], t.dout, t.dq[0], t.dk[0], t.dv[0], t.dbuf,
                           batch, seq, n_heads, n_kv_heads, head_dim, scale);
            cudaEventRecord(e2);
            cudaEventSynchronize(e2);
            if (it == 0) continue;  // warm-up (also sets smem attributes)
            float a = 0.0f, c = 0.0f;
            cudaEventElapsedTime(&a, e0, e1);
            cudaEventElapsedTime(&c, e1, e2);
            f += a; b += c;
        }
        ms_out[2 * kind] = static_cast<float>(f / iters);
        ms_out[2 * kind + 1] = static_cast<float>(b / iters);
    }
    cudaEventDestroy(e0); cudaEventDestroy(e1); cudaEventDestroy(e2);
    if (cudaDeviceSynchronize() != cudaSuccess || cudaGetLastError() != cudaSuccess) return -1;
    return 1;
}

} // extern "C"
