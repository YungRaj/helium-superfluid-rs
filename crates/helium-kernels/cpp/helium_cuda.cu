// NVIDIA CUDA / cuBLAS compute kernels and device memory cache for Helium Superfluid.
#include "helium_gpu_compat.h"
#if !defined(__HIP_PLATFORM_AMD__) && !defined(HELIUM_USE_ROCM)
#include <cublas_v2.h>
#endif
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <mutex>
#include <unordered_map>

namespace {

struct CachedWeight {
    float* d_ptr = nullptr;
    size_t count = 0;
    bool dirty = false;
};

struct CachedRawWeight {
    uint8_t* d_ptr = nullptr;
    size_t bytes = 0;
};

struct CachedKvLayer {
    const float* v_host = nullptr;
    float* d_k = nullptr;
    float* d_v = nullptr;
    size_t cap_elems = 0;
    int32_t cached_len = 0;
    int32_t kv_stride = 0;
    float k0 = 0.0f, k1 = 0.0f, v0 = 0.0f, k_last = 0.0f;
    uint64_t last_use = 0;
};

struct CudaWorkspace {
    cublasHandle_t cublas = nullptr;
    void* bufs[16] = {nullptr};
    size_t caps[16] = {0};
    std::unordered_map<const float*, CachedWeight> weight_cache;
    std::unordered_map<const uint8_t*, CachedRawWeight> raw_weight_cache;
    std::unordered_map<const float*, CachedKvLayer> kv_cache;
    size_t cached_bytes = 0;
    size_t kv_cached_bytes = 0;
    uint64_t kv_use_tick = 0;
    size_t max_cache_bytes = 0;
    static constexpr size_t MAX_CACHE_BYTES = 12ULL * 1024ULL * 1024ULL * 1024ULL; // fallback cap
    std::mutex mu;

    size_t kv_cache_budget() {
        size_t total = cache_budget();
        size_t b = total / 2;
        return b > (12ULL * 1024ULL * 1024ULL * 1024ULL) ? (12ULL * 1024ULL * 1024ULL * 1024ULL) : b;
    }

    void evict_kv_until(size_t needed_bytes) {
        size_t budget = kv_cache_budget();
        while (!kv_cache.empty() && (kv_cached_bytes + needed_bytes > budget || kv_cache.size() >= 128)) {
            auto oldest = kv_cache.begin();
            for (auto it = kv_cache.begin(); it != kv_cache.end(); ++it) {
                if (it->second.last_use < oldest->second.last_use) oldest = it;
            }
            if (oldest->second.d_k) cudaFree(oldest->second.d_k);
            if (oldest->second.d_v) cudaFree(oldest->second.d_v);
            size_t freed = oldest->second.cap_elems * sizeof(float) * 2;
            kv_cached_bytes = (kv_cached_bytes >= freed) ? (kv_cached_bytes - freed) : 0;
            kv_cache.erase(oldest);
        }
    }

    // Incrementally sync host K/V [seq_kv, kv_stride] into persistent VRAM buffers.
    // On append (prefill chunk or +1 decode token), copies ONLY [cached_len .. seq_kv].
    bool sync_kv_incremental(
        const float* k_host, const float* v_host,
        int32_t seq_kv, int32_t kv_stride,
        float*& d_k_out, float*& d_v_out
    ) {
        size_t needed_elems = static_cast<size_t>(seq_kv) * static_cast<size_t>(kv_stride);
        if (needed_elems == 0) return false;
        uint64_t tick = ++kv_use_tick;
        float cur_k0 = k_host[0];
        float cur_k1 = (needed_elems > 1) ? k_host[1] : 0.0f;
        float cur_v0 = v_host[0];

        auto it = kv_cache.find(k_host);
        if (it != kv_cache.end()) {
            CachedKvLayer& e = it->second;
            e.last_use = tick;
            bool prefix_valid = (e.v_host == v_host)
                && (e.kv_stride == kv_stride)
                && (e.cached_len > 0)
                && (seq_kv >= e.cached_len)
                && (e.k0 == cur_k0) && (e.k1 == cur_k1) && (e.v0 == cur_v0)
                && (e.k_last == k_host[static_cast<size_t>(e.cached_len - 1) * static_cast<size_t>(kv_stride)]);

            if (needed_elems > e.cap_elems) {
                size_t new_cap = e.cap_elems ? e.cap_elems : 1024ULL * static_cast<size_t>(kv_stride);
                while (new_cap < needed_elems) new_cap *= 2;
                size_t add_bytes = (new_cap - e.cap_elems) * sizeof(float) * 2;
                if (kv_cached_bytes + add_bytes > kv_cache_budget()) {
                    size_t old_bytes = e.cap_elems * sizeof(float) * 2;
                    float* old_k = e.d_k;
                    float* old_v = e.d_v;
                    kv_cache.erase(it);
                    if (old_k) cudaFree(old_k);
                    if (old_v) cudaFree(old_v);
                    kv_cached_bytes = (kv_cached_bytes >= old_bytes) ? (kv_cached_bytes - old_bytes) : 0;
                } else {
                    float* new_k = nullptr;
                    float* new_v = nullptr;
                    if (cudaMalloc(&new_k, new_cap * sizeof(float)) != cudaSuccess ||
                        cudaMalloc(&new_v, new_cap * sizeof(float)) != cudaSuccess) {
                        if (new_k) cudaFree(new_k);
                        if (new_v) cudaFree(new_v);
                        return false;
                    }
                    if (prefix_valid && e.cached_len > 0) {
                        size_t copy_b = static_cast<size_t>(e.cached_len) * static_cast<size_t>(kv_stride) * sizeof(float);
                        cudaMemcpy(new_k, e.d_k, copy_b, cudaMemcpyDeviceToDevice);
                        cudaMemcpy(new_v, e.d_v, copy_b, cudaMemcpyDeviceToDevice);
                    } else {
                        e.cached_len = 0;
                    }
                    if (e.d_k) cudaFree(e.d_k);
                    if (e.d_v) cudaFree(e.d_v);
                    kv_cached_bytes += add_bytes;
                    e.d_k = new_k;
                    e.d_v = new_v;
                    e.cap_elems = new_cap;
                    int32_t start_tok = prefix_valid ? e.cached_len : 0;
                    if (seq_kv > start_tok) {
                        size_t off = static_cast<size_t>(start_tok) * static_cast<size_t>(kv_stride);
                        size_t delta_b = static_cast<size_t>(seq_kv - start_tok) * static_cast<size_t>(kv_stride) * sizeof(float);
                        cudaMemcpy(e.d_k + off, k_host + off, delta_b, cudaMemcpyHostToDevice);
                        cudaMemcpy(e.d_v + off, v_host + off, delta_b, cudaMemcpyHostToDevice);
                    }
                    e.v_host = v_host;
                    e.kv_stride = kv_stride;
                    e.cached_len = seq_kv;
                    e.k0 = cur_k0; e.k1 = cur_k1; e.v0 = cur_v0;
                    e.k_last = k_host[static_cast<size_t>(seq_kv - 1) * static_cast<size_t>(kv_stride)];
                    d_k_out = e.d_k;
                    d_v_out = e.d_v;
                    return true;
                }
            } else {
                int32_t start_tok = prefix_valid ? e.cached_len : 0;
                if (seq_kv > start_tok) {
                    size_t off = static_cast<size_t>(start_tok) * static_cast<size_t>(kv_stride);
                    size_t delta_b = static_cast<size_t>(seq_kv - start_tok) * static_cast<size_t>(kv_stride) * sizeof(float);
                    cudaMemcpy(e.d_k + off, k_host + off, delta_b, cudaMemcpyHostToDevice);
                    cudaMemcpy(e.d_v + off, v_host + off, delta_b, cudaMemcpyHostToDevice);
                }
                e.v_host = v_host;
                e.kv_stride = kv_stride;
                e.cached_len = seq_kv;
                e.k0 = cur_k0; e.k1 = cur_k1; e.v0 = cur_v0;
                e.k_last = k_host[static_cast<size_t>(seq_kv - 1) * static_cast<size_t>(kv_stride)];
                d_k_out = e.d_k;
                d_v_out = e.d_v;
                return true;
            }
        }

        size_t cap = 1024ULL * static_cast<size_t>(kv_stride);
        while (cap < needed_elems) cap *= 2;
        size_t need_bytes = cap * sizeof(float) * 2;
        evict_kv_until(need_bytes);
        if (kv_cached_bytes + need_bytes > kv_cache_budget()) return false;
        float* d_k = nullptr;
        float* d_v = nullptr;
        if (cudaMalloc(&d_k, cap * sizeof(float)) != cudaSuccess ||
            cudaMalloc(&d_v, cap * sizeof(float)) != cudaSuccess) {
            if (d_k) cudaFree(d_k);
            if (d_v) cudaFree(d_v);
            return false;
        }
        cudaMemcpy(d_k, k_host, needed_elems * sizeof(float), cudaMemcpyHostToDevice);
        cudaMemcpy(d_v, v_host, needed_elems * sizeof(float), cudaMemcpyHostToDevice);
        kv_cached_bytes += need_bytes;
        CachedKvLayer e;
        e.v_host = v_host;
        e.d_k = d_k;
        e.d_v = d_v;
        e.cap_elems = cap;
        e.cached_len = seq_kv;
        e.kv_stride = kv_stride;
        e.k0 = cur_k0; e.k1 = cur_k1; e.v0 = cur_v0;
        e.k_last = k_host[static_cast<size_t>(seq_kv - 1) * static_cast<size_t>(kv_stride)];
        e.last_use = tick;
        kv_cache[k_host] = e;
        d_k_out = d_k;
        d_v_out = d_v;
        return true;
    }

    size_t cache_budget() {
        if (max_cache_bytes == 0) {
            size_t free_b = 0, total_b = 0;
            if (cudaMemGetInfo(&free_b, &total_b) == cudaSuccess && total_b > 0) {
                max_cache_bytes = (total_b * 3) / 4;
            } else {
                max_cache_bytes = MAX_CACHE_BYTES;
            }
        }
        return max_cache_bytes;
    }

    uint8_t* get_or_cache_raw(const uint8_t* host_ptr, size_t bytes, int fallback_slot) {
        auto it = raw_weight_cache.find(host_ptr);
        if (it != raw_weight_cache.end() && it->second.bytes == bytes) {
            return it->second.d_ptr;
        }
        if (cached_bytes + bytes <= cache_budget()) {
            uint8_t* d_ptr = nullptr;
            if (cudaMalloc(&d_ptr, bytes) == cudaSuccess) {
                cudaMemcpy(d_ptr, host_ptr, bytes, cudaMemcpyHostToDevice);
                raw_weight_cache[host_ptr] = CachedRawWeight{d_ptr, bytes};
                cached_bytes += bytes;
                return d_ptr;
            }
        }
        uint8_t* d_tmp = get<uint8_t>(fallback_slot, bytes);
        if (!d_tmp) return nullptr;
        cudaMemcpy(d_tmp, host_ptr, bytes, cudaMemcpyHostToDevice);
        return d_tmp;
    }

    void init_cublas() {
        if (!cublas) {
            cublasCreate(&cublas);
            cublasSetMathMode(cublas, CUBLAS_TF32_TENSOR_OP_MATH);
        }
    }

    template <typename T>
    T* get(int slot, size_t count) {
        size_t bytes = count * sizeof(T);
        if (bytes == 0) bytes = 4;
        if (bytes > caps[slot]) {
            if (bufs[slot]) cudaFree(bufs[slot]);
            if (cudaMalloc(&bufs[slot], bytes) != cudaSuccess) {
                bufs[slot] = nullptr;
                caps[slot] = 0;
                return nullptr;
            }
            caps[slot] = bytes;
        }
        return static_cast<T*>(bufs[slot]);
    }
};

CudaWorkspace& cuda_ws() {
    static CudaWorkspace ws;
    return ws;
}

__global__ void rmsnorm_fwd_kernel(
    const float* x, const float* w, float* out, float* inv_rms,
    int rows, int dim, float eps
) {
    int r = blockIdx.x;
    if (r >= rows) return;
    const float* xr = x + r * dim;
    float* orow = out + r * dim;

    __shared__ float s_sum;
    if (threadIdx.x == 0) s_sum = 0.0f;
    __syncthreads();

    float local = 0.0f;
    for (int d = threadIdx.x; d < dim; d += blockDim.x) {
        local += xr[d] * xr[d];
    }
    atomicAdd(&s_sum, local);
    __syncthreads();

    float inv = rsqrtf(s_sum / static_cast<float>(dim) + eps);
    if (inv_rms && threadIdx.x == 0) inv_rms[r] = inv;

    for (int d = threadIdx.x; d < dim; d += blockDim.x) {
        orow[d] = xr[d] * inv * w[d];
    }
}

__device__ __forceinline__ float warp_sum_bcast(float val) {
    for (int offset = 16; offset > 0; offset >>= 1) val += __shfl_xor_sync(0xffffffffu, val, offset);
    return val;
}

__device__ __forceinline__ float warp_max_bcast(float val) {
    for (int offset = 16; offset > 0; offset >>= 1) val = fmaxf(val, __shfl_xor_sync(0xffffffffu, val, offset));
    return val;
}

// Block-wide reductions (blockDim.x must be a multiple of 32, <= 1024). All threads get the result.
__device__ __forceinline__ float block_sum(float v, float* sh) {
    int lane = threadIdx.x & 31, wid = threadIdx.x >> 5, nw = blockDim.x >> 5;
    v = warp_sum_bcast(v);
    if (lane == 0) sh[wid] = v;
    __syncthreads();
    float t = (lane < nw) ? sh[lane] : 0.0f;
    t = warp_sum_bcast(t);
    __syncthreads();
    return t;
}

__device__ __forceinline__ float block_max(float v, float* sh) {
    int lane = threadIdx.x & 31, wid = threadIdx.x >> 5, nw = blockDim.x >> 5;
    v = warp_max_bcast(v);
    if (lane == 0) sh[wid] = v;
    __syncthreads();
    float t = (lane < nw) ? sh[lane] : -INFINITY;
    t = warp_max_bcast(t);
    __syncthreads();
    return t;
}

// RMSNorm backward. Each block walks a strided subset of rows and accumulates dweight in shared
// memory (one owner thread per column), then flushes with a single atomicAdd per column per block.
// The previous version issued rows*dim global atomics onto the same `dim` addresses every step.
// Launch with launch_rmsnorm_bwd().
__global__ void rmsnorm_bwd_kernel(
    const float* dout, const float* x, const float* w, const float* inv_rms,
    float* dx, float* dweight, int rows, int dim
) {
    extern __shared__ float s_dw[];
    __shared__ float red[32];
    for (int d = threadIdx.x; d < dim; d += blockDim.x) s_dw[d] = 0.0f;
    __syncthreads();
    for (int r = blockIdx.x; r < rows; r += gridDim.x) {
        const float* xr = x + static_cast<size_t>(r) * dim;
        const float* dy = dout + static_cast<size_t>(r) * dim;
        float* dxr = dx + static_cast<size_t>(r) * dim;
        float inv = inv_rms[r];
        float local = 0.0f;
        for (int d = threadIdx.x; d < dim; d += blockDim.x) {
            float g = dy[d];
            float xv = xr[d];
            local += g * w[d] * xv;
            s_dw[d] += g * xv * inv;
        }
        float dot = block_sum(local, red);
        float coeff = dot * inv * inv * inv / static_cast<float>(dim);
        for (int d = threadIdx.x; d < dim; d += blockDim.x) {
            dxr[d] += dy[d] * w[d] * inv - xr[d] * coeff;
        }
    }
    __syncthreads();
    for (int d = threadIdx.x; d < dim; d += blockDim.x) atomicAdd(&dweight[d], s_dw[d]);
}

inline void launch_rmsnorm_bwd(
    const float* dout, const float* x, const float* w, const float* inv_rms,
    float* dx, float* dweight, int rows, int dim
) {
    int blocks = rows < 1024 ? rows : 1024;
    if (blocks <= 0) return;
    rmsnorm_bwd_kernel<<<blocks, 256, static_cast<size_t>(dim) * sizeof(float)>>>(dout, x, w, inv_rms, dx, dweight, rows, dim);
}

__global__ void rope_kernel(
    float* q, float* k, int total, int seq_len,
    int n_heads, int n_kv_heads, int head_dim, int pos_offset, float theta, int inverse,
    const float* __restrict__ inv_freq = nullptr
) {
    int idx = blockIdx.x;
    if (idx >= total) return;
    int s = idx % seq_len;
    float pos = static_cast<float>(pos_offset + s);
    int half = head_dim / 2;

    for (int h = threadIdx.y; h < n_heads; h += blockDim.y) {
        float* qh = q + (idx * n_heads + h) * head_dim;
        for (int i = threadIdx.x; i < half; i += blockDim.x) {
            float freq = inv_freq ? inv_freq[i] : (1.0f / powf(theta, static_cast<float>(2 * i) / static_cast<float>(head_dim)));
            float angle = pos * freq;
            float c = cosf(angle);
            float sn = sinf(angle);
            float x0 = qh[i];
            float x1 = qh[i + half];
            if (inverse) {
                qh[i] = x0 * c + x1 * sn;
                qh[i + half] = -x0 * sn + x1 * c;
            } else {
                qh[i] = x0 * c - x1 * sn;
                qh[i + half] = x0 * sn + x1 * c;
            }
        }
    }
    if (k) {
        for (int h = threadIdx.y; h < n_kv_heads; h += blockDim.y) {
            float* kh = k + (idx * n_kv_heads + h) * head_dim;
            for (int i = threadIdx.x; i < half; i += blockDim.x) {
                float freq = inv_freq ? inv_freq[i] : (1.0f / powf(theta, static_cast<float>(2 * i) / static_cast<float>(head_dim)));
                float angle = pos * freq;
                float c = cosf(angle);
                float sn = sinf(angle);
                float x0 = kh[i];
                float x1 = kh[i + half];
                if (inverse) {
                    kh[i] = x0 * c + x1 * sn;
                    kh[i + half] = -x0 * sn + x1 * c;
                } else {
                    kh[i] = x0 * c - x1 * sn;
                    kh[i + half] = x0 * sn + x1 * c;
                }
            }
        }
    }
}

__global__ void swiglu_fwd_kernel(const float* gate, const float* up, float* out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        float g = gate[i];
        float sig = 1.0f / (1.0f + expf(-g));
        out[i] = (g * sig) * up[i];
    }
}

__global__ void swiglu_bwd_kernel(
    const float* dout, const float* gate, const float* up,
    float* dgate, float* dup, int n
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        float g = gate[i];
        float u = up[i];
        float dy = dout[i];
        float sig = 1.0f / (1.0f + expf(-g));
        float silu = g * sig;
        float dsilu = sig * (1.0f + g * (1.0f - sig));
        dup[i] = dy * silu;
        dgate[i] = dy * u * dsilu;
    }
}

__device__ __forceinline__ float warp_sum_32(float val) {
    for (int offset = 16; offset > 0; offset >>= 1) {
        val += __shfl_down_sync(0xffffffffu, val, offset);
    }
    return __shfl_sync(0xffffffffu, val, 0);
}

__global__ void causal_gqa_fwd_kernel(
    const float* __restrict__ q, const float* __restrict__ k, const float* __restrict__ v,
    float* __restrict__ out, float* __restrict__ lse,
    int batch, int seq_q, int seq_kv, int n_heads, int n_kv_heads, int head_dim,
    int pos_offset, float scale,
    const int32_t* __restrict__ doc_ids = nullptr
) {
    int idx = blockIdx.x;
    int total_qh = batch * seq_q * n_heads;
    if (idx >= total_qh) return;
    int lane = threadIdx.x;

    int group_size = n_heads / n_kv_heads;
    int h = idx % n_heads;
    int tmp = idx / n_heads;
    int sq = tmp % seq_q;
    int b = tmp / seq_q;
    int kvh = h / group_size;

    int max_kv = min(seq_kv - 1, pos_offset + sq);
    const float* q_ptr = q + ((b * seq_q + sq) * n_heads + h) * head_dim;
    float* o_ptr = out + ((b * seq_q + sq) * n_heads + h) * head_dim;

    float q_reg[8];
    float acc[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        int d = lane + i * 32;
        q_reg[i] = (d < head_dim) ? q_ptr[d] : 0.0f;
        acc[i] = 0.0f;
    }

    float m = -1e30f;
    float l = 0.0f;
    const int32_t q_doc = doc_ids ? doc_ids[b * seq_q + sq] : 0;
    for (int skv = 0; skv <= max_kv; ++skv) {
        if (doc_ids && doc_ids[b * seq_kv + skv] != q_doc) continue;
        const float* k_ptr = k + ((b * seq_kv + skv) * n_kv_heads + kvh) * head_dim;
        const float* v_ptr = v + ((b * seq_kv + skv) * n_kv_heads + kvh) * head_dim;
        float partial = 0.0f;
        float v_reg[8];
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            int d = lane + i * 32;
            if (d < head_dim) {
                partial += q_reg[i] * k_ptr[d];
                v_reg[i] = v_ptr[d];
            } else {
                v_reg[i] = 0.0f;
            }
        }
        float score = warp_sum_32(partial) * scale;
        float new_m = fmaxf(m, score);
        float exp_old = expf(m - new_m);
        float exp_cur = expf(score - new_m);
        l = l * exp_old + exp_cur;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            acc[i] = acc[i] * exp_old + exp_cur * v_reg[i];
        }
        m = new_m;
    }

    float inv_l = (l > 0.0f) ? (1.0f / l) : 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        int d = lane + i * 32;
        if (d < head_dim) o_ptr[d] = acc[i] * inv_l;
    }
    if (lane == 0 && lse) {
        lse[(b * n_heads + h) * seq_q + sq] = m + logf(fmaxf(l, 1e-30f));
    }
}

// Split-K single-token decode attention: grid(n_heads, num_splits), block(32).
// Saturates all GPU SMs during long-context decode (seq_q == 1).
__global__ void causal_gqa_decode_splitk_kernel(
    const float* __restrict__ q,
    const float* __restrict__ k,
    const float* __restrict__ v,
    float* __restrict__ split_o,
    float* __restrict__ split_m,
    float* __restrict__ split_l,
    int seq_kv, int n_heads, int n_kv_heads, int head_dim,
    int num_splits, float scale
) {
    int h = blockIdx.x;
    int s = blockIdx.y;
    int lane = threadIdx.x;
    if (h >= n_heads || s >= num_splits) return;

    int group_size = n_heads / n_kv_heads;
    int kvh = h / group_size;
    int chunk = (seq_kv + num_splits - 1) / num_splits;
    int t0 = s * chunk;
    int t1 = min(seq_kv, t0 + chunk);

    const float* q_ptr = q + h * head_dim;
    float q_reg[8];
    float acc[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        int d = lane + i * 32;
        q_reg[i] = (d < head_dim) ? q_ptr[d] : 0.0f;
        acc[i] = 0.0f;
    }

    float m = -1e30f;
    float l = 0.0f;
    for (int skv = t0; skv < t1; ++skv) {
        const float* k_ptr = k + (static_cast<size_t>(skv) * n_kv_heads + kvh) * head_dim;
        const float* v_ptr = v + (static_cast<size_t>(skv) * n_kv_heads + kvh) * head_dim;
        float partial = 0.0f;
        float v_reg[8];
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            int d = lane + i * 32;
            if (d < head_dim) {
                partial += q_reg[i] * k_ptr[d];
                v_reg[i] = v_ptr[d];
            } else {
                v_reg[i] = 0.0f;
            }
        }
        float score = warp_sum_32(partial) * scale;
        float new_m = fmaxf(m, score);
        float exp_old = expf(m - new_m);
        float exp_cur = expf(score - new_m);
        l = l * exp_old + exp_cur;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            acc[i] = acc[i] * exp_old + exp_cur * v_reg[i];
        }
        m = new_m;
    }

    float* so = split_o + (static_cast<size_t>(h) * num_splits + s) * head_dim;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        int d = lane + i * 32;
        if (d < head_dim) so[d] = acc[i];
    }
    if (lane == 0) {
        split_m[h * num_splits + s] = m;
        split_l[h * num_splits + s] = l;
    }
}

__global__ void causal_gqa_decode_reduce_kernel(
    const float* __restrict__ split_o,
    const float* __restrict__ split_m,
    const float* __restrict__ split_l,
    float* __restrict__ out,
    int n_heads, int head_dim, int num_splits
) {
    int h = blockIdx.x;
    int lane = threadIdx.x;
    if (h >= n_heads) return;

    float g_m = -1e30f;
    for (int s = 0; s < num_splits; ++s) {
        float l_s = split_l[h * num_splits + s];
        if (l_s > 0.0f) {
            g_m = fmaxf(g_m, split_m[h * num_splits + s]);
        }
    }

    float acc[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) acc[i] = 0.0f;
    float g_l = 0.0f;

    for (int s = 0; s < num_splits; ++s) {
        float l_s = split_l[h * num_splits + s];
        if (l_s <= 0.0f) continue;
        float w = expf(split_m[h * num_splits + s] - g_m);
        g_l += l_s * w;
        const float* so = split_o + (static_cast<size_t>(h) * num_splits + s) * head_dim;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            int d = lane + i * 32;
            if (d < head_dim) acc[i] += so[d] * w;
        }
    }

    float inv_l = (g_l > 0.0f) ? (1.0f / g_l) : 0.0f;
    float* o_ptr = out + h * head_dim;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        int d = lane + i * 32;
        if (d < head_dim) o_ptr[d] = acc[i] * inv_l;
    }
}

// Transpose Q from [seq_q, n_heads, head_dim] -> head-major [n_heads, seq_q, head_dim]
// and initialize O_h = 0, row_m = -1e30, row_l = 0.
__global__ void flash_prep_q_kernel(
    const float* __restrict__ q,
    float* __restrict__ q_h,
    float* __restrict__ o_h,
    float* __restrict__ row_m,
    float* __restrict__ row_l,
    int seq_q, int n_heads, int head_dim
) {
    int total = seq_q * n_heads * head_dim;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < total) {
        int d = idx % head_dim;
        int tmp = idx / head_dim;
        int h = tmp % n_heads;
        int sq = tmp / n_heads;
        size_t dst = (static_cast<size_t>(h) * seq_q + sq) * head_dim + d;
        q_h[dst] = q[idx];
        o_h[dst] = 0.0f;
    }
    int n_rows = n_heads * seq_q;
    if (idx < n_rows) {
        row_m[idx] = -1e30f;
        row_l[idx] = 0.0f;
    }
}

// Gather KV tile [k0 .. k0+bkv, n_kv_heads, head_dim] -> head-major [n_kv_heads, bkv, head_dim].
__global__ void flash_gather_kv_tile_kernel(
    const float* __restrict__ k,
    const float* __restrict__ v,
    float* __restrict__ k_tile,
    float* __restrict__ v_tile,
    int k0, int bkv, int n_kv_heads, int head_dim
) {
    int total = bkv * n_kv_heads * head_dim;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    int d = idx % head_dim;
    int tmp = idx / head_dim;
    int kvh = tmp % n_kv_heads;
    int j = tmp / n_kv_heads;
    size_t src = (static_cast<size_t>(k0 + j) * n_kv_heads + kvh) * head_dim + d;
    size_t dst = (static_cast<size_t>(kvh) * bkv + j) * head_dim + d;
    k_tile[dst] = k[src];
    v_tile[dst] = v[src];
}

// Fused causal mask + online softmax on S[n_heads, seq_q, bkv] + rescale O_h[n_heads, seq_q, head_dim].
// 1 warp (32 threads) per (h, sq) row.
__global__ void flash_online_softmax_kernel(
    float* __restrict__ s_buf,
    float* __restrict__ o_h,
    float* __restrict__ row_m,
    float* __restrict__ row_l,
    int n_heads, int seq_q, int bkv, int head_dim, int pos_offset, int k0
) {
    int row = blockIdx.x;
    int n_rows = n_heads * seq_q;
    if (row >= n_rows) return;
    int lane = threadIdx.x;
    int sq = row % seq_q;

    int q_pos = pos_offset + sq;
    int valid = min(bkv, max(0, q_pos - k0 + 1));
    float* s_row = s_buf + static_cast<size_t>(row) * bkv;

    float blk_max = -1e30f;
    for (int j = lane; j < valid; j += 32) {
        blk_max = fmaxf(blk_max, s_row[j]);
    }
    blk_max = warp_max_bcast(blk_max);

    float old_m = row_m[row];
    float new_m = fmaxf(old_m, blk_max);
    float alpha = (valid > 0) ? expf(old_m - new_m) : 1.0f;

    float sum_p = 0.0f;
    for (int j = lane; j < bkv; j += 32) {
        if (j < valid) {
            float p = expf(s_row[j] - new_m);
            s_row[j] = p;
            sum_p += p;
        } else {
            s_row[j] = 0.0f;
        }
    }
    sum_p = warp_sum_bcast(sum_p);

    if (alpha != 1.0f) {
        float* o_row = o_h + static_cast<size_t>(row) * head_dim;
        for (int d = lane; d < head_dim; d += 32) {
            o_row[d] *= alpha;
        }
    }
    if (lane == 0 && valid > 0) {
        row_l[row] = row_l[row] * alpha + sum_p;
        row_m[row] = new_m;
    }
}

// Normalize O_h[n_heads, seq_q, head_dim] by 1/row_l and transpose back to out[seq_q, n_heads, head_dim].
__global__ void flash_finalize_out_kernel(
    const float* __restrict__ o_h,
    const float* __restrict__ row_m,
    const float* __restrict__ row_l,
    float* __restrict__ out,
    float* __restrict__ lse,
    int seq_q, int n_heads, int head_dim
) {
    int total = seq_q * n_heads * head_dim;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < total) {
        int d = idx % head_dim;
        int tmp = idx / head_dim;
        int h = tmp % n_heads;
        int sq = tmp / n_heads;
        int row = h * seq_q + sq;
        float l = row_l[row];
        float inv_l = (l > 0.0f) ? (1.0f / l) : 0.0f;
        out[idx] = o_h[static_cast<size_t>(row) * head_dim + d] * inv_l;
    }
    if (lse && idx < n_heads * seq_q) {
        lse[idx] = row_m[idx] + logf(fmaxf(row_l[idx], 1e-30f));
    }
}

__global__ void causal_gqa_bwd_dq_kernel(
    const float* __restrict__ q, const float* __restrict__ k, const float* __restrict__ v,
    const float* __restrict__ out, const float* __restrict__ lse, const float* __restrict__ dout,
    float* __restrict__ dq,
    int batch, int seq_q, int seq_kv, int n_heads, int n_kv_heads, int head_dim, int pos_offset, float scale,
    float* __restrict__ d_out_buf,
    const int32_t* __restrict__ doc_ids = nullptr
) {
    int idx = blockIdx.x;
    int total = batch * seq_q * n_heads;
    if (idx >= total) return;
    int lane = threadIdx.x;

    int group_size = n_heads / n_kv_heads;
    int h = idx % n_heads;
    int tmp = idx / n_heads;
    int sq = tmp % seq_q;
    int b = tmp / seq_q;
    int kvh = h / group_size;

    const float* o_ptr = out + ((b * seq_q + sq) * n_heads + h) * head_dim;
    const float* do_ptr = dout + ((b * seq_q + sq) * n_heads + h) * head_dim;
    const float* q_ptr = q + ((b * seq_q + sq) * n_heads + h) * head_dim;
    float* dq_ptr = dq + ((b * seq_q + sq) * n_heads + h) * head_dim;

    float q_reg[8], do_reg[8], dq_acc[8];
    float d_partial = 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        int d = lane + i * 32;
        if (d < head_dim) {
            q_reg[i] = q_ptr[d];
            do_reg[i] = do_ptr[d];
            d_partial += o_ptr[d] * do_reg[i];
        } else {
            q_reg[i] = 0.0f;
            do_reg[i] = 0.0f;
        }
        dq_acc[i] = 0.0f;
    }
    float D_i = warp_sum_32(d_partial);
    if (d_out_buf && lane == 0) d_out_buf[(b * n_heads + h) * seq_q + sq] = D_i;
    int max_kv = min(seq_kv - 1, pos_offset + sq);
    float lse_i = lse[(b * n_heads + h) * seq_q + sq];

    const int32_t q_doc = doc_ids ? doc_ids[b * seq_q + sq] : 0;
    for (int skv = 0; skv <= max_kv; ++skv) {
        if (doc_ids && doc_ids[b * seq_kv + skv] != q_doc) continue;
        const float* k_ptr = k + ((b * seq_kv + skv) * n_kv_heads + kvh) * head_dim;
        const float* v_ptr = v + ((b * seq_kv + skv) * n_kv_heads + kvh) * head_dim;
        float s_part = 0.0f;
        float dp_part = 0.0f;
        float k_reg[8];
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            int d = lane + i * 32;
            if (d < head_dim) {
                k_reg[i] = k_ptr[d];
                s_part += q_reg[i] * k_reg[i];
                dp_part += do_reg[i] * v_ptr[d];
            } else {
                k_reg[i] = 0.0f;
            }
        }
        float score = warp_sum_32(s_part) * scale;
        float dp = warp_sum_32(dp_part);
        float p = expf(score - lse_i);
        float ds = p * (dp - D_i) * scale;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            dq_acc[i] += ds * k_reg[i];
        }
    }

    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        int d = lane + i * 32;
        if (d < head_dim) dq_ptr[d] += dq_acc[i];
    }
}

__global__ void causal_gqa_bwd_dkv_kernel(
    const float* __restrict__ q, const float* __restrict__ k, const float* __restrict__ v,
    const float* __restrict__ out, const float* __restrict__ lse, const float* __restrict__ dout,
    float* __restrict__ dk, float* __restrict__ dv,
    int batch, int seq_q, int seq_kv, int n_heads, int n_kv_heads, int head_dim, int pos_offset, float scale,
    const float* __restrict__ d_in_buf,
    const int32_t* __restrict__ doc_ids = nullptr
) {
    int idx = blockIdx.x;
    int total = batch * seq_kv * n_kv_heads;
    if (idx >= total) return;
    int lane = threadIdx.x;

    int kvh = idx % n_kv_heads;
    int tmp = idx / n_kv_heads;
    int skv = tmp % seq_kv;
    int b = tmp / seq_kv;
    int group_size = n_heads / n_kv_heads;

    const float* k_ptr = k + ((b * seq_kv + skv) * n_kv_heads + kvh) * head_dim;
    const float* v_ptr = v + ((b * seq_kv + skv) * n_kv_heads + kvh) * head_dim;
    float* dk_ptr = dk + ((b * seq_kv + skv) * n_kv_heads + kvh) * head_dim;
    float* dv_ptr = dv + ((b * seq_kv + skv) * n_kv_heads + kvh) * head_dim;

    float k_reg[8], v_reg[8], dk_acc[8], dv_acc[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        int d = lane + i * 32;
        if (d < head_dim) {
            k_reg[i] = k_ptr[d];
            v_reg[i] = v_ptr[d];
        } else {
            k_reg[i] = 0.0f;
            v_reg[i] = 0.0f;
        }
        dk_acc[i] = 0.0f;
        dv_acc[i] = 0.0f;
    }

    int min_sq = max(0, skv - pos_offset);
    const int32_t k_doc = doc_ids ? doc_ids[b * seq_kv + skv] : 0;
    for (int g = 0; g < group_size; ++g) {
        int h = kvh * group_size + g;
        for (int sq = min_sq; sq < seq_q; ++sq) {
            if (doc_ids && doc_ids[b * seq_q + sq] != k_doc) continue;
            const float* do_ptr = dout + ((b * seq_q + sq) * n_heads + h) * head_dim;
            const float* q_ptr = q + ((b * seq_q + sq) * n_heads + h) * head_dim;
            float lse_i = lse[(b * n_heads + h) * seq_q + sq];

            float d_part = 0.0f, s_part = 0.0f, dp_part = 0.0f;
            float q_reg[8], do_reg[8];
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                int d = lane + i * 32;
                if (d < head_dim) {
                    float do_val = do_ptr[d];
                    float q_val = q_ptr[d];
                    do_reg[i] = do_val;
                    q_reg[i] = q_val;
                    if (!d_in_buf) d_part += out[((b * seq_q + sq) * n_heads + h) * head_dim + d] * do_val;
                    s_part += q_val * k_reg[i];
                    dp_part += do_val * v_reg[i];
                } else {
                    do_reg[i] = 0.0f;
                    q_reg[i] = 0.0f;
                }
            }
            // D_i = <o_i, do_i> is precomputed once per (row, head) by the dq kernel when available.
            float D_i = d_in_buf ? d_in_buf[(b * n_heads + h) * seq_q + sq] : warp_sum_32(d_part);
            float score = warp_sum_32(s_part) * scale;
            float dp = warp_sum_32(dp_part);
            float p = expf(score - lse_i);
            float ds = p * (dp - D_i) * scale;
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                dv_acc[i] += p * do_reg[i];
                dk_acc[i] += ds * q_reg[i];
            }
        }
    }

    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        int d = lane + i * 32;
        if (d < head_dim) {
            dk_ptr[d] += dk_acc[i];
            dv_ptr[d] += dv_acc[i];
        }
    }
}

// ---------------------------------------------------------------------------------------------
// Tiled causal GQA attention for training (seq_q == seq_kv, pos_offset == 0, head_dim <= 128).
//
// Each 256-thread block owns ATTN_QB = 8 consecutive queries (one warp each) of a single
// (batch, head). Keys/values are staged through shared memory in tiles of ATTN_KT = 32 and shared
// by all 8 warps; inside a tile each lane scores a different key (no per-key warp reductions),
// then the warp folds the tile into an online softmax. Compared with the warp-per-query kernels
// above (one 5-step shuffle reduction and two global loads per key per query), this cuts global
// K/V traffic 8x and shuffles ~30x. Shared-memory rows indexed by lane are padded to
// head_dim + 1 floats to avoid bank conflicts.
// ---------------------------------------------------------------------------------------------
constexpr int ATTN_QB = 8;
constexpr int ATTN_KT = 32;
constexpr int ATTN_MAX_HD = 128;

inline size_t attn_fwd_smem(int hd) {
    return sizeof(float) * (ATTN_QB * hd + ATTN_KT * (hd + 1) + ATTN_KT * hd + ATTN_QB * ATTN_KT);
}
inline size_t attn_dq_smem(int hd) {
    return sizeof(float) * (2 * ATTN_QB * hd + 2 * ATTN_KT * (hd + 1) + ATTN_QB * ATTN_KT);
}
inline size_t attn_dkv_smem(int hd) {
    return sizeof(float) * (2 * ATTN_QB * hd + 2 * ATTN_KT * (hd + 1) + 2 * ATTN_KT + 2 * ATTN_QB * ATTN_KT);
}

__global__ void attn_fwd_tiled_kernel(
    const float* __restrict__ q, const float* __restrict__ k, const float* __restrict__ v,
    float* __restrict__ out, float* __restrict__ lse,
    int batch, int seq, int n_heads, int n_kv_heads, int hd, float scale,
    const int32_t* __restrict__ doc_ids = nullptr
) {
    extern __shared__ float smem[];
    float* Qs = smem;                          // [QB][hd]       (pre-scaled)
    float* Ks = Qs + ATTN_QB * hd;             // [KT][hd + 1]
    float* Vs = Ks + ATTN_KT * (hd + 1);       // [KT][hd]
    float* Ps = Vs + ATTN_KT * hd;             // [QB][KT]

    int qblocks = (seq + ATTN_QB - 1) / ATTN_QB;
    int qb = blockIdx.x % qblocks;
    int tmp = blockIdx.x / qblocks;
    int h = tmp % n_heads;
    int b = tmp / n_heads;
    if (b >= batch) return;
    int kvh = h / (n_heads / n_kv_heads);
    int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    int sq = qb * ATTN_QB + warp;
    bool valid_q = sq < seq;
    const int32_t* doc_b = doc_ids ? (doc_ids + static_cast<size_t>(b) * seq) : nullptr;
    const int32_t q_doc = (doc_b && valid_q) ? doc_b[sq] : -1;

    for (int idx = threadIdx.x; idx < ATTN_QB * hd; idx += blockDim.x) {
        int w = idx / hd, d = idx % hd, s_ = qb * ATTN_QB + w;
        Qs[idx] = (s_ < seq) ? q[(static_cast<size_t>(b * seq + s_) * n_heads + h) * hd + d] * scale : 0.0f;
    }
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float m = -INFINITY, l = 0.0f;
    int q_last = min(seq - 1, qb * ATTN_QB + ATTN_QB - 1);

    for (int k0 = 0; k0 <= q_last; k0 += ATTN_KT) {
        __syncthreads();
        for (int idx = threadIdx.x; idx < ATTN_KT * hd; idx += blockDim.x) {
            int j = idx / hd, d = idx % hd, sk = k0 + j;
            float kk = 0.0f, vv = 0.0f;
            if (sk < seq) {
                size_t off = (static_cast<size_t>(b * seq + sk) * n_kv_heads + kvh) * hd + d;
                kk = k[off];
                vv = v[off];
            }
            Ks[j * (hd + 1) + d] = kk;
            Vs[j * hd + d] = vv;
        }
        __syncthreads();
        if (valid_q && k0 <= sq) {
            int sk = k0 + lane;
            bool unmasked = (sk <= sq) && (!doc_b || (sk < seq && doc_b[sk] == q_doc));
            float s = -INFINITY;
            if (unmasked) {
                float dot = 0.0f;
                const float* qrow = Qs + warp * hd;
                const float* krow = Ks + lane * (hd + 1);
                for (int d = 0; d < hd; ++d) dot += qrow[d] * krow[d];
                s = dot;
            }
            float new_m = fmaxf(m, warp_max_bcast(s));
            bool fin = (new_m > -INFINITY);
            float p = (unmasked && fin) ? expf(s - new_m) : 0.0f;
            float corr = fin ? expf(m - new_m) : 1.0f;
            l = l * corr + warp_sum_bcast(p);
            Ps[warp * ATTN_KT + lane] = p;
            __syncwarp();
            int jmax = min(ATTN_KT, sq - k0 + 1);
            #pragma unroll
            for (int i = 0; i < 4; ++i) acc[i] *= corr;
            for (int jj = 0; jj < jmax; ++jj) {
                float pj = Ps[warp * ATTN_KT + jj];
                const float* vrow = Vs + jj * hd;
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    int d = lane + 32 * i;
                    if (d < hd) acc[i] += pj * vrow[d];
                }
            }
            m = new_m;
            __syncwarp();
        }
    }
    if (valid_q) {
        float inv_l = 1.0f / l;
        float* orow = out + (static_cast<size_t>(b * seq + sq) * n_heads + h) * hd;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            int d = lane + 32 * i;
            if (d < hd) orow[d] = acc[i] * inv_l;
        }
        if (lane == 0) lse[(b * n_heads + h) * seq + sq] = m + logf(l);
    }
}

// dQ (and D_i = <o_i, do_i>, written to d_buf for the dK/dV kernel). Same block layout as forward.
__global__ void attn_bwd_dq_tiled_kernel(
    const float* __restrict__ q, const float* __restrict__ k, const float* __restrict__ v,
    const float* __restrict__ out, const float* __restrict__ lse, const float* __restrict__ dout,
    float* __restrict__ dq, float* __restrict__ d_buf,
    int batch, int seq, int n_heads, int n_kv_heads, int hd, float scale,
    const int32_t* __restrict__ doc_ids = nullptr
) {
    extern __shared__ float smem[];
    float* Qs = smem;                          // [QB][hd]
    float* DOs = Qs + ATTN_QB * hd;            // [QB][hd]
    float* Ks = DOs + ATTN_QB * hd;            // [KT][hd + 1]
    float* Vs = Ks + ATTN_KT * (hd + 1);       // [KT][hd + 1]
    float* Ps = Vs + ATTN_KT * (hd + 1);       // [QB][KT]  (holds dS)

    int qblocks = (seq + ATTN_QB - 1) / ATTN_QB;
    int qb = blockIdx.x % qblocks;
    int tmp = blockIdx.x / qblocks;
    int h = tmp % n_heads;
    int b = tmp / n_heads;
    if (b >= batch) return;
    int kvh = h / (n_heads / n_kv_heads);
    int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    int sq = qb * ATTN_QB + warp;
    bool valid_q = sq < seq;
    const int32_t* doc_b = doc_ids ? (doc_ids + static_cast<size_t>(b) * seq) : nullptr;
    const int32_t q_doc = (doc_b && valid_q) ? doc_b[sq] : -1;

    for (int idx = threadIdx.x; idx < ATTN_QB * hd; idx += blockDim.x) {
        int w = idx / hd, d = idx % hd, s_ = qb * ATTN_QB + w;
        size_t off = (static_cast<size_t>(b * seq + s_) * n_heads + h) * hd + d;
        Qs[idx] = (s_ < seq) ? q[off] : 0.0f;
        DOs[idx] = (s_ < seq) ? dout[off] : 0.0f;
    }
    float D_i = 0.0f, lse_i = 0.0f;
    if (valid_q) {
        const float* orow = out + (static_cast<size_t>(b * seq + sq) * n_heads + h) * hd;
        const float* dorow = dout + (static_cast<size_t>(b * seq + sq) * n_heads + h) * hd;
        float part = 0.0f;
        for (int d = lane; d < hd; d += 32) part += orow[d] * dorow[d];
        D_i = warp_sum_bcast(part);
        lse_i = lse[(b * n_heads + h) * seq + sq];
        if (lane == 0 && d_buf) d_buf[(b * n_heads + h) * seq + sq] = D_i;
    }
    float dq_acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    int q_last = min(seq - 1, qb * ATTN_QB + ATTN_QB - 1);

    for (int k0 = 0; k0 <= q_last; k0 += ATTN_KT) {
        __syncthreads();
        for (int idx = threadIdx.x; idx < ATTN_KT * hd; idx += blockDim.x) {
            int j = idx / hd, d = idx % hd, sk = k0 + j;
            float kk = 0.0f, vv = 0.0f;
            if (sk < seq) {
                size_t off = (static_cast<size_t>(b * seq + sk) * n_kv_heads + kvh) * hd + d;
                kk = k[off];
                vv = v[off];
            }
            Ks[j * (hd + 1) + d] = kk;
            Vs[j * (hd + 1) + d] = vv;
        }
        __syncthreads();
        if (valid_q && k0 <= sq) {
            int sk = k0 + lane;
            float ds = 0.0f;
            if (sk <= sq && (!doc_b || (sk < seq && doc_b[sk] == q_doc))) {
                const float* qrow = Qs + warp * hd;
                const float* dorow = DOs + warp * hd;
                const float* krow = Ks + lane * (hd + 1);
                const float* vrow = Vs + lane * (hd + 1);
                float s = 0.0f, dp = 0.0f;
                for (int d = 0; d < hd; ++d) {
                    s += qrow[d] * krow[d];
                    dp += dorow[d] * vrow[d];
                }
                float p = expf(s * scale - lse_i);
                ds = p * (dp - D_i) * scale;
            }
            Ps[warp * ATTN_KT + lane] = ds;
            __syncwarp();
            int jmax = min(ATTN_KT, sq - k0 + 1);
            for (int jj = 0; jj < jmax; ++jj) {
                float dsj = Ps[warp * ATTN_KT + jj];
                const float* krow = Ks + jj * (hd + 1);
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    int d = lane + 32 * i;
                    if (d < hd) dq_acc[i] += dsj * krow[d];
                }
            }
            __syncwarp();
        }
    }
    if (valid_q) {
        float* dqrow = dq + (static_cast<size_t>(b * seq + sq) * n_heads + h) * hd;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            int d = lane + 32 * i;
            if (d < hd) dqrow[d] += dq_acc[i];
        }
    }
}

// dK / dV. Each block owns ATTN_QB = 8 consecutive keys (one warp each) of one (batch, kv head)
// and streams tiles of 32 queries (for every query head sharing this kv head) through shared
// memory; lane j handles query q0 + j. Requires d_buf from attn_bwd_dq_tiled_kernel.
__global__ void attn_bwd_dkv_tiled_kernel(
    const float* __restrict__ q, const float* __restrict__ k, const float* __restrict__ v,
    const float* __restrict__ lse, const float* __restrict__ dout, const float* __restrict__ d_buf,
    float* __restrict__ dk, float* __restrict__ dv,
    int batch, int seq, int n_heads, int n_kv_heads, int hd, float scale,
    const int32_t* __restrict__ doc_ids = nullptr
) {
    extern __shared__ float smem[];
    float* Kb = smem;                          // [QB][hd]
    float* Vb = Kb + ATTN_QB * hd;             // [QB][hd]
    float* Qs = Vb + ATTN_QB * hd;             // [KT][hd + 1]
    float* DOs = Qs + ATTN_KT * (hd + 1);      // [KT][hd + 1]
    float* Ls = DOs + ATTN_KT * (hd + 1);      // [KT]
    float* Ds = Ls + ATTN_KT;                  // [KT]
    float* Pp = Ds + ATTN_KT;                  // [QB][KT]
    float* Pd = Pp + ATTN_QB * ATTN_KT;        // [QB][KT]

    int kblocks = (seq + ATTN_QB - 1) / ATTN_QB;
    int kb = blockIdx.x % kblocks;
    int tmp = blockIdx.x / kblocks;
    int kvh = tmp % n_kv_heads;
    int b = tmp / n_kv_heads;
    if (b >= batch) return;
    int group = n_heads / n_kv_heads;
    int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    int sk = kb * ATTN_QB + warp;
    bool valid_k = sk < seq;
    int k_first = kb * ATTN_QB;
    const int32_t* doc_b = doc_ids ? (doc_ids + static_cast<size_t>(b) * seq) : nullptr;
    const int32_t k_doc = (doc_b && valid_k) ? doc_b[sk] : -1;

    for (int idx = threadIdx.x; idx < ATTN_QB * hd; idx += blockDim.x) {
        int w = idx / hd, d = idx % hd, s_ = k_first + w;
        size_t off = (static_cast<size_t>(b * seq + s_) * n_kv_heads + kvh) * hd + d;
        Kb[idx] = (s_ < seq) ? k[off] : 0.0f;
        Vb[idx] = (s_ < seq) ? v[off] : 0.0f;
    }
    float dk_acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float dv_acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    for (int g = 0; g < group; ++g) {
        int h = kvh * group + g;
        for (int q0 = k_first; q0 < seq; q0 += ATTN_KT) {
            __syncthreads();
            for (int idx = threadIdx.x; idx < ATTN_KT * hd; idx += blockDim.x) {
                int j = idx / hd, d = idx % hd, s_ = q0 + j;
                float qq = 0.0f, dd = 0.0f;
                if (s_ < seq) {
                    size_t off = (static_cast<size_t>(b * seq + s_) * n_heads + h) * hd + d;
                    qq = q[off];
                    dd = dout[off];
                }
                Qs[j * (hd + 1) + d] = qq;
                DOs[j * (hd + 1) + d] = dd;
            }
            for (int j = threadIdx.x; j < ATTN_KT; j += blockDim.x) {
                int s_ = q0 + j;
                Ls[j] = (s_ < seq) ? lse[(b * n_heads + h) * seq + s_] : 0.0f;
                Ds[j] = (s_ < seq) ? d_buf[(b * n_heads + h) * seq + s_] : 0.0f;
            }
            __syncthreads();
            if (valid_k) {
                int sq = q0 + lane;
                float p = 0.0f, ds = 0.0f;
                if (sq < seq && sq >= sk && (!doc_b || doc_b[sq] == k_doc)) {
                    const float* krow = Kb + warp * hd;
                    const float* vrow = Vb + warp * hd;
                    const float* qrow = Qs + lane * (hd + 1);
                    const float* dorow = DOs + lane * (hd + 1);
                    float s = 0.0f, dp = 0.0f;
                    for (int d = 0; d < hd; ++d) {
                        s += qrow[d] * krow[d];
                        dp += dorow[d] * vrow[d];
                    }
                    p = expf(s * scale - Ls[lane]);
                    ds = p * (dp - Ds[lane]) * scale;
                }
                Pp[warp * ATTN_KT + lane] = p;
                Pd[warp * ATTN_KT + lane] = ds;
                __syncwarp();
                for (int jj = 0; jj < ATTN_KT; ++jj) {
                    float pj = Pp[warp * ATTN_KT + jj];
                    float dsj = Pd[warp * ATTN_KT + jj];
                    const float* qrow = Qs + jj * (hd + 1);
                    const float* dorow = DOs + jj * (hd + 1);
                    #pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        int d = lane + 32 * i;
                        if (d < hd) {
                            dv_acc[i] += pj * dorow[d];
                            dk_acc[i] += dsj * qrow[d];
                        }
                    }
                }
                __syncwarp();
            }
        }
    }
    if (valid_k) {
        size_t off = (static_cast<size_t>(b * seq + sk) * n_kv_heads + kvh) * hd;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            int d = lane + 32 * i;
            if (d < hd) {
                dk[off + d] += dk_acc[i];
                dv[off + d] += dv_acc[i];
            }
        }
    }
}

// Tensor-core (mma.sync BF16) flash-attention forward/backward; default training path on sm_80+.
#include "helium_attn_mma.cuh"

// Cross-entropy forward(+backward). One 256-thread block per row with coalesced vocab reads and
// block-wide max/sum reductions (the previous version used one thread per row looping serially
// over the whole vocabulary three times with fully uncoalesced loads). Launch <<<rows, 256>>>.
__global__ void cross_entropy_kernel(
    const float* logits, const int32_t* targets, float* dlogits, float* row_losses,
    int rows, int vocab_size, int ignore_index, float inv_valid, float z_loss_weight = 0.0f
) {
    __shared__ float red[32];
    int r = blockIdx.x;
    if (r >= rows) return;
    int t = targets[r];
    const float* row = logits + static_cast<size_t>(r) * vocab_size;
    float* drow = dlogits ? (dlogits + static_cast<size_t>(r) * vocab_size) : nullptr;
    if (t == ignore_index || t < 0 || t >= vocab_size) {
        if (threadIdx.x == 0) row_losses[r] = 0.0f;
        if (drow) {
            for (int v = threadIdx.x; v < vocab_size; v += blockDim.x) drow[v] = 0.0f;
        }
        return;
    }
    float m = -INFINITY;
    for (int v = threadIdx.x; v < vocab_size; v += blockDim.x) m = fmaxf(m, row[v]);
    m = block_max(m, red);
    float se = 0.0f;
    for (int v = threadIdx.x; v < vocab_size; v += blockDim.x) se += expf(row[v] - m);
    se = block_sum(se, red);
    float lse = m + logf(se);
    if (threadIdx.x == 0) row_losses[r] = (lse - row[t]) + z_loss_weight * lse * lse;
    __syncthreads();
    if (drow) {
        const float z_scale = 2.0f * z_loss_weight * lse;
        for (int v = threadIdx.x; v < vocab_size; v += blockDim.x) {
            float p = expf(row[v] - lse);
            drow[v] = ((1.0f + z_scale) * p - (v == t ? 1.0f : 0.0f)) * inv_valid;
        }
    }
}

__global__ void adamw_kernel(
    float* param, const float* grad, float* m, float* v,
    int n, float lr, float b1, float b2, float eps, float wd,
    float bc1, float bc2, float grad_scale
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        float g = grad[i] * grad_scale;
        float mi = b1 * m[i] + (1.0f - b1) * g;
        float vi = b2 * v[i] + (1.0f - b2) * g * g;
        m[i] = mi;
        v[i] = vi;
        float m_hat = mi / bc1;
        float v_hat = vi / bc2;
        float p = param[i];
        p -= lr * (m_hat / (sqrtf(v_hat) + eps) + wd * p);
        param[i] = p;
    }
}

__device__ __forceinline__ float load_f16_le(const uint8_t* p) {
    uint32_t bits = static_cast<uint32_t>(p[0]) | (static_cast<uint32_t>(p[1]) << 8);
    uint32_t sign = (bits & 0x8000u) << 16;
    uint32_t exp = (bits >> 10) & 0x1Fu;
    uint32_t mant = bits & 0x03FFu;
    if (exp == 0u) {
        if (mant == 0u) return __uint_as_float(sign);
        float v = static_cast<float>(mant) * (1.0f / 16777216.0f);
        return sign ? -v : v;
    }
    if (exp == 31u) {
        return __uint_as_float(sign | 0x7F800000u | (mant << 13));
    }
    return __uint_as_float(sign | ((exp + 112u) << 23) | (mant << 13));
}

// Native GGUF Q4_K (256-elem super-blocks, 144 bytes/block) warp-per-row GEMV/small-batch GEMM.
// Block dim: (32, 4), grid dim: ((out_dim + 3) / 4, m).
__global__ void q4k_matvec_kernel(
    const uint8_t* __restrict__ blocks,
    const float* __restrict__ x,
    float* __restrict__ y,
    int32_t m,
    int32_t out_dim,
    int32_t in_dim,
    int32_t blocks_per_row
) {
    int32_t n = static_cast<int32_t>(blockIdx.x) * 4 + static_cast<int32_t>(threadIdx.y);
    int32_t mi = static_cast<int32_t>(blockIdx.y);
    int32_t lane = static_cast<int32_t>(threadIdx.x); // 0..31
    if (mi >= m || n >= out_dim) return;

    const float* x_row = x + static_cast<size_t>(mi) * static_cast<size_t>(in_dim);
    size_t b_row_sb = static_cast<size_t>(n) * static_cast<size_t>(blocks_per_row);
    float acc = 0.0f;

    for (int32_t sb = 0; sb < blocks_per_row; ++sb) {
        const uint8_t* blk = blocks + (b_row_sb + static_cast<size_t>(sb)) * 144ULL;
        float d = load_f16_le(blk);
        float dmin = load_f16_le(blk + 2);
        const uint8_t* sc = blk + 4;
        const uint8_t* qs = blk + 16;
        const float* x_sb = x_row + static_cast<size_t>(sb) * 256ULL;

        #pragma unroll
        for (int32_t g = 0; g < 4; ++g) {
            int32_t j0 = 2 * g;
            int32_t j1 = j0 + 1;
            uint8_t sc0, m0, sc1, m1;
            if (j0 < 4) {
                sc0 = sc[j0] & 63u;
                m0  = sc[j0 + 4] & 63u;
                sc1 = sc[j1] & 63u;
                m1  = sc[j1 + 4] & 63u;
            } else {
                sc0 = (sc[j0 + 4] & 0x0Fu) | ((sc[j0 - 4] >> 6) << 4);
                m0  = (sc[j0 + 4] >> 4)    | ((sc[j0] >> 6) << 4);
                sc1 = (sc[j1 + 4] & 0x0Fu) | ((sc[j1 - 4] >> 6) << 4);
                m1  = (sc[j1 + 4] >> 4)    | ((sc[j1] >> 6) << 4);
            }
            float d1 = d * static_cast<float>(sc0);
            float min1 = dmin * static_cast<float>(m0);
            float d2 = d * static_cast<float>(sc1);
            float min2 = dmin * static_cast<float>(m1);

            uint8_t qbyte = qs[g * 32 + lane];
            int32_t x_off = g * 64 + lane;
            acc += x_sb[x_off] * (d1 * static_cast<float>(qbyte & 0x0Fu) - min1);
            acc += x_sb[x_off + 32] * (d2 * static_cast<float>(qbyte >> 4) - min2);
        }
    }

    acc = warp_sum_bcast(acc);
    if (lane == 0) {
        y[static_cast<size_t>(mi) * static_cast<size_t>(out_dim) + static_cast<size_t>(n)] = acc;
    }
}

// Dequantize [tn, in_dim] Q4_K rows directly in VRAM into row-major FP32 w_tile[tn, in_dim].
// 1 warp (32 threads) per 256-element super-block.
__global__ void q4k_dequant_rows_kernel(
    const uint8_t* __restrict__ blocks,
    float* __restrict__ w_tile,
    int32_t row_start,
    int32_t tn,
    int32_t blocks_per_row
) {
    int32_t sb_idx = static_cast<int32_t>(blockIdx.x);
    int32_t lane = static_cast<int32_t>(threadIdx.x); // 0..31
    int32_t total_sb = tn * blocks_per_row;
    if (sb_idx >= total_sb) return;

    int32_t r = sb_idx / blocks_per_row;
    int32_t sb = sb_idx % blocks_per_row;
    size_t src_sb = (static_cast<size_t>(row_start + r) * static_cast<size_t>(blocks_per_row) + static_cast<size_t>(sb));
    const uint8_t* blk = blocks + src_sb * 144ULL;
    float* dst = w_tile + (static_cast<size_t>(r) * static_cast<size_t>(blocks_per_row) + static_cast<size_t>(sb)) * 256ULL;

    float d = load_f16_le(blk);
    float dmin = load_f16_le(blk + 2);
    const uint8_t* sc = blk + 4;
    const uint8_t* qs = blk + 16;

    #pragma unroll
    for (int32_t g = 0; g < 4; ++g) {
        int32_t j0 = 2 * g;
        int32_t j1 = j0 + 1;
        uint8_t sc0, m0, sc1, m1;
        if (j0 < 4) {
            sc0 = sc[j0] & 63u;
            m0  = sc[j0 + 4] & 63u;
            sc1 = sc[j1] & 63u;
            m1  = sc[j1 + 4] & 63u;
        } else {
            sc0 = (sc[j0 + 4] & 0x0Fu) | ((sc[j0 - 4] >> 6) << 4);
            m0  = (sc[j0 + 4] >> 4)    | ((sc[j0] >> 6) << 4);
            sc1 = (sc[j1 + 4] & 0x0Fu) | ((sc[j1 - 4] >> 6) << 4);
            m1  = (sc[j1 + 4] >> 4)    | ((sc[j1] >> 6) << 4);
        }
        float d1 = d * static_cast<float>(sc0);
        float min1 = dmin * static_cast<float>(m0);
        float d2 = d * static_cast<float>(sc1);
        float min2 = dmin * static_cast<float>(m1);

        uint8_t qbyte = qs[g * 32 + lane];
        int32_t off = g * 64 + lane;
        dst[off]      = d1 * static_cast<float>(qbyte & 0x0Fu) - min1;
        dst[off + 32] = d2 * static_cast<float>(qbyte >> 4) - min2;
    }
}

// Native GGUF Q6_K (256-elem super-blocks, 210 bytes/block) warp-per-row GEMV/small-batch GEMM.
__global__ void q6k_matvec_kernel(
    const uint8_t* __restrict__ blocks,
    const float* __restrict__ x,
    float* __restrict__ y,
    int32_t m,
    int32_t out_dim,
    int32_t in_dim,
    int32_t blocks_per_row
) {
    int32_t n = static_cast<int32_t>(blockIdx.x) * 4 + static_cast<int32_t>(threadIdx.y);
    int32_t mi = static_cast<int32_t>(blockIdx.y);
    int32_t lane = static_cast<int32_t>(threadIdx.x); // 0..31
    if (mi >= m || n >= out_dim) return;

    const float* x_row = x + static_cast<size_t>(mi) * static_cast<size_t>(in_dim);
    size_t b_row_sb = static_cast<size_t>(n) * static_cast<size_t>(blocks_per_row);
    int32_t is = lane >> 4; // 0 for 0..15, 1 for 16..31
    float acc = 0.0f;

    for (int32_t sb = 0; sb < blocks_per_row; ++sb) {
        const uint8_t* blk = blocks + (b_row_sb + static_cast<size_t>(sb)) * 210ULL;
        float d = load_f16_le(blk + 208);
        const float* x_sb = x_row + static_cast<size_t>(sb) * 256ULL;
        float sb_acc = 0.0f;

        #pragma unroll
        for (int32_t half_idx = 0; half_idx < 2; ++half_idx) {
            const uint8_t* ql = blk + half_idx * 64;
            const uint8_t* qh = blk + 128 + half_idx * 32;
            int32_t sc_off = 192 + half_idx * 8;
            const float* x_h = x_sb + half_idx * 128;

            uint8_t ql0 = ql[lane];
            uint8_t ql1 = ql[lane + 32];
            uint8_t qhv = qh[lane];

            int32_t q1 = static_cast<int32_t>((ql0 & 0x0Fu) | ((qhv & 3u) << 4)) - 32;
            int32_t q2 = static_cast<int32_t>((ql1 & 0x0Fu) | (((qhv >> 2) & 3u) << 4)) - 32;
            int32_t q3 = static_cast<int32_t>((ql0 >> 4)    | (((qhv >> 4) & 3u) << 4)) - 32;
            int32_t q4 = static_cast<int32_t>((ql1 >> 4)    | (((qhv >> 6) & 3u) << 4)) - 32;

            float s1 = static_cast<float>(static_cast<int8_t>(blk[sc_off + is]));
            float s2 = static_cast<float>(static_cast<int8_t>(blk[sc_off + is + 2]));
            float s3 = static_cast<float>(static_cast<int8_t>(blk[sc_off + is + 4]));
            float s4 = static_cast<float>(static_cast<int8_t>(blk[sc_off + is + 6]));

            sb_acc += x_h[lane]      * (s1 * static_cast<float>(q1));
            sb_acc += x_h[lane + 32] * (s2 * static_cast<float>(q2));
            sb_acc += x_h[lane + 64] * (s3 * static_cast<float>(q3));
            sb_acc += x_h[lane + 96] * (s4 * static_cast<float>(q4));
        }
        acc += d * sb_acc;
    }

    acc = warp_sum_bcast(acc);
    if (lane == 0) {
        y[static_cast<size_t>(mi) * static_cast<size_t>(out_dim) + static_cast<size_t>(n)] = acc;
    }
}

// Dequantize [tn, in_dim] Q6_K rows directly in VRAM into row-major FP32 w_tile[tn, in_dim].
__global__ void q6k_dequant_rows_kernel(
    const uint8_t* __restrict__ blocks,
    float* __restrict__ w_tile,
    int32_t row_start,
    int32_t tn,
    int32_t blocks_per_row
) {
    int32_t sb_idx = static_cast<int32_t>(blockIdx.x);
    int32_t lane = static_cast<int32_t>(threadIdx.x); // 0..31
    int32_t total_sb = tn * blocks_per_row;
    if (sb_idx >= total_sb) return;

    int32_t r = sb_idx / blocks_per_row;
    int32_t sb = sb_idx % blocks_per_row;
    size_t src_sb = (static_cast<size_t>(row_start + r) * static_cast<size_t>(blocks_per_row) + static_cast<size_t>(sb));
    const uint8_t* blk = blocks + src_sb * 210ULL;
    float* dst = w_tile + (static_cast<size_t>(r) * static_cast<size_t>(blocks_per_row) + static_cast<size_t>(sb)) * 256ULL;

    float d = load_f16_le(blk + 208);
    int32_t is = lane >> 4;

    #pragma unroll
    for (int32_t half_idx = 0; half_idx < 2; ++half_idx) {
        const uint8_t* ql = blk + half_idx * 64;
        const uint8_t* qh = blk + 128 + half_idx * 32;
        int32_t sc_off = 192 + half_idx * 8;
        float* dst_h = dst + half_idx * 128;

        uint8_t ql0 = ql[lane];
        uint8_t ql1 = ql[lane + 32];
        uint8_t qhv = qh[lane];

        int32_t q1 = static_cast<int32_t>((ql0 & 0x0Fu) | ((qhv & 3u) << 4)) - 32;
        int32_t q2 = static_cast<int32_t>((ql1 & 0x0Fu) | (((qhv >> 2) & 3u) << 4)) - 32;
        int32_t q3 = static_cast<int32_t>((ql0 >> 4)    | (((qhv >> 4) & 3u) << 4)) - 32;
        int32_t q4 = static_cast<int32_t>((ql1 >> 4)    | (((qhv >> 6) & 3u) << 4)) - 32;

        float s1 = d * static_cast<float>(static_cast<int8_t>(blk[sc_off + is]));
        float s2 = d * static_cast<float>(static_cast<int8_t>(blk[sc_off + is + 2]));
        float s3 = d * static_cast<float>(static_cast<int8_t>(blk[sc_off + is + 4]));
        float s4 = d * static_cast<float>(static_cast<int8_t>(blk[sc_off + is + 6]));

        dst_h[lane]      = s1 * static_cast<float>(q1);
        dst_h[lane + 32] = s2 * static_cast<float>(q2);
        dst_h[lane + 64] = s3 * static_cast<float>(q3);
        dst_h[lane + 96] = s4 * static_cast<float>(q4);
    }
}

} // namespace

extern "C" {

int32_t hsf_cuda_available(void) {
    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess) return 0;
    return count > 0 ? count : 0;
}

void hsf_cuda_invalidate_weights(void) {
    auto& ws = cuda_ws();
    std::lock_guard<std::mutex> lk(ws.mu);
    for (auto& kv : ws.weight_cache) {
        kv.second.dirty = true;
    }
}

int32_t hsf_cuda_sgemm(
    int32_t trans_a, int32_t trans_b,
    int32_t M, int32_t N, int32_t K,
    float alpha, const float* A, const float* B,
    float beta, float* C
) {
    if (M <= 0 || N <= 0 || K <= 0) return 0;
    auto& ws = cuda_ws();
    std::lock_guard<std::mutex> lk(ws.mu);
    ws.init_cublas();

    size_t nA = static_cast<size_t>(M) * K;
    size_t nB = static_cast<size_t>(K) * N;
    size_t nC = static_cast<size_t>(M) * N;
    float* dA = ws.get<float>(0, nA);
    float* dC = ws.get<float>(2, nC);
    if (!dA || !dC) return 0;

    float* dB = nullptr;
    // Cache read-only weight matrix B in VRAM across forward/backward until hsf_cuda_invalidate_weights()
    auto it = ws.weight_cache.find(B);
    if (it != ws.weight_cache.end() && it->second.count == nB) {
        dB = it->second.d_ptr;
        if (it->second.dirty) {
            cudaMemcpy(dB, B, nB * sizeof(float), cudaMemcpyHostToDevice);
            it->second.dirty = false;
        }
    } else if (ws.cached_bytes + nB * sizeof(float) <= CudaWorkspace::MAX_CACHE_BYTES && nB >= 65536) {
        if (cudaMalloc(&dB, nB * sizeof(float)) == cudaSuccess) {
            cudaMemcpy(dB, B, nB * sizeof(float), cudaMemcpyHostToDevice);
            ws.weight_cache[B] = CachedWeight{dB, nB, false};
            ws.cached_bytes += nB * sizeof(float);
        } else {
            dB = nullptr;
        }
    }
    if (!dB) {
        dB = ws.get<float>(1, nB);
        if (!dB) return 0;
        cudaMemcpy(dB, B, nB * sizeof(float), cudaMemcpyHostToDevice);
    }

    cudaMemcpy(dA, A, nA * sizeof(float), cudaMemcpyHostToDevice);
    if (beta != 0.0f) cudaMemcpy(dC, C, nC * sizeof(float), cudaMemcpyHostToDevice);

    cublasOperation_t opB = trans_b ? CUBLAS_OP_T : CUBLAS_OP_N;
    cublasOperation_t opA = trans_a ? CUBLAS_OP_T : CUBLAS_OP_N;
    int ldb = trans_b ? K : N;
    int lda = trans_a ? M : K;

    cublasGemmEx(
        ws.cublas, opB, opA,
        N, M, K,
        &alpha,
        dB, CUDA_R_32F, ldb,
        dA, CUDA_R_32F, lda,
        &beta,
        dC, CUDA_R_32F, N,
        CUBLAS_COMPUTE_32F_FAST_16BF,
        CUBLAS_GEMM_DEFAULT_TENSOR_OP
    );
    cudaMemcpy(C, dC, nC * sizeof(float), cudaMemcpyDeviceToHost);
    return 1;
}

int32_t hsf_cuda_rmsnorm_fwd(
    const float* x, const float* w, float* out, float* inv_rms,
    int32_t rows, int32_t dim, float eps
) {
    auto& ws = cuda_ws();
    std::lock_guard<std::mutex> lk(ws.mu);
    size_t n = static_cast<size_t>(rows) * dim;
    float* dx = ws.get<float>(0, n);
    float* dw = ws.get<float>(1, dim);
    float* dout = ws.get<float>(2, n);
    float* dinv = inv_rms ? ws.get<float>(3, rows) : nullptr;
    if (!dx || !dw || !dout) return 0;

    cudaMemcpy(dx, x, n * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(dw, w, dim * sizeof(float), cudaMemcpyHostToDevice);
    rmsnorm_fwd_kernel<<<rows, 256>>>(dx, dw, dout, dinv, rows, dim, eps);
    cudaMemcpy(out, dout, n * sizeof(float), cudaMemcpyDeviceToHost);
    if (inv_rms && dinv) cudaMemcpy(inv_rms, dinv, rows * sizeof(float), cudaMemcpyDeviceToHost);
    return 1;
}

int32_t hsf_cuda_rmsnorm_bwd(
    const float* dout, const float* x, const float* w, const float* inv_rms,
    float* dx, float* dweight, int32_t rows, int32_t dim
) {
    auto& ws = cuda_ws();
    std::lock_guard<std::mutex> lk(ws.mu);
    size_t n = static_cast<size_t>(rows) * dim;
    float* d_dout = ws.get<float>(0, n);
    float* d_x = ws.get<float>(1, n);
    float* d_w = ws.get<float>(2, dim);
    float* d_inv = ws.get<float>(3, rows);
    float* d_dx = ws.get<float>(4, n);
    float* d_dw = ws.get<float>(5, dim);
    if (!d_dout || !d_x || !d_w || !d_inv || !d_dx || !d_dw) return 0;

    cudaMemcpy(d_dout, dout, n * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_x, x, n * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_w, w, dim * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_inv, inv_rms, rows * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_dx, dx, n * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_dw, dweight, dim * sizeof(float), cudaMemcpyHostToDevice);

    launch_rmsnorm_bwd(d_dout, d_x, d_w, d_inv, d_dx, d_dw, rows, dim);
    cudaMemcpy(dx, d_dx, n * sizeof(float), cudaMemcpyDeviceToHost);
    cudaMemcpy(dweight, d_dw, dim * sizeof(float), cudaMemcpyDeviceToHost);
    return 1;
}

int32_t hsf_cuda_swiglu_fwd(const float* gate, const float* up, float* out, int32_t n) {
    auto& ws = cuda_ws();
    std::lock_guard<std::mutex> lk(ws.mu);
    float* dg = ws.get<float>(0, n);
    float* du = ws.get<float>(1, n);
    float* do_ = ws.get<float>(2, n);
    if (!dg || !du || !do_) return 0;

    cudaMemcpy(dg, gate, n * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(du, up, n * sizeof(float), cudaMemcpyHostToDevice);
    int blocks = (n + 255) / 256;
    swiglu_fwd_kernel<<<blocks, 256>>>(dg, du, do_, n);
    cudaMemcpy(out, do_, n * sizeof(float), cudaMemcpyDeviceToHost);
    return 1;
}

int32_t hsf_cuda_swiglu_bwd(
    const float* dout, const float* gate, const float* up,
    float* dgate, float* dup, int32_t n
) {
    auto& ws = cuda_ws();
    std::lock_guard<std::mutex> lk(ws.mu);
    float* d_dy = ws.get<float>(0, n);
    float* d_g = ws.get<float>(1, n);
    float* d_u = ws.get<float>(2, n);
    float* d_dg = ws.get<float>(3, n);
    float* d_du = ws.get<float>(4, n);
    if (!d_dy || !d_g || !d_u || !d_dg || !d_du) return 0;

    cudaMemcpy(d_dy, dout, n * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_g, gate, n * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_u, up, n * sizeof(float), cudaMemcpyHostToDevice);
    int blocks = (n + 255) / 256;
    swiglu_bwd_kernel<<<blocks, 256>>>(d_dy, d_g, d_u, d_dg, d_du, n);
    cudaMemcpy(dgate, d_dg, n * sizeof(float), cudaMemcpyDeviceToHost);
    cudaMemcpy(dup, d_du, n * sizeof(float), cudaMemcpyDeviceToHost);
    return 1;
}

int32_t hsf_cuda_causal_gqa_fwd(
    const float* q, const float* k, const float* v, float* out, float* lse,
    int32_t batch, int32_t seq_q, int32_t seq_kv, int32_t n_heads, int32_t n_kv_heads,
    int32_t head_dim, int32_t pos_offset, float scale
) {
    auto& ws = cuda_ws();
    std::lock_guard<std::mutex> lk(ws.mu);
    size_t nq = static_cast<size_t>(batch) * seq_q * n_heads * head_dim;
    size_t nkv = static_cast<size_t>(batch) * seq_kv * n_kv_heads * head_dim;
    size_t nlse = static_cast<size_t>(batch) * n_heads * seq_q;
    float* dq = ws.get<float>(0, nq);
    float* dout = ws.get<float>(3, nq);
    float* dlse = lse ? ws.get<float>(4, nlse) : nullptr;
    if (!dq || !dout) return 0;

    float* dk = nullptr;
    float* dv = nullptr;
    if (batch == 1 && !ws.sync_kv_incremental(k, v, seq_kv, n_kv_heads * head_dim, dk, dv)) {
        dk = ws.get<float>(1, nkv);
        dv = ws.get<float>(2, nkv);
        if (!dk || !dv) return 0;
        cudaMemcpy(dk, k, nkv * sizeof(float), cudaMemcpyHostToDevice);
        cudaMemcpy(dv, v, nkv * sizeof(float), cudaMemcpyHostToDevice);
    } else if (batch != 1) {
        dk = ws.get<float>(1, nkv);
        dv = ws.get<float>(2, nkv);
        if (!dk || !dv) return 0;
        cudaMemcpy(dk, k, nkv * sizeof(float), cudaMemcpyHostToDevice);
        cudaMemcpy(dv, v, nkv * sizeof(float), cudaMemcpyHostToDevice);
    }

    cudaMemcpy(dq, q, nq * sizeof(float), cudaMemcpyHostToDevice);

    if (batch == 1 && seq_q == 1 && !lse && seq_kv >= 256 && head_dim <= 256 && pos_offset >= seq_kv - 1) {
        int num_splits = (seq_kv >= 2048) ? 32 : 16;
        float* d_so = ws.get<float>(6, static_cast<size_t>(n_heads) * num_splits * head_dim);
        float* d_sm = ws.get<float>(7, static_cast<size_t>(n_heads) * num_splits);
        float* d_sl = ws.get<float>(8, static_cast<size_t>(n_heads) * num_splits);
        if (d_so && d_sm && d_sl) {
            dim3 grid(n_heads, num_splits);
            causal_gqa_decode_splitk_kernel<<<grid, 32>>>(
                dq, dk, dv, d_so, d_sm, d_sl,
                seq_kv, n_heads, n_kv_heads, head_dim, num_splits, scale
            );
            causal_gqa_decode_reduce_kernel<<<n_heads, 32>>>(
                d_so, d_sm, d_sl, dout, n_heads, head_dim, num_splits
            );
            cudaMemcpy(out, dout, nq * sizeof(float), cudaMemcpyDeviceToHost);
            return 1;
        }
    }

    if (batch == 1 && seq_q >= 16 && (n_heads % n_kv_heads) == 0) {
        // Batched cuBLAS Tensor Core FlashAttention prefill:
        // reshapes Q_h as [n_kv_heads, group_size * seq_q, head_dim] so ONE
        // cublasGemmStridedBatchedEx computes S = Q @ K^T and ONE computes O += P @ V on Tensor Cores.
        ws.init_cublas();
        constexpr int32_t BKV = 512;
        int32_t group_size = n_heads / n_kv_heads;
        int32_t m_g = group_size * seq_q;
        int32_t max_kv_total = std::min(seq_kv, pos_offset + seq_q);
        int32_t tile_kv = std::min(BKV, std::max(1, max_kv_total));

        float* d_qh = ws.get<float>(6, static_cast<size_t>(n_heads) * seq_q * head_dim);
        float* d_oh = ws.get<float>(7, static_cast<size_t>(n_heads) * seq_q * head_dim);
        float* d_kt = ws.get<float>(8, static_cast<size_t>(n_kv_heads) * tile_kv * head_dim);
        float* d_vt = ws.get<float>(9, static_cast<size_t>(n_kv_heads) * tile_kv * head_dim);
        float* d_s  = ws.get<float>(10, static_cast<size_t>(n_heads) * seq_q * tile_kv);
        float* d_rm = ws.get<float>(11, static_cast<size_t>(n_heads) * seq_q);
        float* d_rl = ws.get<float>(12, static_cast<size_t>(n_heads) * seq_q);

        if (d_qh && d_oh && d_kt && d_vt && d_s && d_rm && d_rl) {
            int total_q = seq_q * n_heads * head_dim;
            int prep_blocks = (total_q + 255) / 256;
            flash_prep_q_kernel<<<prep_blocks, 256>>>(dq, d_qh, d_oh, d_rm, d_rl, seq_q, n_heads, head_dim);

            const float one = 1.0f;
            const float zero = 0.0f;
            int n_rows = n_heads * seq_q;

            for (int32_t k0 = 0; k0 < max_kv_total; k0 += BKV) {
                int32_t bkv = std::min(BKV, max_kv_total - k0);
                int total_kv = bkv * n_kv_heads * head_dim;
                int kv_blocks = (total_kv + 255) / 256;
                flash_gather_kv_tile_kernel<<<kv_blocks, 256>>>(dk, dv, d_kt, d_vt, k0, bkv, n_kv_heads, head_dim);

                // S_col[bkv, m_g] = scale * K_col[head_dim, bkv]^T @ Q_col[head_dim, m_g]
                cublasGemmStridedBatchedEx(
                    ws.cublas, CUBLAS_OP_T, CUBLAS_OP_N,
                    bkv, m_g, head_dim,
                    &scale,
                    d_kt, CUDA_R_32F, head_dim, static_cast<long long>(bkv) * head_dim,
                    d_qh, CUDA_R_32F, head_dim, static_cast<long long>(m_g) * head_dim,
                    &zero,
                    d_s, CUDA_R_32F, bkv, static_cast<long long>(m_g) * bkv,
                    n_kv_heads,
                    CUBLAS_COMPUTE_32F_FAST_16BF,
                    CUBLAS_GEMM_DEFAULT_TENSOR_OP
                );

                flash_online_softmax_kernel<<<n_rows, 32>>>(
                    d_s, d_oh, d_rm, d_rl, n_heads, seq_q, bkv, head_dim, pos_offset, k0
                );

                // O_col[head_dim, m_g] += V_col[head_dim, bkv] @ P_col[bkv, m_g]
                cublasGemmStridedBatchedEx(
                    ws.cublas, CUBLAS_OP_N, CUBLAS_OP_N,
                    head_dim, m_g, bkv,
                    &one,
                    d_vt, CUDA_R_32F, head_dim, static_cast<long long>(bkv) * head_dim,
                    d_s, CUDA_R_32F, bkv, static_cast<long long>(m_g) * bkv,
                    &one,
                    d_oh, CUDA_R_32F, head_dim, static_cast<long long>(m_g) * head_dim,
                    n_kv_heads,
                    CUBLAS_COMPUTE_32F_FAST_16BF,
                    CUBLAS_GEMM_DEFAULT_TENSOR_OP
                );
            }

            flash_finalize_out_kernel<<<prep_blocks, 256>>>(d_oh, d_rm, d_rl, dout, dlse, seq_q, n_heads, head_dim);
            cudaMemcpy(out, dout, nq * sizeof(float), cudaMemcpyDeviceToHost);
            if (lse && dlse) cudaMemcpy(lse, dlse, nlse * sizeof(float), cudaMemcpyDeviceToHost);
            return 1;
        }
    }

    int total_qh = batch * seq_q * n_heads;
    causal_gqa_fwd_kernel<<<total_qh, 32>>>(dq, dk, dv, dout, dlse, batch, seq_q, seq_kv, n_heads, n_kv_heads, head_dim, pos_offset, scale);
    cudaMemcpy(out, dout, nq * sizeof(float), cudaMemcpyDeviceToHost);
    if (lse && dlse) cudaMemcpy(lse, dlse, nlse * sizeof(float), cudaMemcpyDeviceToHost);
    return 1;
}

int32_t hsf_cuda_adamw_step(
    float* param, const float* grad, float* m, float* v,
    int32_t n, float lr, float beta1, float beta2, float eps, float weight_decay,
    float bc1, float bc2, float grad_scale
) {
    auto& ws = cuda_ws();
    std::lock_guard<std::mutex> lk(ws.mu);
    float* dp = ws.get<float>(0, n);
    float* dg = ws.get<float>(1, n);
    float* dm = ws.get<float>(2, n);
    float* dv = ws.get<float>(3, n);
    if (!dp || !dg || !dm || !dv) return 0;

    cudaMemcpy(dp, param, n * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(dg, grad, n * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(dm, m, n * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(dv, v, n * sizeof(float), cudaMemcpyHostToDevice);
    int blocks = (n + 255) / 256;
    adamw_kernel<<<blocks, 256>>>(dp, dg, dm, dv, n, lr, beta1, beta2, eps, weight_decay, bc1, bc2, grad_scale);
    cudaMemcpy(param, dp, n * sizeof(float), cudaMemcpyDeviceToHost);
    cudaMemcpy(m, dm, n * sizeof(float), cudaMemcpyDeviceToHost);
    cudaMemcpy(v, dv, n * sizeof(float), cudaMemcpyDeviceToHost);
    return 1;
}

int32_t hsf_cuda_rope(
    float* q, float* k, int32_t batch, int32_t seq_len, int32_t n_heads, int32_t n_kv_heads,
    int32_t head_dim, int32_t pos_offset, float theta, int32_t inverse
) {
    auto& ws = cuda_ws();
    std::lock_guard<std::mutex> lk(ws.mu);
    int32_t total = batch * seq_len;
    size_t nq = static_cast<size_t>(total) * n_heads * head_dim;
    size_t nk = static_cast<size_t>(total) * n_kv_heads * head_dim;
    float* dq = ws.get<float>(0, nq);
    float* dk = k ? ws.get<float>(1, nk) : nullptr;
    if (!dq) return 0;

    cudaMemcpy(dq, q, nq * sizeof(float), cudaMemcpyHostToDevice);
    if (k && dk) cudaMemcpy(dk, k, nk * sizeof(float), cudaMemcpyHostToDevice);
    dim3 block(32, 4);
    rope_kernel<<<total, block>>>(dq, dk, total, seq_len, n_heads, n_kv_heads, head_dim, pos_offset, theta, inverse);
    cudaMemcpy(q, dq, nq * sizeof(float), cudaMemcpyDeviceToHost);
    if (k && dk) cudaMemcpy(k, dk, nk * sizeof(float), cudaMemcpyDeviceToHost);
    return 1;
}

int32_t hsf_cuda_causal_gqa_bwd(
    const float* q, const float* k, const float* v, const float* out, const float* lse, const float* dout,
    float* dq, float* dk, float* dv,
    int32_t batch, int32_t seq_q, int32_t seq_kv, int32_t n_heads, int32_t n_kv_heads,
    int32_t head_dim, int32_t pos_offset, float scale
) {
    auto& ws = cuda_ws();
    std::lock_guard<std::mutex> lk(ws.mu);
    size_t nq = static_cast<size_t>(batch) * seq_q * n_heads * head_dim;
    size_t nkv = static_cast<size_t>(batch) * seq_kv * n_kv_heads * head_dim;
    size_t nlse = static_cast<size_t>(batch) * n_heads * seq_q;
    float* d_q = ws.get<float>(0, nq);
    float* d_k = ws.get<float>(1, nkv);
    float* d_v = ws.get<float>(2, nkv);
    float* d_o = ws.get<float>(3, nq);
    float* d_l = ws.get<float>(4, nlse);
    float* d_do = ws.get<float>(5, nq);
    float* d_dq = ws.get<float>(6, nq);
    float* d_dk = ws.get<float>(7, nkv);
    float* d_dv = ws.get<float>(8, nkv);
    if (!d_q || !d_k || !d_v || !d_o || !d_l || !d_do || !d_dq || !d_dk || !d_dv) return 0;

    cudaMemcpy(d_q, q, nq * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_k, k, nkv * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_v, v, nkv * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_o, out, nq * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_l, lse, nlse * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_do, dout, nq * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_dq, dq, nq * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_dk, dk, nkv * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_dv, dv, nkv * sizeof(float), cudaMemcpyHostToDevice);

    int total_qh = batch * seq_q * n_heads;
    causal_gqa_bwd_dq_kernel<<<total_qh, 32>>>(d_q, d_k, d_v, d_o, d_l, d_do, d_dq, batch, seq_q, seq_kv, n_heads, n_kv_heads, head_dim, pos_offset, scale, nullptr);

    int total_kvh = batch * seq_kv * n_kv_heads;
    causal_gqa_bwd_dkv_kernel<<<total_kvh, 32>>>(d_q, d_k, d_v, d_o, d_l, d_do, d_dk, d_dv, batch, seq_q, seq_kv, n_heads, n_kv_heads, head_dim, pos_offset, scale, nullptr);

    cudaMemcpy(dq, d_dq, nq * sizeof(float), cudaMemcpyDeviceToHost);
    cudaMemcpy(dk, d_dk, nkv * sizeof(float), cudaMemcpyDeviceToHost);
    cudaMemcpy(dv, d_dv, nkv * sizeof(float), cudaMemcpyDeviceToHost);
    return 1;
}

int32_t hsf_cuda_cross_entropy_fwd_bwd(
    const float* logits, const int32_t* targets, float* dlogits, float* loss_out, int32_t* valid_count_out,
    int32_t rows, int32_t vocab_size, int32_t ignore_index
) {
    int32_t valid_count = 0;
    for (int32_t r = 0; r < rows; ++r) {
        if (targets[r] != ignore_index && targets[r] >= 0 && targets[r] < vocab_size) valid_count++;
    }
    if (valid_count_out) *valid_count_out = valid_count;
    if (valid_count == 0) {
        if (loss_out) *loss_out = 0.0f;
        if (dlogits) std::memset(dlogits, 0, sizeof(float) * static_cast<size_t>(rows) * vocab_size);
        return 1;
    }

    auto& ws = cuda_ws();
    std::lock_guard<std::mutex> lk(ws.mu);
    size_t nl = static_cast<size_t>(rows) * vocab_size;
    float* d_logits = ws.get<float>(0, nl);
    int32_t* d_targets = ws.get<int32_t>(1, rows);
    float* d_dlogits = dlogits ? ws.get<float>(2, nl) : nullptr;
    float* d_rl = ws.get<float>(3, rows);
    if (!d_logits || !d_targets || !d_rl) return 0;

    cudaMemcpy(d_logits, logits, nl * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_targets, targets, rows * sizeof(int32_t), cudaMemcpyHostToDevice);
    float inv_valid = 1.0f / static_cast<float>(valid_count);
    int blocks = (rows + 127) / 128;
    cross_entropy_kernel<<<rows, 256>>>(d_logits, d_targets, d_dlogits, d_rl, rows, vocab_size, ignore_index, inv_valid);

    float* h_rl = new float[rows];
    cudaMemcpy(h_rl, d_rl, rows * sizeof(float), cudaMemcpyDeviceToHost);
    double sum_loss = 0.0;
    for (int32_t r = 0; r < rows; ++r) sum_loss += h_rl[r];
    delete[] h_rl;
    if (loss_out) *loss_out = static_cast<float>(sum_loss / static_cast<double>(valid_count));
    if (dlogits && d_dlogits) cudaMemcpy(dlogits, d_dlogits, nl * sizeof(float), cudaMemcpyDeviceToHost);
    return 1;
}

int32_t helium_cuda_q4k_matmul(
    const uint8_t* blocks,
    const float* x,
    float* y,
    int32_t m,
    int32_t out_dim,
    int32_t in_dim
) {
    if (m <= 0 || out_dim <= 0 || in_dim <= 0 || (in_dim % 256) != 0) return 0;
    auto& ws = cuda_ws();
    std::lock_guard<std::mutex> lk(ws.mu);

    int32_t blocks_per_row = in_dim / 256;
    size_t weight_bytes = static_cast<size_t>(out_dim) * static_cast<size_t>(blocks_per_row) * 144ULL;
    size_t nx = static_cast<size_t>(m) * static_cast<size_t>(in_dim);
    size_t ny = static_cast<size_t>(m) * static_cast<size_t>(out_dim);

    uint8_t* d_blocks = ws.get_or_cache_raw(blocks, weight_bytes, 5);
    float* d_x = ws.get<float>(0, nx);
    float* d_y = ws.get<float>(2, ny);
    if (!d_blocks || !d_x || !d_y) return 0;

    cudaMemcpy(d_x, x, nx * sizeof(float), cudaMemcpyHostToDevice);

    if (m < 8) {
        dim3 grid((out_dim + 3) / 4, m);
        dim3 block(32, 4);
        q4k_matvec_kernel<<<grid, block>>>(d_blocks, d_x, d_y, m, out_dim, in_dim, blocks_per_row);
    } else {
        ws.init_cublas();
        constexpr int32_t TILE_N = 1024;
        int32_t tile_n = std::min(TILE_N, out_dim);
        float* d_w_tile = ws.get<float>(1, static_cast<size_t>(tile_n) * static_cast<size_t>(in_dim));
        if (!d_w_tile) return 0;
        const float alpha = 1.0f;
        const float beta = 0.0f;
        for (int32_t n0 = 0; n0 < out_dim; n0 += TILE_N) {
            int32_t tn = std::min(TILE_N, out_dim - n0);
            int32_t total_sb = tn * blocks_per_row;
            q4k_dequant_rows_kernel<<<total_sb, 32>>>(d_blocks, d_w_tile, n0, tn, blocks_per_row);
            cublasGemmEx(
                ws.cublas, CUBLAS_OP_T, CUBLAS_OP_N,
                tn, m, in_dim,
                &alpha,
                d_w_tile, CUDA_R_32F, in_dim,
                d_x, CUDA_R_32F, in_dim,
                &beta,
                d_y + n0, CUDA_R_32F, out_dim,
                CUBLAS_COMPUTE_32F_FAST_TF32,
                CUBLAS_GEMM_DEFAULT_TENSOR_OP
            );
        }
    }

    cudaMemcpy(y, d_y, ny * sizeof(float), cudaMemcpyDeviceToHost);
    return 1;
}

int32_t helium_cuda_q6k_matmul(
    const uint8_t* blocks,
    const float* x,
    float* y,
    int32_t m,
    int32_t out_dim,
    int32_t in_dim
) {
    if (m <= 0 || out_dim <= 0 || in_dim <= 0 || (in_dim % 256) != 0) return 0;
    auto& ws = cuda_ws();
    std::lock_guard<std::mutex> lk(ws.mu);

    int32_t blocks_per_row = in_dim / 256;
    size_t weight_bytes = static_cast<size_t>(out_dim) * static_cast<size_t>(blocks_per_row) * 210ULL;
    size_t nx = static_cast<size_t>(m) * static_cast<size_t>(in_dim);
    size_t ny = static_cast<size_t>(m) * static_cast<size_t>(out_dim);

    uint8_t* d_blocks = ws.get_or_cache_raw(blocks, weight_bytes, 5);
    float* d_x = ws.get<float>(0, nx);
    float* d_y = ws.get<float>(2, ny);
    if (!d_blocks || !d_x || !d_y) return 0;

    cudaMemcpy(d_x, x, nx * sizeof(float), cudaMemcpyHostToDevice);

    if (m < 8) {
        dim3 grid((out_dim + 3) / 4, m);
        dim3 block(32, 4);
        q6k_matvec_kernel<<<grid, block>>>(d_blocks, d_x, d_y, m, out_dim, in_dim, blocks_per_row);
    } else {
        ws.init_cublas();
        constexpr int32_t TILE_N = 1024;
        int32_t tile_n = std::min(TILE_N, out_dim);
        float* d_w_tile = ws.get<float>(1, static_cast<size_t>(tile_n) * static_cast<size_t>(in_dim));
        if (!d_w_tile) return 0;
        const float alpha = 1.0f;
        const float beta = 0.0f;
        for (int32_t n0 = 0; n0 < out_dim; n0 += TILE_N) {
            int32_t tn = std::min(TILE_N, out_dim - n0);
            int32_t total_sb = tn * blocks_per_row;
            q6k_dequant_rows_kernel<<<total_sb, 32>>>(d_blocks, d_w_tile, n0, tn, blocks_per_row);
            cublasGemmEx(
                ws.cublas, CUBLAS_OP_T, CUBLAS_OP_N,
                tn, m, in_dim,
                &alpha,
                d_w_tile, CUDA_R_32F, in_dim,
                d_x, CUDA_R_32F, in_dim,
                &beta,
                d_y + n0, CUDA_R_32F, out_dim,
                CUBLAS_COMPUTE_32F_FAST_TF32,
                CUBLAS_GEMM_DEFAULT_TENSOR_OP
            );
        }
    }

    cudaMemcpy(y, d_y, ny * sizeof(float), cudaMemcpyDeviceToHost);
    return 1;
}

} // extern "C"

#include "helium_cuda_trainer.cuh"
#include "helium_cuda_dense_infer.cuh"
