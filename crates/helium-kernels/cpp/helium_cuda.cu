#include <cuda_runtime.h>
#include <cublas_v2.h>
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

struct CudaWorkspace {
    cublasHandle_t cublas = nullptr;
    void* bufs[10] = {nullptr};
    size_t caps[10] = {0};
    std::unordered_map<const float*, CachedWeight> weight_cache;
    size_t cached_bytes = 0;
    static constexpr size_t MAX_CACHE_BYTES = 12ULL * 1024ULL * 1024ULL * 1024ULL; // 12 GB cap
    std::mutex mu;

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

__global__ void rmsnorm_bwd_kernel(
    const float* dout, const float* x, const float* w, const float* inv_rms,
    float* dx, float* dweight, int rows, int dim
) {
    int r = blockIdx.x;
    if (r >= rows) return;
    const float* xr = x + r * dim;
    const float* dy = dout + r * dim;
    float* dxr = dx + r * dim;
    float inv = inv_rms[r];
    float inv3 = inv * inv * inv;

    __shared__ float s_dot;
    if (threadIdx.x == 0) s_dot = 0.0f;
    __syncthreads();

    float local = 0.0f;
    for (int d = threadIdx.x; d < dim; d += blockDim.x) {
        local += dy[d] * w[d] * xr[d];
        atomicAdd(&dweight[d], dy[d] * xr[d] * inv);
    }
    atomicAdd(&s_dot, local);
    __syncthreads();

    float coeff = s_dot * inv3 / static_cast<float>(dim);
    for (int d = threadIdx.x; d < dim; d += blockDim.x) {
        dxr[d] += dy[d] * w[d] * inv - xr[d] * coeff;
    }
}

__global__ void rope_kernel(
    float* q, float* k, int total, int seq_len,
    int n_heads, int n_kv_heads, int head_dim, int pos_offset, float theta, int inverse
) {
    int idx = blockIdx.x;
    if (idx >= total) return;
    int s = idx % seq_len;
    float pos = static_cast<float>(pos_offset + s);
    int half = head_dim / 2;

    for (int h = threadIdx.y; h < n_heads; h += blockDim.y) {
        float* qh = q + (idx * n_heads + h) * head_dim;
        for (int i = threadIdx.x; i < half; i += blockDim.x) {
            float freq = 1.0f / powf(theta, static_cast<float>(2 * i) / static_cast<float>(head_dim));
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
                float freq = 1.0f / powf(theta, static_cast<float>(2 * i) / static_cast<float>(head_dim));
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

__global__ void causal_gqa_fwd_kernel(
    const float* q, const float* k, const float* v, float* out, float* lse,
    int batch, int seq_q, int seq_kv, int n_heads, int n_kv_heads, int head_dim,
    int pos_offset, float scale
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total_qh = batch * seq_q * n_heads;
    if (idx >= total_qh) return;

    int group_size = n_heads / n_kv_heads;
    int h = idx % n_heads;
    int tmp = idx / n_heads;
    int sq = tmp % seq_q;
    int b = tmp / seq_q;
    int kvh = h / group_size;

    int max_kv = min(seq_kv - 1, pos_offset + sq);
    const float* q_ptr = q + ((b * seq_q + sq) * n_heads + h) * head_dim;
    float* o_ptr = out + ((b * seq_q + sq) * n_heads + h) * head_dim;

    float m = -1e30f;
    float l = 0.0f;
    for (int d = 0; d < head_dim; ++d) o_ptr[d] = 0.0f;

    for (int skv = 0; skv <= max_kv; ++skv) {
        const float* k_ptr = k + ((b * seq_kv + skv) * n_kv_heads + kvh) * head_dim;
        const float* v_ptr = v + ((b * seq_kv + skv) * n_kv_heads + kvh) * head_dim;
        float score = 0.0f;
        for (int d = 0; d < head_dim; ++d) score += q_ptr[d] * k_ptr[d];
        score *= scale;

        float new_m = fmaxf(m, score);
        float exp_old = expf(m - new_m);
        float exp_cur = expf(score - new_m);
        l = l * exp_old + exp_cur;
        for (int d = 0; d < head_dim; ++d) {
            o_ptr[d] = o_ptr[d] * exp_old + exp_cur * v_ptr[d];
        }
        m = new_m;
    }

    float inv_l = (l > 0.0f) ? (1.0f / l) : 0.0f;
    for (int d = 0; d < head_dim; ++d) o_ptr[d] *= inv_l;
    if (lse) lse[(b * n_heads + h) * seq_q + sq] = m + logf(fmaxf(l, 1e-30f));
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

    cublasSgemm(ws.cublas, opB, opA, N, M, K, &alpha, dB, ldb, dA, lda, &beta, dC, N);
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

    rmsnorm_bwd_kernel<<<rows, 256>>>(d_dout, d_x, d_w, d_inv, d_dx, d_dw, rows, dim);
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
    float* dk = ws.get<float>(1, nkv);
    float* dv = ws.get<float>(2, nkv);
    float* dout = ws.get<float>(3, nq);
    float* dlse = lse ? ws.get<float>(4, nlse) : nullptr;
    if (!dq || !dk || !dv || !dout) return 0;

    cudaMemcpy(dq, q, nq * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(dk, k, nkv * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(dv, v, nkv * sizeof(float), cudaMemcpyHostToDevice);
    int total_qh = batch * seq_q * n_heads;
    int blocks = (total_qh + 127) / 128;
    causal_gqa_fwd_kernel<<<blocks, 128>>>(dq, dk, dv, dout, dlse, batch, seq_q, seq_kv, n_heads, n_kv_heads, head_dim, pos_offset, scale);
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

} // extern "C"
