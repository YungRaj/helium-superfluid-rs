#include <cuda_runtime.h>
#include <cublas_v2.h>
#include <cmath>
#include <cstdio>
#include <mutex>

namespace {

struct CudaWorkspace {
    cublasHandle_t cublas = nullptr;
    float* dA = nullptr;
    float* dB = nullptr;
    float* dC = nullptr;
    size_t capA = 0;
    size_t capB = 0;
    size_t capC = 0;
    std::mutex mu;

    void init_cublas() {
        if (!cublas) {
            cublasCreate(&cublas);
            cublasSetMathMode(cublas, CUBLAS_TF32_TENSOR_OP_MATH);
        }
    }

    bool ensure(size_t szA, size_t szB, size_t szC) {
        if (szA > capA) {
            if (dA) cudaFree(dA);
            if (cudaMalloc(&dA, szA) != cudaSuccess) { dA = nullptr; capA = 0; return false; }
            capA = szA;
        }
        if (szB > capB) {
            if (dB) cudaFree(dB);
            if (cudaMalloc(&dB, szB) != cudaSuccess) { dB = nullptr; capB = 0; return false; }
            capB = szB;
        }
        if (szC > capC) {
            if (dC) cudaFree(dC);
            if (cudaMalloc(&dC, szC) != cudaSuccess) { dC = nullptr; capC = 0; return false; }
            capC = szC;
        }
        return true;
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

__global__ void swiglu_fwd_kernel(const float* gate, const float* up, float* out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        float g = gate[i];
        float sig = 1.0f / (1.0f + expf(-g));
        out[i] = (g * sig) * up[i];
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

} // namespace

extern "C" {

int32_t hsf_cuda_available(void) {
    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess) return 0;
    return count > 0 ? count : 0;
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

    size_t szA = static_cast<size_t>(M) * K * sizeof(float);
    size_t szB = static_cast<size_t>(K) * N * sizeof(float);
    size_t szC = static_cast<size_t>(M) * N * sizeof(float);
    if (!ws.ensure(szA, szB, szC)) return 0;

    cudaMemcpy(ws.dA, A, szA, cudaMemcpyHostToDevice);
    cudaMemcpy(ws.dB, B, szB, cudaMemcpyHostToDevice);
    if (beta != 0.0f) cudaMemcpy(ws.dC, C, szC, cudaMemcpyHostToDevice);

    cublasOperation_t opB = trans_b ? CUBLAS_OP_T : CUBLAS_OP_N;
    cublasOperation_t opA = trans_a ? CUBLAS_OP_T : CUBLAS_OP_N;
    int ldb = trans_b ? K : N;
    int lda = trans_a ? M : K;

    cublasSgemm(ws.cublas, opB, opA, N, M, K, &alpha, ws.dB, ldb, ws.dA, lda, &beta, ws.dC, N);
    cudaMemcpy(C, ws.dC, szC, cudaMemcpyDeviceToHost);
    return 1;
}

} // extern "C"
