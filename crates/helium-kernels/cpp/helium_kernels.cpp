// C++20 multi-threaded CPU kernels (NEON/Accelerate/OpenBLAS dispatch) for Helium Superfluid.
#include "helium_kernels.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <condition_variable>
#include <cstring>
#include <functional>
#include <latch>
#include <mutex>
#include <thread>
#include <vector>

#if defined(__ARM_NEON) || defined(__aarch64__)
#include <arm_neon.h>
#endif

#if defined(__AVX2__)
#include <immintrin.h>
#endif

#if defined(HELIUM_USE_ACCELERATE)
#include <Accelerate/Accelerate.h>
#endif

#if defined(HELIUM_USE_METAL)
extern "C" {
int32_t hsf_metal_available(void);
int32_t hsf_metal_sgemm(int32_t, int32_t, int32_t, int32_t, int32_t, float, const float*, const float*, float, float*);
int32_t hsf_metal_sgemm_q4_0(const float*, const uint8_t*, const float*, float*, int32_t, int32_t, int32_t);
int32_t helium_metal_q4k_matmul(const uint8_t*, const float*, float*, int32_t, int32_t, int32_t);
int32_t helium_metal_q4k_matvec(const uint8_t*, const float*, float*, int32_t, int32_t);
int32_t helium_metal_q6k_matmul(const uint8_t*, const float*, float*, int32_t, int32_t, int32_t);
int32_t helium_metal_q6k_matvec(const uint8_t*, const float*, float*, int32_t, int32_t);
int32_t helium_metal_rmsnorm(const float*, const float*, float*, int32_t, int32_t, float);
int32_t helium_metal_rope_single(float*, float*, int32_t, int32_t, int32_t, int32_t, float);
int32_t helium_metal_swiglu(const float*, const float*, float*, int32_t);
int32_t helium_metal_gqa_attn_decode(const float*, const float*, const float*, float*, int32_t, int32_t, int32_t, int32_t, float);
}
#endif

#if defined(HELIUM_USE_CUDA)
extern "C" {
int32_t hsf_cuda_available(void);
void hsf_cuda_invalidate_weights(void);
int32_t hsf_cuda_sgemm(int32_t, int32_t, int32_t, int32_t, int32_t, float, const float*, const float*, float, float*);
int32_t hsf_cuda_rmsnorm_fwd(const float*, const float*, float*, float*, int32_t, int32_t, float);
int32_t hsf_cuda_rmsnorm_bwd(const float*, const float*, const float*, const float*, float*, float*, int32_t, int32_t);
int32_t hsf_cuda_rope(float*, float*, int32_t, int32_t, int32_t, int32_t, int32_t, int32_t, float, int32_t);
int32_t hsf_cuda_swiglu_fwd(const float*, const float*, float*, int32_t);
int32_t hsf_cuda_swiglu_bwd(const float*, const float*, const float*, float*, float*, int32_t);
int32_t hsf_cuda_causal_gqa_fwd(const float*, const float*, const float*, float*, float*, int32_t, int32_t, int32_t, int32_t, int32_t, int32_t, int32_t, float);
int32_t hsf_cuda_causal_gqa_bwd(const float*, const float*, const float*, const float*, const float*, const float*, float*, float*, float*, int32_t, int32_t, int32_t, int32_t, int32_t, int32_t, int32_t, float);
int32_t hsf_cuda_cross_entropy_fwd_bwd(const float*, const int32_t*, float*, float*, int32_t*, int32_t, int32_t, int32_t);
int32_t hsf_cuda_adamw_step(float*, const float*, float*, float*, int32_t, float, float, float, float, float, float, float, float);
int32_t helium_cuda_q4k_matmul(const uint8_t*, const float*, float*, int32_t, int32_t, int32_t);
int32_t helium_cuda_q6k_matmul(const uint8_t*, const float*, float*, int32_t, int32_t, int32_t);
}
#endif

#if defined(HELIUM_USE_TPU)
extern "C" {
int32_t hsf_tpu_available(void);
}
#endif

namespace {

class ThreadPool {
public:
    ThreadPool() {
        unsigned int hw = std::thread::hardware_concurrency();
        int n = hw > 1 ? std::min(static_cast<int>(hw), 16) : 4;
        resize(n);
    }

    ~ThreadPool() {
        stop_workers();
    }

    void resize(int n) {
        if (n < 1) n = 1;
        if (n == num_threads_) return;
        stop_workers();
        num_threads_ = n;
        stop_ = false;
        for (int i = 0; i < n - 1; ++i) {
            workers_.emplace_back([this, i]() { worker_loop(i + 1); });
        }
    }

    int size() const { return num_threads_; }

    template <typename Fn>
    void parallel_for(int32_t total, Fn&& fn, int32_t min_parallel = 64) {
        if (total <= 0) return;
        if (num_threads_ <= 1 || total < min_parallel) {
            fn(0, total);
            return;
        }
        std::lock_guard<std::mutex> exec_lk(exec_mu_);
        int active = std::min(num_threads_, static_cast<int>(total));
        std::latch done_latch(num_threads_);

        auto run_chunk = [&](int tid) {
            if (tid < active) {
                int32_t chunk = (total + active - 1) / active;
                int32_t start = tid * chunk;
                int32_t end = std::min(total, start + chunk);
                if (start < end) {
                    fn(start, end);
                }
            }
            done_latch.count_down();
        };

        {
            std::lock_guard<std::mutex> lk(mu_);
            task_fn_ = run_chunk;
            generation_++;
        }
        cv_.notify_all();

        run_chunk(0);
        done_latch.wait();
    }

private:
    void worker_loop(int tid) {
        uint64_t my_gen = 0;
        while (true) {
            std::function<void(int)> fn;
            {
                std::unique_lock<std::mutex> lk(mu_);
                cv_.wait(lk, [&]() { return stop_ || generation_ != my_gen; });
                if (stop_) return;
                my_gen = generation_;
                fn = task_fn_;
            }
            if (fn) fn(tid);
        }
    }

    void stop_workers() {
        {
            std::lock_guard<std::mutex> lk(mu_);
            stop_ = true;
        }
        cv_.notify_all();
        for (auto& t : workers_) {
            if (t.joinable()) t.join();
        }
        workers_.clear();
    }

    int num_threads_ = 0;
    std::vector<std::thread> workers_;
    std::mutex exec_mu_;
    std::mutex mu_;
    std::condition_variable cv_;
    bool stop_ = false;
    uint64_t generation_ = 0;
    std::function<void(int)> task_fn_;
};

ThreadPool& global_pool() {
    static ThreadPool pool;
    return pool;
}

inline float dot_f32(const float* a, const float* b, int32_t n) {
#if defined(__aarch64__)
    float32x4_t acc0 = vdupq_n_f32(0.0f);
    float32x4_t acc1 = vdupq_n_f32(0.0f);
    int32_t i = 0;
    for (; i + 8 <= n; i += 8) {
        acc0 = vfmaq_f32(acc0, vld1q_f32(a + i), vld1q_f32(b + i));
        acc1 = vfmaq_f32(acc1, vld1q_f32(a + i + 4), vld1q_f32(b + i + 4));
    }
    acc0 = vaddq_f32(acc0, acc1);
    float sum = vaddvq_f32(acc0);
    for (; i < n; ++i) sum += a[i] * b[i];
    return sum;
#elif defined(__AVX2__)
    __m256 acc0 = _mm256_setzero_ps();
    __m256 acc1 = _mm256_setzero_ps();
    int32_t i = 0;
    for (; i + 16 <= n; i += 16) {
        __m256 a0 = _mm256_loadu_ps(a + i);
        __m256 b0 = _mm256_loadu_ps(b + i);
        __m256 a1 = _mm256_loadu_ps(a + i + 8);
        __m256 b1 = _mm256_loadu_ps(b + i + 8);
#if defined(__FMA__)
        acc0 = _mm256_fmadd_ps(a0, b0, acc0);
        acc1 = _mm256_fmadd_ps(a1, b1, acc1);
#else
        acc0 = _mm256_add_ps(acc0, _mm256_mul_ps(a0, b0));
        acc1 = _mm256_add_ps(acc1, _mm256_mul_ps(a1, b1));
#endif
    }
    acc0 = _mm256_add_ps(acc0, acc1);
    __m128 lo = _mm256_castps256_ps128(acc0);
    __m128 hi = _mm256_extractf128_ps(acc0, 1);
    __m128 s = _mm_add_ps(lo, hi);
    s = _mm_add_ps(s, _mm_movehl_ps(s, s));
    s = _mm_add_ss(s, _mm_shuffle_ps(s, s, 1));
    float sum = _mm_cvtss_f32(s);
    for (; i < n; ++i) sum += a[i] * b[i];
    return sum;
#else
    float sum = 0.0f;
    for (int32_t i = 0; i < n; ++i) sum += a[i] * b[i];
    return sum;
#endif
}

inline void axpy_f32(float alpha, const float* x, float* y, int32_t n) {
#if defined(__aarch64__)
    float32x4_t va = vdupq_n_f32(alpha);
    int32_t i = 0;
    for (; i + 4 <= n; i += 4) {
        float32x4_t vy = vld1q_f32(y + i);
        float32x4_t vx = vld1q_f32(x + i);
        vst1q_f32(y + i, vfmaq_f32(vy, va, vx));
    }
    for (; i < n; ++i) y[i] += alpha * x[i];
#elif defined(__AVX2__)
    __m256 va = _mm256_set1_ps(alpha);
    int32_t i = 0;
    for (; i + 8 <= n; i += 8) {
        __m256 vy = _mm256_loadu_ps(y + i);
        __m256 vx = _mm256_loadu_ps(x + i);
#if defined(__FMA__)
        _mm256_storeu_ps(y + i, _mm256_fmadd_ps(va, vx, vy));
#else
        _mm256_storeu_ps(y + i, _mm256_add_ps(vy, _mm256_mul_ps(va, vx)));
#endif
    }
    for (; i < n; ++i) y[i] += alpha * x[i];
#else
    for (int32_t i = 0; i < n; ++i) y[i] += alpha * x[i];
#endif
}

// Pure C++20 cache-blocked + NEON fallback SGEMM
void fallback_sgemm(
    int32_t trans_a,
    int32_t trans_b,
    int32_t M,
    int32_t N,
    int32_t K,
    float alpha,
    const float* A,
    int32_t lda,
    const float* B,
    int32_t ldb,
    float beta,
    float* C,
    int32_t ldc
) {
    if (M <= 0 || N <= 0) return;

    // For skinny-M linear projections (`Y = X @ W^T`, e.g. decode M=1 or short prefill),
    // shard across output columns N instead of M so all CPU cores are used and each B row is reused.
    if (!trans_a && trans_b && M <= 32 && N >= 256 && K > 0 && alpha != 0.0f &&
        static_cast<size_t>(M) < global_pool().size()) {
        global_pool().parallel_for(N, [&](int32_t n_start, int32_t n_end) {
            for (int32_t j = n_start; j < n_end; ++j) {
                const float* b_row = B + static_cast<size_t>(j) * ldb;
                for (int32_t i = 0; i < M; ++i) {
                    float& dst = C[static_cast<size_t>(i) * ldc + j];
                    float base = (beta == 0.0f) ? 0.0f : (beta == 1.0f ? dst : dst * beta);
                    dst = base + alpha * dot_f32(A + static_cast<size_t>(i) * lda, b_row, K);
                }
            }
        });
        return;
    }

    global_pool().parallel_for(M, [&](int32_t m_start, int32_t m_end) {
        for (int32_t i = m_start; i < m_end; ++i) {
            float* c_row = C + i * ldc;
            if (beta == 0.0f) {
                std::memset(c_row, 0, sizeof(float) * static_cast<size_t>(N));
            } else if (beta != 1.0f) {
                for (int32_t j = 0; j < N; ++j) c_row[j] *= beta;
            }

            if (K <= 0 || alpha == 0.0f) continue;

            if (!trans_a && !trans_b) {
                for (int32_t k = 0; k < K; ++k) {
                    float a_ik = alpha * A[i * lda + k];
                    axpy_f32(a_ik, B + k * ldb, c_row, N);
                }
            } else if (!trans_a && trans_b) {
                const float* a_row = A + i * lda;
                for (int32_t j = 0; j < N; ++j) {
                    c_row[j] += alpha * dot_f32(a_row, B + j * ldb, K);
                }
            } else if (trans_a && !trans_b) {
                for (int32_t k = 0; k < K; ++k) {
                    float a_ki = alpha * A[k * lda + i];
                    axpy_f32(a_ki, B + k * ldb, c_row, N);
                }
            } else {
                for (int32_t j = 0; j < N; ++j) {
                    float sum = 0.0f;
                    const float* b_row = B + j * ldb;
                    for (int32_t k = 0; k < K; ++k) {
                        sum += A[k * lda + i] * b_row[k];
                    }
                    c_row[j] += alpha * sum;
                }
            }
        }
    });
}

static std::atomic<int32_t> g_backend{0}; // 0=CPU, 1=Metal, 2=CUDA, 3=TPU

} // namespace

extern "C" {

#if !defined(HELIUM_USE_METAL)
int32_t hsf_metal_available(void) { return 0; }
int32_t hsf_metal_nf4_matvec(const float*, const uint8_t*, const float*, float*, int32_t, int32_t) { return 0; }
int32_t hsf_metal_mxfp4_matvec(const float*, const uint8_t*, const uint8_t*, float*, int32_t, int32_t) { return 0; }
int32_t helium_metal_rmsnorm(const float*, const float*, float*, int32_t, int32_t, float) { return 0; }
int32_t helium_metal_rope_single(float*, float*, int32_t, int32_t, int32_t, int32_t, float) { return 0; }
int32_t helium_metal_swiglu(const float*, const float*, float*, int32_t) { return 0; }
int32_t helium_metal_gqa_attn_decode(const float*, const float*, const float*, float*, int32_t, int32_t, int32_t, int32_t, float) { return 0; }
#endif
#if !defined(HELIUM_USE_CUDA)
int32_t hsf_cuda_available(void) { return 0; }
extern "C" {
void* hsf_cuda_trainer_create(
    int32_t, int32_t, int32_t, int32_t, int32_t, int32_t, int32_t,
    float, float, int32_t, int32_t, int32_t, int32_t,
    const float* const*, const int64_t*, const float* const*, const float* const*, int32_t
) { return nullptr; }
void* hsf_cuda_trainer_create_on_device(
    int32_t, int32_t, int32_t, int32_t, int32_t, int32_t, int32_t,
    float, float, int32_t, int32_t, int32_t, int32_t,
    const float* const*, const int64_t*, const float* const*, const float* const*, int32_t,
    int32_t, int32_t
) { return nullptr; }
void hsf_cuda_trainer_destroy(void*) {}
void hsf_cuda_trainer_zero_grad(void*) {}
int32_t hsf_cuda_trainer_eval_loss(void*, const int32_t*, const int32_t*, int32_t, int32_t, int32_t, float*, int32_t*) { return 0; }
int32_t hsf_cuda_trainer_forward_backward(void*, const int32_t*, const int32_t*, int32_t, int32_t, int32_t, float*, int32_t*) { return 0; }
int32_t hsf_cuda_trainer_adamw_step(void*, float, float, float, float, float, float, float, int32_t, float*) { return 0; }
void hsf_cuda_trainer_sync_to_host(void*, float* const*, float* const*, float* const*, int32_t) {}
int32_t hsf_cuda_trainer_allreduce_grads(void* const*, int32_t) { return 0; }
int32_t hsf_cuda_attn_selftest(int32_t, int32_t, int32_t, int32_t, int32_t, uint64_t, float*) { return -1; }
int32_t hsf_cuda_attn_bench(int32_t, int32_t, int32_t, int32_t, int32_t, int32_t, int32_t, float*) { return -1; }
void* hsf_cuda_dense_create(int32_t, int32_t, int32_t, int32_t, int32_t, int32_t, int32_t, int32_t, float, float) { return nullptr; }
int32_t hsf_cuda_dense_upload_layer(void*, int32_t, const float*, const float*, const float*, const float*, const float*, const float*, const float*, int32_t, const void*, int32_t, const void*, int32_t, const void*, int32_t, const void*, int32_t, const void*, int32_t, const void*, int32_t, const void*) { return 0; }
int32_t hsf_cuda_dense_upload_head(void*, const float*, int32_t, const void*) { return 0; }
int32_t hsf_cuda_dense_upload_embeddings(void*, const float*, float) { return 0; }
int32_t hsf_cuda_dense_set_rope_freqs(void*, const float*, int32_t, float) { return 0; }
int32_t hsf_cuda_dense_decode_greedy(void*, int32_t, int32_t) { return -1; }
int32_t hsf_cuda_dense_decode_greedy_multi(void*, int32_t, int32_t, int32_t, int32_t*) { return 0; }
int32_t hsf_cuda_dense_decode_greedy_multi_pen(void*, int32_t, int32_t, int32_t, const int32_t*, int32_t, float, int32_t*) { return 0; }
int32_t hsf_cuda_dense_forward_chunk(void*, const float*, int32_t, int32_t, int32_t, float*) { return 0; }
void hsf_cuda_dense_destroy(void*) {}
}
#endif
#if !defined(HELIUM_USE_TPU)
int32_t hsf_tpu_available(void) { return 0; }
#endif

void hsf_set_backend(int32_t backend) {
    g_backend.store(backend, std::memory_order_relaxed);
}

void hsf_invalidate_weights(void) {
#if defined(HELIUM_USE_CUDA)
    if (g_backend.load(std::memory_order_relaxed) == 2 && hsf_cuda_available()) {
        hsf_cuda_invalidate_weights();
    }
#endif
}

int32_t hsf_get_backend(void) {
    return g_backend.load(std::memory_order_relaxed);
}

const char* hsf_backend_name(void) {
    switch (g_backend.load(std::memory_order_relaxed)) {
        case 1: return hsf_metal_available() ? "Apple Metal GPU" : "CPU (Metal unavailable)";
#if defined(HELIUM_USE_ROCM)
        case 2: return hsf_cuda_available() ? "AMD ROCm / HIP + hipBLAS" : "CPU (ROCm unavailable)";
#else
        case 2: return hsf_cuda_available() ? "Nvidia CUDA + cuBLAS" : "CPU (CUDA unavailable)";
#endif
        case 3: return hsf_tpu_available() ? "Google TPU (PJRT)" : "CPU (TPU unavailable)";
        default:
#if defined(HELIUM_USE_ACCELERATE)
            return "CPU (Apple Accelerate + NEON)";
#else
            return "CPU (C++20 + SIMD)";
#endif
    }
}

void hsf_set_num_threads(int32_t n) {
    global_pool().resize(n);
}

int32_t hsf_get_num_threads(void) {
    return global_pool().size();
}

void hsf_sgemm(
    int32_t trans_a,
    int32_t trans_b,
    int32_t M,
    int32_t N,
    int32_t K,
    float alpha,
    const float* A,
    int32_t lda,
    const float* B,
    int32_t ldb,
    float beta,
    float* C,
    int32_t ldc
) {
    int32_t b = g_backend.load(std::memory_order_relaxed);
#if defined(HELIUM_USE_CUDA)
    if (b == 2 && hsf_cuda_available() && static_cast<int64_t>(M) * N * K >= 65536) {
        if (hsf_cuda_sgemm(trans_a, trans_b, M, N, K, alpha, A, B, beta, C)) return;
    }
#endif
#if defined(HELIUM_USE_METAL)
    if (b == 1 && hsf_metal_available() && static_cast<int64_t>(M) * N * K >= 262144) {
        if (hsf_metal_sgemm(trans_a, trans_b, M, N, K, alpha, A, B, beta, C)) return;
    }
#endif
    (void)b;
#if defined(HELIUM_USE_ACCELERATE)
    CBLAS_TRANSPOSE ta = trans_a ? CblasTrans : CblasNoTrans;
    CBLAS_TRANSPOSE tb = trans_b ? CblasTrans : CblasNoTrans;
    cblas_sgemm(CblasRowMajor, ta, tb, M, N, K, alpha, A, lda, B, ldb, beta, C, ldc);
#else
    fallback_sgemm(trans_a, trans_b, M, N, K, alpha, A, lda, B, ldb, beta, C, ldc);
#endif
}

void hsf_bf16_to_f32(const uint16_t* src, float* dst, int32_t n) {
    global_pool().parallel_for(n, [&](int32_t i0, int32_t i1) {
        for (int32_t i = i0; i < i1; ++i) {
            uint32_t bits = static_cast<uint32_t>(src[i]) << 16;
            float f;
            std::memcpy(&f, &bits, sizeof(float));
            dst[i] = f;
        }
    });
}

void hsf_f32_to_bf16(const float* src, uint16_t* dst, int32_t n) {
    global_pool().parallel_for(n, [&](int32_t i0, int32_t i1) {
        for (int32_t i = i0; i < i1; ++i) {
            uint32_t bits;
            std::memcpy(&bits, &src[i], sizeof(float));
            uint32_t rounding = ((bits >> 16) & 1u) + 0x7fffu;
            dst[i] = static_cast<uint16_t>((bits + rounding) >> 16);
        }
    });
}

void hsf_f16_to_f32(const uint16_t* src, float* dst, int32_t n) {
    global_pool().parallel_for(n, [&](int32_t i0, int32_t i1) {
        for (int32_t i = i0; i < i1; ++i) {
            uint16_t h = src[i];
            uint32_t sign = (static_cast<uint32_t>(h & 0x8000u)) << 16;
            uint32_t exp = (h >> 10) & 0x1fu;
            uint32_t mant = h & 0x3ffu;
            uint32_t f32_bits;
            if (exp == 0) {
                if (mant == 0) {
                    f32_bits = sign;
                } else {
                    exp = 127 - 14;
                    while ((mant & 0x400u) == 0) {
                        mant <<= 1;
                        exp--;
                    }
                    mant &= 0x3ffu;
                    f32_bits = sign | (exp << 23) | (mant << 13);
                }
            } else if (exp == 31) {
                f32_bits = sign | 0x7f800000u | (mant << 13);
            } else {
                f32_bits = sign | ((exp + 127 - 15) << 23) | (mant << 13);
            }
            float f;
            std::memcpy(&f, &f32_bits, sizeof(float));
            dst[i] = f;
        }
    });
}

void hsf_quantize_q8_0(const float* src, int8_t* q, float* scales, int32_t n, int32_t block_size) {
    int32_t num_blocks = (n + block_size - 1) / block_size;
    global_pool().parallel_for(num_blocks, [&](int32_t b0, int32_t b1) {
        for (int32_t b = b0; b < b1; ++b) {
            int32_t start = b * block_size;
            int32_t end = std::min(n, start + block_size);
            float amax = 0.0f;
            for (int32_t i = start; i < end; ++i) {
                amax = std::max(amax, std::fabs(src[i]));
            }
            float scale = amax / 127.0f;
            scales[b] = scale;
            float inv = (scale > 0.0f) ? (1.0f / scale) : 0.0f;
            for (int32_t i = start; i < end; ++i) {
                int32_t v = static_cast<int32_t>(std::round(src[i] * inv));
                q[i] = static_cast<int8_t>(std::clamp(v, -127, 127));
            }
        }
    });
}

void hsf_sgemm_q8_0(
    int32_t M,
    int32_t N,
    int32_t K,
    const float* A,
    const int8_t* B_q,
    const float* B_scales,
    int32_t block_size,
    float* C
) {
    int32_t blocks_per_row = (K + block_size - 1) / block_size;
    global_pool().parallel_for(M * N, [&](int32_t idx0, int32_t idx1) {
        for (int32_t idx = idx0; idx < idx1; ++idx) {
            int32_t m = idx / N;
            int32_t n = idx % N;
            const float* a_row = A + m * K;
            const int8_t* b_row = B_q + n * K;
            const float* b_sc = B_scales + n * blocks_per_row;
            float acc = 0.0f;
            for (int32_t blk = 0; blk < blocks_per_row; ++blk) {
                int32_t k0 = blk * block_size;
                int32_t k1 = std::min(K, k0 + block_size);
                float sub = 0.0f;
                for (int32_t k = k0; k < k1; ++k) {
                    sub += a_row[k] * static_cast<float>(b_row[k]);
                }
                acc += sub * b_sc[blk];
            }
            C[m * N + n] = acc;
        }
    });
}

void hsf_quantize_q4_0(
    const float* src,
    uint8_t* packed,
    float* scales,
    int32_t rows,
    int32_t cols
) {
    if (rows <= 0 || cols <= 0) return;
    int32_t blocks_per_row = (cols + 31) / 32;
    int32_t total_blocks = rows * blocks_per_row;
    global_pool().parallel_for(total_blocks, [&](int32_t idx0, int32_t idx1) {
        for (int32_t idx = idx0; idx < idx1; ++idx) {
            int32_t r = idx / blocks_per_row;
            int32_t blk = idx % blocks_per_row;
            int32_t k0 = blk * 32;
            int32_t k1 = std::min(cols, k0 + 32);
            const float* row = src + static_cast<size_t>(r) * cols;

            float amax = 0.0f;
            for (int32_t k = k0; k < k1; ++k) {
                amax = std::max(amax, std::fabs(row[k]));
            }
            float scale = amax / 7.0f;
            scales[idx] = scale;
            float inv = (scale > 0.0f) ? (1.0f / scale) : 0.0f;

            uint8_t* dst = packed + static_cast<size_t>(idx) * 16;
            for (int32_t j = 0; j < 16; ++j) {
                int32_t i_lo = k0 + j;
                int32_t i_hi = k0 + 16 + j;
                uint8_t lo = 8u;
                uint8_t hi = 8u;
                if (i_lo < k1) {
                    int32_t v = static_cast<int32_t>(std::round(row[i_lo] * inv));
                    lo = static_cast<uint8_t>(std::clamp(v, -8, 7) + 8);
                }
                if (i_hi < k1) {
                    int32_t v = static_cast<int32_t>(std::round(row[i_hi] * inv));
                    hi = static_cast<uint8_t>(std::clamp(v, -8, 7) + 8);
                }
                dst[j] = static_cast<uint8_t>((lo & 0x0Fu) | ((hi & 0x0Fu) << 4));
            }
        }
    });
}

void hsf_sgemm_q4_0(
    const float* a,
    const uint8_t* b_packed,
    const float* b_scales,
    float* c,
    int32_t m,
    int32_t n,
    int32_t k
) {
    if (m <= 0 || n <= 0) return;
    if (k <= 0) {
        std::memset(c, 0, sizeof(float) * static_cast<size_t>(m) * static_cast<size_t>(n));
        return;
    }

#if defined(HELIUM_USE_METAL)
    if (g_backend.load(std::memory_order_relaxed) == 1 && hsf_metal_available() &&
        static_cast<int64_t>(m) * n * k >= 4096) {
        if (hsf_metal_sgemm_q4_0(a, b_packed, b_scales, c, m, n, k)) return;
    }
#endif

    int32_t blocks_per_row = (k + 31) / 32;
    int32_t full_blocks = k / 32;
    global_pool().parallel_for(m * n, [&](int32_t idx0, int32_t idx1) {
#if defined(__aarch64__)
        const uint8x16_t mask_lo = vdupq_n_u8(0x0Fu);
        const int8x16_t bias = vdupq_n_s8(8);
#endif
        for (int32_t idx = idx0; idx < idx1; ++idx) {
            int32_t mi = idx / n;
            int32_t ni = idx % n;
            const float* a_row = a + static_cast<size_t>(mi) * k;
            const uint8_t* b_row = b_packed + static_cast<size_t>(ni) * blocks_per_row * 16;
            const float* b_sc = b_scales + static_cast<size_t>(ni) * blocks_per_row;
            float acc = 0.0f;

            for (int32_t blk = 0; blk < full_blocks; ++blk) {
                const float* a_blk = a_row + blk * 32;
                const uint8_t* pb = b_row + blk * 16;
#if defined(__aarch64__)
                uint8x16_t raw = vld1q_u8(pb);
                int8x16_t lo_s8 = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(raw, mask_lo)), bias);
                int8x16_t hi_s8 = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(raw, 4)), bias);

                int16x8_t lo0 = vmovl_s8(vget_low_s8(lo_s8));
                int16x8_t lo1 = vmovl_s8(vget_high_s8(lo_s8));
                int16x8_t hi0 = vmovl_s8(vget_low_s8(hi_s8));
                int16x8_t hi1 = vmovl_s8(vget_high_s8(hi_s8));

                float32x4_t s0 = vmulq_f32(vld1q_f32(a_blk + 0), vcvtq_f32_s32(vmovl_s16(vget_low_s16(lo0))));
                float32x4_t s1 = vmulq_f32(vld1q_f32(a_blk + 4), vcvtq_f32_s32(vmovl_s16(vget_high_s16(lo0))));
                s0 = vfmaq_f32(s0, vld1q_f32(a_blk + 8), vcvtq_f32_s32(vmovl_s16(vget_low_s16(lo1))));
                s1 = vfmaq_f32(s1, vld1q_f32(a_blk + 12), vcvtq_f32_s32(vmovl_s16(vget_high_s16(lo1))));
                s0 = vfmaq_f32(s0, vld1q_f32(a_blk + 16), vcvtq_f32_s32(vmovl_s16(vget_low_s16(hi0))));
                s1 = vfmaq_f32(s1, vld1q_f32(a_blk + 20), vcvtq_f32_s32(vmovl_s16(vget_high_s16(hi0))));
                s0 = vfmaq_f32(s0, vld1q_f32(a_blk + 24), vcvtq_f32_s32(vmovl_s16(vget_low_s16(hi1))));
                s1 = vfmaq_f32(s1, vld1q_f32(a_blk + 28), vcvtq_f32_s32(vmovl_s16(vget_high_s16(hi1))));

                float sub = vaddvq_f32(vaddq_f32(s0, s1));
#else
                float sub = 0.0f;
                for (int32_t j = 0; j < 16; ++j) {
                    uint8_t byte = pb[j];
                    int32_t q_lo = static_cast<int32_t>(byte & 0x0Fu) - 8;
                    int32_t q_hi = static_cast<int32_t>(byte >> 4) - 8;
                    sub += a_blk[j] * static_cast<float>(q_lo) + a_blk[16 + j] * static_cast<float>(q_hi);
                }
#endif
                acc += sub * b_sc[blk];
            }

            if (full_blocks < blocks_per_row) {
                int32_t blk = full_blocks;
                int32_t k0 = blk * 32;
                const uint8_t* pb = b_row + blk * 16;
                float sub = 0.0f;
                for (int32_t j = 0; j < 16; ++j) {
                    uint8_t byte = pb[j];
                    int32_t i_lo = k0 + j;
                    int32_t i_hi = k0 + 16 + j;
                    if (i_lo < k) {
                        sub += a_row[i_lo] * static_cast<float>(static_cast<int32_t>(byte & 0x0Fu) - 8);
                    }
                    if (i_hi < k) {
                        sub += a_row[i_hi] * static_cast<float>(static_cast<int32_t>(byte >> 4) - 8);
                    }
                }
                acc += sub * b_sc[blk];
            }

            c[static_cast<size_t>(mi) * n + ni] = acc;
        }
    });
}

namespace {

inline float q4k_f16_to_f32(uint16_t h) {
    uint32_t sign = (static_cast<uint32_t>(h & 0x8000u)) << 16;
    uint32_t exp = (h >> 10) & 0x1fu;
    uint32_t mant = h & 0x3ffu;
    uint32_t f32_bits;
    if (exp == 0) {
        if (mant == 0) {
            f32_bits = sign;
        } else {
            exp = 127 - 14;
            while ((mant & 0x400u) == 0) {
                mant <<= 1;
                exp--;
            }
            mant &= 0x3ffu;
            f32_bits = sign | (exp << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        f32_bits = sign | 0x7f800000u | (mant << 13);
    } else {
        f32_bits = sign | ((exp + 127 - 15) << 23) | (mant << 13);
    }
    float f;
    std::memcpy(&f, &f32_bits, sizeof(float));
    return f;
}

inline void q4k_get_scale_min(int j, const uint8_t* scales, uint8_t& sc, uint8_t& m) {
    if (j < 4) {
        sc = scales[j] & 63u;
        m = scales[j + 4] & 63u;
    } else {
        sc = static_cast<uint8_t>((scales[j + 4] & 0x0Fu) | ((scales[j - 4] >> 6) << 4));
        m = static_cast<uint8_t>((scales[j + 4] >> 4) | ((scales[j] >> 6) << 4));
    }
}

#if defined(__ARM_NEON)
inline float q4k_hsum_f32x4(float32x4_t v) {
#if defined(__aarch64__)
    return vaddvq_f32(v);
#else
    float32x2_t pair = vadd_f32(vget_low_f32(v), vget_high_f32(v));
    pair = vpadd_f32(pair, pair);
    return vget_lane_f32(pair, 0);
#endif
}
#elif defined(__AVX2__)
inline float q4k_hsum_m256(__m256 v) {
    __m128 lo = _mm256_castps256_ps128(v);
    __m128 hi = _mm256_extractf128_ps(v, 1);
    __m128 sum = _mm_add_ps(lo, hi);
    __m128 shuf = _mm_movehdup_ps(sum);
    sum = _mm_add_ps(sum, shuf);
    shuf = _mm_movehl_ps(shuf, sum);
    sum = _mm_add_ss(sum, shuf);
    return _mm_cvtss_f32(sum);
}
#endif

inline float q4k_dot_superblock_f32(const uint8_t* blk, const float* x) {
    uint16_t d_bits = static_cast<uint16_t>(blk[0]) | (static_cast<uint16_t>(blk[1]) << 8);
    uint16_t dmin_bits = static_cast<uint16_t>(blk[2]) | (static_cast<uint16_t>(blk[3]) << 8);
    float d = q4k_f16_to_f32(d_bits);
    float dmin = q4k_f16_to_f32(dmin_bits);
    const uint8_t* scales = blk + 4;
    const uint8_t* qs = blk + 16;

    float acc = 0.0f;
#if defined(__ARM_NEON)
    const uint8x16_t mask_lo = vdupq_n_u8(0x0Fu);
#elif defined(__AVX2__)
    const __m128i mask0f = _mm_set1_epi8(0x0F);
#endif

    for (int g = 0; g < 4; ++g) {
        uint8_t sc0, m0, sc1, m1;
        q4k_get_scale_min(2 * g, scales, sc0, m0);
        q4k_get_scale_min(2 * g + 1, scales, sc1, m1);
        float d1 = d * static_cast<float>(sc0);
        float min1 = dmin * static_cast<float>(m0);
        float d2 = d * static_cast<float>(sc1);
        float min2 = dmin * static_cast<float>(m1);

        const uint8_t* pb = qs + g * 32;
        const float* x0 = x + g * 64;
        const float* x1 = x0 + 32;

#if defined(__ARM_NEON)
        float32x4_t acc_qx0 = vdupq_n_f32(0.0f);
        float32x4_t acc_x0 = vdupq_n_f32(0.0f);
        float32x4_t acc_qx1 = vdupq_n_f32(0.0f);
        float32x4_t acc_x1 = vdupq_n_f32(0.0f);

        for (int h = 0; h < 2; ++h) {
            uint8x16_t raw = vld1q_u8(pb + h * 16);
            uint8x16_t lo_u8 = vandq_u8(raw, mask_lo);
            uint8x16_t hi_u8 = vshrq_n_u8(raw, 4);

            uint16x8_t lo0 = vmovl_u8(vget_low_u8(lo_u8));
            uint16x8_t lo1 = vmovl_u8(vget_high_u8(lo_u8));
            uint16x8_t hi0 = vmovl_u8(vget_low_u8(hi_u8));
            uint16x8_t hi1 = vmovl_u8(vget_high_u8(hi_u8));

            const float* xp0 = x0 + h * 16;
            const float* xp1 = x1 + h * 16;

            float32x4_t vx0_0 = vld1q_f32(xp0 + 0);
            float32x4_t vx0_1 = vld1q_f32(xp0 + 4);
            float32x4_t vx0_2 = vld1q_f32(xp0 + 8);
            float32x4_t vx0_3 = vld1q_f32(xp0 + 12);

            acc_qx0 = vfmaq_f32(acc_qx0, vx0_0, vcvtq_f32_u32(vmovl_u16(vget_low_u16(lo0))));
            acc_qx0 = vfmaq_f32(acc_qx0, vx0_1, vcvtq_f32_u32(vmovl_u16(vget_high_u16(lo0))));
            acc_qx0 = vfmaq_f32(acc_qx0, vx0_2, vcvtq_f32_u32(vmovl_u16(vget_low_u16(lo1))));
            acc_qx0 = vfmaq_f32(acc_qx0, vx0_3, vcvtq_f32_u32(vmovl_u16(vget_high_u16(lo1))));
            acc_x0 = vaddq_f32(acc_x0, vaddq_f32(vaddq_f32(vx0_0, vx0_1), vaddq_f32(vx0_2, vx0_3)));

            float32x4_t vx1_0 = vld1q_f32(xp1 + 0);
            float32x4_t vx1_1 = vld1q_f32(xp1 + 4);
            float32x4_t vx1_2 = vld1q_f32(xp1 + 8);
            float32x4_t vx1_3 = vld1q_f32(xp1 + 12);

            acc_qx1 = vfmaq_f32(acc_qx1, vx1_0, vcvtq_f32_u32(vmovl_u16(vget_low_u16(hi0))));
            acc_qx1 = vfmaq_f32(acc_qx1, vx1_1, vcvtq_f32_u32(vmovl_u16(vget_high_u16(hi0))));
            acc_qx1 = vfmaq_f32(acc_qx1, vx1_2, vcvtq_f32_u32(vmovl_u16(vget_low_u16(hi1))));
            acc_qx1 = vfmaq_f32(acc_qx1, vx1_3, vcvtq_f32_u32(vmovl_u16(vget_high_u16(hi1))));
            acc_x1 = vaddq_f32(acc_x1, vaddq_f32(vaddq_f32(vx1_0, vx1_1), vaddq_f32(vx1_2, vx1_3)));
        }

        float sum_qx0 = q4k_hsum_f32x4(acc_qx0);
        float sum_x0 = q4k_hsum_f32x4(acc_x0);
        float sum_qx1 = q4k_hsum_f32x4(acc_qx1);
        float sum_x1 = q4k_hsum_f32x4(acc_x1);
#elif defined(__AVX2__)
        __m256 acc_qx0 = _mm256_setzero_ps();
        __m256 acc_x0 = _mm256_setzero_ps();
        __m256 acc_qx1 = _mm256_setzero_ps();
        __m256 acc_x1 = _mm256_setzero_ps();

        for (int h = 0; h < 4; ++h) {
            __m128i raw = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(pb + h * 8));
            __m128i lo_u8 = _mm_and_si128(raw, mask0f);
            __m128i hi_u8 = _mm_and_si128(_mm_srli_epi16(raw, 4), mask0f);
            __m256 q0 = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(lo_u8));
            __m256 q1 = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(hi_u8));
            __m256 vx0 = _mm256_loadu_ps(x0 + h * 8);
            __m256 vx1 = _mm256_loadu_ps(x1 + h * 8);
#if defined(__FMA__)
            acc_qx0 = _mm256_fmadd_ps(q0, vx0, acc_qx0);
            acc_qx1 = _mm256_fmadd_ps(q1, vx1, acc_qx1);
#else
            acc_qx0 = _mm256_add_ps(acc_qx0, _mm256_mul_ps(q0, vx0));
            acc_qx1 = _mm256_add_ps(acc_qx1, _mm256_mul_ps(q1, vx1));
#endif
            acc_x0 = _mm256_add_ps(acc_x0, vx0);
            acc_x1 = _mm256_add_ps(acc_x1, vx1);
        }

        float sum_qx0 = q4k_hsum_m256(acc_qx0);
        float sum_x0 = q4k_hsum_m256(acc_x0);
        float sum_qx1 = q4k_hsum_m256(acc_qx1);
        float sum_x1 = q4k_hsum_m256(acc_x1);
#else
        float sum_qx0 = 0.0f;
        float sum_x0 = 0.0f;
        float sum_qx1 = 0.0f;
        float sum_x1 = 0.0f;
        for (int l = 0; l < 32; ++l) {
            uint8_t byte = pb[l];
            sum_qx0 += static_cast<float>(byte & 0x0Fu) * x0[l];
            sum_x0 += x0[l];
            sum_qx1 += static_cast<float>(byte >> 4) * x1[l];
            sum_x1 += x1[l];
        }
#endif
        acc += (d1 * sum_qx0 - min1 * sum_x0) + (d2 * sum_qx1 - min2 * sum_x1);
    }

    return acc;
}

#if defined(__ARM_NEON)
inline float q6k_neon_dot16_s8_f32(int8x16_t q, const float* xp) {
    int16x8_t q_lo = vmovl_s8(vget_low_s8(q));
    int16x8_t q_hi = vmovl_s8(vget_high_s8(q));
    float32x4_t acc0 = vmulq_f32(vld1q_f32(xp + 0), vcvtq_f32_s32(vmovl_s16(vget_low_s16(q_lo))));
    float32x4_t acc1 = vmulq_f32(vld1q_f32(xp + 4), vcvtq_f32_s32(vmovl_s16(vget_high_s16(q_lo))));
    acc0 = vfmaq_f32(acc0, vld1q_f32(xp + 8), vcvtq_f32_s32(vmovl_s16(vget_low_s16(q_hi))));
    acc1 = vfmaq_f32(acc1, vld1q_f32(xp + 12), vcvtq_f32_s32(vmovl_s16(vget_high_s16(q_hi))));
    return q4k_hsum_f32x4(vaddq_f32(acc0, acc1));
}
#endif

// Exact GGUF Q6_K (ggml_type 14, 210 bytes / 256 elements) super-block dot product:
// Layout: ql[128] + qh[64] + scales[16] (int8) + d (f16).
inline float q6k_dot_superblock_f32(const uint8_t* blk, const float* x) {
    const uint8_t* ql_all = blk;
    const uint8_t* qh_all = blk + 128;
    const int8_t* sc_all = reinterpret_cast<const int8_t*>(blk + 192);
    uint16_t d_bits = static_cast<uint16_t>(blk[208]) | (static_cast<uint16_t>(blk[209]) << 8);
    float d = q4k_f16_to_f32(d_bits);

    float sb_acc = 0.0f;
#if defined(__ARM_NEON)
    const uint8x16_t mask_0f = vdupq_n_u8(0x0Fu);
    const uint8x16_t mask_03 = vdupq_n_u8(0x03u);
    const int8x16_t bias32 = vdupq_n_s8(32);

    for (int half = 0; half < 2; ++half) {
        const uint8_t* ql = ql_all + half * 64;
        const uint8_t* qh = qh_all + half * 32;
        const int8_t* sc = sc_all + half * 8;
        const float* xh = x + half * 128;

        for (int is = 0; is < 2; ++is) {
            int off = is * 16;
            uint8x16_t ql0 = vld1q_u8(ql + off);
            uint8x16_t ql1 = vld1q_u8(ql + 32 + off);
            uint8x16_t qhv = vld1q_u8(qh + off);

            int8x16_t q1 = vsubq_s8(
                vreinterpretq_s8_u8(vorrq_u8(vandq_u8(ql0, mask_0f), vshlq_n_u8(vandq_u8(qhv, mask_03), 4))),
                bias32
            );
            int8x16_t q2 = vsubq_s8(
                vreinterpretq_s8_u8(vorrq_u8(vandq_u8(ql1, mask_0f), vshlq_n_u8(vandq_u8(vshrq_n_u8(qhv, 2), mask_03), 4))),
                bias32
            );
            int8x16_t q3 = vsubq_s8(
                vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(ql0, 4), vshlq_n_u8(vandq_u8(vshrq_n_u8(qhv, 4), mask_03), 4))),
                bias32
            );
            int8x16_t q4 = vsubq_s8(
                vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(ql1, 4), vshlq_n_u8(vshrq_n_u8(qhv, 6), 4))),
                bias32
            );

            sb_acc += static_cast<float>(sc[is + 0]) * q6k_neon_dot16_s8_f32(q1, xh + off)
                    + static_cast<float>(sc[is + 2]) * q6k_neon_dot16_s8_f32(q2, xh + 32 + off)
                    + static_cast<float>(sc[is + 4]) * q6k_neon_dot16_s8_f32(q3, xh + 64 + off)
                    + static_cast<float>(sc[is + 6]) * q6k_neon_dot16_s8_f32(q4, xh + 96 + off);
        }
    }
#elif defined(__AVX2__)
    const __m128i mask0f = _mm_set1_epi8(0x0F);
    const __m128i mask03 = _mm_set1_epi8(0x03);
    const __m256i v32 = _mm256_set1_epi32(32);

    for (int half = 0; half < 2; ++half) {
        const uint8_t* ql = ql_all + half * 64;
        const uint8_t* qh = qh_all + half * 32;
        const int8_t* sc = sc_all + half * 8;
        const float* xh = x + half * 128;

        for (int is = 0; is < 2; ++is) {
            __m256 acc1 = _mm256_setzero_ps();
            __m256 acc2 = _mm256_setzero_ps();
            __m256 acc3 = _mm256_setzero_ps();
            __m256 acc4 = _mm256_setzero_ps();

            for (int k = 0; k < 2; ++k) {
                int off = is * 16 + k * 8;
                __m128i ql0 = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(ql + off));
                __m128i ql1 = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(ql + 32 + off));
                __m128i qhv = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(qh + off));

                __m128i h1 = _mm_slli_epi16(_mm_and_si128(qhv, mask03), 4);
                __m128i h2 = _mm_slli_epi16(_mm_and_si128(_mm_srli_epi16(qhv, 2), mask03), 4);
                __m128i h3 = _mm_slli_epi16(_mm_and_si128(_mm_srli_epi16(qhv, 4), mask03), 4);
                __m128i h4 = _mm_slli_epi16(_mm_and_si128(_mm_srli_epi16(qhv, 6), mask03), 4);

                __m128i u1 = _mm_or_si128(_mm_and_si128(ql0, mask0f), h1);
                __m128i u2 = _mm_or_si128(_mm_and_si128(ql1, mask0f), h2);
                __m128i u3 = _mm_or_si128(_mm_and_si128(_mm_srli_epi16(ql0, 4), mask0f), h3);
                __m128i u4 = _mm_or_si128(_mm_and_si128(_mm_srli_epi16(ql1, 4), mask0f), h4);

                __m256 fq1 = _mm256_cvtepi32_ps(_mm256_sub_epi32(_mm256_cvtepu8_epi32(u1), v32));
                __m256 fq2 = _mm256_cvtepi32_ps(_mm256_sub_epi32(_mm256_cvtepu8_epi32(u2), v32));
                __m256 fq3 = _mm256_cvtepi32_ps(_mm256_sub_epi32(_mm256_cvtepu8_epi32(u3), v32));
                __m256 fq4 = _mm256_cvtepi32_ps(_mm256_sub_epi32(_mm256_cvtepu8_epi32(u4), v32));

                __m256 vx1 = _mm256_loadu_ps(xh + off);
                __m256 vx2 = _mm256_loadu_ps(xh + 32 + off);
                __m256 vx3 = _mm256_loadu_ps(xh + 64 + off);
                __m256 vx4 = _mm256_loadu_ps(xh + 96 + off);
#if defined(__FMA__)
                acc1 = _mm256_fmadd_ps(fq1, vx1, acc1);
                acc2 = _mm256_fmadd_ps(fq2, vx2, acc2);
                acc3 = _mm256_fmadd_ps(fq3, vx3, acc3);
                acc4 = _mm256_fmadd_ps(fq4, vx4, acc4);
#else
                acc1 = _mm256_add_ps(acc1, _mm256_mul_ps(fq1, vx1));
                acc2 = _mm256_add_ps(acc2, _mm256_mul_ps(fq2, vx2));
                acc3 = _mm256_add_ps(acc3, _mm256_mul_ps(fq3, vx3));
                acc4 = _mm256_add_ps(acc4, _mm256_mul_ps(fq4, vx4));
#endif
            }

            sb_acc += static_cast<float>(sc[is + 0]) * q4k_hsum_m256(acc1)
                    + static_cast<float>(sc[is + 2]) * q4k_hsum_m256(acc2)
                    + static_cast<float>(sc[is + 4]) * q4k_hsum_m256(acc3)
                    + static_cast<float>(sc[is + 6]) * q4k_hsum_m256(acc4);
        }
    }
#else
    for (int half = 0; half < 2; ++half) {
        const uint8_t* ql = ql_all + half * 64;
        const uint8_t* qh = qh_all + half * 32;
        const int8_t* sc = sc_all + half * 8;
        const float* xh = x + half * 128;

        for (int l = 0; l < 32; ++l) {
            int is = l / 16;
            int q1 = static_cast<int>((ql[l] & 0x0Fu) | (((qh[l] >> 0) & 3u) << 4)) - 32;
            int q2 = static_cast<int>((ql[l + 32] & 0x0Fu) | (((qh[l] >> 2) & 3u) << 4)) - 32;
            int q3 = static_cast<int>((ql[l] >> 4) | (((qh[l] >> 4) & 3u) << 4)) - 32;
            int q4 = static_cast<int>((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3u) << 4)) - 32;
            sb_acc += static_cast<float>(sc[is + 0]) * static_cast<float>(q1) * xh[l]
                    + static_cast<float>(sc[is + 2]) * static_cast<float>(q2) * xh[l + 32]
                    + static_cast<float>(sc[is + 4]) * static_cast<float>(q3) * xh[l + 64]
                    + static_cast<float>(sc[is + 6]) * static_cast<float>(q4) * xh[l + 96];
        }
    }
#endif

    return d * sb_acc;
}

inline void q4k_dequant_superblock_f32(const uint8_t* blk, float* out) {
    uint16_t d_bits = static_cast<uint16_t>(blk[0]) | (static_cast<uint16_t>(blk[1]) << 8);
    uint16_t dmin_bits = static_cast<uint16_t>(blk[2]) | (static_cast<uint16_t>(blk[3]) << 8);
    float d = q4k_f16_to_f32(d_bits);
    float dmin = q4k_f16_to_f32(dmin_bits);
    const uint8_t* scales = blk + 4;
    const uint8_t* qs = blk + 16;

    for (int j = 0; j < 4; ++j) {
        int is0 = j * 2;
        int is1 = j * 2 + 1;
        uint8_t sc0, m0, sc1, m1;
        q4k_get_scale_min(is0, scales, sc0, m0);
        q4k_get_scale_min(is1, scales, sc1, m1);
        float d0 = d * static_cast<float>(sc0);
        float min0 = dmin * static_cast<float>(m0);
        float d1 = d * static_cast<float>(sc1);
        float min1 = dmin * static_cast<float>(m1);
        const uint8_t* q = qs + j * 32;
        float* o0 = out + j * 64;
        float* o1 = o0 + 32;
        for (int l = 0; l < 32; ++l) {
            o0[l] = d0 * static_cast<float>(q[l] & 0x0Fu) - min0;
            o1[l] = d1 * static_cast<float>(q[l] >> 4) - min1;
        }
    }
}

inline void q6k_dequant_superblock_f32(const uint8_t* blk, float* out) {
    const uint8_t* ql_all = blk;
    const uint8_t* qh_all = blk + 128;
    const int8_t* sc_all = reinterpret_cast<const int8_t*>(blk + 192);
    uint16_t d_bits = static_cast<uint16_t>(blk[208]) | (static_cast<uint16_t>(blk[209]) << 8);
    float d = q4k_f16_to_f32(d_bits);

    for (int half = 0; half < 2; ++half) {
        const uint8_t* ql = ql_all + half * 64;
        const uint8_t* qh = qh_all + half * 32;
        const int8_t* sc = sc_all + half * 8;
        float* oh = out + half * 128;
        for (int l = 0; l < 32; ++l) {
            int is = l / 16;
            int q1 = static_cast<int>((ql[l] & 0x0Fu) | (((qh[l] >> 0) & 3u) << 4)) - 32;
            int q2 = static_cast<int>((ql[l + 32] & 0x0Fu) | (((qh[l] >> 2) & 3u) << 4)) - 32;
            int q3 = static_cast<int>((ql[l] >> 4) | (((qh[l] >> 4) & 3u) << 4)) - 32;
            int q4 = static_cast<int>((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3u) << 4)) - 32;
            oh[l + 0]  = d * static_cast<float>(sc[is + 0]) * static_cast<float>(q1);
            oh[l + 32] = d * static_cast<float>(sc[is + 2]) * static_cast<float>(q2);
            oh[l + 64] = d * static_cast<float>(sc[is + 4]) * static_cast<float>(q3);
            oh[l + 96] = d * static_cast<float>(sc[is + 6]) * static_cast<float>(q4);
        }
    }
}

} // namespace

void helium_q4k_matmul_f32(
    const uint8_t* blocks,
    const float* x,
    float* y,
    int32_t m,
    int32_t out_dim,
    int32_t in_dim
) {
    if (m <= 0 || out_dim <= 0) return;
    if (in_dim <= 0 || (in_dim % 256) != 0) {
        std::memset(y, 0, sizeof(float) * static_cast<size_t>(m) * static_cast<size_t>(out_dim));
        return;
    }

    int32_t blocks_per_row = in_dim / 256;
    size_t row_bytes = static_cast<size_t>(blocks_per_row) * 144;

#if defined(HELIUM_USE_CUDA)
    if (g_backend.load(std::memory_order_relaxed) == 2 && hsf_cuda_available()) {
        if (helium_cuda_q4k_matmul(blocks, x, y, m, out_dim, in_dim)) return;
    }
#endif

#if defined(HELIUM_USE_ACCELERATE)
    // Tiled AMX/BLAS prefill: dequantize 256 output rows at a time into L2-resident scratch
    // and run cblas_sgemm so weights are read once instead of m times (~50-100x faster prefill).
    if (m >= 8) {
        constexpr int32_t TILE_N = 256;
        std::vector<float> w_tile(static_cast<size_t>(std::min(TILE_N, out_dim)) * static_cast<size_t>(in_dim));
        for (int32_t n0 = 0; n0 < out_dim; n0 += TILE_N) {
            int32_t tn = std::min(TILE_N, out_dim - n0);
            global_pool().parallel_for(tn, [&](int32_t r0, int32_t r1) {
                for (int32_t r = r0; r < r1; ++r) {
                    const uint8_t* b_row = blocks + static_cast<size_t>(n0 + r) * row_bytes;
                    float* w_row = w_tile.data() + static_cast<size_t>(r) * static_cast<size_t>(in_dim);
                    for (int32_t sb = 0; sb < blocks_per_row; ++sb) {
                        q4k_dequant_superblock_f32(b_row + static_cast<size_t>(sb) * 144, w_row + sb * 256);
                    }
                }
            });
            cblas_sgemm(
                CblasRowMajor, CblasNoTrans, CblasTrans,
                m, tn, in_dim,
                1.0f, x, in_dim, w_tile.data(), in_dim,
                0.0f, y + n0, out_dim
            );
        }
        return;
    }
#endif

#if defined(HELIUM_USE_METAL)
    if (g_backend.load(std::memory_order_relaxed) == 1 && hsf_metal_available()) {
        if (helium_metal_q4k_matmul(blocks, x, y, m, out_dim, in_dim)) return;
    }
#endif

    global_pool().parallel_for(m * out_dim, [&](int32_t idx0, int32_t idx1) {
        for (int32_t idx = idx0; idx < idx1; ++idx) {
            int32_t mi = idx / out_dim;
            int32_t oi = idx % out_dim;
            const float* x_row = x + static_cast<size_t>(mi) * in_dim;
            const uint8_t* b_row = blocks + static_cast<size_t>(oi) * row_bytes;
            float acc = 0.0f;
            for (int32_t sb = 0; sb < blocks_per_row; ++sb) {
                acc += q4k_dot_superblock_f32(b_row + static_cast<size_t>(sb) * 144, x_row + sb * 256);
            }
            y[static_cast<size_t>(mi) * out_dim + oi] = acc;
        }
    });
}

void helium_q4k_matvec_f32(
    const uint8_t* blocks,
    const float* x,
    float* y,
    int32_t out_dim,
    int32_t in_dim
) {
    helium_q4k_matmul_f32(blocks, x, y, 1, out_dim, in_dim);
}

void helium_q6k_matmul_f32(
    const uint8_t* blocks,
    const float* x,
    float* y,
    int32_t m,
    int32_t out_dim,
    int32_t in_dim
) {
    if (m <= 0 || out_dim <= 0) return;
    if (in_dim <= 0 || (in_dim % 256) != 0) {
        std::memset(y, 0, sizeof(float) * static_cast<size_t>(m) * static_cast<size_t>(out_dim));
        return;
    }

    int32_t blocks_per_row = in_dim / 256;
    size_t row_bytes = static_cast<size_t>(blocks_per_row) * 210;

#if defined(HELIUM_USE_CUDA)
    if (g_backend.load(std::memory_order_relaxed) == 2 && hsf_cuda_available()) {
        if (helium_cuda_q6k_matmul(blocks, x, y, m, out_dim, in_dim)) return;
    }
#endif

#if defined(HELIUM_USE_ACCELERATE)
    if (m >= 8) {
        constexpr int32_t TILE_N = 256;
        std::vector<float> w_tile(static_cast<size_t>(std::min(TILE_N, out_dim)) * static_cast<size_t>(in_dim));
        for (int32_t n0 = 0; n0 < out_dim; n0 += TILE_N) {
            int32_t tn = std::min(TILE_N, out_dim - n0);
            global_pool().parallel_for(tn, [&](int32_t r0, int32_t r1) {
                for (int32_t r = r0; r < r1; ++r) {
                    const uint8_t* b_row = blocks + static_cast<size_t>(n0 + r) * row_bytes;
                    float* w_row = w_tile.data() + static_cast<size_t>(r) * static_cast<size_t>(in_dim);
                    for (int32_t sb = 0; sb < blocks_per_row; ++sb) {
                        q6k_dequant_superblock_f32(b_row + static_cast<size_t>(sb) * 210, w_row + sb * 256);
                    }
                }
            });
            cblas_sgemm(
                CblasRowMajor, CblasNoTrans, CblasTrans,
                m, tn, in_dim,
                1.0f, x, in_dim, w_tile.data(), in_dim,
                0.0f, y + n0, out_dim
            );
        }
        return;
    }
#endif

#if defined(HELIUM_USE_METAL)
    if (g_backend.load(std::memory_order_relaxed) == 1 && hsf_metal_available()) {
        if (helium_metal_q6k_matmul(blocks, x, y, m, out_dim, in_dim)) return;
    }
#endif

    global_pool().parallel_for(m * out_dim, [&](int32_t idx0, int32_t idx1) {
        for (int32_t idx = idx0; idx < idx1; ++idx) {
            int32_t mi = idx / out_dim;
            int32_t oi = idx % out_dim;
            const float* x_row = x + static_cast<size_t>(mi) * in_dim;
            const uint8_t* b_row = blocks + static_cast<size_t>(oi) * row_bytes;
            float acc = 0.0f;
            for (int32_t sb = 0; sb < blocks_per_row; ++sb) {
                acc += q6k_dot_superblock_f32(b_row + static_cast<size_t>(sb) * 210, x_row + sb * 256);
            }
            y[static_cast<size_t>(mi) * out_dim + oi] = acc;
        }
    });
}

void helium_q6k_matvec_f32(
    const uint8_t* blocks,
    const float* x,
    float* y,
    int32_t out_dim,
    int32_t in_dim
) {
    helium_q6k_matmul_f32(blocks, x, y, 1, out_dim, in_dim);
}

void helium_decode_rmsnorm_f32(
    const float* x,
    const float* weight,
    float* out,
    int32_t rows,
    int32_t dim,
    float eps
) {
#if defined(HELIUM_USE_METAL)
    if (g_backend.load(std::memory_order_relaxed) == 1 && hsf_metal_available()) {
        if (helium_metal_rmsnorm(x, weight, out, rows, dim, eps)) return;
    }
#endif
    hsf_rmsnorm_fwd(x, weight, out, nullptr, rows, dim, eps);
}

void helium_decode_rope_f32(
    float* q,
    float* k,
    int32_t n_heads,
    int32_t n_kv_heads,
    int32_t head_dim,
    int32_t pos,
    float theta
) {
#if defined(HELIUM_USE_METAL)
    if (g_backend.load(std::memory_order_relaxed) == 1 && hsf_metal_available()) {
        if (helium_metal_rope_single(q, k, n_heads, n_kv_heads, head_dim, pos, theta)) return;
    }
#endif
    hsf_rope_fwd(q, k, 1, 1, n_heads, n_kv_heads, head_dim, pos, theta);
}

void helium_decode_rope_freqs_f32(
    float* q,
    float* k,
    int32_t n_heads,
    int32_t n_kv_heads,
    int32_t head_dim,
    int32_t pos,
    float theta,
    const float* inv_freq
) {
    if (!inv_freq) {
        helium_decode_rope_f32(q, k, n_heads, n_kv_heads, head_dim, pos, theta);
        return;
    }
    hsf_rope_fwd_freqs(q, k, 1, 1, n_heads, n_kv_heads, head_dim, pos, theta, inv_freq);
}

void helium_decode_swiglu_f32(
    const float* gate,
    const float* up,
    float* out,
    int32_t n
) {
#if defined(HELIUM_USE_METAL)
    if (g_backend.load(std::memory_order_relaxed) == 1 && hsf_metal_available()) {
        if (helium_metal_swiglu(gate, up, out, n)) return;
    }
#endif
    hsf_swiglu_fwd(gate, up, out, n);
}

void helium_decode_gqa_attn_f32(
    const float* q,
    const float* k_cache,
    const float* v_cache,
    float* out,
    int32_t seq_kv,
    int32_t n_heads,
    int32_t n_kv_heads,
    int32_t head_dim,
    float scale
) {
#if defined(HELIUM_USE_METAL)
    if (g_backend.load(std::memory_order_relaxed) == 1 && hsf_metal_available()) {
        if (helium_metal_gqa_attn_decode(q, k_cache, v_cache, out, seq_kv, n_heads, n_kv_heads, head_dim, scale)) return;
    }
#endif
    hsf_causal_gqa_fwd(q, k_cache, v_cache, out, nullptr, 1, 1, seq_kv, n_heads, n_kv_heads, head_dim, seq_kv - 1, scale);
}

void hsf_rmsnorm_fwd(
    const float* x,
    const float* weight,
    float* out,
    float* inv_rms,
    int32_t rows,
    int32_t dim,
    float eps
) {
#if defined(HELIUM_USE_CUDA)
    if (g_backend.load(std::memory_order_relaxed) == 2 && hsf_cuda_available() && rows * dim >= 65536) {
        if (hsf_cuda_rmsnorm_fwd(x, weight, out, inv_rms, rows, dim, eps)) return;
    }
#endif
    global_pool().parallel_for(rows, [&](int32_t r0, int32_t r1) {
        for (int32_t r = r0; r < r1; ++r) {
            const float* xr = x + r * dim;
            float* orow = out + r * dim;
            float ss = dot_f32(xr, xr, dim);
            float inv = 1.0f / std::sqrt(ss / static_cast<float>(dim) + eps);
            if (inv_rms) inv_rms[r] = inv;
#if defined(__aarch64__)
            float32x4_t vinv = vdupq_n_f32(inv);
            int32_t d = 0;
            for (; d + 4 <= dim; d += 4) {
                float32x4_t vx = vld1q_f32(xr + d);
                float32x4_t vw = vld1q_f32(weight + d);
                vst1q_f32(orow + d, vmulq_f32(vmulq_f32(vx, vinv), vw));
            }
            for (; d < dim; ++d) {
                orow[d] = xr[d] * inv * weight[d];
            }
#else
            for (int32_t d = 0; d < dim; ++d) {
                orow[d] = xr[d] * inv * weight[d];
            }
#endif
        }
    });
}

void hsf_rmsnorm_bwd(
    const float* dout,
    const float* x,
    const float* weight,
    const float* inv_rms,
    float* dx,
    float* dweight,
    int32_t rows,
    int32_t dim
) {
#if defined(HELIUM_USE_CUDA)
    if (g_backend.load(std::memory_order_relaxed) == 2 && hsf_cuda_available() && rows * dim >= 65536) {
        if (hsf_cuda_rmsnorm_bwd(dout, x, weight, inv_rms, dx, dweight, rows, dim)) return;
    }
#endif
    // Accumulate dweight safely across threads using per-worker buffers
    std::mutex dw_mu;
    int32_t nthreads = global_pool().size();
    (void)nthreads;

    global_pool().parallel_for(rows, [&](int32_t r0, int32_t r1) {
        std::vector<float> local_dw(static_cast<size_t>(dim), 0.0f);
        for (int32_t r = r0; r < r1; ++r) {
            const float* xr = x + r * dim;
            const float* dy = dout + r * dim;
            float* dxr = dx + r * dim;
            float inv = inv_rms[r];
            float inv3 = inv * inv * inv;

            float sum_dy_w_x = 0.0f;
            for (int32_t d = 0; d < dim; ++d) {
                float norm_x = xr[d] * inv;
                local_dw[d] += dy[d] * norm_x;
                sum_dy_w_x += dy[d] * weight[d] * xr[d];
            }
            float coeff = sum_dy_w_x * inv3 / static_cast<float>(dim);
            for (int32_t d = 0; d < dim; ++d) {
                dxr[d] += dy[d] * weight[d] * inv - xr[d] * coeff;
            }
        }
        std::lock_guard<std::mutex> lk(dw_mu);
        for (int32_t d = 0; d < dim; ++d) {
            dweight[d] += local_dw[d];
        }
    });
}

void hsf_rope_fwd_freqs(
    float* q,
    float* k,
    int32_t batch,
    int32_t seq_len,
    int32_t n_heads,
    int32_t n_kv_heads,
    int32_t head_dim,
    int32_t pos_offset,
    float theta,
    const float* inv_freq
) {
    int32_t half = head_dim / 2;
    int32_t total = batch * seq_len;
    global_pool().parallel_for(total, [&](int32_t t0, int32_t t1) {
        for (int32_t idx = t0; idx < t1; ++idx) {
            int32_t s = idx % seq_len;
            float pos = static_cast<float>(pos_offset + s);

            for (int32_t h = 0; h < n_heads; ++h) {
                float* qh = q + (idx * n_heads + h) * head_dim;
                for (int32_t i = 0; i < half; ++i) {
                    float freq = inv_freq
                        ? inv_freq[i]
                        : (1.0f / std::pow(theta, static_cast<float>(2 * i) / static_cast<float>(head_dim)));
                    float angle = pos * freq;
                    float c = std::cos(angle);
                    float sn = std::sin(angle);
                    float x0 = qh[i];
                    float x1 = qh[i + half];
                    qh[i] = x0 * c - x1 * sn;
                    qh[i + half] = x0 * sn + x1 * c;
                }
            }
            if (k) {
                for (int32_t h = 0; h < n_kv_heads; ++h) {
                    float* kh = k + (idx * n_kv_heads + h) * head_dim;
                    for (int32_t i = 0; i < half; ++i) {
                        float freq = inv_freq
                            ? inv_freq[i]
                            : (1.0f / std::pow(theta, static_cast<float>(2 * i) / static_cast<float>(head_dim)));
                        float angle = pos * freq;
                        float c = std::cos(angle);
                        float sn = std::sin(angle);
                        float x0 = kh[i];
                        float x1 = kh[i + half];
                        kh[i] = x0 * c - x1 * sn;
                        kh[i + half] = x0 * sn + x1 * c;
                    }
                }
            }
        }
    });
}

void hsf_rope_fwd(
    float* q,
    float* k,
    int32_t batch,
    int32_t seq_len,
    int32_t n_heads,
    int32_t n_kv_heads,
    int32_t head_dim,
    int32_t pos_offset,
    float theta
) {
    hsf_rope_fwd_freqs(q, k, batch, seq_len, n_heads, n_kv_heads, head_dim, pos_offset, theta, nullptr);
}

void hsf_rope_bwd(
    float* dq,
    float* dk,
    int32_t batch,
    int32_t seq_len,
    int32_t n_heads,
    int32_t n_kv_heads,
    int32_t head_dim,
    int32_t pos_offset,
    float theta
) {
    int32_t half = head_dim / 2;
    int32_t total = batch * seq_len;
    global_pool().parallel_for(total, [&](int32_t t0, int32_t t1) {
        for (int32_t idx = t0; idx < t1; ++idx) {
            int32_t s = idx % seq_len;
            float pos = static_cast<float>(pos_offset + s);

            for (int32_t h = 0; h < n_heads; ++h) {
                float* qh = dq + (idx * n_heads + h) * head_dim;
                for (int32_t i = 0; i < half; ++i) {
                    float freq = 1.0f / std::pow(theta, static_cast<float>(2 * i) / static_cast<float>(head_dim));
                    float angle = pos * freq;
                    float c = std::cos(angle);
                    float sn = std::sin(angle);
                    float y0 = qh[i];
                    float y1 = qh[i + half];
                    // Inverse rotation: transpose of [[c, -s], [s, c]]
                    qh[i] = y0 * c + y1 * sn;
                    qh[i + half] = -y0 * sn + y1 * c;
                }
            }
            if (dk) {
                for (int32_t h = 0; h < n_kv_heads; ++h) {
                    float* kh = dk + (idx * n_kv_heads + h) * head_dim;
                    for (int32_t i = 0; i < half; ++i) {
                        float freq = 1.0f / std::pow(theta, static_cast<float>(2 * i) / static_cast<float>(head_dim));
                        float angle = pos * freq;
                        float c = std::cos(angle);
                        float sn = std::sin(angle);
                        float y0 = kh[i];
                        float y1 = kh[i + half];
                        kh[i] = y0 * c + y1 * sn;
                        kh[i + half] = -y0 * sn + y1 * c;
                    }
                }
            }
        }
    });
}

void hsf_swiglu_fwd(const float* gate, const float* up, float* out, int32_t n) {
#if defined(HELIUM_USE_CUDA)
    if (g_backend.load(std::memory_order_relaxed) == 2 && hsf_cuda_available() && n >= 65536) {
        if (hsf_cuda_swiglu_fwd(gate, up, out, n)) return;
    }
#endif
    global_pool().parallel_for(n, [&](int32_t i0, int32_t i1) {
        for (int32_t i = i0; i < i1; ++i) {
            float g = gate[i];
            float sig = 1.0f / (1.0f + std::exp(-g));
            out[i] = (g * sig) * up[i];
        }
    });
}

void hsf_swiglu_bwd(
    const float* dout,
    const float* gate,
    const float* up,
    float* dgate,
    float* dup,
    int32_t n
) {
    global_pool().parallel_for(n, [&](int32_t i0, int32_t i1) {
        for (int32_t i = i0; i < i1; ++i) {
            float g = gate[i];
            float u = up[i];
            float dy = dout[i];
            float sig = 1.0f / (1.0f + std::exp(-g));
            float silu = g * sig;
            float dsilu = sig * (1.0f + g * (1.0f - sig));
            dup[i] = dy * silu;
            dgate[i] = dy * u * dsilu;
        }
    });
}

void hsf_causal_gqa_fwd(
    const float* q,
    const float* k,
    const float* v,
    float* out,
    float* lse,
    int32_t batch,
    int32_t seq_q,
    int32_t seq_kv,
    int32_t n_heads,
    int32_t n_kv_heads,
    int32_t head_dim,
    int32_t pos_offset,
    float scale
) {
#if defined(HELIUM_USE_CUDA)
    if (g_backend.load(std::memory_order_relaxed) == 2 && hsf_cuda_available()
        && (batch * seq_q * n_heads >= 1024 || static_cast<int64_t>(batch) * seq_q * n_heads * seq_kv >= 32768)) {
        if (hsf_cuda_causal_gqa_fwd(q, k, v, out, lse, batch, seq_q, seq_kv, n_heads, n_kv_heads, head_dim, pos_offset, scale)) return;
    }
#endif
    int32_t group_size = n_heads / n_kv_heads;

#if defined(HELIUM_USE_ACCELERATE)
    // Tiled AMX/BLAS FlashAttention-style forward for prefill (seq_q >= 16):
    // computes S = Q_blk @ K_blk^T and O += P @ V_blk via cblas_sgemm instead of scalar inner loops.
    if (seq_q >= 16) {
        constexpr int32_t BQ = 64;
        constexpr int32_t BKV = 256;
        int32_t n_q_blks = (seq_q + BQ - 1) / BQ;
        int32_t total_tasks = batch * n_heads * n_q_blks;
        global_pool().parallel_for(total_tasks, [&](int32_t t0, int32_t t1) {
            std::vector<float> q_blk(static_cast<size_t>(BQ) * head_dim);
            std::vector<float> k_blk(static_cast<size_t>(BKV) * head_dim);
            std::vector<float> v_blk(static_cast<size_t>(BKV) * head_dim);
            std::vector<float> s_blk(static_cast<size_t>(BQ) * BKV);
            std::vector<float> o_blk(static_cast<size_t>(BQ) * head_dim);
            std::vector<float> row_m(BQ);
            std::vector<float> row_l(BQ);

            for (int32_t task = t0; task < t1; ++task) {
                int32_t qb = task % n_q_blks;
                int32_t bh = task / n_q_blks;
                int32_t b = bh / n_heads;
                int32_t h = bh % n_heads;
                int32_t kvh = h / group_size;

                int32_t q0 = qb * BQ;
                int32_t bq = std::min(BQ, seq_q - q0);
                int32_t max_kv_blk = std::min(seq_kv, pos_offset + q0 + bq);

                // Pack Q_blk [bq, head_dim]
                for (int32_t i = 0; i < bq; ++i) {
                    const float* qp = q + ((b * seq_q + q0 + i) * n_heads + h) * head_dim;
                    std::memcpy(q_blk.data() + static_cast<size_t>(i) * head_dim, qp, sizeof(float) * head_dim);
                }
                std::fill(o_blk.begin(), o_blk.begin() + static_cast<size_t>(bq) * head_dim, 0.0f);
                std::fill(row_m.begin(), row_m.begin() + bq, -1e30f);
                std::fill(row_l.begin(), row_l.begin() + bq, 0.0f);

                for (int32_t k0 = 0; k0 < max_kv_blk; k0 += BKV) {
                    int32_t bkv = std::min(BKV, max_kv_blk - k0);
                    // Pack K_blk, V_blk [bkv, head_dim]
                    for (int32_t j = 0; j < bkv; ++j) {
                        const float* kp = k + ((b * seq_kv + k0 + j) * n_kv_heads + kvh) * head_dim;
                        const float* vp = v + ((b * seq_kv + k0 + j) * n_kv_heads + kvh) * head_dim;
                        std::memcpy(k_blk.data() + static_cast<size_t>(j) * head_dim, kp, sizeof(float) * head_dim);
                        std::memcpy(v_blk.data() + static_cast<size_t>(j) * head_dim, vp, sizeof(float) * head_dim);
                    }

                    // S = scale * Q_blk @ K_blk^T  -> [bq, bkv]
                    cblas_sgemm(
                        CblasRowMajor, CblasNoTrans, CblasTrans,
                        bq, bkv, head_dim,
                        scale, q_blk.data(), head_dim, k_blk.data(), head_dim,
                        0.0f, s_blk.data(), bkv
                    );

                    // Causal mask + online softmax per query row
                    for (int32_t i = 0; i < bq; ++i) {
                        int32_t q_pos = pos_offset + q0 + i;
                        float* s_row = s_blk.data() + static_cast<size_t>(i) * bkv;
                        int32_t valid = std::min(bkv, std::max(0, q_pos - k0 + 1));
                        float blk_max = -1e30f;
                        for (int32_t j = 0; j < valid; ++j) {
                            if (s_row[j] > blk_max) blk_max = s_row[j];
                        }
                        float new_m = std::max(row_m[i], blk_max);
                        float alpha = std::exp(row_m[i] - new_m);
                        float sum_p = 0.0f;
                        for (int32_t j = 0; j < valid; ++j) {
                            float p = std::exp(s_row[j] - new_m);
                            s_row[j] = p;
                            sum_p += p;
                        }
                        for (int32_t j = valid; j < bkv; ++j) {
                            s_row[j] = 0.0f;
                        }
                        if (alpha != 1.0f) {
                            float* o_row = o_blk.data() + static_cast<size_t>(i) * head_dim;
                            for (int32_t d = 0; d < head_dim; ++d) o_row[d] *= alpha;
                        }
                        row_l[i] = row_l[i] * alpha + sum_p;
                        row_m[i] = new_m;
                    }

                    // O_blk += P @ V_blk  -> [bq, head_dim]
                    cblas_sgemm(
                        CblasRowMajor, CblasNoTrans, CblasNoTrans,
                        bq, head_dim, bkv,
                        1.0f, s_blk.data(), bkv, v_blk.data(), head_dim,
                        1.0f, o_blk.data(), head_dim
                    );
                }

                // Normalize and write out
                for (int32_t i = 0; i < bq; ++i) {
                    float inv_l = (row_l[i] > 0.0f) ? (1.0f / row_l[i]) : 0.0f;
                    const float* o_row = o_blk.data() + static_cast<size_t>(i) * head_dim;
                    float* dst = out + ((b * seq_q + q0 + i) * n_heads + h) * head_dim;
                    for (int32_t d = 0; d < head_dim; ++d) {
                        dst[d] = o_row[d] * inv_l;
                    }
                    if (lse) {
                        lse[(b * n_heads + h) * seq_q + q0 + i] = row_m[i] + std::log(std::max(row_l[i], 1e-30f));
                    }
                }
            }
        }, 2);
        return;
    }
#endif

    int32_t total_qh = batch * seq_q * n_heads;

    global_pool().parallel_for(total_qh, [&](int32_t idx0, int32_t idx1) {
        std::vector<float> acc(static_cast<size_t>(head_dim), 0.0f);
        for (int32_t idx = idx0; idx < idx1; ++idx) {
            int32_t h = idx % n_heads;
            int32_t tmp = idx / n_heads;
            int32_t sq = tmp % seq_q;
            int32_t b = tmp / seq_q;
            int32_t kvh = h / group_size;

            int32_t max_kv = std::min(seq_kv - 1, pos_offset + sq);
            const float* q_ptr = q + ((b * seq_q + sq) * n_heads + h) * head_dim;
            float* o_ptr = out + ((b * seq_q + sq) * n_heads + h) * head_dim;

            float m = -1e30f;
            float l = 0.0f;
            std::fill(acc.begin(), acc.end(), 0.0f);

            for (int32_t skv = 0; skv <= max_kv; ++skv) {
                const float* k_ptr = k + ((b * seq_kv + skv) * n_kv_heads + kvh) * head_dim;
                const float* v_ptr = v + ((b * seq_kv + skv) * n_kv_heads + kvh) * head_dim;
                float score = dot_f32(q_ptr, k_ptr, head_dim) * scale;

                float new_m = std::max(m, score);
                float exp_old = std::exp(m - new_m);
                float exp_cur = std::exp(score - new_m);
                l = l * exp_old + exp_cur;
                for (int32_t d = 0; d < head_dim; ++d) {
                    acc[d] = acc[d] * exp_old + exp_cur * v_ptr[d];
                }
                m = new_m;
            }

            float inv_l = (l > 0.0f) ? (1.0f / l) : 0.0f;
            for (int32_t d = 0; d < head_dim; ++d) {
                o_ptr[d] = acc[d] * inv_l;
            }
            if (lse) {
                lse[(b * n_heads + h) * seq_q + sq] = m + std::log(std::max(l, 1e-30f));
            }
        }
    }, 2);
}

void hsf_causal_gqa_bwd(
    const float* q,
    const float* k,
    const float* v,
    const float* out,
    const float* lse,
    const float* dout,
    float* dq,
    float* dk,
    float* dv,
    int32_t batch,
    int32_t seq_q,
    int32_t seq_kv,
    int32_t n_heads,
    int32_t n_kv_heads,
    int32_t head_dim,
    int32_t pos_offset,
    float scale
) {
    int32_t group_size = n_heads / n_kv_heads;
    int32_t total_bh = batch * n_kv_heads;

    // Parallelize over (batch, kv_head) so dk/dv writes are completely race-free!
    global_pool().parallel_for(total_bh, [&](int32_t bh0, int32_t bh1) {
        std::vector<float> d_vec(static_cast<size_t>(seq_q), 0.0f);
        for (int32_t bh = bh0; bh < bh1; ++bh) {
            int32_t b = bh / n_kv_heads;
            int32_t kvh = bh % n_kv_heads;

            for (int32_t g = 0; g < group_size; ++g) {
                int32_t h = kvh * group_size + g;
                // Precompute D_i = sum_d(out_i[d] * dout_i[d])
                for (int32_t sq = 0; sq < seq_q; ++sq) {
                    const float* o_ptr = out + ((b * seq_q + sq) * n_heads + h) * head_dim;
                    const float* do_ptr = dout + ((b * seq_q + sq) * n_heads + h) * head_dim;
                    d_vec[sq] = dot_f32(o_ptr, do_ptr, head_dim);
                }

                for (int32_t sq = 0; sq < seq_q; ++sq) {
                    int32_t max_kv = std::min(seq_kv - 1, pos_offset + sq);
                    const float* q_ptr = q + ((b * seq_q + sq) * n_heads + h) * head_dim;
                    const float* do_ptr = dout + ((b * seq_q + sq) * n_heads + h) * head_dim;
                    float* dq_ptr = dq + ((b * seq_q + sq) * n_heads + h) * head_dim;
                    float lse_i = lse[(b * n_heads + h) * seq_q + sq];
                    float D_i = d_vec[sq];

                    for (int32_t skv = 0; skv <= max_kv; ++skv) {
                        const float* k_ptr = k + ((b * seq_kv + skv) * n_kv_heads + kvh) * head_dim;
                        const float* v_ptr = v + ((b * seq_kv + skv) * n_kv_heads + kvh) * head_dim;
                        float* dk_ptr = dk + ((b * seq_kv + skv) * n_kv_heads + kvh) * head_dim;
                        float* dv_ptr = dv + ((b * seq_kv + skv) * n_kv_heads + kvh) * head_dim;

                        float score = dot_f32(q_ptr, k_ptr, head_dim) * scale;
                        float p = std::exp(score - lse_i);
                        float dp = dot_f32(do_ptr, v_ptr, head_dim);
                        float ds = p * (dp - D_i) * scale;

                        axpy_f32(p, do_ptr, dv_ptr, head_dim);
                        axpy_f32(ds, k_ptr, dq_ptr, head_dim);
                        axpy_f32(ds, q_ptr, dk_ptr, head_dim);
                    }
                }
            }
        }
    });
}

void hsf_cross_entropy_fwd_bwd(
    const float* logits,
    const int32_t* targets,
    float* dlogits,
    float* loss_out,
    int32_t* valid_count_out,
    int32_t rows,
    int32_t vocab_size,
    int32_t ignore_index
) {
#if defined(HELIUM_USE_CUDA)
    if (g_backend.load(std::memory_order_relaxed) == 2 && hsf_cuda_available() && rows * vocab_size >= 262144) {
        if (hsf_cuda_cross_entropy_fwd_bwd(logits, targets, dlogits, loss_out, valid_count_out, rows, vocab_size, ignore_index)) return;
    }
#endif
    int32_t valid_count = 0;
    for (int32_t r = 0; r < rows; ++r) {
        if (targets[r] != ignore_index && targets[r] >= 0 && targets[r] < vocab_size) {
            valid_count++;
        }
    }
    if (valid_count_out) *valid_count_out = valid_count;
    if (valid_count == 0) {
        if (loss_out) *loss_out = 0.0f;
        if (dlogits) {
            std::memset(dlogits, 0, sizeof(float) * static_cast<size_t>(rows) * static_cast<size_t>(vocab_size));
        }
        return;
    }

    std::atomic<double> total_loss{0.0};
    float inv_valid = 1.0f / static_cast<float>(valid_count);

    global_pool().parallel_for(rows, [&](int32_t r0, int32_t r1) {
        double local_loss = 0.0;
        for (int32_t r = r0; r < r1; ++r) {
            int32_t t = targets[r];
            const float* row = logits + static_cast<size_t>(r) * vocab_size;
            float* drow = dlogits ? (dlogits + static_cast<size_t>(r) * vocab_size) : nullptr;

            if (t == ignore_index || t < 0 || t >= vocab_size) {
                if (drow) {
                    std::memset(drow, 0, sizeof(float) * static_cast<size_t>(vocab_size));
                }
                continue;
            }

            float max_val = -1e30f;
            for (int32_t v = 0; v < vocab_size; ++v) {
                if (row[v] > max_val) max_val = row[v];
            }

            double sum_exp = 0.0;
            for (int32_t v = 0; v < vocab_size; ++v) {
                sum_exp += std::exp(static_cast<double>(row[v] - max_val));
            }
            double log_sum_exp = static_cast<double>(max_val) + std::log(sum_exp);
            local_loss += log_sum_exp - static_cast<double>(row[t]);

            if (drow) {
                for (int32_t v = 0; v < vocab_size; ++v) {
                    float prob = static_cast<float>(std::exp(static_cast<double>(row[v]) - log_sum_exp));
                    drow[v] = (prob - (v == t ? 1.0f : 0.0f)) * inv_valid;
                }
            }
        }
        double expected = total_loss.load(std::memory_order_relaxed);
        while (!total_loss.compare_exchange_weak(expected, expected + local_loss, std::memory_order_relaxed)) {}
    });

    if (loss_out) {
        *loss_out = static_cast<float>(total_loss.load() / static_cast<double>(valid_count));
    }
}

void hsf_adamw_step(
    float* param,
    const float* grad,
    float* m,
    float* v,
    int32_t n,
    float lr,
    float beta1,
    float beta2,
    float eps,
    float weight_decay,
    float bc1,
    float bc2,
    float grad_scale
) {
#if defined(HELIUM_USE_CUDA)
    if (g_backend.load(std::memory_order_relaxed) == 2 && hsf_cuda_available() && n >= 262144) {
        if (hsf_cuda_adamw_step(param, grad, m, v, n, lr, beta1, beta2, eps, weight_decay, bc1, bc2, grad_scale)) return;
    }
#endif
    float one_minus_b1 = 1.0f - beta1;
    float one_minus_b2 = 1.0f - beta2;
    global_pool().parallel_for(n, [&](int32_t i0, int32_t i1) {
        for (int32_t i = i0; i < i1; ++i) {
            float g = grad[i] * grad_scale;
            float mi = beta1 * m[i] + one_minus_b1 * g;
            float vi = beta2 * v[i] + one_minus_b2 * g * g;
            m[i] = mi;
            v[i] = vi;
            float m_hat = mi / bc1;
            float v_hat = vi / bc2;
            float p = param[i];
            p -= lr * (m_hat / (std::sqrt(v_hat) + eps) + weight_decay * p);
            param[i] = p;
        }
    });
}

void hsf_vec_add(const float* a, const float* b, float* out, int32_t n) {
    global_pool().parallel_for(n, [&](int32_t i0, int32_t i1) {
        for (int32_t i = i0; i < i1; ++i) {
            out[i] = a[i] + b[i];
        }
    });
}

void hsf_vec_axpy(float alpha, const float* x, float* y, int32_t n) {
    global_pool().parallel_for(n, [&](int32_t i0, int32_t i1) {
        axpy_f32(alpha, x + i0, y + i0, i1 - i0);
    });
}

} // extern "C"

// QLoRA / MoE CUDA entry points (helium_qlora.cu) are unavailable without the `cuda` feature:
// compute calls report 0 ("unsupported"), memory helpers fail.
#if !defined(HELIUM_USE_CUDA)
#include "helium_qlora_api.h"
extern "C" {
int32_t hsf_nf4_linear_fwd(const float*, const uint8_t*, const float*, float*, int32_t, int32_t, int32_t, int32_t) { return 0; }
int32_t hsf_nf4_linear_bwd(const float*, const uint8_t*, const float*, float*, int32_t, int32_t, int32_t, int32_t) { return 0; }
int32_t hsf_lora_fwd(const float*, const float*, const float*, float*, float*, int32_t, int32_t, int32_t, int32_t, float) { return 0; }
int32_t hsf_lora_bwd(const float*, const float*, const float*, const float*, const float*, float*, float*, float*, float*,
                     int32_t, int32_t, int32_t, int32_t, float) { return 0; }
uint64_t hsf_moe_workspace_bytes(const HsfMoeWeights*, int32_t) { return 0; }
int32_t hsf_moe_workspace_carve(const HsfMoeWeights*, int32_t, void*, HsfMoeWorkspace*) { return -1; }
int32_t hsf_moe_forward(const HsfMoeWeights*, const HsfMoeWorkspace*, const float*, float*, int32_t, int32_t) { return 0; }
int32_t hsf_moe_backward(const HsfMoeWeights*, const HsfMoeWorkspace*, const float*, float*, int32_t, int32_t) { return 0; }
void* hsf_ql_dev_alloc(uint64_t) { return nullptr; }
void hsf_ql_dev_free(void*) {}
int32_t hsf_ql_h2d(void*, const void*, uint64_t) { return -1; }
int32_t hsf_ql_d2h(void*, const void*, uint64_t) { return -1; }
int32_t hsf_ql_memset(void*, int32_t, uint64_t) { return -1; }
int32_t hsf_ql_sync(void) { return -1; }
int32_t hsf_qlora_selftest(uint64_t, float*) { return 0; }
int32_t hsf_qlora_bench(int32_t, int32_t, int32_t, int32_t, int32_t, int32_t, int32_t, int32_t, int32_t, float*) { return 0; }
int32_t hsf_qlora_bench_moe(int32_t, int32_t, int32_t, int32_t, int32_t, int32_t, int32_t, float*) { return 0; }
}
#endif

// ---- Qwen3-MoE GPU training runtime (helium_moe_ops.cu, C ABI helium_moe_ops_api.h): stubs without
// the `cuda` feature (no devices; compute calls report 0 = "unsupported").
#if !defined(HELIUM_USE_CUDA)
#include "helium_moe_ops_api.h"
extern "C" {
int32_t hsf_mo_device_count(void) { return 0; }
int32_t hsf_mo_set_device(int32_t) { return -1; }
int32_t hsf_mo_get_device(void) { return -1; }
int32_t hsf_mo_device_info(int32_t, int32_t*, int32_t*, uint64_t*, uint64_t*) { return -1; }
int32_t hsf_mo_copy_d2d(void*, const void*, uint64_t) { return -1; }
int32_t hsf_mo_copy_peer(void*, int32_t, const void*, int32_t, uint64_t) { return -1; }
int32_t hsf_mo_embed(const uint16_t*, const int32_t*, float*, int32_t, int32_t, int32_t) { return 0; }
int32_t hsf_mo_rmsnorm_fwd(const float*, const float*, float*, int32_t, int32_t, float) { return 0; }
int32_t hsf_mo_rmsnorm_bwd(const float*, const float*, const float*, float*, int32_t, int32_t, float, int32_t) { return 0; }
int32_t hsf_mo_headnorm_rope_fwd(const float*, const float*, const float*, const float*, float*, int32_t, int32_t, int32_t, int32_t, float) { return 0; }
int32_t hsf_mo_headnorm_rope_bwd(const float*, const float*, const float*, const float*, const float*, float*, int32_t, int32_t, int32_t, int32_t, float) { return 0; }
int32_t hsf_mo_add_bias(float*, const float*, int32_t, int32_t) { return 0; }
int32_t hsf_mo_swiglu_fwd(const float*, const float*, float*, int64_t) { return 0; }
int32_t hsf_mo_swiglu_bwd(const float*, const float*, const float*, float*, float*, int64_t) { return 0; }
int32_t hsf_mo_attn_fwd(const float*, const float*, const float*, float*, float*, int32_t, int32_t, int32_t, int32_t, int32_t, float, const int32_t*) { return 0; }
int32_t hsf_mo_attn_bwd(const float*, const float*, const float*, const float*, const float*, const float*, float*, float*, float*, float*,
                        int32_t, int32_t, int32_t, int32_t, int32_t, float, const int32_t*) { return 0; }
int32_t hsf_mo_lm_logits(const float*, const uint16_t*, float*, uint16_t*, int32_t, int32_t, int32_t) { return 0; }
int32_t hsf_mo_lm_dx(const float*, const uint16_t*, float*, uint16_t*, int32_t, int32_t, int32_t, int32_t) { return 0; }
int32_t hsf_mo_ce_rows(float*, const int32_t*, const float*, float*, float*, int32_t, int32_t, int32_t) { return 0; }
int32_t hsf_mo_sumsq(const float*, int64_t, double*, double*) { return 0; }
int32_t hsf_mo_adamw(float*, const float*, float*, float*, int64_t, float, float, float, float, float, float, float, float) { return 0; }
int32_t hsf_mo_selftest(uint64_t, float*) { return 0; }
}
#endif

// ---- GPU inference kernels (helium_decode.cu, C ABI helium_decode_api.h): paged KV cache, decode /
// prefill attention, sampling. Stubs without the `cuda` feature (compute calls report 0 = unsupported).
#if !defined(HELIUM_USE_CUDA)
#include "helium_decode_api.h"
extern "C" {
int32_t hsf_rope_norm_inplace(float*, int64_t, const HsfAttnBatch*, int32_t, int32_t, const float*, float, const float*) { return 0; }
int32_t hsf_kv_append(const HsfKvCache*, const HsfAttnBatch*, const float*, int64_t, const float*, int64_t, const float*, float, const float*) { return 0; }
int32_t hsf_rope_append(float*, int64_t, int32_t, const float*, const HsfKvCache*, const HsfAttnBatch*, const float*, int64_t, const float*, int64_t,
                        const float*, float, const float*) { return 0; }
int32_t hsf_graph_begin(void) { return 0; }
uint64_t hsf_graph_end(void) { return 0; }
int32_t hsf_graph_launch(uint64_t) { return -1; }
void hsf_graph_free(uint64_t) {}
int32_t hsf_kv_copy_pages(const HsfKvCache*, const int32_t*, const int32_t*, int32_t) { return 0; }
int32_t hsf_attn_pick_splits(int32_t, int32_t, int32_t, int32_t) { return 1; }
uint64_t hsf_attn_workspace_bytes(int32_t n_q, int32_t n_heads, int32_t head_dim, int32_t num_splits) {
    if (n_q < 0 || n_heads <= 0 || head_dim <= 0 || num_splits <= 1) return 0;
    return static_cast<uint64_t>(n_q) * n_heads * num_splits * (head_dim + 2) * sizeof(float);
}
int32_t hsf_attn_decode(const HsfKvCache*, const HsfAttnBatch*, const float*, int64_t, float*, int64_t, float*, int32_t, float, int32_t, void*, uint64_t) { return 0; }
int32_t hsf_attn_prefill(const HsfKvCache*, const HsfAttnBatch*, const float*, int64_t, float*, int64_t, float*, int32_t, float) { return 0; }
int32_t hsf_sample(const float*, int64_t, int32_t, int32_t, const HsfSampleParams*, const int32_t*, int32_t, const int32_t*, const int32_t*,
                   const int32_t*, int32_t*, float*, float*, int32_t*, int32_t) { return 0; }
int32_t hsf_token_logprobs(const float*, int64_t, int32_t, int32_t, const int32_t*, float, float*) { return 0; }
int32_t hsf_decode_selftest(uint64_t, float*) { return 0; }
int32_t hsf_decode_bench(int32_t, int32_t, int32_t, int32_t, int32_t, int32_t, int32_t, int32_t, float* ms_out) {
    if (ms_out) for (int i = 0; i < 8; ++i) ms_out[i] = -1.0f;
    return 0;
}
}
#endif
// ---- expert LoRA on the MoE path (helium_moe_ops.cu): stubs without the `cuda` feature.
#if !defined(HELIUM_USE_CUDA)
extern "C" {
uint64_t hsf_mo_moe_lora_ws_bytes(const HsfMoeWeights*, int32_t, int32_t) { return 0; }
int32_t hsf_mo_moe_lora_forward(const HsfMoeWeights*, const HsfMoeWorkspace*, const HsfMoeLora*, void*, const float*, float*, int32_t, int32_t) { return 0; }
int32_t hsf_mo_moe_lora_backward(const HsfMoeWeights*, const HsfMoeWorkspace*, const HsfMoeLora*, void*, const float*, const float*, float*, int32_t, int32_t) {
    return 0;
}
int32_t hsf_mo_moe_lora_selftest(uint64_t, float*) { return 0; }
}
#endif
// ---- stream infrastructure (helium_stream.h, implemented in helium_moe_ops.cu): stubs without CUDA.
#if !defined(HELIUM_USE_CUDA)
#include "helium_stream.h"
extern "C" {
void* hsf_get_stream(void) { return nullptr; }
void hsf_set_stream(void*) {}
void* hsf_device_stream(int32_t) { return nullptr; }
int32_t hsf_stream_sync(void*) { return 0; }
int32_t hsf_stream_wait(void*, void*) { return 0; }
int32_t hsf_mo_copy_peer_async(void*, int32_t, const void*, int32_t, uint64_t) { return -1; }
int32_t hsf_mo_h2d_async(void*, const void*, uint64_t) { return -1; }
int32_t hsf_mo_d2h(void*, const void*, uint64_t) { return -1; }
int32_t hsf_mo_memset_async(void*, int32_t, uint64_t) { return -1; }
}
#endif
