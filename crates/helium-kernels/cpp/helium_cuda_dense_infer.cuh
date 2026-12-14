// 100% GPU-resident CUDA inference runner for dense quantized Transformers (GGUF Q4_K / Q6_K / FP32).
// Included at the end of helium_cuda.cu so it directly reuses Q4_K/Q6_K, RMSNorm, RoPE, SwiGLU,
// batched cuBLAS Tensor Core FlashAttention, and Split-K decode attention kernels with ZERO
// host<->device PCIe round-trips between layers.
#pragma once

#include <vector>

namespace {

enum DenseWeightKind : int32_t {
    DENSE_W_F32 = 0,
    DENSE_W_Q4K = 1,
    DENSE_W_Q6K = 2,
};

struct GpuDenseWeight {
    int32_t kind = DENSE_W_F32;
    void* d_ptr = nullptr;
    int32_t out_dim = 0;
    int32_t in_dim = 0;
};

struct GpuDenseLayer {
    float* d_attn_norm = nullptr;
    float* d_ffn_norm = nullptr;
    float* d_bq = nullptr;
    float* d_bk = nullptr;
    float* d_bv = nullptr;
    float* d_q_norm = nullptr;
    float* d_k_norm = nullptr;
    GpuDenseWeight wq, wk, wv, wo, w_gate, w_up, w_down;
    float* d_k_cache = nullptr;
    float* d_v_cache = nullptr;
    int32_t kv_cap_tokens = 0;
};

__global__ void dense_add_bias_rows_kernel(float* x, const float* bias, int rows, int dim) {
    int total = rows * dim;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < total) {
        x[idx] += bias[idx % dim];
    }
}

__global__ void dense_add_residual_kernel(float* dst, const float* src, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        dst[idx] += src[idx];
    }
}

__global__ void dense_copy_kv_append_kernel(
    float* dst_cache, const float* src, int pos_offset, int seq_q, int kv_dim
) {
    int total = seq_q * kv_dim;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < total) {
        size_t dst_off = static_cast<size_t>(pos_offset) * static_cast<size_t>(kv_dim) + static_cast<size_t>(idx);
        dst_cache[dst_off] = src[idx];
    }
}

struct GpuDenseRunner {
    int32_t n_layers = 0;
    int32_t dim = 0;
    int32_t hidden_dim = 0;
    int32_t n_heads = 0;
    int32_t n_kv_heads = 0;
    int32_t head_dim = 0;
    int32_t vocab_size = 0;
    int32_t max_seq_len = 0;
    float rms_eps = 1e-5f;
    float rope_theta = 10000.0f;

    cublasHandle_t cublas = nullptr;
    std::vector<GpuDenseLayer> layers;
    float* d_final_norm = nullptr;
    GpuDenseWeight lm_head;

    // Persistent activation & attention scratch buffers (grown on demand for chunk seq_q)
    int32_t max_chunk = 0;
    float* d_x = nullptr;
    float* d_norm = nullptr;
    float* d_q = nullptr;
    float* d_q_tmp = nullptr;
    float* d_k = nullptr;
    float* d_k_tmp = nullptr;
    float* d_v = nullptr;
    float* d_attn_out = nullptr;
    float* d_proj_out = nullptr;
    float* d_gate = nullptr;
    float* d_up = nullptr;
    float* d_swiglu = nullptr;
    float* d_w_tile = nullptr;
    size_t w_tile_elems = 0;

    // FlashAttention + Split-K scratch
    float* d_qh = nullptr;
    float* d_oh = nullptr;
    float* d_kt = nullptr;
    float* d_vt = nullptr;
    float* d_s = nullptr;
    float* d_rm = nullptr;
    float* d_rl = nullptr;
    float* d_so = nullptr;
    float* d_sm = nullptr;
    float* d_sl = nullptr;
    float* d_logits = nullptr;

    static constexpr int32_t TILE_N = 1024;
    static constexpr int32_t FLASH_BKV = 512;
    static constexpr int32_t MAX_SPLITS = 32;

    ~GpuDenseRunner() {
        auto free_w = [](GpuDenseWeight& w) {
            if (w.d_ptr) { cudaFree(w.d_ptr); w.d_ptr = nullptr; }
        };
        for (auto& l : layers) {
            if (l.d_attn_norm) cudaFree(l.d_attn_norm);
            if (l.d_ffn_norm) cudaFree(l.d_ffn_norm);
            if (l.d_bq) cudaFree(l.d_bq);
            if (l.d_bk) cudaFree(l.d_bk);
            if (l.d_bv) cudaFree(l.d_bv);
            if (l.d_q_norm) cudaFree(l.d_q_norm);
            if (l.d_k_norm) cudaFree(l.d_k_norm);
            free_w(l.wq); free_w(l.wk); free_w(l.wv); free_w(l.wo);
            free_w(l.w_gate); free_w(l.w_up); free_w(l.w_down);
            if (l.d_k_cache) cudaFree(l.d_k_cache);
            if (l.d_v_cache) cudaFree(l.d_v_cache);
        }
        if (d_final_norm) cudaFree(d_final_norm);
        free_w(lm_head);
        free_scratch();
        if (d_w_tile) cudaFree(d_w_tile);
        if (d_so) cudaFree(d_so);
        if (d_sm) cudaFree(d_sm);
        if (d_sl) cudaFree(d_sl);
        if (d_logits) cudaFree(d_logits);
        if (cublas) cublasDestroy(cublas);
    }

    void free_scratch() {
        float** ptrs[] = {
            &d_x, &d_norm, &d_q, &d_q_tmp, &d_k, &d_k_tmp, &d_v,
            &d_attn_out, &d_proj_out, &d_gate, &d_up, &d_swiglu,
            &d_qh, &d_oh, &d_kt, &d_vt, &d_s, &d_rm, &d_rl
        };
        for (auto* p : ptrs) {
            if (*p) { cudaFree(*p); *p = nullptr; }
        }
        max_chunk = 0;
    }

    bool ensure_scratch(int32_t seq_q) {
        if (!d_logits) {
            if (cudaMalloc(&d_logits, static_cast<size_t>(vocab_size) * sizeof(float)) != cudaSuccess) return false;
        }
        if (!d_so) {
            size_t so_n = static_cast<size_t>(n_heads) * MAX_SPLITS * head_dim;
            size_t sm_n = static_cast<size_t>(n_heads) * MAX_SPLITS;
            if (cudaMalloc(&d_so, so_n * sizeof(float)) != cudaSuccess ||
                cudaMalloc(&d_sm, sm_n * sizeof(float)) != cudaSuccess ||
                cudaMalloc(&d_sl, sm_n * sizeof(float)) != cudaSuccess) return false;
        }
        if (seq_q <= max_chunk) return true;
        free_scratch();
        int32_t cap = std::max(seq_q, 512);
        size_t q_dim = static_cast<size_t>(n_heads) * head_dim;
        size_t kv_dim = static_cast<size_t>(n_kv_heads) * head_dim;
        auto alloc_f = [](float*& ptr, size_t n) -> bool {
            return cudaMalloc(&ptr, std::max<size_t>(n, 1) * sizeof(float)) == cudaSuccess;
        };
        if (!alloc_f(d_x, static_cast<size_t>(cap) * dim) ||
            !alloc_f(d_norm, static_cast<size_t>(cap) * dim) ||
            !alloc_f(d_q, static_cast<size_t>(cap) * q_dim) ||
            !alloc_f(d_q_tmp, static_cast<size_t>(cap) * q_dim) ||
            !alloc_f(d_k, static_cast<size_t>(cap) * kv_dim) ||
            !alloc_f(d_k_tmp, static_cast<size_t>(cap) * kv_dim) ||
            !alloc_f(d_v, static_cast<size_t>(cap) * kv_dim) ||
            !alloc_f(d_attn_out, static_cast<size_t>(cap) * q_dim) ||
            !alloc_f(d_proj_out, static_cast<size_t>(cap) * dim) ||
            !alloc_f(d_gate, static_cast<size_t>(cap) * hidden_dim) ||
            !alloc_f(d_up, static_cast<size_t>(cap) * hidden_dim) ||
            !alloc_f(d_swiglu, static_cast<size_t>(cap) * hidden_dim) ||
            !alloc_f(d_qh, static_cast<size_t>(n_heads) * cap * head_dim) ||
            !alloc_f(d_oh, static_cast<size_t>(n_heads) * cap * head_dim) ||
            !alloc_f(d_kt, static_cast<size_t>(n_kv_heads) * FLASH_BKV * head_dim) ||
            !alloc_f(d_vt, static_cast<size_t>(n_kv_heads) * FLASH_BKV * head_dim) ||
            !alloc_f(d_s, static_cast<size_t>(n_heads) * cap * FLASH_BKV) ||
            !alloc_f(d_rm, static_cast<size_t>(n_heads) * cap) ||
            !alloc_f(d_rl, static_cast<size_t>(n_heads) * cap)) {
            free_scratch();
            return false;
        }
        max_chunk = cap;
        return true;
    }

    bool ensure_w_tile(int32_t out_dim, int32_t in_dim) {
        size_t need = static_cast<size_t>(std::min(TILE_N, out_dim)) * static_cast<size_t>(in_dim);
        if (need <= w_tile_elems && d_w_tile) return true;
        if (d_w_tile) cudaFree(d_w_tile);
        d_w_tile = nullptr;
        w_tile_elems = 0;
        if (cudaMalloc(&d_w_tile, need * sizeof(float)) != cudaSuccess) return false;
        w_tile_elems = need;
        return true;
    }

    bool ensure_kv_cap(GpuDenseLayer& l, int32_t needed_tokens) {
        if (needed_tokens <= l.kv_cap_tokens) return true;
        int32_t new_cap = l.kv_cap_tokens > 0 ? l.kv_cap_tokens : 1024;
        while (new_cap < needed_tokens) new_cap *= 2;
        if (new_cap > max_seq_len) new_cap = max_seq_len;
        if (new_cap < needed_tokens) return false;
        size_t kv_dim = static_cast<size_t>(n_kv_heads) * head_dim;
        size_t bytes = static_cast<size_t>(new_cap) * kv_dim * sizeof(float);
        float* new_k = nullptr;
        float* new_v = nullptr;
        if (cudaMalloc(&new_k, bytes) != cudaSuccess || cudaMalloc(&new_v, bytes) != cudaSuccess) {
            if (new_k) cudaFree(new_k);
            if (new_v) cudaFree(new_v);
            return false;
        }
        if (l.kv_cap_tokens > 0 && l.d_k_cache && l.d_v_cache) {
            size_t old_bytes = static_cast<size_t>(l.kv_cap_tokens) * kv_dim * sizeof(float);
            cudaMemcpy(new_k, l.d_k_cache, old_bytes, cudaMemcpyDeviceToDevice);
            cudaMemcpy(new_v, l.d_v_cache, old_bytes, cudaMemcpyDeviceToDevice);
        }
        if (l.d_k_cache) cudaFree(l.d_k_cache);
        if (l.d_v_cache) cudaFree(l.d_v_cache);
        l.d_k_cache = new_k;
        l.d_v_cache = new_v;
        l.kv_cap_tokens = new_cap;
        return true;
    }

    static bool upload_f32_vec(const float* src, size_t n, float*& dst) {
        if (!src || n == 0) { dst = nullptr; return true; }
        if (cudaMalloc(&dst, n * sizeof(float)) != cudaSuccess) { dst = nullptr; return false; }
        if (cudaMemcpy(dst, src, n * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess) {
            cudaFree(dst); dst = nullptr; return false;
        }
        return true;
    }

    static bool upload_weight(int32_t kind, const void* src, int32_t out_dim, int32_t in_dim, GpuDenseWeight& w) {
        w.kind = kind;
        w.out_dim = out_dim;
        w.in_dim = in_dim;
        size_t bytes = 0;
        if (kind == DENSE_W_F32) {
            bytes = static_cast<size_t>(out_dim) * static_cast<size_t>(in_dim) * sizeof(float);
        } else if (kind == DENSE_W_Q4K) {
            if ((in_dim % 256) != 0) return false;
            bytes = static_cast<size_t>(out_dim) * static_cast<size_t>(in_dim / 256) * 144ULL;
        } else if (kind == DENSE_W_Q6K) {
            if ((in_dim % 256) != 0) return false;
            bytes = static_cast<size_t>(out_dim) * static_cast<size_t>(in_dim / 256) * 210ULL;
        } else {
            return false;
        }
        if (cudaMalloc(&w.d_ptr, bytes) != cudaSuccess) { w.d_ptr = nullptr; return false; }
        if (cudaMemcpy(w.d_ptr, src, bytes, cudaMemcpyHostToDevice) != cudaSuccess) {
            cudaFree(w.d_ptr); w.d_ptr = nullptr; return false;
        }
        return true;
    }

    bool linear_gpu(const GpuDenseWeight& w, const float* d_in, float* d_out, int32_t m) {
        const float alpha = 1.0f;
        const float beta = 0.0f;
        if (w.kind == DENSE_W_F32) {
            cublasGemmEx(
                cublas, CUBLAS_OP_T, CUBLAS_OP_N,
                w.out_dim, m, w.in_dim,
                &alpha,
                w.d_ptr, CUDA_R_32F, w.in_dim,
                d_in, CUDA_R_32F, w.in_dim,
                &beta,
                d_out, CUDA_R_32F, w.out_dim,
                CUBLAS_COMPUTE_32F_FAST_16BF,
                CUBLAS_GEMM_DEFAULT_TENSOR_OP
            );
            return true;
        }
        int32_t blocks_per_row = w.in_dim / 256;
        const uint8_t* d_blocks = static_cast<const uint8_t*>(w.d_ptr);
        if (m < 8) {
            dim3 grid((w.out_dim + 3) / 4, m);
            dim3 block(32, 4);
            if (w.kind == DENSE_W_Q4K) {
                q4k_matvec_kernel<<<grid, block>>>(d_blocks, d_in, d_out, m, w.out_dim, w.in_dim, blocks_per_row);
            } else {
                q6k_matvec_kernel<<<grid, block>>>(d_blocks, d_in, d_out, m, w.out_dim, w.in_dim, blocks_per_row);
            }
            return true;
        }
        if (!ensure_w_tile(w.out_dim, w.in_dim)) return false;
        for (int32_t n0 = 0; n0 < w.out_dim; n0 += TILE_N) {
            int32_t tn = std::min(TILE_N, w.out_dim - n0);
            int32_t total_sb = tn * blocks_per_row;
            if (w.kind == DENSE_W_Q4K) {
                q4k_dequant_rows_kernel<<<total_sb, 32>>>(d_blocks, d_w_tile, n0, tn, blocks_per_row);
            } else {
                q6k_dequant_rows_kernel<<<total_sb, 32>>>(d_blocks, d_w_tile, n0, tn, blocks_per_row);
            }
            cublasGemmEx(
                cublas, CUBLAS_OP_T, CUBLAS_OP_N,
                tn, m, w.in_dim,
                &alpha,
                d_w_tile, CUDA_R_32F, w.in_dim,
                d_in, CUDA_R_32F, w.in_dim,
                &beta,
                d_out + n0, CUDA_R_32F, w.out_dim,
                CUBLAS_COMPUTE_32F_FAST_16BF,
                CUBLAS_GEMM_DEFAULT_TENSOR_OP
            );
        }
        return true;
    }

    void attention_gpu(const GpuDenseLayer& l, int32_t seq_q, int32_t pos_offset, int32_t seq_kv) {
        float scale = 1.0f / sqrtf(static_cast<float>(head_dim));
        if (seq_q == 1 && seq_kv >= 128 && head_dim <= 256) {
            int num_splits = (seq_kv >= 2048) ? 32 : 16;
            dim3 grid(n_heads, num_splits);
            causal_gqa_decode_splitk_kernel<<<grid, 32>>>(
                d_q, l.d_k_cache, l.d_v_cache, d_so, d_sm, d_sl,
                seq_kv, n_heads, n_kv_heads, head_dim, num_splits, scale
            );
            causal_gqa_decode_reduce_kernel<<<n_heads, 32>>>(
                d_so, d_sm, d_sl, d_attn_out, n_heads, head_dim, num_splits
            );
            return;
        }
        if (seq_q >= 16 && (n_heads % n_kv_heads) == 0) {
            int32_t group_size = n_heads / n_kv_heads;
            int32_t m_g = group_size * seq_q;
            int32_t max_kv_total = std::min(seq_kv, pos_offset + seq_q);
            int total_q = seq_q * n_heads * head_dim;
            int prep_blocks = (total_q + 255) / 256;
            flash_prep_q_kernel<<<prep_blocks, 256>>>(d_q, d_qh, d_oh, d_rm, d_rl, seq_q, n_heads, head_dim);

            const float one = 1.0f;
            const float zero = 0.0f;
            int n_rows = n_heads * seq_q;
            for (int32_t k0 = 0; k0 < max_kv_total; k0 += FLASH_BKV) {
                int32_t bkv = std::min(FLASH_BKV, max_kv_total - k0);
                int total_kv = bkv * n_kv_heads * head_dim;
                int kv_blocks = (total_kv + 255) / 256;
                flash_gather_kv_tile_kernel<<<kv_blocks, 256>>>(
                    l.d_k_cache, l.d_v_cache, d_kt, d_vt, k0, bkv, n_kv_heads, head_dim
                );
                cublasGemmStridedBatchedEx(
                    cublas, CUBLAS_OP_T, CUBLAS_OP_N,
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
                cublasGemmStridedBatchedEx(
                    cublas, CUBLAS_OP_N, CUBLAS_OP_N,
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
            flash_finalize_out_kernel<<<prep_blocks, 256>>>(d_oh, d_rm, d_rl, d_attn_out, nullptr, seq_q, n_heads, head_dim);
            return;
        }
        int total_qh = seq_q * n_heads;
        causal_gqa_fwd_kernel<<<total_qh, 32>>>(
            d_q, l.d_k_cache, l.d_v_cache, d_attn_out, nullptr,
            1, seq_q, seq_kv, n_heads, n_kv_heads, head_dim, pos_offset, scale
        );
    }
};

} // namespace

extern "C" {

void* hsf_cuda_dense_create(
    int32_t n_layers, int32_t dim, int32_t hidden_dim,
    int32_t n_heads, int32_t n_kv_heads, int32_t head_dim,
    int32_t vocab_size, int32_t max_seq_len,
    float rms_eps, float rope_theta
) {
    if (hsf_cuda_available() <= 0) return nullptr;
    auto* r = new GpuDenseRunner();
    r->n_layers = n_layers;
    r->dim = dim;
    r->hidden_dim = hidden_dim;
    r->n_heads = n_heads;
    r->n_kv_heads = n_kv_heads;
    r->head_dim = head_dim;
    r->vocab_size = vocab_size;
    r->max_seq_len = max_seq_len;
    r->rms_eps = rms_eps;
    r->rope_theta = rope_theta;
    r->layers.resize(static_cast<size_t>(n_layers));
    if (cublasCreate(&r->cublas) != CUBLAS_STATUS_SUCCESS) {
        delete r;
        return nullptr;
    }
    cublasSetMathMode(r->cublas, CUBLAS_TF32_TENSOR_OP_MATH);
    return static_cast<void*>(r);
}

int32_t hsf_cuda_dense_upload_layer(
    void* handle, int32_t layer_idx,
    const float* attn_norm, const float* ffn_norm,
    const float* bq, const float* bk, const float* bv,
    const float* q_norm, const float* k_norm,
    int32_t wq_kind, const void* wq_ptr,
    int32_t wk_kind, const void* wk_ptr,
    int32_t wv_kind, const void* wv_ptr,
    int32_t wo_kind, const void* wo_ptr,
    int32_t wg_kind, const void* wg_ptr,
    int32_t wu_kind, const void* wu_ptr,
    int32_t wd_kind, const void* wd_ptr
) {
    auto* r = static_cast<GpuDenseRunner*>(handle);
    if (!r || layer_idx < 0 || layer_idx >= r->n_layers) return 0;
    auto& l = r->layers[static_cast<size_t>(layer_idx)];
    int32_t q_dim = r->n_heads * r->head_dim;
    int32_t kv_dim = r->n_kv_heads * r->head_dim;

    if (!GpuDenseRunner::upload_f32_vec(attn_norm, r->dim, l.d_attn_norm)) return 0;
    if (!GpuDenseRunner::upload_f32_vec(ffn_norm, r->dim, l.d_ffn_norm)) return 0;
    if (!GpuDenseRunner::upload_f32_vec(bq, q_dim, l.d_bq)) return 0;
    if (!GpuDenseRunner::upload_f32_vec(bk, kv_dim, l.d_bk)) return 0;
    if (!GpuDenseRunner::upload_f32_vec(bv, kv_dim, l.d_bv)) return 0;
    if (!GpuDenseRunner::upload_f32_vec(q_norm, r->head_dim, l.d_q_norm)) return 0;
    if (!GpuDenseRunner::upload_f32_vec(k_norm, r->head_dim, l.d_k_norm)) return 0;

    if (!GpuDenseRunner::upload_weight(wq_kind, wq_ptr, q_dim, r->dim, l.wq)) return 0;
    if (!GpuDenseRunner::upload_weight(wk_kind, wk_ptr, kv_dim, r->dim, l.wk)) return 0;
    if (!GpuDenseRunner::upload_weight(wv_kind, wv_ptr, kv_dim, r->dim, l.wv)) return 0;
    if (!GpuDenseRunner::upload_weight(wo_kind, wo_ptr, r->dim, q_dim, l.wo)) return 0;
    if (!GpuDenseRunner::upload_weight(wg_kind, wg_ptr, r->hidden_dim, r->dim, l.w_gate)) return 0;
    if (!GpuDenseRunner::upload_weight(wu_kind, wu_ptr, r->hidden_dim, r->dim, l.w_up)) return 0;
    if (!GpuDenseRunner::upload_weight(wd_kind, wd_ptr, r->dim, r->hidden_dim, l.w_down)) return 0;
    return 1;
}

int32_t hsf_cuda_dense_upload_head(
    void* handle, const float* final_norm,
    int32_t lm_kind, const void* lm_ptr
) {
    auto* r = static_cast<GpuDenseRunner*>(handle);
    if (!r) return 0;
    if (!GpuDenseRunner::upload_f32_vec(final_norm, r->dim, r->d_final_norm)) return 0;
    if (!GpuDenseRunner::upload_weight(lm_kind, lm_ptr, r->vocab_size, r->dim, r->lm_head)) return 0;
    return 1;
}

int32_t hsf_cuda_dense_forward_chunk(
    void* handle,
    const float* hidden_embeds,
    int32_t seq_q,
    int32_t pos_offset,
    int32_t compute_logits,
    float* logits_out
) {
    auto* r = static_cast<GpuDenseRunner*>(handle);
    if (!r || seq_q <= 0 || pos_offset < 0) return 0;
    int32_t seq_kv = pos_offset + seq_q;
    if (seq_kv > r->max_seq_len) return 0;
    if (!r->ensure_scratch(seq_q)) return 0;

    int32_t q_dim = r->n_heads * r->head_dim;
    int32_t kv_dim = r->n_kv_heads * r->head_dim;

    // Single H2D transfer for input embeddings [seq_q, dim]
    cudaMemcpy(r->d_x, hidden_embeds, static_cast<size_t>(seq_q) * r->dim * sizeof(float), cudaMemcpyHostToDevice);

    int32_t n_x = seq_q * r->dim;
    int32_t x_blocks = (n_x + 255) / 256;
    int32_t n_ffn = seq_q * r->hidden_dim;
    int32_t ffn_blocks = (n_ffn + 255) / 256;
    int32_t kv_copy_blocks = (seq_q * kv_dim + 255) / 256;
    dim3 rope_block(32, 4);

    for (int32_t li = 0; li < r->n_layers; ++li) {
        auto& l = r->layers[static_cast<size_t>(li)];
        if (!r->ensure_kv_cap(l, seq_kv)) return 0;

        rmsnorm_fwd_kernel<<<seq_q, 256>>>(r->d_x, l.d_attn_norm, r->d_norm, nullptr, seq_q, r->dim, r->rms_eps);
        if (!r->linear_gpu(l.wq, r->d_norm, r->d_q, seq_q)) return 0;
        if (!r->linear_gpu(l.wk, r->d_norm, r->d_k, seq_q)) return 0;
        if (!r->linear_gpu(l.wv, r->d_norm, r->d_v, seq_q)) return 0;

        if (l.d_bq) {
            dense_add_bias_rows_kernel<<<(seq_q * q_dim + 255) / 256, 256>>>(r->d_q, l.d_bq, seq_q, q_dim);
        }
        if (l.d_bk) {
            dense_add_bias_rows_kernel<<<(seq_q * kv_dim + 255) / 256, 256>>>(r->d_k, l.d_bk, seq_q, kv_dim);
        }
        if (l.d_bv) {
            dense_add_bias_rows_kernel<<<(seq_q * kv_dim + 255) / 256, 256>>>(r->d_v, l.d_bv, seq_q, kv_dim);
        }
        if (l.d_q_norm) {
            int32_t q_rows = seq_q * r->n_heads;
            rmsnorm_fwd_kernel<<<q_rows, 128>>>(r->d_q, l.d_q_norm, r->d_q_tmp, nullptr, q_rows, r->head_dim, r->rms_eps);
            cudaMemcpy(r->d_q, r->d_q_tmp, static_cast<size_t>(seq_q) * q_dim * sizeof(float), cudaMemcpyDeviceToDevice);
        }
        if (l.d_k_norm) {
            int32_t k_rows = seq_q * r->n_kv_heads;
            rmsnorm_fwd_kernel<<<k_rows, 128>>>(r->d_k, l.d_k_norm, r->d_k_tmp, nullptr, k_rows, r->head_dim, r->rms_eps);
            cudaMemcpy(r->d_k, r->d_k_tmp, static_cast<size_t>(seq_q) * kv_dim * sizeof(float), cudaMemcpyDeviceToDevice);
        }

        rope_kernel<<<seq_q, rope_block>>>(r->d_q, r->d_k, seq_q, seq_q, r->n_heads, r->n_kv_heads, r->head_dim, pos_offset, r->rope_theta, 0);
        dense_copy_kv_append_kernel<<<kv_copy_blocks, 256>>>(l.d_k_cache, r->d_k, pos_offset, seq_q, kv_dim);
        dense_copy_kv_append_kernel<<<kv_copy_blocks, 256>>>(l.d_v_cache, r->d_v, pos_offset, seq_q, kv_dim);

        r->attention_gpu(l, seq_q, pos_offset, seq_kv);
        if (!r->linear_gpu(l.wo, r->d_attn_out, r->d_proj_out, seq_q)) return 0;
        dense_add_residual_kernel<<<x_blocks, 256>>>(r->d_x, r->d_proj_out, n_x);

        rmsnorm_fwd_kernel<<<seq_q, 256>>>(r->d_x, l.d_ffn_norm, r->d_norm, nullptr, seq_q, r->dim, r->rms_eps);
        if (!r->linear_gpu(l.w_gate, r->d_norm, r->d_gate, seq_q)) return 0;
        if (!r->linear_gpu(l.w_up, r->d_norm, r->d_up, seq_q)) return 0;
        swiglu_fwd_kernel<<<ffn_blocks, 256>>>(r->d_gate, r->d_up, r->d_swiglu, n_ffn);
        if (!r->linear_gpu(l.w_down, r->d_swiglu, r->d_proj_out, seq_q)) return 0;
        dense_add_residual_kernel<<<x_blocks, 256>>>(r->d_x, r->d_proj_out, n_x);
    }

    if (compute_logits && logits_out) {
        const float* d_last_x = r->d_x + static_cast<size_t>(seq_q - 1) * r->dim;
        rmsnorm_fwd_kernel<<<1, 256>>>(d_last_x, r->d_final_norm, r->d_norm, nullptr, 1, r->dim, r->rms_eps);
        if (!r->linear_gpu(r->lm_head, r->d_norm, r->d_logits, 1)) return 0;
        // Single D2H transfer for final logits [vocab_size]
        cudaMemcpy(logits_out, r->d_logits, static_cast<size_t>(r->vocab_size) * sizeof(float), cudaMemcpyDeviceToHost);
    } else {
        cudaDeviceSynchronize();
    }
    return 1;
}

void hsf_cuda_dense_destroy(void* handle) {
    auto* r = static_cast<GpuDenseRunner*>(handle);
    delete r;
}

} // extern "C"
