// C FFI declarations for Helium Superfluid's CPU, Metal, CUDA, and TPU compute kernels.
#pragma once

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

void hsf_set_num_threads(int32_t n);
int32_t hsf_get_num_threads(void);

// Backend: 0 = CPU, 1 = Metal, 2 = CUDA, 3 = TPU
void hsf_set_backend(int32_t backend);
int32_t hsf_get_backend(void);
const char* hsf_backend_name(void);
void hsf_invalidate_weights(void);
int32_t hsf_metal_available(void);
int32_t hsf_cuda_available(void);
int32_t hsf_tpu_available(void);

// Mixed-precision, Q8_0, and Q4_0 quantization
void hsf_bf16_to_f32(const uint16_t* src, float* dst, int32_t n);
void hsf_f32_to_bf16(const float* src, uint16_t* dst, int32_t n);
void hsf_f16_to_f32(const uint16_t* src, float* dst, int32_t n);
void hsf_quantize_q8_0(const float* src, int8_t* q, float* scales, int32_t n, int32_t block_size);
void hsf_sgemm_q8_0(
    int32_t M,
    int32_t N,
    int32_t K,
    const float* A,
    const int8_t* B_q,
    const float* B_scales,
    int32_t block_size,
    float* C
);
// Symmetric block-32 Q4_0 quantization:
// For each row r in [0, rows) and block b in [0, ceil(cols / 32)):
//   scales[r * blocks_per_row + b] = amax / 7.0f
//   packed[(r * blocks_per_row + b) * 16 + j] = (lo & 0x0F) | ((hi & 0x0F) << 4)
//   where lo = clamp(round(w[k0 + j] / scale), -8, 7) + 8
//         hi = clamp(round(w[k0 + 16 + j] / scale), -8, 7) + 8
void hsf_quantize_q4_0(
    const float* src,
    uint8_t* packed,
    float* scales,
    int32_t rows,
    int32_t cols
);
// C[m, n] = sum_k A[m, k] * dequant_q4_0(B_packed[n, k], B_scales[n, k / 32])
void hsf_sgemm_q4_0(
    const float* a,
    const uint8_t* b_packed,
    const float* b_scales,
    float* c,
    int32_t m,
    int32_t n,
    int32_t k
);

// Native GGUF Q4_K (ggml_type 12, 256-element super-blocks, 144 bytes/block) GEMV:
// y[o] = sum_{i=0..in_dim} dequant_q4_k(blocks[o, i]) * x[i]
// in_dim must be a multiple of 256.
void helium_q4k_matvec_f32(
    const uint8_t* blocks,
    const float* x,
    float* y,
    int32_t out_dim,
    int32_t in_dim
);

// Batched native GGUF Q4_K GEMM:
// y[m, o] = sum_{i=0..in_dim} x[m, i] * dequant_q4_k(blocks[o, i])
// in_dim must be a multiple of 256.
void helium_q4k_matmul_f32(
    const uint8_t* blocks,
    const float* x,
    float* y,
    int32_t m,
    int32_t out_dim,
    int32_t in_dim
);

// Native GGUF Q6_K (ggml_type 14, 256-element super-blocks, 210 bytes/block) GEMV:
// y[o] = sum_{i=0..in_dim} dequant_q6_k(blocks[o, i]) * x[i]
// in_dim must be a multiple of 256.
void helium_q6k_matvec_f32(
    const uint8_t* blocks,
    const float* x,
    float* y,
    int32_t out_dim,
    int32_t in_dim
);

// Batched native GGUF Q6_K GEMM:
// y[m, o] = sum_{i=0..in_dim} x[m, i] * dequant_q6_k(blocks[o, i])
// in_dim must be a multiple of 256.
void helium_q6k_matmul_f32(
    const uint8_t* blocks,
    const float* x,
    float* y,
    int32_t m,
    int32_t out_dim,
    int32_t in_dim
);

// Apple Metal GPU decode compute shader entrypoints (return 1 on success, 0 if unavailable/fallback).
int32_t helium_metal_rmsnorm(
    const float* x,
    const float* weight,
    float* out,
    int32_t rows,
    int32_t dim,
    float eps
);
int32_t helium_metal_rope_single(
    float* q,
    float* k,
    int32_t n_heads,
    int32_t n_kv_heads,
    int32_t head_dim,
    int32_t pos,
    float theta
);
int32_t helium_metal_swiglu(
    const float* gate,
    const float* up,
    float* out,
    int32_t n
);
int32_t helium_metal_gqa_attn_decode(
    const float* q,
    const float* k_cache,
    const float* v_cache,
    float* out,
    int32_t seq_kv,
    int32_t n_heads,
    int32_t n_kv_heads,
    int32_t head_dim,
    float scale
);

// Backend-dispatched decode ops (Apple Metal when active & available, else CPU SIMD fallback).
void helium_decode_rmsnorm_f32(
    const float* x,
    const float* weight,
    float* out,
    int32_t rows,
    int32_t dim,
    float eps
);
void helium_decode_rope_f32(
    float* q,
    float* k,
    int32_t n_heads,
    int32_t n_kv_heads,
    int32_t head_dim,
    int32_t pos,
    float theta
);
void helium_decode_rope_freqs_f32(
    float* q,
    float* k,
    int32_t n_heads,
    int32_t n_kv_heads,
    int32_t head_dim,
    int32_t pos,
    float theta,
    const float* inv_freq
);
void helium_decode_swiglu_f32(
    const float* gate,
    const float* up,
    float* out,
    int32_t n
);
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
);

// C = alpha * op(A) * op(B) + beta * C (row-major)
// trans_a, trans_b: 0 = NoTrans, 1 = Trans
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
);

// RMSNorm forward: out[r, d] = (x[r, d] * inv_rms[r]) * weight[d]
void hsf_rmsnorm_fwd(
    const float* x,
    const float* weight,
    float* out,
    float* inv_rms,
    int32_t rows,
    int32_t dim,
    float eps
);

// RMSNorm backward: accumulates into dx and dweight (caller zeroes or initializes dx/dweight as needed)
void hsf_rmsnorm_bwd(
    const float* dout,
    const float* x,
    const float* weight,
    const float* inv_rms,
    float* dx,
    float* dweight,
    int32_t rows,
    int32_t dim
);

// Rotary Position Embeddings (in-place)
// q: [batch * seq_len, n_heads, head_dim]
// k: [batch * seq_len, n_kv_heads, head_dim]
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
);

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
);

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
);

// SwiGLU: out = silu(gate) * up
void hsf_swiglu_fwd(const float* gate, const float* up, float* out, int32_t n);
void hsf_swiglu_bwd(
    const float* dout,
    const float* gate,
    const float* up,
    float* dgate,
    float* dup,
    int32_t n
);

// FlashAttention-style Causal GQA forward (online softmax)
// q: [batch, seq_q, n_heads, head_dim]
// k, v: [batch, seq_kv, n_kv_heads, head_dim]
// out: [batch, seq_q, n_heads, head_dim]
// lse: [batch, n_heads, seq_q] (may be NULL during inference)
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
);

// Causal GQA backward (recomputes attention weights from lse)
// dq, dk, dv must be zero-initialized by caller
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
);

// Fused Cross-Entropy Loss + Backward
// logits: [rows, vocab_size], targets: [rows], dlogits: [rows, vocab_size] (can be NULL for eval)
void hsf_cross_entropy_fwd_bwd(
    const float* logits,
    const int32_t* targets,
    float* dlogits,
    float* loss_out,
    int32_t* valid_count_out,
    int32_t rows,
    int32_t vocab_size,
    int32_t ignore_index
);

// AdamW optimizer step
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
);

// Vector utilities
void hsf_vec_add(const float* a, const float* b, float* out, int32_t n);
void hsf_vec_axpy(float alpha, const float* x, float* y, int32_t n);

#ifdef __cplusplus
}
#endif
