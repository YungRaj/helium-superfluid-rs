/* C ABI of the Helium Qwen3-MoE GPU training-runtime kernels (implementation: helium_moe_ops.cu +
 * helium_moe_ops.cuh; non-CUDA builds get stubs from helium_kernels.cpp that return 0 / -1).
 * All tensor pointers are DEVICE pointers on the CURRENT device (select it with hsf_mo_set_device);
 * all launches go to that device's default stream. Return codes: 1 = ok, 0 = unsupported (no CUDA
 * build / no device / compute capability too low for a tensor-core path), -1 = invalid arguments or
 * CUDA error. Device memory: hsf_ql_dev_alloc / hsf_ql_dev_free / hsf_ql_h2d / hsf_ql_d2h /
 * hsf_ql_memset / hsf_ql_sync from helium_qlora_api.h (they act on the current device). */
#pragma once
#include <stdint.h>
#include "helium_qlora_api.h"

#ifdef __cplusplus
extern "C" {
#endif

/* Self-test slots of hsf_mo_selftest (same order as MO_ST_* in helium_moe_ops.cuh). */
#define HSF_MO_ST_N 16

int32_t hsf_mo_device_count(void);
int32_t hsf_mo_set_device(int32_t dev);
/* Current device id, or -1. */
int32_t hsf_mo_get_device(void);
/* Compute capability and memory (cudaMemGetInfo on `dev`; restores the current device). */
int32_t hsf_mo_device_info(int32_t dev, int32_t* cc_major, int32_t* cc_minor, uint64_t* free_bytes, uint64_t* total_bytes);
/* Same-device copy (current device). */
int32_t hsf_mo_copy_d2d(void* dst, const void* src, uint64_t bytes);
/* Cross-device copy (cudaMemcpyPeer; peer access is enabled when supported, otherwise the driver stages
 * through the host). dst_dev == src_dev degenerates to a device-to-device copy. Synchronous. */
int32_t hsf_mo_copy_peer(void* dst, int32_t dst_dev, const void* src, int32_t src_dev, uint64_t bytes);
/* Peer copy enqueued on the CURRENT stream (no host sync; order the consumer with hsf_stream_wait). */
int32_t hsf_mo_copy_peer_async(void* dst, int32_t dst_dev, const void* src, int32_t src_dev, uint64_t bytes);
/* Stream-ordered memory helpers on the current stream (d2h synchronizes it; bounces through pinned memory). */
int32_t hsf_mo_h2d_async(void* dst, const void* src, uint64_t bytes);
int32_t hsf_mo_d2h(void* dst, const void* src, uint64_t bytes);
int32_t hsf_mo_memset_async(void* dst, int32_t value, uint64_t bytes);

/* x[n, hidden] = bf16 table[tokens[n], :] as f32 (ids outside [0, vocab) give zero rows). */
int32_t hsf_mo_embed(const uint16_t* table, const int32_t* tokens, float* x, int32_t n, int32_t hidden, int32_t vocab);
/* y = w * x / sqrt(mean(x^2) + eps) per row. */
int32_t hsf_mo_rmsnorm_fwd(const float* x, const float* w, float* y, int32_t rows, int32_t dim, float eps);
/* dx (+)= RMSNorm backward (frozen w). dx must not alias x or dy. */
int32_t hsf_mo_rmsnorm_bwd(const float* x, const float* w, const float* dy, float* dx, int32_t rows, int32_t dim, float eps, int32_t accumulate);
/* Qwen3 per-head RMSNorm (w [head_dim], NULL = none) then rotate-half RoPE (cos/sin [seq, head_dim/2],
 * NULL = none). raw/out [tokens, heads, head_dim]; position = token % seq. head_dim even, <= 512. */
int32_t hsf_mo_headnorm_rope_fwd(const float* raw, const float* w, const float* cos_t, const float* sin_t, float* out,
                                 int32_t tokens, int32_t heads, int32_t head_dim, int32_t seq, float eps);
/* draw = backward of the above given dout (overwrites draw; no aliasing with raw / dout). */
int32_t hsf_mo_headnorm_rope_bwd(const float* raw, const float* w, const float* cos_t, const float* sin_t, const float* dout, float* draw,
                                 int32_t tokens, int32_t heads, int32_t head_dim, int32_t seq, float eps);
/* y[r, :] += b. */
int32_t hsf_mo_add_bias(float* y, const float* b, int32_t rows, int32_t dim);
/* act = silu(g) * u; backward dg, du (overwritten). */
int32_t hsf_mo_swiglu_fwd(const float* g, const float* u, float* act, int64_t n);
int32_t hsf_mo_swiglu_bwd(const float* dact, const float* g, const float* u, float* dg, float* du, int64_t n);
/* Tensor-core causal GQA flash attention (helium_attn_mma.cuh): q/out [B, T, H, hd], k/v [B, T, KVH, hd],
 * lse [B, H, T]; head_dim 64 or 128; sm_80+. Optional doc_ids [B, T] (NULL = standard causal; non-NULL
 * masks attention across distinct document IDs for packed CPT/SFT). Backward ACCUMULATES into dq/dk/dv;
 * dbuf is [B, H, T] scratch. */
int32_t hsf_mo_attn_fwd(const float* q, const float* k, const float* v, float* out, float* lse,
                        int32_t batch, int32_t seq, int32_t n_heads, int32_t n_kv_heads, int32_t head_dim, float scale,
                        const int32_t* doc_ids);
int32_t hsf_mo_attn_bwd(const float* q, const float* k, const float* v, const float* out, const float* lse, const float* dout,
                        float* dq, float* dk, float* dv, float* dbuf,
                        int32_t batch, int32_t seq, int32_t n_heads, int32_t n_kv_heads, int32_t head_dim, float scale,
                        const int32_t* doc_ids);
/* logits[rows, vocab] = hn[rows, hidden] W^T, W bf16 [vocab, hidden]. cuBLAS GemmEx (bf16 inputs, fp32
 * accumulate; hn rounded to bf16 into `scratch`) with an FP32 SIMT fallback. scratch: >= rows * max(hidden,
 * vocab) uint16 elements. */
int32_t hsf_mo_lm_logits(const float* hn, const uint16_t* w, float* logits, uint16_t* scratch, int32_t rows, int32_t hidden, int32_t vocab);
/* dhn[rows, hidden] (+)= dlogits[rows, vocab] W (dlogits rounded to bf16 into scratch on the cuBLAS path). */
int32_t hsf_mo_lm_dx(const float* dlogits, const uint16_t* w, float* dhn, uint16_t* scratch, int32_t rows, int32_t hidden, int32_t vocab,
                     int32_t accumulate);
/* Per row: lse, logp = logits[t] - lse (t outside [0, vocab) -> 0); if write_grad, the row is overwritten by
 * weights[row] * (onehot(t) - softmax) (zero for invalid t or weights == NULL). lse / logp may be NULL. */
int32_t hsf_mo_ce_rows(float* logits, const int32_t* targets, const float* weights, float* lse, float* logp,
                       int32_t rows, int32_t vocab, int32_t write_grad);
/* *host_out = sum(x^2) in fp64. dev_scratch: >= 1025 doubles of device memory. Synchronizes. */
int32_t hsf_mo_sumsq(const float* x, int64_t n, double* dev_scratch, double* host_out);
/* AdamW (helium_moe::LoraAdamW::step semantics) with g = grad * gscale. */
int32_t hsf_mo_adamw(float* p, const float* grad, float* m, float* v, int64_t n, float lr, float beta1, float beta2, float eps,
                     float weight_decay, float bc1, float bc2, float gscale);
/* Runs every kernel above (except attention, covered by hsf_cuda_attn_selftest) on random data against an
 * fp64 host reference on the current device; errs_out[HSF_MO_ST_N] (last slot: 1.0 = all passed). */
int32_t hsf_mo_selftest(uint64_t seed, float* errs_out);

/* ---- Expert LoRA on the MoE path (gate / up / down per expert). Adapters of expert e: A = a[j] + e * a_stride[j]
 * ([rank, in] f32), B = b[j] + e * b_stride[j] ([out, rank]); j = 0 gate, 1 up, 2 down. ga / gb: gradient
 * accumulators with the same layout (+=; NULL = skip). y += scale * (x A^T) B^T on every projection. */
typedef struct HsfMoeLora {
    int32_t rank;
    float scale;
    const float* a[3];
    const float* b[3];
    float* ga[3];
    float* gb[3];
    int64_t a_stride[3];
    int64_t b_stride[3];
} HsfMoeLora;

/* Extra workspace (bytes) of the expert-LoRA path for `tokens` tokens (in addition to hsf_moe_workspace_bytes). */
uint64_t hsf_mo_moe_lora_ws_bytes(const HsfMoeWeights* w, int32_t rank, int32_t tokens);
/* y[T, H] (+)= MoE with expert LoRA; fills ws and lora_ws for the backward. */
int32_t hsf_mo_moe_lora_forward(const HsfMoeWeights* w, const HsfMoeWorkspace* ws, const HsfMoeLora* l, void* lora_ws,
                                const float* x, float* y, int32_t tokens, int32_t accumulate);
/* dx (+)= backward (experts + LoRA + router path); LoRA grads += into l->ga / l->gb. Needs the forward's x. */
int32_t hsf_mo_moe_lora_backward(const HsfMoeWeights* w, const HsfMoeWorkspace* ws, const HsfMoeLora* l, void* lora_ws,
                                 const float* x, const float* dy, float* dx, int32_t tokens, int32_t accumulate);
/* Self-test of the expert-LoRA path: errs_out[7] (last: 1.0 = all passed). */
int32_t hsf_mo_moe_lora_selftest(uint64_t seed, float* errs_out);

#ifdef __cplusplus
}
#endif
