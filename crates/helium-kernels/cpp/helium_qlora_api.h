/* C ABI of the Helium QLoRA / MoE CUDA kernels (implementation: helium_qlora.cu + helium_qlora.cuh;
 * non-CUDA builds get stubs from helium_kernels.cpp that return 0 / -1). All tensor pointers are
 * DEVICE pointers; all launches go to the default stream. Return codes: 1 = ok, 0 = unsupported
 * (no CUDA device / compute capability < 8.0 for the tensor-core paths), -1 = invalid arguments or
 * CUDA error. See docs/moe_qlora_design.md for layouts (NF4: row-major [out, in], 64-element blocks
 * along `in`, low nibble = even element, f32 absmax per block). */
#pragma once
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Qwen3-MoE sparse block weights on the device. Experts are stored contiguously:
 * gate/up codes [E][I][H/2] bytes + scales [E][I*H/64]; down codes [E][H][I/2] + scales [E][H*I/64];
 * router bf16 [E][H]. Requires H % 64 == 0, I % 64 == 0, 1 <= top_k <= E <= 512, top_k <= 32. */
typedef struct HsfMoeWeights {
    int32_t hidden, inter, n_experts, top_k, norm_topk;
    const uint16_t* router_w;
    const uint8_t* gate_codes; const float* gate_scales;
    const uint8_t* up_codes;   const float* up_scales;
    const uint8_t* down_codes; const float* down_scales;
} HsfMoeWeights;

/* Per-layer activations saved by the forward for the backward (P = T * top_k). Carve one
 * allocation of hsf_moe_workspace_bytes() bytes with hsf_moe_workspace_carve(). */
typedef struct HsfMoeWorkspace {
    float* logits;          /* [T, E] router logits (fp32) */
    float* probs;           /* [T, E] softmax over all experts (fp32) */
    int32_t* topk_idx;      /* [T, k] selected experts, descending prob, ties -> lower id */
    float* topk_w;          /* [T, k] routing weights (renormalized if norm_topk) */
    int32_t* counts;        /* [E] */
    int32_t* offsets;       /* [E+1] expert-contiguous row offsets */
    int32_t* tile_offsets;  /* [E+1] prefix sums of ceil(count / 64) */
    int32_t* perm_token;    /* [P] permuted row -> token */
    float* perm_w;          /* [P] permuted row -> routing weight */
    int32_t* inv;           /* [P] assignment t*k+j -> permuted row */
    float* gu;              /* [P, 2I] gate|up pre-activations (overwritten by dg|du in backward) */
    float* h;               /* [P, I] silu(g)*u */
    float* yp;              /* [P, H] expert outputs (permuted order) */
    float* dw;              /* [P] (indexed t*k+j) d loss / d routing weight */
    float* dlogits;         /* [T, E] */
    float* dxp;             /* [P, H] */
} HsfMoeWorkspace;

/* Self-test result slots (hsf_qlora_selftest errs_out). rel = max|got-ref| / max|ref| against the
 * host fp64 reference; "bf16 ref" = reference with the kernel's bf16 roundings mirrored. */
enum {
    HSF_QL_ST_FWD_BM64 = 0,    /* NF4 fwd, 64-row tiles, M tail, N half tile, vs bf16 ref  (< 1e-4) */
    HSF_QL_ST_FWD_BM128 = 1,   /* NF4 fwd, 128-row tiles                                   (< 1e-4) */
    HSF_QL_ST_FWD_ACCUM = 2,   /* NF4 fwd accumulate (C += ...)                             (< 1e-4) */
    HSF_QL_ST_FWD_FP32 = 3,    /* NF4 fwd vs unrounded fp32 ref (bf16 end-to-end error)     (< 2e-2) */
    HSF_QL_ST_GEMV = 4,        /* small-M fp32 GEMV vs fp32 ref                             (< 1e-4) */
    HSF_QL_ST_BWD_BM64 = 5,    /* NF4 bwd dX += dY W, 64-row tiles                          (< 1e-4) */
    HSF_QL_ST_BWD_BM128 = 6,   /* NF4 bwd, 128-row tiles                                    (< 1e-4) */
    HSF_QL_ST_LORA_Y = 7,      /* LoRA fwd y += s (x A^T) B^T                               (< 1e-4) */
    HSF_QL_ST_LORA_DX = 8,     /* LoRA bwd dx                                               (< 1e-4) */
    HSF_QL_ST_LORA_DA = 9,     /* LoRA bwd dA                                               (< 1e-4) */
    HSF_QL_ST_LORA_DB = 10,    /* LoRA bwd dB                                               (< 1e-4) */
    HSF_QL_ST_ROUTER_P = 11,   /* router softmax probs, max abs err                         (< 1e-5) */
    HSF_QL_ST_TOPK_BAD = 12,   /* tokens whose top-k is not a valid top-k (count)           (== 0)   */
    HSF_QL_ST_PERM_BAD = 13,   /* permutation / offsets / stability violations (count)      (== 0)   */
    HSF_QL_ST_MOE_Y = 14,      /* MoE fwd y (accumulated), multi-tile experts, vs bf16 ref  (< 2e-3) */
    HSF_QL_ST_MOE_DX = 15,     /* MoE bwd dx (experts + router path), vs bf16 ref           (< 5e-3) */
    HSF_QL_ST_MOE_Y_FP32 = 16, /* MoE fwd vs unrounded fp32 ref                             (< 3e-2) */
    HSF_QL_ST_MOE_DX_FP32 = 17,/* MoE bwd vs unrounded fp32 ref                             (< 5e-2) */
    HSF_QL_ST_MOE2_Y = 18,     /* 2nd config: k=3, no renorm, empty experts, I half tile    (< 2e-3) */
    HSF_QL_ST_MOE2_DX = 19,    /*                                                            (< 5e-3) */
    HSF_QL_ST_ALL_PASS = 20,   /* 1.0 if every check above passed, else 0.0 */
    HSF_QL_ST_N = 21
};

/* Y[M, out] (+)= X[M, in] * W^T (W NF4 [out, in]); M <= 8 uses the fp32 GEMV path. */
int32_t hsf_nf4_linear_fwd(const float* x, const uint8_t* codes, const float* scales, float* y,
                           int32_t m, int32_t in_features, int32_t out_features, int32_t accumulate);
/* dX[M, in] (+)= dY[M, out] * W. */
int32_t hsf_nf4_linear_bwd(const float* dy, const uint8_t* codes, const float* scales, float* dx,
                           int32_t m, int32_t in_features, int32_t out_features, int32_t accumulate);
/* LoRA (fp32): tmp[M, r] = x A^T (saved for backward); y += scale * tmp B^T. A [r, in], B [out, r]. */
int32_t hsf_lora_fwd(const float* x, const float* a, const float* b, float* tmp, float* y,
                     int32_t m, int32_t in_features, int32_t out_features, int32_t rank, float scale);
/* dtmp (scratch [M, r]) = scale * dy B; dB += scale * dy^T tmp; dA += dtmp^T x; dx += dtmp A (dx may be NULL). */
int32_t hsf_lora_bwd(const float* x, const float* a, const float* b, const float* tmp, const float* dy,
                     float* dtmp, float* dx, float* da, float* db,
                     int32_t m, int32_t in_features, int32_t out_features, int32_t rank, float scale);
/* Bytes needed for one MoE layer workspace for `tokens` tokens. */
uint64_t hsf_moe_workspace_bytes(const HsfMoeWeights* w, int32_t tokens);
/* Fill `ws` with sub-buffers of the device allocation `base` (>= hsf_moe_workspace_bytes). */
int32_t hsf_moe_workspace_carve(const HsfMoeWeights* w, int32_t tokens, void* base, HsfMoeWorkspace* ws);
/* y[T, H] (+)= MoE(x). Fills the workspace for the backward. */
int32_t hsf_moe_forward(const HsfMoeWeights* w, const HsfMoeWorkspace* ws, const float* x, float* y,
                        int32_t tokens, int32_t accumulate);
/* dx[T, H] (+)= d MoE / dx (expert path + router path through frozen router weights). Requires the
 * forward's workspace; destroys ws->gu. */
int32_t hsf_moe_backward(const HsfMoeWeights* w, const HsfMoeWorkspace* ws, const float* dy, float* dx,
                         int32_t tokens, int32_t accumulate);

/* Device memory helpers (for the safe Rust wrappers). */
void* hsf_ql_dev_alloc(uint64_t bytes);
void hsf_ql_dev_free(void* p);
int32_t hsf_ql_h2d(void* dst, const void* src, uint64_t bytes);
int32_t hsf_ql_d2h(void* dst, const void* src, uint64_t bytes);
int32_t hsf_ql_memset(void* dst, int32_t value, uint64_t bytes);
int32_t hsf_ql_sync(void);

/* Runs every kernel on random data against the host fp64 reference; errs_out[HSF_QL_ST_N]. */
int32_t hsf_qlora_selftest(uint64_t seed, float* errs_out);
/* Times (ms/call, averaged over iters after a warm-up) on random NF4 weights:
 * ms_out[8] = { nf4 fwd [m,in]x[out,in]^T, nf4 bwd, cuBLAS TF32 sgemm same shape (baseline),
 *               nf4 GEMV m=1, MoE fwd, MoE bwd, LoRA fwd (r=16), LoRA bwd }. */
int32_t hsf_qlora_bench(int32_t m, int32_t in_features, int32_t out_features,
                        int32_t tokens, int32_t hidden, int32_t inter, int32_t n_experts, int32_t top_k,
                        int32_t iters, float* ms_out);

/* NF4 tensor-core GEMM implementation: 2 = ql_nf4_gemm_v2_kernel (default: ldmatrix, double-buffered
 * smem, one barrier per k-step), 1 = original kernel (env HSF_QL_GEMM=1 for A/B). Bit-identical
 * outputs. Grouped row tile: env HSF_QL_MOE_BM=64|128 (default: 128 once experts average >= 384 rows). */
enum { HSF_QL_BM_N = 32 };
/* Per-mode benchmark at a MoE layer shape (random NF4 experts, random router -> ~balanced routing).
 * out[HSF_QL_BM_N]: for mode m in {0 gate/up SWIGLU, 1 down FWD, 2 DSWIGLU, 3 gate/up BWD_GU,
 * 4 dense FWD [T,H]x[H,H]^T, 5 dense BWD}: out[5m+0] v1 ms, out[5m+1] v2 ms, out[5m+2] v1 TFLOP/s,
 * out[5m+3] v2 TFLOP/s, out[5m+4] max |v2 - v1| (0 = bit-identical); out[30] = row tile used,
 * out[31] = padded rows / real rows of the grouped tiles. bm: 0 = auto, 64, 128. FLOPs count real
 * rows only (P = tokens * top_k). Returns 1 ok, 0 unsupported, -1 error. */
int32_t hsf_qlora_bench_moe(int32_t tokens, int32_t hidden, int32_t inter, int32_t n_experts, int32_t top_k,
                            int32_t iters, int32_t bm, float* out);

/* ---- Blackwell Native FP4 (OCP MXFP4 E2M1 + E8M0 block-32) C ABI (helium_fp4.cuh) ---- */
enum {
    HSF_MXFP4_ST_QUANT_BITEXACT = 0, /* GPU vs CPU code/scale mismatch count (== 0)        */
    HSF_MXFP4_ST_DEQUANT_ERR    = 1, /* max abs err of GPU vs CPU dequantize (< 1e-6)      */
    HSF_MXFP4_ST_GEMV_REL       = 2, /* small-M GEMV rel err vs fp64 ref     (< 1e-4)      */
    HSF_MXFP4_ST_GEMM_REL       = 3, /* tiled GEMM + accum rel err vs fp64   (< 2e-2)      */
    HSF_MXFP4_ST_ALL_PASS       = 4, /* 1.0 if all checks passed, else 0.0                 */
    HSF_MXFP4_ST_N              = 5
};

/* Quantize FP32 [rows, cols] (cols % 32 == 0) -> codes [rows*cols/2] + E8M0 scales [rows*cols/32]. */
int32_t hsf_mxfp4_quantize(const float* src, uint8_t* codes, uint8_t* scales, int32_t rows, int32_t cols);
/* Dequantize MXFP4 codes [rows*cols/2] + E8M0 scales [rows*cols/32] -> FP32 [rows, cols]. */
int32_t hsf_mxfp4_dequantize(const uint8_t* codes, const uint8_t* scales, float* dst, int32_t rows, int32_t cols);
/* Y[m, n] (+)= X[m, k] @ W_mxfp4[n, k]^T (k % 32 == 0). */
int32_t hsf_mxfp4_gemm_fwd(const float* x, const uint8_t* codes, const uint8_t* scales, float* y,
                           int32_t m, int32_t n, int32_t k, int32_t accumulate);
/* dX[m, in_features] (+)= dY[m, out_features] @ W_mxfp4[out_features, in_features] (in_features % 32 == 0). */
int32_t hsf_mxfp4_gemm_bwd(const float* dy, const uint8_t* codes, const uint8_t* scales, float* dx,
                           int32_t m, int32_t in_features, int32_t out_features, int32_t accumulate);
/* Single-token fused MXFP4 multi-expert gate+up+SwiGLU:
 * For each slot j in [0, top_k), eid = topk_idx ? topk_idx[j] : 0:
 *   act_out[j, n] = swiglu(x @ gate[eid, n]^T, x @ up[eid, n]^T, limit) (hidden % 32 == 0). */
int32_t hsf_mxfp4_moe_gate_up_swiglu_decode(
    const float* x, const uint8_t* gate_codes, const uint8_t* gate_scales,
    const uint8_t* up_codes, const uint8_t* up_scales, const int32_t* topk_idx,
    float* act_out, int32_t hidden, int32_t inter, int32_t top_k, float limit);
/* Single-token fused MXFP4 multi-expert down_proj + weighted sum into y[hidden] (inter % 32 == 0):
 * y (+)= sum_{j=0..top_k-1} (topk_w ? topk_w[j] : 1.0) * (act[j] @ down[eid, :]^T). */
int32_t hsf_mxfp4_moe_down_reduce_decode(
    const float* act, const uint8_t* down_codes, const uint8_t* down_scales,
    const int32_t* topk_idx, const float* topk_w, float* y,
    int32_t hidden, int32_t inter, int32_t top_k, int32_t accumulate);
/* Small-M (1 <= m <= 8) fused MXFP4 gate_proj + up_proj + Gemma GeGLU:
 * out[r, n] = gelu_pytorch_tanh(x[r] @ gate[n]^T) * (x[r] @ up[n]^T) (k % 32 == 0). */
int32_t hsf_mxfp4_gate_up_geglu_fwd(
    const float* x, const uint8_t* gate_codes, const uint8_t* gate_scales,
    const uint8_t* up_codes, const uint8_t* up_scales, float* out, int32_t m, int32_t n, int32_t k);
/* Single-token fused MXFP4 multi-expert gate+up+GeGLU (Gemma 4 MoE):
 * For each slot j in [0, top_k), eid = topk_idx ? topk_idx[j] : 0:
 *   act_out[j, n] = gelu_pytorch_tanh(x @ gate[eid, n]^T) * (x @ up[eid, n]^T) (hidden % 32 == 0). */
int32_t hsf_mxfp4_moe_gate_up_geglu_decode(
    const float* x, const uint8_t* gate_codes, const uint8_t* gate_scales,
    const uint8_t* up_codes, const uint8_t* up_scales, const int32_t* topk_idx,
    float* act_out, int32_t hidden, int32_t inter, int32_t top_k);
/* GPU self-test verifying MXFP4 quantize/dequantize roundtrip and GEMV/GEMM vs FP64 reference. */
int32_t hsf_mxfp4_selftest(uint64_t seed, float* errs_out);

#if !defined(HELIUM_USE_CUDA) && !defined(__CUDACC__) && !defined(__CUDA__) && !defined(__HIPCC__) && defined(__cplusplus)
/* Non-CUDA build stubs (compiled once via helium_kernels.cpp; report 0 = unsupported). */
inline int32_t hsf_mxfp4_stub_unsupported(void) { return 0; }
int32_t hsf_mxfp4_quantize(const float*, uint8_t*, uint8_t*, int32_t, int32_t) { return hsf_mxfp4_stub_unsupported(); }
int32_t hsf_mxfp4_dequantize(const uint8_t*, const uint8_t*, float*, int32_t, int32_t) { return hsf_mxfp4_stub_unsupported(); }
int32_t hsf_mxfp4_gemm_fwd(const float*, const uint8_t*, const uint8_t*, float*, int32_t, int32_t, int32_t, int32_t) { return hsf_mxfp4_stub_unsupported(); }
int32_t hsf_mxfp4_gemm_bwd(const float*, const uint8_t*, const uint8_t*, float*, int32_t, int32_t, int32_t, int32_t) { return hsf_mxfp4_stub_unsupported(); }
int32_t hsf_mxfp4_moe_gate_up_swiglu_decode(const float*, const uint8_t*, const uint8_t*, const uint8_t*, const uint8_t*, const int32_t*, float*, int32_t, int32_t, int32_t, float) { return hsf_mxfp4_stub_unsupported(); }
int32_t hsf_mxfp4_moe_down_reduce_decode(const float*, const uint8_t*, const uint8_t*, const int32_t*, const float*, float*, int32_t, int32_t, int32_t, int32_t) { return hsf_mxfp4_stub_unsupported(); }
int32_t hsf_mxfp4_gate_up_geglu_fwd(const float*, const uint8_t*, const uint8_t*, const uint8_t*, const uint8_t*, float*, int32_t, int32_t, int32_t) { return hsf_mxfp4_stub_unsupported(); }
int32_t hsf_mxfp4_moe_gate_up_geglu_decode(const float*, const uint8_t*, const uint8_t*, const uint8_t*, const uint8_t*, const int32_t*, float*, int32_t, int32_t, int32_t) { return hsf_mxfp4_stub_unsupported(); }
int32_t hsf_mxfp4_selftest(uint64_t, float*) { return hsf_mxfp4_stub_unsupported(); }
#endif

#ifdef __cplusplus
}
#endif
