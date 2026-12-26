// Helium Blackwell Native FP4 (OCP MXFP4 E2M1 + E8M0 Block-32) CUDA kernels and host helpers.
//
// Included by helium_qlora.cu (inside its anonymous namespace, after helium_attn_mma.cuh and
// helium_qlora.cuh whose mma_bf16_16816, mma_f2bf, mma_ld32, QL_LAUNCH, QL_STREAM, and QlDevBuf
// helpers it reuses).
//
// Format (OCP Microscaling MXFP4):
//   * Codebook (E2M1, 1 sign + 2 exp + 1 mant, bias = 1):
//       0..7  -> { 0.0,  0.5,  1.0,  1.5,  2.0,  3.0,  4.0,  6.0}
//       8..15 -> {-0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0}
//   * Block size: 32 elements along the contiguous reduction dimension (`cols` / `K`, % 32 == 0).
//   * Packing: 2 nibbles/byte (`codes[rows * cols / 2]`), low nibble = even index, high nibble = odd.
//   * Scale: 1 E8M0 byte per 32 weights (`scales[rows * cols / 32]`), scale = 2^(e8m0 - 127).
//   * Effective footprint: 4 + 8/32 = 4.25 bits/weight.
//
// Architecture dispatch:
//   * Blackwell (`__CUDA_ARCH__ >= 1200`): warp-shuffle register E2M1 LUT (`__shfl_sync`) +
//     tiled BF16/FP32 Tensor Core MMA (`mma_bf16_16816`) path structured for sm_120 native e2m1 SASS.
//   * sm_75..sm_90: identical warp-shuffle register E2M1 LUT + vectorized `uint4` loads + FP32 FMA.
#pragma once

#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>

constexpr int HSF_MXFP4_BLOCK_SIZE = 32;

// Bit-exact float <-> uint32 conversions usable on both host and device.
__host__ __device__ __forceinline__ uint32_t fp4_f2u(float x) {
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
    return __float_as_uint(x);
#else
    uint32_t u = 0;
    std::memcpy(&u, &x, sizeof(u));
    return u;
#endif
}

__host__ __device__ __forceinline__ float fp4_u2f(uint32_t u) {
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
    return __uint_as_float(u);
#else
    float x = 0.0f;
    std::memcpy(&x, &u, sizeof(x));
    return x;
#endif
}

// Exact OCP MXFP4 (E2M1) codebook decode: 4-bit code [0..15] -> float32.
__host__ __device__ __forceinline__ float fp4_e2m1_to_f32(uint8_t code) {
    switch (code & 0xFu) {
        case 0:  return  0.0f;
        case 1:  return  0.5f;
        case 2:  return  1.0f;
        case 3:  return  1.5f;
        case 4:  return  2.0f;
        case 5:  return  3.0f;
        case 6:  return  4.0f;
        case 7:  return  6.0f;
        case 8:  return -0.0f;
        case 9:  return -0.5f;
        case 10: return -1.0f;
        case 11: return -1.5f;
        case 12: return -2.0f;
        case 13: return -3.0f;
        case 14: return -4.0f;
        default: return -6.0f;
    }
}

// Exact nearest-even rounding of float32 -> 4-bit OCP E2M1 code (saturates at +/- 6.0).
// Even codes: 0 (0.0), 2 (1.0), 4 (2.0), 6 (4.0); odd codes: 1 (0.5), 3 (1.5), 5 (3.0), 7 (6.0).
// Ties at midpoints {0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0} round to the even code.
__host__ __device__ __forceinline__ uint8_t f32_to_fp4_e2m1(float x) {
    const uint32_t bits = fp4_f2u(x);
    const uint8_t sign = static_cast<uint8_t>((bits >> 31) & 1u);
    const float ax = fp4_u2f(bits & 0x7FFFFFFFu);
    uint8_t mag;
    if (ax <= 0.25f) {
        mag = 0u;
    } else if (ax < 0.75f) {
        mag = 1u;
    } else if (ax <= 1.25f) {
        mag = 2u;
    } else if (ax < 1.75f) {
        mag = 3u;
    } else if (ax <= 2.5f) {
        mag = 4u;
    } else if (ax < 3.5f) {
        mag = 5u;
    } else if (ax <= 5.0f) {
        mag = 6u;
    } else {
        mag = 7u;
    }
    return static_cast<uint8_t>((sign << 3) | mag);
}

// E8M0 power-of-2 scale from block absmax: ceil_pow2(amax / 6.0f), biased by 127, clamped to [1, 254].
// Pure IEEE-754 bit math guarantees bit-exact agreement between CUDA device, CUDA host, and Rust CPU.
__host__ __device__ __forceinline__ uint8_t e8m0_from_amax(float amax) {
    const float s = amax / 6.0f;
    if (!(s > 0.0f)) return 1u;
    const uint32_t bits = fp4_f2u(s);
    const int exp = static_cast<int>((bits >> 23) & 0xFFu);
    const uint32_t mant = bits & 0x7FFFFFu;
    if (exp == 0) return 1u;       // subnormal -> 2^-126 (e8m0 = 1)
    if (exp >= 255) return 254u;   // inf/nan -> clamp to 254
    int e = exp + (mant != 0u ? 1 : 0);
    if (e < 1) e = 1;
    if (e > 254) e = 254;
    return static_cast<uint8_t>(e);
}

// E8M0 biased exponent -> float32 power-of-2 scale = 2^(e - 127).
__host__ __device__ __forceinline__ float e8m0_to_f32(uint8_t e) {
    if (e == 0u) return fp4_u2f(0x00400000u);   // subnormal 2^-127
    if (e == 255u) return fp4_u2f(0x7FC00000u); // quiet NaN per OCP MX spec
    return fp4_u2f(static_cast<uint32_t>(e) << 23);
}

// ============================================================ CUDA Kernels ====

// Quantize FP32 [rows, cols] (cols % 32 == 0) -> packed MXFP4 codes [rows * cols / 2] + E8M0 scales [rows * cols / 32].
// One warp (32 lanes) per 32-element block; coalesced 128B loads and 16B packed stores.
__global__ void fp4_quantize_kernel(
    const float* __restrict__ src,
    uint8_t* __restrict__ codes,
    uint8_t* __restrict__ scales,
    int rows,
    int cols
) {
    const int total_blocks = rows * (cols >> 5);
    const int warp_global = static_cast<int>((blockIdx.x * blockDim.x + threadIdx.x) >> 5);
    const int warp_stride = static_cast<int>((gridDim.x * blockDim.x) >> 5);
    const int lane = static_cast<int>(threadIdx.x & 31);

    for (int blk = warp_global; blk < total_blocks; blk += warp_stride) {
        const float v = src[static_cast<size_t>(blk) * 32 + lane];
        float amax = fabsf(v);
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const float other = __shfl_xor_sync(0xffffffffu, amax, off);
            amax = fmaxf(amax, other);
        }
        const uint8_t e = e8m0_from_amax(amax);
        const float scale = e8m0_to_f32(e);
        if (lane == 0) {
            scales[blk] = e;
        }
        const uint8_t q = f32_to_fp4_e2m1(v / scale);
        const int q_partner = __shfl_xor_sync(0xffffffffu, static_cast<int>(q), 1);
        if ((lane & 1) == 0) {
            codes[static_cast<size_t>(blk) * 16 + (lane >> 1)] =
                static_cast<uint8_t>((q & 0xFu) | ((q_partner & 0xF) << 4));
        }
    }
}

// Branchless E2M1 nibble [0..15] -> float32 (zero shared memory / warp shuffles / bank conflicts).
__device__ __forceinline__ float fp4_nib_to_f32_fast(uint32_t nib) {
    const uint32_t mag = nib & 7u;
    const uint32_t bits = (mag <= 1u) ? (mag ? 0x3f000000u : 0u) : ((mag + 252u) << 22);
    return __uint_as_float(bits | ((nib & 8u) << 28));
}

// Dequantize MXFP4 codes [rows * cols / 2] + E8M0 scales [rows * cols / 32] -> FP32 [rows, cols].
// 1 thread per block-32: coalesced uint4 loads (512 B/warp) and float4 stores, branchless E2M1 decode.
__global__ void __launch_bounds__(256) fp4_dequantize_kernel(
    const uint8_t* __restrict__ codes,
    const uint8_t* __restrict__ scales,
    float* __restrict__ dst,
    int rows,
    int cols
) {
    const int total_blocks = rows * (cols >> 5);
    const int tid = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    const int stride = static_cast<int>(gridDim.x * blockDim.x);
    const uint4* c4 = reinterpret_cast<const uint4*>(codes);
    float4* d4 = reinterpret_cast<float4*>(dst);

    for (int blk = tid; blk < total_blocks; blk += stride) {
        const uint4 pack = __ldg(&c4[blk]);
        const float scale = e8m0_to_f32(__ldg(&scales[blk]));
        const uint32_t words[4] = {pack.x, pack.y, pack.z, pack.w};
        float4* out = d4 + static_cast<size_t>(blk) * 8;
        #pragma unroll
        for (int wi = 0; wi < 4; ++wi) {
            const uint32_t wd = words[wi];
            out[wi * 2 + 0] = make_float4(
                fp4_nib_to_f32_fast((wd >>  0) & 0xFu) * scale,
                fp4_nib_to_f32_fast((wd >>  4) & 0xFu) * scale,
                fp4_nib_to_f32_fast((wd >>  8) & 0xFu) * scale,
                fp4_nib_to_f32_fast((wd >> 12) & 0xFu) * scale);
            out[wi * 2 + 1] = make_float4(
                fp4_nib_to_f32_fast((wd >> 16) & 0xFu) * scale,
                fp4_nib_to_f32_fast((wd >> 20) & 0xFu) * scale,
                fp4_nib_to_f32_fast((wd >> 24) & 0xFu) * scale,
                fp4_nib_to_f32_fast((wd >> 28) & 0xFu) * scale);
        }
    }
}

// Lossless MXFP4 -> BF16 dequantize (E2M1 x E8M0 is exactly representable in BF16).
// 1 thread per block-32: coalesced uint4 loads (512 B/warp) and uint4 BF16 stores (64 B/thread).
__global__ void __launch_bounds__(256) fp4_dequantize_bf16_kernel(
    const uint8_t* __restrict__ codes,
    const uint8_t* __restrict__ scales,
    uint16_t* __restrict__ dst,
    int rows,
    int cols
) {
    const int total_blocks = rows * (cols >> 5);
    const int tid = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    const int stride = static_cast<int>(gridDim.x * blockDim.x);
    const uint4* c4 = reinterpret_cast<const uint4*>(codes);
    uint4* d4 = reinterpret_cast<uint4*>(dst);

    for (int blk = tid; blk < total_blocks; blk += stride) {
        const uint4 pack = __ldg(&c4[blk]);
        const float scale = e8m0_to_f32(__ldg(&scales[blk]));
        const uint32_t words[4] = {pack.x, pack.y, pack.z, pack.w};
        uint4* out = d4 + static_cast<size_t>(blk) * 4;
        #pragma unroll
        for (int wi = 0; wi < 4; ++wi) {
            const uint32_t wd = words[wi];
            out[wi] = make_uint4(
                mma_pack(fp4_nib_to_f32_fast((wd >>  0) & 0xFu) * scale, fp4_nib_to_f32_fast((wd >>  4) & 0xFu) * scale),
                mma_pack(fp4_nib_to_f32_fast((wd >>  8) & 0xFu) * scale, fp4_nib_to_f32_fast((wd >> 12) & 0xFu) * scale),
                mma_pack(fp4_nib_to_f32_fast((wd >> 16) & 0xFu) * scale, fp4_nib_to_f32_fast((wd >> 20) & 0xFu) * scale),
                mma_pack(fp4_nib_to_f32_fast((wd >> 24) & 0xFu) * scale, fp4_nib_to_f32_fast((wd >> 28) & 0xFu) * scale));
        }
    }
}

__global__ void __launch_bounds__(256) fp4_f32_to_bf16_kernel(const float* __restrict__ src, uint16_t* __restrict__ dst, size_t n) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = static_cast<uint16_t>(mma_f2bf(__ldg(&src[i])));
}

// Fast small-M GEMV/thin-GEMM path (1 <= M <= 8): Y[M, N] (+)= X[M, K] @ W_mxfp4[N, K]^T.
// 8 warps/block (256 threads), 1 warp per output row `n`.
//   * RM == 1: direct L1-cached X loads + inline nibble decode (zero smem overhead).
//   * RM > 1:  cooperative 100%-coalesced `float4` staging of X[RM, 1024] into bank-conflict-free
//              padded shared memory (`s_x[RM][32][36]`), shared across all 8 warps (8x less L1/L2
//              traffic), decoding only 1 word (8 weights) at a time in registers (zero spills!).
template <int RM>
__global__ void __launch_bounds__(256) fp4_gemv_fwd_kernel(
    const float* __restrict__ X,
    const uint8_t* __restrict__ W_codes,
    const uint8_t* __restrict__ W_scales,
    float* __restrict__ Y,
    int M,
    int N,
    int K,
    int accumulate
) {
    const int warp_id = static_cast<int>(threadIdx.x >> 5);
    const int lane = static_cast<int>(threadIdx.x & 31);
    const int n = static_cast<int>(blockIdx.x) * 8 + warp_id;
    const int num_blocks = K >> 5;

    float acc[RM];
    #pragma unroll
    for (int r = 0; r < RM; ++r) acc[r] = 0.0f;

    if constexpr (RM == 1) {
        if (n >= N) return;
        const uint4* w_row = reinterpret_cast<const uint4*>(W_codes + static_cast<size_t>(n) * (K >> 1));
        const uint8_t* s_row = W_scales + static_cast<size_t>(n) * num_blocks;
        for (int blk = lane; blk < num_blocks; blk += 32) {
            const uint4 pack = __ldg(&w_row[blk]);
            const float scale = e8m0_to_f32(__ldg(&s_row[blk]));
            const uint32_t words[4] = {pack.x, pack.y, pack.z, pack.w};
            const float4* x4 = reinterpret_cast<const float4*>(X) + blk * 8;
            float dot = 0.0f;
            #pragma unroll
            for (int wi = 0; wi < 4; ++wi) {
                const float4 xv0 = __ldg(&x4[wi * 2 + 0]);
                const float4 xv1 = __ldg(&x4[wi * 2 + 1]);
                const uint32_t wd = words[wi];
                dot = fmaf(xv0.x, fp4_nib_to_f32_fast((wd >>  0) & 0xFu), dot);
                dot = fmaf(xv0.y, fp4_nib_to_f32_fast((wd >>  4) & 0xFu), dot);
                dot = fmaf(xv0.z, fp4_nib_to_f32_fast((wd >>  8) & 0xFu), dot);
                dot = fmaf(xv0.w, fp4_nib_to_f32_fast((wd >> 12) & 0xFu), dot);
                dot = fmaf(xv1.x, fp4_nib_to_f32_fast((wd >> 16) & 0xFu), dot);
                dot = fmaf(xv1.y, fp4_nib_to_f32_fast((wd >> 20) & 0xFu), dot);
                dot = fmaf(xv1.z, fp4_nib_to_f32_fast((wd >> 24) & 0xFu), dot);
                dot = fmaf(xv1.w, fp4_nib_to_f32_fast((wd >> 28) & 0xFu), dot);
            }
            acc[0] = fmaf(dot, scale, acc[0]);
        }
    } else {
        // Stride-36 floats per 32-element block keeps 16-byte float4 alignment AND guarantees
        // 0-conflict lds.128/sts.128 across all 8-lane phases (36 % 32 == 4 banks/lane).
        __shared__ float s_x[RM][32][36];
        const bool valid_n = (n < N);
        const uint4* w_row = valid_n ? reinterpret_cast<const uint4*>(W_codes + static_cast<size_t>(n) * (K >> 1)) : nullptr;
        const uint8_t* s_row = valid_n ? (W_scales + static_cast<size_t>(n) * num_blocks) : nullptr;
        const int sb = static_cast<int>(threadIdx.x >> 3);  // 0..31 block in tile
        const int sq = static_cast<int>(threadIdx.x & 7);   // 0..7 float4 within block

        for (int blk_base = 0; blk_base < num_blocks; blk_base += 32) {
            const int g_blk = blk_base + sb;
            const bool in_k = (g_blk < num_blocks);
            #pragma unroll
            for (int r = 0; r < RM; ++r) {
                float4 v = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                if (in_k) {
                    const float4* x_row4 = reinterpret_cast<const float4*>(X + static_cast<size_t>(r) * K);
                    v = __ldg(&x_row4[static_cast<size_t>(g_blk) * 8 + sq]);
                }
                *reinterpret_cast<float4*>(&s_x[r][sb][sq * 4]) = v;
            }
            __syncthreads();

            const int blk = blk_base + lane;
            if (valid_n && blk < num_blocks) {
                const uint4 pack = __ldg(&w_row[blk]);
                const float scale = e8m0_to_f32(__ldg(&s_row[blk]));
                const uint32_t words[4] = {pack.x, pack.y, pack.z, pack.w};
                float dot[RM];
                #pragma unroll
                for (int r = 0; r < RM; ++r) dot[r] = 0.0f;

                #pragma unroll
                for (int wi = 0; wi < 4; ++wi) {
                    const uint32_t wd = words[wi];
                    const float w0 = fp4_nib_to_f32_fast((wd >>  0) & 0xFu);
                    const float w1 = fp4_nib_to_f32_fast((wd >>  4) & 0xFu);
                    const float w2 = fp4_nib_to_f32_fast((wd >>  8) & 0xFu);
                    const float w3 = fp4_nib_to_f32_fast((wd >> 12) & 0xFu);
                    const float w4 = fp4_nib_to_f32_fast((wd >> 16) & 0xFu);
                    const float w5 = fp4_nib_to_f32_fast((wd >> 20) & 0xFu);
                    const float w6 = fp4_nib_to_f32_fast((wd >> 24) & 0xFu);
                    const float w7 = fp4_nib_to_f32_fast((wd >> 28) & 0xFu);
                    #pragma unroll
                    for (int r = 0; r < RM; ++r) {
                        const float4 xv0 = *reinterpret_cast<const float4*>(&s_x[r][lane][wi * 8 + 0]);
                        const float4 xv1 = *reinterpret_cast<const float4*>(&s_x[r][lane][wi * 8 + 4]);
                        float d = dot[r];
                        d = fmaf(xv0.x, w0, d);
                        d = fmaf(xv0.y, w1, d);
                        d = fmaf(xv0.z, w2, d);
                        d = fmaf(xv0.w, w3, d);
                        d = fmaf(xv1.x, w4, d);
                        d = fmaf(xv1.y, w5, d);
                        d = fmaf(xv1.z, w6, d);
                        d = fmaf(xv1.w, w7, d);
                        dot[r] = d;
                    }
                }
                #pragma unroll
                for (int r = 0; r < RM; ++r) {
                    acc[r] = fmaf(dot[r], scale, acc[r]);
                }
            }
            __syncthreads();
        }
        if (!valid_n) return;
    }

    #pragma unroll
    for (int r = 0; r < RM; ++r) {
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            acc[r] += __shfl_xor_sync(0xffffffffu, acc[r], off);
        }
    }

    if (lane == 0) {
        #pragma unroll
        for (int r = 0; r < RM; ++r) {
            if (r < M) {
                const size_t idx = static_cast<size_t>(r) * N + n;
                Y[idx] = accumulate ? (Y[idx] + acc[r]) : acc[r];
            }
        }
    }
}

// Single-token fused MXFP4 gate_proj + up_proj + Gemma GeGLU:
// out[n] = gelu_pytorch_tanh(X @ G[n]^T) * (X @ U[n]^T). Reads X once, eliminates intermediate d_g/d_u HBM traffic.
__global__ void __launch_bounds__(256) fp4_gate_up_geglu_decode_kernel(
    const float* __restrict__ X,
    const uint8_t* __restrict__ G_codes,
    const uint8_t* __restrict__ G_scales,
    const uint8_t* __restrict__ U_codes,
    const uint8_t* __restrict__ U_scales,
    float* __restrict__ Out,
    int N,
    int K
) {
    const int warp_id = static_cast<int>(threadIdx.x >> 5);
    const int lane = static_cast<int>(threadIdx.x & 31);
    const int n = static_cast<int>(blockIdx.x) * 8 + warp_id;
    if (n >= N) return;

    const int num_blocks = K >> 5;
    const size_t row_code_off = static_cast<size_t>(n) * (K >> 1);
    const size_t row_sc_off = static_cast<size_t>(n) * num_blocks;
    const uint4* g_row = reinterpret_cast<const uint4*>(G_codes + row_code_off);
    const uint8_t* gs_row = G_scales + row_sc_off;
    const uint4* u_row = reinterpret_cast<const uint4*>(U_codes + row_code_off);
    const uint8_t* us_row = U_scales + row_sc_off;

    float acc_g = 0.0f;
    float acc_u = 0.0f;
    for (int blk = lane; blk < num_blocks; blk += 32) {
        const uint4 gpack = __ldg(&g_row[blk]);
        const float gsc = e8m0_to_f32(__ldg(&gs_row[blk]));
        const uint4 upack = __ldg(&u_row[blk]);
        const float usc = e8m0_to_f32(__ldg(&us_row[blk]));
        const uint32_t gw[4] = {gpack.x, gpack.y, gpack.z, gpack.w};
        const uint32_t uw[4] = {upack.x, upack.y, upack.z, upack.w};
        const float4* x4 = reinterpret_cast<const float4*>(X) + blk * 8;
        float dot_g = 0.0f;
        float dot_u = 0.0f;
        #pragma unroll
        for (int wi = 0; wi < 4; ++wi) {
            const float4 xv0 = __ldg(&x4[wi * 2 + 0]);
            const float4 xv1 = __ldg(&x4[wi * 2 + 1]);
            const uint32_t gd = gw[wi];
            const uint32_t ud = uw[wi];
            dot_g = fmaf(xv0.x, fp4_nib_to_f32_fast((gd >>  0) & 0xFu), dot_g);
            dot_g = fmaf(xv0.y, fp4_nib_to_f32_fast((gd >>  4) & 0xFu), dot_g);
            dot_g = fmaf(xv0.z, fp4_nib_to_f32_fast((gd >>  8) & 0xFu), dot_g);
            dot_g = fmaf(xv0.w, fp4_nib_to_f32_fast((gd >> 12) & 0xFu), dot_g);
            dot_g = fmaf(xv1.x, fp4_nib_to_f32_fast((gd >> 16) & 0xFu), dot_g);
            dot_g = fmaf(xv1.y, fp4_nib_to_f32_fast((gd >> 20) & 0xFu), dot_g);
            dot_g = fmaf(xv1.z, fp4_nib_to_f32_fast((gd >> 24) & 0xFu), dot_g);
            dot_g = fmaf(xv1.w, fp4_nib_to_f32_fast((gd >> 28) & 0xFu), dot_g);

            dot_u = fmaf(xv0.x, fp4_nib_to_f32_fast((ud >>  0) & 0xFu), dot_u);
            dot_u = fmaf(xv0.y, fp4_nib_to_f32_fast((ud >>  4) & 0xFu), dot_u);
            dot_u = fmaf(xv0.z, fp4_nib_to_f32_fast((ud >>  8) & 0xFu), dot_u);
            dot_u = fmaf(xv0.w, fp4_nib_to_f32_fast((ud >> 12) & 0xFu), dot_u);
            dot_u = fmaf(xv1.x, fp4_nib_to_f32_fast((ud >> 16) & 0xFu), dot_u);
            dot_u = fmaf(xv1.y, fp4_nib_to_f32_fast((ud >> 20) & 0xFu), dot_u);
            dot_u = fmaf(xv1.z, fp4_nib_to_f32_fast((ud >> 24) & 0xFu), dot_u);
            dot_u = fmaf(xv1.w, fp4_nib_to_f32_fast((ud >> 28) & 0xFu), dot_u);
        }
        acc_g = fmaf(dot_g, gsc, acc_g);
        acc_u = fmaf(dot_u, usc, acc_u);
    }

    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        acc_g += __shfl_xor_sync(0xffffffffu, acc_g, off);
        acc_u += __shfl_xor_sync(0xffffffffu, acc_u, off);
    }
    if (lane == 0) {
        const float inner = 0.7978845608028654f * (acc_g + 0.044715f * acc_g * acc_g * acc_g);
        Out[n] = 0.5f * acc_g * (1.0f + tanhf(inner)) * acc_u;
    }
}

// Small-M (2 <= M <= 8) fused MXFP4 gate_proj + up_proj + Gemma GeGLU:
// Stages X[RM, 1024] ONCE into bank-conflict-free padded shared memory `s_x[RM][32][36]` across 8 warps,
// reads G and U back-to-back, and emits `gelu_pytorch_tanh(G) * U` directly (zero d_u HBM traffic!).
template <int RM>
__global__ void __launch_bounds__(256) fp4_gate_up_geglu_small_m_kernel(
    const float* __restrict__ X,
    const uint8_t* __restrict__ G_codes,
    const uint8_t* __restrict__ G_scales,
    const uint8_t* __restrict__ U_codes,
    const uint8_t* __restrict__ U_scales,
    float* __restrict__ Out,
    int N,
    int K
) {
    __shared__ float s_x[RM][32][36];
    const int warp_id = static_cast<int>(threadIdx.x >> 5);
    const int lane = static_cast<int>(threadIdx.x & 31);
    const int n = static_cast<int>(blockIdx.x) * 8 + warp_id;
    const bool valid_n = (n < N);
    const int num_blocks = K >> 5;

    const size_t row_code_off = static_cast<size_t>(n) * (K >> 1);
    const size_t row_sc_off = static_cast<size_t>(n) * num_blocks;
    const uint4* g_row = valid_n ? reinterpret_cast<const uint4*>(G_codes + row_code_off) : nullptr;
    const uint8_t* gs_row = valid_n ? (G_scales + row_sc_off) : nullptr;
    const uint4* u_row = valid_n ? reinterpret_cast<const uint4*>(U_codes + row_code_off) : nullptr;
    const uint8_t* us_row = valid_n ? (U_scales + row_sc_off) : nullptr;

    float acc_g[RM];
    float acc_u[RM];
    #pragma unroll
    for (int r = 0; r < RM; ++r) {
        acc_g[r] = 0.0f;
        acc_u[r] = 0.0f;
    }

    const int sb = static_cast<int>(threadIdx.x >> 3);
    const int sq = static_cast<int>(threadIdx.x & 7);

    for (int blk_base = 0; blk_base < num_blocks; blk_base += 32) {
        const int g_blk = blk_base + sb;
        const bool in_k = (g_blk < num_blocks);
        #pragma unroll
        for (int r = 0; r < RM; ++r) {
            float4 v = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            if (in_k) {
                const float4* x_row4 = reinterpret_cast<const float4*>(X + static_cast<size_t>(r) * K);
                v = __ldg(&x_row4[static_cast<size_t>(g_blk) * 8 + sq]);
            }
            *reinterpret_cast<float4*>(&s_x[r][sb][sq * 4]) = v;
        }
        __syncthreads();

        const int blk = blk_base + lane;
        if (valid_n && blk < num_blocks) {
            const uint4 gpack = __ldg(&g_row[blk]);
            const float gsc = e8m0_to_f32(__ldg(&gs_row[blk]));
            const uint4 upack = __ldg(&u_row[blk]);
            const float usc = e8m0_to_f32(__ldg(&us_row[blk]));
            const uint32_t gw[4] = {gpack.x, gpack.y, gpack.z, gpack.w};
            const uint32_t uw[4] = {upack.x, upack.y, upack.z, upack.w};
            float dot_g[RM];
            float dot_u[RM];
            #pragma unroll
            for (int r = 0; r < RM; ++r) {
                dot_g[r] = 0.0f;
                dot_u[r] = 0.0f;
            }
            #pragma unroll
            for (int wi = 0; wi < 4; ++wi) {
                const uint32_t gd = gw[wi];
                const float g0 = fp4_nib_to_f32_fast((gd >>  0) & 0xFu);
                const float g1 = fp4_nib_to_f32_fast((gd >>  4) & 0xFu);
                const float g2 = fp4_nib_to_f32_fast((gd >>  8) & 0xFu);
                const float g3 = fp4_nib_to_f32_fast((gd >> 12) & 0xFu);
                const float g4 = fp4_nib_to_f32_fast((gd >> 16) & 0xFu);
                const float g5 = fp4_nib_to_f32_fast((gd >> 20) & 0xFu);
                const float g6 = fp4_nib_to_f32_fast((gd >> 24) & 0xFu);
                const float g7 = fp4_nib_to_f32_fast((gd >> 28) & 0xFu);
                const uint32_t ud = uw[wi];
                const float u0 = fp4_nib_to_f32_fast((ud >>  0) & 0xFu);
                const float u1 = fp4_nib_to_f32_fast((ud >>  4) & 0xFu);
                const float u2 = fp4_nib_to_f32_fast((ud >>  8) & 0xFu);
                const float u3 = fp4_nib_to_f32_fast((ud >> 12) & 0xFu);
                const float u4 = fp4_nib_to_f32_fast((ud >> 16) & 0xFu);
                const float u5 = fp4_nib_to_f32_fast((ud >> 20) & 0xFu);
                const float u6 = fp4_nib_to_f32_fast((ud >> 24) & 0xFu);
                const float u7 = fp4_nib_to_f32_fast((ud >> 28) & 0xFu);
                #pragma unroll
                for (int r = 0; r < RM; ++r) {
                    const float4 xv0 = *reinterpret_cast<const float4*>(&s_x[r][lane][wi * 8 + 0]);
                    const float4 xv1 = *reinterpret_cast<const float4*>(&s_x[r][lane][wi * 8 + 4]);
                    float dg = dot_g[r];
                    dg = fmaf(xv0.x, g0, dg); dg = fmaf(xv0.y, g1, dg);
                    dg = fmaf(xv0.z, g2, dg); dg = fmaf(xv0.w, g3, dg);
                    dg = fmaf(xv1.x, g4, dg); dg = fmaf(xv1.y, g5, dg);
                    dg = fmaf(xv1.z, g6, dg); dg = fmaf(xv1.w, g7, dg);
                    dot_g[r] = dg;
                    float du = dot_u[r];
                    du = fmaf(xv0.x, u0, du); du = fmaf(xv0.y, u1, du);
                    du = fmaf(xv0.z, u2, du); du = fmaf(xv0.w, u3, du);
                    du = fmaf(xv1.x, u4, du); du = fmaf(xv1.y, u5, du);
                    du = fmaf(xv1.z, u6, du); du = fmaf(xv1.w, u7, du);
                    dot_u[r] = du;
                }
            }
            #pragma unroll
            for (int r = 0; r < RM; ++r) {
                acc_g[r] = fmaf(dot_g[r], gsc, acc_g[r]);
                acc_u[r] = fmaf(dot_u[r], usc, acc_u[r]);
            }
        }
        __syncthreads();
    }
    if (!valid_n) return;

    #pragma unroll
    for (int r = 0; r < RM; ++r) {
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            acc_g[r] += __shfl_xor_sync(0xffffffffu, acc_g[r], off);
            acc_u[r] += __shfl_xor_sync(0xffffffffu, acc_u[r], off);
        }
    }
    if (lane == 0) {
        #pragma unroll
        for (int r = 0; r < RM; ++r) {
            const float g = acc_g[r];
            const float inner = 0.7978845608028654f * (g + 0.044715f * g * g * g);
            Out[static_cast<size_t>(r) * N + n] = 0.5f * g * (1.0f + tanhf(inner)) * acc_u[r];
        }
    }
}

inline void fp4_gate_up_geglu_decode_launch(
    const float* x, const uint8_t* g_codes, const uint8_t* g_scales,
    const uint8_t* u_codes, const uint8_t* u_scales, float* out, int m, int n, int k
) {
    if (m <= 0 || n <= 0 || k <= 0) return;
    const unsigned blocks = static_cast<unsigned>((n + 7) / 8);
    switch (m) {
        case 1: QL_LAUNCH(fp4_gate_up_geglu_decode_kernel, blocks, 256, 0, x, g_codes, g_scales, u_codes, u_scales, out, n, k); break;
        case 2: QL_LAUNCH(fp4_gate_up_geglu_small_m_kernel<2>, blocks, 256, 0, x, g_codes, g_scales, u_codes, u_scales, out, n, k); break;
        case 3: QL_LAUNCH(fp4_gate_up_geglu_small_m_kernel<3>, blocks, 256, 0, x, g_codes, g_scales, u_codes, u_scales, out, n, k); break;
        case 4: QL_LAUNCH(fp4_gate_up_geglu_small_m_kernel<4>, blocks, 256, 0, x, g_codes, g_scales, u_codes, u_scales, out, n, k); break;
        case 5: QL_LAUNCH(fp4_gate_up_geglu_small_m_kernel<5>, blocks, 256, 0, x, g_codes, g_scales, u_codes, u_scales, out, n, k); break;
        case 6: QL_LAUNCH(fp4_gate_up_geglu_small_m_kernel<6>, blocks, 256, 0, x, g_codes, g_scales, u_codes, u_scales, out, n, k); break;
        case 7: QL_LAUNCH(fp4_gate_up_geglu_small_m_kernel<7>, blocks, 256, 0, x, g_codes, g_scales, u_codes, u_scales, out, n, k); break;
        default: QL_LAUNCH(fp4_gate_up_geglu_small_m_kernel<8>, blocks, 256, 0, x, g_codes, g_scales, u_codes, u_scales, out, n, k); break;
    }
}

// Tiled MXFP4 GEMM forward kernel: Y[M, N] (+)= X[M, K] @ W_mxfp4[N, K]^T (K % 32 == 0).
// Tile: BM = 32, BN = 32, BK = 32 (4 warps = 128 threads/CTA).
// - Blackwell (`__CUDA_ARCH__ >= 1200`): warp-shuffle register E2M1 LUT (`__shfl_sync`) +
//   vectorized `uint4` loads into BF16 shared tiles + native Tensor Core `mma_bf16_16816`
//   (structured for sm_120 native e2m1 SASS).
// - sm_75..sm_90: identical warp-shuffle register E2M1 LUT + vectorized `uint4` loads + FP32 FMA.
__global__ void __launch_bounds__(128) fp4_gemm_fwd_kernel(
    const float* __restrict__ X,
    const uint8_t* __restrict__ W_codes,
    const uint8_t* __restrict__ W_scales,
    float* __restrict__ Y,
    int M,
    int N,
    int K,
    int accumulate
) {
    constexpr int BM = 32;
    constexpr int BN = 32;
    constexpr int BK = 32;

    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int m0 = static_cast<int>(blockIdx.y) * BM;
    const int n0 = static_cast<int>(blockIdx.x) * BN;
    const int num_blocks = K >> 5;

    // Warp-shuffle register E2M1 LUT (16 values held in lanes 0..15, mirrored in 16..31).
    const float lut_val = fp4_e2m1_to_f32(static_cast<uint8_t>(lane & 15));

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
    // ---- Blackwell (sm_120+) native Tensor Core BF16/FP32 MMA path ----
    // Structured around 16x16x32 block-32 MXFP4 sub-tiles for sm_120 native e2m1 SASS.
    constexpr int LD = BK + 8;  // 40 bf16 = 80 bytes (bank-conflict free for mma fragments)
    __shared__ uint16_t As[BM][LD];
    __shared__ uint16_t Bs[BN][LD];

    const int wm = (warp_id >> 1) * 16;  // 0 or 16
    const int wn = (warp_id & 1) * 16;   // 0 or 16
    const int g = lane >> 2;             // 0..7
    const int t = lane & 3;              // 0..3

    float acc[2][4];
    acc[0][0] = acc[0][1] = acc[0][2] = acc[0][3] = 0.0f;
    acc[1][0] = acc[1][1] = acc[1][2] = acc[1][3] = 0.0f;

    for (int blk = 0; blk < num_blocks; ++blk) {
        const int k0 = blk << 5;

        // Stage X[m0..m0+31, k0..k0+31] -> As (bf16), 2 float4 loads per thread (128 * 8 = 1024).
        #pragma unroll
        for (int pass = 0; pass < 2; ++pass) {
            const int idx4 = tid + pass * 128;   // 0..255 float4s
            const int r = idx4 >> 3;             // 0..31
            const int c = (idx4 & 7) << 2;       // 0, 4, ..., 28
            const int gm = m0 + r;
            float4 fv;
            if (gm < M) {
                fv = *reinterpret_cast<const float4*>(X + static_cast<size_t>(gm) * K + k0 + c);
            } else {
                fv.x = fv.y = fv.z = fv.w = 0.0f;
            }
            uint2 bv;
            bv.x = mma_pack(fv.x, fv.y);
            bv.y = mma_pack(fv.z, fv.w);
            *reinterpret_cast<uint2*>(&As[r][c]) = bv;
        }

        // Stage W[n0..n0+31, k0..k0+31] -> Bs (bf16) via vectorized uint4 load + warp-shuffle E2M1 LUT.
        #pragma unroll
        for (int r_off = 0; r_off < 8; ++r_off) {
            const int r = warp_id * 8 + r_off;
            const int gn = n0 + r;
            uint32_t w0 = 0u, w1 = 0u, w2 = 0u, w3 = 0u;
            float scale = 0.0f;
            if (lane == 0 && gn < N) {
                const uint4 pack = reinterpret_cast<const uint4*>(
                    W_codes + static_cast<size_t>(gn) * (K >> 1)
                )[blk];
                w0 = pack.x; w1 = pack.y; w2 = pack.z; w3 = pack.w;
                scale = e8m0_to_f32(W_scales[static_cast<size_t>(gn) * num_blocks + blk]);
            }
            w0 = static_cast<uint32_t>(__shfl_sync(0xffffffffu, static_cast<int>(w0), 0));
            w1 = static_cast<uint32_t>(__shfl_sync(0xffffffffu, static_cast<int>(w1), 0));
            w2 = static_cast<uint32_t>(__shfl_sync(0xffffffffu, static_cast<int>(w2), 0));
            w3 = static_cast<uint32_t>(__shfl_sync(0xffffffffu, static_cast<int>(w3), 0));
            scale = __shfl_sync(0xffffffffu, scale, 0);

            const uint32_t word = (lane < 8) ? w0 : (lane < 16) ? w1 : (lane < 24) ? w2 : w3;
            const int nib = static_cast<int>((word >> ((lane & 7) * 4)) & 0xFu);
            const float val = __shfl_sync(0xffffffffu, lut_val, nib) * scale;
            Bs[r][lane] = static_cast<uint16_t>(mma_f2bf(val));
        }
        __syncthreads();

        // Two k-steps of mma.sync.aligned.m16n8k16 (k = 0..15 and k = 16..31).
        #pragma unroll
        for (int kc = 0; kc < 2; ++kc) {
            const int ks = kc * 16;
            uint32_t af[4];
            af[0] = mma_ld32(&As[wm + g][ks + 2 * t]);
            af[1] = mma_ld32(&As[wm + g + 8][ks + 2 * t]);
            af[2] = mma_ld32(&As[wm + g][ks + 2 * t + 8]);
            af[3] = mma_ld32(&As[wm + g + 8][ks + 2 * t + 8]);

            #pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
                const uint16_t* bp = &Bs[wn + nt * 8 + g][ks + 2 * t];
                const uint32_t b0 = mma_ld32(bp);
                const uint32_t b1 = mma_ld32(bp + 8);
                mma_bf16_16816(acc[nt], af, b0, b1);
            }
        }
        __syncthreads();
    }

    // Epilogue: store 16x16 warp tile to Y[M, N].
    #pragma unroll
    for (int nt = 0; nt < 2; ++nt) {
        const int c0 = n0 + wn + nt * 8 + 2 * t;
        const int r0 = m0 + wm + g;
        const int r1 = r0 + 8;
        if (r0 < M) {
            if (c0 < N) {
                const size_t idx = static_cast<size_t>(r0) * N + c0;
                Y[idx] = accumulate ? (Y[idx] + acc[nt][0]) : acc[nt][0];
            }
            if (c0 + 1 < N) {
                const size_t idx = static_cast<size_t>(r0) * N + c0 + 1;
                Y[idx] = accumulate ? (Y[idx] + acc[nt][1]) : acc[nt][1];
            }
        }
        if (r1 < M) {
            if (c0 < N) {
                const size_t idx = static_cast<size_t>(r1) * N + c0;
                Y[idx] = accumulate ? (Y[idx] + acc[nt][2]) : acc[nt][2];
            }
            if (c0 + 1 < N) {
                const size_t idx = static_cast<size_t>(r1) * N + c0 + 1;
                Y[idx] = accumulate ? (Y[idx] + acc[nt][3]) : acc[nt][3];
            }
        }
    }
#else
    // ---- sm_75..sm_90 universal path: warp-shuffle E2M1 LUT + uint4 loads + FP32 FMA ----
    constexpr int LD = BK + 1;  // 33 floats (bank-conflict free)
    __shared__ float As[BM][LD];
    __shared__ float Bs[BN][LD];

    const int tr = (tid >> 3) * 2;  // 0, 2, ..., 30 (16 groups of 2 rows)
    const int tc = (tid & 7) * 4;   // 0, 4, ..., 28 (8 groups of 4 cols)

    float acc[2][4];
    #pragma unroll
    for (int i = 0; i < 2; ++i)
        #pragma unroll
        for (int j = 0; j < 4; ++j)
            acc[i][j] = 0.0f;

    for (int blk = 0; blk < num_blocks; ++blk) {
        const int k0 = blk << 5;

        // Stage X[m0..m0+31, k0..k0+31] -> As (fp32), 2 float4 loads per thread.
        #pragma unroll
        for (int pass = 0; pass < 2; ++pass) {
            const int idx4 = tid + pass * 128;
            const int r = idx4 >> 3;
            const int c = (idx4 & 7) << 2;
            const int gm = m0 + r;
            float4 fv;
            if (gm < M) {
                fv = *reinterpret_cast<const float4*>(X + static_cast<size_t>(gm) * K + k0 + c);
            } else {
                fv.x = fv.y = fv.z = fv.w = 0.0f;
            }
            As[r][c]     = fv.x;
            As[r][c + 1] = fv.y;
            As[r][c + 2] = fv.z;
            As[r][c + 3] = fv.w;
        }

        // Stage W[n0..n0+31, k0..k0+31] -> Bs (fp32) via vectorized uint4 load + warp-shuffle E2M1 LUT.
        #pragma unroll
        for (int r_off = 0; r_off < 8; ++r_off) {
            const int r = warp_id * 8 + r_off;
            const int gn = n0 + r;
            uint32_t w0 = 0u, w1 = 0u, w2 = 0u, w3 = 0u;
            float scale = 0.0f;
            if (lane == 0 && gn < N) {
                const uint4 pack = reinterpret_cast<const uint4*>(
                    W_codes + static_cast<size_t>(gn) * (K >> 1)
                )[blk];
                w0 = pack.x; w1 = pack.y; w2 = pack.z; w3 = pack.w;
                scale = e8m0_to_f32(W_scales[static_cast<size_t>(gn) * num_blocks + blk]);
            }
            w0 = static_cast<uint32_t>(__shfl_sync(0xffffffffu, static_cast<int>(w0), 0));
            w1 = static_cast<uint32_t>(__shfl_sync(0xffffffffu, static_cast<int>(w1), 0));
            w2 = static_cast<uint32_t>(__shfl_sync(0xffffffffu, static_cast<int>(w2), 0));
            w3 = static_cast<uint32_t>(__shfl_sync(0xffffffffu, static_cast<int>(w3), 0));
            scale = __shfl_sync(0xffffffffu, scale, 0);

            const uint32_t word = (lane < 8) ? w0 : (lane < 16) ? w1 : (lane < 24) ? w2 : w3;
            const int nib = static_cast<int>((word >> ((lane & 7) * 4)) & 0xFu);
            Bs[r][lane] = __shfl_sync(0xffffffffu, lut_val, nib) * scale;
        }
        __syncthreads();

        // Outer-product 2x4 FP32 FMA across BK = 32.
        #pragma unroll
        for (int kk = 0; kk < BK; ++kk) {
            const float a0 = As[tr][kk];
            const float a1 = As[tr + 1][kk];
            const float b0 = Bs[tc][kk];
            const float b1 = Bs[tc + 1][kk];
            const float b2 = Bs[tc + 2][kk];
            const float b3 = Bs[tc + 3][kk];
            acc[0][0] += a0 * b0; acc[0][1] += a0 * b1; acc[0][2] += a0 * b2; acc[0][3] += a0 * b3;
            acc[1][0] += a1 * b0; acc[1][1] += a1 * b1; acc[1][2] += a1 * b2; acc[1][3] += a1 * b3;
        }
        __syncthreads();
    }

    #pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int gr = m0 + tr + i;
        if (gr >= M) continue;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int gc = n0 + tc + j;
            if (gc >= N) continue;
            const size_t idx = static_cast<size_t>(gr) * N + gc;
            Y[idx] = accumulate ? (Y[idx] + acc[i][j]) : acc[i][j];
        }
    }
#endif
}

// ============================================================ Host Launch & Self-Test ====

inline bool fp4_supported() {
    static int cc = -1;
    if (cc < 0) {
        cc = 0;
        int n = 0, dev = 0, major = 0;
        if (cudaGetDeviceCount(&n) == cudaSuccess && n > 0 && cudaGetDevice(&dev) == cudaSuccess &&
            cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess) {
            cc = major;
        }
    }
    return cc >= 7;
}

inline void fp4_quantize_launch(const float* src, uint8_t* codes, uint8_t* scales, int rows, int cols) {
    const int total_blocks = rows * (cols >> 5);
    if (total_blocks <= 0) return;
    const int grid = std::min((total_blocks + 3) / 4, 65535);
    QL_LAUNCH(fp4_quantize_kernel, dim3(grid), 128, 0, src, codes, scales, rows, cols);
}

inline void fp4_dequantize_launch(const uint8_t* codes, const uint8_t* scales, float* dst, int rows, int cols) {
    const int total_blocks = rows * (cols >> 5);
    if (total_blocks <= 0) return;
    const int grid = std::min((total_blocks + 255) / 256, 65535);
    QL_LAUNCH(fp4_dequantize_kernel, dim3(grid), 256, 0, codes, scales, dst, rows, cols);
}

inline void fp4_dequantize_bf16_launch(const uint8_t* codes, const uint8_t* scales, uint16_t* dst, int rows, int cols) {
    const int total_blocks = rows * (cols >> 5);
    if (total_blocks <= 0) return;
    const int grid = std::min((total_blocks + 255) / 256, 65535);
    QL_LAUNCH(fp4_dequantize_bf16_kernel, dim3(grid), 256, 0, codes, scales, dst, rows, cols);
}

inline void fp4_f32_to_bf16_launch(const float* src, uint16_t* dst, size_t n) {
    if (n == 0) return;
    const unsigned grid = static_cast<unsigned>((n + 255) / 256);
    QL_LAUNCH(fp4_f32_to_bf16_kernel, dim3(grid), 256, 0, src, dst, n);
}

inline void fp4_gemm_fwd_launch(
    const float* x, const uint8_t* codes, const uint8_t* scales, float* y,
    int m, int n, int k, int accumulate
) {
    if (m <= 0 || n <= 0 || k <= 0) return;
    if (m <= 8) {
        const dim3 grid((n + 7) / 8);
        switch (m) {
            case 1: QL_LAUNCH(fp4_gemv_fwd_kernel<1>, grid, 256, 0, x, codes, scales, y, m, n, k, accumulate); break;
            case 2: QL_LAUNCH(fp4_gemv_fwd_kernel<2>, grid, 256, 0, x, codes, scales, y, m, n, k, accumulate); break;
            case 3: QL_LAUNCH(fp4_gemv_fwd_kernel<3>, grid, 256, 0, x, codes, scales, y, m, n, k, accumulate); break;
            case 4: QL_LAUNCH(fp4_gemv_fwd_kernel<4>, grid, 256, 0, x, codes, scales, y, m, n, k, accumulate); break;
            case 5: QL_LAUNCH(fp4_gemv_fwd_kernel<5>, grid, 256, 0, x, codes, scales, y, m, n, k, accumulate); break;
            case 6: QL_LAUNCH(fp4_gemv_fwd_kernel<6>, grid, 256, 0, x, codes, scales, y, m, n, k, accumulate); break;
            case 7: QL_LAUNCH(fp4_gemv_fwd_kernel<7>, grid, 256, 0, x, codes, scales, y, m, n, k, accumulate); break;
            default: QL_LAUNCH(fp4_gemv_fwd_kernel<8>, grid, 256, 0, x, codes, scales, y, m, n, k, accumulate); break;
        }
    } else {
        const dim3 grid((n + 31) / 32, (m + 31) / 32);
        QL_LAUNCH(fp4_gemm_fwd_kernel, grid, 128, 0, x, codes, scales, y, m, n, k, accumulate);
    }
}

// Single-token fused multi-expert MXFP4 gate+up+(SwiGLU or GeGLU) decode kernel:
// Launches grid((inter + 7) / 8, top_k), block(256) so ALL top_k experts run in parallel
// across Blackwell SMs, reading x[hidden] ONCE per block-32 from L1 and fusing gate+up+activation.
template <bool IS_GEGLU>
__global__ void __launch_bounds__(256) fp4_moe_gate_up_decode_kernel(
    const float* __restrict__ X,
    const uint8_t* __restrict__ gate_codes,
    const uint8_t* __restrict__ gate_scales,
    const uint8_t* __restrict__ up_codes,
    const uint8_t* __restrict__ up_scales,
    const int32_t* __restrict__ topk_idx,
    float* __restrict__ act_out,
    int hidden,
    int inter,
    float limit
) {
    const int warp_id = static_cast<int>(threadIdx.x >> 5);
    const int lane = static_cast<int>(threadIdx.x & 31);
    const int n = static_cast<int>(blockIdx.x) * 8 + warp_id;
    if (n >= inter) return;

    const int slot = static_cast<int>(blockIdx.y);
    const int eid = (topk_idx != nullptr) ? __ldg(&topk_idx[slot]) : 0;
    const size_t row = static_cast<size_t>(eid) * static_cast<size_t>(inter) + static_cast<size_t>(n);

    const int num_blocks = hidden >> 5;
    const size_t row_bytes = static_cast<size_t>(hidden >> 1);
    const uint4* g_row = reinterpret_cast<const uint4*>(gate_codes + row * row_bytes);
    const uint8_t* gs_row = gate_scales + row * static_cast<size_t>(num_blocks);
    const uint4* u_row = reinterpret_cast<const uint4*>(up_codes + row * row_bytes);
    const uint8_t* us_row = up_scales + row * static_cast<size_t>(num_blocks);
    const float4* x4_base = reinterpret_cast<const float4*>(X);

    float g_acc = 0.0f;
    float u_acc = 0.0f;

    for (int blk = lane; blk < num_blocks; blk += 32) {
        const uint4 gp = __ldg(&g_row[blk]);
        const float gs = e8m0_to_f32(__ldg(&gs_row[blk]));
        const uint4 up = __ldg(&u_row[blk]);
        const float us = e8m0_to_f32(__ldg(&us_row[blk]));
        const uint32_t gw[4] = {gp.x, gp.y, gp.z, gp.w};
        const uint32_t uw[4] = {up.x, up.y, up.z, up.w};
        const float4* x4 = x4_base + blk * 8;

        float g_dot = 0.0f;
        float u_dot = 0.0f;
        #pragma unroll
        for (int wi = 0; wi < 4; ++wi) {
            const float4 xv0 = __ldg(&x4[wi * 2 + 0]);
            const float4 xv1 = __ldg(&x4[wi * 2 + 1]);
            const uint32_t gwd = gw[wi];
            const uint32_t uwd = uw[wi];
            g_dot = fmaf(xv0.x, fp4_nib_to_f32_fast((gwd >>  0) & 0xFu), g_dot);
            g_dot = fmaf(xv0.y, fp4_nib_to_f32_fast((gwd >>  4) & 0xFu), g_dot);
            g_dot = fmaf(xv0.z, fp4_nib_to_f32_fast((gwd >>  8) & 0xFu), g_dot);
            g_dot = fmaf(xv0.w, fp4_nib_to_f32_fast((gwd >> 12) & 0xFu), g_dot);
            g_dot = fmaf(xv1.x, fp4_nib_to_f32_fast((gwd >> 16) & 0xFu), g_dot);
            g_dot = fmaf(xv1.y, fp4_nib_to_f32_fast((gwd >> 20) & 0xFu), g_dot);
            g_dot = fmaf(xv1.z, fp4_nib_to_f32_fast((gwd >> 24) & 0xFu), g_dot);
            g_dot = fmaf(xv1.w, fp4_nib_to_f32_fast((gwd >> 28) & 0xFu), g_dot);

            u_dot = fmaf(xv0.x, fp4_nib_to_f32_fast((uwd >>  0) & 0xFu), u_dot);
            u_dot = fmaf(xv0.y, fp4_nib_to_f32_fast((uwd >>  4) & 0xFu), u_dot);
            u_dot = fmaf(xv0.z, fp4_nib_to_f32_fast((uwd >>  8) & 0xFu), u_dot);
            u_dot = fmaf(xv0.w, fp4_nib_to_f32_fast((uwd >> 12) & 0xFu), u_dot);
            u_dot = fmaf(xv1.x, fp4_nib_to_f32_fast((uwd >> 16) & 0xFu), u_dot);
            u_dot = fmaf(xv1.y, fp4_nib_to_f32_fast((uwd >> 20) & 0xFu), u_dot);
            u_dot = fmaf(xv1.z, fp4_nib_to_f32_fast((uwd >> 24) & 0xFu), u_dot);
            u_dot = fmaf(xv1.w, fp4_nib_to_f32_fast((uwd >> 28) & 0xFu), u_dot);
        }
        g_acc = fmaf(g_dot, gs, g_acc);
        u_acc = fmaf(u_dot, us, u_acc);
    }

    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        g_acc += __shfl_xor_sync(0xffffffffu, g_acc, off);
        u_acc += __shfl_xor_sync(0xffffffffu, u_acc, off);
    }

    if (lane == 0) {
        float act;
        if constexpr (IS_GEGLU) {
            const float inner = 0.7978845608028654f * (g_acc + 0.044715f * g_acc * g_acc * g_acc);
            act = 0.5f * g_acc * (1.0f + tanhf(inner)) * u_acc;
        } else {
            if (limit > 0.0f) {
                g_acc = fminf(g_acc, limit);
                u_acc = fminf(fmaxf(u_acc, -limit), limit);
            }
            const float sig = 1.0f / (1.0f + expf(-g_acc));
            act = (g_acc * sig) * u_acc;
        }
        act_out[static_cast<size_t>(slot) * static_cast<size_t>(inter) + static_cast<size_t>(n)] = act;
    }
}

// Single-token fused multi-expert MXFP4 down_proj + weighted scatter-sum into y[hidden].
// Launches grid((hidden + 7) / 8, top_k), block(256).
__global__ void __launch_bounds__(256) fp4_moe_down_reduce_decode_kernel(
    const float* __restrict__ act,
    const uint8_t* __restrict__ down_codes,
    const uint8_t* __restrict__ down_scales,
    const int32_t* __restrict__ topk_idx,
    const float* __restrict__ topk_w,
    float* __restrict__ Y,
    int hidden,
    int inter,
    int use_atomic
) {
    const int warp_id = static_cast<int>(threadIdx.x >> 5);
    const int lane = static_cast<int>(threadIdx.x & 31);
    const int n = static_cast<int>(blockIdx.x) * 8 + warp_id;
    if (n >= hidden) return;

    const int slot = static_cast<int>(blockIdx.y);
    const int eid = (topk_idx != nullptr) ? __ldg(&topk_idx[slot]) : 0;
    const float wt = (topk_w != nullptr) ? __ldg(&topk_w[slot]) : 1.0f;
    const size_t row = static_cast<size_t>(eid) * static_cast<size_t>(hidden) + static_cast<size_t>(n);

    const int num_blocks = inter >> 5;
    const uint4* w_row = reinterpret_cast<const uint4*>(down_codes + row * static_cast<size_t>(inter >> 1));
    const uint8_t* s_row = down_scales + row * static_cast<size_t>(num_blocks);
    const float4* a4_base = reinterpret_cast<const float4*>(act + static_cast<size_t>(slot) * static_cast<size_t>(inter));

    float acc = 0.0f;
    for (int blk = lane; blk < num_blocks; blk += 32) {
        const uint4 pack = __ldg(&w_row[blk]);
        const float sc = e8m0_to_f32(__ldg(&s_row[blk]));
        const uint32_t words[4] = {pack.x, pack.y, pack.z, pack.w};
        const float4* a4 = a4_base + blk * 8;
        float dot = 0.0f;
        #pragma unroll
        for (int wi = 0; wi < 4; ++wi) {
            const float4 av0 = __ldg(&a4[wi * 2 + 0]);
            const float4 av1 = __ldg(&a4[wi * 2 + 1]);
            const uint32_t wd = words[wi];
            dot = fmaf(av0.x, fp4_nib_to_f32_fast((wd >>  0) & 0xFu), dot);
            dot = fmaf(av0.y, fp4_nib_to_f32_fast((wd >>  4) & 0xFu), dot);
            dot = fmaf(av0.z, fp4_nib_to_f32_fast((wd >>  8) & 0xFu), dot);
            dot = fmaf(av0.w, fp4_nib_to_f32_fast((wd >> 12) & 0xFu), dot);
            dot = fmaf(av1.x, fp4_nib_to_f32_fast((wd >> 16) & 0xFu), dot);
            dot = fmaf(av1.y, fp4_nib_to_f32_fast((wd >> 20) & 0xFu), dot);
            dot = fmaf(av1.z, fp4_nib_to_f32_fast((wd >> 24) & 0xFu), dot);
            dot = fmaf(av1.w, fp4_nib_to_f32_fast((wd >> 28) & 0xFu), dot);
        }
        acc = fmaf(dot, sc, acc);
    }

    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        acc += __shfl_xor_sync(0xffffffffu, acc, off);
    }

    if (lane == 0) {
        const float val = acc * wt;
        if (use_atomic) {
            atomicAdd(&Y[n], val);
        } else {
            Y[n] = val;
        }
    }
}

// Coalesced small-M MXFP4 backward GEMV (1 <= M <= 8):
// dX[M, K] (+)= dY[M, N] @ W_mxfp4[N, K] (K = in_features % 32 == 0, N = out_features).
// Each CTA owns a 256-col tile of K (32 uint32 words = 8 MXFP4 blocks-32 = 128B coalesced per warp)
// and a split slice of N rows, eliminating full global-memory BF16 dequant for small expert batches.
template <int RM>
__global__ void __launch_bounds__(256) fp4_gemv_bwd_kernel(
    const float* __restrict__ dY,
    const uint8_t* __restrict__ W_codes,
    const uint8_t* __restrict__ W_scales,
    float* __restrict__ dX,
    int M,
    int K,
    int N,
    int accumulate,
    int use_atomic
) {
    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane = tid & 31;

    const int k_tile = static_cast<int>(blockIdx.x) * 256;
    const int k_col = k_tile + lane * 8;
    const bool valid_lane = (k_col < K);

    const int num_splits = static_cast<int>(gridDim.y);
    const int split_id = static_cast<int>(blockIdx.y);
    const int n_per_split = (N + num_splits - 1) / num_splits;
    const int n_start = split_id * n_per_split;
    const int n_end = min(N, n_start + n_per_split);

    const int k_words = K >> 3;
    const int num_blocks = K >> 5;
    const uint32_t* w_u32 = reinterpret_cast<const uint32_t*>(W_codes);
    const int word_off = (k_tile >> 3) + lane;
    const int blk_off = (k_tile >> 5) + (lane >> 2);

    float acc[RM][8];
    #pragma unroll
    for (int r = 0; r < RM; ++r) {
        #pragma unroll
        for (int j = 0; j < 8; ++j) acc[r][j] = 0.0f;
    }

    if (valid_lane) {
        for (int n = n_start + warp_id; n < n_end; n += 8) {
            const uint32_t wd = __ldg(&w_u32[static_cast<size_t>(n) * k_words + word_off]);
            const float sc = e8m0_to_f32(__ldg(&W_scales[static_cast<size_t>(n) * num_blocks + blk_off]));
            const float w0 = fp4_nib_to_f32_fast((wd >>  0) & 0xFu) * sc;
            const float w1 = fp4_nib_to_f32_fast((wd >>  4) & 0xFu) * sc;
            const float w2 = fp4_nib_to_f32_fast((wd >>  8) & 0xFu) * sc;
            const float w3 = fp4_nib_to_f32_fast((wd >> 12) & 0xFu) * sc;
            const float w4 = fp4_nib_to_f32_fast((wd >> 16) & 0xFu) * sc;
            const float w5 = fp4_nib_to_f32_fast((wd >> 20) & 0xFu) * sc;
            const float w6 = fp4_nib_to_f32_fast((wd >> 24) & 0xFu) * sc;
            const float w7 = fp4_nib_to_f32_fast((wd >> 28) & 0xFu) * sc;
            #pragma unroll
            for (int r = 0; r < RM; ++r) {
                if (r < M) {
                    const float dy = __ldg(&dY[static_cast<size_t>(r) * N + n]);
                    acc[r][0] = fmaf(dy, w0, acc[r][0]);
                    acc[r][1] = fmaf(dy, w1, acc[r][1]);
                    acc[r][2] = fmaf(dy, w2, acc[r][2]);
                    acc[r][3] = fmaf(dy, w3, acc[r][3]);
                    acc[r][4] = fmaf(dy, w4, acc[r][4]);
                    acc[r][5] = fmaf(dy, w5, acc[r][5]);
                    acc[r][6] = fmaf(dy, w6, acc[r][6]);
                    acc[r][7] = fmaf(dy, w7, acc[r][7]);
                }
            }
        }
    }

    __shared__ float s_red[8][256];
    #pragma unroll
    for (int r = 0; r < RM; ++r) {
        if (r >= M) break;
        if (valid_lane) {
            #pragma unroll
            for (int j = 0; j < 8; ++j) s_red[warp_id][lane * 8 + j] = acc[r][j];
        } else {
            #pragma unroll
            for (int j = 0; j < 8; ++j) s_red[warp_id][lane * 8 + j] = 0.0f;
        }
        __syncthreads();
        const int gk = k_tile + tid;
        if (gk < K) {
            float sum = 0.0f;
            #pragma unroll
            for (int w = 0; w < 8; ++w) sum += s_red[w][tid];
            const size_t idx = static_cast<size_t>(r) * K + gk;
            if (use_atomic) {
                atomicAdd(&dX[idx], sum);
            } else {
                dX[idx] = accumulate ? (dX[idx] + sum) : sum;
            }
        }
        __syncthreads();
    }
}

inline void fp4_moe_gate_up_swiglu_decode_launch(
    const float* x, const uint8_t* gate_codes, const uint8_t* gate_scales,
    const uint8_t* up_codes, const uint8_t* up_scales, const int32_t* topk_idx,
    float* act_out, int hidden, int inter, int top_k, float limit
) {
    if (inter <= 0 || top_k <= 0) return;
    const dim3 grid(static_cast<unsigned>((inter + 7) / 8), static_cast<unsigned>(top_k));
    QL_LAUNCH(fp4_moe_gate_up_decode_kernel<false>, grid, 256, 0,
              x, gate_codes, gate_scales, up_codes, up_scales, topk_idx, act_out, hidden, inter, limit);
}

inline void fp4_moe_gate_up_geglu_decode_launch(
    const float* x, const uint8_t* gate_codes, const uint8_t* gate_scales,
    const uint8_t* up_codes, const uint8_t* up_scales, const int32_t* topk_idx,
    float* act_out, int hidden, int inter, int top_k
) {
    if (inter <= 0 || top_k <= 0) return;
    const dim3 grid(static_cast<unsigned>((inter + 7) / 8), static_cast<unsigned>(top_k));
    QL_LAUNCH(fp4_moe_gate_up_decode_kernel<true>, grid, 256, 0,
              x, gate_codes, gate_scales, up_codes, up_scales, topk_idx, act_out, hidden, inter, 0.0f);
}

inline void fp4_moe_down_reduce_decode_launch(
    const float* act, const uint8_t* down_codes, const uint8_t* down_scales,
    const int32_t* topk_idx, const float* topk_w, float* y,
    int hidden, int inter, int top_k, int accumulate
) {
    if (hidden <= 0 || top_k <= 0) return;
    const int use_atomic = (top_k > 1 || accumulate) ? 1 : 0;
    if (!accumulate && top_k > 1) {
        cudaMemsetAsync(y, 0, static_cast<size_t>(hidden) * sizeof(float), QL_STREAM);
    }
    const dim3 grid(static_cast<unsigned>((hidden + 7) / 8), static_cast<unsigned>(top_k));
    QL_LAUNCH(fp4_moe_down_reduce_decode_kernel, grid, 256, 0,
              act, down_codes, down_scales, topk_idx, topk_w, y, hidden, inter, use_atomic);
}

inline void fp4_gemv_bwd_launch(
    const float* dy, const uint8_t* codes, const uint8_t* scales, float* dx,
    int m, int in_features, int out_features, int accumulate
) {
    if (m <= 0 || in_features <= 0 || out_features <= 0) return;
    const int k_tiles = (in_features + 255) / 256;
    const int target_splits = std::max(1, 256 / std::max(1, k_tiles));
    const int split_n = std::min(std::min(target_splits, 32), std::max(1, (out_features + 63) / 64));
    const int use_atomic = (split_n > 1) ? 1 : 0;
    if (use_atomic && !accumulate) {
        cudaMemsetAsync(dx, 0, static_cast<size_t>(m) * static_cast<size_t>(in_features) * sizeof(float), QL_STREAM);
    }
    const dim3 grid(static_cast<unsigned>(k_tiles), static_cast<unsigned>(split_n));
    if (m == 1) {
        QL_LAUNCH(fp4_gemv_bwd_kernel<1>, grid, 256, 0, dy, codes, scales, dx, m, in_features, out_features, accumulate, use_atomic);
    } else if (m <= 4) {
        QL_LAUNCH(fp4_gemv_bwd_kernel<4>, grid, 256, 0, dy, codes, scales, dx, m, in_features, out_features, accumulate, use_atomic);
    } else {
        QL_LAUNCH(fp4_gemv_bwd_kernel<8>, grid, 256, 0, dy, codes, scales, dx, m, in_features, out_features, accumulate, use_atomic);
    }
}

// Host CPU reference for MXFP4 quantize/dequantize (used by hsf_mxfp4_selftest).
inline void fp4_quantize_ref(const float* src, int rows, int cols, uint8_t* codes, uint8_t* scales) {
    const int nb = cols >> 5;
    for (int r = 0; r < rows; ++r) {
        for (int b = 0; b < nb; ++b) {
            const float* blk = src + (static_cast<size_t>(r) * nb + b) * 32;
            float amax = 0.0f;
            for (int i = 0; i < 32; ++i) amax = std::max(amax, std::fabs(blk[i]));
            const uint8_t e = e8m0_from_amax(amax);
            const float scale = e8m0_to_f32(e);
            scales[static_cast<size_t>(r) * nb + b] = e;
            uint8_t* out = codes + (static_cast<size_t>(r) * nb + b) * 16;
            for (int i = 0; i < 32; i += 2) {
                const uint8_t c0 = f32_to_fp4_e2m1(blk[i] / scale);
                const uint8_t c1 = f32_to_fp4_e2m1(blk[i + 1] / scale);
                out[i >> 1] = static_cast<uint8_t>((c0 & 0xFu) | ((c1 & 0xFu) << 4));
            }
        }
    }
}

inline std::vector<float> fp4_dequantize_ref(const uint8_t* codes, const uint8_t* scales, int rows, int cols) {
    const int nb = cols >> 5;
    std::vector<float> dst(static_cast<size_t>(rows) * cols);
    for (int r = 0; r < rows; ++r) {
        for (int b = 0; b < nb; ++b) {
            const float scale = e8m0_to_f32(scales[static_cast<size_t>(r) * nb + b]);
            const uint8_t* in = codes + (static_cast<size_t>(r) * nb + b) * 16;
            float* out = dst.data() + (static_cast<size_t>(r) * nb + b) * 32;
            for (int i = 0; i < 32; i += 2) {
                const uint8_t p = in[i >> 1];
                out[i]     = fp4_e2m1_to_f32(p & 0xFu) * scale;
                out[i + 1] = fp4_e2m1_to_f32((p >> 4) & 0xFu) * scale;
            }
        }
    }
    return dst;
}

// GPU self-test verifying quantize/dequantize roundtrip and fp4_gemm_fwd (GEMV + tiled GEMM +
// accumulate) against the host FP64 reference. Writes HSF_MXFP4_ST_N (5) floats to errs_out.
inline bool hsf_fp4_selftest_body(uint64_t seed, float* errs_out) {
    for (int i = 0; i < HSF_MXFP4_ST_N; ++i) errs_out[i] = 1.0e9f;

    hsfq_ref::Rng rng(seed ? seed : 42ULL);
    const int N = 70;   // non-multiple of 32 to exercise boundary tiles
    const int K = 160;  // multiple of 32 (5 block-32s)
    const int M_gemv = 4;
    const int M_gemm = 37;

    std::vector<float> h_w = rng.vec(static_cast<size_t>(N) * K, 3.5f);
    // Zero out one entire block to test amax == 0 edge case.
    for (int i = 0; i < 32; ++i) h_w[i] = 0.0f;

    std::vector<uint8_t> ref_codes(static_cast<size_t>(N) * K / 2);
    std::vector<uint8_t> ref_scales(static_cast<size_t>(N) * K / 32);
    fp4_quantize_ref(h_w.data(), N, K, ref_codes.data(), ref_scales.data());
    std::vector<float> ref_deq = fp4_dequantize_ref(ref_codes.data(), ref_scales.data(), N, K);

    QlDevBuf dw, dc, ds, ddeq;
    const float* dev_w = dw.up(h_w);
    uint8_t* dev_codes = dc.alloc<uint8_t>(ref_codes.size());
    uint8_t* dev_scales = ds.alloc<uint8_t>(ref_scales.size());
    float* dev_deq = ddeq.alloc<float>(ref_deq.size());
    if (!dev_w || !dev_codes || !dev_scales || !dev_deq) return false;

    fp4_quantize_launch(dev_w, dev_codes, dev_scales, N, K);
    fp4_dequantize_launch(dev_codes, dev_scales, dev_deq, N, K);
    if (!ql_sync()) return false;

    std::vector<uint8_t> got_codes(ref_codes.size());
    std::vector<uint8_t> got_scales(ref_scales.size());
    std::vector<float> got_deq(ref_deq.size());
    ql_d2h(got_codes.data(), dev_codes, got_codes.size());
    ql_d2h(got_scales.data(), dev_scales, got_scales.size());
    ql_d2h(got_deq.data(), dev_deq, got_deq.size() * sizeof(float));

    int mismatch = 0;
    for (size_t i = 0; i < ref_scales.size(); ++i) {
        if (got_scales[i] != ref_scales[i]) ++mismatch;
    }
    for (size_t i = 0; i < ref_codes.size(); ++i) {
        if (got_codes[i] != ref_codes[i]) ++mismatch;
    }
    double max_deq_err = 0.0;
    for (size_t i = 0; i < ref_deq.size(); ++i) {
        max_deq_err = std::max(max_deq_err, std::fabs(static_cast<double>(got_deq[i]) - ref_deq[i]));
    }

    auto rel_err = [](const std::vector<float>& got, const std::vector<double>& ref) -> float {
        double num = 0.0, den = 0.0;
        for (size_t i = 0; i < got.size(); ++i) {
            num = std::max(num, std::fabs(static_cast<double>(got[i]) - ref[i]));
            den = std::max(den, std::fabs(ref[i]));
        }
        return static_cast<float>(den > 0.0 ? num / den : num);
    };

    // Small-M GEMV path
    std::vector<float> h_xgv = rng.vec(static_cast<size_t>(M_gemv) * K, 1.0f);
    std::vector<double> ref_ygv = hsfq_ref::gemm_fwd(h_xgv, ref_deq, M_gemv, K, N);
    QlDevBuf dxgv, dygv;
    const float* dev_xgv = dxgv.up(h_xgv);
    float* dev_ygv = dygv.alloc<float>(static_cast<size_t>(M_gemv) * N);
    if (!dev_xgv || !dev_ygv) return false;
    fp4_gemm_fwd_launch(dev_xgv, dev_codes, dev_scales, dev_ygv, M_gemv, N, K, 0);
    if (!ql_sync()) return false;
    std::vector<float> got_ygv = ql_down(dev_ygv, static_cast<size_t>(M_gemv) * N);

    // Large-M tiled GEMM path + accumulate check
    std::vector<float> h_xgm = rng.vec(static_cast<size_t>(M_gemm) * K, 1.0f);
    std::vector<float> h_y0 = rng.vec(static_cast<size_t>(M_gemm) * N, 0.5f);
    std::vector<double> ref_ygm = hsfq_ref::gemm_fwd(h_xgm, ref_deq, M_gemm, K, N);
    for (size_t i = 0; i < ref_ygm.size(); ++i) ref_ygm[i] += h_y0[i];
    QlDevBuf dxgm, dygm;
    const float* dev_xgm = dxgm.up(h_xgm);
    float* dev_ygm = dygm.up(h_y0);
    if (!dev_xgm || !dev_ygm) return false;
    fp4_gemm_fwd_launch(dev_xgm, dev_codes, dev_scales, dev_ygm, M_gemm, N, K, 1);
    if (!ql_sync()) return false;
    std::vector<float> got_ygm = ql_down(dev_ygm, static_cast<size_t>(M_gemm) * N);

    errs_out[HSF_MXFP4_ST_QUANT_BITEXACT] = static_cast<float>(mismatch);
    errs_out[HSF_MXFP4_ST_DEQUANT_ERR] = static_cast<float>(max_deq_err);
    errs_out[HSF_MXFP4_ST_GEMV_REL] = rel_err(got_ygv, ref_ygv);
    errs_out[HSF_MXFP4_ST_GEMM_REL] = rel_err(got_ygm, ref_ygm);
    const bool pass = (mismatch == 0) && (max_deq_err < 1e-6) &&
                      (errs_out[HSF_MXFP4_ST_GEMV_REL] < 1e-4f) &&
                      (errs_out[HSF_MXFP4_ST_GEMM_REL] < 2e-2f);
    errs_out[HSF_MXFP4_ST_ALL_PASS] = pass ? 1.0f : 0.0f;
    return true;
}
