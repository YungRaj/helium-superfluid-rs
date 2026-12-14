// 100% GPU-resident CUDA inference runner for dense quantized Transformers (GGUF Q4_K / Q6_K / Q8_0 / BF16 / FP32).
// Features:
//   1. Native BF16 (CUDA_R_16BF) Tensor Core prefill GEMM (TILE_N=4096, zero-copy direct GEMM for BF16) & batched BF16 FlashAttention.
//   2. Native BF16 VRAM KV-cache (2x lower VRAM, 2x higher attention bandwidth) + coalesced 4-warp Split-K GEMV & fused Gate+Up+SwiGLU.
//   3. CUDA Graph capture for single-token decode (all N layers + final RMSNorm + lm_head in 1 launch via *d_pos).
#pragma once

#include <vector>

namespace {

enum DenseWeightKind : int32_t {
    DENSE_W_F32 = 0,
    DENSE_W_Q4K = 1,
    DENSE_W_Q6K = 2,
    DENSE_W_Q8_0 = 3,
    DENSE_W_BF16 = 4,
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
    // Native BF16 (CUDA_R_16BF) KV-cache stored as raw uint16_t bit patterns.
    uint16_t* d_k_cache = nullptr;
    uint16_t* d_v_cache = nullptr;
    int32_t kv_cap_tokens = 0;
};

__device__ __forceinline__ uint16_t f32_to_bf16_u16(float f) {
    uint32_t u = __float_as_uint(f);
    // Round-to-nearest-even; preserve NaN payload.
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) return static_cast<uint16_t>((u >> 16) | 0x0040u);
    uint32_t lsb = (u >> 16) & 1u;
    return static_cast<uint16_t>((u + 0x7FFFu + lsb) >> 16);
}

__device__ __forceinline__ float bf16_u16_to_f32(uint16_t b) {
    return __uint_as_float(static_cast<uint32_t>(b) << 16);
}

__global__ void dense_f32_to_bf16_kernel(const float* __restrict__ src, uint16_t* __restrict__ dst, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        dst[idx] = f32_to_bf16_u16(src[idx]);
    }
}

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

__global__ void dense_copy_kv_append_bf16_kernel(
    uint16_t* __restrict__ dst_cache, const float* __restrict__ src, int pos_offset, int seq_q, int kv_dim
) {
    int total = seq_q * kv_dim;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < total) {
        size_t dst_off = static_cast<size_t>(pos_offset) * static_cast<size_t>(kv_dim) + static_cast<size_t>(idx);
        dst_cache[dst_off] = f32_to_bf16_u16(src[idx]);
    }
}

// Indirect-position BF16 KV append for CUDA Graph captured single-token decode (reads pos from *d_pos).
__global__ void dense_copy_kv_append_bf16_indirect_kernel(
    uint16_t* __restrict__ dst_cache, const float* __restrict__ src, const int32_t* __restrict__ d_pos, int kv_dim
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < kv_dim) {
        size_t dst_off = static_cast<size_t>(*d_pos) * static_cast<size_t>(kv_dim) + static_cast<size_t>(idx);
        dst_cache[dst_off] = f32_to_bf16_u16(src[idx]);
    }
}

// Indirect-position single-token RoPE for CUDA Graph captured decode (reads pos from *d_pos).
__global__ void dense_rope_decode_indirect_kernel(
    float* __restrict__ q, float* __restrict__ k,
    const int32_t* __restrict__ d_pos,
    int n_heads, int n_kv_heads, int head_dim, float theta
) {
    int half_dim = head_dim >> 1;
    int total_pairs = (n_heads + n_kv_heads) * half_dim;
    int gid = blockIdx.x * blockDim.x + threadIdx.x;
    if (gid >= total_pairs) return;

    int h = gid / half_dim;
    int i = gid % half_dim;
    float pos = static_cast<float>(*d_pos);
    float freq = 1.0f / powf(theta, static_cast<float>(2 * i) / static_cast<float>(head_dim));
    float angle = pos * freq;
    float c = cosf(angle);
    float s = sinf(angle);

    if (h < n_heads) {
        int base = h * head_dim;
        float x0 = q[base + i];
        float x1 = q[base + i + half_dim];
        q[base + i] = x0 * c - x1 * s;
        q[base + i + half_dim] = x0 * s + x1 * c;
    } else {
        int kh = h - n_heads;
        int base = kh * head_dim;
        float x0 = k[base + i];
        float x1 = k[base + i + half_dim];
        k[base + i] = x0 * c - x1 * s;
        k[base + i + half_dim] = x0 * s + x1 * c;
    }
}

// Dequantize [tn, in_dim] Q4_K rows directly in VRAM into native BF16 (CUDA_R_16BF) w_tile[tn, in_dim].
__global__ void q4k_dequant_rows_bf16_kernel(
    const uint8_t* __restrict__ blocks,
    uint16_t* __restrict__ w_tile_bf16,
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
    size_t src_sb = static_cast<size_t>(row_start + r) * static_cast<size_t>(blocks_per_row) + static_cast<size_t>(sb);
    const uint8_t* blk = blocks + src_sb * 144ULL;
    uint16_t* dst = w_tile_bf16 + (static_cast<size_t>(r) * static_cast<size_t>(blocks_per_row) + static_cast<size_t>(sb)) * 256ULL;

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
        dst[off]      = f32_to_bf16_u16(d1 * static_cast<float>(qbyte & 0x0Fu) - min1);
        dst[off + 32] = f32_to_bf16_u16(d2 * static_cast<float>(qbyte >> 4) - min2);
    }
}

// Dequantize [tn, in_dim] Q6_K rows directly in VRAM into native BF16 (CUDA_R_16BF) w_tile[tn, in_dim].
__global__ void q6k_dequant_rows_bf16_kernel(
    const uint8_t* __restrict__ blocks,
    uint16_t* __restrict__ w_tile_bf16,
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
    size_t src_sb = static_cast<size_t>(row_start + r) * static_cast<size_t>(blocks_per_row) + static_cast<size_t>(sb);
    const uint8_t* blk = blocks + src_sb * 210ULL;
    uint16_t* dst = w_tile_bf16 + (static_cast<size_t>(r) * static_cast<size_t>(blocks_per_row) + static_cast<size_t>(sb)) * 256ULL;

    float d = load_f16_le(blk + 208);
    int32_t is = lane >> 4;

    #pragma unroll
    for (int32_t half_idx = 0; half_idx < 2; ++half_idx) {
        const uint8_t* ql = blk + half_idx * 64;
        const uint8_t* qh = blk + 128 + half_idx * 32;
        int32_t sc_off = 192 + half_idx * 8;
        uint16_t* dst_h = dst + half_idx * 128;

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

        dst_h[lane]      = f32_to_bf16_u16(s1 * static_cast<float>(q1));
        dst_h[lane + 32] = f32_to_bf16_u16(s2 * static_cast<float>(q2));
        dst_h[lane + 64] = f32_to_bf16_u16(s3 * static_cast<float>(q3));
        dst_h[lane + 96] = f32_to_bf16_u16(s4 * static_cast<float>(q4));
    }
}

// Coalesced 4-warp Split-K Q4_K GEMV/small-batch GEMM.
// 4 warps cooperate on 1 output row (grid: (out_dim, m), block: (32, 4)).
// Each warp loads all 128 bytes of `qs` in ONE 128-byte coalesced uint32_t transaction
// and loads `x` via 128-bit coalesced float4 vectors.
__device__ __forceinline__ float q4k_superblock_dot_vec(
    const uint8_t* __restrict__ blk,
    const float* __restrict__ x_sb,
    int32_t lane
) {
    float d = load_f16_le(blk);
    float dmin = load_f16_le(blk + 2);
    const uint8_t* sc = blk + 4;

    // Branchless unpack of all 8 (scale, min) pairs
    uint32_t u0 = static_cast<uint32_t>(sc[0]) | (static_cast<uint32_t>(sc[1]) << 8)
                | (static_cast<uint32_t>(sc[2]) << 16) | (static_cast<uint32_t>(sc[3]) << 24);
    uint32_t u1 = static_cast<uint32_t>(sc[4]) | (static_cast<uint32_t>(sc[5]) << 8)
                | (static_cast<uint32_t>(sc[6]) << 16) | (static_cast<uint32_t>(sc[7]) << 24);
    uint32_t u2 = static_cast<uint32_t>(sc[8]) | (static_cast<uint32_t>(sc[9]) << 8)
                | (static_cast<uint32_t>(sc[10]) << 16) | (static_cast<uint32_t>(sc[11]) << 24);

    uint32_t sc_lo = u0 & 0x3F3F3F3Fu;
    uint32_t mn_lo = u1 & 0x3F3F3F3Fu;
    uint32_t sc_hi = (u2 & 0x0F0F0F0Fu) | (((u0 >> 6) & 0x03030303u) << 4);
    uint32_t mn_hi = ((u2 >> 4) & 0x0F0F0F0Fu) | (((u1 >> 6) & 0x03030303u) << 4);

    int32_t g = lane >> 3;          // 0..3 (which 32-byte qs group)
    int32_t sub = (lane & 7) << 2;  // 0, 4, 8, ..., 28

    // Select the 2 (scale, min) pairs for group g
    uint32_t sc_pair = (g < 2) ? (sc_lo >> (g * 16)) : (sc_hi >> ((g - 2) * 16));
    uint32_t mn_pair = (g < 2) ? (mn_lo >> (g * 16)) : (mn_hi >> ((g - 2) * 16));
    float s_lo = d * static_cast<float>(sc_pair & 0xFFu);
    float m_lo = dmin * static_cast<float>(mn_pair & 0xFFu);
    float s_hi = d * static_cast<float>((sc_pair >> 8) & 0xFFu);
    float m_hi = dmin * static_cast<float>((mn_pair >> 8) & 0xFFu);

    // 1 coalesced 32-bit load from 16-byte-aligned qs (128 bytes across the warp!)
    const uint32_t* qs32 = reinterpret_cast<const uint32_t*>(blk + 16);
    uint32_t q4 = qs32[lane];

    // 2 coalesced 128-bit float4 loads from x_sb
    const float4 xlo = *reinterpret_cast<const float4*>(x_sb + g * 64 + sub);
    const float4 xhi = *reinterpret_cast<const float4*>(x_sb + g * 64 + 32 + sub);

    float sum_lo = xlo.x * (s_lo * static_cast<float>(q4 & 0x0Fu) - m_lo)
                 + xlo.y * (s_lo * static_cast<float>((q4 >> 8) & 0x0Fu) - m_lo)
                 + xlo.z * (s_lo * static_cast<float>((q4 >> 16) & 0x0Fu) - m_lo)
                 + xlo.w * (s_lo * static_cast<float>((q4 >> 24) & 0x0Fu) - m_lo);

    float sum_hi = xhi.x * (s_hi * static_cast<float>((q4 >> 4) & 0x0Fu) - m_hi)
                 + xhi.y * (s_hi * static_cast<float>((q4 >> 12) & 0x0Fu) - m_hi)
                 + xhi.z * (s_hi * static_cast<float>((q4 >> 20) & 0x0Fu) - m_hi)
                 + xhi.w * (s_hi * static_cast<float>((q4 >> 28) & 0x0Fu) - m_hi);

    return sum_lo + sum_hi;
}

__global__ void q4k_matvec_splitk_kernel(
    const uint8_t* __restrict__ blocks,
    const float* __restrict__ x,
    float* __restrict__ y,
    int32_t m,
    int32_t out_dim,
    int32_t in_dim,
    int32_t blocks_per_row
) {
    int32_t n = static_cast<int32_t>(blockIdx.x);
    int32_t mi = static_cast<int32_t>(blockIdx.y);
    int32_t lane = static_cast<int32_t>(threadIdx.x); // 0..31
    int32_t wid = static_cast<int32_t>(threadIdx.y);  // 0..3
    if (mi >= m || n >= out_dim) return;

    const float* x_row = x + static_cast<size_t>(mi) * static_cast<size_t>(in_dim);
    size_t b_row_sb = static_cast<size_t>(n) * static_cast<size_t>(blocks_per_row);
    float acc = 0.0f;

    for (int32_t sb = wid; sb < blocks_per_row; sb += 4) {
        const uint8_t* blk = blocks + (b_row_sb + static_cast<size_t>(sb)) * 144ULL;
        const float* x_sb = x_row + static_cast<size_t>(sb) * 256ULL;
        acc += q4k_superblock_dot_vec(blk, x_sb, lane);
    }

    acc = warp_sum_bcast(acc);
    __shared__ float warp_sums[4];
    if (lane == 0) warp_sums[wid] = acc;
    __syncthreads();
    if (wid == 0 && lane == 0) {
        y[static_cast<size_t>(mi) * static_cast<size_t>(out_dim) + static_cast<size_t>(n)] =
            warp_sums[0] + warp_sums[1] + warp_sums[2] + warp_sums[3];
    }
}

// Fused Q4_K Gate + Up + SwiGLU decode kernel: reads x ONCE, writes silu(gate) * up directly.
// Eliminates d_gate/d_up HBM traffic and swiglu_fwd_kernel launch during decode.
__global__ void q4k_gate_up_swiglu_splitk_kernel(
    const uint8_t* __restrict__ w_gate_blocks,
    const uint8_t* __restrict__ w_up_blocks,
    const float* __restrict__ x,
    float* __restrict__ swiglu_out,
    int32_t hidden_dim,
    int32_t in_dim,
    int32_t blocks_per_row
) {
    int32_t n = static_cast<int32_t>(blockIdx.x);
    int32_t lane = static_cast<int32_t>(threadIdx.x);
    int32_t wid = static_cast<int32_t>(threadIdx.y);
    if (n >= hidden_dim) return;

    size_t b_row_sb = static_cast<size_t>(n) * static_cast<size_t>(blocks_per_row);
    float g_acc = 0.0f;
    float u_acc = 0.0f;

    for (int32_t sb = wid; sb < blocks_per_row; sb += 4) {
        size_t off = (b_row_sb + static_cast<size_t>(sb)) * 144ULL;
        const float* x_sb = x + static_cast<size_t>(sb) * 256ULL;
        g_acc += q4k_superblock_dot_vec(w_gate_blocks + off, x_sb, lane);
        u_acc += q4k_superblock_dot_vec(w_up_blocks + off, x_sb, lane);
    }

    g_acc = warp_sum_bcast(g_acc);
    u_acc = warp_sum_bcast(u_acc);
    __shared__ float g_sums[4];
    __shared__ float u_sums[4];
    if (lane == 0) {
        g_sums[wid] = g_acc;
        u_sums[wid] = u_acc;
    }
    __syncthreads();
    if (wid == 0 && lane == 0) {
        float g = g_sums[0] + g_sums[1] + g_sums[2] + g_sums[3];
        float u = u_sums[0] + u_sums[1] + u_sums[2] + u_sums[3];
        float sig = 1.0f / (1.0f + expf(-g));
        swiglu_out[n] = (g * sig) * u;
    }
}

// 4-warp Split-K Q6_K GEMV/small-batch GEMM (grid: (out_dim, m), block: (32, 4)).
__global__ void q6k_matvec_splitk_kernel(
    const uint8_t* __restrict__ blocks,
    const float* __restrict__ x,
    float* __restrict__ y,
    int32_t m,
    int32_t out_dim,
    int32_t in_dim,
    int32_t blocks_per_row
) {
    int32_t n = static_cast<int32_t>(blockIdx.x);
    int32_t mi = static_cast<int32_t>(blockIdx.y);
    int32_t lane = static_cast<int32_t>(threadIdx.x); // 0..31
    int32_t wid = static_cast<int32_t>(threadIdx.y);  // 0..3
    if (mi >= m || n >= out_dim) return;

    const float* x_row = x + static_cast<size_t>(mi) * static_cast<size_t>(in_dim);
    size_t b_row_sb = static_cast<size_t>(n) * static_cast<size_t>(blocks_per_row);
    int32_t is = lane >> 4;
    float acc = 0.0f;

    for (int32_t sb = wid; sb < blocks_per_row; sb += 4) {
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
    __shared__ float warp_sums[4];
    if (lane == 0) warp_sums[wid] = acc;
    __syncthreads();
    if (wid == 0 && lane == 0) {
        y[static_cast<size_t>(mi) * static_cast<size_t>(out_dim) + static_cast<size_t>(n)] =
            warp_sums[0] + warp_sums[1] + warp_sums[2] + warp_sums[3];
    }
}

// Fused Q6_K Gate + Up + SwiGLU decode kernel (reads x ONCE, writes silu(gate) * up directly).
__global__ void q6k_gate_up_swiglu_splitk_kernel(
    const uint8_t* __restrict__ w_gate_blocks,
    const uint8_t* __restrict__ w_up_blocks,
    const float* __restrict__ x,
    float* __restrict__ swiglu_out,
    int32_t hidden_dim,
    int32_t in_dim,
    int32_t blocks_per_row
) {
    int32_t n = static_cast<int32_t>(blockIdx.x);
    int32_t lane = static_cast<int32_t>(threadIdx.x);
    int32_t wid = static_cast<int32_t>(threadIdx.y);
    if (n >= hidden_dim) return;

    size_t b_row_sb = static_cast<size_t>(n) * static_cast<size_t>(blocks_per_row);
    int32_t is = lane >> 4;
    float g_acc = 0.0f;
    float u_acc = 0.0f;

    for (int32_t sb = wid; sb < blocks_per_row; sb += 4) {
        size_t off = (b_row_sb + static_cast<size_t>(sb)) * 210ULL;
        const uint8_t* gb = w_gate_blocks + off;
        const uint8_t* ub = w_up_blocks + off;
        float gd = load_f16_le(gb + 208);
        float ud = load_f16_le(ub + 208);
        const float* x_sb = x + static_cast<size_t>(sb) * 256ULL;
        float g_sb = 0.0f;
        float u_sb = 0.0f;

        #pragma unroll
        for (int32_t half_idx = 0; half_idx < 2; ++half_idx) {
            const float* x_h = x_sb + half_idx * 128;
            float x0 = x_h[lane];
            float x1 = x_h[lane + 32];
            float x2 = x_h[lane + 64];
            float x3 = x_h[lane + 96];
            int32_t sc_off = 192 + half_idx * 8;

            {
                const uint8_t* ql = gb + half_idx * 64;
                const uint8_t* qh = gb + 128 + half_idx * 32;
                uint8_t ql0 = ql[lane], ql1 = ql[lane + 32], qhv = qh[lane];
                int32_t q1 = static_cast<int32_t>((ql0 & 0x0Fu) | ((qhv & 3u) << 4)) - 32;
                int32_t q2 = static_cast<int32_t>((ql1 & 0x0Fu) | (((qhv >> 2) & 3u) << 4)) - 32;
                int32_t q3 = static_cast<int32_t>((ql0 >> 4)    | (((qhv >> 4) & 3u) << 4)) - 32;
                int32_t q4 = static_cast<int32_t>((ql1 >> 4)    | (((qhv >> 6) & 3u) << 4)) - 32;
                float s1 = static_cast<float>(static_cast<int8_t>(gb[sc_off + is]));
                float s2 = static_cast<float>(static_cast<int8_t>(gb[sc_off + is + 2]));
                float s3 = static_cast<float>(static_cast<int8_t>(gb[sc_off + is + 4]));
                float s4 = static_cast<float>(static_cast<int8_t>(gb[sc_off + is + 6]));
                g_sb += x0 * (s1 * static_cast<float>(q1)) + x1 * (s2 * static_cast<float>(q2))
                      + x2 * (s3 * static_cast<float>(q3)) + x3 * (s4 * static_cast<float>(q4));
            }
            {
                const uint8_t* ql = ub + half_idx * 64;
                const uint8_t* qh = ub + 128 + half_idx * 32;
                uint8_t ql0 = ql[lane], ql1 = ql[lane + 32], qhv = qh[lane];
                int32_t q1 = static_cast<int32_t>((ql0 & 0x0Fu) | ((qhv & 3u) << 4)) - 32;
                int32_t q2 = static_cast<int32_t>((ql1 & 0x0Fu) | (((qhv >> 2) & 3u) << 4)) - 32;
                int32_t q3 = static_cast<int32_t>((ql0 >> 4)    | (((qhv >> 4) & 3u) << 4)) - 32;
                int32_t q4 = static_cast<int32_t>((ql1 >> 4)    | (((qhv >> 6) & 3u) << 4)) - 32;
                float s1 = static_cast<float>(static_cast<int8_t>(ub[sc_off + is]));
                float s2 = static_cast<float>(static_cast<int8_t>(ub[sc_off + is + 2]));
                float s3 = static_cast<float>(static_cast<int8_t>(ub[sc_off + is + 4]));
                float s4 = static_cast<float>(static_cast<int8_t>(ub[sc_off + is + 6]));
                u_sb += x0 * (s1 * static_cast<float>(q1)) + x1 * (s2 * static_cast<float>(q2))
                      + x2 * (s3 * static_cast<float>(q3)) + x3 * (s4 * static_cast<float>(q4));
            }
        }
        g_acc += gd * g_sb;
        u_acc += ud * u_sb;
    }

    g_acc = warp_sum_bcast(g_acc);
    u_acc = warp_sum_bcast(u_acc);
    __shared__ float g_sums[4];
    __shared__ float u_sums[4];
    if (lane == 0) {
        g_sums[wid] = g_acc;
        u_sums[wid] = u_acc;
    }
    __syncthreads();
    if (wid == 0 && lane == 0) {
        float g = g_sums[0] + g_sums[1] + g_sums[2] + g_sums[3];
        float u = u_sums[0] + u_sums[1] + u_sums[2] + u_sums[3];
        float sig = 1.0f / (1.0f + expf(-g));
        swiglu_out[n] = (g * sig) * u;
    }
}

// Dequantize [tn, in_dim] Q8_0 rows (contiguous q[out_dim, in_dim] i8 followed by scales[out_dim, in_dim/32] f32)
// into native BF16 (CUDA_R_16BF) w_tile[tn, in_dim]. 1 warp per 32-element Q8_0 block.
__global__ void q8_0_dequant_rows_bf16_kernel(
    const int8_t* __restrict__ q_all,
    const float* __restrict__ scales_all,
    uint16_t* __restrict__ w_tile_bf16,
    int32_t row_start,
    int32_t tn,
    int32_t in_dim,
    int32_t blocks_per_row
) {
    int32_t blk_idx = static_cast<int32_t>(blockIdx.x);
    int32_t lane = static_cast<int32_t>(threadIdx.x); // 0..31
    int32_t total_blk = tn * blocks_per_row;
    if (blk_idx >= total_blk) return;

    int32_t r = blk_idx / blocks_per_row;
    int32_t b = blk_idx % blocks_per_row;
    size_t src_row = static_cast<size_t>(row_start + r);
    float sc = scales_all[src_row * static_cast<size_t>(blocks_per_row) + static_cast<size_t>(b)];
    int8_t qv = q_all[src_row * static_cast<size_t>(in_dim) + static_cast<size_t>(b) * 32ULL + static_cast<size_t>(lane)];
    w_tile_bf16[static_cast<size_t>(r) * static_cast<size_t>(in_dim) + static_cast<size_t>(b) * 32ULL + static_cast<size_t>(lane)] =
        f32_to_bf16_u16(static_cast<float>(qv) * sc);
}

// Coalesced 4-warp Split-K Q8_0 GEMV/small-batch GEMM (grid: (out_dim, m), block: (32, 4)).
// Fast path (in_dim % 128 == 0): 128-byte coalesced uint32_t weight loads + float4 activation loads.
__global__ void q8_0_matvec_splitk_kernel(
    const int8_t* __restrict__ q_all,
    const float* __restrict__ scales_all,
    const float* __restrict__ x,
    float* __restrict__ y,
    int32_t m,
    int32_t out_dim,
    int32_t in_dim,
    int32_t blocks_per_row
) {
    int32_t n = static_cast<int32_t>(blockIdx.x);
    int32_t mi = static_cast<int32_t>(blockIdx.y);
    int32_t lane = static_cast<int32_t>(threadIdx.x); // 0..31
    int32_t wid = static_cast<int32_t>(threadIdx.y);  // 0..3
    if (mi >= m || n >= out_dim) return;

    const float* x_row = x + static_cast<size_t>(mi) * static_cast<size_t>(in_dim);
    const int8_t* q_row = q_all + static_cast<size_t>(n) * static_cast<size_t>(in_dim);
    const float* s_row = scales_all + static_cast<size_t>(n) * static_cast<size_t>(blocks_per_row);
    float acc = 0.0f;

    int32_t chunks128 = in_dim >> 7; // in_dim / 128
    for (int32_t c = wid; c < chunks128; c += 4) {
        int32_t base = c << 7;
        const uint32_t* q32 = reinterpret_cast<const uint32_t*>(q_row + base);
        uint32_t qv = q32[lane];
        float sc = s_row[(c << 2) + (lane >> 3)];
        const float4 xv = *reinterpret_cast<const float4*>(x_row + base + (lane << 2));
        float b0 = static_cast<float>(static_cast<int8_t>(qv & 0xFFu));
        float b1 = static_cast<float>(static_cast<int8_t>((qv >> 8) & 0xFFu));
        float b2 = static_cast<float>(static_cast<int8_t>((qv >> 16) & 0xFFu));
        float b3 = static_cast<float>(static_cast<int8_t>((qv >> 24) & 0xFFu));
        acc += sc * (xv.x * b0 + xv.y * b1 + xv.z * b2 + xv.w * b3);
    }
    int32_t rem_start = chunks128 << 2; // remaining 32-element blocks
    for (int32_t b = rem_start + wid; b < blocks_per_row; b += 4) {
        int32_t idx = (b << 5) + lane;
        acc += (static_cast<float>(q_row[idx]) * s_row[b]) * x_row[idx];
    }

    acc = warp_sum_bcast(acc);
    __shared__ float warp_sums[4];
    if (lane == 0) warp_sums[wid] = acc;
    __syncthreads();
    if (wid == 0 && lane == 0) {
        y[static_cast<size_t>(mi) * static_cast<size_t>(out_dim) + static_cast<size_t>(n)] =
            warp_sums[0] + warp_sums[1] + warp_sums[2] + warp_sums[3];
    }
}

// Fused Q8_0 Gate + Up + SwiGLU decode kernel (reads x ONCE, writes silu(gate) * up directly).
__global__ void q8_0_gate_up_swiglu_splitk_kernel(
    const int8_t* __restrict__ g_q,
    const float* __restrict__ g_s,
    const int8_t* __restrict__ u_q,
    const float* __restrict__ u_s,
    const float* __restrict__ x,
    float* __restrict__ swiglu_out,
    int32_t hidden_dim,
    int32_t in_dim,
    int32_t blocks_per_row
) {
    int32_t n = static_cast<int32_t>(blockIdx.x);
    int32_t lane = static_cast<int32_t>(threadIdx.x);
    int32_t wid = static_cast<int32_t>(threadIdx.y);
    if (n >= hidden_dim) return;

    const int8_t* gq_row = g_q + static_cast<size_t>(n) * static_cast<size_t>(in_dim);
    const float* gs_row = g_s + static_cast<size_t>(n) * static_cast<size_t>(blocks_per_row);
    const int8_t* uq_row = u_q + static_cast<size_t>(n) * static_cast<size_t>(in_dim);
    const float* us_row = u_s + static_cast<size_t>(n) * static_cast<size_t>(blocks_per_row);
    float g_acc = 0.0f;
    float u_acc = 0.0f;

    int32_t chunks128 = in_dim >> 7;
    for (int32_t c = wid; c < chunks128; c += 4) {
        int32_t base = c << 7;
        const float4 xv = *reinterpret_cast<const float4*>(x + base + (lane << 2));
        int32_t sb = (c << 2) + (lane >> 3);

        uint32_t gqv = reinterpret_cast<const uint32_t*>(gq_row + base)[lane];
        float gsc = gs_row[sb];
        g_acc += gsc * (xv.x * static_cast<float>(static_cast<int8_t>(gqv & 0xFFu))
                      + xv.y * static_cast<float>(static_cast<int8_t>((gqv >> 8) & 0xFFu))
                      + xv.z * static_cast<float>(static_cast<int8_t>((gqv >> 16) & 0xFFu))
                      + xv.w * static_cast<float>(static_cast<int8_t>((gqv >> 24) & 0xFFu)));

        uint32_t uqv = reinterpret_cast<const uint32_t*>(uq_row + base)[lane];
        float usc = us_row[sb];
        u_acc += usc * (xv.x * static_cast<float>(static_cast<int8_t>(uqv & 0xFFu))
                      + xv.y * static_cast<float>(static_cast<int8_t>((uqv >> 8) & 0xFFu))
                      + xv.z * static_cast<float>(static_cast<int8_t>((uqv >> 16) & 0xFFu))
                      + xv.w * static_cast<float>(static_cast<int8_t>((uqv >> 24) & 0xFFu)));
    }
    int32_t rem_start = chunks128 << 2;
    for (int32_t b = rem_start + wid; b < blocks_per_row; b += 4) {
        int32_t idx = (b << 5) + lane;
        float xv = x[idx];
        g_acc += (static_cast<float>(gq_row[idx]) * gs_row[b]) * xv;
        u_acc += (static_cast<float>(uq_row[idx]) * us_row[b]) * xv;
    }

    g_acc = warp_sum_bcast(g_acc);
    u_acc = warp_sum_bcast(u_acc);
    __shared__ float g_sums[4];
    __shared__ float u_sums[4];
    if (lane == 0) {
        g_sums[wid] = g_acc;
        u_sums[wid] = u_acc;
    }
    __syncthreads();
    if (wid == 0 && lane == 0) {
        float g = g_sums[0] + g_sums[1] + g_sums[2] + g_sums[3];
        float u = u_sums[0] + u_sums[1] + u_sums[2] + u_sums[3];
        float sig = 1.0f / (1.0f + expf(-g));
        swiglu_out[n] = (g * sig) * u;
    }
}

// Coalesced 4-warp Split-K BF16 GEMV/small-batch GEMM (grid: (out_dim, m), block: (32, 4)).
// Fast path: 128-bit uint4 (8 BF16 weights/lane = 512 bytes/warp) + two float4 activation loads.
__device__ __forceinline__ float bf16_dot8(uint4 w8, float4 x0, float4 x1) {
    float acc = 0.0f;
    acc += __uint_as_float((w8.x & 0xFFFFu) << 16) * x0.x;
    acc += __uint_as_float(w8.x & 0xFFFF0000u)     * x0.y;
    acc += __uint_as_float((w8.y & 0xFFFFu) << 16) * x0.z;
    acc += __uint_as_float(w8.y & 0xFFFF0000u)     * x0.w;
    acc += __uint_as_float((w8.z & 0xFFFFu) << 16) * x1.x;
    acc += __uint_as_float(w8.z & 0xFFFF0000u)     * x1.y;
    acc += __uint_as_float((w8.w & 0xFFFFu) << 16) * x1.z;
    acc += __uint_as_float(w8.w & 0xFFFF0000u)     * x1.w;
    return acc;
}

__global__ void bf16_matvec_splitk_kernel(
    const uint16_t* __restrict__ w_bf16,
    const float* __restrict__ x,
    float* __restrict__ y,
    int32_t m,
    int32_t out_dim,
    int32_t in_dim
) {
    int32_t n = static_cast<int32_t>(blockIdx.x);
    int32_t mi = static_cast<int32_t>(blockIdx.y);
    int32_t lane = static_cast<int32_t>(threadIdx.x); // 0..31
    int32_t wid = static_cast<int32_t>(threadIdx.y);  // 0..3
    if (mi >= m || n >= out_dim) return;

    const float* x_row = x + static_cast<size_t>(mi) * static_cast<size_t>(in_dim);
    const uint16_t* w_row = w_bf16 + static_cast<size_t>(n) * static_cast<size_t>(in_dim);
    float acc = 0.0f;

    int32_t chunks256 = in_dim >> 8; // in_dim / 256 (16-byte aligned uint4 & float4)
    if ((in_dim & 7) == 0) {
        for (int32_t c = wid; c < chunks256; c += 4) {
            int32_t base = c << 8;
            uint4 w8 = reinterpret_cast<const uint4*>(w_row + base)[lane];
            const float* xp = x_row + base + (lane << 3);
            float4 x0 = *reinterpret_cast<const float4*>(xp);
            float4 x1 = *reinterpret_cast<const float4*>(xp + 4);
            acc += bf16_dot8(w8, x0, x1);
        }
        int32_t rem_base = chunks256 << 8;
        for (int32_t idx = rem_base + wid * 32 + lane; idx < in_dim; idx += 128) {
            acc += bf16_u16_to_f32(w_row[idx]) * x_row[idx];
        }
    } else {
        for (int32_t idx = wid * 32 + lane; idx < in_dim; idx += 128) {
            acc += bf16_u16_to_f32(w_row[idx]) * x_row[idx];
        }
    }

    acc = warp_sum_bcast(acc);
    __shared__ float warp_sums[4];
    if (lane == 0) warp_sums[wid] = acc;
    __syncthreads();
    if (wid == 0 && lane == 0) {
        y[static_cast<size_t>(mi) * static_cast<size_t>(out_dim) + static_cast<size_t>(n)] =
            warp_sums[0] + warp_sums[1] + warp_sums[2] + warp_sums[3];
    }
}

// Fused BF16 Gate + Up + SwiGLU decode kernel (reads x ONCE via float4, weights via 128-bit uint4).
__global__ void bf16_gate_up_swiglu_splitk_kernel(
    const uint16_t* __restrict__ w_gate_bf16,
    const uint16_t* __restrict__ w_up_bf16,
    const float* __restrict__ x,
    float* __restrict__ swiglu_out,
    int32_t hidden_dim,
    int32_t in_dim
) {
    int32_t n = static_cast<int32_t>(blockIdx.x);
    int32_t lane = static_cast<int32_t>(threadIdx.x);
    int32_t wid = static_cast<int32_t>(threadIdx.y);
    if (n >= hidden_dim) return;

    const uint16_t* g_row = w_gate_bf16 + static_cast<size_t>(n) * static_cast<size_t>(in_dim);
    const uint16_t* u_row = w_up_bf16 + static_cast<size_t>(n) * static_cast<size_t>(in_dim);
    float g_acc = 0.0f;
    float u_acc = 0.0f;

    int32_t chunks256 = in_dim >> 8;
    if ((in_dim & 7) == 0) {
        for (int32_t c = wid; c < chunks256; c += 4) {
            int32_t base = c << 8;
            const float* xp = x + base + (lane << 3);
            float4 x0 = *reinterpret_cast<const float4*>(xp);
            float4 x1 = *reinterpret_cast<const float4*>(xp + 4);
            uint4 gw8 = reinterpret_cast<const uint4*>(g_row + base)[lane];
            uint4 uw8 = reinterpret_cast<const uint4*>(u_row + base)[lane];
            g_acc += bf16_dot8(gw8, x0, x1);
            u_acc += bf16_dot8(uw8, x0, x1);
        }
        int32_t rem_base = chunks256 << 8;
        for (int32_t idx = rem_base + wid * 32 + lane; idx < in_dim; idx += 128) {
            float xv = x[idx];
            g_acc += bf16_u16_to_f32(g_row[idx]) * xv;
            u_acc += bf16_u16_to_f32(u_row[idx]) * xv;
        }
    } else {
        for (int32_t idx = wid * 32 + lane; idx < in_dim; idx += 128) {
            float xv = x[idx];
            g_acc += bf16_u16_to_f32(g_row[idx]) * xv;
            u_acc += bf16_u16_to_f32(u_row[idx]) * xv;
        }
    }

    g_acc = warp_sum_bcast(g_acc);
    u_acc = warp_sum_bcast(u_acc);
    __shared__ float g_sums[4];
    __shared__ float u_sums[4];
    if (lane == 0) {
        g_sums[wid] = g_acc;
        u_sums[wid] = u_acc;
    }
    __syncthreads();
    if (wid == 0 && lane == 0) {
        float g = g_sums[0] + g_sums[1] + g_sums[2] + g_sums[3];
        float u = u_sums[0] + u_sums[1] + u_sums[2] + u_sums[3];
        float sig = 1.0f / (1.0f + expf(-g));
        swiglu_out[n] = (g * sig) * u;
    }
}

// BF16 FlashAttention prefill helpers:
__global__ void flash_prep_q_bf16_kernel(
    const float* __restrict__ q,
    uint16_t* __restrict__ q_h_bf16,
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
        q_h_bf16[dst] = f32_to_bf16_u16(q[idx]);
        o_h[dst] = 0.0f;
    }
    int n_rows = n_heads * seq_q;
    if (idx < n_rows) {
        row_m[idx] = -1e30f;
        row_l[idx] = 0.0f;
    }
}

__global__ void flash_gather_kv_tile_bf16_kernel(
    const uint16_t* __restrict__ k_cache_bf16,
    const uint16_t* __restrict__ v_cache_bf16,
    uint16_t* __restrict__ k_tile_bf16,
    uint16_t* __restrict__ v_tile_bf16,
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
    k_tile_bf16[dst] = k_cache_bf16[src];
    v_tile_bf16[dst] = v_cache_bf16[src];
}

__global__ void flash_online_softmax_bf16_kernel(
    const float* __restrict__ s_buf,
    uint16_t* __restrict__ p_bf16,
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
    const float* s_row = s_buf + static_cast<size_t>(row) * bkv;
    uint16_t* p_row = p_bf16 + static_cast<size_t>(row) * bkv;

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
            p_row[j] = f32_to_bf16_u16(p);
            sum_p += p;
        } else {
            p_row[j] = 0u;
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

// GQA-grouped KV-sharing Split-K BF16 single-token decode attention (CUDA Graph compatible!).
// Grid: (n_kv_heads, num_splits), Block: (32, group_size) (group_size <= 16).
// All `group_size` query heads sharing `kvh` cooperatively load 4 KV tokens at a time into
// shared memory (reading HBM ONCE instead of `group_size` times -> 8x less HBM KV traffic!).
__global__ void causal_gqa_decode_splitk_grouped_bf16_indirect_kernel(
    const float* __restrict__ q,
    const uint16_t* __restrict__ k_bf16,
    const uint16_t* __restrict__ v_bf16,
    const int32_t* __restrict__ d_pos,
    float* __restrict__ split_o,
    float* __restrict__ split_m,
    float* __restrict__ split_l,
    int n_heads, int n_kv_heads, int head_dim,
    int num_splits, float scale
) {
    int kvh = blockIdx.x;
    int s = blockIdx.y;
    int lane = threadIdx.x;
    int g = threadIdx.y;
    int group_size = blockDim.y;
    if (kvh >= n_kv_heads || s >= num_splits) return;

    int h = kvh * group_size + g;
    int seq_kv = (*d_pos) + 1;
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

    constexpr int TILE_T = 4;
    __shared__ float s_k[TILE_T * 256];
    __shared__ float s_v[TILE_T * 256];

    int tid = g * 32 + lane;
    int n_threads = group_size * 32;

    float m = -1e30f;
    float l = 0.0f;
    for (int base_t = t0; base_t < t1; base_t += TILE_T) {
        int bt = min(TILE_T, t1 - base_t);
        int total_elems = bt * head_dim;
        for (int idx = tid; idx < total_elems; idx += n_threads) {
            int tt = idx / head_dim;
            int d = idx % head_dim;
            size_t kv_off = (static_cast<size_t>(base_t + tt) * n_kv_heads + kvh) * head_dim + d;
            s_k[tt * 256 + d] = bf16_u16_to_f32(k_bf16[kv_off]);
            s_v[tt * 256 + d] = bf16_u16_to_f32(v_bf16[kv_off]);
        }
        __syncthreads();

        for (int tt = 0; tt < bt; ++tt) {
            const float* k_sh = s_k + tt * 256;
            const float* v_sh = s_v + tt * 256;
            float partial = 0.0f;
            float v_reg[8];
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                int d = lane + i * 32;
                if (d < head_dim) {
                    partial += q_reg[i] * k_sh[d];
                    v_reg[i] = v_sh[d];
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
        __syncthreads();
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

// Indirect-position BF16 Split-K single-token decode attention fallback (group_size > 16).
__global__ void causal_gqa_decode_splitk_bf16_indirect_kernel(
    const float* __restrict__ q,
    const uint16_t* __restrict__ k_bf16,
    const uint16_t* __restrict__ v_bf16,
    const int32_t* __restrict__ d_pos,
    float* __restrict__ split_o,
    float* __restrict__ split_m,
    float* __restrict__ split_l,
    int n_heads, int n_kv_heads, int head_dim,
    int num_splits, float scale
) {
    int h = blockIdx.x;
    int s = blockIdx.y;
    int lane = threadIdx.x;
    if (h >= n_heads || s >= num_splits) return;

    int seq_kv = (*d_pos) + 1;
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
        const uint16_t* k_ptr = k_bf16 + (static_cast<size_t>(skv) * n_kv_heads + kvh) * head_dim;
        const uint16_t* v_ptr = v_bf16 + (static_cast<size_t>(skv) * n_kv_heads + kvh) * head_dim;
        float partial = 0.0f;
        float v_reg[8];
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            int d = lane + i * 32;
            if (d < head_dim) {
                partial += q_reg[i] * bf16_u16_to_f32(k_ptr[d]);
                v_reg[i] = bf16_u16_to_f32(v_ptr[d]);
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

// Small-batch (2 <= seq_q < 16) BF16-KV causal GQA fallback kernel.
__global__ void causal_gqa_bf16_small_kernel(
    const float* __restrict__ q,
    const uint16_t* __restrict__ k_bf16,
    const uint16_t* __restrict__ v_bf16,
    float* __restrict__ out,
    int seq_q, int seq_kv, int n_heads, int n_kv_heads, int head_dim,
    int pos_offset, float scale
) {
    int idx = blockIdx.x;
    int total_qh = seq_q * n_heads;
    if (idx >= total_qh) return;
    int lane = threadIdx.x;

    int group_size = n_heads / n_kv_heads;
    int h = idx % n_heads;
    int sq = idx / n_heads;
    int kvh = h / group_size;
    int max_kv = min(seq_kv - 1, pos_offset + sq);

    const float* q_ptr = q + (sq * n_heads + h) * head_dim;
    float* o_ptr = out + (sq * n_heads + h) * head_dim;
    float q_reg[8], acc[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        int d = lane + i * 32;
        q_reg[i] = (d < head_dim) ? q_ptr[d] : 0.0f;
        acc[i] = 0.0f;
    }
    float m = -1e30f;
    float l = 0.0f;
    for (int skv = 0; skv <= max_kv; ++skv) {
        const uint16_t* k_ptr = k_bf16 + (static_cast<size_t>(skv) * n_kv_heads + kvh) * head_dim;
        const uint16_t* v_ptr = v_bf16 + (static_cast<size_t>(skv) * n_kv_heads + kvh) * head_dim;
        float partial = 0.0f;
        float v_reg[8];
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            int d = lane + i * 32;
            if (d < head_dim) {
                partial += q_reg[i] * bf16_u16_to_f32(k_ptr[d]);
                v_reg[i] = bf16_u16_to_f32(v_ptr[d]);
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

    cudaStream_t stream = nullptr;
    cublasHandle_t cublas = nullptr;
    std::vector<GpuDenseLayer> layers;
    float* d_final_norm = nullptr;
    GpuDenseWeight lm_head;

    // CUDA Graph decode state (invalidated whenever any layer's KV-cache reallocates)
    int32_t* d_pos = nullptr;
    cudaGraphExec_t decode_graph_exec = nullptr;
    bool decode_graph_valid = false;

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

    // Native BF16 scratch for Tensor Core prefill GEMMs and FlashAttention
    uint16_t* d_w_tile_bf16 = nullptr;
    size_t w_tile_elems = 0;
    uint16_t* d_act_bf16 = nullptr;
    size_t act_bf16_elems = 0;
    uint16_t* d_qh_bf16 = nullptr;
    float* d_oh = nullptr;
    uint16_t* d_kt_bf16 = nullptr;
    uint16_t* d_vt_bf16 = nullptr;
    float* d_s = nullptr;
    uint16_t* d_p_bf16 = nullptr;
    float* d_rm = nullptr;
    float* d_rl = nullptr;

    // Split-K decode scratch + final logits
    float* d_so = nullptr;
    float* d_sm = nullptr;
    float* d_sl = nullptr;
    float* d_logits = nullptr;

    static constexpr int32_t TILE_N = 4096;
    static constexpr int32_t FLASH_BKV = 512;
    static constexpr int32_t DECODE_SPLITS = 64;
    static constexpr int32_t MAX_VERIFY_K = 16;
    float* d_logits_batch = nullptr;

    void invalidate_decode_graph() {
        if (decode_graph_exec) {
            cudaGraphExecDestroy(decode_graph_exec);
            decode_graph_exec = nullptr;
        }
        decode_graph_valid = false;
    }

    ~GpuDenseRunner() {
        invalidate_decode_graph();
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
        if (d_w_tile_bf16) cudaFree(d_w_tile_bf16);
        if (d_act_bf16) cudaFree(d_act_bf16);
        if (d_so) cudaFree(d_so);
        if (d_sm) cudaFree(d_sm);
        if (d_sl) cudaFree(d_sl);
        if (d_logits) cudaFree(d_logits);
        if (d_logits_batch) cudaFree(d_logits_batch);
        if (d_pos) cudaFree(d_pos);
        if (cublas) cublasDestroy(cublas);
        if (stream) cudaStreamDestroy(stream);
    }

    void free_scratch() {
        invalidate_decode_graph();
        float** fptrs[] = {
            &d_x, &d_norm, &d_q, &d_q_tmp, &d_k, &d_k_tmp, &d_v,
            &d_attn_out, &d_proj_out, &d_gate, &d_up, &d_swiglu,
            &d_oh, &d_s, &d_rm, &d_rl
        };
        for (auto* p : fptrs) {
            if (*p) { cudaFree(*p); *p = nullptr; }
        }
        uint16_t** bptrs[] = { &d_qh_bf16, &d_kt_bf16, &d_vt_bf16, &d_p_bf16 };
        for (auto* p : bptrs) {
            if (*p) { cudaFree(*p); *p = nullptr; }
        }
        max_chunk = 0;
    }

    bool ensure_scratch(int32_t seq_q) {
        if (!d_pos) {
            if (cudaMalloc(&d_pos, sizeof(int32_t)) != cudaSuccess) return false;
        }
        if (!d_logits) {
            if (cudaMalloc(&d_logits, static_cast<size_t>(vocab_size) * sizeof(float)) != cudaSuccess) return false;
        }
        if (!d_so) {
            size_t so_n = static_cast<size_t>(n_heads) * DECODE_SPLITS * head_dim;
            size_t sm_n = static_cast<size_t>(n_heads) * DECODE_SPLITS;
            if (cudaMalloc(&d_so, so_n * sizeof(float)) != cudaSuccess ||
                cudaMalloc(&d_sm, sm_n * sizeof(float)) != cudaSuccess ||
                cudaMalloc(&d_sl, sm_n * sizeof(float)) != cudaSuccess) return false;
        }
        if (seq_q <= max_chunk) return true;
        free_scratch();
        int32_t cap = std::max(seq_q, 2048);
        size_t q_dim = static_cast<size_t>(n_heads) * head_dim;
        size_t kv_dim = static_cast<size_t>(n_kv_heads) * head_dim;
        auto alloc_f = [](float*& ptr, size_t n) -> bool {
            return cudaMalloc(&ptr, std::max<size_t>(n, 1) * sizeof(float)) == cudaSuccess;
        };
        auto alloc_b = [](uint16_t*& ptr, size_t n) -> bool {
            return cudaMalloc(&ptr, std::max<size_t>(n, 1) * sizeof(uint16_t)) == cudaSuccess;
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
            !alloc_b(d_qh_bf16, static_cast<size_t>(n_heads) * cap * head_dim) ||
            !alloc_f(d_oh, static_cast<size_t>(n_heads) * cap * head_dim) ||
            !alloc_b(d_kt_bf16, static_cast<size_t>(n_kv_heads) * FLASH_BKV * head_dim) ||
            !alloc_b(d_vt_bf16, static_cast<size_t>(n_kv_heads) * FLASH_BKV * head_dim) ||
            !alloc_f(d_s, static_cast<size_t>(n_heads) * cap * FLASH_BKV) ||
            !alloc_b(d_p_bf16, static_cast<size_t>(n_heads) * cap * FLASH_BKV) ||
            !alloc_f(d_rm, static_cast<size_t>(n_heads) * cap) ||
            !alloc_f(d_rl, static_cast<size_t>(n_heads) * cap)) {
            free_scratch();
            return false;
        }
        max_chunk = cap;
        return true;
    }

    bool ensure_act_bf16_buffer(int32_t in_dim, int32_t m) {
        size_t need_a = static_cast<size_t>(m) * static_cast<size_t>(in_dim);
        if (need_a > act_bf16_elems || !d_act_bf16) {
            if (d_act_bf16) cudaFree(d_act_bf16);
            d_act_bf16 = nullptr;
            act_bf16_elems = 0;
            if (cudaMalloc(&d_act_bf16, need_a * sizeof(uint16_t)) != cudaSuccess) return false;
            act_bf16_elems = need_a;
        }
        return true;
    }

    bool ensure_bf16_buffers(int32_t out_dim, int32_t in_dim, int32_t m) {
        size_t need_w = static_cast<size_t>(std::min(TILE_N, out_dim)) * static_cast<size_t>(in_dim);
        if (need_w > w_tile_elems || !d_w_tile_bf16) {
            if (d_w_tile_bf16) cudaFree(d_w_tile_bf16);
            d_w_tile_bf16 = nullptr;
            w_tile_elems = 0;
            if (cudaMalloc(&d_w_tile_bf16, need_w * sizeof(uint16_t)) != cudaSuccess) return false;
            w_tile_elems = need_w;
        }
        return ensure_act_bf16_buffer(in_dim, m);
    }

    bool ensure_kv_cap(GpuDenseLayer& l, int32_t needed_tokens) {
        if (needed_tokens <= l.kv_cap_tokens) return true;
        invalidate_decode_graph();
        int32_t new_cap = l.kv_cap_tokens > 0 ? l.kv_cap_tokens : 4096;
        while (new_cap < needed_tokens) new_cap *= 2;
        if (new_cap > max_seq_len) new_cap = max_seq_len;
        if (new_cap < needed_tokens) return false;
        size_t kv_dim = static_cast<size_t>(n_kv_heads) * head_dim;
        size_t bytes = static_cast<size_t>(new_cap) * kv_dim * sizeof(uint16_t);
        uint16_t* new_k = nullptr;
        uint16_t* new_v = nullptr;
        if (cudaMalloc(&new_k, bytes) != cudaSuccess || cudaMalloc(&new_v, bytes) != cudaSuccess) {
            if (new_k) cudaFree(new_k);
            if (new_v) cudaFree(new_v);
            return false;
        }
        if (l.kv_cap_tokens > 0 && l.d_k_cache && l.d_v_cache) {
            size_t old_bytes = static_cast<size_t>(l.kv_cap_tokens) * kv_dim * sizeof(uint16_t);
            cudaMemcpyAsync(new_k, l.d_k_cache, old_bytes, cudaMemcpyDeviceToDevice, stream);
            cudaMemcpyAsync(new_v, l.d_v_cache, old_bytes, cudaMemcpyDeviceToDevice, stream);
            cudaStreamSynchronize(stream);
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
        } else if (kind == DENSE_W_Q8_0) {
            if ((in_dim % 32) != 0) return false;
            size_t q_bytes = static_cast<size_t>(out_dim) * static_cast<size_t>(in_dim);
            size_t s_bytes = static_cast<size_t>(out_dim) * static_cast<size_t>(in_dim / 32) * sizeof(float);
            bytes = q_bytes + s_bytes;
        } else if (kind == DENSE_W_BF16) {
            bytes = static_cast<size_t>(out_dim) * static_cast<size_t>(in_dim) * sizeof(uint16_t);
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
        if (w.kind == DENSE_W_BF16) {
            const uint16_t* d_w_bf16 = static_cast<const uint16_t*>(w.d_ptr);
            if (m < 8) {
                dim3 grid(w.out_dim, m);
                dim3 block(32, 4);
                bf16_matvec_splitk_kernel<<<grid, block, 0, stream>>>(
                    d_w_bf16, d_in, d_out, m, w.out_dim, w.in_dim
                );
                return true;
            }
            if (!ensure_act_bf16_buffer(w.in_dim, m)) return false;
            int n_act = m * w.in_dim;
            dense_f32_to_bf16_kernel<<<(n_act + 255) / 256, 256, 0, stream>>>(d_in, d_act_bf16, n_act);
            // Direct full-matrix native CUDA_R_16BF Tensor Core GEMM (zero dequantization, zero tiling!)
            cublasGemmEx(
                cublas, CUBLAS_OP_T, CUBLAS_OP_N,
                w.out_dim, m, w.in_dim,
                &alpha,
                d_w_bf16, CUDA_R_16BF, w.in_dim,
                d_act_bf16, CUDA_R_16BF, w.in_dim,
                &beta,
                d_out, CUDA_R_32F, w.out_dim,
                CUBLAS_COMPUTE_32F,
                CUBLAS_GEMM_DEFAULT_TENSOR_OP
            );
            return true;
        }
        if (w.kind == DENSE_W_Q8_0) {
            int32_t blocks_per_row = w.in_dim / 32;
            const int8_t* d_q = static_cast<const int8_t*>(w.d_ptr);
            const float* d_s = reinterpret_cast<const float*>(
                static_cast<const uint8_t*>(w.d_ptr) + static_cast<size_t>(w.out_dim) * static_cast<size_t>(w.in_dim)
            );
            if (m < 8) {
                dim3 grid(w.out_dim, m);
                dim3 block(32, 4);
                q8_0_matvec_splitk_kernel<<<grid, block, 0, stream>>>(
                    d_q, d_s, d_in, d_out, m, w.out_dim, w.in_dim, blocks_per_row
                );
                return true;
            }
            if (!ensure_bf16_buffers(w.out_dim, w.in_dim, m)) return false;
            int n_act = m * w.in_dim;
            dense_f32_to_bf16_kernel<<<(n_act + 255) / 256, 256, 0, stream>>>(d_in, d_act_bf16, n_act);
            for (int32_t n0 = 0; n0 < w.out_dim; n0 += TILE_N) {
                int32_t tn = std::min(TILE_N, w.out_dim - n0);
                int32_t total_blk = tn * blocks_per_row;
                q8_0_dequant_rows_bf16_kernel<<<total_blk, 32, 0, stream>>>(
                    d_q, d_s, d_w_tile_bf16, n0, tn, w.in_dim, blocks_per_row
                );
                cublasGemmEx(
                    cublas, CUBLAS_OP_T, CUBLAS_OP_N,
                    tn, m, w.in_dim,
                    &alpha,
                    d_w_tile_bf16, CUDA_R_16BF, w.in_dim,
                    d_act_bf16, CUDA_R_16BF, w.in_dim,
                    &beta,
                    d_out + n0, CUDA_R_32F, w.out_dim,
                    CUBLAS_COMPUTE_32F,
                    CUBLAS_GEMM_DEFAULT_TENSOR_OP
                );
            }
            return true;
        }
        int32_t blocks_per_row = w.in_dim / 256;
        const uint8_t* d_blocks = static_cast<const uint8_t*>(w.d_ptr);
        if (m < 8) {
            dim3 grid(w.out_dim, m);
            dim3 block(32, 4);
            if (w.kind == DENSE_W_Q4K) {
                q4k_matvec_splitk_kernel<<<grid, block, 0, stream>>>(
                    d_blocks, d_in, d_out, m, w.out_dim, w.in_dim, blocks_per_row
                );
            } else {
                q6k_matvec_splitk_kernel<<<grid, block, 0, stream>>>(
                    d_blocks, d_in, d_out, m, w.out_dim, w.in_dim, blocks_per_row
                );
            }
            return true;
        }
        if (!ensure_bf16_buffers(w.out_dim, w.in_dim, m)) return false;
        int n_act = m * w.in_dim;
        dense_f32_to_bf16_kernel<<<(n_act + 255) / 256, 256, 0, stream>>>(d_in, d_act_bf16, n_act);

        for (int32_t n0 = 0; n0 < w.out_dim; n0 += TILE_N) {
            int32_t tn = std::min(TILE_N, w.out_dim - n0);
            int32_t total_sb = tn * blocks_per_row;
            if (w.kind == DENSE_W_Q4K) {
                q4k_dequant_rows_bf16_kernel<<<total_sb, 32, 0, stream>>>(
                    d_blocks, d_w_tile_bf16, n0, tn, blocks_per_row
                );
            } else {
                q6k_dequant_rows_bf16_kernel<<<total_sb, 32, 0, stream>>>(
                    d_blocks, d_w_tile_bf16, n0, tn, blocks_per_row
                );
            }
            // Native CUDA_R_16BF Tensor Core GEMM (true Hopper WGMMA / Ada / Blackwell BF16 path)
            cublasGemmEx(
                cublas, CUBLAS_OP_T, CUBLAS_OP_N,
                tn, m, w.in_dim,
                &alpha,
                d_w_tile_bf16, CUDA_R_16BF, w.in_dim,
                d_act_bf16, CUDA_R_16BF, w.in_dim,
                &beta,
                d_out + n0, CUDA_R_32F, w.out_dim,
                CUBLAS_COMPUTE_32F,
                CUBLAS_GEMM_DEFAULT_TENSOR_OP
            );
        }
        return true;
    }

    // Emit the complete single-token decode pass onto `stream` (used both eagerly and inside CUDA Graph capture).
    bool emit_decode_pass() {
        int32_t q_dim = n_heads * head_dim;
        int32_t kv_dim = n_kv_heads * head_dim;
        float scale = 1.0f / sqrtf(static_cast<float>(head_dim));
        int32_t x_blocks = (dim + 255) / 256;
        int32_t ffn_blocks = (hidden_dim + 255) / 256;
        int32_t kv_blocks = (kv_dim + 255) / 256;
        int32_t rope_pairs = (n_heads + n_kv_heads) * (head_dim / 2);
        int32_t rope_blocks = (rope_pairs + 255) / 256;
        dim3 split_grid(n_heads, DECODE_SPLITS);

        for (int32_t li = 0; li < n_layers; ++li) {
            auto& l = layers[static_cast<size_t>(li)];
            rmsnorm_fwd_kernel<<<1, 256, 0, stream>>>(d_x, l.d_attn_norm, d_norm, nullptr, 1, dim, rms_eps);
            if (!linear_gpu(l.wq, d_norm, d_q, 1)) return false;
            if (!linear_gpu(l.wk, d_norm, d_k, 1)) return false;
            if (!linear_gpu(l.wv, d_norm, d_v, 1)) return false;

            if (l.d_bq) dense_add_bias_rows_kernel<<<(q_dim + 255) / 256, 256, 0, stream>>>(d_q, l.d_bq, 1, q_dim);
            if (l.d_bk) dense_add_bias_rows_kernel<<<kv_blocks, 256, 0, stream>>>(d_k, l.d_bk, 1, kv_dim);
            if (l.d_bv) dense_add_bias_rows_kernel<<<kv_blocks, 256, 0, stream>>>(d_v, l.d_bv, 1, kv_dim);

            if (l.d_q_norm) {
                rmsnorm_fwd_kernel<<<n_heads, 128, 0, stream>>>(d_q, l.d_q_norm, d_q_tmp, nullptr, n_heads, head_dim, rms_eps);
                cudaMemcpyAsync(d_q, d_q_tmp, static_cast<size_t>(q_dim) * sizeof(float), cudaMemcpyDeviceToDevice, stream);
            }
            if (l.d_k_norm) {
                rmsnorm_fwd_kernel<<<n_kv_heads, 128, 0, stream>>>(d_k, l.d_k_norm, d_k_tmp, nullptr, n_kv_heads, head_dim, rms_eps);
                cudaMemcpyAsync(d_k, d_k_tmp, static_cast<size_t>(kv_dim) * sizeof(float), cudaMemcpyDeviceToDevice, stream);
            }

            dense_rope_decode_indirect_kernel<<<rope_blocks, 256, 0, stream>>>(
                d_q, d_k, d_pos, n_heads, n_kv_heads, head_dim, rope_theta
            );
            dense_copy_kv_append_bf16_indirect_kernel<<<kv_blocks, 256, 0, stream>>>(l.d_k_cache, d_k, d_pos, kv_dim);
            dense_copy_kv_append_bf16_indirect_kernel<<<kv_blocks, 256, 0, stream>>>(l.d_v_cache, d_v, d_pos, kv_dim);

            int32_t group_size = n_heads / n_kv_heads;
            if ((n_heads % n_kv_heads) == 0 && group_size >= 1 && group_size <= 16) {
                dim3 g_grid(n_kv_heads, DECODE_SPLITS);
                dim3 g_block(32, group_size);
                causal_gqa_decode_splitk_grouped_bf16_indirect_kernel<<<g_grid, g_block, 0, stream>>>(
                    d_q, l.d_k_cache, l.d_v_cache, d_pos, d_so, d_sm, d_sl,
                    n_heads, n_kv_heads, head_dim, DECODE_SPLITS, scale
                );
            } else {
                causal_gqa_decode_splitk_bf16_indirect_kernel<<<split_grid, 32, 0, stream>>>(
                    d_q, l.d_k_cache, l.d_v_cache, d_pos, d_so, d_sm, d_sl,
                    n_heads, n_kv_heads, head_dim, DECODE_SPLITS, scale
                );
            }
            causal_gqa_decode_reduce_kernel<<<n_heads, 32, 0, stream>>>(
                d_so, d_sm, d_sl, d_attn_out, n_heads, head_dim, DECODE_SPLITS
            );

            if (!linear_gpu(l.wo, d_attn_out, d_proj_out, 1)) return false;
            dense_add_residual_kernel<<<x_blocks, 256, 0, stream>>>(d_x, d_proj_out, dim);

            rmsnorm_fwd_kernel<<<1, 256, 0, stream>>>(d_x, l.d_ffn_norm, d_norm, nullptr, 1, dim, rms_eps);
            if (l.w_gate.kind == DENSE_W_Q4K && l.w_up.kind == DENSE_W_Q4K) {
                dim3 mlp_grid(hidden_dim, 1);
                dim3 mlp_block(32, 4);
                q4k_gate_up_swiglu_splitk_kernel<<<mlp_grid, mlp_block, 0, stream>>>(
                    static_cast<const uint8_t*>(l.w_gate.d_ptr),
                    static_cast<const uint8_t*>(l.w_up.d_ptr),
                    d_norm, d_swiglu, hidden_dim, dim, dim / 256
                );
            } else if (l.w_gate.kind == DENSE_W_Q6K && l.w_up.kind == DENSE_W_Q6K) {
                dim3 mlp_grid(hidden_dim, 1);
                dim3 mlp_block(32, 4);
                q6k_gate_up_swiglu_splitk_kernel<<<mlp_grid, mlp_block, 0, stream>>>(
                    static_cast<const uint8_t*>(l.w_gate.d_ptr),
                    static_cast<const uint8_t*>(l.w_up.d_ptr),
                    d_norm, d_swiglu, hidden_dim, dim, dim / 256
                );
            } else if (l.w_gate.kind == DENSE_W_Q8_0 && l.w_up.kind == DENSE_W_Q8_0) {
                dim3 mlp_grid(hidden_dim, 1);
                dim3 mlp_block(32, 4);
                size_t q_bytes = static_cast<size_t>(hidden_dim) * static_cast<size_t>(dim);
                const int8_t* gq = static_cast<const int8_t*>(l.w_gate.d_ptr);
                const float* gs = reinterpret_cast<const float*>(static_cast<const uint8_t*>(l.w_gate.d_ptr) + q_bytes);
                const int8_t* uq = static_cast<const int8_t*>(l.w_up.d_ptr);
                const float* us = reinterpret_cast<const float*>(static_cast<const uint8_t*>(l.w_up.d_ptr) + q_bytes);
                q8_0_gate_up_swiglu_splitk_kernel<<<mlp_grid, mlp_block, 0, stream>>>(
                    gq, gs, uq, us, d_norm, d_swiglu, hidden_dim, dim, dim / 32
                );
            } else if (l.w_gate.kind == DENSE_W_BF16 && l.w_up.kind == DENSE_W_BF16) {
                dim3 mlp_grid(hidden_dim, 1);
                dim3 mlp_block(32, 4);
                bf16_gate_up_swiglu_splitk_kernel<<<mlp_grid, mlp_block, 0, stream>>>(
                    static_cast<const uint16_t*>(l.w_gate.d_ptr),
                    static_cast<const uint16_t*>(l.w_up.d_ptr),
                    d_norm, d_swiglu, hidden_dim, dim
                );
            } else {
                if (!linear_gpu(l.w_gate, d_norm, d_gate, 1)) return false;
                if (!linear_gpu(l.w_up, d_norm, d_up, 1)) return false;
                swiglu_fwd_kernel<<<ffn_blocks, 256, 0, stream>>>(d_gate, d_up, d_swiglu, hidden_dim);
            }
            if (!linear_gpu(l.w_down, d_swiglu, d_proj_out, 1)) return false;
            dense_add_residual_kernel<<<x_blocks, 256, 0, stream>>>(d_x, d_proj_out, dim);
        }

        rmsnorm_fwd_kernel<<<1, 256, 0, stream>>>(d_x, d_final_norm, d_norm, nullptr, 1, dim, rms_eps);
        if (!linear_gpu(lm_head, d_norm, d_logits, 1)) return false;
        return true;
    }

    void attention_prefill_gpu(const GpuDenseLayer& l, int32_t seq_q, int32_t pos_offset, int32_t seq_kv) {
        float scale = 1.0f / sqrtf(static_cast<float>(head_dim));
        if (seq_q >= 16 && (n_heads % n_kv_heads) == 0) {
            int32_t group_size = n_heads / n_kv_heads;
            int32_t m_g = group_size * seq_q;
            int32_t max_kv_total = std::min(seq_kv, pos_offset + seq_q);
            int total_q = seq_q * n_heads * head_dim;
            int prep_blocks = (total_q + 255) / 256;
            flash_prep_q_bf16_kernel<<<prep_blocks, 256, 0, stream>>>(
                d_q, d_qh_bf16, d_oh, d_rm, d_rl, seq_q, n_heads, head_dim
            );

            const float one = 1.0f;
            const float zero = 0.0f;
            int n_rows = n_heads * seq_q;
            for (int32_t k0 = 0; k0 < max_kv_total; k0 += FLASH_BKV) {
                int32_t bkv = std::min(FLASH_BKV, max_kv_total - k0);
                int total_kv = bkv * n_kv_heads * head_dim;
                int kv_blocks = (total_kv + 255) / 256;
                flash_gather_kv_tile_bf16_kernel<<<kv_blocks, 256, 0, stream>>>(
                    l.d_k_cache, l.d_v_cache, d_kt_bf16, d_vt_bf16, k0, bkv, n_kv_heads, head_dim
                );
                // Native BF16 Tensor Core S = scale * Q_h @ K_t^T
                cublasGemmStridedBatchedEx(
                    cublas, CUBLAS_OP_T, CUBLAS_OP_N,
                    bkv, m_g, head_dim,
                    &scale,
                    d_kt_bf16, CUDA_R_16BF, head_dim, static_cast<long long>(bkv) * head_dim,
                    d_qh_bf16, CUDA_R_16BF, head_dim, static_cast<long long>(m_g) * head_dim,
                    &zero,
                    d_s, CUDA_R_32F, bkv, static_cast<long long>(m_g) * bkv,
                    n_kv_heads,
                    CUBLAS_COMPUTE_32F,
                    CUBLAS_GEMM_DEFAULT_TENSOR_OP
                );
                flash_online_softmax_bf16_kernel<<<n_rows, 32, 0, stream>>>(
                    d_s, d_p_bf16, d_oh, d_rm, d_rl, n_heads, seq_q, bkv, head_dim, pos_offset, k0
                );
                // Native BF16 Tensor Core O_h += P_bf16 @ V_t_bf16
                cublasGemmStridedBatchedEx(
                    cublas, CUBLAS_OP_N, CUBLAS_OP_N,
                    head_dim, m_g, bkv,
                    &one,
                    d_vt_bf16, CUDA_R_16BF, head_dim, static_cast<long long>(bkv) * head_dim,
                    d_p_bf16, CUDA_R_16BF, bkv, static_cast<long long>(m_g) * bkv,
                    &one,
                    d_oh, CUDA_R_32F, head_dim, static_cast<long long>(m_g) * head_dim,
                    n_kv_heads,
                    CUBLAS_COMPUTE_32F,
                    CUBLAS_GEMM_DEFAULT_TENSOR_OP
                );
            }
            flash_finalize_out_kernel<<<prep_blocks, 256, 0, stream>>>(
                d_oh, d_rm, d_rl, d_attn_out, nullptr, seq_q, n_heads, head_dim
            );
            return;
        }
        int total_qh = seq_q * n_heads;
        causal_gqa_bf16_small_kernel<<<total_qh, 32, 0, stream>>>(
            d_q, l.d_k_cache, l.d_v_cache, d_attn_out,
            seq_q, seq_kv, n_heads, n_kv_heads, head_dim, pos_offset, scale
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
    if (cudaStreamCreateWithFlags(&r->stream, cudaStreamNonBlocking) != cudaSuccess) {
        delete r;
        return nullptr;
    }
    if (cublasCreate(&r->cublas) != CUBLAS_STATUS_SUCCESS) {
        delete r;
        return nullptr;
    }
    cublasSetStream(r->cublas, r->stream);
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

    for (int32_t li = 0; li < r->n_layers; ++li) {
        if (!r->ensure_kv_cap(r->layers[static_cast<size_t>(li)], seq_kv)) return 0;
    }

    // Fast CUDA Graph path for single-token decode (seq_q == 1 && compute_logits && head_dim <= 256)
    if (seq_q == 1 && compute_logits && logits_out && r->head_dim <= 256) {
        cudaMemcpyAsync(r->d_x, hidden_embeds, static_cast<size_t>(r->dim) * sizeof(float), cudaMemcpyHostToDevice, r->stream);
        cudaMemcpyAsync(r->d_pos, &pos_offset, sizeof(int32_t), cudaMemcpyHostToDevice, r->stream);

        if (!r->decode_graph_valid) {
            cudaGraph_t graph = nullptr;
            if (cudaStreamBeginCapture(r->stream, cudaStreamCaptureModeRelaxed) == cudaSuccess) {
                bool ok = r->emit_decode_pass();
                cudaError_t end_err = cudaStreamEndCapture(r->stream, &graph);
                if (ok && end_err == cudaSuccess && graph) {
                    if (cudaGraphInstantiate(&r->decode_graph_exec, graph, 0) == cudaSuccess) {
                        r->decode_graph_valid = true;
                    }
                }
                if (graph) cudaGraphDestroy(graph);
            }
        }

        if (r->decode_graph_valid && r->decode_graph_exec) {
            cudaGraphLaunch(r->decode_graph_exec, r->stream);
        } else {
            if (!r->emit_decode_pass()) return 0;
        }
        cudaMemcpyAsync(logits_out, r->d_logits, static_cast<size_t>(r->vocab_size) * sizeof(float), cudaMemcpyDeviceToHost, r->stream);
        cudaStreamSynchronize(r->stream);
        return 1;
    }

    // Prefill / multi-token chunk path (native BF16 Tensor Core GEMMs + batched BF16 FlashAttention)
    int32_t q_dim = r->n_heads * r->head_dim;
    int32_t kv_dim = r->n_kv_heads * r->head_dim;
    cudaMemcpyAsync(r->d_x, hidden_embeds, static_cast<size_t>(seq_q) * r->dim * sizeof(float), cudaMemcpyHostToDevice, r->stream);

    int32_t n_x = seq_q * r->dim;
    int32_t x_blocks = (n_x + 255) / 256;
    int32_t n_ffn = seq_q * r->hidden_dim;
    int32_t ffn_blocks = (n_ffn + 255) / 256;
    int32_t kv_copy_blocks = (seq_q * kv_dim + 255) / 256;
    dim3 rope_block(32, 4);

    for (int32_t li = 0; li < r->n_layers; ++li) {
        auto& l = r->layers[static_cast<size_t>(li)];
        rmsnorm_fwd_kernel<<<seq_q, 256, 0, r->stream>>>(r->d_x, l.d_attn_norm, r->d_norm, nullptr, seq_q, r->dim, r->rms_eps);
        if (!r->linear_gpu(l.wq, r->d_norm, r->d_q, seq_q)) return 0;
        if (!r->linear_gpu(l.wk, r->d_norm, r->d_k, seq_q)) return 0;
        if (!r->linear_gpu(l.wv, r->d_norm, r->d_v, seq_q)) return 0;

        if (l.d_bq) dense_add_bias_rows_kernel<<<(seq_q * q_dim + 255) / 256, 256, 0, r->stream>>>(r->d_q, l.d_bq, seq_q, q_dim);
        if (l.d_bk) dense_add_bias_rows_kernel<<<(seq_q * kv_dim + 255) / 256, 256, 0, r->stream>>>(r->d_k, l.d_bk, seq_q, kv_dim);
        if (l.d_bv) dense_add_bias_rows_kernel<<<(seq_q * kv_dim + 255) / 256, 256, 0, r->stream>>>(r->d_v, l.d_bv, seq_q, kv_dim);

        if (l.d_q_norm) {
            int32_t q_rows = seq_q * r->n_heads;
            rmsnorm_fwd_kernel<<<q_rows, 128, 0, r->stream>>>(r->d_q, l.d_q_norm, r->d_q_tmp, nullptr, q_rows, r->head_dim, r->rms_eps);
            cudaMemcpyAsync(r->d_q, r->d_q_tmp, static_cast<size_t>(seq_q) * q_dim * sizeof(float), cudaMemcpyDeviceToDevice, r->stream);
        }
        if (l.d_k_norm) {
            int32_t k_rows = seq_q * r->n_kv_heads;
            rmsnorm_fwd_kernel<<<k_rows, 128, 0, r->stream>>>(r->d_k, l.d_k_norm, r->d_k_tmp, nullptr, k_rows, r->head_dim, r->rms_eps);
            cudaMemcpyAsync(r->d_k, r->d_k_tmp, static_cast<size_t>(seq_q) * kv_dim * sizeof(float), cudaMemcpyDeviceToDevice, r->stream);
        }

        rope_kernel<<<seq_q, rope_block, 0, r->stream>>>(r->d_q, r->d_k, seq_q, seq_q, r->n_heads, r->n_kv_heads, r->head_dim, pos_offset, r->rope_theta, 0);
        dense_copy_kv_append_bf16_kernel<<<kv_copy_blocks, 256, 0, r->stream>>>(l.d_k_cache, r->d_k, pos_offset, seq_q, kv_dim);
        dense_copy_kv_append_bf16_kernel<<<kv_copy_blocks, 256, 0, r->stream>>>(l.d_v_cache, r->d_v, pos_offset, seq_q, kv_dim);

        r->attention_prefill_gpu(l, seq_q, pos_offset, seq_kv);
        if (!r->linear_gpu(l.wo, r->d_attn_out, r->d_proj_out, seq_q)) return 0;
        dense_add_residual_kernel<<<x_blocks, 256, 0, r->stream>>>(r->d_x, r->d_proj_out, n_x);

        rmsnorm_fwd_kernel<<<seq_q, 256, 0, r->stream>>>(r->d_x, l.d_ffn_norm, r->d_norm, nullptr, seq_q, r->dim, r->rms_eps);
        if (!r->linear_gpu(l.w_gate, r->d_norm, r->d_gate, seq_q)) return 0;
        if (!r->linear_gpu(l.w_up, r->d_norm, r->d_up, seq_q)) return 0;
        swiglu_fwd_kernel<<<ffn_blocks, 256, 0, r->stream>>>(r->d_gate, r->d_up, r->d_swiglu, n_ffn);
        if (!r->linear_gpu(l.w_down, r->d_swiglu, r->d_proj_out, seq_q)) return 0;
        dense_add_residual_kernel<<<x_blocks, 256, 0, r->stream>>>(r->d_x, r->d_proj_out, n_x);
    }

    if (compute_logits == 2 && logits_out && seq_q <= GpuDenseRunner::MAX_VERIFY_K) {
        if (!r->d_logits_batch) {
            if (cudaMalloc(&r->d_logits_batch, static_cast<size_t>(GpuDenseRunner::MAX_VERIFY_K) * static_cast<size_t>(r->vocab_size) * sizeof(float)) != cudaSuccess) {
                return 0;
            }
        }
        rmsnorm_fwd_kernel<<<seq_q, 256, 0, r->stream>>>(r->d_x, r->d_final_norm, r->d_norm, nullptr, seq_q, r->dim, r->rms_eps);
        if (!r->linear_gpu(r->lm_head, r->d_norm, r->d_logits_batch, seq_q)) return 0;
        cudaMemcpyAsync(logits_out, r->d_logits_batch, static_cast<size_t>(seq_q) * static_cast<size_t>(r->vocab_size) * sizeof(float), cudaMemcpyDeviceToHost, r->stream);
    } else if (compute_logits == 1 && logits_out) {
        const float* d_last_x = r->d_x + static_cast<size_t>(seq_q - 1) * r->dim;
        rmsnorm_fwd_kernel<<<1, 256, 0, r->stream>>>(d_last_x, r->d_final_norm, r->d_norm, nullptr, 1, r->dim, r->rms_eps);
        if (!r->linear_gpu(r->lm_head, r->d_norm, r->d_logits, 1)) return 0;
        cudaMemcpyAsync(logits_out, r->d_logits, static_cast<size_t>(r->vocab_size) * sizeof(float), cudaMemcpyDeviceToHost, r->stream);
    }
    cudaStreamSynchronize(r->stream);
    return 1;
}

void hsf_cuda_dense_destroy(void* handle) {
    auto* r = static_cast<GpuDenseRunner*>(handle);
    delete r;
}

} // extern "C"
