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
    // Optional fused contiguous BF16 weight slabs (wq/wk/wv and w_gate/w_up point into these when set).
    uint16_t* d_w_qkv_bf16 = nullptr;
    uint16_t* d_w_gate_up_bf16 = nullptr;
    // Native BF16 (CUDA_R_16BF) KV-cache OR per-head-scaled FP8 E4M3fn KV-cache.
    uint16_t* d_k_cache = nullptr;
    uint16_t* d_v_cache = nullptr;
    uint8_t* d_k_cache_fp8 = nullptr;
    uint8_t* d_v_cache_fp8 = nullptr;
    float* d_k_scale = nullptr;
    float* d_v_scale = nullptr;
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

// Fast pure-bitwise IEEE-754 F32 <-> FP8 E4M3fn (bias=7, max=448.0, no header dependency, sm_75+).
__device__ __forceinline__ uint8_t f32_to_fp8_e4m3_u8(float x) {
    uint32_t u = __float_as_uint(x);
    uint32_t sign = (u >> 24) & 0x80u;
    uint32_t abs_u = u & 0x7FFFFFFFu;
    if (abs_u >= 0x43E00000u) return static_cast<uint8_t>(sign | 0x7Eu); // clamp to +-448.0
    if (abs_u < 0x3B000000u) return static_cast<uint8_t>(sign);          // underflow to +-0
    int32_t exp = static_cast<int32_t>((abs_u >> 23) & 0xFFu) - 127 + 7;
    uint32_t mant = abs_u & 0x7FFFFFu;
    if (exp <= 0) {
        // Subnormal E4M3: 1.mant shifted right by (1 - exp)
        uint32_t full = (0x800000u | mant);
        int32_t shift = 21 - exp;
        uint32_t q = (shift < 31) ? ((full + (1u << (shift - 1))) >> shift) : 0u;
        if (q > 7u) q = 7u;
        return static_cast<uint8_t>(sign | q);
    }
    // Round-to-nearest on 3 mantissa bits
    uint32_t r = mant + 0x080000u;
    if (r >= 0x800000u) {
        r = 0u;
        exp += 1;
    }
    if (exp >= 15) return static_cast<uint8_t>(sign | 0x7Eu);
    return static_cast<uint8_t>(sign | (static_cast<uint32_t>(exp) << 3) | (r >> 20));
}

__device__ __forceinline__ float fp8_e4m3_u8_to_f32(uint8_t b) {
    uint32_t sign = static_cast<uint32_t>(b & 0x80u) << 24;
    uint32_t exp = (b >> 3) & 0x0Fu;
    uint32_t mant = b & 0x07u;
    if (exp == 0u) {
        if (mant == 0u) return __uint_as_float(sign);
        float val = static_cast<float>(mant) * (1.0f / 512.0f); // 2^-9 * mant
        return (sign != 0u) ? -val : val;
    }
    uint32_t f32_exp = (exp + (127u - 7u)) << 23;
    uint32_t f32_mant = mant << 20;
    return __uint_as_float(sign | f32_exp | f32_mant);
}

// GPU-side step advance for multi-step async decode (eliminates per-token cudaStreamSynchronize!).
__global__ void dense_advance_step_kernel(
    int32_t* __restrict__ d_cur_tok,
    const int32_t* __restrict__ d_next_tok,
    int32_t* __restrict__ d_pos,
    int32_t* __restrict__ d_out_ring,
    int32_t step_idx
) {
    int32_t t = *d_next_tok;
    d_out_ring[step_idx] = t;
    *d_cur_tok = t;
    *d_pos = (*d_pos) + 1;
}

// GPU-side generation-only repetition penalty (256-token sliding ring, once per distinct token,
// race-free via shared-memory deduplication; bit-identical to CPU `apply_generation_penalty`).
__global__ void dense_apply_gen_penalty_kernel(
    float* __restrict__ logits,
    const int32_t* __restrict__ pen_ring,
    const int32_t* __restrict__ pen_len_ptr,
    const float* __restrict__ pen_val_ptr,
    int32_t vocab_size
) {
    __shared__ int32_t s_ring[256];
    int tid = threadIdx.x;
    int len = *pen_len_ptr;
    if (len > 256) len = 256;
    float pen = *pen_val_ptr;
    if (tid < len) s_ring[tid] = pen_ring[tid];
    __syncthreads();
    if (tid >= len || pen == 1.0f || pen <= 0.0f) return;
    int32_t tok = s_ring[tid];
    if (tok < 0 || tok >= vocab_size) return;
    for (int j = 0; j < tid; ++j) {
        if (s_ring[j] == tok) return;
    }
    float v = logits[tok];
    logits[tok] = (v > 0.0f) ? (v / pen) : (v * pen);
}

// GPU-side step advance with sliding-window generated-token ring update for penalized multi-step greedy decode.
__global__ void dense_advance_step_pen_kernel(
    int32_t* __restrict__ d_cur_tok,
    const int32_t* __restrict__ d_next_tok,
    int32_t* __restrict__ d_pos,
    int32_t* __restrict__ d_out_ring,
    int32_t* __restrict__ d_pen_ring,
    int32_t* __restrict__ d_pen_len,
    int32_t* __restrict__ d_pen_head,
    int32_t step_idx
) {
    int32_t t = *d_next_tok;
    d_out_ring[step_idx] = t;
    *d_cur_tok = t;
    *d_pos = (*d_pos) + 1;
    int32_t head = *d_pen_head;
    d_pen_ring[head & 255] = t;
    *d_pen_head = (head + 1) & 255;
    int32_t len = *d_pen_len;
    if (len < 256) *d_pen_len = len + 1;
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

// Fused RMSNorm -> BF16 output (eliminates intermediate F32 write + dense_f32_to_bf16_kernel launch).
__global__ void dense_rmsnorm_to_bf16_kernel(
    const float* __restrict__ x,
    const float* __restrict__ w,
    uint16_t* __restrict__ out_bf16,
    int rows, int dim, float eps
) {
    int r = static_cast<int>(blockIdx.x);
    if (r >= rows) return;
    int tid = static_cast<int>(threadIdx.x);
    int bdim = static_cast<int>(blockDim.x);
    const float* xr = x + static_cast<size_t>(r) * dim;
    uint16_t* orow = out_bf16 + static_cast<size_t>(r) * dim;

    float ss = 0.0f;
    for (int i = tid; i < dim; i += bdim) {
        float v = xr[i];
        ss += v * v;
    }
    ss = warp_sum_bcast(ss);
    __shared__ float smem[8];
    int wid = tid >> 5;
    int lane = tid & 31;
    if (lane == 0) smem[wid] = ss;
    __syncthreads();
    if (tid == 0) {
        float tot = 0.0f;
        int nw = bdim >> 5;
        for (int k = 0; k < nw; ++k) tot += smem[k];
        smem[0] = rsqrtf(tot / static_cast<float>(dim) + eps);
    }
    __syncthreads();
    float inv = smem[0];
    for (int i = tid; i < dim; i += bdim) {
        orow[i] = f32_to_bf16_u16(xr[i] * inv * w[i]);
    }
}

// Fused ResidualAdd (x += proj) + RMSNorm -> BF16 output (1 pass over x instead of 3 kernels).
__global__ void dense_residual_rmsnorm_to_bf16_kernel(
    float* __restrict__ x,
    const float* __restrict__ proj,
    const float* __restrict__ w,
    uint16_t* __restrict__ out_bf16,
    int rows, int dim, float eps
) {
    int r = static_cast<int>(blockIdx.x);
    if (r >= rows) return;
    int tid = static_cast<int>(threadIdx.x);
    int bdim = static_cast<int>(blockDim.x);
    float* xr = x + static_cast<size_t>(r) * dim;
    const float* pr = proj + static_cast<size_t>(r) * dim;
    uint16_t* orow = out_bf16 + static_cast<size_t>(r) * dim;

    float ss = 0.0f;
    for (int i = tid; i < dim; i += bdim) {
        float v = xr[i] + pr[i];
        xr[i] = v;
        ss += v * v;
    }
    ss = warp_sum_bcast(ss);
    __shared__ float smem[8];
    int wid = tid >> 5;
    int lane = tid & 31;
    if (lane == 0) smem[wid] = ss;
    __syncthreads();
    if (tid == 0) {
        float tot = 0.0f;
        int nw = bdim >> 5;
        for (int k = 0; k < nw; ++k) tot += smem[k];
        smem[0] = rsqrtf(tot / static_cast<float>(dim) + eps);
    }
    __syncthreads();
    float inv = smem[0];
    for (int i = tid; i < dim; i += bdim) {
        orow[i] = f32_to_bf16_u16(xr[i] * inv * w[i]);
    }
}

// Fused ResidualAdd (x += proj) + RMSNorm -> F32 output (eliminates 2*n_layers launches in CUDA Graph decode).
__global__ void dense_residual_rmsnorm_f32_kernel(
    float* __restrict__ x,
    const float* __restrict__ proj,
    const float* __restrict__ w,
    float* __restrict__ out_f32,
    int rows, int dim, float eps
) {
    int r = static_cast<int>(blockIdx.x);
    if (r >= rows) return;
    int tid = static_cast<int>(threadIdx.x);
    int bdim = static_cast<int>(blockDim.x);
    float* xr = x + static_cast<size_t>(r) * dim;
    const float* pr = proj + static_cast<size_t>(r) * dim;
    float* orow = out_f32 + static_cast<size_t>(r) * dim;

    float ss = 0.0f;
    for (int i = tid; i < dim; i += bdim) {
        float v = xr[i] + pr[i];
        xr[i] = v;
        ss += v * v;
    }
    ss = warp_sum_bcast(ss);
    __shared__ float smem[8];
    int wid = tid >> 5;
    int lane = tid & 31;
    if (lane == 0) smem[wid] = ss;
    __syncthreads();
    if (tid == 0) {
        float tot = 0.0f;
        int nw = bdim >> 5;
        for (int k = 0; k < nw; ++k) tot += smem[k];
        smem[0] = rsqrtf(tot / static_cast<float>(dim) + eps);
    }
    __syncthreads();
    float inv = smem[0];
    for (int i = tid; i < dim; i += bdim) {
        orow[i] = xr[i] * inv * w[i];
    }
}

// Fused SwiGLU -> BF16 output (eliminates dense_f32_to_bf16_kernel before w_down).
__global__ void dense_swiglu_to_bf16_kernel(
    const float* __restrict__ gate,
    const float* __restrict__ up,
    uint16_t* __restrict__ out_bf16,
    int n
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        float g = gate[idx];
        float sig = 1.0f / (1.0f + expf(-g));
        out_bf16[idx] = f32_to_bf16_u16((g * sig) * up[idx]);
    }
}

// Split fused QKV GEMM output [seq_q, q_dim + 2*kv_dim] into d_q, d_k, d_v.
__global__ void dense_split_qkv_kernel(
    const float* __restrict__ qkv,
    float* __restrict__ q,
    float* __restrict__ k,
    float* __restrict__ v,
    int seq_q, int q_dim, int kv_dim
) {
    int total_row = q_dim + 2 * kv_dim;
    int total = seq_q * total_row;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    int r = idx / total_row;
    int c = idx % total_row;
    float val = qkv[idx];
    if (c < q_dim) {
        q[static_cast<size_t>(r) * q_dim + c] = val;
    } else if (c < q_dim + kv_dim) {
        k[static_cast<size_t>(r) * kv_dim + (c - q_dim)] = val;
    } else {
        v[static_cast<size_t>(r) * kv_dim + (c - q_dim - kv_dim)] = val;
    }
}

// Fused split + SwiGLU -> BF16 from concatenated Gate+Up GEMM output [seq_q, 2*hidden_dim].
__global__ void dense_swiglu_split_to_bf16_kernel(
    const float* __restrict__ gate_up,
    uint16_t* __restrict__ out_bf16,
    int seq_q, int hidden_dim
) {
    int total = seq_q * hidden_dim;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    int r = idx / hidden_dim;
    int c = idx % hidden_dim;
    size_t row_off = static_cast<size_t>(r) * static_cast<size_t>(hidden_dim) * 2ULL;
    float g = gate_up[row_off + c];
    float u = gate_up[row_off + hidden_dim + c];
    float sig = 1.0f / (1.0f + expf(-g));
    out_bf16[idx] = f32_to_bf16_u16((g * sig) * u);
}

// Fused ResidualAdd (x += bf16(proj_bf16)) + RMSNorm -> BF16 output (enables BF16->BF16 WGMMA on wo & w_down).
__global__ void dense_residual_bf16_rmsnorm_to_bf16_kernel(
    float* __restrict__ x,
    const uint16_t* __restrict__ proj_bf16,
    const float* __restrict__ w,
    uint16_t* __restrict__ out_bf16,
    int rows, int dim, float eps
) {
    int r = static_cast<int>(blockIdx.x);
    if (r >= rows) return;
    int tid = static_cast<int>(threadIdx.x);
    int bdim = static_cast<int>(blockDim.x);
    float* xr = x + static_cast<size_t>(r) * dim;
    const uint16_t* pr = proj_bf16 + static_cast<size_t>(r) * dim;
    uint16_t* orow = out_bf16 + static_cast<size_t>(r) * dim;

    float ss = 0.0f;
    for (int i = tid; i < dim; i += bdim) {
        float v = xr[i] + bf16_u16_to_f32(pr[i]);
        xr[i] = v;
        ss += v * v;
    }
    ss = warp_sum_bcast(ss);
    __shared__ float smem[8];
    int wid = tid >> 5;
    int lane = tid & 31;
    if (lane == 0) smem[wid] = ss;
    __syncthreads();
    if (tid == 0) {
        float tot = 0.0f;
        int nw = bdim >> 5;
        for (int k = 0; k < nw; ++k) tot += smem[k];
        smem[0] = rsqrtf(tot / static_cast<float>(dim) + eps);
    }
    __syncthreads();
    float inv = smem[0];
    for (int i = tid; i < dim; i += bdim) {
        orow[i] = f32_to_bf16_u16(xr[i] * inv * w[i]);
    }
}

__global__ void dense_add_residual_bf16_kernel(float* __restrict__ dst, const uint16_t* __restrict__ src_bf16, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        dst[idx] += bf16_u16_to_f32(src_bf16[idx]);
    }
}

// Indirect GPU embedding lookup from BF16 tok_embeddings (runs inside CUDA Graph, zero H2D embed copy!).
__global__ void dense_embed_lookup_indirect_kernel(
    const uint16_t* __restrict__ tok_embd_bf16,
    const int32_t* __restrict__ d_tok,
    float* __restrict__ d_x,
    int32_t dim, int32_t vocab_size, float embed_scale
) {
    int32_t i = static_cast<int32_t>(blockIdx.x * blockDim.x + threadIdx.x);
    if (i >= dim) return;
    int32_t tid = *d_tok;
    if (tid < 0) tid = 0;
    if (tid >= vocab_size) tid = vocab_size - 1;
    d_x[i] = bf16_u16_to_f32(tok_embd_bf16[static_cast<size_t>(tid) * static_cast<size_t>(dim) + static_cast<size_t>(i)]) * embed_scale;
}

// 2-stage parallel GPU argmax over vocab_size logits (~15 us, eliminates 608 KB D2H logit copy on greedy decode!).
static constexpr int32_t ARGMAX_BLOCKS = 256;

__global__ void dense_argmax_stage1_kernel(
    const float* __restrict__ logits,
    float* __restrict__ block_vals,
    int32_t* __restrict__ block_idxs,
    int32_t vocab_size
) {
    int32_t tid = static_cast<int32_t>(threadIdx.x);
    int32_t bid = static_cast<int32_t>(blockIdx.x);
    int32_t stride = static_cast<int32_t>(gridDim.x) * static_cast<int32_t>(blockDim.x);
    float best_v = -1e38f;
    int32_t best_i = 0;
    for (int32_t i = bid * static_cast<int32_t>(blockDim.x) + tid; i < vocab_size; i += stride) {
        float v = logits[i];
        if (v > best_v) { best_v = v; best_i = i; }
    }
    // Warp reduce
    for (int off = 16; off > 0; off >>= 1) {
        float ov = __shfl_xor_sync(0xffffffffu, best_v, off);
        int32_t oi = __shfl_xor_sync(0xffffffffu, best_i, off);
        if (ov > best_v || (ov == best_v && oi < best_i)) { best_v = ov; best_i = oi; }
    }
    __shared__ float sv[8];
    __shared__ int32_t si[8];
    int32_t wid = tid >> 5;
    int32_t lane = tid & 31;
    if (lane == 0) { sv[wid] = best_v; si[wid] = best_i; }
    __syncthreads();
    if (wid == 0) {
        float v = (lane < 8) ? sv[lane] : -1e38f;
        int32_t idx = (lane < 8) ? si[lane] : 0;
        for (int off = 4; off > 0; off >>= 1) {
            float ov = __shfl_xor_sync(0xffffffffu, v, off);
            int32_t oi = __shfl_xor_sync(0xffffffffu, idx, off);
            if (ov > v || (ov == v && oi < idx)) { v = ov; idx = oi; }
        }
        if (lane == 0) { block_vals[bid] = v; block_idxs[bid] = idx; }
    }
}

__global__ void dense_argmax_stage2_kernel(
    const float* __restrict__ block_vals,
    const int32_t* __restrict__ block_idxs,
    int32_t* __restrict__ d_out_tok
) {
    int32_t tid = static_cast<int32_t>(threadIdx.x); // 0..255
    float best_v = block_vals[tid];
    int32_t best_i = block_idxs[tid];
    for (int off = 16; off > 0; off >>= 1) {
        float ov = __shfl_xor_sync(0xffffffffu, best_v, off);
        int32_t oi = __shfl_xor_sync(0xffffffffu, best_i, off);
        if (ov > best_v || (ov == best_v && oi < best_i)) { best_v = ov; best_i = oi; }
    }
    __shared__ float sv[8];
    __shared__ int32_t si[8];
    int32_t wid = tid >> 5;
    int32_t lane = tid & 31;
    if (lane == 0) { sv[wid] = best_v; si[wid] = best_i; }
    __syncthreads();
    if (wid == 0) {
        float v = (lane < 8) ? sv[lane] : -1e38f;
        int32_t idx = (lane < 8) ? si[lane] : 0;
        for (int off = 4; off > 0; off >>= 1) {
            float ov = __shfl_xor_sync(0xffffffffu, v, off);
            int32_t oi = __shfl_xor_sync(0xffffffffu, idx, off);
            if (ov > v || (ov == v && oi < idx)) { v = ov; idx = oi; }
        }
        if (lane == 0) { *d_out_tok = idx; }
    }
}

// Load-time repack of raw 210-byte GGUF Q6_K super-blocks into 16-byte-aligned 288-byte GPU-native blocks:
//   bytes   0..255: int8_t qs[256] (unpacked signed 6-bit weights in [-32, 31], 100% 16-byte aligned)
//   bytes 256..287: uint16_t d_sc[16] (pre-multiplied BF16(d * sc[0..15]) for all 16 sub-blocks of 16 weights)
// Enables pure hardware __dp4a on Q6_K (including Q4_K_M's 640 MB Q6_K lm_head!).
__global__ void q6k_repack_210_to_288_kernel(
    const uint8_t* __restrict__ raw210,
    uint8_t* __restrict__ dst288,
    size_t total_sb
) {
    size_t sb = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (sb >= total_sb) return;
    const uint8_t* blk = raw210 + sb * 210ULL;
    int8_t* dst_q = reinterpret_cast<int8_t*>(dst288 + sb * 288ULL);
    uint16_t* dst_sc = reinterpret_cast<uint16_t*>(dst288 + sb * 288ULL + 256ULL);

    float d = load_f16_le(blk + 208);
    for (int j = 0; j < 16; ++j) {
        dst_sc[j] = f32_to_bf16_u16(d * static_cast<float>(static_cast<int8_t>(blk[192 + j])));
    }
    for (int half_idx = 0; half_idx < 2; ++half_idx) {
        const uint8_t* ql = blk + half_idx * 64;
        const uint8_t* qh = blk + 128 + half_idx * 32;
        int8_t* dq = dst_q + half_idx * 128;
        for (int l = 0; l < 32; ++l) {
            uint8_t ql0 = ql[l];
            uint8_t ql1 = ql[l + 32];
            uint8_t qhv = qh[l];
            dq[l]      = static_cast<int8_t>(static_cast<int32_t>((ql0 & 0x0Fu) | ((qhv & 3u) << 4)) - 32);
            dq[l + 32] = static_cast<int8_t>(static_cast<int32_t>((ql1 & 0x0Fu) | (((qhv >> 2) & 3u) << 4)) - 32);
            dq[l + 64] = static_cast<int8_t>(static_cast<int32_t>((ql0 >> 4)    | (((qhv >> 4) & 3u) << 4)) - 32);
            dq[l + 96] = static_cast<int8_t>(static_cast<int32_t>((ql1 >> 4)    | (((qhv >> 6) & 3u) << 4)) - 32);
        }
    }
}

__global__ void q6k_repacked_dequant_rows_bf16_kernel(
    const uint8_t* __restrict__ blocks288,
    uint16_t* __restrict__ w_tile_bf16,
    int32_t row_start, int32_t tn, int32_t blocks_per_row
) {
    int32_t sb_idx = static_cast<int32_t>(blockIdx.x);
    int32_t lane = static_cast<int32_t>(threadIdx.x); // 0..31
    if (sb_idx >= tn * blocks_per_row) return;
    int32_t r = sb_idx / blocks_per_row;
    int32_t sb = sb_idx % blocks_per_row;
    size_t src_sb = static_cast<size_t>(row_start + r) * static_cast<size_t>(blocks_per_row) + static_cast<size_t>(sb);
    const uint8_t* blk = blocks288 + src_sb * 288ULL;
    const int8_t* qs = reinterpret_cast<const int8_t*>(blk);
    const uint16_t* d_sc = reinterpret_cast<const uint16_t*>(blk + 256);
    uint16_t* dst = w_tile_bf16 + (static_cast<size_t>(r) * static_cast<size_t>(blocks_per_row) + static_cast<size_t>(sb)) * 256ULL;
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        int idx = k * 32 + lane;
        float sc = bf16_u16_to_f32(d_sc[idx >> 4]);
        dst[idx] = f32_to_bf16_u16(static_cast<float>(qs[idx]) * sc);
    }
}

// Hardware __dp4a dot product of 1 repacked 288-byte Q6_K super-block with Q8_1 activations across 1 warp.
__device__ __forceinline__ float q6k_repacked_dp4a_superblock_dot(
    const uint8_t* __restrict__ blk288,
    const int8_t* __restrict__ x_q8_sb,
    const float2* __restrict__ x_ds_sb,
    int32_t lane
) {
    const int32_t* w32 = reinterpret_cast<const int32_t*>(blk288);
    const int32_t* x32 = reinterpret_cast<const int32_t*>(x_q8_sb);
    const uint16_t* d_sc = reinterpret_cast<const uint16_t*>(blk288 + 256);

    // First 128 elements (lanes 0..31 load 4 bytes each -> 128B coalesced)
    int32_t w0 = __ldcg(w32 + lane);
    int32_t x0 = x32[lane];
    float sc0 = bf16_u16_to_f32(__ldcg(d_sc + (lane >> 2)));
    float dx0 = x_ds_sb[lane >> 3].x;
    float acc = (sc0 * dx0) * static_cast<float>(__dp4a(w0, x0, 0));

    // Second 128 elements
    int32_t w1 = __ldcg(w32 + 32 + lane);
    int32_t x1 = x32[32 + lane];
    float sc1 = bf16_u16_to_f32(__ldcg(d_sc + 8 + (lane >> 2)));
    float dx1 = x_ds_sb[4 + (lane >> 3)].x;
    acc += (sc1 * dx1) * static_cast<float>(__dp4a(w1, x1, 0));
    return acc;
}

__global__ void q6k_repacked_dp4a_matvec_4row_kernel(
    const uint8_t* __restrict__ blocks288,
    const int8_t* __restrict__ x_q8,
    const float2* __restrict__ x_ds,
    float* __restrict__ y,
    int32_t m, int32_t out_dim, int32_t in_dim, int32_t blocks_per_row
) {
    int32_t lane = static_cast<int32_t>(threadIdx.x);
    int32_t wid = static_cast<int32_t>(threadIdx.y);
    int32_t n = static_cast<int32_t>(blockIdx.x) * 4 + wid;
    int32_t mi = static_cast<int32_t>(blockIdx.y);
    if (mi >= m || n >= out_dim) return;

    const int8_t* xq_row = x_q8 + static_cast<size_t>(mi) * static_cast<size_t>(in_dim);
    const float2* xds_row = x_ds + static_cast<size_t>(mi) * static_cast<size_t>(in_dim >> 5);
    const uint8_t* b_row = blocks288 + static_cast<size_t>(n) * static_cast<size_t>(blocks_per_row) * 288ULL;
    float acc = 0.0f;
    for (int32_t sb = 0; sb < blocks_per_row; ++sb) {
        acc += q6k_repacked_dp4a_superblock_dot(
            b_row + static_cast<size_t>(sb) * 288ULL,
            xq_row + static_cast<size_t>(sb) * 256ULL,
            xds_row + static_cast<size_t>(sb) * 8ULL,
            lane
        );
    }
    acc = warp_sum_32(acc);
    if (lane == 0) y[static_cast<size_t>(mi) * static_cast<size_t>(out_dim) + static_cast<size_t>(n)] = acc;
}

__global__ void q6k_repacked_dp4a_gate_up_swiglu_4row_kernel(
    const uint8_t* __restrict__ g_blocks288,
    const uint8_t* __restrict__ u_blocks288,
    const int8_t* __restrict__ x_q8,
    const float2* __restrict__ x_ds,
    float* __restrict__ swiglu_out,
    int32_t hidden_dim, int32_t in_dim, int32_t blocks_per_row
) {
    int32_t lane = static_cast<int32_t>(threadIdx.x);
    int32_t wid = static_cast<int32_t>(threadIdx.y);
    int32_t n = static_cast<int32_t>(blockIdx.x) * 4 + wid;
    if (n >= hidden_dim) return;

    size_t row_off = static_cast<size_t>(n) * static_cast<size_t>(blocks_per_row) * 288ULL;
    const uint8_t* gb_row = g_blocks288 + row_off;
    const uint8_t* ub_row = u_blocks288 + row_off;
    float g_acc = 0.0f, u_acc = 0.0f;
    for (int32_t sb = 0; sb < blocks_per_row; ++sb) {
        const int8_t* xq_sb = x_q8 + static_cast<size_t>(sb) * 256ULL;
        const float2* xds_sb = x_ds + static_cast<size_t>(sb) * 8ULL;
        size_t off = static_cast<size_t>(sb) * 288ULL;
        g_acc += q6k_repacked_dp4a_superblock_dot(gb_row + off, xq_sb, xds_sb, lane);
        u_acc += q6k_repacked_dp4a_superblock_dot(ub_row + off, xq_sb, xds_sb, lane);
    }
    g_acc = warp_sum_32(g_acc);
    u_acc = warp_sum_32(u_acc);
    if (lane == 0) {
        float sig = 1.0f / (1.0f + expf(-g_acc));
        swiglu_out[n] = (g_acc * sig) * u_acc;
    }
}

// Native BF16->BF16 fused split + SwiGLU from BF16 Gate+Up GEMM output (half HBM traffic + faster Hopper WGMMA).
__global__ void dense_swiglu_split_bf16_to_bf16_kernel(
    const uint16_t* __restrict__ gate_up_bf16,
    uint16_t* __restrict__ out_bf16,
    int seq_q, int hidden_dim
) {
    int total = seq_q * hidden_dim;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    int r = idx / hidden_dim;
    int c = idx % hidden_dim;
    size_t row_off = static_cast<size_t>(r) * static_cast<size_t>(hidden_dim) * 2ULL;
    float g = bf16_u16_to_f32(gate_up_bf16[row_off + c]);
    float u = bf16_u16_to_f32(gate_up_bf16[row_off + hidden_dim + c]);
    float sig = 1.0f / (1.0f + expf(-g));
    out_bf16[idx] = f32_to_bf16_u16((g * sig) * u);
}

// Single-pass fused QKV post-processing:
//   optional QKV-split (from fused BF16 d_qkv_bf16 or separate F32 d_q/d_k/d_v)
//   + optional Q/K/V bias + optional Qwen3 QK-RMSNorm (in-register, zero tmp buffer!)
//   + in-register RoPE (prefill pos_offset or CUDA-Graph indirect *d_pos)
//   + direct BF16 K/V cache append.
// Replaces 6 kernels + 2 cudaMemcpyAsync calls per layer! Grid: seq_q * (n_heads + 2*n_kv_heads), Block: 32.
__global__ void dense_qkv_post_rope_kv_bf16_kernel(
    const uint16_t* __restrict__ qkv_bf16, // non-null if reading from fused BF16 QKV GEMM output
    float* __restrict__ d_q,               // in (when qkv_bf16==null) and out [seq_q, q_dim]
    const float* __restrict__ d_k_in,      // in (when qkv_bf16==null) [seq_q, kv_dim]
    const float* __restrict__ d_v_in,      // in (when qkv_bf16==null) [seq_q, kv_dim]
    const float* __restrict__ bq,
    const float* __restrict__ bk,
    const float* __restrict__ bv,
    const float* __restrict__ q_norm,
    const float* __restrict__ k_norm,
    uint16_t* __restrict__ k_cache_bf16,
    uint16_t* __restrict__ v_cache_bf16,
    int seq_q, int pos_offset, const int32_t* __restrict__ d_pos,
    int n_heads, int n_kv_heads, int head_dim,
    float rms_eps, float rope_theta, const float* __restrict__ rope_inv_freq
) {
    int total_h = n_heads + 2 * n_kv_heads;
    int bid = static_cast<int>(blockIdx.x);
    if (bid >= seq_q * total_h) return;
    int lane = static_cast<int>(threadIdx.x); // 0..31

    int sq = bid / total_h;
    int hid = bid % total_h;
    int pos_abs = d_pos ? (*d_pos) : (pos_offset + sq);
    int q_dim = n_heads * head_dim;
    int kv_dim = n_kv_heads * head_dim;
    int qkv_stride = q_dim + 2 * kv_dim;
    int half_dim = head_dim >> 1;

    float v0[4], v1[4];
    int n_pairs = (half_dim + 31) >> 5; // <= 4 for head_dim <= 256

    if (hid < n_heads) {
        // Q head
        int h = hid;
        size_t out_base = (static_cast<size_t>(sq) * n_heads + h) * head_dim;
        const uint16_t* src_b = qkv_bf16 ? (qkv_bf16 + static_cast<size_t>(sq) * qkv_stride + h * head_dim) : nullptr;
        const float* src_f = d_q + out_base;
        const float* bias = bq ? (bq + h * head_dim) : nullptr;

        float ss = 0.0f;
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            int i = lane + p * 32;
            if (i < half_dim) {
                float x0 = src_b ? bf16_u16_to_f32(src_b[i]) : src_f[i];
                float x1 = src_b ? bf16_u16_to_f32(src_b[i + half_dim]) : src_f[i + half_dim];
                if (bias) { x0 += bias[i]; x1 += bias[i + half_dim]; }
                v0[p] = x0;
                v1[p] = x1;
                ss += x0 * x0 + x1 * x1;
            }
        }
        if (q_norm) {
            float inv = rsqrtf(warp_sum_bcast(ss) / static_cast<float>(head_dim) + rms_eps);
            #pragma unroll
            for (int p = 0; p < 4; ++p) {
                int i = lane + p * 32;
                if (i < half_dim) {
                    v0[p] *= inv * q_norm[i];
                    v1[p] *= inv * q_norm[i + half_dim];
                }
            }
        }
        float fpos = static_cast<float>(pos_abs);
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            int i = lane + p * 32;
            if (p < n_pairs && i < half_dim) {
                float freq = rope_inv_freq ? rope_inv_freq[i] : (1.0f / powf(rope_theta, static_cast<float>(2 * i) / static_cast<float>(head_dim)));
                float ang = fpos * freq;
                float c = cosf(ang);
                float s = sinf(ang);
                d_q[out_base + i]            = v0[p] * c - v1[p] * s;
                d_q[out_base + i + half_dim] = v0[p] * s + v1[p] * c;
            }
        }
    } else if (hid < n_heads + n_kv_heads) {
        // K head -> RoPE + direct BF16 K-cache append
        int kh = hid - n_heads;
        size_t in_base = (static_cast<size_t>(sq) * n_kv_heads + kh) * head_dim;
        size_t dst_base = (static_cast<size_t>(pos_abs) * n_kv_heads + kh) * head_dim;
        const uint16_t* src_b = qkv_bf16 ? (qkv_bf16 + static_cast<size_t>(sq) * qkv_stride + q_dim + kh * head_dim) : nullptr;
        const float* src_f = d_k_in + in_base;
        const float* bias = bk ? (bk + kh * head_dim) : nullptr;

        float ss = 0.0f;
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            int i = lane + p * 32;
            if (i < half_dim) {
                float x0 = src_b ? bf16_u16_to_f32(src_b[i]) : src_f[i];
                float x1 = src_b ? bf16_u16_to_f32(src_b[i + half_dim]) : src_f[i + half_dim];
                if (bias) { x0 += bias[i]; x1 += bias[i + half_dim]; }
                v0[p] = x0;
                v1[p] = x1;
                ss += x0 * x0 + x1 * x1;
            }
        }
        if (k_norm) {
            float inv = rsqrtf(warp_sum_bcast(ss) / static_cast<float>(head_dim) + rms_eps);
            #pragma unroll
            for (int p = 0; p < 4; ++p) {
                int i = lane + p * 32;
                if (i < half_dim) {
                    v0[p] *= inv * k_norm[i];
                    v1[p] *= inv * k_norm[i + half_dim];
                }
            }
        }
        float fpos = static_cast<float>(pos_abs);
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            int i = lane + p * 32;
            if (p < n_pairs && i < half_dim) {
                float freq = rope_inv_freq ? rope_inv_freq[i] : (1.0f / powf(rope_theta, static_cast<float>(2 * i) / static_cast<float>(head_dim)));
                float ang = fpos * freq;
                float c = cosf(ang);
                float s = sinf(ang);
                k_cache_bf16[dst_base + i]            = f32_to_bf16_u16(v0[p] * c - v1[p] * s);
                k_cache_bf16[dst_base + i + half_dim] = f32_to_bf16_u16(v0[p] * s + v1[p] * c);
            }
        }
    } else {
        // V head -> optional bias + direct BF16 V-cache append
        int vh = hid - n_heads - n_kv_heads;
        size_t in_base = (static_cast<size_t>(sq) * n_kv_heads + vh) * head_dim;
        size_t dst_base = (static_cast<size_t>(pos_abs) * n_kv_heads + vh) * head_dim;
        const uint16_t* src_b = qkv_bf16 ? (qkv_bf16 + static_cast<size_t>(sq) * qkv_stride + q_dim + kv_dim + vh * head_dim) : nullptr;
        const float* src_f = d_v_in + in_base;
        const float* bias = bv ? (bv + vh * head_dim) : nullptr;

        for (int i = lane; i < head_dim; i += 32) {
            if (src_b && !bias) {
                v_cache_bf16[dst_base + i] = src_b[i];
            } else {
                float val = src_b ? bf16_u16_to_f32(src_b[i]) : src_f[i];
                if (bias) val += bias[i];
                v_cache_bf16[dst_base + i] = f32_to_bf16_u16(val);
            }
        }
    }
}

// Quantize a [m, dim] FP32 activation vector into Q8_1 (int8_t[m, dim] + float2[m, dim/32] {scale, scale*sum_q})
// for hardware __dp4a integer dot-product decode GEMV (~2 us per token). 1 warp per 32-element block.
__global__ void dense_quantize_q8_1_kernel(
    const float* __restrict__ x,
    int8_t* __restrict__ x_q8,
    float2* __restrict__ x_ds,
    int32_t m, int32_t dim
) {
    int32_t blocks_per_row = dim >> 5;
    int32_t total_blk = m * blocks_per_row;
    int32_t bid = static_cast<int32_t>(blockIdx.x);
    int32_t lane = static_cast<int32_t>(threadIdx.x); // 0..31
    if (bid >= total_blk) return;

    size_t idx = (static_cast<size_t>(bid) << 5) + static_cast<size_t>(lane);
    float v = x[idx];
    float amax = fabsf(v);
    for (int off = 16; off > 0; off >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
    }
    float d = amax * (1.0f / 127.0f);
    float inv_d = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    int32_t q = __float2int_rn(v * inv_d);
    if (q > 127) q = 127;
    if (q < -127) q = -127;
    x_q8[idx] = static_cast<int8_t>(q);

    int32_t sum_q = q;
    for (int off = 16; off > 0; off >>= 1) {
        sum_q += __shfl_xor_sync(0xffffffffu, sum_q, off);
    }
    if (lane == 0) {
        float2 ds;
        ds.x = d;
        ds.y = d * static_cast<float>(sum_q);
        x_ds[bid] = ds;
    }
}

// Hardware __dp4a dot product of 1 repacked 160-byte Q4_K super-block with Q8_1 activations across 1 warp.
// Computes 8 4-bit MACs in TWO hardware __dp4a instructions with zero int->float weight casts!
__device__ __forceinline__ float q4k_repacked_dp4a_superblock_dot(
    const uint8_t* __restrict__ blk160,
    const int8_t* __restrict__ x_q8_sb,
    const float2* __restrict__ x_ds_sb,
    int32_t lane
) {
    int32_t g = lane >> 3;          // 0..3
    int32_t sub = (lane & 7) << 2;  // 0, 4, ..., 28

    // Streaming L1-bypass 128-byte coalesced load across warp
    uint32_t q4 = __ldcg(reinterpret_cast<const uint32_t*>(blk160) + lane);
    uint32_t sc_p = __ldcg(reinterpret_cast<const uint32_t*>(blk160 + 128) + g);
    uint32_t mn_p = __ldcg(reinterpret_cast<const uint32_t*>(blk160 + 144) + g);
    float s_lo = __uint_as_float((sc_p & 0xFFFFu) << 16);
    float s_hi = __uint_as_float(sc_p & 0xFFFF0000u);
    float m_lo = __uint_as_float((mn_p & 0xFFFFu) << 16);
    float m_hi = __uint_as_float(mn_p & 0xFFFF0000u);

    int32_t q_lo = static_cast<int32_t>(q4 & 0x0F0F0F0Fu);
    int32_t q_hi = static_cast<int32_t>((q4 >> 4) & 0x0F0F0F0Fu);
    int32_t qx_lo = *reinterpret_cast<const int32_t*>(x_q8_sb + g * 64 + sub);
    int32_t qx_hi = *reinterpret_cast<const int32_t*>(x_q8_sb + g * 64 + 32 + sub);

    int32_t dot_lo = __dp4a(q_lo, qx_lo, 0);
    int32_t dot_hi = __dp4a(q_hi, qx_hi, 0);

    float2 ds_lo = x_ds_sb[g * 2];
    float2 ds_hi = x_ds_sb[g * 2 + 1];

    float res = (s_lo * ds_lo.x) * static_cast<float>(dot_lo)
              + (s_hi * ds_hi.x) * static_cast<float>(dot_hi);
    if ((lane & 7) == 0) {
        res -= m_lo * ds_lo.y + m_hi * ds_hi.y;
    }
    return res;
}

// 4-row-per-block (1 warp/row, ZERO __syncthreads()) hardware __dp4a repacked Q4_K GEMV.
__global__ void q4k_repacked_dp4a_matvec_4row_kernel(
    const uint8_t* __restrict__ blocks160,
    const int8_t* __restrict__ x_q8,
    const float2* __restrict__ x_ds,
    float* __restrict__ y,
    int32_t m, int32_t out_dim, int32_t in_dim, int32_t blocks_per_row
) {
    int32_t lane = static_cast<int32_t>(threadIdx.x);
    int32_t wid = static_cast<int32_t>(threadIdx.y);
    int32_t n = static_cast<int32_t>(blockIdx.x) * 4 + wid;
    int32_t mi = static_cast<int32_t>(blockIdx.y);
    if (mi >= m || n >= out_dim) return;

    const int8_t* xq_row = x_q8 + static_cast<size_t>(mi) * static_cast<size_t>(in_dim);
    const float2* xds_row = x_ds + static_cast<size_t>(mi) * static_cast<size_t>(in_dim >> 5);
    const uint8_t* b_row = blocks160 + static_cast<size_t>(n) * static_cast<size_t>(blocks_per_row) * 160ULL;
    float acc = 0.0f;
    for (int32_t sb = 0; sb < blocks_per_row; ++sb) {
        acc += q4k_repacked_dp4a_superblock_dot(
            b_row + static_cast<size_t>(sb) * 160ULL,
            xq_row + static_cast<size_t>(sb) * 256ULL,
            xds_row + static_cast<size_t>(sb) * 8ULL,
            lane
        );
    }
    acc = warp_sum_32(acc);
    if (lane == 0) y[static_cast<size_t>(mi) * static_cast<size_t>(out_dim) + static_cast<size_t>(n)] = acc;
}

// 4-row-per-block (1 warp/row, ZERO __syncthreads()) hardware __dp4a fused repacked Q4_K Gate+Up+SwiGLU.
__global__ void q4k_repacked_dp4a_gate_up_swiglu_4row_kernel(
    const uint8_t* __restrict__ g_blocks160,
    const uint8_t* __restrict__ u_blocks160,
    const int8_t* __restrict__ x_q8,
    const float2* __restrict__ x_ds,
    float* __restrict__ swiglu_out,
    int32_t hidden_dim, int32_t in_dim, int32_t blocks_per_row
) {
    int32_t lane = static_cast<int32_t>(threadIdx.x);
    int32_t wid = static_cast<int32_t>(threadIdx.y);
    int32_t n = static_cast<int32_t>(blockIdx.x) * 4 + wid;
    if (n >= hidden_dim) return;

    size_t row_off = static_cast<size_t>(n) * static_cast<size_t>(blocks_per_row) * 160ULL;
    const uint8_t* gb_row = g_blocks160 + row_off;
    const uint8_t* ub_row = u_blocks160 + row_off;
    float g_acc = 0.0f, u_acc = 0.0f;
    for (int32_t sb = 0; sb < blocks_per_row; ++sb) {
        const int8_t* xq_sb = x_q8 + static_cast<size_t>(sb) * 256ULL;
        const float2* xds_sb = x_ds + static_cast<size_t>(sb) * 8ULL;
        size_t off = static_cast<size_t>(sb) * 160ULL;
        g_acc += q4k_repacked_dp4a_superblock_dot(gb_row + off, xq_sb, xds_sb, lane);
        u_acc += q4k_repacked_dp4a_superblock_dot(ub_row + off, xq_sb, xds_sb, lane);
    }
    g_acc = warp_sum_32(g_acc);
    u_acc = warp_sum_32(u_acc);
    if (lane == 0) {
        float sig = 1.0f / (1.0f + expf(-g_acc));
        swiglu_out[n] = (g_acc * sig) * u_acc;
    }
}

// 4-row-per-block (1 warp/row, ZERO __syncthreads()) hardware __dp4a Q8_0 GEMV.
__global__ void q8_0_dp4a_matvec_4row_kernel(
    const int8_t* __restrict__ q_all,
    const float* __restrict__ scales_all,
    const int8_t* __restrict__ x_q8,
    const float2* __restrict__ x_ds,
    float* __restrict__ y,
    int32_t m, int32_t out_dim, int32_t in_dim, int32_t blocks_per_row
) {
    int32_t lane = static_cast<int32_t>(threadIdx.x);
    int32_t wid = static_cast<int32_t>(threadIdx.y);
    int32_t n = static_cast<int32_t>(blockIdx.x) * 4 + wid;
    int32_t mi = static_cast<int32_t>(blockIdx.y);
    if (mi >= m || n >= out_dim) return;

    const int8_t* xq_row = x_q8 + static_cast<size_t>(mi) * static_cast<size_t>(in_dim);
    const float2* xds_row = x_ds + static_cast<size_t>(mi) * static_cast<size_t>(blocks_per_row);
    const int8_t* q_row = q_all + static_cast<size_t>(n) * static_cast<size_t>(in_dim);
    const float* s_row = scales_all + static_cast<size_t>(n) * static_cast<size_t>(blocks_per_row);
    float acc = 0.0f;

    int32_t chunks128 = in_dim >> 7;
    for (int32_t c = 0; c < chunks128; ++c) {
        int32_t base = c << 7;
        int32_t blk = (c << 2) + (lane >> 3);
        int32_t qw = __ldcg(reinterpret_cast<const int32_t*>(q_row + base) + lane);
        int32_t qx = reinterpret_cast<const int32_t*>(xq_row + base)[lane];
        int32_t dot = __dp4a(qw, qx, 0);
        acc += (s_row[blk] * xds_row[blk].x) * static_cast<float>(dot);
    }
    for (int32_t b = chunks128 << 2; b < blocks_per_row; ++b) {
        int32_t idx = (b << 5) + lane;
        acc += (s_row[b] * xds_row[b].x) * static_cast<float>(static_cast<int32_t>(q_row[idx]) * static_cast<int32_t>(xq_row[idx]));
    }
    acc = warp_sum_32(acc);
    if (lane == 0) y[static_cast<size_t>(mi) * static_cast<size_t>(out_dim) + static_cast<size_t>(n)] = acc;
}

// 4-row-per-block (1 warp/row, ZERO __syncthreads()) hardware __dp4a fused Q8_0 Gate+Up+SwiGLU.
__global__ void q8_0_dp4a_gate_up_swiglu_4row_kernel(
    const int8_t* __restrict__ g_q, const float* __restrict__ g_s,
    const int8_t* __restrict__ u_q, const float* __restrict__ u_s,
    const int8_t* __restrict__ x_q8, const float2* __restrict__ x_ds,
    float* __restrict__ swiglu_out,
    int32_t hidden_dim, int32_t in_dim, int32_t blocks_per_row
) {
    int32_t lane = static_cast<int32_t>(threadIdx.x);
    int32_t wid = static_cast<int32_t>(threadIdx.y);
    int32_t n = static_cast<int32_t>(blockIdx.x) * 4 + wid;
    if (n >= hidden_dim) return;

    const int8_t* gq_row = g_q + static_cast<size_t>(n) * static_cast<size_t>(in_dim);
    const float* gs_row = g_s + static_cast<size_t>(n) * static_cast<size_t>(blocks_per_row);
    const int8_t* uq_row = u_q + static_cast<size_t>(n) * static_cast<size_t>(in_dim);
    const float* us_row = u_s + static_cast<size_t>(n) * static_cast<size_t>(blocks_per_row);
    float g_acc = 0.0f, u_acc = 0.0f;

    int32_t chunks128 = in_dim >> 7;
    for (int32_t c = 0; c < chunks128; ++c) {
        int32_t base = c << 7;
        int32_t blk = (c << 2) + (lane >> 3);
        int32_t qx = reinterpret_cast<const int32_t*>(x_q8 + base)[lane];
        float dx = x_ds[blk].x;
        int32_t gqw = __ldcg(reinterpret_cast<const int32_t*>(gq_row + base) + lane);
        int32_t uqw = __ldcg(reinterpret_cast<const int32_t*>(uq_row + base) + lane);
        g_acc += (gs_row[blk] * dx) * static_cast<float>(__dp4a(gqw, qx, 0));
        u_acc += (us_row[blk] * dx) * static_cast<float>(__dp4a(uqw, qx, 0));
    }
    for (int32_t b = chunks128 << 2; b < blocks_per_row; ++b) {
        int32_t idx = (b << 5) + lane;
        int32_t qx = static_cast<int32_t>(x_q8[idx]);
        float dx = x_ds[b].x;
        g_acc += (gs_row[b] * dx) * static_cast<float>(static_cast<int32_t>(gq_row[idx]) * qx);
        u_acc += (us_row[b] * dx) * static_cast<float>(static_cast<int32_t>(uq_row[idx]) * qx);
    }
    g_acc = warp_sum_32(g_acc);
    u_acc = warp_sum_32(u_acc);
    if (lane == 0) {
        float sig = 1.0f / (1.0f + expf(-g_acc));
        swiglu_out[n] = (g_acc * sig) * u_acc;
    }
}

__device__ __forceinline__ float bf16_dot8_fast(uint4 w8, float4 x0, float4 x1) {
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

// 8-row-per-block SMEM-cached x + L1-bypass __ldcg 128-bit uint4 BF16 GEMV (grid: ((out_dim+7)/8, m), block: (32, 8)).
__global__ void bf16_matvec_8row_smem_kernel(
    const uint16_t* __restrict__ w_bf16,
    const float* __restrict__ x,
    float* __restrict__ y,
    int32_t m, int32_t out_dim, int32_t in_dim
) {
    constexpr int32_t TILE_K = 2048;
    __shared__ float s_x[TILE_K];
    int32_t lane = static_cast<int32_t>(threadIdx.x);
    int32_t wid = static_cast<int32_t>(threadIdx.y); // 0..7
    int32_t tid = wid * 32 + lane;                   // 0..255
    int32_t n = static_cast<int32_t>(blockIdx.x) * 8 + wid;
    int32_t mi = static_cast<int32_t>(blockIdx.y);
    if (mi >= m) return;

    const float* x_row = x + static_cast<size_t>(mi) * static_cast<size_t>(in_dim);
    const uint16_t* w_row = (n < out_dim) ? (w_bf16 + static_cast<size_t>(n) * static_cast<size_t>(in_dim)) : nullptr;
    float acc = 0.0f;

    for (int32_t k0 = 0; k0 < in_dim; k0 += TILE_K) {
        int32_t tk = min(TILE_K, in_dim - k0);
        // Cooperative coalesced load of x tile into shared memory (reused 8x across the 8 warps!)
        for (int32_t i = tid; i < tk; i += 256) {
            s_x[i] = x_row[k0 + i];
        }
        __syncthreads();

        if (w_row) {
            int32_t c256 = tk >> 8;
            if ((in_dim & 7) == 0) {
                for (int32_t c = 0; c < c256; ++c) {
                    int32_t off = c << 8;
                    uint4 w8 = __ldcg(reinterpret_cast<const uint4*>(w_row + k0 + off) + lane);
                    const float* xp = s_x + off + (lane << 3);
                    float4 x0 = *reinterpret_cast<const float4*>(xp);
                    float4 x1 = *reinterpret_cast<const float4*>(xp + 4);
                    acc += bf16_dot8_fast(w8, x0, x1);
                }
                for (int32_t i = (c256 << 8) + lane; i < tk; i += 32) {
                    acc += bf16_u16_to_f32(__ldcg(w_row + k0 + i)) * s_x[i];
                }
            } else {
                for (int32_t i = lane; i < tk; i += 32) {
                    acc += bf16_u16_to_f32(__ldcg(w_row + k0 + i)) * s_x[i];
                }
            }
        }
        __syncthreads();
    }
    if (w_row) {
        acc = warp_sum_32(acc);
        if (lane == 0) y[static_cast<size_t>(mi) * static_cast<size_t>(out_dim) + static_cast<size_t>(n)] = acc;
    }
}

// 8-row-per-block SMEM-cached x + __ldcg fused 1-launch BF16 QKV decode GEMV.
__global__ void bf16_qkv_matvec_8row_smem_kernel(
    const uint16_t* __restrict__ w_qkv_bf16,
    const float* __restrict__ x,
    float* __restrict__ d_q,
    float* __restrict__ d_k,
    float* __restrict__ d_v,
    int32_t q_dim, int32_t kv_dim, int32_t in_dim
) {
    constexpr int32_t TILE_K = 2048;
    __shared__ float s_x[TILE_K];
    int32_t lane = static_cast<int32_t>(threadIdx.x);
    int32_t wid = static_cast<int32_t>(threadIdx.y);
    int32_t tid = wid * 32 + lane;
    int32_t n = static_cast<int32_t>(blockIdx.x) * 8 + wid;
    int32_t total_out = q_dim + 2 * kv_dim;
    const uint16_t* w_row = (n < total_out) ? (w_qkv_bf16 + static_cast<size_t>(n) * static_cast<size_t>(in_dim)) : nullptr;
    float acc = 0.0f;

    for (int32_t k0 = 0; k0 < in_dim; k0 += TILE_K) {
        int32_t tk = min(TILE_K, in_dim - k0);
        for (int32_t i = tid; i < tk; i += 256) s_x[i] = x[k0 + i];
        __syncthreads();
        if (w_row) {
            int32_t c256 = tk >> 8;
            if ((in_dim & 7) == 0) {
                for (int32_t c = 0; c < c256; ++c) {
                    int32_t off = c << 8;
                    uint4 w8 = __ldcg(reinterpret_cast<const uint4*>(w_row + k0 + off) + lane);
                    const float* xp = s_x + off + (lane << 3);
                    float4 x0 = *reinterpret_cast<const float4*>(xp);
                    float4 x1 = *reinterpret_cast<const float4*>(xp + 4);
                    acc += bf16_dot8_fast(w8, x0, x1);
                }
                for (int32_t i = (c256 << 8) + lane; i < tk; i += 32) {
                    acc += bf16_u16_to_f32(__ldcg(w_row + k0 + i)) * s_x[i];
                }
            } else {
                for (int32_t i = lane; i < tk; i += 32) {
                    acc += bf16_u16_to_f32(__ldcg(w_row + k0 + i)) * s_x[i];
                }
            }
        }
        __syncthreads();
    }
    if (w_row) {
        acc = warp_sum_32(acc);
        if (lane == 0) {
            if (n < q_dim) d_q[n] = acc;
            else if (n < q_dim + kv_dim) d_k[n - q_dim] = acc;
            else d_v[n - q_dim - kv_dim] = acc;
        }
    }
}

// 8-row-per-block SMEM-cached x + __ldcg fused BF16 Gate+Up+SwiGLU decode GEMV.
__global__ void bf16_gate_up_swiglu_8row_smem_kernel(
    const uint16_t* __restrict__ w_gate_bf16,
    const uint16_t* __restrict__ w_up_bf16,
    const float* __restrict__ x,
    float* __restrict__ swiglu_out,
    int32_t hidden_dim, int32_t in_dim
) {
    constexpr int32_t TILE_K = 2048;
    __shared__ float s_x[TILE_K];
    int32_t lane = static_cast<int32_t>(threadIdx.x);
    int32_t wid = static_cast<int32_t>(threadIdx.y);
    int32_t tid = wid * 32 + lane;
    int32_t n = static_cast<int32_t>(blockIdx.x) * 8 + wid;
    const uint16_t* g_row = (n < hidden_dim) ? (w_gate_bf16 + static_cast<size_t>(n) * static_cast<size_t>(in_dim)) : nullptr;
    const uint16_t* u_row = (n < hidden_dim) ? (w_up_bf16 + static_cast<size_t>(n) * static_cast<size_t>(in_dim)) : nullptr;
    float g_acc = 0.0f, u_acc = 0.0f;

    for (int32_t k0 = 0; k0 < in_dim; k0 += TILE_K) {
        int32_t tk = min(TILE_K, in_dim - k0);
        for (int32_t i = tid; i < tk; i += 256) s_x[i] = x[k0 + i];
        __syncthreads();
        if (g_row) {
            int32_t c256 = tk >> 8;
            if ((in_dim & 7) == 0) {
                for (int32_t c = 0; c < c256; ++c) {
                    int32_t off = c << 8;
                    const float* xp = s_x + off + (lane << 3);
                    float4 x0 = *reinterpret_cast<const float4*>(xp);
                    float4 x1 = *reinterpret_cast<const float4*>(xp + 4);
                    uint4 gw8 = __ldcg(reinterpret_cast<const uint4*>(g_row + k0 + off) + lane);
                    uint4 uw8 = __ldcg(reinterpret_cast<const uint4*>(u_row + k0 + off) + lane);
                    g_acc += bf16_dot8_fast(gw8, x0, x1);
                    u_acc += bf16_dot8_fast(uw8, x0, x1);
                }
                for (int32_t i = (c256 << 8) + lane; i < tk; i += 32) {
                    float xv = s_x[i];
                    g_acc += bf16_u16_to_f32(__ldcg(g_row + k0 + i)) * xv;
                    u_acc += bf16_u16_to_f32(__ldcg(u_row + k0 + i)) * xv;
                }
            } else {
                for (int32_t i = lane; i < tk; i += 32) {
                    float xv = s_x[i];
                    g_acc += bf16_u16_to_f32(__ldcg(g_row + k0 + i)) * xv;
                    u_acc += bf16_u16_to_f32(__ldcg(u_row + k0 + i)) * xv;
                }
            }
        }
        __syncthreads();
    }
    if (g_row) {
        g_acc = warp_sum_32(g_acc);
        u_acc = warp_sum_32(u_acc);
        if (lane == 0) {
            float sig = 1.0f / (1.0f + expf(-g_acc));
            swiglu_out[n] = (g_acc * sig) * u_acc;
        }
    }
}

// 8-row-per-block SMEM-cached Q8_1 x + 128-bit uint4 __ldcg + 4x __dp4a Q8_0 GEMV!
// Each lane loads 16 int8 weights (ONE 128-bit uint4) = 512 weights/warp/iter, 4 __dp4a ops per 1 scale!
__global__ void q8_0_dp4a_matvec_8row_smem_kernel(
    const int8_t* __restrict__ q_all,
    const float* __restrict__ scales_all,
    const int8_t* __restrict__ x_q8,
    const float2* __restrict__ x_ds,
    float* __restrict__ y,
    int32_t m, int32_t out_dim, int32_t in_dim, int32_t blocks_per_row
) {
    constexpr int32_t TILE_K = 4096; // 4 KB s_xq8 + 1 KB s_xds
    __shared__ int8_t s_xq8[TILE_K];
    __shared__ float2 s_xds[TILE_K / 32];
    int32_t lane = static_cast<int32_t>(threadIdx.x);
    int32_t wid = static_cast<int32_t>(threadIdx.y); // 0..7
    int32_t tid = wid * 32 + lane;
    int32_t n = static_cast<int32_t>(blockIdx.x) * 8 + wid;
    int32_t mi = static_cast<int32_t>(blockIdx.y);
    if (mi >= m) return;

    const int8_t* xq_row = x_q8 + static_cast<size_t>(mi) * static_cast<size_t>(in_dim);
    const float2* xds_row = x_ds + static_cast<size_t>(mi) * static_cast<size_t>(blocks_per_row);
    const int8_t* q_row = (n < out_dim) ? (q_all + static_cast<size_t>(n) * static_cast<size_t>(in_dim)) : nullptr;
    const float* s_row = (n < out_dim) ? (scales_all + static_cast<size_t>(n) * static_cast<size_t>(blocks_per_row)) : nullptr;
    float acc = 0.0f;

    for (int32_t k0 = 0; k0 < in_dim; k0 += TILE_K) {
        int32_t tk = min(TILE_K, in_dim - k0);
        int32_t tb = tk >> 5;
        int32_t b0 = k0 >> 5;
        // Cooperative load of Q8_1 x into SMEM (reused 8x!)
        for (int32_t i = tid; i < (tk >> 2); i += 256) {
            reinterpret_cast<uint32_t*>(s_xq8)[i] = reinterpret_cast<const uint32_t*>(xq_row + k0)[i];
        }
        if (tid < tb) s_xds[tid] = xds_row[b0 + tid];
        __syncthreads();

        if (q_row) {
            int32_t c512 = tk >> 9; // 512 elements per warp step (32 lanes * 16 bytes)
            for (int32_t c = 0; c < c512; ++c) {
                int32_t off = c << 9;
                int32_t blk_in_t = (c << 4) + (lane >> 1); // all 16 bytes belong to ONE block-32!
                uint4 w16 = __ldcg(reinterpret_cast<const uint4*>(q_row + k0 + off) + lane);
                uint4 x16 = reinterpret_cast<const uint4*>(s_xq8 + off)[lane];
                int32_t dot = __dp4a(static_cast<int32_t>(w16.x), static_cast<int32_t>(x16.x), 0);
                dot = __dp4a(static_cast<int32_t>(w16.y), static_cast<int32_t>(x16.y), dot);
                dot = __dp4a(static_cast<int32_t>(w16.z), static_cast<int32_t>(x16.z), dot);
                dot = __dp4a(static_cast<int32_t>(w16.w), static_cast<int32_t>(x16.w), dot);
                acc += (s_row[b0 + blk_in_t] * s_xds[blk_in_t].x) * static_cast<float>(dot);
            }
            int32_t rem_k = c512 << 9;
            int32_t rem_c128 = (tk - rem_k) >> 7;
            for (int32_t c = 0; c < rem_c128; ++c) {
                int32_t off = rem_k + (c << 7);
                int32_t blk_in_t = (off >> 5) + (lane >> 3);
                int32_t qw = __ldcg(reinterpret_cast<const int32_t*>(q_row + k0 + off) + lane);
                int32_t qx = reinterpret_cast<const int32_t*>(s_xq8 + off)[lane];
                acc += (s_row[b0 + blk_in_t] * s_xds[blk_in_t].x) * static_cast<float>(__dp4a(qw, qx, 0));
            }
            for (int32_t b = (rem_k + (rem_c128 << 7)) >> 5; b < tb; ++b) {
                int32_t idx = (b << 5) + lane;
                acc += (s_row[b0 + b] * s_xds[b].x) * static_cast<float>(static_cast<int32_t>(q_row[k0 + idx]) * static_cast<int32_t>(s_xq8[idx]));
            }
        }
        __syncthreads();
    }
    if (q_row) {
        acc = warp_sum_32(acc);
        if (lane == 0) y[static_cast<size_t>(mi) * static_cast<size_t>(out_dim) + static_cast<size_t>(n)] = acc;
    }
}

// 8-row-per-block SMEM + 128-bit uint4 __dp4a fused Q8_0 Gate+Up+SwiGLU.
__global__ void q8_0_dp4a_gate_up_swiglu_8row_smem_kernel(
    const int8_t* __restrict__ g_q, const float* __restrict__ g_s,
    const int8_t* __restrict__ u_q, const float* __restrict__ u_s,
    const int8_t* __restrict__ x_q8, const float2* __restrict__ x_ds,
    float* __restrict__ swiglu_out,
    int32_t hidden_dim, int32_t in_dim, int32_t blocks_per_row
) {
    constexpr int32_t TILE_K = 4096;
    __shared__ int8_t s_xq8[TILE_K];
    __shared__ float2 s_xds[TILE_K / 32];
    int32_t lane = static_cast<int32_t>(threadIdx.x);
    int32_t wid = static_cast<int32_t>(threadIdx.y);
    int32_t tid = wid * 32 + lane;
    int32_t n = static_cast<int32_t>(blockIdx.x) * 8 + wid;

    const int8_t* gq_row = (n < hidden_dim) ? (g_q + static_cast<size_t>(n) * static_cast<size_t>(in_dim)) : nullptr;
    const float* gs_row = (n < hidden_dim) ? (g_s + static_cast<size_t>(n) * static_cast<size_t>(blocks_per_row)) : nullptr;
    const int8_t* uq_row = (n < hidden_dim) ? (u_q + static_cast<size_t>(n) * static_cast<size_t>(in_dim)) : nullptr;
    const float* us_row = (n < hidden_dim) ? (u_s + static_cast<size_t>(n) * static_cast<size_t>(blocks_per_row)) : nullptr;
    float g_acc = 0.0f, u_acc = 0.0f;

    for (int32_t k0 = 0; k0 < in_dim; k0 += TILE_K) {
        int32_t tk = min(TILE_K, in_dim - k0);
        int32_t tb = tk >> 5;
        int32_t b0 = k0 >> 5;
        for (int32_t i = tid; i < (tk >> 2); i += 256) {
            reinterpret_cast<uint32_t*>(s_xq8)[i] = reinterpret_cast<const uint32_t*>(x_q8 + k0)[i];
        }
        if (tid < tb) s_xds[tid] = x_ds[b0 + tid];
        __syncthreads();

        if (gq_row) {
            int32_t c512 = tk >> 9;
            for (int32_t c = 0; c < c512; ++c) {
                int32_t off = c << 9;
                int32_t blk_in_t = (c << 4) + (lane >> 1);
                uint4 x16 = reinterpret_cast<const uint4*>(s_xq8 + off)[lane];
                float dx = s_xds[blk_in_t].x;

                uint4 gw16 = __ldcg(reinterpret_cast<const uint4*>(gq_row + k0 + off) + lane);
                int32_t gdot = __dp4a(static_cast<int32_t>(gw16.x), static_cast<int32_t>(x16.x), 0);
                gdot = __dp4a(static_cast<int32_t>(gw16.y), static_cast<int32_t>(x16.y), gdot);
                gdot = __dp4a(static_cast<int32_t>(gw16.z), static_cast<int32_t>(x16.z), gdot);
                gdot = __dp4a(static_cast<int32_t>(gw16.w), static_cast<int32_t>(x16.w), gdot);
                g_acc += (gs_row[b0 + blk_in_t] * dx) * static_cast<float>(gdot);

                uint4 uw16 = __ldcg(reinterpret_cast<const uint4*>(uq_row + k0 + off) + lane);
                int32_t udot = __dp4a(static_cast<int32_t>(uw16.x), static_cast<int32_t>(x16.x), 0);
                udot = __dp4a(static_cast<int32_t>(uw16.y), static_cast<int32_t>(x16.y), udot);
                udot = __dp4a(static_cast<int32_t>(uw16.z), static_cast<int32_t>(x16.z), udot);
                udot = __dp4a(static_cast<int32_t>(uw16.w), static_cast<int32_t>(x16.w), udot);
                u_acc += (us_row[b0 + blk_in_t] * dx) * static_cast<float>(udot);
            }
            for (int32_t b = (c512 << 4); b < tb; ++b) {
                int32_t idx = (b << 5) + lane;
                int32_t qx = static_cast<int32_t>(s_xq8[idx]);
                float dx = s_xds[b].x;
                g_acc += (gs_row[b0 + b] * dx) * static_cast<float>(static_cast<int32_t>(gq_row[k0 + idx]) * qx);
                u_acc += (us_row[b0 + b] * dx) * static_cast<float>(static_cast<int32_t>(uq_row[k0 + idx]) * qx);
            }
        }
        __syncthreads();
    }
    if (gq_row) {
        g_acc = warp_sum_32(g_acc);
        u_acc = warp_sum_32(u_acc);
        if (lane == 0) {
            float sig = 1.0f / (1.0f + expf(-g_acc));
            swiglu_out[n] = (g_acc * sig) * u_acc;
        }
    }
}

// 8-row-per-block SMEM-cached Q8_1 x + __dp4a repacked 160B Q4_K GEMV.
__global__ void q4k_repacked_dp4a_matvec_8row_smem_kernel(
    const uint8_t* __restrict__ blocks160,
    const int8_t* __restrict__ x_q8,
    const float2* __restrict__ x_ds,
    float* __restrict__ y,
    int32_t m, int32_t out_dim, int32_t in_dim, int32_t blocks_per_row
) {
    constexpr int32_t TILE_SB = 16; // 16 super-blocks = 4096 elements
    __shared__ int8_t s_xq8[TILE_SB * 256];
    __shared__ float2 s_xds[TILE_SB * 8];
    int32_t lane = static_cast<int32_t>(threadIdx.x);
    int32_t wid = static_cast<int32_t>(threadIdx.y);
    int32_t tid = wid * 32 + lane;
    int32_t n = static_cast<int32_t>(blockIdx.x) * 8 + wid;
    int32_t mi = static_cast<int32_t>(blockIdx.y);
    if (mi >= m) return;

    const int8_t* xq_row = x_q8 + static_cast<size_t>(mi) * static_cast<size_t>(in_dim);
    const float2* xds_row = x_ds + static_cast<size_t>(mi) * static_cast<size_t>(in_dim >> 5);
    const uint8_t* b_row = (n < out_dim) ? (blocks160 + static_cast<size_t>(n) * static_cast<size_t>(blocks_per_row) * 160ULL) : nullptr;
    float acc = 0.0f;

    for (int32_t sb0 = 0; sb0 < blocks_per_row; sb0 += TILE_SB) {
        int32_t tsb = min(TILE_SB, blocks_per_row - sb0);
        int32_t tk = tsb * 256;
        for (int32_t i = tid; i < (tk >> 2); i += 256) {
            reinterpret_cast<uint32_t*>(s_xq8)[i] = reinterpret_cast<const uint32_t*>(xq_row + sb0 * 256)[i];
        }
        if (tid < tsb * 8) s_xds[tid] = xds_row[sb0 * 8 + tid];
        __syncthreads();

        if (b_row) {
            for (int32_t s = 0; s < tsb; ++s) {
                acc += q4k_repacked_dp4a_superblock_dot(
                    b_row + static_cast<size_t>(sb0 + s) * 160ULL,
                    s_xq8 + s * 256,
                    s_xds + s * 8,
                    lane
                );
            }
        }
        __syncthreads();
    }
    if (b_row) {
        acc = warp_sum_32(acc);
        if (lane == 0) y[static_cast<size_t>(mi) * static_cast<size_t>(out_dim) + static_cast<size_t>(n)] = acc;
    }
}

// 8-row-per-block SMEM-cached Q8_1 x + __dp4a fused repacked 160B Q4_K Gate+Up+SwiGLU.
__global__ void q4k_repacked_dp4a_gate_up_swiglu_8row_smem_kernel(
    const uint8_t* __restrict__ g_blocks160,
    const uint8_t* __restrict__ u_blocks160,
    const int8_t* __restrict__ x_q8,
    const float2* __restrict__ x_ds,
    float* __restrict__ swiglu_out,
    int32_t hidden_dim, int32_t in_dim, int32_t blocks_per_row
) {
    constexpr int32_t TILE_SB = 16;
    __shared__ int8_t s_xq8[TILE_SB * 256];
    __shared__ float2 s_xds[TILE_SB * 8];
    int32_t lane = static_cast<int32_t>(threadIdx.x);
    int32_t wid = static_cast<int32_t>(threadIdx.y);
    int32_t tid = wid * 32 + lane;
    int32_t n = static_cast<int32_t>(blockIdx.x) * 8 + wid;

    size_t row_off = static_cast<size_t>(n) * static_cast<size_t>(blocks_per_row) * 160ULL;
    const uint8_t* gb_row = (n < hidden_dim) ? (g_blocks160 + row_off) : nullptr;
    const uint8_t* ub_row = (n < hidden_dim) ? (u_blocks160 + row_off) : nullptr;
    float g_acc = 0.0f, u_acc = 0.0f;

    for (int32_t sb0 = 0; sb0 < blocks_per_row; sb0 += TILE_SB) {
        int32_t tsb = min(TILE_SB, blocks_per_row - sb0);
        int32_t tk = tsb * 256;
        for (int32_t i = tid; i < (tk >> 2); i += 256) {
            reinterpret_cast<uint32_t*>(s_xq8)[i] = reinterpret_cast<const uint32_t*>(x_q8 + sb0 * 256)[i];
        }
        if (tid < tsb * 8) s_xds[tid] = x_ds[sb0 * 8 + tid];
        __syncthreads();

        if (gb_row) {
            for (int32_t s = 0; s < tsb; ++s) {
                size_t off = static_cast<size_t>(sb0 + s) * 160ULL;
                g_acc += q4k_repacked_dp4a_superblock_dot(gb_row + off, s_xq8 + s * 256, s_xds + s * 8, lane);
                u_acc += q4k_repacked_dp4a_superblock_dot(ub_row + off, s_xq8 + s * 256, s_xds + s * 8, lane);
            }
        }
        __syncthreads();
    }
    if (gb_row) {
        g_acc = warp_sum_32(g_acc);
        u_acc = warp_sum_32(u_acc);
        if (lane == 0) {
            float sig = 1.0f / (1.0f + expf(-g_acc));
            swiglu_out[n] = (g_acc * sig) * u_acc;
        }
    }
}

// 8-row-per-block SMEM-cached Q8_1 x + 64-bit uint2 __ldcg + 2x __dp4a repacked 288B Q6_K GEMV.
__device__ __forceinline__ float q6k_repacked_dp4a_sb_dot_u2(
    const uint8_t* __restrict__ blk288,
    const int8_t* __restrict__ x_q8_sb,
    const float2* __restrict__ x_ds_sb,
    int32_t lane
) {
    // 32 lanes * 8 bytes (uint2) = 256 bytes = 1 full super-block in ONE 64-bit load per lane!
    // All 8 bytes in lane `l` belong to ONE 16-element Q6_K sub-block `l >> 1` and ONE 32-element Q8_1 block `l >> 2`!
    uint2 w8 = __ldcg(reinterpret_cast<const uint2*>(blk288) + lane);
    uint2 x8 = reinterpret_cast<const uint2*>(x_q8_sb)[lane];
    const uint16_t* d_sc = reinterpret_cast<const uint16_t*>(blk288 + 256);
    float sc = bf16_u16_to_f32(__ldcg(d_sc + (lane >> 1)));
    float dx = x_ds_sb[lane >> 2].x;
    int32_t dot = __dp4a(static_cast<int32_t>(w8.x), static_cast<int32_t>(x8.x), 0);
    dot = __dp4a(static_cast<int32_t>(w8.y), static_cast<int32_t>(x8.y), dot);
    return (sc * dx) * static_cast<float>(dot);
}

__global__ void q6k_repacked_dp4a_matvec_8row_smem_kernel(
    const uint8_t* __restrict__ blocks288,
    const int8_t* __restrict__ x_q8,
    const float2* __restrict__ x_ds,
    float* __restrict__ y,
    int32_t m, int32_t out_dim, int32_t in_dim, int32_t blocks_per_row
) {
    constexpr int32_t TILE_SB = 16;
    __shared__ int8_t s_xq8[TILE_SB * 256];
    __shared__ float2 s_xds[TILE_SB * 8];
    int32_t lane = static_cast<int32_t>(threadIdx.x);
    int32_t wid = static_cast<int32_t>(threadIdx.y);
    int32_t tid = wid * 32 + lane;
    int32_t n = static_cast<int32_t>(blockIdx.x) * 8 + wid;
    int32_t mi = static_cast<int32_t>(blockIdx.y);
    if (mi >= m) return;

    const int8_t* xq_row = x_q8 + static_cast<size_t>(mi) * static_cast<size_t>(in_dim);
    const float2* xds_row = x_ds + static_cast<size_t>(mi) * static_cast<size_t>(in_dim >> 5);
    const uint8_t* b_row = (n < out_dim) ? (blocks288 + static_cast<size_t>(n) * static_cast<size_t>(blocks_per_row) * 288ULL) : nullptr;
    float acc = 0.0f;

    for (int32_t sb0 = 0; sb0 < blocks_per_row; sb0 += TILE_SB) {
        int32_t tsb = min(TILE_SB, blocks_per_row - sb0);
        int32_t tk = tsb * 256;
        for (int32_t i = tid; i < (tk >> 2); i += 256) {
            reinterpret_cast<uint32_t*>(s_xq8)[i] = reinterpret_cast<const uint32_t*>(xq_row + sb0 * 256)[i];
        }
        if (tid < tsb * 8) s_xds[tid] = xds_row[sb0 * 8 + tid];
        __syncthreads();

        if (b_row) {
            for (int32_t s = 0; s < tsb; ++s) {
                acc += q6k_repacked_dp4a_sb_dot_u2(
                    b_row + static_cast<size_t>(sb0 + s) * 288ULL,
                    s_xq8 + s * 256,
                    s_xds + s * 8,
                    lane
                );
            }
        }
        __syncthreads();
    }
    if (b_row) {
        acc = warp_sum_32(acc);
        if (lane == 0) y[static_cast<size_t>(mi) * static_cast<size_t>(out_dim) + static_cast<size_t>(n)] = acc;
    }
}

__global__ void q6k_repacked_dp4a_gate_up_swiglu_8row_smem_kernel(
    const uint8_t* __restrict__ g_blocks288,
    const uint8_t* __restrict__ u_blocks288,
    const int8_t* __restrict__ x_q8,
    const float2* __restrict__ x_ds,
    float* __restrict__ swiglu_out,
    int32_t hidden_dim, int32_t in_dim, int32_t blocks_per_row
) {
    constexpr int32_t TILE_SB = 16;
    __shared__ int8_t s_xq8[TILE_SB * 256];
    __shared__ float2 s_xds[TILE_SB * 8];
    int32_t lane = static_cast<int32_t>(threadIdx.x);
    int32_t wid = static_cast<int32_t>(threadIdx.y);
    int32_t tid = wid * 32 + lane;
    int32_t n = static_cast<int32_t>(blockIdx.x) * 8 + wid;

    size_t row_off = static_cast<size_t>(n) * static_cast<size_t>(blocks_per_row) * 288ULL;
    const uint8_t* gb_row = (n < hidden_dim) ? (g_blocks288 + row_off) : nullptr;
    const uint8_t* ub_row = (n < hidden_dim) ? (u_blocks288 + row_off) : nullptr;
    float g_acc = 0.0f, u_acc = 0.0f;

    for (int32_t sb0 = 0; sb0 < blocks_per_row; sb0 += TILE_SB) {
        int32_t tsb = min(TILE_SB, blocks_per_row - sb0);
        int32_t tk = tsb * 256;
        for (int32_t i = tid; i < (tk >> 2); i += 256) {
            reinterpret_cast<uint32_t*>(s_xq8)[i] = reinterpret_cast<const uint32_t*>(x_q8 + sb0 * 256)[i];
        }
        if (tid < tsb * 8) s_xds[tid] = x_ds[sb0 * 8 + tid];
        __syncthreads();

        if (gb_row) {
            for (int32_t s = 0; s < tsb; ++s) {
                size_t off = static_cast<size_t>(sb0 + s) * 288ULL;
                g_acc += q6k_repacked_dp4a_sb_dot_u2(gb_row + off, s_xq8 + s * 256, s_xds + s * 8, lane);
                u_acc += q6k_repacked_dp4a_sb_dot_u2(ub_row + off, s_xq8 + s * 256, s_xds + s * 8, lane);
            }
        }
        __syncthreads();
    }
    if (gb_row) {
        g_acc = warp_sum_32(g_acc);
        u_acc = warp_sum_32(u_acc);
        if (lane == 0) {
            float sig = 1.0f / (1.0f + expf(-g_acc));
            swiglu_out[n] = (g_acc * sig) * u_acc;
        }
    }
}

// Single-pass fused QKV post-processing -> per-head-scaled FP8 E4M3 KV-cache (2x lower KV bandwidth!).
__global__ void dense_qkv_post_rope_kv_fp8_kernel(
    const uint16_t* __restrict__ qkv_bf16,
    float* __restrict__ d_q,
    const float* __restrict__ d_k_in,
    const float* __restrict__ d_v_in,
    const float* __restrict__ bq,
    const float* __restrict__ bk,
    const float* __restrict__ bv,
    const float* __restrict__ q_norm,
    const float* __restrict__ k_norm,
    uint8_t* __restrict__ k_cache_fp8,
    float* __restrict__ k_scale,
    uint8_t* __restrict__ v_cache_fp8,
    float* __restrict__ v_scale,
    int seq_q, int pos_offset, const int32_t* __restrict__ d_pos,
    int n_heads, int n_kv_heads, int head_dim,
    float rms_eps, float rope_theta, const float* __restrict__ rope_inv_freq
) {
    int total_h = n_heads + 2 * n_kv_heads;
    int bid = static_cast<int>(blockIdx.x);
    if (bid >= seq_q * total_h) return;
    int lane = static_cast<int>(threadIdx.x);

    int sq = bid / total_h;
    int hid = bid % total_h;
    int pos_abs = d_pos ? (*d_pos) : (pos_offset + sq);
    int q_dim = n_heads * head_dim;
    int kv_dim = n_kv_heads * head_dim;
    int qkv_stride = q_dim + 2 * kv_dim;
    int half_dim = head_dim >> 1;
    int n_pairs = (half_dim + 31) >> 5;
    float v0[4], v1[4];

    if (hid < n_heads) {
        int h = hid;
        size_t out_base = (static_cast<size_t>(sq) * n_heads + h) * head_dim;
        const uint16_t* src_b = qkv_bf16 ? (qkv_bf16 + static_cast<size_t>(sq) * qkv_stride + h * head_dim) : nullptr;
        const float* src_f = d_q + out_base;
        const float* bias = bq ? (bq + h * head_dim) : nullptr;
        float ss = 0.0f;
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            int i = lane + p * 32;
            if (i < half_dim) {
                float x0 = src_b ? bf16_u16_to_f32(src_b[i]) : src_f[i];
                float x1 = src_b ? bf16_u16_to_f32(src_b[i + half_dim]) : src_f[i + half_dim];
                if (bias) { x0 += bias[i]; x1 += bias[i + half_dim]; }
                v0[p] = x0; v1[p] = x1;
                ss += x0 * x0 + x1 * x1;
            }
        }
        if (q_norm) {
            float inv = rsqrtf(warp_sum_bcast(ss) / static_cast<float>(head_dim) + rms_eps);
            #pragma unroll
            for (int p = 0; p < 4; ++p) {
                int i = lane + p * 32;
                if (i < half_dim) { v0[p] *= inv * q_norm[i]; v1[p] *= inv * q_norm[i + half_dim]; }
            }
        }
        float fpos = static_cast<float>(pos_abs);
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            int i = lane + p * 32;
            if (p < n_pairs && i < half_dim) {
                float freq = rope_inv_freq ? rope_inv_freq[i] : (1.0f / powf(rope_theta, static_cast<float>(2 * i) / static_cast<float>(head_dim)));
                float ang = fpos * freq;
                float c = cosf(ang), s = sinf(ang);
                d_q[out_base + i]            = v0[p] * c - v1[p] * s;
                d_q[out_base + i + half_dim] = v0[p] * s + v1[p] * c;
            }
        }
    } else if (hid < n_heads + n_kv_heads) {
        int kh = hid - n_heads;
        size_t in_base = (static_cast<size_t>(sq) * n_kv_heads + kh) * head_dim;
        size_t scale_idx = static_cast<size_t>(pos_abs) * n_kv_heads + kh;
        size_t dst_base = scale_idx * head_dim;
        const uint16_t* src_b = qkv_bf16 ? (qkv_bf16 + static_cast<size_t>(sq) * qkv_stride + q_dim + kh * head_dim) : nullptr;
        const float* src_f = d_k_in + in_base;
        const float* bias = bk ? (bk + kh * head_dim) : nullptr;
        float ss = 0.0f;
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            int i = lane + p * 32;
            if (i < half_dim) {
                float x0 = src_b ? bf16_u16_to_f32(src_b[i]) : src_f[i];
                float x1 = src_b ? bf16_u16_to_f32(src_b[i + half_dim]) : src_f[i + half_dim];
                if (bias) { x0 += bias[i]; x1 += bias[i + half_dim]; }
                v0[p] = x0; v1[p] = x1;
                ss += x0 * x0 + x1 * x1;
            }
        }
        if (k_norm) {
            float inv = rsqrtf(warp_sum_bcast(ss) / static_cast<float>(head_dim) + rms_eps);
            #pragma unroll
            for (int p = 0; p < 4; ++p) {
                int i = lane + p * 32;
                if (i < half_dim) { v0[p] *= inv * k_norm[i]; v1[p] *= inv * k_norm[i + half_dim]; }
            }
        }
        float fpos = static_cast<float>(pos_abs);
        float amax = 0.0f;
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            int i = lane + p * 32;
            if (p < n_pairs && i < half_dim) {
                float freq = rope_inv_freq ? rope_inv_freq[i] : (1.0f / powf(rope_theta, static_cast<float>(2 * i) / static_cast<float>(head_dim)));
                float ang = fpos * freq;
                float c = cosf(ang), s = sinf(ang);
                float r0 = v0[p] * c - v1[p] * s;
                float r1 = v0[p] * s + v1[p] * c;
                v0[p] = r0; v1[p] = r1;
                amax = fmaxf(amax, fmaxf(fabsf(r0), fabsf(r1)));
            }
        }
        for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
        float sc = (amax > 0.0f) ? (amax * (1.0f / 448.0f)) : 1.0f;
        float inv_sc = (amax > 0.0f) ? (448.0f / amax) : 0.0f;
        if (lane == 0) k_scale[scale_idx] = sc;
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            int i = lane + p * 32;
            if (p < n_pairs && i < half_dim) {
                k_cache_fp8[dst_base + i]            = f32_to_fp8_e4m3_u8(v0[p] * inv_sc);
                k_cache_fp8[dst_base + i + half_dim] = f32_to_fp8_e4m3_u8(v1[p] * inv_sc);
            }
        }
    } else {
        int vh = hid - n_heads - n_kv_heads;
        size_t in_base = (static_cast<size_t>(sq) * n_kv_heads + vh) * head_dim;
        size_t scale_idx = static_cast<size_t>(pos_abs) * n_kv_heads + vh;
        size_t dst_base = scale_idx * head_dim;
        const uint16_t* src_b = qkv_bf16 ? (qkv_bf16 + static_cast<size_t>(sq) * qkv_stride + q_dim + kv_dim + vh * head_dim) : nullptr;
        const float* src_f = d_v_in + in_base;
        const float* bias = bv ? (bv + vh * head_dim) : nullptr;
        float amax = 0.0f;
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            int i = lane + p * 32;
            if (i < half_dim) {
                float x0 = src_b ? bf16_u16_to_f32(src_b[i]) : src_f[i];
                float x1 = src_b ? bf16_u16_to_f32(src_b[i + half_dim]) : src_f[i + half_dim];
                if (bias) { x0 += bias[i]; x1 += bias[i + half_dim]; }
                v0[p] = x0; v1[p] = x1;
                amax = fmaxf(amax, fmaxf(fabsf(x0), fabsf(x1)));
            }
        }
        for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
        float sc = (amax > 0.0f) ? (amax * (1.0f / 448.0f)) : 1.0f;
        float inv_sc = (amax > 0.0f) ? (448.0f / amax) : 0.0f;
        if (lane == 0) v_scale[scale_idx] = sc;
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            int i = lane + p * 32;
            if (p < n_pairs && i < half_dim) {
                v_cache_fp8[dst_base + i]            = f32_to_fp8_e4m3_u8(v0[p] * inv_sc);
                v_cache_fp8[dst_base + i + half_dim] = f32_to_fp8_e4m3_u8(v1[p] * inv_sc);
            }
        }
    }
}

// GQA-grouped shared-memory Split-K FP8 E4M3 decode attention (2x lower KV HBM bandwidth at 18k-36k ctx!).
__global__ void causal_gqa_decode_splitk_grouped_fp8_indirect_kernel(
    const float* __restrict__ q,
    const uint8_t* __restrict__ k_fp8,
    const float* __restrict__ k_scale,
    const uint8_t* __restrict__ v_fp8,
    const float* __restrict__ v_scale,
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
    int group_size = n_heads / n_kv_heads;
    int h = kvh * group_size + g;
    if (kvh >= n_kv_heads || g >= group_size || s >= num_splits) return;

    int seq_kv = (*d_pos) + 1;
    int chunk = (seq_kv + num_splits - 1) / num_splits;
    int t0 = s * chunk;
    int t1 = min(seq_kv, t0 + chunk);

    const float* q_ptr = q + h * head_dim;
    float q_reg[8], acc[8];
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
            size_t sc_idx = static_cast<size_t>(base_t + tt) * n_kv_heads + kvh;
            size_t kv_off = sc_idx * head_dim + d;
            s_k[tt * 256 + d] = fp8_e4m3_u8_to_f32(k_fp8[kv_off]) * k_scale[sc_idx];
            s_v[tt * 256 + d] = fp8_e4m3_u8_to_f32(v_fp8[kv_off]) * v_scale[sc_idx];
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
                if (d < head_dim) { partial += q_reg[i] * k_sh[d]; v_reg[i] = v_sh[d]; }
                else { v_reg[i] = 0.0f; }
            }
            float score = warp_sum_32(partial) * scale;
            float new_m = fmaxf(m, score);
            float exp_old = expf(m - new_m);
            float exp_cur = expf(score - new_m);
            l = l * exp_old + exp_cur;
            #pragma unroll
            for (int i = 0; i < 8; ++i) acc[i] = acc[i] * exp_old + exp_cur * v_reg[i];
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

// Small-batch (2 <= seq_q < 16) FP8-KV causal GQA fallback.
__global__ void causal_gqa_fp8_small_kernel(
    const float* __restrict__ q,
    const uint8_t* __restrict__ k_fp8, const float* __restrict__ k_scale,
    const uint8_t* __restrict__ v_fp8, const float* __restrict__ v_scale,
    float* __restrict__ out,
    int seq_q, int seq_kv, int n_heads, int n_kv_heads, int head_dim,
    int pos_offset, float scale
) {
    int idx = blockIdx.x;
    if (idx >= seq_q * n_heads) return;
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
    float m = -1e30f, l = 0.0f;
    for (int skv = 0; skv <= max_kv; ++skv) {
        size_t sc_idx = static_cast<size_t>(skv) * n_kv_heads + kvh;
        const uint8_t* k_ptr = k_fp8 + sc_idx * head_dim;
        const uint8_t* v_ptr = v_fp8 + sc_idx * head_dim;
        float ks = k_scale[sc_idx], vs = v_scale[sc_idx];
        float partial = 0.0f, v_reg[8];
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            int d = lane + i * 32;
            if (d < head_dim) {
                partial += q_reg[i] * (fp8_e4m3_u8_to_f32(k_ptr[d]) * ks);
                v_reg[i] = fp8_e4m3_u8_to_f32(v_ptr[d]) * vs;
            } else { v_reg[i] = 0.0f; }
        }
        float score = warp_sum_32(partial) * scale;
        float new_m = fmaxf(m, score);
        float exp_old = expf(m - new_m), exp_cur = expf(score - new_m);
        l = l * exp_old + exp_cur;
        #pragma unroll
        for (int i = 0; i < 8; ++i) acc[i] = acc[i] * exp_old + exp_cur * v_reg[i];
        m = new_m;
    }
    float inv_l = (l > 0.0f) ? (1.0f / l) : 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        int d = lane + i * 32;
        if (d < head_dim) o_ptr[d] = acc[i] * inv_l;
    }
}

// FP8 E4M3 -> BF16 SRAM tile loader for FlashAttention-2 prefill (2x lower KV HBM read!).
template <int HD>
__device__ __forceinline__ void mma_load_tile_fp8(
    uint16_t* dst, const uint8_t* __restrict__ base, const float* __restrict__ scales,
    size_t stride, int n_kv_heads, int kvh, int r0, int seq
) {
    constexpr int LD = HD + MMA_PAD;
    constexpr int V4 = HD / 4;
    for (int idx = threadIdx.x; idx < MMA_TILE * V4; idx += MMA_THREADS) {
        int r = idx / V4, c = (idx % V4) * 4;
        int s = r0 + r;
        uint2 w;
        if (s < seq) {
            float sc = scales[static_cast<size_t>(s) * n_kv_heads + kvh];
            const uint8_t* p = base + static_cast<size_t>(s) * stride + c;
            w.x = mma_pack(fp8_e4m3_u8_to_f32(p[0]) * sc, fp8_e4m3_u8_to_f32(p[1]) * sc);
            w.y = mma_pack(fp8_e4m3_u8_to_f32(p[2]) * sc, fp8_e4m3_u8_to_f32(p[3]) * sc);
        } else {
            w.x = w.y = 0u;
        }
        *reinterpret_cast<uint2*>(dst + r * LD + c) = w;
    }
}

// Fused PTX mma.sync FlashAttention-2 prefill reading per-head-scaled FP8 E4M3 KV-cache!
template <int HD>
__global__ void __launch_bounds__(MMA_THREADS) dense_flash_attn_mma_fp8_fwd_kernel(
    const float* __restrict__ q,
    const uint8_t* __restrict__ k_cache_fp8, const float* __restrict__ k_scale,
    const uint8_t* __restrict__ v_cache_fp8, const float* __restrict__ v_scale,
    float* __restrict__ out_f32, uint16_t* __restrict__ out_bf16,
    int seq_q, int seq_kv, int pos_offset,
    int n_heads, int n_kv_heads, float scale
) {
    constexpr int LD = HD + MMA_PAD, KC = HD / 16, ND = HD / 8;
    HSF_MMA_DYN_SMEM(mma_smem);
    uint16_t* Ks = reinterpret_cast<uint16_t*>(mma_smem);
    uint16_t* Vs = Ks + MMA_TILE * LD;

    const int ntiles = (seq_q + MMA_TILE - 1) / MMA_TILE;
    const int h = static_cast<int>(blockIdx.x) % n_heads;
    const int qt = ntiles - 1 - static_cast<int>(blockIdx.x) / n_heads;
    if (qt < 0) return;
    const int kvh = h / (n_heads / n_kv_heads);
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
    const size_t qstride = static_cast<size_t>(n_heads) * HD;
    const size_t kstride = static_cast<size_t>(n_kv_heads) * HD;
    const float* qbase = q + static_cast<size_t>(h) * HD;
    const uint8_t* kbase = k_cache_fp8 + static_cast<size_t>(kvh) * HD;
    const uint8_t* vbase = v_cache_fp8 + static_cast<size_t>(kvh) * HD;
    const int q0 = qt * MMA_TILE, wr = warp * 16;
    const int row0 = q0 + wr + g, row1 = row0 + 8;
    const int abs_q0 = pos_offset + q0;
    const int abs_row0 = pos_offset + row0, abs_row1 = pos_offset + row1;

    mma_load_tile<HD>(Ks, qbase, qstride, q0, seq_q);
    __syncthreads();
    uint32_t qf[KC][4];
    #pragma unroll
    for (int kc = 0; kc < KC; ++kc) mma_load_a<LD>(qf[kc], Ks, wr, kc, g, t);

    float o[ND][4];
    #pragma unroll
    for (int nd = 0; nd < ND; ++nd) o[nd][0] = o[nd][1] = o[nd][2] = o[nd][3] = 0.0f;
    float m0 = -INFINITY, m1 = -INFINITY, l0 = 0.0f, l1 = 0.0f;
    const float sl2 = scale * MMA_LOG2E;
    const int max_kv_tile = (abs_q0 + MMA_TILE < seq_kv) ? (abs_q0 + MMA_TILE) : seq_kv;
    const int max_kt = (max_kv_tile + MMA_TILE - 1) / MMA_TILE;

    for (int kt = 0; kt < max_kt; ++kt) {
        __syncthreads();
        mma_load_tile_fp8<HD>(Ks, kbase, k_scale, kstride, n_kv_heads, kvh, kt * MMA_TILE, seq_kv);
        mma_load_tile_fp8<HD>(Vs, vbase, v_scale, kstride, n_kv_heads, kvh, kt * MMA_TILE, seq_kv);
        __syncthreads();

        float s[8][4];
        #pragma unroll
        for (int nt = 0; nt < 8; ++nt) s[nt][0] = s[nt][1] = s[nt][2] = s[nt][3] = 0.0f;
        #pragma unroll
        for (int kc = 0; kc < KC; ++kc) {
            #pragma unroll
            for (int nt = 0; nt < 8; ++nt) {
                const uint16_t* kp = Ks + (nt * 8 + g) * LD + kc * 16 + 2 * t;
                mma_bf16_16816(s[nt], qf[kc], mma_ld32(kp), mma_ld32(kp + 8));
            }
        }
        const bool mask_tile = ((kt + 1) * MMA_TILE > abs_q0) || ((kt + 1) * MMA_TILE > seq_kv);
        float mx0 = m0, mx1 = m1;
        #pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            #pragma unroll
            for (int e = 0; e < 4; ++e) {
                float x = s[nt][e] * sl2;
                if (mask_tile) {
                    const int key = kt * MMA_TILE + nt * 8 + 2 * t + (e & 1);
                    const int qabs = (e >= 2) ? abs_row1 : abs_row0;
                    if (key > qabs || key >= seq_kv) x = -INFINITY;
                }
                s[nt][e] = x;
            }
            mx0 = fmaxf(mx0, fmaxf(s[nt][0], s[nt][1]));
            mx1 = fmaxf(mx1, fmaxf(s[nt][2], s[nt][3]));
        }
        mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, 1));
        mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, 2));
        mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, 1));
        mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, 2));
        const bool fin0 = (mx0 > -INFINITY), fin1 = (mx1 > -INFINITY);
        const float c0 = fin0 ? exp2f(m0 - mx0) : 1.0f;
        const float c1 = fin1 ? exp2f(m1 - mx1) : 1.0f;
        m0 = mx0; m1 = mx1;
        float rs0 = 0.0f, rs1 = 0.0f;
        #pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            s[nt][0] = fin0 ? exp2f(s[nt][0] - mx0) : 0.0f;
            s[nt][1] = fin0 ? exp2f(s[nt][1] - mx0) : 0.0f;
            s[nt][2] = fin1 ? exp2f(s[nt][2] - mx1) : 0.0f;
            s[nt][3] = fin1 ? exp2f(s[nt][3] - mx1) : 0.0f;
            rs0 += s[nt][0] + s[nt][1];
            rs1 += s[nt][2] + s[nt][3];
        }
        l0 = l0 * c0 + rs0;
        l1 = l1 * c1 + rs1;
        #pragma unroll
        for (int nd = 0; nd < ND; ++nd) {
            o[nd][0] *= c0; o[nd][1] *= c0; o[nd][2] *= c1; o[nd][3] *= c1;
        }
        #pragma unroll
        for (int kc2 = 0; kc2 < 4; ++kc2) {
            uint32_t pa[4];
            mma_acc_to_a(pa, s[2 * kc2], s[2 * kc2 + 1]);
            const uint16_t* vp = Vs + (kc2 * 16 + 2 * t) * LD + g;
            #pragma unroll
            for (int nd = 0; nd < ND; ++nd) {
                mma_bf16_16816(o[nd], pa, mma_ld_pair(vp + nd * 8, LD), mma_ld_pair(vp + 8 * LD + nd * 8, LD));
            }
        }
    }
    l0 += __shfl_xor_sync(0xffffffffu, l0, 1);
    l0 += __shfl_xor_sync(0xffffffffu, l0, 2);
    l1 += __shfl_xor_sync(0xffffffffu, l1, 1);
    l1 += __shfl_xor_sync(0xffffffffu, l1, 2);
    const float inv0 = (l0 > 0.0f) ? (1.0f / l0) : 0.0f;
    const float inv1 = (l1 > 0.0f) ? (1.0f / l1) : 0.0f;
    if (row0 < seq_q) {
        size_t base_off = (static_cast<size_t>(row0) * n_heads + h) * HD + 2 * t;
        if (out_f32) {
            float* op = out_f32 + base_off;
            #pragma unroll
            for (int nd = 0; nd < ND; ++nd) { float2 w; w.x = o[nd][0] * inv0; w.y = o[nd][1] * inv0; *reinterpret_cast<float2*>(op + nd * 8) = w; }
        }
        if (out_bf16) {
            uint16_t* op = out_bf16 + base_off;
            #pragma unroll
            for (int nd = 0; nd < ND; ++nd) *reinterpret_cast<uint32_t*>(op + nd * 8) = mma_pack(o[nd][0] * inv0, o[nd][1] * inv0);
        }
    }
    if (row1 < seq_q) {
        size_t base_off = (static_cast<size_t>(row1) * n_heads + h) * HD + 2 * t;
        if (out_f32) {
            float* op = out_f32 + base_off;
            #pragma unroll
            for (int nd = 0; nd < ND; ++nd) { float2 w; w.x = o[nd][2] * inv1; w.y = o[nd][3] * inv1; *reinterpret_cast<float2*>(op + nd * 8) = w; }
        }
        if (out_bf16) {
            uint16_t* op = out_bf16 + base_off;
            #pragma unroll
            for (int nd = 0; nd < ND; ++nd) *reinterpret_cast<uint32_t*>(op + nd * 8) = mma_pack(o[nd][2] * inv1, o[nd][3] * inv1);
        }
    }
}

template <int HD>
inline void dense_flash_attn_mma_fp8_set_smem_attr() {
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) return;
    static bool done[64] = {false};
    if (done[dev]) return;
    done[dev] = true;
    cudaFuncSetAttribute(
        dense_flash_attn_mma_fp8_fwd_kernel<HD>,
        cudaFuncAttributeMaxDynamicSharedMemorySize,
        static_cast<int>(attn_mma_fwd_smem<HD>())
    );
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
    int n_heads, int n_kv_heads, int head_dim, float theta,
    const float* __restrict__ rope_inv_freq
) {
    int half_dim = head_dim >> 1;
    int total_pairs = (n_heads + n_kv_heads) * half_dim;
    int gid = blockIdx.x * blockDim.x + threadIdx.x;
    if (gid >= total_pairs) return;

    int h = gid / half_dim;
    int i = gid % half_dim;
    float pos = static_cast<float>(*d_pos);
    float freq = rope_inv_freq ? rope_inv_freq[i] : (1.0f / powf(theta, static_cast<float>(2 * i) / static_cast<float>(head_dim)));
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

// Load-time repack of raw 144-byte GGUF Q4_K super-blocks into 16-byte-aligned 160-byte GPU-native blocks:
//   bytes   0..127: uint32_t qs[32] (128 bytes of nibbles, 16-byte aligned for coalesced 128-byte warp loads)
//   bytes 128..143: uint16_t d_sc[8] (pre-multiplied BF16(d * sc[j]) for all 8 sub-blocks)
//   bytes 144..159: uint16_t d_mn[8] (pre-multiplied BF16(dmin * mn[j]) for all 8 sub-blocks)
// Eliminates load_f16_le and 6-bit scale unpacking during every decode & prefill pass.
__global__ void q4k_repack_144_to_160_kernel(
    const uint8_t* __restrict__ raw144,
    uint8_t* __restrict__ dst160,
    size_t total_sb
) {
    size_t sb = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (sb >= total_sb) return;
    const uint8_t* src = raw144 + sb * 144ULL;
    uint8_t* dst = dst160 + sb * 160ULL;

    // Copy 128 bytes of qs (offset 16 in src -> offset 0 in dst)
    for (int i = 0; i < 128; ++i) {
        dst[i] = src[16 + i];
    }

    float d = load_f16_le(src);
    float dmin = load_f16_le(src + 2);
    const uint8_t* sc = src + 4;
    uint16_t* d_sc = reinterpret_cast<uint16_t*>(dst + 128);
    uint16_t* d_mn = reinterpret_cast<uint16_t*>(dst + 144);
    for (int j = 0; j < 8; ++j) {
        uint8_t sv, mv;
        if (j < 4) {
            sv = sc[j] & 63u;
            mv = sc[j + 4] & 63u;
        } else {
            sv = (sc[j + 4] & 0x0Fu) | ((sc[j - 4] >> 6) << 4);
            mv = (sc[j + 4] >> 4)    | ((sc[j] >> 6) << 4);
        }
        d_sc[j] = f32_to_bf16_u16(d * static_cast<float>(sv));
        d_mn[j] = f32_to_bf16_u16(dmin * static_cast<float>(mv));
    }
}

// Fast dequantization of repacked 160-byte Q4_K blocks directly into BF16 w_tile[tn, in_dim].
__global__ void q4k_repacked_dequant_rows_bf16_kernel(
    const uint8_t* __restrict__ blocks160,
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
    const uint8_t* blk = blocks160 + src_sb * 160ULL;
    uint16_t* dst = w_tile_bf16 + (static_cast<size_t>(r) * static_cast<size_t>(blocks_per_row) + static_cast<size_t>(sb)) * 256ULL;

    const uint32_t* d_sc_pairs = reinterpret_cast<const uint32_t*>(blk + 128);
    const uint32_t* d_mn_pairs = reinterpret_cast<const uint32_t*>(blk + 144);

    #pragma unroll
    for (int32_t g = 0; g < 4; ++g) {
        uint32_t sc_p = d_sc_pairs[g];
        uint32_t mn_p = d_mn_pairs[g];
        float d1 = __uint_as_float((sc_p & 0xFFFFu) << 16);
        float d2 = __uint_as_float(sc_p & 0xFFFF0000u);
        float m1 = __uint_as_float((mn_p & 0xFFFFu) << 16);
        float m2 = __uint_as_float(mn_p & 0xFFFF0000u);

        uint8_t qbyte = blk[g * 32 + lane];
        int32_t off = g * 64 + lane;
        dst[off]      = f32_to_bf16_u16(d1 * static_cast<float>(qbyte & 0x0Fu) - m1);
        dst[off + 32] = f32_to_bf16_u16(d2 * static_cast<float>(qbyte >> 4) - m2);
    }
}

// Branchless dot product of 1 repacked 160-byte Q4_K super-block with 256 floats across 1 warp.
__device__ __forceinline__ float q4k_repacked_superblock_dot(
    const uint8_t* __restrict__ blk160,
    const float* __restrict__ x_sb,
    int32_t lane
) {
    int32_t g = lane >> 3;          // 0..3
    int32_t sub = (lane & 7) << 2;  // 0, 4, ..., 28

    // Single 128-byte coalesced load across warp (16-byte aligned!)
    uint32_t q4 = reinterpret_cast<const uint32_t*>(blk160)[lane];
    uint32_t sc_p = reinterpret_cast<const uint32_t*>(blk160 + 128)[g];
    uint32_t mn_p = reinterpret_cast<const uint32_t*>(blk160 + 144)[g];
    float s_lo = __uint_as_float((sc_p & 0xFFFFu) << 16);
    float s_hi = __uint_as_float(sc_p & 0xFFFF0000u);
    float m_lo = __uint_as_float((mn_p & 0xFFFFu) << 16);
    float m_hi = __uint_as_float(mn_p & 0xFFFF0000u);

    const float4 xlo = *reinterpret_cast<const float4*>(x_sb + g * 64 + sub);
    const float4 xhi = *reinterpret_cast<const float4*>(x_sb + g * 64 + 32 + sub);

    float sum_lo = s_lo * (xlo.x * static_cast<float>(q4 & 0x0Fu)
                         + xlo.y * static_cast<float>((q4 >> 8) & 0x0Fu)
                         + xlo.z * static_cast<float>((q4 >> 16) & 0x0Fu)
                         + xlo.w * static_cast<float>((q4 >> 24) & 0x0Fu))
                 - m_lo * (xlo.x + xlo.y + xlo.z + xlo.w);

    float sum_hi = s_hi * (xhi.x * static_cast<float>((q4 >> 4) & 0x0Fu)
                         + xhi.y * static_cast<float>((q4 >> 12) & 0x0Fu)
                         + xhi.z * static_cast<float>((q4 >> 20) & 0x0Fu)
                         + xhi.w * static_cast<float>((q4 >> 28) & 0x0Fu))
                 - m_hi * (xhi.x + xhi.y + xhi.z + xhi.w);

    return sum_lo + sum_hi;
}

// 4-row-per-block (1 warp/row, ZERO __syncthreads()) repacked Q4_K GEMV.
__global__ void q4k_repacked_matvec_4row_kernel(
    const uint8_t* __restrict__ blocks160,
    const float* __restrict__ x,
    float* __restrict__ y,
    int32_t m,
    int32_t out_dim,
    int32_t in_dim,
    int32_t blocks_per_row
) {
    int32_t lane = static_cast<int32_t>(threadIdx.x);
    int32_t wid = static_cast<int32_t>(threadIdx.y);
    int32_t n = static_cast<int32_t>(blockIdx.x) * 4 + wid;
    int32_t mi = static_cast<int32_t>(blockIdx.y);
    if (mi >= m || n >= out_dim) return;

    const float* x_row = x + static_cast<size_t>(mi) * static_cast<size_t>(in_dim);
    const uint8_t* b_row = blocks160 + static_cast<size_t>(n) * static_cast<size_t>(blocks_per_row) * 160ULL;
    float acc = 0.0f;
    for (int32_t sb = 0; sb < blocks_per_row; ++sb) {
        acc += q4k_repacked_superblock_dot(b_row + static_cast<size_t>(sb) * 160ULL, x_row + static_cast<size_t>(sb) * 256ULL, lane);
    }
    acc = warp_sum_32(acc);
    if (lane == 0) {
        y[static_cast<size_t>(mi) * static_cast<size_t>(out_dim) + static_cast<size_t>(n)] = acc;
    }
}

// 4-row-per-block (1 warp/row, ZERO __syncthreads()) fused repacked Q4_K Gate+Up+SwiGLU.
__global__ void q4k_repacked_gate_up_swiglu_4row_kernel(
    const uint8_t* __restrict__ g_blocks160,
    const uint8_t* __restrict__ u_blocks160,
    const float* __restrict__ x,
    float* __restrict__ swiglu_out,
    int32_t hidden_dim,
    int32_t in_dim,
    int32_t blocks_per_row
) {
    int32_t lane = static_cast<int32_t>(threadIdx.x);
    int32_t wid = static_cast<int32_t>(threadIdx.y);
    int32_t n = static_cast<int32_t>(blockIdx.x) * 4 + wid;
    if (n >= hidden_dim) return;

    size_t row_off = static_cast<size_t>(n) * static_cast<size_t>(blocks_per_row) * 160ULL;
    const uint8_t* gb_row = g_blocks160 + row_off;
    const uint8_t* ub_row = u_blocks160 + row_off;
    float g_acc = 0.0f;
    float u_acc = 0.0f;
    for (int32_t sb = 0; sb < blocks_per_row; ++sb) {
        const float* x_sb = x + static_cast<size_t>(sb) * 256ULL;
        size_t off = static_cast<size_t>(sb) * 160ULL;
        g_acc += q4k_repacked_superblock_dot(gb_row + off, x_sb, lane);
        u_acc += q4k_repacked_superblock_dot(ub_row + off, x_sb, lane);
    }
    g_acc = warp_sum_32(g_acc);
    u_acc = warp_sum_32(u_acc);
    if (lane == 0) {
        float sig = 1.0f / (1.0f + expf(-g_acc));
        swiglu_out[n] = (g_acc * sig) * u_acc;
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

// Fast 8-block/warp (256 weights/warp) Q8_0 -> BF16 tile dequantization (8x fewer blocks than 1-block/warp).
__global__ void q8_0_dequant_rows_bf16_fast_kernel(
    const int8_t* __restrict__ q_all,
    const float* __restrict__ scales_all,
    uint16_t* __restrict__ w_tile_bf16,
    int32_t row_start,
    int32_t tn,
    int32_t in_dim,
    int32_t blocks_per_row
) {
    int32_t chunks_per_row = (blocks_per_row + 7) >> 3;
    int32_t cid = static_cast<int32_t>(blockIdx.x);
    int32_t lane = static_cast<int32_t>(threadIdx.x); // 0..31
    if (cid >= tn * chunks_per_row) return;

    int32_t r = cid / chunks_per_row;
    int32_t c = cid % chunks_per_row;
    int32_t b0 = c << 3;
    size_t src_row = static_cast<size_t>(row_start + r);
    const int8_t* q_row = q_all + src_row * static_cast<size_t>(in_dim);
    const float* s_row = scales_all + src_row * static_cast<size_t>(blocks_per_row);
    uint16_t* dst_row = w_tile_bf16 + static_cast<size_t>(r) * static_cast<size_t>(in_dim);

    #pragma unroll
    for (int32_t k = 0; k < 8; ++k) {
        int32_t b = b0 + k;
        if (b < blocks_per_row) {
            float sc = s_row[b];
            size_t idx = (static_cast<size_t>(b) << 5) + static_cast<size_t>(lane);
            dst_row[idx] = f32_to_bf16_u16(static_cast<float>(q_row[idx]) * sc);
        }
    }
}

// 4-row-per-block (1 warp/row, ZERO __syncthreads()) coalesced Q6_K GEMV.
__global__ void q6k_matvec_4row_kernel(
    const uint8_t* __restrict__ blocks,
    const float* __restrict__ x,
    float* __restrict__ y,
    int32_t m, int32_t out_dim, int32_t in_dim, int32_t blocks_per_row
) {
    int32_t lane = static_cast<int32_t>(threadIdx.x);
    int32_t wid = static_cast<int32_t>(threadIdx.y);
    int32_t n = static_cast<int32_t>(blockIdx.x) * 4 + wid;
    int32_t mi = static_cast<int32_t>(blockIdx.y);
    if (mi >= m || n >= out_dim) return;

    const float* x_row = x + static_cast<size_t>(mi) * static_cast<size_t>(in_dim);
    size_t b_row_sb = static_cast<size_t>(n) * static_cast<size_t>(blocks_per_row);
    int32_t is = lane >> 4;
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
            uint8_t ql0 = ql[lane], ql1 = ql[lane + 32], qhv = qh[lane];
            int32_t q1 = static_cast<int32_t>((ql0 & 0x0Fu) | ((qhv & 3u) << 4)) - 32;
            int32_t q2 = static_cast<int32_t>((ql1 & 0x0Fu) | (((qhv >> 2) & 3u) << 4)) - 32;
            int32_t q3 = static_cast<int32_t>((ql0 >> 4)    | (((qhv >> 4) & 3u) << 4)) - 32;
            int32_t q4 = static_cast<int32_t>((ql1 >> 4)    | (((qhv >> 6) & 3u) << 4)) - 32;
            float s1 = static_cast<float>(static_cast<int8_t>(blk[sc_off + is]));
            float s2 = static_cast<float>(static_cast<int8_t>(blk[sc_off + is + 2]));
            float s3 = static_cast<float>(static_cast<int8_t>(blk[sc_off + is + 4]));
            float s4 = static_cast<float>(static_cast<int8_t>(blk[sc_off + is + 6]));
            sb_acc += x_h[lane]      * (s1 * static_cast<float>(q1))
                    + x_h[lane + 32] * (s2 * static_cast<float>(q2))
                    + x_h[lane + 64] * (s3 * static_cast<float>(q3))
                    + x_h[lane + 96] * (s4 * static_cast<float>(q4));
        }
        acc += d * sb_acc;
    }
    acc = warp_sum_32(acc);
    if (lane == 0) y[static_cast<size_t>(mi) * static_cast<size_t>(out_dim) + static_cast<size_t>(n)] = acc;
}

// 4-row-per-block (1 warp/row, ZERO __syncthreads()) fused Q6_K Gate+Up+SwiGLU.
__global__ void q6k_gate_up_swiglu_4row_kernel(
    const uint8_t* __restrict__ w_gate_blocks,
    const uint8_t* __restrict__ w_up_blocks,
    const float* __restrict__ x,
    float* __restrict__ swiglu_out,
    int32_t hidden_dim, int32_t in_dim, int32_t blocks_per_row
) {
    int32_t lane = static_cast<int32_t>(threadIdx.x);
    int32_t wid = static_cast<int32_t>(threadIdx.y);
    int32_t n = static_cast<int32_t>(blockIdx.x) * 4 + wid;
    if (n >= hidden_dim) return;

    size_t b_row_sb = static_cast<size_t>(n) * static_cast<size_t>(blocks_per_row);
    int32_t is = lane >> 4;
    float g_acc = 0.0f, u_acc = 0.0f;

    for (int32_t sb = 0; sb < blocks_per_row; ++sb) {
        size_t off = (b_row_sb + static_cast<size_t>(sb)) * 210ULL;
        const uint8_t* gb = w_gate_blocks + off;
        const uint8_t* ub = w_up_blocks + off;
        float gd = load_f16_le(gb + 208);
        float ud = load_f16_le(ub + 208);
        const float* x_sb = x + static_cast<size_t>(sb) * 256ULL;
        float g_sb = 0.0f, u_sb = 0.0f;
        #pragma unroll
        for (int32_t half_idx = 0; half_idx < 2; ++half_idx) {
            const float* x_h = x_sb + half_idx * 128;
            float x0 = x_h[lane], x1 = x_h[lane + 32], x2 = x_h[lane + 64], x3 = x_h[lane + 96];
            int32_t sc_off = 192 + half_idx * 8;
            {
                const uint8_t* ql = gb + half_idx * 64;
                const uint8_t* qh = gb + 128 + half_idx * 32;
                uint8_t ql0 = ql[lane], ql1 = ql[lane + 32], qhv = qh[lane];
                int32_t q1 = static_cast<int32_t>((ql0 & 0x0Fu) | ((qhv & 3u) << 4)) - 32;
                int32_t q2 = static_cast<int32_t>((ql1 & 0x0Fu) | (((qhv >> 2) & 3u) << 4)) - 32;
                int32_t q3 = static_cast<int32_t>((ql0 >> 4)    | (((qhv >> 4) & 3u) << 4)) - 32;
                int32_t q4 = static_cast<int32_t>((ql1 >> 4)    | (((qhv >> 6) & 3u) << 4)) - 32;
                g_sb += x0 * (static_cast<float>(static_cast<int8_t>(gb[sc_off + is])) * static_cast<float>(q1))
                      + x1 * (static_cast<float>(static_cast<int8_t>(gb[sc_off + is + 2])) * static_cast<float>(q2))
                      + x2 * (static_cast<float>(static_cast<int8_t>(gb[sc_off + is + 4])) * static_cast<float>(q3))
                      + x3 * (static_cast<float>(static_cast<int8_t>(gb[sc_off + is + 6])) * static_cast<float>(q4));
            }
            {
                const uint8_t* ql = ub + half_idx * 64;
                const uint8_t* qh = ub + 128 + half_idx * 32;
                uint8_t ql0 = ql[lane], ql1 = ql[lane + 32], qhv = qh[lane];
                int32_t q1 = static_cast<int32_t>((ql0 & 0x0Fu) | ((qhv & 3u) << 4)) - 32;
                int32_t q2 = static_cast<int32_t>((ql1 & 0x0Fu) | (((qhv >> 2) & 3u) << 4)) - 32;
                int32_t q3 = static_cast<int32_t>((ql0 >> 4)    | (((qhv >> 4) & 3u) << 4)) - 32;
                int32_t q4 = static_cast<int32_t>((ql1 >> 4)    | (((qhv >> 6) & 3u) << 4)) - 32;
                u_sb += x0 * (static_cast<float>(static_cast<int8_t>(ub[sc_off + is])) * static_cast<float>(q1))
                      + x1 * (static_cast<float>(static_cast<int8_t>(ub[sc_off + is + 2])) * static_cast<float>(q2))
                      + x2 * (static_cast<float>(static_cast<int8_t>(ub[sc_off + is + 4])) * static_cast<float>(q3))
                      + x3 * (static_cast<float>(static_cast<int8_t>(ub[sc_off + is + 6])) * static_cast<float>(q4));
            }
        }
        g_acc += gd * g_sb;
        u_acc += ud * u_sb;
    }
    g_acc = warp_sum_32(g_acc);
    u_acc = warp_sum_32(u_acc);
    if (lane == 0) {
        float sig = 1.0f / (1.0f + expf(-g_acc));
        swiglu_out[n] = (g_acc * sig) * u_acc;
    }
}

// 4-row-per-block (1 warp/row, ZERO __syncthreads()) coalesced Q8_0 GEMV.
__global__ void q8_0_matvec_4row_kernel(
    const int8_t* __restrict__ q_all,
    const float* __restrict__ scales_all,
    const float* __restrict__ x,
    float* __restrict__ y,
    int32_t m, int32_t out_dim, int32_t in_dim, int32_t blocks_per_row
) {
    int32_t lane = static_cast<int32_t>(threadIdx.x);
    int32_t wid = static_cast<int32_t>(threadIdx.y);
    int32_t n = static_cast<int32_t>(blockIdx.x) * 4 + wid;
    int32_t mi = static_cast<int32_t>(blockIdx.y);
    if (mi >= m || n >= out_dim) return;

    const float* x_row = x + static_cast<size_t>(mi) * static_cast<size_t>(in_dim);
    const int8_t* q_row = q_all + static_cast<size_t>(n) * static_cast<size_t>(in_dim);
    const float* s_row = scales_all + static_cast<size_t>(n) * static_cast<size_t>(blocks_per_row);
    float acc = 0.0f;

    int32_t chunks128 = in_dim >> 7;
    for (int32_t c = 0; c < chunks128; ++c) {
        int32_t base = c << 7;
        uint32_t qv = reinterpret_cast<const uint32_t*>(q_row + base)[lane];
        float sc = s_row[(c << 2) + (lane >> 3)];
        const float4 xv = *reinterpret_cast<const float4*>(x_row + base + (lane << 2));
        acc += sc * (xv.x * static_cast<float>(static_cast<int8_t>(qv & 0xFFu))
                   + xv.y * static_cast<float>(static_cast<int8_t>((qv >> 8) & 0xFFu))
                   + xv.z * static_cast<float>(static_cast<int8_t>((qv >> 16) & 0xFFu))
                   + xv.w * static_cast<float>(static_cast<int8_t>((qv >> 24) & 0xFFu)));
    }
    for (int32_t b = chunks128 << 2; b < blocks_per_row; ++b) {
        int32_t idx = (b << 5) + lane;
        acc += (static_cast<float>(q_row[idx]) * s_row[b]) * x_row[idx];
    }
    acc = warp_sum_32(acc);
    if (lane == 0) y[static_cast<size_t>(mi) * static_cast<size_t>(out_dim) + static_cast<size_t>(n)] = acc;
}

// 4-row-per-block (1 warp/row, ZERO __syncthreads()) fused Q8_0 Gate+Up+SwiGLU.
__global__ void q8_0_gate_up_swiglu_4row_kernel(
    const int8_t* __restrict__ g_q, const float* __restrict__ g_s,
    const int8_t* __restrict__ u_q, const float* __restrict__ u_s,
    const float* __restrict__ x, float* __restrict__ swiglu_out,
    int32_t hidden_dim, int32_t in_dim, int32_t blocks_per_row
) {
    int32_t lane = static_cast<int32_t>(threadIdx.x);
    int32_t wid = static_cast<int32_t>(threadIdx.y);
    int32_t n = static_cast<int32_t>(blockIdx.x) * 4 + wid;
    if (n >= hidden_dim) return;

    const int8_t* gq_row = g_q + static_cast<size_t>(n) * static_cast<size_t>(in_dim);
    const float* gs_row = g_s + static_cast<size_t>(n) * static_cast<size_t>(blocks_per_row);
    const int8_t* uq_row = u_q + static_cast<size_t>(n) * static_cast<size_t>(in_dim);
    const float* us_row = u_s + static_cast<size_t>(n) * static_cast<size_t>(blocks_per_row);
    float g_acc = 0.0f, u_acc = 0.0f;

    int32_t chunks128 = in_dim >> 7;
    for (int32_t c = 0; c < chunks128; ++c) {
        int32_t base = c << 7;
        const float4 xv = *reinterpret_cast<const float4*>(x + base + (lane << 2));
        int32_t sb = (c << 2) + (lane >> 3);
        uint32_t gqv = reinterpret_cast<const uint32_t*>(gq_row + base)[lane];
        g_acc += gs_row[sb] * (xv.x * static_cast<float>(static_cast<int8_t>(gqv & 0xFFu))
                             + xv.y * static_cast<float>(static_cast<int8_t>((gqv >> 8) & 0xFFu))
                             + xv.z * static_cast<float>(static_cast<int8_t>((gqv >> 16) & 0xFFu))
                             + xv.w * static_cast<float>(static_cast<int8_t>((gqv >> 24) & 0xFFu)));
        uint32_t uqv = reinterpret_cast<const uint32_t*>(uq_row + base)[lane];
        u_acc += us_row[sb] * (xv.x * static_cast<float>(static_cast<int8_t>(uqv & 0xFFu))
                             + xv.y * static_cast<float>(static_cast<int8_t>((uqv >> 8) & 0xFFu))
                             + xv.z * static_cast<float>(static_cast<int8_t>((uqv >> 16) & 0xFFu))
                             + xv.w * static_cast<float>(static_cast<int8_t>((uqv >> 24) & 0xFFu)));
    }
    for (int32_t b = chunks128 << 2; b < blocks_per_row; ++b) {
        int32_t idx = (b << 5) + lane;
        float xv = x[idx];
        g_acc += (static_cast<float>(gq_row[idx]) * gs_row[b]) * xv;
        u_acc += (static_cast<float>(uq_row[idx]) * us_row[b]) * xv;
    }
    g_acc = warp_sum_32(g_acc);
    u_acc = warp_sum_32(u_acc);
    if (lane == 0) {
        float sig = 1.0f / (1.0f + expf(-g_acc));
        swiglu_out[n] = (g_acc * sig) * u_acc;
    }
}

// 4-row-per-block (1 warp/row, ZERO __syncthreads()) 128-bit uint4 BF16 GEMV.
__global__ void bf16_matvec_4row_kernel(
    const uint16_t* __restrict__ w_bf16,
    const float* __restrict__ x,
    float* __restrict__ y,
    int32_t m, int32_t out_dim, int32_t in_dim
) {
    int32_t lane = static_cast<int32_t>(threadIdx.x);
    int32_t wid = static_cast<int32_t>(threadIdx.y);
    int32_t n = static_cast<int32_t>(blockIdx.x) * 4 + wid;
    int32_t mi = static_cast<int32_t>(blockIdx.y);
    if (mi >= m || n >= out_dim) return;

    const float* x_row = x + static_cast<size_t>(mi) * static_cast<size_t>(in_dim);
    const uint16_t* w_row = w_bf16 + static_cast<size_t>(n) * static_cast<size_t>(in_dim);
    float acc = 0.0f;

    int32_t chunks256 = in_dim >> 8;
    if ((in_dim & 7) == 0) {
        for (int32_t c = 0; c < chunks256; ++c) {
            int32_t base = c << 8;
            uint4 w8 = reinterpret_cast<const uint4*>(w_row + base)[lane];
            const float* xp = x_row + base + (lane << 3);
            float4 x0 = *reinterpret_cast<const float4*>(xp);
            float4 x1 = *reinterpret_cast<const float4*>(xp + 4);
            acc += bf16_dot8(w8, x0, x1);
        }
        for (int32_t idx = (chunks256 << 8) + lane; idx < in_dim; idx += 32) {
            acc += bf16_u16_to_f32(w_row[idx]) * x_row[idx];
        }
    } else {
        for (int32_t idx = lane; idx < in_dim; idx += 32) {
            acc += bf16_u16_to_f32(w_row[idx]) * x_row[idx];
        }
    }
    acc = warp_sum_32(acc);
    if (lane == 0) y[static_cast<size_t>(mi) * static_cast<size_t>(out_dim) + static_cast<size_t>(n)] = acc;
}

// Fused 1-launch BF16 QKV decode GEMV (4 rows/block, 1 warp/row, ZERO __syncthreads()).
__global__ void bf16_qkv_matvec_4row_kernel(
    const uint16_t* __restrict__ w_qkv_bf16,
    const float* __restrict__ x,
    float* __restrict__ d_q,
    float* __restrict__ d_k,
    float* __restrict__ d_v,
    int32_t q_dim, int32_t kv_dim, int32_t in_dim
) {
    int32_t lane = static_cast<int32_t>(threadIdx.x);
    int32_t wid = static_cast<int32_t>(threadIdx.y);
    int32_t n = static_cast<int32_t>(blockIdx.x) * 4 + wid;
    int32_t total_out = q_dim + 2 * kv_dim;
    if (n >= total_out) return;

    const uint16_t* w_row = w_qkv_bf16 + static_cast<size_t>(n) * static_cast<size_t>(in_dim);
    float acc = 0.0f;
    int32_t chunks256 = in_dim >> 8;
    if ((in_dim & 7) == 0) {
        for (int32_t c = 0; c < chunks256; ++c) {
            int32_t base = c << 8;
            uint4 w8 = reinterpret_cast<const uint4*>(w_row + base)[lane];
            const float* xp = x + base + (lane << 3);
            float4 x0 = *reinterpret_cast<const float4*>(xp);
            float4 x1 = *reinterpret_cast<const float4*>(xp + 4);
            acc += bf16_dot8(w8, x0, x1);
        }
        for (int32_t idx = (chunks256 << 8) + lane; idx < in_dim; idx += 32) {
            acc += bf16_u16_to_f32(w_row[idx]) * x[idx];
        }
    } else {
        for (int32_t idx = lane; idx < in_dim; idx += 32) {
            acc += bf16_u16_to_f32(w_row[idx]) * x[idx];
        }
    }
    acc = warp_sum_32(acc);
    if (lane == 0) {
        if (n < q_dim) d_q[n] = acc;
        else if (n < q_dim + kv_dim) d_k[n - q_dim] = acc;
        else d_v[n - q_dim - kv_dim] = acc;
    }
}

// 4-row-per-block (1 warp/row, ZERO __syncthreads()) fused BF16 Gate+Up+SwiGLU.
__global__ void bf16_gate_up_swiglu_4row_kernel(
    const uint16_t* __restrict__ w_gate_bf16,
    const uint16_t* __restrict__ w_up_bf16,
    const float* __restrict__ x,
    float* __restrict__ swiglu_out,
    int32_t hidden_dim, int32_t in_dim
) {
    int32_t lane = static_cast<int32_t>(threadIdx.x);
    int32_t wid = static_cast<int32_t>(threadIdx.y);
    int32_t n = static_cast<int32_t>(blockIdx.x) * 4 + wid;
    if (n >= hidden_dim) return;

    const uint16_t* g_row = w_gate_bf16 + static_cast<size_t>(n) * static_cast<size_t>(in_dim);
    const uint16_t* u_row = w_up_bf16 + static_cast<size_t>(n) * static_cast<size_t>(in_dim);
    float g_acc = 0.0f, u_acc = 0.0f;
    int32_t chunks256 = in_dim >> 8;
    if ((in_dim & 7) == 0) {
        for (int32_t c = 0; c < chunks256; ++c) {
            int32_t base = c << 8;
            const float* xp = x + base + (lane << 3);
            float4 x0 = *reinterpret_cast<const float4*>(xp);
            float4 x1 = *reinterpret_cast<const float4*>(xp + 4);
            uint4 gw8 = reinterpret_cast<const uint4*>(g_row + base)[lane];
            uint4 uw8 = reinterpret_cast<const uint4*>(u_row + base)[lane];
            g_acc += bf16_dot8(gw8, x0, x1);
            u_acc += bf16_dot8(uw8, x0, x1);
        }
        for (int32_t idx = (chunks256 << 8) + lane; idx < in_dim; idx += 32) {
            float xv = x[idx];
            g_acc += bf16_u16_to_f32(g_row[idx]) * xv;
            u_acc += bf16_u16_to_f32(u_row[idx]) * xv;
        }
    } else {
        for (int32_t idx = lane; idx < in_dim; idx += 32) {
            float xv = x[idx];
            g_acc += bf16_u16_to_f32(g_row[idx]) * xv;
            u_acc += bf16_u16_to_f32(u_row[idx]) * xv;
        }
    }
    g_acc = warp_sum_32(g_acc);
    u_acc = warp_sum_32(u_acc);
    if (lane == 0) {
        float sig = 1.0f / (1.0f + expf(-g_acc));
        swiglu_out[n] = (g_acc * sig) * u_acc;
    }
}

// 128-bit uint4 BF16 tile loader for FlashAttention-2 SRAM staging (reads BF16 KV-cache directly).
template <int HD>
__device__ __forceinline__ void mma_load_tile_bf16(
    uint16_t* dst, const uint16_t* __restrict__ base, size_t stride, int r0, int seq
) {
    constexpr int LD = HD + MMA_PAD;
    constexpr int V8 = HD / 8;
    for (int idx = threadIdx.x; idx < MMA_TILE * V8; idx += MMA_THREADS) {
        int r = idx / V8, c = (idx % V8) * 8;
        int s = r0 + r;
        uint4 w;
        if (s < seq) {
            w = *reinterpret_cast<const uint4*>(base + static_cast<size_t>(s) * stride + c);
        } else {
            w.x = w.y = w.z = w.w = 0u;
        }
        *reinterpret_cast<uint4*>(dst + r * LD + c) = w;
    }
}

// Fused PTX mma.sync.aligned.m16n8k16 FlashAttention-2 prefill kernel reading native BF16 KV-cache
// with arbitrary pos_offset (prefix caching!) and writing directly to FP32 or BF16 output.
template <int HD>
__global__ void __launch_bounds__(MMA_THREADS) dense_flash_attn_mma_bf16_fwd_kernel(
    const float* __restrict__ q,
    const uint16_t* __restrict__ k_cache_bf16,
    const uint16_t* __restrict__ v_cache_bf16,
    float* __restrict__ out_f32,
    uint16_t* __restrict__ out_bf16,
    int seq_q, int seq_kv, int pos_offset,
    int n_heads, int n_kv_heads, float scale
) {
    constexpr int LD = HD + MMA_PAD, KC = HD / 16, ND = HD / 8;
    HSF_MMA_DYN_SMEM(mma_smem);
    uint16_t* Ks = reinterpret_cast<uint16_t*>(mma_smem);
    uint16_t* Vs = Ks + MMA_TILE * LD;

    const int ntiles = (seq_q + MMA_TILE - 1) / MMA_TILE;
    const int h = static_cast<int>(blockIdx.x) % n_heads;
    const int qt = ntiles - 1 - static_cast<int>(blockIdx.x) / n_heads; // heavy tiles first
    if (qt < 0) return;
    const int kvh = h / (n_heads / n_kv_heads);
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
    const size_t qstride = static_cast<size_t>(n_heads) * HD;
    const size_t kstride = static_cast<size_t>(n_kv_heads) * HD;
    const float* qbase = q + static_cast<size_t>(h) * HD;
    const uint16_t* kbase = k_cache_bf16 + static_cast<size_t>(kvh) * HD;
    const uint16_t* vbase = v_cache_bf16 + static_cast<size_t>(kvh) * HD;
    const int q0 = qt * MMA_TILE, wr = warp * 16;
    const int row0 = q0 + wr + g, row1 = row0 + 8;
    const int abs_q0 = pos_offset + q0;
    const int abs_row0 = pos_offset + row0, abs_row1 = pos_offset + row1;

    mma_load_tile<HD>(Ks, qbase, qstride, q0, seq_q);
    __syncthreads();
    uint32_t qf[KC][4];
    #pragma unroll
    for (int kc = 0; kc < KC; ++kc) mma_load_a<LD>(qf[kc], Ks, wr, kc, g, t);

    float o[ND][4];
    #pragma unroll
    for (int nd = 0; nd < ND; ++nd) o[nd][0] = o[nd][1] = o[nd][2] = o[nd][3] = 0.0f;
    float m0 = -INFINITY, m1 = -INFINITY, l0 = 0.0f, l1 = 0.0f;
    const float sl2 = scale * MMA_LOG2E;

    const int max_kv_tile = (abs_q0 + MMA_TILE < seq_kv) ? (abs_q0 + MMA_TILE) : seq_kv;
    const int max_kt = (max_kv_tile + MMA_TILE - 1) / MMA_TILE;

    for (int kt = 0; kt < max_kt; ++kt) {
        __syncthreads();
        mma_load_tile_bf16<HD>(Ks, kbase, kstride, kt * MMA_TILE, seq_kv);
        mma_load_tile_bf16<HD>(Vs, vbase, kstride, kt * MMA_TILE, seq_kv);
        __syncthreads();

        float s[8][4];
        #pragma unroll
        for (int nt = 0; nt < 8; ++nt) s[nt][0] = s[nt][1] = s[nt][2] = s[nt][3] = 0.0f;
        #pragma unroll
        for (int kc = 0; kc < KC; ++kc) {
            #pragma unroll
            for (int nt = 0; nt < 8; ++nt) {
                const uint16_t* kp = Ks + (nt * 8 + g) * LD + kc * 16 + 2 * t;
                mma_bf16_16816(s[nt], qf[kc], mma_ld32(kp), mma_ld32(kp + 8));
            }
        }

        const bool mask_tile = ((kt + 1) * MMA_TILE > abs_q0) || ((kt + 1) * MMA_TILE > seq_kv);
        float mx0 = m0, mx1 = m1;
        #pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            #pragma unroll
            for (int e = 0; e < 4; ++e) {
                float x = s[nt][e] * sl2;
                if (mask_tile) {
                    const int key = kt * MMA_TILE + nt * 8 + 2 * t + (e & 1);
                    const int qabs = (e >= 2) ? abs_row1 : abs_row0;
                    if (key > qabs || key >= seq_kv) {
                        x = -INFINITY;
                    }
                }
                s[nt][e] = x;
            }
            mx0 = fmaxf(mx0, fmaxf(s[nt][0], s[nt][1]));
            mx1 = fmaxf(mx1, fmaxf(s[nt][2], s[nt][3]));
        }
        mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, 1));
        mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, 2));
        mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, 1));
        mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, 2));
        const bool fin0 = (mx0 > -INFINITY), fin1 = (mx1 > -INFINITY);
        const float c0 = fin0 ? exp2f(m0 - mx0) : 1.0f;
        const float c1 = fin1 ? exp2f(m1 - mx1) : 1.0f;
        m0 = mx0;
        m1 = mx1;
        float rs0 = 0.0f, rs1 = 0.0f;
        #pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            s[nt][0] = fin0 ? exp2f(s[nt][0] - mx0) : 0.0f;
            s[nt][1] = fin0 ? exp2f(s[nt][1] - mx0) : 0.0f;
            s[nt][2] = fin1 ? exp2f(s[nt][2] - mx1) : 0.0f;
            s[nt][3] = fin1 ? exp2f(s[nt][3] - mx1) : 0.0f;
            rs0 += s[nt][0] + s[nt][1];
            rs1 += s[nt][2] + s[nt][3];
        }
        l0 = l0 * c0 + rs0;
        l1 = l1 * c1 + rs1;
        #pragma unroll
        for (int nd = 0; nd < ND; ++nd) {
            o[nd][0] *= c0; o[nd][1] *= c0;
            o[nd][2] *= c1; o[nd][3] *= c1;
        }
        #pragma unroll
        for (int kc2 = 0; kc2 < 4; ++kc2) {
            uint32_t pa[4];
            mma_acc_to_a(pa, s[2 * kc2], s[2 * kc2 + 1]);
            const uint16_t* vp = Vs + (kc2 * 16 + 2 * t) * LD + g;
            #pragma unroll
            for (int nd = 0; nd < ND; ++nd) {
                mma_bf16_16816(o[nd], pa, mma_ld_pair(vp + nd * 8, LD), mma_ld_pair(vp + 8 * LD + nd * 8, LD));
            }
        }
    }

    l0 += __shfl_xor_sync(0xffffffffu, l0, 1);
    l0 += __shfl_xor_sync(0xffffffffu, l0, 2);
    l1 += __shfl_xor_sync(0xffffffffu, l1, 1);
    l1 += __shfl_xor_sync(0xffffffffu, l1, 2);
    const float inv0 = (l0 > 0.0f) ? (1.0f / l0) : 0.0f;
    const float inv1 = (l1 > 0.0f) ? (1.0f / l1) : 0.0f;
    if (row0 < seq_q) {
        size_t base_off = (static_cast<size_t>(row0) * n_heads + h) * HD + 2 * t;
        if (out_f32) {
            float* op = out_f32 + base_off;
            #pragma unroll
            for (int nd = 0; nd < ND; ++nd) {
                float2 w; w.x = o[nd][0] * inv0; w.y = o[nd][1] * inv0;
                *reinterpret_cast<float2*>(op + nd * 8) = w;
            }
        }
        if (out_bf16) {
            uint16_t* op = out_bf16 + base_off;
            #pragma unroll
            for (int nd = 0; nd < ND; ++nd) {
                *reinterpret_cast<uint32_t*>(op + nd * 8) = mma_pack(o[nd][0] * inv0, o[nd][1] * inv0);
            }
        }
    }
    if (row1 < seq_q) {
        size_t base_off = (static_cast<size_t>(row1) * n_heads + h) * HD + 2 * t;
        if (out_f32) {
            float* op = out_f32 + base_off;
            #pragma unroll
            for (int nd = 0; nd < ND; ++nd) {
                float2 w; w.x = o[nd][2] * inv1; w.y = o[nd][3] * inv1;
                *reinterpret_cast<float2*>(op + nd * 8) = w;
            }
        }
        if (out_bf16) {
            uint16_t* op = out_bf16 + base_off;
            #pragma unroll
            for (int nd = 0; nd < ND; ++nd) {
                *reinterpret_cast<uint32_t*>(op + nd * 8) = mma_pack(o[nd][2] * inv1, o[nd][3] * inv1);
            }
        }
    }
}

template <int HD>
inline void dense_flash_attn_mma_set_smem_attr() {
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) return;
    static bool done[64] = {false};
    if (done[dev]) return;
    done[dev] = true;
    cudaFuncSetAttribute(
        dense_flash_attn_mma_bf16_fwd_kernel<HD>,
        cudaFuncAttributeMaxDynamicSharedMemorySize,
        static_cast<int>(attn_mma_fwd_smem<HD>())
    );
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
    float* d_rope_inv_freq = nullptr;
    float attn_scale_override = 0.0f;

    cudaStream_t stream = nullptr;
    cublasHandle_t cublas = nullptr;
    std::vector<GpuDenseLayer> layers;
    float* d_final_norm = nullptr;
    GpuDenseWeight lm_head;

    // CUDA Graph decode state (invalidated whenever any layer's KV-cache reallocates)
    int32_t* d_pos = nullptr;
    int32_t* d_cur_tok = nullptr;
    int32_t* d_next_tok = nullptr;
    float* d_argmax_vals = nullptr;
    int32_t* d_argmax_idxs = nullptr;
    uint16_t* d_tok_embd_bf16 = nullptr;
    float embed_scale = 1.0f;
    cudaGraphExec_t decode_graph_exec = nullptr;
    bool decode_graph_valid = false;
    cudaGraphExec_t decode_greedy_graph_exec = nullptr;
    bool decode_greedy_graph_valid = false;
    cudaGraphExec_t decode_greedy_pen_graph_exec = nullptr;
    bool decode_greedy_pen_graph_valid = false;
    int32_t* d_out_ring = nullptr;
    int32_t* d_pen_ring = nullptr;
    int32_t* d_pen_len = nullptr;
    int32_t* d_pen_head = nullptr;
    float* d_pen_val = nullptr;
    bool use_fp8_kv = false;
    static constexpr int32_t MAX_MULTI_STEPS = 16;
    static constexpr int32_t PEN_RING_CAP = 256;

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
    uint16_t* d_qkv_bf16 = nullptr;
    uint16_t* d_gate_up_bf16 = nullptr;
    uint16_t* d_proj_out_bf16 = nullptr;

    // cuBLAS 32 MB workspace for Hopper WGMMA ping-pong/split-K algorithms + Q8_1 __dp4a scratch
    void* d_cublas_ws = nullptr;
    int8_t* d_x_q8 = nullptr;
    float2* d_x_ds = nullptr;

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
    static constexpr int32_t DECODE_SPLITS = 32;
    static constexpr int32_t MAX_VERIFY_K = 16;
    float* d_logits_batch = nullptr;

    void invalidate_decode_graph() {
        if (decode_graph_exec) {
            cudaGraphExecDestroy(decode_graph_exec);
            decode_graph_exec = nullptr;
        }
        decode_graph_valid = false;
        if (decode_greedy_graph_exec) {
            cudaGraphExecDestroy(decode_greedy_graph_exec);
            decode_greedy_graph_exec = nullptr;
        }
        decode_greedy_graph_valid = false;
        if (decode_greedy_pen_graph_exec) {
            cudaGraphExecDestroy(decode_greedy_pen_graph_exec);
            decode_greedy_pen_graph_exec = nullptr;
        }
        decode_greedy_pen_graph_valid = false;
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
            if (l.d_w_qkv_bf16) {
                cudaFree(l.d_w_qkv_bf16);
                l.d_w_qkv_bf16 = nullptr;
                l.wq.d_ptr = l.wk.d_ptr = l.wv.d_ptr = nullptr;
            } else {
                free_w(l.wq); free_w(l.wk); free_w(l.wv);
            }
            free_w(l.wo);
            if (l.d_w_gate_up_bf16) {
                cudaFree(l.d_w_gate_up_bf16);
                l.d_w_gate_up_bf16 = nullptr;
                l.w_gate.d_ptr = l.w_up.d_ptr = nullptr;
            } else {
                free_w(l.w_gate); free_w(l.w_up);
            }
            free_w(l.w_down);
            if (l.d_k_cache) cudaFree(l.d_k_cache);
            if (l.d_v_cache) cudaFree(l.d_v_cache);
            if (l.d_k_cache_fp8) cudaFree(l.d_k_cache_fp8);
            if (l.d_v_cache_fp8) cudaFree(l.d_v_cache_fp8);
            if (l.d_k_scale) cudaFree(l.d_k_scale);
            if (l.d_v_scale) cudaFree(l.d_v_scale);
        }
        if (d_final_norm) cudaFree(d_final_norm);
        if (d_rope_inv_freq) cudaFree(d_rope_inv_freq);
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
        if (d_cur_tok) cudaFree(d_cur_tok);
        if (d_next_tok) cudaFree(d_next_tok);
        if (d_out_ring) cudaFree(d_out_ring);
        if (d_pen_ring) cudaFree(d_pen_ring);
        if (d_pen_len) cudaFree(d_pen_len);
        if (d_pen_head) cudaFree(d_pen_head);
        if (d_pen_val) cudaFree(d_pen_val);
        if (d_argmax_vals) cudaFree(d_argmax_vals);
        if (d_argmax_idxs) cudaFree(d_argmax_idxs);
        if (d_tok_embd_bf16) cudaFree(d_tok_embd_bf16);
        if (d_x_q8) cudaFree(d_x_q8);
        if (d_x_ds) cudaFree(d_x_ds);
        if (d_cublas_ws) cudaFree(d_cublas_ws);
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
        uint16_t** bptrs[] = { &d_qh_bf16, &d_kt_bf16, &d_vt_bf16, &d_p_bf16, &d_qkv_bf16, &d_gate_up_bf16, &d_proj_out_bf16 };
        for (auto* p : bptrs) {
            if (*p) { cudaFree(*p); *p = nullptr; }
        }
        max_chunk = 0;
    }

    bool ensure_scratch(int32_t seq_q) {
        if (!d_pos) {
            if (cudaMalloc(&d_pos, sizeof(int32_t)) != cudaSuccess ||
                cudaMalloc(&d_cur_tok, sizeof(int32_t)) != cudaSuccess ||
                cudaMalloc(&d_next_tok, sizeof(int32_t)) != cudaSuccess ||
                cudaMalloc(&d_out_ring, MAX_MULTI_STEPS * sizeof(int32_t)) != cudaSuccess ||
                cudaMalloc(&d_pen_ring, PEN_RING_CAP * sizeof(int32_t)) != cudaSuccess ||
                cudaMalloc(&d_pen_len, sizeof(int32_t)) != cudaSuccess ||
                cudaMalloc(&d_pen_head, sizeof(int32_t)) != cudaSuccess ||
                cudaMalloc(&d_pen_val, sizeof(float)) != cudaSuccess ||
                cudaMalloc(&d_argmax_vals, ARGMAX_BLOCKS * sizeof(float)) != cudaSuccess ||
                cudaMalloc(&d_argmax_idxs, ARGMAX_BLOCKS * sizeof(int32_t)) != cudaSuccess) return false;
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
        if (!d_x_q8) {
            size_t max_d = static_cast<size_t>(std::max(dim, std::max(hidden_dim, n_heads * head_dim)));
            size_t q8_n = static_cast<size_t>(MAX_VERIFY_K) * max_d;
            size_t ds_n = static_cast<size_t>(MAX_VERIFY_K) * ((max_d + 31ULL) / 32ULL);
            if (cudaMalloc(&d_x_q8, q8_n * sizeof(int8_t)) != cudaSuccess ||
                cudaMalloc(&d_x_ds, ds_n * sizeof(float2)) != cudaSuccess) return false;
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
            !alloc_b(d_qkv_bf16, static_cast<size_t>(cap) * (q_dim + 2 * kv_dim)) ||
            !alloc_b(d_gate_up_bf16, static_cast<size_t>(cap) * (2 * static_cast<size_t>(hidden_dim))) ||
            !alloc_b(d_proj_out_bf16, static_cast<size_t>(cap) * dim) ||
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
        if (use_fp8_kv) {
            size_t bytes = static_cast<size_t>(new_cap) * kv_dim * sizeof(uint8_t);
            size_t s_bytes = static_cast<size_t>(new_cap) * static_cast<size_t>(n_kv_heads) * sizeof(float);
            uint8_t* new_k = nullptr; uint8_t* new_v = nullptr;
            float* new_ks = nullptr; float* new_vs = nullptr;
            if (cudaMalloc(&new_k, bytes) != cudaSuccess || cudaMalloc(&new_v, bytes) != cudaSuccess ||
                cudaMalloc(&new_ks, s_bytes) != cudaSuccess || cudaMalloc(&new_vs, s_bytes) != cudaSuccess) {
                if (new_k) cudaFree(new_k); if (new_v) cudaFree(new_v);
                if (new_ks) cudaFree(new_ks); if (new_vs) cudaFree(new_vs);
                return false;
            }
            if (l.kv_cap_tokens > 0 && l.d_k_cache_fp8 && l.d_v_cache_fp8) {
                size_t old_b = static_cast<size_t>(l.kv_cap_tokens) * kv_dim * sizeof(uint8_t);
                size_t old_sb = static_cast<size_t>(l.kv_cap_tokens) * static_cast<size_t>(n_kv_heads) * sizeof(float);
                cudaMemcpyAsync(new_k, l.d_k_cache_fp8, old_b, cudaMemcpyDeviceToDevice, stream);
                cudaMemcpyAsync(new_v, l.d_v_cache_fp8, old_b, cudaMemcpyDeviceToDevice, stream);
                cudaMemcpyAsync(new_ks, l.d_k_scale, old_sb, cudaMemcpyDeviceToDevice, stream);
                cudaMemcpyAsync(new_vs, l.d_v_scale, old_sb, cudaMemcpyDeviceToDevice, stream);
                cudaStreamSynchronize(stream);
            }
            if (l.d_k_cache_fp8) cudaFree(l.d_k_cache_fp8);
            if (l.d_v_cache_fp8) cudaFree(l.d_v_cache_fp8);
            if (l.d_k_scale) cudaFree(l.d_k_scale);
            if (l.d_v_scale) cudaFree(l.d_v_scale);
            l.d_k_cache_fp8 = new_k; l.d_v_cache_fp8 = new_v;
            l.d_k_scale = new_ks; l.d_v_scale = new_vs;
            l.kv_cap_tokens = new_cap;
            return true;
        }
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
            size_t total_sb = static_cast<size_t>(out_dim) * static_cast<size_t>(in_dim / 256);
            size_t raw_bytes = total_sb * 144ULL;
            size_t repacked_bytes = total_sb * 160ULL;
            uint8_t* d_raw = nullptr;
            if (cudaMalloc(&d_raw, raw_bytes) != cudaSuccess) return false;
            if (cudaMemcpy(d_raw, src, raw_bytes, cudaMemcpyHostToDevice) != cudaSuccess) {
                cudaFree(d_raw);
                return false;
            }
            if (cudaMalloc(&w.d_ptr, repacked_bytes) != cudaSuccess) {
                cudaFree(d_raw);
                w.d_ptr = nullptr;
                return false;
            }
            size_t grid = (total_sb + 255ULL) / 256ULL;
            q4k_repack_144_to_160_kernel<<<static_cast<unsigned int>(grid), 256>>>(
                d_raw, static_cast<uint8_t*>(w.d_ptr), total_sb
            );
            cudaDeviceSynchronize();
            cudaFree(d_raw);
            return true;
        } else if (kind == DENSE_W_Q6K) {
            if ((in_dim % 256) != 0) return false;
            size_t total_sb = static_cast<size_t>(out_dim) * static_cast<size_t>(in_dim / 256);
            size_t raw_bytes = total_sb * 210ULL;
            size_t repacked_bytes = total_sb * 288ULL;
            uint8_t* d_raw = nullptr;
            if (cudaMalloc(&d_raw, raw_bytes) != cudaSuccess) return false;
            if (cudaMemcpy(d_raw, src, raw_bytes, cudaMemcpyHostToDevice) != cudaSuccess) {
                cudaFree(d_raw);
                return false;
            }
            if (cudaMalloc(&w.d_ptr, repacked_bytes) != cudaSuccess) {
                cudaFree(d_raw);
                w.d_ptr = nullptr;
                return false;
            }
            size_t grid = (total_sb + 255ULL) / 256ULL;
            q6k_repack_210_to_288_kernel<<<static_cast<unsigned int>(grid), 256>>>(
                d_raw, static_cast<uint8_t*>(w.d_ptr), total_sb
            );
            cudaDeviceSynchronize();
            cudaFree(d_raw);
            return true;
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

    // Prefill linear taking pre-converted BF16 activations (zero dense_f32_to_bf16_kernel launch!).
    bool linear_gpu_bf16_in(const GpuDenseWeight& w, const uint16_t* d_in_bf16, float* d_out, int32_t m) {
        const float alpha = 1.0f;
        const float beta = 0.0f;
        if (w.kind == DENSE_W_BF16) {
            cublasGemmEx(
                cublas, CUBLAS_OP_T, CUBLAS_OP_N,
                w.out_dim, m, w.in_dim,
                &alpha,
                w.d_ptr, CUDA_R_16BF, w.in_dim,
                d_in_bf16, CUDA_R_16BF, w.in_dim,
                &beta,
                d_out, CUDA_R_32F, w.out_dim,
                CUBLAS_COMPUTE_32F,
                CUBLAS_GEMM_DEFAULT_TENSOR_OP
            );
            return true;
        }
        if (w.kind == DENSE_W_Q8_0) {
            int32_t blocks_per_row = w.in_dim / 32;
            int32_t chunks_per_row = (blocks_per_row + 7) >> 3;
            const int8_t* d_q = static_cast<const int8_t*>(w.d_ptr);
            const float* d_s = reinterpret_cast<const float*>(
                static_cast<const uint8_t*>(w.d_ptr) + static_cast<size_t>(w.out_dim) * static_cast<size_t>(w.in_dim)
            );
            if (!ensure_bf16_buffers(w.out_dim, w.in_dim, m)) return false;
            for (int32_t n0 = 0; n0 < w.out_dim; n0 += TILE_N) {
                int32_t tn = std::min(TILE_N, w.out_dim - n0);
                q8_0_dequant_rows_bf16_fast_kernel<<<tn * chunks_per_row, 32, 0, stream>>>(
                    d_q, d_s, d_w_tile_bf16, n0, tn, w.in_dim, blocks_per_row
                );
                cublasGemmEx(
                    cublas, CUBLAS_OP_T, CUBLAS_OP_N,
                    tn, m, w.in_dim,
                    &alpha,
                    d_w_tile_bf16, CUDA_R_16BF, w.in_dim,
                    d_in_bf16, CUDA_R_16BF, w.in_dim,
                    &beta,
                    d_out + n0, CUDA_R_32F, w.out_dim,
                    CUBLAS_COMPUTE_32F,
                    CUBLAS_GEMM_DEFAULT_TENSOR_OP
                );
            }
            return true;
        }
        if (w.kind == DENSE_W_Q4K || w.kind == DENSE_W_Q6K) {
            int32_t blocks_per_row = w.in_dim / 256;
            const uint8_t* d_blocks = static_cast<const uint8_t*>(w.d_ptr);
            if (!ensure_bf16_buffers(w.out_dim, w.in_dim, m)) return false;
            for (int32_t n0 = 0; n0 < w.out_dim; n0 += TILE_N) {
                int32_t tn = std::min(TILE_N, w.out_dim - n0);
                int32_t total_sb = tn * blocks_per_row;
                if (w.kind == DENSE_W_Q4K) {
                    q4k_repacked_dequant_rows_bf16_kernel<<<total_sb, 32, 0, stream>>>(
                        d_blocks, d_w_tile_bf16, n0, tn, blocks_per_row
                    );
                } else {
                    q6k_repacked_dequant_rows_bf16_kernel<<<total_sb, 32, 0, stream>>>(
                        d_blocks, d_w_tile_bf16, n0, tn, blocks_per_row
                    );
                }
                cublasGemmEx(
                    cublas, CUBLAS_OP_T, CUBLAS_OP_N,
                    tn, m, w.in_dim,
                    &alpha,
                    d_w_tile_bf16, CUDA_R_16BF, w.in_dim,
                    d_in_bf16, CUDA_R_16BF, w.in_dim,
                    &beta,
                    d_out + n0, CUDA_R_32F, w.out_dim,
                    CUBLAS_COMPUTE_32F,
                    CUBLAS_GEMM_DEFAULT_TENSOR_OP
                );
            }
            return true;
        }
        return false;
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
        if (m < 8) {
            if (w.kind == DENSE_W_BF16) {
                dim3 grid((w.out_dim + 7) / 8, m);
                dim3 block(32, 8);
                bf16_matvec_8row_smem_kernel<<<grid, block, 0, stream>>>(
                    static_cast<const uint16_t*>(w.d_ptr), d_in, d_out, m, w.out_dim, w.in_dim
                );
            } else if (w.kind == DENSE_W_Q8_0) {
                int32_t blocks_per_row = w.in_dim / 32;
                dense_quantize_q8_1_kernel<<<m * blocks_per_row, 32, 0, stream>>>(
                    d_in, d_x_q8, d_x_ds, m, w.in_dim
                );
                const int8_t* d_q = static_cast<const int8_t*>(w.d_ptr);
                const float* d_s = reinterpret_cast<const float*>(
                    static_cast<const uint8_t*>(w.d_ptr) + static_cast<size_t>(w.out_dim) * static_cast<size_t>(w.in_dim)
                );
                dim3 grid((w.out_dim + 7) / 8, m);
                dim3 block(32, 8);
                q8_0_dp4a_matvec_8row_smem_kernel<<<grid, block, 0, stream>>>(
                    d_q, d_s, d_x_q8, d_x_ds, d_out, m, w.out_dim, w.in_dim, blocks_per_row
                );
            } else if (w.kind == DENSE_W_Q4K) {
                int32_t q8_blocks = w.in_dim / 32;
                dense_quantize_q8_1_kernel<<<m * q8_blocks, 32, 0, stream>>>(
                    d_in, d_x_q8, d_x_ds, m, w.in_dim
                );
                dim3 grid((w.out_dim + 7) / 8, m);
                dim3 block(32, 8);
                q4k_repacked_dp4a_matvec_8row_smem_kernel<<<grid, block, 0, stream>>>(
                    static_cast<const uint8_t*>(w.d_ptr), d_x_q8, d_x_ds, d_out, m, w.out_dim, w.in_dim, w.in_dim / 256
                );
            } else {
                int32_t q8_blocks = w.in_dim / 32;
                dense_quantize_q8_1_kernel<<<m * q8_blocks, 32, 0, stream>>>(
                    d_in, d_x_q8, d_x_ds, m, w.in_dim
                );
                dim3 grid((w.out_dim + 7) / 8, m);
                dim3 block(32, 8);
                q6k_repacked_dp4a_matvec_8row_smem_kernel<<<grid, block, 0, stream>>>(
                    static_cast<const uint8_t*>(w.d_ptr), d_x_q8, d_x_ds, d_out, m, w.out_dim, w.in_dim, w.in_dim / 256
                );
            }
            return true;
        }
        if (!ensure_act_bf16_buffer(w.in_dim, m)) return false;
        int n_act = m * w.in_dim;
        dense_f32_to_bf16_kernel<<<(n_act + 255) / 256, 256, 0, stream>>>(d_in, d_act_bf16, n_act);
        return linear_gpu_bf16_in(w, d_act_bf16, d_out, m);
    }

    // Emit the complete single-token decode pass onto `stream` (used both eagerly and inside CUDA Graph capture).
    bool emit_decode_pass() {
        int32_t q_dim = n_heads * head_dim;
        int32_t kv_dim = n_kv_heads * head_dim;
        float scale = (attn_scale_override > 0.0f) ? attn_scale_override : (1.0f / sqrtf(static_cast<float>(head_dim)));
        int32_t x_blocks = (dim + 255) / 256;
        int32_t ffn_blocks = (hidden_dim + 255) / 256;
        int32_t kv_blocks = (kv_dim + 255) / 256;
        int32_t rope_pairs = (n_heads + n_kv_heads) * (head_dim / 2);
        int32_t rope_blocks = (rope_pairs + 255) / 256;
        dim3 split_grid(n_heads, DECODE_SPLITS);

        for (int32_t li = 0; li < n_layers; ++li) {
            auto& l = layers[static_cast<size_t>(li)];
            if (li == 0) {
                rmsnorm_fwd_kernel<<<1, 256, 0, stream>>>(d_x, l.d_attn_norm, d_norm, nullptr, 1, dim, rms_eps);
            } else {
                dense_residual_rmsnorm_f32_kernel<<<1, 256, 0, stream>>>(d_x, d_proj_out, l.d_attn_norm, d_norm, 1, dim, rms_eps);
            }
            if (l.d_w_qkv_bf16) {
                dim3 qkv_grid((q_dim + 2 * kv_dim + 7) / 8, 1);
                dim3 qkv_block(32, 8);
                bf16_qkv_matvec_8row_smem_kernel<<<qkv_grid, qkv_block, 0, stream>>>(
                    l.d_w_qkv_bf16, d_norm, d_q, d_k, d_v, q_dim, kv_dim, dim
                );
            } else if ((l.wq.kind == DENSE_W_Q4K || l.wq.kind == DENSE_W_Q8_0) &&
                       (l.wk.kind == DENSE_W_Q4K || l.wk.kind == DENSE_W_Q8_0) &&
                       (l.wv.kind == DENSE_W_Q4K || l.wv.kind == DENSE_W_Q8_0)) {
                dense_quantize_q8_1_kernel<<<dim / 32, 32, 0, stream>>>(d_norm, d_x_q8, d_x_ds, 1, dim);
                auto run_q = [&](const GpuDenseWeight& w, float* out) {
                    dim3 g((w.out_dim + 7) / 8, 1);
                    dim3 b(32, 8);
                    if (w.kind == DENSE_W_Q4K) {
                        q4k_repacked_dp4a_matvec_8row_smem_kernel<<<g, b, 0, stream>>>(
                            static_cast<const uint8_t*>(w.d_ptr), d_x_q8, d_x_ds, out, 1, w.out_dim, w.in_dim, w.in_dim / 256
                        );
                    } else {
                        const int8_t* dq = static_cast<const int8_t*>(w.d_ptr);
                        const float* ds = reinterpret_cast<const float*>(
                            static_cast<const uint8_t*>(w.d_ptr) + static_cast<size_t>(w.out_dim) * static_cast<size_t>(w.in_dim)
                        );
                        q8_0_dp4a_matvec_8row_smem_kernel<<<g, b, 0, stream>>>(
                            dq, ds, d_x_q8, d_x_ds, out, 1, w.out_dim, w.in_dim, w.in_dim / 32
                        );
                    }
                };
                run_q(l.wq, d_q);
                run_q(l.wk, d_k);
                run_q(l.wv, d_v);
            } else {
                if (!linear_gpu(l.wq, d_norm, d_q, 1)) return false;
                if (!linear_gpu(l.wk, d_norm, d_k, 1)) return false;
                if (!linear_gpu(l.wv, d_norm, d_v, 1)) return false;
            }

            if (use_fp8_kv) {
                dense_qkv_post_rope_kv_fp8_kernel<<<n_heads + 2 * n_kv_heads, 32, 0, stream>>>(
                    nullptr, d_q, d_k, d_v,
                    l.d_bq, l.d_bk, l.d_bv,
                    l.d_q_norm, l.d_k_norm,
                    l.d_k_cache_fp8, l.d_k_scale,
                    l.d_v_cache_fp8, l.d_v_scale,
                    1, 0, d_pos,
                    n_heads, n_kv_heads, head_dim, rms_eps, rope_theta, d_rope_inv_freq
                );
                int32_t group_size = n_heads / n_kv_heads;
                dim3 g_grid(n_kv_heads, DECODE_SPLITS);
                dim3 g_block(32, group_size);
                causal_gqa_decode_splitk_grouped_fp8_indirect_kernel<<<g_grid, g_block, 0, stream>>>(
                    d_q, l.d_k_cache_fp8, l.d_k_scale, l.d_v_cache_fp8, l.d_v_scale, d_pos,
                    d_so, d_sm, d_sl, n_heads, n_kv_heads, head_dim, DECODE_SPLITS, scale
                );
            } else {
                if (head_dim <= 256 && (head_dim & 1) == 0) {
                    dense_qkv_post_rope_kv_bf16_kernel<<<n_heads + 2 * n_kv_heads, 32, 0, stream>>>(
                        nullptr, d_q, d_k, d_v,
                        l.d_bq, l.d_bk, l.d_bv,
                        l.d_q_norm, l.d_k_norm,
                        l.d_k_cache, l.d_v_cache,
                        1, 0, d_pos,
                        n_heads, n_kv_heads, head_dim, rms_eps, rope_theta, d_rope_inv_freq
                    );
                } else {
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
                        d_q, d_k, d_pos, n_heads, n_kv_heads, head_dim, rope_theta, d_rope_inv_freq
                    );
                    dense_copy_kv_append_bf16_indirect_kernel<<<kv_blocks, 256, 0, stream>>>(l.d_k_cache, d_k, d_pos, kv_dim);
                    dense_copy_kv_append_bf16_indirect_kernel<<<kv_blocks, 256, 0, stream>>>(l.d_v_cache, d_v, d_pos, kv_dim);
                }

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
            }
            causal_gqa_decode_reduce_kernel<<<n_heads, 32, 0, stream>>>(
                d_so, d_sm, d_sl, d_attn_out, n_heads, head_dim, DECODE_SPLITS
            );

            if (!linear_gpu(l.wo, d_attn_out, d_proj_out, 1)) return false;
            dense_residual_rmsnorm_f32_kernel<<<1, 256, 0, stream>>>(d_x, d_proj_out, l.d_ffn_norm, d_norm, 1, dim, rms_eps);

            if (l.w_gate.kind == DENSE_W_Q4K && l.w_up.kind == DENSE_W_Q4K) {
                dense_quantize_q8_1_kernel<<<dim / 32, 32, 0, stream>>>(d_norm, d_x_q8, d_x_ds, 1, dim);
                dim3 mlp_grid((hidden_dim + 7) / 8, 1);
                dim3 mlp_block(32, 8);
                q4k_repacked_dp4a_gate_up_swiglu_8row_smem_kernel<<<mlp_grid, mlp_block, 0, stream>>>(
                    static_cast<const uint8_t*>(l.w_gate.d_ptr),
                    static_cast<const uint8_t*>(l.w_up.d_ptr),
                    d_x_q8, d_x_ds, d_swiglu, hidden_dim, dim, dim / 256
                );
            } else if (l.w_gate.kind == DENSE_W_Q6K && l.w_up.kind == DENSE_W_Q6K) {
                dense_quantize_q8_1_kernel<<<dim / 32, 32, 0, stream>>>(d_norm, d_x_q8, d_x_ds, 1, dim);
                dim3 mlp_grid((hidden_dim + 7) / 8, 1);
                dim3 mlp_block(32, 8);
                q6k_repacked_dp4a_gate_up_swiglu_8row_smem_kernel<<<mlp_grid, mlp_block, 0, stream>>>(
                    static_cast<const uint8_t*>(l.w_gate.d_ptr),
                    static_cast<const uint8_t*>(l.w_up.d_ptr),
                    d_x_q8, d_x_ds, d_swiglu, hidden_dim, dim, dim / 256
                );
            } else if (l.w_gate.kind == DENSE_W_Q8_0 && l.w_up.kind == DENSE_W_Q8_0) {
                dense_quantize_q8_1_kernel<<<dim / 32, 32, 0, stream>>>(d_norm, d_x_q8, d_x_ds, 1, dim);
                dim3 mlp_grid((hidden_dim + 7) / 8, 1);
                dim3 mlp_block(32, 8);
                size_t q_bytes = static_cast<size_t>(hidden_dim) * static_cast<size_t>(dim);
                const int8_t* gq = static_cast<const int8_t*>(l.w_gate.d_ptr);
                const float* gs = reinterpret_cast<const float*>(static_cast<const uint8_t*>(l.w_gate.d_ptr) + q_bytes);
                const int8_t* uq = static_cast<const int8_t*>(l.w_up.d_ptr);
                const float* us = reinterpret_cast<const float*>(static_cast<const uint8_t*>(l.w_up.d_ptr) + q_bytes);
                q8_0_dp4a_gate_up_swiglu_8row_smem_kernel<<<mlp_grid, mlp_block, 0, stream>>>(
                    gq, gs, uq, us, d_x_q8, d_x_ds, d_swiglu, hidden_dim, dim, dim / 32
                );
            } else if (l.w_gate.kind == DENSE_W_BF16 && l.w_up.kind == DENSE_W_BF16) {
                dim3 mlp_grid((hidden_dim + 7) / 8, 1);
                dim3 mlp_block(32, 8);
                bf16_gate_up_swiglu_8row_smem_kernel<<<mlp_grid, mlp_block, 0, stream>>>(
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
        }

        if (n_layers > 0) {
            dense_residual_rmsnorm_f32_kernel<<<1, 256, 0, stream>>>(d_x, d_proj_out, d_final_norm, d_norm, 1, dim, rms_eps);
        } else {
            rmsnorm_fwd_kernel<<<1, 256, 0, stream>>>(d_x, d_final_norm, d_norm, nullptr, 1, dim, rms_eps);
        }
        if (!linear_gpu(lm_head, d_norm, d_logits, 1)) return false;
        return true;
    }

    // Returns true if output was written directly into `d_act_bf16` (saving a dense_f32_to_bf16_kernel launch).
    bool attention_prefill_gpu(const GpuDenseLayer& l, int32_t seq_q, int32_t pos_offset, int32_t seq_kv, bool want_bf16_out) {
        float scale = (attn_scale_override > 0.0f) ? attn_scale_override : (1.0f / sqrtf(static_cast<float>(head_dim)));
        if (use_fp8_kv) {
            if (seq_q >= 16) {
                uint16_t* out_bf16 = nullptr;
                float* out_f32 = d_attn_out;
                if (want_bf16_out && ensure_act_bf16_buffer(n_heads * head_dim, seq_q)) {
                    out_bf16 = d_act_bf16;
                    out_f32 = nullptr;
                }
                const int ntiles = (seq_q + MMA_TILE - 1) / MMA_TILE;
                if (head_dim == 64) {
                    dense_flash_attn_mma_fp8_set_smem_attr<64>();
                    dense_flash_attn_mma_fp8_fwd_kernel<64><<<n_heads * ntiles, MMA_THREADS, attn_mma_fwd_smem<64>(), stream>>>(
                        d_q, l.d_k_cache_fp8, l.d_k_scale, l.d_v_cache_fp8, l.d_v_scale,
                        out_f32, out_bf16, seq_q, seq_kv, pos_offset, n_heads, n_kv_heads, scale
                    );
                } else {
                    dense_flash_attn_mma_fp8_set_smem_attr<128>();
                    dense_flash_attn_mma_fp8_fwd_kernel<128><<<n_heads * ntiles, MMA_THREADS, attn_mma_fwd_smem<128>(), stream>>>(
                        d_q, l.d_k_cache_fp8, l.d_k_scale, l.d_v_cache_fp8, l.d_v_scale,
                        out_f32, out_bf16, seq_q, seq_kv, pos_offset, n_heads, n_kv_heads, scale
                    );
                }
                return (out_bf16 != nullptr);
            }
            int total_qh = seq_q * n_heads;
            causal_gqa_fp8_small_kernel<<<total_qh, 32, 0, stream>>>(
                d_q, l.d_k_cache_fp8, l.d_k_scale, l.d_v_cache_fp8, l.d_v_scale,
                d_attn_out, seq_q, seq_kv, n_heads, n_kv_heads, head_dim, pos_offset, scale
            );
            return false;
        }
        // Fused PTX mma.sync FlashAttention-2 SRAM kernel (sm_80+, head_dim 64 or 128)
        if (seq_q >= 16 && (n_heads % n_kv_heads) == 0 && attn_mma_supported(head_dim)) {
            uint16_t* out_bf16 = nullptr;
            float* out_f32 = d_attn_out;
            if (want_bf16_out && ensure_act_bf16_buffer(n_heads * head_dim, seq_q)) {
                out_bf16 = d_act_bf16;
                out_f32 = nullptr;
            }
            const int ntiles = (seq_q + MMA_TILE - 1) / MMA_TILE;
            if (head_dim == 64) {
                dense_flash_attn_mma_set_smem_attr<64>();
                dense_flash_attn_mma_bf16_fwd_kernel<64><<<n_heads * ntiles, MMA_THREADS, attn_mma_fwd_smem<64>(), stream>>>(
                    d_q, l.d_k_cache, l.d_v_cache, out_f32, out_bf16,
                    seq_q, seq_kv, pos_offset, n_heads, n_kv_heads, scale
                );
            } else {
                dense_flash_attn_mma_set_smem_attr<128>();
                dense_flash_attn_mma_bf16_fwd_kernel<128><<<n_heads * ntiles, MMA_THREADS, attn_mma_fwd_smem<128>(), stream>>>(
                    d_q, l.d_k_cache, l.d_v_cache, out_f32, out_bf16,
                    seq_q, seq_kv, pos_offset, n_heads, n_kv_heads, scale
                );
            }
            return (out_bf16 != nullptr);
        }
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
            return false;
        }
        int total_qh = seq_q * n_heads;
        causal_gqa_bf16_small_kernel<<<total_qh, 32, 0, stream>>>(
            d_q, l.d_k_cache, l.d_v_cache, d_attn_out,
            seq_q, seq_kv, n_heads, n_kv_heads, head_dim, pos_offset, scale
        );
        return false;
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
    // Provide a 32 MB cuBLAS workspace so Hopper/Ada/Blackwell can select fastest WGMMA ping-pong/split-K kernels.
    constexpr size_t CUBLAS_WS_BYTES = 32ULL << 20;
    if (cudaMalloc(&r->d_cublas_ws, CUBLAS_WS_BYTES) == cudaSuccess) {
        cublasSetWorkspace(r->cublas, r->d_cublas_ws, CUBLAS_WS_BYTES);
    } else {
        r->d_cublas_ws = nullptr;
    }
    const char* kv_fp8_env = std::getenv("HSF_DENSE_KV_FP8");
    bool want_fp8_kv = (kv_fp8_env && kv_fp8_env[0] == '1');
    int32_t group_size = (n_kv_heads > 0) ? (n_heads / n_kv_heads) : 0;
    r->use_fp8_kv = want_fp8_kv
        && attn_mma_supported(head_dim)
        && (n_kv_heads > 0 && (n_heads % n_kv_heads) == 0 && group_size >= 1 && group_size <= 16);
    return static_cast<void*>(r);
}

int32_t hsf_cuda_dense_set_rope_freqs(void* handle, const float* inv_freq, int32_t half_dim, float attn_scale) {
    auto* r = static_cast<GpuDenseRunner*>(handle);
    if (!r) return 0;
    r->invalidate_decode_graph();
    r->attn_scale_override = attn_scale;
    if (r->d_rope_inv_freq) {
        cudaFree(r->d_rope_inv_freq);
        r->d_rope_inv_freq = nullptr;
    }
    if (!inv_freq || half_dim <= 0) return 1;
    if (half_dim != r->head_dim / 2) return 0;
    if (!GpuDenseRunner::upload_f32_vec(inv_freq, half_dim, r->d_rope_inv_freq)) return 0;
    return 1;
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

    if (wq_kind == DENSE_W_BF16 && wk_kind == DENSE_W_BF16 && wv_kind == DENSE_W_BF16) {
        size_t q_elems = static_cast<size_t>(q_dim) * static_cast<size_t>(r->dim);
        size_t k_elems = static_cast<size_t>(kv_dim) * static_cast<size_t>(r->dim);
        size_t total_bytes = (q_elems + 2ULL * k_elems) * sizeof(uint16_t);
        if (cudaMalloc(&l.d_w_qkv_bf16, total_bytes) != cudaSuccess) { l.d_w_qkv_bf16 = nullptr; return 0; }
        if (cudaMemcpy(l.d_w_qkv_bf16, wq_ptr, q_elems * sizeof(uint16_t), cudaMemcpyHostToDevice) != cudaSuccess ||
            cudaMemcpy(l.d_w_qkv_bf16 + q_elems, wk_ptr, k_elems * sizeof(uint16_t), cudaMemcpyHostToDevice) != cudaSuccess ||
            cudaMemcpy(l.d_w_qkv_bf16 + q_elems + k_elems, wv_ptr, k_elems * sizeof(uint16_t), cudaMemcpyHostToDevice) != cudaSuccess) {
            cudaFree(l.d_w_qkv_bf16); l.d_w_qkv_bf16 = nullptr; return 0;
        }
        l.wq = { DENSE_W_BF16, l.d_w_qkv_bf16, q_dim, r->dim };
        l.wk = { DENSE_W_BF16, l.d_w_qkv_bf16 + q_elems, kv_dim, r->dim };
        l.wv = { DENSE_W_BF16, l.d_w_qkv_bf16 + q_elems + k_elems, kv_dim, r->dim };
    } else {
        if (!GpuDenseRunner::upload_weight(wq_kind, wq_ptr, q_dim, r->dim, l.wq)) return 0;
        if (!GpuDenseRunner::upload_weight(wk_kind, wk_ptr, kv_dim, r->dim, l.wk)) return 0;
        if (!GpuDenseRunner::upload_weight(wv_kind, wv_ptr, kv_dim, r->dim, l.wv)) return 0;
    }
    if (!GpuDenseRunner::upload_weight(wo_kind, wo_ptr, r->dim, q_dim, l.wo)) return 0;
    if (wg_kind == DENSE_W_BF16 && wu_kind == DENSE_W_BF16) {
        size_t g_elems = static_cast<size_t>(r->hidden_dim) * static_cast<size_t>(r->dim);
        if (cudaMalloc(&l.d_w_gate_up_bf16, 2ULL * g_elems * sizeof(uint16_t)) != cudaSuccess) {
            l.d_w_gate_up_bf16 = nullptr; return 0;
        }
        if (cudaMemcpy(l.d_w_gate_up_bf16, wg_ptr, g_elems * sizeof(uint16_t), cudaMemcpyHostToDevice) != cudaSuccess ||
            cudaMemcpy(l.d_w_gate_up_bf16 + g_elems, wu_ptr, g_elems * sizeof(uint16_t), cudaMemcpyHostToDevice) != cudaSuccess) {
            cudaFree(l.d_w_gate_up_bf16); l.d_w_gate_up_bf16 = nullptr; return 0;
        }
        l.w_gate = { DENSE_W_BF16, l.d_w_gate_up_bf16, r->hidden_dim, r->dim };
        l.w_up   = { DENSE_W_BF16, l.d_w_gate_up_bf16 + g_elems, r->hidden_dim, r->dim };
    } else {
        if (!GpuDenseRunner::upload_weight(wg_kind, wg_ptr, r->hidden_dim, r->dim, l.w_gate)) return 0;
        if (!GpuDenseRunner::upload_weight(wu_kind, wu_ptr, r->hidden_dim, r->dim, l.w_up)) return 0;
    }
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

int32_t hsf_cuda_dense_upload_embeddings(
    void* handle, const float* tok_embd_f32, float embed_scale
) {
    auto* r = static_cast<GpuDenseRunner*>(handle);
    if (!r || !tok_embd_f32) return 0;
    if (r->d_tok_embd_bf16) {
        cudaFree(r->d_tok_embd_bf16);
        r->d_tok_embd_bf16 = nullptr;
    }
    r->embed_scale = embed_scale;
    size_t total_elems = static_cast<size_t>(r->vocab_size) * static_cast<size_t>(r->dim);
    if (cudaMalloc(&r->d_tok_embd_bf16, total_elems * sizeof(uint16_t)) != cudaSuccess) {
        r->d_tok_embd_bf16 = nullptr;
        return 0;
    }
    // Convert in 16M-float (~64 MB) chunks on GPU so peak extra VRAM stays tiny.
    constexpr size_t CHUNK_ELEMS = 16ULL << 20;
    float* d_tmp = nullptr;
    if (cudaMalloc(&d_tmp, std::min(total_elems, CHUNK_ELEMS) * sizeof(float)) != cudaSuccess) {
        cudaFree(r->d_tok_embd_bf16);
        r->d_tok_embd_bf16 = nullptr;
        return 0;
    }
    for (size_t off = 0; off < total_elems; off += CHUNK_ELEMS) {
        size_t n = std::min(CHUNK_ELEMS, total_elems - off);
        if (cudaMemcpy(d_tmp, tok_embd_f32 + off, n * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess) {
            cudaFree(d_tmp);
            cudaFree(r->d_tok_embd_bf16);
            r->d_tok_embd_bf16 = nullptr;
            return 0;
        }
        int blocks = static_cast<int>((n + 255ULL) / 256ULL);
        dense_f32_to_bf16_kernel<<<blocks, 256, 0, r->stream>>>(d_tmp, r->d_tok_embd_bf16 + off, static_cast<int>(n));
    }
    cudaStreamSynchronize(r->stream);
    cudaFree(d_tmp);
    return 1;
}

// Zero-logit-copy single-token greedy decode inside ONE CUDA Graph:
//   4-byte H2D (cur_tok, pos) -> GPU BF16 embed -> all layers -> lm_head -> GPU 2-stage argmax -> 4-byte D2H (next_tok).
// Eliminates the 608 KB D2H logit copy + CPU sampling + CPU embedding lookup on every decode step!
int32_t hsf_cuda_dense_decode_greedy(
    void* handle, int32_t cur_tok, int32_t pos_offset
) {
    auto* r = static_cast<GpuDenseRunner*>(handle);
    if (!r || !r->d_tok_embd_bf16 || pos_offset < 0 || r->head_dim > 256) return -1;
    int32_t seq_kv = pos_offset + 1;
    if (seq_kv > r->max_seq_len) return -1;
    if (!r->ensure_scratch(1)) return -1;
    for (int32_t li = 0; li < r->n_layers; ++li) {
        if (!r->ensure_kv_cap(r->layers[static_cast<size_t>(li)], seq_kv)) return -1;
    }

    cudaMemcpyAsync(r->d_cur_tok, &cur_tok, sizeof(int32_t), cudaMemcpyHostToDevice, r->stream);
    cudaMemcpyAsync(r->d_pos, &pos_offset, sizeof(int32_t), cudaMemcpyHostToDevice, r->stream);

    if (!r->decode_greedy_graph_valid) {
        cudaGraph_t graph = nullptr;
        if (cudaStreamBeginCapture(r->stream, cudaStreamCaptureModeRelaxed) == cudaSuccess) {
            dense_embed_lookup_indirect_kernel<<<(r->dim + 255) / 256, 256, 0, r->stream>>>(
                r->d_tok_embd_bf16, r->d_cur_tok, r->d_x, r->dim, r->vocab_size, r->embed_scale
            );
            bool ok = r->emit_decode_pass();
            dense_argmax_stage1_kernel<<<ARGMAX_BLOCKS, 256, 0, r->stream>>>(
                r->d_logits, r->d_argmax_vals, r->d_argmax_idxs, r->vocab_size
            );
            dense_argmax_stage2_kernel<<<1, ARGMAX_BLOCKS, 0, r->stream>>>(
                r->d_argmax_vals, r->d_argmax_idxs, r->d_next_tok
            );
            cudaError_t end_err = cudaStreamEndCapture(r->stream, &graph);
            if (ok && end_err == cudaSuccess && graph) {
                if (cudaGraphInstantiate(&r->decode_greedy_graph_exec, graph, 0) == cudaSuccess) {
                    r->decode_greedy_graph_valid = true;
                }
            }
            if (graph) cudaGraphDestroy(graph);
        }
    }

    if (r->decode_greedy_graph_valid && r->decode_greedy_graph_exec) {
        cudaGraphLaunch(r->decode_greedy_graph_exec, r->stream);
    } else {
        dense_embed_lookup_indirect_kernel<<<(r->dim + 255) / 256, 256, 0, r->stream>>>(
            r->d_tok_embd_bf16, r->d_cur_tok, r->d_x, r->dim, r->vocab_size, r->embed_scale
        );
        if (!r->emit_decode_pass()) return -1;
        dense_argmax_stage1_kernel<<<ARGMAX_BLOCKS, 256, 0, r->stream>>>(
            r->d_logits, r->d_argmax_vals, r->d_argmax_idxs, r->vocab_size
        );
        dense_argmax_stage2_kernel<<<1, ARGMAX_BLOCKS, 0, r->stream>>>(
            r->d_argmax_vals, r->d_argmax_idxs, r->d_next_tok
        );
    }

    int32_t next_tok = -1;
    cudaMemcpyAsync(&next_tok, r->d_next_tok, sizeof(int32_t), cudaMemcpyDeviceToHost, r->stream);
    cudaStreamSynchronize(r->stream);
    return next_tok;
}

// Multi-step async GPU greedy decode: queues `n_steps` (<= 16) CUDA Graph launches + GPU-side pos/tok
// advances on the stream with ZERO intermediate host syncs, copying `n_steps * 4` bytes D2H at the end!
int32_t hsf_cuda_dense_decode_greedy_multi(
    void* handle, int32_t first_tok, int32_t pos_offset, int32_t n_steps, int32_t* out_toks
) {
    auto* r = static_cast<GpuDenseRunner*>(handle);
    if (!r || !r->d_tok_embd_bf16 || !out_toks || n_steps <= 0 || n_steps > GpuDenseRunner::MAX_MULTI_STEPS || pos_offset < 0 || r->head_dim > 256) {
        return 0;
    }
    int32_t max_seq_kv = pos_offset + n_steps;
    if (max_seq_kv > r->max_seq_len) return 0;
    if (!r->ensure_scratch(1)) return 0;
    for (int32_t li = 0; li < r->n_layers; ++li) {
        if (!r->ensure_kv_cap(r->layers[static_cast<size_t>(li)], max_seq_kv)) return 0;
    }

    cudaMemcpyAsync(r->d_cur_tok, &first_tok, sizeof(int32_t), cudaMemcpyHostToDevice, r->stream);
    cudaMemcpyAsync(r->d_pos, &pos_offset, sizeof(int32_t), cudaMemcpyHostToDevice, r->stream);

    if (!r->decode_greedy_graph_valid) {
        cudaGraph_t graph = nullptr;
        if (cudaStreamBeginCapture(r->stream, cudaStreamCaptureModeRelaxed) == cudaSuccess) {
            dense_embed_lookup_indirect_kernel<<<(r->dim + 255) / 256, 256, 0, r->stream>>>(
                r->d_tok_embd_bf16, r->d_cur_tok, r->d_x, r->dim, r->vocab_size, r->embed_scale
            );
            bool ok = r->emit_decode_pass();
            dense_argmax_stage1_kernel<<<ARGMAX_BLOCKS, 256, 0, r->stream>>>(
                r->d_logits, r->d_argmax_vals, r->d_argmax_idxs, r->vocab_size
            );
            dense_argmax_stage2_kernel<<<1, ARGMAX_BLOCKS, 0, r->stream>>>(
                r->d_argmax_vals, r->d_argmax_idxs, r->d_next_tok
            );
            cudaError_t end_err = cudaStreamEndCapture(r->stream, &graph);
            if (ok && end_err == cudaSuccess && graph) {
                if (cudaGraphInstantiate(&r->decode_greedy_graph_exec, graph, 0) == cudaSuccess) {
                    r->decode_greedy_graph_valid = true;
                }
            }
            if (graph) cudaGraphDestroy(graph);
        }
    }

    for (int32_t s = 0; s < n_steps; ++s) {
        if (r->decode_greedy_graph_valid && r->decode_greedy_graph_exec) {
            cudaGraphLaunch(r->decode_greedy_graph_exec, r->stream);
        } else {
            dense_embed_lookup_indirect_kernel<<<(r->dim + 255) / 256, 256, 0, r->stream>>>(
                r->d_tok_embd_bf16, r->d_cur_tok, r->d_x, r->dim, r->vocab_size, r->embed_scale
            );
            if (!r->emit_decode_pass()) return 0;
            dense_argmax_stage1_kernel<<<ARGMAX_BLOCKS, 256, 0, r->stream>>>(
                r->d_logits, r->d_argmax_vals, r->d_argmax_idxs, r->vocab_size
            );
            dense_argmax_stage2_kernel<<<1, ARGMAX_BLOCKS, 0, r->stream>>>(
                r->d_argmax_vals, r->d_argmax_idxs, r->d_next_tok
            );
        }
        dense_advance_step_kernel<<<1, 1, 0, r->stream>>>(
            r->d_cur_tok, r->d_next_tok, r->d_pos, r->d_out_ring, s
        );
    }

    cudaMemcpyAsync(out_toks, r->d_out_ring, static_cast<size_t>(n_steps) * sizeof(int32_t), cudaMemcpyDeviceToHost, r->stream);
    cudaStreamSynchronize(r->stream);
    return n_steps;
}

// Multi-step async GPU greedy decode with generation-only repetition penalty (sliding 256-token ring on GPU,
// zero logit D2H copies; preserves full CUDA Graph speed when `--repetition-penalty` is active).
int32_t hsf_cuda_dense_decode_greedy_multi_pen(
    void* handle, int32_t first_tok, int32_t pos_offset, int32_t n_steps,
    const int32_t* gen_hist, int32_t gen_hist_len, float penalty, int32_t* out_toks
) {
    if (penalty <= 0.0f || fabsf(penalty - 1.0f) < 1e-6f) {
        return hsf_cuda_dense_decode_greedy_multi(handle, first_tok, pos_offset, n_steps, out_toks);
    }
    auto* r = static_cast<GpuDenseRunner*>(handle);
    if (!r || !r->d_tok_embd_bf16 || !out_toks || n_steps <= 0 || n_steps > GpuDenseRunner::MAX_MULTI_STEPS || pos_offset < 0 || r->head_dim > 256) {
        return 0;
    }
    int32_t max_seq_kv = pos_offset + n_steps;
    if (max_seq_kv > r->max_seq_len) return 0;
    if (!r->ensure_scratch(1)) return 0;
    for (int32_t li = 0; li < r->n_layers; ++li) {
        if (!r->ensure_kv_cap(r->layers[static_cast<size_t>(li)], max_seq_kv)) return 0;
    }

    int32_t used = 0;
    if (gen_hist && gen_hist_len > 0) {
        int32_t start = gen_hist_len > GpuDenseRunner::PEN_RING_CAP ? (gen_hist_len - GpuDenseRunner::PEN_RING_CAP) : 0;
        used = gen_hist_len - start;
        cudaMemcpyAsync(r->d_pen_ring, gen_hist + start, static_cast<size_t>(used) * sizeof(int32_t), cudaMemcpyHostToDevice, r->stream);
    }
    int32_t head = used & 255;
    cudaMemcpyAsync(r->d_pen_len, &used, sizeof(int32_t), cudaMemcpyHostToDevice, r->stream);
    cudaMemcpyAsync(r->d_pen_head, &head, sizeof(int32_t), cudaMemcpyHostToDevice, r->stream);
    cudaMemcpyAsync(r->d_pen_val, &penalty, sizeof(float), cudaMemcpyHostToDevice, r->stream);
    cudaMemcpyAsync(r->d_cur_tok, &first_tok, sizeof(int32_t), cudaMemcpyHostToDevice, r->stream);
    cudaMemcpyAsync(r->d_pos, &pos_offset, sizeof(int32_t), cudaMemcpyHostToDevice, r->stream);

    if (!r->decode_greedy_pen_graph_valid) {
        cudaGraph_t graph = nullptr;
        if (cudaStreamBeginCapture(r->stream, cudaStreamCaptureModeRelaxed) == cudaSuccess) {
            dense_embed_lookup_indirect_kernel<<<(r->dim + 255) / 256, 256, 0, r->stream>>>(
                r->d_tok_embd_bf16, r->d_cur_tok, r->d_x, r->dim, r->vocab_size, r->embed_scale
            );
            bool ok = r->emit_decode_pass();
            dense_apply_gen_penalty_kernel<<<1, 256, 0, r->stream>>>(
                r->d_logits, r->d_pen_ring, r->d_pen_len, r->d_pen_val, r->vocab_size
            );
            dense_argmax_stage1_kernel<<<ARGMAX_BLOCKS, 256, 0, r->stream>>>(
                r->d_logits, r->d_argmax_vals, r->d_argmax_idxs, r->vocab_size
            );
            dense_argmax_stage2_kernel<<<1, ARGMAX_BLOCKS, 0, r->stream>>>(
                r->d_argmax_vals, r->d_argmax_idxs, r->d_next_tok
            );
            cudaError_t end_err = cudaStreamEndCapture(r->stream, &graph);
            if (ok && end_err == cudaSuccess && graph) {
                if (cudaGraphInstantiate(&r->decode_greedy_pen_graph_exec, graph, 0) == cudaSuccess) {
                    r->decode_greedy_pen_graph_valid = true;
                }
            }
            if (graph) cudaGraphDestroy(graph);
        }
    }

    for (int32_t s = 0; s < n_steps; ++s) {
        if (r->decode_greedy_pen_graph_valid && r->decode_greedy_pen_graph_exec) {
            cudaGraphLaunch(r->decode_greedy_pen_graph_exec, r->stream);
        } else {
            dense_embed_lookup_indirect_kernel<<<(r->dim + 255) / 256, 256, 0, r->stream>>>(
                r->d_tok_embd_bf16, r->d_cur_tok, r->d_x, r->dim, r->vocab_size, r->embed_scale
            );
            if (!r->emit_decode_pass()) return 0;
            dense_apply_gen_penalty_kernel<<<1, 256, 0, r->stream>>>(
                r->d_logits, r->d_pen_ring, r->d_pen_len, r->d_pen_val, r->vocab_size
            );
            dense_argmax_stage1_kernel<<<ARGMAX_BLOCKS, 256, 0, r->stream>>>(
                r->d_logits, r->d_argmax_vals, r->d_argmax_idxs, r->vocab_size
            );
            dense_argmax_stage2_kernel<<<1, ARGMAX_BLOCKS, 0, r->stream>>>(
                r->d_argmax_vals, r->d_argmax_idxs, r->d_next_tok
            );
        }
        dense_advance_step_pen_kernel<<<1, 1, 0, r->stream>>>(
            r->d_cur_tok, r->d_next_tok, r->d_pos, r->d_out_ring,
            r->d_pen_ring, r->d_pen_len, r->d_pen_head, s
        );
    }

    cudaMemcpyAsync(out_toks, r->d_out_ring, static_cast<size_t>(n_steps) * sizeof(int32_t), cudaMemcpyDeviceToHost, r->stream);
    cudaStreamSynchronize(r->stream);
    return n_steps;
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

    // Prefill / multi-token chunk path (Native BF16 activation stream + fused QKV/Gate+Up + FlashAttention-2)
    int32_t q_dim = r->n_heads * r->head_dim;
    int32_t kv_dim = r->n_kv_heads * r->head_dim;
    cudaMemcpyAsync(r->d_x, hidden_embeds, static_cast<size_t>(seq_q) * r->dim * sizeof(float), cudaMemcpyHostToDevice, r->stream);

    int32_t n_x = seq_q * r->dim;
    int32_t x_blocks = (n_x + 255) / 256;
    int32_t n_ffn = seq_q * r->hidden_dim;
    int32_t ffn_blocks = (n_ffn + 255) / 256;
    int32_t kv_copy_blocks = (seq_q * kv_dim + 255) / 256;
    dim3 rope_block(32, 4);
    const float one = 1.0f;
    const float zero = 0.0f;

    bool bf16_stream = (seq_q >= 8);
    if (bf16_stream) {
        int32_t max_act_dim = std::max(r->dim, std::max(r->hidden_dim, q_dim));
        if (!r->ensure_act_bf16_buffer(max_act_dim, seq_q)) return 0;
        for (int32_t li = 0; li < r->n_layers; ++li) {
            const auto& l = r->layers[static_cast<size_t>(li)];
            if (l.wq.kind == DENSE_W_F32 || l.wk.kind == DENSE_W_F32 || l.wv.kind == DENSE_W_F32 ||
                l.wo.kind == DENSE_W_F32 || l.w_gate.kind == DENSE_W_F32 ||
                l.w_up.kind == DENSE_W_F32 || l.w_down.kind == DENSE_W_F32) {
                bf16_stream = false;
                break;
            }
        }
    }

    bool prev_proj_is_bf16 = false;
    for (int32_t li = 0; li < r->n_layers; ++li) {
        auto& l = r->layers[static_cast<size_t>(li)];
        bool used_fused_qkv_bf16 = false;
        if (bf16_stream) {
            if (li == 0) {
                dense_rmsnorm_to_bf16_kernel<<<seq_q, 256, 0, r->stream>>>(r->d_x, l.d_attn_norm, r->d_act_bf16, seq_q, r->dim, r->rms_eps);
            } else if (prev_proj_is_bf16) {
                dense_residual_bf16_rmsnorm_to_bf16_kernel<<<seq_q, 256, 0, r->stream>>>(r->d_x, r->d_proj_out_bf16, l.d_attn_norm, r->d_act_bf16, seq_q, r->dim, r->rms_eps);
            } else {
                dense_residual_rmsnorm_to_bf16_kernel<<<seq_q, 256, 0, r->stream>>>(r->d_x, r->d_proj_out, l.d_attn_norm, r->d_act_bf16, seq_q, r->dim, r->rms_eps);
            }
            if (l.d_w_qkv_bf16 && r->head_dim <= 256 && (r->head_dim & 1) == 0) {
                int32_t qkv_out = q_dim + 2 * kv_dim;
                // Native BF16 output (half HBM write traffic + fastest Hopper WGMMA epilogue)
                cublasGemmEx(
                    r->cublas, CUBLAS_OP_T, CUBLAS_OP_N,
                    qkv_out, seq_q, r->dim,
                    &one,
                    l.d_w_qkv_bf16, CUDA_R_16BF, r->dim,
                    r->d_act_bf16, CUDA_R_16BF, r->dim,
                    &zero,
                    r->d_qkv_bf16, CUDA_R_16BF, qkv_out,
                    CUBLAS_COMPUTE_32F,
                    CUBLAS_GEMM_DEFAULT_TENSOR_OP
                );
                used_fused_qkv_bf16 = true;
            } else {
                if (!r->linear_gpu_bf16_in(l.wq, r->d_act_bf16, r->d_q, seq_q)) return 0;
                if (!r->linear_gpu_bf16_in(l.wk, r->d_act_bf16, r->d_k, seq_q)) return 0;
                if (!r->linear_gpu_bf16_in(l.wv, r->d_act_bf16, r->d_v, seq_q)) return 0;
            }
        } else {
            rmsnorm_fwd_kernel<<<seq_q, 256, 0, r->stream>>>(r->d_x, l.d_attn_norm, r->d_norm, nullptr, seq_q, r->dim, r->rms_eps);
            if (!r->linear_gpu(l.wq, r->d_norm, r->d_q, seq_q)) return 0;
            if (!r->linear_gpu(l.wk, r->d_norm, r->d_k, seq_q)) return 0;
            if (!r->linear_gpu(l.wv, r->d_norm, r->d_v, seq_q)) return 0;
        }

        if (r->use_fp8_kv) {
            int32_t total_qh = seq_q * (r->n_heads + 2 * r->n_kv_heads);
            dense_qkv_post_rope_kv_fp8_kernel<<<total_qh, 32, 0, r->stream>>>(
                used_fused_qkv_bf16 ? r->d_qkv_bf16 : nullptr,
                r->d_q, r->d_k, r->d_v,
                l.d_bq, l.d_bk, l.d_bv,
                l.d_q_norm, l.d_k_norm,
                l.d_k_cache_fp8, l.d_k_scale,
                l.d_v_cache_fp8, l.d_v_scale,
                seq_q, pos_offset, nullptr,
                r->n_heads, r->n_kv_heads, r->head_dim, r->rms_eps, r->rope_theta, r->d_rope_inv_freq
            );
        } else if (r->head_dim <= 256 && (r->head_dim & 1) == 0) {
            int32_t total_qh = seq_q * (r->n_heads + 2 * r->n_kv_heads);
            dense_qkv_post_rope_kv_bf16_kernel<<<total_qh, 32, 0, r->stream>>>(
                used_fused_qkv_bf16 ? r->d_qkv_bf16 : nullptr,
                r->d_q, r->d_k, r->d_v,
                l.d_bq, l.d_bk, l.d_bv,
                l.d_q_norm, l.d_k_norm,
                l.d_k_cache, l.d_v_cache,
                seq_q, pos_offset, nullptr,
                r->n_heads, r->n_kv_heads, r->head_dim, r->rms_eps, r->rope_theta, r->d_rope_inv_freq
            );
        } else {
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

            rope_kernel<<<seq_q, rope_block, 0, r->stream>>>(r->d_q, r->d_k, seq_q, seq_q, r->n_heads, r->n_kv_heads, r->head_dim, pos_offset, r->rope_theta, 0, r->d_rope_inv_freq);
            dense_copy_kv_append_bf16_kernel<<<kv_copy_blocks, 256, 0, r->stream>>>(l.d_k_cache, r->d_k, pos_offset, seq_q, kv_dim);
            dense_copy_kv_append_bf16_kernel<<<kv_copy_blocks, 256, 0, r->stream>>>(l.d_v_cache, r->d_v, pos_offset, seq_q, kv_dim);
        }

        bool attn_wrote_bf16 = r->attention_prefill_gpu(l, seq_q, pos_offset, seq_kv, bf16_stream);
        bool wo_is_bf16_out = false;
        if (bf16_stream && attn_wrote_bf16 && l.wo.kind == DENSE_W_BF16) {
            cublasGemmEx(
                r->cublas, CUBLAS_OP_T, CUBLAS_OP_N,
                r->dim, seq_q, q_dim,
                &one,
                l.wo.d_ptr, CUDA_R_16BF, q_dim,
                r->d_act_bf16, CUDA_R_16BF, q_dim,
                &zero,
                r->d_proj_out_bf16, CUDA_R_16BF, r->dim,
                CUBLAS_COMPUTE_32F,
                CUBLAS_GEMM_DEFAULT_TENSOR_OP
            );
            wo_is_bf16_out = true;
        } else if (bf16_stream && attn_wrote_bf16) {
            if (!r->linear_gpu_bf16_in(l.wo, r->d_act_bf16, r->d_proj_out, seq_q)) return 0;
        } else {
            if (!r->linear_gpu(l.wo, r->d_attn_out, r->d_proj_out, seq_q)) return 0;
        }

        if (bf16_stream) {
            if (wo_is_bf16_out) {
                dense_residual_bf16_rmsnorm_to_bf16_kernel<<<seq_q, 256, 0, r->stream>>>(r->d_x, r->d_proj_out_bf16, l.d_ffn_norm, r->d_act_bf16, seq_q, r->dim, r->rms_eps);
            } else {
                dense_residual_rmsnorm_to_bf16_kernel<<<seq_q, 256, 0, r->stream>>>(r->d_x, r->d_proj_out, l.d_ffn_norm, r->d_act_bf16, seq_q, r->dim, r->rms_eps);
            }
            if (l.d_w_gate_up_bf16) {
                int32_t gu_out = 2 * r->hidden_dim;
                cublasGemmEx(
                    r->cublas, CUBLAS_OP_T, CUBLAS_OP_N,
                    gu_out, seq_q, r->dim,
                    &one,
                    l.d_w_gate_up_bf16, CUDA_R_16BF, r->dim,
                    r->d_act_bf16, CUDA_R_16BF, r->dim,
                    &zero,
                    r->d_gate_up_bf16, CUDA_R_16BF, gu_out,
                    CUBLAS_COMPUTE_32F,
                    CUBLAS_GEMM_DEFAULT_TENSOR_OP
                );
                dense_swiglu_split_bf16_to_bf16_kernel<<<ffn_blocks, 256, 0, r->stream>>>(
                    r->d_gate_up_bf16, r->d_act_bf16, seq_q, r->hidden_dim
                );
            } else {
                if (!r->linear_gpu_bf16_in(l.w_gate, r->d_act_bf16, r->d_gate, seq_q)) return 0;
                if (!r->linear_gpu_bf16_in(l.w_up, r->d_act_bf16, r->d_up, seq_q)) return 0;
                dense_swiglu_to_bf16_kernel<<<ffn_blocks, 256, 0, r->stream>>>(r->d_gate, r->d_up, r->d_act_bf16, n_ffn);
            }
            if (l.w_down.kind == DENSE_W_BF16) {
                cublasGemmEx(
                    r->cublas, CUBLAS_OP_T, CUBLAS_OP_N,
                    r->dim, seq_q, r->hidden_dim,
                    &one,
                    l.w_down.d_ptr, CUDA_R_16BF, r->hidden_dim,
                    r->d_act_bf16, CUDA_R_16BF, r->hidden_dim,
                    &zero,
                    r->d_proj_out_bf16, CUDA_R_16BF, r->dim,
                    CUBLAS_COMPUTE_32F,
                    CUBLAS_GEMM_DEFAULT_TENSOR_OP
                );
                prev_proj_is_bf16 = true;
            } else {
                if (!r->linear_gpu_bf16_in(l.w_down, r->d_act_bf16, r->d_proj_out, seq_q)) return 0;
                prev_proj_is_bf16 = false;
            }
        } else {
            dense_add_residual_kernel<<<x_blocks, 256, 0, r->stream>>>(r->d_x, r->d_proj_out, n_x);
            rmsnorm_fwd_kernel<<<seq_q, 256, 0, r->stream>>>(r->d_x, l.d_ffn_norm, r->d_norm, nullptr, seq_q, r->dim, r->rms_eps);
            if (!r->linear_gpu(l.w_gate, r->d_norm, r->d_gate, seq_q)) return 0;
            if (!r->linear_gpu(l.w_up, r->d_norm, r->d_up, seq_q)) return 0;
            swiglu_fwd_kernel<<<ffn_blocks, 256, 0, r->stream>>>(r->d_gate, r->d_up, r->d_swiglu, n_ffn);
            if (!r->linear_gpu(l.w_down, r->d_swiglu, r->d_proj_out, seq_q)) return 0;
            dense_add_residual_kernel<<<x_blocks, 256, 0, r->stream>>>(r->d_x, r->d_proj_out, n_x);
            prev_proj_is_bf16 = false;
        }
    }
    if (bf16_stream && r->n_layers > 0) {
        if (prev_proj_is_bf16) {
            dense_add_residual_bf16_kernel<<<x_blocks, 256, 0, r->stream>>>(r->d_x, r->d_proj_out_bf16, n_x);
        } else {
            dense_add_residual_kernel<<<x_blocks, 256, 0, r->stream>>>(r->d_x, r->d_proj_out, n_x);
        }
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
