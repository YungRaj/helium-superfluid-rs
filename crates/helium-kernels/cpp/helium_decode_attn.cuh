// Helium GPU inference kernels: paged KV cache (append with fused k-norm + RoPE), split-K decode
// attention (flash-decoding, GQA), chunked prefill attention (BF16 tensor cores, causal with offset),
// GPU sampling (temperature / top-k / top-p / min-p / repetition penalty / greedy, Philox, log-probs).
// Spec + buffer layouts: docs/decode_kernels.md and helium_decode_api.h.
//
// Included by helium_decode.cu (inside an anonymous namespace, after helium_attn_mma.cuh whose mma.sync /
// bf16 helpers it reuses) and by the CPU warp simulator cuda_check/decode_sim.cpp (HSF_ATTN_SIM defined),
// which runs the SAME kernels, host orchestration and self-test body on the CPU. Device code therefore
// only uses threadIdx/blockIdx/blockDim/gridDim, __syncthreads, __shfl_xor_sync, atomicAdd/atomicOr on
// shared memory, mma_bf16_16816 and dynamic shared memory via HSF_MMA_DYN_SMEM. Host code launches via
// DA_LAUNCH and touches memory only through da_dmalloc / da_dfree / da_h2d / da_d2h / da_sync.
//
// Kernels
//  * da_rope_norm_kernel<HD>       one warp per (row, head): optional per-head RMSNorm, rotate-half RoPE.
//  * da_append_kernel<HD, CT>      one warp per (row, kv head): K -> k-norm -> RoPE -> cache; V -> cache.
//  * da_decode_kernel<HD, GB, CT>  block (128 thr) per (row, kv head, head chunk of <= GB heads, split):
//                                  64-key tiles: K staged to smem (f32), S = Q K^T (SIMT, f32), online
//                                  softmax (exp2 domain), O += P V with V streamed from global. A K/V tile
//                                  is loaded once for all heads of the GQA group (bandwidth bound).
//  * da_combine_kernel             merges split partials (m, l, unnormalized O) -> out, lse.
//  * da_prefill_mma_kernel<HD, CT> block (4 warps) per (64-query tile of one sequence, head): Q in
//                                  registers, K/V 64-key tiles gathered from pages into smem as bf16,
//                                  mma.sync m16n8k16 for S and P V, causal mask key <= pos(row).
//  * da_copy_pages_kernel          page -> page copy (prefix sharing / fork).
//  * da_sample_kernel              block per row; exact radix selection over the strict total order
//                                  (z desc, id asc) for top-k (counts) and top-p (fixed-point masses),
//                                  Gumbel-max draw from the final set with a Philox4x32-10 stream.
//  * da_token_lp_kernel            log softmax(logits / T)[token] per row.

constexpr int DA_THREADS = 128;      // decode / prefill block size
constexpr int DA_KT = 64;            // keys per decode tile
constexpr int DA_MAX_SPLITS = 64;
constexpr int DA_GB_MAX = 16;        // max query heads per decode block (larger GQA groups are chunked)
constexpr int DA_SAMPLE_MAX_V = 1 << 22;
constexpr int DA_SAMPLE_MAX_BITMAP_V = 327680;  // repetition-penalty bitmap lives in shared memory

struct DaKv {
    char* k;
    char* v;
    const int* bt;
    long long bt_stride;
    int page_shift;
    int kvh;
};
struct DaRows {
    int n_seqs, n_q, max_q;
    const int* kv_len;
    const int* cu_q;
};

__device__ __forceinline__ int da_imin(int a, int b) { return a < b ? a : b; }
__device__ __forceinline__ int da_imax(int a, int b) { return a > b ? a : b; }

// Row -> (sequence, absolute position). pos < 0 marks an invalid row.
__device__ __forceinline__ int da_row(const DaRows& b, int row, int& seq) {
    if (!b.cu_q) {
        seq = row;
        return b.kv_len[row] - 1;
    }
    int lo = 0, hi = b.n_seqs - 1;
    while (lo < hi) {  // largest s with cu_q[s] <= row (skips empty sequences)
        const int mid = (lo + hi + 1) >> 1;
        if (b.cu_q[mid] <= row) lo = mid; else hi = mid - 1;
    }
    seq = lo;
    return b.kv_len[lo] - (b.cu_q[lo + 1] - b.cu_q[lo]) + (row - b.cu_q[lo]);
}

// Element offset of (seq, pos, kv head, dim 0) in a layer pool.
template <int HD>
__device__ __forceinline__ long long da_slot(const DaKv& c, int seq, int pos, int kh) {
    const long long page = c.bt[seq * c.bt_stride + (pos >> c.page_shift)];
    return (((page * c.kvh + kh) << c.page_shift) + (pos & ((1 << c.page_shift) - 1))) * HD;
}

__host__ __device__ inline uint32_t da_f2u(float x) {
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
    return __float_as_uint(x);
#else
    uint32_t u;
    std::memcpy(&u, &x, 4);
    return u;
#endif
}
__host__ __device__ inline float da_u2f(uint32_t u) {
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
    return __uint_as_float(u);
#else
    float x;
    std::memcpy(&x, &u, 4);
    return x;
#endif
}

// IEEE/OCP FP8 E4M3FN (1 sign, 4 exp bias=7, 3 mantissa, max=448.0, no Inf, NaN=0x7F/0xFF).
// Exact round-to-nearest-even with saturation to +/-448.0 for overflow and Inf.
__host__ __device__ inline uint8_t f32_to_fp8_e4m3fn(float x) {
    const uint32_t u = da_f2u(x);
    const uint8_t sign = static_cast<uint8_t>((u >> 24) & 0x80u);
    const uint32_t abs_u = u & 0x7FFFFFFFu;
    if (abs_u > 0x7F800000u) return static_cast<uint8_t>(sign | 0x7Fu);  // NaN
    if (abs_u >= 0x43E00000u) return static_cast<uint8_t>(sign | 0x7Eu); // >= 448.0 or Inf -> saturate
    if (abs_u >= 0x3C800000u) {  // normal range: >= 2^-6
        uint32_t packed = abs_u - (120u << 23);
        const uint32_t lsb = (packed >> 20) & 1u;
        packed += 0x7FFFFu + lsb;
        return static_cast<uint8_t>(sign | (packed >> 20));
    }
    // Subnormal / underflow range: |x| < 2^-6; step is 2^-9, midpoint to 0 is 2^-10 (0x3A800000).
    if (abs_u <= 0x3A800000u) return sign;  // ties to even (0)
    const uint32_t f32_exp = abs_u >> 23;
    const uint32_t mant = (abs_u & 0x7FFFFFu) | 0x800000u;
    const uint32_t shift = 141u - f32_exp;  // in [21, 24]
    const uint32_t lsb = (mant >> shift) & 1u;
    const uint32_t round_bias = (1u << (shift - 1u)) - 1u + lsb;
    return static_cast<uint8_t>(sign | ((mant + round_bias) >> shift));
}

__host__ __device__ inline float fp8_e4m3fn_to_f32(uint8_t b) {
    const uint32_t sign = static_cast<uint32_t>(b & 0x80u) << 24;
    const uint32_t exp = (b >> 3) & 0x0Fu;
    const uint32_t man = b & 0x07u;
    if (exp == 0u) {
        const float val = static_cast<float>(man) * 0.001953125f;  // man * 2^-9 (exact in f32)
        return (b & 0x80u) ? -val : val;
    }
    if (exp == 15u && man == 7u) return da_u2f(sign | 0x7FC00000u);  // NaN
    return da_u2f(sign | ((exp + 120u) << 23) | (man << 20));
}

__device__ __forceinline__ float da_bf(uint32_t bits16) { return __uint_as_float(bits16 << 16); }
__device__ __forceinline__ float da_ld(const uint16_t* p) { return da_bf(*p); }
__device__ __forceinline__ float da_ld(const float* p) { return *p; }
__device__ __forceinline__ float da_ld(const uint8_t* p) { return fp8_e4m3fn_to_f32(*p); }
__device__ __forceinline__ void da_st(uint16_t* p, float x) { *p = static_cast<uint16_t>(mma_f2bf(x)); }
__device__ __forceinline__ void da_st(float* p, float x) { *p = x; }
__device__ __forceinline__ void da_st(uint8_t* p, float x) { *p = f32_to_fp8_e4m3fn(x); }
// 8 consecutive cache elements (8-byte aligned for fp8, 16-byte for bf16, 32-byte for f32) -> f32.
__device__ __forceinline__ void da_ld8(const uint16_t* p, float (&f)[8]) {
    const uint4 u = *reinterpret_cast<const uint4*>(p);
    f[0] = da_bf(u.x & 0xFFFFu); f[1] = da_bf(u.x >> 16);
    f[2] = da_bf(u.y & 0xFFFFu); f[3] = da_bf(u.y >> 16);
    f[4] = da_bf(u.z & 0xFFFFu); f[5] = da_bf(u.z >> 16);
    f[6] = da_bf(u.w & 0xFFFFu); f[7] = da_bf(u.w >> 16);
}
__device__ __forceinline__ void da_ld8(const float* p, float (&f)[8]) {
    const float4 a = reinterpret_cast<const float4*>(p)[0], b = reinterpret_cast<const float4*>(p)[1];
    f[0] = a.x; f[1] = a.y; f[2] = a.z; f[3] = a.w; f[4] = b.x; f[5] = b.y; f[6] = b.z; f[7] = b.w;
}
__device__ __forceinline__ void da_ld8(const uint8_t* p, float (&f)[8]) {
    const uint2 u = *reinterpret_cast<const uint2*>(p);
    f[0] = fp8_e4m3fn_to_f32(static_cast<uint8_t>(u.x));
    f[1] = fp8_e4m3fn_to_f32(static_cast<uint8_t>(u.x >> 8));
    f[2] = fp8_e4m3fn_to_f32(static_cast<uint8_t>(u.x >> 16));
    f[3] = fp8_e4m3fn_to_f32(static_cast<uint8_t>(u.x >> 24));
    f[4] = fp8_e4m3fn_to_f32(static_cast<uint8_t>(u.y));
    f[5] = fp8_e4m3fn_to_f32(static_cast<uint8_t>(u.y >> 8));
    f[6] = fp8_e4m3fn_to_f32(static_cast<uint8_t>(u.y >> 16));
    f[7] = fp8_e4m3fn_to_f32(static_cast<uint8_t>(u.y >> 24));
}
// 8 consecutive cache elements -> 8 bf16 (bf16 cache: bit copy; f32: RNE rounding; fp8: exact widen).
__device__ __forceinline__ uint4 da_ld8_bf(const uint16_t* p) { return *reinterpret_cast<const uint4*>(p); }
__device__ __forceinline__ uint4 da_ld8_bf(const float* p) {
    const float4 a = reinterpret_cast<const float4*>(p)[0], b = reinterpret_cast<const float4*>(p)[1];
    uint4 u;
    u.x = mma_pack(a.x, a.y); u.y = mma_pack(a.z, a.w); u.z = mma_pack(b.x, b.y); u.w = mma_pack(b.z, b.w);
    return u;
}
__device__ __forceinline__ uint4 da_ld8_bf(const uint8_t* p) {
    float f[8];
    da_ld8(p, f);
    uint4 u;
    u.x = mma_pack(f[0], f[1]); u.y = mma_pack(f[2], f[3]); u.z = mma_pack(f[4], f[5]); u.w = mma_pack(f[6], f[7]);
    return u;
}

// ------------------------------------------------------------------ per-head RMSNorm + RoPE ----
// Lane layout of one head vector inside a warp: HD >= 32: lane holds elements lane + 32 j
// (j < HD/32), so the rotate-half partner of element i (< HD/2) is in the same lane when HD >= 64;
// HD <= 32: lane i < HD holds element i, the partner is lane i ^ (HD/2).
template <int HD>
struct DaLane {
    static constexpr int EPL = HD >= 32 ? HD / 32 : 1;
    static constexpr int NA = HD / EPL;  // active lanes
};

template <int HD>
__device__ __forceinline__ void da_norm_rope(float (&x)[DaLane<HD>::EPL], int lane, const float* w, float eps, int pos,
                                             const float* inv_freq) {
    constexpr int EPL = DaLane<HD>::EPL, NA = DaLane<HD>::NA;
    const bool act = lane < NA;
    if (w) {
        float ss = 0.0f;
        #pragma unroll
        for (int j = 0; j < EPL; ++j) ss += x[j] * x[j];
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, off);
        const float inv = 1.0f / sqrtf(ss / static_cast<float>(HD) + eps);
        if (act) {
            #pragma unroll
            for (int j = 0; j < EPL; ++j) x[j] = w[lane + NA * j] * (x[j] * inv);
        }
    }
    if constexpr (HD >= 64) {
        constexpr int J = EPL / 2;
        #pragma unroll
        for (int j = 0; j < J; ++j) {
            const int i = lane + 32 * j;
            const float ang = static_cast<float>(pos) * inv_freq[i];
            const float cs = cosf(ang), sn = sinf(ang);
            const float a = x[j], b = x[j + J];
            x[j] = a * cs - b * sn;
            x[j + J] = b * cs + a * sn;
        }
    } else {
        constexpr int HALF = HD / 2;
        const float other = __shfl_xor_sync(0xffffffffu, x[0], HALF);
        if (act) {
            const bool lo = lane < HALF;
            const float ang = static_cast<float>(pos) * inv_freq[lo ? lane : lane - HALF];
            const float cs = cosf(ang), sn = sinf(ang);
            x[0] = lo ? x[0] * cs - other * sn : x[0] * cs + other * sn;
        }
    }
}

template <int HD>
__global__ void __launch_bounds__(256) da_rope_norm_kernel(float* __restrict__ x, long long rs, DaRows b, int nh,
                                                           const float* __restrict__ w, float eps,
                                                           const float* __restrict__ inv_freq) {
    constexpr int EPL = DaLane<HD>::EPL, NA = DaLane<HD>::NA;
    const int gw = static_cast<int>((blockIdx.x * blockDim.x + threadIdx.x) >> 5), lane = threadIdx.x & 31;
    if (gw >= b.n_q * nh) return;  // warp-uniform
    const int row = gw / nh, h = gw % nh;
    int seq;
    const int pos = da_row(b, row, seq);
    if (pos < 0) return;
    float* p = x + row * rs + static_cast<long long>(h) * HD;
    float v[EPL];
    #pragma unroll
    for (int j = 0; j < EPL; ++j) v[j] = lane < NA ? p[lane + NA * j] : 0.0f;
    da_norm_rope<HD>(v, lane, w, eps, pos, inv_freq);
    if (lane < NA) {
        #pragma unroll
        for (int j = 0; j < EPL; ++j) p[lane + NA * j] = v[j];
    }
}

template <int HD, class CT>
__global__ void __launch_bounds__(256) da_append_kernel(DaKv c, DaRows b, const float* __restrict__ k, long long ks,
                                                        const float* __restrict__ v, long long vs,
                                                        const float* __restrict__ w, float eps,
                                                        const float* __restrict__ inv_freq) {
    constexpr int EPL = DaLane<HD>::EPL, NA = DaLane<HD>::NA;
    const int gw = static_cast<int>((blockIdx.x * blockDim.x + threadIdx.x) >> 5), lane = threadIdx.x & 31;
    if (gw >= b.n_q * c.kvh) return;
    const int row = gw / c.kvh, kh = gw % c.kvh;
    int seq;
    const int pos = da_row(b, row, seq);
    if (pos < 0) return;
    const long long off = da_slot<HD>(c, seq, pos, kh);
    CT* kc = reinterpret_cast<CT*>(c.k) + off;
    CT* vc = reinterpret_cast<CT*>(c.v) + off;
    const float* kr = k + row * ks + static_cast<long long>(kh) * HD;
    const float* vr = v + row * vs + static_cast<long long>(kh) * HD;
    float x[EPL];
    #pragma unroll
    for (int j = 0; j < EPL; ++j) x[j] = lane < NA ? kr[lane + NA * j] : 0.0f;
    da_norm_rope<HD>(x, lane, w, eps, pos, inv_freq);
    if (lane < NA) {
        #pragma unroll
        for (int j = 0; j < EPL; ++j) {
            da_st(kc + lane + NA * j, x[j]);
            da_st(vc + lane + NA * j, vr[lane + NA * j]);
        }
    }
}

// Fused decode helper: warps [0, n_q * nh) = da_rope_norm_kernel on q, the rest = da_append_kernel (one launch
// instead of two; per-warp math identical).
template <int HD, class CT>
__global__ void __launch_bounds__(256) da_rope_append_kernel(float* __restrict__ q, long long qs, int nh, const float* __restrict__ qw,
                                                             DaKv c, DaRows b, const float* __restrict__ k, long long ks,
                                                             const float* __restrict__ v, long long vs,
                                                             const float* __restrict__ kw, float eps,
                                                             const float* __restrict__ inv_freq) {
    constexpr int EPL = DaLane<HD>::EPL, NA = DaLane<HD>::NA;
    int gw = static_cast<int>((blockIdx.x * blockDim.x + threadIdx.x) >> 5);
    const int lane = threadIdx.x & 31;
    const int nqw = b.n_q * nh;
    if (gw < nqw) {
        const int row = gw / nh, h = gw % nh;
        int seq;
        const int pos = da_row(b, row, seq);
        if (pos < 0) return;
        float* p = q + row * qs + static_cast<long long>(h) * HD;
        float x[EPL];
        #pragma unroll
        for (int j = 0; j < EPL; ++j) x[j] = lane < NA ? p[lane + NA * j] : 0.0f;
        da_norm_rope<HD>(x, lane, qw, eps, pos, inv_freq);
        if (lane < NA) {
            #pragma unroll
            for (int j = 0; j < EPL; ++j) p[lane + NA * j] = x[j];
        }
        return;
    }
    gw -= nqw;
    if (gw >= b.n_q * c.kvh) return;
    const int row = gw / c.kvh, kh = gw % c.kvh;
    int seq;
    const int pos = da_row(b, row, seq);
    if (pos < 0) return;
    const long long off = da_slot<HD>(c, seq, pos, kh);
    CT* kc = reinterpret_cast<CT*>(c.k) + off;
    CT* vc = reinterpret_cast<CT*>(c.v) + off;
    const float* kr = k + row * ks + static_cast<long long>(kh) * HD;
    const float* vr = v + row * vs + static_cast<long long>(kh) * HD;
    float x[EPL];
    #pragma unroll
    for (int j = 0; j < EPL; ++j) x[j] = lane < NA ? kr[lane + NA * j] : 0.0f;
    da_norm_rope<HD>(x, lane, kw, eps, pos, inv_freq);
    if (lane < NA) {
        #pragma unroll
        for (int j = 0; j < EPL; ++j) {
            da_st(kc + lane + NA * j, x[j]);
            da_st(vc + lane + NA * j, vr[lane + NA * j]);
        }
    }
}

// ------------------------------------------------------------------ decode attention ----
__host__ __device__ inline int da_chunk(int L, int S) {  // keys per split (multiple of DA_KT)
    const int per = (L + S - 1) / S;
    return (per + DA_KT - 1) / DA_KT * DA_KT;
}

template <int HD, int GB>
constexpr size_t da_decode_smem() {
    return DA_KT * sizeof(long long) + sizeof(float) * (DA_KT * (HD + 4) + GB * HD + GB * DA_KT + 3 * GB);
}

template <int HD, int GB, class CT>
__global__ void __launch_bounds__(DA_THREADS) da_decode_kernel(
    DaKv c, DaRows b, const float* __restrict__ q, long long qs, float* __restrict__ out, long long os,
    float* __restrict__ lse, int n_heads, int hchunks, float sl2, int S, float* __restrict__ opart,
    float* __restrict__ mlpart) {
    constexpr int LDK = HD + 4;                         // padded f32 K row (conflict-free float4 reads)
    constexpr int NG = DA_THREADS / HD;                 // P.V: thread groups over heads
    constexpr int HPV = (GB + NG - 1) / NG;             // P.V: heads per thread
    constexpr int HPS = GB / 2;                         // scores: heads per thread (2 groups of 64 keys)
    static_assert(DA_THREADS == 2 * DA_KT, "score mapping assumes 2 threads per key");
    HSF_MMA_DYN_SMEM(da_smem);
    long long* koff = reinterpret_cast<long long*>(da_smem);
    float* Ks = reinterpret_cast<float*>(koff + DA_KT);
    float* Qs = Ks + DA_KT * LDK;
    float* Ps = Qs + GB * HD;
    float* m_s = Ps + GB * DA_KT;
    float* l_s = m_s + GB;
    float* corr = l_s + GB;

    const int row = blockIdx.x, kh = blockIdx.y / hchunks, hc = blockIdx.y % hchunks, split = blockIdx.z;
    const int G = n_heads / c.kvh;
    const int h0 = kh * G + hc * GB, nh = da_imin(GB, G - hc * GB);
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    int seq;
    const int pos = da_row(b, row, seq);
    const int L = pos + 1;
    if (L <= 0) {  // no visible keys: out = 0, lse = -inf (block-uniform)
        if (split == 0) {
            for (int i = tid; i < nh * HD; i += DA_THREADS) out[row * os + static_cast<long long>(h0) * HD + i] = 0.0f;
            if (lse && tid < nh) lse[static_cast<long long>(row) * n_heads + h0 + tid] = -INFINITY;
        }
        return;
    }
    const int chunk = da_chunk(L, S), ns = (L + chunk - 1) / chunk;
    if (split >= ns) return;
    const int kb = split * chunk, ke = da_imin(L, kb + chunk);

    for (int i = tid; i < GB * HD; i += DA_THREADS) {
        const int g = i / HD;
        Qs[i] = g < nh ? q[row * qs + static_cast<long long>(h0 + g) * HD + (i % HD)] : 0.0f;
    }
    if (tid < GB) { m_s[tid] = -INFINITY; l_s[tid] = 0.0f; corr[tid] = 1.0f; }
    float acc[HPV];
    #pragma unroll
    for (int j = 0; j < HPV; ++j) acc[j] = 0.0f;
    const CT* kp = reinterpret_cast<const CT*>(c.k);
    const CT* vp = reinterpret_cast<const CT*>(c.v);
    const int d = tid % HD, gp = tid / HD;        // P.V mapping: dim d, heads gp + NG*j
    const int sk = tid % DA_KT, sg = tid / DA_KT; // score mapping: key sk, heads sg + 2*j

    for (int k0 = kb; k0 < ke; k0 += DA_KT) {
        const int nk = da_imin(DA_KT, ke - k0);
        __syncthreads();  // previous tile consumed; orders the Q / state init on the first pass
        if (tid < DA_KT) koff[tid] = tid < nk ? da_slot<HD>(c, seq, k0 + tid, kh) : 0;
        __syncthreads();
        #pragma unroll
        for (int i = tid; i < DA_KT * (HD / 8); i += DA_THREADS) {
            const int r = i / (HD / 8), c8 = (i % (HD / 8)) * 8;
            float f[8];
            if (r < nk) {
                da_ld8(kp + koff[r] + c8, f);
            } else {
                #pragma unroll
                for (int e = 0; e < 8; ++e) f[e] = 0.0f;
            }
            float4 a, bb;
            a.x = f[0]; a.y = f[1]; a.z = f[2]; a.w = f[3];
            bb.x = f[4]; bb.y = f[5]; bb.z = f[6]; bb.w = f[7];
            float4* dst = reinterpret_cast<float4*>(Ks + r * LDK + c8);
            dst[0] = a;
            dst[1] = bb;
        }
        __syncthreads();
        {
            float s[HPS];
            #pragma unroll
            for (int j = 0; j < HPS; ++j) s[j] = 0.0f;
            const float* kr = Ks + sk * LDK;
            #pragma unroll 4
            for (int dd = 0; dd < HD; dd += 4) {
                const float4 kv = *reinterpret_cast<const float4*>(kr + dd);
                #pragma unroll
                for (int j = 0; j < HPS; ++j) {
                    const float4 qv = *reinterpret_cast<const float4*>(Qs + (sg + 2 * j) * HD + dd);
                    s[j] += kv.x * qv.x + kv.y * qv.y + kv.z * qv.z + kv.w * qv.w;
                }
            }
            #pragma unroll
            for (int j = 0; j < HPS; ++j) {
                const int g = sg + 2 * j;
                Ps[g * DA_KT + sk] = (sk < nk && g < nh) ? s[j] * sl2 : -INFINITY;
            }
        }
        __syncthreads();
        for (int g = warp; g < GB; g += DA_THREADS / 32) {  // warp-uniform head loop
            float* pr = Ps + g * DA_KT;
            if (g >= nh) {
                pr[lane] = 0.0f; pr[lane + 32] = 0.0f;
                if (lane == 0) corr[g] = 1.0f;
                continue;
            }
            const float x0 = pr[lane], x1 = pr[lane + 32];
            float mt = fmaxf(x0, x1);
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) mt = fmaxf(mt, __shfl_xor_sync(0xffffffffu, mt, off));
            const float mo = m_s[g], mn = fmaxf(mo, mt);  // mt finite: key k0 is always valid
            const float p0 = exp2f(x0 - mn), p1 = exp2f(x1 - mn);
            float ps = p0 + p1;
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) ps += __shfl_xor_sync(0xffffffffu, ps, off);
            pr[lane] = p0;
            pr[lane + 32] = p1;
            __syncwarp();  // every lane has read m_s[g] / l_s[g] before lane 0 updates them
            if (lane == 0) {
                const float cr = exp2f(mo - mn);
                corr[g] = cr;
                l_s[g] = l_s[g] * cr + ps;
                m_s[g] = mn;
            }
        }
        __syncthreads();
        #pragma unroll
        for (int j = 0; j < HPV; ++j) {
            const int g = gp + NG * j;
            if (g < GB) acc[j] *= corr[g];
        }
        // V streamed from global: issue 8 independent loads before the FMAs (keeps 8 rows in flight).
        int kk = 0;
        for (; kk + 8 <= nk; kk += 8) {
            float vv[8];
            #pragma unroll
            for (int u = 0; u < 8; ++u) vv[u] = da_ld(vp + koff[kk + u] + d);
            #pragma unroll
            for (int u = 0; u < 8; ++u) {
                #pragma unroll
                for (int j = 0; j < HPV; ++j) {
                    const int g = gp + NG * j;
                    if (g < GB) acc[j] += Ps[g * DA_KT + kk + u] * vv[u];
                }
            }
        }
        for (; kk < nk; ++kk) {
            const float vv = da_ld(vp + koff[kk] + d);
            #pragma unroll
            for (int j = 0; j < HPV; ++j) {
                const int g = gp + NG * j;
                if (g < GB) acc[j] += Ps[g * DA_KT + kk] * vv;
            }
        }
    }
    // m_s / l_s are final: written before the last tile's P.V barrier.
    #pragma unroll
    for (int j = 0; j < HPV; ++j) {
        const int g = gp + NG * j;
        if (g >= nh) continue;
        const int h = h0 + g;
        if (ns == 1) {
            out[row * os + static_cast<long long>(h) * HD + d] = acc[j] / l_s[g];
            if (lse && d == 0) lse[static_cast<long long>(row) * n_heads + h] = (m_s[g] + log2f(l_s[g])) * MMA_LN2;
        } else {
            const size_t pi = static_cast<size_t>(row * n_heads + h) * S + split;
            opart[pi * HD + d] = acc[j];
            if (d == 0) { mlpart[2 * pi] = m_s[g]; mlpart[2 * pi + 1] = l_s[g]; }
        }
    }
}

// Merge split partials. grid (n_q, n_heads), any block size.
__global__ void __launch_bounds__(DA_THREADS) da_combine_kernel(DaRows b, int hd, int n_heads, int S, const float* __restrict__ opart,
                                  const float* __restrict__ mlpart, float* __restrict__ out, long long os,
                                  float* __restrict__ lse) {
    const int row = blockIdx.x, h = blockIdx.y;
    int seq;
    const int L = da_row(b, row, seq) + 1;
    if (L <= 0) return;
    const int chunk = da_chunk(L, S), ns = (L + chunk - 1) / chunk;
    if (ns <= 1) return;  // written directly by the decode kernel
    const size_t base = static_cast<size_t>(row * n_heads + h) * S;
    float M = -INFINITY;
    for (int s = 0; s < ns; ++s) M = fmaxf(M, mlpart[2 * (base + s)]);
    float Ls = 0.0f;
    for (int s = 0; s < ns; ++s) Ls += exp2f(mlpart[2 * (base + s)] - M) * mlpart[2 * (base + s) + 1];
    const float inv = 1.0f / Ls;
    for (int dd = threadIdx.x; dd < hd; dd += blockDim.x) {
        float a = 0.0f;
        for (int s = 0; s < ns; ++s) a += exp2f(mlpart[2 * (base + s)] - M) * opart[(base + s) * hd + dd];
        out[row * os + static_cast<long long>(h) * hd + dd] = a * inv;
    }
    if (lse && threadIdx.x == 0) lse[static_cast<long long>(row) * n_heads + h] = (M + log2f(Ls)) * MMA_LN2;
}

// ------------------------------------------------------------------ prefill (tensor cores) ----
template <int HD>
constexpr size_t da_prefill_smem() {
    return sizeof(uint16_t) * 2 * MMA_TILE * (HD + MMA_PAD) + MMA_TILE * sizeof(long long);
}

template <int HD, class CT>
__global__ void __launch_bounds__(MMA_THREADS) da_prefill_mma_kernel(
    DaKv c, DaRows b, const float* __restrict__ q, long long qs, float* __restrict__ out, long long os,
    float* __restrict__ lse, int n_heads, float sl2) {
    constexpr int LD = HD + MMA_PAD, KC = HD / 16, ND = HD / 8;
    HSF_MMA_DYN_SMEM(da_smem);
    uint16_t* Ks = reinterpret_cast<uint16_t*>(da_smem);
    uint16_t* Vs = Ks + MMA_TILE * LD;
    long long* koff = reinterpret_cast<long long*>(Vs + MMA_TILE * LD);

    const int seq = blockIdx.y / n_heads, h = blockIdx.y % n_heads;
    const int qt = static_cast<int>(gridDim.x) - 1 - static_cast<int>(blockIdx.x);  // late (heavy) tiles first
    const int qb = b.cu_q ? b.cu_q[seq] : seq;
    const int ql = b.cu_q ? b.cu_q[seq + 1] - qb : 1;
    const int q0 = qt * MMA_TILE;
    if (q0 >= ql) return;  // block-uniform
    const int pos0 = b.kv_len[seq] - ql;
    if (pos0 < 0) return;  // contract violation (kv_len < rows): leave outputs untouched
    const int kh = h / (n_heads / c.kvh);
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
    const int nrows = da_imin(MMA_TILE, ql - q0);

    // Stage Q (f32 -> bf16) through the K buffer; keep its fragments in registers.
    for (int idx = tid; idx < MMA_TILE * (HD / 4); idx += MMA_THREADS) {
        const int r = idx / (HD / 4), cc = (idx % (HD / 4)) * 4;
        float4 f;
        if (r < nrows) {
            f = *reinterpret_cast<const float4*>(q + static_cast<long long>(qb + q0 + r) * qs + static_cast<long long>(h) * HD + cc);
        } else {
            f.x = f.y = f.z = f.w = 0.0f;
        }
        uint2 w2;
        w2.x = mma_pack(f.x, f.y);
        w2.y = mma_pack(f.z, f.w);
        *reinterpret_cast<uint2*>(Ks + r * LD + cc) = w2;
    }
    __syncthreads();
    const int wr = warp * 16;
    uint32_t qf[KC][4];
    #pragma unroll
    for (int kc = 0; kc < KC; ++kc) mma_load_a<LD>(qf[kc], Ks, wr, kc, g, t);

    float o[ND][4];
    #pragma unroll
    for (int nd = 0; nd < ND; ++nd) o[nd][0] = o[nd][1] = o[nd][2] = o[nd][3] = 0.0f;
    float m0 = -INFINITY, m1 = -INFINITY, l0 = 0.0f, l1 = 0.0f;
    const int lr0 = q0 + wr + g, lr1 = lr0 + 8;                 // rows within the sequence's chunk
    const int pr0 = pos0 + da_imin(lr0, ql - 1), pr1 = pos0 + da_imin(lr1, ql - 1);  // padded rows clamped
    const int kend = pos0 + q0 + nrows;                         // keys [0, kend) are visible to this tile
    const int nkt = (kend + MMA_TILE - 1) / MMA_TILE;
    const CT* kp = reinterpret_cast<const CT*>(c.k);
    const CT* vp = reinterpret_cast<const CT*>(c.v);

    for (int kt = 0; kt < nkt; ++kt) {
        __syncthreads();  // previous K/V tile (or staged Q) consumed
        if (tid < MMA_TILE) {
            const int key = kt * MMA_TILE + tid;
            koff[tid] = key < kend ? da_slot<HD>(c, seq, key, kh) : -1;
        }
        __syncthreads();
        for (int idx = tid; idx < MMA_TILE * (HD / 8); idx += MMA_THREADS) {
            const int r = idx / (HD / 8), c8 = (idx % (HD / 8)) * 8;
            const long long ko = koff[r];
            uint4 wk, wv;
            if (ko >= 0) {
                wk = da_ld8_bf(kp + ko + c8);
                wv = da_ld8_bf(vp + ko + c8);
            } else {
                wk.x = wk.y = wk.z = wk.w = 0u;
                wv = wk;
            }
            *reinterpret_cast<uint4*>(Ks + r * LD + c8) = wk;
            *reinterpret_cast<uint4*>(Vs + r * LD + c8) = wv;
        }
        __syncthreads();

        float s[8][4];
        #pragma unroll
        for (int nt = 0; nt < 8; ++nt) s[nt][0] = s[nt][1] = s[nt][2] = s[nt][3] = 0.0f;
        #pragma unroll
        for (int kc = 0; kc < KC; ++kc) {
            #pragma unroll
            for (int nt = 0; nt < 8; ++nt) {
                const uint16_t* kq = Ks + (nt * 8 + g) * LD + kc * 16 + 2 * t;
                mma_bf16_16816(s[nt], qf[kc], mma_ld32(kq), mma_ld32(kq + 8));
            }
        }
        float mx0 = m0, mx1 = m1;
        #pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            #pragma unroll
            for (int e = 0; e < 4; ++e) {
                const int key = kt * MMA_TILE + nt * 8 + 2 * t + (e & 1);
                s[nt][e] = key > ((e < 2) ? pr0 : pr1) ? -INFINITY : s[nt][e] * sl2;
            }
            mx0 = fmaxf(mx0, fmaxf(s[nt][0], s[nt][1]));
            mx1 = fmaxf(mx1, fmaxf(s[nt][2], s[nt][3]));
        }
        // Finite after the first tile (key 0 <= every row's position); later tiles may be fully masked
        // for some rows, which then keep their old max.
        mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, 1));
        mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, 2));
        mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, 1));
        mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, 2));
        const float c0 = exp2f(m0 - mx0), c1 = exp2f(m1 - mx1);
        m0 = mx0;
        m1 = mx1;
        float rs0 = 0.0f, rs1 = 0.0f;
        #pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            s[nt][0] = exp2f(s[nt][0] - mx0);
            s[nt][1] = exp2f(s[nt][1] - mx0);
            s[nt][2] = exp2f(s[nt][2] - mx1);
            s[nt][3] = exp2f(s[nt][3] - mx1);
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
            const uint16_t* vq = Vs + (kc2 * 16 + 2 * t) * LD + g;
            #pragma unroll
            for (int nd = 0; nd < ND; ++nd) {
                mma_bf16_16816(o[nd], pa, mma_ld_pair(vq + nd * 8, LD), mma_ld_pair(vq + 8 * LD + nd * 8, LD));
            }
        }
    }

    l0 += __shfl_xor_sync(0xffffffffu, l0, 1);
    l0 += __shfl_xor_sync(0xffffffffu, l0, 2);
    l1 += __shfl_xor_sync(0xffffffffu, l1, 1);
    l1 += __shfl_xor_sync(0xffffffffu, l1, 2);
    const float inv0 = 1.0f / l0, inv1 = 1.0f / l1;
    if (lr0 < ql) {
        float* op = out + static_cast<long long>(qb + lr0) * os + static_cast<long long>(h) * HD + 2 * t;
        #pragma unroll
        for (int nd = 0; nd < ND; ++nd) {
            float2 w2; w2.x = o[nd][0] * inv0; w2.y = o[nd][1] * inv0;
            *reinterpret_cast<float2*>(op + nd * 8) = w2;
        }
        if (lse && t == 0) lse[static_cast<long long>(qb + lr0) * n_heads + h] = (m0 + log2f(l0)) * MMA_LN2;
    }
    if (lr1 < ql) {
        float* op = out + static_cast<long long>(qb + lr1) * os + static_cast<long long>(h) * HD + 2 * t;
        #pragma unroll
        for (int nd = 0; nd < ND; ++nd) {
            float2 w2; w2.x = o[nd][2] * inv1; w2.y = o[nd][3] * inv1;
            *reinterpret_cast<float2*>(op + nd * 8) = w2;
        }
        if (lse && t == 0) lse[static_cast<long long>(qb + lr1) * n_heads + h] = (m1 + log2f(l1)) * MMA_LN2;
    }
}

// grid (n_pages, 2): y = 0 copies K pages, y = 1 V pages. page_bytes % 16 == 0.
__global__ void __launch_bounds__(256) da_copy_pages_kernel(char* k, char* v, const int* __restrict__ src, const int* __restrict__ dst,
                                     long long page_bytes) {
    char* base = blockIdx.y ? v : k;
    const uint4* s = reinterpret_cast<const uint4*>(base + src[blockIdx.x] * page_bytes);
    uint4* o = reinterpret_cast<uint4*>(base + dst[blockIdx.x] * page_bytes);
    for (long long i = threadIdx.x; i < page_bytes / 16; i += blockDim.x) o[i] = s[i];
}

// ------------------------------------------------------------------ sampling ----
// Philox4x32-10 (Salmon et al., Random123): counter c, key (k0, k1).
__host__ __device__ inline uint32_t da_mulhilo(uint32_t a, uint32_t b, uint32_t* hi) {
    const uint64_t p = static_cast<uint64_t>(a) * b;
    *hi = static_cast<uint32_t>(p >> 32);
    return static_cast<uint32_t>(p);
}
__host__ __device__ inline void da_philox(uint32_t (&c)[4], uint32_t k0, uint32_t k1) {
    for (int r = 0; r < 10; ++r) {
        uint32_t hi0, hi1;
        const uint32_t lo0 = da_mulhilo(0xD2511F53u, c[0], &hi0);
        const uint32_t lo1 = da_mulhilo(0xCD9E8D57u, c[2], &hi1);
        const uint32_t n0 = hi1 ^ c[1] ^ k0, n2 = hi0 ^ c[3] ^ k1;
        c[0] = n0; c[1] = lo1; c[2] = n2; c[3] = lo0;
        k0 += 0x9E3779B9u;
        k1 += 0xBB67AE85u;
    }
}
constexpr uint32_t DA_PHILOX_TAG = 0x48534631u;  // counter word 3 ("HSF1")
// 32 random bits -> uniform in (0, 1) with 24-bit resolution.
__host__ __device__ inline float da_u01(uint32_t r) { return (static_cast<float>(r >> 8) + 0.5f) * 5.9604644775390625e-8f; }

// Order-preserving float -> uint32 (after NaN -> -inf and -0 -> +0 cleaning).
__device__ __forceinline__ uint32_t da_ord(float f) {
    const uint32_t u = __float_as_uint(f);
    return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}
// Strict total order: larger key = earlier (higher z, then lower id).
__device__ __forceinline__ unsigned long long da_key(float z, int i) {
    return (static_cast<unsigned long long>(da_ord(z)) << 32) | (0xFFFFFFFFu - static_cast<uint32_t>(i));
}
__device__ __forceinline__ float da_clean(float x) { return x != x ? -INFINITY : x + 0.0f; }
__device__ __forceinline__ bool da_better(float a, int ia, float b, int ib) { return a > b || (a == b && ia < ib); }

struct DaRowZ {
    const float* L;
    const uint32_t* bm;
    float invT, rp;
    bool pen;
    __device__ __forceinline__ float raw(int i) const { return da_clean(L[i]); }
    __device__ __forceinline__ float z(int i) const {
        float l = raw(i);
        if (pen && ((bm[i >> 5] >> (i & 31)) & 1u)) l = l > 0.0f ? l / rp : l * rp;
        return l * invT + 0.0f;
    }
};

__device__ __forceinline__ float da_bmax(float v, float* red) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, off));
    if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = v;
    __syncthreads();
    float r = red[0];
    for (int w = 1; w < static_cast<int>(blockDim.x >> 5); ++w) r = fmaxf(r, red[w]);
    __syncthreads();
    return r;
}
__device__ __forceinline__ float da_bsum(float v, float* red) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
    if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = v;
    __syncthreads();
    float r = red[0];
    for (int w = 1; w < static_cast<int>(blockDim.x >> 5); ++w) r += red[w];
    __syncthreads();
    return r;
}
__device__ __forceinline__ void da_bargmax(float& v, int& i, float* redf, int* redi) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const float ov = __shfl_xor_sync(0xffffffffu, v, off);
        const int oi = __shfl_xor_sync(0xffffffffu, i, off);
        if (da_better(ov, oi, v, i)) { v = ov; i = oi; }
    }
    if ((threadIdx.x & 31) == 0) { redf[threadIdx.x >> 5] = v; redi[threadIdx.x >> 5] = i; }
    __syncthreads();
    v = redf[0]; i = redi[0];
    for (int w = 1; w < static_cast<int>(blockDim.x >> 5); ++w)
        if (da_better(redf[w], redi[w], v, i)) { v = redf[w]; i = redi[w]; }
    __syncthreads();
}
// Deterministic (integer) block sum through one shared u64 slot.
__device__ __forceinline__ unsigned long long da_bsum_u64(unsigned long long v, unsigned long long* slot) {
    if (threadIdx.x == 0) *slot = 0ull;
    __syncthreads();
    if (v) atomicAdd(slot, v);
    __syncthreads();
    const unsigned long long r = *slot;
    __syncthreads();
    return r;
}

constexpr float DA_FX_SCALE = 1099511627776.0f;  // 2^40: fixed-point probability mass units
__device__ __forceinline__ unsigned long long da_fx(float z, float mz) {
    return static_cast<unsigned long long>(expf(z - mz) * DA_FX_SCALE);
}

// Threshold T with |{i : key_i >= T}| == k (1 <= k < V): radix select, 8-bit digits from the top.
__device__ unsigned long long da_radix_topk(const DaRowZ& R, int V, int k, unsigned* cnt, unsigned long long* misc) {
    unsigned long long prefix = 0ull;
    unsigned need = static_cast<unsigned>(k);
    for (int shift = 56; shift >= 0; shift -= 8) {
        for (int i = threadIdx.x; i < 256; i += blockDim.x) cnt[i] = 0u;
        __syncthreads();
        const unsigned long long hm = shift == 56 ? 0ull : (~0ull << (shift + 8));
        for (int i = threadIdx.x; i < V; i += blockDim.x) {
            const unsigned long long key = da_key(R.z(i), i);
            if ((key & hm) == prefix) atomicAdd(&cnt[(key >> shift) & 255u], 1u);
        }
        __syncthreads();
        if (threadIdx.x == 0) {
            unsigned before = 0u;
            int sel = 0;
            for (int bb = 255; bb >= 0; --bb) {
                if (before + cnt[bb] >= need) { sel = bb; break; }
                before += cnt[bb];
            }
            need -= before;
            prefix |= static_cast<unsigned long long>(sel) << shift;
            misc[0] = prefix; misc[1] = need; misc[2] = cnt[sel] == need ? 1ull : 0ull;
        }
        __syncthreads();
        prefix = misc[0];
        need = static_cast<unsigned>(misc[1]);
        const bool done = misc[2] != 0ull;
        __syncthreads();
        if (done) break;  // every element of the selected region is kept: T = region minimum
    }
    return prefix;
}

// Smallest key T such that the fixed-point mass of {candidates with key >= T} reaches `target`
// (requires total candidate mass >= target >= 1). Candidates: key >= Kk and z - mz >= lmin.
__device__ unsigned long long da_radix_mass(const DaRowZ& R, int V, unsigned long long Kk, float mz, float lmin,
                                            unsigned long long target, unsigned* cnt, unsigned long long* mass,
                                            unsigned long long* misc) {
    unsigned long long prefix = 0ull, rem = target;
    for (int shift = 56; shift >= 0; shift -= 8) {
        for (int i = threadIdx.x; i < 256; i += blockDim.x) { cnt[i] = 0u; mass[i] = 0ull; }
        __syncthreads();
        const unsigned long long hm = shift == 56 ? 0ull : (~0ull << (shift + 8));
        for (int i = threadIdx.x; i < V; i += blockDim.x) {
            const float z = R.z(i);
            const unsigned long long key = da_key(z, i);
            if (key >= Kk && (z - mz) >= lmin && (key & hm) == prefix) {
                const unsigned bin = static_cast<unsigned>((key >> shift) & 255u);
                atomicAdd(&cnt[bin], 1u);
                const unsigned long long f = da_fx(z, mz);
                if (f) atomicAdd(&mass[bin], f);
            }
        }
        __syncthreads();
        if (threadIdx.x == 0) {
            unsigned long long before = 0ull;
            int sel = -1, last = 0;
            for (int bb = 255; bb >= 0; --bb) {
                if (!cnt[bb]) continue;
                last = bb;
                if (before + mass[bb] >= rem) { sel = bb; break; }
                before += mass[bb];
            }
            if (sel < 0) { sel = last; before -= mass[last]; }  // rounding guard: take the region's last bin
            rem -= before;
            prefix |= static_cast<unsigned long long>(sel) << shift;
            misc[0] = prefix; misc[1] = rem; misc[2] = cnt[sel] == 1u ? 1ull : 0ull;
        }
        __syncthreads();
        prefix = misc[0];
        rem = misc[1];
        const bool done = misc[2] != 0ull;
        __syncthreads();
        if (done) break;
    }
    return prefix;
}

struct DaSampleArgs {
    const float* logits;
    long long ls;
    int V;
    float temperature, top_p, min_p, rep;
    int top_k;
    uint32_t seed_lo, seed_hi;
    const int* hist;
    int hstride;
    const int* hlen;
    const int* stream;
    const int* step;
    int* tok;
    float* lp;
    float* lps;
    int* kept;
};

inline size_t da_sample_smem(int V, bool pen) {
    return 256 * sizeof(unsigned long long) + 4 * sizeof(unsigned long long) + 256 * sizeof(unsigned) +
           32 * sizeof(float) + 32 * sizeof(int) + (pen ? static_cast<size_t>((V + 31) / 32) * sizeof(uint32_t) : 0);
}

// One block per row; any blockDim that is a multiple of 32 (<= 1024). __launch_bounds__(1024) caps the
// register count at 64 so 1024-thread launches always fit the register file.
__global__ void __launch_bounds__(1024) da_sample_kernel(DaSampleArgs a) {
    HSF_MMA_DYN_SMEM(da_smem);
    unsigned long long* mass = reinterpret_cast<unsigned long long*>(da_smem);
    unsigned long long* misc = mass + 256;
    unsigned* cnt = reinterpret_cast<unsigned*>(misc + 4);
    float* redf = reinterpret_cast<float*>(cnt + 256);
    int* redi = reinterpret_cast<int*>(redf + 32);
    uint32_t* bm = reinterpret_cast<uint32_t*>(redi + 32);

    const int row = blockIdx.x, tid = threadIdx.x, NT = blockDim.x, V = a.V;
    const bool greedy = !(a.temperature > 0.0f);
    const bool pen = !greedy && a.hist && a.hlen && a.rep != 1.0f && a.rep > 0.0f;
    DaRowZ R{a.logits + row * a.ls, bm, greedy ? 1.0f : 1.0f / a.temperature, a.rep, pen};
    if (pen) {
        for (int i = tid; i < (V + 31) / 32; i += NT) bm[i] = 0u;
        __syncthreads();
        const int n = a.hlen[row];
        const int* hr = a.hist + static_cast<long long>(row) * a.hstride;
        for (int j = tid; j < n; j += NT) {
            const int tk = hr[j];
            if (tk >= 0 && tk < V) atomicOr(&bm[tk >> 5], 1u << (tk & 31));
        }
        __syncthreads();
    }
    // Pass A: max of the raw tempered logits (policy log-prob), max z, greedy argmax.
    float mr = -INFINITY, mz = -INFINITY, gb = -INFINITY;
    int gi = INT_MAX;
    for (int i = tid; i < V; i += NT) {
        const float l = R.raw(i);
        mr = fmaxf(mr, l * R.invT + 0.0f);
        if (greedy) {
            if (da_better(l, i, gb, gi)) { gb = l; gi = i; }
        } else {
            mz = fmaxf(mz, R.z(i));
        }
    }
    mr = da_bmax(mr, redf);
    if (greedy) da_bargmax(gb, gi, redf, redi); else mz = da_bmax(mz, redf);
    // Pass B: partition function of the raw tempered logits.
    float zr = 0.0f;
    if (mr > -INFINITY)
        for (int i = tid; i < V; i += NT) zr += expf(R.raw(i) * R.invT + 0.0f - mr);
    zr = da_bsum(zr, redf);
    const float lzr = mr > -INFINITY ? mr + logf(zr) : INFINITY;  // log sum exp
    if (greedy || mz == -INFINITY) {  // block-uniform
        if (tid == 0) {
            const int tk = greedy && gi != INT_MAX ? gi : 0;
            a.tok[row] = tk;
            if (a.lp) a.lp[row] = R.raw(tk) * R.invT + 0.0f - lzr;
            if (a.lps) a.lps[row] = greedy ? 0.0f : -INFINITY;
            if (a.kept) a.kept[row] = greedy ? 1 : 0;
        }
        return;
    }
    // Top-k threshold over the total order.
    unsigned long long Kk = 0ull;
    if (a.top_k > 0 && a.top_k < V) Kk = da_radix_topk(R, V, a.top_k, cnt, misc);
    const float lmin = a.min_p > 0.0f ? logf(a.min_p) : -INFINITY;
    // Top-p: target = top_p * mass(top-k set) (CPU: probs normalized over the top-k set), cumulated
    // over the min-p survivors in order; if they never reach it, all survivors are kept.
    unsigned long long Kp = 0ull;
    if (a.top_p < 1.0f) {
        unsigned long long sk = 0ull, sc = 0ull;
        for (int i = tid; i < V; i += NT) {
            const float z = R.z(i);
            if (da_key(z, i) >= Kk) {
                const unsigned long long f = da_fx(z, mz);
                sk += f;
                if ((z - mz) >= lmin) sc += f;
            }
        }
        sk = da_bsum_u64(sk, &misc[3]);
        sc = da_bsum_u64(sc, &misc[3]);
        double tg = static_cast<double>(a.top_p > 0.0f ? a.top_p : 0.0f) * static_cast<double>(sk);
        unsigned long long target = static_cast<unsigned long long>(tg);
        if (static_cast<double>(target) < tg) ++target;  // ceil: cum >= top_p
        if (target < 1ull) target = 1ull;
        if (sc >= target) Kp = da_radix_mass(R, V, Kk, mz, lmin, target, cnt, mass, misc);
    }
    const unsigned long long Kt = Kk > Kp ? Kk : Kp;
    // Final pass: Gumbel-max over the kept set (Philox stream per row), kept mass and count.
    const uint32_t st = a.stream ? static_cast<uint32_t>(a.stream[row]) : static_cast<uint32_t>(row);
    const uint32_t sp = a.step ? static_cast<uint32_t>(a.step[row]) : 0u;
    float best = -INFINITY, sw = 0.0f;
    int besti = INT_MAX, kc = 0;
    for (int qd = tid; qd * 4 < V; qd += NT) {
        uint32_t ctr[4] = {static_cast<uint32_t>(qd), st, sp, DA_PHILOX_TAG};
        da_philox(ctr, a.seed_lo, a.seed_hi);
        #pragma unroll
        for (int e = 0; e < 4; ++e) {
            const int i = qd * 4 + e;
            if (i >= V) break;
            const float z = R.z(i);
            if (da_key(z, i) >= Kt && (z - mz) >= lmin) {
                const float zz = z - mz;
                sw += expf(zz);
                ++kc;
                const float gv = zz - logf(-logf(da_u01(ctr[e])));
                if (da_better(gv, i, best, besti)) { best = gv; besti = i; }
            }
        }
    }
    sw = da_bsum(sw, redf);
    float kcf = da_bsum(static_cast<float>(kc), redf);  // exact for counts < 2^24
    da_bargmax(best, besti, redf, redi);
    if (tid == 0) {
        const int tk = besti == INT_MAX ? 0 : besti;
        a.tok[row] = tk;
        if (a.lp) a.lp[row] = R.raw(tk) * R.invT + 0.0f - lzr;
        if (a.lps) a.lps[row] = (R.z(tk) - mz) - logf(sw);
        if (a.kept) a.kept[row] = static_cast<int>(kcf);
    }
}

__global__ void __launch_bounds__(1024) da_token_lp_kernel(const float* __restrict__ logits, long long ls, int V, const int* __restrict__ tokens,
                                   float invT, float* __restrict__ out) {
    HSF_MMA_DYN_SMEM(da_smem);
    float* redf = reinterpret_cast<float*>(da_smem);
    const int row = blockIdx.x;
    DaRowZ R{logits + row * ls, nullptr, invT, 1.0f, false};
    float m = -INFINITY;
    for (int i = threadIdx.x; i < V; i += blockDim.x) m = fmaxf(m, R.raw(i) * invT + 0.0f);
    m = da_bmax(m, redf);
    float s = 0.0f;
    if (m > -INFINITY)
        for (int i = threadIdx.x; i < V; i += blockDim.x) s += expf(R.raw(i) * invT + 0.0f - m);
    s = da_bsum(s, redf);
    if (threadIdx.x == 0) {
        const int tk = tokens[row];
        out[row] = (tk >= 0 && tk < V) ? R.raw(tk) * invT + 0.0f - (m + logf(s)) : -INFINITY;
    }
}

// ============================================================ host side ====
#ifndef HSF_ATTN_SIM
// Launch stream: the TU defines DA_STREAM (helium_decode.cu: the calling thread's current stream, helium_stream.h).
#ifndef DA_STREAM
#define DA_STREAM 0
#endif
#define DA_LAUNCH(K, G, B, S, ...) K<<<G, B, S, DA_STREAM>>>(__VA_ARGS__)
inline void* da_dmalloc(size_t n) { void* p = nullptr; return cudaMalloc(&p, n ? n : 4) == cudaSuccess ? p : nullptr; }
inline void da_dfree(void* p) { if (p) cudaFree(p); }
inline void da_h2d(void* d, const void* h, size_t n) { cudaMemcpyAsync(d, h, n, cudaMemcpyHostToDevice, DA_STREAM); cudaStreamSynchronize(DA_STREAM); }
inline void da_d2h(void* h, const void* d, size_t n) { cudaMemcpyAsync(h, d, n, cudaMemcpyDeviceToHost, DA_STREAM); cudaStreamSynchronize(DA_STREAM); }
inline bool da_sync() {
    cudaError_t e = cudaDeviceSynchronize();
    if (e == cudaSuccess) e = cudaGetLastError();
    if (e != cudaSuccess) std::fprintf(stderr, "[helium_decode] CUDA error %d (%s)\n", static_cast<int>(e), cudaGetErrorString(e));
    return e == cudaSuccess;
}
inline int da_cc_major() {
    static int cc = -1;
    if (cc < 0) {
        cc = 0;
        int n = 0, dev = 0, major = 0;
        if (cudaGetDeviceCount(&n) == cudaSuccess && n > 0 && cudaGetDevice(&dev) == cudaSuccess &&
            cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess) cc = major;
    }
    return cc;
}
inline bool da_mma_ok() { return da_cc_major() >= 8; }
inline int da_num_sms() {
    static int n = -1;
    if (n < 0) {
        int dev = 0, v = 0;
        // 16 == cudaDevAttrMultiProcessorCount (spelled numerically so the clang check stub needs no enumerator)
        n = (cudaGetDevice(&dev) == cudaSuccess && cudaDeviceGetAttribute(&v, cudaDevAttrMultiProcessorCount, dev) == cudaSuccess && v > 0) ? v : 108;
    }
    return n;
}
#endif
#define DA_K(...) __VA_ARGS__

inline bool da_pow2(int x) { return x > 0 && (x & (x - 1)) == 0; }
inline int da_log2i(int x) { int s = 0; while ((1 << s) < x) ++s; return s; }
inline bool da_hd_ok(int hd) { return hd == 16 || hd == 32 || hd == 64 || hd == 128; }
inline bool da_cache_ok(const HsfKvCache& c) {
    return c.k && c.v && c.block_table && c.bt_stride > 0 && da_pow2(c.page_size) && c.page_size <= 1024 &&
           c.n_kv_heads > 0 && da_hd_ok(c.head_dim) && (c.dtype == HSF_KV_BF16 || c.dtype == HSF_KV_F32 || c.dtype == HSF_KV_FP8);
}
inline bool da_batch_ok(const HsfAttnBatch& b) {
    return b.n_seqs >= 0 && b.n_q >= 0 && b.kv_len && (b.cu_q || b.n_q == b.n_seqs) && b.max_q >= 1;
}
inline DaKv da_kv(const HsfKvCache& c) {
    DaKv k;
    k.k = static_cast<char*>(c.k); k.v = static_cast<char*>(c.v);
    k.bt = c.block_table; k.bt_stride = c.bt_stride;
    k.page_shift = da_log2i(c.page_size); k.kvh = c.n_kv_heads;
    return k;
}
inline DaRows da_rows(const HsfAttnBatch& b) {
    DaRows r;
    r.n_seqs = b.n_seqs; r.n_q = b.n_q; r.max_q = b.max_q; r.kv_len = b.kv_len; r.cu_q = b.cu_q;
    return r;
}
inline int da_pick_gb(int G) { return G <= 4 ? 4 : G <= 8 ? 8 : 16; }
inline size_t da_attn_ws_bytes(int n_q, int nh, int hd, int S) {
    return S <= 1 ? 0 : static_cast<size_t>(n_q) * nh * S * (hd + 2) * sizeof(float);
}
// Enough blocks for ~4 per SM, but each split keeps >= 4 key tiles (256 keys).
inline int da_pick_splits(int n_q, int nh, int kvh, int max_len, int sms) {
    if (n_q <= 0 || kvh <= 0 || nh < kvh) return 1;
    const int G = nh / kvh, GB = da_pick_gb(G);
    const long long base = static_cast<long long>(n_q) * kvh * ((G + GB - 1) / GB);
    long long s = (4LL * sms + base - 1) / base;
    const long long cap = (static_cast<long long>(max_len) + 4 * DA_KT - 1) / (4 * DA_KT);
    if (s > cap) s = cap;
    if (s > DA_MAX_SPLITS) s = DA_MAX_SPLITS;
    return s < 1 ? 1 : static_cast<int>(s);
}

template <int HD>
inline void da_rope_launch(float* x, long long rs, const DaRows& r, int nh, const float* w, float eps, const float* invf) {
    const long long warps = static_cast<long long>(r.n_q) * nh;
    if (warps <= 0) return;
    DA_LAUNCH(DA_K(da_rope_norm_kernel<HD>), dim3(static_cast<unsigned>((warps + 7) / 8)), 256, 0, x, rs, r, nh, w, eps, invf);
}
inline int da_rope_norm(float* x, long long rs, const HsfAttnBatch& b, int nh, int hd, const float* w, float eps, const float* invf) {
    if (!x || !invf || !da_batch_ok(b) || nh <= 0 || !da_hd_ok(hd) || rs < static_cast<long long>(nh) * hd) return -1;
    const DaRows r = da_rows(b);
    switch (hd) {
        case 16: da_rope_launch<16>(x, rs, r, nh, w, eps, invf); break;
        case 32: da_rope_launch<32>(x, rs, r, nh, w, eps, invf); break;
        case 64: da_rope_launch<64>(x, rs, r, nh, w, eps, invf); break;
        default: da_rope_launch<128>(x, rs, r, nh, w, eps, invf); break;
    }
    return 1;
}

template <int HD, class CT>
inline void da_append_launch(const DaKv& kv, const DaRows& r, const float* k, long long ks, const float* v, long long vs,
                             const float* w, float eps, const float* invf) {
    const long long warps = static_cast<long long>(r.n_q) * kv.kvh;
    if (warps <= 0) return;
    DA_LAUNCH(DA_K(da_append_kernel<HD, CT>), dim3(static_cast<unsigned>((warps + 7) / 8)), 256, 0, kv, r, k, ks, v, vs, w, eps, invf);
}
template <class CT>
inline void da_append_hd(int hd, const DaKv& kv, const DaRows& r, const float* k, long long ks, const float* v, long long vs,
                         const float* w, float eps, const float* invf) {
    switch (hd) {
        case 16: da_append_launch<16, CT>(kv, r, k, ks, v, vs, w, eps, invf); break;
        case 32: da_append_launch<32, CT>(kv, r, k, ks, v, vs, w, eps, invf); break;
        case 64: da_append_launch<64, CT>(kv, r, k, ks, v, vs, w, eps, invf); break;
        default: da_append_launch<128, CT>(kv, r, k, ks, v, vs, w, eps, invf); break;
    }
}
inline int da_kv_append(const HsfKvCache& c, const HsfAttnBatch& b, const float* k, long long ks, const float* v, long long vs,
                        const float* w, float eps, const float* invf) {
    const long long row = static_cast<long long>(c.n_kv_heads) * c.head_dim;
    if (!da_cache_ok(c) || !da_batch_ok(b) || !k || !v || !invf || ks < row || vs < row) return -1;
    const DaKv kv = da_kv(c);
    const DaRows r = da_rows(b);
    if (c.dtype == HSF_KV_BF16) da_append_hd<uint16_t>(c.head_dim, kv, r, k, ks, v, vs, w, eps, invf);
    else if (c.dtype == HSF_KV_FP8) da_append_hd<uint8_t>(c.head_dim, kv, r, k, ks, v, vs, w, eps, invf);
    else da_append_hd<float>(c.head_dim, kv, r, k, ks, v, vs, w, eps, invf);
    return 1;
}

template <int HD, class CT>
inline void da_rope_append_launch(float* q, long long qs, int nh, const float* qw, const DaKv& kv, const DaRows& r, const float* k, long long ks,
                                  const float* v, long long vs, const float* kw, float eps, const float* invf) {
    const long long warps = static_cast<long long>(r.n_q) * (nh + kv.kvh);
    if (warps <= 0) return;
    DA_LAUNCH(DA_K(da_rope_append_kernel<HD, CT>), dim3(static_cast<unsigned>((warps + 7) / 8)), 256, 0, q, qs, nh, qw, kv, r, k, ks, v, vs, kw,
              eps, invf);
}
template <class CT>
inline void da_rope_append_hd(int hd, float* q, long long qs, int nh, const float* qw, const DaKv& kv, const DaRows& r, const float* k, long long ks,
                              const float* v, long long vs, const float* kw, float eps, const float* invf) {
    switch (hd) {
        case 16: da_rope_append_launch<16, CT>(q, qs, nh, qw, kv, r, k, ks, v, vs, kw, eps, invf); break;
        case 32: da_rope_append_launch<32, CT>(q, qs, nh, qw, kv, r, k, ks, v, vs, kw, eps, invf); break;
        case 64: da_rope_append_launch<64, CT>(q, qs, nh, qw, kv, r, k, ks, v, vs, kw, eps, invf); break;
        default: da_rope_append_launch<128, CT>(q, qs, nh, qw, kv, r, k, ks, v, vs, kw, eps, invf); break;
    }
}
// q rope/norm in place + K/V append in ONE launch (same results as da_rope_norm + da_kv_append).
inline int da_rope_append(float* q, long long qs, int nh, const float* qw, const HsfKvCache& c, const HsfAttnBatch& b, const float* k, long long ks,
                          const float* v, long long vs, const float* kw, float eps, const float* invf) {
    const long long row = static_cast<long long>(c.n_kv_heads) * c.head_dim;
    if (!q || nh <= 0 || qs < static_cast<long long>(nh) * c.head_dim) return -1;
    if (!da_cache_ok(c) || !da_batch_ok(b) || !k || !v || !invf || ks < row || vs < row) return -1;
    const DaKv kv = da_kv(c);
    const DaRows r = da_rows(b);
    if (c.dtype == HSF_KV_BF16) da_rope_append_hd<uint16_t>(c.head_dim, q, qs, nh, qw, kv, r, k, ks, v, vs, kw, eps, invf);
    else if (c.dtype == HSF_KV_FP8) da_rope_append_hd<uint8_t>(c.head_dim, q, qs, nh, qw, kv, r, k, ks, v, vs, kw, eps, invf);
    else da_rope_append_hd<float>(c.head_dim, q, qs, nh, qw, kv, r, k, ks, v, vs, kw, eps, invf);
    return 1;
}

inline int da_copy_pages(const HsfKvCache& c, const int* src, const int* dst, int n) {
    if (!da_cache_ok(c) || n < 0 || (n > 0 && (!src || !dst))) return -1;
    if (n == 0) return 1;
    const long long pb = static_cast<long long>(c.n_kv_heads) * c.page_size * c.head_dim * (c.dtype == HSF_KV_FP8 ? 1 : c.dtype == HSF_KV_BF16 ? 2 : 4);
    DA_LAUNCH(da_copy_pages_kernel, dim3(static_cast<unsigned>(n), 2), 256, 0, static_cast<char*>(c.k), static_cast<char*>(c.v), src, dst, pb);
    return 1;
}

struct DaAttnArgs {
    DaKv kv;
    DaRows r;
    const float* q; long long qs;
    float* out; long long os;
    float* lse;
    int nh;
    float sl2;
};

template <class CT, int HD, int GB>
inline void da_decode_t(const DaAttnArgs& A, int hchunks, int S, float* op, float* ml) {
    const dim3 grid(static_cast<unsigned>(A.r.n_q), static_cast<unsigned>(A.kv.kvh * hchunks), static_cast<unsigned>(S));
    constexpr size_t smem = da_decode_smem<HD, GB>();
    DA_LAUNCH(DA_K(da_decode_kernel<HD, GB, CT>), grid, DA_THREADS, smem, A.kv, A.r, A.q, A.qs, A.out, A.os,
              A.lse, A.nh, hchunks, A.sl2, S, op, ml);
}
template <class CT, int HD>
inline void da_decode_gb(const DaAttnArgs& A, int GB, int hchunks, int S, float* op, float* ml) {
    if (GB == 4) da_decode_t<CT, HD, 4>(A, hchunks, S, op, ml);
    else if (GB == 8) da_decode_t<CT, HD, 8>(A, hchunks, S, op, ml);
    else da_decode_t<CT, HD, 16>(A, hchunks, S, op, ml);
}
template <class CT>
inline void da_decode_hd(int hd, const DaAttnArgs& A, int GB, int hchunks, int S, float* op, float* ml) {
    switch (hd) {
        case 16: da_decode_gb<CT, 16>(A, GB, hchunks, S, op, ml); break;
        case 32: da_decode_gb<CT, 32>(A, GB, hchunks, S, op, ml); break;
        case 64: da_decode_gb<CT, 64>(A, GB, hchunks, S, op, ml); break;
        default: da_decode_gb<CT, 128>(A, GB, hchunks, S, op, ml); break;
    }
}

inline bool da_attn_args(const HsfKvCache& c, const HsfAttnBatch& b, const float* q, long long qs, float* out, long long os,
                         float* lse, int nh, float scale, DaAttnArgs& A) {
    const long long row = static_cast<long long>(nh) * c.head_dim;
    if (!da_cache_ok(c) || !da_batch_ok(b) || !q || !out || nh <= 0 || nh % c.n_kv_heads || qs < row || os < row) return false;
    A.kv = da_kv(c); A.r = da_rows(b);
    A.q = q; A.qs = qs; A.out = out; A.os = os; A.lse = lse; A.nh = nh;
    A.sl2 = scale * MMA_LOG2E;
    return true;
}

inline int da_decode(const HsfKvCache& c, const HsfAttnBatch& b, const float* q, long long qs, float* out, long long os,
                     float* lse, int nh, float scale, int S, void* ws, size_t ws_bytes) {
    DaAttnArgs A;
    if (!da_attn_args(c, b, q, qs, out, os, lse, nh, scale, A) || S < 1 || S > DA_MAX_SPLITS) return -1;
    if (b.n_q > 0 && (static_cast<long long>(c.n_kv_heads) * ((nh / c.n_kv_heads + DA_GB_MAX - 1) / DA_GB_MAX) > 65535)) return -1;
    if (b.n_q == 0) return 1;
    if (S > 1 && (!ws || ws_bytes < da_attn_ws_bytes(b.n_q, nh, c.head_dim, S))) return -1;
    const int G = nh / c.n_kv_heads, GB = da_pick_gb(G), hchunks = (G + GB - 1) / GB;
    float* op = S > 1 ? static_cast<float*>(ws) : nullptr;
    float* ml = S > 1 ? op + static_cast<size_t>(b.n_q) * nh * S * c.head_dim : nullptr;
    if (c.dtype == HSF_KV_BF16) da_decode_hd<uint16_t>(c.head_dim, A, GB, hchunks, S, op, ml);
    else if (c.dtype == HSF_KV_FP8) da_decode_hd<uint8_t>(c.head_dim, A, GB, hchunks, S, op, ml);
    else da_decode_hd<float>(c.head_dim, A, GB, hchunks, S, op, ml);
    if (S > 1)
        DA_LAUNCH(da_combine_kernel, dim3(static_cast<unsigned>(b.n_q), static_cast<unsigned>(nh)), DA_THREADS, 0, A.r, c.head_dim,
                  nh, S, op, ml, out, os, lse);
    return 1;
}

template <class CT, int HD>
inline void da_prefill_t(const DaAttnArgs& A) {
    const dim3 grid(static_cast<unsigned>((A.r.max_q + MMA_TILE - 1) / MMA_TILE), static_cast<unsigned>(A.r.n_seqs * A.nh));
    DA_LAUNCH(DA_K(da_prefill_mma_kernel<HD, CT>), grid, MMA_THREADS, da_prefill_smem<HD>(), A.kv, A.r, A.q, A.qs, A.out, A.os,
              A.lse, A.nh, A.sl2);
}
// use_mma: tensor-core path allowed (caller checked sm_80+); otherwise / for other head dims, the f32
// decode kernel with one split per row.
inline int da_prefill(const HsfKvCache& c, const HsfAttnBatch& b, const float* q, long long qs, float* out, long long os,
                      float* lse, int nh, float scale, bool use_mma) {
    DaAttnArgs A;
    if (!da_attn_args(c, b, q, qs, out, os, lse, nh, scale, A)) return -1;
    if (b.n_q == 0 || b.n_seqs == 0) return 1;
    const bool mma = use_mma && (c.head_dim == 64 || c.head_dim == 128) && qs % 4 == 0 && os % 4 == 0 &&
                     static_cast<long long>(b.n_seqs) * nh <= 65535;
    if (!mma) return da_decode(c, b, q, qs, out, os, lse, nh, scale, 1, nullptr, 0);
    if (c.dtype == HSF_KV_BF16) {
        if (c.head_dim == 64) da_prefill_t<uint16_t, 64>(A); else da_prefill_t<uint16_t, 128>(A);
    } else if (c.dtype == HSF_KV_FP8) {
        if (c.head_dim == 64) da_prefill_t<uint8_t, 64>(A); else da_prefill_t<uint8_t, 128>(A);
    } else {
        if (c.head_dim == 64) da_prefill_t<float, 64>(A); else da_prefill_t<float, 128>(A);
    }
    return 1;
}

inline int da_sample(const float* logits, long long ls, int n_rows, int V, const HsfSampleParams& p, const int* hist, int hstride,
                     const int* hlen, const int* stream, const int* step, int* tok, float* lp, float* lps, int* kept, int threads) {
    if (!logits || !tok || n_rows < 0 || V <= 0 || V > DA_SAMPLE_MAX_V || ls < 0) return -1;
    if (threads == 0) threads = 1024;
    if (threads < 32 || threads > 1024 || threads % 32) return -1;
    const bool pen = p.temperature > 0.0f && hist && hlen && p.repetition_penalty != 1.0f && p.repetition_penalty > 0.0f;
    if (pen && (V > DA_SAMPLE_MAX_BITMAP_V || hstride < 0)) return -1;
    if (n_rows == 0) return 1;
    DaSampleArgs a;
    a.logits = logits; a.ls = ls; a.V = V;
    a.temperature = p.temperature; a.top_p = p.top_p; a.min_p = p.min_p; a.rep = p.repetition_penalty; a.top_k = p.top_k;
    a.seed_lo = static_cast<uint32_t>(p.seed); a.seed_hi = static_cast<uint32_t>(p.seed >> 32);
    a.hist = hist; a.hstride = hstride; a.hlen = hlen; a.stream = stream; a.step = step;
    a.tok = tok; a.lp = lp; a.lps = lps; a.kept = kept;
    DA_LAUNCH(da_sample_kernel, dim3(static_cast<unsigned>(n_rows)), threads, da_sample_smem(V, pen), a);
    return 1;
}

inline int da_token_logprobs(const float* logits, long long ls, int n_rows, int V, const int* tokens, float T, float* out, int threads = 1024) {
    if (!logits || !tokens || !out || n_rows < 0 || V <= 0 || ls < 0) return -1;
    if (n_rows == 0) return 1;
    const float invT = T > 0.0f ? 1.0f / T : 1.0f;
    DA_LAUNCH(da_token_lp_kernel, dim3(static_cast<unsigned>(n_rows)), threads, 32 * sizeof(float), logits, ls, V, tokens, invT, out);
    return 1;
}

// ------------------------------------------------------------ self-test ----
// Shared by hsf_decode_selftest (GPU) and the CPU simulator: host data -> device, run, compare against
// fp64 references.
namespace da_ref {
struct Rng {
    uint64_t s;
    explicit Rng(uint64_t x) : s(x * 0x9E3779B97F4A7C15ull + 0x632BE59BD9B4E019ull) {}
    uint32_t u32() { s ^= s << 13; s ^= s >> 7; s ^= s << 17; return static_cast<uint32_t>(s >> 16); }
    float uni() { return static_cast<float>(u32() >> 8) * (1.0f / 16777216.0f); }
    float sym(float a) { return (2.0f * uni() - 1.0f) * a; }
    float normal() {
        const double u1 = (static_cast<double>(u32() >> 8) + 0.5) / 16777216.0, u2 = uni();
        return static_cast<float>(std::sqrt(-2.0 * std::log(u1)) * std::cos(6.283185307179586 * u2));
    }
};
inline uint16_t f2bf(float x) { uint32_t u; std::memcpy(&u, &x, 4); u += 0x7FFFu + ((u >> 16) & 1u); return static_cast<uint16_t>(u >> 16); }
inline float bf2f(uint16_t b) { const uint32_t u = static_cast<uint32_t>(b) << 16; float f; std::memcpy(&f, &u, 4); return f; }
inline float bfr(float x) { return bf2f(f2bf(x)); }
// rotate-half RoPE + optional RMSNorm in f64 (angle formed in f32 like the kernel and the CPU model)
inline void norm_rope(const float* x, int hd, const float* w, float eps, int pos, const float* invf, double* y) {
    std::vector<double> t(hd);
    double ss = 0;
    for (int i = 0; i < hd; ++i) ss += static_cast<double>(x[i]) * x[i];
    const double inv = w ? 1.0 / std::sqrt(ss / hd + eps) : 1.0;
    for (int i = 0; i < hd; ++i) t[i] = w ? static_cast<double>(w[i]) * x[i] * inv : x[i];
    for (int i = 0; i < hd / 2; ++i) {
        const double ang = static_cast<double>(static_cast<float>(pos) * invf[i]);
        const double c = std::cos(ang), s = std::sin(ang);
        y[i] = t[i] * c - t[i + hd / 2] * s;
        y[i + hd / 2] = t[i + hd / 2] * c + t[i] * s;
    }
}
struct Err {
    double num = 0, den = 0;
    void add(double got, double ref) { num = std::max(num, std::fabs(got - ref)); den = std::max(den, std::fabs(ref)); }
    double rel() const { return den > 0 ? num / den : num; }
};
}  // namespace da_ref

struct DaDevBuf {
    void* p = nullptr;
    DaDevBuf() = default;
    DaDevBuf(const DaDevBuf&) = delete;
    DaDevBuf& operator=(const DaDevBuf&) = delete;
    ~DaDevBuf() { da_dfree(p); }
    template <class T> T* alloc(size_t n) { da_dfree(p); p = da_dmalloc(n * sizeof(T)); return static_cast<T*>(p); }
    template <class T> T* up(const std::vector<T>& v) { T* d = alloc<T>(v.size()); if (d) da_h2d(d, v.data(), v.size() * sizeof(T)); return d; }
};
template <class T> inline std::vector<T> da_down(const T* d, size_t n) {
    std::vector<T> v(n);
    da_d2h(v.data(), d, n * sizeof(T));
    return v;
}

struct DaAttnCfg {
    int dtype, hd, nh, kvh, ps;
    std::vector<int> lens;   // final cache length per sequence
    std::vector<int> qlens;  // prefill chunk rows per sequence (<= lens)
    int splits;              // explicit split count to test besides 1 and auto
};

// errs (max-accumulated): [0] rope q rel, [1] K f32 rel, [2] V f32 abs, [3] K bf16 rel, [4] V bf16 abs,
// [5] decode rel, [6] decode lse abs, [7] split consistency, [8] prefill simt rel, [9] prefill mma rel,
// [10] prefill mma lse abs, [11] page copy mismatches. Returns false on allocation failure.
inline bool da_selftest_attn(uint64_t seed, const DaAttnCfg& cf, bool mma, double* e) {
    using namespace da_ref;
    Rng rng(seed);
    const int n = static_cast<int>(cf.lens.size()), hd = cf.hd, nh = cf.nh, kvh = cf.kvh, ps = cf.ps;
    const bool bf = cf.dtype == HSF_KV_BF16;
    const bool fp8 = cf.dtype == HSF_KV_FP8;
    const size_t esz = fp8 ? 1 : bf ? 2 : 4;
    // ---- page tables: shuffled page ids ----
    int maxp = 0, total = 0;
    for (int L : cf.lens) { maxp = std::max(maxp, (L + ps - 1) / ps); total += (L + ps - 1) / ps; }
    const int spare = 3, num_pages = total + spare, bts = maxp + 1;
    std::vector<int> perm(num_pages);
    for (int i = 0; i < num_pages; ++i) perm[i] = i;
    for (int i = num_pages - 1; i > 0; --i) std::swap(perm[i], perm[rng.u32() % (i + 1)]);
    std::vector<int> bt(static_cast<size_t>(n) * bts, -1);
    int next = 0;
    for (int s = 0; s < n; ++s)
        for (int p = 0; p < (cf.lens[s] + ps - 1) / ps; ++p) bt[static_cast<size_t>(s) * bts + p] = perm[next++];
    const size_t pool = static_cast<size_t>(num_pages) * kvh * ps * hd;
    auto kidx = [&](int s, int pos, int kh) {
        return ((static_cast<size_t>(bt[static_cast<size_t>(s) * bts + pos / ps]) * kvh + kh) * ps + pos % ps) * hd;
    };
    std::vector<float> invf(hd / 2), kn(hd), qn(hd);
    for (int i = 0; i < hd / 2; ++i) invf[i] = 1.0f / std::pow(10000.0f, static_cast<float>(2 * i) / hd);
    for (int i = 0; i < hd; ++i) { kn[i] = 1.0f + rng.sym(0.3f); qn[i] = 1.0f + rng.sym(0.3f); }
    const float eps = 1e-6f, scale = 1.0f / std::sqrt(static_cast<float>(hd));

    DaDevBuf bK, bV, bBT, bInv, bKn, bQn, bKr, bVr, bLen, bCu, bQ, bO, bL, bWs, bQp, bOp, bLp, bCuP, bSrc, bDst;
    char* dK = bK.alloc<char>(pool * esz);
    char* dV = bV.alloc<char>(pool * esz);
    const int* dBT = bBT.up(bt);
    const float* dInv = bInv.up(invf);
    const float* dKn = bKn.up(kn);
    const float* dQn = bQn.up(qn);
    if (!dK || !dV || !dBT || !dInv || !dKn || !dQn) return false;
    HsfKvCache c{};
    c.k = dK; c.v = dV; c.block_table = dBT; c.bt_stride = bts; c.page_size = ps; c.n_kv_heads = kvh; c.head_dim = hd; c.dtype = cf.dtype;

    // ---- append every token of every sequence in one prefill-style call ----
    int N = 0;
    std::vector<int> cu(n + 1, 0);
    for (int s = 0; s < n; ++s) { cu[s + 1] = cu[s] + cf.lens[s]; }
    N = cu[n];
    const long long ks = static_cast<long long>(kvh) * hd + 4, vs = static_cast<long long>(kvh) * hd;
    std::vector<float> kr(static_cast<size_t>(N) * ks), vr(static_cast<size_t>(N) * vs);
    for (auto& x : kr) x = rng.normal();
    for (auto& x : vr) x = rng.normal();
    const float* dKr = bKr.up(kr);
    const float* dVr = bVr.up(vr);
    const int* dLen = bLen.up(cf.lens);
    const int* dCu = bCu.up(cu);
    if (!dKr || !dVr || !dLen || !dCu) return false;
    int maxl = 1;
    for (int L : cf.lens) maxl = std::max(maxl, L);
    HsfAttnBatch ball{n, N, maxl, 0, dLen, dCu};
    if (da_kv_append(c, ball, dKr, ks, dVr, vs, dKn, eps, dInv) != 1 || !da_sync()) return false;
    std::vector<float> Kd(pool), Vd(pool);
    {
        if (bf) {
            std::vector<uint16_t> k16 = da_down(reinterpret_cast<const uint16_t*>(dK), pool), v16 = da_down(reinterpret_cast<const uint16_t*>(dV), pool);
            for (size_t i = 0; i < pool; ++i) { Kd[i] = bf2f(k16[i]); Vd[i] = bf2f(v16[i]); }
        } else if (fp8) {
            std::vector<uint8_t> k8 = da_down(reinterpret_cast<const uint8_t*>(dK), pool), v8 = da_down(reinterpret_cast<const uint8_t*>(dV), pool);
            for (size_t i = 0; i < pool; ++i) { Kd[i] = fp8_e4m3fn_to_f32(k8[i]); Vd[i] = fp8_e4m3fn_to_f32(v8[i]); }
        } else {
            Kd = da_down(reinterpret_cast<const float*>(dK), pool);
            Vd = da_down(reinterpret_cast<const float*>(dV), pool);
        }
        Err ek;
        double ev = 0;
        std::vector<double> y(hd);
        for (int s = 0; s < n; ++s)
            for (int pos = 0; pos < cf.lens[s]; ++pos)
                for (int kh = 0; kh < kvh; ++kh) {
                    const size_t r = static_cast<size_t>(cu[s] + pos);
                    norm_rope(&kr[r * ks + static_cast<size_t>(kh) * hd], hd, kn.data(), eps, pos, invf.data(), y.data());
                    const size_t o = kidx(s, pos, kh);
                    for (int d = 0; d < hd; ++d) {
                        ek.add(Kd[o + d], y[d]);
                        const float vref = vr[r * vs + static_cast<size_t>(kh) * hd + d];
                        const float vq = fp8 ? fp8_e4m3fn_to_f32(f32_to_fp8_e4m3fn(vref)) : (bf ? bfr(vref) : vref);
                        ev = std::max(ev, static_cast<double>(std::fabs(Vd[o + d] - vq)));
                    }
                }
        if (fp8) {
            if (ek.rel() >= 0.15) e[3] = std::max(e[3], ek.rel());
            e[4] = std::max(e[4], ev);
        } else {
            e[bf ? 3 : 1] = std::max(e[bf ? 3 : 1], ek.rel());
            e[bf ? 4 : 2] = std::max(e[bf ? 4 : 2], ev);
        }
    }

    // ---- decode: q norm + RoPE in place, attention with 1 / auto / explicit splits ----
    const long long qs = static_cast<long long>(nh) * hd + 4, os = static_cast<long long>(nh) * hd + 8;
    std::vector<float> qr(static_cast<size_t>(n) * qs);
    for (auto& x : qr) x = rng.normal();
    float* dQ = bQ.up(qr);
    float* dO = bO.alloc<float>(static_cast<size_t>(n) * os);
    float* dL = bL.alloc<float>(static_cast<size_t>(n) * nh);
    if (!dQ || !dO || !dL) return false;
    HsfAttnBatch bdec{n, n, 1, 0, dLen, nullptr};
    if (da_rope_norm(dQ, qs, bdec, nh, hd, dQn, eps, dInv) != 1 || !da_sync()) return false;
    std::vector<float> qg = da_down(dQ, static_cast<size_t>(n) * qs);
    {
        Err eq;
        std::vector<double> y(hd);
        for (int s = 0; s < n; ++s)
            for (int h = 0; h < nh; ++h) {
                norm_rope(&qr[static_cast<size_t>(s) * qs + static_cast<size_t>(h) * hd], hd, qn.data(), eps, cf.lens[s] - 1, invf.data(), y.data());
                for (int d = 0; d < hd; ++d) eq.add(qg[static_cast<size_t>(s) * qs + static_cast<size_t>(h) * hd + d], y[d]);
            }
        e[0] = std::max(e[0], eq.rel());
    }
    {   // fused q rope + K/V append (decode): appending each sequence's last K/V row again must leave the cache
        // bit-identical (same math) and q must match da_rope_norm exactly; any mismatch poisons e[0].
        std::vector<float> kd(static_cast<size_t>(n) * ks), vd(static_cast<size_t>(n) * vs);
        for (int s = 0; s < n; ++s) {
            const size_t r = static_cast<size_t>(cu[s] + cf.lens[s] - 1);
            std::copy(kr.begin() + r * ks, kr.begin() + (r + 1) * ks, kd.begin() + static_cast<size_t>(s) * ks);
            std::copy(vr.begin() + r * vs, vr.begin() + (r + 1) * vs, vd.begin() + static_cast<size_t>(s) * vs);
        }
        DaDevBuf bQf, bKd, bVd;
        float* dQf = bQf.up(qr);
        const float* dKd = bKd.up(kd);
        const float* dVd = bVd.up(vd);
        if (!dQf || !dKd || !dVd) return false;
        if (da_rope_append(dQf, qs, nh, dQn, c, bdec, dKd, ks, dVd, vs, dKn, eps, dInv) != 1 || !da_sync()) return false;
        std::vector<float> qf = da_down(dQf, static_cast<size_t>(n) * qs);
        double dq = 0;
        for (size_t i = 0; i < qf.size(); ++i) dq = std::max(dq, static_cast<double>(std::fabs(qf[i] - qg[i])));
        std::vector<float> K2(pool), V2(pool);
        if (bf) {
            std::vector<uint16_t> k16 = da_down(reinterpret_cast<const uint16_t*>(dK), pool), v16 = da_down(reinterpret_cast<const uint16_t*>(dV), pool);
            for (size_t i = 0; i < pool; ++i) { K2[i] = bf2f(k16[i]); V2[i] = bf2f(v16[i]); }
        } else if (fp8) {
            std::vector<uint8_t> k8 = da_down(reinterpret_cast<const uint8_t*>(dK), pool), v8 = da_down(reinterpret_cast<const uint8_t*>(dV), pool);
            for (size_t i = 0; i < pool; ++i) { K2[i] = fp8_e4m3fn_to_f32(k8[i]); V2[i] = fp8_e4m3fn_to_f32(v8[i]); }
        } else {
            K2 = da_down(reinterpret_cast<const float*>(dK), pool);
            V2 = da_down(reinterpret_cast<const float*>(dV), pool);
        }
        double dc = 0, mq = 1e-30;  // only slots in use are compared (free pages hold arbitrary bits)
        for (int s = 0; s < n; ++s)
            for (int pos = 0; pos < cf.lens[s]; ++pos)
                for (int kh = 0; kh < kvh; ++kh) {
                    const size_t o = kidx(s, pos, kh);
                    for (int d = 0; d < hd; ++d)
                        dc = std::max(dc, std::max(std::fabs(static_cast<double>(K2[o + d]) - Kd[o + d]), std::fabs(static_cast<double>(V2[o + d]) - Vd[o + d])));
                }
        for (float x : qg) mq = std::max(mq, static_cast<double>(std::fabs(x)));
        // identical math in both paths; allow last-bit differences from instruction scheduling only
        if (dq > 1e-6 * mq || dc > 1e-2 || !(dq == dq)) e[0] = 1.0;
    }
    // f64 attention of one row against the downloaded cache. rq: round q (and K/V for f32 caches) to bf16.
    auto ref_row = [&](const float* q, int s, int pos, bool rq, std::vector<double>& out, std::vector<double>& lse) {
        const int G = nh / kvh;
        out.assign(static_cast<size_t>(nh) * hd, 0.0);
        lse.assign(nh, 0.0);
        std::vector<double> sc(pos + 1);
        for (int h = 0; h < nh; ++h) {
            const int kh = h / G;
            double m = -INFINITY;
            for (int j = 0; j <= pos; ++j) {
                const size_t o = kidx(s, j, kh);
                double dot = 0;
                for (int d = 0; d < hd; ++d) {
                    const double qv = rq ? bfr(q[h * hd + d]) : q[h * hd + d];
                    const double kv = rq ? bfr(Kd[o + d]) : Kd[o + d];
                    dot += qv * kv;
                }
                sc[j] = dot * scale;
                m = std::max(m, sc[j]);
            }
            double sum = 0;
            for (int j = 0; j <= pos; ++j) { sc[j] = std::exp(sc[j] - m); sum += sc[j]; }
            for (int j = 0; j <= pos; ++j) {
                const size_t o = kidx(s, j, kh);
                for (int d = 0; d < hd; ++d) out[static_cast<size_t>(h) * hd + d] += sc[j] / sum * (rq ? bfr(Vd[o + d]) : Vd[o + d]);
            }
            lse[h] = m + std::log(sum);
        }
    };
    std::vector<std::vector<double>> dref(n), dlse(n);
    for (int s = 0; s < n; ++s) ref_row(&qg[static_cast<size_t>(s) * qs], s, cf.lens[s] - 1, false, dref[s], dlse[s]);
    const int Sauto = std::max(2, da_pick_splits(n, nh, kvh, maxl, 108));
    const int Ss[3] = {1, Sauto, cf.splits};
    std::vector<float> out1;
    for (int si = 0; si < 3; ++si) {
        const int S = Ss[si];
        const size_t wsb = da_attn_ws_bytes(n, nh, hd, S);
        void* ws = wsb ? bWs.alloc<char>(wsb) : nullptr;
        if (wsb && !ws) return false;
        if (da_decode(c, bdec, dQ, qs, dO, os, dL, nh, scale, S, ws, wsb) != 1 || !da_sync()) return false;
        std::vector<float> og = da_down(dO, static_cast<size_t>(n) * os), lg = da_down(dL, static_cast<size_t>(n) * nh);
        Err eo;
        double el = 0;
        for (int s = 0; s < n; ++s)
            for (int h = 0; h < nh; ++h) {
                for (int d = 0; d < hd; ++d) eo.add(og[static_cast<size_t>(s) * os + static_cast<size_t>(h) * hd + d], dref[s][static_cast<size_t>(h) * hd + d]);
                el = std::max(el, std::fabs(lg[static_cast<size_t>(s) * nh + h] - dlse[s][h]));
            }
        e[5] = std::max(e[5], eo.rel());
        e[6] = std::max(e[6], el);
        if (si == 0) out1 = og;
        else {
            Err ec;
            for (int s = 0; s < n; ++s)
                for (int i = 0; i < nh * hd; ++i) ec.add(og[static_cast<size_t>(s) * os + i], out1[static_cast<size_t>(s) * os + i]);
            e[7] = std::max(e[7], ec.rel());
        }
    }

    // ---- chunked prefill: the last qlens[s] positions of each sequence ----
    std::vector<int> cuq(n + 1, 0);
    int maxq = 1;
    for (int s = 0; s < n; ++s) { cuq[s + 1] = cuq[s] + cf.qlens[s]; maxq = std::max(maxq, cf.qlens[s]); }
    const int NQ = cuq[n];
    const long long pqs = static_cast<long long>(nh) * hd, pos_ = static_cast<long long>(nh) * hd + 4;
    std::vector<float> qp(static_cast<size_t>(NQ) * pqs);
    for (auto& x : qp) x = rng.normal();
    const float* dQp = bQp.up(qp);
    float* dOp = bOp.alloc<float>(static_cast<size_t>(NQ) * pos_ + 4);
    float* dLp = bLp.alloc<float>(static_cast<size_t>(NQ) * nh + 4);
    const int* dCuP = bCuP.up(cuq);
    if (!dQp || !dOp || !dLp || !dCuP) return false;
    HsfAttnBatch bpre{n, NQ, maxq, 0, dLen, dCuP};
    for (int pass = 0; pass < 2; ++pass) {
        const bool use_mma = pass == 1;
        if (use_mma && (!mma || (hd != 64 && hd != 128))) continue;
        if (da_prefill(c, bpre, dQp, pqs, dOp, pos_, dLp, nh, scale, use_mma) != 1 || !da_sync()) return false;
        std::vector<float> og = da_down(dOp, static_cast<size_t>(NQ) * pos_), lg = da_down(dLp, static_cast<size_t>(NQ) * nh);
        Err eo;
        double el = 0;
        std::vector<double> ro, rl;
        for (int s = 0; s < n; ++s)
            for (int r = cuq[s]; r < cuq[s + 1]; ++r) {
                const int pos = cf.lens[s] - cf.qlens[s] + (r - cuq[s]);
                ref_row(&qp[static_cast<size_t>(r) * pqs], s, pos, use_mma, ro, rl);
                for (int h = 0; h < nh; ++h) {
                    for (int d = 0; d < hd; ++d) eo.add(og[static_cast<size_t>(r) * pos_ + static_cast<size_t>(h) * hd + d], ro[static_cast<size_t>(h) * hd + d]);
                    el = std::max(el, std::fabs(lg[static_cast<size_t>(r) * nh + h] - rl[h]));
                }
            }
        if (use_mma) {
            e[9] = std::max(e[9], eo.rel());
            e[10] = std::max(e[10], el);
        } else {
            e[8] = std::max(e[8], eo.rel());
            e[6] = std::max(e[6], el);
        }
    }

    // ---- page copy: sequence 0's first pages -> the spare pages ----
    {
        const int np = std::min(spare, (cf.lens[0] + ps - 1) / ps);
        std::vector<int> src(np), dst(np);
        for (int i = 0; i < np; ++i) { src[i] = bt[i]; dst[i] = perm[total + i]; }
        const int* dS = bSrc.up(src);
        const int* dD = bDst.up(dst);
        if (!dS || !dD) return false;
        if (da_copy_pages(c, dS, dD, np) != 1 || !da_sync()) return false;
        std::vector<unsigned char> kb = da_down(reinterpret_cast<const unsigned char*>(dK), pool * esz);
        std::vector<unsigned char> vb = da_down(reinterpret_cast<const unsigned char*>(dV), pool * esz);
        const size_t pb = static_cast<size_t>(kvh) * ps * hd * esz;
        double bad = 0;
        for (int i = 0; i < np; ++i)
            for (size_t j = 0; j < pb; ++j) {
                bad += kb[static_cast<size_t>(dst[i]) * pb + j] != kb[static_cast<size_t>(src[i]) * pb + j];
                bad += vb[static_cast<size_t>(dst[i]) * pb + j] != vb[static_cast<size_t>(src[i]) * pb + j];
            }
        e[11] += bad;
    }
    return true;
}

// ---- sampling reference (same float formulas as the kernel for z, f64 for masses) ----
struct DaSampleRef {
    std::vector<int> kept;   // final candidate set (index order)
    bool ambiguous = false;  // a top-p / min-p boundary within rounding distance
    int greedy = 0;
    double lzr = 0;          // log partition of raw tempered logits
    float mz = 0;
    std::vector<float> z;
};
inline DaSampleRef da_ref_sample(const float* l, int V, const HsfSampleParams& p, const int* hist, int hn) {
    DaSampleRef R;
    const bool greedy = !(p.temperature > 0.0f);
    const float invT = greedy ? 1.0f : 1.0f / p.temperature;
    auto clean = [](float x) { return x != x ? -INFINITY : x + 0.0f; };
    std::vector<char> pen(V, 0);
    if (!greedy && hist && p.repetition_penalty != 1.0f)
        for (int j = 0; j < hn; ++j) if (hist[j] >= 0 && hist[j] < V) pen[hist[j]] = 1;
    R.z.resize(V);
    float mr = -INFINITY;
    for (int i = 0; i < V; ++i) {
        const float raw = clean(l[i]);
        mr = std::max(mr, raw * invT + 0.0f);
        float x = raw;
        if (pen[i]) x = x > 0.0f ? x / p.repetition_penalty : x * p.repetition_penalty;
        R.z[i] = x * invT + 0.0f;
        if (clean(l[i]) > clean(l[R.greedy])) R.greedy = i;
    }
    double zr = 0;
    for (int i = 0; i < V; ++i) zr += std::exp(static_cast<double>(clean(l[i]) * invT + 0.0f) - mr);
    R.lzr = mr + std::log(zr);
    if (greedy) { R.kept = {R.greedy}; return R; }
    std::vector<int> ord(V);
    for (int i = 0; i < V; ++i) ord[i] = i;
    std::sort(ord.begin(), ord.end(), [&](int a, int b) { return R.z[a] > R.z[b] || (R.z[a] == R.z[b] && a < b); });
    const float mz = R.z[ord[0]];
    R.mz = mz;
    int nk = (p.top_k > 0 && p.top_k < V) ? p.top_k : V;
    const float lmin = p.min_p > 0.0f ? std::log(p.min_p) : -INFINITY;
    std::vector<int> cand;
    double sk = 0;
    for (int j = 0; j < nk; ++j) {
        const int i = ord[j];
        const double w = std::exp(static_cast<double>(R.z[i] - mz));
        sk += w;
        const float dz = R.z[i] - mz;
        if (p.min_p > 0.0f && std::fabs(static_cast<double>(dz) - lmin) < 1e-5) R.ambiguous = true;
        if (dz >= lmin) cand.push_back(i);
    }
    size_t keep = cand.size();
    if (p.top_p < 1.0f) {
        const double target = static_cast<double>(p.top_p) * sk;
        double cum = 0;
        for (size_t j = 0; j < cand.size(); ++j) {
            cum += std::exp(static_cast<double>(R.z[cand[j]] - mz));
            if (std::fabs(cum - target) < 1e-5 * sk) R.ambiguous = true;
            if (cum >= target) { keep = j + 1; break; }
        }
    }
    cand.resize(keep);
    std::sort(cand.begin(), cand.end());
    R.kept = cand;
    return R;
}

inline bool da_selftest_sample(uint64_t seed, int threads, int chi_rows, double* e /*[9]: kat, greedy, kept, outside, mismatch, lp, tlp, chi2, det*/) {
    using namespace da_ref;
    Rng rng(seed);
    // Philox known answers (Random123 kat_vectors).
    {
        uint32_t c0[4] = {0, 0, 0, 0};
        da_philox(c0, 0, 0);
        uint32_t c1[4] = {0xffffffffu, 0xffffffffu, 0xffffffffu, 0xffffffffu};
        da_philox(c1, 0xffffffffu, 0xffffffffu);
        const uint32_t w0[4] = {0x6627e8d5u, 0xe169c58du, 0xbc57ac4cu, 0x9b00dbd8u};
        const uint32_t w1[4] = {0x408f276du, 0x41c83b0eu, 0xa20bc7c6u, 0x6d5451fdu};
        for (int i = 0; i < 4; ++i) e[0] += (c0[i] != w0[i]) + (c1[i] != w1[i]);
    }
    const int V = 3001, R = 6;
    HsfSampleParams P[7];
    for (auto& x : P) { x = HsfSampleParams{}; x.temperature = 1.0f; x.top_k = 0; x.top_p = 1.0f; x.min_p = 0.0f; x.repetition_penalty = 1.0f; x.seed = 0x1234567890ABCDEFull ^ seed; }
    P[0].temperature = 0.0f;
    P[1].temperature = 0.7f; P[1].top_k = 40;
    P[2].temperature = 1.0f; P[2].top_p = 0.9f;
    P[3].temperature = 1.3f; P[3].min_p = 0.05f;
    P[4].temperature = 0.7f; P[4].top_k = 40; P[4].top_p = 0.95f; P[4].min_p = 0.05f; P[4].repetition_penalty = 1.05f;
    P[5].temperature = 0.9f; P[5].top_p = 0.8f; P[5].min_p = 0.02f; P[5].repetition_penalty = 1.3f;
    P[6].temperature = 0.8f; P[6].top_k = 5;
    const int HS = 40;
    DaDevBuf bl, bh, bhl, bst, bsp, bt, blp, blps, bk, bt2, blp2;
    for (int pi = 0; pi < 7; ++pi) {
        std::vector<float> lg(static_cast<size_t>(R) * V);
        for (auto& x : lg) x = rng.normal() * 3.0f;
        // special rows: 0 = exact ties (max twice; equal values around the top-k threshold), 1 = all equal
        for (int i = 0; i < V; ++i) lg[i] = std::floor(lg[i]);
        lg[10] = lg[500] = 40.0f;
        if (pi == 5 || pi == 6) for (int i = 0; i < V; ++i) lg[static_cast<size_t>(V) + i] = 0.5f;
        lg[static_cast<size_t>(2) * V + 7] = NAN;                      // NaN -> -inf
        lg[static_cast<size_t>(2) * V + 8] = -INFINITY;
        std::vector<int> hist(static_cast<size_t>(R) * HS), hl(R), st(R), sp(R);
        for (int r = 0; r < R; ++r) {
            hl[r] = static_cast<int>(rng.u32() % (HS + 1));
            for (int j = 0; j < HS; ++j) hist[static_cast<size_t>(r) * HS + j] = j % 3 == 0 && j > 0 ? hist[static_cast<size_t>(r) * HS + j - 1] : static_cast<int>(rng.u32() % 64);  // duplicates
            st[r] = static_cast<int>(rng.u32() & 0xffff);
            sp[r] = static_cast<int>(rng.u32() & 0xff);
        }
        const float* dl = bl.up(lg);
        const int* dh = bh.up(hist);
        const int* dhl = bhl.up(hl);
        const int* dst = bst.up(st);
        const int* dsp = bsp.up(sp);
        int* dt = bt.alloc<int>(R);
        float* dlp = blp.alloc<float>(R);
        float* dlps = blps.alloc<float>(R);
        int* dk = bk.alloc<int>(R);
        if (!dl || !dh || !dhl || !dst || !dsp || !dt || !dlp || !dlps || !dk) return false;
        if (da_sample(dl, V, R, V, P[pi], dh, HS, dhl, dst, dsp, dt, dlp, dlps, dk, threads) != 1 || !da_sync()) return false;
        std::vector<int> tk = da_down(dt, R), kp = da_down(dk, R);
        std::vector<float> lp = da_down(dlp, R), lps = da_down(dlps, R);
        if (pi == 4) {  // determinism: same inputs -> bit-identical outputs
            int* dt2 = bt2.alloc<int>(R);
            float* dlp2 = blp2.alloc<float>(R);
            if (!dt2 || !dlp2) return false;
            if (da_sample(dl, V, R, V, P[pi], dh, HS, dhl, dst, dsp, dt2, dlp2, nullptr, nullptr, threads) != 1 || !da_sync()) return false;
            std::vector<int> tk2 = da_down(dt2, R);
            std::vector<float> lp2 = da_down(dlp2, R);
            for (int r = 0; r < R; ++r) e[8] += (tk2[r] != tk[r]) + (std::memcmp(&lp2[r], &lp[r], 4) != 0);
        }
        for (int r = 0; r < R; ++r) {
            const float* l = &lg[static_cast<size_t>(r) * V];
            DaSampleRef ref = da_ref_sample(l, V, P[pi], &hist[static_cast<size_t>(r) * HS], hl[r]);
            const int t = tk[r];
            if (t < 0 || t >= V) { e[3] += 1; continue; }
            const bool greedy = P[pi].temperature <= 0.0f;
            const float invT = greedy ? 1.0f : 1.0f / P[pi].temperature;
            auto clean = [](float x) { return x != x ? -INFINITY : x + 0.0f; };
            e[5] = std::max(e[5], std::fabs(static_cast<double>(lp[r]) - (static_cast<double>(clean(l[t]) * invT + 0.0f) - ref.lzr)));
            if (greedy) {
                e[1] += t != ref.greedy;
                e[1] += r == 0 && t != 10;  // tie: lowest id
                continue;
            }
            const bool inside = std::binary_search(ref.kept.begin(), ref.kept.end(), t);
            if (!ref.ambiguous) {
                e[2] += kp[r] != static_cast<int>(ref.kept.size());
                e[3] += !inside;
            }
            if (pi == 6 && r < 2) e[2] += kp[r] != 5;  // exact k under ties
            double sw = 0;
            for (int i : ref.kept) sw += std::exp(static_cast<double>(ref.z[i] - ref.mz));
            if (inside) e[5] = std::max(e[5], std::fabs(static_cast<double>(lps[r]) - (static_cast<double>(ref.z[t] - ref.mz) - std::log(sw))));
            // reference Gumbel-max draw with the same Philox stream and float formulas
            float best = -INFINITY;
            int bi = -1;
            for (int i : ref.kept) {
                uint32_t ctr[4] = {static_cast<uint32_t>(i / 4), static_cast<uint32_t>(st[r]), static_cast<uint32_t>(sp[r]), DA_PHILOX_TAG};
                da_philox(ctr, static_cast<uint32_t>(P[pi].seed), static_cast<uint32_t>(P[pi].seed >> 32));
                const float zz = ref.z[i] - ref.mz;
                const float gv = zz - std::log(-std::log(da_u01(ctr[i % 4])));
                if (gv > best || (gv == best && i < bi)) { best = gv; bi = i; }
            }
            if (!ref.ambiguous) e[4] += bi != t;
        }
    }
    // ---- token log-probs ----
    {
        const int TR = 5;
        std::vector<float> lg(static_cast<size_t>(TR) * V);
        for (auto& x : lg) x = rng.normal() * 4.0f;
        std::vector<int> tk(TR);
        for (auto& x : tk) x = static_cast<int>(rng.u32() % V);
        const float* dl = bl.up(lg);
        const int* dtk = bh.up(tk);
        float* dout = blp.alloc<float>(TR);
        if (!dl || !dtk || !dout) return false;
        if (da_token_logprobs(dl, V, TR, V, dtk, 0.8f, dout, threads) != 1 || !da_sync()) return false;
        std::vector<float> got = da_down(dout, TR);
        for (int r = 0; r < TR; ++r) {
            double m = -INFINITY, s = 0;
            for (int i = 0; i < V; ++i) m = std::max(m, static_cast<double>(lg[static_cast<size_t>(r) * V + i] * 1.25f));
            for (int i = 0; i < V; ++i) s += std::exp(static_cast<double>(lg[static_cast<size_t>(r) * V + i] * 1.25f) - m);
            e[6] = std::max(e[6], std::fabs(got[r] - (static_cast<double>(lg[static_cast<size_t>(r) * V + tk[r]] * 1.25f) - m - std::log(s))));
        }
    }
    // ---- distribution: chi_rows draws from one small row (row stride 0) vs the exact kept probabilities ----
    {
        const int VS = 24;
        std::vector<float> lg(VS);
        for (auto& x : lg) x = rng.normal() * 1.2f;
        HsfSampleParams q{};
        q.temperature = 1.0f; q.top_k = 16; q.top_p = 0.97f; q.min_p = 0.0f; q.repetition_penalty = 1.0f; q.seed = seed * 7919u + 1;
        const float* dl = bl.up(lg);
        int* dt = bt.alloc<int>(chi_rows);
        if (!dl || !dt) return false;
        if (da_sample(dl, 0, chi_rows, VS, q, nullptr, 0, nullptr, nullptr, nullptr, dt, nullptr, nullptr, nullptr, threads) != 1 || !da_sync()) return false;
        std::vector<int> tk = da_down(dt, chi_rows);
        DaSampleRef ref = da_ref_sample(lg.data(), VS, q, nullptr, 0);
        std::vector<double> cntv(VS, 0), pr(VS, 0);
        double sw = 0;
        for (int i : ref.kept) sw += std::exp(static_cast<double>(ref.z[i] - ref.mz));
        for (int i : ref.kept) pr[i] = std::exp(static_cast<double>(ref.z[i] - ref.mz)) / sw;
        for (int t : tk) {
            if (t < 0 || t >= VS || pr[t] == 0) { e[3] += 1; continue; }
            cntv[t] += 1;
        }
        double chi = 0;
        for (int i : ref.kept) { const double ex = chi_rows * pr[i]; chi += (cntv[i] - ex) * (cntv[i] - ex) / ex; }
        const double dof = std::max<double>(1, static_cast<double>(ref.kept.size()) - 1);
        e[7] = (chi - dof) / std::sqrt(2 * dof);
    }
    return true;
}

// Fills errs[HSF_DA_ST_N]; returns false on allocation / launch failure.
// sample_threads: block size of the sampling kernels; chi_rows: draws of the distribution test.
inline bool da_selftest_body(uint64_t seed, float* errs, bool mma, int sample_threads, int chi_rows) {
    for (int i = 0; i < HSF_DA_ST_N; ++i) errs[i] = INFINITY;
    double a[12] = {0};
    a[9] = mma ? 0.0 : -1.0;
    a[10] = mma ? 0.0 : -1.0;
    const DaAttnCfg cfgs[4] = {
        // bf16, head_dim 128, GQA 4, page 16: lengths across tile/page/split boundaries; chunk offsets.
        {HSF_KV_BF16, 128, 8, 2, 16, {1, 17, 64, 65, 300, 777}, {1, 17, 64, 1, 130, 200}, 7},
        // f32, head_dim 64, GQA 20 (head chunks 16 + 4), page 8.
        {HSF_KV_F32, 64, 20, 1, 8, {3, 129, 200}, {3, 66, 70}, 3},
        // bf16, head_dim 16 (tiny test models), GQA 2, page 4 (SIMT prefill only).
        {HSF_KV_BF16, 16, 4, 2, 4, {5, 40, 1}, {5, 33, 1}, 2},
        // fp8 (e4m3fn), head_dim 64, GQA 4, page 16 (decode + SIMT/MMA prefill + page copy).
        {HSF_KV_FP8, 64, 8, 2, 16, {1, 17, 65, 200}, {1, 17, 65, 80}, 3},
    };
    for (int i = 0; i < 4; ++i)
        if (!da_selftest_attn(seed + 101 * i, cfgs[i], mma, a)) return false;
    double sm[9] = {0};
    if (!da_selftest_sample(seed + 7, sample_threads, chi_rows, sm)) return false;
    errs[HSF_DA_ST_ROPE_Q] = static_cast<float>(a[0]);
    errs[HSF_DA_ST_APPEND_K_F32] = static_cast<float>(a[1]);
    errs[HSF_DA_ST_APPEND_V_F32] = static_cast<float>(a[2]);
    errs[HSF_DA_ST_APPEND_K_BF16] = static_cast<float>(a[3]);
    errs[HSF_DA_ST_APPEND_V_BF16] = static_cast<float>(a[4]);
    errs[HSF_DA_ST_DECODE] = static_cast<float>(a[5]);
    errs[HSF_DA_ST_DECODE_LSE] = static_cast<float>(a[6]);
    errs[HSF_DA_ST_SPLIT_CONSIST] = static_cast<float>(a[7]);
    errs[HSF_DA_ST_PREFILL_SIMT] = static_cast<float>(a[8]);
    errs[HSF_DA_ST_PREFILL_MMA] = static_cast<float>(a[9]);
    errs[HSF_DA_ST_PREFILL_LSE] = static_cast<float>(a[10]);
    errs[HSF_DA_ST_PAGE_COPY] = static_cast<float>(a[11]);
    errs[HSF_DA_ST_PHILOX_KAT] = static_cast<float>(sm[0]);
    errs[HSF_DA_ST_GREEDY_BAD] = static_cast<float>(sm[1]);
    errs[HSF_DA_ST_KEPT_BAD] = static_cast<float>(sm[2]);
    errs[HSF_DA_ST_OUTSIDE] = static_cast<float>(sm[3]);
    errs[HSF_DA_ST_TOKEN_MISMATCH] = static_cast<float>(sm[4]);
    errs[HSF_DA_ST_LOGPROB] = static_cast<float>(sm[5]);
    errs[HSF_DA_ST_TOKEN_LOGPROB] = static_cast<float>(sm[6]);
    errs[HSF_DA_ST_CHI2_Z] = static_cast<float>(sm[7]);
    errs[HSF_DA_ST_DETERMINISM] = static_cast<float>(sm[8]);
    // Pass thresholds (value must be strictly below; -1 = not applicable).
    const float tol[HSF_DA_ST_ALL_PASS] = {1e-5f, 1e-5f, 1e-30f, 5e-3f, 1e-30f, 2e-5f, 1e-4f, 1e-5f, 2e-5f, 1e-2f, 1e-3f,
                                           0.5f, 0.5f, 0.5f, 0.5f, 0.5f, 3.0f, 1e-4f, 1e-4f, 5.0f, 0.5f};
    bool ok = true;
    for (int i = 0; i < HSF_DA_ST_ALL_PASS; ++i) ok &= (errs[i] < tol[i]) || errs[i] == -1.0f;
    errs[HSF_DA_ST_ALL_PASS] = ok ? 1.0f : 0.0f;
    return true;
}
