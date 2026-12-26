// Tensor-core (mma.sync m16n8k16, BF16 inputs / FP32 accumulation) flash-attention-style causal
// GQA attention for training: forward + backward. Included by helium_cuda.cu (inside its anonymous
// namespace); it is also compiled standalone by a CPU warp simulator (HSF_ATTN_SIM) that validates
// the fragment/index logic without a GPU, so the device code below uses only:
//   threadIdx/blockIdx, __syncthreads, __shfl_xor_sync, mma_bf16_16816 (defined here or by the sim).
//
// Semantics are identical to attn_*_tiled_kernel: q/out/dout [B, T, H, hd] fp32, k/v [B, T, KVH, hd]
// fp32, lse [B, H, T] (natural log of sum exp(scale * q.k)), causal, seq_q == seq_kv, pos_offset 0,
// and dq/dk/dv are ACCUMULATED into (+=). Supported head_dim: 64 and 128 (HD template parameter).
//
// Design (FlashAttention-2 style):
//  * Block = 4 warps (128 threads). Tiles are 64 rows; each warp owns 16 rows of the block's tile.
//  * FP32 global tiles are converted to BF16 (round-to-nearest-even) while being staged in shared
//    memory; shared rows are padded by 8 bf16 (16 B) so every fragment load is bank-conflict free.
//  * Forward: one block per (b, h, 64-query tile). Q fragments live in registers; K/V 64-key tiles
//    stream through shared memory; S = Q K^T and O += P V on tensor cores, online softmax in FP32
//    registers (exp2 domain), P re-used directly from the S accumulators as the A operand.
//  * Backward: D = rowsum(dO * O) pre-pass (fp32), then two kernels without atomics:
//      dQ  kernel: one block per (b, h, 64-query tile), streams K/V tiles: S, dP = dO V^T, dS, dQ += dS K.
//      dKV kernel: one block per (b, kvh, 64-key tile), streams Q/dO tiles of every head in the GQA
//                  group: S^T = K Q^T, dP^T = V dO^T, dV += P^T dO, dK += dS^T Q.
//    Each block owns its output rows, so the += accumulation is plain (deterministic) RMW.
//  * Heavy causal tiles are scheduled first (blockIdx -> tile mapping) to reduce tail imbalance.

constexpr int MMA_TILE = 64;      // rows per tile (queries for fwd/dQ, keys for dKV) and keys/queries per streamed tile
constexpr int MMA_THREADS = 128;  // 4 warps x 16 rows
constexpr int MMA_PAD = 8;        // bf16 padding per shared-memory row

#ifndef HSF_ATTN_SIM
// D = A(16x16 bf16, row) * B(16x8 bf16, col) + C, FP32 accumulate. Requires sm_80+.
__device__ __forceinline__ void mma_bf16_16816(float (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
#elif defined(__HIP_PLATFORM_AMD__) && defined(HSF_ROCM_MFMA) && (defined(__gfx942__) || defined(__gfx950__) || defined(__gfx90a__))
    // Native AMD CDNA3/CDNA4 MFMA (v_mfma_f32_16x16x16_bf16) path.
    // On wave64 (64 lanes = 2 logical 32-lane sub-warps), we repack the 32-lane m16n8k16 fragments
    // into 64-lane MFMA operands (short4 a_mfma, short4 b_mfma) per sub-warp via LDS-free shuffles,
    // execute one 16x16x16 BF16 MFMA per sub-warp, and unpack the 4 FP32 accumulators back.
    typedef short hsf_bf16x4 __attribute__((ext_vector_type(4)));
    typedef float hsf_f32x4 __attribute__((ext_vector_type(4)));
    const int lane64 = threadIdx.x & 63;
    const int lane = lane64 & 31;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int row_m = lane64 & 15;       // MFMA row/col index 0..15
    const int k_grp = (lane64 >> 4) & 3; // MFMA k-block 0..3 (4 bf16s each -> 16 total)
    const int a_reg_lo = (row_m >= 8 ? 1 : 0) + (k_grp >= 2 ? 2 : 0);
    const int src_a0 = (row_m & 7) * 4 + (k_grp & 1) * 2;
    const int src_a1 = src_a0 + 1;
    const uint32_t a_w0 = __shfl_sync(0xffffffffu, a[a_reg_lo], src_a0);
    const uint32_t a_w1 = __shfl_sync(0xffffffffu, a[a_reg_lo], src_a1);
    const uint32_t b_src_reg = (k_grp >= 2) ? b1 : b0;
    const int b_col = row_m & 7;
    const int src_b0 = b_col * 4 + (k_grp & 1) * 2;
    const int src_b1 = src_b0 + 1;
    const uint32_t b_w0 = __shfl_sync(0xffffffffu, b_src_reg, src_b0);
    const uint32_t b_w1 = __shfl_sync(0xffffffffu, b_src_reg, src_b1);
    hsf_bf16x4 a_vec = {
        static_cast<short>(a_w0 & 0xffffu), static_cast<short>(a_w0 >> 16),
        static_cast<short>(a_w1 & 0xffffu), static_cast<short>(a_w1 >> 16),
    };
    hsf_bf16x4 b_vec = {
        static_cast<short>(b_w0 & 0xffffu), static_cast<short>(b_w0 >> 16),
        static_cast<short>(b_w1 & 0xffffu), static_cast<short>(b_w1 >> 16),
    };
    hsf_f32x4 zero = {0.0f, 0.0f, 0.0f, 0.0f};
    hsf_f32x4 d = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(a_vec, b_vec, zero, 0, 0, 0);
    // Unpack MFMA output D[row = 4*(l/16)+0..3, col = l%16] back to m16n8k16 layout:
    // c[0]=D[g, 2t], c[1]=D[g, 2t+1], c[2]=D[g+8, 2t], c[3]=D[g+8, 2t+1]
    const int sub_base = lane64 & 32;
    const int src_d0 = sub_base + (g >> 2) * 16 + (2 * t);
    const int src_d1 = sub_base + (g >> 2) * 16 + (2 * t + 1);
    const int src_d2 = sub_base + ((g + 8) >> 2) * 16 + (2 * t);
    const int src_d3 = sub_base + ((g + 8) >> 2) * 16 + (2 * t + 1);
    const int e_lo = g & 3;
    c[0] += __shfl(d[e_lo], src_d0, 64);
    c[1] += __shfl(d[e_lo], src_d1, 64);
    c[2] += __shfl(d[e_lo], src_d2, 64);
    c[3] += __shfl(d[e_lo], src_d3, 64);
#elif defined(__HIP_PLATFORM_AMD__)
    const int lane = threadIdx.x & 31;
    const int g = lane >> 2;
    const int t = lane & 3;
    auto bf2f = [](uint16_t u) -> float {
        return __uint_as_float(static_cast<uint32_t>(u) << 16);
    };
    for (int kt = 0; kt < 4; ++kt) {
        const int src_a = g * 4 + kt;
        const uint32_t a0 = __shfl_sync(0xffffffffu, a[0], src_a);
        const uint32_t a1 = __shfl_sync(0xffffffffu, a[1], src_a);
        const uint32_t a2 = __shfl_sync(0xffffffffu, a[2], src_a);
        const uint32_t a3 = __shfl_sync(0xffffffffu, a[3], src_a);
        const float ar0k0 = bf2f(static_cast<uint16_t>(a0 & 0xffffu));
        const float ar0k1 = bf2f(static_cast<uint16_t>(a0 >> 16));
        const float ar1k0 = bf2f(static_cast<uint16_t>(a1 & 0xffffu));
        const float ar1k1 = bf2f(static_cast<uint16_t>(a1 >> 16));
        const float ar0k8 = bf2f(static_cast<uint16_t>(a2 & 0xffffu));
        const float ar0k9 = bf2f(static_cast<uint16_t>(a2 >> 16));
        const float ar1k8 = bf2f(static_cast<uint16_t>(a3 & 0xffffu));
        const float ar1k9 = bf2f(static_cast<uint16_t>(a3 >> 16));
        const int src_b0 = (2 * t) * 4 + kt;
        const int src_b1 = (2 * t + 1) * 4 + kt;
        const uint32_t bn0_0 = __shfl_sync(0xffffffffu, b0, src_b0);
        const uint32_t bn0_1 = __shfl_sync(0xffffffffu, b1, src_b0);
        const uint32_t bn1_0 = __shfl_sync(0xffffffffu, b0, src_b1);
        const uint32_t bn1_1 = __shfl_sync(0xffffffffu, b1, src_b1);
        const float bn0k0 = bf2f(static_cast<uint16_t>(bn0_0 & 0xffffu));
        const float bn0k1 = bf2f(static_cast<uint16_t>(bn0_0 >> 16));
        const float bn0k8 = bf2f(static_cast<uint16_t>(bn0_1 & 0xffffu));
        const float bn0k9 = bf2f(static_cast<uint16_t>(bn0_1 >> 16));
        const float bn1k0 = bf2f(static_cast<uint16_t>(bn1_0 & 0xffffu));
        const float bn1k1 = bf2f(static_cast<uint16_t>(bn1_0 >> 16));
        const float bn1k8 = bf2f(static_cast<uint16_t>(bn1_1 & 0xffffu));
        const float bn1k9 = bf2f(static_cast<uint16_t>(bn1_1 >> 16));
        c[0] += ar0k0 * bn0k0 + ar0k1 * bn0k1 + ar0k8 * bn0k8 + ar0k9 * bn0k9;
        c[1] += ar0k0 * bn1k0 + ar0k1 * bn1k1 + ar0k8 * bn1k8 + ar0k9 * bn1k9;
        c[2] += ar1k0 * bn0k0 + ar1k1 * bn0k1 + ar1k8 * bn0k8 + ar1k9 * bn0k9;
        c[3] += ar1k0 * bn1k0 + ar1k1 * bn1k1 + ar1k8 * bn1k8 + ar1k9 * bn1k9;
    }
#else
    // Never launched below sm_80 (the host checks the device compute capability first).
    (void)c; (void)a; (void)b0; (void)b1;
    __trap();
#endif
}
#define HSF_MMA_DYN_SMEM(name) extern __shared__ uint4 name[]
#endif

// fp32 -> bf16 bits, round to nearest even (NaN handling not needed for finite activations).
__device__ __forceinline__ uint32_t mma_f2bf(float x) {
    uint32_t u = __float_as_uint(x);
    u += 0x7FFFu + ((u >> 16) & 1u);
    return u >> 16;
}
// Two floats -> packed bf16x2 (lo in the low half = lower column/k index, as mma fragments expect).
__device__ __forceinline__ uint32_t mma_pack(float lo, float hi) {
    return mma_f2bf(lo) | (mma_f2bf(hi) << 16);
}
__device__ __forceinline__ uint32_t mma_ld32(const uint16_t* p) {
    return *reinterpret_cast<const uint32_t*>(p);
}
// Two bf16 from consecutive rows (same column) -> packed bf16x2 (used for "k along rows" B operands).
__device__ __forceinline__ uint32_t mma_ld_pair(const uint16_t* p, int ld) {
    return static_cast<uint32_t>(p[0]) | (static_cast<uint32_t>(p[ld]) << 16);
}

// Stage a [64][HD] fp32 tile (rows r0.., row stride `stride` floats, rows >= seq zero-filled) into
// shared memory as bf16 with row stride HD + MMA_PAD.
template <int HD>
__device__ __forceinline__ void mma_load_tile(uint16_t* dst, const float* __restrict__ base, size_t stride, int r0, int seq) {
    constexpr int LD = HD + MMA_PAD;
    constexpr int V4 = HD / 4;
    for (int idx = threadIdx.x; idx < MMA_TILE * V4; idx += MMA_THREADS) {
        int r = idx / V4, c = (idx % V4) * 4;
        int s = r0 + r;
        float4 f;
        if (s < seq) {
            f = *reinterpret_cast<const float4*>(base + static_cast<size_t>(s) * stride + c);
        } else {
            f.x = f.y = f.z = f.w = 0.0f;
        }
        uint2 w;
        w.x = mma_pack(f.x, f.y);
        w.y = mma_pack(f.z, f.w);
        *reinterpret_cast<uint2*>(dst + r * LD + c) = w;
    }
}

// A-operand fragment (16 rows starting at row0, k columns kc*16..kc*16+15) from a bf16 smem tile.
template <int LD>
__device__ __forceinline__ void mma_load_a(uint32_t (&a)[4], const uint16_t* s, int row0, int kc, int g, int t) {
    const uint16_t* p = s + (row0 + g) * LD + kc * 16 + 2 * t;
    a[0] = mma_ld32(p);
    a[1] = mma_ld32(p + 8 * LD);
    a[2] = mma_ld32(p + 8);
    a[3] = mma_ld32(p + 8 * LD + 8);
}

// Re-pack FP32 accumulators of two adjacent n8 tiles (16 columns) as a bf16 A fragment.
__device__ __forceinline__ void mma_acc_to_a(uint32_t (&a)[4], const float (&c0)[4], const float (&c1)[4]) {
    a[0] = mma_pack(c0[0], c0[1]);
    a[1] = mma_pack(c0[2], c0[3]);
    a[2] = mma_pack(c1[0], c1[1]);
    a[3] = mma_pack(c1[2], c1[3]);
}

constexpr float MMA_LOG2E = 1.4426950408889634f;
constexpr float MMA_LN2 = 0.6931471805599453f;

template <int HD>
constexpr size_t attn_mma_fwd_smem() { return sizeof(uint16_t) * 2 * MMA_TILE * (HD + MMA_PAD); }
template <int HD>
constexpr size_t attn_mma_bwd_smem() { return sizeof(uint16_t) * 4 * MMA_TILE * (HD + MMA_PAD) + sizeof(float) * 2 * MMA_TILE; }

template <int HD>
__global__ void __launch_bounds__(MMA_THREADS) attn_fwd_mma_kernel(
    const float* __restrict__ q, const float* __restrict__ k, const float* __restrict__ v,
    float* __restrict__ out, float* __restrict__ lse,
    int batch, int seq, int n_heads, int n_kv_heads, float scale,
    const int32_t* __restrict__ doc_ids = nullptr
) {
    constexpr int LD = HD + MMA_PAD, KC = HD / 16, ND = HD / 8;
    HSF_MMA_DYN_SMEM(mma_smem);
    uint16_t* Ks = reinterpret_cast<uint16_t*>(mma_smem);
    uint16_t* Vs = Ks + MMA_TILE * LD;

    const int ntiles = (seq + MMA_TILE - 1) / MMA_TILE;
    const int nbh = batch * n_heads;
    const int bh = blockIdx.x % nbh;
    const int qt = ntiles - 1 - static_cast<int>(blockIdx.x) / nbh;  // heavy (late) tiles first
    if (qt < 0) return;
    const int h = bh % n_heads, b = bh / n_heads;
    const int kvh = h / (n_heads / n_kv_heads);
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
    const size_t qstride = static_cast<size_t>(n_heads) * HD, kstride = static_cast<size_t>(n_kv_heads) * HD;
    const float* qbase = q + (static_cast<size_t>(b) * seq * n_heads + h) * HD;
    const float* kbase = k + (static_cast<size_t>(b) * seq * n_kv_heads + kvh) * HD;
    const float* vbase = v + (static_cast<size_t>(b) * seq * n_kv_heads + kvh) * HD;
    const int q0 = qt * MMA_TILE, wr = warp * 16;
    const int row0 = q0 + wr + g, row1 = row0 + 8;
    const int32_t* doc_b = doc_ids ? (doc_ids + static_cast<size_t>(b) * seq) : nullptr;
    const int32_t dq0 = (doc_b && row0 < seq) ? doc_b[row0] : -1;
    const int32_t dq1 = (doc_b && row1 < seq) ? doc_b[row1] : -1;

    // Stage Q through the K buffer, keep its fragments in registers.
    mma_load_tile<HD>(Ks, qbase, qstride, q0, seq);
    __syncthreads();
    uint32_t qf[KC][4];
    #pragma unroll
    for (int kc = 0; kc < KC; ++kc) mma_load_a<LD>(qf[kc], Ks, wr, kc, g, t);

    float o[ND][4];
    #pragma unroll
    for (int nd = 0; nd < ND; ++nd) o[nd][0] = o[nd][1] = o[nd][2] = o[nd][3] = 0.0f;
    float m0 = -INFINITY, m1 = -INFINITY, l0 = 0.0f, l1 = 0.0f;
    const float sl2 = scale * MMA_LOG2E;

    for (int kt = 0; kt <= qt; ++kt) {
        __syncthreads();  // everyone is done with the previous K/V tile (or the staged Q)
        mma_load_tile<HD>(Ks, kbase, kstride, kt * MMA_TILE, seq);
        mma_load_tile<HD>(Vs, vbase, kstride, kt * MMA_TILE, seq);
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

        const bool diag = (kt == qt);
        float mx0 = m0, mx1 = m1;
        #pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            #pragma unroll
            for (int e = 0; e < 4; ++e) {
                float x = s[nt][e] * sl2;
                if (diag || doc_b) {
                    const int key = kt * MMA_TILE + nt * 8 + 2 * t + (e & 1);
                    const bool hi = e >= 2;
                    const int qrow = hi ? row1 : row0;
                    if ((diag && key > qrow) ||
                        (doc_b && (key >= seq || qrow >= seq || doc_b[key] != (hi ? dq1 : dq0)))) {
                        x = -INFINITY;
                    }
                }
                s[nt][e] = x;
            }
            mx0 = fmaxf(mx0, fmaxf(s[nt][0], s[nt][1]));
            mx1 = fmaxf(mx1, fmaxf(s[nt][2], s[nt][3]));
        }
        // Row max across the 4 threads of a quad. Guard -INFINITY when an entire tile belongs to a prior doc.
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
        l0 = l0 * c0 + rs0;  // per-thread partial row sums; reduced across the quad at the end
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
    const float inv0 = 1.0f / l0, inv1 = 1.0f / l1;
    if (row0 < seq) {
        float* op = out + ((static_cast<size_t>(b) * seq + row0) * n_heads + h) * HD + 2 * t;
        #pragma unroll
        for (int nd = 0; nd < ND; ++nd) {
            float2 w; w.x = o[nd][0] * inv0; w.y = o[nd][1] * inv0;
            *reinterpret_cast<float2*>(op + nd * 8) = w;
        }
        if (t == 0) lse[(b * n_heads + h) * seq + row0] = (m0 + log2f(l0)) * MMA_LN2;
    }
    if (row1 < seq) {
        float* op = out + ((static_cast<size_t>(b) * seq + row1) * n_heads + h) * HD + 2 * t;
        #pragma unroll
        for (int nd = 0; nd < ND; ++nd) {
            float2 w; w.x = o[nd][2] * inv1; w.y = o[nd][3] * inv1;
            *reinterpret_cast<float2*>(op + nd * 8) = w;
        }
        if (t == 0) lse[(b * n_heads + h) * seq + row1] = (m1 + log2f(l1)) * MMA_LN2;
    }
}

// D[b, h, s] = <out[b, s, h, :], dout[b, s, h, :]> (fp32). One warp per (row, head); any blockDim
// that is a multiple of 32.
__global__ void attn_rowdot_kernel(
    const float* __restrict__ out, const float* __restrict__ dout, float* __restrict__ D,
    int batch, int seq, int n_heads, int hd
) {
    const int w = static_cast<int>((blockIdx.x * blockDim.x + threadIdx.x) >> 5);
    const int lane = threadIdx.x & 31;
    if (w >= batch * seq * n_heads) return;  // warp-uniform
    const float* o = out + static_cast<size_t>(w) * hd;
    const float* d = dout + static_cast<size_t>(w) * hd;
    float acc = 0.0f;
    for (int i = lane; i < hd; i += 32) acc += o[i] * d[i];
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, off);
    if (lane == 0) {
        const int h = w % n_heads, r = w / n_heads;
        const int s = r % seq, b = r / seq;
        D[(b * n_heads + h) * seq + s] = acc;
    }
}

template <int HD>
__global__ void __launch_bounds__(MMA_THREADS) attn_bwd_dq_mma_kernel(
    const float* __restrict__ q, const float* __restrict__ k, const float* __restrict__ v,
    const float* __restrict__ lse, const float* __restrict__ dout, const float* __restrict__ Dbuf,
    float* __restrict__ dq,
    int batch, int seq, int n_heads, int n_kv_heads, float scale,
    const int32_t* __restrict__ doc_ids = nullptr
) {
    constexpr int LD = HD + MMA_PAD, KC = HD / 16, ND = HD / 8;
    HSF_MMA_DYN_SMEM(mma_smem);
    uint16_t* Qs = reinterpret_cast<uint16_t*>(mma_smem);
    uint16_t* DOs = Qs + MMA_TILE * LD;
    uint16_t* Ks = DOs + MMA_TILE * LD;
    uint16_t* Vs = Ks + MMA_TILE * LD;

    const int ntiles = (seq + MMA_TILE - 1) / MMA_TILE;
    const int nbh = batch * n_heads;
    const int bh = blockIdx.x % nbh;
    const int qt = ntiles - 1 - static_cast<int>(blockIdx.x) / nbh;
    if (qt < 0) return;
    const int h = bh % n_heads, b = bh / n_heads;
    const int kvh = h / (n_heads / n_kv_heads);
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
    const size_t qstride = static_cast<size_t>(n_heads) * HD, kstride = static_cast<size_t>(n_kv_heads) * HD;
    const size_t qoff = (static_cast<size_t>(b) * seq * n_heads + h) * HD;
    const float* kbase = k + (static_cast<size_t>(b) * seq * n_kv_heads + kvh) * HD;
    const float* vbase = v + (static_cast<size_t>(b) * seq * n_kv_heads + kvh) * HD;
    const int q0 = qt * MMA_TILE, wr = warp * 16;
    const int row0 = q0 + wr + g, row1 = row0 + 8;
    const int32_t* doc_b = doc_ids ? (doc_ids + static_cast<size_t>(b) * seq) : nullptr;
    const int32_t dq0 = (doc_b && row0 < seq) ? doc_b[row0] : -1;
    const int32_t dq1 = (doc_b && row1 < seq) ? doc_b[row1] : -1;

    mma_load_tile<HD>(Qs, q + qoff, qstride, q0, seq);
    mma_load_tile<HD>(DOs, dout + qoff, qstride, q0, seq);
    // Padded rows (>= seq) have q = dout = 0, so with lse = D = 0 they give P = 1, dS = 0 (finite).
    const int lrow = (b * n_heads + h) * seq;
    const float lse0 = (row0 < seq) ? lse[lrow + row0] * MMA_LOG2E : 0.0f;
    const float lse1 = (row1 < seq) ? lse[lrow + row1] * MMA_LOG2E : 0.0f;
    const float D0 = (row0 < seq) ? Dbuf[lrow + row0] : 0.0f;
    const float D1 = (row1 < seq) ? Dbuf[lrow + row1] : 0.0f;
    const float sl2 = scale * MMA_LOG2E;

    float acc[ND][4];
    #pragma unroll
    for (int nd = 0; nd < ND; ++nd) acc[nd][0] = acc[nd][1] = acc[nd][2] = acc[nd][3] = 0.0f;

    for (int kt = 0; kt <= qt; ++kt) {
        __syncthreads();
        mma_load_tile<HD>(Ks, kbase, kstride, kt * MMA_TILE, seq);
        mma_load_tile<HD>(Vs, vbase, kstride, kt * MMA_TILE, seq);
        __syncthreads();

        float s[8][4], dp[8][4];
        #pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            s[nt][0] = s[nt][1] = s[nt][2] = s[nt][3] = 0.0f;
            dp[nt][0] = dp[nt][1] = dp[nt][2] = dp[nt][3] = 0.0f;
        }
        #pragma unroll
        for (int kc = 0; kc < KC; ++kc) {
            uint32_t qa[4], da[4];
            mma_load_a<LD>(qa, Qs, wr, kc, g, t);
            mma_load_a<LD>(da, DOs, wr, kc, g, t);
            #pragma unroll
            for (int nt = 0; nt < 8; ++nt) {
                const uint16_t* kp = Ks + (nt * 8 + g) * LD + kc * 16 + 2 * t;
                const uint16_t* vp = Vs + (nt * 8 + g) * LD + kc * 16 + 2 * t;
                mma_bf16_16816(s[nt], qa, mma_ld32(kp), mma_ld32(kp + 8));
                mma_bf16_16816(dp[nt], da, mma_ld32(vp), mma_ld32(vp + 8));
            }
        }

        const bool diag = (kt == qt);
        #pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            #pragma unroll
            for (int e = 0; e < 4; ++e) {
                const bool hi = e >= 2;
                float p = exp2f(s[nt][e] * sl2 - (hi ? lse1 : lse0));
                if (diag || doc_b) {
                    const int key = kt * MMA_TILE + nt * 8 + 2 * t + (e & 1);
                    const int qrow = hi ? row1 : row0;
                    if ((diag && key > qrow) ||
                        (doc_b && (key >= seq || qrow >= seq || doc_b[key] != (hi ? dq1 : dq0)))) {
                        p = 0.0f;
                    }
                }
                s[nt][e] = p * (dp[nt][e] - (hi ? D1 : D0));  // dS (scale applied at the end)
            }
        }
        #pragma unroll
        for (int kc2 = 0; kc2 < 4; ++kc2) {
            uint32_t sa[4];
            mma_acc_to_a(sa, s[2 * kc2], s[2 * kc2 + 1]);
            const uint16_t* kp = Ks + (kc2 * 16 + 2 * t) * LD + g;
            #pragma unroll
            for (int nd = 0; nd < ND; ++nd) {
                mma_bf16_16816(acc[nd], sa, mma_ld_pair(kp + nd * 8, LD), mma_ld_pair(kp + 8 * LD + nd * 8, LD));
            }
        }
    }

    if (row0 < seq) {
        float* p = dq + ((static_cast<size_t>(b) * seq + row0) * n_heads + h) * HD + 2 * t;
        #pragma unroll
        for (int nd = 0; nd < ND; ++nd) {
            float2 w = *reinterpret_cast<float2*>(p + nd * 8);
            w.x += acc[nd][0] * scale; w.y += acc[nd][1] * scale;
            *reinterpret_cast<float2*>(p + nd * 8) = w;
        }
    }
    if (row1 < seq) {
        float* p = dq + ((static_cast<size_t>(b) * seq + row1) * n_heads + h) * HD + 2 * t;
        #pragma unroll
        for (int nd = 0; nd < ND; ++nd) {
            float2 w = *reinterpret_cast<float2*>(p + nd * 8);
            w.x += acc[nd][2] * scale; w.y += acc[nd][3] * scale;
            *reinterpret_cast<float2*>(p + nd * 8) = w;
        }
    }
}

template <int HD>
__global__ void __launch_bounds__(MMA_THREADS) attn_bwd_dkv_mma_kernel(
    const float* __restrict__ q, const float* __restrict__ k, const float* __restrict__ v,
    const float* __restrict__ lse, const float* __restrict__ dout, const float* __restrict__ Dbuf,
    float* __restrict__ dk, float* __restrict__ dv,
    int batch, int seq, int n_heads, int n_kv_heads, float scale, int hsplit = 1, float* __restrict__ pk = nullptr, float* __restrict__ pv = nullptr,
    const int32_t* __restrict__ doc_ids = nullptr
) {
    constexpr int LD = HD + MMA_PAD, KC = HD / 16, ND = HD / 8;
    HSF_MMA_DYN_SMEM(mma_smem);
    uint16_t* Ks = reinterpret_cast<uint16_t*>(mma_smem);
    uint16_t* Vs = Ks + MMA_TILE * LD;
    uint16_t* Qs = Vs + MMA_TILE * LD;
    uint16_t* DOs = Qs + MMA_TILE * LD;
    float* Ls = reinterpret_cast<float*>(DOs + MMA_TILE * LD);  // [64] lse * log2(e) (+inf for padded queries)
    float* Ds = Ls + MMA_TILE;                                   // [64] D (0 for padded queries)

    const int ntiles = (seq + MMA_TILE - 1) / MMA_TILE;
    const int nbk = batch * n_kv_heads * hsplit;
    int bk = blockIdx.x % nbk;
    const int kt = static_cast<int>(blockIdx.x) / nbk;  // low key tiles see the most queries: run them first
    if (kt >= ntiles) return;
    // hsplit > 1: this block covers q heads [slice * group / hsplit, (slice + 1) * group / hsplit) of the GQA group
    // and stores its partial dK / dV (=) into slice `slice` of pk / pv (summed in a fixed order afterwards).
    const int slice = bk % hsplit;
    bk /= hsplit;
    const int kvh = bk % n_kv_heads, b = bk / n_kv_heads;
    const int group = n_heads / n_kv_heads;
    const int gi0 = slice * group / hsplit, gi1 = (slice + 1) * group / hsplit;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
    const size_t qstride = static_cast<size_t>(n_heads) * HD, kstride = static_cast<size_t>(n_kv_heads) * HD;
    const size_t koff = (static_cast<size_t>(b) * seq * n_kv_heads + kvh) * HD;
    const int k0 = kt * MMA_TILE, wr = warp * 16;
    const int key0 = k0 + wr + g, key1 = key0 + 8;
    const int32_t* doc_b = doc_ids ? (doc_ids + static_cast<size_t>(b) * seq) : nullptr;
    const int32_t dk0 = (doc_b && key0 < seq) ? doc_b[key0] : -1;
    const int32_t dk1 = (doc_b && key1 < seq) ? doc_b[key1] : -1;
    const float sl2 = scale * MMA_LOG2E;

    mma_load_tile<HD>(Ks, k + koff, kstride, k0, seq);
    mma_load_tile<HD>(Vs, v + koff, kstride, k0, seq);

    float dka[ND][4], dva[ND][4];
    #pragma unroll
    for (int nd = 0; nd < ND; ++nd) {
        dka[nd][0] = dka[nd][1] = dka[nd][2] = dka[nd][3] = 0.0f;
        dva[nd][0] = dva[nd][1] = dva[nd][2] = dva[nd][3] = 0.0f;
    }

    for (int gi = gi0; gi < gi1; ++gi) {
        const int h = kvh * group + gi;
        const size_t qoff = (static_cast<size_t>(b) * seq * n_heads + h) * HD;
        const int lrow = (b * n_heads + h) * seq;
        for (int qt = kt; qt < ntiles; ++qt) {
            const int q0 = qt * MMA_TILE;
            __syncthreads();
            mma_load_tile<HD>(Qs, q + qoff, qstride, q0, seq);
            mma_load_tile<HD>(DOs, dout + qoff, qstride, q0, seq);
            for (int i = threadIdx.x; i < MMA_TILE; i += MMA_THREADS) {
                const int sq = q0 + i;
                Ls[i] = (sq < seq) ? lse[lrow + sq] * MMA_LOG2E : INFINITY;
                Ds[i] = (sq < seq) ? Dbuf[lrow + sq] : 0.0f;
            }
            __syncthreads();

            // Transposed products: rows = this warp's 16 keys, columns = 64 queries.
            float s[8][4], dp[8][4];
            #pragma unroll
            for (int nt = 0; nt < 8; ++nt) {
                s[nt][0] = s[nt][1] = s[nt][2] = s[nt][3] = 0.0f;
                dp[nt][0] = dp[nt][1] = dp[nt][2] = dp[nt][3] = 0.0f;
            }
            #pragma unroll
            for (int kc = 0; kc < KC; ++kc) {
                uint32_t ka[4], va[4];
                mma_load_a<LD>(ka, Ks, wr, kc, g, t);
                mma_load_a<LD>(va, Vs, wr, kc, g, t);
                #pragma unroll
                for (int nt = 0; nt < 8; ++nt) {
                    const uint16_t* qp = Qs + (nt * 8 + g) * LD + kc * 16 + 2 * t;
                    const uint16_t* dp_ = DOs + (nt * 8 + g) * LD + kc * 16 + 2 * t;
                    mma_bf16_16816(s[nt], ka, mma_ld32(qp), mma_ld32(qp + 8));
                    mma_bf16_16816(dp[nt], va, mma_ld32(dp_), mma_ld32(dp_ + 8));
                }
            }

            const bool diag = (qt == kt);
            #pragma unroll
            for (int nt = 0; nt < 8; ++nt) {
                #pragma unroll
                for (int e = 0; e < 4; ++e) {
                    const int qi = nt * 8 + 2 * t + (e & 1);
                    const int qrow = q0 + qi;
                    const bool hi = e >= 2;
                    const int krow = hi ? key1 : key0;
                    float p = exp2f(s[nt][e] * sl2 - Ls[qi]);
                    if ((diag && qrow < krow) ||
                        (doc_b && (qrow >= seq || krow >= seq || doc_b[qrow] != (hi ? dk1 : dk0)))) {
                        p = 0.0f;
                    }
                    s[nt][e] = p;                          // P^T
                    dp[nt][e] = p * (dp[nt][e] - Ds[qi]);  // dS^T (scale applied at the end)
                }
            }
            #pragma unroll
            for (int kc2 = 0; kc2 < 4; ++kc2) {
                uint32_t pa[4], sa[4];
                mma_acc_to_a(pa, s[2 * kc2], s[2 * kc2 + 1]);
                mma_acc_to_a(sa, dp[2 * kc2], dp[2 * kc2 + 1]);
                const uint16_t* dop = DOs + (kc2 * 16 + 2 * t) * LD + g;
                const uint16_t* qp = Qs + (kc2 * 16 + 2 * t) * LD + g;
                #pragma unroll
                for (int nd = 0; nd < ND; ++nd) {
                    mma_bf16_16816(dva[nd], pa, mma_ld_pair(dop + nd * 8, LD), mma_ld_pair(dop + 8 * LD + nd * 8, LD));
                    mma_bf16_16816(dka[nd], sa, mma_ld_pair(qp + nd * 8, LD), mma_ld_pair(qp + 8 * LD + nd * 8, LD));
                }
            }
        }
    }

    if (hsplit > 1) {
        const size_t sl = static_cast<size_t>(slice) * batch * seq * n_kv_heads * HD;
        dk = pk + sl;
        dv = pv + sl;
    }
    if (key0 < seq) {
        const size_t off = (static_cast<size_t>(b) * seq + key0) * n_kv_heads * HD + static_cast<size_t>(kvh) * HD + 2 * t;
        #pragma unroll
        for (int nd = 0; nd < ND; ++nd) {
            float2 wk, wv;
            if (hsplit > 1) { wk.x = wk.y = wv.x = wv.y = 0.0f; }
            else { wk = *reinterpret_cast<float2*>(dk + off + nd * 8); wv = *reinterpret_cast<float2*>(dv + off + nd * 8); }
            wk.x += dka[nd][0] * scale; wk.y += dka[nd][1] * scale;
            wv.x += dva[nd][0]; wv.y += dva[nd][1];
            *reinterpret_cast<float2*>(dk + off + nd * 8) = wk;
            *reinterpret_cast<float2*>(dv + off + nd * 8) = wv;
        }
    }
    if (key1 < seq) {
        const size_t off = (static_cast<size_t>(b) * seq + key1) * n_kv_heads * HD + static_cast<size_t>(kvh) * HD + 2 * t;
        #pragma unroll
        for (int nd = 0; nd < ND; ++nd) {
            float2 wk, wv;
            if (hsplit > 1) { wk.x = wk.y = wv.x = wv.y = 0.0f; }
            else { wk = *reinterpret_cast<float2*>(dk + off + nd * 8); wv = *reinterpret_cast<float2*>(dv + off + nd * 8); }
            wk.x += dka[nd][2] * scale; wk.y += dka[nd][3] * scale;
            wv.x += dva[nd][2]; wv.y += dva[nd][3];
            *reinterpret_cast<float2*>(dk + off + nd * 8) = wk;
            *reinterpret_cast<float2*>(dv + off + nd * 8) = wv;
        }
    }
}

#ifndef HSF_ATTN_SIM
// dk += sum_s pk[s], dv += sum_s pv[s] (fixed slice order: deterministic).
__global__ void attn_dkv_reduce_kernel(const float* __restrict__ pk, const float* __restrict__ pv, float* __restrict__ dk, float* __restrict__ dv,
                                       long long n, int hsplit) {
    const long long i = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float a = dk[i], c = dv[i];
    for (int s = 0; s < hsplit; ++s) { a += pk[s * n + i]; c += pv[s * n + i]; }
    dk[i] = a;
    dv[i] = c;
}

// ------------------------------- host launchers -------------------------------
// Launch stream: the including TU may define HSF_ATTN_STREAM (helium_moe_ops.cu: the thread's current stream).
#ifndef HSF_ATTN_STREAM
#define HSF_ATTN_STREAM 0
#endif

// True if the current device can run the mma kernels (sm_80+) and head_dim is 64 or 128.
inline bool attn_mma_supported(int head_dim) {
    if (head_dim != 64 && head_dim != 128) return false;
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) return false;
    static int cc_major[64] = {0};
    if (cc_major[dev] == 0) {
        int major = 0;
        if (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess && major > 0) {
            cc_major[dev] = major;
        } else {
            cc_major[dev] = -1;
        }
    }
    return cc_major[dev] >= 8;
}

template <int HD>
inline void attn_mma_set_smem_attrs() {
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) return;
    static bool done[64] = {false};
    if (done[dev]) return;
    done[dev] = true;
    cudaFuncSetAttribute(attn_fwd_mma_kernel<HD>, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(attn_mma_fwd_smem<HD>()));
    cudaFuncSetAttribute(attn_bwd_dq_mma_kernel<HD>, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(attn_mma_bwd_smem<HD>()));
    cudaFuncSetAttribute(attn_bwd_dkv_mma_kernel<HD>, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(attn_mma_bwd_smem<HD>()));
}

template <int HD>
inline void launch_attn_fwd_mma_t(const float* q, const float* k, const float* v, float* out, float* lse,
                                  int batch, int seq, int n_heads, int n_kv_heads, float scale,
                                  const int32_t* doc_ids = nullptr) {
    attn_mma_set_smem_attrs<HD>();
    const int ntiles = (seq + MMA_TILE - 1) / MMA_TILE;
    attn_fwd_mma_kernel<HD><<<batch * n_heads * ntiles, MMA_THREADS, attn_mma_fwd_smem<HD>(), HSF_ATTN_STREAM>>>(
        q, k, v, out, lse, batch, seq, n_heads, n_kv_heads, scale, doc_ids);
}

template <int HD>
inline void launch_attn_bwd_mma_t(const float* q, const float* k, const float* v, const float* out, const float* lse,
                                  const float* dout, float* dq, float* dk, float* dv, float* d_buf,
                                  int batch, int seq, int n_heads, int n_kv_heads, float scale,
                                  const int32_t* doc_ids = nullptr) {
    attn_mma_set_smem_attrs<HD>();
    const int ntiles = (seq + MMA_TILE - 1) / MMA_TILE;
    const int warps = batch * seq * n_heads;
    attn_rowdot_kernel<<<(warps + 7) / 8, 256, 0, HSF_ATTN_STREAM>>>(out, dout, d_buf, batch, seq, n_heads, HD);
    attn_bwd_dq_mma_kernel<HD><<<batch * n_heads * ntiles, MMA_THREADS, attn_mma_bwd_smem<HD>(), HSF_ATTN_STREAM>>>(
        q, k, v, lse, dout, d_buf, dq, batch, seq, n_heads, n_kv_heads, scale, doc_ids);
    // One block per (key tile, kv head) leaves most SMs idle for small batches (128 blocks for B=1, T=2048,
    // 4 kv heads): split the GQA group over blocks into per-slice partials, then sum them in a fixed order.
    const int group = n_heads / n_kv_heads;
    const int base = batch * n_kv_heads * ntiles;
    int hsplit = 1;
    if (base < 512) for (int s = group; s > 1; --s) if (group % s == 0 && base * s <= 2048) { hsplit = s; break; }
    float* part = nullptr;
    const size_t n = static_cast<size_t>(batch) * seq * n_kv_heads * HD;
    if (hsplit > 1) {
        static void* buf[64];
        static size_t cap[64];
        int dev = 0;
        cudaGetDevice(&dev);
        const size_t need = 2 * hsplit * n * sizeof(float);
        if (dev >= 0 && dev < 64) {
            if (cap[dev] < need) {
                if (buf[dev]) cudaFree(buf[dev]);
                buf[dev] = nullptr; cap[dev] = 0;
                if (cudaMalloc(&buf[dev], need) == cudaSuccess) cap[dev] = need;
                else { buf[dev] = nullptr; cudaGetLastError(); }
            }
            part = static_cast<float*>(buf[dev]);
        }
        if (!part) hsplit = 1;
    }
    attn_bwd_dkv_mma_kernel<HD><<<base * hsplit, MMA_THREADS, attn_mma_bwd_smem<HD>(), HSF_ATTN_STREAM>>>(
        q, k, v, lse, dout, d_buf, dk, dv, batch, seq, n_heads, n_kv_heads, scale, hsplit, part, part ? part + hsplit * n : nullptr, doc_ids);
    if (hsplit > 1)
        attn_dkv_reduce_kernel<<<static_cast<unsigned>((n + 255) / 256), 256, 0, HSF_ATTN_STREAM>>>(part, part + hsplit * n, dk, dv, static_cast<long long>(n), hsplit);
}

// Forward: out/lse. Caller must have checked attn_mma_supported(head_dim).
inline void launch_attn_fwd_mma(const float* q, const float* k, const float* v, float* out, float* lse,
                                int batch, int seq, int n_heads, int n_kv_heads, int head_dim, float scale,
                                const int32_t* doc_ids = nullptr) {
    if (head_dim == 64) launch_attn_fwd_mma_t<64>(q, k, v, out, lse, batch, seq, n_heads, n_kv_heads, scale, doc_ids);
    else launch_attn_fwd_mma_t<128>(q, k, v, out, lse, batch, seq, n_heads, n_kv_heads, scale, doc_ids);
}

// Backward: dq/dk/dv += ...; d_buf is [B, H, T] scratch for D = rowsum(dO * O).
inline void launch_attn_bwd_mma(const float* q, const float* k, const float* v, const float* out, const float* lse,
                                const float* dout, float* dq, float* dk, float* dv, float* d_buf,
                                int batch, int seq, int n_heads, int n_kv_heads, int head_dim, float scale,
                                const int32_t* doc_ids = nullptr) {
    if (head_dim == 64) launch_attn_bwd_mma_t<64>(q, k, v, out, lse, dout, dq, dk, dv, d_buf, batch, seq, n_heads, n_kv_heads, scale, doc_ids);
    else launch_attn_bwd_mma_t<128>(q, k, v, out, lse, dout, dq, dk, dv, d_buf, batch, seq, n_heads, n_kv_heads, scale, doc_ids);
}
#endif
