// Helium QLoRA / Qwen3-MoE CUDA kernels (spec: docs/moe_qlora_design.md).
//
// Included by helium_qlora.cu (inside an anonymous namespace, after helium_attn_mma.cuh whose
// mma.sync / bf16 helpers it reuses) and by the CPU warp simulator cuda_check/qlora_sim.cpp
// (HSF_ATTN_SIM defined), which runs the SAME kernels, host orchestration and self-test body on
// the CPU. Device code therefore only uses: threadIdx/blockIdx/blockDim, __syncthreads,
// __shfl_xor_sync, __shfl_sync, __ballot_sync, __popc, mma_bf16_16816 and dynamic shared memory
// through HSF_MMA_DYN_SMEM. Host code launches through QL_LAUNCH and touches memory only through
// ql_dmalloc / ql_dfree / ql_h2d / ql_d2h / ql_sync (defined per mode below / by the simulator).
//
// Kernels
//  * ql_nf4_gemm_kernel<BM, MODE, GROUPED>: BF16 tensor-core GEMM (mma.sync m16n8k16, FP32 accumulate)
//    with NF4 weights dequantized while staging into shared memory (never a full bf16 weight copy).
//      QL_FWD          C[M, N]  (+)= A[M, K] * W^T              (W [N, K] NF4; Y = X W^T)
//      QL_BWD          C[M, N]  (+)= A[M, K] * W                (W [K, N] NF4; dX = dY W)
//      QL_FWD_SWIGLU   h = silu(A Wg^T) * (A Wu^T), optional g|u store   (MoE gate/up fused)
//      QL_BWD_DSWIGLU  dh = A Wd, then dg|du = dSwiGLU(dh; g, u) (in place over g|u)
//      QL_BWD_GU       C = A[:, :I] Wg + A[:, I:] Wu             (dX of the fused gate/up)
//    Tile BM x 128 (BM = 64: 4 warps, BM = 128: 8 warps; each warp 32 x 64), BK = 64 = one NF4 block.
//    A (fp32, optional row gather + per-row scale) is converted to bf16 while staging. Global loads
//    for tile k+1 are issued into registers before the MMAs of tile k (register double buffering).
//    GROUPED: blockIdx.x enumerates (expert, 64-row tile) pairs of expert-contiguous rows.
//  * ql_nf4_gemv_kernel: FP32 SIMT path for tiny M (decode, M <= 8), weight-bandwidth bound.
//  * ql_sgemm_kernel<TA, TB, BT>: FP32 SIMT GEMM (B fp32 or bf16): router logits / router dX / LoRA.
//  * moe_*: router softmax + top-k (+renorm), deterministic stable counting-sort permutation,
//    combine / scatter-add, d(routing weight), router backward through renorm + softmax.

constexpr int QL_BN = 128;            // output columns per block (QL_FWD/QL_BWD*), 64 for QL_FWD_SWIGLU
constexpr int QL_BK = 64;             // reduction depth per tile == NF4 block size
constexpr int QL_LDA = QL_BK + 8;     // bf16 row stride of the A tile
constexpr int QL_LDB_F = QL_BK + 8;   // B tile [128 n][64 k] (fwd modes)
constexpr int QL_LDB_B = QL_BN + 8;   // B tile [64 k][128 n] (bwd modes)
constexpr int QL_GROUP_BM = 64;       // row tile of grouped (MoE) GEMMs; tile_offsets use it
constexpr int QL_MAX_EPL = 16;        // router: experts per lane -> E <= 512
constexpr int QL_GEMV_MAX_M = 8;

enum { QL_FWD = 0, QL_BWD = 1, QL_FWD_SWIGLU = 2, QL_BWD_DSWIGLU = 3, QL_BWD_GU = 4 };

__device__ __forceinline__ float ql_nf4_code_value(int i) {
    switch (i) {
        case 0: return -1.0f;
        case 1: return -0.6961928009986877f;
        case 2: return -0.5250730514526367f;
        case 3: return -0.39491748809814453f;
        case 4: return -0.28444138169288635f;
        case 5: return -0.18477343022823334f;
        case 6: return -0.09105003625154495f;
        case 7: return 0.0f;
        case 8: return 0.07958029955625534f;
        case 9: return 0.16093020141124725f;
        case 10: return 0.24611230194568634f;
        case 11: return 0.33791524171829224f;
        case 12: return 0.44070982933044434f;
        case 13: return 0.5626170039176941f;
        case 14: return 0.7229568362236023f;
        default: return 1.0f;
    }
}

__device__ __forceinline__ float ql_bf2f(uint16_t b) { return __uint_as_float(static_cast<uint32_t>(b) << 16); }
__device__ __forceinline__ float ql_to_f32(float x) { return x; }
__device__ __forceinline__ float ql_to_f32(uint16_t x) { return ql_bf2f(x); }

// 8 NF4 codes (one 32-bit word, low nibble first) * scale -> 8 bf16 (one uint4).
__device__ __forceinline__ uint4 ql_dequant8(uint32_t w, float s, const float* lut) {
    uint4 o;
    o.x = mma_pack(lut[w & 15u] * s, lut[(w >> 4) & 15u] * s);
    o.y = mma_pack(lut[(w >> 8) & 15u] * s, lut[(w >> 12) & 15u] * s);
    o.z = mma_pack(lut[(w >> 16) & 15u] * s, lut[(w >> 20) & 15u] * s);
    o.w = mma_pack(lut[(w >> 24) & 15u] * s, lut[w >> 28] * s);
    return o;
}

struct QlGemmArgs {
    const float* A; int lda;            // fp32 activations, row stride lda (multiple of 4)
    const int* a_rows;                  // optional: A row r -> A row a_rows[r] (MoE gather)
    const float* a_scale;               // optional: A row r scaled by a_scale[r] before bf16 rounding
    int M;                              // rows (ungrouped)
    const uint8_t* w0; const float* s0; // NF4 matrix (gate for SWIGLU/GU; else the matrix)
    const uint8_t* w1; const float* s1; // up (SWIGLU / GU only)
    long long w_estride, s_estride;     // per-expert strides (bytes, floats) when GROUPED
    int w_in;                           // `in` (row length) of the stored NF4 matrices
    int Kr;                             // reduction length
    int Nc;                             // output columns (h width for SWIGLU / DSWIGLU)
    float* C; int ldc; int accumulate;  // output (row stride ldc, even); accumulate: C += result
    float* gu_out;                      // SWIGLU: optional [rows, 2*Nc] (g | u) store
    const float* gu_in;                 // DSWIGLU: [rows, 2*Nc] (g | u); may alias C
    const int* offsets;                 // GROUPED: [E+1] expert row offsets
    const int* tile_offsets;            // GROUPED: [E+1] prefix sums of ceil(rows_e / QL_GROUP_BM)
    int n_experts;
};

template <int MODE> struct QlMode {
    static constexpr bool fwd = (MODE == QL_FWD || MODE == QL_FWD_SWIGLU);
    static constexpr int ldb = fwd ? QL_LDB_F : QL_LDB_B;
    static constexpr int brows = fwd ? QL_BN : QL_BK;
};

template <int BM, int MODE>
constexpr size_t ql_gemm_smem() {
    return sizeof(uint16_t) * (static_cast<size_t>(BM) * QL_LDA + static_cast<size_t>(QlMode<MODE>::brows) * QlMode<MODE>::ldb) + 16 * sizeof(float);
}

template <int BM, int MODE, bool GROUPED>
__global__ void __launch_bounds__(BM * 2) ql_nf4_gemm_kernel(QlGemmArgs p) {
    constexpr int NT = BM * 2;                  // threads
    constexpr int LDB = QlMode<MODE>::ldb;
    constexpr bool FWDB = QlMode<MODE>::fwd;     // B tile is [n][k] (else [k][n])
    constexpr int AV = BM * (QL_BK / 4) / NT;    // float4 A loads per thread (= 8)
    constexpr int BU = 256 / NT;                 // 16-byte NF4 units per thread (256 per tile)
    HSF_MMA_DYN_SMEM(ql_smem);
    uint16_t* As = reinterpret_cast<uint16_t*>(ql_smem);
    uint16_t* Bs = As + BM * QL_LDA;
    float* lut = reinterpret_cast<float*>(Bs + QlMode<MODE>::brows * LDB);

    // ---- row range (grouped: find the expert owning this row tile) ----
    int rbeg, rend, expert = 0;
    if (GROUPED) {
        const int tile = blockIdx.x;
        if (tile >= p.tile_offsets[p.n_experts]) return;  // block-uniform
        int lo = 0, hi = p.n_experts - 1;
        while (lo < hi) {  // largest e with tile_offsets[e] <= tile
            int mid = (lo + hi + 1) >> 1;
            if (p.tile_offsets[mid] <= tile) lo = mid; else hi = mid - 1;
        }
        expert = lo;
        rbeg = p.offsets[expert] + (tile - p.tile_offsets[expert]) * BM;
        rend = p.offsets[expert + 1];
    } else {
        rbeg = blockIdx.x * BM;
        rend = p.M;
    }
    const uint8_t* w0 = p.w0 + (GROUPED ? expert * p.w_estride : 0);
    const float* s0 = p.s0 + (GROUPED ? expert * p.s_estride : 0);
    const uint8_t* w1 = p.w1 ? p.w1 + (GROUPED ? expert * p.w_estride : 0) : nullptr;
    const float* s1 = p.s1 ? p.s1 + (GROUPED ? expert * p.s_estride : 0) : nullptr;
    const int n0 = blockIdx.y * (MODE == QL_FWD_SWIGLU ? 64 : QL_BN);
    const int wrow_bytes = p.w_in / 2, wrow_blocks = p.w_in / 64;

    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
    const int wm = warp >> 1, wn = warp & 1;     // warp tile: rows wm*32.., cols wn*64..

    if (tid < 16) lut[tid] = ql_nf4_code_value(tid);

    // A rows handled by this thread: r_i = tid / 16 + i * (NT / 16), column chunk (tid % 16) * 4.
    const int ac = (tid & 15) * 4;
    int arow[AV];
    float ascl[AV];
    #pragma unroll
    for (int i = 0; i < AV; ++i) {
        const int r = rbeg + (tid >> 4) + i * (NT / 16);
        arow[i] = -1; ascl[i] = 0.0f;
        if (r < rend) {
            arow[i] = p.a_rows ? p.a_rows[r] : r;
            ascl[i] = p.a_scale ? p.a_scale[r] : 1.0f;
        }
    }

    float4 areg[AV];
    uint4 breg[BU];
    float bscl[BU];

    auto load_tile = [&](int k0) {
        #pragma unroll
        for (int i = 0; i < AV; ++i) {
            if (arow[i] >= 0) {
                areg[i] = *reinterpret_cast<const float4*>(p.A + static_cast<size_t>(arow[i]) * p.lda + k0 + ac);
            } else {
                areg[i].x = areg[i].y = areg[i].z = areg[i].w = 0.0f;
            }
        }
        #pragma unroll
        for (int i = 0; i < BU; ++i) {
            const int u = tid + i * NT;
            int wr, wc;                          // W row and column (element) of this unit
            const uint8_t* wb = w0;
            const float* sb = s0;
            bool valid;
            if (FWDB) {
                const int r = u >> 1, half = u & 1;   // B-tile row r (0..127), 32-column half
                if (MODE == QL_FWD_SWIGLU) {
                    if ((r >> 5) & 1) { wb = w1; sb = s1; }
                    wr = n0 + (r >> 6) * 32 + (r & 31);
                } else {
                    wr = n0 + r;
                }
                wc = k0 + half * 32;
                valid = wr < p.Nc;
            } else {
                const int kk = u >> 2, q = u & 3;     // B-tile row kk (0..63), 32-column chunk q
                wr = k0 + kk;
                if (MODE == QL_BWD_GU && k0 >= (p.Kr >> 1)) { wb = w1; sb = s1; wr -= (p.Kr >> 1); }
                wc = n0 + q * 32;
                valid = wc < p.Nc;
            }
            if (valid) {
                breg[i] = *reinterpret_cast<const uint4*>(wb + static_cast<size_t>(wr) * wrow_bytes + wc / 2);
                bscl[i] = sb[static_cast<size_t>(wr) * wrow_blocks + wc / 64];
            } else {
                breg[i].x = breg[i].y = breg[i].z = breg[i].w = 0u;
                bscl[i] = 0.0f;
            }
        }
    };
    auto store_tile = [&]() {
        #pragma unroll
        for (int i = 0; i < AV; ++i) {
            const int r = (tid >> 4) + i * (NT / 16);
            const float s = ascl[i];
            uint2 w;
            w.x = mma_pack(areg[i].x * s, areg[i].y * s);
            w.y = mma_pack(areg[i].z * s, areg[i].w * s);
            *reinterpret_cast<uint2*>(As + r * QL_LDA + ac) = w;
        }
        #pragma unroll
        for (int i = 0; i < BU; ++i) {
            const int u = tid + i * NT;
            uint16_t* dst = FWDB ? (Bs + (u >> 1) * LDB + (u & 1) * 32) : (Bs + (u >> 2) * LDB + (u & 3) * 32);
            uint4* d4 = reinterpret_cast<uint4*>(dst);
            d4[0] = ql_dequant8(breg[i].x, bscl[i], lut);
            d4[1] = ql_dequant8(breg[i].y, bscl[i], lut);
            d4[2] = ql_dequant8(breg[i].z, bscl[i], lut);
            d4[3] = ql_dequant8(breg[i].w, bscl[i], lut);
        }
    };

    float acc[2][8][4];
    #pragma unroll
    for (int mt = 0; mt < 2; ++mt)
        #pragma unroll
        for (int nt = 0; nt < 8; ++nt) acc[mt][nt][0] = acc[mt][nt][1] = acc[mt][nt][2] = acc[mt][nt][3] = 0.0f;

    const int nk = p.Kr / QL_BK;
    load_tile(0);
    __syncthreads();  // LUT ready
    store_tile();
    __syncthreads();
    for (int kt = 0; kt < nk; ++kt) {
        if (kt + 1 < nk) load_tile((kt + 1) * QL_BK);  // in flight during the MMAs below
        #pragma unroll
        for (int kc = 0; kc < QL_BK / 16; ++kc) {
            uint32_t af[2][4];
            mma_load_a<QL_LDA>(af[0], As, wm * 32, kc, g, t);
            mma_load_a<QL_LDA>(af[1], As, wm * 32 + 16, kc, g, t);
            #pragma unroll
            for (int nt = 0; nt < 8; ++nt) {
                uint32_t b0, b1;
                if (FWDB) {
                    const uint16_t* bp = Bs + (wn * 64 + nt * 8 + g) * LDB + kc * 16 + 2 * t;
                    b0 = mma_ld32(bp);
                    b1 = mma_ld32(bp + 8);
                } else {
                    const uint16_t* bp = Bs + (kc * 16 + 2 * t) * LDB + wn * 64 + nt * 8 + g;
                    b0 = mma_ld_pair(bp, LDB);
                    b1 = mma_ld_pair(bp + 8 * LDB, LDB);
                }
                mma_bf16_16816(acc[0][nt], af[0], b0, b1);
                mma_bf16_16816(acc[1][nt], af[1], b0, b1);
            }
        }
        if (kt + 1 < nk) {
            __syncthreads();
            store_tile();
            __syncthreads();
        }
    }

    // ---- epilogue ----
    #pragma unroll
    for (int mt = 0; mt < 2; ++mt) {
        #pragma unroll
        for (int hf = 0; hf < 2; ++hf) {
            const int row = rbeg + wm * 32 + mt * 16 + g + hf * 8;
            if (row >= rend) continue;
            if (MODE == QL_FWD_SWIGLU) {
                #pragma unroll
                for (int nt = 0; nt < 4; ++nt) {
                    const int col = n0 + wn * 32 + nt * 8 + 2 * t;
                    const float g0 = acc[mt][nt][2 * hf], g1 = acc[mt][nt][2 * hf + 1];
                    const float u0 = acc[mt][nt + 4][2 * hf], u1 = acc[mt][nt + 4][2 * hf + 1];
                    float2 hv;
                    hv.x = g0 / (1.0f + expf(-g0)) * u0;
                    hv.y = g1 / (1.0f + expf(-g1)) * u1;
                    *reinterpret_cast<float2*>(p.C + static_cast<size_t>(row) * p.ldc + col) = hv;
                    if (p.gu_out) {
                        float* gp = p.gu_out + static_cast<size_t>(row) * (2 * p.Nc) + col;
                        float2 gv; gv.x = g0; gv.y = g1;
                        float2 uv; uv.x = u0; uv.y = u1;
                        *reinterpret_cast<float2*>(gp) = gv;
                        *reinterpret_cast<float2*>(gp + p.Nc) = uv;
                    }
                }
            } else {
                #pragma unroll
                for (int nt = 0; nt < 8; ++nt) {
                    const int col = n0 + wn * 64 + nt * 8 + 2 * t;
                    if (col >= p.Nc) continue;
                    const float v0 = acc[mt][nt][2 * hf], v1 = acc[mt][nt][2 * hf + 1];
                    if (MODE == QL_BWD_DSWIGLU) {
                        const float* gp = p.gu_in + static_cast<size_t>(row) * (2 * p.Nc) + col;
                        const float2 gv = *reinterpret_cast<const float2*>(gp);
                        const float2 uv = *reinterpret_cast<const float2*>(gp + p.Nc);
                        const float sg0 = 1.0f / (1.0f + expf(-gv.x)), sg1 = 1.0f / (1.0f + expf(-gv.y));
                        float2 dg, du;
                        dg.x = v0 * uv.x * sg0 * (1.0f + gv.x * (1.0f - sg0));
                        dg.y = v1 * uv.y * sg1 * (1.0f + gv.y * (1.0f - sg1));
                        du.x = v0 * gv.x * sg0;
                        du.y = v1 * gv.y * sg1;
                        float* cp = p.C + static_cast<size_t>(row) * p.ldc + col;
                        *reinterpret_cast<float2*>(cp) = dg;
                        *reinterpret_cast<float2*>(cp + p.Nc) = du;
                    } else {
                        float2* cp = reinterpret_cast<float2*>(p.C + static_cast<size_t>(row) * p.ldc + col);
                        float2 w;
                        if (p.accumulate) { w = *cp; w.x += v0; w.y += v1; } else { w.x = v0; w.y = v1; }
                        *cp = w;
                    }
                }
            }
        }
    }
}

// Y[M, N] (+)= X[M, K] W^T for M <= QL_GEMV_MAX_M (decode). FP32 (no bf16 rounding). One warp per
// output row n (8 per 256-thread block); lanes stream 16-byte NF4 chunks (32 codes, one scale).
__global__ void __launch_bounds__(256) ql_nf4_gemv_kernel(
    const float* __restrict__ X, const uint8_t* __restrict__ w, const float* __restrict__ s,
    float* __restrict__ Y, int M, int K, int N, int accumulate
) {
    HSF_MMA_DYN_SMEM(ql_smem);
    float* lut = reinterpret_cast<float*>(ql_smem);
    if (threadIdx.x < 16) lut[threadIdx.x] = ql_nf4_code_value(threadIdx.x);
    __syncthreads();
    const int lane = threadIdx.x & 31;
    const int n = blockIdx.x * 8 + (threadIdx.x >> 5);
    if (n >= N) return;  // warp-uniform, no barriers below
    const uint8_t* wr = w + static_cast<size_t>(n) * (K / 2);
    const float* sr = s + static_cast<size_t>(n) * (K / 64);
    float acc[QL_GEMV_MAX_M];
    #pragma unroll
    for (int m = 0; m < QL_GEMV_MAX_M; ++m) acc[m] = 0.0f;
    for (int c = lane * 32; c < K; c += 32 * 32) {
        const uint4 q = *reinterpret_cast<const uint4*>(wr + c / 2);
        const float sc = sr[c / 64];
        const uint32_t qw[4] = {q.x, q.y, q.z, q.w};
        float wv[32];
        #pragma unroll
        for (int j = 0; j < 4; ++j)
            #pragma unroll
            for (int b = 0; b < 8; ++b) wv[8 * j + b] = lut[(qw[j] >> (4 * b)) & 15u] * sc;
        #pragma unroll
        for (int m = 0; m < QL_GEMV_MAX_M; ++m) {
            if (m < M) {
                const float* xr = X + static_cast<size_t>(m) * K + c;
                float a = 0.0f;
                #pragma unroll
                for (int v = 0; v < 8; ++v) {
                    const float4 xv = *reinterpret_cast<const float4*>(xr + 4 * v);
                    a += xv.x * wv[4 * v] + xv.y * wv[4 * v + 1] + xv.z * wv[4 * v + 2] + xv.w * wv[4 * v + 3];
                }
                acc[m] += a;
            }
        }
    }
    #pragma unroll
    for (int m = 0; m < QL_GEMV_MAX_M; ++m) {
        if (m < M) {
            float a = acc[m];
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) a += __shfl_xor_sync(0xffffffffu, a, off);
            if (lane == 0) {
                float* yp = Y + static_cast<size_t>(m) * N + n;
                *yp = accumulate ? (*yp + a) : a;
            }
        }
    }
}

// FP32 SIMT GEMM: C[M, N] = alpha * op(A) op(B) + beta * C (beta == 0: C not read). A fp32,
// B fp32 or bf16 (uint16_t). op(A)[m][k] = TA ? A[k*lda+m] : A[m*lda+k];
// op(B)[k][n] = TB ? B[n*ldb+k] : B[k*ldb+n]. 64x64 tile, BK 16, 256 threads x (4x4) outputs.
constexpr int QL_SG_LD = 65;
template <bool TA, bool TB, typename BT>
__global__ void __launch_bounds__(256) ql_sgemm_kernel(
    int M, int N, int K, float alpha, const float* __restrict__ A, int lda,
    const BT* __restrict__ B, int ldb, float beta, float* __restrict__ C, int ldc
) {
    HSF_MMA_DYN_SMEM(ql_smem);
    float* As = reinterpret_cast<float*>(ql_smem);   // [16][65]: As[k][m]
    float* Bs = As + 16 * QL_SG_LD;                  // [16][65]: Bs[k][n]
    const int tid = threadIdx.x, tx = tid & 15, ty = tid >> 4;
    const int m0 = blockIdx.y * 64, n0 = blockIdx.x * 64;
    float acc[4][4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) acc[i][0] = acc[i][1] = acc[i][2] = acc[i][3] = 0.0f;
    for (int k0 = 0; k0 < K; k0 += 16) {
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int e = tid + 256 * i;
            int mm, kk;
            if (TA) { kk = e >> 6; mm = e & 63; } else { mm = e >> 4; kk = e & 15; }
            const int gm = m0 + mm, gk = k0 + kk;
            float v = 0.0f;
            if (gm < M && gk < K) v = TA ? A[static_cast<size_t>(gk) * lda + gm] : A[static_cast<size_t>(gm) * lda + gk];
            As[kk * QL_SG_LD + mm] = v;
            int nn;
            if (TB) { nn = e >> 4; kk = e & 15; } else { kk = e >> 6; nn = e & 63; }
            const int gn = n0 + nn, gk2 = k0 + kk;
            float bv = 0.0f;
            if (gn < N && gk2 < K) bv = ql_to_f32(TB ? B[static_cast<size_t>(gn) * ldb + gk2] : B[static_cast<size_t>(gk2) * ldb + gn]);
            Bs[kk * QL_SG_LD + nn] = bv;
        }
        __syncthreads();
        #pragma unroll
        for (int kk = 0; kk < 16; ++kk) {
            float a[4], b[4];
            #pragma unroll
            for (int i = 0; i < 4; ++i) { a[i] = As[kk * QL_SG_LD + ty + 16 * i]; b[i] = Bs[kk * QL_SG_LD + tx + 16 * i]; }
            #pragma unroll
            for (int i = 0; i < 4; ++i)
                #pragma unroll
                for (int j = 0; j < 4; ++j) acc[i][j] += a[i] * b[j];
        }
        __syncthreads();
    }
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int gm = m0 + ty + 16 * i;
        if (gm >= M) continue;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int gn = n0 + tx + 16 * j;
            if (gn >= N) continue;
            float* cp = C + static_cast<size_t>(gm) * ldc + gn;
            *cp = alpha * acc[i][j] + (beta != 0.0f ? beta * *cp : 0.0f);
        }
    }
}

// ------------------------------------------------------------------ MoE ----

// One warp per token: probs = softmax(logits) over all E (fp32), top-k by repeated warp argmax
// (descending, ties -> lower expert id), optional renormalization of the selected probs.
__global__ void moe_router_topk_kernel(
    const float* __restrict__ logits, float* __restrict__ probs, int* __restrict__ topk_idx,
    float* __restrict__ topk_w, int T, int E, int k, int norm
) {
    const int tok = static_cast<int>((blockIdx.x * blockDim.x + threadIdx.x) >> 5);
    const int lane = threadIdx.x & 31;
    if (tok >= T) return;  // warp-uniform
    const float* lr = logits + static_cast<size_t>(tok) * E;
    float v[QL_MAX_EPL];
    float mx = -INFINITY;
    #pragma unroll
    for (int i = 0; i < QL_MAX_EPL; ++i) {
        const int e = lane + 32 * i;
        v[i] = (e < E) ? lr[e] : -INFINITY;
        mx = fmaxf(mx, v[i]);
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, off));
    float sum = 0.0f;
    #pragma unroll
    for (int i = 0; i < QL_MAX_EPL; ++i) {
        const int e = lane + 32 * i;
        v[i] = (e < E) ? expf(v[i] - mx) : 0.0f;
        sum += v[i];
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, off);
    const float inv = 1.0f / sum;
    #pragma unroll
    for (int i = 0; i < QL_MAX_EPL; ++i) {
        const int e = lane + 32 * i;
        v[i] *= inv;
        if (probs && e < E) probs[static_cast<size_t>(tok) * E + e] = v[i];
    }
    float ssel = 0.0f;
    for (int j = 0; j < k; ++j) {
        float bv = -1.0f;
        int bi = 0x7fffffff;
        #pragma unroll
        for (int i = 0; i < QL_MAX_EPL; ++i) {
            const int e = lane + 32 * i;
            if (e < E && v[i] > bv) { bv = v[i]; bi = e; }  // increasing e: strict > keeps the lowest id
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, bv, off);
            const int oi = __shfl_xor_sync(0xffffffffu, bi, off);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
        #pragma unroll
        for (int i = 0; i < QL_MAX_EPL; ++i)
            if (lane + 32 * i == bi) v[i] = -2.0f;  // removed (probs are >= 0)
        ssel += bv;
        if (lane == 0) {
            topk_idx[static_cast<size_t>(tok) * k + j] = bi;
            topk_w[static_cast<size_t>(tok) * k + j] = bv;
        }
    }
    if (norm && lane == 0) {
        const float r = 1.0f / ssel;
        for (int j = 0; j < k; ++j) topk_w[static_cast<size_t>(tok) * k + j] *= r;
    }
}

// Block e counts the assignments routed to expert e (deterministic, no atomics). blockDim 256.
__global__ void moe_count_kernel(const int* __restrict__ topk_idx, int P, int* __restrict__ counts) {
    HSF_MMA_DYN_SMEM(ql_smem);
    int* red = reinterpret_cast<int*>(ql_smem);
    const int e = blockIdx.x, lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    int cnt = 0;
    for (int base = 0; base < P; base += blockDim.x) {
        const int id = base + threadIdx.x;
        const bool f = id < P && topk_idx[id] == e;
        cnt += __popc(__ballot_sync(0xffffffffu, f));
    }
    if (lane == 0) red[warp] = cnt;
    __syncthreads();
    if (threadIdx.x == 0) {
        int s = 0;
        for (int i = 0; i < static_cast<int>(blockDim.x >> 5); ++i) s += red[i];
        counts[e] = s;
    }
}

// Exclusive scan of counts -> offsets[E+1], tile_offsets[E+1] (row tiles of `bm`). One thread.
__global__ void moe_offsets_kernel(const int* __restrict__ counts, int E, int bm, int* __restrict__ offsets, int* __restrict__ tile_offsets) {
    if (threadIdx.x != 0 || blockIdx.x != 0) return;
    int o = 0, to = 0;
    for (int e = 0; e < E; ++e) {
        offsets[e] = o; tile_offsets[e] = to;
        o += counts[e]; to += (counts[e] + bm - 1) / bm;
    }
    offsets[E] = o; tile_offsets[E] = to;
}

// Block e writes the assignments of expert e in increasing assignment order (stable counting sort):
// perm_token[pos] = token, perm_w[pos] = routing weight, inv[assignment] = pos. blockDim 256.
__global__ void moe_scatter_kernel(
    const int* __restrict__ topk_idx, const float* __restrict__ topk_w, int P, int k,
    const int* __restrict__ offsets, int* __restrict__ perm_token, float* __restrict__ perm_w, int* __restrict__ inv
) {
    HSF_MMA_DYN_SMEM(ql_smem);
    int* wcnt = reinterpret_cast<int*>(ql_smem);
    const int e = blockIdx.x, lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int nw = static_cast<int>(blockDim.x >> 5);
    int running = offsets[e];
    for (int base = 0; base < P; base += blockDim.x) {
        const int id = base + threadIdx.x;
        const bool f = id < P && topk_idx[id] == e;
        const unsigned bal = __ballot_sync(0xffffffffu, f);
        if (lane == 0) wcnt[warp] = __popc(bal);
        __syncthreads();
        int before = 0, total = 0;
        for (int i = 0; i < nw; ++i) {
            const int c = wcnt[i];
            if (i < warp) before += c;
            total += c;
        }
        if (f) {
            const int pos = running + before + __popc(bal & ((1u << lane) - 1u));
            perm_token[pos] = id / k;
            perm_w[pos] = topk_w[id];
            inv[id] = pos;
        }
        running += total;
        __syncthreads();
    }
}

// dst[t, :] (+)= sum_j w[t*k+j] * src[inv[t*k+j], :] (w == nullptr -> 1). Deterministic gather.
__global__ void moe_combine_kernel(
    const float* __restrict__ src, const int* __restrict__ inv, const float* __restrict__ w,
    float* __restrict__ dst, int T, int H, int k, int accumulate
) {
    const int n4 = H / 4;
    const long long idx = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= static_cast<long long>(T) * n4) return;
    const int t = static_cast<int>(idx / n4), c = static_cast<int>(idx % n4) * 4;
    float4* dp = reinterpret_cast<float4*>(dst + static_cast<size_t>(t) * H + c);
    float4 a;
    if (accumulate) a = *dp; else a.x = a.y = a.z = a.w = 0.0f;
    for (int j = 0; j < k; ++j) {
        const int id = t * k + j;
        const float ww = w ? w[id] : 1.0f;
        const float4 v = *reinterpret_cast<const float4*>(src + static_cast<size_t>(inv[id]) * H + c);
        a.x += ww * v.x; a.y += ww * v.y; a.z += ww * v.z; a.w += ww * v.w;
    }
    *dp = a;
}

// dw[id] = <dy[id / k, :], yp[inv[id], :]>. One warp per assignment.
__global__ void moe_dweight_kernel(
    const float* __restrict__ dy, const float* __restrict__ yp, const int* __restrict__ inv,
    float* __restrict__ dw, int P, int H, int k
) {
    const int id = static_cast<int>((blockIdx.x * blockDim.x + threadIdx.x) >> 5);
    const int lane = threadIdx.x & 31;
    if (id >= P) return;
    const float* a = dy + static_cast<size_t>(id / k) * H;
    const float* b = yp + static_cast<size_t>(inv[id]) * H;
    float s = 0.0f;
    for (int c = lane * 4; c < H; c += 128) {
        const float4 x = *reinterpret_cast<const float4*>(a + c);
        const float4 y = *reinterpret_cast<const float4*>(b + c);
        s += x.x * y.x + x.y * y.y + x.z * y.z + x.w * y.w;
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) s += __shfl_xor_sync(0xffffffffu, s, off);
    if (lane == 0) dw[id] = s;
}

// Router backward, one warp per token: dw (d loss / d routing weight) -> d probs (through the
// optional renormalization w_j = p_j / S) -> d logits (softmax over all experts).
__global__ void moe_router_bwd_kernel(
    const float* __restrict__ probs, const int* __restrict__ topk_idx, const float* __restrict__ topk_w,
    const float* __restrict__ dw, float* __restrict__ dlogits, int T, int E, int k, int norm
) {
    const int tok = static_cast<int>((blockIdx.x * blockDim.x + threadIdx.x) >> 5);
    const int lane = threadIdx.x & 31;
    if (tok >= T) return;
    const float* pr = probs + static_cast<size_t>(tok) * E;
    int ej = 0;
    float pj = 0.0f, wj = 0.0f, dwj = 0.0f;
    if (lane < k) {
        ej = topk_idx[static_cast<size_t>(tok) * k + lane];
        pj = pr[ej];
        wj = topk_w[static_cast<size_t>(tok) * k + lane];
        dwj = dw[static_cast<size_t>(tok) * k + lane];
    }
    float S = pj, cdot = dwj * wj;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        S += __shfl_xor_sync(0xffffffffu, S, off);
        cdot += __shfl_xor_sync(0xffffffffu, cdot, off);
    }
    const float dpj = (lane < k) ? (norm ? (dwj - cdot) / S : dwj) : 0.0f;
    float sdp = dpj * pj;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) sdp += __shfl_xor_sync(0xffffffffu, sdp, off);
    float dpe[QL_MAX_EPL];
    #pragma unroll
    for (int i = 0; i < QL_MAX_EPL; ++i) dpe[i] = 0.0f;
    for (int j = 0; j < k; ++j) {
        const int e = __shfl_sync(0xffffffffu, ej, j);
        const float d = __shfl_sync(0xffffffffu, dpj, j);
        #pragma unroll
        for (int i = 0; i < QL_MAX_EPL; ++i)
            if (lane + 32 * i == e) dpe[i] += d;
    }
    #pragma unroll
    for (int i = 0; i < QL_MAX_EPL; ++i) {
        const int e = lane + 32 * i;
        if (e < E) dlogits[static_cast<size_t>(tok) * E + e] = pr[e] * (dpe[i] - sdp);
    }
}

// ============================================================ host side ====
#ifndef HSF_ATTN_SIM
#define QL_LAUNCH(K, G, B, S, ...) K<<<G, B, S>>>(__VA_ARGS__)
inline void* ql_dmalloc(size_t n) { void* p = nullptr; return cudaMalloc(&p, n ? n : 4) == cudaSuccess ? p : nullptr; }
inline void ql_dfree(void* p) { if (p) cudaFree(p); }
inline void ql_h2d(void* d, const void* h, size_t n) { cudaMemcpy(d, h, n, cudaMemcpyHostToDevice); }
inline void ql_d2h(void* h, const void* d, size_t n) { cudaMemcpy(h, d, n, cudaMemcpyDeviceToHost); }
inline bool ql_sync() { return cudaDeviceSynchronize() == cudaSuccess && cudaGetLastError() == cudaSuccess; }
#endif
#define QL_K(...) __VA_ARGS__

template <int BM, int MODE, bool GROUPED>
inline void ql_gemm_launch_t(const QlGemmArgs& a, int grid_x) {
    if (grid_x <= 0) return;
    dim3 grid(static_cast<unsigned>(grid_x), static_cast<unsigned>(MODE == QL_FWD_SWIGLU ? a.Nc / 64 : (a.Nc + QL_BN - 1) / QL_BN));
    constexpr size_t smem = ql_gemm_smem<BM, MODE>();
    QL_LAUNCH(QL_K(ql_nf4_gemm_kernel<BM, MODE, GROUPED>), grid, BM * 2, smem, a);
}

// 128-row tiles only when they still give >= ~2 waves of blocks on a 108-SM A100.
inline int ql_pick_bm(int M, int Nc) {
    const long long t128 = static_cast<long long>((M + 127) / 128) * ((Nc + QL_BN - 1) / QL_BN);
    return (M >= 256 && t128 >= 216) ? 128 : 64;
}

inline QlGemmArgs ql_dense_args(const float* A, int lda, const uint8_t* w, const float* s, int w_in, int M, int Kr, int Nc,
                                float* C, int ldc, int accumulate) {
    QlGemmArgs a{};
    a.A = A; a.lda = lda; a.M = M; a.w0 = w; a.s0 = s; a.w_in = w_in; a.Kr = Kr; a.Nc = Nc;
    a.C = C; a.ldc = ldc; a.accumulate = accumulate;
    return a;
}

// Y[M, out] (+)= X W^T. bm: 0 = auto (GEMV for M <= 8), -1 = force GEMV, 64 / 128 = force tile.
inline void ql_nf4_fwd(const float* X, const uint8_t* w, const float* s, float* Y, int M, int in, int out, int accumulate, int bm = 0) {
    if (M <= 0) return;
    if (bm == -1 || (bm == 0 && M <= QL_GEMV_MAX_M)) {
        QL_LAUNCH(ql_nf4_gemv_kernel, dim3((out + 7) / 8), 256, 16 * sizeof(float), X, w, s, Y, M, in, out, accumulate);
        return;
    }
    if (bm == 0) bm = ql_pick_bm(M, out);
    const QlGemmArgs a = ql_dense_args(X, in, w, s, in, M, in, out, Y, out, accumulate);
    if (bm == 128) ql_gemm_launch_t<128, QL_FWD, false>(a, (M + 127) / 128);
    else ql_gemm_launch_t<64, QL_FWD, false>(a, (M + 63) / 64);
}

// dX[M, in] (+)= dY W.
inline void ql_nf4_bwd(const float* dY, const uint8_t* w, const float* s, float* dX, int M, int in, int out, int accumulate, int bm = 0) {
    if (M <= 0) return;
    if (bm == 0) bm = ql_pick_bm(M, in);
    const QlGemmArgs a = ql_dense_args(dY, out, w, s, in, M, out, in, dX, in, accumulate);
    if (bm == 128) ql_gemm_launch_t<128, QL_BWD, false>(a, (M + 127) / 128);
    else ql_gemm_launch_t<64, QL_BWD, false>(a, (M + 63) / 64);
}

template <bool TA, bool TB, typename BT>
inline void ql_sgemm(int M, int N, int K, float alpha, const float* A, int lda, const BT* B, int ldb, float beta, float* C, int ldc) {
    if (M <= 0 || N <= 0) return;
    dim3 grid(static_cast<unsigned>((N + 63) / 64), static_cast<unsigned>((M + 63) / 64));
    QL_LAUNCH(QL_K(ql_sgemm_kernel<TA, TB, BT>), grid, 256, 2 * 16 * QL_SG_LD * sizeof(float), M, N, K, alpha, A, lda, B, ldb, beta, C, ldc);
}

inline void ql_lora_fwd(const float* x, const float* A, const float* B, float* tmp, float* y, int M, int in, int out, int r, float s) {
    ql_sgemm<false, true, float>(M, r, in, 1.0f, x, in, A, in, 0.0f, tmp, r);
    ql_sgemm<false, true, float>(M, out, r, s, tmp, r, B, r, 1.0f, y, out);
}

inline void ql_lora_bwd(const float* x, const float* A, const float* B, const float* tmp, const float* dy, float* dtmp,
                        float* dx, float* dA, float* dB, int M, int in, int out, int r, float s) {
    ql_sgemm<false, false, float>(M, r, out, s, dy, out, B, r, 0.0f, dtmp, r);    // dtmp = s dy B
    ql_sgemm<true, false, float>(out, r, M, s, dy, out, tmp, r, 1.0f, dB, r);     // dB += s dy^T tmp
    ql_sgemm<true, false, float>(r, in, M, 1.0f, dtmp, r, x, in, 1.0f, dA, in);   // dA += dtmp^T x
    if (dx) ql_sgemm<false, false, float>(M, in, r, 1.0f, dtmp, r, A, in, 1.0f, dx, in);  // dx += dtmp A
}

inline bool ql_moe_valid(const HsfMoeWeights& w) {
    return w.hidden > 0 && w.inter > 0 && w.hidden % 64 == 0 && w.inter % 64 == 0 && w.n_experts >= 1 &&
           w.n_experts <= 32 * QL_MAX_EPL && w.top_k >= 1 && w.top_k <= w.n_experts && w.top_k <= 32;
}

// Lays out the workspace in one allocation (256-byte aligned pieces); base == nullptr -> size only.
inline size_t ql_moe_ws_layout(const HsfMoeWeights& w, int T, char* base, HsfMoeWorkspace* ws) {
    const size_t P = static_cast<size_t>(T) * w.top_k, E = w.n_experts, H = w.hidden, I = w.inter;
    size_t off = 0;
    auto take = [&](size_t bytes) -> char* {
        char* p = base ? base + off : nullptr;
        off += (bytes + 255) & ~static_cast<size_t>(255);
        return p;
    };
    HsfMoeWorkspace l{};
    l.logits = reinterpret_cast<float*>(take(T * E * 4));
    l.probs = reinterpret_cast<float*>(take(T * E * 4));
    l.topk_idx = reinterpret_cast<int32_t*>(take(P * 4));
    l.topk_w = reinterpret_cast<float*>(take(P * 4));
    l.counts = reinterpret_cast<int32_t*>(take(E * 4));
    l.offsets = reinterpret_cast<int32_t*>(take((E + 1) * 4));
    l.tile_offsets = reinterpret_cast<int32_t*>(take((E + 1) * 4));
    l.perm_token = reinterpret_cast<int32_t*>(take(P * 4));
    l.perm_w = reinterpret_cast<float*>(take(P * 4));
    l.inv = reinterpret_cast<int32_t*>(take(P * 4));
    l.gu = reinterpret_cast<float*>(take(P * 2 * I * 4));
    l.h = reinterpret_cast<float*>(take(P * I * 4));
    l.yp = reinterpret_cast<float*>(take(P * H * 4));
    l.dw = reinterpret_cast<float*>(take(P * 4));
    l.dlogits = reinterpret_cast<float*>(take(T * E * 4));
    l.dxp = reinterpret_cast<float*>(take(P * H * 4));
    if (ws) *ws = l;
    return off;
}

inline QlGemmArgs ql_moe_args(const HsfMoeWeights& w, const HsfMoeWorkspace& ws) {
    QlGemmArgs a{};
    a.offsets = ws.offsets; a.tile_offsets = ws.tile_offsets; a.n_experts = w.n_experts;
    return a;
}

inline void ql_moe_forward(const HsfMoeWeights& w, const HsfMoeWorkspace& ws, const float* x, float* y, int T, int accumulate) {
    const int H = w.hidden, I = w.inter, E = w.n_experts, k = w.top_k, P = T * k;
    if (T <= 0) return;
    ql_sgemm<false, true, uint16_t>(T, E, H, 1.0f, x, H, w.router_w, H, 0.0f, ws.logits, E);
    QL_LAUNCH(moe_router_topk_kernel, dim3((T + 7) / 8), 256, 0, ws.logits, ws.probs, ws.topk_idx, ws.topk_w, T, E, k, w.norm_topk);
    QL_LAUNCH(moe_count_kernel, dim3(E), 256, 8 * sizeof(int), ws.topk_idx, P, ws.counts);
    QL_LAUNCH(moe_offsets_kernel, dim3(1), 32, 0, ws.counts, E, QL_GROUP_BM, ws.offsets, ws.tile_offsets);
    QL_LAUNCH(moe_scatter_kernel, dim3(E), 256, 8 * sizeof(int), ws.topk_idx, ws.topk_w, P, k, ws.offsets, ws.perm_token, ws.perm_w, ws.inv);
    const int tiles = (P + QL_GROUP_BM - 1) / QL_GROUP_BM + E;  // upper bound on sum_e ceil(n_e / 64)
    QlGemmArgs a = ql_moe_args(w, ws);
    a.A = x; a.lda = H; a.a_rows = ws.perm_token;
    a.w0 = w.gate_codes; a.s0 = w.gate_scales; a.w1 = w.up_codes; a.s1 = w.up_scales;
    a.w_estride = static_cast<long long>(I) * H / 2; a.s_estride = static_cast<long long>(I) * H / 64;
    a.w_in = H; a.Kr = H; a.Nc = I; a.C = ws.h; a.ldc = I; a.gu_out = ws.gu;
    ql_gemm_launch_t<QL_GROUP_BM, QL_FWD_SWIGLU, true>(a, tiles);
    QlGemmArgs d = ql_moe_args(w, ws);
    d.A = ws.h; d.lda = I;
    d.w0 = w.down_codes; d.s0 = w.down_scales;
    d.w_estride = static_cast<long long>(H) * I / 2; d.s_estride = static_cast<long long>(H) * I / 64;
    d.w_in = I; d.Kr = I; d.Nc = H; d.C = ws.yp; d.ldc = H;
    ql_gemm_launch_t<QL_GROUP_BM, QL_FWD, true>(d, tiles);
    const long long n4 = static_cast<long long>(T) * (H / 4);
    QL_LAUNCH(moe_combine_kernel, dim3(static_cast<unsigned>((n4 + 255) / 256)), 256, 0, ws.yp, ws.inv, ws.topk_w, y, T, H, k, accumulate);
}

inline void ql_moe_backward(const HsfMoeWeights& w, const HsfMoeWorkspace& ws, const float* dy, float* dx, int T, int accumulate) {
    const int H = w.hidden, I = w.inter, E = w.n_experts, k = w.top_k, P = T * k;
    if (T <= 0) return;
    QL_LAUNCH(moe_dweight_kernel, dim3((P + 7) / 8), 256, 0, dy, ws.yp, ws.inv, ws.dw, P, H, k);
    const int tiles = (P + QL_GROUP_BM - 1) / QL_GROUP_BM + E;
    // dh = (w * dy[token]) Wd, fused with the SwiGLU backward: gu (g|u) -> (dg|du) in place.
    QlGemmArgs a = ql_moe_args(w, ws);
    a.A = dy; a.lda = H; a.a_rows = ws.perm_token; a.a_scale = ws.perm_w;
    a.w0 = w.down_codes; a.s0 = w.down_scales;
    a.w_estride = static_cast<long long>(H) * I / 2; a.s_estride = static_cast<long long>(H) * I / 64;
    a.w_in = I; a.Kr = H; a.Nc = I; a.C = ws.gu; a.ldc = 2 * I; a.gu_in = ws.gu;
    ql_gemm_launch_t<QL_GROUP_BM, QL_BWD_DSWIGLU, true>(a, tiles);
    // dxp = dg Wg + du Wu (reduction over the stacked [Wg; Wu] rows).
    QlGemmArgs b = ql_moe_args(w, ws);
    b.A = ws.gu; b.lda = 2 * I;
    b.w0 = w.gate_codes; b.s0 = w.gate_scales; b.w1 = w.up_codes; b.s1 = w.up_scales;
    b.w_estride = static_cast<long long>(I) * H / 2; b.s_estride = static_cast<long long>(I) * H / 64;
    b.w_in = H; b.Kr = 2 * I; b.Nc = H; b.C = ws.dxp; b.ldc = H;
    ql_gemm_launch_t<QL_GROUP_BM, QL_BWD_GU, true>(b, tiles);
    const long long n4 = static_cast<long long>(T) * (H / 4);
    QL_LAUNCH(moe_combine_kernel, dim3(static_cast<unsigned>((n4 + 255) / 256)), 256, 0, ws.dxp, ws.inv, static_cast<const float*>(nullptr), dx, T, H, k, accumulate);
    QL_LAUNCH(moe_router_bwd_kernel, dim3((T + 7) / 8), 256, 0, ws.probs, ws.topk_idx, ws.topk_w, ws.dw, ws.dlogits, T, E, k, w.norm_topk);
    ql_sgemm<false, false, uint16_t>(T, H, E, 1.0f, ws.dlogits, E, w.router_w, H, 1.0f, dx, H);
}

// ------------------------------------------------------------ self-test ----
// Shared by hsf_qlora_selftest (GPU) and the CPU simulator. Host data -> device, run, compare
// against hsfq_ref (fp64).
struct QlDevBuf {
    void* p = nullptr;
    QlDevBuf() = default;
    QlDevBuf(const QlDevBuf&) = delete;
    QlDevBuf& operator=(const QlDevBuf&) = delete;
    ~QlDevBuf() { ql_dfree(p); }
    template <class T> T* alloc(size_t n) { ql_dfree(p); p = ql_dmalloc(n * sizeof(T)); return static_cast<T*>(p); }
    template <class T> T* up(const std::vector<T>& v) { T* d = alloc<T>(v.size()); if (d) ql_h2d(d, v.data(), v.size() * sizeof(T)); return d; }
};
template <class T> inline std::vector<T> ql_down(const T* d, size_t n) {
    std::vector<T> v(n);
    ql_d2h(v.data(), d, n * sizeof(T));
    return v;
}

struct QlNf4Host {
    std::vector<uint8_t> codes;
    std::vector<float> scales, deq, deq_bf;
    void make(const std::vector<float>& w, int rows, int cols) {
        codes.assign(static_cast<size_t>(rows) * cols / 2, 0);
        scales.assign(static_cast<size_t>(rows) * cols / 64, 0.0f);
        hsfq_ref::nf4_quantize(w.data(), rows, cols, codes.data(), scales.data());
        deq = hsfq_ref::nf4_dequant(codes.data(), scales.data(), rows, cols);
        deq_bf = hsfq_ref::rounded(deq, true);
    }
};

// One MoE configuration: returns false on allocation failure. errs: y_bf, dx_bf, y_fp32, dx_fp32,
// router abs err, topk bad, perm bad.
inline bool ql_selftest_moe(uint64_t seed, int T, int H, int I, int E, int k, int norm, int accumulate, double* out7) {
    using namespace hsfq_ref;
    Rng rng(seed);
    std::vector<float> x = rng.vec(static_cast<size_t>(T) * H, 1.0f);
    std::vector<float> wr_f = rng.vec(static_cast<size_t>(E) * H, 0.15f);
    std::vector<uint16_t> wr_bits(wr_f.size());
    for (size_t i = 0; i < wr_f.size(); ++i) { wr_bits[i] = f2bf_bits(wr_f[i]); wr_f[i] = bf_bits2f(wr_bits[i]); }
    QlNf4Host G, U, D;
    G.make(rng.vec(static_cast<size_t>(E) * I * H, 0.08f), E * I, H);
    U.make(rng.vec(static_cast<size_t>(E) * I * H, 0.08f), E * I, H);
    D.make(rng.vec(static_cast<size_t>(E) * H * I, 0.08f), E * H, I);
    std::vector<float> dy = rng.vec(static_cast<size_t>(T) * H, 1.0f);
    std::vector<float> y0 = accumulate ? rng.vec(static_cast<size_t>(T) * H, 1.0f) : std::vector<float>(static_cast<size_t>(T) * H, 0.0f);
    std::vector<float> dx0 = accumulate ? rng.vec(static_cast<size_t>(T) * H, 1.0f) : std::vector<float>(static_cast<size_t>(T) * H, 0.0f);

    QlDevBuf bx, bwr, bgc, bgs, buc, bus, bdc, bds, bdy, by, bdx, bws;
    HsfMoeWeights w{};
    w.hidden = H; w.inter = I; w.n_experts = E; w.top_k = k; w.norm_topk = norm;
    w.router_w = bwr.up(wr_bits);
    w.gate_codes = bgc.up(G.codes); w.gate_scales = bgs.up(G.scales);
    w.up_codes = buc.up(U.codes); w.up_scales = bus.up(U.scales);
    w.down_codes = bdc.up(D.codes); w.down_scales = bds.up(D.scales);
    const float* dxv = bx.up(x);
    const float* ddy = bdy.up(dy);
    float* dyout = by.up(y0);
    float* ddx = bdx.up(dx0);
    const size_t wsb = ql_moe_ws_layout(w, T, nullptr, nullptr);
    char* wsbase = bws.alloc<char>(wsb);
    if (!w.router_w || !w.gate_codes || !w.gate_scales || !w.up_codes || !w.up_scales || !w.down_codes || !w.down_scales ||
        !dxv || !ddy || !dyout || !ddx || !wsbase) return false;
    HsfMoeWorkspace ws{};
    ql_moe_ws_layout(w, T, wsbase, &ws);
    ql_moe_forward(w, ws, dxv, dyout, T, accumulate);
    if (!ql_sync()) return false;
    // Download routing state before the backward (which overwrites gu only).
    const int P = T * k;
    std::vector<int> topk = ql_down(ws.topk_idx, static_cast<size_t>(P));
    std::vector<float> topw = ql_down(ws.topk_w, static_cast<size_t>(P));
    std::vector<float> probs = ql_down(ws.probs, static_cast<size_t>(T) * E);
    std::vector<int> offs = ql_down(ws.offsets, static_cast<size_t>(E) + 1);
    std::vector<int> ptok = ql_down(ws.perm_token, static_cast<size_t>(P));
    std::vector<float> pw = ql_down(ws.perm_w, static_cast<size_t>(P));
    std::vector<int> inv = ql_down(ws.inv, static_cast<size_t>(P));
    std::vector<float> yk = ql_down(dyout, static_cast<size_t>(T) * H);
    ql_moe_backward(w, ws, ddy, ddx, T, accumulate);
    if (!ql_sync()) return false;
    std::vector<float> dxk = ql_down(ddx, static_cast<size_t>(T) * H);

    MoeRef rb, rf;
    moe_forward(rb, x, wr_f, G.deq_bf, U.deq_bf, D.deq_bf, topk, T, H, I, E, k, norm != 0, true);
    moe_backward(rb, x, wr_f, G.deq_bf, U.deq_bf, D.deq_bf, topk, dy, T, H, I, E, k, norm != 0, true);
    moe_forward(rf, x, wr_f, G.deq, U.deq, D.deq, topk, T, H, I, E, k, norm != 0, false);
    moe_backward(rf, x, wr_f, G.deq, U.deq, D.deq, topk, dy, T, H, I, E, k, norm != 0, false);
    out7[0] = rel_err(yk.data(), accumulate ? y0.data() : nullptr, rb.y);
    out7[1] = rel_err(dxk.data(), accumulate ? dx0.data() : nullptr, rb.dx);
    out7[2] = rel_err(yk.data(), accumulate ? y0.data() : nullptr, rf.y);
    out7[3] = rel_err(dxk.data(), accumulate ? dx0.data() : nullptr, rf.dx);
    double pe = 0;
    for (size_t i = 0; i < probs.size(); ++i) pe = std::max(pe, std::fabs(probs[i] - rb.probs[i]));
    out7[4] = pe;
    out7[5] = check_topk(topk, rb.probs, T, E, k, 1e-6);
    // Permutation: offsets = prefix counts, inv bijective, rows grouped by expert, stable, weights.
    int bad = 0;
    std::vector<int> cnt(E, 0);
    for (int id = 0; id < P; ++id) if (topk[id] >= 0 && topk[id] < E) cnt[topk[id]]++;
    if (offs[0] != 0) bad++;
    for (int e = 0; e < E; ++e) if (offs[e + 1] - offs[e] != cnt[e]) bad++;
    std::vector<int> seen(P, 0);
    for (int id = 0; id < P; ++id) {
        const int pos = inv[id];
        if (pos < 0 || pos >= P || seen[pos]++) { bad++; continue; }
        const int e = topk[id];
        if (pos < offs[e] || pos >= offs[e + 1]) bad++;
        if (ptok[pos] != id / k) bad++;
        if (pw[pos] != topw[id]) bad++;
    }
    for (int id = 0; id + 1 < P; ++id)
        for (int id2 = id + 1; id2 < P && id2 < id + 4 * k; ++id2)
            if (topk[id] == topk[id2] && inv[id] > inv[id2]) bad++;  // stability (local window)
    out7[6] = bad;
    return true;
}

// Fills errs[HSF_QL_ST_N]; returns false on allocation / launch failure.
inline bool ql_selftest_body(uint64_t seed, float* errs) {
    using namespace hsfq_ref;
    for (int i = 0; i < HSF_QL_ST_N; ++i) errs[i] = INFINITY;
    Rng rng(seed);
    // ---- dense NF4 GEMMs: M tail (133), N half tile (out 320 / in 192) ----
    const int M = 133, in = 192, out = 320;
    QlNf4Host W;
    W.make(rng.vec(static_cast<size_t>(out) * in, 0.1f), out, in);
    std::vector<float> X = rng.vec(static_cast<size_t>(M) * in, 1.0f);
    std::vector<float> dY = rng.vec(static_cast<size_t>(M) * out, 1.0f);
    std::vector<float> Y0 = rng.vec(static_cast<size_t>(M) * out, 1.0f);
    std::vector<float> dX0 = rng.vec(static_cast<size_t>(M) * in, 1.0f);
    const std::vector<double> yb = gemm_fwd(rounded(X, true), W.deq_bf, M, in, out);
    const std::vector<double> yf = gemm_fwd(X, W.deq, M, in, out);
    const std::vector<double> dxb = gemm_bwd(rounded(dY, true), W.deq_bf, M, in, out);
    QlDevBuf bc, bs, bx, bdy, by, bdx;
    const uint8_t* dc = bc.up(W.codes);
    const float* ds = bs.up(W.scales);
    const float* dX = bx.up(X);
    const float* ddY = bdy.up(dY);
    float* dYo = by.alloc<float>(Y0.size());
    float* ddX = bdx.alloc<float>(dX0.size());
    if (!dc || !ds || !dX || !ddY || !dYo || !ddX) return false;
    const int bms[2] = {64, 128};
    for (int i = 0; i < 2; ++i) {
        ql_nf4_fwd(dX, dc, ds, dYo, M, in, out, 0, bms[i]);
        if (!ql_sync()) return false;
        std::vector<float> y = ql_down(dYo, Y0.size());
        errs[HSF_QL_ST_FWD_BM64 + i] = static_cast<float>(rel_err(y.data(), nullptr, yb));
        if (i == 0) errs[HSF_QL_ST_FWD_FP32] = static_cast<float>(rel_err(y.data(), nullptr, yf));
        ql_h2d(ddX, dX0.data(), dX0.size() * 4);
        ql_nf4_bwd(ddY, dc, ds, ddX, M, in, out, 1, bms[i]);
        if (!ql_sync()) return false;
        std::vector<float> dx = ql_down(ddX, dX0.size());
        errs[HSF_QL_ST_BWD_BM64 + i] = static_cast<float>(rel_err(dx.data(), dX0.data(), dxb));
    }
    ql_h2d(dYo, Y0.data(), Y0.size() * 4);
    ql_nf4_fwd(dX, dc, ds, dYo, M, in, out, 1, 0);
    if (!ql_sync()) return false;
    {
        std::vector<float> y = ql_down(dYo, Y0.size());
        errs[HSF_QL_ST_FWD_ACCUM] = static_cast<float>(rel_err(y.data(), Y0.data(), yb));
    }
    {   // GEMV (M = 5, fp32)
        const int Mg = 5;
        std::vector<float> Xg(X.begin(), X.begin() + static_cast<size_t>(Mg) * in);
        const std::vector<double> ygr = gemm_fwd(Xg, W.deq, Mg, in, out);
        ql_nf4_fwd(dX, dc, ds, dYo, Mg, in, out, 0, -1);
        if (!ql_sync()) return false;
        std::vector<float> y = ql_down(dYo, static_cast<size_t>(Mg) * out);
        errs[HSF_QL_ST_GEMV] = static_cast<float>(rel_err(y.data(), nullptr, ygr));
    }
    {   // LoRA
        const int r = 16;
        const float sc = 2.0f;
        std::vector<float> A = rng.vec(static_cast<size_t>(r) * in, 0.2f), B = rng.vec(static_cast<size_t>(out) * r, 0.2f);
        std::vector<float> dA0 = rng.vec(A.size(), 0.5f), dB0 = rng.vec(B.size(), 0.5f);
        LoraRef L = lora(X, A, B, dY, M, in, out, r, sc);
        QlDevBuf ba, bb, bt, bdt, bda, bdb;
        const float* dA = ba.up(A);
        const float* dB = bb.up(B);
        float* dtmp = bt.alloc<float>(static_cast<size_t>(M) * r);
        float* ddtmp = bdt.alloc<float>(static_cast<size_t>(M) * r);
        float* ddA = bda.up(dA0);
        float* ddB = bdb.up(dB0);
        if (!dA || !dB || !dtmp || !ddtmp || !ddA || !ddB) return false;
        ql_h2d(dYo, Y0.data(), Y0.size() * 4);
        ql_h2d(ddX, dX0.data(), dX0.size() * 4);
        ql_lora_fwd(dX, dA, dB, dtmp, dYo, M, in, out, r, sc);
        ql_lora_bwd(dX, dA, dB, dtmp, ddY, ddtmp, ddX, ddA, ddB, M, in, out, r, sc);
        if (!ql_sync()) return false;
        std::vector<float> y = ql_down(dYo, Y0.size()), dx = ql_down(ddX, dX0.size());
        std::vector<float> ga = ql_down(ddA, A.size()), gb = ql_down(ddB, B.size());
        errs[HSF_QL_ST_LORA_Y] = static_cast<float>(rel_err(y.data(), Y0.data(), L.y_delta));
        errs[HSF_QL_ST_LORA_DX] = static_cast<float>(rel_err(dx.data(), dX0.data(), L.dx));
        errs[HSF_QL_ST_LORA_DA] = static_cast<float>(rel_err(ga.data(), dA0.data(), L.dA));
        errs[HSF_QL_ST_LORA_DB] = static_cast<float>(rel_err(gb.data(), dB0.data(), L.dB));
    }
    // ---- MoE: (1) multi-tile experts, renorm, accumulate, H half tile; (2) k=3, no renorm,
    // empty experts, I half tile (DSWIGLU), overwrite ----
    double m1[7], m2[7];
    if (!ql_selftest_moe(seed + 1, 300, 192, 128, 4, 2, 1, 1, m1)) return false;
    if (!ql_selftest_moe(seed + 2, 7, 128, 192, 8, 3, 0, 0, m2)) return false;
    errs[HSF_QL_ST_MOE_Y] = static_cast<float>(m1[0]);
    errs[HSF_QL_ST_MOE_DX] = static_cast<float>(m1[1]);
    errs[HSF_QL_ST_MOE_Y_FP32] = static_cast<float>(m1[2]);
    errs[HSF_QL_ST_MOE_DX_FP32] = static_cast<float>(m1[3]);
    errs[HSF_QL_ST_ROUTER_P] = static_cast<float>(std::max(m1[4], m2[4]));
    errs[HSF_QL_ST_TOPK_BAD] = static_cast<float>(m1[5] + m2[5]);
    errs[HSF_QL_ST_PERM_BAD] = static_cast<float>(m1[6] + m2[6]);
    errs[HSF_QL_ST_MOE2_Y] = static_cast<float>(m2[0]);
    errs[HSF_QL_ST_MOE2_DX] = static_cast<float>(m2[1]);
    static const float tol[HSF_QL_ST_ALL_PASS] = {1e-4f, 1e-4f, 1e-4f, 2e-2f, 1e-4f, 1e-4f, 1e-4f, 1e-4f, 1e-4f, 1e-4f,
                                                  1e-4f, 1e-5f, 0.5f, 0.5f, 2e-3f, 5e-3f, 3e-2f, 5e-2f, 2e-3f, 5e-3f};
    bool pass = true;
    for (int i = 0; i < HSF_QL_ST_ALL_PASS; ++i) pass = pass && (errs[i] < tol[i]);  // NaN fails
    errs[HSF_QL_ST_ALL_PASS] = pass ? 1.0f : 0.0f;
    return true;
}
