// Helium QLoRA / Qwen3-MoE CUDA translation unit: NF4 tensor-core GEMMs, LoRA, MoE routing /
// permutation / grouped expert GEMMs and their backward, plus a self-test and micro-benchmark.
// Kernels and host orchestration live in helium_qlora.cuh (also run by the CPU warp simulator,
// scripts/sim_qlora.sh); the C ABI is declared in helium_qlora_api.h. Compiled by build.rs when the
// `cuda` feature is on (same arch flags as helium_cuda.cu: sm_80 SASS + compute_80/compute_75 PTX).
#include "helium_gpu_compat.h"
#if !defined(__HIP_PLATFORM_AMD__) && !defined(HELIUM_USE_ROCM)
#include <cublas_v2.h>
#endif
#include <algorithm>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include "helium_qlora_api.h"
#include "helium_qlora_ref.h"
#include "helium_stream.h"

// All launches / cuBLAS calls / async copies of this TU go to the calling thread's current stream.
#define QL_STREAM static_cast<cudaStream_t>(hsf_get_stream())

namespace {
#include "helium_attn_mma.cuh"   // mma_bf16_16816, bf16 packing helpers, HSF_MMA_DYN_SMEM
#include "helium_qlora.cuh"
#include "helium_fp4.cuh"

// Tensor-core paths need sm_80+ (mma.sync bf16). Cached per process (device 0 / current device).
bool ql_supported() {
    static int cc = -1;
    if (cc < 0) {
        cc = 0;
        int n = 0, dev = 0, major = 0;
        if (cudaGetDeviceCount(&n) == cudaSuccess && n > 0 && cudaGetDevice(&dev) == cudaSuccess &&
            cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess) cc = major;
    }
    return cc >= 8;
}

int32_t ql_status() { return cudaGetLastError() == cudaSuccess ? 1 : -1; }

// cuBLAS handle of the current device (lazily created; nullptr if unavailable -> SIMT fallback).
cublasHandle_t ql_blas() {
    constexpr int MAXD = 64;
    static cublasHandle_t h[MAXD];
    static bool failed[MAXD];
    int d = -1;
    if (cudaGetDevice(&d) != cudaSuccess || d < 0 || d >= MAXD || failed[d]) return nullptr;
    if (!h[d]) {
        if (cublasCreate(&h[d]) != CUBLAS_STATUS_SUCCESS) { failed[d] = true; h[d] = nullptr; return nullptr; }
        // fixed workspace: cuBLAS never allocates inside a step / CUDA-graph capture
        void* ws = nullptr;
        if (cudaMalloc(&ws, 32u << 20) == cudaSuccess) cublasSetWorkspace(h[d], ws, 32u << 20);
    }
    cublasSetStream(h[d], QL_STREAM);
    return h[d];
}

// LoRA GEMMs through cuBLAS FP32 SGEMM (row-major problems as column-major GEMMs). The SIMT 64x64 tiles
// of ql_sgemm leave most SMs idle for the skinny rank-r shapes (e.g. 32 blocks for M = 2048, r = 16).
bool ql_lora_fwd_blas(const float* x, const float* A, const float* B, float* tmp, float* y, int M, int in, int out, int r, float s) {
    cublasHandle_t h = ql_blas();
    if (!h) return false;
    const float one = 1.0f, zero = 0.0f;
    // tmp^T [r, M] = A^T(col-major [in, r] -> op T) * x^T [in, M]
    if (cublasSgemm(h, CUBLAS_OP_T, CUBLAS_OP_N, r, M, in, &one, A, in, x, in, &zero, tmp, r) != CUBLAS_STATUS_SUCCESS) return false;
    // y^T [out, M] += s * B^T(col-major [r, out] -> op T) * tmp^T [r, M]
    return cublasSgemm(h, CUBLAS_OP_T, CUBLAS_OP_N, out, M, r, &s, B, r, tmp, r, &one, y, out) == CUBLAS_STATUS_SUCCESS;
}

bool ql_lora_bwd_blas(const float* x, const float* A, const float* B, const float* tmp, const float* dy, float* dtmp,
                      float* dx, float* dA, float* dB, int M, int in, int out, int r, float s) {
    cublasHandle_t h = ql_blas();
    if (!h) return false;
    const float one = 1.0f, zero = 0.0f;
    // dtmp = s dy B:      dtmp^T [r, M] = B(col-major [r, out]) * dy^T [out, M]
    if (cublasSgemm(h, CUBLAS_OP_N, CUBLAS_OP_N, r, M, out, &s, B, r, dy, out, &zero, dtmp, r) != CUBLAS_STATUS_SUCCESS) return false;
    // dB += s dy^T tmp:   dB^T [r, out] += tmp^T [r, M] * dy [M, out] (dy col-major [out, M] -> op T)
    if (cublasSgemm(h, CUBLAS_OP_N, CUBLAS_OP_T, r, out, M, &s, tmp, r, dy, out, &one, dB, r) != CUBLAS_STATUS_SUCCESS) return false;
    // dA += dtmp^T x:     dA^T [in, r] += x^T [in, M] * dtmp [M, r] (dtmp col-major [r, M] -> op T)
    if (cublasSgemm(h, CUBLAS_OP_N, CUBLAS_OP_T, in, r, M, &one, x, in, dtmp, r, &one, dA, in) != CUBLAS_STATUS_SUCCESS) return false;
    // dx += dtmp A:       dx^T [in, M] += A^T(col-major [in, r]) * dtmp^T [r, M]
    if (dx && cublasSgemm(h, CUBLAS_OP_N, CUBLAS_OP_N, in, M, r, &one, A, in, dtmp, r, &one, dx, in) != CUBLAS_STATUS_SUCCESS) return false;
    return true;
}
}  // namespace

extern "C" {

int32_t hsf_nf4_linear_fwd(const float* x, const uint8_t* codes, const float* scales, float* y,
                           int32_t m, int32_t in_features, int32_t out_features, int32_t accumulate) {
    if (m < 0 || in_features <= 0 || out_features <= 0 || in_features % 64 || out_features % 64) return -1;
    if (!ql_supported()) return 0;
    ql_nf4_fwd(x, codes, scales, y, m, in_features, out_features, accumulate, 0);
    return ql_status();
}

int32_t hsf_nf4_linear_bwd(const float* dy, const uint8_t* codes, const float* scales, float* dx,
                           int32_t m, int32_t in_features, int32_t out_features, int32_t accumulate) {
    if (m < 0 || in_features <= 0 || out_features <= 0 || in_features % 64 || out_features % 64) return -1;
    if (!ql_supported()) return 0;
    ql_nf4_bwd(dy, codes, scales, dx, m, in_features, out_features, accumulate, 0);
    return ql_status();
}

int32_t hsf_lora_fwd(const float* x, const float* a, const float* b, float* tmp, float* y,
                     int32_t m, int32_t in_features, int32_t out_features, int32_t rank, float scale) {
    if (m < 0 || in_features <= 0 || out_features <= 0 || rank <= 0) return -1;
    if (!ql_supported()) return 0;
    if (m == 0) return 1;
    if (m <= QL_GEMV_MAX_M || !ql_blas()) ql_lora_fwd(x, a, b, tmp, y, m, in_features, out_features, rank, scale);
    else if (!ql_lora_fwd_blas(x, a, b, tmp, y, m, in_features, out_features, rank, scale)) return -1;
    return ql_status();
}

int32_t hsf_lora_bwd(const float* x, const float* a, const float* b, const float* tmp, const float* dy,
                     float* dtmp, float* dx, float* da, float* db,
                     int32_t m, int32_t in_features, int32_t out_features, int32_t rank, float scale) {
    if (m < 0 || in_features <= 0 || out_features <= 0 || rank <= 0) return -1;
    if (!ql_supported()) return 0;
    if (m == 0) return 1;
    if (!ql_blas()) ql_lora_bwd(x, a, b, tmp, dy, dtmp, dx, da, db, m, in_features, out_features, rank, scale);
    else if (!ql_lora_bwd_blas(x, a, b, tmp, dy, dtmp, dx, da, db, m, in_features, out_features, rank, scale)) return -1;
    return ql_status();
}

uint64_t hsf_moe_workspace_bytes(const HsfMoeWeights* w, int32_t tokens) {
    if (!w || !ql_moe_valid(*w) || tokens < 0) return 0;
    return static_cast<uint64_t>(ql_moe_ws_layout(*w, tokens, nullptr, nullptr));
}

int32_t hsf_moe_workspace_carve(const HsfMoeWeights* w, int32_t tokens, void* base, HsfMoeWorkspace* ws) {
    if (!w || !ws || !base || !ql_moe_valid(*w) || tokens < 0) return -1;
    ql_moe_ws_layout(*w, tokens, static_cast<char*>(base), ws);
    return 1;
}

int32_t hsf_moe_forward(const HsfMoeWeights* w, const HsfMoeWorkspace* ws, const float* x, float* y,
                        int32_t tokens, int32_t accumulate) {
    if (!w || !ws || !ql_moe_valid(*w) || tokens < 0) return -1;
    if (!ql_supported()) return 0;
    ql_moe_forward(*w, *ws, x, y, tokens, accumulate);
    return ql_status();
}

int32_t hsf_moe_backward(const HsfMoeWeights* w, const HsfMoeWorkspace* ws, const float* dy, float* dx,
                         int32_t tokens, int32_t accumulate) {
    if (!w || !ws || !ql_moe_valid(*w) || tokens < 0) return -1;
    if (!ql_supported()) return 0;
    ql_moe_backward(*w, *ws, dy, dx, tokens, accumulate);
    return ql_status();
}

void* hsf_ql_dev_alloc(uint64_t bytes) { return ql_dmalloc(static_cast<size_t>(bytes)); }
void hsf_ql_dev_free(void* p) { ql_dfree(p); }
int32_t hsf_ql_h2d(void* dst, const void* src, uint64_t bytes) {
    return cudaMemcpyAsync(dst, src, static_cast<size_t>(bytes), cudaMemcpyHostToDevice, QL_STREAM) == cudaSuccess ? 1 : -1;
}
int32_t hsf_ql_d2h(void* dst, const void* src, uint64_t bytes) {
    return cudaMemcpyAsync(dst, src, static_cast<size_t>(bytes), cudaMemcpyDeviceToHost, QL_STREAM) == cudaSuccess &&
                   cudaStreamSynchronize(QL_STREAM) == cudaSuccess ? 1 : -1;
}
int32_t hsf_ql_memset(void* dst, int32_t value, uint64_t bytes) {
    return cudaMemsetAsync(dst, value, static_cast<size_t>(bytes), QL_STREAM) == cudaSuccess ? 1 : -1;
}
int32_t hsf_ql_sync(void) { return ql_sync() ? 1 : -1; }

int32_t hsf_qlora_selftest(uint64_t seed, float* errs_out) {
    if (!errs_out) return -1;
    if (!ql_supported()) return 0;
    return ql_selftest_body(seed, errs_out) ? 1 : -1;
}

int32_t hsf_qlora_bench(int32_t m, int32_t in_features, int32_t out_features,
                        int32_t tokens, int32_t hidden, int32_t inter, int32_t n_experts, int32_t top_k,
                        int32_t iters, float* ms_out) {
    if (!ms_out || iters <= 0 || m <= 0 || in_features % 64 || out_features % 64 || in_features <= 0 || out_features <= 0)
        return -1;
    for (int i = 0; i < 8; ++i) ms_out[i] = -1.0f;
    if (!ql_supported()) return 0;
    HsfMoeWeights mw{};
    mw.hidden = hidden; mw.inter = inter; mw.n_experts = n_experts; mw.top_k = top_k; mw.norm_topk = 1;
    const bool do_moe = tokens > 0 && ql_moe_valid(mw);
    hsfq_ref::Rng rng(99);
    auto rand_bytes = [&](size_t n) { std::vector<uint8_t> v(n); for (auto& b : v) b = static_cast<uint8_t>(rng.next() * 128.0f + 128.0f); return v; };
    auto rand_f = [&](size_t n, float amp) { return rng.vec(n, amp); };

    const size_t nW = static_cast<size_t>(out_features) * in_features;
    QlDevBuf bc, bs, bx, by, bdy, bdx, bwf, ba, bb, bt, bdt, bda, bdb;
    const uint8_t* dc = bc.up(rand_bytes(nW / 2));
    const float* ds = bs.up(rand_f(nW / 64, 0.05f));
    const float* dxin = bx.up(rand_f(static_cast<size_t>(m) * in_features, 1.0f));
    float* dyo = by.alloc<float>(static_cast<size_t>(m) * out_features);
    const float* ddy = bdy.up(rand_f(static_cast<size_t>(m) * out_features, 1.0f));
    float* ddx = bdx.alloc<float>(static_cast<size_t>(m) * in_features);
    float* dwf = bwf.up(rand_f(nW, 0.05f));
    const int r = 16;
    const float* dA = ba.up(rand_f(static_cast<size_t>(r) * in_features, 0.1f));
    const float* dB = bb.up(rand_f(static_cast<size_t>(out_features) * r, 0.1f));
    float* dtmp = bt.alloc<float>(static_cast<size_t>(m) * r);
    float* ddtmp = bdt.alloc<float>(static_cast<size_t>(m) * r);
    float* ddA = bda.alloc<float>(static_cast<size_t>(r) * in_features);
    float* ddB = bdb.alloc<float>(static_cast<size_t>(out_features) * r);
    if (!dc || !ds || !dxin || !dyo || !ddy || !ddx || !dwf || !dA || !dB || !dtmp || !ddtmp || !ddA || !ddB) return -1;
    cudaMemset(ddA, 0, static_cast<size_t>(r) * in_features * 4);
    cudaMemset(ddB, 0, static_cast<size_t>(out_features) * r * 4);

    cublasHandle_t h = nullptr;
    if (cublasCreate(&h) != 0) return -1;
    cublasSetMathMode(h, CUBLAS_TF32_TENSOR_OP_MATH);

    cudaEvent_t e0, e1;
    cudaEventCreate(&e0); cudaEventCreate(&e1);
    auto time_it = [&](auto&& fn) -> float {
        fn();  // warm-up
        cudaEventRecord(e0);
        for (int it = 0; it < iters; ++it) fn();
        cudaEventRecord(e1);
        cudaEventSynchronize(e1);
        float ms = 0.0f;
        cudaEventElapsedTime(&ms, e0, e1);
        return ms / iters;
    };
    ms_out[0] = time_it([&] { ql_nf4_fwd(dxin, dc, ds, dyo, m, in_features, out_features, 0, m <= QL_GEMV_MAX_M ? 64 : 0); });
    ms_out[1] = time_it([&] { ql_nf4_bwd(ddy, dc, ds, ddx, m, in_features, out_features, 0, 0); });
    ms_out[2] = time_it([&] {
        const float one = 1.0f, zero = 0.0f;  // row-major Y = X W^T  <=>  col-major Y^T = W X^T
        cublasSgemm(h, CUBLAS_OP_T, CUBLAS_OP_N, out_features, m, in_features, &one, dwf, in_features, dxin, in_features, &zero, dyo, out_features);
    });
    ms_out[3] = time_it([&] { ql_nf4_fwd(dxin, dc, ds, dyo, 1, in_features, out_features, 0, -1); });
    ms_out[6] = time_it([&] { ql_lora_fwd(dxin, dA, dB, dtmp, dyo, m, in_features, out_features, r, 2.0f); });
    ms_out[7] = time_it([&] { ql_lora_bwd(dxin, dA, dB, dtmp, ddy, ddtmp, ddx, ddA, ddB, m, in_features, out_features, r, 2.0f); });

    if (do_moe) {
        const size_t E = n_experts, H = hidden, I = inter;
        QlDevBuf mr, gc, gs, uc, us, dcd, dsd, mx, my, mdy, mdx, mws;
        std::vector<uint16_t> rw(E * H);
        for (auto& v : rw) v = hsfq_ref::f2bf_bits(rng.next() * 0.05f);
        mw.router_w = mr.up(rw);
        mw.gate_codes = gc.up(rand_bytes(E * I * H / 2)); mw.gate_scales = gs.up(rand_f(E * I * H / 64, 0.03f));
        mw.up_codes = uc.up(rand_bytes(E * I * H / 2));   mw.up_scales = us.up(rand_f(E * I * H / 64, 0.03f));
        mw.down_codes = dcd.up(rand_bytes(E * H * I / 2)); mw.down_scales = dsd.up(rand_f(E * H * I / 64, 0.03f));
        const float* x = mx.up(rand_f(static_cast<size_t>(tokens) * H, 1.0f));
        float* y = my.alloc<float>(static_cast<size_t>(tokens) * H);
        const float* dy = mdy.up(rand_f(static_cast<size_t>(tokens) * H, 1.0f));
        float* dx = mdx.alloc<float>(static_cast<size_t>(tokens) * H);
        char* wsb = mws.alloc<char>(ql_moe_ws_layout(mw, tokens, nullptr, nullptr));
        if (mw.router_w && mw.gate_codes && mw.gate_scales && mw.up_codes && mw.up_scales && mw.down_codes &&
            mw.down_scales && x && y && dy && dx && wsb) {
            HsfMoeWorkspace ws{};
            ql_moe_ws_layout(mw, tokens, wsb, &ws);
            ms_out[4] = time_it([&] { ql_moe_forward(mw, ws, x, y, tokens, 0); });
            ms_out[5] = time_it([&] { ql_moe_forward(mw, ws, x, y, tokens, 0); ql_moe_backward(mw, ws, dy, dx, tokens, 0); }) - ms_out[4];
        }
    }
    cudaEventDestroy(e0); cudaEventDestroy(e1);
    cublasDestroy(h);
    return ql_sync() ? 1 : -1;
}

// Per-mode NF4 GEMM benchmark at a MoE layer shape: v1 vs v2 timing, TFLOP/s and a bitwise A/B check.
// Random NF4 experts + random bf16 router -> roughly balanced routing. See helium_qlora_api.h.
int32_t hsf_qlora_bench_moe(int32_t tokens, int32_t hidden, int32_t inter, int32_t n_experts, int32_t top_k,
                            int32_t iters, int32_t bm, float* out) {
    if (!out || iters <= 0 || tokens <= 0) return -1;
    for (int i = 0; i < HSF_QL_BM_N; ++i) out[i] = -1.0f;
    HsfMoeWeights mw{};
    mw.hidden = hidden; mw.inter = inter; mw.n_experts = n_experts; mw.top_k = top_k; mw.norm_topk = 1;
    if (!ql_moe_valid(mw) || (bm != 0 && bm != 64 && bm != 128)) return -1;
    if (!ql_supported()) return 0;
    const int T = tokens, H = hidden, I = inter, E = n_experts, P = T * top_k;
    if (bm == 0) bm = ql_moe_bm(P, E);
    uint64_t st = 0x9E3779B97F4A7C15ULL;
    auto rand_bytes = [&](size_t n) {
        std::vector<uint8_t> v(n);
        for (size_t i = 0; i < n; i += 8) {
            st = st * 6364136223846793005ULL + 1442695040888963407ULL;
            const uint64_t r = st ^ (st >> 29);
            std::memcpy(v.data() + i, &r, std::min<size_t>(8, n - i));
        }
        return v;
    };
    hsfq_ref::Rng rng(1234);
    auto rand_f = [&](size_t n, float lo, float hi) { std::vector<float> v(n); for (auto& x : v) x = lo + (hi - lo) * (0.5f + 0.5f * rng.next()); return v; };
    const size_t EIH = static_cast<size_t>(E) * I * H;
    QlDevBuf mr, gc, gs, uc, us, dcd, dsd, mx, my, mdy, mdx, mws, mgu, mds, wc, wsc, dX, dY, dYo, dXo;
    std::vector<uint16_t> rw(static_cast<size_t>(E) * H);
    for (auto& v : rw) v = hsfq_ref::f2bf_bits(rng.next() * 0.05f);
    mw.router_w = mr.up(rw);
    mw.gate_codes = gc.up(rand_bytes(EIH / 2)); mw.gate_scales = gs.up(rand_f(EIH / 64, 0.01f, 0.05f));
    mw.up_codes = uc.up(rand_bytes(EIH / 2));   mw.up_scales = us.up(rand_f(EIH / 64, 0.01f, 0.05f));
    mw.down_codes = dcd.up(rand_bytes(EIH / 2)); mw.down_scales = dsd.up(rand_f(EIH / 64, 0.01f, 0.05f));
    const float* x = mx.up(rand_f(static_cast<size_t>(T) * H, -1.0f, 1.0f));
    float* y = my.alloc<float>(static_cast<size_t>(T) * H);
    const float* dy = mdy.up(rand_f(static_cast<size_t>(T) * H, -1.0f, 1.0f));
    float* dxm = mdx.alloc<float>(static_cast<size_t>(T) * H);
    char* wsb = mws.alloc<char>(ql_moe_ws_layout(mw, T, nullptr, nullptr));
    float* dgu = mds.alloc<float>(static_cast<size_t>(P) * 2 * I);   // DSWIGLU output (keeps ws.gu intact)
    // Dense layer [H, H] at M = T.
    const uint8_t* dc = wc.up(rand_bytes(static_cast<size_t>(H) * H / 2));
    const float* dsc = wsc.up(rand_f(static_cast<size_t>(H) * H / 64, 0.01f, 0.05f));
    const float* dxin = dX.up(rand_f(static_cast<size_t>(T) * H, -1.0f, 1.0f));
    const float* dyin = dY.up(rand_f(static_cast<size_t>(T) * H, -1.0f, 1.0f));
    float* yo = dYo.alloc<float>(static_cast<size_t>(T) * H);
    float* xo = dXo.alloc<float>(static_cast<size_t>(T) * H);
    if (!mw.router_w || !mw.gate_codes || !mw.gate_scales || !mw.up_codes || !mw.up_scales || !mw.down_codes || !mw.down_scales ||
        !x || !y || !dy || !dxm || !wsb || !dgu || !dc || !dsc || !dxin || !dyin || !yo || !xo) return -1;
    HsfMoeWorkspace ws{};
    ql_moe_ws_layout(mw, T, wsb, &ws);
    const int saved_version = ql_gemm_version_forced();
    ql_gemm_version_forced() = 2;
    ql_moe_forward(mw, ws, x, y, T, 0, 1);  // routing + permutation + g|u, h
    QL_LAUNCH(moe_offsets_kernel, dim3(1), 32, 0, ws.counts, E, bm, ws.offsets, ws.tile_offsets);
    const int tiles = (P + bm - 1) / bm + E;
    int ntiles = 0;
    ql_d2h(&ntiles, ws.tile_offsets + E, sizeof(int));
    out[30] = static_cast<float>(bm);
    out[31] = static_cast<float>(static_cast<double>(ntiles) * bm / P);

    QlGemmArgs ds = ql_moe_args(mw, ws);  // DSWIGLU into a separate buffer
    ds.A = dy; ds.lda = H; ds.a_rows = ws.perm_token; ds.a_scale = ws.perm_w;
    ds.w0 = mw.down_codes; ds.s0 = mw.down_scales;
    ds.w_estride = static_cast<long long>(H) * I / 2; ds.s_estride = static_cast<long long>(H) * I / 64;
    ds.w_in = I; ds.Kr = H; ds.Nc = I; ds.C = dgu; ds.ldc = 2 * I; ds.gu_in = ws.gu;
    const double fl[6] = {2.0 * P * H * 2.0 * I, 2.0 * P * I * H, 2.0 * P * H * I, 2.0 * P * 2.0 * I * H,
                          2.0 * T * H * H, 2.0 * T * H * H};
    auto run_mode = [&](int m) {
        switch (m) {
            case 0: ql_moe_gemm_gate_up(mw, ws, x, P, bm, tiles); break;
            case 1: ql_moe_gemm_down(mw, ws, bm, tiles); break;
            case 2: if (bm == 128) ql_gemm_launch_t<128, QL_BWD_DSWIGLU, true>(ds, tiles); else ql_gemm_launch_t<QL_GROUP_BM, QL_BWD_DSWIGLU, true>(ds, tiles); break;
            case 3: ql_moe_gemm_gu_bwd(mw, ws, bm, tiles); break;
            case 4: ql_nf4_fwd(dxin, dc, dsc, yo, T, H, H, 0, bm); break;
            default: ql_nf4_bwd(dyin, dc, dsc, xo, T, H, H, 0, bm); break;
        }
    };
    const float* outs[6] = {ws.h, ws.yp, dgu, ws.dxp, yo, xo};
    const size_t nout[6] = {static_cast<size_t>(P) * I, static_cast<size_t>(P) * H, static_cast<size_t>(P) * 2 * I,
                            static_cast<size_t>(P) * H, static_cast<size_t>(T) * H, static_cast<size_t>(T) * H};
    cudaEvent_t e0, e1;
    cudaEventCreate(&e0); cudaEventCreate(&e1);
    std::vector<float> ref[6];
    for (int v = 1; v <= 2; ++v) {
        ql_gemm_version_forced() = v;
        for (int m = 0; m < 6; ++m) {  // correctness pass in mode order (gate_up rewrites the g|u later modes read)
            run_mode(m);
            std::vector<float> o = ql_down(outs[m], nout[m]);
            if (v == 1) { ref[m] = std::move(o); continue; }
            double mxd = 0.0;
            for (size_t i = 0; i < o.size(); ++i) {
                const bool na = o[i] != o[i], nb = ref[m][i] != ref[m][i];
                if (na || nb) { if (na != nb) mxd = INFINITY; continue; }
                mxd = std::max(mxd, std::fabs(static_cast<double>(o[i]) - ref[m][i]));
            }
            out[5 * m + 4] = static_cast<float>(mxd);
        }
        for (int m = 0; m < 6; ++m) {
            run_mode(m);  // warm-up
            cudaEventRecord(e0, QL_STREAM);
            for (int it = 0; it < iters; ++it) run_mode(m);
            cudaEventRecord(e1, QL_STREAM);
            cudaEventSynchronize(e1);
            float ms = 0.0f;
            cudaEventElapsedTime(&ms, e0, e1);
            ms /= iters;
            out[5 * m + (v - 1)] = ms;
            out[5 * m + 2 + (v - 1)] = static_cast<float>(fl[m] / (ms * 1e-3) / 1e12);
        }
    }
    ql_gemm_version_forced() = saved_version;
    cudaEventDestroy(e0); cudaEventDestroy(e1);
    return ql_sync() ? 1 : -1;
}

// ---- Blackwell Native FP4 (OCP MXFP4 E2M1 + E8M0 block-32) C ABI ----

int32_t hsf_mxfp4_quantize(const float* src, uint8_t* codes, uint8_t* scales, int32_t rows, int32_t cols) {
    if (!src || !codes || !scales || rows < 0 || cols <= 0 || (cols % HSF_MXFP4_BLOCK_SIZE) != 0) return -1;
    if (!fp4_supported()) return 0;
    if (rows == 0) return 1;
    fp4_quantize_launch(src, codes, scales, rows, cols);
    return ql_status();
}

int32_t hsf_mxfp4_dequantize(const uint8_t* codes, const uint8_t* scales, float* dst, int32_t rows, int32_t cols) {
    if (!codes || !scales || !dst || rows < 0 || cols <= 0 || (cols % HSF_MXFP4_BLOCK_SIZE) != 0) return -1;
    if (!fp4_supported()) return 0;
    if (rows == 0) return 1;
    fp4_dequantize_launch(codes, scales, dst, rows, cols);
    return ql_status();
}

static uint16_t* fp4_bf16_scratch(size_t need_elems) {
    int dev = -1;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) return nullptr;
    static uint16_t* buf[64];
    static size_t cap[64];
    if (need_elems > cap[dev]) {
        if (buf[dev]) cudaFree(buf[dev]);
        buf[dev] = nullptr;
        cap[dev] = 0;
        if (cudaMalloc(&buf[dev], need_elems * sizeof(uint16_t)) != cudaSuccess) return nullptr;
        cap[dev] = need_elems;
    }
    return buf[dev];
}

int32_t hsf_mxfp4_gemm_fwd(const float* x, const uint8_t* codes, const uint8_t* scales, float* y,
                           int32_t m, int32_t n, int32_t k, int32_t accumulate) {
    if (!x || !codes || !scales || !y || m < 0 || n <= 0 || k <= 0 || (k % HSF_MXFP4_BLOCK_SIZE) != 0) return -1;
    if (!fp4_supported()) return 0;
    if (m == 0) return 1;
    if (m > 8) {
        cublasHandle_t h = ql_blas();
        if (h) {
            const size_t w_elems = static_cast<size_t>(n) * static_cast<size_t>(k);
            const size_t x_elems = static_cast<size_t>(m) * static_cast<size_t>(k);
            uint16_t* sc = fp4_bf16_scratch(w_elems + x_elems);
            if (sc) {
                uint16_t* w_bf16 = sc;
                uint16_t* x_bf16 = sc + w_elems;
                fp4_dequantize_bf16_launch(codes, scales, w_bf16, n, k);
                fp4_f32_to_bf16_launch(x, x_bf16, x_elems);
                const float one = 1.0f;
                const float beta = accumulate ? 1.0f : 0.0f;
                // Row-major: Y[m, n] (+)= X[m, k] @ W[n, k]^T
                // Col-major: Y^T[n, m] (+)= W^T (op T of col-major [k, n]) @ X^T[k, m]
                if (cublasGemmEx(h, CUBLAS_OP_T, CUBLAS_OP_N, n, m, k,
                                 &one, w_bf16, CUDA_R_16BF, k, x_bf16, CUDA_R_16BF, k,
                                 &beta, y, CUDA_R_32F, n, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT) == CUBLAS_STATUS_SUCCESS) {
                    return ql_status();
                }
            }
        }
    }
    fp4_gemm_fwd_launch(x, codes, scales, y, m, n, k, accumulate);
    return ql_status();
}

int32_t hsf_mxfp4_gemm_bwd(const float* dy, const uint8_t* codes, const uint8_t* scales, float* dx,
                           int32_t m, int32_t in_features, int32_t out_features, int32_t accumulate) {
    if (!dy || !codes || !scales || !dx || m < 0 || in_features <= 0 || out_features <= 0 ||
        (in_features % HSF_MXFP4_BLOCK_SIZE) != 0) return -1;
    if (!fp4_supported()) return 0;
    if (m == 0) return 1;
    if (m <= 8) {
        fp4_gemv_bwd_launch(dy, codes, scales, dx, m, in_features, out_features, accumulate);
        return ql_status();
    }
    cublasHandle_t h = ql_blas();
    if (!h) return 0;
    const size_t w_elems = static_cast<size_t>(out_features) * static_cast<size_t>(in_features);
    const size_t dy_elems = static_cast<size_t>(m) * static_cast<size_t>(out_features);
    uint16_t* sc = fp4_bf16_scratch(w_elems + dy_elems);
    if (!sc) return -1;
    uint16_t* w_bf16 = sc;
    uint16_t* dy_bf16 = sc + w_elems;
    fp4_dequantize_bf16_launch(codes, scales, w_bf16, out_features, in_features);
    fp4_f32_to_bf16_launch(dy, dy_bf16, dy_elems);
    const float one = 1.0f;
    const float beta = accumulate ? 1.0f : 0.0f;
    // Row-major: dX[m, in] (+)= dY[m, out] @ W[out, in]
    // Col-major: dX^T[in, m] (+)= W (col-major [in, out]) @ dY^T[out, m]
    if (cublasGemmEx(h, CUBLAS_OP_N, CUBLAS_OP_N, in_features, m, out_features,
                     &one, w_bf16, CUDA_R_16BF, in_features, dy_bf16, CUDA_R_16BF, out_features,
                     &beta, dx, CUDA_R_32F, in_features, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT) != CUBLAS_STATUS_SUCCESS) {
        return -1;
    }
    return ql_status();
}

int32_t hsf_mxfp4_moe_gate_up_swiglu_decode(
    const float* x, const uint8_t* gate_codes, const uint8_t* gate_scales,
    const uint8_t* up_codes, const uint8_t* up_scales, const int32_t* topk_idx,
    float* act_out, int32_t hidden, int32_t inter, int32_t top_k, float limit) {
    if (!x || !gate_codes || !gate_scales || !up_codes || !up_scales || !act_out
        || hidden <= 0 || inter <= 0 || top_k <= 0 || (hidden % HSF_MXFP4_BLOCK_SIZE) != 0) {
        return -1;
    }
    if (!fp4_supported()) return 0;
    fp4_moe_gate_up_swiglu_decode_launch(
        x, gate_codes, gate_scales, up_codes, up_scales, topk_idx, act_out, hidden, inter, top_k, limit);
    return ql_status();
}

int32_t hsf_mxfp4_moe_down_reduce_decode(
    const float* act, const uint8_t* down_codes, const uint8_t* down_scales,
    const int32_t* topk_idx, const float* topk_w, float* y,
    int32_t hidden, int32_t inter, int32_t top_k, int32_t accumulate) {
    if (!act || !down_codes || !down_scales || !y
        || hidden <= 0 || inter <= 0 || top_k <= 0 || (inter % HSF_MXFP4_BLOCK_SIZE) != 0) {
        return -1;
    }
    if (!fp4_supported()) return 0;
    fp4_moe_down_reduce_decode_launch(
        act, down_codes, down_scales, topk_idx, topk_w, y, hidden, inter, top_k, accumulate);
    return ql_status();
}

int32_t hsf_mxfp4_gate_up_geglu_fwd(
    const float* x, const uint8_t* gate_codes, const uint8_t* gate_scales,
    const uint8_t* up_codes, const uint8_t* up_scales, float* out, int32_t m, int32_t n, int32_t k) {
    if (!x || !gate_codes || !gate_scales || !up_codes || !up_scales || !out
        || m <= 0 || m > 8 || n <= 0 || k <= 0 || (k % HSF_MXFP4_BLOCK_SIZE) != 0) {
        return -1;
    }
    if (!fp4_supported()) return 0;
    fp4_gate_up_geglu_decode_launch(x, gate_codes, gate_scales, up_codes, up_scales, out, m, n, k);
    return ql_status();
}

int32_t hsf_mxfp4_moe_gate_up_geglu_decode(
    const float* x, const uint8_t* gate_codes, const uint8_t* gate_scales,
    const uint8_t* up_codes, const uint8_t* up_scales, const int32_t* topk_idx,
    float* act_out, int32_t hidden, int32_t inter, int32_t top_k) {
    if (!x || !gate_codes || !gate_scales || !up_codes || !up_scales || !act_out
        || hidden <= 0 || inter <= 0 || top_k <= 0 || (hidden % HSF_MXFP4_BLOCK_SIZE) != 0) {
        return -1;
    }
    if (!fp4_supported()) return 0;
    fp4_moe_gate_up_geglu_decode_launch(
        x, gate_codes, gate_scales, up_codes, up_scales, topk_idx, act_out, hidden, inter, top_k);
    return ql_status();
}

int32_t hsf_mxfp4_selftest(uint64_t seed, float* errs_out) {
    if (!errs_out) return -1;
    if (!fp4_supported()) return 0;
    return hsf_fp4_selftest_body(seed, errs_out) ? 1 : -1;
}

}  // extern "C"
