// CPU warp-level simulator for helium_moe_ops.cuh (run via scripts/sim_moe_ops.sh). Same machinery as
// qlora_sim.cpp: every CUDA thread of a block runs as a std::thread; __syncthreads and warp shuffles
// are emulated; "device" memory is host memory filled with garbage (0xCD) like cudaMalloc. It runs the
// REAL kernels of helium_moe_ops.cuh, their real host launchers and the real self-test body
// (mo_selftest_body, the same code as hsf_mo_selftest on a GPU) against fp64 references, plus extra
// shapes (large vocab CE in chunks, head_dim 256, odd norms) and the chunked lm_head + CE pipeline the
// trainer uses (logits -> CE rows -> dhn) against a direct fp64 computation.
//   moe_ops_sim
#include <cstdint>
#include <cstring>
#include <cmath>
#include <climits>
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <string>
#include <thread>
#include <mutex>
#include <condition_variable>
#include <functional>
#include <algorithm>
#include <fstream>
#include <sstream>

struct uint3s { unsigned x, y, z; };
struct float4 { float x, y, z, w; };
struct float2 { float x, y; };
struct uint2 { uint32_t x, y; };
struct alignas(16) uint4 { uint32_t x, y, z, w; };
struct dim3 { unsigned x, y, z; dim3(unsigned a = 1, unsigned b = 1, unsigned c = 1) : x(a), y(b), z(c) {} };

static thread_local uint3s sim_tid, sim_bid;
static uint3s sim_bdim;
#define threadIdx sim_tid
#define blockIdx sim_bid
#define blockDim sim_bdim
#define __global__
#define __device__
#define __forceinline__ inline
#define __restrict__ __restrict
#define __launch_bounds__(...)

struct Barrier {
    std::mutex mu; std::condition_variable cv; int n, count = 0; long gen = 0;
    explicit Barrier(int n_) : n(n_) {}
    void wait() {
        std::unique_lock<std::mutex> lk(mu);
        long g = gen;
        if (++count == n) { count = 0; ++gen; cv.notify_all(); }
        else cv.wait(lk, [&] { return gen != g; });
    }
};
struct WarpState {
    Barrier bar{32};
    uint32_t v[32];
    uint32_t a[32][4], b[32][2];
    const uint16_t* ptr[32];
};
struct BlockState {
    Barrier bar;
    std::vector<WarpState*> warps;
    std::vector<unsigned char> smem;
    BlockState(int nthreads, size_t smem_bytes) : bar(nthreads), smem(smem_bytes + 64, 0xCD) {  // garbage-filled
        for (int i = 0; i < (nthreads + 31) / 32; ++i) warps.push_back(new WarpState());
    }
    ~BlockState() { for (auto* w : warps) delete w; }
};
static thread_local BlockState* sim_block;
static size_t sim_smem_bytes;

static void __syncthreads() { sim_block->bar.wait(); }
static WarpState& my_warp() { return *sim_block->warps[sim_tid.x / 32]; }
static uint32_t __float_as_uint(float x) { uint32_t u; std::memcpy(&u, &x, 4); return u; }
static float __uint_as_float(uint32_t u) { float x; std::memcpy(&x, &u, 4); return x; }
static uint32_t warp_xchg(uint32_t val, int src) {
    WarpState& w = my_warp(); int lane = sim_tid.x & 31;
    w.v[lane] = val; w.bar.wait();
    uint32_t r = w.v[src & 31]; w.bar.wait();
    return r;
}
static float __shfl_xor_sync(unsigned, float v, int m) { return __uint_as_float(warp_xchg(__float_as_uint(v), (sim_tid.x & 31) ^ m)); }
static int __shfl_xor_sync(unsigned, int v, int m) { return static_cast<int>(warp_xchg(static_cast<uint32_t>(v), (sim_tid.x & 31) ^ m)); }
static float __shfl_sync(unsigned, float v, int src) { return __uint_as_float(warp_xchg(__float_as_uint(v), src)); }
static int __shfl_sync(unsigned, int v, int src) { return static_cast<int>(warp_xchg(static_cast<uint32_t>(v), src)); }
static unsigned __ballot_sync(unsigned, bool f) {
    WarpState& w = my_warp(); int lane = sim_tid.x & 31;
    w.v[lane] = f ? 1u : 0u; w.bar.wait();
    unsigned m = 0; for (int i = 0; i < 32; ++i) m |= (w.v[i] ? 1u : 0u) << i;
    w.bar.wait();
    return m;
}
static int __popc(unsigned x) { return __builtin_popcount(x); }
static float bf2f(uint32_t bits16) { return __uint_as_float(bits16 << 16); }

static void mma_bf16_16816(float (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
    WarpState& w = my_warp(); int lane = sim_tid.x & 31;
    for (int i = 0; i < 4; ++i) w.a[lane][i] = a[i];
    w.b[lane][0] = b0; w.b[lane][1] = b1;
    w.bar.wait();
    float A[16][16], B[16][8];
    for (int L = 0; L < 32; ++L) {
        int g = L >> 2, t = L & 3;
        auto lo = [](uint32_t x) { return bf2f(x & 0xFFFFu); };
        auto hi = [](uint32_t x) { return bf2f(x >> 16); };
        A[g][2 * t] = lo(w.a[L][0]);         A[g][2 * t + 1] = hi(w.a[L][0]);
        A[g + 8][2 * t] = lo(w.a[L][1]);     A[g + 8][2 * t + 1] = hi(w.a[L][1]);
        A[g][2 * t + 8] = lo(w.a[L][2]);     A[g][2 * t + 9] = hi(w.a[L][2]);
        A[g + 8][2 * t + 8] = lo(w.a[L][3]); A[g + 8][2 * t + 9] = hi(w.a[L][3]);
        B[2 * t][g] = lo(w.b[L][0]);         B[2 * t + 1][g] = hi(w.b[L][0]);
        B[2 * t + 8][g] = lo(w.b[L][1]);     B[2 * t + 9][g] = hi(w.b[L][1]);
    }
    w.bar.wait();
    int g = lane >> 2, t = lane & 3;
    int rows[4] = {g, g, g + 8, g + 8}, cols[4] = {2 * t, 2 * t + 1, 2 * t, 2 * t + 1};
    for (int i = 0; i < 4; ++i) {
        float acc = c[i];
        for (int kk = 0; kk < 16; ++kk) acc += A[rows[i]][kk] * B[kk][cols[i]];
        c[i] = acc;
    }
}
static void sim_ldsm(uint32_t (&r)[4], const uint16_t* p, bool trans) {
    WarpState& w = my_warp(); int lane = sim_tid.x & 31;
    w.ptr[lane] = p; w.bar.wait();
    const int g = lane >> 2, t = lane & 3;
    for (int j = 0; j < 4; ++j) {
        if (!trans) {
            const uint16_t* row = w.ptr[j * 8 + g];
            r[j] = static_cast<uint32_t>(row[2 * t]) | (static_cast<uint32_t>(row[2 * t + 1]) << 16);
        } else {
            r[j] = static_cast<uint32_t>(w.ptr[j * 8 + 2 * t][g]) | (static_cast<uint32_t>(w.ptr[j * 8 + 2 * t + 1][g]) << 16);
        }
    }
    w.bar.wait();
}
static void ql_ldsm_x4(uint32_t (&r)[4], const uint16_t* p) { sim_ldsm(r, p, false); }
static void ql_ldsm_x4_trans(uint32_t (&r)[4], const uint16_t* p) { sim_ldsm(r, p, true); }
static void ql_sts64(uint16_t* p, uint2 v) { std::memcpy(p, &v, 8); }
static void ql_sts128(uint16_t* p, uint4 v) { std::memcpy(p, &v, 16); }
#define HSF_MMA_DYN_SMEM(name) uint4* name = reinterpret_cast<uint4*>((reinterpret_cast<uintptr_t>(sim_block->smem.data()) + 15) & ~uintptr_t(15))

// ---- simulated launch + "device" memory ----
static long sim_launches = 0, sim_blocks = 0;
static void sim_launch(dim3 grid, int threads, size_t smem, const std::function<void()>& body) {
    ++sim_launches;
    sim_bdim = {(unsigned)threads, 1, 1};
    sim_smem_bytes = smem;
    for (unsigned by = 0; by < grid.y; ++by)
        for (unsigned bx = 0; bx < grid.x; ++bx) {
            ++sim_blocks;
            BlockState bs(threads, smem);
            std::vector<std::thread> th;
            th.reserve(threads);
            for (int tid = 0; tid < threads; ++tid) {
                th.emplace_back([&, tid] {
                    sim_block = &bs; sim_tid = {(unsigned)tid, 0, 0}; sim_bid = {bx, by, 0};
                    body();
                });
            }
            for (auto& x : th) x.join();
        }
}
#define QL_LAUNCH(K, G, B, S, ...) sim_launch(dim3(G), (B), (S), [&] { K(__VA_ARGS__); })
static void* ql_dmalloc(size_t n) {
    void* p = std::aligned_alloc(256, ((n ? n : 4) + 255) & ~size_t(255));
    if (p) std::memset(p, 0xCD, n);  // garbage, like cudaMalloc
    return p;
}
static void ql_dfree(void* p) { std::free(p); }
static void ql_h2d(void* d, const void* h, size_t n) { std::memcpy(d, h, n); }
static void ql_d2h(void* h, const void* d, size_t n) { std::memcpy(h, d, n); }
static bool ql_sync() { return true; }

#include "helium_qlora_api.h"
#include "helium_qlora_ref.h"
#include "helium_moe_ops_api.h"
#define HSF_ATTN_SIM 1
#include "helium_attn_mma.cuh"
#include "helium_qlora.cuh"
#include "helium_moe_ops.cuh"

using namespace hsfq_ref;

// The trainer's lm_head + mean cross-entropy pipeline, chunked over tokens: logits chunk -> CE rows
// (in-place dlogits with weight -1/n_valid) -> dhn chunk; loss = -sum(logp) / n_valid. Compared with a
// direct fp64 computation over the full [n, V] logits.
static bool lm_ce_pipeline_case(int n, int H, int V, int chunk, uint64_t seed) {
    Rng rng(seed);
    std::vector<float> hn = rng.vec(static_cast<size_t>(n) * H, 1.0f);
    std::vector<uint16_t> W(static_cast<size_t>(V) * H);
    for (auto& x : W) x = f2bf_bits(rng.next() * 0.3f);
    std::vector<int> tg(n);
    int valid = 0;
    for (int i = 0; i < n; ++i) {
        tg[i] = (i % 4 == 3) ? -100 : static_cast<int>((rng.next() * 0.5f + 0.5f) * (V - 1));
        valid += tg[i] >= 0;
    }
    std::vector<float> wts(n);
    for (int i = 0; i < n; ++i) wts[i] = tg[i] >= 0 ? -1.0f / valid : 0.0f;
    QlDevBuf bh, bw, bl, bt, bwt, blp, bdh;
    const float* dh = bh.up(hn); const uint16_t* dw = bw.up(W); float* dl = bl.alloc<float>(static_cast<size_t>(chunk) * V);
    const int* dtg = bt.up(tg); const float* dwt = bwt.up(wts); float* dlp = blp.alloc<float>(n); float* ddh = bdh.alloc<float>(static_cast<size_t>(n) * H);
    for (int c0 = 0; c0 < n; c0 += chunk) {
        const int C = std::min(chunk, n - c0);
        MO_LM_LOGITS(dh + static_cast<size_t>(c0) * H, dw, dl, nullptr, C, H, V);
        mo_ce_rows(dl, dtg + c0, dwt + c0, nullptr, dlp + c0, C, V, 1);
        MO_LM_DX(dl, dw, ddh + static_cast<size_t>(c0) * H, nullptr, C, H, V, 0);
    }
    std::vector<float> lp = ql_down(dlp, n), dhg = ql_down(ddh, static_cast<size_t>(n) * H);
    double loss = 0;
    for (int i = 0; i < n; ++i) loss -= lp[i];
    loss /= valid;
    // fp64 reference
    std::vector<double> rd(static_cast<size_t>(n) * H, 0.0);
    double rloss = 0;
    std::vector<double> lg(V);
    for (int i = 0; i < n; ++i) {
        double m = -1e300;
        for (int v = 0; v < V; ++v) {
            double s = 0;
            for (int k = 0; k < H; ++k) s += static_cast<double>(hn[static_cast<size_t>(i) * H + k]) * bf_bits2f(W[static_cast<size_t>(v) * H + k]);
            lg[v] = s;
            m = std::max(m, s);
        }
        double se = 0;
        for (int v = 0; v < V; ++v) se += std::exp(lg[v] - m);
        const double lse = m + std::log(se);
        if (tg[i] < 0) continue;
        rloss += (lse - lg[tg[i]]) / valid;
        for (int v = 0; v < V; ++v) {
            const double d = (std::exp(lg[v] - lse) - (v == tg[i] ? 1.0 : 0.0)) / valid;
            for (int k = 0; k < H; ++k) rd[static_cast<size_t>(i) * H + k] += d * bf_bits2f(W[static_cast<size_t>(v) * H + k]);
        }
    }
    const double el = std::fabs(loss - rloss) / std::fabs(rloss), ed = rel_err(dhg.data(), nullptr, rd);
    const bool ok = el < 1e-5 && ed < 1e-4;
    std::printf("lm_head+CE pipeline n=%d H=%d V=%d chunk=%d | loss %.6f (ref %.6f, rel %.2e) dhn rel %.2e %s\n", n, H, V, chunk, loss, rloss,
                el, ed, ok ? "OK" : "FAIL");
    return ok;
}

// head_dim outside the self-test set (32: half < 32 lanes; 256: 4 pairs per lane), no RoPE / no norm combos.
static bool headnorm_shape_case(int hd, bool norm, bool rope, uint64_t seed) {
    Rng rng(seed);
    const int heads = 2, seq = 7, tokens = 7;
    const size_t N = static_cast<size_t>(tokens) * heads * hd;
    std::vector<float> x = rng.vec(N, 1.0f), w = rng.vec(hd, 0.3f), dout = rng.vec(N, 1.0f), cs, sn;
    for (auto& v : w) v += 1.0f;
    mo_ref::rope_tables(seq, hd, 1e6, cs, sn);
    std::vector<float> out(N), dx(N);
    const float* wp = norm ? w.data() : nullptr;
    const float* cp = rope ? cs.data() : nullptr;
    const float* sp = rope ? sn.data() : nullptr;
    mo_headnorm_rope_fwd(x.data(), wp, cp, sp, out.data(), tokens, heads, hd, seq, 1e-6f);
    mo_headnorm_rope_bwd(x.data(), wp, cp, sp, dout.data(), dx.data(), tokens, heads, hd, seq, 1e-6f);
    std::vector<double> ref;
    mo_ref::headnorm_rope(mo_ref::to_d(x), wp, cp, sp, tokens, heads, hd, seq, 1e-6, ref);
    std::vector<double> rb = mo_ref::headnorm_rope_bwd(mo_ref::to_d(x), wp, cp, sp, mo_ref::to_d(dout), tokens, heads, hd, seq, 1e-6);
    const double ef = mo_rel(out, ref), eb = mo_rel(dx, rb);
    const bool ok = ef < 1e-5 && eb < 1e-4;
    std::printf("headnorm/rope hd=%d norm=%d rope=%d | fwd %.2e bwd %.2e %s\n", hd, norm, rope, ef, eb, ok ? "OK" : "FAIL");
    return ok;
}

int main() {
    bool ok = true;
    float errs[MO_ST_N];
    const char* names[MO_ST_N] = {"embed", "rms_fwd", "rms_bwd", "headnorm_fwd", "headnorm_bwd", "rope_only", "swiglu", "lm_logits",
                                  "lm_dx", "ce_logp", "ce_grad", "sumsq", "adamw", "bias", "ref_vs_fd", "ALL_PASS"};
    const bool ran = mo_selftest_body(77, errs);
    std::printf("self-test body (same code as hsf_mo_selftest) ran: %s\n", ran ? "yes" : "NO");
    for (int i = 0; i < MO_ST_N; ++i)
        std::printf("  %-14s %.3e%s\n", names[i], errs[i], (i < MO_ST_N - 1 && !(errs[i] < MO_ST_TOL[i])) ? "  <-- FAIL" : "");
    ok &= ran && errs[MO_ST_ALL_PASS] == 1.0f;
    ok &= headnorm_shape_case(32, true, true, 5);
    ok &= headnorm_shape_case(256, true, true, 6);
    ok &= headnorm_shape_case(128, true, false, 7);
    ok &= headnorm_shape_case(64, false, false, 8);
    ok &= lm_ce_pipeline_case(13, 64, 1500, 5, 21);
    ok &= lm_ce_pipeline_case(8, 128, 4099, 8, 22);
    {
        float le[MO_LST_N];
        const char* ln[MO_LST_N] = {"gl_fwd", "gl_bwd", "zero_B==base", "moe_lora_y", "moe_lora_dx", "lora_grads", "ALL_PASS"};
        const bool r2 = mo_moe_lora_selftest_body(91, le);
        std::printf("expert-LoRA self-test body (same code as hsf_mo_moe_lora_selftest) ran: %s\n", r2 ? "yes" : "NO");
        for (int i = 0; i < MO_LST_N; ++i)
            std::printf("  %-14s %.3e%s\n", ln[i], le[i], (i < MO_LST_N - 1 && !(le[i] < MO_LST_TOL[i])) ? "  <-- FAIL" : "");
        ok &= r2 && le[MO_LST_ALL_PASS] == 1.0f;
    }
    std::printf("simulated launches %ld, blocks %ld\n", sim_launches, sim_blocks);
    std::printf(ok ? "ALL OK\n" : "SOME FAILED\n");
    return ok ? 0 : 1;
}
