// CPU warp-level simulator for helium_decode_attn.cuh (run via scripts/sim_decode.sh). Every CUDA
// thread of a block runs as a std::thread; __syncthreads, __shfl_xor_sync, shared-memory atomics and
// mma.sync.m16n8k16 (bf16, documented PTX fragment layouts) are emulated. It runs the REAL kernel
// source, the real host orchestration (DA_LAUNCH -> simulated launch) and the real self-test body
// (da_selftest_body, the same code as hsf_decode_selftest on a GPU) against fp64 references, plus a few
// edge cases (empty chunk sequences, rows without keys, top-k = 1).
//   decode_sim [--quick]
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
#include <chrono>

struct uint3s { unsigned x, y, z; };
struct float4 { float x, y, z, w; };
struct float2 { float x, y; };
struct uint2 { uint32_t x, y; };
struct alignas(16) uint4 { uint32_t x, y, z, w; };
struct dim3 { unsigned x, y, z; dim3(unsigned a = 1, unsigned b = 1, unsigned c = 1) : x(a), y(b), z(c) {} };

static thread_local uint3s sim_tid, sim_bid;
static uint3s sim_bdim, sim_gdim;
#define threadIdx sim_tid
#define blockIdx sim_bid
#define blockDim sim_bdim
#define gridDim sim_gdim
#define __global__
#define __device__
#define __host__
#define __forceinline__ inline
#define __restrict__ __restrict
#define __launch_bounds__(x)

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

static void __syncthreads() { sim_block->bar.wait(); }
static WarpState& my_warp() { return *sim_block->warps[sim_tid.x / 32]; }
static void __syncwarp(unsigned = 0xffffffffu) { my_warp().bar.wait(); }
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
static unsigned atomicAdd(unsigned* p, unsigned v) { return __atomic_fetch_add(p, v, __ATOMIC_RELAXED); }
static unsigned long long atomicAdd(unsigned long long* p, unsigned long long v) { return __atomic_fetch_add(p, v, __ATOMIC_RELAXED); }
static unsigned atomicOr(unsigned* p, unsigned v) { return __atomic_fetch_or(p, v, __ATOMIC_RELAXED); }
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
#define HSF_MMA_DYN_SMEM(name) uint4* name = reinterpret_cast<uint4*>((reinterpret_cast<uintptr_t>(sim_block->smem.data()) + 15) & ~uintptr_t(15))

// ---- simulated launch + "device" memory ----
static long sim_launches = 0, sim_blocks = 0;
static void sim_launch(dim3 grid, int threads, size_t smem, const std::function<void()>& body) {
    ++sim_launches;
    if (threads % 32 || threads <= 0 || smem > 48 * 1024) { std::printf("bad launch: %d threads, %zu smem\n", threads, smem); std::exit(2); }
    sim_bdim = {(unsigned)threads, 1, 1};
    sim_gdim = {grid.x, grid.y, grid.z};
    for (unsigned bz = 0; bz < grid.z; ++bz)
        for (unsigned by = 0; by < grid.y; ++by)
            for (unsigned bx = 0; bx < grid.x; ++bx) {
                ++sim_blocks;
                BlockState bs(threads, smem);
                std::vector<std::thread> th;
                th.reserve(threads);
                for (int tid = 0; tid < threads; ++tid) {
                    th.emplace_back([&, tid] {
                        sim_block = &bs; sim_tid = {(unsigned)tid, 0, 0}; sim_bid = {bx, by, bz};
                        body();
                    });
                }
                for (auto& x : th) x.join();
            }
}
#define DA_LAUNCH(K, G, B, S, ...) sim_launch(dim3(G), (B), (S), [&] { K(__VA_ARGS__); })
static void* da_dmalloc(size_t n) {
    void* p = std::aligned_alloc(256, ((n ? n : 4) + 255) & ~size_t(255));
    if (p) std::memset(p, 0xCD, n);  // garbage, like cudaMalloc
    return p;
}
static void da_dfree(void* p) { std::free(p); }
static void da_h2d(void* d, const void* h, size_t n) { std::memcpy(d, h, n); }
static void da_d2h(void* h, const void* d, size_t n) { std::memcpy(h, d, n); }
static bool da_sync() { return true; }
static bool da_mma_ok() { return true; }

#include "helium_decode_api.h"
#define HSF_ATTN_SIM 1
#include "helium_attn_mma.cuh"
#include "helium_decode_attn.cuh"

// Edge cases: an empty sequence inside a cu_q batch, a row with kv_len 0 (decode -> zeros / -inf),
// prefill chunk == whole sequence on the tensor-core path with a non-multiple-of-64 offset, top-k = 1.
static bool edge_cases() {
    using namespace da_ref;
    bool ok = true;
    const int hd = 64, nh = 4, kvh = 1, ps = 16;
    // 3 sequences: lens {70, 0, 5}; prefill rows {6, 0, 5} (seq 1 empty).
    std::vector<int> lens = {70, 0, 5}, ql = {6, 0, 5}, cu = {0, 6, 6, 11};
    const int bts = 8, np = 16;
    std::vector<int> bt(3 * bts, 0);
    for (int p = 0; p < 5; ++p) bt[p] = p;          // seq 0: pages 0..4
    bt[2 * bts] = 7;                                 // seq 2: page 7
    Rng rng(5);
    std::vector<uint16_t> pool(static_cast<size_t>(np) * kvh * ps * hd);
    for (auto& x : pool) x = f2bf(rng.normal());
    std::vector<float> q(static_cast<size_t>(11) * nh * hd);
    for (auto& x : q) x = rng.normal();
    DaDevBuf bk, bv, bbt, bl, bc, bq, bo, bo2, bls;
    void* dk = bk.up(pool);
    void* dv = bv.up(pool);
    HsfKvCache c{};
    c.k = dk; c.v = dv; c.block_table = bbt.up(bt); c.bt_stride = bts; c.page_size = ps; c.n_kv_heads = kvh; c.head_dim = hd; c.dtype = HSF_KV_BF16;
    const int* dl = bl.up(lens);
    const int* dc = bc.up(cu);
    const float* dq = bq.up(q);
    float* dout = bo.alloc<float>(q.size());
    float* dout2 = bo2.alloc<float>(q.size());
    HsfAttnBatch b{3, 11, 6, 0, dl, dc};
    ok &= da_prefill(c, b, dq, nh * hd, dout, nh * hd, nullptr, nh, 0.125f, true) == 1;
    ok &= da_prefill(c, b, dq, nh * hd, dout2, nh * hd, nullptr, nh, 0.125f, false) == 1;
    std::vector<float> o1 = da_down(dout, q.size()), o2 = da_down(dout2, q.size());
    Err e;
    for (size_t i = 0; i < q.size(); ++i) e.add(o1[i], o2[i]);
    std::printf("edge: empty sequence in chunk batch, mma vs simt rel %.2e %s\n", e.rel(), e.rel() < 1e-2 ? "OK" : "FAIL");
    ok &= e.rel() < 1e-2;
    // decode with kv_len 0 for sequence 1 -> zeros / -inf; others valid
    float* dls = bls.alloc<float>(3 * nh);
    HsfAttnBatch bd{3, 3, 1, 0, dl, nullptr};
    ok &= da_decode(c, bd, dq, nh * hd, dout, nh * hd, dls, nh, 0.125f, 1, nullptr, 0) == 1;
    std::vector<float> od = da_down(dout, 3 * nh * hd), ld = da_down(dls, 3 * nh);
    bool z = true;
    for (int i = 0; i < nh * hd; ++i) z &= od[nh * hd + i] == 0.0f;
    for (int h = 0; h < nh; ++h) z &= std::isinf(ld[nh + h]) && ld[nh + h] < 0 && std::isfinite(ld[h]);
    std::printf("edge: decode row without keys -> out 0, lse -inf: %s\n", z ? "OK" : "FAIL");
    ok &= z;
    // top-k = 1 at T > 0 is deterministic argmax of z (ties -> lowest id), log-prob of the final set = 0
    {
        const int V = 777, R = 3;
        std::vector<float> lg(static_cast<size_t>(R) * V);
        for (auto& x : lg) x = std::floor(rng.normal() * 2.0f);
        DaDevBuf bl2, bt2, bp2, bk2;
        const float* dlg = bl2.up(lg);
        int* dt = bt2.alloc<int>(R);
        float* dps = bp2.alloc<float>(R);
        int* dkk = bk2.alloc<int>(R);
        HsfSampleParams p{};
        p.temperature = 0.5f; p.top_k = 1; p.top_p = 1.0f; p.repetition_penalty = 1.0f; p.seed = 3;
        ok &= da_sample(dlg, V, R, V, p, nullptr, 0, nullptr, nullptr, nullptr, dt, nullptr, dps, dkk, 64) == 1;
        std::vector<int> t = da_down(dt, R), kk = da_down(dkk, R);
        std::vector<float> ps2 = da_down(dps, R);
        bool g = true;
        for (int r = 0; r < R; ++r) {
            int best = 0;
            for (int i = 1; i < V; ++i) if (lg[static_cast<size_t>(r) * V + i] > lg[static_cast<size_t>(r) * V + best]) best = i;
            g &= t[r] == best && kk[r] == 1 && std::fabs(ps2[r]) < 1e-6f;
        }
        std::printf("edge: top_k = 1 -> argmax (ties lowest id), kept 1, logprob_sampled 0: %s\n", g ? "OK" : "FAIL");
        ok &= g;
    }
    return ok;
}

int main(int argc, char** argv) {
    bool quick = false;
    for (int i = 1; i < argc; ++i) if (std::string(argv[i]) == "--quick") quick = true;
    auto t0 = std::chrono::steady_clock::now();
    bool ok = edge_cases();
    float errs[HSF_DA_ST_N];
    const char* names[HSF_DA_ST_N] = {"rope_q", "append_k_f32", "append_v_f32", "append_k_bf16", "append_v_bf16", "decode",
                                      "decode_lse", "split_consist", "prefill_simt", "prefill_mma", "prefill_lse", "page_copy",
                                      "philox_kat", "greedy_bad", "kept_bad", "outside", "token_mismatch", "logprob",
                                      "token_logprob", "chi2_z", "determinism", "ALL_PASS"};
    bool ran = da_selftest_body(1234, errs, true, 64, quick ? 600 : 3000);
    std::printf("self-test body (same code as hsf_decode_selftest) ran: %s\n", ran ? "yes" : "NO");
    for (int i = 0; i < HSF_DA_ST_N; ++i) std::printf("  %-16s %.3e\n", names[i], errs[i]);
    ok &= ran && errs[HSF_DA_ST_ALL_PASS] == 1.0f;
    if (!quick) {  // second seed, different sampling block size (warp-count-generic reductions)
        float e2[HSF_DA_ST_N];
        bool r2 = da_selftest_body(98765, e2, true, 96, 1500);
        std::printf("self-test body, seed 98765, 96-thread sampling blocks: %s (decode %.2e, prefill_mma %.2e, chi2_z %.2f)\n",
                    r2 && e2[HSF_DA_ST_ALL_PASS] == 1.0f ? "OK" : "FAIL", e2[HSF_DA_ST_DECODE], e2[HSF_DA_ST_PREFILL_MMA], e2[HSF_DA_ST_CHI2_Z]);
        if (!(r2 && e2[HSF_DA_ST_ALL_PASS] == 1.0f))
            for (int i = 0; i < HSF_DA_ST_N; ++i) std::printf("  %-16s %.3e\n", names[i], e2[i]);
        ok &= r2 && e2[HSF_DA_ST_ALL_PASS] == 1.0f;
    }
    const double secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    std::printf("simulated launches %ld, blocks %ld, %.1f s\n", sim_launches, sim_blocks, secs);
    std::printf(ok ? "ALL OK\n" : "SOME FAILED\n");
    return ok ? 0 : 1;
}
