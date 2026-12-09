// CPU warp-level simulator for helium_attn_mma.cuh (run via scripts/sim_attn_mma.sh): runs every CUDA thread of a block as a std::thread,
// emulates __syncthreads, __shfl_xor_sync and mma.sync.m16n8k16 (bf16, documented PTX fragment
// layouts), and compares the kernels against an fp64 reference of causal GQA attention fwd + bwd.
#include <cstdint>
#include <cstring>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <thread>
#include <mutex>
#include <condition_variable>
#include <functional>
#include <algorithm>

struct uint3s { unsigned x, y, z; };
struct float4 { float x, y, z, w; };
struct float2 { float x, y; };
struct uint2 { uint32_t x, y; };
struct alignas(16) uint4 { uint32_t x, y, z, w; };

static thread_local uint3s sim_tid, sim_bid;
static uint3s sim_bdim;
#define threadIdx sim_tid
#define blockIdx sim_bid
#define blockDim sim_bdim
#define __global__
#define __device__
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
    float f[32][4];
    uint32_t a[32][4], b[32][2];
};
struct BlockState {
    Barrier bar;
    std::vector<WarpState*> warps;
    std::vector<unsigned char> smem;
    explicit BlockState(int nthreads, size_t smem_bytes) : bar(nthreads), smem(smem_bytes + 64) {
        for (int i = 0; i < nthreads / 32; ++i) warps.push_back(new WarpState());
    }
    ~BlockState() { for (auto* w : warps) delete w; }
};
static thread_local BlockState* sim_block;

static void __syncthreads() { sim_block->bar.wait(); }
static WarpState& my_warp() { return *sim_block->warps[sim_tid.x / 32]; }
static float __shfl_xor_sync(unsigned, float v, int m) {
    WarpState& w = my_warp(); int lane = sim_tid.x & 31;
    w.f[lane][0] = v; w.bar.wait();
    float r = w.f[lane ^ m][0]; w.bar.wait();
    return r;
}
static uint32_t __float_as_uint(float x) { uint32_t u; std::memcpy(&u, &x, 4); return u; }
static float bf2f(uint32_t bits16) { uint32_t u = bits16 << 16; float f; std::memcpy(&f, &u, 4); return f; }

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

#define HSF_ATTN_SIM 1
#include "helium_attn_mma.cuh"

static void launch(int grid, int threads, size_t smem, const std::function<void()>& body) {
    sim_bdim = {(unsigned)threads, 1, 1};
    for (int bidx = 0; bidx < grid; ++bidx) {
        BlockState bs(threads, smem);
        std::vector<std::thread> th;
        for (int tid = 0; tid < threads; ++tid) {
            th.emplace_back([&, tid] {
                sim_block = &bs; sim_tid = {(unsigned)tid, 0, 0}; sim_bid = {(unsigned)bidx, 0, 0};
                body();
            });
        }
        for (auto& x : th) x.join();
    }
}

static float bfr(float x) { return bf2f(mma_f2bf(x)); }

struct Ref { std::vector<double> out, lse, dq, dk, dv; };
// fp64 reference (inputs optionally pre-rounded to bf16 to isolate kernel-logic errors from bf16 noise).
static Ref reference(const std::vector<float>& q, const std::vector<float>& k, const std::vector<float>& v, const std::vector<float>& dout,
                     int B, int T, int H, int KVH, int hd, float scale) {
    Ref r; size_t nq = (size_t)B * T * H * hd, nk = (size_t)B * T * KVH * hd;
    r.out.assign(nq, 0); r.lse.assign((size_t)B * H * T, 0); r.dq.assign(nq, 0); r.dk.assign(nk, 0); r.dv.assign(nk, 0);
    int grp = H / KVH;
    for (int b = 0; b < B; ++b) for (int h = 0; h < H; ++h) {
        int kvh = h / grp;
        for (int i = 0; i < T; ++i) {
            const float* qi = &q[(((size_t)b * T + i) * H + h) * hd];
            std::vector<double> p(i + 1);
            double mx = -1e300;
            for (int j = 0; j <= i; ++j) {
                const float* kj = &k[(((size_t)b * T + j) * KVH + kvh) * hd];
                double s = 0; for (int d = 0; d < hd; ++d) s += (double)qi[d] * kj[d];
                p[j] = s * scale; mx = std::max(mx, p[j]);
            }
            double l = 0; for (int j = 0; j <= i; ++j) { p[j] = std::exp(p[j] - mx); l += p[j]; }
            r.lse[((size_t)b * H + h) * T + i] = mx + std::log(l);
            double* oi = &r.out[(((size_t)b * T + i) * H + h) * hd];
            for (int j = 0; j <= i; ++j) {
                p[j] /= l;
                const float* vj = &v[(((size_t)b * T + j) * KVH + kvh) * hd];
                for (int d = 0; d < hd; ++d) oi[d] += p[j] * vj[d];
            }
            const float* doi = &dout[(((size_t)b * T + i) * H + h) * hd];
            double D = 0; for (int d = 0; d < hd; ++d) D += oi[d] * doi[d];
            for (int j = 0; j <= i; ++j) {
                const float* kj = &k[(((size_t)b * T + j) * KVH + kvh) * hd];
                const float* vj = &v[(((size_t)b * T + j) * KVH + kvh) * hd];
                double dp = 0; for (int d = 0; d < hd; ++d) dp += (double)doi[d] * vj[d];
                double ds = p[j] * (dp - D) * scale;
                double* dqi = &r.dq[(((size_t)b * T + i) * H + h) * hd];
                double* dkj = &r.dk[(((size_t)b * T + j) * KVH + kvh) * hd];
                double* dvj = &r.dv[(((size_t)b * T + j) * KVH + kvh) * hd];
                for (int d = 0; d < hd; ++d) { dqi[d] += ds * kj[d]; dkj[d] += ds * qi[d]; dvj[d] += p[j] * doi[d]; }
            }
        }
    }
    return r;
}

static uint64_t rs = 0x1234567;
static float urand() { rs = rs * 6364136223846793005ULL + 1442695040888963407ULL; return ((rs >> 40) / double(1 << 24)) * 2.0 - 1.0; }

template <int HD>
static bool run_case(int B, int T, int H, int KVH, float amp) {
    const int hd = HD; float scale = 1.0f / std::sqrt((float)hd);
    size_t nq = (size_t)B * T * H * hd, nk = (size_t)B * T * KVH * hd, nl = (size_t)B * H * T;
    std::vector<float> q(nq), k(nk), v(nk), dout(nq), out(nq, 0), lse(nl, 0), D(nl, 0);
    for (auto& x : q) x = urand() * amp;
    for (auto& x : k) x = urand() * amp;
    for (auto& x : v) x = urand();
    for (auto& x : dout) x = urand();
    std::vector<float> dq0(nq), dk0(nk), dv0(nk);
    for (auto& x : dq0) x = urand(); for (auto& x : dk0) x = urand(); for (auto& x : dv0) x = urand();
    std::vector<float> dq = dq0, dk = dk0, dv = dv0;
    int ntiles = (T + 63) / 64;

    launch(B * H * ntiles, MMA_THREADS, attn_mma_fwd_smem<HD>(), [&] {
        attn_fwd_mma_kernel<HD>(q.data(), k.data(), v.data(), out.data(), lse.data(), B, T, H, KVH, scale);
    });
    int warps = B * T * H;
    launch((warps + 7) / 8, 256, 0, [&] { attn_rowdot_kernel(out.data(), dout.data(), D.data(), B, T, H, hd); });
    launch(B * H * ntiles, MMA_THREADS, attn_mma_bwd_smem<HD>(), [&] {
        attn_bwd_dq_mma_kernel<HD>(q.data(), k.data(), v.data(), lse.data(), dout.data(), D.data(), dq.data(), B, T, H, KVH, scale);
    });
    if (H / KVH > 1) {  // GQA: exercise the head-split partial path (as launch_attn_bwd_mma does for small batches)
        const int hs = H / KVH;
        std::vector<float> pk(static_cast<size_t>(hs) * nk, 0.0f), pv(static_cast<size_t>(hs) * nk, 0.0f);
        launch(B * KVH * ntiles * hs, MMA_THREADS, attn_mma_bwd_smem<HD>(), [&] {
            attn_bwd_dkv_mma_kernel<HD>(q.data(), k.data(), v.data(), lse.data(), dout.data(), D.data(), dk.data(), dv.data(), B, T, H, KVH, scale,
                                        hs, pk.data(), pv.data());
        });
        for (size_t i = 0; i < static_cast<size_t>(nk); ++i)
            for (int s = 0; s < hs; ++s) { dk[i] += pk[s * nk + i]; dv[i] += pv[s * nk + i]; }
    } else {
        launch(B * KVH * ntiles, MMA_THREADS, attn_mma_bwd_smem<HD>(), [&] {
            attn_bwd_dkv_mma_kernel<HD>(q.data(), k.data(), v.data(), lse.data(), dout.data(), D.data(), dk.data(), dv.data(), B, T, H, KVH, scale);
        });
    }

    // Reference on bf16-rounded inputs (logic check) and on fp32 inputs (end-to-end bf16 error).
    auto rnd = [](std::vector<float> x) { for (auto& e : x) e = bfr(e); return x; };
    Ref rb = reference(rnd(q), rnd(k), rnd(v), rnd(dout), B, T, H, KVH, hd, scale);
    Ref rf = reference(q, k, v, dout, B, T, H, KVH, hd, scale);
    auto relerr = [](const std::vector<float>& got, const std::vector<float>& base, const std::vector<double>& ref) {
        double mx = 0, ma = 0;
        for (size_t i = 0; i < ref.size(); ++i) {
            double gv = got[i] - (base.empty() ? 0.0 : base[i]);
            mx = std::max(mx, std::fabs(gv - ref[i])); ma = std::max(ma, std::fabs(ref[i]));
        }
        return mx / std::max(ma, 1e-12);
    };
    auto abserr = [](const std::vector<float>& got, const std::vector<double>& ref) {
        double mx = 0; for (size_t i = 0; i < ref.size(); ++i) mx = std::max(mx, std::fabs(got[i] - ref[i])); return mx;
    };
    std::vector<float> none;
    double e[2][5];
    const Ref* refs[2] = {&rb, &rf};
    for (int i = 0; i < 2; ++i) {
        e[i][0] = relerr(out, none, refs[i]->out); e[i][1] = abserr(lse, refs[i]->lse);
        e[i][2] = relerr(dq, dq0, refs[i]->dq); e[i][3] = relerr(dk, dk0, refs[i]->dk); e[i][4] = relerr(dv, dv0, refs[i]->dv);
    }
    bool ok = true;
    for (int j = 0; j < 5; ++j) ok = ok && e[1][j] < 0.05 && std::isfinite(e[1][j]);
    std::printf("HD=%d B=%d T=%d H=%d KVH=%d amp=%.1f | vs bf16-in ref: out %.2e lse %.2e dq %.2e dk %.2e dv %.2e | vs fp32 ref: out %.2e lse %.2e dq %.2e dk %.2e dv %.2e %s\n",
                HD, B, T, H, KVH, amp, e[0][0], e[0][1], e[0][2], e[0][3], e[0][4], e[1][0], e[1][1], e[1][2], e[1][3], e[1][4], ok ? "OK" : "FAIL");
    return ok;
}

int main() {
    bool ok = true;
    ok &= run_case<64>(1, 72, 4, 2, 1.5f);
    ok &= run_case<64>(2, 130, 2, 1, 2.0f);
    ok &= run_case<128>(1, 77, 4, 1, 1.5f);
    ok &= run_case<64>(1, 64, 4, 4, 3.0f);
    ok &= run_case<128>(1, 192, 2, 2, 1.0f);
    ok &= run_case<64>(1, 257, 4, 1, 1.5f);
    std::printf(ok ? "ALL OK\n" : "SOME FAILED\n");
    return ok ? 0 : 1;
}
