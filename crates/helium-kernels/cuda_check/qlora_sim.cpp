// CPU warp-level simulator for helium_qlora.cuh (run via scripts/sim_qlora.sh). Every CUDA thread
// of a block runs as a std::thread; __syncthreads, __shfl_xor_sync, __shfl_sync, __ballot_sync and
// mma.sync.m16n8k16 (bf16, documented PTX fragment layouts) are emulated. It runs the REAL kernel
// source, the real host orchestration (QL_LAUNCH -> simulated launch) and the real self-test body
// (ql_selftest_body, the same code as hsf_qlora_selftest on a GPU) against the fp64 reference in
// helium_qlora_ref.h, plus extra GEMM shapes and the NF4 test-vector fixture
// (cuda_check/nf4_vectors.txt, shared with the Rust CPU implementation in crates/helium-moe).
//   qlora_sim [--gen] <fixture path>     (--gen rewrites the fixture instead of checking it)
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
#define HSF_ATTN_SIM 1
#include "helium_attn_mma.cuh"
#include "helium_qlora.cuh"

using namespace hsfq_ref;

// Extra dense shapes (mma path even for tiny M; exact tile multiples; long K).
static bool dense_case(int M, int in, int out, int bm, uint64_t seed) {
    Rng rng(seed);
    QlNf4Host W;
    W.make(rng.vec((size_t)out * in, 0.1f), out, in);
    std::vector<float> X = rng.vec((size_t)M * in, 1.0f), dY = rng.vec((size_t)M * out, 1.0f);
    std::vector<float> Y((size_t)M * out), dX((size_t)M * in);
    ql_nf4_fwd(X.data(), W.codes.data(), W.scales.data(), Y.data(), M, in, out, 0, bm);
    ql_nf4_bwd(dY.data(), W.codes.data(), W.scales.data(), dX.data(), M, in, out, 0, bm);
    double ef = rel_err(Y.data(), nullptr, gemm_fwd(rounded(X, true), W.deq_bf, M, in, out));
    double eb = rel_err(dX.data(), nullptr, gemm_bwd(rounded(dY, true), W.deq_bf, M, in, out));
    double ef32 = rel_err(Y.data(), nullptr, gemm_fwd(X, W.deq, M, in, out));
    bool ok = ef < 1e-4 && eb < 1e-4;
    std::printf("dense M=%d in=%d out=%d bm=%d | fwd %.2e bwd %.2e (vs bf16 ref) | fwd %.2e (vs fp32 ref) %s\n",
                M, in, out, bm, ef, eb, ef32, ok ? "OK" : "FAIL");
    return ok;
}

// ---- NF4 fixture ----
static void put_vec(std::ostringstream& o, const float* v, size_t n) {
    char buf[64];
    for (size_t i = 0; i < n; ++i) { std::snprintf(buf, sizeof buf, "%.9g", v[i]); o << (i ? " " : "") << buf; }
    o << "\n";
}
static std::string fixture_text() {
    const int R = 4, Cc = 128, MX = 2;
    std::vector<float> w((size_t)R * Cc);
    Rng r0(42), r2(43), rx(7), rd(9);
    for (int c = 0; c < Cc; ++c) w[c] = r0.next() * 0.5f;                                  // row 0: random
    for (int c = 0; c < 64; ++c) w[Cc + c] = 0.0f;                                         // row 1 blk 0: zeros
    for (int c = 64; c < 128; ++c) w[Cc + c] = NF4[c % 16] * 2.0f;                          // blk 1: exact codes * 2
    for (int c = 0; c < 64; ++c) w[2 * Cc + c] = r2.next() * 1e-3f;                        // row 2 blk 0: small
    for (int c = 64; c < 128; ++c) w[2 * Cc + c] = r2.next() * 1e3f;                       // blk 1: large,
    w[2 * Cc + 100] = -1250.0f;                                                             //   absmax from a negative
    for (int c = 0; c < 64; ++c) w[3 * Cc + c] = 0.3f;                                     // row 3 blk 0: constant
    for (int c = 64; c < 128; ++c) w[3 * Cc + c] = (c - 64) / 31.5f - 1.0f;                // blk 1: ramp [-1, 1]
    std::vector<uint8_t> codes((size_t)R * Cc / 2);
    std::vector<float> sc((size_t)R * Cc / 64);
    nf4_quantize(w.data(), R, Cc, codes.data(), sc.data());
    std::vector<float> deq = nf4_dequant(codes.data(), sc.data(), R, Cc);
    std::vector<float> x = rx.vec((size_t)MX * Cc, 1.0f), dy = rd.vec((size_t)MX * R, 1.0f);
    std::vector<double> y = gemm_fwd(x, deq, MX, Cc, R), dx = gemm_bwd(dy, deq, MX, Cc, R);
    std::vector<float> yf(y.begin(), y.end()), dxf(dx.begin(), dx.end());
    std::ostringstream o;
    o << "# Helium NF4 test vectors, format v1. Generated by scripts/sim_qlora.sh --gen (C++), checked by\n"
         "# scripts/sim_qlora.sh; consumed by the Rust NF4 implementation (crates/helium-moe) tests.\n"
         "# Layout: W row-major [rows, cols]; blocks of 64 consecutive elements along cols; scale = block\n"
         "# absmax (f32), scales[row * cols/64 + block]; q = w / absmax (f32 division); code = argmin_i\n"
         "# |q - NF4[i]| in f32, ties -> lower i; absmax == 0 -> scale 0 and code 7; byte j of a row =\n"
         "# code(2j) | code(2j+1) << 4 (codes_hex: one row per line, byte order, 2 hex digits per byte).\n"
         "# dequant = NF4[code] * scale (f32). y = x * dequant^T and dx = dy * dequant are accumulated in\n"
         "# f64 and printed as f32. Every section: '<name> <rows> <cols>' then one line per row.\n"
         "# Rows: 0 random; 1 = zero block + exact codebook values * 2; 2 = tiny block + large block whose\n"
         "# absmax is negative (-1250); 3 = constant block + ramp block.\n";
    o << "codebook 1 16\n"; put_vec(o, NF4, 16);
    o << "w " << R << " " << Cc << "\n"; for (int r = 0; r < R; ++r) put_vec(o, &w[(size_t)r * Cc], Cc);
    o << "scales " << R << " " << Cc / 64 << "\n"; for (int r = 0; r < R; ++r) put_vec(o, &sc[(size_t)r * Cc / 64], Cc / 64);
    o << "codes_hex " << R << " " << Cc / 2 << "\n";
    for (int r = 0; r < R; ++r) {
        char buf[4];
        for (int j = 0; j < Cc / 2; ++j) { std::snprintf(buf, sizeof buf, "%02x", codes[(size_t)r * Cc / 2 + j]); o << buf; }
        o << "\n";
    }
    o << "dequant " << R << " " << Cc << "\n"; for (int r = 0; r < R; ++r) put_vec(o, &deq[(size_t)r * Cc], Cc);
    o << "x " << MX << " " << Cc << "\n"; for (int r = 0; r < MX; ++r) put_vec(o, &x[(size_t)r * Cc], Cc);
    o << "y " << MX << " " << R << "\n"; for (int r = 0; r < MX; ++r) put_vec(o, &yf[(size_t)r * R], R);
    o << "dy " << MX << " " << R << "\n"; for (int r = 0; r < MX; ++r) put_vec(o, &dy[(size_t)r * R], R);
    o << "dx " << MX << " " << Cc << "\n"; for (int r = 0; r < MX; ++r) put_vec(o, &dxf[(size_t)r * Cc], Cc);
    return o.str();
}

// The fixture's NF4 matrix through the real GPU dequant path: pad to [64, 128] (rows 4.. zero) and run
// the fp32 GEMV kernel (exact fp32 dequant, no bf16) -> must equal the fixture y to fp32 rounding.
static bool fixture_kernel_check(const std::string& txt) {
    std::istringstream in(txt);
    std::string line, name;
    std::vector<float> w, x, y;
    while (std::getline(in, line)) {
        if (line.empty() || line[0] == '#') continue;
        std::istringstream h(line);
        int r, c;
        h >> name >> r >> c;
        std::vector<float>* dst = name == "w" ? &w : name == "x" ? &x : name == "y" ? &y : nullptr;
        for (int i = 0; i < r; ++i) {
            std::getline(in, line);
            if (!dst) continue;
            std::istringstream v(line);
            float f;
            while (v >> f) dst->push_back(f);
        }
    }
    const int out = 64, inn = 128, M = 2;
    std::vector<float> wp((size_t)out * inn, 0.0f);
    std::copy(w.begin(), w.end(), wp.begin());
    QlNf4Host W;
    W.make(wp, out, inn);
    std::vector<float> yk((size_t)M * out);
    ql_nf4_fwd(x.data(), W.codes.data(), W.scales.data(), yk.data(), M, inn, out, 0, -1);
    double mx = 0, ma = 0;
    for (int m = 0; m < M; ++m)
        for (int n = 0; n < 4; ++n) { mx = std::max(mx, (double)std::fabs(yk[m * out + n] - y[m * 4 + n])); ma = std::max(ma, (double)std::fabs(y[m * 4 + n])); }
    bool ok = mx / ma < 1e-5 && y.size() == 8;
    std::printf("fixture through GEMV kernel: rel err %.2e %s\n", mx / ma, ok ? "OK" : "FAIL");
    return ok;
}

// Router top-k with exact ties: equal logits must select the lowest expert ids, in order; renorm.
static bool router_tie_case() {
    const int T = 3, E = 40, k = 4;  // E > 32: two experts per lane for some lanes
    std::vector<float> logits((size_t)T * E, 0.0f), probs((size_t)T * E), w((size_t)T * k);
    std::vector<int> idx((size_t)T * k);
    for (int e = 0; e < E; ++e) logits[E + e] = (e == 7 || e == 39 || e == 35) ? 2.0f : 0.5f;  // token 1: 3-way tie
    for (int e = 0; e < E; ++e) logits[2 * E + e] = (e % 5 == 3) ? 1.0f : -1.0f;               // token 2: 3, 8, 13, 18
    QL_LAUNCH(moe_router_topk_kernel, dim3(1), 96, 0, logits.data(), probs.data(), idx.data(), w.data(), T, E, k, 1);
    const int want[T][k] = {{0, 1, 2, 3}, {7, 35, 39, 0}, {3, 8, 13, 18}};
    bool ok = true;
    for (int t = 0; t < T; ++t) for (int j = 0; j < k; ++j) ok &= idx[t * k + j] == want[t][j];
    ok &= std::fabs(w[0] - 0.25f) < 1e-6f && std::fabs(w[1] + w[2] + w[3] + w[0] - 1.0f) < 1e-6f;
    std::printf("router exact ties -> lowest ids: %s\n", ok ? "OK" : "FAIL");
    return ok;
}

int main(int argc, char** argv) {
    bool gen = false;
    std::string path;
    for (int i = 1; i < argc; ++i) { std::string a = argv[i]; if (a == "--gen") gen = true; else path = a; }
    bool ok = true;
    const std::string txt = fixture_text();
    if (!path.empty()) {
        if (gen) {
            std::ofstream f(path, std::ios::binary); f << txt;
            std::printf("wrote %s\n", path.c_str());
        } else {
            std::ifstream f(path, std::ios::binary);
            std::stringstream ss; ss << f.rdbuf();
            bool same = ss.str() == txt;
            std::printf("fixture %s matches generator: %s\n", path.c_str(), same ? "OK" : "FAIL (run with --gen?)");
            ok &= same;
        }
    }
    ok &= fixture_kernel_check(txt);
    ok &= router_tie_case();

    ok &= dense_case(1, 128, 128, 64, 11);
    ok &= dense_case(64, 128, 192, 64, 12);
    ok &= dense_case(200, 256, 128, 128, 13);
    ok &= dense_case(17, 640, 64, 64, 14);

    float errs[HSF_QL_ST_N];
    const char* names[HSF_QL_ST_N] = {"fwd_bm64", "fwd_bm128", "fwd_accum", "fwd_vs_fp32", "gemv", "bwd_bm64", "bwd_bm128",
                                      "lora_y", "lora_dx", "lora_dA", "lora_dB", "router_p_abs", "topk_bad", "perm_bad",
                                      "moe_y", "moe_dx", "moe_y_vs_fp32", "moe_dx_vs_fp32", "moe2_y", "moe2_dx", "ALL_PASS"};
    bool ran = ql_selftest_body(1234, errs);
    std::printf("self-test body (same code as hsf_qlora_selftest) ran: %s\n", ran ? "yes" : "NO");
    for (int i = 0; i < HSF_QL_ST_N; ++i) std::printf("  %-16s %.3e\n", names[i], errs[i]);
    ok &= ran && errs[HSF_QL_ST_ALL_PASS] == 1.0f;
    std::printf("simulated launches %ld, blocks %ld\n", sim_launches, sim_blocks);
    std::printf(ok ? "ALL OK\n" : "SOME FAILED\n");
    return ok ? 0 : 1;
}
