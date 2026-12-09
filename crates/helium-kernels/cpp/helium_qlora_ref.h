// Host-only (plain C++17) reference implementation of the Helium QLoRA / MoE kernels in
// helium_qlora.cuh. Shared by the CPU warp simulator (cuda_check/qlora_sim.cpp) and the on-GPU
// self-test (hsf_qlora_selftest in helium_qlora.cu), so both compare against the same fp64 math.
//
// NF4 layout (docs/moe_qlora_design.md): W row-major [rows=out, cols=in], blocks of 64 consecutive
// elements along `in`, scale = per-block absmax (f32, index row * (in / 64) + block), byte j of a row
// holds code(2j) in the low nibble and code(2j + 1) in the high nibble. Quantization:
// q = w / absmax (f32 division), code = argmin_i |q - NF4[i]| (f32, ties -> lower i);
// absmax == 0 -> scale 0 and every code 7 (0.0). Dequant = NF4[code] * scale (f32).
#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>

namespace hsfq_ref {

// Standard QLoRA NF4 codebook (bitsandbytes / QLoRA paper), as f32.
static const float NF4[16] = {
    -1.0f, -0.6961928009986877f, -0.5250730514526367f, -0.39491748809814453f,
    -0.28444138169288635f, -0.18477343022823334f, -0.09105003625154495f, 0.0f,
    0.07958029955625534f, 0.16093020141124725f, 0.24611230194568634f, 0.33791524171829224f,
    0.44070982933044434f, 0.5626170039176941f, 0.7229568362236023f, 1.0f};

inline uint32_t f2u(float x) { uint32_t u; std::memcpy(&u, &x, 4); return u; }
inline float u2f(uint32_t u) { float x; std::memcpy(&x, &u, 4); return x; }
// fp32 -> bf16 (round to nearest even, same bit trick as the kernels) -> fp32.
inline float bf16_round(float x) {
    uint32_t u = f2u(x);
    u += 0x7FFFu + ((u >> 16) & 1u);
    return u2f(u & 0xFFFF0000u);
}
inline uint16_t f2bf_bits(float x) { return static_cast<uint16_t>(f2u(bf16_round(x)) >> 16); }
inline float bf_bits2f(uint16_t b) { return u2f(static_cast<uint32_t>(b) << 16); }

inline int nf4_nearest(float q) {
    int best = 0;
    float bd = std::fabs(q - NF4[0]);
    for (int i = 1; i < 16; ++i) {
        float d = std::fabs(q - NF4[i]);
        if (d < bd) { bd = d; best = i; }
    }
    return best;
}

// codes: rows * cols / 2 bytes, scales: rows * cols / 64 floats. cols % 64 == 0.
inline void nf4_quantize(const float* w, int rows, int cols, uint8_t* codes, float* scales) {
    const int nb = cols / 64;
    for (int r = 0; r < rows; ++r) {
        for (int b = 0; b < nb; ++b) {
            const float* blk = w + static_cast<size_t>(r) * cols + b * 64;
            float amax = 0.0f;
            for (int i = 0; i < 64; ++i) amax = std::max(amax, std::fabs(blk[i]));
            scales[static_cast<size_t>(r) * nb + b] = amax;
            uint8_t* out = codes + (static_cast<size_t>(r) * cols + b * 64) / 2;
            for (int i = 0; i < 64; i += 2) {
                int c0 = 7, c1 = 7;
                if (amax > 0.0f) { c0 = nf4_nearest(blk[i] / amax); c1 = nf4_nearest(blk[i + 1] / amax); }
                out[i / 2] = static_cast<uint8_t>(c0 | (c1 << 4));
            }
        }
    }
}

inline float nf4_get(const uint8_t* codes, const float* scales, int cols, int r, int c) {
    size_t e = static_cast<size_t>(r) * cols + c;
    int code = (codes[e / 2] >> ((e & 1) * 4)) & 15;
    return NF4[code] * scales[static_cast<size_t>(r) * (cols / 64) + c / 64];
}

inline std::vector<float> nf4_dequant(const uint8_t* codes, const float* scales, int rows, int cols) {
    std::vector<float> out(static_cast<size_t>(rows) * cols);
    for (int r = 0; r < rows; ++r)
        for (int c = 0; c < cols; ++c) out[static_cast<size_t>(r) * cols + c] = nf4_get(codes, scales, cols, r, c);
    return out;
}

inline std::vector<float> rounded(std::vector<float> v, bool rnd) {
    if (rnd) for (auto& x : v) x = bf16_round(x);
    return v;
}

// Y[M, out] = X[M, in] * W^T, W = dequantized [out, in] (pass bf16-rounded copies for logic checks).
inline std::vector<double> gemm_fwd(const std::vector<float>& X, const std::vector<float>& W, int M, int in, int out) {
    std::vector<double> Y(static_cast<size_t>(M) * out, 0.0);
    for (int m = 0; m < M; ++m)
        for (int n = 0; n < out; ++n) {
            double s = 0.0;
            for (int k = 0; k < in; ++k) s += static_cast<double>(X[static_cast<size_t>(m) * in + k]) * W[static_cast<size_t>(n) * in + k];
            Y[static_cast<size_t>(m) * out + n] = s;
        }
    return Y;
}
// dX[M, in] = dY[M, out] * W.
inline std::vector<double> gemm_bwd(const std::vector<float>& dY, const std::vector<float>& W, int M, int in, int out) {
    std::vector<double> dX(static_cast<size_t>(M) * in, 0.0);
    for (int m = 0; m < M; ++m)
        for (int n = 0; n < out; ++n) {
            double d = dY[static_cast<size_t>(m) * out + n];
            const float* wr = &W[static_cast<size_t>(n) * in];
            double* xr = &dX[static_cast<size_t>(m) * in];
            for (int k = 0; k < in; ++k) xr[k] += d * wr[k];
        }
    return dX;
}

// ---------------------------------------------------------------- LoRA ----
// y += s * (X A^T) B^T ; A [r, in], B [out, r].
struct LoraRef { std::vector<double> tmp, y_delta, dx, dA, dB; };
inline LoraRef lora(const std::vector<float>& X, const std::vector<float>& A, const std::vector<float>& B,
                    const std::vector<float>& dY, int M, int in, int out, int r, float s) {
    LoraRef R;
    R.tmp.assign(static_cast<size_t>(M) * r, 0.0);
    R.y_delta.assign(static_cast<size_t>(M) * out, 0.0);
    R.dx.assign(static_cast<size_t>(M) * in, 0.0);
    R.dA.assign(static_cast<size_t>(r) * in, 0.0);
    R.dB.assign(static_cast<size_t>(out) * r, 0.0);
    for (int m = 0; m < M; ++m)
        for (int j = 0; j < r; ++j) {
            double a = 0; for (int k = 0; k < in; ++k) a += static_cast<double>(X[m * in + k]) * A[j * in + k];
            R.tmp[m * r + j] = a;
        }
    for (int m = 0; m < M; ++m)
        for (int n = 0; n < out; ++n) {
            double a = 0; for (int j = 0; j < r; ++j) a += R.tmp[m * r + j] * B[n * r + j];
            R.y_delta[m * out + n] = s * a;
        }
    std::vector<double> dtmp(static_cast<size_t>(M) * r, 0.0);
    for (int m = 0; m < M; ++m)
        for (int j = 0; j < r; ++j) {
            double a = 0; for (int n = 0; n < out; ++n) a += static_cast<double>(dY[m * out + n]) * B[n * r + j];
            dtmp[m * r + j] = s * a;
        }
    for (int n = 0; n < out; ++n)
        for (int j = 0; j < r; ++j) {
            double a = 0; for (int m = 0; m < M; ++m) a += static_cast<double>(dY[m * out + n]) * R.tmp[m * r + j];
            R.dB[n * r + j] = s * a;
        }
    for (int j = 0; j < r; ++j)
        for (int k = 0; k < in; ++k) {
            double a = 0; for (int m = 0; m < M; ++m) a += dtmp[m * r + j] * X[m * in + k];
            R.dA[j * in + k] = a;
        }
    for (int m = 0; m < M; ++m)
        for (int k = 0; k < in; ++k) {
            double a = 0; for (int j = 0; j < r; ++j) a += dtmp[m * r + j] * A[j * in + k];
            R.dx[m * in + k] = a;
        }
    return R;
}

// ----------------------------------------------------------------- MoE ----
// Qwen3-MoE sparse block: logits = x Wr^T (Wr bf16 [E, H]); p = softmax(logits) over all E (fp32 in
// HF); top-k on p (descending, ties -> lower expert id); w = p_sel / sum(p_sel) if norm_topk;
// out[t] = sum_j w[t,j] * down_e(silu(gate_e x) * up_e x).
// Weights are passed dequantized (f32) per expert: Wg/Wu [E][I, H], Wd [E][H, I].
// `rnd` mirrors the kernel's bf16 staging: gathered x, h, w*dy and dg|du are rounded to bf16, and
// the caller passes bf16-rounded expert weights. Router math is fp32/fp64 (no rounding) in both.
// The top-k selection is an INPUT (taken from the kernel) so near-ties cannot make the comparison
// flaky; check_topk() validates that selection separately.
struct MoeRef {
    std::vector<double> logits, probs, w;      // [T,E], [T,E], [T,k]
    std::vector<double> g, u, h, yp;           // [T*k, I], [T*k, I], [T*k, I], [T*k, H] (slot order t*k+j)
    std::vector<double> y;                     // [T, H]
    std::vector<double> dx, dlogits, dw;       // [T, H], [T, E], [T*k]
};

inline double silu(double g) { return g / (1.0 + std::exp(-g)); }

inline void moe_forward(MoeRef& R, const std::vector<float>& x, const std::vector<float>& Wr,
                        const std::vector<float>& Wg, const std::vector<float>& Wu, const std::vector<float>& Wd,
                        const std::vector<int>& topk, int T, int H, int I, int E, int k, bool norm, bool rnd) {
    R.logits.assign(static_cast<size_t>(T) * E, 0.0);
    R.probs.assign(static_cast<size_t>(T) * E, 0.0);
    R.w.assign(static_cast<size_t>(T) * k, 0.0);
    const size_t P = static_cast<size_t>(T) * k;
    R.g.assign(P * I, 0.0); R.u.assign(P * I, 0.0); R.h.assign(P * I, 0.0); R.yp.assign(P * H, 0.0);
    R.y.assign(static_cast<size_t>(T) * H, 0.0);
    for (int t = 0; t < T; ++t) {
        double mx = -1e300;
        for (int e = 0; e < E; ++e) {
            double s = 0; for (int c = 0; c < H; ++c) s += static_cast<double>(x[t * H + c]) * Wr[e * H + c];
            R.logits[t * E + e] = s; mx = std::max(mx, s);
        }
        double se = 0; for (int e = 0; e < E; ++e) se += std::exp(R.logits[t * E + e] - mx);
        for (int e = 0; e < E; ++e) R.probs[t * E + e] = std::exp(R.logits[t * E + e] - mx) / se;
        double ssel = 0; for (int j = 0; j < k; ++j) ssel += R.probs[t * E + topk[t * k + j]];
        for (int j = 0; j < k; ++j) {
            double p = R.probs[t * E + topk[t * k + j]];
            R.w[t * k + j] = norm ? p / ssel : p;
        }
        std::vector<float> xr(H);
        for (int c = 0; c < H; ++c) xr[c] = rnd ? bf16_round(x[t * H + c]) : x[t * H + c];
        for (int j = 0; j < k; ++j) {
            const int e = topk[t * k + j];
            const size_t a = static_cast<size_t>(t) * k + j;
            const float* wg = &Wg[static_cast<size_t>(e) * I * H];
            const float* wu = &Wu[static_cast<size_t>(e) * I * H];
            const float* wd = &Wd[static_cast<size_t>(e) * H * I];
            std::vector<float> hr(I);
            for (int i = 0; i < I; ++i) {
                double sg = 0, su = 0;
                for (int c = 0; c < H; ++c) { sg += static_cast<double>(xr[c]) * wg[i * H + c]; su += static_cast<double>(xr[c]) * wu[i * H + c]; }
                R.g[a * I + i] = sg; R.u[a * I + i] = su;
                double hv = silu(sg) * su;
                R.h[a * I + i] = hv;
                hr[i] = rnd ? bf16_round(static_cast<float>(hv)) : static_cast<float>(hv);
            }
            for (int c = 0; c < H; ++c) {
                double s = 0; for (int i = 0; i < I; ++i) s += static_cast<double>(hr[i]) * wd[c * I + i];
                R.yp[a * H + c] = s;
                R.y[t * H + c] += R.w[t * k + j] * s;
            }
        }
    }
}

// Requires moe_forward on the same R first. dx includes the expert path and the router path
// (d logits -> d x through Wr; router weights are frozen).
inline void moe_backward(MoeRef& R, const std::vector<float>& x, const std::vector<float>& Wr,
                         const std::vector<float>& Wg, const std::vector<float>& Wu, const std::vector<float>& Wd,
                         const std::vector<int>& topk, const std::vector<float>& dy,
                         int T, int H, int I, int E, int k, bool norm, bool rnd) {
    (void)x;
    R.dx.assign(static_cast<size_t>(T) * H, 0.0);
    R.dlogits.assign(static_cast<size_t>(T) * E, 0.0);
    R.dw.assign(static_cast<size_t>(T) * k, 0.0);
    for (int t = 0; t < T; ++t) {
        for (int j = 0; j < k; ++j) {
            const int e = topk[t * k + j];
            const size_t a = static_cast<size_t>(t) * k + j;
            double dwv = 0; for (int c = 0; c < H; ++c) dwv += static_cast<double>(dy[t * H + c]) * R.yp[a * H + c];
            R.dw[a] = dwv;
            const float wj = static_cast<float>(R.w[t * k + j]);
            std::vector<float> dyp(H);
            for (int c = 0; c < H; ++c) dyp[c] = rnd ? bf16_round(dy[t * H + c] * wj) : static_cast<float>(dy[t * H + c] * R.w[t * k + j]);
            const float* wg = &Wg[static_cast<size_t>(e) * I * H];
            const float* wu = &Wu[static_cast<size_t>(e) * I * H];
            const float* wd = &Wd[static_cast<size_t>(e) * H * I];
            std::vector<float> dg(I), du(I);
            for (int i = 0; i < I; ++i) {
                double dh = 0; for (int c = 0; c < H; ++c) dh += static_cast<double>(dyp[c]) * wd[c * I + i];
                double g = R.g[a * I + i], u = R.u[a * I + i];
                double sg = 1.0 / (1.0 + std::exp(-g));
                double dgv = dh * u * sg * (1.0 + g * (1.0 - sg));
                double duv = dh * g * sg;
                dg[i] = rnd ? bf16_round(static_cast<float>(dgv)) : static_cast<float>(dgv);
                du[i] = rnd ? bf16_round(static_cast<float>(duv)) : static_cast<float>(duv);
            }
            for (int c = 0; c < H; ++c) {
                double s = 0;
                for (int i = 0; i < I; ++i) s += static_cast<double>(dg[i]) * wg[i * H + c] + static_cast<double>(du[i]) * wu[i * H + c];
                R.dx[t * H + c] += s;
            }
        }
        // Router: through renormalization and the softmax over all experts.
        std::vector<double> dp(E, 0.0);
        double ssel = 0; for (int j = 0; j < k; ++j) ssel += R.probs[t * E + topk[t * k + j]];
        double cdot = 0; for (int j = 0; j < k; ++j) cdot += R.dw[t * k + j] * R.w[t * k + j];
        for (int j = 0; j < k; ++j) dp[topk[t * k + j]] += norm ? (R.dw[t * k + j] - cdot) / ssel : R.dw[t * k + j];
        double sdp = 0; for (int e = 0; e < E; ++e) sdp += dp[e] * R.probs[t * E + e];
        for (int e = 0; e < E; ++e) {
            double dl = R.probs[t * E + e] * (dp[e] - sdp);
            R.dlogits[t * E + e] = dl;
            for (int c = 0; c < H; ++c) R.dx[t * H + c] += dl * Wr[e * H + c];
        }
    }
}

// Number of tokens whose kernel top-k selection is not a valid top-k of the reference probs
// (within `tol`), or that has duplicates / out-of-range ids.
inline int check_topk(const std::vector<int>& topk, const std::vector<double>& probs, int T, int E, int k, double tol) {
    int bad = 0;
    for (int t = 0; t < T; ++t) {
        bool ok = true;
        double minsel = 1e300;
        std::vector<char> sel(E, 0);
        for (int j = 0; j < k; ++j) {
            int e = topk[t * k + j];
            if (e < 0 || e >= E || sel[e]) { ok = false; break; }
            sel[e] = 1;
            minsel = std::min(minsel, probs[t * E + e]);
            if (j > 0 && probs[t * E + e] > probs[t * E + topk[t * k + j - 1]] + tol) ok = false;  // descending
        }
        if (ok) for (int e = 0; e < E; ++e) if (!sel[e] && probs[t * E + e] > minsel + tol) ok = false;
        bad += ok ? 0 : 1;
    }
    return bad;
}

// max |got - base - ref| / max |ref| (base: initial accumulator contents or nullptr).
inline double rel_err(const float* got, const float* base, const std::vector<double>& ref) {
    double mx = 0, ma = 0;
    for (size_t i = 0; i < ref.size(); ++i) {
        double g = static_cast<double>(got[i]) - (base ? base[i] : 0.0f);
        double d = std::fabs(g - ref[i]);
        if (!(d == d)) return INFINITY;
        mx = std::max(mx, d);
        ma = std::max(ma, std::fabs(ref[i]));
    }
    return mx / std::max(ma, 1e-30);
}

// Deterministic LCG in [-1, 1).
struct Rng {
    uint64_t s;
    explicit Rng(uint64_t seed) : s(seed * 2862933555777941757ULL + 3037000493ULL) {}
    float next() { s = s * 6364136223846793005ULL + 1442695040888963407ULL; return static_cast<float>((s >> 40) / double(1 << 24) * 2.0 - 1.0); }
    std::vector<float> vec(size_t n, float amp) { std::vector<float> v(n); for (auto& x : v) x = next() * amp; return v; }
};

}  // namespace hsfq_ref
