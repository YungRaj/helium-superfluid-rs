// Helium GPU inference translation unit: paged KV cache, decode / prefill attention, GPU sampling,
// plus a self-test and micro-benchmark. Kernels and host orchestration live in helium_decode_attn.cuh
// (also run by the CPU warp simulator, scripts/sim_decode.sh); the C ABI is declared in
// helium_decode_api.h. Compiled by build.rs when the `cuda` feature is on (same arch flags as the
// other CUDA TUs: sm_80 SASS + compute_80 / compute_75 PTX; the tensor-core prefill is used only on
// sm_80+, everything else runs on any CUDA GPU).
#include "helium_gpu_compat.h"
#include <algorithm>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

#include "helium_decode_api.h"
#include "helium_stream.h"

// Every decode launch / copy goes to the calling thread's current stream (helium_stream.h).
#define DA_STREAM static_cast<cudaStream_t>(hsf_get_stream())

namespace {
#include "helium_attn_mma.cuh"   // mma_bf16_16816, bf16 packing helpers, HSF_MMA_DYN_SMEM, MMA_* constants
#include "helium_decode_attn.cuh"

bool da_has_device() { return da_cc_major() > 0; }
int32_t da_status(int rc, const char* what) {
    if (rc != 1) {
        std::fprintf(stderr, "[helium_decode] %s: invalid arguments\n", what);
        return -1;
    }
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        std::fprintf(stderr, "[helium_decode] %s: CUDA error %d (%s)\n", what, static_cast<int>(e), cudaGetErrorString(e));
        return -1;
    }
    return 1;
}
}  // namespace

extern "C" {

int32_t hsf_rope_norm_inplace(float* x, int64_t row_stride, const HsfAttnBatch* b, int32_t n_heads, int32_t head_dim,
                              const float* norm_w, float eps, const float* inv_freq) {
    if (!b) return -1;
    if (!da_has_device()) return 0;
    return da_status(da_rope_norm(x, row_stride, *b, n_heads, head_dim, norm_w, eps, inv_freq), "rope_norm");
}

int32_t hsf_kv_append(const HsfKvCache* c, const HsfAttnBatch* b, const float* k, int64_t k_row_stride,
                      const float* v, int64_t v_row_stride, const float* k_norm_w, float eps, const float* inv_freq) {
    if (!c || !b) return -1;
    if (!da_has_device()) return 0;
    return da_status(da_kv_append(*c, *b, k, k_row_stride, v, v_row_stride, k_norm_w, eps, inv_freq), "kv_append");
}

int32_t hsf_rope_append(float* q, int64_t q_row_stride, int32_t n_heads, const float* q_norm_w, const HsfKvCache* c, const HsfAttnBatch* b,
                        const float* k, int64_t k_row_stride, const float* v, int64_t v_row_stride, const float* k_norm_w, float eps,
                        const float* inv_freq) {
    if (!c || !b) return -1;
    if (!da_has_device()) return 0;
    return da_status(da_rope_append(q, q_row_stride, n_heads, q_norm_w, *c, *b, k, k_row_stride, v, v_row_stride, k_norm_w, eps, inv_freq),
                     "rope_append");
}

// ---- CUDA Graphs on the calling thread's current stream (generation decode steps) ----
int32_t hsf_graph_begin(void) {
    cudaStream_t s = static_cast<cudaStream_t>(hsf_get_stream());
    if (!s || !da_has_device()) return 0;  // the legacy default stream cannot be captured
    cudaGetLastError();
    return cudaStreamBeginCapture(s, cudaStreamCaptureModeThreadLocal) == cudaSuccess ? 1 : -1;
}

uint64_t hsf_graph_end(void) {
    cudaStream_t s = static_cast<cudaStream_t>(hsf_get_stream());
    if (!s) return 0;
    cudaGraph_t g = nullptr;
    const cudaError_t e = cudaStreamEndCapture(s, &g);
    if (e != cudaSuccess || !g) {
        if (g) cudaGraphDestroy(g);
        cudaGetLastError();  // capture invalidated by an unsupported call: caller falls back to eager execution
        return 0;
    }
    cudaGraphExec_t x = nullptr;
    const cudaError_t ei = cudaGraphInstantiate(&x, g, 0ULL);
    cudaGraphDestroy(g);
    if (ei != cudaSuccess || !x) {
        cudaGetLastError();
        return 0;
    }
    return reinterpret_cast<uint64_t>(x);
}

int32_t hsf_graph_launch(uint64_t exec) {
    if (!exec) return -1;
    cudaStream_t s = static_cast<cudaStream_t>(hsf_get_stream());
    return cudaGraphLaunch(reinterpret_cast<cudaGraphExec_t>(exec), s) == cudaSuccess ? 1 : -1;
}

void hsf_graph_free(uint64_t exec) {
    if (exec) cudaGraphExecDestroy(reinterpret_cast<cudaGraphExec_t>(exec));
}

int32_t hsf_kv_copy_pages(const HsfKvCache* c, const int32_t* src_pages, const int32_t* dst_pages, int32_t n_pages) {
    if (!c) return -1;
    if (!da_has_device()) return 0;
    return da_status(da_copy_pages(*c, src_pages, dst_pages, n_pages), "copy_pages");
}

int32_t hsf_attn_pick_splits(int32_t n_q, int32_t n_heads, int32_t n_kv_heads, int32_t max_kv_len) {
    return da_pick_splits(n_q, n_heads, n_kv_heads, max_kv_len, da_has_device() ? da_num_sms() : 108);
}

uint64_t hsf_attn_workspace_bytes(int32_t n_q, int32_t n_heads, int32_t head_dim, int32_t num_splits) {
    if (n_q < 0 || n_heads <= 0 || head_dim <= 0) return 0;
    return static_cast<uint64_t>(da_attn_ws_bytes(n_q, n_heads, head_dim, num_splits));
}

int32_t hsf_attn_decode(const HsfKvCache* c, const HsfAttnBatch* b, const float* q, int64_t q_row_stride,
                        float* out, int64_t out_row_stride, float* lse, int32_t n_heads, float scale,
                        int32_t num_splits, void* workspace, uint64_t workspace_bytes) {
    if (!c || !b) return -1;
    if (!da_has_device()) return 0;
    return da_status(da_decode(*c, *b, q, q_row_stride, out, out_row_stride, lse, n_heads, scale, num_splits, workspace,
                               static_cast<size_t>(workspace_bytes)), "decode");
}

int32_t hsf_attn_prefill(const HsfKvCache* c, const HsfAttnBatch* b, const float* q, int64_t q_row_stride,
                         float* out, int64_t out_row_stride, float* lse, int32_t n_heads, float scale) {
    if (!c || !b) return -1;
    if (!da_has_device()) return 0;
    return da_status(da_prefill(*c, *b, q, q_row_stride, out, out_row_stride, lse, n_heads, scale, da_mma_ok()), "prefill");
}

int32_t hsf_sample(const float* logits, int64_t row_stride, int32_t n_rows, int32_t vocab, const HsfSampleParams* p,
                   const int32_t* hist, int32_t hist_stride, const int32_t* hist_len,
                   const int32_t* stream, const int32_t* step,
                   int32_t* tokens_out, float* logprob_out, float* logprob_sampled_out, int32_t* kept_out,
                   int32_t block_threads) {
    if (!p) return -1;
    if (!da_has_device()) return 0;
    return da_status(da_sample(logits, row_stride, n_rows, vocab, *p, hist, hist_stride, hist_len, stream, step, tokens_out,
                               logprob_out, logprob_sampled_out, kept_out, block_threads), "sample");
}

int32_t hsf_token_logprobs(const float* logits, int64_t row_stride, int32_t n_rows, int32_t vocab,
                           const int32_t* tokens, float temperature, float* out) {
    if (!da_has_device()) return 0;
    return da_status(da_token_logprobs(logits, row_stride, n_rows, vocab, tokens, temperature, out), "token_logprobs");
}

int32_t hsf_decode_selftest(uint64_t seed, float* errs_out) {
    if (!errs_out) return -1;
    if (!da_has_device()) return 0;
    return da_selftest_body(seed, errs_out, da_mma_ok(), 1024, 20000) ? 1 : -1;
}

int32_t hsf_decode_bench(int32_t n_seqs, int32_t ctx_len, int32_t n_heads, int32_t n_kv_heads, int32_t head_dim,
                         int32_t prefill_len, int32_t vocab, int32_t iters, float* ms_out) {
    if (!ms_out || n_seqs <= 0 || ctx_len <= 0 || n_heads <= 0 || n_kv_heads <= 0 || n_heads % n_kv_heads || !da_hd_ok(head_dim) ||
        prefill_len < 0 || vocab <= 0 || iters <= 0)
        return -1;
    for (int i = 0; i < 8; ++i) ms_out[i] = -1.0f;
    if (!da_has_device()) return 0;
    using namespace da_ref;
    Rng rng(4242);
    const int ps = 16, hd = head_dim, nh = n_heads, kvh = n_kv_heads;
    const int max_len = ctx_len + std::max(prefill_len, 1);
    const int ppseq = (max_len + ps - 1) / ps;
    const size_t num_pages = static_cast<size_t>(n_seqs) * ppseq;
    const size_t pool = num_pages * kvh * ps * hd;
    std::vector<int> bt(num_pages);
    for (size_t i = 0; i < num_pages; ++i) bt[i] = static_cast<int>(i);
    std::vector<uint16_t> init(pool);
    for (auto& x : init) x = f2bf(rng.normal());
    DaDevBuf bK, bV, bBT, bInv, bLen, bLenP, bCuP, bQ, bK1, bV1, bO, bWs, bQp, bOp, bLg, bH, bHl, bT, bLp, bLps;
    void* dK = bK.up(init);
    void* dV = bV.up(init);
    const int* dBT = bBT.up(bt);
    std::vector<float> invf(hd / 2);
    for (int i = 0; i < hd / 2; ++i) invf[i] = 1.0f / std::pow(1000000.0f, static_cast<float>(2 * i) / hd);
    const float* dInv = bInv.up(invf);
    std::vector<int> lens(n_seqs, ctx_len), lensp(n_seqs, ctx_len + prefill_len), cup(n_seqs + 1);
    for (int s = 0; s <= n_seqs; ++s) cup[s] = s * prefill_len;
    const int* dLen = bLen.up(lens);
    const int* dLenP = bLenP.up(lensp);
    const int* dCuP = bCuP.up(cup);
    auto rnd = [&](size_t n) { std::vector<float> v(n); for (auto& x : v) x = rng.normal(); return v; };
    const size_t qrow = static_cast<size_t>(nh) * hd, krow = static_cast<size_t>(kvh) * hd;
    float* dQ = bQ.up(rnd(n_seqs * qrow));
    const float* dK1 = bK1.up(rnd(n_seqs * krow));
    const float* dV1 = bV1.up(rnd(n_seqs * krow));
    float* dO = bO.alloc<float>(n_seqs * qrow);
    if (!dK || !dV || !dBT || !dInv || !dLen || !dLenP || !dCuP || !dQ || !dK1 || !dV1 || !dO) return -1;
    HsfKvCache c{};
    c.k = dK; c.v = dV; c.block_table = dBT; c.bt_stride = ppseq; c.page_size = ps; c.n_kv_heads = kvh; c.head_dim = hd; c.dtype = HSF_KV_BF16;
    HsfAttnBatch bdec{n_seqs, n_seqs, 1, 0, dLen, nullptr};
    const float scale = 1.0f / std::sqrt(static_cast<float>(hd));
    const int S = da_pick_splits(n_seqs, nh, kvh, ctx_len, da_num_sms());
    const size_t wsb = da_attn_ws_bytes(n_seqs, nh, hd, S);
    void* ws = wsb ? bWs.alloc<char>(wsb) : nullptr;
    if (wsb && !ws) return -1;

    cudaEvent_t e0, e1;
    cudaEventCreate(&e0);
    cudaEventCreate(&e1);
    auto time_it = [&](auto&& fn) -> float {
        fn();  // warm-up
        cudaEventRecord(e0, DA_STREAM);
        for (int it = 0; it < iters; ++it) fn();
        cudaEventRecord(e1, DA_STREAM);
        cudaEventSynchronize(e1);
        float ms = 0.0f;
        cudaEventElapsedTime(&ms, e0, e1);
        return ms / iters;
    };
    ms_out[0] = time_it([&] { da_kv_append(c, bdec, dK1, krow, dV1, krow, nullptr, 1e-6f, dInv); });
    ms_out[1] = time_it([&] { da_decode(c, bdec, dQ, qrow, dO, qrow, nullptr, nh, scale, S, ws, wsb); });
    ms_out[2] = time_it([&] { da_decode(c, bdec, dQ, qrow, dO, qrow, nullptr, nh, scale, 1, nullptr, 0); });
    ms_out[3] = time_it([&] { da_rope_norm(dQ, qrow, bdec, nh, hd, nullptr, 1e-6f, dInv); });
    if (prefill_len > 0) {
        const size_t NQ = static_cast<size_t>(n_seqs) * prefill_len;
        const float* dQp = bQp.up(rnd(NQ * qrow));
        float* dOp = bOp.alloc<float>(NQ * qrow);
        if (dQp && dOp) {
            HsfAttnBatch bpre{n_seqs, static_cast<int>(NQ), prefill_len, 0, dLenP, dCuP};
            ms_out[4] = time_it([&] { da_prefill(c, bpre, dQp, qrow, dOp, qrow, nullptr, nh, scale, da_mma_ok()); });
        }
    }
    {
        std::vector<float> lg = rnd(static_cast<size_t>(n_seqs) * vocab);
        for (auto& x : lg) x *= 3.0f;
        const int HS = 256;
        std::vector<int> hist(static_cast<size_t>(n_seqs) * HS), hl(n_seqs, HS);
        for (auto& x : hist) x = static_cast<int>(rng.u32() % vocab);
        const float* dl = bLg.up(lg);
        const int* dh = bH.up(hist);
        const int* dhl = bHl.up(hl);
        int* dt = bT.alloc<int>(n_seqs);
        float* dlp = bLp.alloc<float>(n_seqs);
        float* dlps = bLps.alloc<float>(n_seqs);
        if (dl && dh && dhl && dt && dlp && dlps) {
            HsfSampleParams p{};
            p.temperature = 0.7f; p.top_k = 40; p.top_p = 0.95f; p.min_p = 0.05f; p.repetition_penalty = 1.05f; p.seed = 1;
            const bool pen_ok = vocab <= DA_SAMPLE_MAX_BITMAP_V;
            ms_out[5] = time_it([&] { da_sample(dl, vocab, n_seqs, vocab, p, pen_ok ? dh : nullptr, HS, pen_ok ? dhl : nullptr, nullptr, nullptr, dt, dlp, dlps, nullptr, 0); });
            HsfSampleParams g{};
            g.temperature = 0.0f; g.top_p = 1.0f; g.repetition_penalty = 1.0f;
            ms_out[6] = time_it([&] { da_sample(dl, vocab, n_seqs, vocab, g, nullptr, 0, nullptr, nullptr, nullptr, dt, dlp, nullptr, nullptr, 0); });
            ms_out[7] = time_it([&] { da_token_logprobs(dl, vocab, n_seqs, vocab, dt, 0.7f, dlp); });
        }
    }
    cudaEventDestroy(e0);
    cudaEventDestroy(e1);
    return da_sync() ? 1 : -1;
}

}  // extern "C"
