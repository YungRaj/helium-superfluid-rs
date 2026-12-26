// Helium Qwen3-MoE GPU training-runtime translation unit: device selection, peer copies, the small
// kernels of helium_moe_ops.cuh, the tensor-core flash attention (helium_attn_mma.cuh) with per-device
// shared-memory attributes, and the lm_head GEMMs through cuBLAS (one handle per device). C ABI:
// helium_moe_ops_api.h. Compiled by build.rs when the `cuda` feature is on (same arch flags as the
// other CUDA translation units).
#include "helium_gpu_compat.h"
#if !defined(__HIP_PLATFORM_AMD__) && !defined(HELIUM_USE_ROCM)
#include <cublas_v2.h>
#endif
#include <algorithm>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <cstdlib>
#include <initializer_list>
#include <vector>

#include "helium_qlora_api.h"
#include "helium_qlora_ref.h"
#include "helium_moe_ops_api.h"
#include "helium_stream.h"

// Every launch / cuBLAS call / async memcpy of this TU goes to the calling thread's current stream.
#define QL_STREAM static_cast<cudaStream_t>(hsf_get_stream())
#define HSF_ATTN_STREAM static_cast<cudaStream_t>(hsf_get_stream())

namespace {
#include "helium_attn_mma.cuh"
#include "helium_qlora.cuh"

constexpr int MO_MAX_DEV = 64;
constexpr size_t MO_BLAS_WS = 32u << 20;

int mo_cur_dev() {
    int d = -1;
    return cudaGetDevice(&d) == cudaSuccess ? d : -1;
}

// Compute capability major per device (cached; -1 = unknown).
int mo_cc_major(int dev) {
    static int cc[MO_MAX_DEV];
    static bool init = false;
    if (!init) { for (int& c : cc) c = -1; init = true; }
    if (dev < 0 || dev >= MO_MAX_DEV) return 0;
    if (cc[dev] < 0) {
        int major = 0;
        cc[dev] = cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess ? major : 0;
    }
    return cc[dev];
}
bool mo_tc_ok() { return mo_cc_major(mo_cur_dev()) >= 8; }

// cuBLAS handle of the current device (lazily created; nullptr if unavailable -> SIMT fallback).
cublasHandle_t mo_blas() {
    static cublasHandle_t h[MO_MAX_DEV];
    static bool failed[MO_MAX_DEV];
    const int d = mo_cur_dev();
    if (d < 0 || d >= MO_MAX_DEV || failed[d]) return nullptr;
    if (!h[d]) {
        if (cublasCreate(&h[d]) != 0) { failed[d] = true; h[d] = nullptr; return nullptr; }
        // fixed workspace so cuBLAS never allocates inside a step / graph capture
        void* ws = nullptr;
        if (cudaMalloc(&ws, MO_BLAS_WS) == cudaSuccess) cublasSetWorkspace(h[d], ws, MO_BLAS_WS);
    }
    cublasSetStream(h[d], QL_STREAM);
    return h[d];
}

// lm_head GEMM dispatch used by helium_moe_ops.cuh (defined below, after the include).
bool mo_lm_logits_dev(const float* hn, const uint16_t* w, float* logits, uint16_t* scratch, int C, int H, int V);
bool mo_lm_dx_dev(const float* dl, const uint16_t* w, float* dhn, uint16_t* scratch, int C, int H, int V, int acc);
#define MO_LM_LOGITS(hn, w, logits, scratch, C, H, V) mo_lm_logits_dev(hn, w, logits, scratch, C, H, V)
#define MO_LM_DX(dl, w, dhn, scratch, C, H, V, acc) mo_lm_dx_dev(dl, w, dhn, scratch, C, H, V, acc)
#include "helium_moe_ops.cuh"

// cuBLAS lm_head paths (row-major problems mapped onto column-major GEMMs).
bool mo_lm_logits_dev(const float* hn, const uint16_t* w, float* logits, uint16_t* scratch, int C, int H, int V) {
    if (C <= QL_GEMV_MAX_M && H % 256 == 0) {
        // decode: weight-bandwidth-bound warp-per-vocab-row GEMV (fp32 activations); cuBLAS picks a slow
        // kernel for N <= 8 (~3.4 ms vs ~0.8 ms for Qwen3's 151936 x 2048 head on an L40S).
        QL_LAUNCH(moe_router_small_kernel, dim3(static_cast<unsigned>((V + 7) / 8)), 256, 0, hn, w, logits, C, V, H);
        return true;
    }
    cublasHandle_t h = mo_blas();
    if (h && scratch && mo_tc_ok()) {
        mo_f32_to_bf16(hn, scratch, static_cast<long long>(C) * H);
        const float one = 1.0f, zero = 0.0f;
        // col-major logits^T [V, C] = W^T(op T of col-major [H, V]) * hn^T [H, C]
        if (cublasGemmEx(h, CUBLAS_OP_T, CUBLAS_OP_N, V, C, H, &one, w, CUDA_R_16BF, H, scratch, CUDA_R_16BF, H, &zero, logits,
                         CUDA_R_32F, V, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT) == 0)
            return true;
    }
    mo_lm_logits_simt(hn, w, logits, C, H, V);
    return true;
}
bool mo_lm_dx_dev(const float* dl, const uint16_t* w, float* dhn, uint16_t* scratch, int C, int H, int V, int acc) {
    cublasHandle_t h = mo_blas();
    if (h && scratch && mo_tc_ok()) {
        mo_f32_to_bf16(dl, scratch, static_cast<long long>(C) * V);
        const float one = 1.0f, beta = acc ? 1.0f : 0.0f;
        // col-major dhn^T [H, C] = W (col-major [H, V]) * dlogits^T [V, C]
        if (cublasGemmEx(h, CUBLAS_OP_N, CUBLAS_OP_N, H, C, V, &one, w, CUDA_R_16BF, H, scratch, CUDA_R_16BF, V, &beta, dhn,
                         CUDA_R_32F, H, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT) == 0)
            return true;
    }
    mo_lm_dx_simt(dl, w, dhn, C, H, V, acc);
    return true;
}


// The attention launchers set the >48 KB dynamic shared-memory attribute once per process; the
// attribute is per device, so set it for every device we launch on.
void mo_attn_attrs() {
    static bool done[MO_MAX_DEV];
    const int d = mo_cur_dev();
    if (d < 0 || d >= MO_MAX_DEV || done[d]) return;
    done[d] = true;
    cudaFuncSetAttribute(attn_fwd_mma_kernel<64>, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(attn_mma_fwd_smem<64>()));
    cudaFuncSetAttribute(attn_bwd_dq_mma_kernel<64>, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(attn_mma_bwd_smem<64>()));
    cudaFuncSetAttribute(attn_bwd_dkv_mma_kernel<64>, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(attn_mma_bwd_smem<64>()));
    cudaFuncSetAttribute(attn_fwd_mma_kernel<128>, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(attn_mma_fwd_smem<128>()));
    cudaFuncSetAttribute(attn_bwd_dq_mma_kernel<128>, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(attn_mma_bwd_smem<128>()));
    cudaFuncSetAttribute(attn_bwd_dkv_mma_kernel<128>, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(attn_mma_bwd_smem<128>()));
}

int32_t mo_status() { return cudaGetLastError() == cudaSuccess ? 1 : -1; }

// Enable direct peer access once per ordered pair when the hardware supports it.
void mo_enable_peer(int dst_dev, int src_dev) {
    static signed char peer_state[MO_MAX_DEV][MO_MAX_DEV];  // 0 unknown, 1 enabled, -1 unavailable
    if (peer_state[dst_dev][src_dev] != 0) return;
    int can = 0;
    cudaDeviceCanAccessPeer(&can, dst_dev, src_dev);
    peer_state[dst_dev][src_dev] = -1;
    if (!can) return;
    const int prev = mo_cur_dev();
    cudaSetDevice(dst_dev);
    const cudaError_t e = cudaDeviceEnablePeerAccess(src_dev, 0);
    if (e == cudaSuccess || e == cudaErrorPeerAccessAlreadyEnabled) peer_state[dst_dev][src_dev] = 1;
    cudaGetLastError();  // clear a sticky "already enabled"
    if (prev >= 0) cudaSetDevice(prev);
}
bool mo_has_device() { int n = 0; return cudaGetDeviceCount(&n) == cudaSuccess && n > 0; }
}  // namespace

extern "C" {

int32_t hsf_mo_device_count(void) {
    int n = 0;
    return cudaGetDeviceCount(&n) == cudaSuccess ? n : 0;
}

int32_t hsf_mo_set_device(int32_t dev) {
    if (dev < 0 || dev >= hsf_mo_device_count()) return -1;
    return cudaSetDevice(dev) == cudaSuccess ? 1 : -1;
}

int32_t hsf_mo_get_device(void) { return mo_cur_dev(); }

int32_t hsf_mo_device_info(int32_t dev, int32_t* cc_major, int32_t* cc_minor, uint64_t* free_bytes, uint64_t* total_bytes) {
    if (dev < 0 || dev >= hsf_mo_device_count()) return -1;
    int maj = 0, mnr = 0;
    cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev);
    cudaDeviceGetAttribute(&mnr, cudaDevAttrComputeCapabilityMinor, dev);
    if (cc_major) *cc_major = maj;
    if (cc_minor) *cc_minor = mnr;
    const int prev = mo_cur_dev();
    size_t fr = 0, tot = 0;
    if (cudaSetDevice(dev) != cudaSuccess) return -1;
    const bool ok = cudaMemGetInfo(&fr, &tot) == cudaSuccess;
    if (prev >= 0) cudaSetDevice(prev);
    if (free_bytes) *free_bytes = fr;
    if (total_bytes) *total_bytes = tot;
    return ok ? 1 : -1;
}

int32_t hsf_mo_copy_d2d(void* dst, const void* src, uint64_t bytes) {
    if (!bytes) return 1;
    if (!dst || !src) return -1;
    return cudaMemcpyAsync(dst, src, static_cast<size_t>(bytes), cudaMemcpyDeviceToDevice, QL_STREAM) == cudaSuccess ? 1 : -1;
}

int32_t hsf_mo_copy_peer(void* dst, int32_t dst_dev, const void* src, int32_t src_dev, uint64_t bytes) {
    if (!bytes) return 1;
    if (!dst || !src || dst_dev < 0 || src_dev < 0 || dst_dev >= MO_MAX_DEV || src_dev >= MO_MAX_DEV) return -1;
    // synchronous hand-off, ordered after all work queued on the source device's stream
    cudaStream_t ss = static_cast<cudaStream_t>(hsf_device_stream(src_dev));
    if (dst_dev != src_dev) cudaStreamSynchronize(static_cast<cudaStream_t>(hsf_device_stream(dst_dev)));  // no WAR on dst
    if (dst_dev == src_dev) {
        const int prev = mo_cur_dev();
        cudaSetDevice(dst_dev);
        const bool ok = cudaMemcpyAsync(dst, src, static_cast<size_t>(bytes), cudaMemcpyDeviceToDevice, ss) == cudaSuccess &&
                        cudaStreamSynchronize(ss) == cudaSuccess;
        if (prev >= 0) cudaSetDevice(prev);
        return ok ? 1 : -1;
    }
    mo_enable_peer(dst_dev, src_dev);
    if (cudaMemcpyPeerAsync(dst, dst_dev, src, src_dev, static_cast<size_t>(bytes), ss) != cudaSuccess) return -1;
    return cudaStreamSynchronize(ss) == cudaSuccess ? 1 : -1;
}

int32_t hsf_mo_copy_peer_async(void* dst, int32_t dst_dev, const void* src, int32_t src_dev, uint64_t bytes) {
    if (!bytes) return 1;
    if (!dst || !src || dst_dev < 0 || src_dev < 0 || dst_dev >= MO_MAX_DEV || src_dev >= MO_MAX_DEV) return -1;
    if (dst_dev == src_dev)
        return cudaMemcpyAsync(dst, src, static_cast<size_t>(bytes), cudaMemcpyDeviceToDevice, QL_STREAM) == cudaSuccess ? 1 : -1;
    mo_enable_peer(dst_dev, src_dev);
    return cudaMemcpyPeerAsync(dst, dst_dev, src, src_dev, static_cast<size_t>(bytes), QL_STREAM) == cudaSuccess ? 1 : -1;
}

int32_t hsf_mo_embed(const uint16_t* table, const int32_t* tokens, float* x, int32_t n, int32_t hidden, int32_t vocab) {
    if (n < 0 || hidden <= 0 || vocab <= 0 || !table || !tokens || !x) return -1;
    if (!mo_has_device()) return 0;
    mo_embed(table, tokens, x, n, hidden, vocab);
    return mo_status();
}

int32_t hsf_mo_rmsnorm_fwd(const float* x, const float* w, float* y, int32_t rows, int32_t dim, float eps) {
    if (rows < 0 || dim <= 0 || !x || !w || !y) return -1;
    if (!mo_has_device()) return 0;
    mo_rmsnorm_fwd(x, w, y, rows, dim, eps);
    return mo_status();
}

int32_t hsf_mo_rmsnorm_bwd(const float* x, const float* w, const float* dy, float* dx, int32_t rows, int32_t dim, float eps, int32_t accumulate) {
    if (rows < 0 || dim <= 0 || !x || !w || !dy || !dx) return -1;
    if (!mo_has_device()) return 0;
    mo_rmsnorm_bwd(x, w, dy, dx, rows, dim, eps, accumulate);
    return mo_status();
}

int32_t hsf_mo_headnorm_rope_fwd(const float* raw, const float* w, const float* cos_t, const float* sin_t, float* out,
                                 int32_t tokens, int32_t heads, int32_t head_dim, int32_t seq, float eps) {
    if (tokens < 0 || heads <= 0 || head_dim <= 0 || head_dim % 2 || head_dim > 2 * 32 * MO_HN_MAXP || seq <= 0 || !raw || !out) return -1;
    if ((cos_t == nullptr) != (sin_t == nullptr)) return -1;
    if (!mo_has_device()) return 0;
    mo_headnorm_rope_fwd(raw, w, cos_t, sin_t, out, tokens, heads, head_dim, seq, eps);
    return mo_status();
}

int32_t hsf_mo_headnorm_rope_bwd(const float* raw, const float* w, const float* cos_t, const float* sin_t, const float* dout, float* draw,
                                 int32_t tokens, int32_t heads, int32_t head_dim, int32_t seq, float eps) {
    if (tokens < 0 || heads <= 0 || head_dim <= 0 || head_dim % 2 || head_dim > 2 * 32 * MO_HN_MAXP || seq <= 0 || !raw || !dout || !draw) return -1;
    if ((cos_t == nullptr) != (sin_t == nullptr)) return -1;
    if (!mo_has_device()) return 0;
    mo_headnorm_rope_bwd(raw, w, cos_t, sin_t, dout, draw, tokens, heads, head_dim, seq, eps);
    return mo_status();
}

int32_t hsf_mo_add_bias(float* y, const float* b, int32_t rows, int32_t dim) {
    if (rows < 0 || dim <= 0 || !y || !b) return -1;
    if (!mo_has_device()) return 0;
    mo_add_bias(y, b, rows, dim);
    return mo_status();
}

int32_t hsf_mo_swiglu_fwd(const float* g, const float* u, float* act, int64_t n) {
    if (n < 0 || !g || !u || !act) return -1;
    if (!mo_has_device()) return 0;
    mo_swiglu_fwd(g, u, act, n);
    return mo_status();
}

int32_t hsf_mo_swiglu_bwd(const float* dact, const float* g, const float* u, float* dg, float* du, int64_t n) {
    if (n < 0 || !dact || !g || !u || !dg || !du) return -1;
    if (!mo_has_device()) return 0;
    mo_swiglu_bwd(dact, g, u, dg, du, n);
    return mo_status();
}

int32_t hsf_mo_attn_fwd(const float* q, const float* k, const float* v, float* out, float* lse,
                        int32_t batch, int32_t seq, int32_t n_heads, int32_t n_kv_heads, int32_t head_dim, float scale,
                        const int32_t* doc_ids) {
    if (batch <= 0 || seq <= 0 || n_heads <= 0 || n_kv_heads <= 0 || n_heads % n_kv_heads || !q || !k || !v || !out || !lse) return -1;
    if (head_dim != 64 && head_dim != 128) return 0;
    if (!mo_has_device() || !mo_tc_ok()) return 0;
    mo_attn_attrs();
    launch_attn_fwd_mma(q, k, v, out, lse, batch, seq, n_heads, n_kv_heads, head_dim, scale, doc_ids);
    return mo_status();
}

int32_t hsf_mo_attn_bwd(const float* q, const float* k, const float* v, const float* out, const float* lse, const float* dout,
                        float* dq, float* dk, float* dv, float* dbuf,
                        int32_t batch, int32_t seq, int32_t n_heads, int32_t n_kv_heads, int32_t head_dim, float scale,
                        const int32_t* doc_ids) {
    if (batch <= 0 || seq <= 0 || n_heads <= 0 || n_kv_heads <= 0 || n_heads % n_kv_heads) return -1;
    if (!q || !k || !v || !out || !lse || !dout || !dq || !dk || !dv || !dbuf) return -1;
    if (head_dim != 64 && head_dim != 128) return 0;
    if (!mo_has_device() || !mo_tc_ok()) return 0;
    mo_attn_attrs();
    launch_attn_bwd_mma(q, k, v, out, lse, dout, dq, dk, dv, dbuf, batch, seq, n_heads, n_kv_heads, head_dim, scale, doc_ids);
    return mo_status();
}

int32_t hsf_mo_lm_logits(const float* hn, const uint16_t* w, float* logits, uint16_t* scratch, int32_t rows, int32_t hidden, int32_t vocab) {
    if (rows < 0 || hidden <= 0 || vocab <= 0 || !hn || !w || !logits) return -1;
    if (!mo_has_device()) return 0;
    if (rows == 0) return 1;
    mo_lm_logits_dev(hn, w, logits, scratch, rows, hidden, vocab);
    return mo_status();
}

int32_t hsf_mo_lm_dx(const float* dlogits, const uint16_t* w, float* dhn, uint16_t* scratch, int32_t rows, int32_t hidden, int32_t vocab,
                     int32_t accumulate) {
    if (rows < 0 || hidden <= 0 || vocab <= 0 || !dlogits || !w || !dhn) return -1;
    if (!mo_has_device()) return 0;
    if (rows == 0) return 1;
    mo_lm_dx_dev(dlogits, w, dhn, scratch, rows, hidden, vocab, accumulate);
    return mo_status();
}

int32_t hsf_mo_ce_rows(float* logits, const int32_t* targets, const float* weights, float* lse, float* logp,
                       int32_t rows, int32_t vocab, int32_t write_grad) {
    if (rows < 0 || vocab <= 0 || !logits || !targets) return -1;
    if (!mo_has_device()) return 0;
    mo_ce_rows(logits, targets, weights, lse, logp, rows, vocab, write_grad);
    return mo_status();
}

int32_t hsf_mo_sumsq(const float* x, int64_t n, double* dev_scratch, double* host_out) {
    if (n < 0 || !dev_scratch || !host_out || (n > 0 && !x)) return -1;
    if (!mo_has_device()) return 0;
    if (n == 0) { *host_out = 0.0; return 1; }
    mo_sumsq(x, n, dev_scratch);
    if (cudaMemcpyAsync(host_out, dev_scratch + MO_SUMSQ_BLOCKS, sizeof(double), cudaMemcpyDeviceToHost, QL_STREAM) != cudaSuccess) return -1;
    return cudaStreamSynchronize(QL_STREAM) == cudaSuccess ? mo_status() : -1;
}

int32_t hsf_mo_adamw(float* p, const float* grad, float* m, float* v, int64_t n, float lr, float beta1, float beta2, float eps,
                     float weight_decay, float bc1, float bc2, float gscale) {
    if (n < 0 || (n > 0 && (!p || !grad || !m || !v))) return -1;
    if (!mo_has_device()) return 0;
    mo_adamw(p, grad, m, v, n, lr, beta1, beta2, eps, weight_decay, bc1, bc2, gscale);
    return mo_status();
}

int32_t hsf_mo_selftest(uint64_t seed, float* errs_out) {
    if (!errs_out) return -1;
    if (!mo_has_device()) return 0;
    return mo_selftest_body(seed, errs_out) && ql_sync() ? 1 : -1;
}

}  // extern "C"

// ---- expert LoRA on the MoE path
extern "C" {
uint64_t hsf_mo_moe_lora_ws_bytes(const HsfMoeWeights* w, int32_t rank, int32_t tokens) {
    if (!w || !ql_moe_valid(*w) || rank <= 0 || tokens < 0) return 0;
    return static_cast<uint64_t>(mo_moe_lora_ws_layout(tokens, w->top_k, w->inter, rank, nullptr, nullptr));
}

int32_t hsf_mo_moe_lora_forward(const HsfMoeWeights* w, const HsfMoeWorkspace* ws, const HsfMoeLora* l, void* lora_ws,
                                const float* x, float* y, int32_t tokens, int32_t accumulate) {
    if (!w || !ws || !l || !lora_ws || !ql_moe_valid(*w) || tokens < 0 || l->rank <= 0) return -1;
    for (int j = 0; j < 3; ++j) if (!l->a[j] || !l->b[j]) return -1;
    if (!mo_has_device() || !mo_tc_ok()) return 0;
    MoLoraWs lw{};
    mo_moe_lora_ws_layout(tokens, w->top_k, w->inter, l->rank, static_cast<char*>(lora_ws), &lw);
    mo_moe_lora_forward(*w, *ws, *l, lw, x, y, tokens, accumulate);
    return mo_status();
}

int32_t hsf_mo_moe_lora_backward(const HsfMoeWeights* w, const HsfMoeWorkspace* ws, const HsfMoeLora* l, void* lora_ws,
                                 const float* x, const float* dy, float* dx, int32_t tokens, int32_t accumulate) {
    if (!w || !ws || !l || !lora_ws || !ql_moe_valid(*w) || tokens < 0 || l->rank <= 0) return -1;
    for (int j = 0; j < 3; ++j) if (!l->a[j] || !l->b[j]) return -1;
    if (!mo_has_device() || !mo_tc_ok()) return 0;
    MoLoraWs lw{};
    mo_moe_lora_ws_layout(tokens, w->top_k, w->inter, l->rank, static_cast<char*>(lora_ws), &lw);
    mo_moe_lora_backward(*w, *ws, *l, lw, x, dy, dx, tokens, accumulate);
    return mo_status();
}

int32_t hsf_mo_moe_lora_selftest(uint64_t seed, float* errs_out) {
    if (!errs_out) return -1;
    if (!mo_has_device() || !mo_tc_ok()) return 0;
    return mo_moe_lora_selftest_body(seed, errs_out) && ql_sync() ? 1 : -1;
}
}  // extern "C"

// ============================================================ stream infrastructure (helium_stream.h) ====
namespace {
thread_local cudaStream_t g_cur_stream = nullptr;

bool mo_streams_enabled() {
    static int on = -1;
    if (on < 0) {
        const char* e = std::getenv("HSF_STREAMS");
        on = (e && e[0] == '0') ? 0 : 1;
    }
    return on == 1;
}

// Per-device pinned bounce buffer for device-to-host reads (grow-only).
struct MoPinned { void* p = nullptr; size_t cap = 0; };
MoPinned g_pinned[MO_MAX_DEV];
cudaStream_t g_dev_streams[MO_MAX_DEV];

int mo_stream_device(void* s) {
    if (!s) return -1;
    for (int d = 0; d < MO_MAX_DEV; ++d) {
        if (g_dev_streams[d] == static_cast<cudaStream_t>(s)) return d;
    }
    return -1;
}
}  // namespace

extern "C" {

void* hsf_get_stream(void) { return g_cur_stream; }
void hsf_set_stream(void* stream) { g_cur_stream = static_cast<cudaStream_t>(stream); }

void* hsf_device_stream(int32_t dev) {
    if (!mo_streams_enabled() || dev < 0 || dev >= MO_MAX_DEV) return nullptr;
    if (!g_dev_streams[dev]) {
        const int prev = mo_cur_dev();
        if (cudaSetDevice(dev) != cudaSuccess) return nullptr;
        if (cudaStreamCreateWithFlags(&g_dev_streams[dev], cudaStreamNonBlocking) != cudaSuccess) g_dev_streams[dev] = nullptr;
        if (prev >= 0) cudaSetDevice(prev);
    }
    return g_dev_streams[dev];
}

int32_t hsf_stream_sync(void* stream) {
    if (!mo_has_device()) return 0;
    return cudaStreamSynchronize(static_cast<cudaStream_t>(stream)) == cudaSuccess ? 1 : -1;
}

int32_t hsf_stream_wait(void* waiter, void* signaler) {
    if (!mo_has_device()) return 0;
    if (waiter == signaler) return 1;
    const int prev = mo_cur_dev();
    const int sig_dev = mo_stream_device(signaler);
    const int wait_dev = mo_stream_device(waiter);
    if (sig_dev >= 0 && sig_dev != prev) {
        if (cudaSetDevice(sig_dev) != cudaSuccess) return -1;
    }
    cudaEvent_t ev;
    if (cudaEventCreateWithFlags(&ev, cudaEventDisableTiming) != cudaSuccess) {
        if (prev >= 0) cudaSetDevice(prev);
        return -1;
    }
    bool ok = cudaEventRecord(ev, static_cast<cudaStream_t>(signaler)) == cudaSuccess;
    if (ok && wait_dev >= 0 && wait_dev != (sig_dev >= 0 ? sig_dev : prev)) {
        ok = cudaSetDevice(wait_dev) == cudaSuccess;
    }
    if (ok) {
        ok = cudaStreamWaitEvent(static_cast<cudaStream_t>(waiter), ev, 0) == cudaSuccess;
    }
    cudaEventDestroy(ev);  // released once the wait is satisfied
    if (prev >= 0) cudaSetDevice(prev);
    return ok ? 1 : -1;
}

int32_t hsf_mo_h2d_async(void* dst, const void* src, uint64_t bytes) {
    if (!bytes) return 1;
    if (!dst || !src) return -1;
    return cudaMemcpyAsync(dst, src, static_cast<size_t>(bytes), cudaMemcpyHostToDevice, QL_STREAM) == cudaSuccess ? 1 : -1;
}

int32_t hsf_mo_d2h(void* dst, const void* src, uint64_t bytes) {
    if (!bytes) return 1;
    if (!dst || !src) return -1;
    const int d = mo_cur_dev();
    cudaStream_t s = QL_STREAM;
    if (d < 0 || d >= MO_MAX_DEV) return -1;
    MoPinned& pb = g_pinned[d];
    const size_t chunk = 64u << 20;
    const size_t need = std::min(static_cast<size_t>(bytes), chunk);
    if (pb.cap < need) {
        if (pb.p) cudaFreeHost(pb.p);
        pb.p = nullptr;
        pb.cap = 0;
        if (cudaHostAlloc(&pb.p, need, cudaHostAllocDefault) == cudaSuccess) pb.cap = need;
    }
    if (!pb.p) {  // no pinned memory: plain (stream-ordered) copy
        return cudaMemcpyAsync(dst, src, static_cast<size_t>(bytes), cudaMemcpyDeviceToHost, s) == cudaSuccess &&
                       cudaStreamSynchronize(s) == cudaSuccess ? 1 : -1;
    }
    size_t off = 0;
    while (off < bytes) {
        const size_t n = std::min(pb.cap, static_cast<size_t>(bytes) - off);
        if (cudaMemcpyAsync(pb.p, static_cast<const char*>(src) + off, n, cudaMemcpyDeviceToHost, s) != cudaSuccess) return -1;
        if (cudaStreamSynchronize(s) != cudaSuccess) return -1;
        std::memcpy(static_cast<char*>(dst) + off, pb.p, n);
        off += n;
    }
    return 1;
}

int32_t hsf_mo_memset_async(void* dst, int32_t value, uint64_t bytes) {
    if (!bytes) return 1;
    if (!dst) return -1;
    return cudaMemsetAsync(dst, value, static_cast<size_t>(bytes), QL_STREAM) == cudaSuccess ? 1 : -1;
}

}  // extern "C"
