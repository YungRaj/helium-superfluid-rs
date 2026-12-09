// GPU-resident Transformer training engine (zero per-op host<->device copies).
// Included at the bottom of helium_cuda.cu.

#include <vector>
#include <cstdlib>

namespace {

// Opt-in per-phase GPU timing for the CUDA trainer (set HSF_CUDA_PROFILE=1). Uses CUDA events, so
// it measures device time per phase; prints averages every 50 micro-steps (first 5 reports only). Use it to find the hot
// spot (GEMMs vs attention vs cross-entropy) before optimizing kernels.
struct TrainerProfiler {
    bool enabled = false;
    bool active = false;   // true only inside forward_backward (not eval)
    int calls = 0;
    // phase events: 0 start, 1 after forward, 2 after cross-entropy, 3 after backward
    cudaEvent_t ph[4];
    std::vector<cudaEvent_t> attn_f0, attn_f1, attn_b0, attn_b1;
    double acc_fwd = 0, acc_ce = 0, acc_bwd = 0, acc_attn_f = 0, acc_attn_b = 0;

    void init(int n_layers) {
        enabled = std::getenv("HSF_CUDA_PROFILE") != nullptr;
        if (!enabled) return;
        for (auto& e : ph) cudaEventCreate(&e);
        for (auto* v : {&attn_f0, &attn_f1, &attn_b0, &attn_b1}) {
            v->resize(n_layers);
            for (auto& e : *v) cudaEventCreate(&e);
        }
    }
    void mark(int i) { if (enabled && active) cudaEventRecord(ph[i]); }
    void mark_attn(std::vector<cudaEvent_t>& v, int l) { if (enabled && active) cudaEventRecord(v[l]); }
    static double ms(cudaEvent_t a, cudaEvent_t b) { float t = 0.0f; cudaEventElapsedTime(&t, a, b); return t; }
    void finish(int n_layers) {
        if (!enabled || !active) return;
        active = false;
        cudaEventSynchronize(ph[3]);
        acc_fwd += ms(ph[0], ph[1]);
        acc_ce += ms(ph[1], ph[2]);
        acc_bwd += ms(ph[2], ph[3]);
        for (int l = 0; l < n_layers; ++l) {
            acc_attn_f += ms(attn_f0[l], attn_f1[l]);
            acc_attn_b += ms(attn_b0[l], attn_b1[l]);
        }
        if (++calls % 50 == 0) {
            double n = 50.0;
            std::printf("[cuda-profile] avg ms/micro-step: forward %.2f (attention %.2f) | cross-entropy %.2f | backward %.2f (attention %.2f) | total %.2f\n",
                acc_fwd / n, acc_attn_f / n, acc_ce / n, acc_bwd / n, acc_attn_b / n, (acc_fwd + acc_ce + acc_bwd) / n);
            std::fflush(stdout);
            acc_fwd = acc_ce = acc_bwd = acc_attn_f = acc_attn_b = 0;
            if (calls >= 250) enabled = false; // 5 reports are enough; stop adding event overhead
        }
    }
};

__global__ void embed_fwd_kernel(const int32_t* tokens, const float* emb, float* out, int rows, int dim) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = rows * dim;
    if (idx >= total) return;
    int r = idx / dim;
    int d = idx % dim;
    int tok = tokens[r];
    out[idx] = (tok >= 0) ? emb[static_cast<size_t>(tok) * dim + d] : 0.0f;
}

__global__ void embed_bwd_kernel(const int32_t* tokens, const float* dx, float* g_emb, int rows, int dim) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = rows * dim;
    if (idx >= total) return;
    int r = idx / dim;
    int d = idx % dim;
    int tok = tokens[r];
    if (tok >= 0) {
        atomicAdd(&g_emb[static_cast<size_t>(tok) * dim + d], dx[idx]);
    }
}

__global__ void add_inplace_kernel(float* dst, const float* src, size_t n) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx < n) dst[idx] += src[idx];
}

__global__ void add_bias_kernel(float* __restrict__ out, const float* __restrict__ bias, int rows, int cols) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = rows * cols;
    if (idx < total) out[idx] += bias[idx % cols];
}

__global__ void bias_bwd_kernel(const float* __restrict__ dout, float* __restrict__ dbias, int rows, int cols) {
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= cols) return;
    float sum = 0.0f;
    for (int r = 0; r < rows; ++r) {
        sum += dout[static_cast<size_t>(r) * cols + c];
    }
    dbias[c] += sum;
}

__global__ void scale_kernel(float* x, float s, size_t n) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx < n) x[idx] *= s;
}

__global__ void sum_sq_kernel(const float* x, size_t n, float* out_sum) {
    __shared__ double sdata[256];
    int tid = threadIdx.x;
    double sum = 0.0;
    for (size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + tid; i < n; i += static_cast<size_t>(gridDim.x) * blockDim.x) {
        double v = static_cast<double>(x[i]);
        sum += v * v;
    }
    sdata[tid] = sum;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (tid < s) sdata[tid] += sdata[tid + s];
        __syncthreads();
    }
    if (tid == 0) atomicAdd(out_sum, static_cast<float>(sdata[0]));
}

inline void dev_sgemm(
    cublasHandle_t cublas,
    bool trans_a, bool trans_b,
    int M, int N, int K,
    float alpha, const float* dA, const float* dB,
    float beta, float* dC
) {
    cublasOperation_t opB = trans_b ? CUBLAS_OP_T : CUBLAS_OP_N;
    cublasOperation_t opA = trans_a ? CUBLAS_OP_T : CUBLAS_OP_N;
    int ldb = trans_b ? K : N;
    int lda = trans_a ? M : K;
    cublasGemmEx(
        cublas, opB, opA,
        N, M, K,
        &alpha,
        dB, CUDA_R_32F, ldb,
        dA, CUDA_R_32F, lda,
        &beta,
        dC, CUDA_R_32F, N,
        CUBLAS_COMPUTE_32F_FAST_16BF,
        CUBLAS_GEMM_DEFAULT_TENSOR_OP
    );
}

struct DeviceLayerActs {
    float* x_in = nullptr;
    float* attn_norm_out = nullptr;
    float* attn_inv_rms = nullptr;
    float* q_raw = nullptr;
    float* k_raw = nullptr;
    float* q_rope = nullptr;
    float* k_rope = nullptr;
    float* v = nullptr;
    float* q_inv_rms = nullptr;
    float* k_inv_rms = nullptr;
    float* attn_out = nullptr;
    float* lse = nullptr;
    float* x_mid = nullptr;
    float* ffn_norm_out = nullptr;
    float* ffn_inv_rms = nullptr;
    float* gate = nullptr;
    float* up = nullptr;
    float* swiglu_out = nullptr;
};

struct CudaTrainerState {
    int vocab_size, dim, hidden_dim, n_layers, n_heads, n_kv_heads, head_dim;
    int q_dim, kv_dim, max_rows;
    float rope_theta, rms_norm_eps;
    bool qk_norm, qkv_bias, tie_word_embeddings;
    cublasHandle_t cublas = nullptr;

    std::vector<float*> d_params;
    std::vector<float*> d_grads;
    std::vector<float*> d_m;
    std::vector<float*> d_v;
    std::vector<size_t> param_sizes;
    // 1 = apply decoupled weight decay, 0 = exempt (RMSNorm gains and biases), matching the host AdamW.
    std::vector<uint8_t> decay;

    std::vector<DeviceLayerActs> acts;
    float* d_x_last = nullptr;
    float* d_final_norm_out = nullptr;
    float* d_final_inv_rms = nullptr;
    float* d_logits = nullptr;
    float* d_dlogits = nullptr;
    float* d_row_losses = nullptr;

    // Backward scratch buffers (reused across layers)
    float* d_dx = nullptr;
    float* d_dx_mid = nullptr;
    float* d_dfinal_norm_out = nullptr;
    float* d_dswiglu = nullptr;
    float* d_dgate = nullptr;
    float* d_dup = nullptr;
    float* d_dffn_norm_out = nullptr;
    float* d_dattn_out = nullptr;
    float* d_dq_rope = nullptr;
    float* d_dk_rope = nullptr;
    float* d_dv = nullptr;
    float* d_dq_raw = nullptr;
    float* d_dk_raw = nullptr;
    float* d_dattn_norm_out = nullptr;
    float* d_attn_D = nullptr; // <o_i, do_i> per (row, head), shared by attention dq/dkv kernels

    int32_t* d_tokens = nullptr;
    int32_t* d_targets = nullptr;
    float* d_norm_acc = nullptr;
    float* h_row_losses = nullptr;
    TrainerProfiler prof;
    // Use the shared-memory tiled attention kernels (head_dim <= 128); HSF_ATTN_NAIVE=1 forces the
    // original warp-per-query kernels for A/B debugging.
    bool tiled_attn = true;
};

static float* dev_alloc(size_t count) {
    float* p = nullptr;
    if (count == 0) count = 1;
    if (cudaMalloc(&p, count * sizeof(float)) != cudaSuccess) return nullptr;
    return p;
}

static void dev_free(void* p) {
    if (p) cudaFree(p);
}

static void trainer_forward_only(CudaTrainerState* st, int batch, int seq_len) {
    int rows = batch * seq_len;
    int dim = st->dim;
    int q_dim = st->q_dim;
    int kv_dim = st->kv_dim;
    int hdim = st->hidden_dim;
    float scale = 1.0f / sqrtf(static_cast<float>(st->head_dim));
    size_t bias_cnt = st->qkv_bias ? 3 : 0;
    size_t qk_cnt = st->qk_norm ? 2 : 0;
    size_t per_layer = 9 + bias_cnt + qk_cnt;

    embed_fwd_kernel<<<(rows * dim + 255) / 256, 256>>>(st->d_tokens, st->d_params[0], st->acts[0].x_in, rows, dim);

    for (int l = 0; l < st->n_layers; ++l) {
        size_t base = 1 + static_cast<size_t>(l) * per_layer;
        float* w_anorm = st->d_params[base + 0];
        float* w_q = st->d_params[base + 1];
        float* w_k = st->d_params[base + 2];
        float* w_v = st->d_params[base + 3];
        float* w_o = st->d_params[base + 4];
        size_t qk_off = base + 5 + bias_cnt;
        size_t ffn_off = qk_off + qk_cnt;
        float* w_fnorm = st->d_params[ffn_off + 0];
        float* w_gate = st->d_params[ffn_off + 1];
        float* w_up = st->d_params[ffn_off + 2];
        float* w_down = st->d_params[ffn_off + 3];
        auto& a = st->acts[l];

        rmsnorm_fwd_kernel<<<rows, 256>>>(a.x_in, w_anorm, a.attn_norm_out, a.attn_inv_rms, rows, dim, st->rms_norm_eps);
        dev_sgemm(st->cublas, false, true, rows, q_dim, dim, 1.0f, a.attn_norm_out, w_q, 0.0f, a.q_raw);
        dev_sgemm(st->cublas, false, true, rows, kv_dim, dim, 1.0f, a.attn_norm_out, w_k, 0.0f, a.k_raw);
        dev_sgemm(st->cublas, false, true, rows, kv_dim, dim, 1.0f, a.attn_norm_out, w_v, 0.0f, a.v);
        if (st->qkv_bias) {
            add_bias_kernel<<<(rows * q_dim + 255) / 256, 256>>>(a.q_raw, st->d_params[base + 5], rows, q_dim);
            add_bias_kernel<<<(rows * kv_dim + 255) / 256, 256>>>(a.k_raw, st->d_params[base + 6], rows, kv_dim);
            add_bias_kernel<<<(rows * kv_dim + 255) / 256, 256>>>(a.v, st->d_params[base + 7], rows, kv_dim);
        }

        if (st->qk_norm) {
            rmsnorm_fwd_kernel<<<rows * st->n_heads, 256>>>(a.q_raw, st->d_params[qk_off + 0], a.q_rope, a.q_inv_rms, rows * st->n_heads, st->head_dim, st->rms_norm_eps);
            rmsnorm_fwd_kernel<<<rows * st->n_kv_heads, 256>>>(a.k_raw, st->d_params[qk_off + 1], a.k_rope, a.k_inv_rms, rows * st->n_kv_heads, st->head_dim, st->rms_norm_eps);
        } else {
            cudaMemcpyAsync(a.q_rope, a.q_raw, static_cast<size_t>(rows) * q_dim * sizeof(float), cudaMemcpyDeviceToDevice);
            cudaMemcpyAsync(a.k_rope, a.k_raw, static_cast<size_t>(rows) * kv_dim * sizeof(float), cudaMemcpyDeviceToDevice);
        }

        dim3 rblock(32, 4);
        rope_kernel<<<rows, rblock>>>(a.q_rope, a.k_rope, rows, seq_len, st->n_heads, st->n_kv_heads, st->head_dim, 0, st->rope_theta, 0);

        int total_qh = rows * st->n_heads;
        st->prof.mark_attn(st->prof.attn_f0, l);
        if (st->tiled_attn) {
            int qblocks = (seq_len + ATTN_QB - 1) / ATTN_QB;
            attn_fwd_tiled_kernel<<<batch * st->n_heads * qblocks, 32 * ATTN_QB, attn_fwd_smem(st->head_dim)>>>(
                a.q_rope, a.k_rope, a.v, a.attn_out, a.lse,
                batch, seq_len, st->n_heads, st->n_kv_heads, st->head_dim, scale
            );
        } else {
            causal_gqa_fwd_kernel<<<total_qh, 32>>>(
                a.q_rope, a.k_rope, a.v, a.attn_out, a.lse,
                batch, seq_len, seq_len, st->n_heads, st->n_kv_heads, st->head_dim, 0, scale
            );
        }
        st->prof.mark_attn(st->prof.attn_f1, l);

        dev_sgemm(st->cublas, false, true, rows, dim, q_dim, 1.0f, a.attn_out, w_o, 0.0f, a.x_mid);
        add_inplace_kernel<<<(static_cast<size_t>(rows) * dim + 255) / 256, 256>>>(a.x_mid, a.x_in, static_cast<size_t>(rows) * dim);

        rmsnorm_fwd_kernel<<<rows, 256>>>(a.x_mid, w_fnorm, a.ffn_norm_out, a.ffn_inv_rms, rows, dim, st->rms_norm_eps);
        dev_sgemm(st->cublas, false, true, rows, hdim, dim, 1.0f, a.ffn_norm_out, w_gate, 0.0f, a.gate);
        dev_sgemm(st->cublas, false, true, rows, hdim, dim, 1.0f, a.ffn_norm_out, w_up, 0.0f, a.up);
        swiglu_fwd_kernel<<<(static_cast<size_t>(rows) * hdim + 255) / 256, 256>>>(a.gate, a.up, a.swiglu_out, rows * hdim);

        float* x_next = (l + 1 < st->n_layers) ? st->acts[l + 1].x_in : st->d_x_last;
        dev_sgemm(st->cublas, false, true, rows, dim, hdim, 1.0f, a.swiglu_out, w_down, 0.0f, x_next);
        add_inplace_kernel<<<(static_cast<size_t>(rows) * dim + 255) / 256, 256>>>(x_next, a.x_mid, static_cast<size_t>(rows) * dim);
    }

    size_t norm_idx = 1 + static_cast<size_t>(st->n_layers) * per_layer;
    float* d_head = st->tie_word_embeddings ? st->d_params[0] : st->d_params[norm_idx + 1];
    rmsnorm_fwd_kernel<<<rows, 256>>>(st->d_x_last, st->d_params[norm_idx], st->d_final_norm_out, st->d_final_inv_rms, rows, dim, st->rms_norm_eps);
    dev_sgemm(st->cublas, false, true, rows, st->vocab_size, dim, 1.0f, st->d_final_norm_out, d_head, 0.0f, st->d_logits);
}

} // namespace

extern "C" {

void hsf_cuda_trainer_destroy(void* handle);

void* hsf_cuda_trainer_create(
    int32_t vocab_size, int32_t dim, int32_t hidden_dim, int32_t n_layers,
    int32_t n_heads, int32_t n_kv_heads, int32_t head_dim,
    float rope_theta, float rms_norm_eps,
    int32_t qk_norm, int32_t qkv_bias, int32_t tie_word_embeddings,
    int32_t max_rows,
    const float* const* param_ptrs, const int64_t* param_sizes,
    const float* const* m_ptrs, const float* const* v_ptrs,
    int32_t n_params
) {
    auto* st = new CudaTrainerState();
    st->vocab_size = vocab_size;
    st->dim = dim;
    st->hidden_dim = hidden_dim;
    st->n_layers = n_layers;
    st->n_heads = n_heads;
    st->n_kv_heads = n_kv_heads;
    st->head_dim = head_dim;
    st->q_dim = n_heads * head_dim;
    st->kv_dim = n_kv_heads * head_dim;
    st->max_rows = max_rows;
    st->rope_theta = rope_theta;
    st->rms_norm_eps = rms_norm_eps;
    st->qk_norm = (qk_norm != 0);
    st->qkv_bias = (qkv_bias != 0);
    st->tie_word_embeddings = (tie_word_embeddings != 0);

    cublasCreate(&st->cublas);
    cublasSetMathMode(st->cublas, CUBLAS_TF32_TENSOR_OP_MATH);

    st->d_params.resize(n_params);
    st->d_grads.resize(n_params);
    st->d_m.resize(n_params);
    st->d_v.resize(n_params);
    st->param_sizes.resize(n_params);
    for (int i = 0; i < n_params; ++i) {
        size_t sz = static_cast<size_t>(param_sizes[i]);
        st->param_sizes[i] = sz;
        st->d_params[i] = dev_alloc(sz);
        st->d_grads[i] = dev_alloc(sz);
        st->d_m[i] = dev_alloc(sz);
        st->d_v[i] = dev_alloc(sz);
        if (!st->d_params[i] || !st->d_grads[i] || !st->d_m[i] || !st->d_v[i]) {
            hsf_cuda_trainer_destroy(st);
            return nullptr;
        }
        cudaMemcpy(st->d_params[i], param_ptrs[i], sz * sizeof(float), cudaMemcpyHostToDevice);
        cudaMemset(st->d_grads[i], 0, sz * sizeof(float));
        if (m_ptrs && m_ptrs[i]) cudaMemcpy(st->d_m[i], m_ptrs[i], sz * sizeof(float), cudaMemcpyHostToDevice);
        else cudaMemset(st->d_m[i], 0, sz * sizeof(float));
        if (v_ptrs && v_ptrs[i]) cudaMemcpy(st->d_v[i], v_ptrs[i], sz * sizeof(float), cudaMemcpyHostToDevice);
        else cudaMemset(st->d_v[i], 0, sz * sizeof(float));
    }

    // Weight-decay mask mirroring Transformer::params() layout:
    // [embed] + n_layers * [attn_norm, wq, wk, wv, wo, (bq, bk, bv), (q_norm, k_norm), ffn_norm, gate, up, down] + [norm] + [(lm_head)]
    {
        st->decay.assign(static_cast<size_t>(n_params), 1);
        size_t bias_cnt = st->qkv_bias ? 3 : 0;
        size_t qk_cnt = st->qk_norm ? 2 : 0;
        size_t per_layer = 9 + bias_cnt + qk_cnt;
        auto exempt = [&](size_t idx) { if (idx < st->decay.size()) st->decay[idx] = 0; };
        for (int l = 0; l < n_layers; ++l) {
            size_t base = 1 + static_cast<size_t>(l) * per_layer;
            exempt(base + 0);                                   // attn_norm
            for (size_t b = 0; b < bias_cnt; ++b) exempt(base + 5 + b);   // q/k/v biases
            size_t qk_off = base + 5 + bias_cnt;
            for (size_t q = 0; q < qk_cnt; ++q) exempt(qk_off + q);      // q_norm / k_norm
            exempt(qk_off + qk_cnt);                            // ffn_norm
        }
        exempt(1 + static_cast<size_t>(n_layers) * per_layer);  // final norm
    }

    size_t r = static_cast<size_t>(max_rows);
    st->acts.resize(n_layers);
    for (int l = 0; l < n_layers; ++l) {
        auto& a = st->acts[l];
        a.x_in = dev_alloc(r * dim);
        a.attn_norm_out = dev_alloc(r * dim);
        a.attn_inv_rms = dev_alloc(r);
        a.q_raw = dev_alloc(r * st->q_dim);
        a.k_raw = dev_alloc(r * st->kv_dim);
        a.q_rope = dev_alloc(r * st->q_dim);
        a.k_rope = dev_alloc(r * st->kv_dim);
        a.v = dev_alloc(r * st->kv_dim);
        if (st->qk_norm) {
            a.q_inv_rms = dev_alloc(r * n_heads);
            a.k_inv_rms = dev_alloc(r * n_kv_heads);
        }
        a.attn_out = dev_alloc(r * st->q_dim);
        a.lse = dev_alloc(r * n_heads);
        a.x_mid = dev_alloc(r * dim);
        a.ffn_norm_out = dev_alloc(r * dim);
        a.ffn_inv_rms = dev_alloc(r);
        a.gate = dev_alloc(r * hidden_dim);
        a.up = dev_alloc(r * hidden_dim);
        a.swiglu_out = dev_alloc(r * hidden_dim);
    }

    st->d_x_last = dev_alloc(r * dim);
    st->d_final_norm_out = dev_alloc(r * dim);
    st->d_final_inv_rms = dev_alloc(r);
    st->d_logits = dev_alloc(r * vocab_size);
    st->d_dlogits = dev_alloc(r * vocab_size);
    st->d_row_losses = dev_alloc(r);

    st->d_dx = dev_alloc(r * dim);
    st->d_dx_mid = dev_alloc(r * dim);
    st->d_dfinal_norm_out = dev_alloc(r * dim);
    st->d_dswiglu = dev_alloc(r * hidden_dim);
    st->d_dgate = dev_alloc(r * hidden_dim);
    st->d_dup = dev_alloc(r * hidden_dim);
    st->d_dffn_norm_out = dev_alloc(r * dim);
    st->d_dattn_out = dev_alloc(r * st->q_dim);
    st->d_dq_rope = dev_alloc(r * st->q_dim);
    st->d_dk_rope = dev_alloc(r * st->kv_dim);
    st->d_dv = dev_alloc(r * st->kv_dim);
    st->d_dq_raw = dev_alloc(r * st->q_dim);
    st->d_dk_raw = dev_alloc(r * st->kv_dim);
    st->d_dattn_norm_out = dev_alloc(r * dim);
    st->d_attn_D = dev_alloc(r * n_heads);

    cudaMalloc(&st->d_tokens, r * sizeof(int32_t));
    cudaMalloc(&st->d_targets, r * sizeof(int32_t));
    cudaMalloc(&st->d_norm_acc, sizeof(float));
    st->h_row_losses = new float[r];
    st->prof.init(n_layers);
    st->tiled_attn = head_dim <= ATTN_MAX_HD && std::getenv("HSF_ATTN_NAIVE") == nullptr;
    std::printf("[cuda-trainer] attention kernels: %s\n", st->tiled_attn ? "tiled shared-memory" : "warp-per-query (naive)");
    return st;
}

void hsf_cuda_trainer_destroy(void* handle) {
    if (!handle) return;
    auto* st = static_cast<CudaTrainerState*>(handle);
    if (st->cublas) cublasDestroy(st->cublas);
    for (auto p : st->d_params) dev_free(p);
    for (auto p : st->d_grads) dev_free(p);
    for (auto p : st->d_m) dev_free(p);
    for (auto p : st->d_v) dev_free(p);
    for (auto& a : st->acts) {
        dev_free(a.x_in); dev_free(a.attn_norm_out); dev_free(a.attn_inv_rms);
        dev_free(a.q_raw); dev_free(a.k_raw); dev_free(a.q_rope); dev_free(a.k_rope); dev_free(a.v);
        dev_free(a.q_inv_rms); dev_free(a.k_inv_rms); dev_free(a.attn_out); dev_free(a.lse);
        dev_free(a.x_mid); dev_free(a.ffn_norm_out); dev_free(a.ffn_inv_rms);
        dev_free(a.gate); dev_free(a.up); dev_free(a.swiglu_out);
    }
    dev_free(st->d_x_last); dev_free(st->d_final_norm_out); dev_free(st->d_final_inv_rms);
    dev_free(st->d_logits); dev_free(st->d_dlogits); dev_free(st->d_row_losses);
    dev_free(st->d_dx); dev_free(st->d_dx_mid); dev_free(st->d_dfinal_norm_out);
    dev_free(st->d_dswiglu); dev_free(st->d_dgate); dev_free(st->d_dup);
    dev_free(st->d_dffn_norm_out); dev_free(st->d_dattn_out);
    dev_free(st->d_dq_rope); dev_free(st->d_dk_rope); dev_free(st->d_dv);
    dev_free(st->d_dq_raw); dev_free(st->d_dk_raw); dev_free(st->d_dattn_norm_out); dev_free(st->d_attn_D);
    dev_free(st->d_tokens); dev_free(st->d_targets); dev_free(st->d_norm_acc);
    delete[] st->h_row_losses;
    delete st;
}

void hsf_cuda_trainer_zero_grad(void* handle) {
    auto* st = static_cast<CudaTrainerState*>(handle);
    for (size_t i = 0; i < st->d_grads.size(); ++i) {
        cudaMemsetAsync(st->d_grads[i], 0, st->param_sizes[i] * sizeof(float));
    }
}

int32_t hsf_cuda_trainer_eval_loss(
    void* handle,
    const int32_t* tokens, const int32_t* targets,
    int32_t batch, int32_t seq_len, int32_t ignore_index,
    float* loss_out, int32_t* valid_out
) {
    auto* st = static_cast<CudaTrainerState*>(handle);
    int rows = batch * seq_len;
    if (rows > st->max_rows) return 0;

    int32_t valid_count = 0;
    for (int r = 0; r < rows; ++r) {
        if (targets[r] != ignore_index && targets[r] >= 0 && targets[r] < st->vocab_size) valid_count++;
    }
    if (valid_out) *valid_out = valid_count;
    if (valid_count == 0) {
        if (loss_out) *loss_out = 0.0f;
        return 1;
    }

    cudaMemcpyAsync(st->d_tokens, tokens, rows * sizeof(int32_t), cudaMemcpyHostToDevice);
    cudaMemcpyAsync(st->d_targets, targets, rows * sizeof(int32_t), cudaMemcpyHostToDevice);
    trainer_forward_only(st, batch, seq_len);

    float inv_valid = 1.0f / static_cast<float>(valid_count);
    cross_entropy_kernel<<<rows, 256>>>(st->d_logits, st->d_targets, nullptr, st->d_row_losses, rows, st->vocab_size, ignore_index, inv_valid);
    cudaMemcpy(st->h_row_losses, st->d_row_losses, rows * sizeof(float), cudaMemcpyDeviceToHost);
    double sum_loss = 0.0;
    for (int r = 0; r < rows; ++r) sum_loss += st->h_row_losses[r];
    if (loss_out) *loss_out = static_cast<float>(sum_loss / static_cast<double>(valid_count));
    return 1;
}

int32_t hsf_cuda_trainer_forward_backward(
    void* handle,
    const int32_t* tokens, const int32_t* targets,
    int32_t batch, int32_t seq_len, int32_t ignore_index,
    float* loss_out, int32_t* valid_out
) {
    auto* st = static_cast<CudaTrainerState*>(handle);
    int rows = batch * seq_len;
    if (rows > st->max_rows) return 0;

    int32_t valid_count = 0;
    for (int r = 0; r < rows; ++r) {
        if (targets[r] != ignore_index && targets[r] >= 0 && targets[r] < st->vocab_size) valid_count++;
    }
    if (valid_out) *valid_out = valid_count;
    if (valid_count == 0) {
        if (loss_out) *loss_out = 0.0f;
        return 1;
    }

    cudaMemcpyAsync(st->d_tokens, tokens, rows * sizeof(int32_t), cudaMemcpyHostToDevice);
    cudaMemcpyAsync(st->d_targets, targets, rows * sizeof(int32_t), cudaMemcpyHostToDevice);
    st->prof.active = st->prof.enabled;
    st->prof.mark(0);
    trainer_forward_only(st, batch, seq_len);
    st->prof.mark(1);

    float inv_valid = 1.0f / static_cast<float>(valid_count);
    cross_entropy_kernel<<<rows, 256>>>(st->d_logits, st->d_targets, st->d_dlogits, st->d_row_losses, rows, st->vocab_size, ignore_index, inv_valid);
    st->prof.mark(2);

    int dim = st->dim;
    int q_dim = st->q_dim;
    int kv_dim = st->kv_dim;
    int hdim = st->hidden_dim;
    float scale = 1.0f / sqrtf(static_cast<float>(st->head_dim));
    size_t bias_cnt = st->qkv_bias ? 3 : 0;
    size_t qk_cnt = st->qk_norm ? 2 : 0;
    size_t per_layer = 9 + bias_cnt + qk_cnt;
    size_t norm_idx = 1 + static_cast<size_t>(st->n_layers) * per_layer;
    size_t head_idx = st->tie_word_embeddings ? 0 : (norm_idx + 1);

    dev_sgemm(st->cublas, false, false, rows, dim, st->vocab_size, 1.0f, st->d_dlogits, st->d_params[head_idx], 0.0f, st->d_dfinal_norm_out);
    dev_sgemm(st->cublas, true, false, st->vocab_size, dim, rows, 1.0f, st->d_dlogits, st->d_final_norm_out, 1.0f, st->d_grads[head_idx]);

    cudaMemsetAsync(st->d_dx, 0, static_cast<size_t>(rows) * dim * sizeof(float));
    launch_rmsnorm_bwd(st->d_dfinal_norm_out, st->d_x_last, st->d_params[norm_idx], st->d_final_inv_rms, st->d_dx, st->d_grads[norm_idx], rows, dim);

    for (int l = st->n_layers - 1; l >= 0; --l) {
        size_t base = 1 + static_cast<size_t>(l) * per_layer;
        size_t qk_off = base + 5 + bias_cnt;
        size_t ffn_off = qk_off + qk_cnt;
        auto& a = st->acts[l];

        dev_sgemm(st->cublas, false, false, rows, hdim, dim, 1.0f, st->d_dx, st->d_params[ffn_off + 3], 0.0f, st->d_dswiglu);
        dev_sgemm(st->cublas, true, false, dim, hdim, rows, 1.0f, st->d_dx, a.swiglu_out, 1.0f, st->d_grads[ffn_off + 3]);

        swiglu_bwd_kernel<<<(static_cast<size_t>(rows) * hdim + 255) / 256, 256>>>(st->d_dswiglu, a.gate, a.up, st->d_dgate, st->d_dup, rows * hdim);

        dev_sgemm(st->cublas, false, false, rows, dim, hdim, 1.0f, st->d_dgate, st->d_params[ffn_off + 1], 0.0f, st->d_dffn_norm_out);
        dev_sgemm(st->cublas, false, false, rows, dim, hdim, 1.0f, st->d_dup, st->d_params[ffn_off + 2], 1.0f, st->d_dffn_norm_out);
        dev_sgemm(st->cublas, true, false, hdim, dim, rows, 1.0f, st->d_dgate, a.ffn_norm_out, 1.0f, st->d_grads[ffn_off + 1]);
        dev_sgemm(st->cublas, true, false, hdim, dim, rows, 1.0f, st->d_dup, a.ffn_norm_out, 1.0f, st->d_grads[ffn_off + 2]);

        cudaMemcpyAsync(st->d_dx_mid, st->d_dx, static_cast<size_t>(rows) * dim * sizeof(float), cudaMemcpyDeviceToDevice);
        launch_rmsnorm_bwd(st->d_dffn_norm_out, a.x_mid, st->d_params[ffn_off + 0], a.ffn_inv_rms, st->d_dx_mid, st->d_grads[ffn_off + 0], rows, dim);

        dev_sgemm(st->cublas, false, false, rows, q_dim, dim, 1.0f, st->d_dx_mid, st->d_params[base + 4], 0.0f, st->d_dattn_out);
        dev_sgemm(st->cublas, true, false, dim, q_dim, rows, 1.0f, st->d_dx_mid, a.attn_out, 1.0f, st->d_grads[base + 4]);

        cudaMemsetAsync(st->d_dq_rope, 0, static_cast<size_t>(rows) * q_dim * sizeof(float));
        cudaMemsetAsync(st->d_dk_rope, 0, static_cast<size_t>(rows) * kv_dim * sizeof(float));
        cudaMemsetAsync(st->d_dv, 0, static_cast<size_t>(rows) * kv_dim * sizeof(float));

        int total_qh = rows * st->n_heads;
        st->prof.mark_attn(st->prof.attn_b0, l);
        if (st->tiled_attn) {
            int blocks = (seq_len + ATTN_QB - 1) / ATTN_QB;
            attn_bwd_dq_tiled_kernel<<<batch * st->n_heads * blocks, 32 * ATTN_QB, attn_dq_smem(st->head_dim)>>>(
                a.q_rope, a.k_rope, a.v, a.attn_out, a.lse, st->d_dattn_out, st->d_dq_rope, st->d_attn_D,
                batch, seq_len, st->n_heads, st->n_kv_heads, st->head_dim, scale
            );
            attn_bwd_dkv_tiled_kernel<<<batch * st->n_kv_heads * blocks, 32 * ATTN_QB, attn_dkv_smem(st->head_dim)>>>(
                a.q_rope, a.k_rope, a.v, a.lse, st->d_dattn_out, st->d_attn_D, st->d_dk_rope, st->d_dv,
                batch, seq_len, st->n_heads, st->n_kv_heads, st->head_dim, scale
            );
        } else {
            causal_gqa_bwd_dq_kernel<<<total_qh, 32>>>(
                a.q_rope, a.k_rope, a.v, a.attn_out, a.lse, st->d_dattn_out, st->d_dq_rope,
                batch, seq_len, seq_len, st->n_heads, st->n_kv_heads, st->head_dim, 0, scale, st->d_attn_D
            );
            int total_kvh = rows * st->n_kv_heads;
            causal_gqa_bwd_dkv_kernel<<<total_kvh, 32>>>(
                a.q_rope, a.k_rope, a.v, a.attn_out, a.lse, st->d_dattn_out, st->d_dk_rope, st->d_dv,
                batch, seq_len, seq_len, st->n_heads, st->n_kv_heads, st->head_dim, 0, scale, st->d_attn_D
            );
        }
        st->prof.mark_attn(st->prof.attn_b1, l);

        dim3 rblock(32, 4);
        rope_kernel<<<rows, rblock>>>(st->d_dq_rope, st->d_dk_rope, rows, seq_len, st->n_heads, st->n_kv_heads, st->head_dim, 0, st->rope_theta, 1);

        if (st->qk_norm) {
            cudaMemsetAsync(st->d_dq_raw, 0, static_cast<size_t>(rows) * q_dim * sizeof(float));
            cudaMemsetAsync(st->d_dk_raw, 0, static_cast<size_t>(rows) * kv_dim * sizeof(float));
            launch_rmsnorm_bwd(st->d_dq_rope, a.q_raw, st->d_params[qk_off + 0], a.q_inv_rms, st->d_dq_raw, st->d_grads[qk_off + 0], rows * st->n_heads, st->head_dim);
            launch_rmsnorm_bwd(st->d_dk_rope, a.k_raw, st->d_params[qk_off + 1], a.k_inv_rms, st->d_dk_raw, st->d_grads[qk_off + 1], rows * st->n_kv_heads, st->head_dim);
        } else {
            cudaMemcpyAsync(st->d_dq_raw, st->d_dq_rope, static_cast<size_t>(rows) * q_dim * sizeof(float), cudaMemcpyDeviceToDevice);
            cudaMemcpyAsync(st->d_dk_raw, st->d_dk_rope, static_cast<size_t>(rows) * kv_dim * sizeof(float), cudaMemcpyDeviceToDevice);
        }

        if (st->qkv_bias) {
            bias_bwd_kernel<<<(q_dim + 255) / 256, 256>>>(st->d_dq_raw, st->d_grads[base + 5], rows, q_dim);
            bias_bwd_kernel<<<(kv_dim + 255) / 256, 256>>>(st->d_dk_raw, st->d_grads[base + 6], rows, kv_dim);
            bias_bwd_kernel<<<(kv_dim + 255) / 256, 256>>>(st->d_dv, st->d_grads[base + 7], rows, kv_dim);
        }

        dev_sgemm(st->cublas, false, false, rows, dim, q_dim, 1.0f, st->d_dq_raw, st->d_params[base + 1], 0.0f, st->d_dattn_norm_out);
        dev_sgemm(st->cublas, false, false, rows, dim, kv_dim, 1.0f, st->d_dk_raw, st->d_params[base + 2], 1.0f, st->d_dattn_norm_out);
        dev_sgemm(st->cublas, false, false, rows, dim, kv_dim, 1.0f, st->d_dv, st->d_params[base + 3], 1.0f, st->d_dattn_norm_out);

        dev_sgemm(st->cublas, true, false, q_dim, dim, rows, 1.0f, st->d_dq_raw, a.attn_norm_out, 1.0f, st->d_grads[base + 1]);
        dev_sgemm(st->cublas, true, false, kv_dim, dim, rows, 1.0f, st->d_dk_raw, a.attn_norm_out, 1.0f, st->d_grads[base + 2]);
        dev_sgemm(st->cublas, true, false, kv_dim, dim, rows, 1.0f, st->d_dv, a.attn_norm_out, 1.0f, st->d_grads[base + 3]);

        cudaMemcpyAsync(st->d_dx, st->d_dx_mid, static_cast<size_t>(rows) * dim * sizeof(float), cudaMemcpyDeviceToDevice);
        launch_rmsnorm_bwd(st->d_dattn_norm_out, a.x_in, st->d_params[base + 0], a.attn_inv_rms, st->d_dx, st->d_grads[base + 0], rows, dim);
    }

    embed_bwd_kernel<<<(rows * dim + 255) / 256, 256>>>(st->d_tokens, st->d_dx, st->d_grads[0], rows, dim);
    st->prof.mark(3);
    st->prof.finish(st->n_layers);
    // Copy per-row losses only after the whole backward pass is queued: a D2H copy into pageable
    // memory blocks the host, which previously stalled kernel submission between fwd and bwd.
    cudaMemcpy(st->h_row_losses, st->d_row_losses, rows * sizeof(float), cudaMemcpyDeviceToHost);
    double sum_loss = 0.0;
    for (int r = 0; r < rows; ++r) sum_loss += st->h_row_losses[r];
    if (loss_out) *loss_out = static_cast<float>(sum_loss / static_cast<double>(valid_count));
    return 1;
}

int32_t hsf_cuda_trainer_adamw_step(
    void* handle,
    float grad_scale,
    float lr, float beta1, float beta2, float eps, float weight_decay,
    float grad_clip, int32_t step_num,
    float* gnorm_out
) {
    auto* st = static_cast<CudaTrainerState*>(handle);
    if (grad_scale != 1.0f) {
        for (size_t i = 0; i < st->d_grads.size(); ++i) {
            size_t n = st->param_sizes[i];
            scale_kernel<<<(n + 255) / 256, 256>>>(st->d_grads[i], grad_scale, n);
        }
    }

    cudaMemsetAsync(st->d_norm_acc, 0, sizeof(float));
    for (size_t i = 0; i < st->d_grads.size(); ++i) {
        size_t n = st->param_sizes[i];
        int blocks = static_cast<int>(std::min<size_t>((n + 255) / 256, 2048));
        sum_sq_kernel<<<blocks, 256>>>(st->d_grads[i], n, st->d_norm_acc);
    }
    float h_norm_sq = 0.0f;
    cudaMemcpy(&h_norm_sq, st->d_norm_acc, sizeof(float), cudaMemcpyDeviceToHost);
    float gnorm = sqrtf(h_norm_sq);
    if (gnorm_out) *gnorm_out = gnorm;

    float clip_scale = (grad_clip > 0.0f && gnorm > grad_clip) ? (grad_clip / gnorm) : 1.0f;
    float bc1 = 1.0f - powf(beta1, static_cast<float>(step_num));
    float bc2 = 1.0f - powf(beta2, static_cast<float>(step_num));

    for (size_t i = 0; i < st->d_params.size(); ++i) {
        size_t n = st->param_sizes[i];
        adamw_kernel<<<(n + 255) / 256, 256>>>(
            st->d_params[i], st->d_grads[i], st->d_m[i], st->d_v[i],
            static_cast<int32_t>(n), lr, beta1, beta2, eps,
            (i < st->decay.size() && !st->decay[i]) ? 0.0f : weight_decay, bc1, bc2, clip_scale
        );
    }
    return 1;
}

void hsf_cuda_trainer_sync_to_host(
    void* handle,
    float* const* param_ptrs,
    float* const* m_ptrs,
    float* const* v_ptrs,
    int32_t n_params
) {
    auto* st = static_cast<CudaTrainerState*>(handle);
    cudaDeviceSynchronize();
    for (int i = 0; i < n_params && i < static_cast<int32_t>(st->d_params.size()); ++i) {
        size_t bytes = st->param_sizes[i] * sizeof(float);
        if (param_ptrs && param_ptrs[i]) cudaMemcpy(param_ptrs[i], st->d_params[i], bytes, cudaMemcpyDeviceToHost);
        if (m_ptrs && m_ptrs[i]) cudaMemcpy(m_ptrs[i], st->d_m[i], bytes, cudaMemcpyDeviceToHost);
        if (v_ptrs && v_ptrs[i]) cudaMemcpy(v_ptrs[i], st->d_v[i], bytes, cudaMemcpyDeviceToHost);
    }
}

} // extern "C"
