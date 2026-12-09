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
    const char* attn_name = "";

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
            std::printf("[cuda-profile] avg ms/micro-step: forward %.2f (attention %.2f) | cross-entropy %.2f | backward %.2f (attention %.2f) | total %.2f [attn=%s]\n",
                acc_fwd / n, acc_attn_f / n, acc_ce / n, acc_bwd / n, acc_attn_b / n, (acc_fwd + acc_ce + acc_bwd) / n, attn_name);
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

enum { ATTN_KERNEL_NAIVE = 0, ATTN_KERNEL_TILED = 1, ATTN_KERNEL_MMA = 2 };

inline const char* attn_kernel_name(int kind) {
    switch (kind) {
        case ATTN_KERNEL_MMA: return "mma (tensor-core BF16 flash-attention)";
        case ATTN_KERNEL_TILED: return "tiled (shared-memory FP32)";
        default: return "naive (warp-per-query FP32)";
    }
}

// Pick the attention kernels for `head_dim`. Override with HSF_ATTN_KERNEL=mma|tiled|naive
// (HSF_ATTN_NAIVE=1 is still honoured). Unsupported requests fall back: mma -> tiled -> naive.
inline int select_attn_kernel(int head_dim) {
    const char* env = std::getenv("HSF_ATTN_KERNEL");
    int want = ATTN_KERNEL_MMA;
    if (std::getenv("HSF_ATTN_NAIVE") != nullptr) want = ATTN_KERNEL_NAIVE;
    if (env && *env) {
        if (std::strcmp(env, "mma") == 0) want = ATTN_KERNEL_MMA;
        else if (std::strcmp(env, "tiled") == 0) want = ATTN_KERNEL_TILED;
        else if (std::strcmp(env, "naive") == 0) want = ATTN_KERNEL_NAIVE;
        else std::printf("[cuda-trainer] unknown HSF_ATTN_KERNEL=%s (expected mma|tiled|naive); using default\n", env);
    }
    if (want == ATTN_KERNEL_MMA && !attn_mma_supported(head_dim)) want = ATTN_KERNEL_TILED;
    if (want == ATTN_KERNEL_TILED && head_dim > ATTN_MAX_HD) want = ATTN_KERNEL_NAIVE;
    return want;
}

// Causal GQA attention forward for training (seq_q == seq_kv, pos_offset 0): out, lse.
inline void attn_train_fwd(int kind, const float* q, const float* k, const float* v, float* out, float* lse,
                           int batch, int seq, int n_heads, int n_kv_heads, int head_dim, float scale) {
    if (kind == ATTN_KERNEL_MMA) {
        launch_attn_fwd_mma(q, k, v, out, lse, batch, seq, n_heads, n_kv_heads, head_dim, scale);
    } else if (kind == ATTN_KERNEL_TILED) {
        int qblocks = (seq + ATTN_QB - 1) / ATTN_QB;
        attn_fwd_tiled_kernel<<<batch * n_heads * qblocks, 32 * ATTN_QB, attn_fwd_smem(head_dim)>>>(
            q, k, v, out, lse, batch, seq, n_heads, n_kv_heads, head_dim, scale);
    } else {
        causal_gqa_fwd_kernel<<<batch * seq * n_heads, 32>>>(
            q, k, v, out, lse, batch, seq, seq, n_heads, n_kv_heads, head_dim, 0, scale);
    }
}

// Causal GQA attention backward for training: dq/dk/dv are accumulated (+=). d_buf: [B, H, T] scratch.
inline void attn_train_bwd(int kind, const float* q, const float* k, const float* v, const float* out, const float* lse,
                           const float* dout, float* dq, float* dk, float* dv, float* d_buf,
                           int batch, int seq, int n_heads, int n_kv_heads, int head_dim, float scale) {
    if (kind == ATTN_KERNEL_MMA) {
        launch_attn_bwd_mma(q, k, v, out, lse, dout, dq, dk, dv, d_buf, batch, seq, n_heads, n_kv_heads, head_dim, scale);
    } else if (kind == ATTN_KERNEL_TILED) {
        int blocks = (seq + ATTN_QB - 1) / ATTN_QB;
        attn_bwd_dq_tiled_kernel<<<batch * n_heads * blocks, 32 * ATTN_QB, attn_dq_smem(head_dim)>>>(
            q, k, v, out, lse, dout, dq, d_buf, batch, seq, n_heads, n_kv_heads, head_dim, scale);
        attn_bwd_dkv_tiled_kernel<<<batch * n_kv_heads * blocks, 32 * ATTN_QB, attn_dkv_smem(head_dim)>>>(
            q, k, v, lse, dout, d_buf, dk, dv, batch, seq, n_heads, n_kv_heads, head_dim, scale);
    } else {
        causal_gqa_bwd_dq_kernel<<<batch * seq * n_heads, 32>>>(
            q, k, v, out, lse, dout, dq, batch, seq, seq, n_heads, n_kv_heads, head_dim, 0, scale, d_buf);
        causal_gqa_bwd_dkv_kernel<<<batch * seq * n_kv_heads, 32>>>(
            q, k, v, out, lse, dout, dk, dv, batch, seq, seq, n_heads, n_kv_heads, head_dim, 0, scale, d_buf);
    }
}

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
    // Attention kernel family (see select_attn_kernel): tensor-core mma (default on sm_80+ with
    // head_dim 64/128), shared-memory tiled FP32, or the original warp-per-query kernels.
    int attn_kernel = ATTN_KERNEL_TILED;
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

        st->prof.mark_attn(st->prof.attn_f0, l);
        attn_train_fwd(st->attn_kernel, a.q_rope, a.k_rope, a.v, a.attn_out, a.lse,
                       batch, seq_len, st->n_heads, st->n_kv_heads, st->head_dim, scale);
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
    st->attn_kernel = select_attn_kernel(head_dim);
    st->prof.attn_name = attn_kernel_name(st->attn_kernel);
    std::printf("[cuda-trainer] attention kernels: %s\n", attn_kernel_name(st->attn_kernel));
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

        st->prof.mark_attn(st->prof.attn_b0, l);
        attn_train_bwd(st->attn_kernel, a.q_rope, a.k_rope, a.v, a.attn_out, a.lse, st->d_dattn_out,
                       st->d_dq_rope, st->d_dk_rope, st->d_dv, st->d_attn_D,
                       batch, seq_len, st->n_heads, st->n_kv_heads, st->head_dim, scale);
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

// ------------------------------------------------------------------------------------------
// Attention kernel A/B tooling (used by `helium cuda-selftest` and `helium cuda-attn-bench`).
// ------------------------------------------------------------------------------------------

namespace {
struct AttnTestBufs {
    size_t nq = 0, nkv = 0, nl = 0;
    float *q = nullptr, *k = nullptr, *v = nullptr, *dout = nullptr, *dbuf = nullptr;
    float *out[2] = {nullptr, nullptr}, *lse[2] = {nullptr, nullptr};
    float *dq[2] = {nullptr, nullptr}, *dk[2] = {nullptr, nullptr}, *dv[2] = {nullptr, nullptr};
    std::vector<float> h_dq0, h_dk0, h_dv0;

    bool init(int batch, int seq, int n_heads, int n_kv_heads, int head_dim, uint64_t seed) {
        nq = static_cast<size_t>(batch) * seq * n_heads * head_dim;
        nkv = static_cast<size_t>(batch) * seq * n_kv_heads * head_dim;
        nl = static_cast<size_t>(batch) * n_heads * seq;
        q = dev_alloc(nq); k = dev_alloc(nkv); v = dev_alloc(nkv); dout = dev_alloc(nq); dbuf = dev_alloc(nl);
        bool ok = q && k && v && dout && dbuf;
        for (int i = 0; i < 2; ++i) {
            out[i] = dev_alloc(nq); lse[i] = dev_alloc(nl); dq[i] = dev_alloc(nq); dk[i] = dev_alloc(nkv); dv[i] = dev_alloc(nkv);
            ok = ok && out[i] && lse[i] && dq[i] && dk[i] && dv[i];
        }
        if (!ok) return false;
        uint64_t st = seed * 6364136223846793005ULL + 1442695040888963407ULL;
        auto fill = [&](std::vector<float>& h, size_t n, float amp) {
            h.resize(n);
            for (auto& x : h) {
                st = st * 6364136223846793005ULL + 1442695040888963407ULL;
                x = amp * (static_cast<float>((st >> 40) & 0xFFFFFF) / 8388608.0f - 1.0f);
            }
        };
        std::vector<float> h;
        fill(h, nq, 1.5f); cudaMemcpy(q, h.data(), nq * sizeof(float), cudaMemcpyHostToDevice);
        fill(h, nkv, 1.5f); cudaMemcpy(k, h.data(), nkv * sizeof(float), cudaMemcpyHostToDevice);
        fill(h, nkv, 1.0f); cudaMemcpy(v, h.data(), nkv * sizeof(float), cudaMemcpyHostToDevice);
        fill(h, nq, 1.0f); cudaMemcpy(dout, h.data(), nq * sizeof(float), cudaMemcpyHostToDevice);
        // Non-zero initial gradients check the += accumulation contract.
        fill(h_dq0, nq, 0.1f); fill(h_dk0, nkv, 0.1f); fill(h_dv0, nkv, 0.1f);
        reset_grads();
        return true;
    }
    void reset_grads() {
        for (int i = 0; i < 2; ++i) {
            cudaMemcpy(dq[i], h_dq0.data(), nq * sizeof(float), cudaMemcpyHostToDevice);
            cudaMemcpy(dk[i], h_dk0.data(), nkv * sizeof(float), cudaMemcpyHostToDevice);
            cudaMemcpy(dv[i], h_dv0.data(), nkv * sizeof(float), cudaMemcpyHostToDevice);
        }
    }
    ~AttnTestBufs() {
        dev_free(q); dev_free(k); dev_free(v); dev_free(dout); dev_free(dbuf);
        for (int i = 0; i < 2; ++i) { dev_free(out[i]); dev_free(lse[i]); dev_free(dq[i]); dev_free(dk[i]); dev_free(dv[i]); }
    }
};

// max |a - b| / max |b - base| over n elements (base = initial accumulator, may be empty).
inline float attn_rel_err(const float* d_a, const float* d_b, size_t n, const std::vector<float>* base) {
    std::vector<float> a(n), b(n);
    cudaMemcpy(a.data(), d_a, n * sizeof(float), cudaMemcpyDeviceToHost);
    cudaMemcpy(b.data(), d_b, n * sizeof(float), cudaMemcpyDeviceToHost);
    double mx = 0.0, ref = 0.0;
    for (size_t i = 0; i < n; ++i) {
        double d = std::fabs(static_cast<double>(a[i]) - b[i]);
        if (!(d == d)) return INFINITY;  // NaN
        mx = std::max(mx, d);
        ref = std::max(ref, std::fabs(static_cast<double>(b[i]) - (base ? (*base)[i] : 0.0f)));
    }
    return static_cast<float>(mx / std::max(ref, 1e-12));
}
inline float attn_abs_err(const float* d_a, const float* d_b, size_t n) {
    std::vector<float> a(n), b(n);
    cudaMemcpy(a.data(), d_a, n * sizeof(float), cudaMemcpyDeviceToHost);
    cudaMemcpy(b.data(), d_b, n * sizeof(float), cudaMemcpyDeviceToHost);
    double mx = 0.0;
    for (size_t i = 0; i < n; ++i) {
        double d = std::fabs(static_cast<double>(a[i]) - b[i]);
        if (!(d == d)) return INFINITY;
        mx = std::max(mx, d);
    }
    return static_cast<float>(mx);
}
} // namespace

extern "C" {

// Cross-check the tensor-core (mma) attention kernels against the FP32 tiled kernels on random
// inputs. errs_out[5] = { out rel, lse abs, dq rel, dk rel, dv rel } (rel = max abs diff / max
// |tiled value|, gradients measured on the accumulated delta). Returns 1 if the comparison ran,
// 0 if the mma path is unsupported here (device < sm_80 or head_dim not 64/128), -1 on failure.
int32_t hsf_cuda_attn_selftest(int32_t batch, int32_t seq, int32_t n_heads, int32_t n_kv_heads, int32_t head_dim,
                               uint64_t seed, float* errs_out) {
    if (batch <= 0 || seq <= 0 || n_kv_heads <= 0 || n_heads % n_kv_heads != 0) return -1;
    if (!attn_mma_supported(head_dim) || head_dim > ATTN_MAX_HD) return 0;
    AttnTestBufs t;
    if (!t.init(batch, seq, n_heads, n_kv_heads, head_dim, seed)) return -1;
    const float scale = 1.0f / sqrtf(static_cast<float>(head_dim));
    const int kinds[2] = {ATTN_KERNEL_TILED, ATTN_KERNEL_MMA};
    for (int i = 0; i < 2; ++i) {
        attn_train_fwd(kinds[i], t.q, t.k, t.v, t.out[i], t.lse[i], batch, seq, n_heads, n_kv_heads, head_dim, scale);
        attn_train_bwd(kinds[i], t.q, t.k, t.v, t.out[i], t.lse[i], t.dout, t.dq[i], t.dk[i], t.dv[i], t.dbuf,
                       batch, seq, n_heads, n_kv_heads, head_dim, scale);
    }
    if (cudaDeviceSynchronize() != cudaSuccess || cudaGetLastError() != cudaSuccess) return -1;
    errs_out[0] = attn_rel_err(t.out[1], t.out[0], t.nq, nullptr);
    errs_out[1] = attn_abs_err(t.lse[1], t.lse[0], t.nl);
    errs_out[2] = attn_rel_err(t.dq[1], t.dq[0], t.nq, &t.h_dq0);
    errs_out[3] = attn_rel_err(t.dk[1], t.dk[0], t.nkv, &t.h_dk0);
    errs_out[4] = attn_rel_err(t.dv[1], t.dv[0], t.nkv, &t.h_dv0);
    return 1;
}

// Time attention forward and backward (ms per call, averaged over `iters` after one warm-up) for
// each kernel family: ms_out[6] = { naive fwd, naive bwd, tiled fwd, tiled bwd, mma fwd, mma bwd };
// unsupported families report -1. Returns 1 on success, -1 on failure.
int32_t hsf_cuda_attn_bench(int32_t batch, int32_t seq, int32_t n_heads, int32_t n_kv_heads, int32_t head_dim,
                            int32_t iters, int32_t include_naive, float* ms_out) {
    if (batch <= 0 || seq <= 0 || n_kv_heads <= 0 || n_heads % n_kv_heads != 0 || iters <= 0) return -1;
    AttnTestBufs t;
    if (!t.init(batch, seq, n_heads, n_kv_heads, head_dim, 7)) return -1;
    const float scale = 1.0f / sqrtf(static_cast<float>(head_dim));
    cudaEvent_t e0, e1, e2;
    cudaEventCreate(&e0); cudaEventCreate(&e1); cudaEventCreate(&e2);
    for (int kind = ATTN_KERNEL_NAIVE; kind <= ATTN_KERNEL_MMA; ++kind) {
        bool ok = (kind == ATTN_KERNEL_NAIVE) ? (include_naive != 0)
                : (kind == ATTN_KERNEL_TILED) ? (head_dim <= ATTN_MAX_HD) : attn_mma_supported(head_dim);
        ms_out[2 * kind] = ms_out[2 * kind + 1] = -1.0f;
        if (!ok) continue;
        double f = 0.0, b = 0.0;
        for (int it = 0; it <= iters; ++it) {
            cudaEventRecord(e0);
            attn_train_fwd(kind, t.q, t.k, t.v, t.out[0], t.lse[0], batch, seq, n_heads, n_kv_heads, head_dim, scale);
            cudaEventRecord(e1);
            attn_train_bwd(kind, t.q, t.k, t.v, t.out[0], t.lse[0], t.dout, t.dq[0], t.dk[0], t.dv[0], t.dbuf,
                           batch, seq, n_heads, n_kv_heads, head_dim, scale);
            cudaEventRecord(e2);
            cudaEventSynchronize(e2);
            if (it == 0) continue;  // warm-up (also sets smem attributes)
            float a = 0.0f, c = 0.0f;
            cudaEventElapsedTime(&a, e0, e1);
            cudaEventElapsedTime(&c, e1, e2);
            f += a; b += c;
        }
        ms_out[2 * kind] = static_cast<float>(f / iters);
        ms_out[2 * kind + 1] = static_cast<float>(b / iters);
    }
    cudaEventDestroy(e0); cudaEventDestroy(e1); cudaEventDestroy(e2);
    if (cudaDeviceSynchronize() != cudaSuccess || cudaGetLastError() != cudaSuccess) return -1;
    return 1;
}

} // extern "C"
