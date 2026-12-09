/* C ABI of the Helium GPU inference kernels: paged KV cache, decode / prefill attention, GPU sampling
 * (implementation: helium_decode.cu + helium_decode_attn.cuh; non-CUDA builds get stubs from
 * helium_kernels.cpp that return 0 = unsupported). Spec: docs/decode_kernels.md.
 *
 * Conventions
 *  - Every tensor pointer is a DEVICE pointer; every launch goes to the default stream (no sync
 *    inside the calls except the self-test / bench). Return codes: 1 = ok, 0 = unsupported (no CUDA
 *    build / no CUDA device), -1 = invalid arguments or CUDA error.
 *  - Paged KV cache, one K pool and one V pool PER LAYER, each
 *        [num_pages][n_kv_heads][page_size][head_dim]   (row-major, element = bf16 bits or f32)
 *    i.e. element (page p, kv head h, slot s, dim d) is at ((p * n_kv_heads + h) * page_size + s) * head_dim + d.
 *    Token position `pos` of sequence `q` lives in page block_table[q * bt_stride + pos / page_size],
 *    slot pos % page_size. K is stored after the (optional) per-head k RMSNorm and after RoPE.
 *    page_size: power of two in [1, 1024]; head_dim in {16, 32, 64, 128}.
 *  - Query-row batch descriptor (HsfAttnBatch), shared by RoPE, KV append and attention:
 *        kv_len[q]  = number of valid cache tokens of sequence q INCLUDING the rows of this call;
 *        cu_q       = NULL: one row per sequence (decode), row q <-> sequence q at position kv_len[q]-1;
 *                     else [n_seqs+1] row offsets (cu_q[0] = 0, non-decreasing, cu_q[n_seqs] = n_q):
 *                     row r of sequence q (cu_q[q] <= r < cu_q[q+1]) sits at position
 *                     kv_len[q] - (cu_q[q+1] - cu_q[q]) + (r - cu_q[q])  (a chunk appended at the end).
 *    Row r attends to cache positions 0..pos(r) (causal with offset).
 *  - Activation rows (q, k, v, out) are f32 with an explicit row stride in elements (so q/k/v can be
 *    views of one fused qkv projection buffer); head h of row r starts at base + r * stride + h * head_dim.
 */
#pragma once
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

enum { HSF_KV_BF16 = 0, HSF_KV_F32 = 1, HSF_KV_FP8 = 2 };

typedef struct HsfKvCache {
    void* k;                     /* this layer's K pool (layout above) */
    void* v;                     /* this layer's V pool */
    const int32_t* block_table;  /* [n_seqs][bt_stride] page ids, int32 */
    int32_t bt_stride;           /* >= max pages of any sequence */
    int32_t page_size;           /* tokens per page, power of two, 1..1024 */
    int32_t n_kv_heads;
    int32_t head_dim;            /* 16, 32, 64 or 128 */
    int32_t dtype;               /* HSF_KV_BF16, HSF_KV_F32, or HSF_KV_FP8 (e4m3fn) */
    int32_t reserved;
} HsfKvCache;

typedef struct HsfAttnBatch {
    int32_t n_seqs;
    int32_t n_q;                 /* total query rows */
    int32_t max_q;               /* max rows of one sequence (1 for decode); sizes the prefill grid */
    int32_t reserved;
    const int32_t* kv_len;       /* [n_seqs] */
    const int32_t* cu_q;         /* [n_seqs+1] or NULL (decode: n_q == n_seqs) */
} HsfAttnBatch;

/* In-place per-head RMSNorm (if norm_w != NULL: x = w * x / sqrt(mean(x^2) + eps), f32) followed by
 * rotate-half RoPE at each row's position (angle = (float)pos * inv_freq[i], i < head_dim/2;
 * inv_freq [head_dim/2] f32 device, computed by the caller exactly like the CPU model). Used for q. */
int32_t hsf_rope_norm_inplace(float* x, int64_t row_stride, const HsfAttnBatch* b, int32_t n_heads, int32_t head_dim,
                              const float* norm_w, float eps, const float* inv_freq);

/* Writes the rows' K (k-norm if k_norm_w != NULL, then RoPE; fused) and V (copied) into the paged cache
 * at their positions (bf16 caches: round-to-nearest-even). k/v rows: [n_q][n_kv_heads*head_dim] views. */
int32_t hsf_kv_append(const HsfKvCache* c, const HsfAttnBatch* b, const float* k, int64_t k_row_stride,
                      const float* v, int64_t v_row_stride, const float* k_norm_w, float eps, const float* inv_freq);

/* hsf_rope_norm_inplace(q) + hsf_kv_append(k, v) in ONE launch (identical results; decode hot path). */
int32_t hsf_rope_append(float* q, int64_t q_row_stride, int32_t n_heads, const float* q_norm_w, const HsfKvCache* c, const HsfAttnBatch* b,
                        const float* k, int64_t k_row_stride, const float* v, int64_t v_row_stride, const float* k_norm_w, float eps,
                        const float* inv_freq);

/* CUDA Graph capture of the calling thread's current stream (helium_stream.h); used for generation decode steps.
 * hsf_graph_begin: 1 capturing, 0 unsupported (legacy default stream / no CUDA), -1 error.
 * hsf_graph_end: instantiated executable graph handle, 0 if the capture failed (error state cleared; the caller
 * re-runs the work eagerly; nothing captured was executed). hsf_graph_launch replays on the current stream. */
int32_t hsf_graph_begin(void);
uint64_t hsf_graph_end(void);
int32_t hsf_graph_launch(uint64_t exec);
void hsf_graph_free(uint64_t exec);

/* Copies whole pages (all kv heads, K and V) src_pages[i] -> dst_pages[i] of this layer (prefix sharing:
 * fork a sequence by sharing its full pages and copying the partially filled last page). */
int32_t hsf_kv_copy_pages(const HsfKvCache* c, const int32_t* src_pages, const int32_t* dst_pages, int32_t n_pages);

/* Recommended split count for hsf_attn_decode (flash-decoding) given the batch shape and the longest
 * context, for the current device (1..64). */
int32_t hsf_attn_pick_splits(int32_t n_q, int32_t n_heads, int32_t n_kv_heads, int32_t max_kv_len);
/* Workspace bytes for hsf_attn_decode with `num_splits` (0 when num_splits <= 1). */
uint64_t hsf_attn_workspace_bytes(int32_t n_q, int32_t n_heads, int32_t head_dim, int32_t num_splits);

/* Decode attention (any rows, typically 1 per sequence): split-K flash-decoding on CUDA cores, f32
 * softmax/accumulation, GQA (each block loads a K/V tile once for up to 16 query heads of its kv head).
 * q [n_q][n_heads*head_dim] (post norm+RoPE), out [n_q][n_heads*head_dim], lse [n_q][n_heads] natural
 * log (may be NULL). scale = softmax scale (head_dim^-0.5). Rows with pos < 0 give out = 0, lse = -inf. */
int32_t hsf_attn_decode(const HsfKvCache* c, const HsfAttnBatch* b, const float* q, int64_t q_row_stride,
                        float* out, int64_t out_row_stride, float* lse, int32_t n_heads, float scale,
                        int32_t num_splits, void* workspace, uint64_t workspace_bytes);

/* Prefill / chunked attention (requires cu_q unless n_q == n_seqs): BF16 tensor cores (mma.sync
 * m16n8k16, f32 accumulate) on sm_80+ for head_dim 64/128 (q and K/V rounded to bf16, P rounded to
 * bf16 for P.V), else the f32 decode kernel per row. q/out row strides must be multiples of 4. */
int32_t hsf_attn_prefill(const HsfKvCache* c, const HsfAttnBatch* b, const float* q, int64_t q_row_stride,
                         float* out, int64_t out_row_stride, float* lse, int32_t n_heads, float scale);

/* Sampling parameters (helium_core::sample_token semantics, see docs/decode_kernels.md). */
typedef struct HsfSampleParams {
    float temperature;           /* <= 0: greedy (argmax of the raw logits, ties -> lowest id) */
    int32_t top_k;               /* <= 0 or >= vocab: disabled */
    float top_p;                 /* >= 1: disabled */
    float min_p;                 /* <= 0: disabled */
    float repetition_penalty;    /* == 1: disabled; applied once per distinct token of the history */
    int32_t reserved;
    uint64_t seed;               /* Philox4x32-10 key */
} HsfSampleParams;

/* One token per row of logits [n_rows][vocab] (row stride in elements).
 *  hist [n_rows][hist_stride] int32 token history + hist_len [n_rows] (both NULL = no penalty).
 *  stream / step [n_rows] int32 (NULL = row index / 0): the Philox counter is (token quad, stream, step),
 *  so a sequence's draws are reproducible independent of batch composition.
 *  tokens_out [n_rows]; logprob_out [n_rows] (nullable) = log softmax(logits / T)[token] of the RAW
 *  logits (T = 1 for greedy) -- the policy log-prob GRPO needs; logprob_sampled_out (nullable) = log of
 *  the probability the token actually had in the final (penalized, truncated, renormalized)
 *  distribution (0 for greedy); kept_out (nullable) = size of the final candidate set.
 *  block_threads: 0 = default (1024); otherwise a multiple of 32 in [32, 1024]. vocab <= 2^22. */
int32_t hsf_sample(const float* logits, int64_t row_stride, int32_t n_rows, int32_t vocab, const HsfSampleParams* p,
                   const int32_t* hist, int32_t hist_stride, const int32_t* hist_len,
                   const int32_t* stream, const int32_t* step,
                   int32_t* tokens_out, float* logprob_out, float* logprob_sampled_out, int32_t* kept_out,
                   int32_t block_threads);

/* out[r] = log softmax(logits[r] / T)[tokens[r]] (T <= 0 -> 1). Scoring prompts/completions. */
int32_t hsf_token_logprobs(const float* logits, int64_t row_stride, int32_t n_rows, int32_t vocab,
                           const int32_t* tokens, float temperature, float* out);

/* Self-test result slots (hsf_decode_selftest errs_out): errors vs host fp64 references. */
enum {
    HSF_DA_ST_ROPE_Q = 0,        /* q norm+RoPE in place, rel err                               (< 1e-5) */
    HSF_DA_ST_APPEND_K_F32 = 1,  /* K norm+RoPE into an f32 cache, rel err                      (< 1e-5) */
    HSF_DA_ST_APPEND_V_F32 = 2,  /* V into an f32 cache, max abs diff (exact copy)              (== 0)   */
    HSF_DA_ST_APPEND_K_BF16 = 3, /* K into a bf16 cache, rel err (bf16 rounding)                (< 5e-3) */
    HSF_DA_ST_APPEND_V_BF16 = 4, /* V into a bf16 cache vs RNE-rounded v, max abs diff          (== 0)   */
    HSF_DA_ST_DECODE = 5,        /* decode attention (all configs, splits 1/auto/7) rel err     (< 2e-5) */
    HSF_DA_ST_DECODE_LSE = 6,    /* decode lse max abs err                                      (< 1e-4) */
    HSF_DA_ST_SPLIT_CONSIST = 7, /* max |out(splits=1) - out(splits=k)| / max|out|              (< 1e-5) */
    HSF_DA_ST_PREFILL_SIMT = 8,  /* chunked prefill through the f32 kernel, rel err             (< 2e-5) */
    HSF_DA_ST_PREFILL_MMA = 9,   /* chunked prefill tensor cores vs bf16-q ref, rel err (-1 n/a)(< 1e-2) */
    HSF_DA_ST_PREFILL_LSE = 10,  /* tensor-core prefill lse abs err (-1 n/a)                    (< 1e-3) */
    HSF_DA_ST_PAGE_COPY = 11,    /* page copy mismatching elements                              (== 0)   */
    HSF_DA_ST_PHILOX_KAT = 12,   /* Philox4x32-10 known-answer failures                         (== 0)   */
    HSF_DA_ST_GREEDY_BAD = 13,   /* greedy token != argmax (ties -> lowest id)                  (== 0)   */
    HSF_DA_ST_KEPT_BAD = 14,     /* final candidate-set size != reference (top-k/top-p/min-p)   (== 0)   */
    HSF_DA_ST_OUTSIDE = 15,      /* sampled token outside the reference candidate set           (== 0)   */
    HSF_DA_ST_TOKEN_MISMATCH = 16,/* token != reference Gumbel-max token (same Philox stream)   (< 3)    */
    HSF_DA_ST_LOGPROB = 17,      /* max abs err of logprob / logprob_sampled                    (< 1e-4) */
    HSF_DA_ST_TOKEN_LOGPROB = 18,/* hsf_token_logprobs max abs err                              (< 1e-4) */
    HSF_DA_ST_CHI2_Z = 19,       /* sampling histogram chi-square z-score vs exact probs        (< 5)    */
    HSF_DA_ST_DETERMINISM = 20,  /* re-run with same seed differs (count)                       (== 0)   */
    HSF_DA_ST_ALL_PASS = 21,     /* 1.0 if every check above passed */
    HSF_DA_ST_N = 22
};

/* Runs every kernel on random data against host fp64 references; errs_out[HSF_DA_ST_N]. */
int32_t hsf_decode_selftest(uint64_t seed, float* errs_out);
/* Times (ms per call, averaged over iters after a warm-up), bf16 cache, page_size 16:
 * ms_out[8] = { kv append (n_seqs rows), decode attention auto splits (ctx_len each), decode attention
 *               1 split, q norm+RoPE, prefill attention (n_seqs x prefill_len rows after ctx_len),
 *               sample top-k/top-p/min-p/penalty (n_seqs x vocab), greedy sample, token logprobs };
 * -1 = skipped. */
int32_t hsf_decode_bench(int32_t n_seqs, int32_t ctx_len, int32_t n_heads, int32_t n_kv_heads, int32_t head_dim,
                         int32_t prefill_len, int32_t vocab, int32_t iters, float* ms_out);

#ifdef __cplusplus
}
#endif
