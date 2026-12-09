# Helium GPU inference kernels — paged KV cache, decode / prefill attention, sampling (v1)

Files: `crates/helium-kernels/cpp/helium_decode_api.h` (C ABI), `helium_decode_attn.cuh` (kernels, host
orchestration, fp64 references, self-test body — shared with the CPU simulator), `helium_decode.cu`
(translation unit: `extern "C"` wrappers + benchmark), stubs in `helium_kernels.cpp` (non-CUDA builds
return 0 = unsupported), Rust wrapper `helium_kernels::decode_gpu` (end of `src/lib.rs`).
Verification: `scripts/check_cuda.sh` (clang sm_80 + sm_75), `scripts/sim_decode.sh` (CPU warp simulator),
`helium_kernels::decode_gpu::decode_selftest` / `decode_bench` on a pod.

Target: Qwen3-MoE generation for GRPO rollouts and `helium serve` — GQA, head_dim 128 (16/32/64 also
supported for tiny test models), q/k per-head RMSNorm before rotate-half RoPE, vocab ~152k.

## Conventions
- All tensors are DEVICE pointers; launches go to the default stream; calls do not synchronize.
  Return codes: `1` ok, `0` unsupported (no CUDA build / device), `-1` invalid arguments / CUDA error.
- Activations are f32 with explicit row strides (elements), so q/k/v can be views into one fused
  `[rows, (H + 2·KVH)·hd]` projection buffer. Head `h` of row `r` starts at `base + r·stride + h·hd`.

## KV cache: paged (chosen over contiguous-per-sequence)
- One K pool and one V pool **per layer**: `[num_pages][n_kv_heads][page_size][head_dim]`, element bf16
  (`HSF_KV_BF16`, RNE rounding on write) or f32 (`HSF_KV_F32`). Element `(page p, kv head h, slot s, dim d)`
  is at `((p·KVH + h)·page_size + s)·head_dim + d`. `page_size` is a power of two ≤ 1024 (16 recommended).
- Block table `int32 [n_seqs][bt_stride]`: token `pos` of sequence `q` is in page
  `block_table[q·bt_stride + pos / page_size]`, slot `pos % page_size`. Rows of the table are in the order
  of the call's sequences (the caller re-uploads the table when the batch changes).
- K is stored after k-RMSNorm and RoPE (same as the CPU `KvCache`); V raw.
- Why paged: GRPO generates G completions per prompt with very different lengths; pages avoid reserving
  `max_len` per sequence and allow **prefix sharing** — `KvPageTable::fork(src, n)` shares the prompt's full
  pages (refcounted; they are never written again since appends only touch positions ≥ len) and copies the
  partially filled last page (`hsf_kv_copy_pages`, once per layer). The prompt is prefilled once.
- Host bookkeeping: `decode_gpu::KvPageTable` (alloc / grow / fork / free / block_table / kv_lens; pure CPU,
  unit-tested). Device storage: `decode_gpu::PagedKvCudaCache` (per-layer pools, `view(layer, bt, stride)`).

## Query-row batch descriptor (`HsfAttnBatch`) — shared by RoPE, append and attention
- `kv_len[q]`: number of valid cache tokens of sequence `q` **including the rows of this call**.
- `cu_q == NULL` → decode: `n_q == n_seqs`, row `q` is sequence `q` at position `kv_len[q] − 1`.
- else `cu_q[n_seqs+1]` row offsets: row `r` of sequence `q` sits at
  `kv_len[q] − (cu_q[q+1] − cu_q[q]) + (r − cu_q[q])` (a chunk appended at the end; empty sequences allowed).
- Row `r` attends to positions `0..pos(r)` (causal with offset). `max_q` = longest chunk (prefill grid).
- Typical step: `kv_len += rows` → q/k/v projection → `hsf_rope_norm_inplace(q)` → `hsf_kv_append(k, v)` →
  `hsf_attn_decode` (or `hsf_attn_prefill`) → o_proj.

## Kernels / C ABI
| function | what |
|---|---|
| `hsf_rope_norm_inplace(x, stride, b, H, hd, norm_w?, eps, inv_freq)` | per-head RMSNorm (`w·x/sqrt(mean x²+eps)`, f32) + RoPE in place (q). Warp per (row, head). |
| `hsf_kv_append(c, b, k, ks, v, vs, k_norm_w?, eps, inv_freq)` | fused k-norm + RoPE + cache write of K, V copy. Warp per (row, kv head). |
| `hsf_kv_copy_pages(c, src, dst, n)` | page copies (K and V) for forks. |
| `hsf_attn_pick_splits(n_q, H, KVH, max_kv_len)` / `hsf_attn_workspace_bytes(n_q, H, hd, S)` | flash-decoding split heuristic (≈4 blocks/SM, ≥256 keys/split, ≤64) / workspace `n_q·H·S·(hd+2)·4` B (0 for S=1). |
| `hsf_attn_decode(c, b, q, qs, out, os, lse?, H, scale, S, ws, ws_bytes)` | split-K decode attention, any rows. |
| `hsf_attn_prefill(c, b, q, qs, out, os, lse?, H, scale)` | chunked prefill: tensor cores on sm_80+ (hd 64/128), else the decode kernel. |
| `hsf_sample(logits, stride, rows, V, p, hist?, hstride, hist_len?, stream?, step?, tok, lp?, lp_sampled?, kept?, threads)` | GPU sampling + log-probs. |
| `hsf_token_logprobs(logits, stride, rows, V, tokens, T, out)` | `log softmax(logits/T)[token]` (scoring). |
| `hsf_decode_selftest(seed, errs[22])`, `hsf_decode_bench(...)` | pod verification / timing. |

- RoPE: `angle = (float)pos · inv_freq[i]` in f32, `cosf/sinf` (precise), rotate-half. `inv_freq [hd/2]` is
  supplied by the caller (device buffer, computed like `helium_moe::model::rope_inv_freq`), so any RoPE
  variant that only changes frequencies works without kernel changes.
- Decode attention (`da_decode_kernel<HD, GB, CT>`): block = 128 threads per (row, kv head, chunk of ≤ GB
  query heads, split), GB ∈ {4, 8, 16} (larger GQA groups → several head chunks). Per 64-key tile: page
  offsets → K staged into smem as f32 (padded rows, conflict-free float4), scores `Q·Kᵀ` for all heads of
  the group (each K row read from HBM once per group), online softmax in fp32 (exp2 domain, one warp per
  head), `O += P·V` with V streamed from global (coalesced per key row). Splits write unnormalized
  partials + (m, l) to the workspace; `da_combine_kernel` merges them (fp32). Output `[n_q][H·hd]`, lse
  `[n_q][H]` natural log. Rows with `pos < 0` → out 0, lse −inf.
- Prefill (`da_prefill_mma_kernel<HD, CT>`): block = 4 warps per (64-row query tile of one sequence, head),
  heavy tiles first. Q tile → bf16 fragments in registers; K/V 64-key tiles gathered from pages into smem as
  bf16; `S = QKᵀ`, `O += PV` with `mma.sync.m16n8k16` (bf16 in, fp32 accumulate), causal mask
  `key ≤ pos(row)` (handles chunk offsets not multiple of 64), FlashAttention-2 online softmax.
  Precision: q, K/V (f32 caches) and P are rounded to bf16 (rel err ~1e-3 vs fp64); the fp32 decode kernel
  is exact to ~1e-7.

## Sampling semantics (`hsf_sample`) — `helium_core::sample_token` order
1. Greedy if `temperature ≤ 0`: argmax of the **raw** logits (ties → lowest id; no penalty), `lp` =
   log softmax(logits)[tok], `lp_sampled` = 0.
2. Repetition penalty (if `≠ 1` and a history is given): for each **distinct** token of
   `hist[r][0..hist_len[r])` (caller chooses the window; CPU uses the last 128): `l > 0 ? l / rp : l · rp`.
   (CPU `sample_token` applies the factor once per *occurrence*; GPU follows HF: once per token.)
3. `z = l' · (1/T)`. NaN logits → −inf.
4. Total order: z descending, then token id ascending (ties are resolved deterministically).
5. top-k (`0 < k < V`): exactly the first k of the order (radix select over 64-bit keys `(ord(z), ~id)`).
6. min-p: keep `z − z_max ≥ ln(min_p)` (= `p ≥ min_p·p_max`).
7. top-p (`< 1`): masses `exp(z − z_max)` in 2⁴⁰ fixed point (deterministic integer sums); target =
   `top_p ·` mass(top-k set) (CPU: probs normalized over the top-k set); keep the shortest prefix of the
   min-p survivors (in order) whose mass reaches it; if they never do, keep all survivors.
8. Draw: Gumbel-max over the kept set, `argmax(z − z_max − log(−log u))`, u from Philox4x32-10 with key =
   `seed`, counter = `(token / 4, stream[r] (default r), step[r] (default 0), 0x48534631)`, lane = token % 4,
   `u = (bits>>8 + 0.5)·2⁻²⁴`. Same (seed, stream, step) → same token regardless of batch composition.
   Distributionally identical to the CPU inverse-CDF draw (not bit-identical to the CPU RNG).
9. Outputs: `tok`; `lp` = log softmax(**raw** logits / T)[tok] — the policy log-prob GRPO compares against
   the trainer's `log_softmax(logits / T)`; `lp_sampled` = log-probability within the final distribution;
   `kept` = final set size. Block per row (1024 threads), ~6–10 passes over the row (L2-resident).
   Limits: `V ≤ 2²²`; with a penalty `V ≤ 327680` (shared-memory bitmap).

## Verification (all local, no GPU)
- `scripts/check_cuda.sh`: clang CUDA frontend, sm_80 and sm_75, `-Wall` (extra stub decls in
  `cuda_check/decode_stubs.h`).
- `scripts/sim_decode.sh`: CPU warp simulator (every CUDA thread a std::thread; `__syncthreads`, shuffles,
  shared atomics, `mma.sync` with PTX fragment layouts) running the real kernels, host orchestration and
  the real self-test body vs fp64 references: append + k-norm + RoPE (bf16 / f32), q RoPE, decode across
  lengths {1, 3, 5, 17, 40, 64, 65, 129, 200, 300, 777}, GQA groups 2 / 4 / 20 (head chunking), head_dim
  16 / 64 / 128, page sizes 4 / 8 / 16, shuffled page tables, splits 1 / auto / k; chunked prefill with
  offsets on both paths; page copy; Philox known answers; greedy ties; exact top-k (incl. ties) / top-p /
  min-p sets; repetition penalty with duplicate history; log-probs; chi-square distribution test;
  determinism; edge cases (empty chunk sequence, rows without keys, top-k = 1). Mutation-checked (each
  injected bug — missing rescale, off-by-one mask, RoPE sign, ignored penalty, wrong Philox lane, dropped
  split, reversed tie order, top-p target — makes it fail).
- Pod: `decode_gpu::decode_selftest(seed)` (same body; 1024-thread sampling blocks, 20000-draw chi-square)
  and `decode_bench(n_seqs, ctx, H, KVH, hd, prefill_len, vocab, iters)`.

## Expected performance (A100-80GB estimates, to be measured with `decode_bench`)
- Decode attention is HBM-bound: bytes = Σ ctx · KVH · hd · 2 (K+V) · 2 B. Qwen3-30B-A3B (KVH 4, hd 128,
  48 layers), 64 sequences × 2k context: 268 MB/layer-step → ~0.2–0.3 ms/layer at 60–80 % of 1.5–2 TB/s
  (≈10–15 ms per token step for all layers). The SIMT score/PV math is ~8 flop/B for GQA 8 — near the
  fp32 ridge, so expect 50–70 % of bandwidth; a tensor-core decode variant is the next step if profiling
  shows compute-bound behaviour (GQA 16, e.g. Qwen3-235B).
- Prefill: mma path ~same efficiency as the training forward kernel (tens of TFLOP/s bf16); page gather
  adds one indirection per key row.
- Sampling: ~10 L2 passes over 64 × 152k × 4 B ≈ 39 MB → ~0.1–0.3 ms per step; greedy ≈ 2 passes.
- Append / RoPE: negligible (µs).

## Known limitations / risks
- Not yet run on real hardware: compile-checked with clang (not nvcc) and simulated; nvcc may flag
  register pressure (decode GB = 16: 8 score + 16 PV accumulators per thread, fine) or warnings.
- Decode kernel stages only K in smem; V is read from global per key (coalesced 256 B rows); no
  cp.async double buffering yet. Prefill keeps one K/V tile in flight (like the training kernel).
- Prefill fallback (sm < 80 or hd 16/32) recomputes each row independently (O(rows · ctx) reads).
- `pos0 < 0` (kv_len smaller than the chunk) is a contract violation: the tensor-core prefill leaves those
  rows untouched, the decode kernel treats negative positions as rows without keys.
- No sliding window / ALiBi / YaRN (rejected by the config loader anyway). Block table and page ids are
  not bounds-checked on the device.
