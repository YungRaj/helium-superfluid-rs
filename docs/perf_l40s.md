# Qwen3-30B-A3B NF4 performance pass (L40S, sm_89, 48 GB)

Model: Qwen3-30B-A3B NF4 (`model.hsfq`), 48 layers, 128 experts top-8, LoRA r=16 on q,k,v,o (zero adapters
unless stated). Commands: `qwen3moe_gpu generate --model M --n-prompts N --prompt-len 32 --max-new 64` (generated
tok/s, includes prefill), `qwen3moe_gpu train-bench --model M --batch 1 --seq 2048`, `helium moe eval --ctx 2048
--max-windows 8 --batch 1` on `cat README.md docs/*.md`.

| metric | before | after |
|---|---|---|
| decode, 1 sequence (greedy) | 15.3 tok/s | **92 tok/s** |
| decode, 8 sequences | 97.6 tok/s | **360 tok/s** |
| decode, 32 sequences | 319 tok/s | **623 tok/s** |
| decode, 64 sequences | – | **839 tok/s** |
| train-bench (b1 x 2048, LoRA qkvo) | 2203 tok/s | **3420-3520 tok/s** (identical losses) |
| `helium moe generate` 1 seq / `--n 2` | 15.8 / 30.8 tok/s | 103.7 / 177.3 tok/s |
| `helium moe sft` (seq 512) | ~142 tok/s | ~350 tok/s |
| eval / prefill (ctx 2048) | 8435 tok/s | 9201-9231 tok/s |
| eval perplexity | 12.4152 | 12.4152 (unchanged, same completion text) |

Full pod re-validation (kernels, moe-selftest x4, gen-tiny, dense-selftest, cli-smoke, hf-eval/generate/
train-bench/sft/grpo/serve): `artifacts/pod_validate/2026-12-09T0957Z_q30b_perf.log`, no failures.

## What was slow and what changed

Profiling: no nsys on the pod and no perf-counter permission for ncu, so `HSF_PROF=1` was added to
`CudaBackend` (synchronizes after every backend op and prints per-op wall time at exit; zero cost when unset).

Decode (`M` = rows <= 8 per step) was dominated by kernels that had almost no parallelism, not by bandwidth:

* **LoRA** used the 64x64 SIMT `ql_sgemm`: `x A^T` with M=1, r=16, K=2048 ran as ONE block. Now
  `ql_lora_a_small_kernel` (one block per rank row, deterministic smem reduction) + `ql_lora_b_small_kernel`.
  Training-sized LoRA (M > 8) goes through cuBLAS FP32 SGEMM (`hsf_lora_fwd/bwd`; SIMT fallback without a handle).
* **Router logits** (same SIMT GEMM, 2 blocks for T=1): `moe_router_small_kernel` (warp per expert, bf16 rows,
  T <= 64 in 8-row chunks).
* **MoE experts**: the grouped tensor-core GEMM ran one 64-row tile per (expert, column block) with 1 valid row.
  New fp32 expert GEMVs for P = T*k <= 256: `moe_gu_gemv_kernel` (gate+up+SwiGLU fused) and
  `moe_down_gemv_kernel` over expert tiles of <= 8 rows (tile offsets with bm=8), plus `moe_route_small_kernel`
  (top-k + counts + offsets + stable scatter in ONE block instead of 4 launches). The backward always rebuilds its
  own tile offsets, so a GEMV forward can be followed by the GEMM backward.
* **lm_head**: cuBLAS picked a ~3.4 ms kernel for N=1 (151936 x 2048 bf16); C <= 8 rows now use the bf16 GEMV
  (0.86 ms, near bandwidth).
* **GEMV memory access**: lanes now own 8 consecutive NF4 codes per 256-column step, so the warp's weight and
  activation loads are fully coalesced (was: 32 codes = 16 B per lane, activation float4 loads 128 B apart).
  The dense GEMV also handles up to 64 rows (8-row chunks) - this is what lifted batched decode.
* **Generation residual stream in place** (slot 0): two device copies per layer and step removed.

Training (b1 x 2048) per-op profile was MoE fwd 2.6 ms + MoE bwd 4.4 ms + attention bwd 2.8 ms per layer, with a
full recomputation forward in the backward:

* **Attention backward dK/dV**: one block per (key tile, kv head) = 128 blocks for 4 kv heads (most SMs idle,
  causal imbalance). The GQA group is now split across blocks into per-slice partials (process-cached scratch)
  summed in a fixed order (deterministic): 2.76 -> 1.9 ms per layer.
* **Activation / MoE-state caches** (`Part::moe_cache`, `Part::act_cache`): allocated lazily by the first
  `forward_backward` from memory left after loading (keeps min(6 GiB, VRAM/8) free; `HSF_MOE_CACHE=0`,
  `HSF_ACT_CACHE=0`, `HSF_MOE_CACHE_RESERVE_GB`), each sparse layer keeps its forward MoE workspace (stride
  omits the backward-only `dxp`, which overlaps the next, already finished, layer) and its attention/LoRA
  activations, so the backward skips recomputation for cached layers. Dropped automatically when generation
  needs the memory for its KV cache. Bit-identical losses vs. recompute.
* Grouped MoE GEMMs use 128-row tiles when P >= 8192 (neutral on L40S, kept: halves dequant work per row).

## Remaining bottlenecks

* Training: the grouped NF4 MoE GEMMs (~2.5 ms fwd / ~4.4 ms bwd per layer at 16k assignments, ~60-70 TFLOP/s)
  are now >60% of a step. They use scalar `ld.shared` fragment loads, register double buffering with a single
  smem stage and 2 barriers per k-step; the BWD modes read the B tile transposed with 16-bit loads. A
  cp.async multi-stage pipeline with ldmatrix(.trans) and pre-gathered bf16 activations is the next step (the
  CPU warp simulator would need ldmatrix support). Attention backward (~1.9 ms) is next.
* Decode at batch 1 (~11 ms/token) is now launch-bound (~25 launches per layer on the legacy default stream,
  synchronous H2D uploads per step). CUDA Graphs need the kernels on a capturable (non-legacy) stream and
  device-side step metadata; the attention split count (host-chosen from max KV length) would key the graph.
* Expert LoRA (`--targets ...,experts`) still uses the grouped GEMM path at decode.
