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

## Generation: CUDA Graphs for decode steps (v2)

Decode at batch 1 was launch-bound (~25 launches per layer on the legacy stream, synchronous metadata uploads).
Design (`gpu/generate.rs`, `helium_decode.cu`; stream infrastructure in `helium_stream.h`):

* **Streams**: every op runs on the per-device non-blocking stream (`set_device` makes it current); decode
  kernels launch on `DA_STREAM = hsf_get_stream()`.
* **Device-side step metadata**: per partition one i32 block `GenPart::meta` =
  `[kv_len: S][tokens: S][stream: S][step: S][block table: S * bt_stride]` (S = max sequences). A decode step
  uploads its used prefix with ONE stream-ordered copy per partition; the embedding reads tokens, attention reads
  kv_len / block table, the sampler reads stream / step from it, so the captured work has fixed arguments.
* **Graphs**: per partition, the embedding (partition 0) + all its layers are captured with
  `cudaStreamBeginCapture(ThreadLocal)` into one executable graph keyed by (rows, attention splits, LoRA on).
  First sighting of a key runs eagerly (warm-up: lazy cuBLAS handles / attributes), the second captures (and
  launches the captured graph), later steps replay. Failed captures fall back to eager execution permanently
  for that key. Final norm + lm_head + sampling stay eager (sampler parameters are launch arguments).
* **Multi-GPU**: one graph per partition device; between partitions `stream_wait` (event) + async peer copy of
  the residual rows on the receiving device's stream, then that partition's graph - no host round trip until the
  single (tokens, logprobs) readback per step.
* **Batch composition**: with graphs, finished sequences stay in the decode batch (their tokens are discarded)
  until at most half of the rows are live, so retirements do not trigger a new capture every step. Outputs are
  identical (host test `lagged_batch_composition_matches_compacting_decode`).
* **Fused op**: q RMSNorm+RoPE and K/V norm+RoPE+append in one kernel (`hsf_rope_append`, covered by the decode
  self-test and simulator).
* Switches: `HSF_GRAPHS=0` (eager decode), `HSF_STREAMS=0` (legacy stream; no graphs), `HSF_PROF` disables graphs.

Pod measurement commands (after `cargo build --release --no-default-features --features cuda -p helium-cli &&
cargo build --release --no-default-features --features cuda -p helium-moe --example qwen3moe_gpu`):

```
G=./target/release/examples/qwen3moe_gpu; H=./target/release/helium
# 30B, one GPU: graphs vs eager, batch 1 / 8 / 32 / 64
for n in 1 8 32 64; do for g in 1 0; do HSF_GRAPHS=$g $G generate --model /workspace/models/model.hsfq --n-prompts $n --prompt-len 32 --max-new 256 | tail -1; done; done
HSF_GRAPHS=1 $H moe generate --backend cuda --model /workspace/models/model.hsfq --prompt "Write a Rust function that reverses a string." --max-new 256 --temperature 0 --no-think
$G generate --model /workspace/models/model.hsfq --group 8 --max-new 128 --temperature 1   # GRPO-style group
# 235B, two GPUs (split 47/47)
for g in 1 0; do HSF_GRAPHS=$g $G generate --model /workspace/models/model.hsfq --devices 0,1 --split 47,47 --n-prompts 1 --prompt-len 32 --max-new 256 | tail -1; done
# correctness: eval ppl unchanged, kernels / selftests
$G kernels | tail -2; $G selftest --devices 0,0 --split 2,2 | tail -1
$H moe eval --backend cuda --model /workspace/models/model.hsfq --text /workspace/eval.txt --ctx 2048 --max-windows 8 --batch 1 --prompt "The capital of France is" --raw --max-new 24
```

---

## Blackwell (`sm_120`) & Hopper (`sm_90`) Follow-Up Optimizations

Following the L40S pass, the remaining NF4 MoE training bottleneck (scalar SMEM loads + L2 thrashing on `down`/`gate_up_bwd`) and dense 1B pretraining bottlenecks were addressed:

1. **v2 `ldmatrix` NF4 GEMMs + L2-locality grid swap `(n_tiles, row_tile)`**: Eliminated 32× HBM re-reads of `A` on `down(FWD)` and `gate_up_bwd(GU)` (**2.05×–2.39×** speedup, bit-exact `max|v2-v1| = 0.0`).
2. **Warp-shuffle register NF4 LUT (`__shfl_sync`) + XOR-swizzled 48 KB SMEM (`BM=64`) + native GPU SASS auto-detection** (`crates/helium-kernels/build.rs`):
   - **RTX 5090 (`sm_120`)**: **136–161 TFLOP/s** (**65–77%** of 5090 BF16/FP32-acc peak).
   - **RTX PRO 6000 Blackwell (`sm_120`)**: **230.7 TFLOP/s** `dense_bwd`, **213.9 TFLOP/s** `dense_fwd`, **196.6 TFLOP/s** 235B MoE `gate_up_bwd`, **181.2 TFLOP/s** `gate_up`, **177.2 TFLOP/s** `down`.
3. **2-GPU GPipe micro-batch overlap (`--micro-batches 4`)** on **Qwen3-235B-A22B (`2× RTX PRO 6000`)**: **956 → 1,118 tok/s (+17%)** at `70.9 / 72.0 GiB` VRAM per GPU.
4. **Dense 1B Pretraining (`helium_cuda_trainer.cuh`)**: Added true BF16 mixed-precision GEMMs, chunked `lm_head` + in-place CE, GPU `--grad-checkpoint`, and P2P multi-GPU DDP (`--devices 0,1`), reaching **62,568 tok/s** on **2× H100 80GB HBM3 (SXM5)**.

