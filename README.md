# Helium Superfluid (`hsf`)

A **zero-external-crate, pure Rust + C++20** full-stack LLM pretraining, post-training, OpenAI-compatible serving, and autonomous agentic AI framework. Built from scratch without PyTorch, Python runtime dependencies, or third-party Rust crates—only `std`, C++20, Apple Metal/Accelerate, NVIDIA CUDA/cuBLAS, and Google TPU PJRT.

---

## Table of Contents

- [Architecture Overview](#architecture-overview)
- [Workspace Crates](#workspace-crates)
- [Compute Backends](#compute-backends)
- [Model Presets & Quantization](#model-presets--quantization)
- [End-to-End Training & Post-Training Pipeline](#end-to-end-training--post-training-pipeline)
- [Qwen3-MoE QLoRA Workflow (`helium moe`)](#qwen3-moe-qlora-workflow-helium-moe)
- [Corpus Sourcing & RunPod GPU Orchestration](#corpus-sourcing--runpod-gpu-orchestration)
- [Autonomous Agent Runtime & OpenAI Server](#autonomous-agent-runtime--openai-server)
- [CLI Reference](#cli-reference)
- [Measured Benchmarks & Verification](#measured-benchmarks--verification)
- [Engineering Roadmap](#engineering-roadmap)

---

## Architecture Overview

Helium Superfluid unifies tokenization, sharded memory-mapped pretraining, supervised fine-tuning (SFT), LoRA adaptation, preference alignment (DPO/SimPO), verifiable reinforcement learning (GRPO), `Q8_0` quantized inference, OpenAI-compatible HTTP/SSE serving, and a sandboxed coding agent in a single Rust workspace:

```mermaid
flowchart TB
    subgraph DATA["1 · Corpus & Tokenization"]
        direction LR
        CORPUS["prep_corpus.rs + gen_sft.rs<br/>FineWeb-Edu, CodeAlpaca, GSM8K,<br/>Git repos & grounded tool traces"]
        TOK["helium tokenize<br/>Byte-Level BPE (.hsftok)"]
        SHARDS["helium prepare<br/>Sharded .bin datasets<br/>(held-out val shard)"]
        CORPUS --> TOK --> SHARDS
    end

    subgraph TRAIN["2 · Pretraining & Post-Training (helium-train)"]
        direction LR
        PRE["helium train<br/>Causal LM + AdamW +<br/>.metrics.jsonl + .best.hsf"]
        SFT["helium sft / lora<br/>Assistant-only loss masking<br/>(user & tool_result masked)"]
        RL["helium dpo / grpo-agent<br/>SimPO preference alignment &<br/>KL-anchored verifiable RL"]
        PRE --> SFT --> RL
    end

    subgraph RUNTIME["3 · Quantized Inference, Serving & Agentic Loop"]
        direction LR
        Q8["Q8_0 QuantizedTransformer<br/>(~3.2x smaller RAM)"]
        SERVE["helium serve<br/>OpenAI /v1/chat/completions<br/>SSE + tool_calls"]
        AGENT["helium agent / chat<br/>ReAct loop + SKILL.md +<br/>sandboxed workspace tools"]
        Q8 --> SERVE
        Q8 --> AGENT
    end

    SHARDS --> PRE
    RL --> Q8

    classDef data fill:#e8f1ff,stroke:#2563eb,color:#172554
    classDef train fill:#e8f8ee,stroke:#15803d,color:#052e16
    classDef runtime fill:#fff7dc,stroke:#b45309,color:#451a03
    class CORPUS,TOK,SHARDS data
    class PRE,SFT,RL train
    class Q8,SERVE,AGENT runtime
```

### Crate Dependency Graph

```mermaid
flowchart LR
    K["helium-kernels<br/>(C++20 / Metal / CUDA / TPU)"] --> C["helium-core<br/>(Transformer, MoE, Q8_0, LoRA, AdamW)"]
    T["helium-tokenizer<br/>(Byte-Level BPE + ChatML/FIM)"] --> TR["helium-train<br/>(Pretrain, SFT, DPO, GRPO)"]
    C --> TR
    C --> S["helium-serve<br/>(OpenAI HTTP/SSE + tools)"]
    T --> S
    C --> A["helium-agent<br/>(ReAct loop + SKILL.md + tools)"]
    T --> A
    TR --> CLI["helium-cli<br/>(unified `helium` binary)"]
    S --> CLI
    A --> CLI
```

---

## Workspace Crates

| Crate | Purpose | Key Implementations |
| :--- | :--- | :--- |
| **`crates/helium-kernels`** | Native compute engine (C++20 + FFI) | `std::latch` C++20 `ThreadPool` (capped at 16 threads to prevent Linux futex contention), fused `RMSNorm`, `RoPE`, `SwiGLU`, online-softmax FlashAttention-style `Causal GQA` (fwd/bwd), `CrossEntropy` with `ignore_index`, `Q8_0` quantization/SGEMM, Apple Metal/Accelerate/NEON, NVIDIA CUDA/cuBLAS, Google TPU PJRT |
| **`crates/helium-tokenizer`** | Zero-dep Byte-Level BPE | `BpeTokenizer::train`, `.hsftok` binary format, HuggingFace `tokenizer.json` loader (`Tokenizer::load_auto`), ChatML (`<|im_start|>`, `<|im_end|>`), reasoning (`<|thought|>`, `<|/thought|>`), tool calls (`<|tool_call|>`, `<|/tool_call|>`, `<|tool_result|>`, `<|/tool_result|>`), and Fill-in-the-Middle (`<|fim_prefix|>`, `<|fim_middle|>`, `<|fim_suffix|>`) |
| **`crates/helium-core`** | Model architecture & optimizer | Pre-RMSNorm Decoder-Only `Transformer`, GQA, QK-Norm, NTK-aware RoPE scaling (`effective_rope_theta`), `MoeLayer` (top-$k$ routing + load-balance aux loss), `QuantizedTransformer` (`Q8_0`), `LoraAdapter` (`HSFLORA1` binary save), `AdamW` with cosine schedule & grad clipping, `KvCache`, `SamplerConfig` (Top-K, Top-P, Min-P, repetition penalty), `.hsf` checkpoints, and `--safetensors` + `config.json` loader |
| **`crates/helium-train`** | Training & alignment algorithms | `TokenDataset`, `MmapTokenDataset`, `ShardedMmapDataset` (with held-out validation shard), `SftDataset` (strictly masks system/user/`<|tool_result|>` tokens), `train_pretrain` (`.metrics.jsonl` + `.best.hsf`), `train_sft`, `train_lora`, `train_dpo` (SimPO preference optimization), `train_grpo` / `train_grpo_agent` (verifiable RL with `--sft-anchor` KL penalty) |
| **`crates/helium-serve`** | OpenAI-compatible HTTP/1.1 server | `GET /health`, `GET /v1/models`, `POST /v1/completions`, `POST /v1/chat/completions` (streaming SSE + non-streaming JSON), `format_chatml_with_tools` schema injection, resilient `extract_serve_tool_call` (`tool_calls` JSON extraction), and `ServeModel` (`Fp32` / `Q8`) |
| **`crates/helium-agent`** | Autonomous coding & REPL runtime | `InferModel` generic `generate_text` / `run_agent` / `run_repl`, KV-cache context compaction, `load_skills` (`SKILL.md` directory loader), resilient `<|tool_call|>` parser, and workspace-jailed tools (`read_file`, `write_file`, `edit_file`, `list_dir`, `grep_search`, `find_files`, `run_command`) |
| **`crates/helium-cli`** | Unified CLI binary (`helium`) | Subcommands for tokenization, shard preparation, pretraining, SFT, LoRA, DPO, GRPO, serving, generation, agent execution, interactive chat, eval, and benchmarking; `helium moe ...` for Qwen3-MoE QLoRA |
| **`crates/helium-moe`** | Qwen3-MoE QLoRA runtime | HF config / streaming safetensors loader, NF4 quantization, `.hsfq` format, CPU reference + f64 autodiff check, LoRA + PEFT export, GPU trainer (`GpuQwen3Moe`: multi-GPU layer split, batched paged-KV generation) with a CPU host-emulation backend |

---

## Compute Backends

Select a backend at compile time or runtime via `--backend <auto|cpu|metal|cuda|tpu>`:

| Backend | Build Flag | Acceleration Path |
| :--- | :--- | :--- |
| **Apple Silicon (Default on macOS)** | `cargo build --release` | Apple Metal GPU (`helium_metal.mm`) + Apple `Accelerate` BLAS + ARM NEON SIMD + C++20 thread pool |
| **NVIDIA CUDA** | `cargo build --release --no-default-features --features cuda` | CUDA kernels + `cuBLAS` with `CUBLAS_TF32_TENSOR_OP_MATH` and up to `12 GB` VRAM weight caching (`helium_cuda.cu`) |
| **Google TPU (PJRT)** | `--backend tpu` | PJRT C API bridge (`helium_tpu.cpp`) |
| **Pure CPU** | `--backend cpu` | Multi-threaded C++20 `ThreadPool` (`--threads <N>`) |

---

## Model Presets & Quantization

Built-in presets in `ModelConfig` (`crates/helium-core/src/config.rs`):

| Preset | Layers | Hidden Dim | FFN Dim | Heads (Q / KV) | Max Seq Len | Notes |
| :--- | ---: | ---: | ---: | ---: | ---: | :--- |
| `nano` | 4 | 256 | 688 | 8 / 2 | 1,024 | ~5M params; fast local smoke tests & CI |
| `small` | 12 | 768 | 2,048 | 12 / 4 | 4,096 | ~81.8M params; `312 MB` FP32 → **`96.4 MB` `Q8_0`** |
| `moe-small` | 8 | 512 | 1,024 | 8 / 2 | 4,096 | 8-expert MoE, top-2 active per token |
| `medium` | 16 | 1,024 | 2,816 | 16 / 4 | 4,096 | Mid-size dense coding/reasoning model |
| `coder-1b` | 22 | 2,048 | 5,632 | 32 / 4 | 8,192 | ~1.04B params (`~3.7–4.1 GB` FP32 → `~1.05 GB` `Q8_0`) |

### `Q8_0` Quantized Inference (`--quantize q8`)
`QuantizedTransformer` quantizes linear projection weights to 8-bit blocks (`Q8Linear`) on load and frees FP32 tensors immediately, reducing RAM usage by **~3.2×** and accelerating local Metal/CPU decoding in `helium generate`, `helium agent`, and `helium serve`.

---

## End-to-End Training & Post-Training Pipeline

### 1. Local Quick Start

```bash
# Build release binary (Apple Metal/Accelerate on macOS, CPU on Linux)
cargo build --release

# Run all workspace unit tests
cargo test --workspace --release

# Benchmark training throughput
./target/release/helium bench --preset nano --steps 5
```

### 2. Tokenize, Prepare Shards, & Pretrain

```bash
# Train a Byte-Level BPE tokenizer on a balanced sample of every source under --data
# (incremental BPE: ~0.6s for 8k merges on 16 MB)
./target/release/helium tokenize --data ./corpus --sample-mb 64 --vocab-size 8192 --out artifacts/tok.hsftok

# Prepare one binary token shard per data source (multi-threaded encoding).
# Shards named *_val.bin are validation-only; every other large shard also holds out its last ~1%
# so validation loss is reported per data domain.
mkdir -p artifacts/shards
./target/release/helium prepare --data ./corpus/fineweb_edu --tok artifacts/tok.hsftok --out artifacts/shards/shard_00_fineweb_edu.bin
./target/release/helium prepare --data ./corpus/python_code --tok artifacts/tok.hsftok --out artifacts/shards/shard_01_python_code.bin
./target/release/helium prepare --data ./docs --tok artifacts/tok.hsftok --out artifacts/shards/shard_02_docs_val.bin

# Check per-shard mixture %, expected epochs (repetition), token budget and cost before spending GPU time
./target/release/helium preflight --preset small --tok artifacts/tok.hsftok --bin artifacts/shards --steps 20000 --batch-size 16 --seq-len 512 --dry-run

# Pretrain: shards are sampled proportionally to their size (optionally re-weighted with --mix-weights),
# with a Warmup-Stable-Decay schedule and fixed-seed multi-batch validation per domain
./target/release/helium train \
  --bin artifacts/shards --tok artifacts/tok.hsftok --preset small \
  --batch-size 16 --seq-len 512 --grad-accum 4 --steps 20000 \
  --lr 1e-3 --warmup 500 --schedule wsd --wsd-decay 0.2 --weight-decay 0.1 \
  --eval-every 1000 --eval-batches 8 --mix-weights python_code=1.5 \
  --out artifacts/helium_small_base.hsf
```

### 2a. GPU Safety Nets (catch problems before paying for a long run)

```bash
# On a CUDA machine: cross-check the GPU-resident trainer against the CPU reference (forward loss,
# 8-step training trajectory, gradient norms) across QK-norm / QKV-bias / tied-head / head_dim variants
./target/release/helium cuda-selftest

# Per-phase GPU timing (forward / attention / cross-entropy / backward), first 5 reports only
HSF_CUDA_PROFILE=1 ./target/release/helium train --backend cuda ...

# Attention kernels: tensor-core BF16 flash-attention ("mma", default on sm_80+ for head_dim 64/128),
# shared-memory FP32 "tiled", or the original warp-per-query "naive" kernels (HSF_ATTN_NAIVE=1 also works)
HSF_ATTN_KERNEL=tiled ./target/release/helium train --backend cuda ...

# Micro-benchmark attention fwd+bwd per kernel family at the training shape
./target/release/helium cuda-attn-bench --batch-size 64 --seq-len 512 --heads 8 --kv-heads 2 --head-dim 64

# Without a CUDA toolkit (e.g. macOS): syntax/type-check all CUDA host + device code with clang
scripts/check_cuda.sh
```

`helium preflight --dry-run` also runs a 12-step **pilot** of the real architecture on real shard batches at the configured `--lr` (fails on NaN/Inf, warns if loss does not fall) and estimates GPU memory for the chosen `--batch-size`/`--seq-len`.

### 2b. Benchmark the Base Model

```bash
# Download HellaSwag, ARC-Easy/Challenge, PIQA, SciQ, OpenBookQA and WinoGrande (uniform JSONL)
./target/release/helium fetch-bench --out artifacts/bench --limit 1000

# Zero-shot log-likelihood accuracy (acc / byte-normalized acc_norm) + tokenizer-independent bits-per-byte
./target/release/helium eval-base --ckpt artifacts/helium_small_base.hsf --tok artifacts/tok.hsftok \
  --tasks artifacts/bench --limit 500 --bpb ./heldout_text --json-out artifacts/evals/small_base.json
```

### 3. Post-Training: SFT, LoRA, DPO, & Verifiable GRPO

```bash
# Generate grounded workspace + synthetic agent trajectories & DPO pairs
rustc -O scripts/gen_sft.rs -o target/gen_sft && ./target/gen_sft

# Supervised Fine-Tuning (masks system, user, and <|tool_result|> tokens)
./target/release/helium sft \
  --data artifacts/rich_sft.txt \
  --tok artifacts/tok.hsftok \
  --resume artifacts/helium_small_base.hsf \
  --preset small --steps 300 --lr 3e-4 \
  --out artifacts/helium_small_agent.hsf

# Optional: Low-Rank Adaptation (LoRA) on a base .hsf or HuggingFace .safetensors model
./target/release/helium lora \
  --ckpt artifacts/helium_small_base.hsf \
  --data artifacts/rich_sft.txt \
  --tok artifacts/tok.hsftok \
  --rank 16 --steps 200 --out artifacts/helium_small_lora.hsf

# Optional: SimPO / DPO preference alignment from JSONL or TSV pairs
./target/release/helium dpo \
  --ckpt artifacts/helium_small_agent.hsf \
  --data artifacts/dpo_pairs.jsonl \
  --tok artifacts/tok.hsftok \
  --beta 0.1 --steps 80 --lr 1e-5 \
  --out artifacts/helium_small_dpo.hsf

# Verifiable Agentic RL (GRPO anchored to SFT trajectories)
./target/release/helium grpo-agent \
  --ckpt artifacts/helium_small_agent.hsf \
  --sft-anchor artifacts/rich_sft.txt \
  --tok artifacts/tok.hsftok \
  --steps 40 --lr 3e-5 \
  --out artifacts/helium_small_rl.hsf
```

---

## Qwen3-MoE QLoRA Workflow (`helium moe`)

QLoRA fine-tuning, evaluation and serving of HuggingFace **Qwen3-MoE** checkpoints (dev: `Qwen/Qwen3-30B-A3B`,
target: `Qwen/Qwen3-235B-A22B`) on 1–2 GPUs, built on `crates/helium-moe` (NF4 frozen base, f32 LoRA + AdamW on
the device, per-layer recomputation, pipeline layer split across GPUs; spec in
[`docs/moe_qlora_design.md`](docs/moe_qlora_design.md)). Every command takes `--backend cpu|cuda`: `cpu` runs
the *same* code on the host emulation of the device kernels (tiny models, tests, macOS), `cuda` needs a
`--features cuda` build. `helium moe help` prints every flag.

```bash
# GPU build (pod): the default macOS build has no CUDA and still compiles / runs --backend cpu
cargo build --release --no-default-features --features cuda -p helium-cli

# 0. tiny random Qwen3-MoE + byte-level tokenizer + Qwen3 chat template: try everything on a laptop
helium moe fixture --out /tmp/tiny && helium moe generate --backend cpu --model /tmp/tiny --prompt hi --max-new 8

# 1. memory plan per device (no GPU needed): auto layer split for 2 x 80 GB, seq 2048, LoRA r16 on q,k,v,o
helium moe plan --model 235b --seq 2048 --devices 0,1 --gpu-mem-gb 80

# 2. HF safetensors -> one NF4 .hsfq file (streaming, ~one tensor of extra RAM; tokenizer files copied alongside)
helium moe convert --model models/Qwen3-30B-A3B --out models/qwen3-30b-a3b.hsfq
# ... or stream straight from the Hub (curl; shards converted in parallel as they arrive and deleted once consumed,
# peak disk ~ .hsfq + a few shards; HF_TOKEN honoured; --plan-only prints the shard schedule)
helium moe convert --hf-repo Qwen/Qwen3-235B-A22B --out models/q235.hsfq --download-dir /tmp/dl --keep 3 --dl-jobs 4

# 3. sanity: perplexity on a text file + a greedy completion
helium moe eval --model models/qwen3-30b-a3b.hsfq --text docs/moe_qlora_design.md --ctx 2048 --max-windows 16 \
  --prompt "The capital of France is" --raw

# 4. chat / generate (Qwen ChatML; --no-think = enable_thinking=false; --show-think prints the reasoning)
helium moe chat --model models/qwen3-30b-a3b.hsfq --no-think --rag artifacts/helium_rag.hsfrag

# 5. SFT: JSONL {"messages":[...]} (loss on assistant tokens only), {"prompt","completion"}, {"text"} or plain text
helium moe sft --model models/qwen3-30b-a3b.hsfq --data sft.jsonl --eval-frac 0.02 --out runs/sft \
  --seq 2048 --batch 1 --grad-accum 16 --epochs 2 --lr 1e-4 --warmup 20 --save-every 200 --lora-r 16 --lora-alpha 32

# 6. DPO (sigmoid, beta 0.1): JSONL {prompt|messages, chosen, rejected}; reference = initial policy (or --ref base)
helium moe dpo --model models/qwen3-30b-a3b.hsfq --adapter runs/sft/adapter.safetensors --data pairs.jsonl \
  --out runs/dpo --pairs 1 --grad-accum 8 --beta 0.1 --lr 5e-6 --steps 200

# 7. GRPO with a verifiable reward: exact | regex:<pattern> | cmd:<program> (completion on stdin, prints a float)
helium moe grpo --model models/qwen3-30b-a3b.hsfq --adapter runs/sft/adapter.safetensors --prompts tasks.jsonl \
  --reward-cmd "./checker --timeout 20" --group 8 --prompts-per-step 4 --max-new 1024 --beta 0.04 --out runs/grpo

# 8. OpenAI-compatible server (/v1/chat/completions with SSE streaming, /v1/completions, /v1/models, /health)
helium moe serve --model models/qwen3-30b-a3b.hsfq --adapter runs/grpo/adapter.safetensors --port 8080
```

**Model flags (all model commands):** `--model <hf_dir|.hsfq>`, `--tokenizer <tokenizer.json|dir>` (default: next to
the model), `--devices 0,1` + `--split 24,24` (layers per partition; default: automatic by free memory),
`--lora-r/--lora-alpha/--lora-targets q,k,v,o[,mlp,experts]`, `--adapter` (Helium adapter file incl. AdamW
state to resume, or a PEFT dir), `--max-batch/--max-seq` (work-buffer geometry), `--kv-page/--kv-f32` (KV cache).

**Outputs:** every trainer writes `metrics.jsonl`, `checkpoint-<step>.safetensors` (`--save-every`) and, at the
end, `adapter.safetensors` (Helium format, resumable) + `peft/` (`adapter_model.safetensors` +
`adapter_config.json`, loadable by HF PEFT / vLLM).

**Chat template.** The CLI renders Qwen ChatML exactly like Qwen3's `chat_template` (read from
`tokenizer_config.json` / `chat_template.jinja` to pick the variant: hybrid `enable_thinking`, thinking-only,
or no-thinking): reasoning is stripped from assistant turns before the last user query, the final assistant
turn carries `<think>\n…\n</think>\n\n` (empty block = no-think, treated as prompt, not trained), tool turns
become `<tool_response>` blocks. HF `tokenizer.json` encoding adds the Qwen2 pre-tokenizer regex and
special-token splitting. `--rag <index.hsfrag>` (see `helium rag index`) injects retrieved context into the
system prompt for chat / generate / serve and for SFT / DPO / GRPO data.

**Algorithms** (pure functions with unit + finite-difference tests in `crates/helium-cli/src/moe/algo.rs`):

| | Definition |
| :--- | :--- |
| LR | linear warmup to `--lr`, cosine to `--min-lr` at the last step; AdamW with global-norm clipping (`--max-grad-norm`) |
| SFT | mean token cross-entropy over assistant targets of all micro-batches of a step (`--grad-accum`); right padding or `--pack` |
| DPO | $z=\beta[(\log\pi_c-\log r_c)-(\log\pi_r-\log r_r)]$ on response-token sums, $L=-(1-\epsilon)\log\sigma(z)-\epsilon\log\sigma(-z)$ (`--label-smoothing`) |
| GRPO advantage | $A_i=(r_i-\bar r_g)/(\mathrm{std}_g+10^{-4})$ per group of `--group` samples (`--adv mean`: no std); zero-variance groups → 0 |
| GRPO objective | per token $\min(\rho A,\ \mathrm{clip}(\rho,1-\epsilon_{lo},1+\epsilon_{hi})A)-\beta\,k_3$, $\rho=e^{\log\pi-\log\pi_{old}}$, $k_3=e^{\log r-\log\pi}-(\log r-\log\pi)-1$; averaged per sequence then over sequences (`--loss-norm seq`) or over all tokens (`token`); `--ppo-epochs` > 1 reuses rollouts |

**Reward programs** (`--reward-cmd`): run once per completion with the completion on stdin and
`HELIUM_PROMPT`, `HELIUM_ANSWER`, `HELIUM_SAMPLE` (the raw JSONL line) in the environment; the last stdout line
must be a float. Timeouts (`--reward-timeout`), non-zero exits or garbage give `--reward-fail`; up to
`--reward-jobs` run in parallel.

**Pod validation** ([`scripts/run_pod_validate.rs`](scripts/run_pod_validate.rs)) deploys exactly one RunPod pod
with a hard wall-clock limit, builds with CUDA, runs the kernel / runtime self-tests, the CLI smoke test on the
tiny model and (with `--hf-model`) download → convert → eval → generate → SFT → GRPO → serve on real weights, then
always terminates the pod and appends the cost to a ledger:

```bash
rustc --edition 2021 -O scripts/run_pod_validate.rs -o target/run_pod_validate
./target/run_pod_validate --gpu-filter "RTX 4090" --max-cost 0.80 --container-disk-gb 60 --max-minutes 40 \
  --ledger artifacts/pod_ledger.csv --dry-run      # prints the remote script; drop --dry-run to launch
```

---

## Corpus Sourcing & RunPod GPU Orchestration

All orchestration scripts are **pure Rust** (`rustc -O`) with zero Python dependencies:

- **[`scripts/gen_sft.rs`](scripts/gen_sft.rs)**: Generates `artifacts/rich_sft.txt` (`482` grounded trajectories with `<|tool_result|>` answers strictly derived from visible tool output, synthetic unmemorizable modules, and direct coding Q&A) plus `artifacts/dpo_pairs.jsonl` (`502` preference pairs).
- **[`scripts/prep_corpus.rs`](scripts/prep_corpus.rs)**: Downloads open datasets as Parquet from the Hugging Face Hub and decodes them with a built-in zero-dependency Parquet reader (Thrift compact protocol, PLAIN/dictionary encodings, data pages v1/v2, Snappy), with per-source MB budgets, cross-source exact dedup, quality filters, 13-gram benchmark decontamination, and `<|eos|>` document separators:
  - `HuggingFaceFW/fineweb-edu` (`sample-10BT`) educational web text (`--fineweb-mb`)
  - `HuggingFaceTB/smollm-corpus` (`cosmopedia-v2`) synthetic textbooks (`--cosmo-mb`)
  - `open-web-math/open-web-math` mathematical text (`--owm-mb`)
  - `codeparrot/codeparrot-clean` Python source (`--code-mb`)
  - `sahil2801/CodeAlpaca-20k` + `openai/gsm8k` ChatML SFT (`--codealpaca-rows`, `--gsm8k-rows`)
- **[`scripts/run_pod_bake.rs`](scripts/run_pod_bake.rs)**: Provisions a RunPod NVIDIA GPU pod via GraphQL, uploads the workspace, compiles with `--features cuda`, clones open-source code/docs (`rust-book`, `nomicon`, `serde`, `ripgrep`, `tokio`, `clap`, `syn`, `llama.cpp`, `llm.c`), runs `fetch-bench` → `prep_corpus` → `tokenize` → `prepare` → `preflight` → `train` → `eval-base` → `sft` → `dpo` / `grpo-agent`, downloads checkpoints back to `artifacts/`, and **automatically terminates the pod** on completion or failure:

```bash
rustc -O scripts/run_pod_bake.rs -o target/run_pod_bake
./target/run_pod_bake \
  --preset coder-1b \
  --gpu-filter H100 --min-vram 80 --max-cost 3.50 --no-grad-checkpoint \
  --vocab-size 16384 --batch-size 4 --seq-len 256 \
  --steps 1000 --sft-steps 600 --grpo-steps 40
```

---

## Autonomous Agent Runtime & OpenAI Server

### Running the Autonomous Agent (`helium agent` / `helium chat`)
The agent supports `<|thought|>` reasoning, `<|tool_call|>` validation and retry, automatic KV-cache context compaction near `max_seq_len`, and `SKILL.md` injection (`--skills-dir`):

```bash
./target/release/helium agent \
  --quantize q8 \
  --ckpt artifacts/helium_small_agent.hsf \
  --tok artifacts/helium_gpu.hsftok \
  --skills-dir ./skills \
  --workspace . \
  --temp 0.2 \
  --prompt "Read crates/helium-core/src/sampler.rs and summarize its purpose."
```

Built-in workspace-jailed tools:
`read_file`, `write_file`, `edit_file`, `list_dir`, `grep_search`, `find_files`, `run_command`.

### Serving an OpenAI-Compatible API (`helium serve`)

```bash
./target/release/helium serve \
  --quantize q8 \
  --ckpt artifacts/helium_small_agent.hsf \
  --tok artifacts/helium_gpu.hsftok \
  --port 8080
```

Supports `GET /health`, `GET /v1/models`, `POST /v1/completions`, and `POST /v1/chat/completions` (both SSE `stream: true` and OpenAI `tools` → `tool_calls` JSON extraction).

---

## CLI Reference

| Subcommand | Description |
| :--- | :--- |
| `helium tokenize` | Train Byte-Level BPE tokenizer (`--data`, `--vocab-size`, `--out`) |
| `helium prepare` | Tokenize text/code directory into binary `.bin` shard (`--data`, `--tok`, `--out`) |
| `helium pack-cpt` | Pack code + causal JSONL + RAG context into `.bin` for CPT (`--data`, `--packs`, `--rag`, `--out`) |
| `helium init` | Initialize a custom or preset model checkpoint (`--dim`, `--layers`, `--heads`, `--kv-heads`, `--hidden-dim`, `--act-fn`, `--experts`, `--top-k`) |
| `helium train` | Causal LM pretraining on `--data` or sharded `--bin` (`--preset` + custom arch overrides, `--steps`, `--batch-size`, `--seq-len`, `--grad-accum`, `--grad-checkpoint`, `--eval-every`, `--resume`) |
| `helium cpt` | Continual Pre-Training with replay `--mix`, `--schedule wsd|cosine`, `--freeze-embeddings`, `--l2sp` |
| `helium sft` | Agentic Supervised Fine-Tuning with loss masking on `--data` ChatML file |
| `helium lora` | Low-Rank Adaptation on `.hsf` or `--hf-dir` (`--rank`, `--lora-out <adapter.hsflora>`) |
| `helium merge-lora` | Merge a saved `.hsflora` adapter into a base `.hsf` or HuggingFace model (`--lora`, `--out`) |
| `helium dpo` | SimPO/DPO preference alignment on JSONL/TSV pairs (`--beta`, `--steps`, `--lr`) |
| `helium grpo` | Verifiable RL with external `--verify <cmd>` grader |
| `helium grpo-agent` | Agentic tool-use RL with `--sft-anchor` KL regularization |
| `helium rag` | Build/query hybrid BM25 + dense feature-hashed RAG index (`index`, `query`) |
| `helium export-hf` | Export `.hsf` checkpoint to HuggingFace `safetensors` + `config.json` (`--dtype bf16|fp32`) |
| `helium inspect` | Print full architecture, component parameter counts, FP32/BF16/Q8_0 memory footprint, and RoPE scaling |
| `helium serve` | OpenAI-compatible HTTP/SSE server (`/health`, `/v1/models`, `/v1/chat/completions`, `/v1/completions`, `--rag`, `--quantize q8`) |
| `helium generate` | Autoregressive text/code generation (`--prompt`, `--rag`, `--max-tokens`, `--temp`, `--quantize q8`) |
| `helium agent` | Autonomous ReAct agent (`--prompt`, `--rag`, `--workspace`, `--skills-dir`, `--quantize q8`) |
| `helium chat` | Interactive multi-turn coding REPL (`/clear`, `/status`, `/exit`) |
| `helium eval` | Multi-batch perplexity (`--data`/`--bin`, `--batches`) or automated JSONL agentic suite (`--suite`, `--quantize q8`) |
| `helium preflight` | Pre-training data, epoch-budget, JSON linter, cost estimate, and `--dry-run` safety gate |
| `helium bench` | Benchmark forward/backward training throughput (`--preset`, `--steps`, `--backend`) |

---

## Measured Benchmarks & Verification

- **Unit Tests (`cargo test --workspace --release`)**: **21/21 tests passing** (`0` failed, `0` skipped) across `helium-agent` (1), `helium-cli` (1: benchmark row conversion), `helium-core` (5: gradient check, KV-cache equivalence, MoE + `Q8_0` quantization + LoRA save/load roundtrip, Qwen bias + Gemma GeGLU + HF roundtrip, hybrid BM25+dense RAG & IC-CPT), `helium-kernels` (4), `helium-serve` (3: ChatML, `tools` injection, `tool_calls` extraction), `helium-tokenizer` (3: incl. parallel-encode equivalence), and `helium-train` (4: SFT masking, CPT mixture + WSD + causal packer, size-proportional shard mixing + disjoint per-domain validation, without-replacement window sampling).
- **Apple M4 Pro (`Apple Metal GPU` backend)**:
  - `helium bench --preset nano --steps 5`: **`5,448 train tok/s`** (`0.47s`)
  - `helium bench --preset small --steps 5`: **`781 train tok/s`** (`3.28s`)
  - `small` (`81.8M` params) `--quantize q8`: **`96.4 MB`** RAM (down from `312 MB` FP32), `1.79s`–`3.41s` per 2-step agent loop.
- **NVIDIA H100 NVL (`81.8M` `small` bake, 5 Rust/docs shards)**:
  - Pretraining (`2,000` steps): `train_loss 8.26` → `0.83`, best `val_loss` **`2.7999` (`val_ppl 16.44`)**
  - Agentic SFT (`800` steps): best `val_loss` **`0.0021` (`val_ppl 1.00`)**
  - `grpo-agent --sft-anchor` (`40` steps): reached **`mean_reward 1.000`**
- **NVIDIA A100 80GB PCIe (`287.36M` `medium` bake, 9 Rust/docs shards / `46.51M` corpus tokens, GPU-resident BF16 Tensor Cores)**:
  - Pretraining (`3,000` steps, `12.29M` tokens): `992 tok/s` (`100%` GPU util), `train_loss` **`0.7880` (`ppl 2.20`)**, best `val_loss` **`2.4115` (`val_ppl 11.15`)**
  - Agentic SFT (`1,200` steps, `517` trajectories): `val_loss` **`0.0000` (`val_ppl 1.00`)**
  - `grpo-agent --sft-anchor` (`80` steps): reached **`mean_reward 1.000`**, fixing `grep_search` JSON tool-call formatting
  - Local Apple M4 Pro `--quantize q8` (`331.3 MB` RAM, down from `1,096.2 MB` FP32): **`40.4–42.1 tok/s`**, `match=100.0%` on 5-case `helium eval --suite`

---

## Engineering Roadmap

1. **BF16 Tensor Cores & GPU-Resident Activations (`helium_cuda.cu`)**: Move attention, RoPE, RMSNorm, and SwiGLU tensors to stay GPU-resident across layers and use `cublasGemmEx` BF16 Tensor Cores for a 10–30× training speedup on H100/A100.
2. **Multi-GPU Parallelism (NCCL)**: Data/tensor parallelism across 4×–8× H100 nodes for continued pretraining and GRPO on 7B–32B open-weight base checkpoints (`--safetensors`).
3. **SafeTensors / GGUF Export**: Export trained Helium checkpoints to weights-only `.safetensors` and `.gguf` formats alongside `.hsf`.
4. **Sandboxed Analysis & Verification Harnesses**: Expand `grpo-agent` verifiers and `helium-agent` tools for automated test-suite execution, sanitizer checks, and domain-specific engineering workflows.
