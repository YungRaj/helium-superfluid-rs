# Helium Superfluid (`hsf`)

**A zero-Python, zero-external-crate, pure Rust + C++20/CUDA single-binary LLM engine.**

Train foundational models from scratch, specialize **7B–235B+** open-weight dense & MoE models with QLoRA and multi-turn verifiable RL, quantize and run **GGUF / NF4 / MXFP4 / FP8** models on NVIDIA GPUs or Apple Silicon, and serve OpenAI-compatible APIs or autonomous coding agents — built entirely on `std`, C++20, CUDA/cuBLAS/cuBLASLt, Apple Metal/Accelerate, and Google TPU PJRT.

> **229/229 tests passing** · **0 warnings** (macOS & Linux CUDA 12.8) · **0 Python files** · **0 third-party Rust crates**

---

## Capabilities at a Glance

| Area | What Helium Can Do | Highlights & Verified Numbers |
| :--- | :--- | :--- |
| **Pretraining from Scratch** | Train dense decoder-only LLMs (`5M` → `1.1B+` or custom arch) with BF16/FP8 Tensor Cores, FlashAttention MMA, fused RMSNorm/RoPE/Residual, chunked CE, GPU grad-checkpointing, **Multi-GPU DDP**, and **WSD** schedules. | **62,568 tok/s** on 2× H100 SXM5 DDP (`1.10B`, `seq=2048`, `val_ppl 5.42`, SciQ `65.6%`, PIQA `60.0%`). |
| **Open-Weight QLoRA (7B–235B+ / V4)** | Stream Hugging Face safetensors straight into single-file **NF4 / Blackwell MXFP4 `.hsfq`** (deleting raw shards as they convert) and train with **SFT**, **DPO**, and **GRPO** using multi-GPU **GPipe** layer sharding. | **Qwen3-MoE** (`30B`, `235B`), **Dense** (`Llama-3`, `Qwen3`, `Qwen2.5`, `Mistral`), **DeepSeek-V3/R1/V2-Lite** (MLA + Shared Experts), and **DeepSeek-V4** (mHC, CSA + Lightning Indexer, Hash-Routing, `mmap` **Engram**). **1,118 tok/s** on 235B (`2× PRO 6000`). |
| **Multi-Turn Tool-Use RL (GRPO)** | Plug any external compiler, test suite, or sanitizer (`cc -fsanitize=address,undefined`) into `--tool-cmd` and `--reward-cmd` for batched multi-turn rollouts with strict `-100` prompt/tool loss masking. | Lifted **Qwen3-235B-A22B** on 24 held-out C ASan tasks to **`79.2%` `pass@3`** and **`83.3%`** bug reproducers (**+41.7%** vs. 1-turn stock). |
| **Quantization & Interop** | **NF4** & **Blackwell MXFP4** (`--quant mxfp4`, `E2M1`+`E8M0`, 4.25 bpw) `.hsfq`, **FP8** (`E4M3` GEMMs + `E4M3FN` KV cache), **GGUF v2/v3 export & zero-expansion reader** (`Q4_K_M`, `Q6_K`, `Q5_K`, `Q4_0`, `Q8_0`, `F16`, `BF16`, `F32`), **HF `safetensors` & PEFT**, and **native `Q4_K_M`/`Q4_0`/`Q8_0` Apple Metal & NEON/AVX2**. | **230.7 TFLOP/s** dense / **196.6 TFLOP/s** MoE NF4 on RTX PRO 6000; **65–77% peak** on RTX 5090; **`42.2 tok/s`** real `Qwen2.5-0.5B Q4_K_M` GGUF on MacBook NEON; `helium pull <hf-repo> --auto`. |
| **High-Throughput Serving** | OpenAI-compatible HTTP/1.1 API (`/v1/chat/completions`, `/v1/completions`, SSE streaming, `tools`/`tool_calls`, **`response_format` JSON Schema** constrained decoding) with **CUDA Graphs**, **Dynamic Request Batching**, **Prefix KV-Cache Reuse (`--prefix-cache-mb`)**, **FP8 Paged KV Cache (`--kv-fp8`)**, and **Lossless Speculative Decoding (`--draft-model`)**. | **106–136 tok/s** b1 / **838 tok/s** b64 on Qwen3-30B; **2× lower KV VRAM** (`--kv-fp8`); **100% lossless** speculative decode & prefix-cache parity on `F32`/`BF16`/`FP8` KV. |
| **Autonomous Agent & RAG** | ReAct coding agent (`helium agent`) running either **locally** (`--gguf` / `--ckpt`) or **against any server** (`--server http://127.0.0.1:8080` via OpenAI `tool_calls`), with `<|thought|>`, `SKILL.md` loading, KV compaction, hybrid **BM25 + dense RAG** (`.hsfrag`), and 7 workspace-jailed tools. | Runs locally on Apple Silicon at **~650 MB** (`1.1B` `Q4_0`) / **42.2 tok/s** (`Qwen2.5-0.5B Q4_K_M`), or drives a `235B` / `DeepSeek-V4` GPU server remotely. |
| **Zero-Python Data & Cloud Ops** | Pure-Rust Parquet streamer (`prep_corpus.rs`) with dedup & 13-gram benchmark decontamination; 7-task zero-shot eval (`eval-base`); RunPod orchestrators with hard dollar/time caps & verified auto-termination. | Streams FineWeb-Edu, Cosmopedia-v2, OpenWebMath, CodeParrot, CodeAlpaca, and GSM8K with zero Python. |

---

## 60-Second Quick Start

```bash
# macOS (Apple Silicon Metal + Accelerate + NEON)
cargo build --release
cargo test --workspace --release

# Linux NVIDIA CUDA (auto-detects host sm_80 / sm_89 / sm_90 / sm_120 native SASS)
cargo build --release --no-default-features --features cuda -p helium-cli

# Pull and run a real HuggingFace Q4_K_M GGUF on your laptop in two commands
./target/release/helium pull Qwen/Qwen2.5-0.5B-Instruct-GGUF --auto
./target/release/helium generate --gguf ~/.cache/helium/models/Qwen__Qwen2.5-0.5B-Instruct-GGUF/qwen2.5-0.5b-instruct-q4_k_m.gguf \
  --prompt "Explain what a mutex is in Rust in two sentences:" --max-tokens 64

# Or try the MoE / DeepSeek-V4 runtime on any laptop (no GPU needed)
./target/release/helium moe fixture --deepseek-v4 --out /tmp/tiny_dsv4
./target/release/helium moe convert --model /tmp/tiny_dsv4 --out /tmp/tiny_dsv4.hsfq --quant mxfp4
./target/release/helium moe generate --backend cpu --model /tmp/tiny_dsv4.hsfq --prompt "hello" --max-new 16
```

---

## Core Workflows

### 1. Pretrain a Foundational Model from Scratch (`helium train`)

Built-in presets: `nano` (~5M), `small` (~82M), `moe-small`, `medium` (~287M), and `coder-1b` (~1.10B: 22 layers, `dim=2048`, `heads=32/4` GQA, QK-Norm, SwiGLU, RoPE `500k`), or pass custom `--dim/--layers/--heads`.

```bash
# 1. Fetch 7 zero-shot benchmarks (also used for 13-gram corpus decontamination)
./target/release/helium fetch-bench --out /workspace/bench --limit 500

# 2. Stream & deduplicate open Hugging Face Parquet datasets in pure Rust
rustc -O --edition 2021 scripts/prep_corpus.rs -o target/prep_corpus
./target/prep_corpus --corpus-dir /workspace/corpus --bench-dir /workspace/bench \
  --fineweb-mb 3500 --cosmo-mb 2000 --owm-mb 500 --code-mb 1200 --download-par 4

# 3. Train a 32k BPE tokenizer & encode parallel binary shards
./target/release/helium tokenize --data /workspace/corpus --out artifacts/helium_1b.hsftok --vocab-size 32768
mkdir -p /workspace/shards
for d in fineweb_edu cosmopedia open_web_math python_code; do
  ./target/release/helium prepare --data /workspace/corpus/$d --tok artifacts/helium_1b.hsftok \
    --out /workspace/shards/${d}.bin --max-mb 4500
done
head -c 4000000 /workspace/corpus/fineweb_edu/* > /tmp/val.txt
./target/release/helium prepare --data /tmp/val.txt --tok artifacts/helium_1b.hsftok --out /workspace/shards/val.bin

# 4. Pretrain across 2 GPUs (DDP) with BF16 GEMMs (or HSF_FP8_GEMM=1), FlashAttn MMA & WSD
./target/release/helium train --preset coder-1b --bin /workspace/shards --tok artifacts/helium_1b.hsftok \
  --out artifacts/helium_1b_base.hsf --seq-len 2048 --batch-size 4 --grad-accum 32 --steps 4500 \
  --lr 3e-4 --min-lr 3e-5 --warmup 200 --weight-decay 0.1 --schedule wsd --wsd-decay 0.15 \
  --eval-every 300 --devices 0,1

# 5. Evaluate on all 7 zero-shot benchmarks & export to HuggingFace BF16 or GGUF v3 (Q4_K_M / Q4_0 / Q8_0)
./target/release/helium eval-base --ckpt artifacts/helium_1b_base.hsf --tok artifacts/helium_1b.hsftok \
  --tasks /workspace/bench --limit 500 --json-out artifacts/eval_1b.json
./target/release/helium export-hf --ckpt artifacts/helium_1b_base.hsf --out artifacts/helium_1b_hf --dtype bf16
./target/release/helium export-gguf --ckpt artifacts/helium_1b_base.hsf --tok artifacts/helium_1b.hsftok \
  --out artifacts/helium_1b_q4_k_m.gguf --quant q4_k_m
```

**Key Dense Training Flags:**
- `--devices <0|0,1|auto>` — P2P multi-GPU Data Parallelism (with pinned-host fallback).
- `--grad-checkpoint` — layer-wise GPU activation checkpointing (~10× lower activation VRAM).
- `HSF_FP8_GEMM=1` — opt-in FP8 `cublasLtMatmul` (`E4M3`) forward GEMMs on `sm_89+` (BF16 is default).
- `helium preflight --dry-run` / `helium cuda-selftest` / `HSF_CUDA_PROFILE=1` — safety & profiling gates.

---

### 2. Specialize 7B–235B+ Open-Weight Models (`helium moe`)

Supports **Qwen3-MoE** (`30B-A3B`, `235B-A22B`), **Dense 7B–72B** (`qwen3`, `llama`, `qwen2`, `mistral`), **DeepSeek-V3 / R1 / V2-Lite** (MLA + Shared Experts), and **DeepSeek-V4** (`DeepseekV4ForCausalLM`: mHC Sinkhorn–Knopp hyper-connections, Compressed Sparse Attention + Lightning Indexer, Hash-Routing early MoE + `sqrtsoftplus`, and zero-VRAM `mmap` **Engram** conditional memory).

```bash
# Plan VRAM & layer split on any GPU geometry (NF4 or Blackwell MXFP4, no GPU required)
helium moe plan --model 235b --quant mxfp4 --seq 2048 --devices 0,1 --split 47,47 --gpu-mem-gb 96,96
helium moe plan --model deepseek-v4-flash --quant mxfp4 --gpu-mem-gb 96,96
helium moe plan --model deepseek-v4-pro   --quant mxfp4 --gpu-mem-gb 96,96
helium moe plan --model llama3-70b        --seq 2048 --gpu-mem-gb 80

# Stream HF safetensors -> single-file NF4 or Blackwell MXFP4 .hsfq (deletes raw shards as consumed)
helium moe convert --hf-repo Qwen/Qwen3-235B-A22B --quant mxfp4 --out models/q235_mxfp4.hsfq --download-dir /tmp/dl --keep 3 --dl-jobs 4
helium moe inspect --model models/q235_mxfp4.hsfq

# QLoRA SFT with multi-GPU GPipe layer sharding (works for Qwen3, Dense, DeepSeek-V3 & DeepSeek-V4!)
helium moe sft --model models/q235_mxfp4.hsfq --devices 0,1 --split 47,47 --micro-batches 4 \
  --data sft.jsonl --eval-frac 0.02 --out runs/sft --seq 2048 --batch 1 --grad-accum 16 \
  --epochs 2 --lr 1e-4 --lora-r 16 --lora-alpha 32 --lora-targets q,k,v,o
```

Every trainer saves `metrics.jsonl`, `checkpoint-<step>.safetensors`, resumable `adapter.safetensors`, and HuggingFace/vLLM-compatible **`peft/adapter_model.safetensors` + `adapter_config.json`**.

---

### 3. Multi-Turn Execution-Verified Tool-Use RL (`helium moe grpo`)

Train models directly against real compilers, sanitizers, test runners, or custom verifiers across multiple turns:

```bash
helium moe grpo --model models/q235.hsfq --devices 0,1 --split 47,47 --micro-batches 2 \
  --prompts tasks.jsonl --out runs/grpo --max-turns 3 \
  --tool-cmd "./target/asan_bench tool" --tool-timeout 25 \
  --reward-cmd "./target/asan_bench reward" --reward-jobs 8 --reward-timeout 25 \
  --steps 20 --prompts-per-step 2 --group 4 --micro 2 --max-seq 2048 --max-new 384 \
  --lr 2e-5 --beta 0.04 --lora-r 16 --lora-alpha 32 --no-think
```

- **How it works:** On each turn `1..N`, Helium runs batched rollouts (`generate_batch`) and pipes each active completion to `--tool-cmd` (passing `HELIUM_PROMPT`, `HELIUM_ANSWER`, `HELIUM_SAMPLE`, `HELIUM_TURN`, `HELIUM_HISTORY`). Printing `__DONE__` stops early; otherwise stdout is fed back as a `user` turn. During backpropagation (`grpo_loss_masked`), prompt and tool-feedback tokens are masked with `-100` so gradients flow **only** through assistant tokens.

---

### 4. High-Throughput Serving & Local GGUF / Metal Inference

```bash
# Multi-GPU MoE OpenAI server with Dynamic Batching, Prefix KV-Cache, FP8 KV Cache, JSON Schema & Speculative Decoding
helium moe serve --model models/q235.hsfq --adapter runs/grpo/adapter.safetensors \
  --devices 0,1 --split 47,47 --max-batch 8 --kv-fp8 --prefix-cache-mb 256 \
  --draft-model models/q30.hsfq --draft-devices 2 --spec-k 4 --port 8080

# Pull & run ANY HuggingFace GGUF v2/v3 directly on MacBook Metal/NEON (zero-expansion Q4_K_M, auto-loads embedded tokenizer!)
helium pull Qwen/Qwen2.5-0.5B-Instruct-GGUF --auto
helium generate --gguf model_q4_k_m.gguf --prompt "In Rust, ownership ensures that" --max-tokens 128
helium serve    --gguf model_q4_k_m.gguf --port 8080
```

---

### 5. Autonomous Coding Agent & Hybrid RAG

```bash
# Build a hybrid BM25 + dense RAG index over any codebase or document folder
helium rag index --data crates --out artifacts/helium_rag.hsfrag

# Run the sandboxed ReAct coding agent locally OR against any OpenAI / `helium moe serve` server (--server)
helium agent --server http://127.0.0.1:8080 --model models --workspace . \
  --skills-dir ./skills --rag artifacts/helium_rag.hsfrag \
  --prompt "Summarize crates/helium-core/src/sampler.rs."

helium agent --quantize q4 --ckpt artifacts/helium_1b_base.hsf --tok artifacts/helium_1b.hsftok \
  --skills-dir ./skills --rag artifacts/helium_rag.hsfrag --workspace . --temp 0.2 \
  --prompt "Summarize crates/helium-core/src/sampler.rs."
```

---

## Hardware-Verified Benchmarks

### Custom CUDA Kernels & MoE Training/Decode

| Workload | Hardware | Measured Result |
| :--- | :--- | :--- |
| **NF4 v2 Tensor-Core GEMM** (`qlora_bench`, bit-exact) | RTX PRO 6000 Blackwell (`sm_120`) | **`230.7 TFLOP/s`** dense bwd · **`213.9`** dense fwd · **`196.6`** 235B MoE `gate_up_bwd` (**2.39×**) |
| **NF4 v2 Tensor-Core GEMM** | RTX 5090 (`sm_120`) | **`136–161 TFLOP/s`** (**65–77%** of 5090 BF16/FP32-acc peak) |
| **Blackwell MXFP4** (`E2M1`+`E8M0`, 4.25 bpw) | NVIDIA L40S (`sm_89`) | `3/3` quant/dequant/GEMV/GEMM + FP64 self-tests PASS |
| **Qwen3-235B-A22B QLoRA** (`seq=2048`, `--split 47,47`) | 2× RTX PRO 6000 Blackwell | **`956 tok/s`** (`mb=1`) → **`1,118 tok/s`** (**GPipe `mb=4`, +17%**) at `71–72 GiB/GPU` |
| **Qwen3-30B-A3B CUDA-Graph Decode** | L40S / RTX 5090 | **`106 tok/s`** (L40S) / **`136 tok/s`** (5090) b1 · **`838 tok/s`** b64 |
| **FP8 (`E4M3FN`) Paged KV Cache** (`--kv-fp8`) | NVIDIA L40S (`sm_89`) | **2× lower KV VRAM** vs. BF16 · **token-for-token identical** greedy output |
| **Lossless Speculative Decoding** (`--draft-model --spec-k 3`) | NVIDIA L40S (`sm_89`) | **100% token-for-token parity** · `12/12` self-draft accepted (4 target steps for 16 tok) |

### Multi-Turn Execution-Verified ASan-GRPO (Qwen3-235B-A22B, 24 Strictly Held-Out C Tasks)

| Metric (`cc -O0 -fsanitize=address,undefined`) | Stock 235B (1-turn) | Stock 235B + 3-Turn ASan Loop | **Helium Multi-Turn GRPO 235B** (20 steps) |
| :--- | ---: | ---: | ---: |
| **Bug Reproducer `pass@1` / `pass@3`** | 41.7% / — | — / 66.7% | **58.3%** (+16.7%) / **83.3%** (**+41.7%** vs. 1-turn) |
| **Overall `pass@1` / `pass@3`** | 58.3% / — | — / 75.0% | **62.5%** (+4.2%) / **79.2%** (**+20.8%** vs. 1-turn) |
| **Compile Rate / Refusal Rate / Avg Turns** | 100% / 0% / 1.00 | 100% / 0% / 1.75 | **100%** / **0%** / **1.62** (solves faster) |

### Dense 1.10B Foundational Pretraining (`coder-1b`, `seq=2048`, 13-Gram Decontaminated)

| Hardware & Config | Throughput | Validation & 7-Benchmark Zero-Shot Eval (`n=250` each) |
| :--- | :--- | :--- |
| **2× H100 80GB HBM3 (SXM5, DDP)** | **`62,568 tok/s`** (~490 TFLOP/s) | Step 2,400 (629M tok): **`val_ppl 5.42`** · Mean **`43.0% acc_norm`** (chance `32.1%`): **SciQ `65.6%`**, **PIQA `60.0%`**, **WinoGrande `54.4%`**, **ARC-E `39.2%`**, **HellaSwag `39.2%`** |
| **1× L40S (`HSF_FP8_GEMM=1` + fused)** | **`13,316 tok/s`** (`+4.1%` vs BF16) | Verified `cublasLtMatmul` E4M3 + fused RMSNorm/RoPE (`max\|cpu-gpu\| = 0.0087`) |
| **2× A40 (DDP + `--grad-checkpoint`)** | **`11,750 tok/s`** (`1.82×` PCIe) | Fits `coder-1b` `seq=2048, b=8` in **`25.1 GiB/GPU`** |
| **Apple Silicon (`Q4_K_M` GGUF + Metal/NEON)** | **`42.2 tok/s`** (`Qwen2.5-0.5B Q4_K_M`) | Zero-expansion native `Q4_K` (~7.1× lower projection RAM, `1.32 GB` RSS); `40.4–42.1 tok/s` (`287M` `Q8_0`) |

---

## Architecture & Modular Crate Layout

```mermaid
flowchart LR
    K["helium-kernels<br/>CUDA / Metal / CPU / TPU"] --> C["helium-core<br/>Dense, Q4/Q8, GGUF v3, LoRA"]
    K --> M["helium-moe<br/>MoE, Dense 7B-72B, DeepSeek MLA"]
    T["helium-tokenizer<br/>BPE + HF + GGUF"] --> TR["helium-train<br/>DDP Pretrain, CPT, SFT, DPO, GRPO"]
    C --> TR
    C --> S["helium-serve<br/>OpenAI HTTP/SSE + Batching"]
    M --> S
    T --> S
    C --> A["helium-agent<br/>ReAct + SKILL.md + Tools"]
    T --> A
    TR --> CLI["helium-cli<br/>unified `helium` binary"]
    M --> CLI
    S --> CLI
    A --> CLI
```

| Crate | Modules | Responsibility |
| :--- | :--- | :--- |
| **`crates/helium-kernels`** | `src/{lib,dense,qlora,moe_ops,decode_gpu}.rs`, `cpp/*.{cu,cuh,cpp,mm}` | BF16/FP8 dense CUDA trainer + DDP, FlashAttn MMA, NF4 & MXFP4 kernels, FP8 KV + Flash-Decoding, native `Q4_K_M`/`Q4_0`/`Q8_0` Metal & NEON/AVX2, TPU PJRT |
| **`crates/helium-core`** | `src/{model,config,quantized,gguf,lora,adamw,rag,checkpoint}.rs` | Dense Transformer, native `Q4_K`/`Q4_0`/`Q8_0` inference, pure-Rust GGUF v2/v3 export & zero-expansion reader (`Q4_K_M`/`Q6_K`/`Q5_K`/`Q4_0`/`Q8_0`/`F16`/`BF16`/`F32`), HF I/O, RAG |
| **`crates/helium-moe`** | `src/{config,weights,mxfp4,convert,model,deepseek,deepseek_v4,deepseek_gpu,engram}.rs`, `src/gpu/*` | Streaming NF4 & MXFP4 `.hsfq`, Qwen3-MoE + Dense 7B–72B + DeepSeek-V3/R1 MLA + DeepSeek-V4 (mHC, CSA, Hash-Routing, `mmap` Engram), GPipe, CUDA Graphs, Prefix KV-Cache, FP8 KV, Speculative Decoding |
| **`crates/helium-train`** | `src/{lib,dataset,pretrain,sft,rl,cpt}.rs` | Sharded mmap datasets, single/multi-GPU DDP pretraining, WSD CPT, assistant-masked SFT, LoRA, DPO, GRPO |
| **`crates/helium-tokenizer`** | `src/lib.rs` | Byte-Level BPE training, `.hsftok`, HF `tokenizer.json`, embedded GGUF BPE/SentencePiece loader |
| **`crates/helium-serve`** | `src/{lib,engine,schema}.rs` | OpenAI HTTP/1.1 + SSE server, `tools`/`tool_calls`, `response_format` JSON-schema constrained decoding, dynamic batching |
| **`crates/helium-agent`** | `src/{lib,client}.rs` | ReAct agent loop (local or `--server` OpenAI HTTP/1.1 client), `SKILL.md` skills, KV compaction, 7 workspace-jailed tools |
| **`crates/helium-cli`** | `src/{main,args,cmd_data,cmd_train,cmd_infer,bench}.rs`, `src/moe/*` | Unified `helium` CLI (`pull`, `train`, `moe`, `serve`, `agent`), multi-turn tool-use GRPO, prefix-cached MoE server |

---

## CLI Quick Reference

| Command | Purpose |
| :--- | :--- |
| `helium pull <hf-repo> [file.gguf]` | Download HuggingFace GGUFs (`--auto` selects `Q4_K_M`) into `~/.cache/helium/models/` |
| `helium tokenize` / `prepare` | Train BPE tokenizer (`.hsftok`) and encode parallel binary shards (`.bin`) |
| `helium preflight` / `train` / `cpt` | Audit token budget, pretrain dense models (DDP + BF16/FP8 + WSD), continual pretrain |
| `helium sft` / `lora` / `merge-lora` / `dpo` / `grpo` | Post-training, LoRA merging, preference alignment, verifiable RL |
| `helium fetch-bench` / `eval-base` / `eval` | 7-task zero-shot benchmark suite, BPB, perplexity, and agentic eval |
| `helium export-hf` / `export-gguf` | Export to HuggingFace `safetensors` or GGUF v3 (`q4_k_m`, `q4_0`, `q8_0`, `f16`, `bf16`, `f32`) |
| `helium moe <cmd>` | `convert` (`--quant nf4\|mxfp4`), `inspect`, `plan`, `eval`, `generate`, `chat`, `sft`, `dpo`, `grpo` (`--max-turns`, `--tool-cmd`, `--devices`), `serve` (`--kv-fp8`, `--prefix-cache-mb`, `--draft-model`, JSON schema), `fixture` (`--deepseek` / `--deepseek-v4`) |
| `helium serve` / `generate` / `agent` / `chat` / `rag` | Serve/run `.hsf`, `--hf-dir`, or `--gguf` (auto-native `Q4_K_M`), ReAct agent (local or `--server <url>`), hybrid RAG |
| `helium cuda-selftest` / `cuda-attn-bench` / `bench` | GPU numerical self-tests, attention MMA benchmarks, throughput tests |

---

## Pure-Rust Scripts & Documentation

- **[`docs/home_rig.md`](docs/home_rig.md)** — Full Linux + CUDA 12.8+ workstation runbook for `2× RTX PRO 6000 Blackwell + 2× RTX 5090` (235B QLoRA, 30B serving, multi-GPU dense 1B+ pretraining, power & thermals).
- **[`docs/moe_qlora_design.md`](docs/moe_qlora_design.md)** — Design spec for `crates/helium-moe` and NF4 `.hsfq`.
- **[`docs/decode_kernels.md`](docs/decode_kernels.md)** — Paged KV cache, split-K Flash-Decoding, fused RoPE+append, and GPU Philox sampling.
- **[`docs/perf_l40s.md`](docs/perf_l40s.md)** — Kernel profiling log from L40S (`sm_89`) through Hopper (`sm_90`) and Blackwell (`sm_120`).
- **Pure-Rust Orchestration (`scripts/`):** `prep_corpus.rs` (Parquet streamer + 13-gram decontam), `run_pod_validate.rs` (budget-capped RunPod runner with verified auto-terminate), `run_pod_bake.rs`, `asan_bench.rs` (36-task C ASan/UBSan suite + multi-turn tool/reward harness), `gen_sft.rs`, `check_cuda.sh`.
