# Helium Superfluid (`hsf`)

A **zero-external-crate, zero-Python, pure Rust + C++20/CUDA** full-stack LLM forge for **foundational pretraining from scratch**, **100B–235B+ open-weight MoE QLoRA specialization**, **multi-turn verifiable tool-use RL (GRPO)**, **OpenAI-compatible serving**, and **autonomous agentic workflows**. Built from scratch without PyTorch, Python, or third-party Rust crates—only `std`, C++20, Apple Metal/Accelerate, NVIDIA CUDA/cuBLAS, and Google TPU PJRT.

---

## Table of Contents

- [What You Can Build (Use Cases & Capabilities)](#what-you-can-build-use-cases--capabilities)
- [Architecture Overview](#architecture-overview)
- [Workspace Crates](#workspace-crates)
- [Compute Backends](#compute-backends)
- [Dense Pretraining from Scratch (`helium train`)](#dense-pretraining-from-scratch-helium-train)
- [Large MoE, Dense 7B–72B & DeepSeek-V3/R1 QLoRA + Multi-Turn RL (`helium moe`)](#large-moe-dense-7b72b--deepseek-v3r1-qlora--multi-turn-rl-helium-moe)
- [Autonomous Agent Runtime, Hybrid RAG & OpenAI Server](#autonomous-agent-runtime-hybrid-rag--openai-server)
- [Corpus Sourcing & Zero-Python GPU Orchestration](#corpus-sourcing--zero-python-gpu-orchestration)
- [CLI Reference](#cli-reference)
- [Measured Benchmarks & Verification](#measured-benchmarks--verification)
- [Documentation Index](#documentation-index)

---

## What You Can Build (Use Cases & Capabilities)

Helium Superfluid is designed around **five production workflows** in a single compiled binary (`helium`):

1. **Train Foundational Dense Models from Scratch (`helium train`)**
   - Train custom decoder-only Transformers (`nano` 5M → `small` 82M → `medium` 287M → `coder-1b` 1.1B+ or custom `--dim/--layers/--heads`) with **true BF16 & FP8 (`cublasLtMatmul` E4M3, `HSF_FP8_GEMM=1`) mixed-precision GEMMs** (FP32 master weights + AdamW), **BF16 tensor-core FlashAttention MMA**, **fused RMSNorm/RoPE/Residual kernels**, **chunked `lm_head` + in-place cross-entropy**, **GPU activation checkpointing (`--grad-checkpoint`)**, **multi-GPU Data Parallelism (`--devices 0,1,...`)**, and **Warmup-Stable-Decay (`--schedule wsd`)**.
   - Stream, deduplicate, and 13-gram benchmark-decontaminate billions of tokens directly from Hugging Face Parquet datasets in pure Rust (`scripts/prep_corpus.rs`), evaluate on 7 zero-shot benchmarks (`helium fetch-bench` / `helium eval-base`), and export lossless HuggingFace BF16 safetensors (`helium export-hf`) or **pure-Rust GGUF v3** (`helium export-gguf`: `Q4_K_M`, `Q4_0`, `Q8_0`, `F16`, `BF16`, `F32` with embedded BPE/SentencePiece tokenizer).
2. **Specialize 7B–72B Dense & 30B–235B+ MoE Open-Weight Models on 1–2 GPUs (`helium moe`)**
   - Stream Hugging Face safetensors directly into a compact single-file **NF4 `.hsfq`** checkpoint (~18 GB for 30B, ~135 GB for 235B), deleting raw shards as they convert. Supports **Qwen3-MoE** (`30B-A3B`, `235B-A22B`), **Dense 7B–72B** architectures (`qwen3`, `llama`, `qwen2`, `mistral`; presets `qwen3-8b`/`32b`, `llama3-8b`/`70b`, `qwen2.5-7b`, `mistral-7b`), and **DeepSeek-V3 / R1 / V2-Lite** (Multi-Head Latent Attention + Shared Experts: `deepseek-v3`, `deepseek-r1`, `deepseek-v2-lite`).
   - Fine-tune with **SFT**, **DPO**, and **Verifiable GRPO** using custom **NF4 tensor-core CUDA kernels** (up to **230.7 TFLOP/s dense / 196.6 TFLOP/s grouped MoE** on RTX PRO 6000 Blackwell; **65–77% peak** on RTX 5090) plus **Blackwell Native MXFP4 (`E2M1` + `E8M0`, 4.25 bpw)** quantization & CUDA kernels (`sm_120` + fallback), **2-GPU layer splitting + GPipe `--micro-batches` overlap**, and automatic HuggingFace **PEFT export** (`peft/adapter_model.safetensors`, loadable in vLLM/HF).
3. **Train Execution-Verified Multi-Turn Tool-Use Models (`helium moe grpo --max-turns N --tool-cmd ...`)**
   - Plug any external compiler, test runner, sanitizer (`cc -fsanitize=address,undefined`), linter, or domain verifier into `--tool-cmd` and `--reward-cmd`.
   - Rollouts run in batched multi-turn loops where the model receives live tool diagnostics between turns, stops early on `__DONE__`, and trains strictly on assistant tokens (prompt + tool output masked with `-100`).
4. **Serve Models Locally or on Multi-GPU Workstations (`helium serve` / `helium moe serve`)**
   - OpenAI-compatible HTTP/1.1 API (`/v1/chat/completions`, `/v1/completions`, `/v1/models`, `/health`) with **SSE streaming**, OpenAI `tool_calls`, **dynamic request batching**, and **lossless speculative decoding (`--draft-model --spec-k`)**.
   - **CUDA Graphs** + **FP8 (`E4M3FN`) paged KV cache (`--kv-fp8`, 2× smaller KV VRAM vs. BF16)** + split-K Flash-Decoding on NVIDIA GPUs (**106–136 tok/s** b1 / **838 tok/s** b64 on Qwen3-30B-A3B), and **`Q4_0` (~6.4× smaller RAM, ~650 MB for 1.1B) / `Q8_0` (~3.2× smaller RAM)** quantized inference + direct **`--gguf`** loading on Apple Silicon Metal / CPU.
5. **Run Autonomous Sandboxed Coding Agents with Hybrid RAG (`helium agent` / `helium chat` / `helium rag`)**
   - Built-in ReAct loop with `<|thought|>` reasoning, `SKILL.md` skill loading, automatic KV-cache context compaction, hybrid **BM25 + dense RAG** indexing (`.hsfrag`), and workspace-jailed tools (`read_file`, `write_file`, `edit_file`, `list_dir`, `grep_search`, `find_files`, `run_command`).

---

## Architecture Overview

```mermaid
flowchart TB
    subgraph DENSE["1 · Foundational Dense Pretraining (helium train)"]
        direction LR
        CORPUS["prep_corpus.rs<br/>Pure-Rust Parquet streamer<br/>13-gram benchmark decontam"]
        TOK["helium tokenize + prepare<br/>Byte-Level BPE (.hsftok)<br/>& sharded .bin datasets"]
        PT["helium train (--devices 0,1)<br/>BF16/FP8 GEMMs + FlashAttn MMA<br/>Fused RMSNorm/RoPE + DDP + WSD"]
        EVAL["helium eval-base + export-hf/gguf<br/>7 zero-shot benchmarks<br/>HF BF16 & GGUF v3"]
        CORPUS --> TOK --> PT --> EVAL
    end

    subgraph MOE["2 · Dense 7B–72B, MoE & DeepSeek-V3/R1 QLoRA + RL (helium moe)"]
        direction LR
        CONV["helium moe convert --hf-repo<br/>Streaming HF -> NF4 (.hsfq)"]
        POST["helium moe sft / dpo / grpo<br/>2-GPU GPipe + NF4/MXFP4 Kernels<br/>Multi-turn --tool-cmd & --reward-cmd"]
        PEFT["adapter.safetensors + peft/<br/>Resumable + HF/vLLM compatible"]
        CONV --> POST --> PEFT
    end

    subgraph RUNTIME["3 · Serving & Autonomous Agent Runtime"]
        direction LR
        SERVE["helium [moe] serve<br/>OpenAI SSE + Dynamic Batching<br/>FP8 KV + Speculative + Q4_0/GGUF"]
        AGENT["helium agent / chat<br/>ReAct + SKILL.md + Hybrid RAG<br/>+ workspace-jailed tools"]
    end

    EVAL --> SERVE
    PEFT --> SERVE
    SERVE --> AGENT

    classDef dense fill:#e8f1ff,stroke:#2563eb,color:#172554
    classDef moe fill:#e8f8ee,stroke:#15803d,color:#052e16
    classDef runtime fill:#fff7dc,stroke:#b45309,color:#451a03
    class CORPUS,TOK,PT,EVAL dense
    class CONV,POST,PEFT moe
    class SERVE,AGENT runtime
```

### Crate Dependency Graph

```mermaid
flowchart LR
    K["helium-kernels<br/>(C++20 / CUDA / Metal / TPU)"] --> C["helium-core<br/>(Dense, Q4_0/Q8_0, GGUF v3, LoRA)"]
    K --> M["helium-moe<br/>(MoE/Dense/DeepSeek QLoRA, FP8 KV)"]
    T["helium-tokenizer<br/>(Byte-Level BPE + ChatML/FIM)"] --> TR["helium-train<br/>(Pretrain DDP, CPT, SFT, DPO, GRPO)"]
    C --> TR
    C --> S["helium-serve<br/>(OpenAI HTTP/SSE + tools)"]
    M --> S
    T --> S
    C --> A["helium-agent<br/>(ReAct loop + SKILL.md + tools)"]
    T --> A
    TR --> CLI["helium-cli<br/>(unified `helium` binary)"]
    M --> CLI
    S --> CLI
    A --> CLI
```

---

## Workspace Crates

| Crate | Purpose | Key Implementations |
| :--- | :--- | :--- |
| **`crates/helium-kernels`** | Native compute engine (C++20 + CUDA + Metal) | Modular FFI (`src/{dense,qlora,moe_ops,decode_gpu}.rs`), dense CUDA trainer (`helium_cuda_trainer.cuh`: BF16 & FP8 `cublasLtMatmul` E4M3 GEMMs, fused RMSNorm/RoPE/Residual kernels, chunked `lm_head`+CE, GPU activation checkpointing, P2P multi-GPU DDP), BF16 FlashAttention MMA (`helium_attn_mma.cuh`), NF4 tensor-core QLoRA/MoE GEMMs (`helium_qlora.cu`), Blackwell native MXFP4 (`helium_fp4.cuh`: `E2M1`+`E8M0`, 4.25 bpw), FP8 `E4M3FN` paged KV + split-K Flash-Decoding + Philox GPU sampling (`helium_decode.cu`), Apple Metal/Accelerate/NEON (`Q4_0`/`Q8_0`), Google TPU PJRT |
| **`crates/helium-moe`** | Dense 7B–72B, MoE & DeepSeek-V3/R1 QLoRA runtime | Streaming HF safetensors loader, bit-exact NF4 quantization, single-file `.hsfq` format, Dense 7B–72B (`qwen3`, `llama`, `qwen2`, `mistral`) + **DeepSeek-V3 / R1 / V2-Lite** MLA & shared experts (`deepseek.rs`), `GpuQwen3Moe` (2-GPU layer split, GPipe `--micro-batches`, CUDA Graphs, FP8 KV cache `--kv-fp8`, lossless speculative decoding `--draft-model`, `HostBackend` CPU multi-GPU emulator), PEFT export/import, `gpu::plan` VRAM planner |
| **`crates/helium-core`** | Dense model architecture, GGUF & optimizer | Pre-RMSNorm Decoder-Only `Transformer`, GQA, QK-Norm, NTK-aware RoPE scaling, `MoeLayer`, `QuantizedTransformer` (`Q4_0` & `Q8_0`), **pure-Rust GGUF v2/v3 export & reader** (`gguf.rs`: `Q4_K_M`, `Q4_0`, `Q8_0`, `F16`, `BF16`, `F32` + embedded BPE/SentencePiece tokenizer), `LoraAdapter` (`HSFLORA1`), `AdamW` (cosine & WSD schedules), `KvCache`, `SamplerConfig`, `.hsf` & HuggingFace `safetensors` I/O |
| **`crates/helium-train`** | Training & alignment algorithms | Modular trainers (`src/{dataset,pretrain,sft,rl,cpt}.rs`): `TokenDataset`, `MmapTokenDataset`, `ShardedMmapDataset` (size-proportional mixing + per-domain validation holdouts), `SftDataset` (assistant-only loss masking), `train_pretrain` (single-GPU & multi-GPU DDP), `train_cpt` (replay mix + WSD + L2-SP), `train_sft`, `train_lora`, `train_dpo`, `train_grpo` / `train_grpo_agent` |
| **`crates/helium-tokenizer`** | Zero-dep Byte-Level BPE | `BpeTokenizer::train`, `.hsftok` binary format, HuggingFace `tokenizer.json` & embedded GGUF tokenizer loader (`Tokenizer::load_auto`), parallel encoding, ChatML, `<|thought|>`, `<|tool_call|>`, and Fill-in-the-Middle tokens |
| **`crates/helium-serve`** | OpenAI-compatible HTTP/1.1 server | `GET /health`, `GET /v1/models`, `POST /v1/completions`, `POST /v1/chat/completions` (SSE streaming + JSON + `tool_calls`), **dynamic request batching**, supporting both dense (`Fp32`/`Q8_0`/`Q4_0`/`--gguf`) and `helium moe serve` (with `--kv-fp8` and `--draft-model`) |
| **`crates/helium-agent`** | Autonomous coding & REPL runtime | `generate_text` / `run_agent` / `run_repl`, KV-cache context compaction, `SKILL.md` loader, resilient tool-call parser, and 7 workspace-jailed tools |
| **`crates/helium-cli`** | Unified CLI binary (`helium`) | Modular CLI (`src/{args,cmd_data,cmd_train,cmd_infer}.rs` + `src/moe/`): all dense pretraining/post-training/eval/export/agent/serve commands + full `helium moe` suite (convert, plan, eval, generate, chat, sft, dpo, multi-turn tool-use grpo, serve) |

---

## Compute Backends

| Backend | Build Flag | Acceleration Path |
| :--- | :--- | :--- |
| **NVIDIA CUDA (Linux / Cloud / Workstation)** | `cargo build --release --no-default-features --features cuda -p helium-cli` | Auto-detects host GPU compute capability via `nvidia-smi` (`sm_80`, `sm_89`, `sm_90`, `sm_120`) for native SASS; cuBLAS BF16 & `cublasLtMatmul` FP8 E4M3 Tensor Cores (`HSF_FP8_GEMM=1`), fused RMSNorm/RoPE/Residual, FlashAttention MMA, custom NF4 & Blackwell native MXFP4 (`E2M1`+`E8M0`) kernels, FP8 `E4M3FN` paged KV cache, CUDA Graphs, P2P multi-GPU DDP & GPipe |
| **Apple Silicon (Default on macOS)** | `cargo build --release` | Apple Metal GPU (`helium_metal.mm`) with `Q4_0` & `Q8_0` quantized matvec + Apple `Accelerate` BLAS + ARM NEON SIMD + C++20 thread pool; `--backend cpu` also runs the full `helium moe` stack via host-emulated device kernels |
| **Google TPU (PJRT)** | `--backend tpu` | PJRT C API bridge (`helium_tpu.cpp`) |
| **Pure CPU** | `--backend cpu` | Multi-threaded C++20 `ThreadPool` (`--threads <N>`) |

---

## Dense Pretraining from Scratch (`helium train`)

### Model Presets (`crates/helium-core/src/config.rs`)

| Preset | Layers | Hidden Dim | FFN Dim | Heads (Q / KV) | Max Seq Len | Approx. Params (32k vocab) |
| :--- | ---: | ---: | ---: | ---: | ---: | :--- |
| `nano` | 4 | 256 | 688 | 8 / 2 | 1,024 | ~5M (fast local smoke tests & CI) |
| `small` | 12 | 768 | 2,048 | 12 / 4 | 4,096 | ~82M (`312 MB` FP32 → `96 MB` `Q8_0`) |
| `moe-small` | 8 | 512 | 1,024 | 8 / 2 | 4,096 | 8-expert MoE, top-2 active |
| `medium` | 16 | 1,024 | 2,816 | 16 / 4 | 4,096 | ~287M |
| `coder-1b` (`1b`) | 22 | 2,048 | 5,632 | 32 / 4 | 8,192 | **~1.10B** (GQA 8:1, QK-Norm, SwiGLU, RoPE `500k`) |

### End-to-End 1B Pretraining Pipeline (Single- or Multi-GPU DDP)

```bash
# 1. Build with native CUDA SASS
cargo build --release --no-default-features --features cuda -p helium-cli
rustc -O --edition 2021 scripts/prep_corpus.rs -o target/prep_corpus

# 2. Fetch 7 zero-shot benchmarks (also used for 13-gram corpus decontamination)
./target/release/helium fetch-bench --out /workspace/bench --limit 500

# 3. Stream & deduplicate FineWeb-Edu + Cosmopedia-v2 + OpenWebMath + Code (pure Rust Parquet)
./target/prep_corpus --corpus-dir /workspace/corpus --bench-dir /workspace/bench \
  --fineweb-mb 3500 --cosmo-mb 2000 --owm-mb 500 --code-mb 1200 --download-par 4

# 4. Train 32k Byte-Level BPE tokenizer & encode parallel binary shards
./target/release/helium tokenize --data /workspace/corpus --out artifacts/helium_1b.hsftok --vocab-size 32768
mkdir -p /workspace/shards
for d in fineweb_edu cosmopedia open_web_math python_code; do
  ./target/release/helium prepare --data /workspace/corpus/$d --tok artifacts/helium_1b.hsftok \
    --out /workspace/shards/${d}.bin --max-mb 4500
done
head -c 4000000 /workspace/corpus/fineweb_edu/* > /tmp/val.txt
./target/release/helium prepare --data /tmp/val.txt --tok artifacts/helium_1b.hsftok --out /workspace/shards/val.bin

# 5. Pretrain 1.1B dense model across 2 GPUs (DDP) with BF16 GEMMs, FlashAttn MMA, chunked CE & WSD
./target/release/helium train --preset coder-1b --bin /workspace/shards --tok artifacts/helium_1b.hsftok \
  --out artifacts/helium_1b_base.hsf --seq-len 2048 --batch-size 4 --grad-accum 32 --steps 4500 \
  --lr 3e-4 --min-lr 3e-5 --warmup 200 --weight-decay 0.1 --schedule wsd --wsd-decay 0.15 \
  --eval-every 300 --devices 0,1

# 6. Evaluate on all 7 zero-shot benchmarks & export HuggingFace BF16 safetensors or GGUF v3
./target/release/helium eval-base --ckpt artifacts/helium_1b_base.hsf --tok artifacts/helium_1b.hsftok \
  --tasks /workspace/bench --limit 500 --json-out artifacts/eval_1b.json
./target/release/helium export-hf --ckpt artifacts/helium_1b_base.hsf --out artifacts/helium_1b_hf --dtype bf16
./target/release/helium export-gguf --ckpt artifacts/helium_1b_base.hsf --tok artifacts/helium_1b.hsftok \
  --out artifacts/helium_1b_q4_k_m.gguf --quant q4_k_m
```

**Dense CUDA safety nets & tuning flags:**
- `helium cuda-selftest` — cross-checks GPU trainer forward/backward/AdamW against CPU FP32 reference.
- `helium cuda-attn-bench` — micro-benchmarks tensor-core MMA vs. tiled vs. naive attention.
- `--grad-checkpoint` — layer-wise GPU activation checkpointing (~10× lower activation VRAM; fits `coder-1b` `seq=2048, b=8` in 25 GiB).
- `--devices <0|0,1|auto>` — P2P multi-GPU Data Parallelism (with pinned-host fallback if P2P is unavailable).
- `HSF_FP8_GEMM=1` — enables **FP8 (`cublasLtMatmul` E4M3)** dense pretraining GEMMs alongside fused RMSNorm/RoPE/Residual kernels (verified on Ada `sm_89` / Hopper `sm_90` / Blackwell `sm_120`).
- `HSF_CUDA_PROFILE=1` (per-phase ms breakdown), `HSF_BF16_GEMM=0` (TF32 A/B fallback), `HSF_LM_CHUNK=512`, `scripts/check_cuda.sh` (offline macOS clang CUDA syntax check).

---

## Large MoE, Dense 7B–72B & DeepSeek-V3/R1 QLoRA + Multi-Turn RL (`helium moe`)

Specialize open-weight **Qwen3-MoE** (`30B-A3B` on 1× 32–48 GB GPU; `235B-A22B` on 2× 80–96 GB GPUs), **Dense 7B–72B** (`qwen3`, `llama`, `qwen2`, `mistral`; presets `qwen3-8b`, `qwen3-32b`, `llama3-8b`, `llama3-70b`, `qwen2.5-7b`, `mistral-7b`), and **DeepSeek-V3 / R1 / V2-Lite** (MLA + Shared Experts: `deepseek-v3`, `deepseek-r1`, `deepseek-v2-lite`) with zero Python:

```bash
# 0. Try the full pipeline on a laptop with --backend cpu
helium moe fixture --out /tmp/tiny && helium moe generate --backend cpu --model /tmp/tiny --prompt hi --max-new 8

# 1. Inspect exact per-GPU VRAM budget before launching (MoE, Dense 7B–72B, or DeepSeek-V3/R1)
helium moe plan --model 235b --seq 2048 --devices 0,1 --split 47,47 --gpu-mem-gb 96,96
helium moe plan --model llama3-70b --seq 4096 --devices 0,1 --split 40,40 --gpu-mem-gb 48,48
helium moe plan --model deepseek-v3 --seq 4096 --devices 0,1 --gpu-mem-gb 96,96

# 2. Stream directly from Hugging Face -> single-file NF4 .hsfq (deletes raw shards as consumed)
helium moe convert --hf-repo Qwen/Qwen3-235B-A22B --out models/q235.hsfq --download-dir /tmp/dl --keep 3 --dl-jobs 4

# 3. QLoRA SFT with 2-GPU GPipe micro-batch overlap (--micro-batches 4)
helium moe sft --model models/q235.hsfq --devices 0,1 --split 47,47 --micro-batches 4 \
  --data sft.jsonl --eval-frac 0.02 --out runs/sft --seq 2048 --batch 1 --grad-accum 16 \
  --epochs 2 --lr 1e-4 --lora-r 16 --lora-alpha 32 --lora-targets q,k,v,o

# 4. Multi-Turn Execution-Verified Tool-Use GRPO (live compiler/sanitizer/verifier feedback between turns)
helium moe grpo --model models/q235.hsfq --devices 0,1 --split 47,47 --micro-batches 2 \
  --prompts tasks.jsonl --out runs/grpo --max-turns 3 \
  --tool-cmd "./target/asan_bench tool" --tool-timeout 25 \
  --reward-cmd "./target/asan_bench reward" --reward-jobs 8 --reward-timeout 25 \
  --steps 20 --prompts-per-step 2 --group 4 --micro 2 --max-seq 2048 --max-new 384 \
  --lr 2e-5 --beta 0.04 --lora-r 16 --lora-alpha 32 --no-think

# 5. Serve with OpenAI-compatible API, dynamic request batching, FP8 KV cache, and lossless speculative decoding
helium moe serve --model models/q235.hsfq --adapter runs/grpo/adapter.safetensors \
  --devices 0,1 --split 47,47 --kv-fp8 --draft-model models/q30.hsfq --spec-k 4 --port 8080
```

**Multi-Turn Tool-Use GRPO Protocol (`--max-turns`, `--tool-cmd`, `--reward-cmd`):**
- On each turn `1..N`, Helium generates completions in parallel (`generate_batch`), passes each active completion on `stdin` to `--tool-cmd` (with `HELIUM_PROMPT`, `HELIUM_ANSWER`, `HELIUM_SAMPLE`, `HELIUM_TURN`, `HELIUM_HISTORY` in env).
- If `--tool-cmd` prints `__DONE__`, the rollout stops early; otherwise its stdout is appended as a `user` feedback turn and the model iterates.
- During the GRPO policy-gradient update (`grpo_loss_masked`), prompt tokens and tool-feedback tokens are strictly masked with `-100` so gradients flow **only** through assistant tokens.
- Every trainer automatically writes `metrics.jsonl`, `checkpoint-<step>.safetensors`, resumable `adapter.safetensors`, and HuggingFace/vLLM-compatible `peft/adapter_model.safetensors` + `adapter_config.json`.

See [`docs/moe_qlora_design.md`](docs/moe_qlora_design.md) for the full design spec and [`docs/home_rig.md`](docs/home_rig.md) for a multi-GPU Blackwell workstation runbook.

---

## Autonomous Agent Runtime, Hybrid RAG & OpenAI Server

```bash
# Build a hybrid BM25 + dense RAG index over any repo or document tree
./target/release/helium rag index --data crates --out artifacts/helium_rag.hsfrag

# Run the autonomous ReAct coding agent with Q4_0 (~6.4x smaller RAM, ~650 MB for 1.1B) or Q8_0 quantization
./target/release/helium agent --quantize q4 --ckpt artifacts/helium_1b_base.hsf \
  --tok artifacts/helium_1b.hsftok --skills-dir ./skills --rag artifacts/helium_rag.hsfrag \
  --workspace . --temp 0.2 --prompt "Summarize crates/helium-core/src/sampler.rs."

# Load any GGUF v2/v3 file directly (auto-loads embedded BPE/SentencePiece tokenizer) & serve OpenAI API
./target/release/helium serve --gguf artifacts/helium_1b_q4_0.gguf --quantize q4 --port 8080
```

Built-in workspace-jailed tools: `read_file`, `write_file`, `edit_file`, `list_dir`, `grep_search`, `find_files`, `run_command`.

---

## Corpus Sourcing & Zero-Python GPU Orchestration

All dataset, benchmark, and cloud-orchestration scripts are **pure Rust** (`rustc -O`) with zero Python:

- **[`scripts/prep_corpus.rs`](scripts/prep_corpus.rs)**: Built-in Parquet reader (Thrift compact protocol, PLAIN/dictionary, v1/v2 pages, Snappy) streaming `fineweb-edu`, `cosmopedia-v2`, `open-web-math`, `codeparrot-clean`, `CodeAlpaca-20k`, and `GSM8K` with exact dedup and 13-gram benchmark decontamination.
- **[`scripts/run_pod_validate.rs`](scripts/run_pod_validate.rs)**: Single-pod RunPod orchestrator with hard wall-clock & dollar caps, CSV cost ledger, `--download <remote:local>` artifact retrieval, and verified `podTerminate` on exit or failure.
- **[`scripts/run_pod_bake.rs`](scripts/run_pod_bake.rs)**: End-to-end RunPod dense pretraining + SFT + DPO/GRPO baker.
- **[`scripts/asan_bench.rs`](scripts/asan_bench.rs)**: Execution-verified C memory-safety patching & bug-reproduction suite (36 CVE-class C tasks = 72 patch/repro items, compiled with `cc -O0 -g -fsanitize=address,undefined`), providing `self-check`, `export`, `tool`, `reward`, `rft`, and multi-turn `eval --max-turns N`.
- **[`scripts/gen_sft.rs`](scripts/gen_sft.rs)**: Generates grounded agent tool-use trajectories and DPO preference pairs.

---

## CLI Reference

| Subcommand | Description |
| :--- | :--- |
| `helium tokenize` / `prepare` | Train Byte-Level BPE tokenizer (`.hsftok`) and encode parallel binary shards (`.bin`) |
| `helium init` / `inspect` | Initialize preset or custom models; print parameter counts & FP32/BF16/Q8_0/Q4_0 footprints |
| `helium preflight` | Pre-training data/epoch audit, 12-step pilot check, VRAM & cost estimate |
| `helium train` | Dense causal LM pretraining (BF16 & FP8 `HSF_FP8_GEMM=1` GEMMs, fused RMSNorm/RoPE/Residual, FlashAttn MMA, chunked CE, `--grad-checkpoint`, `--devices` DDP, `--schedule wsd\|cosine`) |
| `helium cpt` / `pack-cpt` | Continual Pre-Training with replay `--mix`, WSD, `--freeze-embeddings`, `--l2sp` |
| `helium sft` / `lora` / `merge-lora` | Supervised Fine-Tuning (assistant-only masking) and LoRA training/merging |
| `helium dpo` / `grpo` / `grpo-agent` | Preference alignment and verifiable RL with `--verify` or `--sft-anchor` |
| `helium fetch-bench` / `eval-base` | Download & evaluate 7 zero-shot benchmarks (HellaSwag, ARC-E/C, PIQA, SciQ, OBQA, WinoGrande) + BPB |
| `helium export-hf` / `export-gguf` | Export `.hsf`/HF/GGUF checkpoint to HuggingFace `safetensors` (`--dtype bf16\|fp32`) or **pure-Rust GGUF v3** (`--quant q4_k_m\|q4_0\|q8_0\|f16\|bf16\|f32` with embedded tokenizer) |
| `helium moe <cmd>` | Full MoE, Dense 7B–72B & DeepSeek-V3/R1 QLoRA suite: `convert`, `plan`, `eval`, `generate`, `chat`, `sft`, `dpo`, `grpo` (multi-turn tool-use), `serve` (`--kv-fp8`, `--draft-model --spec-k`, dynamic batching), `fixture` |
| `helium rag` / `serve` / `generate` / `agent` / `chat` | Hybrid BM25+dense RAG, OpenAI HTTP/SSE server, inference (`--gguf`, `--quantize fp32\|q8\|q4`), ReAct agent, and REPL |
| `helium cuda-selftest` / `cuda-attn-bench` / `bench` | GPU numerical verification, attention MMA micro-benchmarks, and training throughput tests |

---

## Measured Benchmarks & Verification

- **Test Suite (`cargo test --workspace --release`):** **148+ unit & integration tests passing** (`0` failed, `0` skipped, `0` Python files in repo), plus CUDA-stub compilation check (`HSF_CUDA_STUBS=1`) and offline clang CUDA syntax verification (`scripts/check_cuda.sh`).
- **NF4 & Blackwell Native MXFP4 Tensor-Core Kernels (`qlora_bench` + `helium_fp4.cuh`):**
  - **NF4 v2 (`ldmatrix` + L2 grid swap + warp-LUT + 48 KB XOR-swizzle, bit-exact `max|v2-v1| = 0.0`):**
    - **NVIDIA RTX PRO 6000 Blackwell (`sm_120`):** **`230.7 TFLOP/s`** `dense_bwd`, **`213.9 TFLOP/s`** `dense_fwd`, **`196.6 TFLOP/s`** 235B MoE `gate_up_bwd` (**2.39×** vs. v1), **`181.2 TFLOP/s`** `gate_up (SwiGLU)`, **`177.2 TFLOP/s`** `down (FWD)` (**2.21×** vs. v1).
    - **NVIDIA RTX 5090 (`sm_120`):** **`136–161 TFLOP/s`** (**65–77%** of 5090 BF16/FP32-acc peak).
  - **Blackwell Native MXFP4 (`E2M1` + `E8M0`, 4.25 bpw):** Block-32 quantizer, dequantizer, small-M GEMV, and tiled GEMM CUDA kernel path (`sm_120` native + fallback) with FP64 reference self-test (`hsf_mxfp4_selftest`).
- **Qwen3-235B-A22B QLoRA Training & Multi-Turn Execution-Verified GRPO (`2× RTX PRO 6000 Blackwell`, `--split 47,47`):**
  - Training (`seq=2048`): **`956 tok/s`** (`--micro-batches 1`) → **`1,118 tok/s`** with **2-GPU GPipe overlap (`--micro-batches 4`, +17%)** at `70.9 / 72.0 GiB` VRAM per GPU.
  - Strictly held-out 24-item C ASan/UBSan suite (`cc -O0 -fsanitize=address,undefined`, 0% refusals, 100% compile):
    - Stock 235B (1-turn `pass@1`): **58.3%** overall (**41.7%** bug reproducers, **75.0%** patches).
    - Stock 235B + Helium 3-turn ASan loop (`pass@3`): **75.0%** overall (**66.7%** reproducers, **83.3%** patches).
    - **Helium Multi-Turn ASan-GRPO 235B (20 steps):** **`62.5%` `pass@1`** (**`58.3%` reproducers, +16.7%**), **`79.2%` `pass@3`** (**`83.3%` reproducers, +41.7% over 1-turn stock**), faster solves (`1.75 → 1.62` avg turns), mean reward `0.8458 → 0.8729`.
- **Qwen3-30B-A3B Inference, FP8 KV Cache & Training:**
  - Decode (CUDA Graphs): **`106 tok/s`** b1 / **`838 tok/s`** b64 on L40S; **`136 tok/s`** b1 on RTX 5090 (fits in 32 GB).
  - **FP8 (`E4M3FN`) Paged KV Cache (`--kv-fp8`):** **2× smaller KV VRAM vs. BF16**, verified **token-for-token identical** on NVIDIA L40S (`sm_89`).
  - Training (`seq=2048`): **`3,670 tok/s`** on L40S.
  - Execution-verified C ASan RFT+GRPO (L40): Reproducer `pass@1` **`37.5% → 50.0%` (+12.5%)**, Overall **`56.3% → 62.5%` (+6.25%)**.
- **Dense 1.10B Pretraining (`coder-1b`, `seq=2048`, BF16/FP8 GEMMs + Fused RMSNorm/RoPE/Residual + FlashAttention MMA + Chunked CE + Multi-GPU DDP):**
  - **2× NVIDIA H100 80GB HBM3 (SXM5, `--devices 0,1`):** **`62,568 tok/s`** (~490 TFLOP/s effective) across FineWeb-Edu + Cosmopedia-v2 + OpenWebMath + Python Code, reaching **`val_ppl 5.42`** and **7-benchmark zero-shot mean `43.0% acc_norm`** (vs. `32.1%` random chance): **SciQ `65.6%`**, **PIQA `60.0%`**, **WinoGrande `54.4%`**, **ARC-Easy `39.2%`**, **HellaSwag `39.2%`**.
  - **FP8 (`cublasLtMatmul` E4M3, `HSF_FP8_GEMM=1`) + Fused RMSNorm/RoPE/Residual:** Verified end-to-end on NVIDIA L40S (`sm_89`).
  - **2× NVIDIA A40 (`--devices 0,1`, `--grad-checkpoint`):** **`11,750 tok/s`** (**1.82×** PCIe DDP scaling, `25.1 GiB` VRAM/GPU).
- **Apple M4 Pro (`Apple Metal GPU`):** `small` (`82M`) `--quantize q8` in `96.4 MB` RAM; `medium` (`287M`) `--quantize q8` at **`40.4–42.1 tok/s`** (`331 MB` RAM); **`--quantize q4` (`Q4_0`)** delivers **~6.4× smaller RAM than FP32** (**~650 MB** for `1.1B`).

---

## Documentation Index

- **[`docs/home_rig.md`](docs/home_rig.md)** — Complete Linux + CUDA 12.8+ workstation runbook for `2× RTX PRO 6000 Blackwell + 2× RTX 5090` (235B QLoRA, 30B serving, multi-GPU dense 1B+ pretraining, power & thermal tuning).
- **[`docs/moe_qlora_design.md`](docs/moe_qlora_design.md)** — Architecture and kernel specification for `crates/helium-moe` and NF4 `.hsfq` checkpoints.
- **[`docs/decode_kernels.md`](docs/decode_kernels.md)** — Paged KV cache, split-K Flash-Decoding, fused RoPE+append, and GPU Philox sampling design.
- **[`docs/perf_l40s.md`](docs/perf_l40s.md)** — Performance profiling log from L40S (`sm_89`) through Blackwell (`sm_120`).
