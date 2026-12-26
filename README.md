# Helium Superfluid (`hsf`)

**A zero-Python, zero-external-crate, pure Rust + C++20/CUDA/ROCm single-binary LLM engine.**

Train foundational models from scratch, specialize open-weight dense and MoE models (**7B–235B+**) into domain experts with continual pretraining (CPT), QLoRA SFT, preference alignment (DPO), multi-turn verifiable RL (GRPO), and hybrid RAG, quantize and run **GGUF / NF4 / MXFP4 / FP8** models on NVIDIA GPUs, AMD ROCm GPUs, or Apple Silicon, and serve OpenAI-compatible APIs or autonomous coding agents — built entirely on `std`, C++20, CUDA/cuBLAS/cuBLASLt, AMD ROCm/HIP/hipBLAS, Apple Metal/Accelerate, and Google TPU PJRT.

> **339/339 tests passing** (CUDA) · **338/338** (macOS) · **0 warnings** · **0 Python files** · **0 third-party Rust crates**

---

## Proven Capabilities & Impact

Helium is designed to take general-purpose open-weight foundational models and systematically elevate them for demanding, specialized technical domains — such as security analysis, vulnerability triage, systems engineering, and domain-specific software development — while preserving general coding and agentic tool-use capabilities.

- **Compounding Multi-Stage Specialization (CPT + RAFT-SFT + RAG):** Combining cross-document-masked continual pretraining (CPT), calibrated rsLoRA retrieval-augmented fine-tuning (`--rag`, `--rag-min-score`, `--rag-prob`), and hybrid BM25 + dense RAG at inference delivers compounding gains over both stock models and retrieval-only baselines — strengthening closed-book domain recall, improving retrieved-context grounding, and increasing resilience to noisy/distractor retrieval.
- **Cross-Domain Transfer Beyond Memorization:** Training on real-world technical artifacts (such as patches, advisories, and subsystem documentation) transfers across related codebases and architectures rather than relying solely on surface memorization.
- **Agent-Ready Specialization Without Catastrophic Regression:** Co-training with domain knowledge, retrieved-context examples, and tool-call trajectories turns models that otherwise deflect, lose track of schemas, or break under long retrieved context into reliable drop-in backends for live IDE coding agents (Roo Code, Cline, OpenCode, Continue, and `helium agent`) while retaining general software-engineering tool use.
- **Verifiable Multi-Turn RL (`helium moe grpo`):** Pairing batched rollouts with external compilers, sanitizers, test suites, or analysis harnesses enables iterative self-correction across multiple turns, optimizing directly against deterministic execution feedback rather than static text alone.
- **End-to-End Single-Binary Deployment:** Trained LoRA/rsLoRA adapters (both native `helium-moe-lora` and HuggingFace PEFT directories) fold directly into NF4-round-tripped base weights (`--nf4-base --peft-adapter`) and export to compact GGUF with full scaled-RoPE metadata (`llama3`, `linear`, `yarn`) for high-throughput GPU or Apple Silicon serving with native hybrid BM25 + dense RAG — no Python runtime, external server stack, or glue framework required.

---

## Capabilities at a Glance

| Area | What Helium Can Do | Proven Capabilities & Scope |
| :--- | :--- | :--- |
| **Pretraining from Scratch** | Train dense decoder-only LLMs (`5M` → `1B+` or custom architectures) with BF16/FP8 Tensor Cores, FlashAttention MMA, fused RMSNorm/RoPE/Residual, chunked cross-entropy, GPU gradient checkpointing, **Multi-GPU DDP**, and **WSD** schedules. | Scales across single and multi-GPU NVIDIA rigs with decontaminated pure-Rust Parquet streaming and built-in zero-shot evaluation. |
| **Domain Specialization & QLoRA (2B–284B+ / V4)** | Stream Hugging Face safetensors (incl. compressed-tensors INT4/MXFP4 & FP8) directly into single-file **NF4 / Blackwell MXFP4 `.hsfq`** (deleting raw shards as they convert) and run cross-document-masked **CPT**, **length-grouped RAFT-SFT** (`--rag`, `--rag-min-score`, `--rag-prob`, `--rslora`, `--group-by-length`), **DPO**, and **GRPO** with GPU-resident fused MLA/Gemma/MXFP4 kernels, chunked GPU `ce_rows`, best-eval checkpointing (`best_peft/`), and multi-GPU **GPipe** layer sharding. | Supports **Gemma 1 / 2 / 3 / 4** (dense, `26B-A4B` parallel MoE, and `E2B`/`E4B` PLE + Shared-KV), **Qwen3-MoE**, **Dense** (`Qwen3`, `Qwen2.5`, `Llama-3/3.1`, `Mistral` with `llama3`/`linear`/`yarn` scaled RoPE), **DeepSeek-V3 / R1 / V2-Lite**, **Kimi (`Moonlight-16B-A3B` / `Kimi-K2`, pure-Rust TikToken)**, **GLM-4 MoE (`GLM-4.7-Flash`)**, and **DeepSeek-V4** (mHC, CSA + Lightning Indexer, Hash-Routing, `mmap` **Engram**). Delivers compounding domain gains that beat RAG-only baselines. |
| **Multi-Turn Tool-Use RL (GRPO)** | Plug any external compiler, sanitizer (`cc -fsanitize=address,undefined`), test runner, or custom verifier into `--tool-cmd` and `--reward-cmd` for batched multi-turn rollouts with strict `-100` prompt/tool loss masking. | Enables iterative multi-turn reasoning and self-repair on execution-verified coding and bug-reproduction tasks, substantially outperforming single-turn base models. |
| **Quantization, Merging & Interop** | **NF4** & **Blackwell MXFP4** (`--quant mxfp4`) `.hsfq`, **FP8** (`E4M3` GEMMs + `E4M3FN` KV cache), **GGUF v2/v3 export & zero-expansion reader** (`Q4_K_M`, `Q6_K`, `Q5_K`, `Q4_0`, `Q8_0`, `F16`, `BF16`, `F32`, full `llama3`/`linear`/`yarn` RoPE scaling + `rope_freqs.weight`), **NF4-parity LoRA/PEFT-to-GGUF merging** (`--nf4-base --peft-adapter`), **HF `safetensors` & PEFT**, and native **CUDA / Apple Metal / NEON / AVX2** quantized kernels. | Seamless round-trip between HuggingFace, Helium QLoRA/PEFT adapters, and compact GGUF artifacts with near-identical serving parity on both data-center GPUs and local Apple Silicon laptops (`helium pull <hf-repo> --auto`). |
| **High-Throughput Agentic Serving** | OpenAI-compatible HTTP/1.1 API (`/v1/chat/completions`, `/v1/responses`, `/v1/completions`, SSE streaming, `tools`/`tool_calls`, **`response_format` JSON Schema** constrained decoding, `enable_thinking` toggle, opt-in generation-only `--repetition-penalty`) with **CUDA Graphs**, **Dynamic Request Batching**, **Prefix KV-Cache Reuse**, **FP8 Paged KV Cache**, and **Lossless Speculative Decoding**. | Drop-in compatible with IDE agents (Roo Code, Cline, Continue, OpenCode) with native RAG injection, relevance score gating (`--rag-min-score`), prompt-parity debugging (`HSF_DUMP_REQUESTS`), and lossless prefix-cache / speculative-decode parity. |
| **Autonomous Agent & Hybrid RAG** | ReAct coding agent (`helium agent`) running either **locally** (`--gguf` / `--ckpt`) or **remotely** (`--server <url>` via OpenAI `tool_calls`), with `<|thought|>`, `SKILL.md` loading, KV compaction, hybrid **BM25 + dense RAG** (`.hsfrag`), and workspace-jailed tools. | Runs offline on Apple Silicon laptops or drives multi-GPU dense/MoE servers over HTTP with grounded retrieval. |
| **Zero-Python Data & Cloud Ops** | Pure-Rust Parquet streamer (`prep_corpus.rs`) with deduplication & 13-gram benchmark decontamination; 7-task zero-shot eval (`eval-base`); RunPod orchestrators with hard budget/time caps & verified auto-termination. | End-to-end corpus preparation, decontamination, evaluation, and cloud lifecycle management with zero Python dependencies. |

### Verified Blackwell Workstation Benchmarks (`RTX PRO 6000 Blackwell Max-Q`)

- **GPU-Resident MLA / Gemma 4 / MXFP4 MoE Engine (single GPU, with CUDA Graph Decode & True `B > 1` Continuous Batching):**
  - `Gemma-4-E2B-it` (5B total / 2.3B effective PLE + 20 Shared-KV layers, MXFP4 `6.5 GiB`): **`270.1 tok/s`** single-stream CUDA Graph decode, **`601.8 tok/s`** aggregate at `B = 4` true batched GPU decode (`2.23×` speedup via `helium moe bench`), live QLoRA SFT/DPO + multi-LoRA + true `inputs_embeds` SigLIP multimodal `/v1/chat/completions` serving.
  - `Gemma-4-26B-A4B-it` (26B / 4B active, 128-expert parallel MoE + `K=V`, MXFP4 `14.5 GiB`): **`146.0 tok/s`** greedy decode (`1.32×` total speedup via CUDA Graph decode + zero-sync GPU router + contiguous packed multi-expert MXFP4 `gate+up+GeGLU` & `down_reduce`; bit-identical vs eager), **`349.6 tok/s`** QLoRA SFT.
  - `Gemma-4-31B-it` (31B dense, 60 layers, MXFP4 `18.4 GiB`): **`39.4 tok/s`** greedy CUDA Graph decode (~`725 GB/s` sustained HBM bandwidth), **`34.3 tok/s`** with active **GPU-resident LoRA inside CUDA Graphs** (zero PCIe uploads, coalesced `vec4` LoRA-B), **`58.2 tok/s`** lossless KV-cached speculative decoding (`E2B → 31B-it`, `--spec-k 3`, `1.48×`, exact token-for-token match), **`56.7 tok/s`** (`26B-A4B → 31B-it`, `--spec-k 4`, `68%` accept), **`49.7 tok/s`** (`26B-A4B → 31B-it + v5_sec LoRA`, `70.8%` accept, `1.45×` over LoRA graph), **`174.8 tok/s`** QLoRA SFT.
  - `Moonlight-16B-A3B` (16B / 3B active, MXFP4 `9.5 GiB`): **`247.8 tok/s`** single-stream CUDA Graph decode, **`384.4 tok/s`** aggregate at `B = 4` true batched GPU decode (`1.55×` speedup via `helium moe bench`), **`1,831.3 tok/s`** packed QLoRA SFT (`--pack --seq 1024`, `100%` GPU util).
  - `GLM-4.7-Flash` (30B / 3B active, MXFP4 `17.2 GiB`): **`109.3 tok/s`** CUDA Graph decode, **`777.9 tok/s`** packed QLoRA SFT (`--pack --seq 1024`, `100%` GPU util).
  - `Qwen3-0.6B` (MXFP4 `0.55 GiB`): **`471.2 tok/s`** single-stream decode, **`453.4 tok/s`** batched (`B = 4`), **`358.2 tok/s`** HTTP aggregate at `B = 4` iteration-level continuous batching + chunked prefill.
  - `DeepSeek-V4-Flash` (284B / 13B active, 2× GPU GPipe MXFP4): **`~460 tok/s`** CSA + Lightning Indexer prefill (`4.4 min` full 197-item eval), **`88–100 tok/s`** QLoRA CPT/RAFT-SFT (`53.8 min` full CPT + SFT + DPO + GRPO pipeline).
- **Verified AMD ROCm / HIP (`Instinct MI350X`, `gfx950`, ROCm 7.1.1):**
  - 0-warning native `hipcc` build (`--features rocm`), 100% workspace test pass, 6/6 FlashAttention MMA selftest pass, bit-exact HIP Graph decode, native GGUF `Q4_K_M` (`Qwen2.5-0.5B`), real HF `Qwen2.5-0.5B` NF4 (`130.7 tok/s`) & MXFP4 + FP8 KV, Qwen3-MoE, DeepSeek-V2/V3/V4, Gemma 2/3/4 Dense/MoE/PLE, QLoRA SFT/DPO/GRPO, and live OpenAI `/v1/chat/completions` serving.
- **Locked H2-2026 Security Specialization Benchmark (`v4_sec`, `197` items, `0` parse fails):**
  - `Gemma-4-31B-it` (31B dense, 1× GPU, `18.4 GiB`): `base 71.57%` (`base+RAG 57.87%`) → **`RAFT-SFT 79.70%`** (`157/197`, **`+8.13 pts`**, `N1 71.6%`, `W1 64.3%`, **`W3 98.5%`**, `trunc=0`) / `DPO 78.68%` / `DPO+RAG 70.56%` (`+12.69 pts` vs `base+RAG`).
  - `DeepSeek-V4-Flash` (284B, 2× GPU): `base 73.10%` (`base+RAG 72.08%`) → **`77.66%` ungated / `78.68%` gated** (`+5.58 pts`, `p = 0.027`).
  - `GLM-4.7-Flash` (30B-A3B, 1× GPU, ~9 min QLoRA): `base 71.07%` (`base+RAG 60.41%`) → `dpo+RAG 71.07%` (`+10.66 pts` vs `base+RAG`, `N1 63.7%`) / **`72.59%` gated**.
  - `Moonlight-16B-A3B` (16B-A3B, 1× GPU, ~5.5 min QLoRA): `base 67.01%` (`base+RAG 65.48%`) → **`dpo+RAG 71.07%`** (`+4.06 pts` vs `base`, `+5.59 pts` vs `base+RAG`) / **`72.08%` gated**.
  - `Gemma-4-26B-A4B` (26B-A4B, 1× GPU, ~13 min QLoRA): `base 66.50%` (`base+RAG 51.78%`) → **`dpo 69.54%`** (`+3.04 pts` vs `base`, `W3 91.0%`) and `dpo+RAG 67.51%` (`+15.73 pts` vs `base+RAG`, truncations `56 → 9`).
- **Expanded Multi-Vendor H2-2026 Security Benchmark (`v5_sec`, `425` strictly held-out H2-2026 items incl. `138` C/C++ vulnerability patch diffs, `100` multi-vendor CWE advisories, `60` Linux kernel subsystems, `0` CVE overlap):**
  - `Gemma-4-31B-it` (1× GPU): `base 75.29%` (`base+RAG 78.82%`) → **`RAFT-SFT / DPO+RAG 85.18%`** (`362/425`, **`+9.89 pts`**, `W1_DIFF 80.0%`, `N1_CWE 95.0%`, `N1_LINUX 90.0%`, `W3_WEBKIT 98.5%`, `trunc=0`) — outperforming the 9× larger 284B MoE on a single GPU.
  - `DeepSeek-V4-Flash` (284B, 2× GPipe): `base 80.47%` (`base+RAG 81.65%`) → **`v4 GRPO zero-shot transfer + RAG 83.06%`** (`353/425`, `+2.59 pts`, `N1_LINUX 93.3%`, `W1_DIFF 75.5%`, `W3_WEBKIT 98.5%`) — proving genuine cross-vendor transfer without training on `v5_sec`.
  - `Gemma-4-26B-A4B` (1× GPU): `base 76.94%` (`base+RAG 72.94%`) → **`DPO 78.59%`** (`334/425`, `+1.65 pts`, `W1_DIFF 70.9%`, `W3_WEBKIT 95.5%`) / `DPO+RAG 76.94%` (`+4.00 pts` vs `base+RAG`).
  - `GLM-4.7-Flash` (1× GPU): `base 76.94%` (`base+RAG 68.94%`) → `DPO+RAG 75.76%` (`+6.82 pts` vs `base+RAG`, `N1_LINUX 90.0%`, `W3_WEBKIT 94.0%`, `trunc=0`).
  - `Moonlight-16B-A3B` (1× GPU): `base 68.24%` (`base+RAG 62.12%`) → **`DPO 75.29%`** (`320/425`, **`+7.05 pts`**, `W1_DIFF +10.0 pts`, `W3_MULTI +16.7 pts`, `W3_WEBKIT 97.0%`).
- **From-Scratch Pretraining & FP8 DDP Distilled Scaling (`helium_304m`):** `304.1M` params trained from scratch on `1.00B` code + domain tokens (2× GPU DDP + ZeRO-1 + BF16 MMA FlashAttention + Muon + WSD, `89.8k tok/s`, `3 hr 10 min`), then scaled to **`1.20B` tokens** with **cached cuBLASLt FP8 (`HSF_FP8_GEMM=1`) DDP + ZeRO-1** (**`93.4k tok/s`**, `644 MB/GPU` opt VRAM) mixing `18k` pre-H2 multi-vendor advisories and `474` frontier-distilled root-cause traces — `val_ppl 2.56 → 2.48`, H2-2026 `v4` BPB `1.3528 → 0.5878 → 0.5692`, multi-vendor `v5` BPB `1.1747 → 1.1318`, `piqa 47.5% → 50.0%`, exported cleanly to HF BF16 and GGUF `Q8_0`.

---

## 60-Second Quick Start

```bash
# macOS (Apple Silicon Metal + Accelerate + NEON)
cargo build --release
cargo test --workspace --release

# Linux NVIDIA CUDA (auto-detects host sm_80 / sm_89 / sm_90 / sm_120 native SASS)
cargo build --release --no-default-features --features cuda -p helium-cli

# Linux AMD ROCm / HIP (auto-detects host gfx942 MI300X / gfx950 MI350X / gfx90a / gfx1100 via rocm_agent_enumerator; override with HSF_ROCM_ARCH=gfx942)
cargo build --release --no-default-features --features rocm -p helium-cli
# Use --backend rocm (or --backend hip / --backend amd) with any `helium moe` subcommand

# Pull and run a HuggingFace Q4_K_M GGUF locally in two commands
./target/release/helium pull Qwen/Qwen2.5-0.5B-Instruct-GGUF --auto
./target/release/helium generate --gguf ~/.cache/helium/models/Qwen__Qwen2.5-0.5B-Instruct-GGUF/qwen2.5-0.5b-instruct-q4_k_m.gguf \
  --prompt "Explain what a mutex is in Rust in two sentences:" --max-tokens 64

# Try the MoE / DeepSeek-V4 runtime on any laptop (no GPU needed)
./target/release/helium moe fixture --deepseek-v4 --out /tmp/tiny_dsv4
./target/release/helium moe convert --model /tmp/tiny_dsv4 --out /tmp/tiny_dsv4.hsfq --quant mxfp4
./target/release/helium moe generate --backend cpu --model /tmp/tiny_dsv4.hsfq --prompt "hello" --max-new 16
```

---

## Core Workflows

### 1. Pretrain a Foundational Model from Scratch (`helium train`)

Built-in presets: `nano`, `small`, `moe-small`, `medium`, and `coder-1b` (22 layers, `dim=2048`, GQA, QK-Norm, SwiGLU, RoPE `500k`), or pass custom `--dim/--layers/--heads`.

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

# 5. Evaluate on all 7 zero-shot benchmarks & export to HuggingFace BF16 or GGUF v3
./target/release/helium eval-base --ckpt artifacts/helium_1b_base.hsf --tok artifacts/helium_1b.hsftok \
  --tasks /workspace/bench --limit 500 --json-out artifacts/eval_1b.json
./target/release/helium export-hf --ckpt artifacts/helium_1b_base.hsf --out artifacts/helium_1b_hf --dtype bf16
./target/release/helium export-gguf --ckpt artifacts/helium_1b_base.hsf --tok artifacts/helium_1b.hsftok \
  --out artifacts/helium_1b_q4_k_m.gguf --quant q4_k_m
```

**Key Dense Training Flags:**
- `--devices <0|0,1|auto>` — P2P multi-GPU Data Parallelism (with pinned-host fallback).
- `--grad-checkpoint` — layer-wise GPU activation checkpointing for lower activation VRAM.
- `HSF_FP8_GEMM=1` — opt-in FP8 `cublasLtMatmul` (`E4M3`) forward GEMMs on `sm_89+` (BF16 is default).
- `HSF_LM_HEAD_BF16=1` — opt-in BF16 for the output head (and tied input embeddings). By default the head runs in FP32/TF32 while transformer layers stay BF16, keeping logits and tied-embedding gradients within `cuda-selftest` tolerance on all architectures (incl. Blackwell `sm_120`) at ~1% throughput cost.
- `helium preflight --dry-run` / `helium cuda-selftest` / `HSF_CUDA_PROFILE=1` — safety & profiling gates.

---

### 2. Specialize Open-Weight Models: CPT → SFT → Agent/RAG Merge (`helium moe`)

Supports **Gemma 1 / 2 / 3 / 4** (`gemma-2-9b/27b`, `gemma-3-4b/12b/27b`, `gemma-4-e2b/e4b` with PLE + Shared-KV + double-wide MLP, `gemma-4-26b-a4b` parallel 128-expert MoE + `K=V` + proportional RoPE, `gemma-4-31b`), **Qwen3-MoE** (`30B-A3B`, `235B-A22B`), **Dense 7B–72B** (`qwen3`, `llama`, `qwen2`, `mistral`), **DeepSeek-V3 / R1 / V2-Lite** (MLA + Shared Experts), **Kimi (`Moonlight-16B-A3B`, `Kimi-K2`)**, **GLM-4 MoE (`GLM-4.7-Flash`)**, and **DeepSeek-V4** (`DeepseekV4ForCausalLM`: mHC Sinkhorn–Knopp hyper-connections, Compressed Sparse Attention + Lightning Indexer, Hash-Routing early MoE + `sqrtsoftplus`, and zero-VRAM `mmap` **Engram** conditional memory).

```bash
# Plan VRAM & layer split on any GPU geometry (NF4 or Blackwell MXFP4, no GPU required)
helium moe plan --model 235b --quant mxfp4 --seq 2048 --devices 0,1 --split 47,47 --gpu-mem-gb 96,96
helium moe plan --model deepseek-v4-flash --quant mxfp4 --gpu-mem-gb 96,96

# Stream HF safetensors -> single-file NF4 or Blackwell MXFP4 .hsfq (deletes raw shards as consumed)
helium moe convert --hf-repo Qwen/Qwen3-14B --quant nf4 --out models/q14_nf4.hsfq --download-dir /tmp/dl --keep 3 --dl-jobs 4
helium moe inspect --model models/q14_nf4.hsfq

# Stage A: Cross-document-masked Continual Pretraining (CPT) over raw domain corpus
helium moe sft --model models/q14_nf4.hsfq --data domain_cpt.jsonl --raw --pack \
  --seq 2048 --batch 4 --grad-accum 8 --epochs 1 --lr 3e-5 \
  --lora-r 32 --lora-alpha 16 --rslora --lora-targets v,o,mlp --out runs/cpt

# Stage B: Retrieval-Augmented Fine-Tuning (RAFT-SFT) with native RAG injection & dropout
helium moe sft --model models/q14_nf4.hsfq --adapter runs/cpt/adapter.safetensors \
  --data domain_sft.jsonl --eval-frac 0.03 --eval-every 100 \
  --rag artifacts/hist_rag.hsfrag --rag-top-k 4 --rag-min-score 0.45 --rag-prob 0.80 \
  --group-by-length --seq 3072 --batch 4 --grad-accum 8 \
  --epochs 1 --lr 4e-5 --lora-r 32 --lora-alpha 16 --rslora --lora-targets v,o,mlp --out runs/sft

# Stage C: Fold the best PEFT/rsLoRA adapter into NF4-round-tripped base weights & export GGUF
helium export-gguf --hf-dir /path/to/base-hf-model --nf4-base --peft-adapter runs/sft/best_peft \
  --quant q8_0 --out models/specialized_q8_0.gguf
```

Every `helium moe` trainer saves `metrics.jsonl` (including real-token throughput and padding fraction), `checkpoint-<step>.safetensors`, resumable `adapter.safetensors`, and HuggingFace/vLLM-compatible **`peft/adapter_model.safetensors` + `adapter_config.json`**. See **[`docs/specialization_guide.md`](docs/specialization_guide.md)** for the full end-to-end specialization playbook.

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

### 4. High-Throughput Serving, RAG & Local GGUF / Metal Inference

```bash
# Build a hybrid BM25 + dense RAG index over any codebase or technical corpus
helium rag index --data docs_corpus/ --out artifacts/domain_rag.hsfrag

# Serve a specialized GGUF with OpenAI /v1/chat/completions + /v1/responses, native RAG gating & opt-in repetition guard
helium serve --gguf models/q14_specialized_q8_0.gguf --model-id helium-specialized \
  --rag artifacts/domain_rag.hsfrag --rag-top-k 3 --rag-min-score 0.45 \
  --port 8080

# Multi-GPU MoE OpenAI server with Dynamic Batching, Prefix KV-Cache, FP8 KV Cache, JSON Schema & Speculative Decoding
helium moe serve --model models/q235.hsfq --adapter runs/grpo/adapter.safetensors \
  --devices 0,1 --split 47,47 --max-batch 8 --kv-fp8 --prefix-cache-mb 256 \
  --draft-model models/q30.hsfq --draft-devices 2 --spec-k 4 --port 8080

# Pull & run any HuggingFace GGUF v2/v3 directly on Apple Silicon Metal/NEON (zero-expansion Q4_K_M, auto-loads embedded tokenizer)
helium pull Qwen/Qwen2.5-0.5B-Instruct-GGUF --auto
helium generate --gguf model_q4_k_m.gguf --prompt "In Rust, ownership ensures that" --max-tokens 128
```

**Serving Controls for Live Agents (Roo Code, Cline, Continue, OpenCode):**
- Exposes both `/v1/chat/completions` and `/v1/responses` (with SSE streaming and `tools` / `tool_calls`).
- Per-request `enable_thinking` toggle (`chat_template_kwargs.enable_thinking` or top-level `enable_thinking`) for reasoning-capable models.
- Relevance-gated RAG via `--rag-min-score <score>` (or `HSF_RAG_MIN_SCORE`), skipping retrieval injection on off-topic prompts.
- Opt-in generation-only repetition penalty via `--repetition-penalty <P>` (or request `repetition_penalty`) that works under greedy decoding without penalizing prompt tokens.
- Train/serve prompt-parity inspection via `HSF_DUMP_REQUESTS=<dir>`.

---

### 5. Autonomous Coding Agent (`helium agent`)

```bash
# Run the sandboxed ReAct coding agent against any OpenAI / Helium server (--server)
helium agent --server http://127.0.0.1:8080 --model helium-specialized --workspace . \
  --skills-dir ./skills --rag artifacts/domain_rag.hsfrag \
  --prompt "Summarize crates/helium-core/src/sampler.rs."

# Or run completely locally on CPU / Apple Silicon Metal
helium agent --quantize q4 --ckpt artifacts/helium_1b_base.hsf --tok artifacts/helium_1b.hsftok \
  --skills-dir ./skills --rag artifacts/domain_rag.hsfrag --workspace . --temp 0.2 \
  --prompt "Summarize crates/helium-core/src/sampler.rs."
```

---

## Architecture & Modular Crate Layout

```mermaid
flowchart LR
    K["helium-kernels<br/>CUDA / Metal / CPU / TPU"] --> C["helium-core<br/>Dense, Q4/Q8, GGUF v3, LoRA, RAG"]
    K --> M["helium-moe<br/>MoE, Dense 7B-72B, DeepSeek MLA/V4"]
    T["helium-tokenizer<br/>BPE + HF + GGUF"] --> TR["helium-train<br/>DDP Pretrain, CPT, SFT, DPO, GRPO"]
    C --> TR
    C --> S["helium-serve<br/>OpenAI Chat + Responses + Batching"]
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
| **`crates/helium-kernels`** | `src/{lib,dense,qlora,moe_ops,decode_gpu}.rs`, `cpp/*.{cu,cuh,cpp,mm}` | BF16/FP8 dense CUDA trainer + DDP, FlashAttn MMA, NF4 & MXFP4 kernels, FP8 KV + Flash-Decoding, GPU-resident `Q4_K`/`Q6_K`/`Q8_0`/BF16 decode kernels, native Apple Metal & NEON/AVX2, TPU PJRT |
| **`crates/helium-core`** | `src/{model,config,quantized,gguf,lora,adamw,rag,sampler,checkpoint}.rs` | Dense Transformer, native quantized inference, pure-Rust GGUF v2/v3 export & zero-expansion reader, HF safetensors I/O, sampler, hybrid BM25 + dense RAG |
| **`crates/helium-moe`** | `src/{config,weights,mxfp4,convert,model,deepseek,deepseek_v4,deepseek_gpu,engram}.rs`, `src/gpu/*` | Streaming NF4 & MXFP4 `.hsfq`, Qwen3-MoE + Dense 7B–72B + DeepSeek-V3/R1 MLA + DeepSeek-V4 (mHC, CSA, Hash-Routing, `mmap` Engram), GPipe, CUDA Graphs, Prefix KV-Cache, FP8 KV, Speculative Decoding |
| **`crates/helium-train`** | `src/{lib,dataset,pretrain,sft,rl,cpt}.rs` | Sharded mmap datasets, single/multi-GPU DDP pretraining, WSD CPT, assistant-masked SFT, LoRA, DPO, GRPO |
| **`crates/helium-tokenizer`** | `src/{lib,tiktoken}.rs` | Byte-Level BPE training, `.hsftok`, HF `tokenizer.json`, pure-Rust TikToken BPE (`tiktoken.model` for Kimi/Moonlight), embedded GGUF BPE/SentencePiece loader |
| **`crates/helium-serve`** | `src/{lib,engine,schema,template}.rs` | OpenAI HTTP/1.1 + SSE server (`/v1/chat/completions`, `/v1/responses`), dialect chat templates (`enable_thinking`), `tools`/`tool_calls`, `response_format` JSON-schema constrained decoding, RAG gating, dynamic batching |
| **`crates/helium-agent`** | `src/{lib,client}.rs` | ReAct agent loop (local or `--server` OpenAI HTTP/1.1 client), `SKILL.md` skills, KV compaction, workspace-jailed tools |
| **`crates/helium-cli`** | `src/{main,args,cmd_data,cmd_train,cmd_infer,bench}.rs`, `src/moe/*` | Unified `helium` CLI (`pull`, `train`, `moe`, `export-gguf --peft-adapter`, `serve`, `agent`), length-grouped SFT, multi-turn tool-use GRPO, prefix-cached MoE server |

---

## CLI Quick Reference

| Command | Purpose |
| :--- | :--- |
| `helium pull <hf-repo> [file.gguf]` | Download HuggingFace GGUFs (`--auto` selects `Q4_K_M`) into `~/.cache/helium/models/` |
| `helium tokenize` / `prepare` / `pack-cpt` | Train BPE tokenizer (`.hsftok`), encode parallel binary shards (`.bin`), pack CPT streams |
| `helium preflight` / `train` / `cpt` | Audit token budget, pretrain dense models (DDP + BF16/FP8 + WSD), continual pretrain |
| `helium sft` / `lora` / `merge-lora` / `dpo` / `grpo` | Post-training, LoRA merging, preference alignment, verifiable RL |
| `helium fetch-bench` / `eval-base` / `eval` | 7-task zero-shot benchmark suite, BPB, perplexity, and agentic eval |
| `helium export-hf` / `export-gguf` | Export to HuggingFace `safetensors` or GGUF v3 (`q4_k_m`, `q4_0`, `q8_0`, `f16`, `bf16`, `f32`, with scaled-RoPE metadata), with optional `--nf4-base` and `--peft-adapter` (native or HF PEFT dir, incl. `use_rslora`) |
| `helium moe <cmd>` | `convert` (`--quant nf4\|mxfp4`), `inspect`, `plan`, `eval`, `generate`, `chat`, `sft` (`--pack`, `--rslora`, `--rag`, `--rag-min-score`, `--rag-prob`, `--group-by-length`), `dpo`, `grpo` (`--max-turns`, `--tool-cmd`, `--devices`), `serve` (`--kv-fp8`, `--prefix-cache-mb`, `--draft-model`, JSON schema), `fixture` (`--deepseek` / `--deepseek-v4`) |
| `helium serve` / `generate` / `agent` / `chat` / `rag` | Serve/run `.hsf`, `--hf-dir`, or `--gguf` (`/v1/chat/completions` & `/v1/responses`, `--rag`, `--rag-min-score`, `--repetition-penalty`), ReAct agent (local or `--server <url>`), hybrid RAG |
| `helium cuda-selftest` / `cuda-attn-bench` / `bench` | GPU numerical self-tests, attention MMA benchmarks, throughput diagnostics |

---

## Pure-Rust Scripts & Documentation

- **[`docs/specialization_guide.md`](docs/specialization_guide.md)** — End-to-end guide to specializing foundational models (CPT → length-grouped QLoRA SFT → agent/RAG post-training → multi-turn RL → GGUF merge & IDE agent serving).
- **[`docs/home_rig.md`](docs/home_rig.md)** — Full Linux + CUDA 12.8+ workstation runbook for multi-GPU Blackwell workstations (235B QLoRA, 30B serving, multi-GPU dense pretraining, power & thermals).
- **[`docs/moe_qlora_design.md`](docs/moe_qlora_design.md)** — Design spec for `crates/helium-moe` and NF4 `.hsfq`.
- **[`docs/decode_kernels.md`](docs/decode_kernels.md)** — Paged KV cache, split-K Flash-Decoding, fused RoPE+append, and GPU Philox sampling.
- **[`docs/perf_l40s.md`](docs/perf_l40s.md)** — Kernel engineering and profiling notes across Ada (`sm_89`), Hopper (`sm_90`), and Blackwell (`sm_120`).
- **Pure-Rust Orchestration (`scripts/`):** `prep_corpus.rs` (Parquet streamer + 13-gram decontam), `run_pod_validate.rs` (budget-capped RunPod runner with verified auto-terminate), `run_pod_bake.rs`, `asan_bench.rs` (C ASan/UBSan suite + multi-turn tool/reward harness), `gen_sft.rs`, `check_cuda.sh`.
