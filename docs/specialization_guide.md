# Domain Specialization & Agentic Deployment Guide

This guide covers Helium Superfluid's end-to-end pipeline for taking an open-weight foundational model and specializing it for a demanding technical niche (for example, systems/security analysis, vulnerability triage, kernel/browser patch review, or specialized engineering) while keeping it reliable inside live coding agents such as **Roo Code**, **Cline**, **OpenCode**, **Continue**, and `helium agent`.

---

## Why Combine Multiple Techniques?

Each stage in Helium addresses a distinct bottleneck that no single technique solves on its own:

1. **Continual Pretraining (CPT):** Builds domain vocabulary, subsystem fluency, and familiarity with primary technical artifacts (source code, advisories, patches, technical writeups) so downstream fine-tuning starts from a stronger internal representation.
2. **Retrieval-Augmented Fine-Tuning (RAFT-SFT via QLoRA / rsLoRA):** Turns passive domain exposure into structured task execution *while* training directly against retrieved context (`--rag`, `--rag-top-k`, `--rag-min-score`, `--rag-prob`). Mixing retrieved-context rows (both oracle and distractor chunks) with closed-book rows teaches the model to ground answers in retrieved passages instead of overriding them with parametric guesses, while preserving general instruction-following.
3. **Agentic Trajectory SFT:** Keeps the model schema-compliant under long system prompts, IDE tool definitions, and injected RAG context while preserving general coding tool use (replay of clean general coding trajectories prevents catastrophic regression).
4. **Verifiable Multi-Turn RL (GRPO):** When tasks can be checked deterministically by an external compiler, sanitizer, test suite, or analysis harness (`--tool-cmd` / `--reward-cmd`), multi-turn RL teaches iterative hypothesis testing and self-repair directly against execution feedback.
5. **Hybrid BM25 + Dense RAG (`.hsfrag`):** Supplies up-to-date, post-cutoff, or workspace-specific reference material at inference time without retraining the weights.

Used together, these stages compound: CPT strengthens SFT, SFT makes the model resilient to retrieved context and agent prompts, RAG extends coverage to new material, and verifiable RL closes the loop on executable tasks.

---

## End-to-End Pipeline

### 1. Convert Base Weights to `.hsfq`

Stream a HuggingFace checkpoint directly into a single-file NF4 or Blackwell MXFP4 `.hsfq` archive (deleting raw shards as they are consumed):

```bash
helium moe convert \
  --hf-repo Qwen/Qwen3-14B \
  --quant nf4 \
  --out models/base_nf4.hsfq \
  --download-dir /tmp/dl --keep 3 --dl-jobs 4

# Optional: audit memory layout before launching on a GPU
helium moe plan --model models/base_nf4.hsfq --seq 3072 --gpu-mem-gb 80
```

### 2. Continual Pretraining (CPT)

Run raw packed language modeling with cross-document attention masking (`--pack`, enabled by default; opt out with `--no-doc-mask`) over a decontaminated domain corpus. Keeping attention query/key projections frozen (`--lora-targets v,o,mlp`) with calibrated rsLoRA (`--rslora`, scaling `alpha / sqrt(r)`) preserves base attention routing and long-context stability:

```bash
helium moe sft \
  --model models/base_nf4.hsfq \
  --data corpus/domain_cpt.jsonl --raw --pack \
  --seq 2048 --batch 4 --grad-accum 8 --epochs 1 \
  --lr 3e-5 --warmup 10 \
  --lora-r 32 --lora-alpha 16 --rslora --lora-targets v,o,mlp \
  --out runs/stage1_cpt
```

### 3. Length-Grouped RAFT-SFT (Context-Grounded Fine-Tuning)

Training closed-book SFT alone can cause a fine-tuned model to ignore retrieved documents at inference time in favor of memorized priors. Passing your pre-cutoff historical RAG index directly to `helium moe sft` with `--rag-prob` (RAFT dropout) and `--rag-min-score` injects retrieved context in the **exact same prompt format** as `helium serve` / `helium moe serve`, teaching the model both when to trust retrieved evidence and how to resist irrelevant distractors:

```bash
helium moe sft \
  --model models/base_nf4.hsfq \
  --adapter runs/stage1_cpt/adapter.safetensors \
  --data corpus/domain_sft.jsonl --eval-frac 0.03 --eval-every 100 \
  --rag artifacts/hist_rag.hsfrag --rag-top-k 4 --rag-min-score 0.45 --rag-prob 0.80 \
  --group-by-length --seq 3072 --batch 4 --grad-accum 8 --epochs 1 \
  --lr 4e-5 --lora-r 32 --lora-alpha 16 --rslora --lora-targets v,o,mlp \
  --out runs/stage2_raft_sft
```

Practical data-mixing & calibration practices:
- **Use native RAFT (`--rag` + `--rag-prob 0.75–0.85` + `--rag-min-score`)** with your historical training index so SFT reinforces RAG reading rather than overriding it. Verify byte-for-byte train/serve prompt parity with `--dump-examples` against `HSF_DUMP_REQUESTS`.
- **Calibrate rsLoRA scaling (`alpha / sqrt(r)`):** with `--rslora` and `r=32`, `alpha=16` (`scale ≈ 2.83`) avoids over-aggressive updates that can collapse instruction following or formatting.
- **Select `best_adapter.safetensors` / `best_peft/`:** `--eval-frac` + `--eval-every` automatically checkpoints the lowest-eval-loss adapter.
- **Mix in clean general-coding replay** when adding IDE agent trajectories so domain specialization does not degrade tool schemas or routine coding workflows.
- **Monitor `real_tok_s` and `pad_frac`** in `runs/stage2_raft_sft/metrics.jsonl` to confirm efficient batch packing.

### 4. Optional Multi-Turn Execution-Verified RL (`helium moe grpo`)

When you have a deterministic verifier (compiler, sanitizer, static analyzer, test suite, or debugger harness), chain multi-turn GRPO on top of the SFT adapter:

```bash
helium moe grpo \
  --model models/base_nf4.hsfq \
  --adapter runs/stage2_sft/adapter.safetensors \
  --prompts corpus/verifiable_tasks.jsonl \
  --tool-cmd "./harness tool" --tool-timeout 30 \
  --reward-cmd "./harness reward" --reward-jobs 8 \
  --max-turns 3 --max-seq 3072 --max-new 512 \
  --group 4 --prompts-per-step 2 --lr 2e-5 --beta 0.04 \
  --out runs/stage3_grpo
```

Prompt and tool-feedback tokens are automatically masked with `-100` during backpropagation so policy gradients update only on assistant turns.

### 5. Merge Adapter & Export to GGUF (with NF4 & Scaled-RoPE Parity)

Fold the final Helium LoRA file (`best_adapter.safetensors`) or HuggingFace PEFT directory (`best_peft/`, including `use_rslora`) into the NF4-round-tripped base HuggingFace checkpoint (`--nf4-base`, matching the frozen weights used during QLoRA training) and export a self-contained GGUF with full `llama3` / `linear` / `yarn` RoPE scaling metadata for fast GPU or Apple Silicon serving:

```bash
helium export-gguf \
  --hf-dir /path/to/base-hf-model \
  --nf4-base \
  --peft-adapter runs/stage2_raft_sft/best_peft \
  --quant q8_0 \
  --out models/specialized_q8_0.gguf
```

### 6. Build a Hybrid RAG Index & Serve for Live IDE Agents

Index reference documentation, advisories, or codebase files into a hybrid BM25 + dense `.hsfrag` archive and attach it to `helium serve`:

```bash
helium rag index --data corpus/reference_docs/ --out artifacts/domain_rag.hsfrag

helium serve \
  --gguf models/specialized_q8_0.gguf \
  --model-id helium-specialized \
  --rag artifacts/domain_rag.hsfrag \
  --rag-top-k 3 \
  --rag-min-score 0.45 \
  --port 8080
```

---

## Serving Controls & Diagnostics

| Feature / Flag | Purpose |
| :--- | :--- |
| `/v1/chat/completions` & `/v1/responses` | Dual OpenAI-compatible HTTP/1.1 + SSE endpoints supporting `tools`/`tool_calls` for Roo Code (`openai-native` and OpenAI-compatible providers), Cline, Continue, OpenCode, and `helium agent`. |
| `enable_thinking` | Per-request toggle (`chat_template_kwargs.enable_thinking` or top-level `enable_thinking`) to turn reasoning blocks on or off cleanly on Qwen3-family models. |
| `--rag-min-score <F>` / `HSF_RAG_MIN_SCORE` | Relevance threshold applied across both endpoints; suppresses RAG injection when top hits fall below threshold so off-topic coding prompts stay clean. |
| `--repetition-penalty <P>` | Opt-in generation-only repetition guard (applies once per distinct generated token, works under greedy decoding, and never penalizes prompt tokens). Omit to keep the fastest GPU greedy path active. |
| `HSF_DUMP_REQUESTS=<dir>` | Writes rendered prompts from both `/v1/chat/completions` and `/v1/responses` to disk for exact train/serve prompt-template parity verification. |

---

## Connecting to Roo Code / OpenAI-Compatible Clients

- **Base URL:** `http://127.0.0.1:8080/v1` (or your SSH-tunneled port)
- **API Key:** any non-empty placeholder (for example, `local`)
- **Model ID:** matches `--model-id` passed to `helium serve` (inspectable via `GET /v1/models`)
