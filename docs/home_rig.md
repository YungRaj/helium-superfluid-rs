# Home Rig Runbook (`2× RTX PRO 6000 Blackwell 96 GB` + `2× RTX 5090 32 GB`)

Practical runbook for building, converting, training, evaluating, and serving **Qwen3-MoE** (`235B-A22B`, `30B-A3B`), **DeepSeek-V3 / R1 / V4** (NF4 & Blackwell MXFP4), and **1B+ foundational dense models** natively on a 4-GPU Blackwell Linux workstation (**CUDA 12.8+**, `sm_120`, zero Python).

---

## 1. Hardware Layout & GPU Assignment

Verify device indices with `nvidia-smi -L`. This guide assumes:

| Index | GPU | VRAM | Role |
| :---: | :--- | :---: | :--- |
| `0`, `1` | `2× RTX PRO 6000 Blackwell` | `192 GB` total | `Qwen3-235B-A22B` QLoRA SFT, Multi-Turn ASan GRPO, & 235B serving (`--devices 0,1 --split 47,47`) |
| `2` | `RTX 5090` | `32 GB` | `Qwen3-30B-A3B` fast iteration, RFT / GRPO experiments, or dedicated eval server (`CUDA_VISIBLE_DEVICES=2`) |
| `3` | `RTX 5090` | `32 GB` | Always-on `helium moe serve` (30B) for agent harnesses / IDE assistants (`CUDA_VISIBLE_DEVICES=3`) |

> If your PCIe enumeration orders the 5090s first, adjust `--devices` / `CUDA_VISIBLE_DEVICES` accordingly (or pin `CUDA_DEVICE_ORDER=PCI_BUS_ID` in `~/.bashrc`).

---

## 2. One-Command Native `sm_120` Build

Requires Rust (`rustup`, stable/nightly), `gcc`/`clang`, and CUDA Toolkit `12.8+` (`nvcc` in `PATH`).

```bash
# Build the unified `helium` binary with native CUDA kernels (auto-targets host sm_120 on Blackwell)
cargo build --release --no-default-features --features cuda -p helium-cli

# Build the pure-Rust ASan/UBSan execution-verified benchmark & GRPO tool/reward verifier
rustc --edition 2021 -O scripts/asan_bench.rs -o target/asan_bench

# Verify local C toolchain + all 36 CVE-class tasks (72 patch/repro items)
./target/asan_bench self-check
./target/asan_bench export --out artifacts/asan
```

Optional CUDA kernel self-test on GPU 0:

```bash
cargo build --release --no-default-features --features cuda -p helium-moe --example qwen3moe_gpu
./target/release/examples/qwen3moe_gpu kernels | tail -n 5
./target/release/examples/qwen3moe_gpu selftest --devices 0,0 --split 2,2 | tail -n 5
```

---

## 3. One-Time Streaming 4-Bit (`.hsfq`) Model Conversion

`helium moe convert --hf-repo` streams safetensors shards from Hugging Face with `curl`, quantizes them to **NF4** (4.50 bpw) or **Blackwell OCP MXFP4** (`--quant mxfp4`, `E2M1`+`E8M0`, 4.25 bpw) `.hsfq` in parallel as shards arrive, and deletes each shard once consumed (peak disk ≈ final `.hsfq` + `--keep` shards). Export `HF_TOKEN` if needed.

```bash
mkdir -p models /tmp/dl

# 1) Qwen3-235B-A22B (94 layers, ~135 GB NF4 or ~126 GB Blackwell MXFP4 .hsfq)
./target/release/helium moe convert \
  --hf-repo Qwen/Qwen3-235B-A22B \
  --quant mxfp4 \
  --out models/qwen3-235b-a22b.hsfq \
  --download-dir /tmp/dl --keep 3 --dl-jobs 4

# 2) Qwen3-30B-A3B (48 layers, ~18 GB NF4 or ~17 GB MXFP4 .hsfq)
./target/release/helium moe convert \
  --hf-repo Qwen/Qwen3-30B-A3B \
  --quant mxfp4 \
  --out models/qwen3-30b-a3b.hsfq \
  --download-dir /tmp/dl --keep 3 --dl-jobs 4

# Inspect any .hsfq file's quant format, bpw, and architecture
./target/release/helium moe inspect --model models/qwen3-235b-a22b.hsfq
```

Sanity-check memory layout before training (no GPU allocation required):

```bash
./target/release/helium moe plan --model 235b --quant mxfp4 --seq 2048 --devices 0,1 --split 47,47 --gpu-mem-gb 96,96
./target/release/helium moe plan --model deepseek-v4-flash --quant mxfp4 --gpu-mem-gb 96,96
```

---

## 4. `Qwen3-235B-A22B` on `2× RTX PRO 6000` (SFT & Multi-Turn ASan GRPO)

With `96 GB` per GPU (`192 GB` total), the 94-layer `235B-A22B` NF4 weights (~67.5 GB/GPU across `--split 47,47`) leave ~28 GB/GPU of headroom for LoRA weights, AdamW states, activation/MoE caches, paged KV cache, and GPipe micro-batching (`--micro-batches 4`).

### 4a. QLoRA SFT (235B)

```bash
./target/release/helium moe sft \
  --backend cuda \
  --model models/qwen3-235b-a22b.hsfq \
  --devices 0,1 --split 47,47 --micro-batches 4 \
  --data artifacts/asan/rft_sft.jsonl \
  --eval-frac 0.05 \
  --group-by-length --max-batch-tokens 8192 \
  --seq 2048 --batch 1 --grad-accum 16 \
  --epochs 2 --lr 1e-4 --warmup 20 --save-every 100 \
  --lora-r 16 --lora-alpha 32 --lora-targets q,k,v,o \
  --out runs/q235b_sft
```

### 4b. Multi-Turn ASan/UBSan GRPO (235B)

Uses `./target/asan_bench tool` between turns so the model receives live `cc -fsanitize=address,undefined` compiler/sanitizer diagnostics and iteratively repairs its C patch or reproducer (stopping early on `__DONE__`):

```bash
./target/release/helium moe grpo \
  --backend cuda \
  --model models/qwen3-235b-a22b.hsfq \
  --adapter runs/q235b_sft/adapter.safetensors \
  --devices 0,1 --split 47,47 --micro-batches 4 \
  --prompts artifacts/asan/grpo_train.jsonl \
  --reward-cmd "./target/asan_bench reward" \
  --tool-cmd "./target/asan_bench tool" \
  --max-turns 3 --tool-timeout 30 --reward-jobs 8 \
  --group 8 --prompts-per-step 4 --max-new 768 \
  --beta 0.04 --lr 2e-5 --steps 150 --save-every 25 \
  --out runs/q235b_grpo_mt
```

### 4c. Held-Out Multi-Turn Evaluation (235B)

```bash
# Terminal 1: serve the 235B adapter on GPUs 0,1
./target/release/helium moe serve \
  --backend cuda \
  --model models/qwen3-235b-a22b.hsfq \
  --adapter runs/q235b_grpo_mt/adapter.safetensors \
  --devices 0,1 --split 47,47 --port 8090

# Terminal 2: evaluate on the 24 strictly held-out CVE items (reports pass@1, pass@3, avg turns)
./target/asan_bench eval \
  --url http://127.0.0.1:8090/v1/chat/completions \
  --tasks artifacts/asan/eval_heldout.jsonl \
  --max-turns 3 --max-tokens 768 --no-think \
  --out artifacts/asan/eval_q235b_mt.json \
  --dump-samples artifacts/asan/samples_q235b_mt.jsonl
```

---

## 5. `Qwen3-30B-A3B` Fast Iteration & Serving on the `RTX 5090`s

Each `RTX 5090` (`32 GB`) comfortably holds the entire `~18 GB` `Qwen3-30B-A3B` NF4 model + LoRA + KV cache on a single GPU, letting you iterate on `CUDA_VISIBLE_DEVICES=2` while serving live traffic on `CUDA_VISIBLE_DEVICES=3`—even while `235B` trains on GPUs `0,1`.

### 5a. Fast RFT / SFT / Multi-Turn GRPO Loop (GPU 2)

```bash
# Serve stock 30B on GPU 2 to collect ASan-verified RFT traces
CUDA_VISIBLE_DEVICES=2 ./target/release/helium moe serve \
  --backend cuda --model models/qwen3-30b-a3b.hsfq --port 8089 &

./target/asan_bench rft \
  --url http://127.0.0.1:8089/v1/chat/completions \
  --tasks artifacts/asan/grpo_train.jsonl \
  --out artifacts/asan/rft_sft.jsonl --n 6 --temp 0.75 --no-think

# Baseline held-out eval (single-turn and 3-turn)
./target/asan_bench eval \
  --url http://127.0.0.1:8089/v1/chat/completions \
  --tasks artifacts/asan/eval_heldout.jsonl \
  --max-turns 3 --no-think \
  --out artifacts/asan/eval_q30b_base.json \
  --dump-samples artifacts/asan/samples_q30b_base.jsonl

# Stop server, then run 30B SFT + Multi-Turn GRPO on GPU 2
CUDA_VISIBLE_DEVICES=2 ./target/release/helium moe sft \
  --backend cuda --model models/qwen3-30b-a3b.hsfq \
  --data artifacts/asan/rft_sft.jsonl \
  --seq 2048 --batch 1 --grad-accum 8 --epochs 2 --lr 1e-4 \
  --lora-r 16 --lora-alpha 32 --out runs/q30b_sft

CUDA_VISIBLE_DEVICES=2 ./target/release/helium moe grpo \
  --backend cuda --model models/qwen3-30b-a3b.hsfq \
  --adapter runs/q30b_sft/adapter.safetensors \
  --prompts artifacts/asan/grpo_train.jsonl \
  --reward-cmd "./target/asan_bench reward" \
  --tool-cmd "./target/asan_bench tool" \
  --max-turns 3 --tool-timeout 30 --reward-jobs 8 \
  --group 8 --prompts-per-step 4 --max-new 512 \
  --beta 0.04 --lr 3e-5 --steps 100 --out runs/q30b_grpo_mt
```

### 5b. Dedicated Inference Server (GPU 3)

```bash
CUDA_VISIBLE_DEVICES=3 ./target/release/helium moe serve \
  --backend cuda \
  --model models/qwen3-30b-a3b.hsfq \
  --adapter runs/q30b_grpo_mt/adapter.safetensors \
  --kv-fp8 --prefix-cache-mb 512 --max-batch 8 \
  --port 8080
```

CUDA Graphs (`HSF_GRAPHS=1`), Prefix KV-Cache reuse (`--prefix-cache-mb`, stats on `GET /health`), OpenAI `tools`/`tool_calls`, and `response_format` (`json_object` / `json_schema`) constrained decoding are all active out of the box.

Drive your local 30B or 235B server directly with Helium's built-in ReAct coding agent:

```bash
./target/release/helium agent --server http://127.0.0.1:8080 --model models \
  --workspace . --prompt "Audit crates/helium-serve/src/schema.rs for edge cases."
```

---

## 6. Connecting `helium serve` / `helium moe serve` to Agent Harnesses

Helium exposes a standard OpenAI-compatible HTTP/1.1 API (`/v1/chat/completions` with SSE streaming, `/v1/completions`, `/v1/models`, `/health`, plus `/v1/responses` on `helium serve` for dense GGUF/HF models with native RAG):

- **Base URL**: `http://127.0.0.1:8080/v1` (or `:8090/v1` for 235B)
- **API Key**: any non-empty placeholder (e.g. `OPENAI_API_KEY=local`)
- **Model Name**: check `curl -s http://127.0.0.1:8080/v1/models` (or pass the configured `--model-id`)

For dense specialized models trained with `helium moe sft`, you can merge the LoRA adapter into a single GGUF and serve it directly with relevance-gated RAG (`--rag-min-score`) and optional generation-only repetition guard (`--repetition-penalty`):

```bash
./target/release/helium export-gguf \
  --hf-dir /data/hf/Qwen3-14B \
  --peft-adapter runs/domain_sft/adapter.safetensors \
  --quant q8_0 --out models/q14_specialized_q8_0.gguf

./target/release/helium serve \
  --gguf models/q14_specialized_q8_0.gguf \
  --model-id helium-specialized \
  --rag artifacts/domain_rag.hsfrag --rag-top-k 3 --rag-min-score 0.45 \
  --port 8080
```

Quick smoke test with `curl`:

```bash
curl -s http://127.0.0.1:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "models",
    "temperature": 0.0,
    "max_tokens": 256,
    "chat_template_kwargs": {"enable_thinking": false},
    "messages": [
      {"role": "user", "content": "Write a bounds-checked C function to copy a TLV value."}
    ]
  }'
```

Point any OpenAI-compatible agent harness (Roo Code, Cline, Continue, OpenCode, custom Rust/C++ agents, or `asan_bench eval`) at:

```bash
export OPENAI_BASE_URL=http://127.0.0.1:8080/v1
export OPENAI_API_KEY=local
```

---

## 7. Power & Thermal Notes

Full-load peak draw of `2× RTX PRO 6000 Blackwell` (~600 W each) + `2× RTX 5090` (~575 W each) + CPU/system (~250–350 W) can reach **~2,600–2,700 W** at the wall:

- **Circuit guidance**:
  - A standard North American `15A / 120V` circuit trips around **1,440 W** continuous (1,800 W peak) and **cannot** run all 4 GPUs at stock TDP simultaneously.
  - A dedicated `20A / 120V` circuit supports ~1,920 W continuous — still tight for all 4 GPUs at full stock TDP unless power-limited.
  - A dedicated **`20A / 240V`** circuit (NEMA 6-20, ~3,840 W continuous) is recommended for full-power 4-GPU operation with dual PSUs or a 240V high-wattage PSU.
- **Software power limiting (`nvidia-smi -pl`)**:
  If running on a 120V circuit or keeping fan acoustics/thermals down overnight, capping Blackwell GPUs to ~70–80% TDP typically loses <5–8% throughput while cutting heat and wall draw dramatically:

```bash
# Enable persistence mode (retains power limits across idle periods)
sudo nvidia-smi -pm 1

# Example: cap PRO 6000s (0,1) to 450 W and 5090s (2,3) to 400 W (~1,700 W GPU total)
sudo nvidia-smi -i 0,1 -pl 450
sudo nvidia-smi -i 2,3 -pl 400

# Monitor live power, temps, clocks, and VRAM
watch -n 1 nvidia-smi --query-gpu=index,name,temperature.gpu,power.draw,power.limit,memory.used,memory.total,utilization.gpu --format=csv
```

- **Thermals**: Keep sustained GPU core temperatures under ~80 °C and GDDR7 memory junction under ~95 °C during multi-hour GRPO runs; ensure front-to-back case airflow or open-frame spacing between adjacent double/triple-slot cards.

---

## 8. Multi-GPU Dense 1B+ Foundational Pretraining (`helium train --devices`)

Beyond Qwen3-MoE QLoRA, the same workstation can pretrain **1B+ foundational dense models from scratch** (or continue a RunPod WSD checkpoint to **20B+ Chinchilla-optimal tokens at \$0/hr**) using Helium's BF16 mixed-precision + FlashAttention MMA + chunked cross-entropy + P2P multi-GPU DDP trainer:

```bash
# 1. Stream a large decontaminated corpus (FineWeb-Edu + Cosmopedia-v2 + OpenWebMath + Code)
./target/release/helium fetch-bench --out /data/bench --limit 500
rustc -O --edition 2021 scripts/prep_corpus.rs -o target/prep_corpus
./target/prep_corpus --corpus-dir /data/corpus --bench-dir /data/bench \
  --fineweb-mb 12000 --cosmo-mb 6000 --owm-mb 2000 --code-mb 4000 --download-par 6

# 2. Train a 32k Byte-Level BPE tokenizer & encode parallel binary shards
./target/release/helium tokenize --data /data/corpus --out /data/helium_1b.hsftok --vocab-size 32768
mkdir -p /data/shards
for d in fineweb_edu cosmopedia open_web_math python_code; do
  ./target/release/helium prepare --data /data/corpus/$d --tok /data/helium_1b.hsftok \
    --out /data/shards/${d}.bin --max-mb 15000
done
head -c 4000000 /data/corpus/fineweb_edu/* > /tmp/val.txt
./target/release/helium prepare --data /tmp/val.txt --tok /data/helium_1b.hsftok --out /data/shards/val.bin

# 3. Pretrain coder-1b (~1.10B params) on 2× RTX PRO 6000 Blackwell (no grad-checkpoint needed in 96 GB)
#    or across all 4 GPUs (--devices 0,1,2,3 --grad-checkpoint so 32 GB 5090s fit comfortably!)
./target/release/helium train --preset coder-1b --bin /data/shards --tok /data/helium_1b.hsftok \
  --out /data/runs/helium_1b_base.hsf --seq-len 2048 --batch-size 4 --grad-accum 32 \
  --steps 40000 --lr 3e-4 --min-lr 3e-5 --warmup 500 --weight-decay 0.1 \
  --schedule wsd --wsd-decay 0.15 --eval-every 500 --save-every 2000 --devices 0,1

# 4. Evaluate on all 7 zero-shot benchmarks & export HuggingFace BF16 safetensors
./target/release/helium eval-base --ckpt /data/runs/helium_1b_base.hsf --tok /data/helium_1b.hsftok \
  --tasks /data/bench --limit 500 --json-out /data/runs/eval_1b.json
./target/release/helium export-hf --ckpt /data/runs/helium_1b_base.hsf --out /data/runs/hf_bf16 --dtype bf16
```

To **continue** a HuggingFace BF16 checkpoint downloaded from RunPod (e.g., `artifacts/helium_1b_base/hf_bf16`), pass `--hf-dir artifacts/helium_1b_base/hf_bf16` to `helium cpt` with `--schedule wsd`.

---

## 9. DeepSeek-V3 / R1 / V2-Lite & DeepSeek-V4 (MXFP4 + Multi-GPU GPipe)

Helium auto-detects `deepseek_v2`, `deepseek_v3`, and `deepseek_v4` (`DeepseekV4ForCausalLM`, including mHC Sinkhorn–Knopp hyper-connections, Compressed Sparse Attention + Lightning Indexer, Hash-Routing early MoE, and zero-VRAM `mmap` **Engram** tables) across `convert`, `inspect`, `plan`, `generate`, `serve`, `sft`, `dpo`, and `grpo`:

```bash
# 1. Plan VRAM across 2× RTX PRO 6000 Blackwell (192 GB total) with MXFP4 (4.25 bpw)
./target/release/helium moe plan --model deepseek-v4-flash --quant mxfp4 --gpu-mem-gb 96,96

# 2. Convert a local HuggingFace DeepSeek-V3 / V4 directory to MXFP4 .hsfq
./target/release/helium moe convert \
  --model /data/hf/DeepSeek-V4-Flash \
  --quant mxfp4 \
  --out models/deepseek-v4-flash-mxfp4.hsfq

# 3. Multi-GPU GPipe QLoRA SFT / DPO / GRPO across GPUs 0,1
./target/release/helium moe sft \
  --backend cuda \
  --model models/deepseek-v4-flash-mxfp4.hsfq \
  --devices 0,1 \
  --data artifacts/asan/rft_sft.jsonl \
  --lr 1e-4 --steps 200 --lora-r 16 --lora-alpha 32 \
  --out runs/dsv4_sft

./target/release/helium moe grpo \
  --backend cuda \
  --model models/deepseek-v4-flash-mxfp4.hsfq \
  --adapter runs/dsv4_sft/adapter_model.safetensors \
  --devices 0,1 \
  --prompts artifacts/asan/grpo_train.jsonl \
  --reward-cmd "./target/asan_bench reward" \
  --tool-cmd "./target/asan_bench tool" \
  --max-turns 3 --group 4 --max-new 512 --lr 2e-5 --steps 100 \
  --out runs/dsv4_grpo

# 4. Serve DeepSeek-V3 / V4 over OpenAI HTTP/SSE (with tool_calls & JSON-schema response_format)
./target/release/helium moe serve \
  --backend cuda \
  --model models/deepseek-v4-flash-mxfp4.hsfq \
  --port 8091
```

