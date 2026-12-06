# Helium Superfluid (`hsf`)

From-scratch **Rust + C++20** infrastructure for pretraining, agentic supervised fine-tuning (SFT), and autonomous coding inference.

## Architecture

- **`crates/helium-kernels`** (C++20 + Rust FFI):
  - Multi-threaded C++20 compute engine (`std::thread` pool + Apple Silicon NEON SIMD + Apple `Accelerate` BLAS).
  - Fused `RMSNorm` (forward/backward), `RoPE` (forward/backward), `SwiGLU` (forward/backward), FlashAttention-style online-softmax `Causal GQA` (forward/backward), `Cross-Entropy` with `ignore_index` loss masking, and `AdamW`.
- **`crates/helium-core`** (Rust):
  - SOTA Decoder-Only Transformer: Pre-RMSNorm, Grouped-Query Attention (GQA), QK-Norm, RoPE, SwiGLU MLP, KV-Cache autoregressive inference, Temperature/Top-K/Top-P/Min-P/Repetition-Penalty sampling, and `.hsf` binary checkpointing.
  - Presets: `nano`, `small`, `medium`, `coder-1b`.
- **`crates/helium-tokenizer`** (Rust):
  - From-scratch Byte-Level BPE trainer & encoder/decoder with ChatML, reasoning (`<|thought|>`), tool-calling (`<|tool_call|>`, `<|tool_result|>`), and Fill-In-the-Middle (`<|fim_prefix|>`, `<|fim_middle|>`, `<|fim_suffix|>`) special tokens.
- **`crates/helium-train`** (Rust):
  - Causal LM pretraining and Agentic SFT (with loss masking on user/tool-result tokens).
- **`crates/helium-agent`** & **`crates/helium-cli`** (Rust):
  - Autonomous ReAct coding agent loop with sandboxed `read_file`, `write_file`, `list_dir`, and `run_command` tools.

## Quick Start

```bash
# 1. Build in release mode
cargo build --release

# 2. Benchmark on your machine
./target/release/helium bench --preset nano --steps 5

# 3. Train a byte-level BPE tokenizer on a codebase
./target/release/helium tokenize --data ./crates --vocab-size 1024 --out artifacts/tok.hsftok

# 4. Pretrain a Helium Superfluid model
./target/release/helium train --data ./crates --tok artifacts/tok.hsftok --preset nano --steps 100 --out artifacts/nano.hsf

# 5. Run inference
./target/release/helium generate --ckpt artifacts/nano.hsf --tok artifacts/tok.hsftok --prompt "fn main() {" --max-tokens 64

# 6. Run the autonomous agent loop
./target/release/helium agent --ckpt artifacts/nano.hsf --tok artifacts/tok.hsftok --prompt "Inspect the workspace" --workspace .
```
