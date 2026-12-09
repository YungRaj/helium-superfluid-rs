#!/usr/bin/env bash
# Validate the tensor-core attention kernels (crates/helium-kernels/cpp/helium_attn_mma.cuh) on the CPU,
# without a GPU: a warp simulator runs every CUDA thread as a std::thread and emulates __syncthreads,
# __shfl_xor_sync and mma.sync.m16n8k16 (BF16, PTX fragment layouts), then compares forward output/LSE
# and accumulated dQ/dK/dV against an fp64 reference. Usage: scripts/sim_attn_mma.sh (~20 s)
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
CXX="${CXX:-$(command -v /opt/homebrew/opt/llvm/bin/clang++ || command -v clang++ || command -v g++)}"
OUT="$(mktemp -d)/attn_mma_sim"
"$CXX" -std=c++20 -O2 -pthread -I"$ROOT/crates/helium-kernels/cpp" \
  "$ROOT/crates/helium-kernels/cuda_check/attn_mma_sim.cpp" -o "$OUT"
"$OUT"
