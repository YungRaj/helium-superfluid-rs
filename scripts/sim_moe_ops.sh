#!/usr/bin/env bash
# Validate the GPU training-runtime kernels (crates/helium-kernels/cpp/helium_moe_ops.cuh) on the CPU,
# without a GPU: the warp simulator (same machinery as sim_qlora.sh) runs the real kernels, launchers and
# the real hsf_mo_selftest body against fp64 references, plus the chunked lm_head + cross-entropy
# pipeline used by the trainer. Usage: scripts/sim_moe_ops.sh
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
CXX="${CXX:-$(command -v /opt/homebrew/opt/llvm/bin/clang++ || command -v clang++ || command -v g++)}"
OUT="$(mktemp -d)/moe_ops_sim"
"$CXX" -std=c++20 -O2 -pthread -I"$ROOT/crates/helium-kernels/cpp" \
  "$ROOT/crates/helium-kernels/cuda_check/moe_ops_sim.cpp" -o "$OUT"
"$OUT" "$@"
