#!/usr/bin/env bash
# Validate the QLoRA / MoE CUDA kernels (crates/helium-kernels/cpp/helium_qlora.cuh) on the CPU, without
# a GPU: a warp simulator runs every CUDA thread as a std::thread (emulating __syncthreads, warp
# shuffles/ballots and mma.sync.m16n8k16 BF16 with PTX fragment layouts) and executes the real kernels,
# the real host orchestration and the real hsf_qlora_selftest body against an fp64 reference
# (cpp/helium_qlora_ref.h). Also checks the shared NF4 test vectors (cuda_check/nf4_vectors.txt).
# Usage: scripts/sim_qlora.sh [--gen]   (--gen regenerates the fixture)
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
CXX="${CXX:-$(command -v /opt/homebrew/opt/llvm/bin/clang++ || command -v clang++ || command -v g++)}"
OUT="$(mktemp -d)/qlora_sim"
"$CXX" -std=c++20 -O2 -pthread -I"$ROOT/crates/helium-kernels/cpp" \
  "$ROOT/crates/helium-kernels/cuda_check/qlora_sim.cpp" -o "$OUT"
"$OUT" "$@" "$ROOT/crates/helium-kernels/cuda_check/nf4_vectors.txt"
