#!/usr/bin/env bash
# Validate the GPU inference kernels (crates/helium-kernels/cpp/helium_decode_attn.cuh) on the CPU, without
# a GPU: a warp simulator runs every CUDA thread as a std::thread (emulating __syncthreads, warp shuffles,
# shared-memory atomics and mma.sync.m16n8k16 BF16 with PTX fragment layouts) and executes the real
# kernels, the real host orchestration and the real hsf_decode_selftest body against fp64 references:
# KV append + k-norm + RoPE (bf16 / f32 caches), decode attention (lengths across tile / page / split
# boundaries, GQA 2/4/20, splits 1/auto/k), chunked prefill with offsets (f32 kernel and tensor cores),
# page copy, sampling (Philox KAT, greedy ties, exact top-k / top-p / min-p sets, repetition penalty,
# log-probs, chi-square distribution test, determinism) and edge cases.
# Usage: scripts/sim_decode.sh [--quick]   (full run ~1-3 min)
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
CXX="${CXX:-$(command -v /opt/homebrew/opt/llvm/bin/clang++ || command -v clang++ || command -v g++)}"
OUT="$(mktemp -d)/decode_sim"
"$CXX" -std=c++20 -O2 -pthread -I"$ROOT/crates/helium-kernels/cpp" \
  "$ROOT/crates/helium-kernels/cuda_check/decode_sim.cpp" -o "$OUT"
"$OUT" "$@"
