#!/usr/bin/env bash
# Syntax- and type-check the CUDA kernels (host + sm_80 device code) without a CUDA toolkit,
# using clang's CUDA frontend against the minimal stubs in crates/helium-kernels/cuda_check/.
# Catches compile errors locally before paying for a GPU pod. Usage: scripts/check_cuda.sh
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
CLANG="${CLANG:-$(command -v /opt/homebrew/opt/llvm/bin/clang++ || command -v clang++)}"
"$CLANG" -x cuda --cuda-gpu-arch=sm_80 -nocudainc -nocudalib -std=c++17 -fsyntax-only \
  -I"$ROOT/crates/helium-kernels/cuda_check" -I"$ROOT/crates/helium-kernels/cpp" \
  "$ROOT/crates/helium-kernels/cpp/helium_cuda.cu"
echo "[check_cuda] helium_cuda.cu + helium_cuda_trainer.cuh: OK"
