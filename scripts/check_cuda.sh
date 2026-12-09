#!/usr/bin/env bash
# Syntax- and type-check the CUDA kernels (host + sm_80 device code) without a CUDA toolkit,
# using clang's CUDA frontend against the minimal stubs in crates/helium-kernels/cuda_check/.
# Catches compile errors locally before paying for a GPU pod. Usage: scripts/check_cuda.sh
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
CLANG="${CLANG:-$(command -v /opt/homebrew/opt/llvm/bin/clang++ || command -v clang++)}"
# sm_80: tensor-core (mma.sync) attention path; sm_75: the pre-Ampere fallback branch (build.rs also
# embeds compute_75 PTX).
for ARCH in sm_80 sm_75; do
  "$CLANG" -x cuda --cuda-gpu-arch=$ARCH -nocudainc -nocudalib -std=c++17 -fsyntax-only \
    -I"$ROOT/crates/helium-kernels/cuda_check" -I"$ROOT/crates/helium-kernels/cpp" \
    "$ROOT/crates/helium-kernels/cpp/helium_cuda.cu"
  # QLoRA / MoE kernels (NF4 tensor-core GEMMs, LoRA, MoE routing + grouped experts).
  "$CLANG" -x cuda --cuda-gpu-arch=$ARCH -nocudainc -nocudalib -std=c++17 -fsyntax-only -Wall -Wno-unknown-cuda-version \
    -I"$ROOT/crates/helium-kernels/cuda_check" -I"$ROOT/crates/helium-kernels/cpp" \
    "$ROOT/crates/helium-kernels/cpp/helium_qlora.cu"
done
# Blackwell consumer/workstation (sm_120): same mma.sync / ldmatrix path, compiled from compute_80 PTX
# by the driver at runtime; type-check the device code for sm_120 too (skipped if this clang lacks it).
if "$CLANG" -x cuda --cuda-gpu-arch=sm_120 -nocudainc -nocudalib -fsyntax-only -Wno-unknown-cuda-version /dev/null 2>/dev/null; then
  "$CLANG" -x cuda --cuda-gpu-arch=sm_120 -nocudainc -nocudalib -std=c++17 -fsyntax-only -Wall -Wno-unknown-cuda-version \
    -I"$ROOT/crates/helium-kernels/cuda_check" -I"$ROOT/crates/helium-kernels/cpp" \
    "$ROOT/crates/helium-kernels/cpp/helium_qlora.cu"
  QL_ARCHS="sm_80, sm_75, sm_120"
else
  QL_ARCHS="sm_80, sm_75; sm_120 unsupported by this clang"
fi
echo "[check_cuda] helium_cuda.cu + helium_cuda_trainer.cuh + helium_attn_mma.cuh (sm_80, sm_75) + helium_qlora.cu/.cuh ($QL_ARCHS): OK"
# ---- GPU training runtime kernels (helium_moe_ops.cu/.cuh: device plumbing, norms, RoPE, CE, AdamW) ----
for ARCH in sm_80 sm_75; do
  "$CLANG" -x cuda --cuda-gpu-arch=$ARCH -nocudainc -nocudalib -std=c++17 -fsyntax-only -Wall -Wno-unknown-cuda-version \
    -I"$ROOT/crates/helium-kernels/cuda_check" -I"$ROOT/crates/helium-kernels/cpp" \
    "$ROOT/crates/helium-kernels/cpp/helium_moe_ops.cu"
done
echo "[check_cuda] helium_moe_ops.cu + helium_moe_ops.cuh (sm_80, sm_75): OK"
# ---- GPU inference kernels (helium_decode.cu/.cuh: paged KV cache, decode/prefill attention, sampling) ----
for ARCH in sm_80 sm_75; do
  "$CLANG" -x cuda --cuda-gpu-arch=$ARCH -nocudainc -nocudalib -std=c++17 -fsyntax-only -Wall -Wno-unknown-cuda-version \
    -I"$ROOT/crates/helium-kernels/cuda_check" -I"$ROOT/crates/helium-kernels/cpp" \
    -include "$ROOT/crates/helium-kernels/cuda_check/decode_stubs.h" \
    "$ROOT/crates/helium-kernels/cpp/helium_decode.cu"
done
echo "[check_cuda] helium_decode.cu + helium_decode_attn.cuh (sm_80, sm_75): OK"
