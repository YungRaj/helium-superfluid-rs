#!/usr/bin/env bash
set -euo pipefail

# Helium Superfluid - RunPod Nvidia GPU Training & Serving Script
# Usage on a RunPod CUDA pod:
#   bash scripts/runpod_train.sh [preset] [steps] [data_dir]

PRESET="${1:-small}"
STEPS="${2:-5000}"
DATA_DIR="${3:-./crates}"

echo "[Helium RunPod] Building with Nvidia CUDA + cuBLAS backend..."
cargo build --release --no-default-features --features cuda

mkdir -p artifacts

if [ ! -f artifacts/helium.hsftok ]; then
  ./target/release/helium tokenize --data "$DATA_DIR" --vocab-size 8192 --out artifacts/helium.hsftok
fi

./target/release/helium prepare --data "$DATA_DIR" --tok artifacts/helium.hsftok --out artifacts/tokens.bin

echo "[Helium RunPod] Starting pretraining: preset=$PRESET steps=$STEPS"
./target/release/helium train \
  --backend cuda \
  --bin artifacts/tokens.bin \
  --tok artifacts/helium.hsftok \
  --preset "$PRESET" \
  --batch-size 8 \
  --seq-len 512 \
  --grad-checkpoint \
  --steps "$STEPS" \
  --out "artifacts/helium_${PRESET}.hsf"
