#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(dirname "$SCRIPT_DIR")"
BUILD_DIR="$ROOT_DIR/build"

# Ensure nvcc is available
if ! command -v nvcc >/dev/null 2>&1; then
    for candidate in /usr/local/cuda/bin /usr/local/cuda-*/bin; do
        if [ -x "$candidate/nvcc" ]; then
            export PATH="$candidate:$PATH"
            break
        fi
    done
fi
command -v nvcc >/dev/null 2>&1 || { echo "error: nvcc not found. Install the CUDA toolkit." >&2; exit 1; }

# Generate PyTorch FP32 golden references
python3 "$SCRIPT_DIR/generate_reference.py"
python3 "$SCRIPT_DIR/generate_linear_reference.py"
python3 "$SCRIPT_DIR/generate_relu_reference.py"
python3 "$SCRIPT_DIR/generate_softmax_cross_entropy_reference.py"
python3 "$SCRIPT_DIR/generate_sgd_reference.py"

cmake -S "$ROOT_DIR" -B "$BUILD_DIR"
cmake --build "$BUILD_DIR" -j"$(nproc)"

if [ "${1:-}" = "--run" ]; then
    "$BUILD_DIR/test_gemm"
    "$BUILD_DIR/test_linear_layer"
    "$BUILD_DIR/test_relu"
    "$BUILD_DIR/test_softmax_cross_entropy"
    "$BUILD_DIR/test_sgd"
fi
