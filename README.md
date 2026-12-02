# deep-learning-from-scratch

A C++ project for implementing deep learning from scratch.

## Project Structure

```
.
├── CMakeLists.txt
├── include/        # Public headers (Tensor, GEMM, CUDA utils)
├── src/            # Main source code
├── cuda/           # CUDA kernels
├── scripts/        # Build script + reference data generation
├── tests/
│   └── data/       # PyTorch FP32 .bin golden references (generated)
├── docs/           # Documentation
└── third_party/    # External dependencies
```

## Requirements

- CMake >= 3.16
- C++17 compatible compiler (GCC, Clang, MSVC)
- NVIDIA GPU + CUDA toolkit (builds for the local GPU architecture)
- Python 3 with PyTorch (only to generate reference data)

## Generate Reference Data

```bash
python3 scripts/generate_reference.py          # GEMM references
python3 scripts/generate_linear_reference.py   # LinearLayer references
```

## Build

```bash
./scripts/build.sh          # configure + build
./scripts/build.sh --run    # also run test_gemm and test_linear_layer
```

## Run

```bash
./build/test_gemm
./build/test_linear_layer
```

- `test_gemm` verifies the tiled GEMM kernel against PyTorch FP32 references
  (`max_abs_error < 1e-5`, tile-aligned and odd dimensions).
- `test_linear_layer` verifies `LinearLayer` (He init, forward with bias
  fused into the GEMM epilogue, backward dX/dW/db) against PyTorch FP32
  references at MNIST scale (B=64, D_in=784, D_out=256) and odd dimensions
  (`max_abs_error < 1e-5`).
