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
python3 scripts/generate_reference.py
```

## Build

```bash
./scripts/build.sh          # configure + build
./scripts/build.sh --run    # also run test_gemm
```

Or manually:

```bash
cmake -S . -B build
cmake --build build
```

## Run

```bash
./build/test_gemm
```

Verifies the tiled GEMM kernel against PyTorch FP32 references
(`max_abs_error < 1e-5`, tile-aligned and odd dimensions).
