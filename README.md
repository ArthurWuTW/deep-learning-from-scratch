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

## CUDA Kernels

All matrices are row-major FP32.

### GEMM (`cuda/gemm.cu`)

Computes $C = AB$ for $A \in \mathbb{R}^{M \times K}$, $B \in \mathbb{R}^{K \times N}$, $C \in \mathbb{R}^{M \times N}$:

$$C_{ij} = \sum_{t=1}^{K} A_{it} B_{tj}$$

16x16 tiled kernel: each block loads 16x16 tiles of $A$ and $B$ into shared
memory, and each thread accumulates one element of $C$ over the $K/16$ tiles.

### Transpose (`cuda/transpose.cu`)

Computes $O = I^{\top}$, i.e. $O_{ji} = I_{ij}$. One thread per element.

### LinearLayer (`cuda/linear_layer.cu`)

Fully-connected layer $Y = XW + b$ with $X \in \mathbb{R}^{B \times D_{in}}$,
$W \in \mathbb{R}^{D_{in} \times D_{out}}$, $b \in \mathbb{R}^{1 \times D_{out}}$:

- **He initialization** (for ReLU): $W_{ij} \sim \mathcal{U}(-\sqrt{1/D_{in}},\ \sqrt{1/D_{in}})$, $b_j = 0$.
  Keeps activation variance $\approx 1$ through the layer.
- **Forward**: $Y_{ij} = \big(\sum_{t=1}^{D_{in}} X_{it} W_{tj}\big) + b_j$ —
  the same 16x16 tiled GEMM, with the bias added in the epilogue (fused into
  the global-memory write, avoiding a separate read-modify-write pass).
- **Backward** (given upstream gradient $dY = \partial L / \partial Y$):
  - $dX = dY\, W^{\top}$, i.e. $dX_{it} = \sum_{j} dY_{ij} W_{tj}$
  - $dW = X^{\top} dY$, i.e. $dW_{tj} = \sum_{i} X_{it} dY_{ij}$
  - $db_j = \sum_{i=1}^{B} dY_{ij}$ — reduction along the batch axis (axis 0);
    one thread per output column accumulates over all $B$ rows.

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
