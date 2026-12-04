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

### ReLU (`cuda/relu.cu`)

Element-wise activation $A = \max(0, Z)$, one thread per element.

- **Forward**: $A_{ij} = \max(0, Z_{ij})$; the input $Z$ is cached.
- **Backward**: $dZ_{ij} = (Z_{ij} > 0) \,? \, dA_{ij} : 0$ — the mask is
  derived directly from the cached input, so no separate mask buffer is stored.

### SoftmaxCrossEntropy (`cuda/softmax_cross_entropy.cu`)

Fused softmax + cross-entropy loss. $Z \in \mathbb{R}^{B \times C}$ (logits),
$y_i \in \{0, \dots, C-1\}$ (labels, stored as FP32), one block per sample.

- **Forward** (single kernel, softmax and cross-entropy fused):
  1. $m_i = \max_j Z_{i,j}$ — shifts the exponentials so `exp()` cannot overflow.
  2. $P_{i,j} = \dfrac{e^{Z_{i,j} - m_i}}{\sum_k e^{Z_{i,k} - m_i}}$ — written out
     and cached for backward.
  3. Row loss $-\log P_{i,y_i} = m_i - Z_{i,y_i} + \log \sum_k e^{Z_{i,k} - m_i}$,
     written to a per-row partial buffer, then reduced by a second deterministic
     kernel (one block, strided partial sums + shared-memory tree) and scaled by
     $1/B$: $\text{loss} = \dfrac{1}{B} \sum_i -\log P_{i,y_i}$.
- **Backward**: the gradient simplifies to the numerically stable form
  $$dZ_{i,j} = \frac{1}{B}\big(P_{i,j} - \mathbb{I}_{j = y_i}\big)$$
  one thread per element.

### SGD (`cuda/sgd.cu`)

Stochastic gradient descent, one thread per element.

- **Plain**: $W_{\text{idx}} \mathrel{-}= \text{lr} \cdot dW_{\text{idx}}$.
- **Momentum** (optional, `SGD(lr, momentum)`): a per-parameter velocity buffer
  is allocated lazily and kept between `update()` calls:
  $v_{\text{idx}} = \mu\, v_{\text{idx}} + dW_{\text{idx}}$, then
  $W_{\text{idx}} \mathrel{-}= \text{lr} \cdot v_{\text{idx}}$
  (matches `torch.optim.SGD` with momentum, no Nesterov).

### MNIST end-to-end pipeline (`src/train_mnist.cpp`)

Wires the layers into a full train/eval loop:
`Linear(784, 256) -> ReLU -> Linear(256, 10) -> SoftmaxCrossEntropy`, trained
with `SGD` (lr = 0.1, momentum = 0.9, mini-batch $B = 64$).

- **Data** (`src/mnist.cpp`): reads the raw MNIST idx files with `std::ifstream`.
  The idx headers are big-endian, so each 4-byte field is assembled byte by
  byte (a byte-swap on little-endian hosts). Pixels are normalized to
  $[0, 1]$ by dividing by 255.
- **Training loop**: each epoch shuffles the 60,000 training indices
  (`std::mt19937`, fixed seed), splits them into mini-batches of 64, and runs
  Forward -> Loss -> Backward -> SGD step -> `zeroGrad()` per batch.
- **Evaluation**: after each epoch the model is run over the 10,000-image test
  set (argmax of the logits vs. the label); the epoch's average training loss
  and the test accuracy are printed.
- **Model save**: after training, the four weight tensors are written as raw
  little-endian FP32 `.bin` files to `models/mnist/`
  (`fc1_weight.bin`, `fc1_bias.bin`, `fc2_weight.bin`, `fc2_bias.bin`).
- **Acceptance**: the run exits non-zero unless the final test accuracy is
  $\ge 97.5\%$ and no batch loss is NaN/Inf. A typical 10-epoch run reaches
  ~98.3% with the loss decreasing smoothly (0.24 -> 0.01).

## Requirements

- CMake >= 3.16
- C++17 compatible compiler (GCC, Clang, MSVC)
- NVIDIA GPU + CUDA toolkit (builds for the local GPU architecture)
- Python 3 with PyTorch (only to generate reference data)

## Generate Reference Data

```bash
python3 scripts/generate_reference.py                        # GEMM references
python3 scripts/generate_linear_reference.py                # LinearLayer references
python3 scripts/generate_relu_reference.py                  # ReLU references
python3 scripts/generate_softmax_cross_entropy_reference.py # SoftmaxCrossEntropy references
python3 scripts/generate_sgd_reference.py                   # SGD references
```

## Build

```bash
./scripts/build.sh          # configure + build
./scripts/build.sh --run    # also run all tests (test_gemm, test_linear_layer,
                            # test_relu, test_softmax_cross_entropy, test_sgd)
```

## Run

```bash
./build/test_gemm
./build/test_linear_layer
./build/test_relu
./build/test_softmax_cross_entropy
./build/test_sgd
./build/train_mnist [num_epochs]   # default 10 epochs
```

`train_mnist` expects the raw MNIST idx files under `data/mnist/`
(`train-images-idx3-ubyte`, `train-labels-idx1-ubyte`,
`t10k-images-idx3-ubyte`, `t10k-labels-idx1-ubyte`).

- `test_gemm` verifies the tiled GEMM kernel against PyTorch FP32 references
  (`max_abs_error < 1e-5`, tile-aligned and odd dimensions).
- `test_linear_layer` verifies `LinearLayer` (He init, forward with bias
  fused into the GEMM epilogue, backward dX/dW/db) against PyTorch FP32
  references at MNIST scale (B=64, D_in=784, D_out=256) and odd dimensions
  (`max_abs_error < 1e-5`).
- `test_relu` verifies `ReLU` (forward, backward from the cached `Z > 0`
  mask) against PyTorch FP32 references (`max_abs_error < 1e-5`).
- `test_softmax_cross_entropy` verifies the fused softmax + cross-entropy
  kernel (P, mean loss, and the stable `dZ = (1/B)(P - onehot)` gradient,
  with logits scaled so `exp()` would overflow without the max shift)
  against PyTorch FP32 references (`max_abs_error < 1e-5`).
- `test_sgd` verifies `SGD` (plain and momentum, 3 steps, state persisted
  across steps) against PyTorch FP32 references (`max_abs_error < 1e-5`).
