# deep-learning-from-scratch

A decoder-only Transformer (GPT-style) built from scratch in **C++17 + CUDA (FP32)**,
verified against PyTorch on character-level **TinyShakespeare**. No cuBLAS, cuDNN,
Thrust, or Eigen — all matrix math and neural-network ops are raw CUDA kernels.

## Phases

| Phase | Scope | Status |
|-------|-------|--------|
| 1 | `Tensor` + tiled / batched tiled GEMM | done |
| 2 | Transformer ops: embedding+pos, LayerNorm, GELU, head split/merge, causal softmax, fused softmax cross-entropy | done |
| 3 | Full 2-layer Pre-LN Transformer + AdamW single-step | done |
| 4 | End-to-end TinyShakespeare training + autoregressive generation | upcoming |

Every kernel is verified against PyTorch FP32 golden `.bin` files. Ops are checked to
`max_abs_error < 1e-5`; the full-transformer step is checked on gradients (`< 1e-5`)
and updated weights (`< 1e-3`, see the note under [Verification](#verification)).

## Project structure

```
.
├── CMakeLists.txt
├── include/        # New: *.cuh (Tensor, GEMM, ops, AdamW, Transformer)
│                   # Legacy: *.h (MNIST pipeline)
├── src/            # New: *.cu (kernels + ops + Transformer)
│                   # Legacy: *.cpp (MNIST training + old tests)
├── cuda/           # Legacy: MNIST CUDA kernels
├── scripts/
│   ├── prepare_data.py                    # download + tokenize TinyShakespeare
│   ├── generate_gemm_reference.py         # Phase 1 goldens
│   ├── generate_transformer_ops_reference.py  # Phase 2 goldens
│   └── generate_transformer_reference.py  # Phase 3 goldens
├── tests/
│   ├── test_gemm.cu                       # Phase 1
│   ├── test_transformer_ops.cu            # Phase 2
│   ├── test_transformer.cu                # Phase 3
│   └── data/                              # generated PyTorch .bin goldens
├── data/            # TinyShakespeare (input.txt, train.bin, val.bin, vocab.txt) + legacy mnist/
└── models/          # legacy MNIST weights
```

## CUDA kernels & ops

All tensors are row-major FP32 in GPU memory. `Tensor` (RAII, up to 4-D, move-only)
owns the device buffer and provides `zero()`, `copyFromHost`, `copyToHost`, `copyFrom`.

### GEMM (`include/kernels.cuh`, `src/gemm.cu`)

Shared-memory tiled GEMM, `TILE_SIZE = 16`, with zero-padded boundary checks so odd
(non-tile-aligned) dimensions are handled. Templated on the operand layouts:

```
gemm_kernel<TransA, TransB>          C = A * B   (2-D)
batched_gemm_kernel<TransA, TransB>  C[b] = A[b] * B[b]   (blockIdx.z = batch)
```

`TransA`/`TransB` select whether `A`/`B` are stored transposed (e.g. `NT` computes
`A @ Bᵀ`). Host launchers: `gemm(...)` and `batched_gemm(..., stride_a, stride_b,
stride_c, ...)`.

### Embedding + positional embedding (`include/embedding.cuh`, `src/embedding.cu`)

`out[b,t,c] = emb[tok[b,t], c] + pos[t, c]`. Backward computes `d_emb` (scatter-add
over positions, deterministic) and `d_pos` (sum over the batch).

### LayerNorm (`include/layernorm.cuh`, `src/layernorm.cu`)

One block per row, shared-memory tree reductions. Forward outputs `y`, and caches
`mean` and `rstd = 1/sqrt(var + eps)` (biased variance, matching PyTorch). Backward
outputs `d_x`, `d_gamma`, `d_beta`:

```
xhat = (x - mean) * rstd
d_x     = rstd * (gamma * d_y - mean(gamma * d_y) - xhat * mean(gamma * d_y * xhat))
d_gamma = sum_rows(d_y * xhat)
d_beta  = sum_rows(d_y)
```

### GELU (`include/gelu.cuh`, `src/gelu.cu`)

Exact erf form (matches `torch.nn.functional.gelu`):
`y = 0.5 * x * (1 + erf(x / sqrt(2)))`.

### Head split / merge (`include/head_split.cuh`, `src/head_split.cu`)

Pure layout transforms for multi-head attention:
`(B, T, C) <-> (B*H, T, d_head)` where `C = H * d_head`.

### Causal softmax (`include/causal_softmax.cuh`, `src/causal_softmax.cu`)

Softmax over the last axis with a causal mask (`j > i` set to `-inf`), so position `i`
attends only to `j <= i`. Max-shifted for numerical stability. Backward is the standard
`d_scores = probs * (d_probs - sum(d_probs * probs))` (masked entries are exactly 0).

### Fused softmax cross-entropy (`include/softmax_cross_entropy.cuh`, `src/softmax_cross_entropy.cu`)

Fused softmax + mean cross-entropy. Forward writes `P` and the scalar mean loss
(row max shift keeps `exp()` in range); backward is the stable
`dZ = (1/B) * (P - onehot(y))`.

### Elementwise helpers (`include/elementwise.cuh`, `src/elementwise.cu`)

`add_to`, `add_inplace`, `scale_inplace`, `add_bias` (bias broadcast over rows), and
`colsum` (column reduction). Used to assemble the Transformer.

### AdamW (`include/adamw.cuh`, `src/adamw.cu`)

Decoupled weight decay, matching `torch.optim.AdamW` exactly:

```
m = beta1*m + (1-beta1)*g ;  v = beta2*v + (1-beta2)*g^2
p = p * (1 - weight_decay*lr)
p = p - (lr / (1-beta1^t)) * m / (sqrt(v) / sqrt(1-beta2^t) + eps)
```

### 2-layer Pre-LN Transformer (`include/transformer.cuh`, `src/transformer.cu`)

Assembles the ops into a decoder-only stack:

```
x = Embedding(tokens) + PosEmb
for each layer:
    h1 = x + Attention(LayerNorm1(x))      # causal multi-head self-attention
    x  = h1 + MLP(LayerNorm2(h1))          # Linear -> GELU -> Linear
logits = Whead * LayerNorm_final(x)
loss   = mean softmax cross-entropy(logits, targets)
```

`forward()` caches every activation; `backward()` fills all parameter gradients. The
optimizer step is applied separately with `adamw_step`.

## Verification

Each test loads PyTorch-generated FP32 `.bin` goldens, runs the CUDA op(s), and asserts
`max_abs_error` below the threshold:

- `test_gemm` — 2-D and 3-D batched GEMM, `NN/NT/TN/TT`, odd + tile-aligned shapes
  (`< 1e-5`).
- `test_transformer_ops` — every op's forward output and backward gradient
  (`< 1e-5`).
- `test_transformer` — one forward + backward + AdamW step on a dummy batch. The
  forward loss matches exactly and all 29 parameter **gradients** match to `< 1e-5`.
  The **updated weights** are checked at `< 1e-3`: the AdamW update `g/(|g|+eps)`
  amplifies the ~1e-7 FP32 gradient difference on elements with very small gradients,
  so updated weights differ by a few e-4 even though the forward, backward, and AdamW
  are all correct (a manual FP64 AdamW on the C++ gradient reproduces the C++ updated
  weight to ~2e-7).

## Requirements

- CMake >= 3.16
- C++17 / CUDA 17 compatible toolchain (GCC + NVIDIA CUDA toolkit; builds for the local
  GPU architecture via `CMAKE_CUDA_ARCHITECTURES native`)
- Python 3 with PyTorch (only to generate reference data and prepare the dataset)

## Data preparation

```bash
python3 scripts/prepare_data.py
```

Downloads TinyShakespeare into `data/input.txt` (if missing), builds the sorted
character vocabulary (`vocab_size = 65`), and writes `data/train.bin` (90%),
`data/val.bin` (10%), and `data/vocab.txt` as raw `uint8` token IDs.

## Generate reference data

```bash
python3 scripts/generate_gemm_reference.py            # Phase 1 (tests/data/phase1)
python3 scripts/generate_transformer_ops_reference.py # Phase 2 (tests/data/phase2)
python3 scripts/generate_transformer_reference.py     # Phase 3 (tests/data/phase3)
```

## Build

```bash
cmake -S . -B build
cmake --build build -j"$(nproc)"
```

## Run

```bash
./build/test_gemm
./build/test_transformer_ops
./build/test_transformer
```

Each prints a per-case `max_abs_error` and exits non-zero on any failure.

## Legacy: MNIST pipeline

The original MNIST project (Linear -> ReLU -> Linear -> SoftmaxCrossEntropy, trained
with SGD) is still present and buildable under the `train_mnist` target
(`src/*.cpp` + `cuda/*.cu` + `include/*.h`):

```bash
./build/train_mnist [num_epochs]   # default 10 epochs
```

It expects the raw MNIST idx files under `data/mnist/`. Its reference generators are
the remaining `scripts/generate_*_reference.py` scripts (`generate_reference.py`,
`generate_linear_reference.py`, `generate_relu_reference.py`,
`generate_sgd_reference.py`, `generate_softmax_cross_entropy_reference.py`).
