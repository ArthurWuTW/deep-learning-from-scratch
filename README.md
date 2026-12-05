# deep-learning-from-scratch

Decoder-only Transformers built from scratch in **C++17 + CUDA (FP32)**. No cuBLAS,
cuDNN, Thrust, or Eigen — all matrix math and neural-network ops are raw CUDA kernels,
verified against PyTorch FP32 golden `.bin` files. Two model tracks live in this repo:

- **v1 — TinyShakespeare**: a 2-layer Pre-LN GPT on character-level text with an
  end-to-end training + sampling loop (`train_shakespeare`).
- **v2 — TinyStories**: a 6-layer Llama-style decoder-only transformer (~30M params:
  RMSNorm + RoPE + SwiGLU, tied embedding/LM head) trained on BPE-encoded TinyStories
  (`train_tinystories`) with **KV-cache autoregressive generation** (temperature /
  top-k / top-p sampling).

## What's inside

| Component | Description |
|-----------|-------------|
| `Tensor` + GEMM | Row-major FP32 device tensor (RAII, CUDA-memory-pool backed) and a register-blocked tiled / batched GEMM |
| Transformer ops (v1) | Embedding + positional, LayerNorm, GELU, head split/merge, causal softmax, fused softmax cross-entropy |
| Transformer (v1) | Full 2-layer Pre-LN decoder-only stack with cached forward and full backward |
| Modern LLM ops (v2) | RMSNorm, RoPE, SwiGLU, plain softmax, global gradient norm + clip |
| Llama-style model (v2) | 6-layer decoder-only stack (RMSNorm + RoPE + SwiGLU, tied embedding), forward/backward, warmup+cosine AdamW, grad clipping |
| AdamW | Decoupled weight decay, matching `torch.optim.AdamW` |
| KV-cache inference (v2) | Incremental single-token decode with cached K/V + `generate_with_kv_cache` (temperature / top-k / top-p) |
| Training & generation | TinyShakespeare loop (`train_shakespeare`) and TinyStories training loop (`train_tinystories`) |

Every kernel is verified against PyTorch FP32 golden `.bin` files. Ops are checked to
`max_abs_error < 1e-5`; the full-model steps are checked on gradients (see
[Verification](#verification)). The v2 KV-cache decode path is verified to reproduce
the full forward pass exactly.

## Project structure

```
.
├── CMakeLists.txt
├── include/        # New: *.cuh (Tensor, GEMM, ops, AdamW, Transformer, LLM model, loaders)
│                   # Legacy: *.h (MNIST pipeline)
├── src/            # New: *.cu (kernels + ops + models + data loaders + training)
│                   # Legacy: *.cpp (MNIST training + old tests)
├── cuda/           # Legacy: MNIST CUDA kernels
├── scripts/
│   ├── prepare_data.py                    # download + tokenize TinyShakespeare (v1)
│   ├── prepare_tinystories.py             # download + BPE-encode TinyStories (v2)
│   ├── run_tinystories.py                 # run the trained TinyStories model (v2)
│   ├── generate_gemm_reference.py         # GEMM goldens
│   ├── generate_transformer_ops_reference.py  # transformer-ops goldens
│   ├── generate_transformer_reference.py  # full-transformer goldens (v1)
│   └── generate_v2_phase2_reference.py    # Llama-model step goldens (v2)
├── tests/
│   ├── test_gemm.cu                       # GEMM verification
│   ├── test_transformer_ops.cu            # transformer-ops verification
│   ├── test_transformer.cu                # full-transformer verification (v1)
│   ├── test_v2_phase1.cu                  # modern LLM kernels verification (v2)
│   ├── test_v2_phase2.cu                  # Llama-model forward/backward verification (v2)
│   ├── test_v2_phase3_kv.cu               # KV-cache decode equivalence check (v2)
│   └── data/                              # generated PyTorch .bin goldens
├── data/            # v2: TinyStories BPE tokens (train.bin, val.bin, vocab_decode.bin)
│                   # v1/legacy: TinyShakespeare + mnist/
├── checkpoints/     # v2 training checkpoints (raw .bin, gitignored)
└── models/          # legacy MNIST weights
```

## CUDA kernels & ops

All tensors are row-major FP32 in GPU memory. `Tensor` (RAII, up to 4-D, move-only)
owns the device buffer and provides `zero()`, `copyFromHost`, `copyToHost`, `copyFrom`.
Allocation goes through a **CUDA memory pool** (`cudaMallocAsync`/`cudaFreeAsync` with
the release threshold set to infinity): the training loop allocates and frees hundreds
of tensors per step (the `(N, vocab)` logits buffers alone are ~800 MB each), and plain
`cudaMalloc`/`cudaFree` — whose free implicitly synchronises the whole device —
dominated step time. With the pool, cached blocks are reused stream-ordered
(551 → 183 ms/step on the RTX 4060 Ti).

### GEMM (`include/kernels.cuh`, `src/gemm.cu`)

Register-blocked tiled GEMM: one block computes a 64×64 tile of `C`, shared memory
holds 64×16 slabs of `A`/`B`, and each thread keeps a 4×4 register micro-tile, so
every shared-memory load feeds 16 multiply-adds (~8 TFLOPS on 4096³ FP32). Zero-padded
boundary checks handle odd (non-tile-aligned) dimensions. Templated on the operand
layouts:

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

### Data loader (`include/data_loader.cuh`, `src/data_loader.cu`)

Loads the raw `uint8` token streams (`data/train.bin`, `data/val.bin`) into FP32 token
ID vectors and parses `data/vocab.txt` (one character per line; read as raw
`(char, '\n')` byte pairs so the newline character — a valid vocabulary entry — is
preserved). Provides:

```
sampleRandomBatch(data, batch, seq, rng)   // uniform random start offset, next-token targets
makeValidationBatches(data, batch, seq)    // deterministic non-overlapping tiles
```

### End-to-end training & generation (`src/train_shakespeare.cu`)

Trains the 2-layer Pre-LN transformer on character-level TinyShakespeare and then
samples text from it:

- **Optimizer**: AdamW (`lr = 1e-3`, `betas = (0.9, 0.999)`, `eps = 1e-8`,
  `weight_decay = 0.1`) with persistent first/second-moment state per parameter.
- **Batching**: `batch_size = 32`, `seq_len = 64`, random next-token batches from
  `train.bin`.
- **Init**: GPT-2 style — weights `~ N(0, 0.02)`, LayerNorm `gamma = 1`, `beta`/biases `0`.
- **Validation**: mean cross-entropy over deterministic tiles of `val.bin`, evaluated
  every `eval_interval` steps; training stops once it drops below `1.6`.
- **Generation**: autoregressive sampling at `temperature = 0.8` from a random seed
  window, using a sliding `seq_len` context and host-side softmax sampling.

`Transformer::forward` reuses its activation/scratch buffers across calls (they are
only reallocated when the batch size changes), so a training step does no per-step
`cudaMalloc`/`cudaFree`.

## v2: Llama-style model on TinyStories

### Modern LLM kernels (`include/llm_kernels.cuh`, `src/llm_kernels.cu`)

- **RMSNorm** — one block per row, shared-memory tree reductions (warp shuffles are
  not reliable on this driver/toolkit combination). Backward writes `d_x` in place
  over `d_y` and reduces `d_gamma` in double precision; its `x` argument must be the
  **pre-norm** input, since `rstd` is recomputed from it.
- **RoPE** — rotates Q and K of `(B, H, T, d_head)` by the absolute position of each
  slot; element `j` pairs with `j + d_head/2`. One launch covers Q and K; the backward
  is the transpose rotation. The cos/sin tables are `(len, d_head/2)` and can be
  extended past the training window for generation (`ensure_rope_tables`).
- **SwiGLU** — `out = silu(gate) * up`; the fused backward writes both `d_gate` and
  `d_up`.
- **Plain softmax** — row-wise, no causal mask; used by the KV-cache decode step,
  whose query row attends to every cached position.
- **Global gradient norm + clip** — L2 norm over the concatenation of all parameter
  gradients, with an in-place clip. The norm, the clip decision and the scale all stay
  on the device (three stream-ordered launches over a caller-owned scratch buffer), so
  a training step never stalls on a `cudaMemcpy`.

### Llama-style model (`include/llm_model.cuh`, `src/llm_model.cu`)

A 6-layer decoder-only transformer, ~30M parameters:

```
d_model = 384, n_heads = 6 (d_head = 64), d_ff = 1024, seq_len = 256, vocab = 50257
RMSNorm (eps 1e-5) + RoPE (base 10000) + SwiGLU, tied embedding / LM head

x -> RMSNorm1 -> attention (QKV, RoPE, causal softmax) -> + x
  -> RMSNorm2 -> SwiGLU FFN -> + x
logits = RMSNorm_final(x) @ wte^T
loss   = mean cross-entropy
```

`forward()` caches every activation (including each block's pre-norm input);
`backward()` mirrors it in reverse and fills all parameter gradients. The tied
embedding receives two contributions (LM head + gather scatter-add). On top of that:

- `adamw_step_all(lr_peak, warmup, total, step, wd)` — linear warmup then cosine
  decay, one `adamw_step` per parameter over persistent moment buffers. The bias
  correction counts updates from 1 (`step + 1`, torch convention).
- `clip_grad_norm(max_norm)` — one call clips every gradient; it returns the
  **pre-clip** global norm.

### BPE data loader (`include/bpe_data_loader.cuh`, `src/bpe_data_loader.cu`)

Reads the TinyStories pipeline outputs: `uint16` token streams (`train.bin` 20M
tokens, `val.bin` 1M) loaded into FP32 IDs, and `vocab_decode.bin` (a
`uint32 vocab_size` header followed by `vocab_size` entries of
`uint16 byte_len` + UTF-8 bytes) into an id → text table, so C++ can decode without a
BPE encoder. Provides `sampleBpeBatch`, `makeBpeValidationBatches` and a host-side
`bpeBatchLoss`.

### KV-cache inference & generation (`llm_model.cuh`)

```
KVCache { max_len, pos, k[l], v[l] }   // per layer (1, n_heads, max_len, d_head)
decode_step(token, cache, logits_out)  // one token at cache.pos, appends K/V
generate_with_kv_cache(prompt, max_new_tokens, cfg, rng)
```

`decode_step` replays the stack for a single token: the attention reads all cached
positions with a plain softmax (no causal mask — everything cached is in the past),
and RoPE is applied at the absolute position via a table offset. Generation samples
with `SamplingConfig { temperature, top_k, top_p, stop_token }`: temperature scaling
(≤ 0 selects greedy), top-k filtering, then top-p (nucleus) filtering, renormalised
and drawn host-side. The KV decode path is verified to reproduce the full forward
pass's logits exactly (`test_v2_phase3_kv`).

### TinyStories training & generation (`src/train_tinystories.cu`)

- **Optimizer**: AdamW (`betas = (0.9, 0.95)`, `eps = 1e-8`, `weight_decay = 0.01`),
  `lr` peak `3e-4` with 500-step linear warmup + cosine decay, gradient clip at 1.0.
- **Batching**: `batch = 16`, `seq_len = 256`, random next-token batches from
  `train.bin`; GPT-2 style init (weights `~ N(0, 0.02)`, RMSNorm gammas `= 1`).
- **Validation**: mean CE over a fixed 64-batch subset of `val.bin` (~262k tokens),
  every 500 steps; training stops once `val_loss < 2.2`.
- **Checkpoints**: raw `.bin` files in `checkpoints/` — a small header (magic,
  version, step, val_loss, model config) followed by every parameter as row-major
  float32 in a fixed order (`wte`, `gamma_final`, then per layer `gamma1, gamma2, wq,
  wk, wv, wo, wgate, wup, wdown`). Saved every 2000 steps, plus `best.bin` when the
  target is reached.
- **Generation**: three stories at `temperature = 0.8`, `top_k = 40`, `top_p = 0.95`,
  each seeded with a random 24-token window of the training text and decoded through
  `vocab_decode.bin`.

On a single RTX 4060 Ti a step takes ~183 ms (batch 16 × seq 256). Batch 32 exceeds
the 16 GB card because of the three `(N, vocab)` buffers (logits, softmax probs,
logit gradients).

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

v2 tests (`scripts/generate_v2_phase2_reference.py` regenerates the goldens):

- `test_v2_phase1` — the modern LLM kernels (GEMM, RMSNorm, RoPE, SwiGLU, global
  gradient clip) against FP32 goldens, 22 cases. Gradients and norms span many orders
  of magnitude, so they are compared scaled by the largest reference magnitude.
- `test_v2_phase2` — the full 6-layer model against a PyTorch reference for one
  mean-cross-entropy step: real TinyStories tokens, forward intermediates per block,
  the loss, and **every parameter gradient** (70 cases, all at `|g|/|ref| = 1.0000`),
  plus gradient clipping and the warmup+cosine schedule.
- `test_v2_phase3_kv` — the KV-cache decode path reproduces the full forward pass:
  feeding a context through `forward()` and again token-by-token through
  `decode_step()` + `KVCache` yields identical logits at every position (max abs diff
  0.0 over 64 positions).

## Requirements

- CMake >= 3.16
- C++17 / CUDA 17 compatible toolchain (GCC + NVIDIA CUDA toolkit; builds for the local
  GPU architecture via `CMAKE_CUDA_ARCHITECTURES native`)
- Python 3 with PyTorch (only to generate reference data and prepare the dataset)

## Data preparation

v1 (TinyShakespeare, character-level):

```bash
python3 scripts/prepare_data.py
```

Downloads TinyShakespeare into `data/input.txt` (if missing), builds the sorted
character vocabulary (`vocab_size = 65`), and writes `data/train.bin` (90%),
`data/val.bin` (10%), and `data/vocab.txt` as raw `uint8` token IDs.

v2 (TinyStories, gpt2 BPE):

```bash
python3 scripts/prepare_tinystories.py
```

Fetches TinyStoriesV2-GPT4 with HTTP range requests (the train split is ~2.2 GB but
only the first ~84 MB of text yields the 20M-token budget; a multi-byte UTF-8
character straddling a chunk boundary is carried into the next request) and encodes
it with tiktoken. Writes `data/train.bin` (20M `uint16` tokens), `data/val.bin` (1M),
and `data/vocab_decode.bin` (id → UTF-8 text table, so C++ decodes without a BPE
encoder). Requires `tiktoken` and `numpy`.

## Generate reference data

```bash
python3 scripts/generate_gemm_reference.py            # GEMM goldens (tests/data/phase1)
python3 scripts/generate_transformer_ops_reference.py # transformer-ops goldens (tests/data/phase2)
python3 scripts/generate_transformer_reference.py     # full-transformer goldens (tests/data/phase3)
python3 scripts/generate_v2_phase2_reference.py       # v2 model-step goldens (tests/data/v2_phase2)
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
./build/test_v2_phase1        # modern LLM kernels (needs tests/data/v2_phase1 goldens)
./build/test_v2_phase2        # v2 model step  (needs tests/data/v2_phase2 goldens)
./build/test_v2_phase3_kv     # KV-cache decode equivalence (self-contained)
```

Each prints a per-case error and exits non-zero on any failure.

### Train & generate

v1 — TinyShakespeare:

```bash
./build/train_shakespeare [max_steps] [eval_interval]
```

Trains on TinyShakespeare (`batch_size=32`, `seq_len=64`, `lr=1e-3`, AdamW), printing
the training-loss EMA and the validation loss every `eval_interval` steps. It stops as
soon as the validation loss drops below `1.6` (or after `max_steps`, default 40000),
then prints a few autoregressive Shakespeare-style samples (`temperature=0.8`). On a
single RTX 4060 Ti it reaches the target in roughly 9k steps (~35 s, ~4 ms/step).

v2 — TinyStories:

```bash
./build/train_tinystories [max_steps] [eval_interval] [log_interval]
```

Trains the 6-layer Llama-style model on BPE-encoded TinyStories (`batch=16`,
`seq_len=256`, AdamW with warmup + cosine, grad clip 1.0), printing the training loss
and the validation loss every `eval_interval` steps. It stops as soon as `val_loss`
drops below `2.2` (or after `max_steps`, default 60000), saves `.bin` checkpoints in
`checkpoints/` along the way (`best.bin` when the target is reached), then generates
three stories with the KV cache (`temperature=0.8`, `top_k=40`, `top_p=0.95`) and
prints them decoded. Exits 0 when the target was reached.

v2 — run a trained model (inference only, no training):

```bash
# random in-distribution prompt from data/train.bin, default checkpoint
./build/run_tinystories [--max-tokens 300] [--temperature 0.8] [--top-k 40] [--top-p 0.95]
                        [--samples 1] [--seed S] [--ckpt checkpoints/best.bin]

# your own text prompt (encodes it with gpt2 BPE via tiktoken)
python3 scripts/run_tinystories.py "Once upon a time" [--temperature 1.0] [--max-tokens 500]
```

`run_tinystories` loads a raw `.bin` checkpoint written by `train_tinystories`
(magic `TCKP`: config header + row-major FP32 weights), rebuilds the model from
the stored config, and generates with the same KV-cache sampling path used at
the end of training. `--temperature <= 0` selects greedy decoding. Without
`--tokens`, the prompt is a random 24-token window of `data/train.bin`; the
Python wrapper exists only to turn text into token IDs (the C++ engine never
needs a BPE encoder for decoding). Any checkpoint works, e.g.
`--ckpt checkpoints/step_12000.bin`.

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
