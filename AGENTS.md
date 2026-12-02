# Project Conventions: tiny-cuda-dl

## 1. Core Principles (KISS & YAGNI)
- Build a minimal, educational Deep Learning engine in pure C++17 and CUDA (FP32).
- **STRICT PROHIBITION**: Do NOT use cuBLAS, cuDNN, Thrust, or Eigen for matrix math or neural network ops. Write raw CUDA kernels.
- Implement only what is requested in the current stage. Do not pre-build future layers, autograd graphs, or complex abstractions.

## 2. Memory & Indexing Rules
- **Layout**: All 2D matrices strictly use **Row-Major** layout (`index = row * num_cols + col`).
- **RAII**: `Tensor` manages device memory (`cudaMalloc` / `cudaFree`) via RAII, disable copy constructor/assignment (allow move semantics) to prevent double-free.
- **Error Handling**: Wrap every CUDA runtime call and kernel launch with `CUDA_CHECK(...)` and `CUDA_CHECK_LAST_ERROR()`.

## 3. Verification Standard (Golden Oracle)
- Every CUDA kernel must be verified against a PyTorch FP32 reference exported as raw little-endian binary (`.bin`) files.
- Acceptance threshold: `max_abs_error < 1e-5f` across both tile-aligned and non-tile-aligned (odd) dimensions.