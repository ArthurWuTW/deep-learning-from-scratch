#pragma once

#include <cuda_runtime.h>

// Shared-memory tiled GEMM kernels.
//
// Computes C = A * B where C is M x N:
//   TransA = false: A is M x K row-major,  A(i, k) = a[i * K + k]
//   TransA = true:  A is K x M row-major,  A(i, k) = a[k * M + i]
//   TransB = false: B is K x N row-major,  B(k, j) = b[k * N + j]
//   TransB = true:  B is N x K row-major,  B(k, j) = b[j * K + k]
//
// Out-of-bounds tiles (odd, non-tile-aligned dimensions) are zero-padded in
// shared memory, so no element of C is ever corrupted by garbage reads.

constexpr int TILE_SIZE = 16;

template <bool TransA, bool TransB>
__global__ void gemm_kernel(const float* __restrict__ a, const float* __restrict__ b,
                            float* __restrict__ c, int m, int n, int k);

// Batched version: C[b] = A[b] * B[b] for b in [0, batch).
// blockIdx.z is the batch index; each batch plane is addressed through the
// given element strides (contiguous layouts use stride = plane size).
template <bool TransA, bool TransB>
__global__ void batched_gemm_kernel(const float* __restrict__ a, const float* __restrict__ b,
                                    float* __restrict__ c, int batch, int m, int n, int k,
                                    long long stride_a, long long stride_b, long long stride_c);

// Host-side launchers (implemented in src/gemm.cu).
void gemm(const float* a, const float* b, float* c, int m, int n, int k,
          bool trans_a, bool trans_b);

void batched_gemm(const float* a, const float* b, float* c, int batch, int m, int n, int k,
                  long long stride_a, long long stride_b, long long stride_c,
                  bool trans_a, bool trans_b);
