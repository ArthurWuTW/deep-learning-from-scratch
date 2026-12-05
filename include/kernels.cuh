#pragma once

#include <cuda_runtime.h>

// High-throughput tiled + register-blocked GEMM kernels.
//
// Computes C = A * B where C is M x N:
//   TransA = false: A is M x K row-major,  A(i, k) = a[i * K + k]
//   TransA = true:  A is K x M row-major,  A(i, k) = a[k * M + i]
//   TransB = false: B is K x N row-major,  B(k, j) = b[k * N + j]
//   TransB = true:  B is N x K row-major,  B(k, j) = b[j * K + k]
//
// One thread block computes a BM x BN tile of C. Shared memory holds a
// BM x BK slab of A and a BK x BN slab of B; each thread keeps a TM x TN
// register micro-tile of C, so every shared-memory load feeds TM * TN
// multiply-adds instead of one.
//
// Out-of-bounds loads are zero-padded in shared memory and out-of-bounds
// stores are skipped, so odd (non-tile-aligned) dimensions stay correct.

constexpr int GEMM_BM = 64;   // C rows per block
constexpr int GEMM_BN = 64;   // C cols per block
constexpr int GEMM_BK = 16;   // K depth per shared-memory step
constexpr int GEMM_TM = 4;    // C rows per thread
constexpr int GEMM_TN = 4;    // C cols per thread

constexpr int GEMM_BLOCK_THREADS = (GEMM_BM / GEMM_TM) * (GEMM_BN / GEMM_TN);  // 256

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