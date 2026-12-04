#include "kernels.cuh"

#include <stdexcept>

#include "cuda_utils.cuh"

namespace {

// One block computes a TILE_SIZE x TILE_SIZE tile of C. Each thread
// accumulates one output element over the K dimension, reading TILE_SIZE x
// TILE_SIZE tiles of A and B through shared memory. Out-of-bounds loads are
// zero-padded so odd (non-tile-aligned) dimensions are handled correctly.
template <bool TransA, bool TransB>
__device__ void gemm_tiled_body(const float* __restrict__ a, const float* __restrict__ b,
                                float* __restrict__ c, int m, int n, int k) {
    __shared__ float tile_a[TILE_SIZE][TILE_SIZE];
    __shared__ float tile_b[TILE_SIZE][TILE_SIZE];

    const int row = blockIdx.y * TILE_SIZE + threadIdx.y;
    const int col = blockIdx.x * TILE_SIZE + threadIdx.x;

    float sum = 0.0f;
    const int num_tiles = (k + TILE_SIZE - 1) / TILE_SIZE;
    for (int t = 0; t < num_tiles; ++t) {
        const int k_a = t * TILE_SIZE + threadIdx.x;  // K index of the A tile element
        const int k_b = t * TILE_SIZE + threadIdx.y;  // K index of the B tile element
        if (TransA) {
            // A stored K x M: A(row, k_a) = a[k_a * m + row]
            tile_a[threadIdx.y][threadIdx.x] = (row < m && k_a < k) ? a[k_a * m + row] : 0.0f;
        } else {
            // A stored M x K: A(row, k_a) = a[row * k + k_a]
            tile_a[threadIdx.y][threadIdx.x] = (row < m && k_a < k) ? a[row * k + k_a] : 0.0f;
        }
        if (TransB) {
            // B stored N x K: B(k_b, col) = b[col * k + k_b]
            tile_b[threadIdx.y][threadIdx.x] = (k_b < k && col < n) ? b[col * k + k_b] : 0.0f;
        } else {
            // B stored K x N: B(k_b, col) = b[k_b * n + col]
            tile_b[threadIdx.y][threadIdx.x] = (k_b < k && col < n) ? b[k_b * n + col] : 0.0f;
        }
        __syncthreads();
#pragma unroll
        for (int i = 0; i < TILE_SIZE; ++i) {
            sum += tile_a[threadIdx.y][i] * tile_b[i][threadIdx.x];
        }
        __syncthreads();
    }
    if (row < m && col < n) {
        c[row * n + col] = sum;
    }
}

template <bool TransA, bool TransB>
__global__ void gemm_kernel(const float* __restrict__ a, const float* __restrict__ b,
                            float* __restrict__ c, int m, int n, int k) {
    gemm_tiled_body<TransA, TransB>(a, b, c, m, n, k);
}

template <bool TransA, bool TransB>
__global__ void batched_gemm_kernel(const float* __restrict__ a, const float* __restrict__ b,
                                    float* __restrict__ c, int batch, int m, int n, int k,
                                    long long stride_a, long long stride_b, long long stride_c) {
    const int b_idx = blockIdx.z;
    gemm_tiled_body<TransA, TransB>(a + b_idx * stride_a, b + b_idx * stride_b,
                                    c + b_idx * stride_c, m, n, k);
}

template <bool TransA, bool TransB>
void launchGemm(const float* a, const float* b, float* c, int m, int n, int k) {
    dim3 block(TILE_SIZE, TILE_SIZE);
    dim3 grid((n + TILE_SIZE - 1) / TILE_SIZE, (m + TILE_SIZE - 1) / TILE_SIZE);
    gemm_kernel<TransA, TransB><<<grid, block>>>(a, b, c, m, n, k);
    CUDA_CHECK_LAST_ERROR();
}

template <bool TransA, bool TransB>
void launchBatchedGemm(const float* a, const float* b, float* c, int batch, int m, int n, int k,
                       long long stride_a, long long stride_b, long long stride_c) {
    dim3 block(TILE_SIZE, TILE_SIZE);
    dim3 grid((n + TILE_SIZE - 1) / TILE_SIZE, (m + TILE_SIZE - 1) / TILE_SIZE, batch);
    batched_gemm_kernel<TransA, TransB><<<grid, block>>>(a, b, c, batch, m, n, k,
                                                         stride_a, stride_b, stride_c);
    CUDA_CHECK_LAST_ERROR();
}

}  // namespace

void gemm(const float* a, const float* b, float* c, int m, int n, int k,
          bool trans_a, bool trans_b) {
    if (m <= 0 || n <= 0 || k <= 0) {
        throw std::invalid_argument("gemm: m, n, k must be positive");
    }
    if (trans_a) {
        if (trans_b) {
            launchGemm<true, true>(a, b, c, m, n, k);
        } else {
            launchGemm<true, false>(a, b, c, m, n, k);
        }
    } else {
        if (trans_b) {
            launchGemm<false, true>(a, b, c, m, n, k);
        } else {
            launchGemm<false, false>(a, b, c, m, n, k);
        }
    }
}

void batched_gemm(const float* a, const float* b, float* c, int batch, int m, int n, int k,
                  long long stride_a, long long stride_b, long long stride_c,
                  bool trans_a, bool trans_b) {
    if (batch <= 0 || m <= 0 || n <= 0 || k <= 0) {
        throw std::invalid_argument("batched_gemm: batch, m, n, k must be positive");
    }
    if (trans_a) {
        if (trans_b) {
            launchBatchedGemm<true, true>(a, b, c, batch, m, n, k, stride_a, stride_b, stride_c);
        } else {
            launchBatchedGemm<true, false>(a, b, c, batch, m, n, k, stride_a, stride_b,
                                           stride_c);
        }
    } else {
        if (trans_b) {
            launchBatchedGemm<false, true>(a, b, c, batch, m, n, k, stride_a, stride_b,
                                           stride_c);
        } else {
            launchBatchedGemm<false, false>(a, b, c, batch, m, n, k, stride_a, stride_b,
                                            stride_c);
        }
    }
}
