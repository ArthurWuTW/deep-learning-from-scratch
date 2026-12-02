#include "gemm.h"

#include <stdexcept>

#include <cuda_runtime.h>

#include "cuda_utils.h"

namespace {

constexpr int kTile = 16;

__global__ void gemm_tiled_kernel(const float* a, const float* b, float* c, int m, int n, int k) {
    __shared__ float tile_a[kTile][kTile];
    __shared__ float tile_b[kTile][kTile];

    const int row = blockIdx.y * kTile + threadIdx.y;
    const int col = blockIdx.x * kTile + threadIdx.x;

    float sum = 0.0f;
    const int num_tiles = (k + kTile - 1) / kTile;
    for (int t = 0; t < num_tiles; ++t) {
        const int a_col = t * kTile + threadIdx.x;
        const int b_row = t * kTile + threadIdx.y;
        tile_a[threadIdx.y][threadIdx.x] = (row < m && a_col < k) ? a[row * k + a_col] : 0.0f;
        tile_b[threadIdx.y][threadIdx.x] = (b_row < k && col < n) ? b[b_row * n + col] : 0.0f;
        __syncthreads();
        for (int i = 0; i < kTile; ++i) {
            sum += tile_a[threadIdx.y][i] * tile_b[i][threadIdx.x];
        }
        __syncthreads();
    }
    if (row < m && col < n) {
        c[row * n + col] = sum;
    }
}

}  // namespace

void gemm(const Tensor& a, const Tensor& b, Tensor& c) {
    const int m = a.rows();
    const int k = a.cols();
    const int n = b.cols();
    if (b.rows() != k) {
        throw std::invalid_argument("gemm: a.cols() must equal b.rows()");
    }
    if (c.rows() != m || c.cols() != n) {
        throw std::invalid_argument("gemm: c must be M x N");
    }

    dim3 block(kTile, kTile);
    dim3 grid((n + kTile - 1) / kTile, (m + kTile - 1) / kTile);
    gemm_tiled_kernel<<<grid, block>>>(a.data(), b.data(), c.data(), m, n, k);
    CUDA_CHECK_LAST_ERROR();
    CUDA_CHECK(cudaDeviceSynchronize());
}
