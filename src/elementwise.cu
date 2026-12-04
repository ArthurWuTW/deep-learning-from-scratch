#include "elementwise.cuh"

#include <stdexcept>

#include "cuda_utils.cuh"

namespace {

constexpr int kThreads = 256;

__global__ void add_to_kernel(const float* __restrict__ a, const float* __restrict__ b,
                              float* __restrict__ out, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        out[i] = a[i] + b[i];
    }
}

__global__ void add_inplace_kernel(float* __restrict__ a, const float* __restrict__ b, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        a[i] += b[i];
    }
}

__global__ void scale_inplace_kernel(float* __restrict__ a, float s, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        a[i] *= s;
    }
}

// a[row, col] += bias[col]; the bias is broadcast over the row dimension.
__global__ void add_bias_kernel(float* __restrict__ a, const float* __restrict__ bias, int rows,
                                int cols) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < rows * cols) {
        a[i] += bias[i % cols];
    }
}

// One thread per column; sums down the rows. Deterministic.
__global__ void colsum_kernel(const float* __restrict__ x, float* __restrict__ out, int rows,
                              int cols) {
    const int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= cols) {
        return;
    }
    float sum = 0.0f;
    for (int i = 0; i < rows; ++i) {
        sum += x[static_cast<std::size_t>(i) * cols + j];
    }
    out[j] = sum;
}

}  // namespace

void add_to(const float* a, const float* b, float* out, int n) {
    if (n <= 0) {
        return;
    }
    add_to_kernel<<<(n + kThreads - 1) / kThreads, kThreads>>>(a, b, out, n);
    CUDA_CHECK_LAST_ERROR();
}

void add_inplace(float* a, const float* b, int n) {
    if (n <= 0) {
        return;
    }
    add_inplace_kernel<<<(n + kThreads - 1) / kThreads, kThreads>>>(a, b, n);
    CUDA_CHECK_LAST_ERROR();
}

void scale_inplace(float* a, float s, int n) {
    if (n <= 0) {
        return;
    }
    scale_inplace_kernel<<<(n + kThreads - 1) / kThreads, kThreads>>>(a, s, n);
    CUDA_CHECK_LAST_ERROR();
}

void add_bias(float* a, const float* bias, int rows, int cols) {
    if (rows <= 0 || cols <= 0) {
        throw std::invalid_argument("add_bias: rows and cols must be positive");
    }
    const int n = rows * cols;
    add_bias_kernel<<<(n + kThreads - 1) / kThreads, kThreads>>>(a, bias, rows, cols);
    CUDA_CHECK_LAST_ERROR();
}

void colsum(const float* x, float* out, int rows, int cols) {
    if (rows <= 0 || cols <= 0) {
        throw std::invalid_argument("colsum: rows and cols must be positive");
    }
    colsum_kernel<<<(cols + kThreads - 1) / kThreads, kThreads>>>(x, out, rows, cols);
    CUDA_CHECK_LAST_ERROR();
}
