#include "linear_layer.h"

#include <cmath>
#include <stdexcept>

#include <cuda_runtime.h>

#include "cuda_utils.h"
#include "gemm.h"
#include "transpose.h"

namespace {

constexpr int kTile = 16;
constexpr int kThreads = 256;

// He initialization (for ReLU): W ~ U(-sqrt(1/fan_in), sqrt(1/fan_in)).
// One thread per element, 32-bit LCG seeded per index.
__global__ void he_init_kernel(float* w, int count, float limit) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= count) {
        return;
    }
    unsigned int state = static_cast<unsigned int>(idx) * 2654435761u + 12345u;
    for (int i = 0; i < 4; ++i) {
        state = state * 1664525u + 1013904223u;
    }
    const float u = static_cast<float>(state >> 8) / 16777216.0f;  // top 24 bits -> [0, 1)
    w[idx] = (2.0f * u - 1.0f) * limit;
}

__global__ void zero_kernel(float* data, int count) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < count) {
        data[idx] = 0.0f;
    }
}

// Y = X @ W + b, with the bias added in the epilogue (one fewer global
// read/write than a separate bias-add pass).
__global__ void linear_forward_kernel(const float* x, const float* w, const float* bias, float* y,
                                      int m, int n, int k) {
    __shared__ float tile_x[kTile][kTile];
    __shared__ float tile_w[kTile][kTile];

    const int row = blockIdx.y * kTile + threadIdx.y;
    const int col = blockIdx.x * kTile + threadIdx.x;

    float sum = 0.0f;
    const int num_tiles = (k + kTile - 1) / kTile;
    for (int t = 0; t < num_tiles; ++t) {
        const int x_col = t * kTile + threadIdx.x;
        const int w_row = t * kTile + threadIdx.y;
        tile_x[threadIdx.y][threadIdx.x] = (row < m && x_col < k) ? x[row * k + x_col] : 0.0f;
        tile_w[threadIdx.y][threadIdx.x] = (w_row < k && col < n) ? w[w_row * n + col] : 0.0f;
        __syncthreads();
        for (int i = 0; i < kTile; ++i) {
            sum += tile_x[threadIdx.y][i] * tile_w[i][threadIdx.x];
        }
        __syncthreads();
    }
    if (row < m && col < n) {
        y[row * n + col] = sum + bias[col];
    }
}

// db[col] = sum over the batch (axis 0) of dy[row][col].
// One thread per column, looping over rows: efficient at MNIST scale
// (batch ~ 64, out_features ~ 256).
__global__ void bias_grad_kernel(const float* dy, float* db, int rows, int cols) {
    const int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (col >= cols) {
        return;
    }
    float sum = 0.0f;
    for (int row = 0; row < rows; ++row) {
        sum += dy[row * cols + col];
    }
    db[col] = sum;
}

}  // namespace

LinearLayer::LinearLayer(int in_features, int out_features)
    : m_w(in_features, out_features), m_b(1, out_features) {
    if (in_features <= 0 || out_features <= 0) {
        throw std::invalid_argument("LinearLayer: in_features and out_features must be positive");
    }

    // He initialization: U(-sqrt(1/fan_in), sqrt(1/fan_in)), b = 0.
    const float limit = std::sqrt(1.0f / static_cast<float>(in_features));
    const int w_count = in_features * out_features;
    he_init_kernel<<<(w_count + kThreads - 1) / kThreads, kThreads>>>(m_w.data(), w_count, limit);
    CUDA_CHECK_LAST_ERROR();
    zero_kernel<<<(out_features + kThreads - 1) / kThreads, kThreads>>>(m_b.data(), out_features);
    CUDA_CHECK_LAST_ERROR();
    CUDA_CHECK(cudaDeviceSynchronize());
}

Tensor LinearLayer::forward(const Tensor& x) {
    if (x.cols() != m_w.rows()) {
        throw std::invalid_argument("LinearLayer::forward: x.cols() must equal in_features");
    }
    const int batch = x.rows();
    const int in_features = m_w.rows();
    const int out_features = m_w.cols();

    // Cache the input for backward.
    m_x = Tensor(batch, in_features);
    m_x.copyFrom(x);

    Tensor y(batch, out_features);
    dim3 block(kTile, kTile);
    dim3 grid((out_features + kTile - 1) / kTile, (batch + kTile - 1) / kTile);
    linear_forward_kernel<<<grid, block>>>(x.data(), m_w.data(), m_b.data(), y.data(), batch,
                                           out_features, in_features);
    CUDA_CHECK_LAST_ERROR();
    CUDA_CHECK(cudaDeviceSynchronize());
    return y;
}

Tensor LinearLayer::backward(const Tensor& dy) {
    if (m_x.rows() == 0) {
        throw std::invalid_argument("LinearLayer::backward: call forward() first");
    }
    if (dy.rows() != m_x.rows() || dy.cols() != m_w.cols()) {
        throw std::invalid_argument("LinearLayer::backward: dy must be batch x out_features");
    }
    const int batch = dy.rows();
    const int in_features = m_w.rows();
    const int out_features = m_w.cols();

    // dW = X^T @ dY: (in_features x batch) @ (batch x out_features)
    Tensor x_t(in_features, batch);
    transpose(m_x, x_t);
    m_dw = Tensor(in_features, out_features);
    gemm(x_t, dy, m_dw);

    // dX = dY @ W^T: (batch x out_features) @ (out_features x in_features)
    Tensor w_t(out_features, in_features);
    transpose(m_w, w_t);
    Tensor dx(batch, in_features);
    gemm(dy, w_t, dx);

    // db = sum(dY, axis=0)
    m_db = Tensor(1, out_features);
    bias_grad_kernel<<<(out_features + kThreads - 1) / kThreads, kThreads>>>(dy.data(), m_db.data(),
                                                                             batch, out_features);
    CUDA_CHECK_LAST_ERROR();
    CUDA_CHECK(cudaDeviceSynchronize());
    return dx;
}

void LinearLayer::zeroGrad() {
    if (m_dw.rows() > 0) {
        CUDA_CHECK(cudaMemset(m_dw.data(), 0, sizeof(float) * m_dw.rows() * m_dw.cols()));
    }
    if (m_db.rows() > 0) {
        CUDA_CHECK(cudaMemset(m_db.data(), 0, sizeof(float) * m_db.rows() * m_db.cols()));
    }
}

void LinearLayer::setWeight(const Tensor& w) {
    if (w.rows() != m_w.rows() || w.cols() != m_w.cols()) {
        throw std::invalid_argument("LinearLayer::setWeight: shape mismatch");
    }
    m_w.copyFrom(w);
}

void LinearLayer::setBias(const Tensor& b) {
    if (b.rows() != 1 || b.cols() != m_b.cols()) {
        throw std::invalid_argument("LinearLayer::setBias: bias must be 1 x out_features");
    }
    m_b.copyFrom(b);
}
