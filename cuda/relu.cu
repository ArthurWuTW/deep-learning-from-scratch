#include "relu.h"

#include <stdexcept>

#include <cuda_runtime.h>

#include "cuda_utils.h"

namespace {

constexpr int kThreads = 256;

// A = max(0, Z). One thread per element.
__global__ void relu_forward_kernel(const float* z, float* a, int count) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < count) {
        a[idx] = fmaxf(z[idx], 0.0f);
    }
}

// dZ = (Z > 0) ? dA : 0. One thread per element; the mask is derived from
// the cached input Z, so no separate mask buffer is needed.
__global__ void relu_backward_kernel(const float* z, const float* da, float* dz, int count) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < count) {
        dz[idx] = (z[idx] > 0.0f) ? da[idx] : 0.0f;
    }
}

}  // namespace

Tensor ReLU::forward(const Tensor& z) {
    const int rows = z.rows();
    const int cols = z.cols();
    if (rows <= 0 || cols <= 0) {
        throw std::invalid_argument("ReLU::forward: z must be non-empty");
    }

    // Cache the input for backward.
    m_z = Tensor(rows, cols);
    m_z.copyFrom(z);

    Tensor a(rows, cols);
    const int count = rows * cols;
    relu_forward_kernel<<<(count + kThreads - 1) / kThreads, kThreads>>>(z.data(), a.data(), count);
    CUDA_CHECK_LAST_ERROR();
    CUDA_CHECK(cudaDeviceSynchronize());
    return a;
}

Tensor ReLU::backward(const Tensor& da) {
    if (m_z.rows() == 0) {
        throw std::invalid_argument("ReLU::backward: call forward() first");
    }
    if (da.rows() != m_z.rows() || da.cols() != m_z.cols()) {
        throw std::invalid_argument("ReLU::backward: da must have the same shape as z");
    }
    const int rows = m_z.rows();
    const int cols = m_z.cols();

    Tensor dz(rows, cols);
    const int count = rows * cols;
    relu_backward_kernel<<<(count + kThreads - 1) / kThreads, kThreads>>>(m_z.data(), da.data(),
                                                                          dz.data(), count);
    CUDA_CHECK_LAST_ERROR();
    CUDA_CHECK(cudaDeviceSynchronize());
    return dz;
}
