#include "gelu.cuh"

#include <stdexcept>

#include "cuda_utils.cuh"

namespace {

constexpr int kThreads = 256;
constexpr float kInvSqrt2 = 0.70710678118654752f;
constexpr float kInvSqrt2Pi = 0.3989422804014327f;

__global__ void gelu_forward_kernel(const float* __restrict__ x, float* __restrict__ y, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        y[i] = 0.5f * x[i] * (1.0f + erff(x[i] * kInvSqrt2));
    }
}

__global__ void gelu_backward_kernel(const float* __restrict__ x, const float* __restrict__ d_y,
                                     float* __restrict__ d_x, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        const float v = x[i];
        const float cdf = 0.5f * (1.0f + erff(v * kInvSqrt2));
        const float pdf = expf(-0.5f * v * v) * kInvSqrt2Pi;
        d_x[i] = d_y[i] * (cdf + v * pdf);
    }
}

}  // namespace

void gelu_forward(const float* x, float* y, int n) {
    if (n <= 0) {
        throw std::invalid_argument("gelu_forward: n must be positive");
    }
    gelu_forward_kernel<<<(n + kThreads - 1) / kThreads, kThreads>>>(x, y, n);
    CUDA_CHECK_LAST_ERROR();
}

void gelu_backward(const float* x, const float* d_y, float* d_x, int n) {
    if (n <= 0) {
        throw std::invalid_argument("gelu_backward: n must be positive");
    }
    gelu_backward_kernel<<<(n + kThreads - 1) / kThreads, kThreads>>>(x, d_y, d_x, n);
    CUDA_CHECK_LAST_ERROR();
}
