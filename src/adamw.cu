#include "adamw.cuh"

#include <stdexcept>

#include "cuda_utils.cuh"

namespace {

constexpr int kThreads = 256;

__global__ void adamw_step_kernel(float* __restrict__ p, const float* __restrict__ g,
                                  float* __restrict__ m, float* __restrict__ v, int n, float lr,
                                  float beta1, float beta2, float eps, float weight_decay,
                                  long long step) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) {
        return;
    }
    const float grad = g[i];
    m[i] = beta1 * m[i] + (1.0f - beta1) * grad;
    v[i] = beta2 * v[i] + (1.0f - beta2) * grad * grad;

    const float bc1 = 1.0f - powf(beta1, static_cast<float>(step));
    const float bc2 = 1.0f - powf(beta2, static_cast<float>(step));
    const float step_size = lr / bc1;

    if (weight_decay != 0.0f) {
        p[i] *= 1.0f - weight_decay * lr;
    }
    const float denom = sqrtf(v[i]) / sqrtf(bc2) + eps;
    p[i] -= step_size * m[i] / denom;
}

}  // namespace

void adamw_step(float* p, const float* g, float* m, float* v, int n, float lr, float beta1,
                float beta2, float eps, float weight_decay, long long step) {
    if (n <= 0) {
        throw std::invalid_argument("adamw_step: n must be positive");
    }
    adamw_step_kernel<<<(n + kThreads - 1) / kThreads, kThreads>>>(p, g, m, v, n, lr, beta1, beta2,
                                                                   eps, weight_decay, step);
    CUDA_CHECK_LAST_ERROR();
}
