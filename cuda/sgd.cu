#include "sgd.h"

#include <stdexcept>

#include <cuda_runtime.h>

#include "cuda_utils.h"

namespace {

constexpr int kThreads = 256;

// param[idx] -= lr * grad[idx]. One thread per element.
__global__ void sgd_update_kernel(float* param, const float* grad, int count, float lr) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < count) {
        param[idx] -= lr * grad[idx];
    }
}

// vel[idx] = momentum * vel[idx] + grad[idx]; param[idx] -= lr * vel[idx].
__global__ void sgd_momentum_update_kernel(float* param, const float* grad, float* vel, int count,
                                           float lr, float momentum) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < count) {
        vel[idx] = momentum * vel[idx] + grad[idx];
        param[idx] -= lr * vel[idx];
    }
}

}  // namespace

SGD::SGD(float lr, float momentum) : m_lr(lr), m_momentum(momentum) {
    if (lr < 0.0f || momentum < 0.0f || momentum >= 1.0f) {
        throw std::invalid_argument("SGD: require lr >= 0 and 0 <= momentum < 1");
    }
}

void SGD::update(Tensor& param, const Tensor& grad) {
    if (param.rows() != grad.rows() || param.cols() != grad.cols()) {
        throw std::invalid_argument("SGD::update: grad must have the same shape as param");
    }
    const int count = param.rows() * param.cols();
    if (m_momentum > 0.0f) {
        auto it = m_velocity.find(param.data());
        if (it == m_velocity.end()) {
            it = m_velocity.emplace(param.data(), Tensor(param.rows(), param.cols())).first;
            CUDA_CHECK(cudaMemset(it->second.data(), 0, sizeof(float) * count));
        }
        sgd_momentum_update_kernel<<<(count + kThreads - 1) / kThreads, kThreads>>>(
            param.data(), grad.data(), it->second.data(), count, m_lr, m_momentum);
    } else {
        sgd_update_kernel<<<(count + kThreads - 1) / kThreads, kThreads>>>(param.data(), grad.data(),
                                                                          count, m_lr);
    }
    CUDA_CHECK_LAST_ERROR();
    CUDA_CHECK(cudaDeviceSynchronize());
}
