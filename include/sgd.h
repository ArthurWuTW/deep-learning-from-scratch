#pragma once

#include <unordered_map>

#include "tensor.h"

// Stochastic gradient descent.
//   plain:     param -= lr * grad
//   momentum:  v = momentum * v + grad;  param -= lr * v
// (matches torch.optim.SGD with momentum, no Nesterov).
// Velocity buffers are allocated lazily per parameter and kept between
// update() calls, keyed by the parameter's device pointer.
class SGD {
public:
    explicit SGD(float lr, float momentum = 0.0f);

    // Applies one update step to param in place.
    void update(Tensor& param, const Tensor& grad);

    float learningRate() const { return m_lr; }
    float momentum() const { return m_momentum; }

private:
    float m_lr;
    float m_momentum;
    std::unordered_map<const float*, Tensor> m_velocity;
};
