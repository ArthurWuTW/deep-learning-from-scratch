#pragma once

#include "tensor.h"

// Element-wise ReLU activation: A = max(0, Z).
// Z, A: rows x cols (row-major FP32, device memory).
// forward() caches Z; backward() uses the Z > 0 mask directly.
class ReLU {
public:
    // A = max(0, Z). Caches Z for backward.
    Tensor forward(const Tensor& z);

    // Given dA (rows x cols), computes dZ = (Z > 0) ? dA : 0.
    Tensor backward(const Tensor& da);

private:
    Tensor m_z;  // cached input (rows x cols)
};
