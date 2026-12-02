#pragma once

#include "tensor.h"

// Fused softmax + cross-entropy loss, one block per sample (row).
// Z: batch x classes, Y: batch x 1 (integer class indices stored as FP32),
// P: batch x classes, loss: 1 x 1 (all row-major FP32, device memory).
//
// Forward (single kernel):
//   m_i  = max_j Z[i, j]                    (shift for numerical stability)
//   P[i, j] = exp(Z[i, j] - m_i) / sum_k exp(Z[i, k] - m_i)
//   loss  = (1 / B) * sum_i (m_i - Z[i, y_i] + log sum_k exp(Z[i, k] - m_i))
//           = (1 / B) * sum_i -log P[i, y_i]
// P is cached for backward.
//
// Backward:
//   dZ[i, j] = (1 / B) * (P[i, j] - I[j == y_i])
class SoftmaxCrossEntropy {
public:
    // Computes P and the mean loss; returns P.
    Tensor forward(const Tensor& z, const Tensor& y);

    // dZ = (1 / B) * (P - onehot(y)); requires forward() first.
    Tensor backward();

    const Tensor& loss() const { return m_loss; }

private:
    Tensor m_p;     // cached softmax probabilities (batch x classes)
    Tensor m_y;     // cached labels (batch x 1)
    Tensor m_loss;  // 1 x 1
};
