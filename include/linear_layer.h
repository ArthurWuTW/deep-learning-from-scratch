#pragma once

#include "tensor.h"

// Fully-connected layer: Y = X * W + b.
// X: batch x in_features, W: in_features x out_features, b: 1 x out_features,
// Y: batch x out_features (all row-major FP32, device memory).
// W uses He initialization (uniform, for ReLU); b is zero-initialized.
class LinearLayer {
public:
    LinearLayer(int in_features, int out_features);

    // Y = X @ W + b (bias fused into the GEMM epilogue).
    // Also caches X for backward.
    Tensor forward(const Tensor& x);

    // Given dY (batch x out_features), computes:
    //   dX = dY @ W^T          (batch x in_features)  -> returned
    //   dW = X^T @ dY          (in_features x out_features) -> weightGrad()
    //   db = sum(dY, axis=0)   (1 x out_features)     -> biasGrad()
    Tensor backward(const Tensor& dy);

    // Zeros the cached weight/bias gradients (call after the optimizer step).
    void zeroGrad();

    void setWeight(const Tensor& w);
    void setBias(const Tensor& b);

    Tensor& weight() { return m_w; }
    Tensor& bias() { return m_b; }
    const Tensor& weight() const { return m_w; }
    const Tensor& bias() const { return m_b; }
    const Tensor& weightGrad() const { return m_dw; }
    const Tensor& biasGrad() const { return m_db; }

    int inFeatures() const { return m_w.rows(); }
    int outFeatures() const { return m_w.cols(); }

private:
    Tensor m_w;  // in_features x out_features
    Tensor m_b;  // 1 x out_features
    Tensor m_x;  // cached input (batch x in_features)
    Tensor m_dw;  // in_features x out_features
    Tensor m_db;  // 1 x out_features
};
