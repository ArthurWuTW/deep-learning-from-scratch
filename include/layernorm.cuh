#pragma once

// LayerNorm over the last axis of a (rows, cols) matrix (rows = batch * seq).
//
// Forward:  mean = mean_c(x), var = mean_c((x - mean)^2)  (biased, like PyTorch)
//          y = (x - mean) / sqrt(var + eps) * gamma + beta
//          also outputs per-row mean and rstd = 1 / sqrt(var + eps) for backward.
//
// Backward (from d_y, using the cached mean/rstd and the input x):
//   xhat = (x - mean) * rstd  (normalized input, before the affine)
//   d_x     = rstd * (gamma * d_y - mean(gamma * d_y) - xhat * mean(gamma * d_y * xhat))
//   d_gamma = sum_rows(d_y * xhat)
//   d_beta  = sum_rows(d_y)

void layernorm_forward(const float* x, const float* gamma, const float* beta, float* y,
                       float* mean, float* rstd, int rows, int cols, float eps);

void layernorm_backward(const float* x, const float* d_y, const float* gamma, const float* mean,
                        const float* rstd, float* d_x, float* d_gamma, float* d_beta, int rows,
                        int cols);
