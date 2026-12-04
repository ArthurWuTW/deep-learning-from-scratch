#pragma once

// GELU (exact erf form, matches torch.nn.functional.gelu default):
//   forward:  y = 0.5 * x * (1 + erf(x / sqrt(2)))
//   backward: d_x = d_y * (0.5 * (1 + erf(x / sqrt(2))) + x * exp(-x^2 / 2) / sqrt(2 * pi))

void gelu_forward(const float* x, float* y, int n);
void gelu_backward(const float* x, const float* d_y, float* d_x, int n);
