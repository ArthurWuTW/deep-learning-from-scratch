#pragma once

// Small elementwise / reduction helpers used to assemble the transformer.

// out = a + b (elementwise, n elements).
void add_to(const float* a, const float* b, float* out, int n);

// a = a + b (in-place, n elements).
void add_inplace(float* a, const float* b, int n);

// a = a * s (in-place, n elements).
void scale_inplace(float* a, float s, int n);

// a[row, col] += bias[col] for a (rows, cols) row-major matrix (bias broadcast
// over the row dimension).
void add_bias(float* a, const float* bias, int rows, int cols);

// out[j] = sum_i x[i, j] for a (rows, cols) row-major matrix.
void colsum(const float* x, float* out, int rows, int cols);
