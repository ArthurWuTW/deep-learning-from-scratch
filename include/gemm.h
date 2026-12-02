#pragma once

#include "tensor.h"

// Computes c = a * b on the GPU.
// a: M x K, b: K x N, c: M x N (all row-major FP32).
void gemm(const Tensor& a, const Tensor& b, Tensor& c);
