#pragma once

#include "tensor.h"

// Computes out = in^T on the GPU.
// in: rows x cols, out: cols x rows (all row-major FP32).
void transpose(const Tensor& in, Tensor& out);
