#pragma once

// Fused softmax + cross-entropy loss (mean reduction).
//
// Forward:  P = softmax(z) per row; loss = (1 / batch) * sum_i -log P[i, y_i].
//           The row max is subtracted before exp() so it cannot overflow.
// Backward: d_z = (1 / batch) * (P - onehot(y)).

void softmax_cross_entropy_forward(const float* z, const float* y, float* p, float* loss,
                                   int batch, int classes);

void softmax_cross_entropy_backward(const float* p, const float* y, float* d_z, int batch,
                                    int classes);
