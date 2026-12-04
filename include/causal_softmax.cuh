#pragma once

// Causal (masked) softmax over the last axis of a (rows, cols) matrix, where
// rows = batch * heads and cols = seq. Position i may only attend to j <= i;
// entries with j > i are masked to -inf before the softmax, so probs[i, j] = 0
// for j > i.
//
// Forward:  probs = softmax(scores with j > i set to -inf), per row.
// Backward: d_scores = probs * (d_probs - sum_j(d_probs * probs))
//           (masked entries are exactly 0 in probs, so their gradient is 0).

void causal_softmax_forward(const float* scores, float* probs, int rows, int cols);
void causal_softmax_backward(const float* probs, const float* d_probs, float* d_scores, int rows,
                             int cols);
