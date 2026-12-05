#pragma once

#include <cuda_runtime.h>

// Modern-LLM CUDA kernels: RMSNorm, RoPE, SwiGLU and global gradient clipping.
//
// All tensors are row-major FP32 on the device. Forward kernels that can be
// done in place are done in place (RMSNorm, RoPE); the backward kernels
// mirror them and write their gradients into caller-supplied buffers.

// ---------------------------------------------------------------- RMSNorm --
// RowNorm = sqrt(mean(x^2) + eps),  out[i, j] = x[i, j] / RowNorm * gamma[j]
// One warp per row; a whole row lives in registers so no second global read
// of x is needed.
//
//   rows      : number of rows
//   dim       : row length (gamma / output length)
//   x         : (rows, dim) input           out : (rows, dim) normalised
//   gamma     : (dim,)      scale           eps : variance epsilon
void rmsnorm_forward(const float* x, const float* gamma, float* out, int rows, int dim,
                     float eps);

// Backward of rmsnorm_forward.
//   d_y     : (rows, dim) upstream gradient, overwritten in place with d_x
//   d_gamma : (dim,)      zero-filled output, accumulated over rows
void rmsnorm_backward(const float* x, const float* gamma, float* d_y, float* d_gamma,
                      int rows, int dim, float eps);

// ------------------------------------------------------------------- RoPE --
// Rotates Q and K of shape (batch, heads, seq_len, d_head) by the absolute
// position of each sequence slot. cos/sin are (seq_len, d_head / 2).
//
//   out[j] = x[j] * cos - x[j + d/2] * sin
//   out[j + d/2] = x[j + d/2] * cos + x[j] * sin      for j < d/2
//
// Both q and k are rotated in place. batch/heads/seq_len/d_head are the
// tensor extents; the (batch, heads) pair is folded into the row index.
void rope_forward(float* q, float* k, const float* cos_table, const float* sin_table,
                  int batch, int heads, int seq_len, int d_head);

// Backward of rope_forward: d_q and d_k are accumulated (+=) into the
// caller-supplied gradient buffers. RoPE is an orthogonal transform, so the
// backward rotation is the transpose of the forward one.
void rope_backward(float* d_q, float* d_k, const float* cos_table, const float* sin_table,
                   int batch, int heads, int seq_len, int d_head);

// ---------------------------------------------------------------- SwiGLU --
// out = silu(gate) * up = gate / (1 + exp(-gate)) * up
void swiglu_forward(const float* gate, const float* up, float* out, int64_t count);

// --------------------------------------------------------------- softmax --
// Plain row-wise softmax over the last dimension: out[r, j] =
// exp(x[r, j] - max_r) / sum_j exp(x[r, j] - max_r). No causal mask; used by
// the KV-cache decode step, whose query row attends to every cached position.
// One block per row; the row is staged in dynamic shared memory (cols floats).
void softmax_forward(const float* x, float* out, int rows, int cols);

// Fused backward: d_gate and d_up are both written (not accumulated).
void swiglu_backward(const float* gate, const float* up, const float* d_out, float* d_gate,
                     float* d_up, int64_t count);

// ------------------------------------------------- global gradient clip --
// One host-side description of every gradient tensor to be clipped. Pointers
// must live in device memory for the duration of the call.
struct GradTensorList {
    const float** pointers;  // device array of num_tensors gradient pointers
    const int64_t* sizes;    // device array of num_tensors element counts
    int num_tensors;
};

// Device scratch required by global_grad_norm_and_clip, in floats. The buffer
// holds the per-block partial sums of squares followed by the norm and the clip
// scale:
//   [0 .. kGradClipNormBlocks - 1]  partial sum of squares, one per block
//   [kGradClipNormBlocks]           global L2 norm
//   [kGradClipNormBlocks + 1]       clip scale (1.0 when no clipping is needed)
// Allocate kGradClipScratchFloats floats and reuse the same buffer across
// training steps to avoid a per-step allocation.
constexpr int kGradClipNormBlocks = 128;
constexpr int kGradClipScratchFloats = kGradClipNormBlocks + 2;

// L2 norm of the concatenation of all listed gradient tensors. The result
// (a single float) is written to *out_norm. Deterministic: partial sums are
// reduced in a fixed order, so repeated calls give bit-identical results.
void global_grad_norm(const GradTensorList& grads, float* out_norm);

// Computes the global L2 norm and, when it exceeds max_norm, scales every
// listed gradient tensor in place by max_norm / norm.
//
// The norm, the clip decision and the scale factor all stay on the device: no
// kernel here reads a value back to the host, so the whole operation is
// stream-ordered and never stalls the training loop on a cudaMemcpy. The
// pre-clip norm is returned by value, which synchronises once on the caller's
// side -- do that only when you actually need the number on the host.
//
// grads.scratch must point at device memory holding at least
// kGradClipScratchFloats floats; the caller owns it and may reuse it across
// steps to avoid per-step allocations.
void global_grad_norm_and_clip(GradTensorList& grads, float max_norm,
                               float* scratch, float* out_norm);