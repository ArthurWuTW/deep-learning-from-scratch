#include "llm_kernels.cuh"

#include <cmath>
#include <cstdint>
#include <stdexcept>

#include "cuda_utils.cuh"

namespace {

constexpr int kBlockSize = 256;   // threads per block
constexpr int kNormBlocks = kGradClipNormBlocks;  // blocks in the grad-norm reduction

// Block-wide sum reduction through a caller-supplied shared-memory buffer.
// Every thread contributes `value`; the returned value is the total on every
// thread. The buffer must be declared by the calling kernel, so a kernel that
// reduces twice can give each reduction its own scratch space.
//
// A shared-memory tree is used instead of __shfl_*_sync: warp shuffles are not
// reliable across every driver/toolkit combination this engine is built
// against, while a shared-memory reduction is portable and bit-reproducible.
__device__ float blockReduceSum(float value, float* partials) {
    partials[threadIdx.x] = value;
    __syncthreads();

    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride) {
            partials[threadIdx.x] += partials[threadIdx.x + stride];
        }
        __syncthreads();
    }
    return partials[0];
}

// ------------------------------------------------------------------ RMSNorm --
//
// One block per row. Threads stride over the row, the block reduces the sum of
// squares, and the normalised values (or d_x) are written in a second pass.
// Forward and backward share the body; the backward pass additionally reduces
// sum(dy * gamma * x) and stashes both row scalars for the d_gamma kernel.
template <bool Backward>
__global__ void rmsnorm_kernel(const float* __restrict__ x, const float* __restrict__ gamma,
                               const float* __restrict__ d_y, float* __restrict__ out,
                               float* __restrict__ row_stats, int rows, int dim, float eps) {
    __shared__ float scratch_a[kBlockSize];
    __shared__ float scratch_b[kBlockSize];

    const int row = blockIdx.x;
    if (row >= rows) {
        return;
    }

    const long long row_base = static_cast<long long>(row) * dim;
    const float inv_dim = 1.0f / static_cast<float>(dim);

    // ---- pass 1: sum of squares (plus sum(dy * gamma * x) when backward) ----
    float sum_sq = 0.0f;
    float dot = 0.0f;
    for (int j = threadIdx.x; j < dim; j += blockDim.x) {
        const float xv = x[row_base + j];
        sum_sq += xv * xv;
        if (Backward) {
            dot += d_y[row_base + j] * gamma[j] * xv;
        }
    }

    const float total_sq = blockReduceSum(sum_sq, scratch_a);
    const float rms_inv = rsqrtf(total_sq * inv_dim + eps);

    if (Backward) {
        const float total_dot = blockReduceSum(dot, scratch_b);
        __syncthreads();
        if (threadIdx.x == 0) {
            row_stats[2 * row] = rms_inv;
            row_stats[2 * row + 1] = total_dot;
        }
        __syncthreads();
    }

    // ---- pass 2: emit the normalised values (forward) or d_x (backward) ----
    for (int j = threadIdx.x; j < dim; j += blockDim.x) {
        if (!Backward) {
            out[row_base + j] = x[row_base + j] * rms_inv * gamma[j];
        } else {
            // With c = sum_k(dy_k * gamma_k * x_k) over the row:
            //   d_x_j = gamma_j * rms_inv * dy_j  -  x_j * rms_inv^3 * c / dim
            //
            // The correction term carries rms_inv^3 but no gamma: gamma enters
            // only through c. (Verified against torch.autograd.)
            const float row_c = row_stats[2 * row + 1];
            out[row_base + j] =
                d_y[row_base + j] * gamma[j] * rms_inv
                - x[row_base + j] * rms_inv * rms_inv * rms_inv * row_c * inv_dim;
        }
    }
}

// d_gamma[c] = sum_r  d_y[r, c] * x[r, c] * rms_inv[r].
//
// The upstream gradient is read from `d_y_orig`, a copy of the caller's buffer
// taken before rmsnorm_backward overwrites it in place with d_x. One block per
// column chunk, rows visited in a fixed order: no atomics, bit-reproducible.
//
// The running sum is kept in double. A float accumulator over thousands of rows
// drifts by ~4e-4 absolute on values of order 60, which is well past the 1e-5
// acceptance threshold even though the per-term arithmetic is exact.
__global__ void rmsnorm_gamma_kernel(const float* __restrict__ x,
                                     const float* __restrict__ d_y_orig,
                                     const float* __restrict__ row_stats,
                                     float* __restrict__ d_gamma, int rows, int dim) {
    const int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (col >= dim) {
        return;
    }

    double acc = 0.0;
    for (int row = 0; row < rows; ++row) {
        const long long base = static_cast<long long>(row) * dim;
        const float rms_inv = row_stats[2 * row];
        // gamma does not appear: it factors out of the sum, and the normalised
        // value n = x * rms_inv carries no gamma. Verified against torch.autograd.
        acc += static_cast<double>(d_y_orig[base + col]) *
               static_cast<double>(x[base + col]) * static_cast<double>(rms_inv);
    }
    d_gamma[col] = static_cast<float>(acc);
}

// --------------------------------------------------------------------- RoPE --
//
// cos_table / sin_table are (seq_len, d_head / 2). Element j of a head pairs
// with element j + d_head / 2:
//     out[j]       =  x[j] * c - x[j + d/2] * s
//     out[j + d/2] =  x[j + d/2] * c + x[j] * s
// One launch covers both Q and K: the first half of the index range rotates Q,
// the second half rotates K.
__global__ void rope_kernel(float* __restrict__ q, float* __restrict__ k,
                            const float* __restrict__ cos_table,
                            const float* __restrict__ sin_table, int batch, int heads,
                            int seq_len, int d_head, bool backward) {
    const int half = d_head / 2;
    const int64_t per_tensor =
        static_cast<int64_t>(batch) * heads * seq_len * half;  // (b, h, t, j) tuples
    const int64_t total = per_tensor * 2;

    for (int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; idx < total;
         idx += static_cast<int64_t>(gridDim.x) * blockDim.x) {
        float* target = (idx < per_tensor) ? q : k;
        const int64_t local = (idx < per_tensor) ? idx : idx - per_tensor;

        const int j = static_cast<int>(local % half);
        const int64_t rest = local / half;
        const int t = static_cast<int>(rest % seq_len);
        const int64_t row = rest / seq_len;  // b * heads + h

        const float c = cos_table[static_cast<int64_t>(t) * half + j];
        const float s = sin_table[static_cast<int64_t>(t) * half + j];

        const int64_t base = row * seq_len * d_head + static_cast<int64_t>(t) * d_head;
        const float x1 = target[base + j];
        const float x2 = target[base + j + half];
        if (!backward) {
            target[base + j] = x1 * c - x2 * s;
            target[base + j + half] = x2 * c + x1 * s;
        } else {
            // Adjoint of the forward rotation. The 2x2 block acting on
            // (x1, x2) is [[c, -s], [s, c]], whose transpose is [[c, s], [-s, c]]:
            //   d_x1 =  g1 * c + g2 * s
            //   d_x2 = -g1 * s + g2 * c
            target[base + j] = x1 * c + x2 * s;
            target[base + j + half] = x2 * c - x1 * s;
        }
        (void)0;
    }
}

// ------------------------------------------------------------------ SwiGLU --
//
// out = silu(gate) * up. The backward pass computes d_gate and d_up together
// because both need silu(gate) and sigmoid(gate).
__global__ void swiglu_forward_kernel(const float* __restrict__ gate,
                                      const float* __restrict__ up, float* __restrict__ out,
                                      int64_t count) {
    for (int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; idx < count;
         idx += static_cast<int64_t>(gridDim.x) * blockDim.x) {
        const float g = gate[idx];
        const float sigmoid_g = 1.0f / (1.0f + expf(-g));
        out[idx] = (g * sigmoid_g) * up[idx];
    }
}

__global__ void swiglu_backward_kernel(const float* __restrict__ gate,
                                       const float* __restrict__ up,
                                       const float* __restrict__ d_out, float* __restrict__ d_gate,
                                       float* __restrict__ d_up, int64_t count) {
    for (int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; idx < count;
         idx += static_cast<int64_t>(gridDim.x) * blockDim.x) {
        const float g = gate[idx];
        const float u = up[idx];
        const float do_v = d_out[idx];
        const float sigmoid_g = 1.0f / (1.0f + expf(-g));
        const float silu_g = g * sigmoid_g;
        // d silu(g) / d g = sigmoid(g) * (1 + g * (1 - sigmoid(g)))
        const float dsilu = sigmoid_g * (1.0f + g * (1.0f - sigmoid_g));
        d_up[idx] = do_v * silu_g;
        d_gate[idx] = do_v * u * dsilu;
    }
}

// ------------------------------------------------- global gradient clipping --
//
// Every block strides over the whole concatenated gradient space and writes one
// partial sum-of-squares. The block count is fixed, so the second kernel always
// reduces the same values in the same order and the norm is bit-reproducible.
__global__ void grad_norm_partial_kernel(const float* const* __restrict__ pointers,
                                         const int64_t* __restrict__ sizes, int num_tensors,
                                         float* __restrict__ partials) {
    float sumsq = 0.0f;
    for (int t = 0; t < num_tensors; ++t) {
        const float* ptr = pointers[t];
        const int64_t count = sizes[t];
        for (int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
             idx < count; idx += static_cast<int64_t>(gridDim.x) * blockDim.x) {
            const float v = ptr[idx];
            sumsq += v * v;
        }
    }
    __shared__ float scratch[kBlockSize];
    partials[blockIdx.x] = blockReduceSum(sumsq, scratch);
}

__global__ void grad_norm_reduce_kernel(const float* __restrict__ partials, int num_partials,
                                        float* __restrict__ out_norm) {
    __shared__ float scratch[kBlockSize];
    float sumsq = 0.0f;
    for (int idx = threadIdx.x; idx < num_partials; idx += blockDim.x) {
        sumsq += partials[idx];
    }
    const float total = blockReduceSum(sumsq, scratch);
    if (threadIdx.x == 0) {
        *out_norm = sqrtf(total);
    }
}

__global__ void grad_scale_kernel(const float* const* __restrict__ pointers,
                                  const int64_t* __restrict__ sizes, int num_tensors,
                                  const float* __restrict__ scale) {
    const float factor = *scale;
    if (factor == 1.0f) {
        return;  // nothing to clip
    }
    for (int t = 0; t < num_tensors; ++t) {
        float* ptr = const_cast<float*>(pointers[t]);
        const int64_t count = sizes[t];
        for (int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
             idx < count; idx += static_cast<int64_t>(gridDim.x) * blockDim.x) {
            ptr[idx] *= factor;
        }
    }
}

// Turns the reduced sum of squares into (norm, scale) entirely on the device.
// Running in a single block keeps the decision reproducible: the same partial
// sums always reduce in the same order, so the same inputs give the same clip.
__global__ void grad_clip_decide_kernel(const float* __restrict__ partials, int num_partials,
                                        float max_norm, float* __restrict__ out_norm,
                                        float* __restrict__ out_scale) {
    __shared__ float shared_sumsq[kBlockSize];

    float sumsq = 0.0f;
    for (int idx = threadIdx.x; idx < num_partials; idx += blockDim.x) {
        sumsq += partials[idx];
    }
    const float total = blockReduceSum(sumsq, shared_sumsq);

    if (threadIdx.x == 0) {
        const float norm = sqrtf(total);
        *out_norm = norm;
        // 1.0 means "no clipping"; grad_scale_kernel returns early on it.
        *out_scale = (norm > max_norm && norm > 0.0f) ? max_norm / norm : 1.0f;
    }
}

int blocksFor(int64_t total_elements) {
    const int64_t needed = (total_elements + kBlockSize - 1) / kBlockSize;
    const int64_t capped = needed < 4096 ? needed : 4096;
    return static_cast<int>(capped < 1 ? 1 : capped);
}

}  // namespace

void rmsnorm_forward(const float* x, const float* gamma, float* out, int rows, int dim, float eps) {
    if (rows <= 0 || dim <= 0) {
        throw std::invalid_argument("rmsnorm_forward: rows and dim must be positive");
    }
    rmsnorm_kernel<false><<<rows, kBlockSize>>>(x, gamma, nullptr, out, nullptr, rows, dim, eps);
    CUDA_CHECK_LAST_ERROR();
}

void rmsnorm_backward(const float* x, const float* gamma, float* d_y, float* d_gamma, int rows,
                      int dim, float eps) {
    if (rows <= 0 || dim <= 0) {
        throw std::invalid_argument("rmsnorm_backward: rows and dim must be positive");
    }

    float* row_stats = nullptr;
    CUDA_CHECK(cudaMalloc(&row_stats, sizeof(float) * 2 * static_cast<std::size_t>(rows)));

    // The d_gamma kernel needs the upstream gradient, but d_x is written in
    // place over d_y, so keep a copy of d_y first.
    const std::size_t grad_bytes = sizeof(float) * static_cast<std::size_t>(rows) * dim;
    float* d_y_orig = nullptr;
    CUDA_CHECK(cudaMalloc(&d_y_orig, grad_bytes));
    CUDA_CHECK(cudaMemcpy(d_y_orig, d_y, grad_bytes, cudaMemcpyDeviceToDevice));

    rmsnorm_kernel<true><<<rows, kBlockSize>>>(x, gamma, d_y, d_y, row_stats, rows, dim, eps);
    CUDA_CHECK_LAST_ERROR();

    // d_gamma: one block covers blockDim.x columns, every row visited in order.
    const int col_blocks = (dim + kBlockSize - 1) / kBlockSize;
    rmsnorm_gamma_kernel<<<col_blocks, kBlockSize>>>(x, d_y_orig, row_stats, d_gamma, rows, dim);
    CUDA_CHECK_LAST_ERROR();

    CUDA_CHECK(cudaFree(d_y_orig));
    CUDA_CHECK(cudaFree(row_stats));
}

void rope_forward(float* q, float* k, const float* cos_table, const float* sin_table, int batch,
                  int heads, int seq_len, int d_head) {
    if (batch <= 0 || heads <= 0 || seq_len <= 0 || d_head <= 0 || (d_head % 2) != 0) {
        throw std::invalid_argument("rope_forward: invalid shape (d_head must be even)");
    }
    const int64_t per_tensor = static_cast<int64_t>(batch) * heads * seq_len * (d_head / 2);
    rope_kernel<<<blocksFor(per_tensor * 2), kBlockSize>>>(q, k, cos_table, sin_table, batch,
                                                           heads, seq_len, d_head, false);
    CUDA_CHECK_LAST_ERROR();
}

void rope_backward(float* d_q, float* d_k, const float* cos_table, const float* sin_table,
                   int batch, int heads, int seq_len, int d_head) {
    if (batch <= 0 || heads <= 0 || seq_len <= 0 || d_head <= 0 || (d_head % 2) != 0) {
        throw std::invalid_argument("rope_backward: invalid shape (d_head must be even)");
    }
    const int64_t per_tensor = static_cast<int64_t>(batch) * heads * seq_len * (d_head / 2);
    rope_kernel<<<blocksFor(per_tensor * 2), kBlockSize>>>(d_q, d_k, cos_table, sin_table, batch,
                                                           heads, seq_len, d_head, true);
    CUDA_CHECK_LAST_ERROR();
}

void swiglu_forward(const float* gate, const float* up, float* out, int64_t count) {
    if (count <= 0) {
        throw std::invalid_argument("swiglu_forward: count must be positive");
    }
    swiglu_forward_kernel<<<blocksFor(count), kBlockSize>>>(gate, up, out, count);
    CUDA_CHECK_LAST_ERROR();
}

// ---------------------------------------------------------------- softmax --
//
// One block per row. The row is staged in dynamic shared memory (cols
// floats), reduced with the same shared-memory tree as everywhere else in
// this file, and normalized in place. The max shift keeps exp() in range.
__global__ void softmax_kernel(const float* __restrict__ x, float* __restrict__ out, int cols) {
    extern __shared__ float s_x[];
    __shared__ float s_red[kBlockSize];
    const int row = blockIdx.x;
    const float* x_row = x + static_cast<int64_t>(row) * cols;

    float local_max = -INFINITY;
    for (int j = threadIdx.x; j < cols; j += blockDim.x) {
        const float v = x_row[j];
        s_x[j] = v;
        local_max = fmaxf(local_max, v);
    }
    s_red[threadIdx.x] = local_max;
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) {
            s_red[threadIdx.x] = fmaxf(s_red[threadIdx.x], s_red[threadIdx.x + s]);
        }
        __syncthreads();
    }
    const float m = s_red[0];

    float local_sum = 0.0f;
    for (int j = threadIdx.x; j < cols; j += blockDim.x) {
        const float e = expf(s_x[j] - m);
        s_x[j] = e;
        local_sum += e;
    }
    s_red[threadIdx.x] = local_sum;
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) {
            s_red[threadIdx.x] += s_red[threadIdx.x + s];
        }
        __syncthreads();
    }
    const float inv_sum = 1.0f / s_red[0];
    float* out_row = out + static_cast<int64_t>(row) * cols;
    for (int j = threadIdx.x; j < cols; j += blockDim.x) {
        out_row[j] = s_x[j] * inv_sum;
    }
}

void softmax_forward(const float* x, float* out, int rows, int cols) {
    if (rows <= 0 || cols <= 0) {
        throw std::invalid_argument("softmax_forward: rows and cols must be positive");
    }
    softmax_kernel<<<rows, kBlockSize, cols * sizeof(float)>>>(x, out, cols);
    CUDA_CHECK_LAST_ERROR();
}

void swiglu_backward(const float* gate, const float* up, const float* d_out, float* d_gate,
                     float* d_up, int64_t count) {
    if (count <= 0) {
        throw std::invalid_argument("swiglu_backward: count must be positive");
    }
    swiglu_backward_kernel<<<blocksFor(count), kBlockSize>>>(gate, up, d_out, d_gate, d_up, count);
    CUDA_CHECK_LAST_ERROR();
}

void global_grad_norm(const GradTensorList& grads, float* out_norm) {
    if (grads.num_tensors <= 0) {
        throw std::invalid_argument("global_grad_norm: at least one tensor is required");
    }
    float* partials = nullptr;
    CUDA_CHECK(cudaMalloc(&partials, sizeof(float) * kNormBlocks));
    grad_norm_partial_kernel<<<kNormBlocks, kBlockSize>>>(grads.pointers, grads.sizes,
                                                          grads.num_tensors, partials);
    CUDA_CHECK_LAST_ERROR();
    grad_norm_reduce_kernel<<<1, kBlockSize>>>(partials, kNormBlocks, out_norm);
    CUDA_CHECK_LAST_ERROR();
    CUDA_CHECK(cudaFree(partials));
}

void global_grad_norm_and_clip(GradTensorList& grads, float max_norm, float* scratch,
                               float* out_norm) {
    if (grads.num_tensors <= 0) {
        throw std::invalid_argument("global_grad_norm_and_clip: at least one tensor is required");
    }
    if (scratch == nullptr) {
        throw std::invalid_argument("global_grad_norm_and_clip: scratch must not be null");
    }

    // Three stream-ordered launches, no host round-trip and no per-step
    // allocation. `scratch` is laid out as [partials | norm | scale]: the
    // partial-sum kernel fills the first kNormBlocks floats, the decide kernel
    // reads them and writes the norm and scale, and the scaling kernel reads
    // the scale.
    float* partials = scratch;
    float* d_norm = scratch + kNormBlocks;
    float* d_scale = scratch + kNormBlocks + 1;

    grad_norm_partial_kernel<<<kNormBlocks, kBlockSize>>>(grads.pointers, grads.sizes,
                                                          grads.num_tensors, partials);
    CUDA_CHECK_LAST_ERROR();

    grad_clip_decide_kernel<<<1, kBlockSize>>>(partials, kNormBlocks, max_norm, d_norm, d_scale);
    CUDA_CHECK_LAST_ERROR();

    // The scaling kernel reads the scale from device memory, so it never needs
    // the norm on the host; it exits immediately when the factor is 1.0.
    grad_scale_kernel<<<kNormBlocks, kBlockSize>>>(grads.pointers, grads.sizes, grads.num_tensors,
                                                   d_scale);
    CUDA_CHECK_LAST_ERROR();

    // out_norm is optional; publish it only if the caller asked for it.
    if (out_norm != nullptr) {
        CUDA_CHECK(cudaMemcpy(out_norm, d_norm, sizeof(float), cudaMemcpyDeviceToDevice));
    }
}