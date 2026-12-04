#include "softmax_cross_entropy.cuh"

#include <stdexcept>

#include "cuda_utils.cuh"

namespace {

constexpr int kThreads = 256;

// Fused softmax + cross-entropy: one block per row.
//  1. row max m (shifts exp() so no overflow)
//  2. sum of exp(z - m)
//  3. P[j] = exp(z[j] - m) / sum
//  4. row loss = -log P[label] = m - z[label] + log(sum), written to
//     loss_partial[row] (reduced to the mean by loss_reduce_kernel).
// s_val is reused for both block reductions; the barrier after reading m
// keeps the max result alive until every thread has consumed it.
__global__ void softmax_cross_entropy_forward_kernel(const float* z, const float* y, float* p,
                                                     float* loss_partial, int cols) {
    const int row = blockIdx.x;
    const float* z_row = z + static_cast<std::size_t>(row) * cols;
    float* p_row = p + static_cast<std::size_t>(row) * cols;

    __shared__ float s_val[kThreads];

    float local_max = -INFINITY;
    for (int j = threadIdx.x; j < cols; j += blockDim.x) {
        local_max = fmaxf(local_max, z_row[j]);
    }
    s_val[threadIdx.x] = local_max;
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) {
            s_val[threadIdx.x] = fmaxf(s_val[threadIdx.x], s_val[threadIdx.x + s]);
        }
        __syncthreads();
    }
    const float m = s_val[0];
    __syncthreads();

    float local_sum = 0.0f;
    for (int j = threadIdx.x; j < cols; j += blockDim.x) {
        local_sum += expf(z_row[j] - m);
    }
    s_val[threadIdx.x] = local_sum;
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) {
            s_val[threadIdx.x] += s_val[threadIdx.x + s];
        }
        __syncthreads();
    }
    const float sum = s_val[0];

    for (int j = threadIdx.x; j < cols; j += blockDim.x) {
        p_row[j] = expf(z_row[j] - m) / sum;
    }

    if (threadIdx.x == 0) {
        const int label = static_cast<int>(y[row]);
        const float row_loss = m - z_row[label] + logf(sum);
        loss_partial[row] = row_loss;
    }
}

// loss = (1 / batch) * sum_i loss_partial[i]. One block; each thread sums a
// fixed strided subset, then a shared-memory tree reduction. Deterministic
// (unlike atomicAdd) and scales once after the full-precision sum.
__global__ void loss_reduce_kernel(const float* loss_partial, float* loss, int batch,
                                   float inv_batch) {
    __shared__ float s_val[kThreads];
    float local = 0.0f;
    for (int i = threadIdx.x; i < batch; i += blockDim.x) {
        local += loss_partial[i];
    }
    s_val[threadIdx.x] = local;
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) {
            s_val[threadIdx.x] += s_val[threadIdx.x + s];
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        *loss = s_val[0] * inv_batch;
    }
}

// dZ[i, j] = (1 / B) * (P[i, j] - I[j == y_i]). One thread per element.
__global__ void softmax_cross_entropy_backward_kernel(const float* p, const float* y, float* dz,
                                                      int rows, int cols, float inv_batch) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= rows * cols) {
        return;
    }
    const int row = idx / cols;
    const int col = idx % cols;
    const int label = static_cast<int>(y[row]);
    dz[idx] = (p[idx] - (col == label ? 1.0f : 0.0f)) * inv_batch;
}

}  // namespace

void softmax_cross_entropy_forward(const float* z, const float* y, float* p, float* loss,
                                   int batch, int classes) {
    if (batch <= 0 || classes <= 0) {
        throw std::invalid_argument("softmax_cross_entropy_forward: batch and classes must be "
                                    "positive");
    }
    float* loss_partial;
    CUDA_CHECK(cudaMalloc(&loss_partial, batch * sizeof(float)));
    softmax_cross_entropy_forward_kernel<<<batch, kThreads>>>(z, y, p, loss_partial, classes);
    CUDA_CHECK_LAST_ERROR();
    loss_reduce_kernel<<<1, kThreads>>>(loss_partial, loss, batch, 1.0f / static_cast<float>(batch));
    CUDA_CHECK_LAST_ERROR();
    CUDA_CHECK(cudaFree(loss_partial));
}

void softmax_cross_entropy_backward(const float* p, const float* y, float* d_z, int batch,
                                    int classes) {
    if (batch <= 0 || classes <= 0) {
        throw std::invalid_argument("softmax_cross_entropy_backward: batch and classes must be "
                                    "positive");
    }
    const int count = batch * classes;
    softmax_cross_entropy_backward_kernel<<<(count + kThreads - 1) / kThreads, kThreads>>>(
        p, y, d_z, batch, classes, 1.0f / static_cast<float>(batch));
    CUDA_CHECK_LAST_ERROR();
}
