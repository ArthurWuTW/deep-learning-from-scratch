#include "causal_softmax.cuh"

#include <stdexcept>

#include "cuda_utils.cuh"

namespace {

constexpr int kThreads = 256;

// One block per row. The row is staged in dynamic shared memory with the
// causal mask applied (j > i -> -inf), then a max shift keeps exp() in range.
__global__ void causal_softmax_forward_kernel(const float* __restrict__ scores,
                                              float* __restrict__ probs, int cols) {
    extern __shared__ float s_s[];
    const int row = blockIdx.x;
    const int pos = row % cols;  // position within the sequence (mask boundary)
    const float* s_row = scores + static_cast<std::size_t>(row) * cols;
    for (int j = threadIdx.x; j < cols; j += blockDim.x) {
        s_s[j] = (j <= pos) ? s_row[j] : -INFINITY;
    }
    __syncthreads();

    float local_max = -INFINITY;
    for (int j = threadIdx.x; j < cols; j += blockDim.x) {
        local_max = fmaxf(local_max, s_s[j]);
    }
    __shared__ float s_red[kThreads];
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
        s_s[j] = expf(s_s[j] - m);
        local_sum += s_s[j];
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
    float* p_row = probs + static_cast<std::size_t>(row) * cols;
    for (int j = threadIdx.x; j < cols; j += blockDim.x) {
        p_row[j] = s_s[j] * inv_sum;
    }
}

// One block per row. Softmax backward: d_scores[j] = probs[j] * (d_probs[j] -
// sum_k(d_probs[k] * probs[k])). Masked entries have probs = 0, so their
// gradient is 0.
__global__ void causal_softmax_backward_kernel(const float* __restrict__ probs,
                                               const float* __restrict__ d_probs,
                                               float* __restrict__ d_scores, int cols) {
    extern __shared__ float s_dp[];
    const int row = blockIdx.x;
    const float* p_row = probs + static_cast<std::size_t>(row) * cols;
    const float* dp_row = d_probs + static_cast<std::size_t>(row) * cols;
    for (int j = threadIdx.x; j < cols; j += blockDim.x) {
        s_dp[j] = dp_row[j];
    }
    __syncthreads();

    float sum_dpp = 0.0f;
    for (int j = threadIdx.x; j < cols; j += blockDim.x) {
        sum_dpp += s_dp[j] * p_row[j];
    }
    __shared__ float s_red[kThreads];
    s_red[threadIdx.x] = sum_dpp;
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) {
            s_red[threadIdx.x] += s_red[threadIdx.x + s];
        }
        __syncthreads();
    }
    const float total_dpp = s_red[0];
    float* ds_row = d_scores + static_cast<std::size_t>(row) * cols;
    for (int j = threadIdx.x; j < cols; j += blockDim.x) {
        ds_row[j] = p_row[j] * (s_dp[j] - total_dpp);
    }
}

}  // namespace

void causal_softmax_forward(const float* scores, float* probs, int rows, int cols) {
    if (rows <= 0 || cols <= 0) {
        throw std::invalid_argument("causal_softmax_forward: rows and cols must be positive");
    }
    const int shared_bytes = cols * sizeof(float);
    causal_softmax_forward_kernel<<<rows, kThreads, shared_bytes>>>(scores, probs, cols);
    CUDA_CHECK_LAST_ERROR();
}

void causal_softmax_backward(const float* probs, const float* d_probs, float* d_scores, int rows,
                             int cols) {
    if (rows <= 0 || cols <= 0) {
        throw std::invalid_argument("causal_softmax_backward: rows and cols must be positive");
    }
    const int shared_bytes = cols * sizeof(float);
    causal_softmax_backward_kernel<<<rows, kThreads, shared_bytes>>>(probs, d_probs, d_scores, cols);
    CUDA_CHECK_LAST_ERROR();
}
