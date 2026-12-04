#include "layernorm.cuh"

#include <stdexcept>

#include "cuda_utils.cuh"

namespace {

constexpr int kThreads = 256;

// One block per row. The row is staged in dynamic shared memory; two
// shared-memory tree reductions compute sum and sum-of-squares.
__global__ void layernorm_forward_kernel(const float* __restrict__ x, const float* __restrict__ gamma,
                                         const float* __restrict__ beta, float* __restrict__ y,
                                         float* __restrict__ mean_out, float* __restrict__ rstd_out,
                                         int cols, float eps) {
    extern __shared__ float s_x[];
    const int row = blockIdx.x;
    const float* x_row = x + static_cast<std::size_t>(row) * cols;
    for (int i = threadIdx.x; i < cols; i += blockDim.x) {
        s_x[i] = x_row[i];
    }
    __syncthreads();

    float sum = 0.0f;
    float sumsq = 0.0f;
    for (int i = threadIdx.x; i < cols; i += blockDim.x) {
        sum += s_x[i];
        sumsq += s_x[i] * s_x[i];
    }

    __shared__ float s_red[2 * kThreads];
    float* s_sum = s_red;
    float* s_sumsq = s_red + kThreads;
    s_sum[threadIdx.x] = sum;
    s_sumsq[threadIdx.x] = sumsq;
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) {
            s_sum[threadIdx.x] += s_sum[threadIdx.x + s];
            s_sumsq[threadIdx.x] += s_sumsq[threadIdx.x + s];
        }
        __syncthreads();
    }
    const float mean = s_sum[0] / static_cast<float>(cols);
    const float var = s_sumsq[0] / static_cast<float>(cols) - mean * mean;
    const float rstd = rsqrtf(var + eps);
    if (threadIdx.x == 0) {
        mean_out[row] = mean;
        rstd_out[row] = rstd;
    }
    float* y_row = y + static_cast<std::size_t>(row) * cols;
    for (int i = threadIdx.x; i < cols; i += blockDim.x) {
        y_row[i] = (s_x[i] - mean) * rstd * gamma[i] + beta[i];
    }
}

// One block per row. With xhat = (x - mean) * rstd (normalized input, before
// the affine), the exact gradient is
//   d_x = rstd * (gamma * d_y - mean(gamma * d_y) - xhat * mean(gamma * d_y * xhat)).
__global__ void layernorm_backward_kernel(const float* __restrict__ x, const float* __restrict__ d_y,
                                          const float* __restrict__ gamma,
                                          const float* __restrict__ mean,
                                          const float* __restrict__ rstd, float* __restrict__ d_x,
                                          int cols) {
    extern __shared__ float s_dy[];
    const int row = blockIdx.x;
    const float* x_row = x + static_cast<std::size_t>(row) * cols;
    const float* dy_row = d_y + static_cast<std::size_t>(row) * cols;
    for (int i = threadIdx.x; i < cols; i += blockDim.x) {
        s_dy[i] = dy_row[i];
    }
    __syncthreads();

    const float mu = mean[row];
    const float r = rstd[row];
    float sum_dyg = 0.0f;
    float sum_dyghat = 0.0f;
    for (int i = threadIdx.x; i < cols; i += blockDim.x) {
        const float xhat = (x_row[i] - mu) * r;
        sum_dyg += gamma[i] * s_dy[i];
        sum_dyghat += gamma[i] * s_dy[i] * xhat;
    }

    __shared__ float s_red[2 * kThreads];
    float* s_sum = s_red;
    float* s_sumsq = s_red + kThreads;
    s_sum[threadIdx.x] = sum_dyg;
    s_sumsq[threadIdx.x] = sum_dyghat;
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) {
            s_sum[threadIdx.x] += s_sum[threadIdx.x + s];
            s_sumsq[threadIdx.x] += s_sumsq[threadIdx.x + s];
        }
        __syncthreads();
    }
    const float mean_dyg = s_sum[0] / static_cast<float>(cols);
    const float mean_dyghat = s_sumsq[0] / static_cast<float>(cols);
    float* dx_row = d_x + static_cast<std::size_t>(row) * cols;
    for (int i = threadIdx.x; i < cols; i += blockDim.x) {
        const float xhat = (x_row[i] - mu) * r;
        dx_row[i] = r * (gamma[i] * s_dy[i] - mean_dyg - xhat * mean_dyghat);
    }
}

// d_gamma[j] = sum_i d_y[i, j] * xhat[i, j]; d_beta[j] = sum_i d_y[i, j].
// One thread per column; deterministic.
__global__ void layernorm_gamma_beta_kernel(const float* __restrict__ x,
                                           const float* __restrict__ d_y,
                                           const float* __restrict__ mean,
                                           const float* __restrict__ rstd,
                                           float* __restrict__ d_gamma, float* __restrict__ d_beta,
                                           int rows, int cols) {
    const int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= cols) {
        return;
    }
    float dg = 0.0f;
    float db = 0.0f;
    for (int i = 0; i < rows; ++i) {
        const float xhat = (x[static_cast<std::size_t>(i) * cols + j] - mean[i]) * rstd[i];
        dg += d_y[static_cast<std::size_t>(i) * cols + j] * xhat;
        db += d_y[static_cast<std::size_t>(i) * cols + j];
    }
    d_gamma[j] = dg;
    d_beta[j] = db;
}

}  // namespace

void layernorm_forward(const float* x, const float* gamma, const float* beta, float* y,
                       float* mean, float* rstd, int rows, int cols, float eps) {
    if (rows <= 0 || cols <= 0) {
        throw std::invalid_argument("layernorm_forward: rows and cols must be positive");
    }
    const int shared_bytes = cols * sizeof(float);
    layernorm_forward_kernel<<<rows, kThreads, shared_bytes>>>(x, gamma, beta, y, mean, rstd, cols,
                                                               eps);
    CUDA_CHECK_LAST_ERROR();
}

void layernorm_backward(const float* x, const float* d_y, const float* gamma, const float* mean,
                        const float* rstd, float* d_x, float* d_gamma, float* d_beta, int rows,
                        int cols) {
    if (rows <= 0 || cols <= 0) {
        throw std::invalid_argument("layernorm_backward: rows and cols must be positive");
    }
    const int shared_bytes = cols * sizeof(float);
    layernorm_backward_kernel<<<rows, kThreads, shared_bytes>>>(x, d_y, gamma, mean, rstd, d_x,
                                                                cols);
    CUDA_CHECK_LAST_ERROR();
    layernorm_gamma_beta_kernel<<<(cols + kThreads - 1) / kThreads, kThreads>>>(x, d_y, mean, rstd,
                                                                               d_gamma, d_beta, rows,
                                                                               cols);
    CUDA_CHECK_LAST_ERROR();
}
