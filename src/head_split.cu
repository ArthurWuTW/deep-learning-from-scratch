#include "head_split.cuh"

#include <stdexcept>

#include "cuda_utils.cuh"

namespace {

constexpr int kThreads = 256;

__global__ void head_split_kernel(const float* __restrict__ in, float* __restrict__ out, int batch,
                                  int seq, int heads, int head_dim) {
    const int total = batch * seq * heads * head_dim;
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) {
        return;
    }
    const int d = idx % head_dim;
    const int t = (idx / head_dim) % seq;
    const int bh = idx / (head_dim * seq);
    const int h = bh % heads;
    const int b = bh / heads;
    out[idx] = in[((static_cast<std::size_t>(b) * seq + t) * heads + h) * head_dim + d];
}

__global__ void head_merge_kernel(const float* __restrict__ in, float* __restrict__ out, int batch,
                                  int seq, int heads, int head_dim) {
    const int total = batch * seq * heads * head_dim;
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) {
        return;
    }
    const int c = idx % (heads * head_dim);
    const int bt = idx / (heads * head_dim);
    const int h = c / head_dim;
    const int d = c % head_dim;
    const int b = bt / seq;
    const int t = bt % seq;
    out[idx] = in[((static_cast<std::size_t>(b) * heads + h) * seq + t) * head_dim + d];
}

}  // namespace

void head_split(const float* in, float* out, int batch, int seq, int heads, int head_dim) {
    if (batch <= 0 || seq <= 0 || heads <= 0 || head_dim <= 0) {
        throw std::invalid_argument("head_split: dimensions must be positive");
    }
    const int total = batch * seq * heads * head_dim;
    head_split_kernel<<<(total + kThreads - 1) / kThreads, kThreads>>>(in, out, batch, seq, heads,
                                                                       head_dim);
    CUDA_CHECK_LAST_ERROR();
}

void head_merge(const float* in, float* out, int batch, int seq, int heads, int head_dim) {
    if (batch <= 0 || seq <= 0 || heads <= 0 || head_dim <= 0) {
        throw std::invalid_argument("head_merge: dimensions must be positive");
    }
    const int total = batch * seq * heads * head_dim;
    head_merge_kernel<<<(total + kThreads - 1) / kThreads, kThreads>>>(in, out, batch, seq, heads,
                                                                       head_dim);
    CUDA_CHECK_LAST_ERROR();
}
