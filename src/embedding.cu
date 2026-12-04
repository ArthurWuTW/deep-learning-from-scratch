#include "embedding.cuh"

#include <stdexcept>

#include "cuda_utils.cuh"

namespace {

constexpr int kThreads = 256;

__global__ void embedding_forward_kernel(const float* __restrict__ emb, const float* __restrict__ pos,
                                         const float* __restrict__ tok, float* __restrict__ out,
                                         int batch, int seq, int channels) {
    const int total = batch * seq * channels;
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) {
        return;
    }
    const int c = idx % channels;
    const int bt = idx / channels;
    const int t = bt % seq;
    const int v = static_cast<int>(tok[bt]);
    out[idx] = emb[v * channels + c] + pos[t * channels + c];
}

// One thread per (t, c): sums d_out over the batch. Deterministic.
__global__ void embedding_backward_dpos_kernel(const float* __restrict__ d_out,
                                               float* __restrict__ d_pos, int batch, int seq,
                                               int channels) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= seq * channels) {
        return;
    }
    const int c = idx % channels;
    const int t = idx / channels;
    float sum = 0.0f;
    for (int b = 0; b < batch; ++b) {
        sum += d_out[(b * seq + t) * channels + c];
    }
    d_pos[idx] = sum;
}

// One thread per (v, c): sums d_out over all positions whose token is v.
// O(vocab * channels * batch * seq) but fully deterministic.
__global__ void embedding_backward_demb_kernel(const float* __restrict__ tok,
                                              const float* __restrict__ d_out,
                                              float* __restrict__ d_emb, int batch, int seq,
                                              int channels) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= channels) {
        return;
    }
    const int v = blockIdx.y;
    float sum = 0.0f;
    for (int bt = 0; bt < batch * seq; ++bt) {
        if (static_cast<int>(tok[bt]) == v) {
            sum += d_out[bt * channels + c];
        }
    }
    d_emb[v * channels + c] = sum;
}

}  // namespace

void embedding_forward(const float* emb, const float* pos, const float* tok, float* out,
                       int batch, int seq, int vocab, int channels) {
    if (batch <= 0 || seq <= 0 || vocab <= 0 || channels <= 0) {
        throw std::invalid_argument("embedding_forward: dimensions must be positive");
    }
    const int total = batch * seq * channels;
    embedding_forward_kernel<<<(total + kThreads - 1) / kThreads, kThreads>>>(emb, pos, tok, out,
                                                                              batch, seq, channels);
    CUDA_CHECK_LAST_ERROR();
}

void embedding_backward(const float* tok, const float* d_out, float* d_emb, float* d_pos,
                        int batch, int seq, int vocab, int channels) {
    if (batch <= 0 || seq <= 0 || vocab <= 0 || channels <= 0) {
        throw std::invalid_argument("embedding_backward: dimensions must be positive");
    }
    const int pos_elems = seq * channels;
    embedding_backward_dpos_kernel<<<(pos_elems + kThreads - 1) / kThreads, kThreads>>>(
        d_out, d_pos, batch, seq, channels);
    CUDA_CHECK_LAST_ERROR();
    dim3 grid((channels + kThreads - 1) / kThreads, vocab);
    embedding_backward_demb_kernel<<<grid, kThreads>>>(tok, d_out, d_emb, batch, seq, channels);
    CUDA_CHECK_LAST_ERROR();
}
