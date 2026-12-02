#include "transpose.h"

#include <stdexcept>

#include <cuda_runtime.h>

#include "cuda_utils.h"

namespace {

__global__ void transpose_kernel(const float* in, float* out, int rows, int cols) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= rows * cols) {
        return;
    }
    const int row = idx / cols;
    const int col = idx % cols;
    out[col * rows + row] = in[idx];
}

}  // namespace

void transpose(const Tensor& in, Tensor& out) {
    const int rows = in.rows();
    const int cols = in.cols();
    if (out.rows() != cols || out.cols() != rows) {
        throw std::invalid_argument("transpose: out must be cols x rows");
    }

    const int count = rows * cols;
    const int threads = 256;
    transpose_kernel<<<(count + threads - 1) / threads, threads>>>(in.data(), out.data(), rows, cols);
    CUDA_CHECK_LAST_ERROR();
    CUDA_CHECK(cudaDeviceSynchronize());
}
