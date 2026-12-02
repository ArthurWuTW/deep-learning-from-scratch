#include <cstdio>
#include <vector>

#include "cuda/cuda_kernel.h"

__global__ void add_kernel(const float* a, const float* b, float* c, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        c[i] = a[i] + b[i];
    }
}

bool run_cuda_kernel_test() {
    const int n = 1024;
    std::vector<float> h_a(n), h_b(n), h_c(n, 0.0f);
    for (int i = 0; i < n; ++i) {
        h_a[i] = static_cast<float>(i);
        h_b[i] = static_cast<float>(i) * 2.0f;
    }

    float *d_a = nullptr, *d_b = nullptr, *d_c = nullptr;
    cudaError_t err = cudaMalloc(&d_a, n * sizeof(float));
    err = cudaMalloc(&d_b, n * sizeof(float));
    err = cudaMalloc(&d_c, n * sizeof(float));
    if (err != cudaSuccess) {
        std::printf("cudaMalloc failed: %s\n", cudaGetErrorString(err));
        return false;
    }

    cudaMemcpy(d_a, h_a.data(), n * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_b, h_b.data(), n * sizeof(float), cudaMemcpyHostToDevice);

    const int block = 256;
    const int grid = (n + block - 1) / block;
    add_kernel<<<grid, block>>>(d_a, d_b, d_c, n);
    err = cudaGetLastError();
    if (err != cudaSuccess) {
        std::printf("kernel launch failed: %s\n", cudaGetErrorString(err));
        return false;
    }
    err = cudaDeviceSynchronize();
    if (err != cudaSuccess) {
        std::printf("kernel execution failed: %s\n", cudaGetErrorString(err));
        return false;
    }

    cudaMemcpy(h_c.data(), d_c, n * sizeof(float), cudaMemcpyDeviceToHost);

    bool ok = true;
    for (int i = 0; i < n; ++i) {
        if (h_c[i] != h_a[i] + h_b[i]) {
            ok = false;
            break;
        }
    }

    cudaFree(d_a);
    cudaFree(d_b);
    cudaFree(d_c);
    return ok;
}
