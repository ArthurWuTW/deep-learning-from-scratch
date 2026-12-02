#include <iostream>

#include "cuda/cuda_kernel.h"

int main() {
    std::cout << "Hello, World!" << std::endl;
    if (run_cuda_kernel_test()) {
        std::cout << "CUDA kernel test passed!" << std::endl;
        return 0;
    }
    std::cout << "CUDA kernel test failed!" << std::endl;
    return 1;
}
