#pragma once

#include <cuda_runtime.h>

#include <cstdio>
#include <cstdlib>

#define CUDA_CHECK(call)                                                       \
    do {                                                                       \
        const cudaError_t cuda_utils_err = (call);                             \
        if (cuda_utils_err != cudaSuccess) {                                   \
            std::fprintf(stderr, "CUDA error at %s:%d: %s\n", __FILE__,        \
                         __LINE__, cudaGetErrorString(cuda_utils_err));        \
            std::exit(EXIT_FAILURE);                                           \
        }                                                                      \
    } while (0)

#define CUDA_CHECK_LAST_ERROR()                                                \
    do {                                                                       \
        const cudaError_t cuda_utils_err = cudaGetLastError();                 \
        if (cuda_utils_err != cudaSuccess) {                                   \
            std::fprintf(stderr, "CUDA error at %s:%d: %s\n", __FILE__,        \
                         __LINE__, cudaGetErrorString(cuda_utils_err));        \
            std::exit(EXIT_FAILURE);                                           \
        }                                                                      \
    } while (0)
