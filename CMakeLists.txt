cmake_minimum_required(VERSION 3.16)
project(tiny_cuda_dl VERSION 0.1.0 LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)

# Build for the local GPU architecture.
set(CMAKE_CUDA_ARCHITECTURES native)

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
    set(CMAKE_BUILD_TYPE "Release" CACHE STRING "Build type" FORCE)
    set_property(CACHE CMAKE_BUILD_TYPE PROPERTY STRINGS "Debug" "Release" "RelWithDebInfo" "MinSizeRel")
endif()
set(CMAKE_CXX_FLAGS_RELEASE "-O2")
set(CMAKE_CUDA_FLAGS_RELEASE "-O2")

# Phase 1: tiled GEMM + batched tiled GEMM verification.
add_executable(test_gemm tests/test_gemm.cu src/gemm.cu src/tensor.cu)
target_include_directories(test_gemm PRIVATE ${CMAKE_SOURCE_DIR}/include)
target_compile_definitions(test_gemm PRIVATE GEMM_DATA_DIR="${CMAKE_SOURCE_DIR}/tests/data/phase1")

# Phase 2: transformer ops (embedding, layernorm, gelu, head split/merge,
# causal softmax, fused softmax cross-entropy) verification.
add_executable(test_transformer_ops tests/test_transformer_ops.cu
    src/embedding.cu src/layernorm.cu src/gelu.cu src/head_split.cu
    src/causal_softmax.cu src/softmax_cross_entropy.cu src/tensor.cu)
target_include_directories(test_transformer_ops PRIVATE ${CMAKE_SOURCE_DIR}/include)
target_compile_definitions(test_transformer_ops PRIVATE
    PHASE2_DATA_DIR="${CMAKE_SOURCE_DIR}/tests/data/phase2")
