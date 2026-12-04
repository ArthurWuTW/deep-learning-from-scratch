cmake_minimum_required(VERSION 3.16)
project(deep_learning_from_scratch VERSION 0.1.0 LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

# Build for the local GPU architecture.
set(CMAKE_CUDA_ARCHITECTURES native)

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
    set(CMAKE_BUILD_TYPE "Release" CACHE STRING "Build type" FORCE)
    set_property(CACHE CMAKE_BUILD_TYPE PROPERTY STRINGS "Debug" "Release" "RelWithDebInfo" "MinSizeRel")
endif()
set(CMAKE_CXX_FLAGS_RELEASE "-O2")
set(CMAKE_CUDA_FLAGS_RELEASE "-O2")

add_executable(test_gemm src/test_gemm.cpp cuda/gemm.cu)
target_include_directories(test_gemm PRIVATE ${CMAKE_SOURCE_DIR}/include ${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES})
target_compile_definitions(test_gemm PRIVATE GEMM_DATA_DIR="${CMAKE_SOURCE_DIR}/tests/data/gemm")

add_executable(test_linear_layer src/test_linear_layer.cpp cuda/linear_layer.cu cuda/gemm.cu cuda/transpose.cu)
target_include_directories(test_linear_layer PRIVATE ${CMAKE_SOURCE_DIR}/include ${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES})
target_compile_definitions(test_linear_layer PRIVATE LINEAR_DATA_DIR="${CMAKE_SOURCE_DIR}/tests/data/linear_layer")

add_executable(test_relu src/test_relu.cpp cuda/relu.cu)
target_include_directories(test_relu PRIVATE ${CMAKE_SOURCE_DIR}/include ${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES})
target_compile_definitions(test_relu PRIVATE RELU_DATA_DIR="${CMAKE_SOURCE_DIR}/tests/data/relu")

add_executable(test_softmax_cross_entropy src/test_softmax_cross_entropy.cpp cuda/softmax_cross_entropy.cu)
target_include_directories(test_softmax_cross_entropy PRIVATE ${CMAKE_SOURCE_DIR}/include ${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES})
target_compile_definitions(test_softmax_cross_entropy PRIVATE SOFTMAX_CE_DATA_DIR="${CMAKE_SOURCE_DIR}/tests/data/softmax_cross_entropy")

add_executable(test_sgd src/test_sgd.cpp cuda/sgd.cu)
target_include_directories(test_sgd PRIVATE ${CMAKE_SOURCE_DIR}/include ${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES})
target_compile_definitions(test_sgd PRIVATE SGD_DATA_DIR="${CMAKE_SOURCE_DIR}/tests/data/sgd")

add_executable(train_mnist src/train_mnist.cpp src/mnist.cpp
    cuda/linear_layer.cu cuda/gemm.cu cuda/transpose.cu cuda/relu.cu
    cuda/softmax_cross_entropy.cu cuda/sgd.cu)
target_include_directories(train_mnist PRIVATE ${CMAKE_SOURCE_DIR}/include ${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES})
target_compile_definitions(train_mnist PRIVATE MNIST_DATA_DIR="${CMAKE_SOURCE_DIR}/data/mnist"
    MODEL_DIR="${CMAKE_SOURCE_DIR}/models/mnist")
