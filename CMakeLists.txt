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

# Tiled GEMM + batched tiled GEMM verification.
add_executable(test_gemm tests/test_gemm.cu src/gemm.cu src/tensor.cu)
target_include_directories(test_gemm PRIVATE ${CMAKE_SOURCE_DIR}/include)
target_compile_definitions(test_gemm PRIVATE GEMM_DATA_DIR="${CMAKE_SOURCE_DIR}/tests/data/phase1")

# Transformer ops (embedding, layernorm, gelu, head split/merge,
# causal softmax, fused softmax cross-entropy) verification.
add_executable(test_transformer_ops tests/test_transformer_ops.cu
    src/embedding.cu src/layernorm.cu src/gelu.cu src/head_split.cu
    src/causal_softmax.cu src/softmax_cross_entropy.cu src/tensor.cu)
target_include_directories(test_transformer_ops PRIVATE ${CMAKE_SOURCE_DIR}/include)
target_compile_definitions(test_transformer_ops PRIVATE
    PHASE2_DATA_DIR="${CMAKE_SOURCE_DIR}/tests/data/phase2")

# Full 2-layer Pre-LN transformer + AdamW single-step verification.
add_executable(test_transformer tests/test_transformer.cu
    src/transformer.cu src/adamw.cu src/elementwise.cu
    src/embedding.cu src/layernorm.cu src/gelu.cu src/head_split.cu
    src/causal_softmax.cu src/softmax_cross_entropy.cu src/gemm.cu src/tensor.cu)
target_include_directories(test_transformer PRIVATE ${CMAKE_SOURCE_DIR}/include)
target_compile_definitions(test_transformer PRIVATE
    PHASE3_DATA_DIR="${CMAKE_SOURCE_DIR}/tests/data/phase3/transformer")

# End-to-end TinyShakespeare training + autoregressive generation.
add_executable(train_shakespeare src/train_shakespeare.cu src/data_loader.cu
    src/transformer.cu src/adamw.cu src/elementwise.cu
    src/embedding.cu src/layernorm.cu src/gelu.cu src/head_split.cu
    src/causal_softmax.cu src/softmax_cross_entropy.cu src/gemm.cu src/tensor.cu)
target_include_directories(train_shakespeare PRIVATE ${CMAKE_SOURCE_DIR}/include)
target_compile_definitions(train_shakespeare PRIVATE
    DATA_DIR="${CMAKE_SOURCE_DIR}/data")

# v2 Phase 1: register-blocked GEMM, RMSNorm, RoPE, SwiGLU and global
# gradient clipping verification.
add_executable(test_v2_phase1 tests/test_v2_phase1.cu
    src/gemm.cu src/llm_kernels.cu src/tensor.cu)
target_include_directories(test_v2_phase1 PRIVATE ${CMAKE_SOURCE_DIR}/include)
target_compile_definitions(test_v2_phase1 PRIVATE
    V2_PHASE1_DATA_DIR="${CMAKE_SOURCE_DIR}/tests/data/v2_phase1")

# v2 Phase 2: 6-layer Llama-style model assembly, tied embedding/LM head,
# gradient accumulation, clipping and warmup+cosine AdamW.
add_executable(test_v2_phase2 tests/test_v2_phase2.cu
    src/llm_model.cu src/llm_kernels.cu src/gemm.cu src/tensor.cu
    src/embedding.cu src/head_split.cu src/causal_softmax.cu
    src/softmax_cross_entropy.cu src/adamw.cu src/elementwise.cu)
target_include_directories(test_v2_phase2 PRIVATE ${CMAKE_SOURCE_DIR}/include)
target_compile_definitions(test_v2_phase2 PRIVATE
    V2_PHASE2_DATA_DIR="${CMAKE_SOURCE_DIR}/tests/data/v2_phase2")

# v2 Phase 3: KV-cache decode path vs the full forward pass.
add_executable(test_v2_phase3_kv tests/test_v2_phase3_kv.cu
    src/llm_model.cu src/llm_kernels.cu src/gemm.cu src/tensor.cu
    src/embedding.cu src/head_split.cu src/causal_softmax.cu
    src/softmax_cross_entropy.cu src/adamw.cu src/elementwise.cu)
target_include_directories(test_v2_phase3_kv PRIVATE ${CMAKE_SOURCE_DIR}/include)

# v2 Phase 3: TinyStories training with periodic validation + checkpoints,
# and KV-cache autoregressive generation (top-k / top-p sampling).
add_executable(train_tinystories src/train_tinystories.cu
    src/llm_model.cu src/llm_kernels.cu src/gemm.cu src/tensor.cu
    src/embedding.cu src/head_split.cu src/causal_softmax.cu
    src/softmax_cross_entropy.cu src/adamw.cu src/elementwise.cu
    src/bpe_data_loader.cu)
target_include_directories(train_tinystories PRIVATE ${CMAKE_SOURCE_DIR}/include)
target_compile_definitions(train_tinystories PRIVATE
    DATA_DIR="${CMAKE_SOURCE_DIR}/data"
    CHECKPOINT_DIR="${CMAKE_SOURCE_DIR}/checkpoints")

# v2 Phase 3: runtime inference — load a trained checkpoint and generate
# stories with the KV cache (no training).
add_executable(run_tinystories src/run_tinystories.cu
    src/llm_model.cu src/llm_kernels.cu src/gemm.cu src/tensor.cu
    src/embedding.cu src/head_split.cu src/causal_softmax.cu
    src/softmax_cross_entropy.cu src/adamw.cu src/elementwise.cu
    src/bpe_data_loader.cu)
target_include_directories(run_tinystories PRIVATE ${CMAKE_SOURCE_DIR}/include)
target_compile_definitions(run_tinystories PRIVATE
    DATA_DIR="${CMAKE_SOURCE_DIR}/data"
    CHECKPOINT_DIR="${CMAKE_SOURCE_DIR}/checkpoints")

# MNIST end-to-end training pipeline (Linear -> ReLU -> Linear ->
# SoftmaxCrossEntropy, trained with SGD).
add_executable(train_mnist src/train_mnist.cpp src/mnist.cpp
    cuda/linear_layer.cu cuda/gemm.cu cuda/transpose.cu cuda/relu.cu
    cuda/softmax_cross_entropy.cu cuda/sgd.cu)
target_include_directories(train_mnist PRIVATE ${CMAKE_SOURCE_DIR}/include
    ${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES})
target_compile_definitions(train_mnist PRIVATE
    MNIST_DATA_DIR="${CMAKE_SOURCE_DIR}/data/mnist"
    MODEL_DIR="${CMAKE_SOURCE_DIR}/models/mnist")
