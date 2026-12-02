cmake_minimum_required(VERSION 3.16)
project(deep_learning_from_scratch VERSION 0.1.0 LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
    set(CMAKE_BUILD_TYPE "Release" CACHE STRING "Build type" FORCE)
    set_property(CACHE CMAKE_BUILD_TYPE PROPERTY STRINGS "Debug" "Release" "RelWithDebInfo" "MinSizeRel")
endif()

# Target GPU: auto (detect local GPU), rtx4060ti (sm_89), or dgxspark (sm_121, default).
# An explicit -DCMAKE_CUDA_ARCHITECTURES=... always takes precedence.
set(CUDA_TARGET_GPU "dgxspark" CACHE STRING "Target GPU (auto, rtx4060ti, dgxspark)")
set_property(CACHE CUDA_TARGET_GPU PROPERTY STRINGS auto rtx4060ti dgxspark)

if(NOT CMAKE_CUDA_ARCHITECTURES)
    if(CUDA_TARGET_GPU STREQUAL "rtx4060ti")
        set(CMAKE_CUDA_ARCHITECTURES 89)
    elseif(CUDA_TARGET_GPU STREQUAL "dgxspark")
        set(CMAKE_CUDA_ARCHITECTURES 121)
    else()
        if(NOT CUDA_TARGET_GPU STREQUAL "auto")
            message(WARNING "Unknown CUDA_TARGET_GPU '${CUDA_TARGET_GPU}'; auto-detecting")
        endif()
        find_program(NVIDIA_SMI nvidia-smi)
        if(NVIDIA_SMI)
            execute_process(
                COMMAND "${NVIDIA_SMI}" -i 0 --query-gpu=compute_cap --format=csv,noheader
                OUTPUT_VARIABLE _gpu_compute_cap
                RESULT_VARIABLE _nvidia_smi_rc
                OUTPUT_STRIP_TRAILING_WHITESPACE
                ERROR_QUIET)
            if(_nvidia_smi_rc EQUAL 0 AND _gpu_compute_cap MATCHES "^[0-9]+\\.[0-9]+$")
                string(REPLACE "." "" CMAKE_CUDA_ARCHITECTURES "${_gpu_compute_cap}")
            endif()
        endif()
        if(CMAKE_CUDA_ARCHITECTURES)
            message(STATUS "Auto-detected CUDA architecture: sm_${CMAKE_CUDA_ARCHITECTURES}")
        else()
            set(CMAKE_CUDA_ARCHITECTURES 80)
            message(STATUS "No GPU detected; defaulting to sm_80")
        endif()
    endif()
endif()
message(STATUS "Building for CUDA architectures: ${CMAKE_CUDA_ARCHITECTURES}")

add_executable(main src/main.cpp cuda/cuda_kernel.cu)
target_include_directories(main PRIVATE ${CMAKE_SOURCE_DIR} ${CMAKE_SOURCE_DIR}/include)

enable_testing()
add_subdirectory(tests)
