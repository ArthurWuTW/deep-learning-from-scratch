#pragma once

#include <cuda_runtime.h>

#include <cstddef>
#include <stdexcept>
#include <vector>

#include "cuda_utils.h"

// Row-major 2D FP32 tensor stored in GPU memory.
// Element (row, col) lives at index row * cols + col.
// Owns its device buffer (RAII); copy is disabled, move is allowed.
class Tensor {
public:
    Tensor() = default;

    Tensor(int rows, int cols) : m_rows(rows), m_cols(cols) {
        CUDA_CHECK(cudaMalloc(&m_data, byteCount()));
    }

    ~Tensor() {
        if (m_data != nullptr) {
            CUDA_CHECK(cudaFree(m_data));
        }
    }

    Tensor(const Tensor&) = delete;
    Tensor& operator=(const Tensor&) = delete;

    Tensor(Tensor&& other) noexcept
        : m_data(other.m_data), m_rows(other.m_rows), m_cols(other.m_cols) {
        other.m_data = nullptr;
        other.m_rows = 0;
        other.m_cols = 0;
    }

    Tensor& operator=(Tensor&& other) noexcept {
        if (this != &other) {
            if (m_data != nullptr) {
                CUDA_CHECK(cudaFree(m_data));
            }
            m_data = other.m_data;
            m_rows = other.m_rows;
            m_cols = other.m_cols;
            other.m_data = nullptr;
            other.m_rows = 0;
            other.m_cols = 0;
        }
        return *this;
    }

    int rows() const { return m_rows; }
    int cols() const { return m_cols; }
    float* data() const { return m_data; }

    void copyFromHost(const float* host_data) {
        CUDA_CHECK(cudaMemcpy(m_data, host_data, byteCount(), cudaMemcpyHostToDevice));
    }

    // Device-to-device copy. Requires the same shape.
    void copyFrom(const Tensor& other) {
        if (m_rows != other.m_rows || m_cols != other.m_cols) {
            throw std::invalid_argument("Tensor::copyFrom: shape mismatch");
        }
        CUDA_CHECK(cudaMemcpy(m_data, other.m_data, byteCount(), cudaMemcpyDeviceToDevice));
    }

    std::vector<float> copyToHost() const {
        std::vector<float> host(static_cast<std::size_t>(m_rows) * m_cols);
        CUDA_CHECK(cudaMemcpy(host.data(), m_data, byteCount(), cudaMemcpyDeviceToHost));
        return host;
    }

private:
    std::size_t byteCount() const {
        return sizeof(float) * static_cast<std::size_t>(m_rows) * m_cols;
    }

    float* m_data = nullptr;
    int m_rows = 0;
    int m_cols = 0;
};
