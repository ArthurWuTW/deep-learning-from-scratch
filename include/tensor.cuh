#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

#include "cuda_utils.cuh"

// Row-major FP32 tensor stored in GPU memory, up to 4 dimensions.
// Element (i0, i1, i2, i3) lives at index
//     i0 * stride(0) + i1 * stride(1) + i2 * stride(2) + i3 * stride(3).
// Strides are computed row-major from the shape.
// Owns its device buffer (RAII); copy is disabled, move is allowed.
class Tensor {
public:
    static constexpr int kMaxDims = 4;

    Tensor() = default;

    // Allocates the device buffer for the given shape (row-major strides).
    explicit Tensor(std::vector<int64_t> shape);

    ~Tensor();

    Tensor(const Tensor&) = delete;
    Tensor& operator=(const Tensor&) = delete;

    Tensor(Tensor&& other) noexcept;
    Tensor& operator=(Tensor&& other) noexcept;

    int ndim() const { return static_cast<int>(m_dims.size()); }
    int64_t dim(int i) const;
    int64_t stride(int i) const;
    int64_t numElements() const;
    float* data() const { return m_data; }

    // Zero-fills the device buffer.
    void zero();

    // Host-to-device copy. Requires the same element count.
    void copyFromHost(const float* host_data);

    // Device-to-host copy.
    std::vector<float> copyToHost() const;

    // Device-to-device copy. Requires the identical shape.
    void copyFrom(const Tensor& other);

private:
    std::size_t byteCount() const;

    float* m_data = nullptr;
    std::vector<int64_t> m_dims;
    std::vector<int64_t> m_strides;
};
