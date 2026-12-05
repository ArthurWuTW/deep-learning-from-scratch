#include "tensor.cuh"

#include <mutex>
#include <stdexcept>

namespace {

// The training loop allocates and frees hundreds of tensors per step (the
// (N, vocab) logits buffers alone are ~800 MB each). Plain cudaMalloc/cudaFree
// unmaps and remaps device memory and cudaFree implicitly synchronises the
// whole device, which dominates step time. A CUDA memory pool makes both
// operations stream-ordered bookkeeping: freed blocks stay cached and are
// reused by the next allocation of the same size class.
void initDeviceMemPool() {
    static std::once_flag once;
    std::call_once(once, [] {
        int device = 0;
        CUDA_CHECK(cudaGetDevice(&device));
        cudaMemPool_t pool = nullptr;
        CUDA_CHECK(cudaDeviceGetDefaultMemPool(&pool, device));
        // Never return cached memory to the OS; the pool only grows on demand.
        // cudaMallocAsync/cudaFreeAsync on the default stream draw from (and
        // return to) exactly this pool.
        uint64_t threshold = ~0ULL;
        CUDA_CHECK(cudaMemPoolSetAttribute(pool, cudaMemPoolAttrReleaseThreshold, &threshold));
    });
}

}  // namespace

Tensor::Tensor(std::vector<int64_t> shape) : m_dims(std::move(shape)) {
    if (m_dims.size() > static_cast<std::size_t>(kMaxDims)) {
        throw std::invalid_argument("Tensor: supports at most 4 dimensions");
    }
    for (const int64_t d : m_dims) {
        if (d < 0) {
            throw std::invalid_argument("Tensor: negative dimension");
        }
    }
    m_strides.assign(m_dims.size(), 1);
    for (int i = static_cast<int>(m_dims.size()) - 2; i >= 0; --i) {
        m_strides[i] = m_strides[i + 1] * m_dims[i + 1];
    }
    if (numElements() > 0) {
        initDeviceMemPool();
        CUDA_CHECK(cudaMallocAsync(&m_data, byteCount(), nullptr));
    }
}

Tensor::~Tensor() {
    if (m_data != nullptr) {
        CUDA_CHECK(cudaFreeAsync(m_data, nullptr));
    }
}

Tensor::Tensor(Tensor&& other) noexcept
    : m_data(other.m_data), m_dims(std::move(other.m_dims)), m_strides(std::move(other.m_strides)) {
    other.m_data = nullptr;
}

Tensor& Tensor::operator=(Tensor&& other) noexcept {
    if (this != &other) {
        if (m_data != nullptr) {
            CUDA_CHECK(cudaFree(m_data));
        }
        m_data = other.m_data;
        m_dims = std::move(other.m_dims);
        m_strides = std::move(other.m_strides);
        other.m_data = nullptr;
    }
    return *this;
}

int64_t Tensor::dim(int i) const {
    if (i < 0 || i >= ndim()) {
        throw std::out_of_range("Tensor::dim: index out of range");
    }
    return m_dims[i];
}

int64_t Tensor::stride(int i) const {
    if (i < 0 || i >= ndim()) {
        throw std::out_of_range("Tensor::stride: index out of range");
    }
    return m_strides[i];
}

int64_t Tensor::numElements() const {
    int64_t count = 1;
    for (const int64_t d : m_dims) {
        count *= d;
    }
    return count;
}

std::size_t Tensor::byteCount() const {
    return sizeof(float) * static_cast<std::size_t>(numElements());
}

void Tensor::zero() {
    if (m_data != nullptr) {
        CUDA_CHECK(cudaMemset(m_data, 0, byteCount()));
    }
}

void Tensor::copyFromHost(const float* host_data) {
    if (m_data != nullptr) {
        CUDA_CHECK(cudaMemcpy(m_data, host_data, byteCount(), cudaMemcpyHostToDevice));
    }
}

std::vector<float> Tensor::copyToHost() const {
    std::vector<float> host(static_cast<std::size_t>(numElements()));
    if (m_data != nullptr) {
        CUDA_CHECK(cudaMemcpy(host.data(), m_data, byteCount(), cudaMemcpyDeviceToHost));
    }
    return host;
}

void Tensor::copyFrom(const Tensor& other) {
    if (m_dims != other.m_dims) {
        throw std::invalid_argument("Tensor::copyFrom: shape mismatch");
    }
    CUDA_CHECK(cudaMemcpy(m_data, other.m_data, byteCount(), cudaMemcpyDeviceToDevice));
}
