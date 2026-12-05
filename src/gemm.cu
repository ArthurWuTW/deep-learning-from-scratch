#include "kernels.cuh"

#include <stdexcept>

#include "cuda_utils.cuh"

namespace {

constexpr int kThreadsX = GEMM_BN / GEMM_TN;  // 16 threads across a C row
constexpr int kThreadsY = GEMM_BM / GEMM_TM;  // 16 threads down a C column

// One thread block computes a GEMM_BM x GEMM_BN tile of C (GEMM_BM = 64 rows,
// GEMM_BN = 64 cols) with GEMM_BK = 16 K-slices per shared-memory step.
//
// Thread (tx, ty) owns the register micro-tile
//     C[row0 + i][col0 + j],  i in [0, GEMM_TM), j in [0, GEMM_TN)
// with row0 = ty * GEMM_TM and col0 = tx * GEMM_TN, i.e. 16 output values
// held in registers. Every GEMM_BK-step loads GEMM_BM * GEMM_BK values of A
// and GEMM_BK * GEMM_BN values of B (GEMM_BK + GEMM_BM loads per thread each)
// and performs GEMM_TM * GEMM_TN * GEMM_BK multiply-adds, so shared memory
// traffic is amortised over a 4x4 register tile.
//
// Shared-memory rows are padded by one element (stride GEMM_BK + 1) so that
// the column-wise B access pattern is conflict-free.
template <bool TransA, bool TransB>
__device__ void gemm_tiled_body(const float* __restrict__ a, const float* __restrict__ b,
                                float* __restrict__ c, int m, int n, int k) {
    __shared__ float tile_a[GEMM_BM][GEMM_BK + 1];
    __shared__ float tile_b[GEMM_BK][GEMM_BN + 1];

    const int tx = threadIdx.x;  // 0 .. kThreadsX - 1
    const int ty = threadIdx.y;  // 0 .. kThreadsY - 1
    const int tid = ty * kThreadsX + tx;

    const int row0 = blockIdx.y * GEMM_BM + ty * GEMM_TM;  // first C row of this thread
    const int col0 = blockIdx.x * GEMM_BN + tx * GEMM_TN;  // first C col of this thread

    // Slab loaders. Each slab holds BM * BK (A) or BK * BN (B) elements, so the
    // GEMM_BLOCK_THREADS threads split it into kA_elems / kB_elems rounds. Round
    // e of thread tid owns linear slab index e * GEMM_BLOCK_THREADS + tid, which
    // is decomposed row-major. Because GEMM_BLOCK_THREADS is a multiple of both
    // GEMM_BK and GEMM_BN, consecutive threads always land on consecutive
    // columns of the same slab row, so every global load is coalesced.
    constexpr int kA_elems = GEMM_BM * GEMM_BK / GEMM_BLOCK_THREADS;  // 4
    constexpr int kB_elems = GEMM_BK * GEMM_BN / GEMM_BLOCK_THREADS;  // 4

    float accum[GEMM_TM][GEMM_TN];
#pragma unroll
    for (int i = 0; i < GEMM_TM; ++i) {
#pragma unroll
        for (int j = 0; j < GEMM_TN; ++j) {
            accum[i][j] = 0.0f;
        }
    }

    const int num_k_steps = (k + GEMM_BK - 1) / GEMM_BK;
    for (int step = 0; step < num_k_steps; ++step) {
        const int k_base = step * GEMM_BK;

        // ---- load the A slab: tile_a[row][k] ----
        float a_frag[kA_elems];
#pragma unroll
        for (int e = 0; e < kA_elems; ++e) {
            const int flat = e * GEMM_BLOCK_THREADS + tid;
            const int row_local = flat / GEMM_BK;   // 0 .. GEMM_BM - 1
            const int k_local = flat % GEMM_BK;     // 0 .. GEMM_BK - 1
            const int row_glob = blockIdx.y * GEMM_BM + row_local;
            const int k_glob = k_base + k_local;
            const bool ok = (row_glob < m) && (k_glob < k);
            // A(row, k) = a[k * m + row] when TransA, else a[row * k + k].
            // NB: index by k_glob, not k_local. k_local is the offset within the
            // current K slab; the global K coordinate is k_base + k_local.
            const float* src = TransA ? a + static_cast<long long>(k_glob) * m + row_glob
                                      : a + static_cast<long long>(row_glob) * k + k_glob;
            a_frag[e] = ok ? *src : 0.0f;
        }
        __syncthreads();
#pragma unroll
        for (int e = 0; e < kA_elems; ++e) {
            const int flat = e * GEMM_BLOCK_THREADS + tid;
            tile_a[flat / GEMM_BK][flat % GEMM_BK] = a_frag[e];
        }

        // ---- load the B slab: tile_b[k][col] ----
        float b_frag[kB_elems];
#pragma unroll
        for (int e = 0; e < kB_elems; ++e) {
            const int flat = e * GEMM_BLOCK_THREADS + tid;
            const int k_local = flat / GEMM_BN;     // 0 .. GEMM_BK - 1
            const int col_local = flat % GEMM_BN;   // 0 .. GEMM_BN - 1
            const int col_glob = blockIdx.x * GEMM_BN + col_local;
            const int k_glob = k_base + k_local;
            const bool ok = (col_glob < n) && (k_glob < k);
            // B(k, col) = b[col * k + k] when TransB, else b[k * n + col].
            // NB: index by col_glob, not col_local -- with more than one column
            // block the two differ, and col_local would read block 0's data.
            const float* src = TransB ? b + static_cast<long long>(col_glob) * k + k_glob
                                      : b + static_cast<long long>(k_glob) * n + col_glob;
            b_frag[e] = ok ? *src : 0.0f;
        }
        // A sync is required before the tile_b stores: threads may still be
        // reading tile_a from the previous step's multiply-accumulate.
        __syncthreads();
#pragma unroll
        for (int e = 0; e < kB_elems; ++e) {
            const int flat = e * GEMM_BLOCK_THREADS + tid;
            tile_b[flat / GEMM_BN][flat % GEMM_BN] = b_frag[e];
        }
        __syncthreads();

        // ---- register-blocked multiply-accumulate over the K slab ----
#pragma unroll
        for (int kk = 0; kk < GEMM_BK; ++kk) {
            float a_reg[GEMM_TM];
            float b_reg[GEMM_TN];
#pragma unroll
            for (int i = 0; i < GEMM_TM; ++i) {
                a_reg[i] = tile_a[ty * GEMM_TM + i][kk];
            }
#pragma unroll
            for (int j = 0; j < GEMM_TN; ++j) {
                b_reg[j] = tile_b[kk][tx * GEMM_TN + j];
            }
#pragma unroll
            for (int i = 0; i < GEMM_TM; ++i) {
#pragma unroll
                for (int j = 0; j < GEMM_TN; ++j) {
                    accum[i][j] += a_reg[i] * b_reg[j];
                }
            }
        }
    }

    // ---- write the register tile back to C ----
#pragma unroll
    for (int i = 0; i < GEMM_TM; ++i) {
        const int row = row0 + i;
        if (row >= m) {
            continue;
        }
#pragma unroll
        for (int j = 0; j < GEMM_TN; ++j) {
            const int col = col0 + j;
            if (col < n) {
                c[static_cast<long long>(row) * n + col] = accum[i][j];
            }
        }
    }
}

template <bool TransA, bool TransB>
__global__ void gemm_kernel(const float* __restrict__ a, const float* __restrict__ b,
                            float* __restrict__ c, int m, int n, int k) {
    gemm_tiled_body<TransA, TransB>(a, b, c, m, n, k);
}

template <bool TransA, bool TransB>
__global__ void batched_gemm_kernel(const float* __restrict__ a, const float* __restrict__ b,
                                    float* __restrict__ c, int batch, int m, int n, int k,
                                    long long stride_a, long long stride_b, long long stride_c) {
    const int b_idx = blockIdx.z;
    gemm_tiled_body<TransA, TransB>(a + b_idx * stride_a, b + b_idx * stride_b,
                                    c + b_idx * stride_c, m, n, k);
}

template <bool TransA, bool TransB>
void launchGemm(const float* a, const float* b, float* c, int m, int n, int k) {
    dim3 block(kThreadsX, kThreadsY);
    dim3 grid((n + GEMM_BN - 1) / GEMM_BN, (m + GEMM_BM - 1) / GEMM_BM);
    gemm_kernel<TransA, TransB><<<grid, block>>>(a, b, c, m, n, k);
    CUDA_CHECK_LAST_ERROR();
}

template <bool TransA, bool TransB>
void launchBatchedGemm(const float* a, const float* b, float* c, int batch, int m, int n, int k,
                       long long stride_a, long long stride_b, long long stride_c) {
    dim3 block(kThreadsX, kThreadsY);
    dim3 grid((n + GEMM_BN - 1) / GEMM_BN, (m + GEMM_BM - 1) / GEMM_BM, batch);
    batched_gemm_kernel<TransA, TransB><<<grid, block>>>(a, b, c, batch, m, n, k, stride_a,
                                                         stride_b, stride_c);
    CUDA_CHECK_LAST_ERROR();
}

}  // namespace

void gemm(const float* a, const float* b, float* c, int m, int n, int k,
          bool trans_a, bool trans_b) {
    if (m <= 0 || n <= 0 || k <= 0) {
        throw std::invalid_argument("gemm: m, n, k must be positive");
    }
    if (trans_a) {
        if (trans_b) {
            launchGemm<true, true>(a, b, c, m, n, k);
        } else {
            launchGemm<true, false>(a, b, c, m, n, k);
        }
    } else {
        if (trans_b) {
            launchGemm<false, true>(a, b, c, m, n, k);
        } else {
            launchGemm<false, false>(a, b, c, m, n, k);
        }
    }
}

void batched_gemm(const float* a, const float* b, float* c, int batch, int m, int n, int k,
                  long long stride_a, long long stride_b, long long stride_c,
                  bool trans_a, bool trans_b) {
    if (batch <= 0 || m <= 0 || n <= 0 || k <= 0) {
        throw std::invalid_argument("batched_gemm: batch, m, n, k must be positive");
    }
    if (trans_a) {
        if (trans_b) {
            launchBatchedGemm<true, true>(a, b, c, batch, m, n, k, stride_a, stride_b, stride_c);
        } else {
            launchBatchedGemm<true, false>(a, b, c, batch, m, n, k, stride_a, stride_b,
                                           stride_c);
        }
    } else {
        if (trans_b) {
            launchBatchedGemm<false, true>(a, b, c, batch, m, n, k, stride_a, stride_b, stride_c);
        } else {
            launchBatchedGemm<false, false>(a, b, c, batch, m, n, k, stride_a, stride_b,
                                            stride_c);
        }
    }
}