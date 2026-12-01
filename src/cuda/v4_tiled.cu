#include "search.h"

#include <algorithm>
#include <cstddef>

#include <cuda_runtime.h>

#include "cuda_check.cuh"
#include "topk.cuh"

// v4: tiled CUDA.
//
// Distances use ||q - x||^2 = ||q||^2 - 2 q.x + ||x||^2. The q.x term for a
// whole query chunk is the matrix product Q . X^T, computed by a shared-memory
// tiled GEMM kernel that adds the norms when writing each output. The shared
// per-query top-k kernel (topk.cu) then selects the k smallest entries of each
// row, as in v3. Queries are processed in chunks sized to free device memory.

// Squared length of every row of a rows x dim row-major matrix.
// One warp per row: lane j sums elements j, j + 32, j + 64, ... of the row,
// then the 32 partial sums are added together with warp shuffles.
__global__ void row_norms_kernel(const float* M, float* norms, size_t rows, size_t dim) {
    const unsigned int lane = threadIdx.x % 32;
    const size_t row = (static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x) / 32;

    // All 32 lanes of a warp share the same row, so the whole warp takes this
    // branch together and the shuffles below see every lane.
    if (row < rows) {
        const float* r = M + row * dim;
        float sum = 0.0f;
        for (size_t j = lane; j < dim; j += 32) {
            sum += r[j] * r[j];
        }
        for (int offset = 16; offset > 0; offset /= 2) {
            sum += __shfl_down_sync(0xffffffff, sum, offset);
        }
        if (lane == 0) {
            norms[row] = sum;
        }
    }
}

// Launches row_norms_kernel with 8 warps (8 rows) per block.
void row_norms(const float* M, float* norms, size_t rows, size_t dim) {
    if (rows == 0) {
        return;
    }
    const unsigned int threads_per_block = 256;
    const size_t num_blocks = (rows * 32 + threads_per_block - 1) / threads_per_block;
    row_norms_kernel<<<num_blocks, threads_per_block>>>(M, norms, rows, dim);
    CUDA_CHECK(cudaGetLastError());
}

// Writes distances[q * database_count + i] for one query chunk, computing
// Q . X^T tile by tile through shared memory and adding the norms.
__global__ void l2_tiled_kernel(const float* __restrict__ database,
                                const float* __restrict__ queries,
                                const float* __restrict__ database_norms,
                                const float* __restrict__ query_norms,
                                std::size_t database_count,
                                std::size_t query_count,
                                std::size_t dimension,
                                float* __restrict__ distances) {
}

// Number of queries whose distance rows fit in the remaining device memory.
std::size_t pick_chunk(std::size_t query_count, std::size_t database_count) {
    return 1;
}

void search(const float* database,
            const float* queries,
            std::size_t database_count,
            std::size_t query_count,
            std::size_t dimension,
            std::size_t k,
            int* neighbor_indices,
            float* squared_l2_distances) {
}
