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

namespace {

constexpr std::size_t kMaxGridY = 65535;  // gridDim.y limit

// Squared norm of each row of a row-major count x dimension matrix.
__global__ void row_norms_kernel(const float* __restrict__ matrix,
                                 std::size_t count,
                                 std::size_t dimension,
                                 float* __restrict__ norms) {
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

}  // namespace

void search(const float* database,
            const float* queries,
            std::size_t database_count,
            std::size_t query_count,
            std::size_t dimension,
            std::size_t k,
            int* neighbor_indices,
            float* squared_l2_distances) {
}
