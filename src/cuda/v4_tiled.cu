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

// Side of the square tile used by dist_tiled_kernel.
const unsigned int TILE = 32;

// Distance block D (nq x nx) between queries Q (nq x dim) and database X (nx x dim),
// using D[q][x] = q_norms[q] + x_norms[x] - 2 * (Q[q] . X[x]).
// Block (blockIdx.y, blockIdx.x) owns a TILE x TILE square of D and each thread
// computes one entry. Launch with TILE x TILE threads per block.
__global__ void dist_tiled_kernel(const float* Q, const float* X, const float* q_norms,
                                  const float* x_norms, float* D, size_t nq, size_t nx,
                                  size_t dim) {
    // s_x rows are padded by one float: threads of a warp read down a column
    // of s_x (s_x[tx][k]), and without padding all 32 reads hit the same bank.
    __shared__ float s_q[TILE][TILE];
    __shared__ float s_x[TILE][TILE + 1];

    const unsigned int tx = threadIdx.x;
    const unsigned int ty = threadIdx.y;
    const size_t q = static_cast<size_t>(blockIdx.y) * TILE + ty;  // output row
    const size_t x = static_cast<size_t>(blockIdx.x) * TILE + tx;  // output column
    // Row of X this thread helps load (the tile's database vectors are indexed by ty).
    const size_t x_load = static_cast<size_t>(blockIdx.x) * TILE + ty;

    float dot = 0.0f;
    for (size_t t = 0; t < dim; t += TILE) {
        // 1. Each thread copies one element of Q and one of X into shared memory.
        //    Neighboring tx read neighboring addresses, so the loads are coalesced.
        //    Out-of-range elements become 0 and add nothing to the dot product.
        s_q[ty][tx] = (q < nq && t + tx < dim) ? Q[q * dim + t + tx] : 0.0f;
        s_x[ty][tx] = (x_load < nx && t + tx < dim) ? X[x_load * dim + t + tx] : 0.0f;

        // 2. Wait until the whole tile is loaded.
        __syncthreads();

        // 3. Partial dot product over this slice of dim. Every loaded value is
        //    used by TILE threads, which is the whole point of tiling.
        for (unsigned int k = 0; k < TILE; ++k) {
            dot += s_q[ty][k] * s_x[tx][k];
        }

        // 4. Wait before the next iteration overwrites the tile.
        __syncthreads();
    }

    if (q < nq && x < nx) {
        D[q * nx + x] = q_norms[q] + x_norms[x] - 2.0f * dot;
    }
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
