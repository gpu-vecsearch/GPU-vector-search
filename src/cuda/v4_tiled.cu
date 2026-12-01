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
        #pragma unroll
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

// Register-blocking parameters for dist_regtile_kernel:
// each block computes a BM x BN tile of D, walking dim in steps of BK,
// and each thread computes TM x TN entries of that tile.
const unsigned int BM = 64;
const unsigned int BN = 64;
const unsigned int BK = 16;
const unsigned int TM = 4;
const unsigned int TN = 4;
const unsigned int REG_THREADS_X = BN / TN;  // 16
const unsigned int REG_THREADS_Y = BM / TM;  // 16

// Same output as dist_tiled_kernel, but each thread computes a 4 x 4 group of
// entries held in registers. In dist_tiled_kernel every value read from shared
// memory feeds one multiply-add; here it feeds four, so shared memory stops
// being the bottleneck. Launch with REG_THREADS_X x REG_THREADS_Y threads.
__global__ void dist_regtile_kernel(const float* Q, const float* X, const float* q_norms,
                                    const float* x_norms, float* D, size_t nq, size_t nx,
                                    size_t dim) {
    // Tiles are stored transposed (s_q[k][row]) so step 3 reads consecutive rows.
    // The +1 padding avoids bank conflicts when step 1 writes them.
    __shared__ float s_q[BK][BM + 1];
    __shared__ float s_x[BK][BN + 1];

    const unsigned int tx = threadIdx.x;
    const unsigned int ty = threadIdx.y;
    const unsigned int tid = ty * REG_THREADS_X + tx;
    const unsigned int num_threads = REG_THREADS_X * REG_THREADS_Y;
    const size_t q_base = static_cast<size_t>(blockIdx.y) * BM;
    const size_t x_base = static_cast<size_t>(blockIdx.x) * BN;

    // This thread owns rows ty, ty + 16, ty + 32, ty + 48 and columns tx, tx + 16, ...
    // of the block's tile. Spreading them out (rather than a 4 x 4 square) keeps
    // shared-memory reads conflict-free and each warp's stores to D contiguous.
    // Fully unrolled loops over TM and TN let the compiler keep dot[][] in
    // registers; with runtime indexing it would spill to slow local memory.
    float dot[TM][TN];
    #pragma unroll
    for (unsigned int a = 0; a < TM; ++a) {
        #pragma unroll
        for (unsigned int b = 0; b < TN; ++b) {
            dot[a][b] = 0.0f;
        }
    }

    for (size_t t = 0; t < dim; t += BK) {
        // 1. Load a BM x BK slice of Q and a BN x BK slice of X. Consecutive
        //    threads read consecutive floats of a row, so the loads are coalesced.
        for (unsigned int e = tid; e < BM * BK; e += num_threads) {
            const unsigned int row = e / BK;
            const unsigned int k = e % BK;
            const size_t q = q_base + row;
            s_q[k][row] = (q < nq && t + k < dim) ? Q[q * dim + t + k] : 0.0f;
        }
        for (unsigned int e = tid; e < BN * BK; e += num_threads) {
            const unsigned int col = e / BK;
            const unsigned int k = e % BK;
            const size_t x = x_base + col;
            s_x[k][col] = (x < nx && t + k < dim) ? X[x * dim + t + k] : 0.0f;
        }

        // 2. Wait until both slices are loaded.
        __syncthreads();

        // 3. For each k, read TM values of Q and TN values of X once into
        //    registers, then do all TM x TN multiply-adds from registers.
        #pragma unroll
        for (unsigned int k = 0; k < BK; ++k) {
            float q_val[TM];
            float x_val[TN];
            #pragma unroll
            for (unsigned int a = 0; a < TM; ++a) {
                q_val[a] = s_q[k][ty + a * REG_THREADS_Y];
            }
            #pragma unroll
            for (unsigned int b = 0; b < TN; ++b) {
                x_val[b] = s_x[k][tx + b * REG_THREADS_X];
            }
            #pragma unroll
            for (unsigned int a = 0; a < TM; ++a) {
                #pragma unroll
                for (unsigned int b = 0; b < TN; ++b) {
                    dot[a][b] += q_val[a] * x_val[b];
                }
            }
        }

        // 4. Wait before the next iteration overwrites the slices.
        __syncthreads();
    }

    // 5. Add the norms and write this thread's TM x TN entries.
    #pragma unroll
    for (unsigned int a = 0; a < TM; ++a) {
        const size_t q = q_base + ty + a * REG_THREADS_Y;
        #pragma unroll
        for (unsigned int b = 0; b < TN; ++b) {
            const size_t x = x_base + tx + b * REG_THREADS_X;
            if (q < nq && x < nx) {
                D[q * nx + x] = q_norms[q] + x_norms[x] - 2.0f * dot[a][b];
            }
        }
    }
}

// Fills the nq x nx distance block D on the device. Uses dist_regtile_kernel by
// default; building with -DV4_SIMPLE_TILING switches to dist_tiled_kernel so the
// two can be benchmarked against each other.
void distances(const float* Q, const float* X, const float* q_norms, const float* x_norms,
               float* D, size_t nq, size_t nx, size_t dim) {
    if (nq == 0 || nx == 0) {
        return;
    }
#ifdef V4_SIMPLE_TILING
    const dim3 threads_per_block(TILE, TILE);
    const dim3 num_blocks((nx + TILE - 1) / TILE, (nq + TILE - 1) / TILE);
    dist_tiled_kernel<<<num_blocks, threads_per_block>>>(Q, X, q_norms, x_norms, D, nq, nx,
                                                         dim);
#else
    const dim3 threads_per_block(REG_THREADS_X, REG_THREADS_Y);
    const dim3 num_blocks((nx + BN - 1) / BN, (nq + BM - 1) / BM);
    dist_regtile_kernel<<<num_blocks, threads_per_block>>>(Q, X, q_norms, x_norms, D, nq, nx,
                                                           dim);
#endif
    CUDA_CHECK(cudaGetLastError());
}

// Number of queries whose distance rows fit in the remaining device memory.
size_t pick_chunk(size_t query_count, size_t database_count) {
    if (database_count == 0) {
        return query_count;
    }
    size_t free_bytes = 0;
    size_t total_bytes = 0;
    CUDA_CHECK(cudaMemGetInfo(&free_bytes, &total_bytes));

    const size_t budget = free_bytes / 10 * 8;  // leave ~20% headroom
    const size_t row_bytes = database_count * sizeof(float);
    const size_t chunk = std::min(budget / row_bytes, query_count);
    return std::max<size_t>(chunk, 1);
}

void search(const float* database,
            const float* queries,
            std::size_t database_count,
            std::size_t query_count,
            std::size_t dimension,
            std::size_t k,
            int* neighbor_indices,
            float* squared_l2_distances) {
    if (query_count == 0 || k == 0) {
        return;
    }

    float* d_database = nullptr;
    float* d_queries = nullptr;
    float* d_database_norms = nullptr;
    float* d_query_norms = nullptr;
    int* d_indices = nullptr;
    float* d_topk_dist = nullptr;
    float* d_distances = nullptr;

    const size_t db_bytes = database_count * dimension * sizeof(float);
    const size_t q_bytes = query_count * dimension * sizeof(float);
    const size_t out_count = query_count * k;

    CUDA_CHECK(cudaMalloc(&d_database, db_bytes));
    CUDA_CHECK(cudaMalloc(&d_queries, q_bytes));
    CUDA_CHECK(cudaMalloc(&d_database_norms, database_count * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_query_norms, query_count * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_indices, out_count * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&d_topk_dist, out_count * sizeof(float)));
    CUDA_CHECK(cudaMemcpy(d_database, database, db_bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_queries, queries, q_bytes, cudaMemcpyHostToDevice));

    // Norms of all database vectors and all queries, computed once per call.
    row_norms(d_database, d_database_norms, database_count, dimension);
    row_norms(d_queries, d_query_norms, query_count, dimension);

    const size_t chunk = pick_chunk(query_count, database_count);
    CUDA_CHECK(cudaMalloc(&d_distances, chunk * database_count * sizeof(float)));

    for (size_t q0 = 0; q0 < query_count; q0 += chunk) {
        const size_t rows = std::min(chunk, query_count - q0);

        distances(d_queries + q0 * dimension, d_database, d_query_norms + q0, d_database_norms,
                  d_distances, rows, database_count, dimension);

        topk_rows_device(d_distances, rows, database_count, k,
                         d_indices + q0 * k, d_topk_dist + q0 * k);
    }

    CUDA_CHECK(cudaMemcpy(neighbor_indices, d_indices, out_count * sizeof(int),
                          cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(squared_l2_distances, d_topk_dist, out_count * sizeof(float),
                          cudaMemcpyDeviceToHost));

    CUDA_CHECK(cudaFree(d_distances));
    CUDA_CHECK(cudaFree(d_topk_dist));
    CUDA_CHECK(cudaFree(d_indices));
    CUDA_CHECK(cudaFree(d_query_norms));
    CUDA_CHECK(cudaFree(d_database_norms));
    CUDA_CHECK(cudaFree(d_queries));
    CUDA_CHECK(cudaFree(d_database));
}
