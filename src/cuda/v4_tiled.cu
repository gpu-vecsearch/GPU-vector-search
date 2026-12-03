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

// Parameters for dist_regtile8_kernel: each block computes a BM8 x BN8 tile of D,
// walking dim in steps of BK8, and each thread computes 8 x 8 entries.
// Shared rows are padded by 4 floats (not 1) so every row start stays 16-byte
// aligned for float4 reads.
const unsigned int BM8 = 128;
const unsigned int BN8 = 128;
const unsigned int BK8 = 8;
const unsigned int STRIDE8 = BM8 + 4;
const unsigned int REG8_THREADS_X = 16;
const unsigned int REG8_THREADS_Y = 16;

// Reads M[row][col .. col+3] as one float4, or zeros past the last row or past dim.
// Needs dim % 4 == 0, so a group of 4 is either fully inside dim or fully outside
// and every row starts on a 16-byte boundary.
__device__ __forceinline__ float4 load_float4(const float* M, size_t row, size_t rows,
                                              size_t col, size_t dim) {
    if (row < rows && col < dim) {
        return *reinterpret_cast<const float4*>(M + row * dim + col);
    }
    return make_float4(0.0f, 0.0f, 0.0f, 0.0f);
}

// Writes D[q][x0 .. x0+3] from four dot products: one float4 store when all four
// columns are in range and aligned (nx % 4 == 0), otherwise one store per column.
__device__ __forceinline__ void store_distances4(float* D, const float* x_norms, float q_norm,
                                                 size_t q, size_t x0, size_t nx,
                                                 const float* dot4) {
    if (nx % 4 == 0 && x0 + 3 < nx) {
        const float4 xn = *reinterpret_cast<const float4*>(x_norms + x0);
        float4 out;
        out.x = q_norm + xn.x - 2.0f * dot4[0];
        out.y = q_norm + xn.y - 2.0f * dot4[1];
        out.z = q_norm + xn.z - 2.0f * dot4[2];
        out.w = q_norm + xn.w - 2.0f * dot4[3];
        *reinterpret_cast<float4*>(D + q * nx + x0) = out;
    } else {
        for (unsigned int i = 0; i < 4; ++i) {
            if (x0 + i < nx) {
                D[q * nx + x0 + i] = q_norm + x_norms[x0 + i] - 2.0f * dot4[i];
            }
        }
    }
}

// Stores one loaded float4 into rows k .. k+3, column `row`, of a transposed slice.
__device__ __forceinline__ void store_transposed(float (*s)[STRIDE8], unsigned int k,
                                                 unsigned int row, float4 v) {
    s[k + 0][row] = v.x;
    s[k + 1][row] = v.y;
    s[k + 2][row] = v.z;
    s[k + 3][row] = v.w;
}

// Same output as dist_regtile_kernel with a 128 x 128 block tile and 8 x 8 entries
// per thread. Per k a thread reads 4 float4s from shared memory and does 64
// multiply-adds (4 scalar reads per 16 in dist_regtile_kernel), and the bigger
// tile halves how often each database vector is loaded. Global loads and stores
// are float4. Needs dim % 4 == 0. Launch with REG8_THREADS_X x REG8_THREADS_Y
// threads; __launch_bounds__ caps registers at 128 so two blocks fit per SM.
//
// The slices are double-buffered: while the block computes on one buffer, each
// thread already holds the next slice in registers and writes it into the other
// buffer afterwards, so global loads overlap the multiply-adds and each slice
// needs one __syncthreads() instead of two.
__global__ void __launch_bounds__(REG8_THREADS_X * REG8_THREADS_Y, 2)
dist_regtile8_kernel(const float* Q, const float* X, const float* q_norms,
                     const float* x_norms, float* D, size_t nq, size_t nx, size_t dim) {
    __shared__ __align__(16) float s_q[2][BK8][STRIDE8];
    __shared__ __align__(16) float s_x[2][BK8][STRIDE8];

    const unsigned int tx = threadIdx.x;
    const unsigned int ty = threadIdx.y;
    const unsigned int tid = ty * REG8_THREADS_X + tx;
    const size_t q_base = static_cast<size_t>(blockIdx.y) * BM8;
    const size_t x_base = static_cast<size_t>(blockIdx.x) * BN8;

    // A 128 x 8 slice is 256 float4s, so each thread loads one float4 of Q and one
    // of X per slice: row tid / 2, columns 0-3 or 4-7 of the slice.
    const unsigned int load_row = tid / 2;
    const unsigned int load_k = (tid % 2) * 4;

    // This thread owns rows ty*4 .. ty*4+3 and 64 + ty*4 .. 64 + ty*4+3 of the tile,
    // and the same two groups of columns with tx. Groups of 4 make each group one
    // float4 read; splitting them 64 apart keeps a warp's reads on neighbouring
    // addresses, so they are conflict-free.
    float dot[8][8];
    #pragma unroll
    for (unsigned int a = 0; a < 8; ++a) {
        #pragma unroll
        for (unsigned int b = 0; b < 8; ++b) {
            dot[a][b] = 0.0f;
        }
    }

    // 1. Load the first slice into buffer 0.
    float4 qv = load_float4(Q, q_base + load_row, nq, load_k, dim);
    float4 xv = load_float4(X, x_base + load_row, nx, load_k, dim);
    store_transposed(s_q[0], load_k, load_row, qv);
    store_transposed(s_x[0], load_k, load_row, xv);
    __syncthreads();

    unsigned int buf = 0;
    for (size_t t = 0; t < dim; t += BK8) {
        // 2. Start loading the next slice into registers; its latency is hidden
        //    behind step 3.
        const bool has_next = t + BK8 < dim;
        if (has_next) {
            qv = load_float4(Q, q_base + load_row, nq, t + BK8 + load_k, dim);
            xv = load_float4(X, x_base + load_row, nx, t + BK8 + load_k, dim);
        }

        // 3. For each k, read 8 Q values and 8 X values as 4 float4s, then do all
        //    8 x 8 multiply-adds from registers.
        #pragma unroll
        for (unsigned int k = 0; k < BK8; ++k) {
            const float4 q_lo = *reinterpret_cast<const float4*>(&s_q[buf][k][ty * 4]);
            const float4 q_hi = *reinterpret_cast<const float4*>(&s_q[buf][k][64 + ty * 4]);
            const float4 x_lo = *reinterpret_cast<const float4*>(&s_x[buf][k][tx * 4]);
            const float4 x_hi = *reinterpret_cast<const float4*>(&s_x[buf][k][64 + tx * 4]);
            const float q_val[8] = {q_lo.x, q_lo.y, q_lo.z, q_lo.w,
                                    q_hi.x, q_hi.y, q_hi.z, q_hi.w};
            const float x_val[8] = {x_lo.x, x_lo.y, x_lo.z, x_lo.w,
                                    x_hi.x, x_hi.y, x_hi.z, x_hi.w};
            #pragma unroll
            for (unsigned int a = 0; a < 8; ++a) {
                #pragma unroll
                for (unsigned int b = 0; b < 8; ++b) {
                    dot[a][b] += q_val[a] * x_val[b];
                }
            }
        }

        // 4. Write the next slice into the other buffer and wait for everyone.
        //    The other buffer was last read in the previous iteration, before the
        //    barrier every thread has since passed, so it is free to overwrite.
        if (has_next) {
            store_transposed(s_q[buf ^ 1], load_k, load_row, qv);
            store_transposed(s_x[buf ^ 1], load_k, load_row, xv);
        }
        __syncthreads();
        buf ^= 1;
    }

    // 5. Add the norms and write this thread's 8 x 8 entries as 16 float4 stores.
    //    A warp's 16 tx values write 16 neighbouring float4s of the same row.
    #pragma unroll
    for (unsigned int a = 0; a < 8; ++a) {
        const size_t q = q_base + (a / 4) * 64 + ty * 4 + a % 4;
        if (q < nq) {
            #pragma unroll
            for (unsigned int g = 0; g < 2; ++g) {
                store_distances4(D, x_norms, q_norms[q], q, x_base + g * 64 + tx * 4, nx,
                                 &dot[a][g * 4]);
            }
        }
    }
}

// Fills the nq x nx distance block D on the device. Uses dist_regtile8_kernel by
// default, or dist_regtile_kernel when dim is not a multiple of 4. Building with
// -DV4_REGTILE_4X4 always uses dist_regtile_kernel and -DV4_SIMPLE_TILING uses
// dist_tiled_kernel, so the kernels can be benchmarked against each other.
void distances(const float* Q, const float* X, const float* q_norms, const float* x_norms,
               float* D, size_t nq, size_t nx, size_t dim) {
    if (nq == 0 || nx == 0) {
        return;
    }
#if defined(V4_SIMPLE_TILING)
    const dim3 threads_per_block(TILE, TILE);
    const dim3 num_blocks((nx + TILE - 1) / TILE, (nq + TILE - 1) / TILE);
    dist_tiled_kernel<<<num_blocks, threads_per_block>>>(Q, X, q_norms, x_norms, D, nq, nx,
                                                         dim);
#else
#if !defined(V4_REGTILE_4X4)
    if (dim % 4 == 0) {
        const dim3 threads_per_block(REG8_THREADS_X, REG8_THREADS_Y);
        const dim3 num_blocks((nx + BN8 - 1) / BN8, (nq + BM8 - 1) / BM8);
        dist_regtile8_kernel<<<num_blocks, threads_per_block>>>(Q, X, q_norms, x_norms, D, nq,
                                                                nx, dim);
        CUDA_CHECK(cudaGetLastError());
        return;
    }
#endif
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
