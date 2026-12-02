#include "search.h"

#include <algorithm>
#include <climits>
#include <cstddef>

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <mma.h>

#include "cuda_check.cuh"
#include "topk.cuh"

// v6: Tensor Cores (WMMA, FP16 inputs, FP32 accumulate).
//
// Same decomposition as v4: ||q - x||^2 = ||q||^2 + ||x||^2 - 2 q.x, with the
// q.x term for a query chunk computed as the GEMM Q . X^T, followed by the
// shared per-query top-k kernel (topk.cu). The difference is that the GEMM runs
// on Tensor Cores with wmma 16x16x16 fragments on FP16 copies of Q and X.
//
// Precision. Norms are computed in FP32 from the FP32 inputs; only the dot
// product uses FP16 inputs, and it accumulates in FP32. FP16 represents every
// integer up to 2048 exactly, so for SIFT (integer components 0..255) the FP16
// copies are exact, every product is exact, and every partial sum stays below
// 2^24 for d = 128: v6 returns the same distances as the FP32 versions. For
// general float data the FP16 rounding (11-bit significand) can reorder near
// neighbors, which shows up as recall loss. Components above 65504 overflow.
//
// Layout. The FP16 copies are zero-padded: the dimension to a multiple of 16
// (the wmma K) and the row counts to multiples of the block tile, so the GEMM
// kernel needs no bounds checks on loads. Padded rows are never written to D.
// X is row-major N x d_pad, which is exactly X^T in column-major order, so it
// loads directly as wmma's col_major matrix_b.
//
// Block order. Blocks start roughly in launch order, so the launch order decides
// which tiles are resident together. Default (same order as v4): the database
// tile varies fastest, so resident blocks share a query tile and every 64-query
// tile streams the whole FP16 database (256 MB for SIFT1M, far more than L2)
// from DRAM again. Building with -DV6_QUERY_MAJOR (bench_v6q) uses a 1-D grid
// with the query tile varying fastest instead: resident blocks share a database
// tile, which is read from DRAM once and reused from L2 by every query tile of
// the chunk. Same math, same results; only the DRAM traffic changes.

using namespace nvcuda;

namespace {

// Block tile: BM queries x BN database vectors, walking d_pad in steps of BK.
// 8 warps arranged 2 (rows) x 4 (columns); each warp computes a 32 x 32 piece
// of the tile as 2 x 2 wmma accumulator fragments.
constexpr int WM = 16, WN = 16, WK = 16;  // wmma fragment shape
constexpr int BM = 64;
constexpr int BN = 128;
constexpr int BK = 32;
constexpr int WARPS_M = 2;
constexpr int WARPS_N = 4;
constexpr int THREADS = WARPS_M * WARPS_N * 32;     // 256
constexpr int FRAGS_M = BM / WARPS_M / WM;          // 2
constexpr int FRAGS_N = BN / WARPS_N / WN;          // 2
constexpr int DIM_ALIGN = 16;

// Shared-memory strides in elements. wmma needs ldm to be a multiple of 8
// halves / 4 floats, and fragment pointers 32-byte aligned. The +8 / +4
// padding shifts consecutive rows across banks.
constexpr int LDS = BK + 8;   // halves per row of the Q and X tiles (80 bytes)
constexpr int LDC = BN + 4;   // floats per row of the output tile (528 bytes)

constexpr std::size_t kTileBytes = static_cast<std::size_t>(BM + BN) * LDS * sizeof(half);
constexpr std::size_t kOutBytes = static_cast<std::size_t>(BM) * LDC * sizeof(float);
constexpr std::size_t kSmemBytes = kTileBytes > kOutBytes ? kTileBytes : kOutBytes;
static_assert(kSmemBytes <= 48 * 1024, "static shared memory limit");

constexpr std::size_t round_up(std::size_t v, std::size_t m) { return (v + m - 1) / m * m; }

// Squared length of every row of a rows x dim FP32 matrix (one warp per row).
__global__ void row_norms_kernel(const float* __restrict__ M, float* __restrict__ norms,
                                 std::size_t rows, std::size_t dim) {
    const unsigned lane = threadIdx.x % 32;
    const std::size_t row = (static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x) / 32;
    if (row >= rows) {
        return;  // whole warp exits together
    }
    const float* r = M + row * dim;
    float sum = 0.0f;
    for (std::size_t j = lane; j < dim; j += 32) {
        sum = fmaf(r[j], r[j], sum);
    }
    for (int offset = 16; offset > 0; offset >>= 1) {
        sum += __shfl_down_sync(0xffffffffu, sum, offset);
    }
    if (lane == 0) {
        norms[row] = sum;
    }
}

void row_norms(const float* M, float* norms, std::size_t rows, std::size_t dim) {
    if (rows == 0) {
        return;
    }
    const unsigned threads = 256;
    const std::size_t blocks = (rows * 32 + threads - 1) / threads;
    row_norms_kernel<<<static_cast<unsigned>(blocks), threads>>>(M, norms, rows, dim);
    CUDA_CHECK_LAUNCH();
}

// dst (rows_pad x dim_pad, FP16) = src (rows x dim, FP32), zero-padded.
__global__ void to_half_padded_kernel(const float* __restrict__ src, half* __restrict__ dst,
                                      std::size_t rows, std::size_t dim,
                                      std::size_t rows_pad, std::size_t dim_pad) {
    const std::size_t total = rows_pad * dim_pad;
    const std::size_t stride = static_cast<std::size_t>(gridDim.x) * blockDim.x;
    for (std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         i < total; i += stride) {
        const std::size_t r = i / dim_pad;
        const std::size_t c = i % dim_pad;
        dst[i] = (r < rows && c < dim) ? __float2half_rn(src[r * dim + c]) : __float2half(0.0f);
    }
}

void to_half_padded(const float* src, half* dst, std::size_t rows, std::size_t dim,
                    std::size_t rows_pad, std::size_t dim_pad) {
    const std::size_t total = rows_pad * dim_pad;
    if (total == 0) {
        return;
    }
    const unsigned threads = 256;
    const std::size_t blocks = std::min<std::size_t>((total + threads - 1) / threads, 65535);
    to_half_padded_kernel<<<static_cast<unsigned>(blocks), threads>>>(src, dst, rows, dim,
                                                                      rows_pad, dim_pad);
    CUDA_CHECK_LAUNCH();
}

// D (nq x nx, FP32) = q_norms[q] + x_norms[x] - 2 * Q[q] . X[x] for one query chunk.
// Q is the chunk's FP16 rows (at least q_tiles * BM rows, zero-padded), X is
// the FP16 database (zero-padded to whole BN tiles), both with row stride
// dim_pad (a multiple of 16). Launch with THREADS threads per block and the grid
// from dist_grid().
__global__ void __launch_bounds__(THREADS)
dist_wmma_kernel(const half* __restrict__ Q, const half* __restrict__ X,
                 const float* __restrict__ q_norms, const float* __restrict__ x_norms,
                 float* __restrict__ D, std::size_t nq, std::size_t nx, std::size_t dim_pad,
                 unsigned q_tiles) {
    // The Q/X tiles are only needed during the K loop and the output tile only
    // afterwards, so they share one buffer.
    __shared__ __align__(128) unsigned char smem[kSmemBytes];
    half* s_q = reinterpret_cast<half*>(smem);   // BM x LDS
    half* s_x = s_q + BM * LDS;                  // BN x LDS
    float* s_c = reinterpret_cast<float*>(smem); // BM x LDC

    const int tid = threadIdx.x;
    const int warp = tid / 32;
    const int warp_m = warp / WARPS_N;  // 0..1
    const int warp_n = warp % WARPS_N;  // 0..3
#ifdef V6_QUERY_MAJOR
    // 1-D grid, query tile fastest (see "Block order" at the top).
    const std::size_t q_base = static_cast<std::size_t>(blockIdx.x % q_tiles) * BM;
    const std::size_t x_base = static_cast<std::size_t>(blockIdx.x / q_tiles) * BN;
#else
    (void)q_tiles;
    const std::size_t q_base = static_cast<std::size_t>(blockIdx.y) * BM;
    const std::size_t x_base = static_cast<std::size_t>(blockIdx.x) * BN;
#endif

    wmma::fragment<wmma::accumulator, WM, WN, WK, float> acc[FRAGS_M][FRAGS_N];
#pragma unroll
    for (int i = 0; i < FRAGS_M; ++i)
#pragma unroll
        for (int j = 0; j < FRAGS_N; ++j) wmma::fill_fragment(acc[i][j], 0.0f);

    // Each tile row is BK halves = 64 bytes = 4 x 16-byte vectors.
    constexpr int VECS_PER_ROW = BK * sizeof(half) / sizeof(uint4);  // 4

    for (std::size_t t = 0; t < dim_pad; t += BK) {
        // dim_pad is a multiple of 16, not necessarily of BK: the last step
        // may cover only 16 columns. Columns past dim_pad are filled with zeros.
        // 1. Load the BM x BK slice of Q and the BN x BK slice of X with 16-byte
        //    vector loads. Consecutive threads read consecutive 16-byte pieces
        //    of a row, so each row's 64 bytes come in one coalesced access.
        for (int v = tid; v < BM * VECS_PER_ROW; v += THREADS) {
            const int row = v / VECS_PER_ROW;
            const int col = (v % VECS_PER_ROW) * 8;  // in halves
            uint4 val = make_uint4(0, 0, 0, 0);
            if (t + col < dim_pad) {
                val = *reinterpret_cast<const uint4*>(Q + (q_base + row) * dim_pad + t + col);
            }
            *reinterpret_cast<uint4*>(s_q + row * LDS + col) = val;
        }
        for (int v = tid; v < BN * VECS_PER_ROW; v += THREADS) {
            const int row = v / VECS_PER_ROW;
            const int col = (v % VECS_PER_ROW) * 8;
            uint4 val = make_uint4(0, 0, 0, 0);
            if (t + col < dim_pad) {
                val = *reinterpret_cast<const uint4*>(X + (x_base + row) * dim_pad + t + col);
            }
            *reinterpret_cast<uint4*>(s_x + row * LDS + col) = val;
        }
        __syncthreads();

        // 2. Tensor Core multiply-accumulate: per 16-wide K step, each warp
        //    loads FRAGS_M A fragments and FRAGS_N B fragments and issues
        //    FRAGS_M x FRAGS_N mma_sync calls, reusing every fragment twice.
#pragma unroll
        for (int kk = 0; kk < BK; kk += WK) {
            wmma::fragment<wmma::matrix_a, WM, WN, WK, half, wmma::row_major> a[FRAGS_M];
            wmma::fragment<wmma::matrix_b, WM, WN, WK, half, wmma::col_major> b[FRAGS_N];
#pragma unroll
            for (int i = 0; i < FRAGS_M; ++i) {
                const int row = warp_m * (FRAGS_M * WM) + i * WM;
                wmma::load_matrix_sync(a[i], s_q + row * LDS + kk, LDS);
            }
#pragma unroll
            for (int j = 0; j < FRAGS_N; ++j) {
                const int col = warp_n * (FRAGS_N * WN) + j * WN;
                // s_x[col][k] is X^T[k][col] in column-major order.
                wmma::load_matrix_sync(b[j], s_x + col * LDS + kk, LDS);
            }
#pragma unroll
            for (int i = 0; i < FRAGS_M; ++i)
#pragma unroll
                for (int j = 0; j < FRAGS_N; ++j) wmma::mma_sync(acc[i][j], a[i], b[j], acc[i][j]);
        }
        __syncthreads();  // before the next slice (or s_c) overwrites the tiles
    }

    // 3. Fragment element order is opaque, so stage the dot products through
    //    shared memory, then add the norms and write D with coalesced stores.
#pragma unroll
    for (int i = 0; i < FRAGS_M; ++i) {
#pragma unroll
        for (int j = 0; j < FRAGS_N; ++j) {
            const int row = warp_m * (FRAGS_M * WM) + i * WM;
            const int col = warp_n * (FRAGS_N * WN) + j * WN;
            wmma::store_matrix_sync(s_c + row * LDC + col, acc[i][j], LDC, wmma::mem_row_major);
        }
    }
    __syncthreads();

    for (int e = tid; e < BM * BN; e += THREADS) {
        const int r = e / BN;
        const int c = e % BN;
        const std::size_t q = q_base + r;
        const std::size_t x = x_base + c;
        if (q < nq && x < nx) {
            D[q * nx + x] = q_norms[q] + x_norms[x] - 2.0f * s_c[r * LDC + c];
        }
    }
}

// Number of queries per chunk: a multiple of BM whose distance rows fit in the
// remaining device memory.
std::size_t pick_chunk(std::size_t query_count, std::size_t database_count) {
    const std::size_t all = round_up(query_count, BM);
    if (database_count == 0) {
        return all;
    }
    std::size_t free_bytes = 0;
    std::size_t total_bytes = 0;
    CUDA_CHECK(cudaMemGetInfo(&free_bytes, &total_bytes));
    const std::size_t budget = free_bytes / 10 * 8;  // leave ~20% headroom
    const std::size_t row_bytes = database_count * sizeof(float);
    std::size_t chunk = budget / row_bytes / BM * BM;
    chunk = std::min(chunk, all);
#ifdef V6_QUERY_MAJOR
    // gridDim.x = query tiles * database tiles must fit in 2^31 - 1.
    const std::size_t x_tiles = round_up(database_count, BN) / BN;
    chunk = std::min<std::size_t>(chunk, std::max<std::size_t>(INT_MAX / x_tiles, 1) * BM);
#else
    chunk = std::min<std::size_t>(chunk, static_cast<std::size_t>(65535) * BM);  // gridDim.y
#endif
    return std::max<std::size_t>(chunk, BM);
}

// Launch grid for dist_wmma_kernel over q_tiles query tiles and x_tiles
// database tiles (see "Block order" at the top).
dim3 dist_grid(unsigned q_tiles, std::size_t x_tiles) {
#ifdef V6_QUERY_MAJOR
    return dim3(static_cast<unsigned>(q_tiles * x_tiles));
#else
    return dim3(static_cast<unsigned>(x_tiles), q_tiles);
#endif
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
    if (query_count == 0 || k == 0) {
        return;
    }

    const std::size_t dim_pad = round_up(std::max<std::size_t>(dimension, 1), DIM_ALIGN);
    const std::size_t db_rows_pad = round_up(database_count, BN);
    const std::size_t q_rows_pad = round_up(query_count, BM);
    const std::size_t out_count = query_count * k;

    float* d_f32 = nullptr;  // staging for the FP32 inputs (database, then queries)
    half* d_database = nullptr;
    half* d_queries = nullptr;
    float* d_database_norms = nullptr;
    float* d_query_norms = nullptr;
    int* d_indices = nullptr;
    float* d_topk_dist = nullptr;
    float* d_distances = nullptr;

    CUDA_CHECK(cudaMalloc(&d_database, db_rows_pad * dim_pad * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_queries, q_rows_pad * dim_pad * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_database_norms, std::max<std::size_t>(database_count, 1) * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_query_norms, query_count * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_indices, out_count * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&d_topk_dist, out_count * sizeof(float)));

    // Copy each FP32 input once, take its FP32 norms, convert it to padded
    // FP16, and free the FP32 copy so the distance chunks get that memory.
    const std::size_t db_bytes = database_count * dimension * sizeof(float);
    const std::size_t q_bytes = query_count * dimension * sizeof(float);
    CUDA_CHECK(cudaMalloc(&d_f32, std::max<std::size_t>({db_bytes, q_bytes, sizeof(float)})));

    CUDA_CHECK(cudaMemcpy(d_f32, database, db_bytes, cudaMemcpyHostToDevice));
    row_norms(d_f32, d_database_norms, database_count, dimension);
    to_half_padded(d_f32, d_database, database_count, dimension, db_rows_pad, dim_pad);

    CUDA_CHECK(cudaMemcpy(d_f32, queries, q_bytes, cudaMemcpyHostToDevice));  // same stream: ordered
    row_norms(d_f32, d_query_norms, query_count, dimension);
    to_half_padded(d_f32, d_queries, query_count, dimension, q_rows_pad, dim_pad);

    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaFree(d_f32));

    const std::size_t chunk = pick_chunk(query_count, database_count);
    CUDA_CHECK(cudaMalloc(&d_distances, std::max<std::size_t>(chunk * database_count, 1) * sizeof(float)));

    for (std::size_t q0 = 0; q0 < query_count; q0 += chunk) {
        const std::size_t rows = std::min(chunk, query_count - q0);

        if (database_count > 0) {
            // q0 is a multiple of BM, so this chunk's padded rows exist in d_queries.
            const unsigned q_tiles = static_cast<unsigned>(round_up(rows, BM) / BM);
            dist_wmma_kernel<<<dist_grid(q_tiles, db_rows_pad / BN), THREADS>>>(
                d_queries + q0 * dim_pad, d_database, d_query_norms + q0, d_database_norms,
                d_distances, rows, database_count, dim_pad, q_tiles);
            CUDA_CHECK_LAUNCH();
        }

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
