#include "search.h"

#include <algorithm>
#include <climits>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <cstdlib>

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
//
// Fused top-k (-DV6_FUSED, bench_v6f). For k <= kFusedMaxK the distance matrix
// is never written: each block owns one 64-query tile and one contiguous
// segment of database tiles, computes each tile's distances with the same
// Tensor Core code, and keeps every query's k best (distance, index) pairs in
// registers (lane j of a warp holds slot j of a row's sorted list). Each block
// writes its rows' lists to a small partial buffer, queries x (segments * k),
// and topk_rows_device() picks the final k from it. Blocks are ordered query
// tile fastest, as in v6q, so blocks running together share database tiles in
// L2. Larger k falls back to the v6q path.

#if defined(V6_FUSED) && !defined(V6_QUERY_MAJOR)
#define V6_QUERY_MAJOR  // the k > kFusedMaxK fallback uses the v6q block order
#endif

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

// Dot products of one BM x BN tile: s_c[r][c] = Q[q_base + r] . X[x_base + c],
// for r < BM, c < BN (s_c is BM x LDC floats). smem holds the Q/X K-slices
// during the K loop and s_c afterwards (they alias). Q and X are zero-padded,
// so no bounds checks are needed. Ends with __syncthreads(): s_c is ready.
// The caller must make sure no thread still reads s_c from a previous tile.
__device__ __forceinline__ void tile_dots(const half* __restrict__ Q, const half* __restrict__ X,
                                          std::size_t q_base, std::size_t x_base,
                                          std::size_t dim_pad, unsigned char* smem) {
    half* s_q = reinterpret_cast<half*>(smem);   // BM x LDS
    half* s_x = s_q + BM * LDS;                  // BN x LDS
    float* s_c = reinterpret_cast<float*>(smem); // BM x LDC

    const int tid = threadIdx.x;
    const int warp = tid / 32;
    const int warp_m = warp / WARPS_N;  // 0..1
    const int warp_n = warp % WARPS_N;  // 0..3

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
    //    shared memory; the caller reads them row by row from s_c.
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
    const int tid = threadIdx.x;
#ifdef V6_QUERY_MAJOR
    // 1-D grid, query tile fastest (see "Block order" at the top).
    const std::size_t q_base = static_cast<std::size_t>(blockIdx.x % q_tiles) * BM;
    const std::size_t x_base = static_cast<std::size_t>(blockIdx.x / q_tiles) * BN;
#else
    (void)q_tiles;
    const std::size_t q_base = static_cast<std::size_t>(blockIdx.y) * BM;
    const std::size_t x_base = static_cast<std::size_t>(blockIdx.x) * BN;
#endif

    tile_dots(Q, X, q_base, x_base, dim_pad, smem);
    const float* s_c = reinterpret_cast<const float*>(smem);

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

// Number of queries per chunk whose distance rows fit in the remaining device
// memory: a multiple of BM, or fewer than BM rows if not even BM rows fit
// (then chunks start at any query, and d_queries has BM spare rows so the last
// query tile can be read in full; see search()). The environment variable
// V6_MAX_CHUNK_ROWS caps the chunk, so tests can force small chunks.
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
    std::size_t chunk = budget / row_bytes;
    if (chunk == 0) {
        std::fprintf(stderr, "v6: one distance row (%zu bytes) does not fit in device memory\n",
                     row_bytes);
        std::exit(EXIT_FAILURE);
    }
    if (const char* cap = std::getenv("V6_MAX_CHUNK_ROWS")) {
        const std::size_t rows = std::strtoull(cap, nullptr, 10);
        if (rows > 0) {
            chunk = std::min(chunk, rows);
        }
    }
    chunk = std::min(chunk, all);
#ifdef V6_QUERY_MAJOR
    // gridDim.x = query tiles * database tiles must fit in 2^31 - 1.
    const std::size_t x_tiles = round_up(database_count, BN) / BN;
    chunk = std::min<std::size_t>(chunk, std::max<std::size_t>(INT_MAX / x_tiles, 1) * BM);
#else
    chunk = std::min<std::size_t>(chunk, static_cast<std::size_t>(65535) * BM);  // gridDim.y
#endif
    return chunk >= BM ? chunk / BM * BM : chunk;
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

#ifdef V6_FUSED
constexpr int kFusedMaxK = 32;              // one list slot per lane
constexpr int ROWS_PER_WARP = BM / (THREADS / 32);  // 8
constexpr int CANDS_PER_LANE = BN / 32;             // 4

// Same total order as topk.cu: by distance, then by index.
__device__ __forceinline__ bool better(float da, int ia, float db, int ib) {
    return da < db || (da == db && ia < ib);
}

// Insert (cd, ci) into the warp's sorted list (lane j holds slot j, j < k).
// No change if the candidate is not better than slot k - 1.
__device__ __forceinline__ void list_insert(float& sd, int& si, float cd, int ci, int k,
                                            int lane) {
    // Slots better than the candidate form a prefix of the sorted list.
    const unsigned before = __ballot_sync(0xffffffffu, lane < k && better(sd, si, cd, ci));
    const int p = __popc(before);
    const float up_d = __shfl_up_sync(0xffffffffu, sd, 1);
    const int up_i = __shfl_up_sync(0xffffffffu, si, 1);
    if (p < k) {
        if (lane == p) {
            sd = cd;
            si = ci;
        } else if (lane > p && lane < k) {
            sd = up_d;
            si = up_i;
        }
    }
}

// Block b handles query tile b % q_tiles and database tiles
// [seg * tiles_per_seg, min((seg + 1) * tiles_per_seg, x_tiles)), seg = b / q_tiles.
// Writes, for each real query q of the tile, its k best pairs of the segment to
// part_d/part_i[q * (segs * k) + seg * k + r], sorted; missing slots get
// (+inf, -1). Requires k <= kFusedMaxK and nx <= INT_MAX.
__global__ void __launch_bounds__(THREADS)
fused_topk_kernel(const half* __restrict__ Q, const half* __restrict__ X,
                  const float* __restrict__ q_norms, const float* __restrict__ x_norms,
                  std::size_t nq, std::size_t nx, std::size_t dim_pad,
                  unsigned q_tiles, unsigned tiles_per_seg, unsigned x_tiles, unsigned segs,
                  int k, float* __restrict__ part_d, int* __restrict__ part_i) {
    __shared__ __align__(128) unsigned char smem[kSmemBytes];
    const float* s_c = reinterpret_cast<const float*>(smem);

    const int lane = threadIdx.x % 32;
    const int warp = threadIdx.x / 32;
    const std::size_t q_base = static_cast<std::size_t>(blockIdx.x % q_tiles) * BM;
    const unsigned seg = blockIdx.x / q_tiles;
    const unsigned tile_begin = seg * tiles_per_seg;
    const unsigned tile_end = min(tile_begin + tiles_per_seg, x_tiles);

    // This warp's rows: warp * ROWS_PER_WARP + rr. Lists start empty.
    float sd[ROWS_PER_WARP];
    int si[ROWS_PER_WARP];
    float qn[ROWS_PER_WARP];
#pragma unroll
    for (int rr = 0; rr < ROWS_PER_WARP; ++rr) {
        sd[rr] = INFINITY;
        si[rr] = INT_MAX;
        const std::size_t q = q_base + warp * ROWS_PER_WARP + rr;
        qn[rr] = q < nq ? q_norms[q] : 0.0f;
    }

    for (unsigned tile = tile_begin; tile < tile_end; ++tile) {
        const std::size_t x_base = static_cast<std::size_t>(tile) * BN;
        __syncthreads();  // every warp is done reading the previous tile's s_c
        tile_dots(Q, X, q_base, x_base, dim_pad, smem);

        // Lane's candidates: columns lane + 32 * j. Their norms are the same for
        // every row, so load them once per tile.
        float xn[CANDS_PER_LANE];
        bool valid[CANDS_PER_LANE];
#pragma unroll
        for (int j = 0; j < CANDS_PER_LANE; ++j) {
            const std::size_t x = x_base + lane + 32 * j;
            valid[j] = x < nx;
            xn[j] = valid[j] ? x_norms[x] : 0.0f;
        }

#pragma unroll
        for (int rr = 0; rr < ROWS_PER_WARP; ++rr) {
            const int r = warp * ROWS_PER_WARP + rr;
            if (q_base + r >= nq) {
                continue;  // padded query row (warp-uniform)
            }
            float thr_d = __shfl_sync(0xffffffffu, sd[rr], k - 1);
            int thr_i = __shfl_sync(0xffffffffu, si[rr], k - 1);
#pragma unroll
            for (int j = 0; j < CANDS_PER_LANE; ++j) {
                const int c = lane + 32 * j;
                // Same expression as dist_wmma_kernel, so the values match v6.
                const float d = qn[rr] + xn[j] - 2.0f * s_c[r * LDC + c];
                const int xi = static_cast<int>(x_base + c);
                unsigned m = __ballot_sync(0xffffffffu, valid[j] && better(d, xi, thr_d, thr_i));
                while (m) {
                    const int src = __ffs(m) - 1;
                    m &= m - 1;
                    const float cd = __shfl_sync(0xffffffffu, d, src);
                    const int ci = __shfl_sync(0xffffffffu, xi, src);
                    list_insert(sd[rr], si[rr], cd, ci, k, lane);
                    thr_d = __shfl_sync(0xffffffffu, sd[rr], k - 1);
                    thr_i = __shfl_sync(0xffffffffu, si[rr], k - 1);
                }
            }
        }
    }

#pragma unroll
    for (int rr = 0; rr < ROWS_PER_WARP; ++rr) {
        const std::size_t q = q_base + warp * ROWS_PER_WARP + rr;
        if (q < nq && lane < k) {
            const std::size_t o = q * (static_cast<std::size_t>(segs) * k) +
                                  static_cast<std::size_t>(seg) * k + lane;
            const bool empty = si[rr] == INT_MAX;
            part_d[o] = empty ? INFINITY : sd[rr];
            part_i[o] = empty ? -1 : si[rr];
        }
    }
}

// out_idx[q][r] = part_i[q][col[q][r]]: map the merge's chosen columns back to
// database indices (in place: col and out_idx are the same array).
__global__ void gather_kernel(int* __restrict__ idx, const int* __restrict__ part_i,
                              std::size_t nq, std::size_t cols, std::size_t k) {
    const std::size_t o = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (o >= nq * k) {
        return;
    }
    const int col = idx[o];
    idx[o] = col < 0 ? -1 : part_i[(o / k) * cols + col];
}

// Fused path: distances and per-segment top-k in one kernel, then the merge.
// d_indices / d_topk_dist receive the final nq x k results.
void fused_search(const half* d_queries, const half* d_database, const float* d_query_norms,
                  const float* d_database_norms, std::size_t nq, std::size_t nx,
                  std::size_t dim_pad, std::size_t k, int* d_indices, float* d_topk_dist) {
    int device = 0;
    int sms = 1;
    CUDA_CHECK(cudaGetDevice(&device));
    CUDA_CHECK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, device));

    // About 8 waves of 2 resident blocks per SM, split between query tiles and
    // database segments; small batches get more (shorter) segments.
    const std::size_t q_tiles = round_up(nq, BM) / BM;
    const std::size_t x_tiles = round_up(nx, BN) / BN;
    const std::size_t target_blocks = static_cast<std::size_t>(sms) * 2 * 8;
    std::size_t segs = std::min(x_tiles, std::max<std::size_t>(1, (target_blocks + q_tiles - 1) / q_tiles));
    const std::size_t tiles_per_seg = (x_tiles + segs - 1) / segs;
    segs = (x_tiles + tiles_per_seg - 1) / tiles_per_seg;  // no empty segments
    if (nx > static_cast<std::size_t>(INT_MAX) || q_tiles * segs > static_cast<std::size_t>(INT_MAX)) {
        std::fprintf(stderr, "v6f: problem too large (N=%zu, %zu query tiles x %zu segments)\n",
                     nx, q_tiles, segs);
        std::exit(EXIT_FAILURE);
    }

    const std::size_t cols = segs * k;
    float* d_part_d = nullptr;
    int* d_part_i = nullptr;
    CUDA_CHECK(cudaMalloc(&d_part_d, nq * cols * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_part_i, nq * cols * sizeof(int)));

    fused_topk_kernel<<<static_cast<unsigned>(q_tiles * segs), THREADS>>>(
        d_queries, d_database, d_query_norms, d_database_norms, nq, nx, dim_pad,
        static_cast<unsigned>(q_tiles), static_cast<unsigned>(tiles_per_seg),
        static_cast<unsigned>(x_tiles), static_cast<unsigned>(segs), static_cast<int>(k),
        d_part_d, d_part_i);
    CUDA_CHECK_LAUNCH();

    // Merge: columns are segment-major and each segment's list is sorted by
    // (distance, index), so the smaller-column tie-break equals smaller index.
    topk_rows_device(d_part_d, nq, cols, k, d_indices, d_topk_dist);
    const unsigned threads = 256;
    gather_kernel<<<static_cast<unsigned>((nq * k + threads - 1) / threads), threads>>>(
        d_indices, d_part_i, nq, cols, k);
    CUDA_CHECK_LAUNCH();

    CUDA_CHECK(cudaFree(d_part_i));
    CUDA_CHECK(cudaFree(d_part_d));
}
#endif  // V6_FUSED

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
    // BM spare zero rows: a chunk of fewer than BM queries may start at any
    // query, and its kernel reads one whole query tile (see pick_chunk).
    const std::size_t q_rows_alloc = q_rows_pad + BM;
    CUDA_CHECK(cudaMalloc(&d_queries, q_rows_alloc * dim_pad * sizeof(half)));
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
    to_half_padded(d_f32, d_queries, query_count, dimension, q_rows_alloc, dim_pad);

    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaFree(d_f32));

#ifdef V6_FUSED
    if (k <= static_cast<std::size_t>(kFusedMaxK) && database_count > 0) {
        fused_search(d_queries, d_database, d_query_norms, d_database_norms, query_count,
                     database_count, dim_pad, k, d_indices, d_topk_dist);
    } else
#endif
    {
    const std::size_t chunk = pick_chunk(query_count, database_count);
    // Only real queries get a distance row (the kernel never writes padded rows).
    const std::size_t chunk_rows = std::min(chunk, query_count);
    CUDA_CHECK(cudaMalloc(&d_distances,
                          std::max<std::size_t>(chunk_rows * database_count, 1) * sizeof(float)));

    for (std::size_t q0 = 0; q0 < query_count; q0 += chunk) {
        const std::size_t rows = std::min(chunk, query_count - q0);

        if (database_count > 0) {
            // Either q0 is a multiple of BM, or rows < BM and q_tiles = 1: in both
            // cases the q_tiles * BM rows read from q0 exist in d_queries.
            const unsigned q_tiles = static_cast<unsigned>(round_up(rows, BM) / BM);
            dist_wmma_kernel<<<dist_grid(q_tiles, db_rows_pad / BN), THREADS>>>(
                d_queries + q0 * dim_pad, d_database, d_query_norms + q0, d_database_norms,
                d_distances, rows, database_count, dim_pad, q_tiles);
            CUDA_CHECK_LAUNCH();
        }

        topk_rows_device(d_distances, rows, database_count, k,
                         d_indices + q0 * k, d_topk_dist + q0 * k);
    }
    }  // unfused path (v6, v6q, and v6f for k > kFusedMaxK)

    CUDA_CHECK(cudaMemcpy(neighbor_indices, d_indices, out_count * sizeof(int),
                          cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(squared_l2_distances, d_topk_dist, out_count * sizeof(float),
                          cudaMemcpyDeviceToHost));

    CUDA_CHECK(cudaFree(d_distances));  // nullptr on the fused path
    CUDA_CHECK(cudaFree(d_topk_dist));
    CUDA_CHECK(cudaFree(d_indices));
    CUDA_CHECK(cudaFree(d_query_norms));
    CUDA_CHECK(cudaFree(d_database_norms));
    CUDA_CHECK(cudaFree(d_queries));
    CUDA_CHECK(cudaFree(d_database));
}
