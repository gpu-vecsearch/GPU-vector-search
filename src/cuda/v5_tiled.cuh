#pragma once

// Private V5 helpers, included inside v5_fused.cu's anonymous namespace.
// The norm and register-blocked GEMM loops are adapted from the team's V4
// implementation: src/cuda/v4_tiled.cu, dist_regtile_kernel, revision a16c631.
// V4 is unchanged. V5 replaces its global distance stores with shared-memory
// top-k selection across multiple database tiles, then uses the existing merge.
// Shared-selection version passed job 138523. Warp-register selection below
// passed full-Ada correctness and sanitizer checks in job 138662.

__global__ void v5_norms_kernel(const float* matrix, float* norms,
                                std::size_t rows, std::size_t dimension) {
    const unsigned lane = threadIdx.x % 32;
    const std::size_t row = (static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x) / 32;
    if (row < rows) {  // Uniform across the entire warp.
        float sum = 0.0f;
        for (std::size_t d = lane; d < dimension; d += 32) {
            const float value = matrix[row * dimension + d];
            sum += value * value;
        }
        for (int offset = 16; offset > 0; offset /= 2) {
            sum += __shfl_down_sync(0xffffffffu, sum, offset);
        }
        if (lane == 0) norms[row] = sum;
    }
}

void v5_row_norms(const float* matrix, float* norms, std::size_t rows, std::size_t dimension) {
    v5_norms_kernel<<<static_cast<unsigned>((rows + 7) / 8), 256>>>(matrix, norms, rows, dimension);
    check_cuda(cudaGetLastError(), "launch tiled row norms");
}

// Sorting is private to one warp and one query. Each lane owns ranks
// lane + 32*slot. Small strides exchange lanes with shuffle; larger strides
// exchange this lane's registers. Compile-time stages avoid dynamic indexing
// of the register arrays. All lanes execute every shuffle in an active row.
template <int STRIDE, int SIZE, bool DESCENDING, int SLOTS>
__device__ __forceinline__ void v5_warp_stage(float (&values)[SLOTS], int (&indices)[SLOTS]) {
    // Blocks have x=16: a warp spans two y rows.
    const int warp_lane = (threadIdx.y * 16 + threadIdx.x) % 32;
    float next_values[SLOTS];
    int next_indices[SLOTS];
    #pragma unroll
    for (int slot = 0; slot < SLOTS; ++slot) {
        float other_value;
        int other_index;
        if constexpr (STRIDE < 32) {
            other_value = __shfl_xor_sync(0xffffffffu, values[slot], STRIDE);
            other_index = __shfl_xor_sync(0xffffffffu, indices[slot], STRIDE);
        } else {
            other_value = values[slot ^ (STRIDE / 32)];
            other_index = indices[slot ^ (STRIDE / 32)];
        }
        const int rank = warp_lane + 32 * slot;
        // SIZE=0 means an ascending bitonic merge, rather than a sort stage.
        const bool ascending = SIZE == 0 ? true : (((rank & SIZE) == 0) != DESCENDING);
        const bool want_smaller = ((rank & STRIDE) == 0) == ascending;
        const bool replace = want_smaller
            ? precedes(other_value, other_index, values[slot], indices[slot])
            : precedes(values[slot], indices[slot], other_value, other_index);
        next_values[slot] = replace ? other_value : values[slot];
        next_indices[slot] = replace ? other_index : indices[slot];
    }
    #pragma unroll
    for (int slot = 0; slot < SLOTS; ++slot) {
        values[slot] = next_values[slot];
        indices[slot] = next_indices[slot];
    }
}

template <int SIZE, int STRIDE>
__device__ __forceinline__ void v5_sort_new_tile(float (&values)[2], int (&indices)[2]) {
    v5_warp_stage<STRIDE, SIZE, true>(values, indices);
    if constexpr (STRIDE > 1) v5_sort_new_tile<SIZE, STRIDE / 2>(values, indices);
    else if constexpr (SIZE < 64) v5_sort_new_tile<SIZE * 2, SIZE>(values, indices);
}

template <int STRIDE, int SLOTS>
__device__ __forceinline__ void v5_warp_merge(float (&values)[SLOTS], int (&indices)[SLOTS]) {
    v5_warp_stage<STRIDE, 0, false>(values, indices);
    if constexpr (STRIDE > 1) v5_warp_merge<STRIDE / 2>(values, indices);
}

// Ask the compiler to fit two blocks per SM (caps registers at 128/thread for
// 256-thread blocks). Tuning job 138929 on full-size Ada: at k=10 this cut
// B=10000 latency from 894.6 to 651.5 ms; k=100 (128-thread blocks) unchanged.
// Override with -DV5_MIN_BLOCKS=1 to restore the uncapped allocation.
#ifndef V5_MIN_BLOCKS
#define V5_MIN_BLOCKS 2
#endif

// V4 parameters: BN=64, BK=16, TM=TN=4. BM is 8/16/32/64 queries.
// WORK is twice a power-of-two bucket >= max(k,64): 128/256/512.
// [first half ascending old top-k, second half descending new tile] is
// bitonic, so log2(WORK) comparator stages retain the new exact top-k.
// chunk_vectors (a multiple of 64) is chosen at run time by the host. Longer
// chunks restart top-k less often, so far fewer tiles trigger selection.
template <int BM, int WORK>
__global__ void __launch_bounds__(4 * BM, V5_MIN_BLOCKS)
v5_tiled_chunks(const float* queries, const float* database,
                const float* query_norms, const float* database_norms,
                std::size_t query_count, std::size_t database_count,
                std::size_t dimension, std::size_t chunks, std::size_t chunk_vectors, int k,
                float* partial_distances, int* partial_indices) {
    constexpr int BN = 64, BK = 16, TM = 4, TN = 4;
    constexpr int RX = BN / TN, RY = BM / TM;
    constexpr int THREADS = RX * RY;
    constexpr int STRIDE = BM + 1;
    static_assert(BM >= 8 && WORK >= 128, "invalid V5 tile");
    __shared__ float s_q[BK][BM + 1];
    __shared__ float s_x[BK][BN + 1];
    __shared__ unsigned active[BM];
    extern __shared__ float selection[];
    float* best = selection;
    int* ids = reinterpret_cast<int*>(selection + STRIDE * (k + BN));
    const int tx = threadIdx.x, ty = threadIdx.y;
    const int tid = ty * RX + tx;
    const std::size_t q_base = static_cast<std::size_t>(blockIdx.y) * BM;
    const std::size_t chunk = blockIdx.x;
    const std::size_t begin = chunk * chunk_vectors;
    const std::size_t end = (begin + chunk_vectors < database_count) ? begin + chunk_vectors : database_count;

    // Rank-major padded layout also makes warp-per-query rank reads conflict-free.
    for (int e = tid; e < BM * k; e += THREADS) {
        const int slot = (e / BM) * STRIDE + e % BM;
        best[slot] = CUDART_INF_F;
        ids[slot] = INT_MAX;
    }
    __syncthreads();

    for (std::size_t x_base = begin; x_base < end; x_base += BN) {
        float dot[TM][TN];
        #pragma unroll
        for (int a = 0; a < TM; ++a) {
            #pragma unroll
            for (int b = 0; b < TN; ++b) dot[a][b] = 0.0f;
        }
        for (std::size_t t = 0; t < dimension; t += BK) {
            // Same transposed/padded loads and register blocking as V4.
            for (int e = tid; e < BM * BK; e += THREADS) {
                const int row = e / BK, d = e % BK;
                const std::size_t q = q_base + row;
                s_q[d][row] = (q < query_count && t + d < dimension) ?
                    queries[q * dimension + t + d] : 0.0f;
            }
            for (int e = tid; e < BN * BK; e += THREADS) {
                const int col = e / BK, d = e % BK;
                const std::size_t x = x_base + col;
                s_x[d][col] = (x < end && t + d < dimension) ?
                    database[x * dimension + t + d] : 0.0f;
            }
            __syncthreads();
            #pragma unroll
            for (int d = 0; d < BK; ++d) {
                float q_value[TM], x_value[TN];
                #pragma unroll
                for (int a = 0; a < TM; ++a) q_value[a] = s_q[d][ty + a * RY];
                #pragma unroll
                for (int b = 0; b < TN; ++b) x_value[b] = s_x[d][tx + b * RX];
                #pragma unroll
                for (int a = 0; a < TM; ++a) {
                    #pragma unroll
                    for (int b = 0; b < TN; ++b) dot[a][b] += q_value[a] * x_value[b];
                }
            }
            __syncthreads();
        }

        // V4 writes these results to D in global memory. V5 writes only this
        // tile into shared memory and selects before advancing to the next tile.
        bool thread_has_candidate = false;
        #pragma unroll
        for (int a = 0; a < TM; ++a) {
            const int row = ty + a * RY;
            const std::size_t q = q_base + row;
            const float cutoff = best[(k - 1) * STRIDE + row];
            const int cutoff_index = ids[(k - 1) * STRIDE + row];
            bool any = false;
            #pragma unroll
            for (int b = 0; b < TN; ++b) {
                const int col = tx + b * RX;
                const std::size_t x = x_base + col;
                const int slot = (k + col) * STRIDE + row;
                best[slot] = CUDART_INF_F;
                ids[slot] = INT_MAX;
                if (q < query_count && x < end) {
                    const float distance = query_norms[q] + database_norms[x] - 2.0f * dot[a][b];
                    // Exact rejection: k retained candidates already precede
                    // anything that cannot beat the previous list's worst.
                    if (precedes(distance, static_cast<int>(x), cutoff, cutoff_index)) {
                        best[slot] = distance;
                        ids[slot] = static_cast<int>(x);
                        any = true;
                    }
                }
            }
            // A warp contains two ty rows of 16 threads; all 32 threads take
            // this ballot. Each row's tx=0 writer publishes its activity bit.
            const unsigned mask = __ballot_sync(0xffffffffu, any);
            if (tx == 0) active[row] = (mask >> ((ty & 1) * 16)) & 0xffffu;
            thread_has_candidate = thread_has_candidate || any;
        }
        if (!__syncthreads_or(thread_has_candidate)) continue;

        // One warp owns a query during selection. Only k old entries and
        // 64 new candidates live in shared memory; sorting/merge stages use
        // registers and shuffles, with no full-block barriers between stages.
        for (int row = tid / 32; row < BM; row += THREADS / 32) {
            if (active[row]) {
                const int lane = tid % 32;
                float incoming[2];
                int incoming_ids[2];
                #pragma unroll
                for (int slot = 0; slot < 2; ++slot) {
                    const int shared_slot = (k + lane + 32 * slot) * STRIDE + row;
                    incoming[slot] = best[shared_slot];
                    incoming_ids[slot] = ids[shared_slot];
                }
                v5_sort_new_tile<2, 1>(incoming, incoming_ids);
                constexpr int SLOTS = WORK / 32;
                constexpr int HALF_SLOTS = SLOTS / 2;
                float values[SLOTS];
                int indices[SLOTS];
                #pragma unroll
                for (int slot = 0; slot < SLOTS; ++slot) {
                    const int rank = lane + 32 * slot;
                    values[slot] = CUDART_INF_F;
                    indices[slot] = INT_MAX;
                    if (slot < HALF_SLOTS && rank < k) {
                        values[slot] = best[rank * STRIDE + row];
                        indices[slot] = ids[rank * STRIDE + row];
                    }
                    // Descending half: infinity padding followed by the
                    // descending 64-entry incoming tile.
                    if constexpr (SLOTS >= 4) {
                        if (slot >= SLOTS - 2) {
                            values[slot] = incoming[slot - (SLOTS - 2)];
                            indices[slot] = incoming_ids[slot - (SLOTS - 2)];
                        }
                    }
                }
                v5_warp_merge<WORK / 2>(values, indices);
                // Finish all shared reads before any lane overwrites retained
                // entries that another lane may still be loading.
                __syncwarp();
                #pragma unroll
                for (int slot = 0; slot < SLOTS; ++slot) {
                    const int rank = lane + 32 * slot;
                    if (rank < k) {
                        best[rank * STRIDE + row] = values[slot];
                        ids[rank * STRIDE + row] = indices[slot];
                    }
                }
            }
        }
        __syncthreads();  // Publish every query's retained list before GEMM.

    }

    for (int e = tid; e < BM * k; e += THREADS) {
        const int row = e % BM, rank = e / BM;
        const std::size_t q = q_base + row;
        if (q < query_count) {
            const std::size_t output = (q * chunks + chunk) * k + rank;
            partial_distances[output] = best[rank * STRIDE + row];
            partial_indices[output] = ids[rank * STRIDE + row];
        }
    }
}

// Query rows per block. Large k needs more retained entries per query, so BM is
// capped to bound shared storage; small batches use smaller tiles to reduce
// padding. The host also uses this to size the grid when choosing chunk length.
int v5_query_tile(int k, std::size_t query_count) {
    const int cap = k <= 64 ? 64 : (k <= 128 ? 32 : 16);
    int bm = query_count > 32 ? 64 : (query_count > 16 ? 32 : (query_count > 8 ? 16 : 8));
    return bm < cap ? bm : cap;
}

template <int BM, int WORK>
void v5_launch_tile(const float* queries, const float* database,
                    const float* query_norms, const float* database_norms,
                    std::size_t query_count, std::size_t database_count,
                    std::size_t dimension, std::size_t chunks, std::size_t chunk_vectors, int k,
                    float* partial_distances, int* partial_indices) {
    // Allocate only k retained + 64 incoming entries per query. At BM=64,
    // k=10 this is 38,480 bytes of dynamic selection storage.
    const int shared_bytes = (BM + 1) * (k + 64) * (sizeof(float) + sizeof(int));
    check_cuda(cudaFuncSetAttribute(v5_tiled_chunks<BM, WORK>,
                cudaFuncAttributeMaxDynamicSharedMemorySize, shared_bytes), "configure tiled shared memory");
    // Prefer the largest shared-memory carveout so more than one block can
    // stay resident when registers allow it.
    check_cuda(cudaFuncSetAttribute(v5_tiled_chunks<BM, WORK>,
                cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared),
               "configure shared-memory carveout");
    const dim3 threads(16, BM / 4);
    const dim3 grid(static_cast<unsigned>(chunks), static_cast<unsigned>((query_count + BM - 1) / BM));
    v5_tiled_chunks<BM, WORK><<<grid, threads, shared_bytes>>>(
        queries, database, query_norms, database_norms, query_count, database_count,
        dimension, chunks, chunk_vectors, k, partial_distances, partial_indices);
    check_cuda(cudaGetLastError(), "launch V4-derived fused tiles");
}

template <int WORK>
void v5_choose_query_tile(const float* queries, const float* database,
                          const float* query_norms, const float* database_norms,
                          std::size_t query_count, std::size_t database_count,
                          std::size_t dimension, std::size_t chunks, std::size_t chunk_vectors, int k,
                          float* partial_distances, int* partial_indices) {
    const int bm = v5_query_tile(k, query_count);
    if constexpr (WORK == 128) {
        if (bm == 64) {
            v5_launch_tile<64, WORK>(queries, database, query_norms, database_norms, query_count,
                database_count, dimension, chunks, chunk_vectors, k, partial_distances, partial_indices);
            return;
        }
    }
    if constexpr (WORK <= 256) {
        if (bm == 32) {
            v5_launch_tile<32, WORK>(queries, database, query_norms, database_norms, query_count,
                database_count, dimension, chunks, chunk_vectors, k, partial_distances, partial_indices);
            return;
        }
    }
    if (bm == 16) {
        v5_launch_tile<16, WORK>(queries, database, query_norms, database_norms, query_count,
            database_count, dimension, chunks, chunk_vectors, k, partial_distances, partial_indices);
    } else {
        v5_launch_tile<8, WORK>(queries, database, query_norms, database_norms, query_count,
            database_count, dimension, chunks, chunk_vectors, k, partial_distances, partial_indices);
    }
}

void v5_launch_tiled(const float* queries, const float* database,
                     const float* query_norms, const float* database_norms,
                     std::size_t query_count, std::size_t database_count,
                     std::size_t dimension, std::size_t chunks, std::size_t chunk_vectors, int k,
                     float* partial_distances, int* partial_indices) {
    if (k <= 64) {
        v5_choose_query_tile<128>(queries, database, query_norms, database_norms, query_count,
            database_count, dimension, chunks, chunk_vectors, k, partial_distances, partial_indices);
    } else if (k <= 128) {
        v5_choose_query_tile<256>(queries, database, query_norms, database_norms, query_count,
            database_count, dimension, chunks, chunk_vectors, k, partial_distances, partial_indices);
    } else {
        v5_choose_query_tile<512>(queries, database, query_norms, database_norms, query_count,
            database_count, dimension, chunks, chunk_vectors, k, partial_distances, partial_indices);
    }
}
