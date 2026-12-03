#pragma once

// Private V5 helpers, included inside v5_fused.cu's anonymous namespace.
// The norm and register-blocked GEMM loops are adapted from the team's V4
// implementation: src/cuda/v4_tiled.cu, dist_regtile_kernel, revision a16c631.
// V4 is unchanged. V5 replaces its global distance stores with shared-memory
// top-k selection across multiple database tiles, then uses the existing merge.
// GPU correctness and performance validation of this new path are pending.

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

// Each comparator owns both slots of a disjoint pair in one sorting stage.
// A full-block barrier separates stages; distance/index always travel together.
__device__ __forceinline__ void v5_exchange(float* values, int* indices, int left, int right, bool ascending) {
    const float ld = values[left], rd = values[right];
    const int li = indices[left], ri = indices[right];
    const bool swap = ascending ? precedes(rd, ri, ld, li) : precedes(ld, li, rd, ri);
    if (swap) {
        values[left] = rd;
        indices[left] = ri;
        values[right] = ld;
        indices[right] = li;
    }
}

// V4 parameters: BN=64, BK=16, TM=TN=4. BM is 8/16/32/64 queries.
// WORK is twice a power-of-two bucket >= max(k,64): 128/256/512.
// [first half ascending old top-k, second half descending new tile] is
// bitonic, so log2(WORK) comparator stages retain the new exact top-k.
template <int BM, int WORK>
__global__ void v5_tiled_chunks(const float* queries, const float* database,
                                const float* query_norms, const float* database_norms,
                                std::size_t query_count, std::size_t database_count,
                                std::size_t dimension, std::size_t chunks, int k,
                                float* partial_distances, int* partial_indices) {
    constexpr int BN = 64, BK = 16, TM = 4, TN = 4;
    constexpr int RX = BN / TN, RY = BM / TM;
    constexpr int THREADS = RX * RY;
    constexpr int NEW_BASE = WORK - BN;
    constexpr int STRIDE = BM + 1;
    static_assert(BM >= 8 && WORK >= 128, "invalid V5 tile");
    __shared__ float s_q[BK][BM + 1];
    __shared__ float s_x[BK][BN + 1];
    __shared__ unsigned active[BM];
    extern __shared__ float selection[];
    float* best = selection;
    int* ids = reinterpret_cast<int*>(selection + STRIDE * WORK);
    const int tx = threadIdx.x, ty = threadIdx.y;
    const int tid = ty * RX + tx;
    const std::size_t q_base = static_cast<std::size_t>(blockIdx.y) * BM;
    const std::size_t chunk = blockIdx.x;
    const std::size_t begin = chunk * chunk_size;
    const std::size_t end = (begin + chunk_size < database_count) ? begin + chunk_size : database_count;

    // Rank-major padded layout also makes warp-per-query rank reads conflict-free.
    for (int e = tid; e < BM * WORK; e += THREADS) {
        const int slot = (e / BM) * STRIDE + e % BM;
        best[slot] = CUDART_INF_F;
        ids[slot] = INT_MAX;
    }
    __syncthreads();

    for (std::size_t x_base = begin; x_base < end; x_base += BN) {
        // Preserve only ranks [0,k) from the previous tile; clear all other
        // slots, including padding before the new descending 64-entry list.
        for (int e = tid; e < BM * WORK; e += THREADS) {
            if (e / BM >= k) {
                const int slot = (e / BM) * STRIDE + e % BM;
                best[slot] = CUDART_INF_F;
                ids[slot] = INT_MAX;
            }
        }
        __syncthreads();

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
                const int slot = (NEW_BASE + col) * STRIDE + row;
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

        // Sort the new tile descending. Any +inf padding precedes its finite
        // values; earlier padding in the second half is also +inf, so that
        // entire half is descending. All lanes reach every block barrier.
        for (int size = 2; size <= BN; size *= 2) {
            for (int stride = size / 2; stride > 0; stride /= 2) {
                for (int row = tid / 32; row < BM; row += THREADS / 32) {
                    if (active[row]) {  // Uniform branch within each warp.
                        for (int col = tid % 32; col < BN; col += 32) {
                            const int peer = col ^ stride;
                            if (peer > col) {
                                v5_exchange(best, ids, (NEW_BASE + col) * STRIDE + row,
                                    (NEW_BASE + peer) * STRIDE + row, (col & size) != 0);
                            }
                        }
                    }
                }
                __syncthreads();
            }
        }
        // Merge the ascending retained half with the descending new half.
        for (int stride = WORK / 2; stride > 0; stride /= 2) {
            for (int row = tid / 32; row < BM; row += THREADS / 32) {
                if (active[row]) {
                    for (int rank = tid % 32; rank < WORK; rank += 32) {
                        const int peer = rank ^ stride;
                        if (peer > rank) {
                            v5_exchange(best, ids, rank * STRIDE + row, peer * STRIDE + row, true);
                        }
                    }
                }
            }
            __syncthreads();
        }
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

template <int BM, int WORK>
void v5_launch_tile(const float* queries, const float* database,
                    const float* query_norms, const float* database_norms,
                    std::size_t query_count, std::size_t database_count,
                    std::size_t dimension, std::size_t chunks, int k,
                    float* partial_distances, int* partial_indices, bool configure) {
    constexpr int shared_bytes = (BM + 1) * WORK * (sizeof(float) + sizeof(int));
    // Full query tiles use up to 68 KiB selection storage plus V4 operand tiles.
    // Opt in to the RTX 4000 Ada's larger per-block shared-memory allowance.
    if (configure) {
        check_cuda(cudaFuncSetAttribute(v5_tiled_chunks<BM, WORK>,
                    cudaFuncAttributeMaxDynamicSharedMemorySize, shared_bytes), "configure tiled shared memory");
    }
    const dim3 threads(16, BM / 4);
    const dim3 grid(static_cast<unsigned>(chunks), static_cast<unsigned>((query_count + BM - 1) / BM));
    v5_tiled_chunks<BM, WORK><<<grid, threads, shared_bytes>>>(
        queries, database, query_norms, database_norms, query_count, database_count,
        dimension, chunks, k, partial_distances, partial_indices);
    check_cuda(cudaGetLastError(), "launch V4-derived fused tiles");
}

template <int WORK>
void v5_choose_query_tile(const float* queries, const float* database,
                          const float* query_norms, const float* database_norms,
                          std::size_t query_count, std::size_t database_count,
                          std::size_t dimension, std::size_t chunks, int k,
                          float* partial_distances, int* partial_indices, bool configure) {
    // Large k requires more slots per query, so cap BM to bound selection
    // storage at 68 KiB. Small query batches use smaller tiles to reduce padding.
    if constexpr (WORK == 128) {
        if (query_count > 32) {
            v5_launch_tile<64, WORK>(queries, database, query_norms, database_norms,
                query_count, database_count, dimension, chunks, k, partial_distances, partial_indices, configure);
            return;
        }
    }
    if constexpr (WORK <= 256) {
        if (query_count > 16) {
            v5_launch_tile<32, WORK>(queries, database, query_norms, database_norms,
                query_count, database_count, dimension, chunks, k, partial_distances, partial_indices, configure);
            return;
        }
    }
    if (query_count > 8) {
        v5_launch_tile<16, WORK>(queries, database, query_norms, database_norms,
            query_count, database_count, dimension, chunks, k, partial_distances, partial_indices, configure);
    } else {
        v5_launch_tile<8, WORK>(queries, database, query_norms, database_norms,
            query_count, database_count, dimension, chunks, k, partial_distances, partial_indices, configure);
    }
}

void v5_launch_tiled(const float* queries, const float* database,
                     const float* query_norms, const float* database_norms,
                     std::size_t query_count, std::size_t database_count,
                     std::size_t dimension, std::size_t chunks, int k,
                     float* partial_distances, int* partial_indices, bool configure) {
    if (k <= 64) {
        v5_choose_query_tile<128>(queries, database, query_norms, database_norms,
            query_count, database_count, dimension, chunks, k, partial_distances, partial_indices, configure);
    } else if (k <= 128) {
        v5_choose_query_tile<256>(queries, database, query_norms, database_norms,
            query_count, database_count, dimension, chunks, k, partial_distances, partial_indices, configure);
    } else {
        v5_choose_query_tile<512>(queries, database, query_norms, database_norms,
            query_count, database_count, dimension, chunks, k, partial_distances, partial_indices, configure);
    }
}
