#pragma once

#include <cstddef>

#include <cuda_runtime.h>

// All kernels fill D (nq x nx) with D[q][x] = q_norms[q] + x_norms[x] - 2 * (Q[q] . X[x]),
// the same output as dist_regtile_kernel in src/cuda/v4_tiled.cu.

// Baseline: copy of dist_regtile_kernel from src/cuda/v4_tiled.cu.
// 64 x 64 block tile, BK = 16, 4 x 4 outputs per thread at strided rows/columns.
const unsigned int BASE_BM = 64;
const unsigned int BASE_BN = 64;
const unsigned int BASE_BK = 16;
const unsigned int BASE_TM = 4;
const unsigned int BASE_TN = 4;

__global__ void dist_regtile4_kernel(const float* Q, const float* X, const float* q_norms,
                                     const float* x_norms, float* D, size_t nq, size_t nx,
                                     size_t dim) {
    __shared__ float s_q[BASE_BK][BASE_BM + 1];
    __shared__ float s_x[BASE_BK][BASE_BN + 1];

    const unsigned int tx = threadIdx.x;
    const unsigned int ty = threadIdx.y;
    const unsigned int tid = ty * 16 + tx;
    const size_t q_base = static_cast<size_t>(blockIdx.y) * BASE_BM;
    const size_t x_base = static_cast<size_t>(blockIdx.x) * BASE_BN;

    float dot[BASE_TM][BASE_TN];
    #pragma unroll
    for (unsigned int a = 0; a < BASE_TM; ++a) {
        #pragma unroll
        for (unsigned int b = 0; b < BASE_TN; ++b) {
            dot[a][b] = 0.0f;
        }
    }

    for (size_t t = 0; t < dim; t += BASE_BK) {
        for (unsigned int e = tid; e < BASE_BM * BASE_BK; e += 256) {
            const unsigned int row = e / BASE_BK;
            const unsigned int k = e % BASE_BK;
            const size_t q = q_base + row;
            s_q[k][row] = (q < nq && t + k < dim) ? Q[q * dim + t + k] : 0.0f;
        }
        for (unsigned int e = tid; e < BASE_BN * BASE_BK; e += 256) {
            const unsigned int col = e / BASE_BK;
            const unsigned int k = e % BASE_BK;
            const size_t x = x_base + col;
            s_x[k][col] = (x < nx && t + k < dim) ? X[x * dim + t + k] : 0.0f;
        }
        __syncthreads();

        #pragma unroll
        for (unsigned int k = 0; k < BASE_BK; ++k) {
            float q_val[BASE_TM];
            float x_val[BASE_TN];
            #pragma unroll
            for (unsigned int a = 0; a < BASE_TM; ++a) {
                q_val[a] = s_q[k][ty + a * 16];
            }
            #pragma unroll
            for (unsigned int b = 0; b < BASE_TN; ++b) {
                x_val[b] = s_x[k][tx + b * 16];
            }
            #pragma unroll
            for (unsigned int a = 0; a < BASE_TM; ++a) {
                #pragma unroll
                for (unsigned int b = 0; b < BASE_TN; ++b) {
                    dot[a][b] += q_val[a] * x_val[b];
                }
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (unsigned int a = 0; a < BASE_TM; ++a) {
        const size_t q = q_base + ty + a * 16;
        #pragma unroll
        for (unsigned int b = 0; b < BASE_TN; ++b) {
            const size_t x = x_base + tx + b * 16;
            if (q < nq && x < nx) {
                D[q * nx + x] = q_norms[q] + x_norms[x] - 2.0f * dot[a][b];
            }
        }
    }
}

// Reads 4 consecutive floats M[row][col .. col+3] as one float4, or zeros when the
// row is past the end or the group starts past dim. Needs dim % 4 == 0, so every
// group is either fully inside dim or fully outside, and every row start is
// 16-byte aligned.
__device__ __forceinline__ float4 load_float4(const float* M, size_t row, size_t rows,
                                              size_t col, size_t dim) {
    if (row < rows && col < dim) {
        return *reinterpret_cast<const float4*>(M + row * dim + col);
    }
    return make_float4(0.0f, 0.0f, 0.0f, 0.0f);
}

// Writes D[q][x0 .. x0+3] from four dot products. Uses one float4 store when the
// four columns are in range and 16-byte aligned (nx % 4 == 0), otherwise
// falls back to scalar stores with a bounds check per column.
__device__ __forceinline__ void store_float4(float* D, const float* x_norms, float q_norm,
                                             size_t q, size_t x0, size_t nx, float d0,
                                             float d1, float d2, float d3) {
    if (nx % 4 == 0 && x0 + 3 < nx) {
        const float4 xn = *reinterpret_cast<const float4*>(x_norms + x0);
        float4 out;
        out.x = q_norm + xn.x - 2.0f * d0;
        out.y = q_norm + xn.y - 2.0f * d1;
        out.z = q_norm + xn.z - 2.0f * d2;
        out.w = q_norm + xn.w - 2.0f * d3;
        *reinterpret_cast<float4*>(D + q * nx + x0) = out;
    } else {
        const float dots[4] = {d0, d1, d2, d3};
        for (unsigned int i = 0; i < 4; ++i) {
            if (x0 + i < nx) {
                D[q * nx + x0 + i] = q_norm + x_norms[x0 + i] - 2.0f * dots[i];
            }
        }
    }
}

// Step 1: float4 loads, still 64 x 64 block tile, BK = 16, 4 x 4 per thread.
// Each thread now owns 4 consecutive rows (ty*4 ..) and 4 consecutive columns
// (tx*4 ..), so its 4 Q values and 4 X values for one k are next to each other
// in shared memory and come in as one float4 each, instead of 8 scalar reads.
const unsigned int VEC_BM = 64;
const unsigned int VEC_BN = 64;
const unsigned int VEC_BK = 16;
// Shared rows are padded by 4 floats (not 1) so every row start stays 16-byte
// aligned for float4 reads. The transposed stores then have at most 2-way bank
// conflicts, and they happen once per BK step against BK float4 reads.
const unsigned int VEC_PAD = 4;

__global__ void dist_vec4_kernel(const float* Q, const float* X, const float* q_norms,
                                 const float* x_norms, float* D, size_t nq, size_t nx,
                                 size_t dim) {
    __shared__ __align__(16) float s_q[VEC_BK][VEC_BM + VEC_PAD];
    __shared__ __align__(16) float s_x[VEC_BK][VEC_BN + VEC_PAD];

    const unsigned int tx = threadIdx.x;
    const unsigned int ty = threadIdx.y;
    const unsigned int tid = ty * 16 + tx;
    const size_t q_base = static_cast<size_t>(blockIdx.y) * VEC_BM;
    const size_t x_base = static_cast<size_t>(blockIdx.x) * VEC_BN;

    // A 64 x 16 slice is 256 float4s: each of the 256 threads loads one from Q
    // and one from X. Four neighbouring threads cover one row's 16 floats.
    const unsigned int load_row = tid / 4;
    const unsigned int load_k = (tid % 4) * 4;

    float dot[4][4];
    #pragma unroll
    for (unsigned int a = 0; a < 4; ++a) {
        #pragma unroll
        for (unsigned int b = 0; b < 4; ++b) {
            dot[a][b] = 0.0f;
        }
    }

    for (size_t t = 0; t < dim; t += VEC_BK) {
        const float4 qv = load_float4(Q, q_base + load_row, nq, t + load_k, dim);
        const float4 xv = load_float4(X, x_base + load_row, nx, t + load_k, dim);
        s_q[load_k + 0][load_row] = qv.x;
        s_q[load_k + 1][load_row] = qv.y;
        s_q[load_k + 2][load_row] = qv.z;
        s_q[load_k + 3][load_row] = qv.w;
        s_x[load_k + 0][load_row] = xv.x;
        s_x[load_k + 1][load_row] = xv.y;
        s_x[load_k + 2][load_row] = xv.z;
        s_x[load_k + 3][load_row] = xv.w;
        __syncthreads();

        #pragma unroll
        for (unsigned int k = 0; k < VEC_BK; ++k) {
            const float4 qf = *reinterpret_cast<const float4*>(&s_q[k][ty * 4]);
            const float4 xf = *reinterpret_cast<const float4*>(&s_x[k][tx * 4]);
            const float q_val[4] = {qf.x, qf.y, qf.z, qf.w};
            const float x_val[4] = {xf.x, xf.y, xf.z, xf.w};
            #pragma unroll
            for (unsigned int a = 0; a < 4; ++a) {
                #pragma unroll
                for (unsigned int b = 0; b < 4; ++b) {
                    dot[a][b] += q_val[a] * x_val[b];
                }
            }
        }
        __syncthreads();
    }

    // A warp's 16 tx values write 16 neighbouring float4s of the same row.
    #pragma unroll
    for (unsigned int a = 0; a < 4; ++a) {
        const size_t q = q_base + ty * 4 + a;
        if (q < nq) {
            store_float4(D, x_norms, q_norms[q], q, x_base + tx * 4, nx, dot[a][0], dot[a][1],
                         dot[a][2], dot[a][3]);
        }
    }
}

// Steps 2 and 3: 128 x 128 block tile, BK = 8, 8 x 8 outputs per thread.
// A thread owns rows ty*4 .. +3 and 64 + ty*4 .. +3, and the same two groups of
// columns with tx. Two groups of 4 (rather than 8 in a row) keep the float4
// shared reads of a warp on neighbouring addresses, so they stay conflict-free.
const unsigned int R8_BM = 128;
const unsigned int R8_BN = 128;
const unsigned int R8_BK = 8;
const unsigned int R8_PAD = 4;
const unsigned int R8_STRIDE = R8_BM + R8_PAD;

// The 64 multiply-adds of one BK slice for one thread. Per k this is 4 float4
// shared reads for 64 multiply-adds, against 8 scalar reads for 16 in the baseline.
__device__ __forceinline__ void compute_slice8(const float (*s_q)[R8_STRIDE],
                                               const float (*s_x)[R8_STRIDE],
                                               unsigned int tx, unsigned int ty,
                                               float (&dot)[8][8]) {
    #pragma unroll
    for (unsigned int k = 0; k < R8_BK; ++k) {
        const float4 q_lo = *reinterpret_cast<const float4*>(&s_q[k][ty * 4]);
        const float4 q_hi = *reinterpret_cast<const float4*>(&s_q[k][64 + ty * 4]);
        const float4 x_lo = *reinterpret_cast<const float4*>(&s_x[k][tx * 4]);
        const float4 x_hi = *reinterpret_cast<const float4*>(&s_x[k][64 + tx * 4]);
        const float q_val[8] = {q_lo.x, q_lo.y, q_lo.z, q_lo.w, q_hi.x, q_hi.y, q_hi.z, q_hi.w};
        const float x_val[8] = {x_lo.x, x_lo.y, x_lo.z, x_lo.w, x_hi.x, x_hi.y, x_hi.z, x_hi.w};
        #pragma unroll
        for (unsigned int a = 0; a < 8; ++a) {
            #pragma unroll
            for (unsigned int b = 0; b < 8; ++b) {
                dot[a][b] += q_val[a] * x_val[b];
            }
        }
    }
}

// Stores one loaded float4 of Q or X transposed into a [BK][STRIDE] tile.
__device__ __forceinline__ void store_transposed(float (*s)[R8_STRIDE], unsigned int k,
                                                 unsigned int row, float4 v) {
    s[k + 0][row] = v.x;
    s[k + 1][row] = v.y;
    s[k + 2][row] = v.z;
    s[k + 3][row] = v.w;
}

// Adds the norms and writes the thread's 8 x 8 outputs as 16 float4 stores.
__device__ __forceinline__ void write_tile8(float* D, const float* q_norms, const float* x_norms,
                                            size_t q_base, size_t x_base, size_t nq, size_t nx,
                                            unsigned int tx, unsigned int ty,
                                            const float (&dot)[8][8]) {
    #pragma unroll
    for (unsigned int a = 0; a < 8; ++a) {
        const size_t q = q_base + (a / 4) * 64 + ty * 4 + a % 4;
        if (q < nq) {
            const float q_norm = q_norms[q];
            #pragma unroll
            for (unsigned int g = 0; g < 2; ++g) {
                const size_t x0 = x_base + g * 64 + tx * 4;
                store_float4(D, x_norms, q_norm, q, x0, nx, dot[a][g * 4 + 0],
                             dot[a][g * 4 + 1], dot[a][g * 4 + 2], dot[a][g * 4 + 3]);
            }
        }
    }
}

// Step 2: 8 x 8 per thread, one shared buffer (load, sync, compute, sync).
// __launch_bounds__(256, 2) caps registers at 128 so two blocks fit per SM.
__global__ void __launch_bounds__(256, 2)
dist_regtile8_kernel(const float* Q, const float* X, const float* q_norms,
                     const float* x_norms, float* D, size_t nq, size_t nx, size_t dim) {
    __shared__ __align__(16) float s_q[R8_BK][R8_STRIDE];
    __shared__ __align__(16) float s_x[R8_BK][R8_STRIDE];

    const unsigned int tx = threadIdx.x;
    const unsigned int ty = threadIdx.y;
    const unsigned int tid = ty * 16 + tx;
    const size_t q_base = static_cast<size_t>(blockIdx.y) * R8_BM;
    const size_t x_base = static_cast<size_t>(blockIdx.x) * R8_BN;

    // A 128 x 8 slice is 256 float4s: one per thread from Q and one from X.
    const unsigned int load_row = tid / 2;
    const unsigned int load_k = (tid % 2) * 4;

    float dot[8][8];
    #pragma unroll
    for (unsigned int a = 0; a < 8; ++a) {
        #pragma unroll
        for (unsigned int b = 0; b < 8; ++b) {
            dot[a][b] = 0.0f;
        }
    }

    for (size_t t = 0; t < dim; t += R8_BK) {
        store_transposed(s_q, load_k, load_row,
                         load_float4(Q, q_base + load_row, nq, t + load_k, dim));
        store_transposed(s_x, load_k, load_row,
                         load_float4(X, x_base + load_row, nx, t + load_k, dim));
        __syncthreads();
        compute_slice8(s_q, s_x, tx, ty, dot);
        __syncthreads();
    }

    write_tile8(D, q_norms, x_norms, q_base, x_base, nq, nx, tx, ty, dot);
}

// Step 3: step 2 plus double buffering. Two copies of each shared tile: while the
// block computes on one, each thread already has the next slice's float4s in
// registers and writes them into the other copy after its compute. The global
// load latency is hidden behind the 512 multiply-adds of the slice, and there is
// one __syncthreads() per slice instead of two: a buffer is only overwritten one
// iteration after it was read, and every thread passed a barrier in between.
__global__ void __launch_bounds__(256, 2)
dist_regtile8_db_kernel(const float* Q, const float* X, const float* q_norms,
                        const float* x_norms, float* D, size_t nq, size_t nx, size_t dim) {
    __shared__ __align__(16) float s_q[2][R8_BK][R8_STRIDE];
    __shared__ __align__(16) float s_x[2][R8_BK][R8_STRIDE];

    const unsigned int tx = threadIdx.x;
    const unsigned int ty = threadIdx.y;
    const unsigned int tid = ty * 16 + tx;
    const size_t q_base = static_cast<size_t>(blockIdx.y) * R8_BM;
    const size_t x_base = static_cast<size_t>(blockIdx.x) * R8_BN;
    const unsigned int load_row = tid / 2;
    const unsigned int load_k = (tid % 2) * 4;

    float dot[8][8];
    #pragma unroll
    for (unsigned int a = 0; a < 8; ++a) {
        #pragma unroll
        for (unsigned int b = 0; b < 8; ++b) {
            dot[a][b] = 0.0f;
        }
    }

    // First slice goes straight into buffer 0.
    float4 qv = load_float4(Q, q_base + load_row, nq, load_k, dim);
    float4 xv = load_float4(X, x_base + load_row, nx, load_k, dim);
    store_transposed(s_q[0], load_k, load_row, qv);
    store_transposed(s_x[0], load_k, load_row, xv);
    __syncthreads();

    unsigned int buf = 0;
    for (size_t t = 0; t < dim; t += R8_BK) {
        const bool has_next = t + R8_BK < dim;
        if (has_next) {
            qv = load_float4(Q, q_base + load_row, nq, t + R8_BK + load_k, dim);
            xv = load_float4(X, x_base + load_row, nx, t + R8_BK + load_k, dim);
        }
        compute_slice8(s_q[buf], s_x[buf], tx, ty, dot);
        if (has_next) {
            store_transposed(s_q[buf ^ 1], load_k, load_row, qv);
            store_transposed(s_x[buf ^ 1], load_k, load_row, xv);
        }
        __syncthreads();
        buf ^= 1;
    }

    write_tile8(D, q_norms, x_norms, q_base, x_base, nq, nx, tx, ty, dot);
}

// Launchers: all use 16 x 16 threads; the vector kernels need dim % 4 == 0.
inline void launch_regtile4(const float* Q, const float* X, const float* qn, const float* xn,
                            float* D, size_t nq, size_t nx, size_t dim) {
    const dim3 blocks((nx + BASE_BN - 1) / BASE_BN, (nq + BASE_BM - 1) / BASE_BM);
    dist_regtile4_kernel<<<blocks, dim3(16, 16)>>>(Q, X, qn, xn, D, nq, nx, dim);
}

inline void launch_vec4(const float* Q, const float* X, const float* qn, const float* xn,
                        float* D, size_t nq, size_t nx, size_t dim) {
    const dim3 blocks((nx + VEC_BN - 1) / VEC_BN, (nq + VEC_BM - 1) / VEC_BM);
    dist_vec4_kernel<<<blocks, dim3(16, 16)>>>(Q, X, qn, xn, D, nq, nx, dim);
}

inline void launch_regtile8(const float* Q, const float* X, const float* qn, const float* xn,
                            float* D, size_t nq, size_t nx, size_t dim) {
    const dim3 blocks((nx + R8_BN - 1) / R8_BN, (nq + R8_BM - 1) / R8_BM);
    dist_regtile8_kernel<<<blocks, dim3(16, 16)>>>(Q, X, qn, xn, D, nq, nx, dim);
}

inline void launch_regtile8_db(const float* Q, const float* X, const float* qn, const float* xn,
                               float* D, size_t nq, size_t nx, size_t dim) {
    const dim3 blocks((nx + R8_BN - 1) / R8_BN, (nq + R8_BM - 1) / R8_BM);
    dist_regtile8_db_kernel<<<blocks, dim3(16, 16)>>>(Q, X, qn, xn, D, nq, nx, dim);
}
