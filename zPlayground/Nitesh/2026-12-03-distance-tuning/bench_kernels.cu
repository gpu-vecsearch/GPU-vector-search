#include <cublas_v2.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

#include "kernels.cuh"

#define CHECK_CUDA(call)                                                              \
    do {                                                                              \
        cudaError_t err = (call);                                                     \
        if (err != cudaSuccess) {                                                     \
            std::fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__,                   \
                         cudaGetErrorString(err));                                    \
            std::exit(1);                                                             \
        }                                                                             \
    } while (0)

#define CHECK_CUBLAS(call)                                                            \
    do {                                                                              \
        if ((call) != CUBLAS_STATUS_SUCCESS) {                                        \
            std::fprintf(stderr, "%s:%d: cuBLAS error\n", __FILE__, __LINE__);        \
            std::exit(1);                                                             \
        }                                                                             \
    } while (0)

typedef void (*launch_fn)(const float*, const float*, const float*, const float*, float*,
                          size_t, size_t, size_t);

struct Variant {
    const char* name;
    launch_fn launch;
};

const Variant VARIANTS[] = {
    {"regtile4 (current v4)", launch_regtile4},
    {"vec4 (step 1)", launch_vec4},
    {"regtile8 (step 2)", launch_regtile8},
    {"regtile8_db (step 3)", launch_regtile8_db},
};
const int NUM_VARIANTS = sizeof(VARIANTS) / sizeof(VARIANTS[0]);

// Integers in [0, max_value]. SIFT uses [0, 255]; with dim = 128 every norm, dot
// product and partial sum is then an integer below 2^24, so float results are exact
// and every kernel must match the CPU bit for bit. Larger dim needs a smaller range.
std::vector<float> random_matrix(size_t rows, size_t dim, int max_value, unsigned seed) {
    std::mt19937 rng(seed);
    std::uniform_int_distribution<int> value(0, max_value);
    std::vector<float> m(rows * dim);
    for (float& v : m) {
        v = static_cast<float>(value(rng));
    }
    return m;
}

float cpu_distance(const float* a, const float* b, size_t dim) {
    float s = 0.0f;
    for (size_t j = 0; j < dim; ++j) {
        const float diff = a[j] - b[j];
        s += diff * diff;
    }
    return s;
}

__global__ void norms_kernel(const float* M, float* norms, size_t rows, size_t dim) {
    const size_t row = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (row < rows) {
        float s = 0.0f;
        for (size_t j = 0; j < dim; ++j) {
            s += M[row * dim + j] * M[row * dim + j];
        }
        norms[row] = s;
    }
}

// cuBLAS SGEMM writes -2 * Q . X^T into D; this adds the two norms.
// One grid row per query, so no division is needed to find q and x.
__global__ void add_norms_kernel(const float* q_norms, const float* x_norms, float* D,
                                 size_t nx) {
    const size_t q = blockIdx.y;
    const size_t x = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (x < nx) {
        D[q * nx + x] += q_norms[q] + x_norms[x];
    }
}

// Device buffers for one problem size, with norms already computed.
struct Problem {
    size_t nq, nx, dim;
    std::vector<float> h_q, h_x;
    float *Q, *X, *qn, *xn, *D;

    Problem(size_t nq_, size_t nx_, size_t dim_, int max_value)
        : nq(nq_), nx(nx_), dim(dim_) {
        h_q = random_matrix(nq, dim, max_value, 1);
        h_x = random_matrix(nx, dim, max_value, 2);
        CHECK_CUDA(cudaMalloc(&Q, nq * dim * sizeof(float)));
        CHECK_CUDA(cudaMalloc(&X, nx * dim * sizeof(float)));
        CHECK_CUDA(cudaMalloc(&qn, nq * sizeof(float)));
        CHECK_CUDA(cudaMalloc(&xn, nx * sizeof(float)));
        CHECK_CUDA(cudaMalloc(&D, nq * nx * sizeof(float)));
        CHECK_CUDA(cudaMemcpy(Q, h_q.data(), nq * dim * sizeof(float), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(X, h_x.data(), nx * dim * sizeof(float), cudaMemcpyHostToDevice));
        norms_kernel<<<(nq + 255) / 256, 256>>>(Q, qn, nq, dim);
        norms_kernel<<<(nx + 255) / 256, 256>>>(X, xn, nx, dim);
        CHECK_CUDA(cudaGetLastError());
    }

    ~Problem() {
        cudaFree(Q);
        cudaFree(X);
        cudaFree(qn);
        cudaFree(xn);
        cudaFree(D);
    }

    // Number of entries of D that differ from the CPU, over the first `rows` rows
    // and the last row (the last row also covers the partial block tile).
    // Only the checked rows are copied back, so the 4 GB matrix of a SIFT1M-sized
    // run never has to fit in host memory.
    long long mismatches(size_t rows) const {
        std::vector<float> h_row(nx);
        std::vector<size_t> check;
        for (size_t q = 0; q < std::min(rows, nq); ++q) {
            check.push_back(q);
        }
        if (nq > rows) {
            check.push_back(nq - 1);
        }
        long long bad = 0;
        for (size_t q : check) {
            CHECK_CUDA(cudaMemcpy(h_row.data(), D + q * nx, nx * sizeof(float),
                                  cudaMemcpyDeviceToHost));
            for (size_t x = 0; x < nx; ++x) {
                const float ref = cpu_distance(&h_q[q * dim], &h_x[x * dim], dim);
                if (h_row[x] != ref) {
                    ++bad;
                }
            }
        }
        return bad;
    }
};

// Median of `reps` timed launches after one warm-up, in milliseconds.
template <typename F>
float time_ms(F run, int reps) {
    cudaEvent_t start, stop;
    CHECK_CUDA(cudaEventCreate(&start));
    CHECK_CUDA(cudaEventCreate(&stop));
    run();
    CHECK_CUDA(cudaDeviceSynchronize());
    std::vector<float> times(reps);
    for (int r = 0; r < reps; ++r) {
        CHECK_CUDA(cudaEventRecord(start));
        run();
        CHECK_CUDA(cudaEventRecord(stop));
        CHECK_CUDA(cudaEventSynchronize(stop));
        CHECK_CUDA(cudaEventElapsedTime(&times[r], start, stop));
    }
    CHECK_CUDA(cudaEventDestroy(start));
    CHECK_CUDA(cudaEventDestroy(stop));
    std::sort(times.begin(), times.end());
    return times[reps / 2];
}

// Exact check of every kernel on shapes with partial tiles: nq and nx not
// multiples of the block tile, nx not a multiple of 4 (scalar store path), and
// dim = 132, which is a multiple of 4 but not of BK. Values stay in [0, 127]
// so dim = 132 is still exact.
bool correctness() {
    const size_t shapes[][3] = {{77, 1001, 128}, {130, 2050, 132}, {300, 4096, 128}};
    bool ok = true;
    for (const auto& s : shapes) {
        Problem p(s[0], s[1], s[2], 127);
        for (int v = 0; v < NUM_VARIANTS; ++v) {
            CHECK_CUDA(cudaMemset(p.D, 0xff, p.nq * p.nx * sizeof(float)));
            VARIANTS[v].launch(p.Q, p.X, p.qn, p.xn, p.D, p.nq, p.nx, p.dim);
            CHECK_CUDA(cudaGetLastError());
            CHECK_CUDA(cudaDeviceSynchronize());
            const long long bad = p.mismatches(p.nq);
            std::printf("  %4zu x %5zu x %3zu  %-22s %s (%lld mismatches)\n", p.nq, p.nx, p.dim,
                        VARIANTS[v].name, bad == 0 ? "PASS" : "FAIL", bad);
            ok = ok && bad == 0;
        }
    }
    return ok;
}

int main(int argc, char** argv) {
    const size_t nq = argc > 1 ? std::atol(argv[1]) : 1024;
    const size_t nx = argc > 2 ? std::atol(argv[2]) : 200000;
    const size_t dim = argc > 3 ? std::atol(argv[3]) : 128;
    const int reps = 5;
    if (dim % 4 != 0) {
        std::fprintf(stderr, "dim must be a multiple of 4 for the float4 kernels\n");
        return 1;
    }

    cudaDeviceProp prop;
    CHECK_CUDA(cudaGetDeviceProperties(&prop, 0));
    std::printf("device: %s\n\ncorrectness (exact vs CPU):\n", prop.name);
    const bool ok = correctness();

    std::printf("\ntiming: nq=%zu nx=%zu dim=%zu, median of %d\n", nq, nx, dim, reps);
    Problem p(nq, nx, dim, dim <= 128 ? 255 : 127);
    const double gflop = 2.0 * nq * nx * dim * 1e-9;
    float base_ms = 0.0f;
    std::printf("  %-24s %9s %9s %8s %11s\n", "kernel", "ms", "GFLOP/s", "speedup", "mismatches");
    for (int v = 0; v < NUM_VARIANTS; ++v) {
        const Variant& var = VARIANTS[v];
        const float ms =
            time_ms([&] { var.launch(p.Q, p.X, p.qn, p.xn, p.D, nq, nx, dim); }, reps);
        CHECK_CUDA(cudaGetLastError());
        if (v == 0) {
            base_ms = ms;
        }
        std::printf("  %-24s %9.3f %9.1f %7.2fx %11lld\n", var.name, ms, gflop / (ms * 1e-3),
                    base_ms / ms, p.mismatches(8));
    }

    // cuBLAS is column-major: row-major X (nx x dim) is column-major dim x nx, and
    // row-major D (nq x nx) is column-major nx x nq, so D = op(X)^T * Q with
    // op = transpose on X.
    cublasHandle_t handle;
    CHECK_CUBLAS(cublasCreate(&handle));
    const float alpha = -2.0f;
    const float beta = 0.0f;
    const float ms = time_ms(
        [&] {
            CHECK_CUBLAS(cublasSgemm(handle, CUBLAS_OP_T, CUBLAS_OP_N, nx, nq, dim, &alpha, p.X,
                                     dim, p.Q, dim, &beta, p.D, nx));
            add_norms_kernel<<<dim3((nx + 255) / 256, nq), 256>>>(p.qn, p.xn, p.D, nx);
        },
        reps);
    std::printf("  %-24s %9.3f %9.1f %7.2fx %11lld\n", "cuBLAS sgemm + norms", ms,
                gflop / (ms * 1e-3), base_ms / ms, p.mismatches(8));
    CHECK_CUBLAS(cublasDestroy(handle));

    std::printf("\n%s\n", ok ? "ALL PASS" : "SOME FAILED");
    return ok ? 0 : 1;
}
