// Tensor Core check and FP16 WMMA throughput ceiling (the v6 compute roof).
//
// 1. Prints the device and its compute capability. WMMA FP16 needs 7.0+.
// 2. Correctness: one warp multiplies a 16x16 FP16 A by a 16x16 FP16 B with
//    FP32 accumulate (wmma 16x16x16, the fragment shape v6 uses) and compares
//    with a CPU result. Inputs are small integers, so the result must be exact.
// 3. Throughput: every warp runs chains of mma_sync on register fragments (no
//    memory traffic). FLOPs = 2*16*16*16 per mma_sync. Reports the best of
//    --repeat timed runs and appends a row to results/micro.csv:
//    device,test,value,unit
//
// Runs at normal (boost) clocks, like micro/fma.cu.
//
// Usage: tc_check [--iters N] [--repeat R] [--csv PATH]

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <mma.h>

#include "csv_append.h"
#include "cuda_check.cuh"

using namespace nvcuda;

namespace {

constexpr const char* kHeader = "device,test,value,unit";
constexpr int kM = 16, kN = 16, kK = 16;
constexpr int kAccs = 4;  // independent accumulator chains per warp

// One warp: C = A * B. A row-major 16x16, B column-major 16x16, C row-major.
__global__ void wmma_smoke_kernel(const half* a, const half* b, float* c) {
    wmma::fragment<wmma::matrix_a, kM, kN, kK, half, wmma::row_major> fa;
    wmma::fragment<wmma::matrix_b, kM, kN, kK, half, wmma::col_major> fb;
    wmma::fragment<wmma::accumulator, kM, kN, kK, float> fc;
    wmma::fill_fragment(fc, 0.0f);
    wmma::load_matrix_sync(fa, a, kK);
    wmma::load_matrix_sync(fb, b, kK);
    wmma::mma_sync(fc, fa, fb, fc);
    wmma::store_matrix_sync(c, fc, kN, wmma::mem_row_major);
}

__global__ void wmma_throughput_kernel(int iters, float* out) {
    wmma::fragment<wmma::matrix_a, kM, kN, kK, half, wmma::row_major> fa;
    wmma::fragment<wmma::matrix_b, kM, kN, kK, half, wmma::col_major> fb;
    wmma::fragment<wmma::accumulator, kM, kN, kK, float> acc[kAccs];
    // Small values keep the accumulators finite; values do not affect speed.
    wmma::fill_fragment(fa, __float2half(0.001f * (threadIdx.x & 7)));
    wmma::fill_fragment(fb, __float2half(0.001f));
#pragma unroll
    // Different start values keep the compiler from merging identical chains.
    for (int c = 0; c < kAccs; ++c) wmma::fill_fragment(acc[c], static_cast<float>(c));

    for (int i = 0; i < iters; ++i) {
#pragma unroll
        for (int c = 0; c < kAccs; ++c) wmma::mma_sync(acc[c], fa, fb, acc[c]);
    }

    // Keep the chains live: sum EVERY element of each accumulator. On sm_80+
    // a 16x16x16 mma_sync is two HMMA.16816 instructions, each producing 8 of
    // the 16 output columns; reading only some elements lets the compiler
    // delete the HMMA whose outputs are unused (this kernel then measured half
    // the work it counted, i.e. 2x too many GFLOP/s).
    float sum = 0.0f;
#pragma unroll
    for (int c = 0; c < kAccs; ++c)
#pragma unroll
        for (int e = 0; e < acc[c].num_elements; ++e) sum += acc[c].x[e];
    out[blockIdx.x * blockDim.x + threadIdx.x] = sum;
}

bool smoke_test() {
    std::vector<half> a(kM * kK), b(kK * kN);
    std::vector<float> af(kM * kK), bf(kK * kN), want(kM * kN, 0.0f), got(kM * kN);
    for (int i = 0; i < kM * kK; ++i) {
        af[i] = static_cast<float>((i * 7) % 11 - 5);
        a[i] = __float2half(af[i]);
    }
    for (int i = 0; i < kK * kN; ++i) {
        bf[i] = static_cast<float>((i * 5) % 13 - 6);
        b[i] = __float2half(bf[i]);
    }
    // A row-major: A[r][k] = af[r*K + k]. B column-major: B[k][c] = bf[c*K + k].
    for (int r = 0; r < kM; ++r)
        for (int c = 0; c < kN; ++c)
            for (int k = 0; k < kK; ++k) want[r * kN + c] += af[r * kK + k] * bf[c * kK + k];

    half *da = nullptr, *db = nullptr;
    float* dc = nullptr;
    CUDA_CHECK(cudaMalloc(&da, a.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&db, b.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&dc, got.size() * sizeof(float)));
    CUDA_CHECK(cudaMemcpy(da, a.data(), a.size() * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(db, b.data(), b.size() * sizeof(half), cudaMemcpyHostToDevice));
    wmma_smoke_kernel<<<1, 32>>>(da, db, dc);
    CUDA_CHECK_LAUNCH();
    CUDA_CHECK(cudaMemcpy(got.data(), dc, got.size() * sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaFree(da));
    CUDA_CHECK(cudaFree(db));
    CUDA_CHECK(cudaFree(dc));

    int bad = 0;
    for (int i = 0; i < kM * kN; ++i) {
        if (got[i] != want[i] && ++bad <= 5) {
            std::printf("  mismatch at (%d,%d): got %.1f want %.1f\n", i / kN, i % kN, got[i], want[i]);
        }
    }
    std::printf("WMMA 16x16x16 FP16->FP32 smoke test: %s (%d mismatches)\n", bad ? "FAIL" : "PASS", bad);
    return bad == 0;
}

}  // namespace

int main(int argc, char** argv) {
    int iters = 1 << 14;
    int repeat = 5;
    std::string csv = "results/micro.csv";
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--iters" && i + 1 < argc) iters = std::max(1, std::atoi(argv[++i]));
        else if (a == "--repeat" && i + 1 < argc) repeat = std::max(1, std::atoi(argv[++i]));
        else if (a == "--csv" && i + 1 < argc) csv = argv[++i];
        else {
            std::fprintf(stderr, "usage: %s [--iters N] [--repeat R] [--csv PATH]\n", argv[0]);
            return a == "-h" || a == "--help" ? 0 : 1;
        }
    }

    cudaDeviceProp prop{};
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
    int sms = 0;
    CUDA_CHECK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, 0));
    std::printf("%s: compute capability %d.%d, %d SMs, %.1f GB\n", prop.name, prop.major,
                prop.minor, sms, prop.totalGlobalMem / 1e9);

    if (prop.major < 7) {
        std::printf("Tensor Cores: NOT available (WMMA FP16 needs compute capability 7.0+)\n");
        return 2;
    }
    std::printf("Tensor Cores: available (compute capability >= 7.0)\n");

    if (!smoke_test()) {
        return 1;
    }

    const int threads = 256;  // 8 warps
    const int blocks = sms * 8;
    float* out = nullptr;
    CUDA_CHECK(cudaMalloc(&out, static_cast<std::size_t>(blocks) * threads * sizeof(float)));
    cudaEvent_t start, stop;
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));

    wmma_throughput_kernel<<<blocks, threads>>>(iters, out);  // warm-up
    CUDA_CHECK_LAUNCH();
    CUDA_CHECK(cudaDeviceSynchronize());

    float best = 1e30f;
    for (int r = 0; r < repeat; ++r) {
        CUDA_CHECK(cudaEventRecord(start));
        wmma_throughput_kernel<<<blocks, threads>>>(iters, out);
        CUDA_CHECK(cudaEventRecord(stop));
        CUDA_CHECK(cudaEventSynchronize(stop));
        CUDA_CHECK_LAUNCH();
        float ms = 0.0f;
        CUDA_CHECK(cudaEventElapsedTime(&ms, start, stop));
        best = std::min(best, ms);
    }

    const double warps = static_cast<double>(blocks) * threads / 32;
    const double flops = 2.0 * kM * kN * kK * kAccs * static_cast<double>(iters) * warps;
    const double gflops = flops / (best * 1e-3) / 1e9;
    std::printf("%d blocks x %d threads x %d chains x %d iters, best of %d\n", blocks, threads,
                kAccs, iters, repeat);
    std::printf("  FP16 WMMA, FP32 accumulate: %10.1f GFLOP/s\n", gflops);

    char row[256];
    std::snprintf(row, sizeof(row), "%s,fp16_wmma_fp32acc,%.1f,GFLOP/s", prop.name, gflops);
    append_csv_row(csv, kHeader, row);
    std::printf("appended to %s\n", csv.c_str());

    CUDA_CHECK(cudaEventDestroy(start));
    CUDA_CHECK(cudaEventDestroy(stop));
    CUDA_CHECK(cudaFree(out));
    return 0;
}
