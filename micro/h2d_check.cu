// Why does v6's 512 MB database upload slow down after the first search() call?
//
// nsys (job 138459) showed the pageable host-to-device copy at 24 GB/s in the
// first call but 5.5 GB/s (batch 1000) and 1.9 GB/s (batch 10000) in later
// calls. Between calls, search() frees a 4 GB / 17 GB distance buffer. This
// program repeats the same 512 MB pageable copy under controlled conditions:
//
//   baseline        copy, nothing in between (does repetition alone slow it?)
//   alloc+free      cudaMalloc(S); cudaFree; copy
//   alloc+fill+free cudaMalloc(S); cudaMemset (pages touched); cudaFree; copy
//   held            cudaMalloc(S); cudaMemset; copy while S is still allocated
//   fill+free+sleep as alloc+fill+free, then sleep 2 s before the copy
//   pinned          as alloc+fill+free, but from a pinned (cudaMallocHost) buffer
//   search-like     per round: malloc dst; copy; malloc S; memset; free S; free dst
//
// for S in --sizes (GB). Each case runs --reps times; every copy is printed.
// Nothing is written to results/*.csv.
//
// Usage: h2d_check [--mb 512] [--sizes 4,16] [--reps 3]

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <thread>
#include <vector>

#include <cuda_runtime.h>

#include "cuda_check.cuh"

namespace {

using Clock = std::chrono::steady_clock;

double ms_since(Clock::time_point t0) {
    return std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
}

struct Args {
    std::size_t mb = 512;
    std::vector<double> sizes_gb = {4.0, 16.0};
    int reps = 3;
};

Args parse(int argc, char** argv) {
    Args a;
    for (int i = 1; i < argc; ++i) {
        const std::string s = argv[i];
        if (i + 1 >= argc) {
            std::fprintf(stderr, "missing value for %s\n", s.c_str());
            std::exit(2);
        }
        const std::string v = argv[++i];
        if (s == "--mb") {
            a.mb = std::stoul(v);
        } else if (s == "--reps") {
            a.reps = std::stoi(v);
        } else if (s == "--sizes") {
            a.sizes_gb.clear();
            std::size_t pos = 0;
            while (pos < v.size()) {
                const std::size_t comma = v.find(',', pos);
                a.sizes_gb.push_back(std::stod(v.substr(pos, comma - pos)));
                if (comma == std::string::npos) break;
                pos = comma + 1;
            }
        } else {
            std::fprintf(stderr, "unknown argument %s\n", s.c_str());
            std::exit(2);
        }
    }
    return a;
}

// One synchronous host-to-device copy; prints and returns its time.
double copy(const char* label, double size_gb, int rep, void* dst, const void* src,
            std::size_t bytes, double malloc_ms = -1, double free_ms = -1) {
    CUDA_CHECK(cudaDeviceSynchronize());
    const auto t0 = Clock::now();
    CUDA_CHECK(cudaMemcpy(dst, src, bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaDeviceSynchronize());
    const double ms = ms_since(t0);
    std::printf("%-16s %6.1f %4d %10.2f %8.2f", label, size_gb, rep, ms, bytes / ms / 1e6);
    if (malloc_ms >= 0) std::printf(" %10.2f", malloc_ms);
    if (free_ms >= 0) std::printf(" %9.2f", free_ms);
    std::printf("\n");
    std::fflush(stdout);
    return ms;
}

struct Big {
    void* p = nullptr;
    double malloc_ms = 0;
};

Big alloc_big(std::size_t bytes, bool fill) {
    Big b;
    const auto t0 = Clock::now();
    CUDA_CHECK(cudaMalloc(&b.p, bytes));
    b.malloc_ms = ms_since(t0);
    if (fill) {
        CUDA_CHECK(cudaMemset(b.p, 1, bytes));
        CUDA_CHECK(cudaDeviceSynchronize());
    }
    return b;
}

double free_big(void* p) {
    const auto t0 = Clock::now();
    CUDA_CHECK(cudaFree(p));
    return ms_since(t0);
}

}  // namespace

int main(int argc, char** argv) {
    const Args a = parse(argc, argv);
    const std::size_t bytes = a.mb << 20;

    cudaDeviceProp prop{};
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
    CUDA_CHECK(cudaFree(nullptr));  // create the context before any timing

    // Pageable source, every page touched (like the database read from disk).
    std::vector<unsigned char> host(bytes);
    std::memset(host.data(), 7, bytes);
    void* pinned = nullptr;
    CUDA_CHECK(cudaMallocHost(&pinned, bytes));
    std::memset(pinned, 7, bytes);

    void* dst = nullptr;
    CUDA_CHECK(cudaMalloc(&dst, bytes));

    std::size_t free_b = 0, total_b = 0;
    CUDA_CHECK(cudaMemGetInfo(&free_b, &total_b));
    std::printf("GPU %s, %.1f GB free of %.1f GB; copy size %zu MB, %d reps\n", prop.name,
                free_b / 1e9, total_b / 1e9, a.mb, a.reps);
    std::printf("%-16s %6s %4s %10s %8s %10s %9s\n", "case", "S_GB", "rep", "copy_ms", "GB/s",
                "malloc_ms", "free_ms");

    for (int r = 0; r < a.reps + 2; ++r) copy("baseline", 0, r, dst, host.data(), bytes);

    for (const double gb : a.sizes_gb) {
        const std::size_t big = static_cast<std::size_t>(gb * 1e9);
        CUDA_CHECK(cudaMemGetInfo(&free_b, &total_b));
        if (big + (256u << 20) > free_b) {
            std::printf("skip S=%.1f GB: only %.1f GB free\n", gb, free_b / 1e9);
            continue;
        }

        for (int r = 0; r < a.reps; ++r) {
            Big b = alloc_big(big, false);
            const double f = free_big(b.p);
            copy("alloc+free", gb, r, dst, host.data(), bytes, b.malloc_ms, f);
        }
        for (int r = 0; r < a.reps; ++r) {
            Big b = alloc_big(big, true);
            const double f = free_big(b.p);
            copy("alloc+fill+free", gb, r, dst, host.data(), bytes, b.malloc_ms, f);
        }
        copy("baseline-after", gb, 0, dst, host.data(), bytes);
        for (int r = 0; r < a.reps; ++r) {
            Big b = alloc_big(big, true);
            copy("held", gb, r, dst, host.data(), bytes, b.malloc_ms);
            free_big(b.p);
        }
        for (int r = 0; r < a.reps; ++r) {
            Big b = alloc_big(big, true);
            const double f = free_big(b.p);
            std::this_thread::sleep_for(std::chrono::seconds(2));
            copy("fill+free+sleep", gb, r, dst, host.data(), bytes, b.malloc_ms, f);
        }
        for (int r = 0; r < a.reps; ++r) {
            Big b = alloc_big(big, true);
            const double f = free_big(b.p);
            copy("pinned", gb, r, dst, pinned, bytes, b.malloc_ms, f);
        }
        // Same order as v6's search(): the copy target is allocated fresh each
        // round, after the previous round freed the big buffer.
        CUDA_CHECK(cudaFree(dst));
        for (int r = 0; r < a.reps; ++r) {
            const auto t0 = Clock::now();
            CUDA_CHECK(cudaMalloc(&dst, bytes));
            const double m = ms_since(t0);
            copy("search-like", gb, r, dst, host.data(), bytes, m);
            Big b = alloc_big(big, true);
            free_big(b.p);
            CUDA_CHECK(cudaFree(dst));
        }
        CUDA_CHECK(cudaMalloc(&dst, bytes));
        copy("baseline-end", gb, 0, dst, host.data(), bytes);
    }

    CUDA_CHECK(cudaFree(dst));
    CUDA_CHECK(cudaFreeHost(pinned));
    return 0;
}
