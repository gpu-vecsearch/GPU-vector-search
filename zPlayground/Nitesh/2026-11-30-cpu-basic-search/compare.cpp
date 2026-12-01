#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <vector>

// Both programs are pulled into this file so their functions can run on the
// same data. Their main() functions are renamed so they don't clash, and
// warnings about the functions this file doesn't call are silenced.
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wunused-function"
#define main basic_search_main
#include "basic_search.cpp"
#undef main
#define main cpu_reference_main
#include "../2026-11-24-tiled-v4/cpu_reference.cpp"
#undef main
#pragma GCC diagnostic pop

constexpr int kRepeats = 5;

// Runs fn kRepeats times and returns the median wall time in seconds. Single
// runs on a laptop vary several-fold with clock speed and background load.
template <typename F>
static double seconds_of(F&& fn) {
    std::vector<double> times(kRepeats);
    for (double& t : times) {
        const auto start = std::chrono::steady_clock::now();
        fn();
        t = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
    }
    std::sort(times.begin(), times.end());
    return times[kRepeats / 2];
}

int main(int argc, char** argv) {
    const int N = argc > 1 ? std::atoi(argv[1]) : 100000;
    const int B = argc > 2 ? std::atoi(argv[2]) : 100;
    const int dim = argc > 3 ? std::atoi(argv[3]) : 128;
    const int k = argc > 4 ? std::atoi(argv[4]) : 10;
    const int chunk = 16384;   // database vectors per chunk in the v4 model
    const int threads = 128;   // simulated GPU threads per query in the v4 top-k
    if (N < 1 || B < 1 || dim < 1 || k < 1 || k > N || k > 128) {
        std::fprintf(stderr, "usage: compare [N] [B] [dim] [k]   (1 <= k <= min(N, 128))\n");
        return 1;
    }
    std::printf("N=%d B=%d dim=%d k=%d (v4 model: chunk=%d, %d simulated threads)\n", N, B,
                dim, k, chunk, threads);
    std::printf("times are the median of %d runs\n\n", kRepeats);
    if (dim > 128)
        std::printf("note: with values up to 255 and dim > 128, FP32 sums may round, so the\n"
                    "two distance formulas can differ slightly and results may not match.\n\n");

    const auto database = random_vectors(N, dim, 255, 1);
    const auto queries = random_vectors(B, dim, 255, 2);
    int failures = 0;

    // Part 1: distance step only, for the full B x N matrix.
    std::vector<float> direct(static_cast<size_t>(B) * N), blocked(static_cast<size_t>(B) * N);
    const double t_direct = seconds_of([&] {
        for (int b = 0; b < B; ++b)
            for (int n = 0; n < N; ++n)
                direct[static_cast<size_t>(b) * N + n] = squared_l2(
                    &queries[static_cast<size_t>(b) * dim], &database[static_cast<size_t>(n) * dim], dim);
    });
    const double t_blocked = seconds_of([&] {
        const auto qn = row_norms(queries.data(), B, dim);
        const auto xn = row_norms(database.data(), N, dim);
        blocked_distances<16>(queries.data(), database.data(), qn.data(), xn.data(), B, N, dim,
                              blocked.data(), N);
    });
    const bool same_dist = direct == blocked;
    failures += !same_dist;
    const double pairs = static_cast<double>(B) * N;
    std::printf("distances only (%d x %d matrix)\n", B, N);
    std::printf("  %-36s %8.3f s  %6.2f GFLOP/s\n", "direct sum (q - x)^2", t_direct,
                3.0 * pairs * dim * 1e-9 / t_direct);
    std::printf("  %-36s %8.3f s  %6.2f GFLOP/s\n", "blocked ||q||^2 - 2q.x + ||x||^2", t_blocked,
                2.0 * pairs * dim * 1e-9 / t_blocked);
    std::printf("  speedup %.2fx, matrices %s\n\n", t_direct / t_blocked,
                same_dist ? "identical" : "DIFFER");

    // Part 2: full search, distances plus top-k.
    std::vector<Neighbor> basic;
    std::vector<Candidate> v4;
    const double t_basic = seconds_of([&] { basic = search(database, queries, N, B, dim, k); });
    const double t_v4 =
        seconds_of([&] { v4 = chunked_search(queries, database, B, N, dim, k, chunk, threads); });
    int mismatched_queries = 0;
    for (int b = 0; b < B; ++b)
        for (int j = 0; j < k; ++j) {
            const size_t o = static_cast<size_t>(b) * k + j;
            if (basic[o].dist != v4[o].dist || basic[o].idx != v4[o].idx) {
                ++mismatched_queries;
                break;
            }
        }
    failures += mismatched_queries != 0;
    std::printf("full search (top-%d of %d for %d queries)\n", k, N, B);
    std::printf("  %-36s %8.3f s  %8.1f queries/s\n", "basic (direct + sorted list)", t_basic,
                B / t_basic);
    std::printf("  %-36s %8.3f s  %8.1f queries/s\n", "v4 model (blocked + chunked top-k)", t_v4,
                B / t_v4);
    std::printf("  speedup %.2fx, %d/%d queries identical\n", t_basic / t_v4,
                B - mismatched_queries, B);

    std::printf("\n%s\n", failures ? "RESULTS DIFFER" : "both algorithms agree exactly");
    return failures ? 1 : 0;
}
