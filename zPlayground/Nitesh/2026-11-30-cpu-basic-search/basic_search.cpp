#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

struct Neighbor {
    float dist;
    int idx;
};

// Smaller distance first; equal distances ordered by smaller index.
static bool closer(const Neighbor& a, const Neighbor& b) {
    return a.dist < b.dist || (a.dist == b.dist && a.idx < b.idx);
}

// Row-major count x dim matrix of random integers in [0, max_value].
static std::vector<float> random_vectors(int count, int dim, int max_value, unsigned seed) {
    std::mt19937 rng(seed);
    std::uniform_int_distribution<int> value(0, max_value);
    std::vector<float> v(static_cast<size_t>(count) * dim);
    for (float& x : v) x = static_cast<float>(value(rng));
    return v;
}

// Squared L2 distance: sum over dimensions of (q - x)^2.
static float squared_l2(const float* q, const float* x, int dim) {
    float sum = 0.0f;
    for (int j = 0; j < dim; ++j) {
        const float diff = q[j] - x[j];
        sum += diff * diff;
    }
    return sum;
}

// Inserts a candidate into a sorted list of at most k neighbors, dropping the
// farthest one when the list is full.
static void keep_if_closer(std::vector<Neighbor>& best, Neighbor cand, int k) {
    if (static_cast<int>(best.size()) == k && !closer(cand, best.back())) return;
    if (static_cast<int>(best.size()) < k) best.push_back(cand);
    int p = static_cast<int>(best.size()) - 1;
    while (p > 0 && closer(cand, best[p - 1])) {
        best[p] = best[p - 1];
        --p;
    }
    best[p] = cand;
}

// Brute-force search: every query against every database vector, keeping the
// k closest seen so far. Returns query_count * k neighbors, row-major.
static std::vector<Neighbor> search(const std::vector<float>& database,
                                    const std::vector<float>& queries, int N, int B, int dim,
                                    int k) {
    std::vector<Neighbor> result(static_cast<size_t>(B) * k);
    std::vector<Neighbor> best;
    best.reserve(k);
    for (int b = 0; b < B; ++b) {
        const float* q = &queries[static_cast<size_t>(b) * dim];
        best.clear();
        for (int n = 0; n < N; ++n) {
            const float d = squared_l2(q, &database[static_cast<size_t>(n) * dim], dim);
            keep_if_closer(best, {d, n}, k);
        }
        std::copy(best.begin(), best.end(), &result[static_cast<size_t>(b) * k]);
    }
    return result;
}

// Simplest possible answer for one query: all N distances, fully sorted.
static std::vector<Neighbor> sort_all(const std::vector<float>& database, const float* q, int N,
                                      int dim, int k) {
    std::vector<Neighbor> all(N);
    for (int n = 0; n < N; ++n)
        all[n] = {squared_l2(q, &database[static_cast<size_t>(n) * dim], dim), n};
    std::sort(all.begin(), all.end(), closer);
    all.resize(k);
    return all;
}

int main(int argc, char** argv) {
    const int N = argc > 1 ? std::atoi(argv[1]) : 100000;
    const int B = argc > 2 ? std::atoi(argv[2]) : 100;
    const int dim = argc > 3 ? std::atoi(argv[3]) : 128;
    const int k = argc > 4 ? std::atoi(argv[4]) : 10;
    if (N < 1 || B < 1 || dim < 1 || k < 1 || k > N) {
        std::fprintf(stderr, "usage: basic_search [N] [B] [dim] [k]   (1 <= k <= N)\n");
        return 1;
    }
    std::printf("N=%d database vectors, B=%d queries, dim=%d, k=%d\n", N, B, dim, k);

    const auto database = random_vectors(N, dim, 255, 1);
    const auto queries = random_vectors(B, dim, 255, 2);

    const auto start = std::chrono::steady_clock::now();
    const auto result = search(database, queries, N, B, dim, k);
    const double seconds =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();

    const double gflop = 3.0 * N * static_cast<double>(B) * dim * 1e-9;  // sub, mul, add
    std::printf("search: %.3f s, %.1f queries/s, %.2f GFLOP/s\n", seconds, B / seconds,
                gflop / seconds);

    std::printf("query 0 nearest:");
    for (int j = 0; j < std::min(k, 5); ++j)
        std::printf("  #%d (%.0f)", result[j].idx, result[j].dist);
    std::printf("\n");

    const int check = std::min(B, 5);
    int mismatches = 0;
    for (int b = 0; b < check; ++b) {
        const auto ref = sort_all(database, &queries[static_cast<size_t>(b) * dim], N, dim, k);
        for (int j = 0; j < k; ++j) {
            const Neighbor& got = result[static_cast<size_t>(b) * k + j];
            if (got.dist != ref[j].dist || got.idx != ref[j].idx) {
                ++mismatches;
                break;
            }
        }
    }
    std::printf("check: %d/%d queries match a full sort\n", check - mismatches, check);
    return mismatches ? 1 : 0;
}
