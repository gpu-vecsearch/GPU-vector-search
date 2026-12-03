#include "cpu_topk.h"
#include <cstdlib>
#include <string>
#include <algorithm>
#include <stdexcept>
#include <limits>

namespace {

// ============================================================
// Scalar squared L2 distance
// ============================================================

float squared_l2_scalar(
    const float* base,
    const float* query,
    std::size_t dim)
{
    float distance = 0.0f;

    for (std::size_t i = 0; i < dim; i++)
    {
        float diff = base[i] - query[i];
        distance += diff * diff;
    }

    return distance;
}


// ============================================================
// SIMD squared L2 distance
// ============================================================

float squared_l2_simd(
    const float* base,
    const float* query,
    std::size_t dim)
{
    float distance = 0.0f;

    #pragma omp simd reduction(+:distance)
    for (std::size_t i = 0; i < dim; i++)
    {
        float diff = base[i] - query[i];
        distance += diff * diff;
    }

    return distance;
}


// ============================================================
// Input validation
// ============================================================

void validate_topk(
    std::size_t nbase,
    std::size_t k)
{
    if (k > nbase)
    {
        throw std::invalid_argument(
            "k exceeds database size"
        );
    }

    if (nbase > 0 &&
        nbase - 1 >
        static_cast<std::size_t>(
            std::numeric_limits<int>::max()))
    {
        throw std::invalid_argument(
            "Database indices exceed int range"
        );
    }
}


// ============================================================
// Neighbor comparison
// ============================================================

bool compare_neighbors(
    const Neighbor& a,
    const Neighbor& b)
{
    return a.dist < b.dist;
}


// ============================================================
// Update a sorted top-k vector
// ============================================================

void update_topk(
    std::vector<Neighbor>& topk,
    std::size_t k,
    const Neighbor& candidate)
{
    if (topk.size() < k)
    {
        auto it = std::lower_bound(
            topk.begin(),
            topk.end(),
            candidate,
            compare_neighbors
        );

        topk.insert(it, candidate);
    }
    else if (candidate.dist < topk.back().dist)
    {
        auto it = std::lower_bound(
            topk.begin(),
            topk.end(),
            candidate,
            compare_neighbors
        );

        topk.insert(it, candidate);
        topk.pop_back();
    }
}


// ============================================================
// Generic single-query top-k implementation
// ============================================================

template <bool UseSIMD>
std::vector<Neighbor> topk_impl(
    const float* query,
    const float* base,
    std::size_t dim,
    std::size_t nbase,
    std::size_t k)
{
    validate_topk(nbase, k);

    if (k == 0)
        return {};

    std::vector<Neighbor> topk(k);
    topk.reserve(k + 1);

    float dist;

    // Initialize the top-k vector
    for (std::size_t bid = 0; bid < k; bid++)
    {
        if constexpr (UseSIMD)
        {
            dist = squared_l2_simd(
                base + bid * dim,
                query,
                dim
            );
        }
        else
        {
            dist = squared_l2_scalar(
                base + bid * dim,
                query,
                dim
            );
        }

        topk[bid] = {
            static_cast<int>(bid),
            dist
        };
    }

    std::sort(
        topk.begin(),
        topk.end(),
        compare_neighbors
    );

    float tol_dist = topk.back().dist;

    // Search the remaining database vectors
    for (std::size_t bid = k; bid < nbase; bid++)
    {
        if constexpr (UseSIMD)
        {
            dist = squared_l2_simd(
                base + bid * dim,
                query,
                dim
            );
        }
        else
        {
            dist = squared_l2_scalar(
                base + bid * dim,
                query,
                dim
            );
        }

        if (dist < tol_dist)
        {
            Neighbor candidate = {
                static_cast<int>(bid),
                dist
            };

            auto it = std::lower_bound(
                topk.begin(),
                topk.end(),
                candidate,
                compare_neighbors
            );

            topk.insert(it, candidate);
            topk.pop_back();

            tol_dist = topk.back().dist;
        }
    }

    return topk;
}
}

// ============================================================
// V1.0: Scalar top-k
// ============================================================

std::vector<Neighbor> topk_serial(
    const float* query,
    const float* base,
    std::size_t dim,
    std::size_t nbase,
    std::size_t k)
{
    return topk_impl<false>(
        query, base, dim, nbase, k
    );
}


// ============================================================
// V1.1: SIMD top-k
// ============================================================

std::vector<Neighbor> topk_simd(
    const float* query,
    const float* base,
    std::size_t dim,
    std::size_t nbase,
    std::size_t k)
{
    return topk_impl<true>(
        query, base, dim, nbase, k
    );
}


// ============================================================
// V1.2 and V2: Cache-blocked search
// ============================================================

void search_blocked(
    const float* database,
    const float* queries,
    std::size_t database_count,
    std::size_t query_count,
    std::size_t dimension,
    std::size_t k,
    int* neighbor_indices,
    float* squared_l2_distances)
{
    validate_topk(database_count, k);

    if (k == 0 || query_count == 0)
        return;

    // Tunable blocking parameters
    const char* qb_env = std::getenv("QUERY_BLOCK");
    const char* bb_env = std::getenv("BASE_BLOCK");

    const std::size_t QUERY_BLOCK =
        qb_env ? std::stoul(qb_env) : 16;

    const std::size_t BASE_BLOCK =
        bb_env ? std::stoul(bb_env) : 512;

    if (QUERY_BLOCK == 0 || BASE_BLOCK == 0)
    {
        throw std::invalid_argument("Block sizes must be positive");
    }

    // Process a block of queries
    for (std::size_t qb = 0;
         qb < query_count;
         qb += QUERY_BLOCK)
    {
        const std::size_t qend =
            std::min(qb + QUERY_BLOCK, query_count);

        const std::size_t nq = qend - qb;

        // Each query maintains its own top-k vector
        std::vector<std::vector<Neighbor>> topks(nq);

        for (auto& topk : topks)
        {
            topk.reserve(k + 1);
        }

        // Process the database in blocks
        for (std::size_t bb = 0;
             bb < database_count;
             bb += BASE_BLOCK)
        {
            const std::size_t bend =
                std::min(bb + BASE_BLOCK, database_count);

            // Process every query using the current database block
            for (std::size_t qid = qb; qid < qend; qid++)
            {
                const float* query =
                    queries + qid * dimension;

                auto& topk = topks[qid - qb];

                for (std::size_t bid = bb;
                     bid < bend;
                     bid++)
                {
                    float dist = squared_l2_simd(
                        database + bid * dimension,
                        query,
                        dimension
                    );

                    Neighbor candidate = {
                        static_cast<int>(bid),
                        dist
                    };

                    update_topk(topk, k, candidate);
                }
            }
        }

        // Store the final results
        for (std::size_t qid = qb; qid < qend; qid++)
        {
            const auto& topk = topks[qid - qb];

            for (std::size_t j = 0; j < k; j++)
            {
                neighbor_indices[qid * k + j] =
                    topk[j].id;

                squared_l2_distances[qid * k + j] =
                    topk[j].dist;
            }
        }
    }
}