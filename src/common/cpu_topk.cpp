#include "cpu_topk.h"

#include <algorithm>
#include <stdexcept>

namespace {

float squared_l2(const float* base, const float* query, std::size_t dim)
{
    float distance = 0;

    for (std::size_t i = 0; i < dim; i++)
    {
        float diff = (*(base + i) - *(query + i));
        distance += diff * diff;
    }

    return distance;
}

}

std::vector<Neighbor> topk_serial(
    const float* query,
    const float* base,
    std::size_t dim,
    std::size_t nbase,
    std::size_t k)
{
    if (k == 0)
        return {};

    if (k > nbase)
        throw std::invalid_argument("k exceeds database size");

    float dist;
    std::vector<Neighbor> topk(k);
    topk.reserve(k + 1);

    // Initialize the top-k vector
    for (std::size_t bid = 0; bid < k; bid++)
    {
        dist = squared_l2(base + bid * dim, query, dim);
        topk[bid] = {static_cast<int>(bid), dist};
    }

    // Sort in ascending order of distance
    std::sort(topk.begin(), topk.end(),
        [](const Neighbor& a, const Neighbor& b)
        {
            return a.dist < b.dist;
        });

    float tol_dist = topk.back().dist;

    // Compare and slide
    for (std::size_t bid = k; bid < nbase; bid++)
    {
        dist = squared_l2(base + bid * dim, query, dim);
        Neighbor new_neighbor = {static_cast<int>(bid), dist};

        if (dist < tol_dist)
        {
            auto it = std::lower_bound(
                topk.begin(), topk.end(), new_neighbor,
                [](const Neighbor& a, const Neighbor& b)
                {
                    return a.dist < b.dist;
                });

            topk.insert(it, new_neighbor);
            topk.pop_back();

            tol_dist = topk.back().dist;
        }
    }

    return topk;
}