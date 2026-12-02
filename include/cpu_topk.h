#pragma once

#include <vector>
#include <cstddef>

struct Neighbor
{
    int id;
    float dist;
};

// V1.0: scalar distance computation
std::vector<Neighbor> topk_serial(
    const float* query,
    const float* base,
    std::size_t dim,
    std::size_t nbase,
    std::size_t k
);

// V1.1: SIMD distance computation
std::vector<Neighbor> topk_simd(
    const float* query,
    const float* base,
    std::size_t dim,
    std::size_t nbase,
    std::size_t k
);

// V1.2 and V2: cache-blocked search
void search_blocked(
    const float* database,
    const float* queries,
    std::size_t database_count,
    std::size_t query_count,
    std::size_t dimension,
    std::size_t k,
    int* neighbor_indices,
    float* squared_l2_distances
);