#pragma once

#include <vector>
#include <cstddef>

struct Neighbor
{
    int id;
    float dist;
};

std::vector<Neighbor> topk_serial(
    const float* query,
    const float* base,
    std::size_t dim,
    std::size_t nbase,
    std::size_t k
);