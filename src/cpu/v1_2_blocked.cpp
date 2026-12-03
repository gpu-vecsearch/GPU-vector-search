#include "search.h"
#include "cpu_topk.h"

void search(
    const float* database,
    const float* queries,
    std::size_t database_count,
    std::size_t query_count,
    std::size_t dimension,
    std::size_t k,
    int* neighbor_indices,
    float* squared_l2_distances)
{
    search_blocked(
        database,
        queries,
        database_count,
        query_count,
        dimension,
        k,
        neighbor_indices,
        squared_l2_distances
    );
}