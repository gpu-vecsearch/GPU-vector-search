#include "search.h"
#include "cpu_topk.h"
#include <cstdlib>
#include <string>

#include <algorithm>
#include <stdexcept>
#include <limits>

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
    if (k > database_count)
    {
        throw std::invalid_argument(
            "k exceeds database size"
        );
    }

    if (database_count > 0 &&
        database_count - 1 >
        static_cast<std::size_t>(
            std::numeric_limits<int>::max()))
    {
        throw std::invalid_argument(
            "Database indices exceed int range"
        );
    }

    if (k == 0 || query_count == 0)
        return;

    const char* qb_env = std::getenv("QUERY_BLOCK");

    const std::size_t QUERY_BLOCK =
        qb_env ? std::stoul(qb_env) : 16;

    if (QUERY_BLOCK == 0)
    {
        throw std::invalid_argument("Query block size must be positive");
    }

    const std::size_t num_blocks =
        query_count / QUERY_BLOCK +
        (query_count % QUERY_BLOCK != 0);

    #pragma omp parallel for schedule(static)
    for (std::size_t block = 0;
         block < num_blocks;
         block++)
    {
        const std::size_t qstart =
            block * QUERY_BLOCK;

        const std::size_t nq =
            std::min(
                QUERY_BLOCK,
                query_count - qstart
            );

        search_blocked(
            database,
            queries + qstart * dimension,
            database_count,
            nq,
            dimension,
            k,
            neighbor_indices + qstart * k,
            squared_l2_distances + qstart * k
        );
    }
}