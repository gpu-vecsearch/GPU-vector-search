#include "search.h"
#include "cpu_topk.h"

void search(const float* database,
            const float* queries,
            std::size_t database_count,
            std::size_t query_count,
            std::size_t dimension,
            std::size_t k,
            int* neighbor_indices,
            float* squared_l2_distances)
{
    for (std::size_t qid = 0; qid < query_count; qid++)
    {
        auto topk_indices = topk_serial(
            queries + qid * dimension,
            database,
            dimension,
            database_count,
            k
        );

        for (std::size_t j = 0; j < k; j++)
        {
            neighbor_indices[qid * k + j] = topk_indices[j].id;
            squared_l2_distances[qid * k + j] = topk_indices[j].dist;
        }
    }
}