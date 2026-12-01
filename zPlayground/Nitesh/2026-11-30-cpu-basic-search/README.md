# Basic CPU vector search (brute force)

`basic_search.cpp` is the simplest exact nearest-neighbor search: it compares
every query with every database vector on one CPU core, with no tiling or
parallelism. It is the starting point that every later version speeds up.

**Where this fits:** This is the baseline algorithm that the v4 work builds on.
It was added after the [v4 CPU reference](../2026-11-24-tiled-v4/) as a plain,
untiled version to compare it with (see [Comparison with the v4 CPU reference](#comparison-with-the-v4-cpu-reference)).

## The problem

- **Database:** N vectors, each with `dim` numbers (SIFT1M: N = 1,000,000, dim = 128).
- **Queries:** B vectors of the same dimension.
- **Goal:** for each query, find the k database vectors closest to it.

"Closest" means smallest **squared L2 distance**:

```
dist(q, x) = (q[0] - x[0])^2 + (q[1] - x[1])^2 + ... + (q[dim-1] - x[dim-1])^2
```

The square root is skipped because it never changes which vector is closer.

## The algorithm

```
for each query q:
    best = empty list (kept sorted, closest first, at most k entries)
    for each database vector x (index n):
        d = dist(q, x)
        if best has fewer than k entries, or d beats the last (farthest) entry:
            insert (d, n) into best at its sorted position
            if best now has k + 1 entries, drop the last one
    output best
```

Three functions do the work:

| Function | What it does |
| --- | --- |
| `squared_l2` | One distance: loop over dimensions, sum `(q - x)^2` |
| `keep_if_closer` | Insert one candidate into the sorted top-k list |
| `search` | The two nested loops above |

### Keeping the top-k

You could compute all N distances and sort them (`sort_all` does this, and the
program uses it to check the answer). But that stores N values per query and
sorts all of them, which costs O(N log N).

Instead, `search` keeps only a **sorted list of the k best so far**. Most
candidates are farther than the current k-th best, so they're rejected with a
single comparison. Only the few that are closer cost an insertion, which
shifts at most k entries.

Example with k = 3 and distances arriving in order `9, 4, 7, 1, 8, 2`:

```
9 → [9]
4 → [4, 9]
7 → [4, 7, 9]
1 → [1, 4, 7]     (9 dropped)
8 → rejected      (8 is not better than 7)
2 → [1, 2, 4]     (7 dropped)
```

### Ties

If two vectors are at the same distance, the one with the smaller index wins
(`closer`). This makes the answer unique, so it can be compared exactly with
the full-sort result and, later, with GPU results.

## Cost

For each query, every database vector costs `dim` subtractions, multiplies and
adds, so the total work is about **3 · N · B · dim** operations. For all of
SIFT1M (N = 1M, B = 10K, dim = 128) that is about 3.8 trillion operations.

Each distance also reads the whole database vector from memory, and **nothing
is reused**: query 2 reads the full database again, just like query 1. That is
the main problem the later versions fix:

- **v2 (OpenMP):** runs queries on many cores at once.
- **v4 (tiled GEMM):** loads each block of database vectors once and reuses it for many queries.

## Build and run

From the repo root (in WSL, on Linux or on Euler, or with MinGW `g++` on Windows):

```
g++ -std=c++17 -O2 -Wall -Wextra zPlayground/Nitesh/2026-11-30-cpu-basic-search/basic_search.cpp -o build/basic_search
./build/basic_search [N] [B] [dim] [k]     # defaults: 100000 100 128 10
```

The data is random integers 0–255, like SIFT, generated with a fixed seed so
every run gives the same answer. The program prints the run time, queries per
second, query 0's nearest neighbors, and whether the first 5 queries match a
full sort. It exits with code 1 on any mismatch.

## Results (laptop, one core, `-O2`, single run)

| N | B | dim | k | Time | Queries/s | GFLOP/s |
| --- | --- | --- | --- | --- | --- | --- |
| 100,000 | 100 | 128 | 10 | 1.38 s | 72 | 2.8 |
| 1,000,000 | 10 | 128 | 10 | 1.12 s | 8.9 | 3.4 |

At SIFT1M size a single query takes about 0.11 s, so all 10,000 queries would
take about 19 minutes on one core.

The compiler does not use SIMD for the distance loop. Vectorizing it would
reorder the floating-point additions, which `-O2`/`-O3` don't allow without
`-ffast-math`. That's one of the stretch goals (SIMD/AVX).

These are single runs, so treat them as rough: on a laptop, one run can vary
several-fold with clock speed and background load (see below).

## Comparison with the v4 CPU reference

`compare.cpp` runs this basic search and the [v4 CPU reference](../2026-11-24-tiled-v4/)
on the same data. It checks that they give identical answers and times both.
It `#include`s both `.cpp` files and renames their `main` functions, so neither
file needs to change.

It measures two things:

1. **Distances only:** the full B×N matrix computed two ways:
   - **direct:** `sum (q - x)^2`, as in `basic_search.cpp`.
   - **blocked:** `||q||^2 - 2 q·x + ||x||^2`, computed tile by tile, as the v4 GPU kernel will.
2. **Full search:** basic search vs. the v4 model (blocked distances, chunked
   database, the GPU top-k algorithm run sequentially, then a merge).

```
g++ -std=c++17 -O2 -Wall -Wextra zPlayground/Nitesh/2026-11-30-cpu-basic-search/compare.cpp -o build/compare
./build/compare [N] [B] [dim] [k]     # defaults: 100000 100 128 10
```

### Results (laptop, Ryzen 9 5900HS, one core, median of 5 runs)

N = 100,000, B = 100, dim = 128, k = 10. Both runs gave identical answers.

| Step | Basic | v4 model | Speedup |
| --- | --- | --- | --- |
| Distances only | 1.05–1.12 s | 0.58–0.63 s | 1.8× |
| Full search | 1.12–1.20 s (83–89 q/s) | 0.73 s (137 q/s) | 1.5–1.65× |

### Why v4 is faster on the CPU, and why that isn't the main point

- **Fewer operations.** The direct form costs 3 operations per dimension
  (subtract, multiply, add). The expanded form costs 2 (multiply, add),
  because the norms are computed once and reused. That alone is up to 1.5×.
  GFLOP/s barely changes (about 3.5 vs 4.3), so most of the speedup comes
  from doing less work, not from doing it faster.
- **Tiling helps only a little here.** A CPU core's caches already keep
  recently used vectors close, and one core is limited by arithmetic, not
  by memory.
- **The payoff is on the GPU.** Thousands of GPU threads would otherwise each
  load their own copy of the data from slow global memory. Tiling lets a
  thread block load a slice of Q and X into shared memory once and reuse it
  TILE times. That's the step from v3 to v4.

### Timing lesson

The first version of `compare.cpp` timed each step once. Across three runs
the same measurement varied by up to 6× (for example, blocked distances took
0.56 s, 4.3 s and 0.64 s), and one run even showed the v4 model as *slower*.
Taking the median of 5 runs made results repeat within about 10%. The course
timing methodology and the shared benchmark driver use medians for the same
reason.
