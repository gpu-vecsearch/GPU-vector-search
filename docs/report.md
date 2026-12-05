# GPU Vector Search, from Naive to Tensor Core

ECE 759 final project: exact squared-L2 k-nearest-neighbor search on SIFT1M.
The sections below describe the available baseline and GPU implementations.

## Baselines and hardware ceilings

These measurements are yardsticks for every version; none of them is one of our versions. They ran on the same GPU model as the version benchmarks: an NVIDIA RTX 4000 Ada Generation (sm_89, 20 GB) on Euler. Some Euler nodes have the smaller RTX 4000 SFF Ada instead, which has lower memory bandwidth and clocks. Our job scripts stop on any other GPU model, so no table in this report mixes cards. Code and fairness notes are in [`baselines/README.md`](../baselines/README.md).

### Measured ceilings

| Ceiling | Measured (boost clocks) | Nsight Compute peak (base clocks) |
| --- | ---: | ---: |
| DRAM read bandwidth | 334.7 GB/s | 341.7 GB/s |
| DRAM copy bandwidth (read + write) | 309.1 GB/s | — |
| FP32 FMA throughput | 21.5 TFLOP/s | 18.4 TFLOP/s |
| Ridge point (FP32 ÷ read bandwidth) | 64 FLOP/byte | 54 FLOP/byte |

The bandwidth test streams large arrays with coalesced `float4` accesses. The FMA test runs 8 independent FMA chains per thread entirely in registers. Each reports the best of several runs ([`micro/`](../micro)). Read bandwidth reaches 98% of the peak Nsight Compute reports, so the memory roof in our roofline plots is achievable in practice. The measured compute ceiling is higher than Nsight Compute's because Nsight Compute locks the GPU to base clocks while profiling. We compare profiled kernels against the Nsight Compute peaks, and benchmark timings against the measured ceilings.

### FAISS GPU exact search

FAISS `GpuIndexFlatL2` is exact FP32 brute-force search, the same problem we solve. We time it in two modes ([`baselines/faiss_flat.py`](../baselines/faiss_flat.py)):

- **Resident:** the database is added to the GPU index once, and each timed call only searches. This is how FAISS is normally used.
- **End-to-end:** each timed call builds the index, copies the 1M-vector database to the GPU and searches. This is the same work our `search()` interface does on every call, so it is the like-for-like comparison.

Each latency is the median of 5 timed calls after one warm-up, with k = 10.

| Batch | v3 | FAISS end-to-end | FAISS resident | FAISS recall@10 |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 28.5 queries/s | 27.2 queries/s | 230 queries/s | 1.0000 |
| 10 | 173 queries/s | 277 queries/s | 2,350 queries/s | 1.0000 |
| 100 | 351 queries/s | 2,659 queries/s | 17,448 queries/s | 0.9990 |
| 1,000 | 390 queries/s | 15,522 queries/s | 30,987 queries/s | 0.9992 |
| 10,000 | 401 queries/s | 28,260 queries/s | 30,790 queries/s | 0.9993 |

- **The gap to close.** At 10,000 queries, FAISS end-to-end is 70× faster than v3, and resident FAISS is 77× faster.
- **Copying the database is a fixed cost of about 30 ms per call.** The two FAISS modes differ by 29–32 ms at every batch size, which is the cost of building the index and copying 512 MB to the GPU (at least 16 GB/s). v3's single-query latency minus its 2.5 ms distance kernel leaves about the same 32 ms. At one query, v3 and FAISS end-to-end are therefore about equally fast (35.1 vs 36.7 ms). Every version pays this cost on every call because of the shared `search()` interface, so at small batches no kernel improvement can help much.
- **Recall.** FAISS recall@10 (0.9990–0.9993) matches v3's (0.9990–0.9994). FAISS computes distances as ‖q‖² − 2q·x + ‖x‖², so rounding can reorder near-ties.

### cuBLAS distance GEMM

v4 and v6 compute distances as ‖q‖² − 2q·x + ‖x‖², which makes the dominant step the matrix product C = Q·Xᵀ (B × 128 times 128 × 1,000,000). We time that product with cuBLAS ([`baselines/cublas_gemm.cu`](../baselines/cublas_gemm.cu)):

- **FP32:** `cublasSgemm` with default math (no TF32). This is the reference for v4's tiled kernel.
- **FP16:** `cublasGemmEx` with FP16 inputs and FP32 accumulation on Tensor Cores. This is the reference for v6's WMMA kernel.

Times are kernel time only (CUDA events, median of 5): no transfers, norms or top-k. Results are checked exactly against the CPU on sampled entries. Batches stop at 2,048 because cuBLAS's 32-bit interface requires B × N < 2³¹ elements.

| Batch | FP32 time | FP32 throughput | FP16 time | FP16 throughput |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 1.56 ms | 0.16 TFLOP/s | 0.79 ms | 0.32 TFLOP/s |
| 10 | 1.71 ms | 1.50 TFLOP/s | 0.91 ms | 2.82 TFLOP/s |
| 100 | 2.90 ms | 8.83 TFLOP/s | 2.12 ms | 12.09 TFLOP/s |
| 1,000 | 20.44 ms | 12.53 TFLOP/s | 13.60 ms | 18.82 TFLOP/s |
| 2,048 | 42.26 ms | 12.41 TFLOP/s | 27.73 ms | 18.90 TFLOP/s |

**Small batches are limited by reading the database.** Reading X once at 334.7 GB/s takes 1.53 ms in FP32 (512 MB) and 0.76 ms in FP16 (256 MB). The measured times at one query are 1.56 ms and 0.79 ms.

**Large batches are limited by writing the distance matrix.** C holds B × N FP32 values, and each one takes 2d = 256 FLOPs to compute, so the GEMM performs 256 ÷ 4 = 64 FLOPs per byte written at every batch size. Even with unlimited arithmetic, writing C at 309–335 GB/s caps the GEMM at about 20–21 TFLOP/s.

- **FP16 is at that cap.** It reaches 18.9 TFLOP/s, 88–95% of the cap, and writes C at about 295 GB/s (4.0 GB in 13.6 ms at 1,000 queries). The Tensor Cores are mostly idle, waiting on memory.
- **FP32 is below it.** It reaches 12.5 TFLOP/s, 58% of the measured FMA ceiling. Because 64 FLOP/byte sits right at the measured ridge point, the arithmetic limit and the memory limit for FP32 are both about 21 TFLOP/s, and SGEMM reaches neither.

### What the baselines mean for v4–v6

- **v4 (tiled GEMM, then top-k).** cuBLAS FP32 is the target for v4's distance kernel. At 1,000 queries it takes 20.4 ms to write a 4 GB distance matrix, and top-k then has to read those 4 GB back, which takes at least 12 ms. That is about 32 ms per 1,000 queries, or at most about 31,000 queries/s before transfers, roughly where resident FAISS is. A v4 that matches cuBLAS would reach FAISS's level, but it cannot go much further while it writes the full matrix.
- **v6 (Tensor Cores).** Tensor Cores make the arithmetic cheap, but a v6 that writes the FP32 distance matrix hits the same write limit. Even cuBLAS FP16 is only 1.5× faster than FP32 at large batches. Writing FP16 distances would halve the bytes, but it would not be exact: SIFT squared distances reach millions, far above FP16's maximum of 65,504.
- **v5 (fused distance and top-k).** Selecting the top-k inside the distance kernel removes both the write and the read-back of the matrix. That is the only way past this limit, so v5's advantage should show at large batches.

### Reproducing

```bash
bash scripts/setup_faiss.sh       # once, on a login node: Python venv with faiss-gpu and matplotlib
sbatch slurm/baselines.sbatch     # micro + cublas + faiss -> results/micro.csv, cublas_gemm.csv, benchmark.csv
$HOME/.venvs/vecsearch-faiss/bin/python scripts/plot.py   # -> results/plots/
```
## CPU implementations

We implemented four versions of the CPU search:

- **v1:** Serial implementation.
- **v1.1:** SIMD vectorization of distance computation.
- **v1.2:** SIMD with cache blocking.
- **v2:** Cache-blocked implementation parallelized using OpenMP.

### Hardware

The experiments were performed on Euler using the AMD EPYC 9254
processor (Zen 4).

| Specification | Value |
| --- | --- |
| Sockets | 2 |
| Cores per socket | 24 |
| Threads per core | 2 |
| Total physical cores | 48 |
| Total logical processors | 96 |
| L1 data cache | 32 KiB |
| L2 cache | 1 MiB |
| L3 cache | 32 MiB per instance |
| Cache line size | 64 bytes |

### Serial implementation (v1)

For each query vector, we compute the squared L2 distance to
every database vector. We maintain a sorted array of the k
nearest neighbors and update it whenever a candidate has a
distance smaller than the current k-th nearest neighbor.

### SIMD implementation (v1.1)

We vectorized the distance computation using OpenMP SIMD
reduction.

```cpp
#pragma omp simd reduction(+:distance)
for (std::size_t i = 0; i < dim; i++)
{
    float diff = base[i] - query[i];
    distance += diff * diff;
}
```

We also studied the effect of k on the execution time of
the serial and SIMD implementations.

k = {10, 20, 40, 80, 100}

![Serial implementation](../results/cpu/serial_scaling.png)

![Serial vs SIMD](../results/cpu/simd_comparison.png)

The serial implementation is relatively insensitive to k.
The effect of k becomes more noticeable in the SIMD
implementation, suggesting that top-k selection becomes
more significant as distance computation gets faster.

### Cache blocking (v1.2)

Instead of traversing the entire database for each query,
we process multiple queries together against blocks of
database vectors. This allows us to reuse database vectors
across multiple queries.

We experimented with the following block sizes:

- Query block sizes: 1, 4, 8, 16, 32, 64
- Database block sizes: 32, 64, 128, 256, 512, 1024, 2048

![Cache-blocking heatmap](../results/cpu/cache_blocking_heatmap.png)

Among the 42 configurations, a query block size of 32 and
a database block size of 32 performed best.

The combined size of these vector blocks is:

$$
(32 + 32) \times 128 \times 4 = 32 \text{ KiB}
$$

This matches the nominal L1 data cache capacity of the CPU.
The top-k arrays require additional cache space.

### OpenMP implementation (v2)

We parallelized the outer query-block loop using OpenMP.

```cpp
#pragma omp parallel for schedule(static)
```

Since the query blocks are independent, each thread can
compute distances and maintain its top-k arrays without
explicit synchronization.

We performed a strong-scaling study with 1, 2, 4, 8, 16,
24, and 48 threads, keeping both block sizes fixed at 32.

![Execution time](../results/cpu/omp_execution_time.png)

![Speedup](../results/cpu/omp_speedup.png)

![Efficiency](../results/cpu/omp_efficiency.png)

Speedup and parallel efficiency are calculated as:

$$
S(p) = \frac{T(1)}{T(p)}
$$

$$
E(p) = \frac{S(p)}{p}
$$

At 48 threads, we achieve a strong-scaling speedup of 21.9x
and a parallel efficiency of 45.6%.

### Overall performance

![CPU performance summary](../results/cpu/cpu_performance_summary.png)

SIMD and cache blocking improve the single-threaded
performance, while OpenMP provides further speedup by
parallelizing the search across query blocks.

### Correctness

All four CPU implementations achieve a recall@10 of 0.9992
and a tie-aware recall@10 of 1.0. All 80 misses are due to
distance ties.

### Code and results

- [CPU implementations](../src/cpu/)
- [Shared CPU functions](../src/common/cpu_topk.cpp)
- [Slurm scripts](../slurm/cpu/)
- [Benchmark results and plots](../results/cpu/)
- [Plotting notebook](../results/cpu/plots.ipynb)


## v3: Naive CUDA

v3 is the most direct GPU translation of exact top-k search: one thread per (query, database vector) pair computes a squared L2 distance, and a second kernel selects the k smallest distances per query. It is the baseline for the CUDA versions. It is exact, and the roofline below shows it is entirely memory-bound, which is the problem v4 is designed to fix.

Code: [`src/cuda/v3_naive.cu`](../src/cuda/v3_naive.cu), [`src/cuda/topk.cu`](../src/cuda/topk.cu) (shared with v4), test [`tests/test_search.cpp`](../tests/test_search.cpp).

### Design

**Distance kernel.** The grid is ⌈N/256⌉ × B blocks of 256 threads. Thread *i* of block row *q* computes

  D[q][i] = Σⱼ (q_j − x_ij)²

with one subtraction and one fused multiply-add per dimension, and writes the result to a B × N distance matrix in global memory. All threads of a block read the same query element at each step, so query reads are broadcasts. Adjacent threads read rows of the database that are d × 4 = 512 bytes apart, so database reads are not coalesced. Nothing is staged in shared memory, and no loaded database vector is reused for a second query.

**Top-k kernel.** One block of 256 threads handles one query row. Each thread scans a strided slice of the row (so global reads are coalesced) and keeps a private sorted list of its k best candidates using insertion. The block then merges the 256 lists in k rounds. In each round, a warp-shuffle argmin within each warp and a second argmin across the 8 warp results find the smallest head. The thread that owns it advances its list. Ties are broken by the smaller database index, so results are deterministic. The kernel is templated on a maximum k (16, 32, 64, 128 or 256), and the per-thread lists live in local memory.

**Memory limit.** A full distance matrix for SIFT1M (10,000 × 1,000,000 floats) is 40 GB, twice the 20 GB on the test GPU. `search()` therefore processes queries in chunks: the chunk size is the number of distance rows that fit in 80% of the free device memory (capped at the 65,535 grid-y limit). With the 512 MB database resident, that is roughly 3,700 queries per chunk on a 20 GB card (estimated from the sizing rule, not logged).

**Interface.** Like every version, v3 implements the shared `search()` function. That function takes host pointers, so each call allocates device memory, copies the database and queries to the GPU, and copies the results back. Benchmark latencies therefore include these transfers.

### Correctness

**Unit test.** `tests/test_search.cpp` compares v3 against a CPU brute-force search on random integer-valued vectors (values 0–255, as in SIFT). With integer inputs every squared distance is exactly representable in FP32, so indices and distances must match exactly, including tie order. The cases cover an odd dimension (d = 7), k values across the template buckets (10, 37, 64, 100), k larger than N (padding with index −1), and N = 200,000 with B = 128. All cases pass on the RTX 4000 Ada.

**SIFT1M.** Against the dataset's ground truth, recall@10 is 1.0000 for batches of 1 and 10 queries, and 0.9990–0.9994 for larger batches. Plain recall@k cannot distinguish ties from errors, so the benchmark driver also reports a tie-aware recall: it recomputes each returned neighbor's distance on the CPU in double precision and counts it correct if it is no farther than the k-th ground-truth neighbor. For the full 10,000-query set:

| Metric | Value |
| --- | --- |
| recall@10 | 0.9994 |
| tie-aware recall@10 | 1.0000 |
| misses | 56 |
| misses at exactly the 10th true distance | 56 |
| misses farther than the 10th true distance | 0 |

Every miss returns a different vector at exactly the same distance as the 10th ground-truth neighbor, so v3 is exact up to distance ties.

### Performance

All runs used SIFT1M (N = 1,000,000, d = 128), k = 10 and an NVIDIA RTX 4000 Ada (sm_89, 20 GB) on Euler. Each latency is the median of 5 timed `search()` calls after one untimed warm-up call, and includes host–device transfers.

| Batch | Latency | Throughput | recall@10 |
| ---: | ---: | ---: | ---: |
| 1 | 35.1 ms | 28.5 queries/s | 1.0000 |
| 10 | 57.7 ms | 173.4 queries/s | 1.0000 |
| 100 | 285.1 ms | 350.7 queries/s | 0.9990 |
| 1,000 | 2.57 s | 389.6 queries/s | 0.9994 |
| 10,000 | 24.9 s | 401.3 queries/s | 0.9994 |

Throughput levels off at about 400 queries/s, or 2.5 ms per query, because every query costs the same fixed amount of work: one full pass over the database. At small batches a fixed per-call cost dominates instead. A single query takes 35 ms, of which the distance kernel accounts for about 2.5 ms (from the roofline profile below). Most of the remainder is copying the 512 MB database to the GPU on every call. We did not time the copy inside v3, but FAISS's resident and end-to-end modes differ by the same ~30 ms at every batch size (see Baselines above), which is about 16 GB/s.

### Roofline analysis

We profiled one `search()` call on 100 queries with Nsight Compute (`slurm/ncu.sbatch`; summary from `scripts/roofline.py`, raw counters in `results/ncu/`). Nsight Compute locks the GPU to base clocks while profiling, so the peaks below are measured at those clocks (1.5 GHz SM clock), and kernel times are slightly longer than in the benchmark.

| | Distance kernel | Top-k kernel |
| --- | ---: | ---: |
| Time | 244.8 ms | 2.85 ms |
| FP32 operations | 38.4 GFLOP | ~0 (comparisons only) |
| DRAM traffic | 51.6 GB | 0.40 GB |
| L2 traffic | 127.0 GB | 0.88 GB |
| Arithmetic intensity | 0.74 FLOP/byte | — |
| Achieved compute | 156.8 GFLOP/s (0.85% of 18.4 TFLOP/s) | — |
| Achieved DRAM bandwidth | 210.8 GB/s (62% of 341.7 GB/s) | 141.1 GB/s (41%) |

The ridge point of the device is 18,432 / 341.7 ≈ 54 FLOP/byte. The distance kernel takes 99% of the GPU time and sits at 0.74 FLOP/byte, about 70× below the ridge, so it is firmly memory-bound. It reaches 62% of the memory-bandwidth roof and less than 1% of FP32 peak.

The counters match the kernel's structure exactly:

- **FLOPs.** 12.8 billion FADD and 12.8 billion FFMA instructions for 100 × 10⁶ × 128 elements: 3 FLOPs per element (subtract, then multiply-add).
- **DRAM reads.** 51.2 GB is exactly 100 × 512 MB. Every query streams the entire database from DRAM; there is no reuse across queries.
- **Arithmetic intensity.** Per (query, vector) pair the kernel does 3d = 384 FLOPs and moves 4d = 512 bytes of database plus a 4-byte distance write: 384 / 516 = 0.744 FLOP/byte, matching the measured 0.74. Because nothing is reused, this intensity does not depend on the batch size, which is why larger batches do not help.
- **L2 traffic.** 127 GB passes through L2 against 51.6 GB from DRAM, about 2.5× more. We attribute this to the 512-byte stride between adjacent threads, which defeats L1 caching of database rows, but the counters alone do not prove the cause.

These numbers also bound what v3 could ever achieve. At the measured 342 GB/s, streaming 516 MB per query allows at most about 660 queries/s, and v3 already reaches about 400. Faster versions must therefore reduce the bytes moved per query, not just access memory more efficiently.

### What v3 tells the later versions

- **Reuse is the main lever.** Tiling the distance computation as a matrix multiply (v4) lets each database vector loaded on-chip serve many queries, raising arithmetic intensity roughly in proportion to the tile size.
- **The distance matrix is cheap now but will not stay cheap.** In v3 it is about 1.5% of DRAM traffic (4 MB written and 4 MB read back per query, against 512 MB of database reads). Once v4 removes the database traffic, writing and re-reading the B × N matrix becomes the dominant cost and caps intensity. That is what the fused top-k in v5 removes.
- **Exactness needs a tie-aware check.** SIFT1M's ground truth breaks ties differently from our kernels, so plain recall@k sits slightly below 1.0 for an exact search. The benchmark's tie-aware recall separates ties from real errors for every version.

### Reproducing

```bash
bash scripts/get_sift1m.sh                          # once, on a login node
sbatch slurm/v3_test.sbatch                         # correctness test
sbatch --export=ALL,VERSION=v3 slurm/bench.sbatch   # benchmark sweep -> results/benchmark.csv
sbatch slurm/ncu.sbatch                             # Nsight Compute -> results/ncu/, results/roofline.csv
```

## v4: Tiled CUDA

v4 computes distances as a matrix product, ‖q − x‖² = ‖q‖² − 2 q·x + ‖x‖², so the expensive part is C = Q·Xᵀ, and computes that product with a shared-memory tiled GEMM. Each database slice loaded on-chip now serves 128 queries instead of one. Top-k selection is unchanged from v3. v4 is exact, up to 34.5× faster than v3 at large batches, and moves the distance kernel from 0.74 to 32.7 FLOP/byte on the roofline, at 50% of the FP32 peak.

We built the distance kernel in three stages and kept each one buildable for comparison: simple shared-memory tiling (`v4-simple`), 4 × 4 register blocking (`v4-4x4`), and the final kernel with 8 × 8 register blocking, `float4` loads and double buffering (`v4`).

Code: [`src/cuda/v4_tiled.cu`](../src/cuda/v4_tiled.cu), [`src/cuda/topk.cu`](../src/cuda/topk.cu) (shared with v3), test [`tests/test_search.cpp`](../tests/test_search.cpp). The tuning experiments are in [`zPlayground/Nitesh/2026-12-03-distance-tuning/`](../zPlayground/Nitesh/2026-12-03-distance-tuning/).

### Design

**Norms.** `row_norms_kernel` computes ‖x‖² for every database vector and ‖q‖² for every query, once per `search()` call. One warp handles one vector: each lane sums every 32nd element and the lanes combine their sums with warp shuffles.

**Distance kernel (default: `dist_regtile8_kernel`).** Each block of 16 × 16 threads computes a 128 × 128 tile of the distance matrix (128 queries × 128 database vectors), walking the 128 dimensions in slices of 8:

1. Each thread loads one `float4` of the query slice and one of the database slice (a 128 × 8 slice is 256 `float4`s) and stores them transposed in shared memory. Rows are padded by 4 floats so every row start stays 16-byte aligned.
2. For each of the 8 dimensions in the slice, a thread reads 8 query values and 8 database values from shared memory as four `float4`s and performs all 8 × 8 = 64 multiply-adds from registers. Every value read from shared memory feeds 8 multiply-adds.
3. The slices are double-buffered. While the block computes on one buffer, each thread already holds the next slice in registers and writes it into the other buffer afterwards, so each slice needs one `__syncthreads()` instead of two.
4. After the last slice, each thread writes its 64 outputs as ‖q‖² + ‖x‖² − 2·(q·x), as 16 `float4` stores.

A thread owns two groups of four rows (ty·4 … ty·4+3 and 64 + ty·4 …) and the same two groups of columns. Four neighbouring values make each group a single `float4` read, and splitting the groups 64 apart keeps a warp's reads on neighbouring addresses, so they are conflict-free. The compiler reports 125 registers per thread, 0 bytes of spills and 16.9 KB of shared memory, and `__launch_bounds__(256, 2)` keeps two blocks (512 threads) per SM. The kernel needs the dimension to be a multiple of 4. Otherwise `distances()` falls back to the 4 × 4 kernel.

**Distance kernel (comparison: 4 × 4 register blocking).** Building with `-DV4_REGTILE_4X4` (`make v4-4x4`) uses `dist_regtile_kernel`, the first register-blocked version: 64 × 64 tiles, slices of 16, scalar loads, and 4 × 4 outputs per thread spread out at rows ty + 16a and columns tx + 16b. Every value read from shared memory feeds 4 multiply-adds. It uses 64–66 registers per thread with no spills and 8.3 KB of shared memory, which allows 3 blocks per SM. These results were labelled `v4` before the tuning.

**Distance kernel (comparison: simple tiling).** Building with `-DV4_SIMPLE_TILING` (`make v4-simple`) uses `dist_tiled_kernel`: the textbook 32 × 32 shared-memory tile with one output per thread. Each value loaded from global memory is reused 32 times, but every multiply-add needs two shared-memory reads. It uses 32–40 registers per thread with no spills.

**Top-k and memory limit.** As in v3, the distance kernel writes a chunk of the B × N matrix to global memory and `topk_rows_device` (one block of 256 threads per query) selects the k smallest per row. The chunk size uses the same rule as v3: the number of distance rows that fit in 80% of free device memory.

**Exactness of the expanded form.** Expanding the square can lose precision when ‖q‖² + ‖x‖² is much larger than the distance. SIFT1M components are integers from 0 to 255 and d = 128, so every norm, dot product and partial sum is an integer below 2²⁴ and is exact in FP32. The expanded form therefore gives bit-identical distances to the direct form on this data, whatever order a kernel adds the terms in.

### Tuning the distance kernel

We measured the three changes one at a time with a standalone harness that times only the distance kernel and checks every kernel exactly against the CPU, including shapes with partial tiles, a database size that is not a multiple of 4, and d = 132. The times below are for 1,000 queries × 1,000,000 vectors × 128 at the GPU's normal (boost) clocks, so they are lower than the Nsight Compute times further down, which use base clocks.

| Kernel | Time | GFLOP/s | vs 4 × 4 | Registers | Shared memory |
| --- | ---: | ---: | ---: | ---: | ---: |
| 4 × 4 register tile (`v4-4x4`) | 50.6 ms | 5,057 | 1.00× | 64 | 8.3 KB |
| + `float4` loads, 4 × 4 per thread | 38.4 ms | 6,660 | 1.32× | 45 | 8.7 KB |
| + 8 × 8 per thread, 128 × 128 tile | 25.7 ms | 9,972 | 1.97× | 115 | 8.4 KB |
| + double buffering (`v4`) | 25.7 ms | 9,960 | 1.97× | 125 | 16.9 KB |

- **`float4` loads give 1.3×.** Giving each thread four neighbouring rows and columns, instead of rows 16 apart, turns 8 scalar shared-memory reads per step into 2 `float4` reads. Global loads and the output stores become `float4` too. The arithmetic is the same, with fewer instructions around it.
- **8 × 8 outputs per thread give another 1.5×.** Four times as many multiply-adds per shared-memory read, and the 128-row tile halves how often the database is read from DRAM.
- **Double buffering adds nothing measurable on this GPU.** Each slice keeps a thread busy for 512 multiply-adds, and with two blocks per SM one block computes while the other waits for its loads, which already hides the load latency. It costs 10 more registers and twice the shared memory. We kept it in the final kernel as planned, and the table records that it does not pay off here.

### Correctness

**Unit test.** `tests/test_search.cpp` (the same test as v3) passes for all three kernels on Euler's RTX 4000 Ada GPUs, with exact matches of indices and distances, including tie order. The cases cover dimensions that are not a multiple of the tile (d = 7, which uses the 4 × 4 fallback, and d = 16), database sizes that are not a multiple of the tile (N = 50, 1,000, 4,097), fewer queries than a tile (B = 2, 3, 5), k across the template buckets, and N = 200,000 with B = 128 and B = 1,024.

**SIFT1M.** recall@10 is identical to v3's at every batch size: 1.0000 for 1 and 10 queries, 0.9990 for 100, and 0.9994 for 1,000 and 10,000. All three kernels produce bit-identical distance matrices and use the same top-k kernel, so they return the same neighbors. The tie-aware recall is 1.0000 at every batch size:

| Batch | recall@10 | tie-aware recall@10 | misses | misses at exactly the 10th true distance | misses farther |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 1.0000 | 1.0000 | 0 | 0 | 0 |
| 10 | 1.0000 | 1.0000 | 0 | 0 | 0 |
| 100 | 0.9990 | 1.0000 | 1 | 1 | 0 |
| 1,000 | 0.9994 | 1.0000 | 6 | 6 | 0 |
| 10,000 | 0.9994 | 1.0000 | 56 | 56 | 0 |

These are the same misses as v3's, so v4 is exact up to distance ties.

### Performance

Same setup as v3: SIFT1M, k = 10, RTX 4000 Ada, median of 5 timed `search()` calls after one warm-up, including host–device transfers.

| Batch | v3 | v4-simple | v4-4x4 | v4 | v4 vs v3 | v4 vs v4-4x4 | FAISS end-to-end |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 35.1 ms | 37.8 ms | 37.3 ms | 36.4 ms | 0.96× | 1.02× | 36.7 ms |
| 10 | 57.7 ms | 38.3 ms | 37.2 ms | 36.6 ms | 1.6× | 1.02× | 36.1 ms |
| 100 | 285.1 ms | 59.0 ms | 46.9 ms | 43.6 ms | 6.5× | 1.08× | 37.6 ms |
| 1,000 | 2.57 s | 268.8 ms | 168.3 ms | 147.1 ms | 17.4× | 1.14× | 64.4 ms |
| 10,000 | 24.9 s | 1.93 s | 954.5 ms | 721.4 ms | 34.5× | 1.32× | 353.9 ms |

In throughput, v4 goes from 27.4 queries/s at one query to 13,861 queries/s at 10,000, where v3 levels off at about 400.

![Throughput vs. batch size for v3 and the three v4 distance kernels](../results/plots/v4_variants.png)

- **The speedup grows with the batch.** Each database tile loaded on-chip is reused by up to 128 queries, so the more queries there are, the less database traffic each one costs. v3 pays a full pass over the database per query at every batch size.
- **At 1–10 queries the database copy dominates.** All versions, including FAISS end-to-end, take about 36 ms there, which is the ~30 ms fixed cost of copying 512 MB to the GPU (see Baselines). v4 is 1.3 ms slower than v3 at one query, about the time to compute the norms of all 1M database vectors (1.6 ms in the profile below), which v3 does not need.
- **Each kernel step matters more as the GEMM grows.** The three v4 kernels are within 5% of each other at 1–10 queries. At 10,000 queries the 4 × 4 kernel is 2.0× faster than simple tiling and the tuned kernel another 1.32×. End to end the tuning gains less than the kernel's 2.5× (see below) because the distance kernel is now a smaller share of the total.
- **FAISS end-to-end is still 2.0–2.3× faster** at 1,000–10,000 queries, down from 2.6–2.7× with the 4 × 4 kernel. The roofline below shows where the rest goes.

### Roofline analysis

We profiled one `search()` call on 1,000 queries for each kernel variant (`slurm/ncu.sbatch`), at base clocks as for v3.

| | v4 distance (8 × 8) | v4-4x4 distance | v4-simple distance | Top-k | Norms (2 launches) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Time | 28.9 ms | 73.3 ms | 217.8 ms | 16.4 ms | 1.6 ms |
| FP32 operations | 265.2 GFLOP | 265.2 GFLOP | 265.2 GFLOP | ~0 | 0.39 GFLOP |
| DRAM traffic | 8.1 GB | 12.3 GB | 20.5 GB | 4.05 GB | 0.52 GB |
| Arithmetic intensity | 32.7 FLOP/byte | 21.7 FLOP/byte | 12.9 FLOP/byte | — | 0.74 FLOP/byte |
| Achieved compute | 9,185 GFLOP/s (49.8% of peak) | 3,618 GFLOP/s (19.6%) | 1,218 GFLOP/s (6.6%) | — | — |
| Achieved DRAM bandwidth | 281.1 GB/s (82%) | 167.2 GB/s (49%) | 94.2 GB/s (28%) | 246.9 GB/s (72%) | 332 GB/s (97%) |
| SM throughput (% of peak) | 60.8% | 94.9% | 73.9% | 44.9% | 18.1% |

In v4, the distance kernel takes 62% of the GPU time, top-k 35% and the norms 3%. With the 4 × 4 kernel the split was 80%, 18% and 2%.

![Roofline with the three v4 distance kernels, v3 and v5 at their largest profiled batch](../results/plots/roofline_v4.png)

Each tuning step moves the distance kernel up and to the right: more FLOP per DRAM byte, and a larger share of the roof. The tuned kernel sits close to the DRAM slope, which is why it is now memory-bound.

The counters match the design:

- **FLOPs.** 2 × B × N × d = 256 GFLOP for 1,000 queries. The kernels compute 1,024 query rows because 1,000 is not a multiple of the tile (8 tiles of 128, or 16 of 64): 2 × 1,024 × 10⁶ × 128 = 262 GFLOP. Adding the norm epilogue (a few FLOPs per output) accounts for the measured 265.2 GFLOP.
- **DRAM traffic.** The 4 GB distance matrix is written once. The database is read once per row of query tiles: 8 tiles of 128 for v4 (8 × 512 MB = 4.1 GB, 8.1 GB in total), 16 tiles of 64 for v4-4x4 (8.2 GB, 12.3 GB in total) and 32 tiles of 32 for v4-simple (16.4 GB, 20.5 GB in total). L2 is far smaller than the 512 MB database, so a database tile is not still cached when the next row of query tiles needs it.
- **Arithmetic intensity.** Reuse raised it from 0.74 FLOP/byte (v3) to 12.9 (simple), 21.7 (4 × 4) and 32.7 (8 × 8), 44× more work per byte moved.

**What limits the distance kernel.** The 4 × 4 kernel was limited by instructions: DRAM ran at only 49% of its peak while the SMs were 95% busy, and most issue slots went to shared-memory loads, address arithmetic and bounds checks rather than FMAs. The tuned kernel removes most of that overhead. FMAs now get 50% of the FP32 peak, SM throughput is down to 61%, and DRAM runs at 82% of its peak. At 32.7 FLOP/byte the kernel is still below the ridge point (54 FLOP/byte), and it is now memory-bound in practice as well as on paper. Further gains have to come from moving fewer bytes, not from more arithmetic per byte loaded.

**Comparison with cuBLAS.** cuBLAS SGEMM computes the same Q·Xᵀ for 1,000 queries in 20.4 ms at boost clocks (12.5 TFLOP/s). The tuned kernel takes 25.7 ms at boost clocks in the tuning harness, which also includes adding the norms. That is about 1.25× slower than cuBLAS, down from about 2.5× for the 4 × 4 kernel. A cuBLAS GEMM followed by a separate norm kernel takes 45.5 ms in the same harness, because it writes the 4 GB matrix and then reads and writes it again. Adding the norms while writing is worth more than the remaining GEMM gap.

**Top-k is now a third of the GPU time.** It reads the 4 GB matrix at 247 GB/s, 72% of the DRAM peak. A faster scan can save at most about a quarter of that, because it is already close to the bandwidth limit, and `topk.cu` is shared with v3. Removing the read entirely requires not writing the matrix, which is v5's job.

**Small batches behave differently.** We also profiled 10 queries:

| Kernel (10 queries) | v4 | v4-4x4 | Notes |
| --- | ---: | ---: | --- |
| Distance | 3.21 ms | 4.56 ms | One query tile holds only 10 real queries: 92% of the FLOPs are padding with 128-row tiles, 84% with 64-row tiles |
| Top-k | 2.13 ms | 2.14 ms | reads 40 MB at 19 GB/s, 5.6% of the DRAM peak |
| Norms (2 launches) | 1.56 ms | 1.56 ms | the same as at 1,000 queries |

The tuned kernel is faster even though it computes twice as much padding, because its per-FLOP cost is lower. Top-k launches one block per query, so 10 queries give 10 blocks of 256 threads to scan 1M distances each, and most of the GPU sits idle. At the bandwidth it reaches for 1,000 queries, the same 40 MB would take about 0.16 ms, 13× less. Splitting each row across many blocks and merging the partial lists would recover this. At 1–10 queries the end-to-end latency is still dominated by the ~30 ms database copy, so the gain would show in kernel time rather than in the benchmark table.

### What v4 tells the later versions

- **Reuse and fewer instructions per FMA work.** Each step (one query per load in v3, 32 in v4-simple, 64 with 4 × 4 outputs, 128 with 8 × 8 outputs and `float4`) raised throughput, and the last step brought the kernel within about 1.25× of cuBLAS. Double buffering did not help on top of 8 × 8.
- **The distance kernel is now memory-bound.** Of its 8.1 GB of DRAM traffic, 4 GB is writing the distance matrix and 4.1 GB is re-reading the database once per row of 8 query tiles. Launching the grid so that consecutive blocks share a database tile instead of a query tile might let L2 serve the re-reads. We have not tested this.
- **The distance matrix is the main remaining cost.** Writing it in the distance kernel and reading it back in top-k account for over half of v4's DRAM traffic and most of the top-k time. That is exactly what the fused top-k in v5 removes.
- **Register budget for fusion.** The tuned kernel uses 125 of the 128 registers allowed for two blocks per SM, so a fused kernel cannot add a per-thread top-k list to it without losing occupancy. The 4 × 4 kernel (64–66 registers) leaves room for about 20 more before dropping from 3 to 2 blocks per SM.

### Reproducing

```bash
sbatch slurm/v4_test.sbatch                                             # correctness tests (v4 and v4-4x4)
sbatch --export=ALL,VERSION=v4 slurm/bench.sbatch                       # benchmark sweep -> results/benchmark.csv
sbatch --export=ALL,VERSION=v4-4x4 slurm/bench.sbatch                   # 4 x 4 kernel comparison
sbatch --export=ALL,VERSION=v4-simple slurm/bench.sbatch                # simple-tiling comparison
sbatch --export=ALL,VERSION=v4,BATCH=1000 slurm/ncu.sbatch              # Nsight Compute -> results/ncu/, results/roofline.csv
sbatch --export=ALL,VERSION=v4-4x4,BATCH=1000 slurm/ncu.sbatch
sbatch --export=ALL,VERSION=v4-simple,BATCH=1000 slurm/ncu.sbatch
sbatch --export=ALL,VERSION=v4,BATCH=10 slurm/ncu.sbatch                # small-batch profiles
sbatch --export=ALL,VERSION=v4-4x4,BATCH=10 slurm/ncu.sbatch
cd zPlayground/Nitesh/2026-12-03-distance-tuning && sbatch run.sbatch  # kernel-only tuning table
```

Some Euler nodes carry both GPU models under the same Slurm GPU type, so a job can land on an RTX 4000 SFF Ada. `slurm/require_gpu.sh` stops such jobs before they run; resubmit them.

## v5: Fused CUDA top-k

V5 keeps V4's register-blocked distance computation and performs top-k
selection inside the distance kernel, so the dense B×N distance matrix is never
materialized. On the full-size RTX 4000 Ada, the tuned implementation is faster
than same-job V4 (the 4 × 4 kernel, now `v4-4x4`) in all ten measured
configurations: **1.07–1.73× at k=10** and **1.61–14.98× at k=100**, with
tie-aware recall 1.0 throughout. It was not re-measured against the newer 8 × 8
V4 kernel; across separate jobs it is still faster end-to-end at k=10, but its
fused kernel is slower than V4's 8 × 8 distance and top-k kernels combined (see
below).

Code: [`src/cuda/v5_fused.cu`](../src/cuda/v5_fused.cu) implements `search()`,
allocation, transfers, chunk planning and hierarchical merging; its private
include [`src/cuda/v5_tiled.cuh`](../src/cuda/v5_tiled.cuh) contains the tiled
fused kernel. They compile together into one V5 implementation. Tests:
[`tests/v5_correctness.cpp`](../tests/v5_correctness.cpp) and the shared
[`tests/test_search.cpp`](../tests/test_search.cpp).

### Design

**Distance reuse from V4.** The kernel evaluates ‖q‖² + ‖x‖² − 2q·x. Database
norms are computed once per `search()` call, and query norms once per internal
batch. The GEMM uses 64 database columns, 16 dimensions per shared-memory
slice, padded/transposed operand tiles, and 4×4 register outputs per thread
(adapted from V4's 4 × 4 `dist_regtile_kernel`, revision `a16c631`, now built
as `v4-4x4`). V5 does not use the later 8 × 8 `float4` V4 kernel. Query tiles contain 8/16/32/64 rows; larger k caps the tile at 32
or 16 rows to bound shared storage. The host processes up to 2,048 queries per
internal batch and copies the database once per call.

**On-chip selection.** Each block owns one query tile and one database chunk,
which it scans in 64-vector tiles. Completed distances go into a compact shared
buffer instead of a global distance matrix. A warp owns one query during
selection: its lanes sort the 64 incoming pairs with a bitonic network and merge
them with the ascending retained list. Distances and indices travel together,
ordered by distance and then by smaller ID. The register network has
128/256/512 slots for k≤64/128/256; strides below 32 use lane shuffles and
larger strides exchange registers within a lane. A candidate that cannot beat
the retained kth pair is rejected exactly, and a tile skips selection when no
query in the block improves. Every database vector is still compared: this is
exhaustive search, not approximate pruning.

**Chunk length and occupancy.** Every chunk starts with an empty top-k list,
and while a list is filling almost every tile triggers a selection pass. Short
chunks therefore spend much of their time sorting. The chunk length is chosen
at run time so that the grid holds about eight blocks per SM across the query
tiles. For B=1,000 and k=10 on the 48-SM card, that gives 24 chunks of about
41.7K vectors and a 24×16 grid of 384 blocks (four waves). The kernel is also
compiled with `__launch_bounds__(256, 2)`. This limits it to 128 registers per
thread so that two 256-thread blocks fit on each SM; the profile below reports
126 registers and a limit of two blocks per SM from both registers and shared
memory.

**Hierarchical merge and exactness.** Each chunk writes only k distance/index
pairs to global memory. A warp merges up to 32 sorted chunk lists by reducing
their cached heads with shuffles; the winning lane advances its list, and levels
repeat until one list remains (one level for SIFT1M's 12–24 chunks). A point
outside its chunk's top-k already has k preceding points in that chunk, so it
cannot enter the global top-k under the same ordering. The same argument holds
at every merge level, which is why any chunk length gives exact results.
Inactive or exhausted lanes carry `(infinity, INT_MAX)`; missing final entries
become `(-1, infinity)`.

**Memory and interface.** V5 implements the same host-pointer `search()`
interface as V3/V4 and returns sorted query-major outputs. It supports
1≤k≤256, positive dimensions and 1≤N≤INT_MAX, including k>N padding; B=0 or
k=0 is a no-op. Invalid arguments and allocation-size overflow throw exceptions,
CUDA failures report the failing operation, and buffers are freed through RAII.
Inputs must be finite and norms/dot products must fit FP32. For SIFT1M's integer
components (0–255, d=128) every intermediate is an integer below 2²⁴, so the
expanded formula is exact in FP32; for general floating-point data it can round
differently from direct subtraction.

For a full internal batch of 2,048 queries at k=10 (12 chunks), the partial
lists take 1.88 MiB and no merge scratch, compared with 7.63 GiB for that
batch's dense FP32 distance matrix. This excludes the database, norms, queries
and final outputs. Each block uses 38,480 bytes of dynamic selection storage
and 8,576 bytes of static operand storage at BM=64/k=10.

### Correctness

The final run was on euler03 with CUDA 13.0, driver 580.159.04, and
full-size RTX 4000 Ada UUID `GPU-846b6ecb-d65f-810d-a56a-c0fea21ed443`. The job
requested two GPUs because Slurm labels full-size and SFF cards identically;
it selected the full-size card by UUID and confirmed through CUDA that it was
the only visible device before running anything.

- **51 generated-data cases plus argument checks** passed against full sorting.
  They cover d=1/31/32/33/128/129, query and database tails, k bucket
  boundaries, k=N, k>N, all ties, multi-level merges (N up to 4,194,305), and a
  batch of 2,049 queries whose remainder uses its own chunk plan.
- **Four shared cases** had zero index/distance mismatches. Unchanged V4 passed
  the same four shared cases in this allocation.
- **18 focused cases plus argument checks per sanitizer** passed memcheck,
  racecheck and synccheck with zero errors and zero racecheck hazards.
- **All 30 SIFT1M configurations** (V4, tuned V5 and direct V5; five batches;
  k=10/100) had tie-aware recall 1.0, with zero farther or invalid/duplicate IDs.

The tuning job also ran all 51 cases with the chunk length forced to 4,096
and to 64 vectors (thousands of chunks, several merge levels) and with the
register cap removed; all passed. For V5, ordinary recall@10 is 1.0 at B=1/10,
0.9990 at B=100 and 0.9994 at B=1000/10000; recall@100 is 1.0 through B=100 and
0.9999 above. Every discrepancy is tied at the ground-truth kth distance. Logs
and CSVs are in [`results/v5_warp_tiled/`](../results/v5_warp_tiled/138974/).

### Performance

SIFT1M (N=1,000,000, d=128), one warm-up and five timed `search()` calls per
configuration, timed with the shared driver's host `steady_clock`. These are
**end-to-end times**: allocation, norms, kernels, merging and host/device
transfers, excluding dataset loading and recall checking.

| Batch | k | Same-job V4 (4×4) ms | V5 ms | V5 queries/s | V4/V5 latency ratio |
|---:|---:|---:|---:|---:|---:|
| 1 | 10 | 37.239 | 33.953 | 29.5 | 1.097× |
| 10 | 10 | 37.068 | 34.631 | 288.8 | 1.070× |
| 100 | 10 | 46.915 | 42.152 | 2372.4 | 1.113× |
| 1000 | 10 | 168.284 | 97.443 | 10262.5 | 1.727× |
| 10000 | 10 | 951.507 | 651.070 | 15359.3 | 1.461× |
| 1 | 100 | 62.317 | 34.485 | 29.0 | 1.807× |
| 10 | 100 | 64.575 | 36.022 | 277.6 | 1.793× |
| 100 | 100 | 82.584 | 51.197 | 1953.3 | 1.613× |
| 1000 | 100 | 1821.732 | 144.062 | 6941.4 | 12.645× |
| 10000 | 100 | 15491.781 | 1034.041 | 9670.8 | 14.982× |

Ratios above one favor V5. V4 here is the 4 × 4 kernel that was V4's default
when this job ran (now `v4-4x4`). V4 and V5 were rebuilt and measured one after
the other in the same allocation, so these V4 figures differ slightly from the
independent `v4-4x4` sweep above. No confidence intervals were measured.

**Newer 8 × 8 V4 (separate jobs, k=10 only).** V5 was not re-run against the
current V4. Taking V4's own sweep above: 36.4/36.6/43.6/147.1/721.4 ms for
B=1/10/100/1000/10000 against V5's 34.0/34.6/42.2/97.4/651.1 ms, V5 is still
lower at every batch (1.11× at B=10,000), but these come from different
allocations, so small differences are within run-to-run variation. No 8 × 8
V4 result at k=100 is available.

- **Larger k benefits most.** At B=10,000/k=100, latency falls from 15.49 s to
  1.03 s. V4's separate top-k pass over the dense matrix grows with k, while V5
  keeps candidates on chip.
- **At k=10 the gain is end-to-end, not kernel time.** In the profiles below
  (B=1000, profiling clocks) V5's kernels take 101.2 ms in total versus 91.4 ms
  for the 4 × 4 V4's distance, top-k and norm kernels, and 46.8 ms for the
  8 × 8 V4's, yet V5's end-to-end latency is lower than both. The difference is
  outside the kernels; the most likely cause is that V4 allocates a dense
  distance buffer per call (4 GB for 1,000 queries) while V5 needs about 2 MB.
  That split was not measured directly. (The v6 section later measured where
  such a cost lands: the previous call's `cudaFree` of the buffer slows the
  next call's upload; see [Freeing a large buffer slows down the next call's upload](#freeing-a-large-buffer-slows-down-the-next-calls-upload).)
  With the 8 × 8 kernel, V5's fused
  kernel is no longer the faster way to compute distances plus top-k on the GPU.
- **Tuning.** A separate tuning job compared configurations in one allocation (three-run
  medians). At B=10,000/k=10, fixed 4,096-vector chunks took 1195 ms, automatic
  chunks 895 ms, and automatic chunks with two blocks per SM 651 ms. The
  register cap did not change k=100, which uses 128-thread blocks.
- **Tiling still beats the direct baseline at scale.** At B=10,000, the direct
  V5 variant takes 14.59 s/18.81 s at k=10/100, 22.4×/18.2× slower than tuned
  V5. Direct V5 is still slightly faster at B=1 (32.0 vs 34.0 ms at k=10).
- **FAISS remains faster at k=10.** At B=10,000, V5 takes 651.070 ms versus the
  separately measured FAISS end-to-end 353.857 ms (1.84× lower latency for
  FAISS). This is not a same-allocation comparison, and no FAISS k=100 result
  is claimed.

![Same-job V4 (4×4), tuned V5 and direct V5 comparison](../results/plots/v5_tiled_final.png)

### Roofline analysis and limitations

We profiled B=1000/k=10 with Nsight Compute 2025.3 on the same
full-size card as the benchmark (UUID `GPU-846b6ecb-…`), selected the same way.
One internal batch gives four launches, and all four were captured: two norm
kernels (database and queries), one fused launch and one merge launch. Both
profiler passes had tie-aware recall 1.0.

| Metric | Norms | Tiled distance + selection | Merge |
|---|---:|---:|---:|
| Launches | 2 | 1 | 1 |
| Kernel time at profiling clocks | 1.558 ms | 99.62 ms | 0.012 ms |
| FP32 work | 0.385 GFLOP | 265.1 GFLOP | 0 counted FP32 FLOPs |
| DRAM traffic | 0.518 GB | 3.623 GB | 0.0016 GB |
| Arithmetic intensity | 0.745 FLOP/byte | 73.19 FLOP/byte | — |
| Achieved compute | 247.3 GFLOP/s | 2662 GFLOP/s | — |
| Achieved DRAM bandwidth | 332.1 GB/s | 36.37 GB/s | 134.6 GB/s |

The fused kernel accounts for 98.4% of summed kernel time. Its intensity of
73.2 FLOP/byte is above the 53.9 FLOP/byte ridge, so its roof is the FP32 peak
(18.43 TFLOP/s); it reaches **14.4% of that roof**. Compared with the earlier
V5 kernel (186.6 ms, 32.0 FLOP/byte, 1421 GFLOP/s), the tuned
kernel runs 1.87× faster and moves 2.3× less DRAM traffic, because longer
chunks write far fewer partial lists and SIFT1M is read by fewer, larger query
tiles.

**Why V5's point sits below V4's.** All the distance kernels count the same
FP32 work (265.1 vs 265.2 GFLOP), but V5's kernel also spends time on
comparisons, shuffles and index handling for selection, which the FP32
counters do not include. Achieved GFLOP/s is therefore lower: 2662 for V5,
3618 for the 4 × 4 V4 kernel it was built from, and 9185 for the newer 8 × 8
V4 kernel. V5 removes V4's separate top-k kernel (16.4 ms) and cuts DRAM
traffic (3.62 GB vs 12.25 GB for 4 × 4 and 8.12 GB for 8 × 8), but the 8 × 8
kernel's distance pass (28.9 ms) plus top-k (16.4 ms) is still about 2.2×
faster than V5's fused kernel (99.6 ms). The roofline point measures arithmetic
rate inside one kernel; the end-to-end tables above measure search speed.

Achieved occupancy and stall reasons were not part of this counter collection,
so the profile does not establish which in-kernel cost dominates. Further work
could reduce selection cost, for example by buffering only candidates that
beat the kth distance instead of merging every active tile. The 7.97 s and
45.28 s whole-search times printed during the two Nsight passes include replay
overhead and are not benchmark results. The profile covers B=1000/k=10 only.
Raw counters and the job log are in
[`results/v5_roofline/`](../results/v5_roofline/138984/); the earlier
kernel's profile remains in
[`results/v5_warp_tiled/`](../results/v5_warp_tiled/roofline-138727/).

![Full-size Ada kernel roofline](../results/plots/roofline.png)

### Reproducing

Submit from the repository root on Euler. The dataset check runs once on a
login node; compilation, tests, profiling and benchmarks run only inside Slurm
allocations:

```bash
bash scripts/get_sift1m.sh
sbatch --export=ALL,BATCHES="1 10 100 1000 10000",KS="10 100",REPEAT=5 slurm/v5_tiled_check.sbatch
sbatch slurm/v5_roofline.sbatch     # B=1000, k=10 profile
sbatch slurm/v5_tune.sbatch         # optional: chunk-length / register-cap comparison
```

Each job requests two (tuning: three) GPUs, uses one full-size Ada chosen by
UUID from inside its own allocation, and stops without running anything if
none is full-size. Team node exclusions remain in place. Outputs are isolated
by job ID. The optional direct baseline builds as `build/bench_v5_direct`;
`make v5` builds the tuned tiled version. After retrieving the archived sweep,
run locally:

```bash
python3 scripts/v5_tiled_results.py --promote --plot
python3 scripts/roofline.py && python3 scripts/plot.py
```

The first command checks all 30 CSV/log records and correctness evidence, then
publishes the ten V5 rows in `results/benchmark.csv` (other versions' rows are
preserved; earlier V5 rows remain archived). The second rebuilds
`results/roofline.csv` and the shared figures from the raw profiles in
`results/ncu/`.

## v6: Tensor Cores

v6 computes the dot products Q·Xᵀ on Tensor Cores, with the WMMA API, FP16 inputs and FP32 accumulation. We built it in three steps and kept each step buildable, so each table row below changes one thing:

| Build | Change from the row above | B = 10,000 latency |
| --- | --- | ---: |
| `v6` | v4's structure (GEMM writes the distance matrix, then top-k), with the GEMM on Tensor Cores | 724.3 ms |
| `v6q` | Launch order: query tiles vary fastest, so the database is read from L2 instead of DRAM | 619.2 ms |
| `v6f` | Top-k inside the distance kernel: the distance matrix is never written | 141.8 ms |

`v6` alone is no faster than the tuned v4 (150.0 vs 147.1 ms at B = 1,000). The baselines predicted this result: a kernel that writes the 4 GB distance matrix is limited by DRAM, not by arithmetic. `v6f` removes the matrix and is 5.1× faster than both `v6` and v4 at B = 10,000, end to end. Part of that gain comes from the cost of freeing v4's large buffer (see below). Comparing kernel time only, at the same clock, `v6f`'s fused kernel is 2.9× faster than v4's distance and top-k kernels at B = 1,000 (15.8 vs 45.3 ms). It is also 2.5× faster than FAISS end-to-end. FAISS ran in its default FP32 mode, and `v6f` uses FP16 inputs that are exact only for integer data like SIFT (see Limitations). `v6f`'s tie-aware recall is 1.0 at every batch size. On SIFT1M the FP16 inputs are exact, so v6 returns the same distances as the FP32 versions.

Code: [`src/cuda/v6_wmma.cu`](../src/cuda/v6_wmma.cu) (all three builds, selected by `-DV6_QUERY_MAJOR` and `-DV6_FUSED`), [`src/cuda/topk.cu`](../src/cuda/topk.cu) (shared), test [`tests/test_search.cpp`](../tests/test_search.cpp). Working notes with all job numbers are in [`docs/v6_notes.md`](v6_notes.md).

### Measured Tensor Core ceiling

[`micro/tc_check.cu`](../micro/tc_check.cu) runs a smoke test (one `mma_sync`, compared with the CPU) and a throughput kernel with 4 independent chains of `mma_sync` per warp. The measured FP16-input, FP32-accumulate ceiling is **106.9 TFLOP/s** at boost clocks (`results/micro.csv`), about 1,024 FLOP per clock per SM. This is v6's compute roof. It is 5.0× the FP32 FMA ceiling (21.5 TFLOP/s).

**The first measurement was 2× too high.** The throughput kernel first wrote only element 0 of each accumulator to memory. On sm_89 one 16 × 16 × 16 `mma_sync` compiles to two `HMMA.16816` instructions, and element 0 comes from the first one. The compiler removed the second instruction because its result was never used, but the FLOP formula still counted it. An Nsight Compute count of HMMA instructions showed half the expected number (786,432 instead of 1,572,864). The kernel now sums every accumulator element, and the count matches. The same count confirmed 4,096 FLOP per HMMA instruction, which `scripts/roofline.py` uses to count Tensor Core FLOPs.

Nsight Compute's tensor peak is 147.4 TFLOP/s (24 HMMA instructions per clock for the whole GPU, at the 1.5 GHz profiling clock), about 2× our measured rate per clock. We did not find the reason for the difference, so we use the measured rate as the roof. Scaled to the profiling clock, our measured rate is 73.7 TFLOP/s (1,024 FLOP per clock per SM × 48 SMs × 1.5 GHz, assuming that the rate scales linearly with the clock). With the measured DRAM peak of 341.7 GB/s, the ridge point for this roof is 216 FLOP/byte. We compare profiled v6 kernels with these values and give Nsight Compute's peak for reference.

### Design

**FP16 copies.** Each `search()` call copies the FP32 database and queries to the GPU and converts them to FP16 (`to_half_padded_kernel`). The conversion pads the dimension to a multiple of 16 and the row counts to multiples of the block tile, so the GEMM loads need no bounds checks. The norms ‖x‖² and ‖q‖² come from the FP32 data, with a copy of v4's `row_norms_kernel`.

**Exactness.** FP16 represents every integer up to 2,048 exactly. SIFT components are integers from 0 to 255, so the FP16 copies are exact, and every product and partial sum is an integer below 2²⁴, which FP32 accumulation holds exactly. v6 therefore gives bit-identical distances to v4 on SIFT1M. For general float data, FP16 rounding (11-bit significand) can reorder near neighbors. FAISS computes in FP32, so the comparison with FAISS is like-for-like only for integer data of this size.

**Distance tile (`tile_dots`, used by all three builds).** A block of 256 threads (8 warps, arranged 2 × 4) computes a 64 × 128 tile: 64 queries × 128 database vectors. It walks the dimension in slices of 32. Each warp computes a 32 × 32 piece as 2 × 2 WMMA accumulators. At the end, the warps store their accumulators to a shared 64 × 132 FP32 buffer, and the threads write ‖q‖² + ‖x‖² − 2·(q·x) from it. The output buffer (33.8 KB) is the largest use of shared memory. The FP16 input tiles need only 15 KB, so they share the same space.

**`v6`: unfused, v4's launch order.** As in v4, the grid's x index is the database tile and the y index is the query tile, and `topk_rows_device` reads the distance matrix back. The chunk size uses the same 80%-of-free-memory rule.

**`v6q`: query-major launch order.** Blocks start roughly in launch order, so the launch order decides which tiles are on the GPU at the same time. In `v6` the resident blocks share one query tile and read different database tiles, so each of the 16 query tiles streams the whole 256 MB FP16 database from DRAM. `v6q` uses a 1-D grid with the query tile varying fastest. The resident blocks then share a database tile, which is read from DRAM once and reused from L2. The arithmetic and the results do not change. We kept this change as a build flag so that `v6` stays a direct comparison with v4. The v4 section suggested the same change for v4 but did not test it.

**`v6f`: top-k inside the distance kernel (`fused_topk_kernel`, k ≤ 32).**

1. Each block owns one 64-query tile and a contiguous segment of database tiles. The grid is query-tile-fastest, as in `v6q`. The number of segments is chosen to give about 8 waves of 2 resident blocks per SM (768 blocks): 48 segments at B = 1,000 and 5 at B = 10,000.
2. For each database tile in its segment, the block runs `tile_dots`. Each warp then scans 8 rows of the 64 × 128 output buffer. Each lane computes 4 distances from it and tests them against the row's current k-th best distance.
3. Each row's sorted top-k list stays in registers: lane j holds slot j. A first `__ballot_sync` finds the candidates that beat the k-th entry. The warp inserts them one at a time. For each candidate, a second ballot over the list slots finds the slots that are better than the candidate, and `__popc` of it gives the position. The larger entries shift up one lane with `__shfl_up_sync`, and the warp reads the new k-th distance before the next candidate.
4. At the end, each block writes its rows' lists to a partial buffer of size B × (segments × k). `topk_rows_device` selects the final k from it, and `gather_kernel` maps the selected columns back to database indices.

The order is (distance, then index), the same as in `topk.cu`. Segments are in index order and each list is sorted, so a smaller column means a smaller index among equal distances. Thus the merge returns the same tie order as the unfused builds. For k > 32 `v6f` uses the `v6q` path. The partial buffer at B = 10,000 and k = 10 is 4 MB, against a 17 GB distance chunk buffer for `v6` and `v6q`.

### Correctness

**Unit test.** `tests/test_search.cpp` passes for all three builds (jobs 139286 and 139287 for `v6` and `v6q` after the last change to the shared tile code), with exact matches of indices and distances, including tie order. It covers d = 7 and 16, database sizes that are not a multiple of the tile, small batches, and N = 200,000 with B = 128. `v6f` also runs cases that go through the fused kernel and its edge conditions (job 139285, and again on the merged `main` in job 139757):

| Case | What it tests |
| --- | --- |
| N = 1,000, B = 3, d = 7, k = 16 | Odd dimension (padding to 16) |
| N = 20, B = 3, d = 16, k = 32 | k > N: missing entries padded through the fused path |
| N = 100,000, B = 1, d = 128, k = 10 | One query, many short segments |
| N = 300,000, B = 1,000, d = 128, k = 32 | The largest fused k |
| k = 37, 64, 100 (built-in cases) | The fallback to the `v6q` path |

**SIFT1M.** recall@10 is identical to v3's and v4's for all three builds: 1.0000 for 1 and 10 queries, 0.9990 for 100, and 0.9994 for 1,000 and 10,000. The tie-aware recall of `v6f` is 1.0000 at every batch size (job 139334): every miss is at exactly the 10th true distance. `v6` and `v6q` compute the same distances and use the same top-k kernel as v4, so they should return the same neighbors as v4. Their recall@10 is identical to v4's at every batch size.

**Tensor Cores are in use.** `micro/tc_check.cu` passes its smoke test in the `v6` test job. In the profiles below, the FLOPs of `dist_wmma_kernel` and `fused_topk_kernel` come from the HMMA instruction counter, and they match 2 × B × N × d with both B and N padded to the tile: 2 × 1,024 × 1,000,064 × 128 = 262.2 GFLOP. The 265.2 GFLOP in the roofline table also includes 3.0 GFLOP of FP32 work for the distance expression.

### Performance

The setup is the same as for v3–v5: SIFT1M, k = 10, RTX 4000 Ada, and the median of 5 timed `search()` calls after one warm-up, including host–device transfers.

| Batch | v4 | v5 | v6 | v6q | v6f | FAISS end-to-end | FAISS resident |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 36.4 ms | 34.0 ms | 44.5 ms | 44.1 ms | 39.3 ms | 36.7 ms | 4.4 ms |
| 10 | 36.6 ms | 34.6 ms | 43.6 ms | 43.4 ms | 38.8 ms | 36.1 ms | 4.3 ms |
| 100 | 43.6 ms | 42.2 ms | 48.7 ms | 48.1 ms | 38.8 ms | 37.6 ms | 5.7 ms |
| 1,000 | 147.1 ms | 97.4 ms | 150.0 ms | 141.8 ms | 43.6 ms | 64.4 ms | 32.3 ms |
| 10,000 | 721.4 ms | 651.1 ms | 724.3 ms | 619.2 ms | 141.8 ms | 353.9 ms | 324.8 ms |

In throughput, `v6f` goes from 25.4 queries/s at one query to 70,499 queries/s at 10,000. That is 176× v3, 5.1× v4, 4.6× v5 and 2.5× FAISS end-to-end at 10,000 queries.

![Throughput vs. batch size, with v6 (unfused, dashed) and v6f (fused, solid)](../results/plots/throughput.png)

- **Tensor Cores alone do not help end to end.** `v6` and v4 are within 2% at 1,000 and 10,000 queries, which is about the run-to-run variation. Both distance kernels are limited by DRAM traffic, and they move almost the same number of bytes (see the roofline below).
- **The launch order saves 8 ms at B = 1,000 and 105 ms at B = 10,000.** At B = 1,000 all of the saving is in the distance kernel: 27.2 → 18.2 ms in the Nsight Systems traces. We did not compare the kernel times at B = 10,000.
- **Fusion gives the large gain.** It removes the distance write, the top-k read-back, and the cost of freeing the large buffer (see below). At B = 10,000 the 477 ms saving splits into about 173 ms of faster kernels, about 254 ms of removed upload slowdown, about 25 ms of large `cudaMalloc`, and about 25 ms that we did not attribute.
- **`v6` and `v6q` are slower than v4 at 1–100 queries.** At one query they take about 8 ms more than v4, and about 5 ms more than `v6f`. We did not profile at B = 1, so we cannot fully explain this gap. About 3 ms, which `v6f` also pays, is probably the FP16 conversion (2.4 ms at the profiling clock, mostly for the database) and the extra FP16 and staging allocations. For the other ~5 ms, there are two candidates. The separate top-k pass runs one block for one query. And the unfused builds round the chunk up to a 64-row tile, so even one query allocates and frees a 256 MB distance buffer (v4 allocates 4 MB). The second candidate is uncertain: `v6f` frees buffers of 256 and 512 MB in every call with no measurable slowdown (see below). `v6f` is 1–3 ms slower than FAISS end-to-end at 1–100 queries, where the ~21 ms database copy and the setup dominate.
- **`v6f` is the fastest of our versions only from 100 queries up.** At one query it takes 39.3 ms, 3–5 ms more than v3, v4 and v5 (35.1, 36.4 and 34.0 ms). At 10 queries it is still 2–4 ms slower than v4 and v5 (36.6 and 34.6 ms). The ~3 ms of FP16 conversion and extra allocations described above accounts for the gap to v4. At these batch sizes there is too little arithmetic for the Tensor Cores to make up for it.
- **Against FAISS resident.** FAISS keeps the database on the GPU between calls, so it does not pay the ~30 ms of copy and setup. `v6f` still beats it at 10,000 queries (141.8 vs 324.8 ms), but not at 1,000 (43.6 vs 32.3 ms).

**Kernel time, with the same clock for every version** (Nsight Compute, B = 1,000, SM clock locked at 1.5 GHz):

| | v4 | v5 | v6 | v6q | v6f |
| --- | ---: | ---: | ---: | ---: | ---: |
| Distance (or fused) kernel | 28.9 ms | 99.6 ms | 25.3 ms | 20.0 ms | 15.8 ms |
| Top-k or merge | 16.4 ms | 0.01 ms | 16.7 ms | 16.5 ms | 0.06 ms |
| Norms and FP16 conversion | 1.6 ms | 1.6 ms | 4.0 ms | 4.0 ms | 4.0 ms |
| Total | 46.8 ms | 101.2 ms | 46.0 ms | 40.5 ms | 19.8 ms |

This table separates the kernel gains from the effect of the allocations. `v6f`'s fused kernel takes 15.8 ms, against 36.5 ms for `v6q`'s distance and top-k kernels together, 45.3 ms for v4's and 99.6 ms for v5's fused kernel. At boost clocks (Nsight Systems), the ratio between `v6f` and `v6q` is 2.8× at B = 1,000 (11.7 vs 33.2 ms) and 2.6× at B = 10,000 (about 110 vs 283 ms).

### Roofline analysis

Profiles of one `search()` call at B = 1,000 (jobs 138399, 138434, 139336). The FLOPs include Tensor Core FLOPs (4,096 per HMMA instruction). The compute roof for these kernels is the Tensor Core peak, not the FP32 peak.

| | `v6` distance | `v6q` distance | `v6f` fused | v4 distance (FP32) |
| --- | ---: | ---: | ---: | ---: |
| Time | 25.3 ms | 20.0 ms | 15.8 ms | 28.9 ms |
| Operations | 265.2 GFLOP | 265.2 GFLOP | 265.2 GFLOP | 265.2 GFLOP |
| DRAM traffic | 8.15 GB | 4.24 GB | 0.26 GB | 8.12 GB |
| Arithmetic intensity | 32.6 FLOP/byte | 62.5 FLOP/byte | 1,002 FLOP/byte | 32.7 FLOP/byte |
| Achieved compute | 10.5 TFLOP/s | 13.3 TFLOP/s | 16.8 TFLOP/s | 9.2 TFLOP/s |
| Achieved DRAM bandwidth | 322 GB/s (94%) | 212 GB/s (62%) | 16.8 GB/s (5%) | 281 GB/s (82%) |
| Limit | DRAM bandwidth | Latency (global loads) | Latency (see below) | DRAM bandwidth |

- **`v6` moves the same bytes as v4.** It writes the same 4 GB matrix. Its database is half the size (256 MB in FP16), but its query tile is half as tall (64 rows against 128), so it reads the database 16 times instead of 8. Both kernels therefore move about 8.1 GB. `v6` runs DRAM at 94% of its peak, so faster arithmetic cannot help it. This confirms the prediction in the baselines section.
- **`v6q` reads the database about once.** The L2 hit rate is 97.5%, and the traffic falls to the 4 GB write plus about 0.25 GB of database. The kernel then reaches only 62% of DRAM bandwidth. It runs 2 blocks per SM (33% occupancy; both registers and the 33.8 KB of shared memory limit it), and its global-to-shared loads are synchronous. The largest stall is waiting for global loads.
- **`v6f` is to the right of the ridge.** Its DRAM traffic is only the database, read from DRAM about once in total (0.26 GB, the size of the 256 MB FP16 copy), plus the queries. `v6f` is at 1,002 FLOP/byte, to the right of both the ridge for our measured roof (216 FLOP/byte) and the ridge for Nsight Compute's tensor peak (431 FLOP/byte). Its 16.8 TFLOP/s is 23% of our measured ceiling scaled to the same clock (73.7 TFLOP/s), and 11.4% of Nsight Compute's tensor peak.

**What limits `v6f`.** Neither the Tensor Cores nor DRAM are the limit. The kernel is latency-bound: it issues 1.29 instructions per cycle out of a possible 4. Compute throughput is 32% of peak, and memory throughput is 43% (L1) and 5% (DRAM). Occupancy is 2 blocks (16 warps) per SM, limited by registers (126 per thread) and by shared memory. The busiest pipeline is the integer ALU (24%), which does the top-k comparisons, ballots and index arithmetic. Each tile also goes from the accumulators through shared memory and is separated from the next tile by `__syncthreads()`. Thus the GEMM and the top-k scan do not overlap within a block. With only 2 blocks per SM, one block's GEMM can overlap with the other block's scan, but there is little such overlap. Nsight Compute estimates up to 57% speedup from higher occupancy. Three changes could help, but we did not make them because each one changes the kernel's structure:

1. A 32-query tile, which halves the output buffer and the per-warp lists, for 3 or more blocks per SM.
2. Double-buffered `cp.async` loads, so the next tile's loads overlap the current tile's top-k scan.
3. `mma.sync` PTX instead of WMMA. Its register layout is documented, so the distances and the threshold test could stay in registers without going through shared memory.

![Roofline with the v6 and v6f kernels against the Tensor Core roofs](../results/plots/roofline.png)

The figure shows `v6` and `v6f` in the same color. `v6q` is in `results/roofline.csv` but is left out of the figure, to keep it readable. The `v6` point sits on top of v4's: both kernels move about 8.1 GB at almost the same rate. The figure draws two Tensor Core roofs: Nsight Compute's peak (147.4 TFLOP/s, dashed) and our measured ceiling at boost clocks (106.9 TFLOP/s, thin dashed). The "% of roof" in each label uses the Nsight Compute roof.

### Freeing a large buffer slows down the next call's upload

Nsight Systems traces of three back-to-back `v6q` calls (job 138459) showed that the kernels take the same time in every call, but the 512 MB database upload does not. It runs at 24 GB/s in the first call and at 5.5 GB/s (B = 1,000) or 1.9 GB/s (B = 10,000) in later calls. That adds 73 ms and 254 ms to each warm call. [`micro/h2d_check.cu`](../micro/h2d_check.cu) repeats the same 512 MB pageable copy after different operations (job 139212):

| Before the copy | 4 GB buffer | 16 GB buffer |
| --- | ---: | ---: |
| Nothing (no buffer) | 20.9 ms | — |
| `cudaMalloc` + `cudaFree` of the buffer | 92.7 ms | 289.9 ms |
| The same, then 2 s of sleep | 20.9 ms | 20.9 ms |
| The buffer is still allocated (freed after the copy) | 20.8 ms | 20.8 ms |
| `search()`'s own order of operations | 98.0 ms | 290.0 ms |

`cudaFree` returns in a few milliseconds, but it leaves about 17 ms of driver work per GB freed (17.9 ms/GB for 4 GB and 16.8 ms/GB for 16 GB). We tested only these two sizes. `v6f` frees 768 MB in every call (in buffers of 512 and 256 MB) with no measurable slowdown, so the effect may apply only to large buffers. The next pageable host-to-device copy or the next large `cudaMalloc` waits for that work, whichever comes first. Writing to the buffer makes no difference. With 2 s of idle time the work finishes in the background. Copies from pinned memory take the same time after a 4 GB or a 16 GB free, so they do not wait for this work. The next large `cudaMalloc` then does. We did not time a pinned copy without a free before it, so we cannot say whether pinned copies are slowed at all.

**Effect on the benchmarks.** `bench.sbatch` times back-to-back calls. Each version that frees a large distance buffer in every call pays the previous call's free during the next call's upload. That is 4 GB at B = 1,000 and about 17 GB at B = 10,000 for `v6` and `v6q`. v3 and v4 use the same allocate-and-free pattern, so their large-batch times probably include this cost as well. We did not measure v3 or v4 directly. If v4 pays the same cost (estimated at about 72 ms at B = 1,000 and about 250 ms at B = 10,000), v4 without it would take about 75 ms and 470 ms, and it would be faster than v5 at k = 10 (97.4 ms and 651.1 ms). That agrees with the kernel-time table above, where v4's kernels take less than half of v5's time. The v5 section suspected the per-call allocation. Our v6 measurements suggest that the cost comes from the previous call's `cudaFree`. v5's lead at k = 100 does not depend on this cost: it is 15× against the 4 × 4 v4 (1.03 s vs 15.49 s at B = 10,000), and there is no k = 100 result for the 8 × 8 v4.

`v6f` never allocates the large buffer, and its upload stays at 20 ms in every call. For the unfused builds, keeping the buffer between calls or using a stream-ordered memory pool (`cudaMallocAsync` with a high release threshold) should avoid the cost, but we did not test this. We did not change `v6` and `v6q`, so that their numbers stay comparable with v3 and v4.

### Limitations

- **Run-to-run variation.** We did not repeat the benchmark sweeps, so we have no confidence intervals. Repeated runs differ by up to about 3%: `v6q` took 141.8 and 140.8 ms at B = 1,000 in two jobs, and `v6f` took 43.6 and 44.8 ms. Differences of this size, such as `v6` vs v4 or `v6f` vs FAISS at small batches, are not significant.
- **The FAISS comparison is FP32 against FP16.** We ran FAISS `GpuIndexFlatL2` with its default FP32 settings. Like v4, it computes the distances with an FP32 GEMM, writes them, and reads them back to select the top-k. We did not profile FAISS, but the baselines section's estimate of that cost (about 31,000 queries/s at most) matches FAISS's resident speed. `v6f` uses FP16 inputs on Tensor Cores, which is exact only for data like SIFT, and supports only k ≤ 32. FAISS works with any float data and k up to 2,048. FAISS also has an FP16 mode (`GpuIndexFlatConfig.useFloat16`), which would be the closer comparison. We did not test it. It would probably narrow the gap, but it would still write and read the distance tiles.
- **Separate jobs.** v4, v5, FAISS and the v6 builds ran in separate jobs, sometimes on different nodes, with unlocked clocks. Only the Nsight Compute profiles use a fixed clock.
- **k = 10 only.** All the v6 speed results are for k = 10. The fused path supports k ≤ 32. For larger k, `v6f` uses the `v6q` path, and we have no v6 results at k = 100, where v5 gains most.
- **No sanitizer run.** We did not run compute-sanitizer (memcheck, racecheck) on `fused_topk_kernel`. The exact-match tests pass, but they do not prove the absence of races.
- **Exactness depends on the data.** The results are exact only for integer data whose norms and dot products stay below 2²⁴. For SIFT's range (0 to 255) that holds up to d = 129, because ‖q‖² + ‖x‖² ≤ 2d × 255². The same limit applies to v4's expanded form. We did not measure the accuracy on general float data. Values above 65,504 overflow FP16.
- **Minimum chunk of 64 rows.** `pick_chunk` in the unfused builds allocates at least 64 distance rows, even when fewer fit in memory. For a very large database (for example N = 70 million with d = 16 on this 20 GB card) the allocation fails, where v4 would use fewer rows. This does not affect SIFT1M.

### What v6 tells us

- **Faster arithmetic only helps after the memory traffic is gone.** Tensor Cores gave the distance kernel about 5× more compute, but `v6` gained nothing end to end over v4. The launch order gave 15% at B = 10,000. Removing the distance matrix gave most of the gain.
- **The launch order changes DRAM traffic by 2×.** The same kernel with a different grid order reads the database from L2 instead of DRAM.
- **Fusion with a small register top-k beats a separate top-k pass at k = 10** (the fused path supports k ≤ 32). v5 showed that fusion pays at large k. `v6f` shows that it pays at k = 10 too, with a Tensor Core GEMM.
- **Benchmarks of back-to-back calls include the cost of the previous call's frees.** Compare kernel times as well as end-to-end times when a version allocates large buffers in every call.

### Reproducing

```bash
sbatch --export=ALL,VERSION=v6 slurm/v6_test.sbatch                # tests (also VERSION=v6q, v6f); only VERSION=v6 runs the Tensor Core check and appends a row to results/micro.csv (TC=0 skips it)
sbatch --export=ALL,VERSION=v6f slurm/bench.sbatch                 # benchmark sweep -> results/benchmark.csv (also v6, v6q)
sbatch --export=ALL,VERSION=v6f,BATCH=1000 slurm/ncu.sbatch        # Nsight Compute -> results/ncu/ (also v6, v6q)
sbatch --export=ALL,VERSION=v6f,CALLS=3 slurm/v6_nsys.sbatch       # Nsight Systems kernel times and warm-call uploads
sbatch slurm/v6_h2d.sbatch                                         # cudaFree / upload test
sbatch slurm/v6_tc_calibrate.sbatch                                # HMMA instruction count for tc_check
```

The `slurm/v6_*.sbatch` jobs exclude only euler145. `bench.sbatch` and `ncu.sbatch` exclude euler01 and euler04, and our v6 runs overrode this with `sbatch --exclude=euler145`, because those nodes also have regular RTX 4000 Ada cards. All the jobs stop if they land on an RTX 4000 SFF Ada. Resubmit them in that case.
