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

The first figure compares the three v4 distance kernels, the second the final v4 with the other versions and FAISS.

![Throughput vs. batch size for the three v4 distance kernels](../results/plots/v4_variants.png)

![Throughput vs. batch size for v3, the final v4, v5 and FAISS](../results/plots/throughput_v4.png)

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

![Roofline with the three v4 distance kernels at 1,000 queries](../results/plots/v4_variants_roofline.png)

Each tuning step moves the distance kernel up and to the right: more FLOP per DRAM byte, and a larger share of the roof. The tuned kernel sits close to the DRAM slope, which is why it is now memory-bound.

![Roofline with v3, the final v4 and v5 at their largest profiled batch](../results/plots/roofline_v4.png)

Against the other versions, the final v4 distance kernel has the highest arithmetic intensity and the highest achieved GFLOP/s. v3 sits near 0.74 FLOP/byte because it reads the database once per query. v5's tiled kernel has about the same arithmetic intensity as v4 (32.0 FLOP/byte) but reaches 13% of the roof. It also does the top-k selection inside the same kernel, and the v5 section below analyses where its time goes.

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

V5 preserves V4's register-blocked distance computation and performs top-k
selection inside the distance kernel. It avoids materializing the dense B×N
distance matrix. On the full-size RTX 4000 Ada, the final implementation is
8.53× faster than same-job V4 at B=10,000/k=100, but has 34.0% higher latency
at B=10,000/k=10. Fusion is a memory/selection tradeoff, not a universal speedup.

Code: [`src/cuda/v5_fused.cu`](../src/cuda/v5_fused.cu) implements `search()`,
allocation, transfers and hierarchical merging; its private include
[`src/cuda/v5_tiled.cuh`](../src/cuda/v5_tiled.cuh) contains the tiled fused
kernel. They compile together into one V5 implementation. Tests:
[`tests/v5_correctness.cpp`](../tests/v5_correctness.cpp) and the shared
[`tests/test_search.cpp`](../tests/test_search.cpp).

### Design

**Distance reuse from V4.** The kernel evaluates ‖q‖² + ‖x‖² − 2q·x. Database
norms are computed once per `search()` call, and query norms once per internal
batch. The GEMM uses 64 database columns, 16 dimensions per shared-memory
slice, padded/transposed operand tiles, and 4×4 register outputs per thread.
Query tiles contain 8/16/32/64 rows; larger k limits the maximum tile to 32
or 16 rows to control resource use. The host processes at most 128 queries
per internal batch and copies the database only once per search call.

**On-chip selection.** Each block scans a chunk of up to 4,096 database
vectors in 64-vector tiles. Completed distances enter a compact shared buffer
rather than a global distance matrix. A warp owns one query during selection.
Its lanes sort the 64 incoming pairs descending with a bitonic network, then
merge them with the ascending retained list. Distances and indices travel
together, ordered lexicographically: smaller distance first, then smaller ID.
The temporary register network has 128/256/512 slots for k≤64/128/256.
Strides below 32 use lane shuffles; larger strides exchange registers within
a lane. Only the best k entries are written back to shared memory.

A candidate that cannot beat the retained kth pair is rejected exactly.
Queries with no improving candidate skip selection, and a whole block skips
it when none of its queries improves. All vectors still participate in distance
computation: this is exhaustive search, not approximate database pruning.
Sorting stages do not require full-block barriers; barriers remain around the
shared GEMM operands and when publishing retained lists for the next tile.

**Hierarchical merge and exactness.** Each chunk writes only k distance/index
pairs to global memory. A warp merges up to 32 sorted chunk lists by reducing
their cached heads with shuffles; the winning lane advances its list. Repeating
this process reduces SIFT1M's 245 chunk lists to 8 lists and then one result.
A point outside its chunk's top-k already has k preceding points in that chunk,
so it cannot enter the global top-k under the same ordering. This argument
also applies at each merge level. Inactive/exhausted lanes carry
`(infinity, INT_MAX)`; final missing entries are converted to `(-1, infinity)`.

**Memory and interface.** V5 implements the same host-pointer `search()`
interface as V3/V4 and returns sorted query-major outputs. It supports
1≤k≤256, positive dimensions and 1≤N≤INT_MAX, including k>N padding; B=0 or
k=0 is a no-op. Invalid arguments and checked allocation-size overflow throw
exceptions; CUDA failures include operation context and allocated buffers
are freed through RAII. Input components must be finite and norms/dot products
must fit FP32. For general floating-point data, the expanded formula can round
differently from direct subtraction. For SIFT1M's integer components in 0–255
and d=128, intermediates remain integer-valued below 2²⁴ and the formula is
exact in FP32.

At B_internal=128, N=1,000,000 and k=10, partial lists require 2.39 MiB and
merge scratch 0.078 MiB, compared with 488.28 MiB for a dense FP32 distance
matrix for that internal batch. This excludes the database, norms, queries
and final output allocations. Dynamic selection storage at BM=64/k=10 is
38,480 bytes/block; it is separate from static shared operand storage.

### Correctness

Final job **138671**, source `10dc24b`, ran on euler03 with CUDA 13.0,
driver 580.159.04, and full-size RTX 4000 Ada UUID
`GPU-a5eb5ef0-7c50-1520-d1f6-14bb761578c3`. It completed successfully (`0:0`).

- **49 generated-data cases plus argument checks** passed against full sorting.
  They cover d=1/31/32/33/128/129, query and database tails, k bucket boundaries,
  k=N, k>N, all ties, and multi-level chunk merges, including N=4,194,305.
- **Four shared V5 cases** had zero index/distance mismatches. Unchanged V4
  passed the same four shared cases in this allocation.
- **17 focused cases plus argument checks per sanitizer** passed memcheck,
  racecheck and synccheck, with zero errors and zero racecheck hazards/warnings.
- **All 30 SIFT1M configurations** (V4, tiled V5 and direct V5; five batches;
  k=10/100) had tie-aware recall 1.0, with zero farther or invalid/duplicate IDs.

For final V5, ordinary recall@10 is 1.0 at B=1/10, 0.9990 at B=100, and
0.9994 at B=1000/10000. Recall@100 is 1.0 through B=100 and 0.9999 for
B=1000/10000. Every discrepancy is tied at the ground-truth kth distance,
not a more distant neighbor. The exact logged recall diagnostics and timings
are preserved alongside the CSV in
[`results/v5_warp_tiled/138671/`](../results/v5_warp_tiled/138671/).

### Performance

SIFT1M (N=1,000,000, d=128), one warm-up and five timed `search()` calls per
configuration. The shared driver uses host `steady_clock` wall time; V5's
blocking result copies complete GPU work before returning. These are
**end-to-end search times**, including allocation, norms, kernel launches,
selection, merging and host/device transfers, excluding dataset loading and
recall checking. They are not CUDA-event kernel-only timings.

| Batch | k | Same-job V4 ms | V5 ms | V5 queries/s | V4/V5 latency ratio |
|---:|---:|---:|---:|---:|---:|
| 1 | 10 | 37.397 | 35.453 | 28.2 | 1.055× |
| 10 | 10 | 37.310 | 34.793 | 287.4 | 1.072× |
| 100 | 10 | 46.875 | 47.509 | 2104.9 | 0.987× |
| 1000 | 10 | 168.058 | 158.560 | 6306.8 | 1.060× |
| 10000 | 10 | 947.968 | 1269.815 | 7875.2 | 0.747× |
| 1 | 100 | 63.414 | 36.465 | 27.4 | 1.739× |
| 10 | 100 | 64.324 | 36.210 | 276.2 | 1.776× |
| 100 | 100 | 81.760 | 52.727 | 1896.5 | 1.551× |
| 1000 | 100 | 1816.623 | 213.603 | 4681.6 | 8.505× |
| 10000 | 100 | 15508.775 | 1817.902 | 5500.8 | 8.531× |

Ratios above one favor V5. V4 and V5 were rebuilt and measured sequentially
in the same allocation; V4 figures here therefore differ slightly from the
independent V4 sweep in the preceding section. Small median differences do
not establish statistical significance; no confidence intervals were measured.

- **Larger k benefits most.** At B=10,000/k=100, V5 reduces latency from
  15.509 s to 1.818 s. Removing the dense intermediate and changing selection
  together yields this gain; the experiment does not isolate fusion alone.
- **Small k can regress.** At B=100/k=10 V5 has 1.4% higher latency; at
  B=10,000/k=10 it has 34.0% higher latency. Saving memory traffic does not
  guarantee a win when fused selection and scheduling add work. The profile below quantifies k=10 at B=1000; it does not by itself isolate
  the cause of the B=10000 regression.
- **Tiling improves the direct-distance V5 baseline.** At B=10,000, the
  same-job direct variant takes 14.593 s/18.508 s at k=10/100, giving final-V5
  speedups of 11.49×/10.18×. Direct V5 is still faster at B=1 for both k values.
- **FAISS remains stronger at k=10.** At B=10,000, final V5 takes 1269.815 ms
  versus the separately measured FAISS end-to-end 353.857 ms (3.59× lower
  latency for FAISS on the same model). This is not a same-allocation comparison.
  The resident FAISS mode retains its database, so it is not equivalent to our
  per-call host-pointer interface. No FAISS k=100 result is claimed.

![Final V4, tiled V5 and direct V5 comparison](../results/plots/v5_tiled_final.png)

### Roofline analysis and limitations

Final-kernel job **138727** profiled B=1000/k=10 on full-size RTX 4000 Ada,
UUID `GPU-aa74fa1f-f0dd-1da5-1868-2960590c9d8f`, using Nsight Compute 2025.3.
The CUDA model check passed before profiling. All **33 launches** were captured:
nine norm launches (one database, eight query batches), eight fused tiled
launches and sixteen merge launches. Both profiler passes had tie-aware recall
1.0 with zero farther or invalid/duplicate IDs. Euler's HEAD was confirmed
as `0ade198` afterward, with no tracked changes in the V5 source/Makefile;
its numerical CUDA code matches the final benchmark revision `10dc24b`.

| Metric, summed over launches | Norms | Tiled distance + selection | Merge |
|---|---:|---:|---:|
| Launches | 9 | 8 | 16 |
| Kernel time at profiling clocks | 1.578 ms | 186.592 ms | 0.146 ms |
| FP32 work | 0.385 GFLOP | 265.144 GFLOP | 0 counted FP32 FLOPs |
| DRAM read + write traffic | 0.518 GB | 8.290 GB | 0.0166 GB |
| Arithmetic intensity | 0.744 FLOP/byte | 31.982 FLOP/byte | Not meaningful for comparison/shuffle work |
| Achieved compute | 244.2 GFLOP/s | 1421.0 GFLOP/s | — |
| Achieved DRAM bandwidth | 328.1 GB/s | 44.43 GB/s | 114.0 GB/s |

The fused kernel accounts for **99.08% of summed GPU kernel time**; norms
account for 0.84% and merging 0.08%. The profiler counts FP32 instructions as
2×FFMA + FADD + FMUL, including padding and epilogue work, not just useful
2BNd dot-product operations. Integer comparisons, address calculations and
shuffles contribute time but not FP32 FLOPs; the merge therefore does not
have a useful FP32 roofline point.

For the fused kernel, the measured profile peaks are 18.432 TFLOP/s and
341.697 GB/s, giving a ridge at 53.942 FLOP/byte. Its intensity of 31.982 is
below that ridge. The corresponding memory roof is about 10.93 TFLOP/s,
while achieved compute is 1.421 TFLOP/s: **13.00% of the modeled roof** and
7.71% of peak FP32 throughput. The script's `memory` classification identifies
the lower ideal roof; it does **not** demonstrate bandwidth saturation. DRAM
reaches only 13.0% of peak, while the reported SM-throughput metric averages
49.1%. On-chip selection, scheduling and resource use remain relevant costs.

The launch metadata reports **134 registers/thread** (136 allocated),
48,128 allocated shared bytes/block, and a 65,536-byte shared-memory
configuration. Both the register and shared-memory occupancy limits are one
256-thread block per SM. Thus the smaller selection buffer did not establish
increased occupancy. Achieved occupancy and the dominant stall reason were
not part of this raw counter collection; the resource limits alone do not
prove which stall dominates. Further tuning could investigate register use, shared-memory carveout and
selection instruction cost. Those are future experiments, not established
performance gains.

![Full-size Ada kernel roofline, with final tiled V5 and historical direct V5 labeled separately](../results/plots/roofline.png)

The older direct-distance profile (332.2 GB/s; 97.2% of its own memory roof)
is labeled **V5 direct baseline**, separately from final tiled V5. The earlier
SFF diagnostic guided the register-selection experiment; its timings and
occupancy are not used as final full-size Ada results. This final profile
covers B=1000/k=10 only and is not extrapolated to k=100 or B=10000.
The 12.2-second and 85.6-second whole-search times printed during the two
Nsight passes include replay/instrumentation overhead; neither replaces the
uninstrumented five-run benchmark medians above. Profile and benchmark used
the same GPU model but different physical cards and clock conditions.
Raw counters, log, source confirmation and reproducible summary are archived in
[`results/v5_warp_tiled/roofline-138727/`](../results/v5_warp_tiled/roofline-138727/).
Historical experiment details remain in
[`v5_development_history.md`](v5_development_history.md).

### Reproducing

Submit from the repository root on Euler. The dataset download/check script
runs once on a login node; compilation, tests, profiling and benchmarks run
only within Slurm compute allocations:

```bash
bash scripts/get_sift1m.sh
sbatch --export=ALL,BATCHES="1 10 100 1000 10000",KS="10 100",REPEAT=5 slurm/v5_tiled_check.sbatch
```

The job records model/UUID/source/compiler, runs correctness and sanitizers on
either Ada model, and benchmarks only if CUDA confirms full-size Ada. An SFF
allocation prints `BENCHMARKS SKIPPED` and produces no benchmark CSV. Team node
exclusions remain in place; no GPU outside the allocation is selected manually.
Outputs are isolated by job ID under `results/v5_tiled_trial/`.

The retained optional baseline uses `-DV5_DIRECT_DISTANCE` and the separate
`build/bench_v5_direct` target. Normal `make v5` builds the final tiled/fused
version. After retrieving the archived final sweep, run locally:

```bash
python3 scripts/v5_tiled_results.py --promote --plot
```

This checks all 30 CSV/log records, successful accounting and tie-aware
correctness, reproduces comparison tables/plots, and publishes ten official
V5 rows. Historical direct rows are retained in
`results/v5_warp_tiled/legacy_shared_v5.csv`. Other versions' rows are preserved.

The final full-size Ada profile was obtained with the existing shared Nsight
job, preceded by the CUDA device check. This requests up to 100 launches so
all 33 launches are captured; compilation and profiling stay in Slurm:

```bash
sbatch --partition=instruction --gres=gpu:1 --exclude=euler01,euler04 \
  --ntasks=1 --cpus-per-task=1 --mem=8G --time=00:30:00 \
  --job-name=v5-final-roofline --output=results/%x-%j.out --error=results/%x-%j.err \
  --export=ALL,VERSION=v5,BATCH=1000,K=10,LAUNCHES=100,MAKEFLAGS=-B \
  --wrap='set -e
module load nvidia/cuda/13.0.0
make -B build/v5_gpu_check
./build/v5_gpu_check "NVIDIA RTX 4000 Ada Generation"
bash slurm/ncu.sbatch'
```

For the archived profile, run locally:

```bash
python3 scripts/v5_tiled_roofline.py --publish --plot
```

This verifies device identity, all 33 launches and required counters before
reproducing the summary and roofline figure. It updates only the final profile
in `results/roofline.csv`, preserves other profiles, and never modifies benchmark
CSV rows. The large `.ncu-rep` file stays on Euler and remains git-ignored.
