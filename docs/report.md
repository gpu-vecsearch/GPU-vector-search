# Report

TODO: add the final project report.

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
