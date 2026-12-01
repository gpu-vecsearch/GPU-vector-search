# Report

TODO: add the final project report.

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

Throughput levels off at about 400 queries/s, or 2.5 ms per query, because every query costs the same fixed amount of work: one full pass over the database. At small batches a fixed per-call cost dominates instead. A single query takes 35 ms, of which the distance kernel accounts for about 2.5 ms (from the roofline profile below). We attribute most of the remainder to copying the 512 MB database to the GPU on every call (at a typical ~25 GB/s PCIe rate that alone is about 20 ms), but we did not measure the transfer separately.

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

## v5: Fused CUDA top-k

V5 computes squared L2 distances and retains candidates in the same kernel, so
it never writes the full query-by-database distance matrix. The current design
started as a correctness-first baseline: distances use warp shuffles, while
insertion selection and the final merge were serial within each block. The
measured serial baseline is described below. A follow-up warp merge is now
implemented and has passed generated-data correctness and memory checks;
its SIFT1M and performance validation are still pending.

Code: [`src/cuda/v5_fused.cu`](../src/cuda/v5_fused.cu). Tests:
[`tests/v5_correctness.cpp`](../tests/v5_correctness.cpp) and the shared
[`tests/test_search.cpp`](../tests/test_search.cpp), linked against V5.

### Design and memory

One 32-thread block handles a query and a database chunk of up to 1,024 vectors.
Each lane accumulates dimensions spaced 32 apart, then five shuffle reductions
produce the distance in lane 0. Lane 0 immediately inserts the candidate into
a sorted shared-memory top-k list. Distances that cannot improve this list are
discarded. Ties use the smaller database index.

Each chunk writes only its top-k distances and indices. In the measured baseline,
a second kernel merges these lists per query, using one thread per block. This
is exact under the same ordering: a candidate discarded from a chunk already
has k candidates ahead of it in that chunk, so it cannot enter the global top-k.

At most 32 queries are processed per internal batch. For N=1,000,000 and k=10,
the partial lists contain 32 * 977 * 10 distance/index pairs, approximately
2.39 MiB. The corresponding dense FP32 distance matrix alone would occupy
approximately 122.07 MiB. These figures exclude inputs, final outputs, and
per-block shared state. No database-vector reuse across queries is implemented
yet, so eliminating the distance matrix alone does not establish a speedup.

The host wrapper owns allocations and transfers and returns after copying
results back. Thus the shared driver's median latency includes transfers and
allocation, as it does for V3.

### Verified initial correctness and memory checks

Euler job 129868 passed all 18 original generated-data cases and argument checks.
Job 129960 repeated those cases under Compute Sanitizer's default memory check
with `ERROR SUMMARY: 0 errors`. Cases covered dimension tails, distance ties,
chunk tails, and internal query batching. These checks applied to the initial
k<=64 version; they do not by themselves validate later source changes or all
possible inputs.

The compatibility stage expands support to k<=256 and pads k>N outputs with
index -1 and infinite distance. Job 136990 freshly compiled source revision
`db53440` with CUDA 13.0 and passed all 23 V5 generated-data cases plus argument
checks. All four shared-driver cases passed with zero index or distance
mismatches, including k=100 and k>N. Compute Sanitizer repeated the 23 V5 cases
and reported zero errors. The durable summary is in
[`results/v5_validation.csv`](../results/v5_validation.csv).

### Initial SIFT1M measurements

Job 136962 ran on euler03 with an NVIDIA RTX 4000 Ada Generation (20 GB),
N=1,000,000, d=128, and k=10. Each row is the median of five timed calls after
one untimed warm-up. These measurements precede the expanded-k stage.

| Batch | Median latency (ms) | Throughput (queries/s) | recall@10 | Tie-aware recall@10 |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 32.720 | 30.6 | 1.0000 | 1.0000 |
| 10 | 45.318 | 220.7 | 1.0000 | 1.0000 |
| 100 | 180.314 | 554.6 | 0.9990 | 1.0000 |

The batch-100 log reports one missing ground-truth ID caused by an equal-distance
tie, zero farther neighbors, and zero invalid/duplicate IDs. Consequently the
plain recall shortfall in this run does not indicate a distance-ranking error.

Compiler provenance needs care: job 136962 loaded CUDA 13.0 but reported
`make: Nothing to be done for 'v5'`. The preceding recorded build, SFF job
136949, compiled that binary with CUDA 11.8. Treat this sweep as using the reused
binary, rather than claiming it was rebuilt with CUDA 13.0. Future validation
and benchmark stages must force a rebuild when changing toolkit or flags.

A separate initial Ada run (job 136808 on euler01, explicitly compiled with
CUDA 13.0) recorded 32.800 ms at batch 1 and tie-aware recall 1.0. An SFF run
(job 136949 on euler04, CUDA 11.8) recorded 38.351 ms at batch 1 with tie-aware
recall 1.0. The SFF row is stored separately under `results/sff/` and must not
be combined with regular-Ada rows for version-to-version speedup claims.

### Controlled serial-selection baseline

Job 137051 freshly compiled revision `83b27a9` with CUDA 13.0 and completed
the full SIFT1M sweep on euler03's NVIDIA RTX 4000 Ada Generation, GPU UUID
`GPU-a5eb5ef0-7c50-1520-d1f6-14bb761578c3`, driver 580.159.04. The working tree
was clean at build time. The following are medians of five timed calls after
one warm-up, including allocations and host/device transfers.

| Batch | k=10 latency (ms) | k=10 queries/s | k=100 latency (ms) | k=100 queries/s |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 32.763 | 30.5 | 42.255 | 23.7 |
| 10 | 45.401 | 220.3 | 62.455 | 160.1 |
| 100 | 181.352 | 551.4 | 267.736 | 373.5 |
| 1,000 | 1,521.675 | 657.2 | 2,289.019 | 436.9 |
| 10,000 | 14,959.173 | 668.5 | 22,503.222 | 444.4 |

All ten cases reported tie-aware recall 1.0, zero farther neighbors, and zero
invalid/duplicate IDs. Plain recall@10 was 0.9990 at batch 100 and 0.9994 at
batches 1,000 and 10,000. Plain recall@100 was 0.9999 at batches 1,000 and
10,000. The logged misses were all equal-distance ties: respectively 1, 6,
56, 12, and 111. Remaining plain recall values were 1.0.

This is the reference for subsequent V5 changes. It is stored under the
`v5-serial` label so later measurements do not replace it. V5 roofline counters
and an independently validated optimization speedup remain pending.

### Reproducing the controlled V5 baseline

The serial implementation is revision `83b27a9`. To reproduce it, use a separate
checkout at that revision with the dataset available, and submit from its
repository root. The `v5-serial` label identifies that implementation:

```bash
sbatch --export=ALL,LABEL=v5-serial,RESULTS_DIR=results/v5_serial slurm/v5_bench.sbatch
```

This V5-owned script retains the team's regular-Ada GPU check and node
exclusions, pins CUDA 13.0, forces a rebuild, and records the source revision
and run output under the selected results directory. Defaults cover all five
query batches (1, 10, 100, 1,000, 10,000), k=10 and k=100, and five timed calls
after the shared driver's default one warm-up call. The archived `v5-serial`
baseline can then be compared with a later selection implementation without
silently overwriting its measurements.

### Warp-level hierarchical merge

The next version changes only the merge of sorted chunk lists. A 32-thread
warp merges up to 32 lists: each lane caches one list's head, five shuffle
argmin steps choose the smallest distance/index pair, and only the owning lane
advances. Lane 0 writes that winner. This repeats k times. Padding lanes keep
infinite distance and INT_MAX as their internal sentinel and participate in
every shuffle; only the final output translates missing indices to -1.

Independent groups merge in parallel, and the process repeats until one list
remains. For SIFT1M, 977 lists become 31, then one. This uses no per-candidate
shifting in the merge and replaces the single serial merge block per query
with two levels of warp work. It adds a scratch buffer for at most
batch * ceil(chunks/32) * k distance/index pairs, then alternates with the
original partial buffer. Chunk-local distance calculation and serial insertion
remain unchanged. Additional launches and allocations can offset a kernel
improvement, so an end-to-end speedup must be measured rather than assumed.

Three additional generated-data cases exercise exactly 32 lists, 33 lists, and
1,025 lists (three merge levels). Job 137056 freshly compiled source revision
`29c4011` with CUDA 13.0. All 26 V5 generated-data cases and argument checks
passed, as did all four shared-driver cases with zero index/distance mismatches.
Compute Sanitizer repeated all 26 V5 cases and reported zero errors. Slurm
recorded COMPLETED, exit code 0:0, and elapsed time 12 seconds for the job.
These tests validate the selection hierarchy on the covered cases; the small
driver's timings are not performance measurements. A repeated SIFT1M sweep
is still required before claiming a speedup or selecting final results.
