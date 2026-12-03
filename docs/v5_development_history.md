# V5 development history

This archive preserves the earlier experiment-by-experiment narrative.
The concise V5 section in [report.md](report.md#v5-fused-cuda-top-k) is the
submission narrative. Historical profiles describe their named implementation
and GPU only; they are not profiles of the final tiled kernel.

## v5: Fused CUDA top-k

**Final status:** V5 uses V4-derived tiled matrix multiplication with fused
warp-register selection. Full-size Ada job 138671 passed correctness,
memcheck/racecheck/synccheck and the complete five-batch, two-k, five-run sweep.
The final results and design changes are recorded at the end of this section.
At batch 10,000, V5 is 8.53x faster than same-job V4 for k=100, but has 34.0%
higher latency for k=10. All configurations have tie-aware recall 1.0.
The following direct-distance design, timing and roofline subsections describe
historical baselines, not the current tiled implementation.

V5 performs exhaustive FP32 squared-L2 search while selecting neighbors inside
its distance kernel, avoiding the full query-by-database distance matrix.
The direct-distance baseline adds warp-level merging of partial top-k lists.
At 10,000 queries, the warp merge reduced end-to-end latency by 2.50% at k=10
and 17.76% at k=100 compared with the initial serial merge. All ten SIFT1M
cases achieved tie-aware recall 1.0.

Code: [`src/cuda/v5_fused.cu`](../src/cuda/v5_fused.cu). Correctness drivers:
[`tests/v5_correctness.cpp`](../tests/v5_correctness.cpp) and
[`tests/test_search.cpp`](../tests/test_search.cpp), linked against V5.

### Design

**Fused distance and selection.** One 32-thread block handles one query and a
chunk of up to 1,024 database vectors. Lane L accumulates dimensions L, L+32,
L+64, and L+96 for SIFT's d=128, so adjacent lanes load adjacent floats. Five
shuffle steps reduce the partial sums into lane 0. That lane immediately
inserts the distance/index pair into a sorted shared-memory top-k list; other
distances are discarded without being written to a global distance matrix.
Equal distances use the smaller database index.

**Hierarchical warp merge.** Each chunk writes its sorted top-k. A second
kernel assigns a warp to each group of up to 32 lists. Each lane caches one
list's head. A shuffle argmin chooses the next distance/index pair; lane 0
writes it and only the owning lane advances its head. After k rounds, that
warp has produced the group's top-k. Repeated levels reduce SIFT1M's 977
chunk lists to 31, then one. Inactive or exhausted lanes participate in every
shuffle with an infinity/INT_MAX sentinel. The final level converts missing
output indices to -1.

**Why this remains exact.** A candidate omitted from a chunk's top-k already
has k candidates ahead of it there, so it cannot enter the global top-k under
the same distance/index ordering. This argument also holds at each merge
level. Every database vector is examined; there is no approximate pruning.

**Interface and bounds.** V5 implements the shared host-pointer `search()`
interface, returns query-major sorted outputs, and supports k from 1 through
256 with positive dimension and 1 <= N <= INT_MAX. If k>N, remaining outputs
are (-1, infinity). Zero queries or k=0 are no-ops. Each call allocates memory,
copies inputs, and returns after copying outputs to the host; end-to-end
benchmark times therefore include allocations and transfers, as in V3.

### Memory and limitations

At most 32 queries are processed per internal batch. Let C=ceil(N/1024).
The main partial buffer holds batch*C*k distance/index pairs. Hierarchical
merging adds batch*ceil(C/32)*k pairs of scratch when C>32 and alternates
between that scratch and the original partial buffer. At N=1,000,000, batch=32,
and k=10, the two partial buffers total about 2.46 MiB, versus 122.07 MiB for
the dense FP32 distance matrix alone. These figures exclude the database,
queries, required final outputs, and per-block shared state.

The distance kernel still streams database vectors separately for each query,
and chunk-local insertion remains serial in lane 0. Thus V5 removes distance
matrix traffic but does not provide V4's tiled reuse across queries. Additional
merge launches and scratch allocations are also part of its end-to-end cost.

### Correctness

The initial implementation passed 18 generated cases and argument checks in
job 129868 and a zero-error Compute Sanitizer run in job 129960. The expanded
k/padding version passed 23 cases, four shared-driver cases, and memcheck in
job 136990. After adding the warp merge, job 137056 freshly compiled revision
`29c4011` with CUDA 13.0 and passed all 26 V5 cases and argument checks, all
four shared-driver cases with zero index/distance mismatches, and memcheck
with zero reported errors. Added cases exercise 32, 33, and 1,025 chunk lists,
including three merge levels, ties, padding, and partial groups.

Jobs 137051 (serial merge) and 137059 (warp merge) each passed all ten SIFT1M
batch/k combinations with tie-aware recall 1.0, zero farther neighbors, and
zero invalid/duplicate IDs. At 10,000 queries, plain recall@10 is 0.9994
with 56 tied misses; plain recall@100 is 0.9999 with 111 tied misses. Each
miss is an equally distant alternative at the ground-truth cutoff, rather
than a farther neighbor. See [`results/v5_validation.csv`](../results/v5_validation.csv).

### Performance

Both controlled sweeps used euler03's same NVIDIA RTX 4000 Ada Generation,
GPU UUID `GPU-a5eb5ef0-7c50-1520-d1f6-14bb761578c3`, driver 580.159.04,
CUDA 13.0.48, and the same optimized compiler flags. They freshly compiled
clean revisions `83b27a9` (serial merge, job 137051) and `c9e1917` (warp merge,
job 137059). Each point is the median of five timed calls after one warm-up.
Speedup below is serial-merge latency divided by warp-merge latency.

| Batch | k=10 latency (ms) | k=10 queries/s | k=10 speedup | k=100 latency (ms) | k=100 queries/s | k=100 speedup |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 31.860 | 31.4 | 1.028x | 32.182 | 31.1 | 1.313x |
| 10 | 43.998 | 227.3 | 1.032x | 49.160 | 203.4 | 1.270x |
| 100 | 177.003 | 565.0 | 1.025x | 213.889 | 467.5 | 1.252x |
| 1,000 | 1,488.250 | 671.9 | 1.022x | 1,855.189 | 539.0 | 1.234x |
| 10,000 | 14,584.899 | 685.6 | 1.026x | 18,507.290 | 540.3 | 1.216x |

The observed latency reduction is 2.2-3.1% at k=10 and 17.8-23.8% at k=100.
The larger improvement at k=100 is consistent with selection accounting for
more work, but kernel counters are needed to quantify the cause. These are
end-to-end measurements from two jobs, not per-kernel speedups or confidence
intervals. The existing V3 row at batch 10,000 and k=10 is 24,921.018 ms,
giving an observed 1.709x V3/V5 latency ratio; V3 was measured in a separate
job on the same GPU model, rather than in this controlled V5 comparison.

![Warp-merge speedup over the serial merge](../results/plots/v5_merge_speedup.png)

Raw sweeps remain under `results/v5_serial/` and `results/v5_warp/`, with their
job logs recording source and hardware provenance. The selected warp rows are
published under `v5` in [`results/benchmark.csv`](../results/benchmark.csv) for
the shared plots. [`results/v5_comparison.csv`](../results/v5_comparison.csv)
contains the derived ratios. SFF measurements under `results/sff/` are separate
and are excluded from these comparisons.

### Reproducing

With SIFT1M already in data/sift/, submit from the repository root on Euler:

```bash
module load nvidia/cuda/13.0.0
sbatch --export=ALL,BATCHES="1 10 100 1000 10000",KS="10 100",REPEAT=5 slurm/v5_tiled_check.sbatch
```

Use fresh output directories or retain the matching job logs when repeating
experiments. Reproduce the historical serial baseline from a separate checkout
at revision `83b27a9`, and the historical direct warp-merge baseline from
`c9e1917`, using their matching scripts and labels.
The V5 benchmark wrapper pins CUDA 13, forces rebuilding, checks the regular
Ada GPU model, and retains the team's node exclusions. Compile/test programs
only run in Slurm compute jobs. After retrieving the two sweeps to a local
machine, `python3 scripts/v5_compare.py --plot` checks historical serial/direct
CSV/log agreement and writes that comparison. It cannot promote historical
rows over the final tiled version. For the current archived final sweep, run
`python3 scripts/v5_tiled_results.py --promote --plot`; this verifies all 30
CSV/log records and writes the final comparison and ten official V5 rows.

### Roofline analysis

Nsight Compute job 137120 profiled one call at batch=100, k=10 on euler03's
RTX 4000 Ada using CUDA 13 and Nsight Compute 2025.3. It freshly rebuilt the
V5 binary. All 12 launches were captured: four `fused_chunks` launches for
internal batches 32, 32, 32, and 4, plus two `merge_groups` levels per batch.
The table aggregates launches of each kernel from
[`results/ncu/v5_b100_k10_raw.csv`](../results/ncu/v5_b100_k10_raw.csv), using
the shared [`scripts/roofline.py`](../scripts/roofline.py). The derived CSV
reproduces exactly from the committed raw data.

| Metric | Fused distance/selection | Warp merges combined |
| --- | ---: | ---: |
| Kernel launches | 4 | 8 |
| GPU kernel time (ms) | 148.2 | 0.06669 |
| Counted FP32 operations (GFLOP) | 54.4 | 0 |
| DRAM traffic (GB) | 49.22 | 0.006622 |
| L2 traffic (GB) | 52.63 | 0.009063 |
| Arithmetic intensity (FLOP/DRAM byte) | 1.105 | Not informative for comparisons |
| Achieved FP32 GFLOP/s | 367.1 | Not informative for comparisons |
| Achieved DRAM GB/s | 332.2 | 99.29 |
| Fraction of modeled roof at measured intensity | 97.21% | Not informative for comparisons |

**The fused kernel is memory-bound.** The profiled device peaks are about
18,432 GFLOP/s and 341.7 GB/s, giving a ridge at 53.94 FLOP/byte. V5's intensity
of 1.105 is far below this ridge, while its 332.2 GB/s reaches 97.2% of the
modeled memory roof. It uses about 2.0% of peak FP32 throughput, which is
consistent with that memory limit rather than insufficient arithmetic units.
The fused kernel accounts for 99.955% of summed GPU kernel time; merges account
for approximately 0.045%. This breakdown excludes allocations, host launch
overhead, and input/output transfers.

**Count reductions as well as distances.** Per query/vector pair, the direct
distance calculation performs 3*128 FP32 operations. The five full-warp
reduction steps execute another 5*32 adds across participating lanes. Across
100 million pairs this predicts 54.4 GFLOP, matching the counters. V3 counts
38.4 GFLOP for its scalar distance loop. Consequently a higher reported
GFLOP/s for V5 alone is not a measure of useful-search speedup: it includes
extra reduction work. End-to-end latency remains the performance comparison.

**The merge is not an FP32 arithmetic workload.** Its comparisons, integer
indices, and shuffles are not represented by the FADD/FMUL/FFMA count used
here. Its zero FLOP intensity, zero GFLOP/s, and the script's automatic zero
roof percentage must not be interpreted as zero work or poor efficiency.
The standard FP32 roofline plot omits this kernel; its elapsed time above
shows that it contributes very little GPU kernel time at k=10.

![V3 and V5 kernel roofline points](../results/plots/roofline.png)

V5's coalesced dimension loads and fused selection bring its distance/selection
kernel close to the bandwidth roof. It still lacks database reuse across
queries. For the profiled k=10 case, these counters suggest that substantial
further gains would require reducing database traffic through tiling/reuse,
rather than just accelerating the already-small merge.
The V3/V5 comparison changes both access pattern and selection integration,
so it does not isolate fusion's contribution from coalescing. The profiling
point is for k=10; no k=100 kernel-time split is inferred from it.

Nsight replays kernels and controls profiling clocks. Its instrumented
search-call times (4.3 seconds for the counter pass and 41.0 seconds for the
full report) are not normal benchmark latencies. Performance tables use the
uninstrumented five-run medians. The full `.ncu-rep` file remains on Euler
and is intentionally git-ignored. Reproduce this historical direct-distance
profile from a separate checkout at revision `546dd68`, using:

```bash
sbatch --job-name=v5-ncu --cpus-per-task=1 --export=ALL,VERSION=v5,BATCH=100,K=10,MAKEFLAGS=-B slurm/ncu.sbatch
```

### V4-derived tiled fusion candidate (first trial validated)

The intended V4-to-V5 progression must preserve reuse across queries. The
direct-distance baseline above did not include that reuse. The new candidate
adapts the register-blocked kernel from `src/cuda/v4_tiled.cu` (revision
`a16c631`) inside V5 without modifying the teammate's implementation. It
computes norms and `||q||^2 + ||x||^2 - 2 q.x`, with BN=64, BK=16 and a 4x4
register tile per thread. Query tiles are 8/16/32/64 rows, capped for larger k
to bound shared-memory use. Internal query batches are at most 128 rows.

Each block scans 4,096 database vectors as sixty-four 64-vector tiles. Instead
of writing the distance matrix, it sorts each new tile descending in shared
memory, combines it with the ascending retained list, and uses a bitonic
merge to retain the best k. The selection layout is rank-major to keep
warps reading ranks of one query bank-conflict-free. Norm/dot-product loops keep V4's padded
operand tiles and register blocking. The largest selection allocation is
68 KiB plus operand tiles; the launcher opts into larger shared memory on Ada.
Only a chunk's k candidates reach global memory, after which the existing
hierarchical warp merge produces the final result. This preserves fusion even
at k=100, where saving every 64-vector tile alone would retain all distances.
Candidates that cannot beat a query's existing kth entry are rejected exactly.
Queries with no improving candidates skip the sorting work for that tile;
whole blocks can skip it when none of their queries has an improving candidate.

`-DV5_DIRECT_DISTANCE` preserves the earlier direct-distance path. Separate
benchmark binaries and labels prevent mixing its measurements with the tiled
candidate. New test cases cover all query-tile/k-bucket specializations and
the 128+1 query tail. `slurm/v5_tiled_check.sbatch` first runs strict tests,
then focused memcheck/racecheck/synccheck suites, then a short same-job
comparison of unchanged V4, tiled V5 and direct V5.

Job 138523 at source revision `3d28bbf` compiled with CUDA 13.0 and ran on
the full-size RTX 4000 Ada, UUID `GPU-aa74fa1f-f0dd-1da5-1868-2960590c9d8f`.
All 39 generated-data cases plus argument checks and four shared cases passed.
The 14-case focused suite plus argument checks passed memcheck (zero errors),
racecheck (zero errors/warnings), and synccheck (zero errors). All 18 SIFT1M
measurements had tie-aware recall 1.0 with no farther or invalid/duplicate IDs.
The supplied log and extracted measurements are archived in
`results/v5_tiled_trial/138523/`; these are preliminary three-run medians.

| Batch | k | V4 ms | Tiled V5 ms | Direct V5 ms |
|---:|---:|---:|---:|---:|
| 1 | 10 | 37.692 | 37.530 | 32.433 |
| 100 | 10 | 47.890 | 67.638 | 178.211 |
| 1000 | 10 | 167.908 | 334.456 | 1483.802 |
| 1 | 100 | 62.687 | 38.462 | 33.514 |
| 100 | 100 | 82.773 | 112.708 | 212.934 |
| 1000 | 100 | 1822.548 | 778.604 | 1839.286 |

At batch 1000, tiled V5 is 4.44x faster than direct V5 at k=10, but takes
1.99x V4's latency. At k=100 it is 2.34x faster than V4. Fusion therefore
does not yet give a consistent improvement over V4. Shared-memory selection
and synchronization are candidates for profiling, not established bottlenecks.
The batch-1/k=10 tiled run ranged from 35.276 to 116.452 ms, so its near-tie
with V4 is not strong evidence of a performance difference. These comparisons
use binaries freshly built and run in the same allocation; they do not assume
the physical GPU matches earlier archived direct-baseline jobs.

Diagnostic profile 138590 (`83bb2e9`, CUDA 13.0, Nsight Compute 2025.3)
ran on **SFF Ada**, UUID `GPU-f881998d-2e67-780b-60df-56138b9d5184`.
Its raw counters and detailed first-launch report are isolated under
`results/v5_tiled_profile/138590/`; they are not full-size Ada benchmark data.
Across 33 launches, tiled fusion consumed 909.235 ms, norms 2.036 ms, and
merges 0.258 ms of profiler-measured kernel time. The first fused launch used
80 registers/thread, no local-memory spilling, and 76,160 bytes of allocated
shared memory/block. Shared memory limited residency to one block/SM;
achieved occupancy was 16.67%, with no eligible warp in 77% of scheduler cycles.
This motivates testing smaller shared selection buffers and warp-local sorting.
It does not prove the same bottleneck or a speedup on full-size Ada. The
profiler's replay-instrumented whole-search latencies are not benchmark timings.

The next candidate keeps V4's GEMM and replaces shared-memory sorting stages
with warp-register bitonic sort/merge operations. Each query stores only k old
entries and 64 incoming entries in shared memory, rather than WORK entries.
For BM=64/k=10, dynamic selection storage falls from 66,560 to 38,480 bytes.
The 21 new-tile sort stages and seven merge stages use lane shuffles and local
register exchanges instead of full-block barriers. A block barrier still
publishes the retained lists before the next GEMM tile. Compile-time stages
avoid dynamic register-array indexing. This version is labeled `v5-warp-tiled`
and was validated in the same-job trial below.
A CPU model of the shuffle/register comparator mapping passed 3,072 streaming
updates spanning every k from 1 through 256, with ties and partial 64-entry
tiles, against full sorting. This checks the network logic, not CUDA execution
or synchronization. The GPU suite adds ten lane/bucket boundary cases (49
total generated-data cases) and three focused sanitizer cases (17 total).

Validation policy: `slurm/v5_tiled_check.sbatch` accepts either allocated Ada
model for correctness and sanitizer checks, recording the model and UUID.
Only after those checks pass does a second, strict CUDA model check permit
benchmarking on full-size Ada. A known SFF allocation exits successfully after
validation with `BENCHMARKS SKIPPED` and creates no benchmark CSV. Any test,
sanitizer, or CUDA-runtime failure remains a job failure. Test-driver timings
on SFF are not included in performance comparisons; passing there does not
replace final correctness/performance confirmation on the target full-size card.
The dedicated `v5_bench.sbatch` continues to require full-size Ada throughout.

Full-size Ada job **138662**, source `eb0cc7e`, completed with exit 0 in 90 s
using CUDA 13.0. CUDA confirmed UUID
`GPU-a5eb5ef0-7c50-1520-d1f6-14bb761578c3`. All 49 generated-data cases,
argument checks and four shared cases passed. Each of memcheck, racecheck and
synccheck passed its 17-case focused suite plus argument checks, with zero
errors and zero racecheck warnings. All 18 SIFT1M runs had tie-aware recall
1.0 and no farther or invalid/duplicate IDs. The original Euler log remains
under `results/v5_tiled_trial/138662/`; its supplied contents and extracted
CSV records are archived separately under `results/v5_warp_tiled/138662/`.

| Batch | k | Same-job V4 ms | Warp-tiled V5 ms | V4/V5 latency ratio |
|---:|---:|---:|---:|---:|
| 1 | 10 | 36.735 | 34.823 | 1.055x |
| 100 | 10 | 46.406 | 47.063 | 0.986x |
| 1000 | 10 | 167.702 | 157.401 | 1.065x |
| 1 | 100 | 62.988 | 35.878 | 1.756x |
| 100 | 100 | 81.242 | 52.082 | 1.560x |
| 1000 | 100 | 1818.491 | 210.988 | 8.619x |

These are preliminary three-run medians from freshly built binaries in one
allocation. They establish substantial gains for larger k, but not a universal
V4 speedup: V5 is 1.4% slower at batch 100/k=10. Same-job direct V5 at batch
1000 takes 1482.846/1851.639 ms for k=10/100. Thus the tiled version reduces
latency strongly relative to the earlier direct-distance approach. A final
five-run sweep including batches 10 and 10000 had not yet run at this stage
(the completed sweep follows below). This full-size
Ada result validates the optimization's measured behavior independently of
the earlier SFF diagnostic timings; it does not measure the new occupancy.

### Final tiled V5 sweep

Job **138671** completed successfully (`0:0`) in **7 min 7 s**, from source
`10dc24b`, on the same full-size RTX 4000 Ada UUID as trial 138662. The driver,
CUDA 13.0 compiler and optimized build flags were logged; binaries were rebuilt
in the allocation. Tests repeated successfully: 49 V5 cases plus argument
checks, four shared cases, and 17 focused cases plus argument checks under
each sanitizer. Memcheck and synccheck reported zero errors; racecheck reported
zero hazards, errors or warnings. Unchanged V4 also passed its four shared cases.

All **30 configurations** completed: three implementations, five query batch
sizes, and k=10/100. Each median uses five timed calls, following the shared
driver's default warm-up; search timing includes allocation, transfers,
distance computation, top-k and result transfer, but excludes dataset loading.
Every configuration had tie-aware recall 1.0 with zero farther or invalid/
duplicate IDs. Conventional recall differs only at tied cutoff distances
(k=10: 0.9990 at B=100 and 0.9994 at B=1000/10000; k=100: 0.9999 at
B=1000/10000). No SFF timings appear in this sweep or the final comparison.

| Batch | k | V4 ms | Final V5 ms | V4/V5 latency ratio |
|---:|---:|---:|---:|---:|
| 1 | 10 | 37.397 | 35.453 | 1.055x |
| 10 | 10 | 37.310 | 34.793 | 1.072x |
| 100 | 10 | 46.875 | 47.509 | 0.987x |
| 1000 | 10 | 168.058 | 158.560 | 1.060x |
| 10000 | 10 | 947.968 | 1269.815 | 0.747x |
| 1 | 100 | 63.414 | 36.465 | 1.739x |
| 10 | 100 | 64.324 | 36.210 | 1.776x |
| 100 | 100 | 81.760 | 52.727 | 1.551x |
| 1000 | 100 | 1816.623 | 213.603 | 8.505x |
| 10000 | 100 | 15508.775 | 1817.902 | 8.531x |

Ratios above one favor V5. At B=10000, V5 reaches 7,875.2 queries/s for k=10
and 5,500.8 queries/s for k=100. Relative to the same-job direct-distance V5,
the corresponding speedups are 11.49x and 10.18x. Direct V5 is still faster
for B=1 at both k values; V4 is faster for B=100/k=10 and B=10000/k=10.
The latter case has 34.0% higher V5 latency, rather than a fusion speedup.
Fusion saves the dense distance matrix but adds on-chip selection work;
the measured tradeoff depends on k and query batch size. The SFF diagnostic
guided a successful optimization, but neither its timing nor its occupancy
is presented as a measurement of this final kernel on full-size Ada.
All versions ran sequentially in one allocation; other node activity and run
order can still influence small differences. No confidence interval or
statistical significance is inferred from five-run medians.

![Final same-job V4, tiled V5 and direct V5 comparison](../results/plots/v5_tiled_final.png)

The original output is preserved on Euler under `results/v5_tiled_trial/138671/`.
The supplied job log, Slurm accounting and exact CSV are archived in
`results/v5_warp_tiled/138671/`, alongside reproducible validation and latency
ratio tables. `scripts/v5_tiled_results.py` checks the CSV against all logged
five-run results and recall checks before publishing. Shared `results/benchmark.csv`
now contains exactly ten current `v5` rows; prior V5 rows are preserved in
`results/v5_warp_tiled/legacy_shared_v5.csv`. Other versions' rows are unchanged.
The current implementation, correctness checks and final benchmark stage are
complete; merging into the team's main branch remains a separate review step.
