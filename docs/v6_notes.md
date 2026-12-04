# v6 notes

Working notes for the v6 (Tensor Core / WMMA) section of the report.

## 2026-12-02: the FP16 Tensor Core ceiling was 2x too high (dead-code elimination)

**What we saw.** `micro/tc_check.cu` measures the FP16 WMMA (FP32 accumulate) throughput ceiling. It reported 208.8 TFLOP/s on the RTX 4000 Ada (job 138169) and 149.4 TFLOP/s on an RTX 4000 SFF Ada (job 136777). An Nsight Compute instruction count (job 138168, `slurm/v6_tc_calibrate.sbatch`, `--iters 64`) did not match what the kernel was supposed to do:

| Kernel | Expected Tensor Core (HMMA) instructions | ncu `smsp__inst_executed_pipe_tensor_op_hmma.sum` |
| --- | ---: | ---: |
| `wmma_smoke_kernel` (1 warp, 1 `mma_sync`) | 2 | 2 |
| `wmma_throughput_kernel` (3,072 warps x 4 chains x 64 iters) | 1,572,864 | **786,432** |

**Cause.** On sm_80+ one `wmma::mma_sync` for a 16x16x16 tile compiles to two `HMMA.16816` instructions. Each computes a 16x8 half of the output: columns 0–7 and columns 8–15. To keep the loop from being optimized away, the throughput kernel used only element `x[0]` of each accumulator fragment. That element comes from the first instruction, so the second instruction's results never reached memory. The compiler is allowed to remove computation with no visible effect (dead-code elimination), and HMMA only touches registers, so it removed the second instruction of every `mma_sync`. The kernel did half the work, but the GFLOP/s formula counted 2·16·16·16 FLOPs per `mma_sync`, so the reported rate was 2x too high.

The compiler was correct; the benchmark was wrong. This is the same trap `micro/fma.cu` guards against with "keep the chains live".

**Fix** (commit `38eeabc`). Sum every accumulator element (`x[0 .. num_elements)`) into the output, and start the four chains from different values so identical chains can't be merged.

**Fix confirmed** (job 138176, euler04, RTX 4000 Ada): with the fixed build, ncu counts **1,572,864** HMMA per throughput launch (as expected) and still 2 for the smoke kernel.

**Corrected ceilings.** Measured with the fixed build (job 138213, euler04, RTX 4000 Ada): **106,861.2 GFLOP/s** (about 106.9 TFLOP/s; `results/micro.csv`). That is half of the old 208.8, as expected, and matches about 1,024 FLOP/clock/SM on 48 SMs at about 2.17 GHz. This is v6's Tensor Core roof. The SFF card was not re-measured; by the same halving it should be about 75 TFLOP/s, but the team results use the regular card.

**What it does not affect.**
- **v6 results.** `dist_wmma_kernel` writes every element of each 16x16 tile (`store_matrix_sync`, then the distance matrix), so both instructions are needed and kept. The smoke kernel, which also stores the full tile, counts 2 per `mma_sync`.
- **The roofline FLOP constant.** 4096 FLOPs per HMMA instruction (`scripts/roofline.py` on branch `roofline-tensor-flops`) is confirmed by the smoke kernel.

**Open question.** ncu's `sm__inst_executed_pipe_tensor_op_hmma.sum.peak_sustained` is 24 HMMA/cycle device-wide (2,048 FLOP/clock/SM), about 2x the corrected measurement. A possible reason is that FP32 accumulate runs at half the FP16-accumulate rate on this GPU; this is not verified. Until it is resolved, use the measured `tc_check` ceiling as v6's Tensor Core roof rather than ncu's peak.

**For the report (methodology).** Check every microbenchmark against an independent count. Here, an ncu instruction count against the expected count from the code caught a 2x error that the benchmark's own output gave no sign of. Optional extra evidence: `cuobjdump -sass build/tc_check | grep -c HMMA` before and after the fix.

## 2026-12-02: v6 vs v6q (block order), batch 1000 on SIFT1M

v6 launches database tiles fastest (the same order as v4), so every 64-query tile streams the whole 256 MB FP16 database from DRAM again. v6q (`-DV6_QUERY_MAJOR`, `make v6q`) launches query tiles fastest, so blocks that run at the same time share a database tile and reuse it from L2. The math and the results are identical (`test_v6q` ALL PASS, recall unchanged).

| `dist_wmma_kernel`, B=1000 | v6 (ncu 138399) | v6q (ncu 138434) |
| --- | ---: | ---: |
| Time under ncu (SM clock locked at 1.5 GHz) | 25.3 ms | 20.0 ms |
| Time under nsys (boost clock; 138384 / 138433) | 27.2 ms | 18.2 ms |
| Arithmetic intensity | 32.6 FLOP/B | 62.5 FLOP/B |
| DRAM traffic (2.56e11 FLOP / intensity) | 7.9 GB | 4.1 GB |
| DRAM throughput | 322 GB/s (94%) | 212 GB/s (62%) |
| L2 hit rate | — | 97.5% |

End to end (bench 138214 vs 138432, euler04): B=1000 150.0 -> 141.8 ms; B=10000 724.3 -> 619.2 ms. The saving equals the kernel-time saving in the nsys traces, so all of it comes from the distance kernel.

**Why v6q reaches only 62% of DRAM bandwidth** (ncu details, job 138434):
- Occupancy is 2 blocks (16 warps) per SM, 33%. Two limits apply at once: registers (2 blocks) and shared memory (2 blocks). The 33.8 KB shared buffer is sized by the FP32 output staging tile (64 x 132 floats); the Q/X input tiles need only 15 KB.
- The largest stall is the L1TEX scoreboard: 4.7 of 12.3 cycles between issued instructions, which is waiting on global loads. The global-to-shared copies are synchronous and not double-buffered, so 16 warps can't hide the latency, and each block's multiply phase and store phase don't overlap.
- Remaining headroom: at 342 GB/s the 4 GB write takes about 12 ms, compared with 18–20 ms now. At B=10000, full chunks already run at about 284 GB/s (59 ms for 16.9 GB), so the headroom there is about 10 ms per chunk.

**Not pursued for v6q:** the gain (about 8 ms of 142 at B=1000) is small next to top-k (135 ms at B=10000) and the unexplained non-GPU time (about 300 ms at B=10000). Possible fixes: a smaller output staging tile plus `__launch_bounds__(256, 3)` for 3 blocks/SM, or `cp.async` double buffering. Both lessons apply to v6f, whose shared top-k lists also take shared memory.

**ncu clock.** ncu locks the SM clock at the 1.5 GHz base clock, so kernel times under ncu are longer than under nsys or the benchmark. ncu's tensor peak, 147.4 TFLOP/s, is 24 HMMA x 4096 FLOP x 1.5 GHz. Our measured rate of 1,024 FLOP/clock/SM corresponds to 73.7 TFLOP/s at 1.5 GHz. That is the Tensor Core roof consistent with ncu-measured points; 106.9 TFLOP/s is the same hardware at its boost clock.

## 2026-12-03: warm search() calls are slow because of the previous call's cudaFree

**Symptom** (nsys job 138459, v6q, `CALLS=3`). The 512 MB pageable database upload runs at 24 GB/s in the first `search()` call but at 5.5 GB/s (batch 1000) and 1.9 GB/s (batch 10000) in later calls. That is +73 ms and +254 ms per warm call. Kernel times don't change between calls. This copy accounts for all of the "unaccounted" warm latency found earlier (about 85 ms at B=1000, about 300 ms at B=10000).

**Test** (`micro/h2d_check.cu`, `slurm/v6_h2d.sbatch`, job 139212, euler01, driver 580.159.04, PCIe 4.0 x16). The same 512 MB pageable copy:

| Before the copy | S = 4 GB | S = 16 GB |
| --- | ---: | ---: |
| nothing (baseline, 5 repeats) | 20.9 ms (25.7 GB/s) | — |
| cudaMalloc(S) + cudaFree, buffer never touched | 92.7 ms | 289.9 ms |
| cudaMalloc(S) + memset + cudaFree | 92.7 ms | 289.9 ms |
| same, then sleep 2 s | 20.9 ms | 20.9 ms |
| S still allocated (freed only after the copy) | 20.8 ms | 20.8 ms |
| search()'s own order | 98.0 ms | 290.0 ms |
| pinned source instead of pageable | 39.2 ms | 39.9 ms (same as with no free) |

**What it shows.**
- `cudaFree` of a large buffer returns quickly (2 ms for 4 GB, 7 ms for 16 GB), but it leaves about 17–18 ms of driver work per GB freed: about 72 ms for 4 GB and about 269 ms for 16 GB. That work runs in the background and blocks the **next pageable host-to-device copy** or the **next large cudaMalloc**, whichever comes first. In the 16 GB "held" rounds the copy stays fast, but the next `cudaMalloc(16 GB)` takes 295 ms instead of 4 ms.
- Writing to the buffer doesn't matter. Only the free does.
- With enough idle time (2 s), the work finishes in the background and costs nothing.
- Pinned copies don't wait for it; the next malloc then pays instead. Side note: pinned copies here run at only 13.4 GB/s, below pageable. Not investigated (possibly NUMA placement of the pinned buffer).

**Consequence for benchmarks.** `bench.sbatch` times back-to-back calls. Any version that allocates and frees a large device buffer in every `search()` call pays the previous call's free in the next call's upload. For v6/v6q that is the distance chunk buffer: 4 GB at B=1000, 17 GB at B=10000. Cold calls, or calls spaced out in time, don't pay it. v3/v4 follow the same allocate/free pattern, so their large-batch numbers probably include it too; this hasn't been checked.

**Fix options** (not applied yet): keep the distance buffer alive between calls, or allocate it from a stream-ordered memory pool (`cudaMallocAsync`/`cudaFreeAsync` with a high `cudaMemPoolAttrReleaseThreshold`), so the memory is never returned to the driver. Either way v6/v6q at B=10000 would drop by about 250 ms. v6f doesn't allocate the distance matrix, so it avoids most of the cost by design.

## 2026-12-03: does V5 really beat V4? (k=10: probably not; k=100: yes)

Checked against `origin/main` at `c523e5f`. Nothing on main or on any other team branch addresses the cudaFree slowdown above. v3 (`v3_naive.cu:101/128`) and v4 (`v4_tiled.cu:451/468`) still allocate and free the dense distance chunk buffer in every `search()` call. V5 allocates only about 2 MB of partial results plus the 512 MB database copy, so it is mostly unaffected (about 9 ms by the measured rate). The V5 section of `docs/report.md` already suspects V4's per-call 4 GB buffer as the reason V5 wins end-to-end ("That split was not measured directly"). The test above measures that cost and corrects the cause: it is the *previous* call's `cudaFree`, not the allocation itself.

**k=10.** From main's report, batch 1000: the 8x8 V4 kernels take 46.8 ms and V5's take 101.2 ms (ncu, same base clock). End to end, V4 takes 147.1 ms and V5 97.4 ms. With the free cost removed (estimate: about 17–18 ms per GB freed, measured for v6's buffer sizes; V4's chunk sizes differ slightly):

| Batch | V4 measured | Estimated free cost | V4 without it (est.) | V5 measured |
| ---: | ---: | ---: | ---: | ---: |
| 1000 | 147.1 ms | ~72 ms (4 GB) | ~75 ms | 97.4 ms |
| 10000 | 721.4 ms | ~250–260 ms (~15 GB) | ~465 ms | 651.1 ms |

So V5's k=10 lead is very likely due to V4's per-call free, not to better kernels. This is an estimate, not measured for V4/V5. To measure it, a `CALLS=3` nsys trace of `bench_v4` and `bench_v5` would show the warm upload slowdown directly; `slurm/v6_nsys.sbatch` would need `VERSION=v4|v5` allowed.

**k=100.** V5's win is real: 1.03 s against 15.5 s for the 4x4 V4 at batch 10000; no 8x8 V4 k=100 result exists. V4's separate top-k pass over the dense matrix grows with k, while V5 keeps candidates on chip. A 250 ms free cost doesn't change a 15x gap.

**For v6f.** Fusion clearly pays off for large k. At small k it doesn't automatically beat a tuned unfused GEMM: V5's fused kernel, with 32-thread blocks on CUDA cores, is slower than V4's. Compare v6f against v6q on **kernel time** as well as end to end, so that a win from avoiding the free isn't reported as a kernel win.

The user passed these findings (the cudaFree slowdown and the V4/V5 implication) to the team on 2026-12-03.

## 2026-12-03: v6f (fused top-k) results

Correctness (job 139285): all 20 cases ALL PASS, an exact match including tie order. They cover k=10, an odd d, k > N padding, batch 1 with many segments, k=32, and the k > 32 fallback. The refactor (shared `tile_dots()`) left v6 and v6q unchanged: v6 150.2 ms and v6q 140.8 ms at B=1000 (jobs 139286/139287), against 150.0 and 141.8 committed.

**End to end** (bench 139334, euler04, 5-run medians, k=10; tie-aware recall 1.0000 everywhere):

| Batch | v6 | v6q | v6f | v6f qps |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 44.5 | 44.1 | 39.3 | 25.4 |
| 10 | 43.6 | 43.4 | 38.8 | 258 |
| 100 | 48.7 | 48.1 | 38.8 | 2,577 |
| 1000 | 150.0 | 141.8 | 43.6 | 22,952 |
| 10000 | 724.3 | 619.2 | 141.8 | 70,499 |

**Kernel time** (nsys 139335 vs 138433/138459, boost clock; GPU time per warm call):

| | v6q B=1000 | v6f B=1000 | v6q B=10000 | v6f B=10000 |
| --- | ---: | ---: | ---: | ---: |
| distance (+ top-k) kernels | 18.2 + 15.0 = 33.2 ms | 11.7 ms | 147.4 + 135.6 = 283 ms | 108–113 ms |
| merge (`topk_rows` on partial lists + gather) | — | 0.04 ms | — | 0.31 ms |
| 512 MB upload, warm calls | 89–94 ms | 20.1–20.4 ms | 275 ms | 20.2–20.3 ms |

- **v6f's fused kernel is 2.8x (B=1000) and 2.6x (B=10000) faster than v6q's distance and top-k kernels together.** That is the fair kernel-only comparison.
- **The warm-upload slowdown is gone.** v6f's upload stays at 20 ms in every call, because v6f never allocates the large distance buffer. Its per-call frees (the 512 MB FP32 staging buffer, the 256 MB FP16 database, the partial lists) cause no measurable slowdown, although the 17 ms/GB rate would predict ~13 ms. So the effect seems to apply to large allocations only; not investigated further.
- **Where the B=10000 saving comes from** (619 -> 142 ms, 477 ms): about 173 ms from faster kernels, about 255 ms from the removed upload slowdown, about 25 ms from the large `cudaMalloc`, and the rest from smaller allocations.
- **v6f's B=10000 latency** (142 ms) is about 20 ms upload + 4 ms norms/conversion + 110 ms fused kernel + ~8 ms allocation and copies. The fused kernel is now 77% of the time.

**Roofline** (ncu 139336, B=1000, SM clock locked at 1.5 GHz). `fused_topk_kernel`: 15.8 ms, **1,002 FLOP/byte**, 16.8 TFLOP/s, 16.8 GB/s from DRAM. It is now on the compute side of the ridge: DRAM traffic is only the database, read about once per segment wave, plus the queries. At 16.8 TFLOP/s it reaches 11.4% of ncu's theoretical tensor peak, or about **23% of our measured Tensor Core ceiling at the same clock** (73.7 TFLOP/s). The remaining time is most likely the per-tile CUDA-core work: staging the 64x128 tile through shared memory, the distance expression, ballots and shuffles for the top-k test, and the `__syncthreads` between tiles. Occupancy is also low (126 registers per thread, so 2 blocks/SM). Not profiled in detail yet.

Compared with main's V4 (8x8) and V5 at B=10000 (721 and 651 ms), v6f is about 4.6–5x faster end to end. Part of that is the cudaFree effect (it affects V4, not V5); compare kernel times when reporting.

**ncu details for `fused_topk_kernel`** (same report, B=1000). It is **latency-bound**: compute throughput (32%) and memory throughput (43% L1, 5% DRAM) are both well below peak. Issued IPC is 1.29 of a possible 4 (issue slots 32% busy), with 12.3 cycles between a warp's instructions. Occupancy is 2 blocks (16 warps) per SM, 33%. Registers (126 per thread) and shared memory (33.8 KB) each limit it to 2 blocks. ncu estimates up to 57% speedup from more occupancy. The busiest pipe is ALU (24%), which is integer and logic work: the top-k comparisons, ballots and index arithmetic. Neither the Tensor Cores nor DRAM are the limit.

Options not taken (deadline): reach 3+ blocks/SM with a smaller query tile (BM=32 halves `s_c` and the per-warp lists); double-buffer the K-slice loads (`cp.async`) so the GEMM overlaps the top-k scan; or use `mma.sync` PTX with a known fragment layout so distances and the threshold test stay in registers without staging through shared memory. Each changes the kernel's structure; none is a one-line fix.

## 2026-12-04: merged main re-tested

Job 139757 (euler01, regular RTX 4000 Ada) ran `slurm/v6_test.sbatch` with `VERSION=v6f` on `main` after PR #12 was merged: all `test_v6f` cases ALL PASS (exact match), SIFT1M batch 1000 median 44.8 ms, recall@10 0.9994, tie-aware 1.0000.

Report review (PR #13) found one more cost in the unfused builds: `pick_chunk` rounds the chunk up to BM = 64 rows, so at B = 1 `v6`/`v6q` allocate and free a 256 MB distance buffer per call (v4 allocates 4 MB). At ~17 ms/GB that would be ~4.4 ms per warm call, about the ~5 ms gap between `v6`/`v6q` and `v6f` at B = 1. But a second review pointed out that v6f frees 256 and 512 MB buffers every call with no measurable slowdown, so this explanation is unconfirmed; the single-block top-k pass is the other candidate. Measure with `v6_nsys.sbatch` (`BATCHES=1`, `CALLS=3`) if needed. Also, `pick_chunk` returns at least BM rows even when fewer fit, so a huge N with small d (e.g. N = 70M, d = 16) fails to allocate where v4 would succeed. Not changed, so the measured v6 numbers stay valid; listed under Limitations in the report.
