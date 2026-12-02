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
