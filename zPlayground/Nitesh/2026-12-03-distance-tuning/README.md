# Tuning the v4 distance kernel

Prototype of the three changes the team agreed on for the v4 distance kernel
(`dist_regtile_kernel` in [src/cuda/v4_tiled.cu](../../../src/cuda/v4_tiled.cu)):
8 x 8 outputs per thread, `float4` loads, and double buffering. Each change is
its own kernel, so the effect of each step can be measured separately before
the final one goes into `src/`.

## Files

| File | What it does |
| --- | --- |
| `kernels.cuh` | The baseline kernel and the three tuned kernels, plus launchers. |
| `bench_kernels.cu` | Checks every kernel exactly against the CPU, then times them and cuBLAS. |
| `Makefile` | Builds `build/bench_kernels` for sm_89 and prints register use (`-Xptxas -v`). |
| `run.sbatch` | Euler job: builds, prints registers/spills, runs at N = 200K and N = 1M. |

## The kernels

All four compute the same matrix as v4: `D[q][x] = |q|^2 + |x|^2 - 2 q.x`.

| Kernel | Block tile | Per thread | Shared reads per k | Multiply-adds per k |
| --- | --- | --- | --- | --- |
| `dist_regtile4_kernel` (current v4) | 64 x 64, BK = 16 | 4 x 4, strided | 8 scalar | 16 |
| `dist_vec4_kernel` (step 1) | 64 x 64, BK = 16 | 4 x 4, contiguous | 2 float4 | 16 |
| `dist_regtile8_kernel` (step 2) | 128 x 128, BK = 8 | 8 x 8 | 4 float4 | 64 |
| `dist_regtile8_db_kernel` (step 3) | 128 x 128, BK = 8 | 8 x 8, two buffers | 4 float4 | 64 |

**Step 1, float4 loads.** In the current kernel a thread owns rows
`ty, ty+16, ty+32, ty+48`, so its four values are spread out in shared memory
and need four separate reads. Giving it four neighbouring rows instead
(`ty*4 .. ty*4+3`) puts them side by side, so one `float4` read fetches all
four. Global loads also become one `float4` per thread instead of a loop of
single floats, and the results are written as `float4` too.

**Step 2, 8 x 8 per thread.** The block tile grows to 128 x 128, and each
thread keeps 64 running sums in registers. For each k it reads 8 Q values and
8 X values and does 64 multiply-adds, four times as much work per shared-memory
read as the current kernel. The bigger tile also halves how often each database
vector is loaded from global memory. A thread owns two groups of four rows
(`ty*4 ..` and `64 + ty*4 ..`), not eight in a row, so the `float4` reads of a
warp land on neighbouring addresses without bank conflicts.

**Step 3, double buffering.** With one shared buffer, every thread waits for the
next slice to arrive from global memory before it can compute. With two, each
thread starts loading slice t+1 into registers, computes on slice t, then writes
t+1 into the other buffer. The load time is hidden behind the computation, and
only one `__syncthreads()` per slice is needed instead of two.

The `float4` kernels need `dim` to be a multiple of 4 (SIFT has 128).

## Correctness

The test data are integers (0 to 127 for the checks, 0 to 255 like SIFT for
timing), so every sum is exact in `float` and each kernel must match the CPU bit
for bit. The checks use shapes that end in partial tiles:

- 77 x 1001 x 128: partial row and column tiles, and `nx` not a multiple of 4,
  so the scalar store path runs.
- 130 x 2050 x 132: `dim` a multiple of 4 but not of 8, so the last slice is
  half empty.
- 300 x 4096 x 128: full column tiles, partial row tile.

## Running on Euler

```bash
cd zPlayground/Nitesh/2026-12-03-distance-tuning
sbatch run.sbatch
```

The output lists registers and spills for each kernel, the correctness checks,
then a timing table (ms, GFLOP/s, speedup over the current kernel) for
1,024 x 200,000 (the size used to compare the two v4 kernels earlier) and
1,000 x 1,000,000 (one SIFT1M batch). cuBLAS SGEMM plus a norm kernel is the
last row, as the target.

## Results

RTX 4000 Ada on Euler. Every kernel passed every exact check, and none spill
registers. Times are the median of 5 at the GPU's normal (boost) clocks, so they
are lower than Nsight Compute's, which locks base clocks.

1,000 queries x 1,000,000 vectors x 128 (one SIFT1M batch):

| Kernel | ms | GFLOP/s | vs current v4 | Registers | Shared memory |
| --- | --- | --- | --- | --- | --- |
| `dist_regtile4_kernel` (current v4) | 50.6 | 5,057 | 1.00x | 64 | 8.3 KB |
| `dist_vec4_kernel` (step 1) | 38.4 | 6,660 | 1.32x | 45 | 8.7 KB |
| `dist_regtile8_kernel` (step 2) | 25.7 | 9,972 | 1.97x | 115 | 8.4 KB |
| `dist_regtile8_db_kernel` (step 3) | 25.7 | 9,960 | 1.97x | 125 | 16.9 KB |
| cuBLAS SGEMM + separate norm kernel | 45.5 | 5,623 | 1.11x | | |

1,024 x 200,000 x 128 gives the same picture: 10.3, 7.7, 5.2 and 5.2 ms.

- **float4 alone gives 1.3x**, from fewer shared-memory and global load
  instructions for the same arithmetic.
- **8 x 8 per thread gives another 1.5x.** Four times the multiply-adds per
  shared-memory read, and half the database reloads.
- **Double buffering adds nothing on top of 8 x 8.** Each slice already keeps a
  thread busy for 512 multiply-adds, and with two blocks per SM one block
  computes while the other waits on its loads, which already hides the load
  time. The second buffer costs 10 more registers and twice the shared memory.
- **The cuBLAS row is not a like-for-like comparison.** It writes the 4 GB
  matrix, then reads and writes it again to add the norms. Our kernels add the
  norms while writing, once. SGEMM alone measured 20.4 ms earlier, so the 8 x 8
  kernel is about 1.25x from it, down from about 2.5x for the current kernel.

The step 3 kernel (all three changes) went into `src/cuda/v4_tiled.cu` as the
new default v4 kernel, under the name `dist_regtile8_kernel`. It is no faster
than step 2, but it is what the team planned, and the comparison above shows
what double buffering adds on this GPU: nothing measurable.
