# GPU Vector Search

## Build and run on Euler

**1. Get SIFT1M** (once, on a login node — compute nodes may not have internet):

```bash
bash scripts/get_sift1m.sh        # downloads to data/sift/ and checks file sizes
```

**2. Benchmark a version** (submit from the repo root):

```bash
mkdir -p results
sbatch --export=ALL,VERSION=v3 slurm/bench.sbatch
# options: BATCHES="1 100 10000"  KS="10 100"  REPEAT=5
```

The job builds `build/bench_v3`, runs it for each batch size and k, and appends one row per run to `results/benchmark.csv`:

```text
version,batch,k,latency_ms,throughput_qps,recall_at_k
```

Commit the CSV rows; the Slurm `.out`/`.err` logs are git-ignored.

**Running the driver by hand** (inside a GPU job, e.g. `srun -p instruction --gres=gpu:1 --pty bash`, then `module load nvidia/cuda`):

```bash
make v3                                   # build/bench_v3 and build/test_v3
./build/bench_v3 --batch 1000 --k 10      # --repeat 5 --warmup 1 --no-csv --version LABEL
```

The log also prints a **tie-aware recall** (not written to the CSV): a returned neighbor counts as correct if it is exactly as close as the k-th ground-truth neighbor. SIFT1M has duplicate vectors, so an exact search can score slightly below 1.0 on plain recall@k purely from ties; the log line says how many misses are ties versus real errors.

Each version links the same driver (`bench/bench.cpp`) against its own `search()`; `make vN` builds `build/bench_vN`. Latency is the median of `--repeat` timed calls after `--warmup` untimed ones. Because `search()` takes host pointers, GPU timings include copying the database to the device.

**Correctness test** for v3 and v4 (random data, exact match against CPU brute force): `sbatch slurm/v3_test.sbatch`, `sbatch slurm/v4_test.sbatch`.

**v4 kernel variants:** `make v4` uses the register-blocked tiled distance kernel with 8 × 8 outputs per thread, `float4` loads and double-buffered shared memory. `make v4-4x4` builds `build/bench_v4-4x4` and `build/test_v4-4x4` with the earlier 4 × 4 register-blocked kernel, and `make v4-simple` builds `build/bench_v4-simple` and `build/test_v4-simple` with the one-output-per-thread tiled kernel. Each is labelled with its own name in the CSV, so all three can be compared with the same scripts (`--export=ALL,VERSION=v4-4x4`).

**Roofline profiling** (Nsight Compute): `sbatch slurm/ncu.sbatch` profiles v3 (`--export=ALL,VERSION=v4,BATCH=1000` for others). It writes `results/ncu/<tag>_raw.csv` (commit it) and a `.ncu-rep` report for the Nsight Compute GUI (git-ignored), then runs `python3 scripts/roofline.py`, which turns every raw CSV into `results/roofline.csv`: arithmetic intensity, achieved GFLOP/s and GB/s, and % of the roof per kernel.

**Baselines and ceilings** (FAISS GPU, cuBLAS GEMM, bandwidth/FMA microbenchmarks): `bash scripts/setup_faiss.sh` once on a login node, then `sbatch slurm/baselines.sbatch`. See [baselines/README.md](baselines/README.md) for what each measures and how to compare fairly.

**Plots:** `python3 scripts/plot.py` (with matplotlib, e.g. `$HOME/.venvs/vecsearch-faiss/bin/python scripts/plot.py` after `setup_faiss.sh`) writes `results/plots/`: throughput vs batch for every version and FAISS, the roofline, v2 thread scaling, cuBLAS GEMM, and the three v4 distance kernels against v3 (`v4_variants.png`). Figures with no data yet are skipped. For v2 scaling, record each thread count as its own label: `OMP_NUM_THREADS=8 ./build/bench_v2 --version v2-t8`.

Set `CUDA_ARCH` to target one GPU, e.g. `make v3 CUDA_ARCH=-arch=sm_89`.

## Versions

| Version | Implementation | Status |
| --- | --- | --- |
| v1 | Serial CPU | TODO |
| v2 | OpenMP CPU | TODO |
| v3 | Naive CUDA | Done |
| v4 | Tiled CUDA | In Progress |
| v5 | Fused CUDA | Done|
| v6 | WMMA CUDA | TODO |

## Results

**V5 (fused top-k CUDA).** V5 reuses V4's 4 × 4 register-blocked distance
kernel (now built as `v4-4x4`) and selects the top-k inside it, so the dense
distance matrix is never written. Its chunk length is chosen at run time, and
the kernel fits two blocks per SM. In final job 138974 on the full-size RTX 4000
Ada, V5 passed 51 generated-data cases, four shared cases and
memcheck/racecheck/synccheck. It was faster than same-job V4 (4 × 4 kernel) in
all ten SIFT1M configurations, with tie-aware recall 1.0:

| Batch | k=10: V4 4×4 → V5 (ms) | k=100: V4 4×4 → V5 (ms) |
|---:|---|---|
| 1,000 | 168.3 → 97.4 (1.73×) | 1,821.7 → 144.1 (12.6×) |
| 10,000 | 951.5 → 651.1 (1.46×) | 15,491.8 → 1,034.0 (15.0×) |

V5 was not re-measured against the newer 8 × 8 V4 kernel. Compared across
separate jobs at k=10, V5 is still faster end-to-end (147.1 → 97.4 ms at 1,000
queries, 721.4 → 651.1 ms at 10,000), but the 8 × 8 distance kernel alone is
much faster than V5's fused kernel. FAISS (end-to-end) is still 1.84× faster
than V5 at 10,000 queries, k=10. Profiling job 138984 places the fused kernel at
73.2 FLOP/byte and 2,662 GFLOP/s (14.4% of the compute roof). See the [V5 report section](docs/report.md#v5-fused-cuda-top-k),
[final comparison plot](results/plots/v5_tiled_final.png),
[final measurements](results/v5_warp_tiled/138974/benchmark.csv),
[throughput](results/plots/throughput.png) and
[roofline](results/plots/roofline.png).

V5 commands (submit from the repository root on Euler):

```bash
sbatch --export=ALL,BATCHES="1 10 100 1000 10000",KS="10 100",REPEAT=5 slurm/v5_tiled_check.sbatch
sbatch slurm/v5_roofline.sbatch
```

Because Slurm labels full-size and SFF Ada cards identically, these jobs
request two GPUs and use only a full-size one, chosen by UUID within the
allocation. V5 supports k<=256 and pads k>N results with (-1, infinity).
Earlier V5 stages (the direct-distance kernel, its serial/warp merge sweeps,
and the first tiled version, job 138671) remain archived under
`results/v5_serial/`, `results/v5_warp/` and `results/v5_warp_tiled/`.

## Playground

The `zplayground/` directory is intended for individual learning, experimentation, and testing without affecting the main project implementations. The `z` prefix is simply to keep the directory at the bottom of the repository listing.

**Commits containing only playground changes should begin with `Learning:`**

I hope this directory encourages us to experiment freely, explore ideas, and use it as a scratchpad without worrying about writing polished code.

Since the ideas and experiments developed along the way are valuable to the project, and our evaluation also considers commit history, I believe maintaining this directory will help document our individual learning and contributions.

### Directory Structure

Each team member should create a personal subdirectory.

Experiments can be organized into daily folders using the `YYYY-MM-DD` format, as I have done in my directory. However, **feel free to organize your playground in whatever way feels most natural to you.**

```text
zplayground/
├── member1/
│   ├── 2026-10-21/
│   │   └── experiment.ipynb
│   └── 2026-10-22/
│       └── test.cpp
├── member2/
└── member3/
```

### Guidelines

1. **Personal workspace:** Work within your own directory and avoid modifying other members' experiments.

2. **Commit convention:** Commits containing only playground changes should begin with `Learning:`.

   * Example: `Learning: Exploring SIFT1M dataset structure`

3. **Experiment freely:** Code in the playground does not need to be optimized, polished, or production-ready. The purpose is to encourage exploration and learning.

4. **Integration:** Successful experiments can be moved into the appropriate main project directories after team review.

5. **Data management:** Avoid committing large datasets, compiled binaries, or unnecessary temporary files.

6. **Jupyter notebooks:** Use `nbstripout` to prevent notebook outputs from being committed.

**Note:** The playground is a shared learning space and is not part of the official benchmarking pipeline.
