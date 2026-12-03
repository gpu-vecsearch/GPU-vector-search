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

**Plots:** `python3 scripts/plot.py` (with matplotlib, e.g. `$HOME/.venvs/vecsearch-faiss/bin/python scripts/plot.py` after `setup_faiss.sh`) writes `results/plots/`: throughput vs batch for every version and FAISS, the roofline, v2 thread scaling, cuBLAS GEMM, and the three v4 distance kernels compared on throughput (`v4_variants.png`) and on the roofline (`v4_variants_roofline.png`); the main roofline shows only the final v4. Figures with no data yet are skipped. For v2 scaling, record each thread count as its own label: `OMP_NUM_THREADS=8 ./build/bench_v2 --version v2-t8`.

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

The current V5 source defaults to V4-derived tiled GEMM plus fused
warp-register selection. Full-size Ada final job 138671 passed 49 generated-data
cases, four shared cases, and memcheck/racecheck/synccheck. All 30 five-run
benchmark configurations achieved tie-aware recall 1.0. At batch 10,000,
V5 takes 1269.815 ms for k=10 (34.0% higher latency than same-job V4), and
1817.902 ms for k=100 (8.53x faster than V4). This is a selection/memory
tradeoff, not a universal V4 speedup. Shared `v5` rows now describe this final
tiled version; earlier direct results remain archived. See the
[final comparison plot](results/plots/v5_tiled_final.png) and
[final measurements](results/v5_warp_tiled/138671/benchmark.csv). Run
`sbatch slurm/v5_tiled_check.sbatch` to test it and compare with V4/direct V5.
Build `build/bench_v5_direct` to retain the earlier direct-distance comparison.
The report separates final tiled V5 from its historical direct baseline.
Full-size Ada profiling job 138727 captured all 33 final-kernel launches:
the fused kernel has intensity 31.98 FLOP/byte and achieves 1421 GFLOP/s,
13.0% of its modeled roof. This does not indicate saturated DRAM bandwidth.
Its raw counters and summary are archived in
[`results/v5_warp_tiled/roofline-138727/`](results/v5_warp_tiled/roofline-138727/).

The archived direct-distance V5 baseline is validated on SIFT1M for all five query batch sizes at k=10 and k=100,
with tie-aware recall 1.0. Its warp-level merge improves end-to-end latency
over its serial-merge baseline; at 10,000 queries the speedup is 1.026x for
k=10 and 1.216x for k=100. The profiled fused kernel reaches 332.2 GB/s,
about 97.2% of its modeled memory roof on the RTX 4000 Ada.

See the [V5 report section](docs/report.md#v5-fused-cuda-top-k),
[benchmark results](results/benchmark.csv),
[merge comparison](results/v5_comparison.csv), and
[validation milestones](results/v5_validation.csv).
Figures: [throughput](results/plots/throughput.png),
[warp-merge speedup](results/plots/v5_merge_speedup.png),
and [roofline](results/plots/roofline.png).
The earlier experiment narrative is preserved in
[V5 development history](docs/v5_development_history.md).

V5-specific commands (submit from the repository root on Euler):

```bash
module load nvidia/cuda/13.0.0
sbatch --exclude=euler01,euler04 --mem=4G --export=ALL,V5_SANITIZE=1 slurm/v5_correctness.sbatch
sbatch slurm/v5_bench.sbatch
```

V5 supports k<=256 and pads k>N results with (-1, infinity). The benchmark
wrapper checks the regular Ada GPU model, retains the team's node exclusions,
and forces rebuilding. Archived serial and warp sweeps and their job logs
are in `results/v5_serial/` and `results/v5_warp/`; SFF runs remain separate.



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
