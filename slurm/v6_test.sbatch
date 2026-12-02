#!/bin/bash
#SBATCH --job-name=v6-wmma-test
#SBATCH --partition=instruction
#SBATCH --gres=gpu:1
#SBATCH --exclude=euler145   # no GPU
# euler01 is not excluded: its GPUs are a mix of RTX 4000 Ada and RTX 4000 SFF Ada,
# and slurm/require_gpu.sh stops the job (nothing run) if it gets an SFF card.
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=00:15:00
#SBATCH --output=results/%x-%j.out
#SBATCH --error=results/%x-%j.err

# 1. Confirm the GPU has Tensor Cores and that FP16 WMMA gives exact results,
#    and measure the FP16 Tensor Core throughput ceiling (row in results/micro.csv).
# 2. Build and run the v6 (WMMA) correctness test: exact match against CPU
#    brute force on integer data, like v3/v4.
# 3. If SIFT1M is present, one quick SIFT1M run (not written to the CSV).
#
# Submit from the repo root: sbatch slurm/v6_test.sbatch
# For the query-major variant: sbatch --export=ALL,VERSION=v6q slurm/v6_test.sbatch
#   (skips step 1, which appends a row to results/micro.csv every time)
set -euo pipefail
: "${SLURM_JOB_ID:?Submit this script with sbatch}"
cd "$SLURM_SUBMIT_DIR"

VERSION="${VERSION:-v6}"
case "$VERSION" in v6|v6q) ;; *) echo "VERSION must be v6 or v6q" >&2; exit 2 ;; esac

module load nvidia/cuda   # pin a version if the default changes
source slurm/require_gpu.sh   # stop if this is not the GPU our results use

echo "job $SLURM_JOB_ID on $(hostname)"
nvidia-smi --query-gpu=name,compute_cap,memory.total,clocks.max.sm,clocks.max.mem --format=csv || true
nvcc --version | tail -1

if [ "$VERSION" = v6 ]; then
    echo "== Tensor Core check"
    make tc
    ./build/tc_check
fi

echo "== $VERSION correctness"
make "$VERSION"
./build/test_"$VERSION" 200000 128 128 10

if VERIFY_ONLY=1 bash scripts/get_sift1m.sh >/dev/null 2>&1; then
    echo "== $VERSION on SIFT1M (smoke run, not recorded)"
    ./build/bench_"$VERSION" --batch 1000 --k 10 --repeat 3 --no-csv
fi
