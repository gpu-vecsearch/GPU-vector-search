#!/bin/bash
#SBATCH --job-name=v5-bench
#SBATCH --partition=instruction
#SBATCH --gres=gpu:1
#SBATCH --exclude=euler01,euler04
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH --time=00:30:00
#SBATCH --output=results/%x-%j.out
#SBATCH --error=results/%x-%j.err

# V5-owned wrapper around the shared driver; no teammate implementation changes.
# Always submit from repo root with sbatch; never execute directly on a login node.
# Serial baseline is revision 83b27a9; run this archive command from that revision:
# sbatch --export=ALL,LABEL=v5-serial,RESULTS_DIR=results/v5_serial slurm/v5_bench.sbatch
# Default LABEL=v5 writes the final V5 measurements to results/benchmark.csv.
set -euo pipefail
: "${SLURM_JOB_ID:?Submit this script using sbatch}"
: "${SLURM_SUBMIT_DIR:?Submit from repository root}"
cd "$SLURM_SUBMIT_DIR"

VERSION="${VERSION:-v5}"
case "$VERSION" in
    v3|v4|v5) ;;
    *) echo "Use VERSION=v3, VERSION=v4 or VERSION=v5" >&2; exit 1 ;;
esac
LABEL="${LABEL:-$VERSION}"
RESULTS_DIR="${RESULTS_DIR:-results}"
BATCHES="${BATCHES:-1 10 100 1000 10000}"
KS="${KS:-10 100}"
REPEAT="${REPEAT:-5}"
CUDA_MODULE="${CUDA_MODULE:-nvidia/cuda/13.0.0}"

module load "$CUDA_MODULE"
echo "job=$SLURM_JOB_ID CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-unset}"
make -B build/v5_gpu_check
./build/v5_gpu_check "NVIDIA RTX 4000 Ada Generation"
VERIFY_ONLY=1 bash scripts/get_sift1m.sh
mkdir -p "$RESULTS_DIR"
RUN_LOG="$RESULTS_DIR/job-${SLURM_JOB_ID}.txt"
{
    echo "job=$SLURM_JOB_ID host=$(hostname)"
    echo "commit=$(git rev-parse HEAD)"
    echo "version=$VERSION label=$LABEL batches=$BATCHES k=$KS repeat=$REPEAT"
    echo "cuda_module=$CUDA_MODULE CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-unset}"
    echo "Tracked working-tree changes at build time:"
    git status --short --untracked-files=no
    nvidia-smi --query-gpu=name,uuid,driver_version,memory.total --format=csv
    nvcc --version
} | tee "$RUN_LOG"

# make does not track the loaded toolkit or flags. Force a fresh binary and
# retain the full build command along with the timing and tie-aware recall logs.
make -B "build/bench_${VERSION}" | tee -a "$RUN_LOG"
for k in $KS; do
    for batch in $BATCHES; do
        ./build/bench_"$VERSION" --batch "$batch" --k "$k" --repeat "$REPEAT" \
            --version "$LABEL" --csv "$RESULTS_DIR/benchmark.csv" | tee -a "$RUN_LOG"
    done
done
