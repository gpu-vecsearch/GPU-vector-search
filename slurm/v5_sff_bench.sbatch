#!/bin/bash
#SBATCH --job-name=v5-sff
#SBATCH --partition=instruction
#SBATCH --gres=gpu:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH --time=00:30:00
#SBATCH --output=results/%x-%j.out
#SBATCH --error=results/%x-%j.err

# From repo root: sbatch slurm/v5_sff_bench.sbatch
# No node exclusion: the team's original job excludes the available SFF nodes.
# The GPU check below still requires the SFF model before building or running.
# Default is a one-query baseline; expand BATCHES only after checking the logs.
# Rerun the unmodified V3 on this same model with VERSION=v3 for a fair comparison.
# Keep SFF measurements in results/sff/, separate from existing full-size Ada data.
set -euo pipefail
: "${SLURM_JOB_ID:?Submit using sbatch, not bash}"
: "${SLURM_SUBMIT_DIR:?Submit from repository root}"
cd "$SLURM_SUBMIT_DIR"

VERSION="${VERSION:-v5}"
case "$VERSION" in
    v3|v5) ;;
    *) echo "This job supports VERSION=v3 or VERSION=v5" >&2; exit 1 ;;
esac
LABEL="${LABEL:-${VERSION}-sff-baseline}"
BATCHES="${BATCHES:-1}"
KS="${KS:-10}"
REPEAT="${REPEAT:-5}"
CUDA_MODULE="${CUDA_MODULE:-nvidia/cuda/11.8.0}"
REQUIRE_GPU="${REQUIRE_GPU:-NVIDIA RTX 4000 SFF Ada Generation}"
if [[ "$REQUIRE_GPU" != "NVIDIA RTX 4000 SFF Ada Generation" ]]; then
    echo "SFF result collection requires the exact SFF GPU model; do not mix hardware." >&2
    exit 1
fi

module load "$CUDA_MODULE"
source slurm/require_gpu.sh
VERIFY_ONLY=1 bash scripts/get_sift1m.sh
mkdir -p results/sff

# Save provenance with each job; CSV rows alone do not identify the source commit
# or GPU. The shared driver reports median end-to-end search time and tie-aware
# recall in stdout. No correctness or speedup claim is inferred by this script.
{
    echo "job=$SLURM_JOB_ID host=$(hostname)"
    echo "commit=$(git rev-parse HEAD)"
    echo "version=$VERSION label=$LABEL batches=$BATCHES k=$KS repeat=$REPEAT"
    echo "cuda_module=$CUDA_MODULE"
    echo "Tracked working-tree changes at build time:"
    git status --short --untracked-files=no
    nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv
    nvcc --version
} | tee "results/sff/job-${SLURM_JOB_ID}.txt"

# Force a rebuild so an older binary/toolchain cannot silently be measured.
make -B "build/bench_${VERSION}"
for k in $KS; do
    for batch in $BATCHES; do
        ./build/bench_"$VERSION" --batch "$batch" --k "$k" --repeat "$REPEAT" \
            --version "$LABEL" --csv results/sff/benchmark.csv
    done
done
