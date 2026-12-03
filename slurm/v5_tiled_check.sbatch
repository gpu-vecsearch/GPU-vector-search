#!/bin/bash
#SBATCH --job-name=v5-tiled
#SBATCH --partition=instruction
#SBATCH --gres=gpu:2
#SBATCH --exclude=euler01,euler04
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH --time=00:30:00
#SBATCH --output=results/%x-%j.out
#SBATCH --error=results/%x-%j.err

# Runs only on full-size Ada. Slurm labels full-size and SFF RTX 4000 Ada cards
# identically, so the job requests two GPUs and uses one full-size card among
# them (selected by UUID; the other allocated card stays idle). If neither is
# full-size, nothing runs. Validates V5 (tests + three sanitizers), then
# compares against unchanged V4 and the direct V5 baseline in this allocation.
# Submit from repo root with sbatch; never run directly on a login node.
# Override BATCHES/KS/REPEAT if needed; no final benchmark rows are overwritten.
set -euo pipefail
: "${SLURM_JOB_ID:?Submit with sbatch}"
: "${SLURM_SUBMIT_DIR:?Submit from repository root}"
cd "$SLURM_SUBMIT_DIR"
OUT="results/v5_tiled_trial/${SLURM_JOB_ID}"
mkdir -p "$OUT"
exec > >(tee "$OUT/job-${SLURM_JOB_ID}.txt") 2>&1

module load nvidia/cuda/13.0.0
echo "job=$SLURM_JOB_ID host=$(hostname) commit=$(git rev-parse HEAD)"
echo "CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-unset}"
# Query the device CUDA will actually use, respecting Slurm's ordinal remapping.
# Build and execute this helper only here, inside the compute allocation.
make -B build/v5_gpu_check build/v5_gpu_pick
REQUIRED_GPU="NVIDIA RTX 4000 Ada Generation"
if ! chosen=$(./build/v5_gpu_pick "$REQUIRED_GPU"); then
    echo "No full-size Ada among this job's GPUs; nothing was run. Resubmit."
    exit 3
fi
export CUDA_VISIBLE_DEVICES="$chosen"
echo "Selected allocated GPU $chosen"
./build/v5_gpu_check "$REQUIRED_GPU"
git status --short --untracked-files=no
nvidia-smi --id="$chosen" --query-gpu=name,uuid,driver_version,memory.total --format=csv
nvcc --version
VERIFY_ONLY=1 bash scripts/get_sift1m.sh

echo "=== tiled V5: strict generated-data and shared correctness tests ==="
make -B test-v5
for tool in memcheck racecheck synccheck; do
    echo "=== compute-sanitizer --tool $tool ==="
    compute-sanitizer --tool "$tool" --error-exitcode 1 ./build/test_v5 --sanitizer
done

echo "PASS: V5 correctness, memcheck, racecheck and synccheck completed"
echo "=== force fresh, separate benchmark binaries ==="
make -B build/test_v4 build/bench_v4 build/bench_v5 build/bench_v5_direct
./build/test_v4 10000 8 128 10
BATCHES="${BATCHES:-1 100 1000}"
KS="${KS:-10 100}"
REPEAT="${REPEAT:-3}"
for entry in v4:v4-reference v5:v5-warp-tiled v5_direct:v5-direct; do
    binary="${entry%%:*}"
    label="${entry#*:}"
    for k in $KS; do
        for batch in $BATCHES; do
            ./build/bench_"$binary" --batch "$batch" --k "$k" --repeat "$REPEAT" \
                --version "$label" --csv "$OUT/benchmark.csv"
        done
    done
done
echo "PASS: tiled tests, sanitizer checks, and comparison sweep completed"
