#!/bin/bash
#SBATCH --job-name=v5-tiled
#SBATCH --partition=instruction
#SBATCH --gres=gpu:1
#SBATCH --exclude=euler01,euler04
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH --time=00:20:00
#SBATCH --output=results/%x-%j.out
#SBATCH --error=results/%x-%j.err

# Validate on either Ada model, then compare against unchanged V4 and direct
# V5 only if CUDA confirms full-size Ada. SFF allocations produce no benchmark
# CSV, and their test-driver timings are not performance measurements.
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
make -B build/v5_gpu_check
./build/v5_gpu_check either-ada
git status --short --untracked-files=no
nvidia-smi --query-gpu=name,uuid,driver_version,memory.total --format=csv
nvcc --version
VERIFY_ONLY=1 bash scripts/get_sift1m.sh

echo "=== tiled V5: strict generated-data and shared correctness tests ==="
make -B test-v5
for tool in memcheck racecheck synccheck; do
    echo "=== compute-sanitizer --tool $tool ==="
    compute-sanitizer --tool "$tool" --error-exitcode 1 ./build/test_v5 --sanitizer
done

echo "PASS: V5 correctness, memcheck, racecheck and synccheck completed"
# Re-check with the strict model requirement before building/running benchmarks.
# Exit 3 is a known model mismatch; CUDA errors still fail this job.
if ./build/v5_gpu_check "NVIDIA RTX 4000 Ada Generation"; then
    echo "Full-size Ada confirmed: continuing to comparison benchmarks"
else
    gpu_status=$?
    if [[ "$gpu_status" -ne 3 ]]; then
        exit "$gpu_status"
    fi
    echo "BENCHMARKS SKIPPED: validation passed on SFF; full-size Ada required for timings."
    echo "No benchmark CSV was created by this run. Validation evidence: $OUT"
    exit 0
fi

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
