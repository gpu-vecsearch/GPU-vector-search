#!/bin/bash
#SBATCH --job-name=v5-tune
#SBATCH --partition=instruction
#SBATCH --gres=gpu:1
#SBATCH --exclude=euler01,euler04
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH --time=00:30:00
#SBATCH --output=results/%x-%j.out
#SBATCH --error=results/%x-%j.err

# Tuning trial for the tiled V5 chunk length and register cap. Runs the
# correctness suite under several chunk lengths, then times unchanged V4 and
# V5 variants in this one allocation. Correctness runs on either Ada model;
# timings run only on full-size Ada (SFF prints BENCHMARKS SKIPPED). Results go to results/v5_tune/<job>/ and never
# touch results/benchmark.csv. Not a substitute for v5_tiled_check.sbatch
# (sanitizers) on the configuration finally chosen.
# Submit from the repository root with sbatch; never run on a login node.
set -euo pipefail
: "${SLURM_JOB_ID:?Submit with sbatch}"
: "${SLURM_SUBMIT_DIR:?Submit from repository root}"
cd "$SLURM_SUBMIT_DIR"
OUT="results/v5_tune/${SLURM_JOB_ID}"
mkdir -p "$OUT"
exec > >(tee "$OUT/job-${SLURM_JOB_ID}.txt") 2>&1

module load nvidia/cuda/13.0.0
echo "job=$SLURM_JOB_ID host=$(hostname) commit=$(git rev-parse HEAD)"
git status --short --untracked-files=no
make -B build/v5_gpu_check
./build/v5_gpu_check either-ada
nvidia-smi --query-gpu=name,uuid,driver_version,memory.total --format=csv
nvcc --version | tail -n 2
VERIFY_ONLY=1 bash scripts/get_sift1m.sh

BASE_FLAGS="-O3 -std=c++17 -lineinfo"
MB2_FLAGS="$BASE_FLAGS -DV5_MIN_BLOCKS=2"

echo "=== correctness: default run-time chunk length ==="
make -B test-v5
for chunk in 4096 64; do
    echo "=== correctness: V5_CHUNK_VECTORS=$chunk ==="
    V5_CHUNK_VECTORS=$chunk ./build/test_v5
done

echo "=== correctness: -DV5_MIN_BLOCKS=2 ==="
make -B build/test_v5 NVCCFLAGS="$MB2_FLAGS"
./build/test_v5
echo "PASS: correctness under all tuning configurations"

# Timings only on full-size Ada. Exit 3 is a known model mismatch (SFF);
# any other failure is a real error.
if ./build/v5_gpu_check "NVIDIA RTX 4000 Ada Generation"; then
    echo "Full-size Ada confirmed: continuing to tuning benchmarks"
else
    gpu_status=$?
    if [[ "$gpu_status" -ne 3 ]]; then
        exit "$gpu_status"
    fi
    echo "BENCHMARKS SKIPPED: correctness passed on SFF; full-size Ada required for timings."
    exit 0
fi

echo "=== build benchmark binaries ==="
make -B build/bench_v4
make -B build/bench_v5 NVCCFLAGS="$MB2_FLAGS"
mv build/bench_v5 build/bench_v5_mb2
make -B build/bench_v5
cp build/bench_v5 build/bench_v5_mb1

BATCHES="${BATCHES:-1000 10000}"
KS="${KS:-10 100}"
REPEAT="${REPEAT:-3}"
CHUNKS="${CHUNKS:-4096 16384 65536}"
run() {  # run <binary> <label> <k> <batch> [env...]
    local binary="$1" label="$2" k="$3" batch="$4"
    shift 4
    env "$@" ./build/"$binary" --batch "$batch" --k "$k" --repeat "$REPEAT" \
        --version "$label" --csv "$OUT/benchmark.csv"
}
for k in $KS; do
    for batch in $BATCHES; do
        run bench_v4 v4-reference "$k" "$batch"
        run bench_v5_mb1 v5-auto "$k" "$batch"
        run bench_v5_mb2 v5-auto-mb2 "$k" "$batch"
        for chunk in $CHUNKS; do
            run bench_v5_mb1 "v5-chunk$chunk" "$k" "$batch" V5_CHUNK_VECTORS="$chunk"
        done
    done
done
echo "PASS: V5 tuning trial completed; results in $OUT"
