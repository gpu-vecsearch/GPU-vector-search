#!/bin/bash
#SBATCH --job-name=v5-tune
#SBATCH --partition=instruction
#SBATCH --gres=gpu:3
#SBATCH --exclude=euler01,euler04
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH --time=00:30:00
#SBATCH --output=results/%x-%j.out
#SBATCH --error=results/%x-%j.err

# Tuning trial for the tiled V5 chunk length and register cap. Runs the
# correctness suite under several chunk lengths, then times unchanged V4 and
# V5 variants in this one allocation, on one full-size Ada chosen from the
# three GPUs the job requests (see below). Results go to results/v5_tune/<job>/ and never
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
make -B build/v5_gpu_check build/v5_gpu_pick
# Slurm labels full-size and SFF cards identically, so this job requests three
# GPUs and uses only a full-size one among them. CUDA_VISIBLE_DEVICES is set
# to that allocated card's UUID; the other allocated cards stay idle.
# If none of the three is full-size, the job stops here having run nothing.
REQUIRED_GPU="NVIDIA RTX 4000 Ada Generation"
if ! chosen=$(./build/v5_gpu_pick "$REQUIRED_GPU"); then
    echo "No full-size Ada among this job's GPUs; nothing was run. Resubmit."
    exit 3
fi
export CUDA_VISIBLE_DEVICES="$chosen"
echo "Selected allocated GPU $chosen"
./build/v5_gpu_check "$REQUIRED_GPU"
nvidia-smi --id="$chosen" --query-gpu=name,uuid,driver_version,memory.total --format=csv
nvcc --version | tail -n 2
VERIFY_ONLY=1 bash scripts/get_sift1m.sh

BASE_FLAGS="-O3 -std=c++17 -lineinfo"
MB1_FLAGS="$BASE_FLAGS -DV5_MIN_BLOCKS=1"
MB2_FLAGS="$BASE_FLAGS -DV5_MIN_BLOCKS=2"

echo "=== correctness: default run-time chunk length ==="
make -B test-v5
for chunk in 4096 64; do
    echo "=== correctness: V5_CHUNK_VECTORS=$chunk ==="
    V5_CHUNK_VECTORS=$chunk ./build/test_v5
done

echo "=== correctness: -DV5_MIN_BLOCKS=1 ==="
make -B build/test_v5 NVCCFLAGS="$MB1_FLAGS"
./build/test_v5
echo "PASS: correctness under all tuning configurations"

echo "=== build benchmark binaries ==="
make -B build/bench_v4
make -B build/bench_v5 NVCCFLAGS="$MB2_FLAGS"
mv build/bench_v5 build/bench_v5_mb2
make -B build/bench_v5 NVCCFLAGS="$MB1_FLAGS"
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
        run bench_v5_mb1 v5-auto-mb1 "$k" "$batch"
        run bench_v5_mb2 v5-auto-mb2 "$k" "$batch"
        for chunk in $CHUNKS; do
            run bench_v5_mb2 "v5-chunk$chunk" "$k" "$batch" V5_CHUNK_VECTORS="$chunk"
        done
    done
done
echo "PASS: V5 tuning trial completed; results in $OUT"
