#!/bin/bash
#SBATCH --job-name=v6-sanitize
#SBATCH --partition=instruction
#SBATCH --gres=gpu:1
#SBATCH --exclude=euler145   # no GPU
# euler01/euler04 are not excluded: their GPUs are a mix of RTX 4000 Ada and
# RTX 4000 SFF Ada, and slurm/require_gpu.sh stops the job if it gets an SFF card.
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=00:45:00
#SBATCH --output=results/%x-%j.out
#SBATCH --error=results/%x-%j.err

# Run the v6 correctness test under compute-sanitizer: memcheck (out-of-bounds
# and misaligned accesses), racecheck (shared-memory races), synccheck (invalid
# __syncthreads / warp-sync use) and initcheck (reads of uninitialized device
# memory). Small cases only: the sanitizers slow kernels down by 10-100x.
#
# test_v6f covers the fused kernel (fused_topk_kernel, topk_rows on the partial
# lists, gather_kernel) for k <= 32 and the unfused fallback for the built-in
# k = 37/64/100 cases. test_v6 covers dist_wmma_kernel in the default block
# order; v6q only changes the grid order, and test_v6f's fallback runs it.
#
# Each test run also repeats the built-in cases (k = 37, 100, 64).
# Nothing is written to results/*.csv.
#
# Submit from the repo root: sbatch slurm/v6_sanitize.sbatch
set -euo pipefail
: "${SLURM_JOB_ID:?Submit this script with sbatch}"
cd "$SLURM_SUBMIT_DIR"

module load nvidia/cuda   # compute-sanitizer ships with the CUDA toolkit
source slurm/require_gpu.sh   # stop if this is not the GPU our results use

echo "job $SLURM_JOB_ID on $(hostname)"
command -v compute-sanitizer >/dev/null || { echo "compute-sanitizer not found" >&2; exit 1; }
compute-sanitizer --version | head -2
nvcc --version | tail -1

make v6 v6f   # builds build/test_v6 and build/test_v6f (and the bench binaries)

# N B d k. The fused cases: odd d (padding to 16), k > N (padding through the
# fused path), several query tiles and segments, one query with many segments,
# several database tiles per segment (20000 x 1000), and the largest fused k.
FUSED_CASES=("1000 3 7 16" "20 3 16 32" "4097 70 128 10" "20000 1 128 10" "20000 1000 128 10" "5000 130 128 32")
UNFUSED_CASES=("1000 3 7 16" "4097 70 128 10")

failed=0
run() {  # tool, binary, case
    echo "== $1: $2 $3"
    # shellcheck disable=SC2086  # the case is "N B d k", split on purpose
    if ! compute-sanitizer --tool "$1" --error-exitcode 99 "./build/$2" $3; then
        echo "FAILED: $1 $2 $3"
        failed=1
    fi
}

for tool in memcheck racecheck synccheck initcheck; do
    for c in "${FUSED_CASES[@]}"; do run "$tool" test_v6f "$c"; done
    for c in "${UNFUSED_CASES[@]}"; do run "$tool" test_v6 "$c"; done
done

if [ "$failed" = 0 ]; then
    echo "ALL SANITIZER RUNS CLEAN"
else
    echo "SOME SANITIZER RUNS FAILED (see above)"
    exit 1
fi
