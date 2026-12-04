#!/bin/bash
#SBATCH --job-name=v6-nsys
#SBATCH --partition=instruction
#SBATCH --gres=gpu:1
#SBATCH --exclude=euler145   # no GPU
# euler01/euler04 are not excluded: their GPUs are a mix of RTX 4000 Ada and
# RTX 4000 SFF Ada, and slurm/require_gpu.sh stops the job (nothing run) on an SFF card.
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=00:20:00
#SBATCH --output=results/%x-%j.out
#SBATCH --error=results/%x-%j.err

# Where does one v6 search() call spend its time? Nsight Systems traces a single
# call per batch size and prints per-kernel GPU time (WMMA distance, top-k, FP16
# conversion, norms), per-copy time (database/query upload, result download) and
# CUDA API time (cudaMalloc/cudaFree, synchronization).
#
# The .nsys-rep/.sqlite reports go to node-local temp space and are deleted:
# only the printed tables are kept, in the .out log.
#
# Submit from the repo root: sbatch slurm/v6_nsys.sbatch
#   options: --export=ALL,VERSION=v6q,BATCHES="1 1000 10000",K=10  (VERSION: v6, v6q or v6f)
#
# Warm calls: CALLS=3 traces three back-to-back search() calls instead of one
# and also prints every CUDA API call and GPU operation in time order
# (cuda_api_trace, cuda_gpu_trace), so call 1 (cold) can be compared with
# calls 2-3 (warm, what bench.sbatch measures):
#   sbatch --export=ALL,VERSION=v6q,BATCHES="1000 10000",CALLS=3 slurm/v6_nsys.sbatch
set -euo pipefail
: "${SLURM_JOB_ID:?Submit this script with sbatch}"
cd "$SLURM_SUBMIT_DIR"

VERSION="${VERSION:-v6}"
case "$VERSION" in v6|v6q|v6f) ;; *) echo "VERSION must be v6, v6q or v6f" >&2; exit 2 ;; esac
BATCHES="${BATCHES:-1 1000 10000}"
K="${K:-10}"
CALLS="${CALLS:-1}"
REPORTS=cuda_gpu_kern_sum,cuda_gpu_mem_time_sum,cuda_gpu_mem_size_sum,cuda_api_sum
if [ "$CALLS" -gt 1 ]; then
    REPORTS="$REPORTS,cuda_api_trace,cuda_gpu_trace"
fi

module load nvidia/cuda   # nsys ships with the CUDA toolkit
source slurm/require_gpu.sh   # stop if this is not the RTX 4000 Ada our results use

echo "job $SLURM_JOB_ID on $(hostname)"
nvidia-smi --query-gpu=name,compute_cap --format=csv || true
command -v nsys >/dev/null || { echo "nsys not found after 'module load nvidia/cuda'" >&2; exit 1; }
nsys --version

make "$VERSION"
VERIFY_ONLY=1 bash scripts/get_sift1m.sh

WORK="$(mktemp -d "${TMPDIR:-/tmp}/v6-nsys-$SLURM_JOB_ID-XXXX")"
trap 'rm -rf "$WORK"' EXIT

for b in $BATCHES; do
    echo
    echo "================ $VERSION batch=$b k=$K: $CALLS search() call(s) ================"
    # --warmup 0 --repeat $CALLS: exactly $CALLS search() calls in the trace, so
    # every row below belongs to them. (CUDA context creation shows up only in
    # the API tables, inside the first cudaMalloc.)
    nsys profile --trace=cuda --sample=none --cpuctxsw=none --force-overwrite=true \
        -o "$WORK/${VERSION}_b$b" \
        ./build/bench_"$VERSION" --batch "$b" --k "$K" --warmup 0 --repeat "$CALLS" --no-csv
    nsys stats --force-export=true --report "$REPORTS" \
        "$WORK/${VERSION}_b$b.nsys-rep"
done
