#!/bin/bash
#SBATCH --job-name=v5-tiled-profile
#SBATCH --partition=instruction
#SBATCH --gres=gpu:1
#SBATCH --exclude=euler01,euler04
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH --time=00:25:00
#SBATCH --output=results/%x-%j.out
#SBATCH --error=results/%x-%j.err

# Submit with sbatch from the repo root. All compilation and execution stays
# inside the compute allocation. Profiled timings are not benchmark results.
set -euo pipefail
: "${SLURM_JOB_ID:?Submit with sbatch}"
: "${SLURM_SUBMIT_DIR:?Submit from repository root}"
cd "$SLURM_SUBMIT_DIR"
OUT="results/v5_tiled_profile/${SLURM_JOB_ID}"
mkdir -p "$OUT"
exec > >(tee "$OUT/job-${SLURM_JOB_ID}.txt") 2>&1

module load nvidia/cuda/13.0.0
echo "job=$SLURM_JOB_ID host=$(hostname) commit=$(git rev-parse HEAD)"
echo "CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-unset}"
make -B build/v5_gpu_check
# Optional SFF diagnostics never change the full-Ada benchmark requirement.
# Timing and bandwidth from different models must not be combined.
PROFILE_GPU="${PROFILE_GPU:-NVIDIA RTX 4000 Ada Generation}"
case "$PROFILE_GPU" in
    "NVIDIA RTX 4000 Ada Generation"|"NVIDIA RTX 4000 SFF Ada Generation"|either-ada) ;;
    *) echo "Unsupported PROFILE_GPU: $PROFILE_GPU" >&2; exit 1 ;;
esac
echo "Diagnostic profiling model=$PROFILE_GPU (not benchmark results)"
./build/v5_gpu_check "$PROFILE_GPU"
git status --short --untracked-files=no
nvcc --version
command -v ncu
ncu --version
VERIFY_ONLY=1 bash scripts/get_sift1m.sh
make -B build/bench_v5

BENCH=(./build/bench_v5 --batch 1000 --k 10 --warmup 0 --repeat 1 --no-csv)
# First capture every launch in this search call, rather than assuming the
# first query batch represents the whole call. Keep these counters separate
# from the archived direct-distance roofline measurements.
METRICS="gpu__time_duration.sum,dram__bytes_read.sum,dram__bytes_write.sum,sm__throughput.avg.pct_of_peak_sustained_elapsed,dram__throughput.avg.pct_of_peak_sustained_elapsed,sm__warps_active.avg.pct_of_peak_sustained_active"
echo "=== all-launch time, traffic, throughput and occupancy counters ==="
ncu --metrics "$METRICS" --csv --page raw --print-units base \
    --log-file "$OUT/kernel_counters.csv" "${BENCH[@]}"

# The full counter set is replay-heavy. Limit it to one fused tile launch;
# inspect scheduler, occupancy, shared-memory and synchronization evidence.
echo "=== full analysis of the first tiled fusion launch ==="
ncu --set full --kernel-name 'regex:v5_tiled_chunks' --launch-count 1 \
    --import-source yes -f -o "$OUT/tiled" "${BENCH[@]}"
ncu --import "$OUT/tiled.ncu-rep" --page details --csv \
    > "$OUT/tiled_details.csv"
echo "PASS: profile captured in $OUT"
