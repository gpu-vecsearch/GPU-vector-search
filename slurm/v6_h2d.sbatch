#!/bin/bash
#SBATCH --job-name=v6-h2d
#SBATCH --partition=instruction
#SBATCH --gres=gpu:1
#SBATCH --exclude=euler145   # no GPU
# euler01/euler04 are not excluded: their GPUs are a mix of RTX 4000 Ada and
# RTX 4000 SFF Ada, and slurm/require_gpu.sh stops the job (nothing run) on an SFF card.
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=00:10:00
#SBATCH --output=results/%x-%j.out
#SBATCH --error=results/%x-%j.err

# Why does v6's 512 MB database upload slow down after the first search() call
# (nsys job 138459: 24 GB/s cold, 5.5 / 1.9 GB/s warm)? micro/h2d_check.cu
# repeats the same pageable copy after allocating/freeing 4 GB and 16 GB device
# buffers, with and without touching them, with a delay, and from pinned memory.
#
# Submit from the repo root: sbatch slurm/v6_h2d.sbatch
#   options: --export=ALL,SIZES=4,16,REPS=3
set -euo pipefail
: "${SLURM_JOB_ID:?Submit this script with sbatch}"
cd "$SLURM_SUBMIT_DIR"

SIZES="${SIZES:-4,16}"
REPS="${REPS:-3}"

module load nvidia/cuda
source slurm/require_gpu.sh   # stop if this is not the RTX 4000 Ada our results use

echo "job $SLURM_JOB_ID on $(hostname)"
nvidia-smi --query-gpu=name,driver_version,pcie.link.gen.current,pcie.link.width.current --format=csv || true

make h2d
./build/h2d_check --mb 512 --sizes "$SIZES" --reps "$REPS"
