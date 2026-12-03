#!/bin/bash
#SBATCH --job-name=v5-roofline
#SBATCH --partition=instruction
#SBATCH --gres=gpu:2
#SBATCH --exclude=euler01,euler04
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=00:30:00
#SBATCH --output=results/%x-%j.out
#SBATCH --error=results/%x-%j.err

# Nsight Compute roofline profile of the current V5 kernel on full-size Ada.
# Slurm labels full-size and SFF cards identically, so this requests two GPUs,
# selects a full-size one by UUID (the other allocated card stays idle), then
# runs the team's unchanged slurm/ncu.sbatch on it. Defaults: batch 1000, k 10,
# matching the earlier V5 profiles. Outputs are copied to
# results/v5_roofline/<job>/; results/roofline.csv is restored afterwards and
# regenerated locally so the Euler checkout stays clean.
# Submit from the repository root with sbatch; never run on a login node.
set -euo pipefail
: "${SLURM_JOB_ID:?Submit with sbatch}"
: "${SLURM_SUBMIT_DIR:?Submit from repository root}"
cd "$SLURM_SUBMIT_DIR"
OUT="results/v5_roofline/${SLURM_JOB_ID}"
mkdir -p "$OUT"
exec > >(tee "$OUT/job-${SLURM_JOB_ID}.txt") 2>&1

module load nvidia/cuda/13.0.0
echo "job=$SLURM_JOB_ID host=$(hostname) commit=$(git rev-parse HEAD)"
git status --short --untracked-files=no
make -B build/v5_gpu_check build/v5_gpu_pick
REQUIRED_GPU="NVIDIA RTX 4000 Ada Generation"
if ! chosen=$(./build/v5_gpu_pick "$REQUIRED_GPU"); then
    echo "No full-size Ada among this job's GPUs; nothing was run. Resubmit."
    exit 3
fi
export CUDA_VISIBLE_DEVICES="$chosen"
echo "Selected allocated GPU $chosen"
./build/v5_gpu_check "$REQUIRED_GPU"
nvidia-smi --id="$chosen" --query-gpu=name,uuid,driver_version,memory.total --format=csv

BATCH="${BATCH:-1000}"
K="${K:-10}"
TAG="v5_b${BATCH}_k${K}"
# The CUDA check above already confirmed the model of the only visible card;
# require_gpu.sh's nvidia-smi index lookup does not understand UUID selection.
REQUIRE_GPU=any VERSION=v5 BATCH="$BATCH" K="$K" LAUNCHES="${LAUNCHES:-40}" MAKEFLAGS=-B \
    bash slurm/ncu.sbatch
cp "results/ncu/${TAG}_raw.csv" "$OUT/"
git checkout -- results/roofline.csv
echo "PASS: V5 roofline profile captured in $OUT (full report: results/ncu/${TAG}.ncu-rep)"
