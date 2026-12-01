#!/bin/bash
#SBATCH --job-name=v6-tc-calibrate
#SBATCH --partition=instruction
#SBATCH --gres=gpu:1
#SBATCH --exclude=euler145   # no GPU
# euler01 is not excluded: its GPUs are a mix of RTX 4000 Ada and RTX 4000 SFF Ada,
# and slurm/require_gpu.sh stops the job (nothing run) if it gets an SFF card.
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=00:10:00
#SBATCH --output=results/%x-%j.out
#SBATCH --error=results/%x-%j.err

# Check that Nsight Compute counts Tensor Core work the way the roofline
# assumes: 4096 FLOPs per HMMA instruction (one wmma 16x16x16 mma_sync = two
# HMMA.16816 on sm_80+). tc_check's work is known exactly, so the HMMA counts
# below must match the expected values printed by this job.
#
# Submit from the repo root: sbatch slurm/v6_tc_calibrate.sbatch
set -uo pipefail
: "${SLURM_JOB_ID:?Submit this script with sbatch}"
cd "$SLURM_SUBMIT_DIR"

module load nvidia/cuda   # ncu ships with the CUDA toolkit
source slurm/require_gpu.sh || exit 3

echo "job $SLURM_JOB_ID on $(hostname)"
nvidia-smi --query-gpu=name,compute_cap --format=csv || true
command -v ncu >/dev/null || { echo "ncu not found after 'module load nvidia/cuda'" >&2; exit 1; }
ncu --version | tail -1

make tc || exit 1

ITERS=64
echo
echo "== 1. Tensor Core counters this GPU supports (need both sm__ and smsp__ ...pipe_tensor_op_hmma)"
ncu --query-metrics 2>&1 | grep -E 'pipe_tensor_op_hmma' || echo "NONE FOUND"

echo
echo "== 2. HMMA instructions per kernel (tc_check --iters $ITERS)"
echo "Expected if 4096 FLOPs/HMMA is right:"
echo "  wmma_smoke_kernel        2  (1 warp x 1 mma_sync)"
echo "  wmma_throughput_kernel   2 x 4 chains x $ITERS iters x warps, warps = blocks x 8"
echo "                           (blocks printed by tc_check below; 384 on 48 SMs -> $((2 * 4 * ITERS * 384 * 8)))"
echo "If the counts are half of these, the constant should be 8192."
echo
# --csv /dev/null: a 64-iteration run under ncu is not a valid throughput
# measurement, so keep it out of results/micro.csv.
ncu --metrics smsp__inst_executed_pipe_tensor_op_hmma.sum,sm__inst_executed_pipe_tensor_op_hmma.sum.peak_sustained \
    ./build/tc_check --iters "$ITERS" --repeat 1 --csv /dev/null \
    || echo "ncu failed: see the .err file (counter name not supported, or counters restricted on this node)"
