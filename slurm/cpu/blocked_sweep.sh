#!/bin/bash
#SBATCH --job-name=blocked_sweep
#SBATCH -p instruction
#SBATCH --output=logs/cpu/blocked_sweep_%a.out
#SBATCH --error=logs/cpu/blocked_sweep_%a.err
#SBATCH --open-mode=append
#SBATCH --cpus-per-task=1
#SBATCH --constraint=genoa
#SBATCH --time=00:06:00
#SBATCH --array=0-41

set -e

# Record hardware information
lscpu | grep "^Model name:"
lscpu -C

# Create results directory
mkdir -p results/cpu

# Benchmark parameters
batch=10000
k=10
warmup=0
repeat=1

# Block sizes
query_blocks=(1 4 8 16 32 64)
base_blocks=(32 64 128 256 512 1024 2048)

# Map array task ID to block sizes
n_base=${#base_blocks[@]}

q_idx=$((SLURM_ARRAY_TASK_ID / n_base))
b_idx=$((SLURM_ARRAY_TASK_ID % n_base))

export QUERY_BLOCK=${query_blocks[$q_idx]}
export BASE_BLOCK=${base_blocks[$b_idx]}

# Output CSV
csv="results/cpu/blocked_q${QUERY_BLOCK}_b${BASE_BLOCK}.csv"

echo "Running v1.2"
echo "QUERY_BLOCK=$QUERY_BLOCK"
echo "BASE_BLOCK=$BASE_BLOCK"
echo "batch=$batch, k=$k"

./build/bench_v1_2 \
    --batch "$batch" \
    --k "$k" \
    --warmup "$warmup" \
    --repeat "$repeat" \
    --csv "$csv" \
    --version v1.2