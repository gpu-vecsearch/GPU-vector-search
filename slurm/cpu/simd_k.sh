#!/bin/bash
#SBATCH --open-mode=append
#SBATCH --job-name=simd_k
#SBATCH -p instruction
#SBATCH --output=logs/cpu/simd_k_%a.out
#SBATCH --error=logs/cpu/simd_k_%a.err
#SBATCH --cpus-per-task=1
#SBATCH --constraint=genoa
#SBATCH --time=00:06:00
#SBATCH --array=0-4

set -e

# Record relevant hardware information
lscpu | grep "^Model name:"
lscpu -C

# Create results directory
mkdir -p results/cpu

# Benchmark parameters
batch=10000
warmup=0
repeat=1

# Select k
k_values=(10 20 40 80 100)
k=${k_values[$SLURM_ARRAY_TASK_ID]}

csv="results/cpu/simd_k${k}.csv"

echo "Running v1.1: batch=$batch, k=$k"

./build/bench_v1_1 \
    --batch "$batch" \
    --k "$k" \
    --warmup "$warmup" \
    --repeat "$repeat" \
    --csv "$csv" \
    --version v1.1