#!/bin/bash
#SBATCH --job-name=serial_k
#SBATCH -p instruction
#SBATCH --output=logs/cpu/serial_k_%A_%a.out
#SBATCH --error=logs/cpu/serial_k_%A_%a.err
#SBATCH --cpus-per-task=1
#SBATCH --constraint=genoa
#SBATCH --time=00:10:00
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

csv="results/cpu/serial_k${k}_${SLURM_ARRAY_JOB_ID}.csv"

echo "Running v1: batch=$batch, k=$k"

./build/bench_v1 \
    --batch "$batch" \
    --k "$k" \
    --warmup "$warmup" \
    --repeat "$repeat" \
    --csv "$csv" \
    --version v1