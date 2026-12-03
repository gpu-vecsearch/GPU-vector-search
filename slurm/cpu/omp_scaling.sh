#!/bin/bash
#SBATCH --job-name=omp_scaling
#SBATCH -p instruction
#SBATCH --output=logs/cpu/omp_%j.out
#SBATCH --error=logs/cpu/omp_%j.err
#SBATCH --cpus-per-task=1
#SBATCH --constraint=genoa
#SBATCH --time=00:02:30

set -e

# CPU information
lscpu | grep "^Model name:"
lscpu -C

mkdir -p results/cpu

# Benchmark parameters
batch=10000
k=10
warmup=0
repeat=1

# Cache-blocking parameters
export QUERY_BLOCK=32
export BASE_BLOCK=32

# OpenMP threads
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
export OMP_DYNAMIC=FALSE

# Output file
csv="results/cpu/omp_t${OMP_NUM_THREADS}.csv"

echo "Running v2"
echo "OMP_NUM_THREADS=$OMP_NUM_THREADS"
echo "QUERY_BLOCK=$QUERY_BLOCK"
echo "BASE_BLOCK=$BASE_BLOCK"
echo "batch=$batch, k=$k"

./build/bench_v2 \
    --batch "$batch" \
    --k "$k" \
    --warmup "$warmup" \
    --repeat "$repeat" \
    --csv "$csv" \
    --version v2