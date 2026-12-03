#!/bin/bash
#SBATCH --job-name=v4-distance-tuning
#SBATCH --partition=instruction
#SBATCH --gres=gpu:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --time=00:10:00
#SBATCH --output=%x-%j.out
#SBATCH --error=%x-%j.err

set -euo pipefail

module load nvidia/cuda
source ../../../slurm/require_gpu.sh

nvidia-smi --query-gpu=name,compute_cap --format=csv
make clean
make 2>&1 | grep -E "Compiling entry|registers|spill" || true
./build/bench_kernels 1024 200000 128
./build/bench_kernels 1000 1000000 128
