#!/bin/bash

set -e

mkdir -p logs/cpu
mkdir -p results/cpu

for threads in 1 2 4 8 16 24 48
do
    if [ "$threads" -eq 48 ]; then
        time="00:00:20"
    else
        time="00:03:00"
    fi

    sbatch --cpus-per-task="$threads" \
           --time="$time" \
           slurm/cpu/omp_scaling.sh
done