#!/bin/bash
#SBATCH --job-name=hrrr-cpu
#SBATCH --partition=sds
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=01:00:00
#SBATCH --chdir=/home/yf297/Transport
#SBATCH --output=results/slurm-%j.out

# Stop at the first script that fails, so a later one never runs without what it needs.
set -e
# Use the CPUs of this job, not all 64 of the node.
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK

PYTHON=~/.conda/envs/myenv/bin/python
$PYTHON -u examples/hrrr/cases.py
$PYTHON -u examples/hrrr/fit_transport.py
$PYTHON -u examples/hrrr/transport_results.py
