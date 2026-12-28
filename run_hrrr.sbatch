#!/bin/bash
#SBATCH --job-name=hrrr
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:30:00
#SBATCH --chdir=/home/yf297/Transport
#SBATCH --output=results/slurm-%j.out

~/.conda/envs/myenv/bin/python -u examples/hrrr/fit_transport.py
