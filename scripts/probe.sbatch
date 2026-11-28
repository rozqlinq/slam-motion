#!/bin/bash
# Slurm job for order probing. Everything after script name is passed to src/probe_order.py.

#SBATCH --job-name=probe
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --output=logs/%x_%j.out

source /apps/local/anaconda3/conda_init.sh
conda activate "${SLAM_ENV:-/l/users/$USER/envs/dl-project}"
cd "$SLURM_SUBMIT_DIR"
python -m src.probe_order "$@"
