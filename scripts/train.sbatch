#!/bin/bash
#SBATCH --job-name=train
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --output=logs/%x_%j.out

source /apps/local/anaconda3/conda_init.sh
conda activate "$SLAM_ENV"    
cd "$SLURM_SUBMIT_DIR"       
nvidia-smi --query-gpu=name,memory.total --format=csv
python -m src.train "$@"
