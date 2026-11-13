#!/bin/bash
#SBATCH --job-name=extract-frames
#SBATCH --time=04:00:00
#SBATCH --cpus-per-task=16
#SBATCH --mem=32G
#SBATCH --output=logs/%x_%j.out
source /apps/local/anaconda3/conda_init.sh
conda activate /l/users/rozalina.alkeyeva/envs/dl-project
cd /l/users/rozalina.alkeyeva/slam-motion
python -m src.data.extract_frames --clips_root /l/users/rozalina.alkeyeva/slam_data/clips --out_root /l/users/rozalina.alkeyeva/slam_data/frames --workers 16
