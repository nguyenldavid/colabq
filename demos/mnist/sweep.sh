#!/bin/bash
#SBATCH --job-name=sweep
#SBATCH --gpus=t4:1
#SBATCH --time=00:10:00
#SBATCH --array=0-2
#SBATCH --output=logs/%x-%A_%a.out

rates=(0.01 0.001 0.0001)
python train.py --lr "${rates[$SLURM_ARRAY_TASK_ID]}" --epochs 30
