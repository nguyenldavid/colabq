#!/bin/bash
#SBATCH --job-name=train
#SBATCH --gpus=t4:1
#SBATCH --time=01:00:00
#SBATCH --output=logs/%x-%j.out


nvidia-smi
python3 train.py
