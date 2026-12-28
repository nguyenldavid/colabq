#!/bin/bash
#SBATCH --job-name=mnist
#SBATCH --gpus=t4:1
#SBATCH --time=00:10:00
#SBATCH --output=logs/%x-%j.out

python train.py
