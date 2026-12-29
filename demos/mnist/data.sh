#!/bin/bash
#SBATCH --job-name=cifar
#SBATCH --gpus=t4:1
#SBATCH --time=00:10:00
#SBATCH --output=logs/%x-%j.out
#COLAB --data hf://datasets/uoft-cs/cifar10:/content/cifar10

du -sh /content/cifar10/plain_text
