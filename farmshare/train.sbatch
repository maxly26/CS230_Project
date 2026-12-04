#!/bin/bash
#SBATCH --job-name=deepcfr
#SBATCH --partition=gpu
#SBATCH --qos=gpu
#SBATCH --gpus=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=12:00:00
#SBATCH --output=logs/%j.out

cd "$SLURM_SUBMIT_DIR"
source ~/cs230-env/bin/activate
nvidia-smi --query-gpu=name --format=csv,noheader
python -c "import tensorflow as tf; assert tf.config.list_physical_devices('GPU'), 'TensorFlow sees no GPU'" || exit 1
python -u run.py "$@"
