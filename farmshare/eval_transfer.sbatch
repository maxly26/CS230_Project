#!/bin/bash
#SBATCH --job-name=deepcfr-transfer
#SBATCH --partition=normal
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --time=0-12:00:00
#SBATCH --output=logs/%j.out

cd "$SLURM_SUBMIT_DIR"
source ~/cs230-env/bin/activate
python -u eval_transfer.py "$@"
