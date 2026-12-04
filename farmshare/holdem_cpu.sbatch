#!/bin/bash
#SBATCH --job-name=holdem
#SBATCH --partition=normal
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=2-00:00:00
#SBATCH --output=logs/%j.out

cd "$SLURM_SUBMIT_DIR"
source ~/cs230-env/bin/activate
python -u holdem_pilot.py "$@"
