#!/bin/bash
JOB_SCRIPT=${1:-farmshare/train.sbatch}
COMMON="--game leduc_poker --players 3 --iterations 200 --train-steps 1000"
mkdir -p logs
for seed in 0 1 2; do
  sbatch $JOB_SCRIPT $COMMON --model mlp --seed $seed
  sbatch $JOB_SCRIPT $COMMON --model transformer --lr 0.003 --seed $seed
done
