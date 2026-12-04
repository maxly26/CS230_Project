#!/bin/bash
JOB_SCRIPT=${1:-farmshare/train_cpu.sbatch}
COMMON="--iterations 200 --train-steps 1000"
mkdir -p logs
for seed in 0 1 2; do
  sbatch $JOB_SCRIPT $COMMON --game kuhn_poker --players 3 --model mlp --seed $seed
  sbatch $JOB_SCRIPT $COMMON --game kuhn_poker --players 3 --model transformer --lr 0.003 --seed $seed
  sbatch $JOB_SCRIPT $COMMON --game kuhn_poker --players 4 --model mlp --seed $seed
  sbatch $JOB_SCRIPT $COMMON --game leduc_poker --players 2 --shared --eval-players 3 \
    --tokens relative --model transformer --lr 0.003 --seed $seed
done
