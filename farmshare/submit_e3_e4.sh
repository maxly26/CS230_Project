#!/bin/bash
JOB_SCRIPT=${1:-farmshare/train.sbatch}
COMMON="--model transformer --lr 0.003 --iterations 200 --train-steps 1000"
mkdir -p logs
for seed in 0 1 2; do
  sbatch $JOB_SCRIPT $COMMON --game leduc_poker --players 2 3 --seed $seed
  sbatch $JOB_SCRIPT $COMMON --game leduc_poker --players 2 --shared --seed $seed
  sbatch $JOB_SCRIPT $COMMON --game leduc_poker --players 3 --shared --seed $seed
  sbatch $JOB_SCRIPT $COMMON --game kuhn_poker --players 2 3 --eval-players 4 --seed $seed
  sbatch $JOB_SCRIPT $COMMON --game kuhn_poker --players 4 --shared --seed $seed
done
