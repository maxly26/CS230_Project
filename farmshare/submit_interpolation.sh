#!/bin/bash
JOB_SCRIPT=${JOB_SCRIPT:-farmshare/train_cpu.sbatch}
COMMON="--game kuhn_poker --model transformer --lr 0.003 --tokens relative --iterations 200 --train-steps 1000 --traversal-budget 1500 --sgd-budget 3000"
mkdir -p logs
for seed in 0 1 2 3 4; do
  sbatch $JOB_SCRIPT $COMMON --players 2 5 --eval-players 4 --seed $seed
  sbatch $JOB_SCRIPT $COMMON --players 2 3 5 --eval-players 4 --seed $seed
  sbatch $JOB_SCRIPT $COMMON --players 2 4 --eval-players 3 --seed $seed
done
