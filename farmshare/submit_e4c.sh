#!/bin/bash
JOB_SCRIPT=${1:-farmshare/train_cpu.sbatch}
COMMON="--game kuhn_poker --model transformer --lr 0.003 --iterations 200 --train-steps 1000 --tokens relative"
mkdir -p logs
for seed in 0 1 2; do
  sbatch $JOB_SCRIPT $COMMON --players 2 3 --eval-players 4 --player-tokens --seed $seed
  sbatch $JOB_SCRIPT $COMMON --players 2 3 --eval-players 4 --decision-features --seed $seed
  sbatch $JOB_SCRIPT $COMMON --players 2 3 --eval-players 4 --player-tokens --decision-features --seed $seed
  sbatch $JOB_SCRIPT $COMMON --players 2 3 5 --eval-players 4 --seed $seed
done
