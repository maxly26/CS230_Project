#!/bin/bash
JOB_SCRIPT=${1:-farmshare/train_cpu.sbatch}
COMMON="--game leduc_poker --iterations 200 --train-steps 1000 --warm-start --adv-lr-decay"
mkdir -p logs
for seed in 0 1 2; do
  for players in 2 3; do
    sbatch $JOB_SCRIPT $COMMON --players $players --model mlp --seed $seed
    sbatch $JOB_SCRIPT $COMMON --players $players --model transformer --lr 0.003 --seed $seed
  done
done
