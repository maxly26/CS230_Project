#!/bin/bash
JOB_SCRIPT=${JOB_SCRIPT:-farmshare/train_cpu.sbatch}
COMMON="--iterations 200 --train-steps 1000 --model transformer --lr 0.003 --tokens relative"
mkdir -p logs
if [ "${STAGE:-1}" = 1 ]; then
  for seed in 0 1 2 3 4; do
    for rel in "actor" "distance" "actor distance"; do
      sbatch $JOB_SCRIPT $COMMON --game kuhn_poker --players 2 3 --eval-players 4 --relations $rel --seed $seed
    done
  done
else
  for seed in 0 1 2 3 4; do
    for rel in "actor" "distance" "actor distance"; do
      sbatch $JOB_SCRIPT $COMMON --game kuhn_poker --players 2 4 --eval-players 3 --relations $rel --seed $seed
    done
    for rel in "round" "round distance"; do
      sbatch $JOB_SCRIPT $COMMON --game leduc_poker --players 2 --relations $rel --seed $seed
    done
  done
  for seed in 3 4; do
    sbatch $JOB_SCRIPT $COMMON --game kuhn_poker --players 2 4 --eval-players 3 --seed $seed
  done
fi
