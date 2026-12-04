#!/bin/bash
JOB_SCRIPT=${JOB_SCRIPT:-farmshare/train_cpu.sbatch}
COMMON="--iterations 200 --train-steps 1000 --model transformer --lr 0.003 --action-queries"
[ "${STAGE:-1}" = 2 ] && COMMON="$COMMON --action-queries-policy"
mkdir -p logs
for seed in 0 1 2 3 4; do
  sbatch $JOB_SCRIPT $COMMON --game kuhn_poker --tokens relative --players 2 3 --eval-players 4 --seed $seed
  sbatch $JOB_SCRIPT $COMMON --game leduc_poker --players 2 --seed $seed
done
