#!/bin/bash
JOB_SCRIPT=${1:-farmshare/train.sbatch}
mkdir -p logs
for game in kuhn_poker leduc_poker; do
  for model in mlp transformer; do
    for seed in 0 1 2; do
      sbatch $JOB_SCRIPT --game $game --model $model --iterations 200 --train-steps 1000 --seed $seed
    done
  done
done
