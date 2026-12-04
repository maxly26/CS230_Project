#!/bin/bash
JOB_SCRIPT=${1:-farmshare/train_cpu.sbatch}
mkdir -p logs
for seed in 0 1 2; do
  for change in "--layers 1" "--layers 4" "--d-model 64" "--d-model 128" "--no-seat" \
                "--train-steps 300" "--train-steps 3000"; do
    sbatch $JOB_SCRIPT --game leduc_poker --model transformer --lr 0.003 --iterations 200 \
      --train-steps 1000 $change --seed $seed
  done
done
