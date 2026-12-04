#!/bin/bash
JOB_SCRIPT=${1:-farmshare/train_cpu.sbatch}
COMMON="--iterations 200 --train-steps 1000"
mkdir -p logs
for game in leduc_long leduc_long3; do
  for extra in "" "--random"; do
    sbatch --job-name=baseline --partition=normal --cpus-per-task=2 --mem=8G --time=0-06:00:00 \
      --output=logs/%j.out --wrap "source ~/cs230-env/bin/activate && python -u baseline_cfr.py --game $game $extra"
  done
done
for seed in 0 1 2; do
  for game in leduc_long leduc_long3; do
    sbatch $JOB_SCRIPT $COMMON --game $game --model mlp --seed $seed
    sbatch $JOB_SCRIPT $COMMON --game $game --model transformer --lr 0.003 --seed $seed
  done
  sbatch $JOB_SCRIPT $COMMON --game leduc_long --model mlp --warm-start --adv-lr-decay --seed $seed
  sbatch $JOB_SCRIPT $COMMON --game leduc_long --model transformer --lr 0.003 --warm-start --adv-lr-decay --seed $seed
done
