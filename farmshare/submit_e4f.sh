#!/bin/bash
JOB_SCRIPT=${1:-farmshare/train_cpu.sbatch}
COMMON="--tokens relative --lr 0.003 --iterations 200 --train-steps 1000"
LEDUC="--game leduc_poker --players 2 4 --no-eval 4 --eval-players 3 --eval-every 10 $COMMON"
KUHN="--game kuhn_poker --players 2 3 --eval-players 4 $COMMON"
KUHN4="--game kuhn_poker --players 4 --shared $COMMON"
mkdir -p logs
for seed in 0 1 2; do
  sbatch $JOB_SCRIPT $LEDUC --model transformer --seed $seed
  sbatch $JOB_SCRIPT $LEDUC --model transformer --hand-features --seed $seed
  sbatch $JOB_SCRIPT $LEDUC --model transformer --chip-actions --seed $seed
  sbatch $JOB_SCRIPT $LEDUC --model transformer --hand-features --chip-actions --seed $seed
  for model in gru cnn hybrid; do
    sbatch $JOB_SCRIPT $LEDUC --model $model --seed $seed
  done
  sbatch $JOB_SCRIPT --game leduc_poker --players 3 --shared $COMMON --model transformer --seed $seed
  sbatch --time=1-02:00:00 $JOB_SCRIPT $KUHN --model transformer --chip-actions --seed $seed
  for model in gru cnn hybrid; do
    sbatch $JOB_SCRIPT $KUHN --model $model --seed $seed
    sbatch $JOB_SCRIPT $KUHN4 --model $model --seed $seed
  done
done
