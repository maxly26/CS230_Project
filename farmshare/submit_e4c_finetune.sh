#!/bin/bash
JOB_SCRIPT=${1:-farmshare/train_cpu.sbatch}
COMMON="--game kuhn_poker --model transformer --lr 0.003 --iterations 200 --train-steps 1000 --tokens relative"
mkdir -p logs
for seed in 0 1 2; do
  weights="results/kuhn_poker_2p_transformer_tokensrelative_train_steps1000_lr0.003_train2-3p_seed${seed}.policy.weights.h5"
  if [ ! -f "$weights" ]; then
    echo "Not submitted for seed $seed: $weights doesn't exist yet (run A still running?)."
    continue
  fi
  sbatch $JOB_SCRIPT $COMMON --players 4 --shared --init-from "$weights" --seed $seed
done
