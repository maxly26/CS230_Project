#!/bin/bash
JOB_SCRIPT=${1:-farmshare/train_cpu.sbatch}
COMMON="--game leduc_poker --iterations 60 --train-steps 1000 --seed 0"
mkdir -p logs
for lr in 0.0003 0.001 0.003; do
  sbatch $JOB_SCRIPT $COMMON --model flatmlp --tokens relative --lr $lr
  sbatch $JOB_SCRIPT $COMMON --model tokenmlp --tokens relative --lr $lr
  sbatch $JOB_SCRIPT $COMMON --model mlp --mlp-arch openspiel --lr $lr
done
