#!/bin/bash
JOB_SCRIPT=${JOB_SCRIPT:-farmshare/train_cpu.sbatch}
: "${LR_FLAT:?set LR_FLAT from submit_tune_lr.sh}" "${LR_TOKEN:?set LR_TOKEN}" "${LR_OS:?set LR_OS}"
COMMON="--iterations 200 --train-steps 1000"
mkdir -p logs
for seed in 3 4; do
  for game in "kuhn_poker --players 2" "leduc_poker --players 2" "kuhn_poker --players 3" \
              "leduc_poker --players 3" "kuhn_poker --players 4"; do
    sbatch $JOB_SCRIPT $COMMON --game $game --model mlp --seed $seed
  done
  for game in "kuhn_poker --players 2" "leduc_poker --players 2" "kuhn_poker --players 3" \
              "leduc_poker --players 3"; do
    sbatch $JOB_SCRIPT $COMMON --game $game --model transformer --lr 0.003 --seed $seed
  done
  sbatch $JOB_SCRIPT $COMMON --game kuhn_poker --players 4 --shared --model transformer --lr 0.003 --seed $seed
  sbatch $JOB_SCRIPT $COMMON --game kuhn_poker --players 4 --shared --model transformer --lr 0.003 \
    --tokens relative --seed $seed
done
for seed in 0 1 2 3 4; do
  for game in "kuhn_poker --players 2" "leduc_poker --players 2" "kuhn_poker --players 3" \
              "leduc_poker --players 3" "kuhn_poker --players 4"; do
    sbatch $JOB_SCRIPT $COMMON --game $game --model mlp --mlp-arch openspiel --lr $LR_OS --seed $seed
  done
done
B="$COMMON --game kuhn_poker --tokens relative --players 2 3 --eval-players 4"
for seed in 3 4; do
  sbatch $JOB_SCRIPT $B --model transformer --lr 0.003 --seed $seed
done
for seed in 0 1 2 3 4; do
  sbatch $JOB_SCRIPT $B --model flatmlp --lr $LR_FLAT --seed $seed
  sbatch $JOB_SCRIPT $B --model tokenmlp --lr $LR_TOKEN --seed $seed
done
