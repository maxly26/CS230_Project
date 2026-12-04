#!/bin/bash
set -e
JOB=farmshare/holdem_cpu.sbatch
MODELS="tokenmlp transformer"
PILOT="--iterations 5 --traversals 200 --train-steps 200 --batch-size 256 --eval-deals 2000 --out-dir results/diag_holdem/pilot"
FULL="--iterations 200 --traversals 300 --train-steps 1000 --batch-size 512 --eval-deals 20000 --out-dir results/diag_holdem/full"
mkdir -p logs

case "$1" in
  pilot)
    for model in $MODELS; do
      for arm in A B; do sbatch $JOB --model $model --arm $arm --seed 0 $PILOT; done
    done ;;
  gonogo)
    for model in $MODELS; do sbatch $JOB --model $model --arm A --seed 0 $FULL; done ;;
  sweep)
    for seed in 0 1 2 3 4; do
      for model in $MODELS; do
        for arm in A B; do
          if [ -f results/diag_holdem/full/holdem_${model}_arm${arm}_seed${seed}.json ]; then
            echo "$model arm $arm seed $seed: already finished, not submitted"
            continue
          fi
          sbatch $JOB --model $model --arm $arm --seed $seed $FULL
        done
      done
    done ;;
  *) echo "usage: $0 pilot|gonogo|sweep"; exit 1 ;;
esac
