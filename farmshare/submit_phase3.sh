#!/bin/bash
JOB_SCRIPT=${JOB_SCRIPT:-farmshare/train_cpu.sbatch}
COMMON="--game kuhn_poker --iterations 200 --train-steps 1000"
mkdir -p logs

submit() {
  local missing=0 paths
  if ! paths=$(python run.py "$@" --dry-run 2>/tmp/phase3_dryrun_err.$$) || [ -z "$paths" ]; then
    echo "ERROR: 'python run.py ... --dry-run' failed, so nothing was submitted. Last lines:" >&2
    tail -3 /tmp/phase3_dryrun_err.$$ >&2
    echo "Activate the environment (source ~/cs230-env/bin/activate or your usual command) and" >&2
    echo "make sure the latest code is pushed (./farmshare/sync.sh push on the laptop)." >&2
    rm -f /tmp/phase3_dryrun_err.$$
    exit 1
  fi
  rm -f /tmp/phase3_dryrun_err.$$
  for path in $paths; do
    [ -f "$path" ] || missing=1
  done
  if [ $missing = 0 ]; then
    echo "skip (results exist): $*"
    return
  fi
  if [ -n "$DRY" ]; then
    echo "would submit: $*"
    return
  fi
  local out
  out=$(sbatch $JOB_SCRIPT "$@")
  echo "$out: $*"
  echo "$(date -u +%FT%TZ) ${out##* } $*" >> logs/phase3_jobs.txt
}

for seed in 0 1 2 3 4; do
  submit $COMMON --tokens relative --model tokenmlp --lr 0.001 --players 2 4 --eval-players 3 --seed $seed
  submit $COMMON --tokens relative --model flatmlp --lr 0.003 --players 2 4 --eval-players 3 --seed $seed
  submit $COMMON --tokens relative --model transformer --lr 0.003 --players 2 4 --eval-players 3 --seed $seed
  submit $COMMON --tokens relative --model transformer --lr 0.003 --mixing uniform --players 2 3 --eval-players 4 --seed $seed
  submit $COMMON --tokens relative --model transformer --lr 0.003 --mixing uniform --players 2 4 --eval-players 3 --seed $seed
  submit $COMMON --model transformer --lr 0.003 --players 2 3 --eval-players 4 --seed $seed
  submit $COMMON --model transformer --lr 0.003 --players 2 4 --eval-players 3 --seed $seed
  submit $COMMON --tokens relative --model transformer --lr 0.0003 --mixing uniform --players 2 3 --eval-players 4 --seed $seed
  submit $COMMON --tokens relative --model transformer --lr 0.0003 --mixing uniform --players 2 4 --eval-players 3 --seed $seed
done
for lr in 0.0003 0.001 0.003; do
  submit --game leduc_poker --players 2 --iterations 60 --train-steps 1000 --model transformer \
    --mixing uniform --lr $lr --seed 0 --results-dir results/tune_mix_uniform
done
