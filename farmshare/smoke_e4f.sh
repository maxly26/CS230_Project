#!/bin/bash
PROJECT="$(cd "$(dirname "$0")/.." && pwd)"
TMP=$(mktemp -d)
cd "$TMP" || exit 1
TINY="--tokens relative --iterations 2 --eval-every 1 --traversals 5 --train-steps 3"
FAILED=0
check() {
  echo "== $*"
  if python "$PROJECT/run.py" $TINY "$@" > log.txt 2>&1; then
    grep -E "parameters|^iter" log.txt | tail -2
  else
    tail -5 log.txt; FAILED=1
  fi
}
LEDUC="--game leduc_poker --players 2 4 --no-eval 4 --eval-players 3"
check $LEDUC --model transformer --hand-features --chip-actions
for model in gru cnn hybrid; do check $LEDUC --model $model; done
check --game kuhn_poker --players 2 3 --eval-players 4 --model transformer --chip-actions
for model in gru cnn hybrid; do check --game kuhn_poker --players 4 --shared --model $model; done
rm -rf "$TMP"
[ $FAILED = 0 ] && echo "ALL OK" || echo "SOMETHING FAILED (see above)"
