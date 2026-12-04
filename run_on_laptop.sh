#!/bin/bash
cd "$(dirname "$0")"
PY=/opt/anaconda3/envs/cs230/bin/python
LIST="$1"
AT_ONCE="${2:-3}"
mkdir -p logs/laptop

if [ ! -f "$LIST" ]; then
  echo "usage: ./run_on_laptop.sh <file with one ablation_betting.py argument line per run> [runs at once]"
  exit 1
fi

run_one() {
  name="$1"
  shift
  if ls results/ablation_betting/*"$name"* >/dev/null 2>&1; then
    echo "$(date '+%F %T') skip $name: result files already exist"
    return
  fi
  echo "$(date '+%F %T') start $name"
  TF_NUM_INTRAOP_THREADS=3 TF_NUM_INTEROP_THREADS=1 OMP_NUM_THREADS=3 \
    $PY -u ablation_betting.py "$@" > "logs/laptop/$name.log" 2>&1
  echo "$(date '+%F %T') end $name (exit code $?)"
}
export -f run_one
export PY

grep -v '^#' "$LIST" | grep -v '^$' | caffeinate -i -s xargs -P "$AT_ONCE" -L 1 bash -c 'run_one "$@"' _ \
  | tee -a logs/laptop/queue.log
