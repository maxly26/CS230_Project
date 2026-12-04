#!/bin/bash
set -e
OUT=${1:-/tmp/deepcfr_smoke}
mkdir -p "$OUT"
TINY="--iterations 2 --eval-every 1 --traversals 10 --train-steps 5 --batch-size 32 --results-dir $OUT"
KUHN="--game kuhn_poker --tokens relative --players 2 3 --eval-players 4"
python run.py $KUHN $TINY --model flatmlp
python run.py $KUHN $TINY --model tokenmlp
python run.py $KUHN $TINY --model transformer --relations actor
python run.py $KUHN $TINY --model transformer --relations actor round distance
python run.py $KUHN $TINY --model transformer --action-queries
python run.py $KUHN $TINY --model transformer --action-queries --action-queries-policy
python run.py $KUHN $TINY --model transformer --adv-holdout 0.1
python run.py --game kuhn_poker --tokens relative --players 2 5 --eval-players 4 $TINY \
  --model transformer --traversal-budget 70 --sgd-budget 10
python run.py --game leduc_poker $TINY --model tokenmlp --tokens relative
python run.py --game leduc_poker $TINY --model transformer --tokens relative --relations round distance --action-queries
python run.py --game leduc_poker $TINY --model mlp --adv-holdout 0.1
python summarize.py --root "$OUT" --window 1 2
python analyze.py "$(ls "$OUT"/kuhn_poker_2p_transformer_*_rel-actor_train2-3p_seed0.policy.weights.h5)" \
  --players 4 --cfr-iterations 20 --plot 2
echo "Smoke test passed."
