# Heads-up limit Hold'em: token-MLP wager-feature pilot (2026-11-29)

**Status: engineering pilot. Every score below is an engineering check from ONE training seed
per arm on a tiny budget. Nothing here is a scientific result.**

Question for the full study: trained from scratch on heads-up limit Texas Hold'em (HULHE), does
the token MLP benefit from the two wager features that helped it in Leduc?

## Commands that worked

The default `python` (Anaconda base) has no TensorFlow; use the `cs230` conda env.

```bash
PY=/opt/anaconda3/envs/cs230/bin/python        # or: conda activate cs230
$PY holdem.py                                  # game config, rule checks, showdown hand, worked-hand tokens
$PY -m pytest tests/test_holdem.py -q          # 12 tests (full suite: 85 pass)
$PY holdem_pilot.py --reference                # untrained reference agents on the same deals
$PY holdem_pilot.py --arm A --seed 0 --iterations 5 --traversals 200 --train-steps 200 --batch-size 256 --eval-deals 2000
$PY holdem_pilot.py --arm B --seed 0 --iterations 5 --traversals 200 --train-steps 200 --batch-size 256 --eval-deals 2000
```

## Files

New (no existing file was modified; the pre-existing uncommitted work is saved in
`backups/pre_holdem_working_tree_2026-11-29.patch`):

| File | What |
|---|---|
| `holdem.py` | Game loader, rule checks, Hold'em token encoder, `HoldemDeepCFR` (subclass of `deep_cfr.DeepCFR`), duplicate evaluator, worked hand |
| `holdem_pilot.py` | Pilot runner: train, save, reload, evaluate, time, record machine and memory |
| `tests/test_holdem.py` | 12 tests (rules, deal schedule, private cards, opponent-card invariance, vocabulary/length, worked-hand wager values, masking, payoff scale, duplicate evaluation, save/reload) |
| `results/diag_holdem/laptop_pilot/` | Per-arm `.json` (settings, timings, evaluation, machine), `.csv` (per iteration), `.policy.weights.h5`; `holdem_reference_agents.json`; `pilot_log.txt` |

Reused unchanged: `deep_cfr.DeepCFR` (traversals, reservoir memories, Linear-CFR-weighted
training, policy network), `models.TokenMLP`, `tokenizer.wager_fields` (the existing wager
definition), the token type constants and the `.policy.weights.h5` checkpoint format.

## Game

`pyspiel.hulh_game_string("fcpa")`:
`universal_poker(betting=limit,numPlayers=2,numRounds=4,blind=10 5,firstPlayer=2 1 1 1,numSuits=4,numRanks=13,numHoleCards=2,numBoardCards=0 3 1 1,raiseSize=10 10 20 20,maxRaises=3 4 4 4,bettingAbstraction=fcpa)`

* **OpenSpiel 2.0.2 bug:** the shipped `"fullgame"` abstraction is broken for limit betting:
  1201 distinct actions, max game length 214,748,383, and the raise listed as a second action 0
  ("Fold"). With limit betting there is one raise size, so `"fcpa"` is the complete game:
  fold 0, check/call 1, bet/raise 2.
* Verified (`holdem.check_rules`, the whole betting tree for one deal: 6,378 decisions, 10,206
  terminal sequences): 52-card deck, 2 private cards each, 4 rounds, public cards 0/3/1/1;
  player 0 = big blind (10), player 1 = small blind (5); small blind first preflop, big blind
  first after; raises 10/10/20/20 chips; caps 3 raises preflop (4 bets with the blind), 4 later;
  fold legal exactly when facing a bet. Longest hand: 23 actions.
* Deal order: player 0's two cards, player 1's two, then the board. Card id = 4·rank + suit.
* Payoffs are chips, at most ±240 (24 big blinds); regrets are divided by 480, the range.
* Exhaustive NashConv: disabled (the game has ~3·10^14 information sets).

## Encoding (both arms)

Same layout as the repo's relative encoding, so `TokenMLP(relative=True)` reads it unchanged.
12 columns: `[type, value, seat, round | rank/12, seat_fraction, 1/N, suit_c, suit_d, suit_h,
suit_s, i_am_small_blind]`. Cards: value = 1 + rank (embedded) plus the rank number and a
one-hot suit. Actions: value 17 fold / 18 check-call / 19 bet-raise, me/opponent, betting round.
Limits checked: at most 31 tokens (MAX_LEN 32), every embedded field < 32 (VOCAB_SIZE), all
numbers in 0..100 (int8). Arm B adds 2 columns (14 total). Parameters: 30,179 (A), 30,243 (B).

Sample tokenized decision: the big blind (As Kd) facing the small blind's preflop raise, arm B.
Columns are the 12 above, then `faces_wager, distance`:

```
CLS       1    0    0    0    0    0   50    0    0    0    0    0  100   50   pending: faces_wager=1 distance=0.5
MY_CARD   2   13    1    0  100    0    0    0    0    0  100    0    0    0   As
MY_CARD   2   12    1    0   92    0    0    0  100    0    0    0    0    0   Kd
ACTION    4   19    2    1    0   50    0    0    0    0    0    0    0    0   opponent bet/raise
```

## Wager features and the blinds

Arm B uses `tokenizer.wager_fields` unchanged, with action 2 (bet/raise) as the wager, exactly
as in Leduc. Worked hand (`python holdem.py`): blinds posted → small blind raises → big blind
calls → flop.

| Decision / token | faces_wager | distance |
|---|---|---|
| Small blind's first decision (pending, CLS) | 0 | 0 |
| The raise (action row) | 0 | 0 |
| Big blind facing the raise (pending, CLS) | 1 | 0.5 (d = 1) |
| The call (action row) | 1 | 0.5 (d = 1) |
| Big blind's first flop decision (pending, CLS) | 0 | 0 (new round clears it) |

**Blinds:** OpenSpiel posts the blinds automatically; they are not player actions, and the
existing definition counts only player actions. So the big blind is not treated as a wager:
the small blind's first decision reads `faces_wager = 0` although it must add 5 chips to call,
and a limp followed by the big blind's option also reads 0. In Kuhn and Leduc everyone antes,
so this never came up. If the full study should treat the big blind as the opening wager, that
is a different feature definition (a third arm), not this one.

## Pilot

Budget per arm: seed 0, 5 iterations, 200 traversals per player per iteration, 200 SGD steps ×
batch 256 per network, lr 1e-3, warmup 20, d_model 32, 2 layers, one network shared by both
seats (as in the Leduc wager runs). Evaluation: the reloaded policy (outputs identical to the
trained one, max difference 0) vs three fixed opponents on the same 2,000 deals, each deal played
from both seats (4,000 hands per opponent), with seeded random streams shared by both arms.
SE = standard error over deals (evaluation noise only, NOT training-seed variance).

bb/100 (engineering checks):

| Agent | vs random | vs always call | vs always raise |
|---|---|---|---|
| Arm A (pilot, seed 0) | +71.9 ± 5.7 | +1.1 ± 3.4 | −22.8 ± 11.6 |
| Arm B (pilot, seed 0) | +202.1 ± 7.2 | +4.0 ± 3.0 | −27.1 ± 11.7 |
| Uniform random agent (reference) | +3.1 ± 5.0 | −8.0 ± 3.4 | −298.4 ± 7.9 |
| Always-call agent (reference) | +7.4 ± 3.4 | 0.0 | 0.0 |

Reading: both arms learned something (they beat a random player and lose far less to an
always-raiser than random play does), but neither has learned value betting yet (≈ 0 against a
calling station). The A/B gap against the random opponent comes from one seed per arm after 5
iterations and likely reflects how aggressively each net happened to play; it is not evidence
about the wager features.

## Timings (Apple M1 Pro, 10 cores, 16 GB, macOS 26.0, Python 3.12.15, TF 2.21.0 CPU, OpenSpiel 2.0.2)

| | Arm A | Arm B |
|---|---|---|
| Traversal | 100 s (491,129 nodes) | 136 s (666,370 nodes) |
| Cost per tree node | 204 µs | 204 µs |
| Nodes per traversal, by iteration | 171, 333, 322, 194, 208 | 140, 575, 340, 193, 418 |
| Advantage training (10 × 200 steps × 256) | 41 s | 40 s |
| Policy training | 4.5 s | 4.1 s |
| Evaluation (12,000 hands) | 2.0 s | 2.7 s |
| Peak memory (`/usr/bin/time -l` max RSS) | 1.10 GB | 1.01 GB |

Separately measured: one advantage training at the Leduc size (1000 steps × batch 512) takes
27.0 s (27 ms per step).

## Proposed budget for a reportable comparison

Leduc-matched (recommended): 5 independent training seeds per arm (10 runs), 200 iterations,
300 traversals per player per iteration, 1000 × 512 SGD steps per network, memory 1M,
evaluation on 20,000 fixed duplicate deals per opponent (SE per run ≈ 1–4 bb/100).

| | per iteration | per run (200 it.) | 10 runs |
|---|---|---|---|
| Traversal (600 traversals × 140–575 nodes × 204 µs) | 17–70 s (≈ 37 s typical) | | |
| Advantage training (2 × 27 s) | 54 s | | |
| Total | 71–124 s (≈ 91 s) | 3.9–6.9 h (≈ 5 h) + ~10 min evaluation | 40–70 run-hours |

* This laptop, 3 runs at a time (memory-bound): about 1–1.5 days of continuous wall-clock.
* A cluster with 10 parallel CPU jobs: one run's time plus queueing, if the cores are about as
  fast as the M1's (FarmShare's may be slower).
* Reduced tier if time is short: 100 iterations, 200 traversals per player, 500 × 512 steps,
  about 1.4–2.1 h per run, 14–21 run-hours, about 6–9 h wall-clock on this laptop.

Assumptions: nodes per traversal stay within the pilot's range (they depend on how aggressive the
learned policies are; longer hands could push them above 575); 204 µs per node and 27 ms per SGD
step hold without CPU contention (~20% slower assumed with 3 concurrent runs); cost scales
linearly with iterations; memories are capped at 1M samples each, ~1 KB per sample, so ≈ 3 GB per
run at full size (extrapolated from the pilot's ~1 GB at ~340k samples).

## Running it on FarmShare

```bash
./farmshare/sync.sh push                  # laptop: code only (results/, logs/, backups/ excluded)
ssh farmshare && cd ~/CS230_Project
bash farmshare/submit_holdem.sh check     # versions, game rules, 12 tests; FarmShare's OpenSpiel may differ
bash farmshare/submit_holdem.sh pilot     # 2 short jobs; compare their timing lines with the laptop's
bash farmshare/submit_holdem.sh gonogo    # 1 full-budget run (arm A, seed 0)
bash farmshare/submit_holdem.sh sweep     # after the go/no-go run: the other 9 runs
./farmshare/sync.sh pull                  # laptop: brings back results/diag_holdem/ and logs/
```

Jobs use `farmshare/holdem_cpu.sbatch` (normal partition, 4 CPUs, 8 GB, 2-day limit). Output
goes to `results/diag_holdem/{pilot,full}/`, which `sync.sh pull` copies back and
`research_analysis/build.py` skips (it would crash on Hold'em file names). A run writes its
results only when it finishes; progress is in `logs/<job id>.out`.

Before the full sweep:
1. **Fix the primary metric in advance.** Fixed-opponent bb/100 rewards exploiting simple bots,
   not closeness to equilibrium. A head-to-head duplicate match of arm B vs arm A (every B seed
   vs every A seed) answers the question more directly; it needs a small addition to the
   evaluator (a policy network as the opponent). Local best response would approximate
   exploitability but is much more expensive.
2. **Use a go/no-go check:** after the first full-budget run, its policy should clearly beat the
   always-call opponent. If not, the budget is too small for any feature comparison to mean much.
3. **Decide whether the big blind counts as a wager** (see above) before running.

## Four-arm pilot (2026-11-30): token MLP and transformer, each ± wager features

**Feasibility checks only: one training seed per arm, 5 iterations.** Same seed (0), budget
(5 iterations, 200 traversals per player, 200 × 256 SGD steps), token grid (`holdem.encode`,
byte-identical for both models, tested), fixed opponents, 2,000 duplicate deals and seat swaps.
Learning rate per model as in the Leduc wager runs (token MLP 1e-3, transformer 3e-3), the same
for both encodings of a model. Results: `results/diag_holdem/laptop_pilot/four_arms/`.

| Arm | Params | µs / node | Traversal | Adv. training | Policy | Eval | Peak RSS |
|---|---|---|---|---|---|---|---|
| Token MLP, common | 30,179 | 223 | 110 s | 47 s | 5.5 s | 3.0 s | 0.97 GB |
| Token MLP, + wager | 30,243 | 241 | 161 s | 49 s | 5.0 s | 3.1 s | 0.96 GB |
| Transformer, common | 29,923 | 289 | 129 s | 98 s | 10.1 s | 3.1 s | 1.12 GB |
| Transformer, + wager | 29,987 | 302 | 232 s | 98 s | 8.8 s | 3.1 s | 1.31 GB |

Full-size advantage training (1000 × 512): token MLP 22.8 s, transformer 59.0 s.
Nodes per traversal, iterations 2–5, all arms: 79–701 (mean ≈ 320).

bb/100 vs fixed opponents (feasibility checks; ± = deal noise only):

| Arm | vs random | vs always call | vs always raise |
|---|---|---|---|
| Token MLP, common | +72 ± 6 | +1 ± 3 | −23 ± 12 |
| Token MLP, + wager | +202 ± 7 | +4 ± 3 | −27 ± 12 |
| Transformer, common | +87 ± 6 | −0 ± 4 | −50 ± 10 |
| Transformer, + wager | +166 ± 7 | +7 ± 3 | −45 ± 12 |

## Cost of the multi-seed four-arm comparison

Full budget per run: 200 iterations × (600 traversals + 2 advantage trainings of 1000 × 512).

| Per run (M1 Pro, one process) | Token MLP | Transformer |
|---|---|---|
| Traversal per iteration (600 × ~320 nodes) | ≈ 45 s (11–97) | ≈ 57 s (14–124) |
| Training per iteration | ≈ 46 s | ≈ 118 s |
| 200 iterations | ≈ 5 h (3.2–8.4) | ≈ 10 h (7.3–13.4) |

One seed of all four arms ≈ 30 run-hours (21–44).

| Seeds per arm | Runs | Run-hours | Laptop, 3 at a time | Cluster, all parallel | Smallest wager effect detectable (80% power) |
|---|---|---|---|---|---|
| 3 | 12 | ≈ 90 (63–131) | ≈ 1.5 days | ≈ one transformer run | ≈ 3.0 seed SDs per model |
| 5 | 20 | ≈ 150 (105–220) | ≈ 2.5 days | ≈ one transformer run | ≈ 2.0 SDs (difference between models ≈ 2.8) |
| 10 | 40 | ≈ 300 (210–440) | ≈ 5 days | ≈ one transformer run | ≈ 1.3 SDs (≈ 1.9) |

Assumptions: nodes per traversal stay within 79–701; per-node and per-step costs as measured on
the M1 Pro with no other load (~20% slower assumed with 3 concurrent runs; FarmShare's speed is
unknown until its pilot jobs finish); ~3–3.5 GB per run at full size; seed-to-seed SD is unknown
(in Leduc the token MLP's wager effect was ~3.5–5 SDs, which 5 seeds would detect easily).

## Head-to-head: arm B vs arm A (the primary Hold'em metric, added 2026-12-01)

The full sweep (5 seeds × token MLP / transformer × arm A / B, 200 iterations) ran on AWS; its
files land in `results/diag_holdem/full/` after `./aws/launch.sh pull`. `holdem_head_to_head.py`
(laptop, cs230 env) loads every finished run's policy network and has every arm B agent play
every arm A agent of the same model: 5 × 5 = 25 matches per model.

* **Match:** 20,000 deals (seed 12345, the same deals as the runs' own evaluation), each played
  twice with the seats swapped, so both agents get exactly the same cards. Each agent samples
  its actions from its average policy (illegal actions removed), as in the built-in evaluation.
* **Score:** big blinds per 100 hands (bb/100) won by the B agent from the A agent; +10 bb/100 =
  0.1 big blind per hand. Above 0 means the wager features make a stronger player.
* **Error bar across training seeds:** sqrt(var(B-seed means)/n_B + var(A-seed means)/n_A), where
  a B-seed mean is that B agent's average over all A agents (and the other way round). It counts
  both which B seeds and which A seeds happened to be trained, and is slightly conservative.
  t-test with df = min(n_B, n_A) − 1 = 4. With both models, Holm-correct the two p values. The
  ± printed next to each single match is deal noise only.
* **Also printed:** each agent's own end-of-training results against the fixed bots (the go/no-go
  check: it should clearly beat always call), how many of the 25 matches B won, and each seed's
  average.
* **Output:** `results/diag_holdem/head_to_head/head_to_head_<model>_<n_B>Bx<n_A>A_<deals>deals.json`
  and `.csv` (one row per match). An existing output file is never overwritten.
* **Run time (M1 Pro):** about 13 s (token MLP) to 16 s (transformer) per match with the pilot
  agents, so roughly 6–10 minutes per model.

```bash
./aws/launch.sh pull
/opt/anaconda3/envs/cs230/bin/python holdem_head_to_head.py --models tokenmlp
/opt/anaconda3/envs/cs230/bin/python holdem_head_to_head.py --models transformer
```

Checks (2026-12-01, on the four 5-iteration pilot agents in `results/diag_holdem/laptop_pilot/four_arms/`):
re-running each agent's built-in evaluation through the new loader reproduces its saved numbers
exactly, also for an agent trained with the AWS copy of the code; self-play scores exactly 0;
swapping the two agents flips the sign exactly; against always call the new match code
reproduces the built-in evaluator deal for deal; against random, 12 random-number seeds agree
with the built-in evaluator (difference +2.1 ± 2.9 bb/100). Pilot head-to-head (one seed, 5
iterations, a feasibility check, not a result): token MLP B vs A +0.7 ± 2.8 bb/100, transformer
+19.0 ± 2.0.
