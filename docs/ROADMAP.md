# Experiment roadmap

Central question: does self-attention add decision quality or zero-shot transfer **beyond** what the
relative input representation and the multi-count training distribution provide?
Three sources to separate: (1) input representation, (2) architecture, (3) training distribution.

Conventions for every experiment below:
- 200 CFR iterations, NashConv every 5, 300 traversals per (game, seat) and 1000 SGD steps per training
  unless a budget flag says otherwise; batch 512; memories 1M.
- Primary metric: per-seed mean NashConv over iterations 151–200 (10 checkpoints), then mean ± sd and 95%
  t-CI over **5 seeds**; final checkpoint and within-run SD reported alongside (`summarize.py`).
- Learning rates frozen before the experiment (`submit_tune_lr.sh`); never chosen on the zero-shot count.
- No checkpoint selection. Seen and unseen player counts reported in separate columns.
- Costs are FarmShare CPU job-hours (8 CPUs each), from the existing runs' `wall_seconds`; zero-shot
  NashConv evaluation adds a little on top.

Status legend: **ready** = implemented, tested, script written, not launched.

## Experiment matrix

| ID | Hypothesis | Baseline | Change | Train → test | Controlled | Metric | Jobs / cost | Contribution | Status |
|---|---|---|---|---|---|---|---|---|---|
| T0 | — (tuning) | — | lr ∈ {3e-4, 1e-3, 3e-3} for flatmlp, tokenmlp, OpenSpiel MLP | Leduc 2p, 60 it, 1 seed | same protocol the transformer had | NashConv it. 41–60 | 9 / ~13 h | fair tuning budget | **ready** `submit_tune_lr.sh` |
| A1 | A conventional MLP is at least as good as the transformer on a fixed game | existing E1/E2/E6 | add seeds 3–4; OpenSpiel-exact MLP | Kuhn 2/3/4p, Leduc 2/3p, direct | inputs: same information, different format | NashConv, NashConv vs time, params, seed sd | 47 / ~100 h | RQ1 with 5 seeds and a correctly labeled OpenSpiel baseline | **ready** `submit_mlp_baselines.sh` |
| B1 | Transfer comes from the relative input, not attention | relative transformer 2+3→4 | `flatmlp`, `tokenmlp` on identical tokens | Kuhn 2+3 → 4 | tokens, budget, params (±7%), lr protocol | unseen NashConv; seen NashConv | 12 / ~45 h | **the key test of attention vs. representation** | **ready** (same script) |
| I1 | Bracketing the target count helps beyond more data | relative 2+3→4 (= matched arm) | 2+5→4, 2+3+5→4, 2+4→3 at 1,500 traversals / 3,000 SGD steps per iteration | Kuhn | total traversals and SGD steps per iteration | unseen NashConv | 15 / ~75 h | de-confounds Finding B | **ready** `submit_interpolation.sh` |
| R1 | Relation biases (actor, distance) improve transfer beyond relative inputs | relative 2+3→4 | `--relations actor` / `distance` / both | Kuhn 2+3 → 4 | everything else identical; biases start at 0 | unseen NashConv, within-run sd | 15 / ~60 h | first attention-specific inductive bias | **ready** `submit_relational.sh` |
| R2 | ...and hold at 2+4→3 and in Leduc (round relation) | relative 2+4→3; Leduc 2p transformer | same + `round` on Leduc | Kuhn 2+4→3; Leduc 2p | as R1 | NashConv | 27 / ~130 h | robustness; only if R1 is promising | **ready** (`STAGE=2`) |
| Q1 | Per-action queries fix "strong hand facing a bet" errors | [CLS] transformer | `--action-queries` on V | Kuhn 2+3→4; Leduc 2p | +4.3k params (+15%), reported | NashConv; per-decision error (analyze.py) at strength 0.75 | 10 / ~57 h | tests the action-conditioned readout | **ready** `submit_action_queries.sh` |
| Q2 | Action queries on Π too | Q1 | `--action-queries-policy` | as Q1 | as Q1 | as Q1 | 10 / ~57 h | separate Π ablation | **ready** (`STAGE=2`) |
| E-R0 | Which part of "relative" carries transfer | relative 2+3→4 | one component at a time: abs + sinusoidal positions; relative with card ids; without `1/N` | Kuhn 2+3 → 4 | all else | unseen + seen NashConv | ~15 / ~60 h | explains Finding A (audit P3) | needs ~3 small tokenizer flags |
| F1 | Attention is a better *function approximator* for advantages, separate from CFR dynamics | MLP / tokenmlp | fixed dataset of (infoset, regret target) dumped from one run; supervised training only | Kuhn 2+3 (+4 held out), Leduc 2p | identical data and steps | held-out MSE by hand strength, decision, N | cheap (~5 h) | removes CFR feedback loop | not started |
| P1 | The transformer's representations encode opponent strength, aggression, # active players | public-history features only | linear / 1-layer probes on frozen [CLS] (and per-token) states | saved networks | same probe capacity for all | probe accuracy vs. baseline features | cheap | RQ3 (correlational only) | not started |
| P2 | Counterfactual history edits change decisions sensibly | — | legal paired histories (opponent bets vs. checks, same cards) | saved networks | everything except the edited event | Δ advantages, Δ strategy, Δ attention | cheap | RQ3 (behavioral) | not started |
| S1 | Separate card and action streams help in Leduc | single-stream transformer | two streams + cross-attention | Leduc 2p, 3p | params matched | NashConv | ~20 / ~140 h | lower priority | not started |
| X1 | Auxiliary opponent-next-action loss helps | transformer | λ·L_opp head on pre-action states | Kuhn 2+3→4, Leduc 2p | separate from all ablations | NashConv | ~20 / ~90 h | optional | not started |

Confirmed facts vs. hypotheses: everything in the "Hypothesis" column is a hypothesis. The facts it
builds on are in `docs/AUDIT.md`.

## Order to run

1. `bash farmshare/submit_tune_lr.sh` (9 jobs). Pick lrs on Leduc 2p, iterations 41–60:
   `python summarize.py --match 'leduc_poker_2p_(flatmlp|tokenmlp|arch-openspiel)' --window 41 60`.
2. `LR_FLAT=… LR_TOKEN=… LR_OS=… bash farmshare/submit_mlp_baselines.sh` (A1 + B1, 59 jobs), together with
   `submit_interpolation.sh`, `submit_relational.sh` (stage 1) and `submit_action_queries.sh` (stage 1).
   B1, I1, R1 and Q1 all reuse the relative 2+3→4 baseline group, which reaches 5 seeds in step 2.
   Total first wave: ~110 jobs, ~350 job-hours.
3. Only then decide on R2, Q2 and E-R0 from the first-wave numbers.

## Decision rules (written before seeing results)

- **B1** is the pivot. If `tokenmlp` (no token-token interaction) reaches the transformer's unseen 4p
  NashConv (difference within the 95% CI of the seed-mean difference), the transfer result is about the
  representation, and RQ2's "attention" part is negative. If `tokenmlp` is clearly worse, attention (or at
  least token interaction) matters for transfer. `flatmlp` is expected to fail on 4p (slots 8–9 untrained);
  if it does not, that is a surprise worth investigating.
- **R1 / Q1**: claim an improvement only if the per-seed window means differ beyond the 95% CI with
  5 seeds, on the unseen count, and the seen counts do not get worse. Report all variants, including
  ones that do nothing.
- **I1**: "bracketing helps" needs 2+5 < 2+3 at matched budget. "More configurations help" needs
  2+3+5 < 2+5.

## Follow-ups, to re-prioritize after the first wave

1. E-R0 (decompose the relative encoding): small and directly explains the headline result.
2. A card-strength encoding that does not interpolate (e.g. rank from the top / bottom as ids, extending
   `--card-buckets`) aimed at the strength-0.75 errors (audit P5).
3. F1 fixed-dataset regression: separates approximation from CFR dynamics; cheap.
4. P1/P2 interpretability on the best B1/R1/Q1 networks, with attention rollout (Abnar & Zuidema) shown
   next to interventions, never instead of them.
5. Leduc transfer: train 2p+4p (`--no-eval 4`) → 3p with the winning architecture; if it stays unstable,
   compare against `tokenmlp` and the GRU (E4f) to tell optimization from representation failures.
