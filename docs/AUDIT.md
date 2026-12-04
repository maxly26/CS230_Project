# Repository audit (2026-11-19)

Scope: the code and the result files present in this folder on 2026-11-19 (git commit `1c87da8`,
"Snapshot of existing project"). Every number below was recomputed from the per-seed CSVs in
`results/` with `summarize.py` (full table: `docs/existing_results_summary.md`). Where something
is a hypothesis rather than a checked fact, it says so.

## 1. What the code actually does

### Tokenizer (`tokenizer.py`)
One row per token, padded to `MAX_LEN = 32` rows, stored as int8.

| Token | Always | Absolute encoding | Relative encoding (`--tokens relative`) |
|---|---|---|---|
| `[CLS]` | row 0 | `[CLS,0,0,0]` | + `1/N` (number of players) as a number column |
| `MY_CARD` | my private card only | rank id `1+rank` | value "a card"; strength `rank / top_rank` in a number column |
| `PUBLIC_CARD` | Leduc board card; starts round 2 | rank id, round | value "a card", strength, round |
| `ACTION` | every action, in order | action id, seat **offset** id `1+offset`, round | action id, me/opponent, round; `offset/N` as a number |

- Seats are **relative to the acting player in both encodings**. "Absolute" means cards and seats
  are *embedded ids*, not that seats are absolute.
- Opponents' private cards are never encoded (`tests/test_tokenizer.py::test_never_leaks_other_private_cards`,
  and the new `tests/test_models.py::test_outputs_do_not_depend_on_opponents_private_cards`, which checks
  token grids *and* model outputs for every architecture).
- Optional extras (all off by default): `--player-tokens`, `--decision-features`, `--order-free` (Kuhn only),
  `--hand-features`, `--chip-actions` (Kuhn and Leduc), `--card-buckets`. There is no separate
  betting-round token and no chip amounts unless `--chip-actions`.

### Networks (`models.py`)
| Model | Input | Size (defaults) | Notes |
|---|---|---|---|
| `mlp` | OpenSpiel `information_state_tensor` (length depends on N) | 34.8k (Kuhn 2p) – 39.6k (Leduc 3p) | 3×128 ReLU, same net for V and Π. **Not** OpenSpiel's exact MLP (that is V (128,128), Π (256,256), LayerNorm before the output; now `--mlp-arch openspiel`). **Not** Brown et al.'s card/betting network. Cannot be evaluated on a player count it was not built for. |
| `transformer` | tokens | 30.7k absolute / 29.7k relative | pre-LN, d=32, 2 layers, 4 heads, FFN 4d; learned positions (absolute) or sinusoidal (relative); **all action values are read off the `[CLS]` vector** by one zero-initialized Dense layer. |
| `gru`, `cnn`, `hybrid` (E4f) | tokens | 30.3k / 30.0k / 36.1k | same-input sequence baselines (no local results, see §3). |

### Deep CFR (`deep_cfr.py`)
- External-sampling traversals; regret targets divided by the game's payoff range; reservoir memories of
  1M; samples weighted by `t / max t` (Linear CFR weighting); MSE loss for both networks; Adam with
  `clipnorm=1`.
- Advantage networks are retrained **from scratch every iteration** (Brown et al.), unless `--warm-start`.
- The policy network Π is trained from scratch **at every evaluation** on the strategy memory, and
  NashConv is computed exactly (OpenSpiel `exploitability.nash_conv`) on Π's average strategy, with
  illegal actions masked and renormalized. This is the right policy to evaluate.
- Zero-shot evaluation runs **only Π** on the unseen player count; advantage networks are never applied to it.
- Multi-count training (`--players 2 3`): one shared network; each iteration, for p = 0..max(N)−1, every
  game with a seat p gets `--traversals` traversals, then the shared network is retrained.
- Seeds: `keras.utils.set_random_seed` (Python, NumPy, TF). Evaluation every 5 iterations; 200 iterations,
  so "iterations 151–200" is **10 checkpoints** per seed.
- Reloading a saved policy network reproduces the logged final NashConv exactly (checked for the three
  relative 2p+3p→4p seeds: 0.3998, 0.2504, 0.3266).

## 2. Reported numbers: verified

All of the reported numbers match the CSVs (mean over seeds of each seed's mean over iterations 155–200;
3 seeds each). With between-seed SD, 95% t-interval half-width, and the average within-run SD:

| Kuhn 4p (unless noted) | eval | window mean ± sd | 95% CI ± | within-run sd |
|---|---|---:|---:|---:|
| absolute, 2+3→4 | unseen | 2.474 ± 0.045 | 0.111 | 0.207 |
| relative, 2+3→4 | unseen | 0.380 ± 0.033 | 0.083 | 0.067 |
| relative + player tokens, 2+3→4 | unseen | 2.595 ± 0.623 | 1.548 | 1.972 |
| relative + decision features, 2+3→4 | unseen | 0.487 ± 0.130 | 0.323 | 0.348 |
| relative + both, 2+3→4 | unseen | 3.017 ± 0.710 | 1.765 | 2.249 |
| relative, 2+3+5→4 | unseen | 0.250 ± 0.011 | 0.028 | 0.034 |
| relative, trained on 4p | seen | 0.271 ± 0.034 | 0.084 | 0.050 |
| relative, fine-tuned from 2+3 | seen | 0.246 ± 0.018 | 0.044 | 0.049 |
| absolute, trained on 4p | seen | 0.118 ± 0.009 | 0.023 | 0.022 |
| **MLP, trained on 4p** | seen | **0.073 ± 0.002** | 0.005 | 0.019 |
| Kuhn 3p: absolute, 2+4→3 | unseen | 2.556 ± 0.508 | 1.261 | 0.581 |
| Kuhn 3p: relative, 2+4→3 | unseen | 0.199 ± 0.011 | 0.028 | 0.067 |
| Leduc 3p: relative, 2→3 | unseen | 4.865 ± 0.314 | 0.780 | 1.298 |

Random policy: Kuhn 4p 3.476, Leduc 3p 12.61.

## 3. Problems found, most important first

**P1. RQ1 is currently answered "no", and the write-up should say so.** In every same-game comparison
in `results/`, the MLP has lower NashConv than the transformer and trains ~4–18× faster (training time to 200 iterations):

| game | MLP | transformer (lr 3e-3) |
|---|---:|---:|
| Kuhn 2p | 0.035 ± 0.005 | 0.046 ± 0.003 |
| Kuhn 3p | 0.054 ± 0.008 | 0.068 ± 0.011 |
| Kuhn 4p | 0.073 ± 0.002 | 0.118 ± 0.009 (absolute, shared) / 0.271 ± 0.034 (relative, shared) |
| Leduc 2p | 0.401 ± 0.029 | 0.502 ± 0.058 |
| Leduc 3p | 0.808 ± 0.022 | 1.016 ± 0.008 |

Even the best zero-shot transformer (0.250) is 3.4× worse than an MLP trained on 4 players directly
(Welch t-test on seed means, p ≈ 0.001, n = 3 vs 3). The defensible claim today is about **transfer
without retraining**, which the standard MLP cannot do at all (its input size depends on N), not about
decision quality. That is why the same-input MLPs (`flatmlp`, `tokenmlp`) are the most important missing
baseline: without them, Finding A cannot be attributed to attention.

**P2. Finding B (interpolation) is confounded by training budget.** Per CFR iteration, traversals are
`300 × sum(players)` and the shared network is retrained `max(players)` times:

| training set | traversals / iter | SGD steps / iter | mean training time |
|---|---:|---:|---:|
| 2+3 | 1,500 | 3,000 | 3.7 h |
| 2+4 | 1,800 | 4,000 | 5.4 h |
| 2+3+5 | 3,000 | 5,000 | 7.2 h |

So 2+3+5 got 2× the traversals and 1.67× the SGD steps of 2+3, plus one more training game. The
0.380 → 0.250 difference (Welch p = 0.014, n = 3) cannot be credited to bracketing. Fixed by
`--traversal-budget/--sgd-budget` and `farmshare/submit_interpolation.sh` (2+5 vs 2+3 has the same number
of training games; 2+3+5 vs 2+5 adds one).

**P3. "Relative encoding" changes at least four things at once,** so Finding A says *that* it works, not
*which* part does: (a) card rank id → strength number, (b) seat-offset id → me/opponent + offset/N,
(c) `1/N` on `[CLS]`, (d) learned → sinusoidal positions. The absolute encoding's 4p failure is also
partly mechanical: 4-player Kuhn contains a card id (rank 4), a seat id (offset 4) and positions 7–8
(9 tokens vs. at most 7 in 3p) whose embeddings never received a gradient. A 2.47 NashConv there is the
expected result of random embeddings, not evidence about attention. Suggested ablation in ROADMAP (E-R0).

**P4. Relative encoding costs in-distribution performance.** On *seen* player counts it is worse than
absolute: Kuhn 3p after 2+3 training 0.157 (relative) vs 0.083 (absolute); 4p direct 0.271 vs 0.118.
Report seen and unseen separately (summarize.py's `eval` column does this).

**P5. Finding F, made precise.** `analyze.py` on the three relative 2+3→4 networks: nearly all of the
error is at **card strength 0.75 (the second-best card in 4p)**, mean |Δp(bet)| vs CFR 0.31–0.36,
against 0.03–0.10 at every other strength. 0.75 is a strength value never produced in training
(2p gives {0, .5, 1}; 3p {0, .33, .67, 1}). Typical errors: folding the second-best card to a bet where
CFR calls ~100% (`3bb`, `3pbbb`), and betting the best card first to act where CFR checks (`4p`: 0.88–0.95
vs 0.03). So "strong hands facing bets" is really "an interpolated card strength", which may be an
input-encoding problem more than an attention problem.

**P6. Checkpoint instability is larger than seed spread.** For relative 2+3→4, the average within-run SD
over the 10 window checkpoints (0.067) is twice the between-seed SD of the window means (0.033).
Part of it is the evaluation itself: Π is retrained from scratch at each checkpoint, so each NashConv
includes one Π-fitting draw. The window mean over 10 checkpoints is the right summary, but the 10
checkpoints are not independent trials; `summarize.py` uses seeds as the unit.

**P7. Tuning budgets were unequal.** Transformer: 3 learning rates; MLP: 2 learning rates (1 seed, 60
iterations, Leduc 2p). Relation-bias and action-query variants reuse the transformer's lr (3e-3).
`farmshare/submit_tune_lr.sh` gives the new models the transformer's protocol.

**P8. Sharing differs in one comparison.** Kuhn 4p: the transformer runs are `--shared` (one network for
all seats), the MLP has one network per seat. Not a confound for E1/E2/E6, where neither is shared.

**P9. Results that the README describes but that are not in this folder:** E4d (policy ensembles), E4e
(order-free), E4f (GRU/CNN/hybrid, hand/chip features), card buckets, training fixes, long betting, and
any "E7". Pull them (`./farmshare/sync.sh pull`) before they are cited; GRU/CNN/hybrid are the closest
existing same-input baselines.

**P10. Smaller issues.**
- Wall-clock: FarmShare nodes differ, and runs before Nov 6 include evaluation time. Transformer cost is
  dominated by per-state Python/TF call overhead during traversals, not FLOPs; report iterations as the
  primary x-axis.
- The mix of training data across games is not controlled: games contribute samples in proportion to
  seats × tree size. The new budget flags equalize totals, not the mix (recorded in each run's JSON).
- `analyze.py` crashed with `--plot 0` and rebuilt only some token options (fixed). Its per-decision tables
  remain Kuhn-specific.

**Leakage:** none found. Relation ids (new) are computed from the token grid itself, so they cannot add
information. Hidden-card targets for future probes must come from simulation logs, never from inputs.

## 4. What changed in this branch (`attention-research`)

All new behavior is behind flags; default runs produce the same file names and the same computation.

| Change | Where |
|---|---|
| `--model flatmlp`, `--model tokenmlp`: same-input MLP baselines (31.7k / 29.9k params) | `models.py` |
| `--mlp-arch openspiel`: OpenSpiel's exact Deep CFR MLP sizes | `models.py`, `deep_cfr.py` |
| `--relations actor round distance`: learned attention-score biases (+24–112 params) | `models.py` |
| `--action-queries` (V), `--action-queries-policy` (Π): per-action attention readout (34.0k params) | `models.py` |
| `--adv-holdout F`: held-out advantage MSE, logged as `adv_val_loss` | `deep_cfr.py`, `run.py` |
| `--traversal-budget`, `--sgd-budget`: matched per-iteration budgets | `run.py` |
| `--results-dir`; parameter counts and effective budgets saved in each run's JSON | `run.py` |
| `summarize.py`: per-seed window means, between/within SD, t-CIs, seen/unseen, Welch tests, per-seed curves | new |
| `tests/test_models.py`: 18 tests (shapes, masks, variable lengths and player counts, gradients, zero-bias equivalence, relation correctness against the real game history, private-card invariance, illegal actions, holdout, budgets) | new |
| `farmshare/smoke_attention.sh` (laptop, ~7 min) and five `submit_*.sh` configs | new |
| `analyze.py`: `--plot 0` fix; rebuilds any run from its JSON | fixed |

Test status: `python -m pytest tests` → 39 passed. Three deliberately introduced bugs (actor relation
ignoring seats, missing padding mask, mean pooling over padding) were each caught.
