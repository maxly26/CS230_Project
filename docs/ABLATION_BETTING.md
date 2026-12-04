# ABLATION EXPERIMENT: betting-depth features for zero-shot transfer to longer betting

**This is an ablation, separate from the main pipeline.** All of it lives in `ablation_betting.py`,
`farmshare/submit_ablation.py`, `farmshare/ablation_cpu.sbatch` and `tests/test_ablation_betting.py`.
It imports `tokenizer.py`, `deep_cfr.py`, `models.py` and `games.py` but changes none of them, and no
main result. Outputs go to `results/ablation_betting/` and `figures/leduc_wager/9_ablation_betting.png`.

## Why

Networks trained on standard 2-player Leduc (at most 2 wagers, i.e. bets or raises, per round) and
played without retraining in Leduc long (at most 4) score about as well as networks trained on Leduc
long, and the wager columns give no detectable zero-shot benefit (`docs/NEW_RESULTS.md`,
`eval_transfer.py`). Two facts explain why the wager columns can't help:

- **In 2-player games they reduce to a "facing a bet" flag.** Every raise becomes the new reference
  bet and the opponent answers at once, so the distance is always 0.5. They don't say how many
  wagers this round already had.
- **The network learns "never raise at 2 wagers".** In standard Leduc raising is illegal there, and
  the policy network is trained on strategies that put 0 on illegal actions. In Leduc long the same
  history allows raising, but the input is identical.

## Step 0: where do zero-shot networks lose? (done, no training)

`python ablation_betting.py diagnose` (about 5 minutes on a laptop; `results/ablation_betting/diagnosis.csv`).
The 40 saved 2-player networks of `results/length` (final networks, 5 seeds each), played in Leduc long.
"Equilibrium play" = C++ CFR+, 1,000 iterations, NashConv 0.0007. Deep states = infosets with ≥ 2
wagers this round (1,656 of 2,760).

| Leduc long, mean of 5 seeds | NashConv | deep states replaced by equilibrium play | shallow states replaced | P(raise) at 2 wagers |
|---|---|---|---|---|
| Zero-shot transformer, no wager | 0.64 | 0.66 | 0.40 | 0.02 |
| Zero-shot transformer, + wager | 0.60 | 0.65 | **0.31** | 0.02 |
| Zero-shot token MLP, no wager | 0.79 | 0.84 | 0.43 | 0.01 |
| Zero-shot token MLP, + wager | 0.78 | 0.82 | 0.42 | 0.01 |
| Trained on Leduc long, transformer, + wager | 0.65 | 0.69 | 0.41 | 0.20 |
| Equilibrium | 0.0007 | | | 0.30 |

**Findings.**
1. The mechanism is real: zero-shot networks almost never raise at 2 wagers (1–2%); the equilibrium
   raises about 30% of the time (uniform average over those infosets).
2. That is not where they lose. Replacing their play in deep states with equilibrium play doesn't
   lower NashConv (it rises slightly: NashConv doesn't split across states, and the networks' early play
   is adapted to their own later play). Replacing their play in **shallow states** roughly halves it.
3. So the zero-shot problem is mostly in early, familiar-looking situations whose right play depends
   on how many raises can still follow. A per-state raise level can't express that (it is 0 at the
   start of every round in every game), which is why the `depth` arm (1/cap on [CLS]) was added.

## Design

**Encodings** (cumulative; all on top of the relative tokens + wager columns):

| Arm | Adds | Values |
|---|---|---|
| `wager` | nothing: the current method (baseline) | |
| `level` | raise level: wagers this round before the action ÷ cap; [CLS]: wagers so far ÷ cap | Leduc 0, .5, 1; cap 4: 0, .25, .5, .75, 1 (1 = can't raise) |
| `depth` | + 1 ÷ cap on [CLS] (like 1 ÷ players for table size) | cap 2: .5, cap 3: .33, cap 4: .25, cap 5: .2 |
| `pot` | + pot odds: [CLS] cost to call ÷ (pot + cost); per action: chips put in ÷ pot after | |
| `nopos` | same columns as `pot`, no position vectors | |

**Training regimes:**
- **A**: raise cap 2 only (standard Leduc), exactly like the main runs: per-seat advantage networks,
  300 traversals per (game, seat). The `wager` arm here *is* the existing `results/length` run.
- **B**: caps 2 and 4 together. One shared advantage network (DeepCFR shares whenever it trains on
  several games), 150 traversals per (game, seat): the same 600 traversals and SGD steps per iteration
  as A.

**Evaluation:** exact NashConv on caps 2, 3, 4 and 5 every 5 iterations, scored as the mean over
iterations 151–200 (the main results' window, not one final network). Zero-shot: caps 3, 4, 5 in A;
caps 3 (between the trained caps) and 5 (beyond them) in B.

**Size:** 5 encodings × 2 models (transformer, token MLP) × 2 regimes × 5 seeds = **100 runs**, about
330 CPU job-hours (transformer about 5 h, token MLP about 1.6 h each). Priority order: B transformer, B token MLP, A
transformer, A token MLP.

## Validation done before submitting

- `tests/test_ablation_betting.py` (6 tests): the `wager` tokens equal the main tokenizer's exactly;
  the level is 1.0 at [CLS] exactly when raising is illegal (every state of caps 2, 3, 4); exact
  values on a hand-built raise war; a new round resets the level; all 10 networks build.
- **Bit-identical reproduction:** with the same environment, `ablation_betting.py train --encoding
  wager --train-caps 2` and `run.py` give identical NashConv at iterations 5 and 10 (token MLP, seed 0).
  On FarmShare, `summary` checks regime A's `wager` arm against `results/length` automatically.
- Smoke runs of all 20 configurations (5 encodings × 2 models × 2 regimes, tiny budgets): every one
  trains, evaluates on 4 games and saves its files.
- `summary` and `plot` tested on synthetic data.

## Predictions, written before any result

- **A (one cap):** the new columns describe states but nothing in training separates "fraction of
  the cap" from "number of raises", and 1/cap is constant. Expect little zero-shot gain at caps 3–5;
  `depth` may even hurt there, since its value changes at test time in a direction never trained (as
  1/players did in the 2 → 3 player failure).
- **B (two caps):** `depth` and `level` are the arms with a real chance at cap 3 (interpolation).
  Cap 5 (extrapolation) is harder.
- **`nopos`:** uncertain. It removes unseen positions but may hurt seen-cap play.
- Step 0 says the reachable gain is mostly in early betting, so effects, if any, will likely be modest.

## Caveats

- The arms are cumulative, so compare neighbours (`level` vs `wager`, `depth` vs `level`, …).
- Many comparisons (5 arms × 4 caps × 2 models × 2 regimes): treat single p < 0.05 results as
  exploratory unless they hold across seeds and models.
- A and B also differ in per-seat vs shared advantage networks (forced by DeepCFR with two games).
- Pot odds use Leduc's raise sizes (2, then 4); the script refuses other games.

## How to run

```bash
./farmshare/sync.sh push                              # laptop: send the code
# on FarmShare, in ~/CS230_Project with the environment active:
python farmshare/submit_ablation.py                   # status: should say "missing 100"
python farmshare/submit_ablation.py --submit          # submits 100 runs, by priority
# afterwards, on the laptop:
./farmshare/sync.sh pull
python ablation_betting.py summary                    # table, p values, reproduction check
python ablation_betting.py plot                       # figures/leduc_wager/9_ablation_betting.png
```

## Further encoding ideas from the literature (not implemented)

Each is adapted to the two zero-shot axes here: longer betting and more players.

1. **Legal-action tokens** (DouZero, Zha et al. 2021, encodes each candidate move as an input;
   AlphaHoldem, Zhao et al. 2022, feeds legal actions to the network). One token per legal action at
   the decision, carrying the raise level and pot share it would lead to; the network scores each
   action token. In Leduc long at 2 wagers, the raise token exists and reads "raise to level 0.75",
   a kind of token seen in training. **Companion one-line change:** leave illegal actions out of the
   policy loss, so "never raise at the cap" is not trained in at all. Most direct fix for step 0's
   mechanism.
2. **Linear attention bias over betting distance** (ALiBi, Press et al. 2022, "Train Short, Test
   Long"). Each head penalizes attention by a fixed slope times the number of wagers between two
   actions; no position vectors. The existing `distance` relation is learned and clipped at 3, so it
   can't extrapolate; a linear bias can. Uses betting distance, not token distance, so a longer raise
   war is "more of the same".
3. **Randomized or per-round positions** (Ruoss et al. 2023: train with positions drawn as a random
   increasing subset of a larger range; Abacus embeddings, McLeish et al. 2024: count positions within
   a unit). Positions that restart each betting round only grow inside the longer round, and random
   training positions cover the longer indices. Needs a fixed choice at test time for deterministic
   NashConv.
4. **"Responds-to" attention edges** (syntax-guided attention, Strubell et al. 2018, where a head
   attends to each word's syntactic parent; relation-aware attention, Shaw et al. 2018). A learned
   bias from every call, raise or fold to the wager it answers, read off the wager columns. The
   relation is local, so it means the same in short and long hands.
5. **Player-entity tokens** (entity encoders in AlphaStar, Vinyals et al. 2019, and OpenAI Five,
   Berner et al. 2019; compact public-state inputs in DeepStack, Moravčík et al. 2017, and ReBeL,
   Brown et al. 2020). One token per player: me/opponent, seat fraction, still in, chips committed ÷
   pot, wagers this round ÷ cap, wagers this hand. A longer raise war changes values, not the number
   of tokens, and a new player is one more token of a known kind: it addresses both zero-shot axes.
   Extends the Kuhn-only `--player-tokens` to Leduc. It compresses the history, so it may lose some
   information about the order of actions.
6. **History translation at test time** (poker action translation: Schnizlein et al. 2009;
   pseudo-harmonic mapping, Ganzfried & Sandholm 2013). Map a history beyond anything trained to the
   nearest trained one (e.g. treat a 3rd raise as the capped state) before the network reads it. No
   training: testable on the saved networks in minutes, like step 0. Step 0 suggests the gain would
   be small, since deep states aren't where the losses are.
7. **Belief (range) tokens** (DeepStack; ReBeL). Tokens with the posterior over the opponent's card
   given the public actions under the current average strategy. The most principled for imperfect
   information, but expensive and circular inside Deep CFR: future work.
