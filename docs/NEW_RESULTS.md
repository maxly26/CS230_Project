# New results (runs submitted 2026-11-27, analyzed 2026-11-28)

Results of the six experiment groups in `docs/NEW_EXPERIMENTS.md`: 92 training runs and 4 refit
analyses, all complete, no crashes.

**How to read the numbers.** NashConv measures how exploitable a strategy is; lower is better.
Each run is scored by its mean NashConv over iterations 151–200, and groups are compared on those
per-seed means (mean of 5 seeds unless noted; p = Welch t-test). "Seen" means the model trained on
that player count; "never seen" means zero-shot.

**Figures:** `figures/leduc_wager/` (1-8, numbered in story order; regenerate with
`python plot_leduc_wager.py`).

---

## The story in one paragraph

The relative token encoding is what lets a network play at a player count it never trained on, and
this now holds on Leduc as well as Kuhn: absolute tokens collapse (8.47 vs. 1.50). On top of that,
the new wager encoding, which marks for every action whether a bet was outstanding and how many
actions ago it was made, makes Deep CFR measurably better. It helps most where a model can't work
out the betting situation itself (the token MLP) and where histories are long. For the transformer,
the gain was first hidden by noise in fitting the final policy network; stabilizing that fit with a
5-network ensemble and a decaying learning rate gives the best Leduc numbers so far, and wager is now
clearly better on the trained player count. The wager encoding is not a universal improvement,
though: it makes the GRU worse.

---

## 1. Relative vs. absolute encoding on Leduc

**Figure:** `new_encoding_leduc.png`

| Setup | Relative | Absolute | p |
|---|---|---|---|
| Trained on 2+4, tested on 3 (never seen) | **1.50** | 8.47 | < 0.001 |
| Trained on 2+4, tested on 2 (seen) | 1.05 | 1.00 | 0.67 |
| Trained on 2 only, tested on 3 (never seen), 3 seeds | **4.87** | 6.35 | 0.02 |

**What it shows.** On a player count the model trained on, the two encodings are equivalent. On a
player count it never saw, absolute tokens fail badly and relative tokens work.

**Why it matters.** Until now the headline encoding result came from Kuhn only, a tiny game.
Leduc adds a public card and two betting rounds, so this is the test a reviewer would ask for.
The result was not guaranteed: every card rank and seat of 3-player Leduc also appears in 4-player
training, so absolute tokens see no new inputs. What changes is meaning (the best card at 3 players is
only the second best at 4), and absolute tokens can't represent that. The failure is about meaning,
not about missing embeddings.

**Also worth noting.** Relative tokens trained on 2+4 score 1.50 at 3 players, about the same as
the relative transformer trained directly on 3 (1.52, 3 seeds; one network for all seats). Transfer
*between* trained counts works; extrapolating *beyond* them (trained on 2 only) is much harder for
both encodings.

## 2. Stabilizing the policy network (`wager_fix`)

**Figure:** `new_wager_fix.png`

| Leduc transformer, trained on 2+4 | 3 players (never seen) | 2 players (seen) |
|---|---|---|
| Relative | 1.50 | 1.05 |
| Relative + wager | 1.75 | 1.02 |
| Relative, ensemble + lr decay | 1.33 | 0.95 |
| **Relative + wager, ensemble + lr decay** | **1.29** | **0.75** |
| Wager vs. no wager, with ensemble + lr decay | p = 0.12 | **p = 0.002** |

"Ensemble + lr decay" = the final policy is the average of 5 policy networks, each trained with a
learning rate that decays to 0 (`--policy-ensemble 5 --policy-lr-decay`).

**What it shows.** The fix improves both encodings (p = 0.02 and 0.03 at 3 players). With it, the
wager encoding is clearly better on 2 players, and wager + fix gives the best zero-shot Leduc number
so far (1.29). At 3 players the wager advantage over relative + fix is in the same direction but not
significant.

**Why it matters.**
- It explains the earlier puzzle. Without the fix, the wager transformer looked *worse* at 3
  players (1.75). That came from occasional bad fits of the single policy network, not from the
  encoding. Once the fit is stable, the ranking flips.
- It is a general improvement to the Deep CFR pipeline, independent of the encoding: every
  transformer result in the paper could use it.

**Caveat.** The fix changes two things at once (ensemble and lr decay); these runs can't say which
one is responsible.

## 3. The refit diagnosis, now with 5 seeds

**Figures:** `wager_300it.png`, `wager_300it_simple.png`

**What was done.** 300-iteration runs with saved checkpoints, with and without wager. At each
checkpoint the policy network was retrained from scratch on the same strategy memory (5 times), which
measures the quality of what the solver learned without the luck of one network fit.

| Refit on the same memory, iterations 150–300 | Without wager | With wager | p |
|---|---|---|---|
| 2 players, run's learning rate | 1.02 | **0.83** | 0.011 |
| 2 players, decaying learning rate | 1.01 | **0.77** | 0.002 |
| 3 players, run's learning rate | 1.56 | **1.44** | 0.024 |
| 3 players, decaying learning rate | 1.44 | **1.32** | 0.026 |

**What it shows.** With the wager encoding, the transformer builds a better strategy memory at both
player counts. The spike that made the wager runs look bad (iteration 200) is not reproduced by any
refit on the same memory: it was one bad network fit.

**Why it matters.** It is the mechanism behind result 2: the encoding improves what the solver
learns, and the fix lets the standard score show it. Going from 3 to 5 seeds makes all four
comparisons significant.

**Caveat.** The refit is an offline analysis applied identically to every checkpoint (no
selection), so it is fair, but report it as "policy refit," not as the runs' own score. The
iterations-201–300 window was examined after seeing the spike.

## 4. Wager across architectures (`wager_arch`)

**Figure:** `new_wager_architectures.png` (plain training, no ensemble)

| Model | 3 players: without → with wager | p | 2 players: without → with wager | p |
|---|---|---|---|---|
| Token MLP | 2.33 → **1.85** | < 0.001 | 1.42 → **1.07** | < 0.001 |
| Hybrid (GRU + attention) | 1.39 → 1.33 | 0.42 | 0.98 → 0.89 | 0.08 |
| Transformer | 1.50 → 1.75 | 0.17 | 1.05 → 1.02 | 0.71 |
| GRU | 1.52 → **1.90** (worse) | 0.02 | 0.77 → **1.04** (worse) | < 0.001 |

**What it shows.** The wager encoding helps the token MLP a lot, the hybrid slightly, and hurts the
GRU. Without wager, the plain GRU is actually the best model on 2 players (0.77).

**Why it matters.**
- The token MLP processes each token on its own and only averages them at the end, so it cannot
  work out which actions were calls to a bet. The wager columns give it exactly that, and it gains
  the most. This supports the paper's "representation vs. architecture" question: part of what
  attention contributes on Leduc is deriving the betting context, and stating it explicitly in the
  input recovers much of that benefit.
- The GRU result means the paper must not claim the wager encoding helps every model.

**Open question.** The GRU and hybrid use the transformer's learning rate, which was never tuned
for them; that could explain the GRU result, but it hasn't been checked.

## 5. Longer betting histories (`length`)

**Figures:** `new_length.png`, `new_length_gain.png` (2 players, trained and tested on 2)

| Game (max actions per hand) | Transformer: without → with wager | Token MLP: without → with wager |
|---|---|---|
| Leduc (8) | 0.52 → 0.51 (−3%, n.s.) | 0.60 → 0.58 (−3%, n.s.) |
| Leduc long (12) | 0.77 → **0.67** (−13%, p = 0.02) | 0.78 → **0.68** (−13%, p = 0.01) |
| Leduc long, 3 rounds (15) | 2.67 → **2.42** (−9%, p = 0.002) | 3.64 → **2.80** (−23%, p < 0.001) |

**What it shows.** On short hands the wager encoding barely matters; on longer hands it helps both
models. For the token MLP the gain keeps growing; for the transformer it peaks on the middle game.
On the longest game the token MLP without wager is far behind the transformer (3.64 vs. 2.67), and
wager closes most of that gap.

**Why it matters.** It identifies *when* the encoding (and attention) matters: as betting histories
get longer, working out "who bet, and how long ago" from the raw sequence gets harder. The
transformer can partly do this itself through attention; the token MLP cannot, so it depends on the
explicit columns. This is new evidence about when attention earns its place.

---

## What to say in the paper

**Safe claims (5 seeds, significant):**
- Relative tokens transfer to an unseen player count on Leduc; absolute tokens fail (1.50 vs. 8.47).
- Stabilizing the policy network (ensemble + lr decay) improves the Leduc transformer, and with it the
  wager encoding is better on the trained player count (0.75 vs. 0.95).
- The wager encoding improves the transformer's strategy memory at both player counts (refit
  analysis).
- The wager encoding strongly helps a model without attention (token MLP), and its benefit grows
  with hand length.

**Claims to hedge or avoid:**
- Wager is better at the unseen player count with the fix: same direction, not significant (p = 0.12).
- Which part of the fix helped (ensemble or lr decay): not tested.
- "Wager helps every architecture": false (GRU gets worse).
- Anything resting on the 3-seed groups (trained on 2 only) is weaker evidence.

## Possible follow-ups (not run)

- Ensemble alone vs. lr decay alone, to separate the two parts of the fix.
- Tune the GRU's learning rate, then repeat wager vs. no wager.
- Add the fix to the token MLP and the long-hand games.
