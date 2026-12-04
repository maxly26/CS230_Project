# Bettor-link ablation: can attention use an explicit link to the bettor's earlier behavior?

Prepared 2026-11-29, not yet run on FarmShare. Lower NashConv is better.

## TL;DR

- Two new optional attention relations, built on the wager-relative transformer: **wager source**
  (who set the price I'm facing) and **bettor history** (what that bettor did just before they
  wagered). Plus a **control** relation with the same parameters that points somewhere else.
- **The game audit says the heads-up games are close to trivial for the second link.** In
  2-player Leduc (standard and long), the wager source is *always* the immediately preceding
  action, and the bettor-history target is "two actions before the wager" in 71–84% of
  decisions. The heads-up control is always the decision-maker's own action, one step closer
  than the target. So in 2-player games, B − A and C − B mostly test "a pointer to a fixed
  offset", which sinusoidal positions already allow.
- **3-player Leduc is the most informative game:** the source is non-adjacent in 48% of decisions,
  "two back" recovers the target in only 16%, target distances spread over 1–6, and the control
  is a third player's action in 53%. Recommended as the primary comparison
  (group `bettor_links_3p`); the 2-player groups are kept because they were requested and
  arm A already exists for them.

## Arms (identical in everything else)

| arm | run.py flags on top of the wager-relative transformer | extra parameters |
|---|---|---:|
| A | (none): the existing wager-relative transformer | 0 |
| B | `--relations wagersource` | 16 |
| C | `--relations wagersource bettorhistory` | 32 |
| D | `--relations wagersource bettorcontrol` | 32 |

Extra parameters = layers (2) × buckets (2) × heads (4) × relation kinds; every new bias starts at
zero. Comparisons: **C − B (primary)**, B − A, C − D, each game separately, per-seed mean NashConv
over iterations 151–200, Welch t-test, Holm within each game's three comparisons.

## Definitions (code: `wager_links.py` reference, `models.wager_link_ids` in TensorFlow)

Every decision is a query: each historical action token (state immediately **before** that action,
its actor as decision-maker) and the pending decision on [CLS]. Public actions only.

- **Wager source**: if the decision-maker faces an outstanding wager, the bet/raise that set the
  price: the latest wager of the current round. A call never becomes the source; a raise replaces
  it; a new betting round clears it. This is exactly the tokenizer's reference wager, so the model
  reads it straight from the wager columns: source = (action number of the query) − d, with d
  decoded from the stored `d/(d+1)` code (codes are distinct up to d = 10; d ≤ players − 1 here).
- **Bettor history**: that bettor's most recent action strictly before the source, possibly in an
  earlier round. Every action token is voluntary (antes are not actions; cards are not actions).
  Empty if there is no source or the bettor had not acted yet.
- **Control** (arm D), defined exactly when the bettor-history target exists. Candidates: actions
  before the query that are not the target or the source, by a player other than the bettor.
  Tier 1: in the target's round; tier 2: any round. Within a tier: closest to the target's
  position (smallest |index − target index|, so the distance to the query is as close as possible
  to the target's). **Tie-break**: one candidate on each side of the target → the later one
  (closer to the query). Deterministic: a function of the public action sequence only; no cards,
  targets, outcomes or later actions. The TensorFlow version uses a lexicographic integer cost,
  so the choice is unique and the same on every machine.
- **Distance** = public player actions strictly between the linked action and the query.

Implementation: `RelationalAttention` adds `bias[kind][bucket(i, j), head]` to the score of query
`i` → key `j` (scores are indexed `[batch, head, query, key]`; the [CLS] query is row 0, so
`ids[b, 0, j] = 1` makes [CLS] attend to key `j`). Bucket 1 = "this key is the link", 0 = anything
else. Padding is never a query or key and is masked as before. The relations are part of the
transformer, so `DeepCFR.new_net` builds them into both the advantage and the average-policy
networks. Tokens, wager columns, legal-action masks and Deep CFR targets are unchanged
(`tests/test_bettor_links.py::test_tokens_are_identical_with_and_without_the_relations`).

Example (3-player regression test): A checks → B bets → C calls → A raises → B to act. At B's
pending decision: source = A's raise, bettor history = A's check. At A's raise token: source = B's
bet. Control at B's decision = B's own bet (nearest non-bettor action to A's check, in its round).

## Audit (before training): `python audit_bettor_links.py`

Output: `results/bettor_links/audit.csv`. One row per **public decision history** (betting
sequence with round boundaries, at a decision; card identities never change which links exist, so
each history is counted once regardless of deals). "Linked" = a bettor-history target exists.
`w_` columns weight each history by how often uniform-random play reaches it.

| | Leduc 2p | Leduc long 2p | Leduc long3 2p | **Leduc 3p** | Leduc long 3p |
|---|---:|---:|---:|---:|---:|
| rounds / max raises per round | 2 / 2 | 2 / 4 | 3 / 3 | 2 / 2 | 2 / 4 |
| unique decision histories | 36 | 100 | 456 | 489 | 9,267 |
| facing a wager | 66.7% | 80.0% | 75.0% | 84.7% | 95.8% |
| source = the immediately preceding action | **100%** | **100%** | **100%** | 52.2% | 52.4% |
| bettor-history link exists | 58.3% | 77.0% | 74.3% | 80.8% | 95.6% |
| target distance (actions between): counts | 1:2 2:15 3:4 | 1:4 2:65 3:8 | 1:24 2:267 3:48 | 1:10 2:51 3:124 4:150 5:42 6:18 | 1:59 2:933 3:3500 4:3991 5:255 6:120 |
| mean target distance | 2.10 | 2.05 | 2.07 | 3.55 | 3.43 |
| target ≥ 3 actions away | 19.0% | 10.4% | 14.2% | 84.6% | 88.8% |
| link crosses a round boundary | 71.4% | 35.1% | 49.6% | 64.1% | 15.6% |
| **target = two actions before the source** | **71.4%** | **84.4%** | **78.8%** | 15.9% | 11.2% |
| share at the single most common distance | 71.4% | 84.4% | 78.8% | 38.0% | 45.1% |
| control exists (of linked) | 100% | 100% | 100% | 100% | 100% |
| control in the target's round | 100% | 100% | 100% | 100% | 100% |
| control distance = target distance | 0% | 0% | 0% | 0% | 0% |
| mean control − target distance | −0.24 | −0.63 | −0.48 | −0.58 | −0.90 |
| control is the decision-maker's own action | **100%** | **100%** | **100%** | 46.6% | 46.3% |
| random-play weighted: link exists | 17.4% | 20.9% | 24.3% | 21.5% | 28.1% |
| random-play weighted: two back | 78.4% | 83.8% | 82.0% | 13.5% | 12.9% |

Rows are fractions of all decision histories, except link rows (of linked histories) and control
rows (of histories with a control).

**Reading it.**

1. **Heads-up turn order makes the wager source trivial.** After a wager the only other player must
   answer at once, so the source is always the previous action (0 actions between). The existing
   wager columns already say "facing a wager, d = 1", and positions already say which token is
   previous. Expect B ≈ A in 2-player games.
2. **The bettor-history link is mostly a fixed offset in heads-up.** "Two before the source"
   recovers it in 71–84% of histories (78–84% weighted by random play). The rest are round-boundary
   cases (e.g. round 1 ends with my call, I open round 2, the opponent bets: their round-1 bet is 3
   back). The long heads-up game adds *less* variation than standard Leduc, not more: more raises
   per round means more back-and-forth within a round, which is exactly the two-back pattern.
3. **3-player Leduc is where the links carry information that position does not.** Half of the
   sources are not adjacent; the target is spread over distances 1–6 with no dominant offset; it is
   ≥ 3 actions away in 85% of linked histories and crosses a round in 64%.

**Control limitations (flag before reading C − D).** Coverage is complete (a control always
exists, always in the target's round), but:
- No control can match the target's distance exactly (two actions never share a position), so
  every control is exactly one action away from the target. The tie-break toward the query makes
  the controls slightly *closer* on average (−0.24 to −0.90 actions).
- **In heads-up, the control is always the decision-maker's own action**, usually the one the
  bettor responded to (i.e. the action just before the source). That is not "unrelated": it is
  the decision-maker's own history at a fixed offset. So in 2-player games, C − D compares two
  fixed-offset pointers (n−3 vs n−2, in the common case), not "bettor's behavior vs. noise".
  In 3-player Leduc the control is a third player's action 53% of the time, which makes C − D far
  more interpretable there.

## Smoke test and timing (laptop, 2026-11-29)

Tests: `python -m pytest tests` → 115 passed (24 new in `tests/test_bettor_links.py`), 5 min 54 s.

Smoke runs (pipeline check only; NashConv after 3 tiny iterations means nothing): all 4 arms × 3
games through `run.py`, 3 iterations, 30 traversals, 30 SGD steps, evaluated every iteration,
written to a scratch folder. All 12 exited 0 and wrote CSV, JSON (relations recorded) and policy
weights; a saved arm-C policy network reloads with `--init-from`.

```bash
python run.py --game leduc_long --players 2 --iterations 3 --traversals 30 --train-steps 30 \
    --eval-every 1 --tokens relative --model transformer --lr 0.003 --wager-relative \
    [--relations wagersource [bettorhistory | bettorcontrol]] --results-dir <scratch> --seed 0
```

| game | wall per run (A / B / C / D) | parameters (A / B / C / D) |
|---|---|---|
| leduc_poker 2p | 42 / 41 / 45 / 43 s | 29,827 / 29,843 / 29,859 / 29,859 |
| leduc_long 2p | 48 / 48 / 46 / 44 s | same |
| leduc_poker 3p shared | 198 / 209 / 217 / 209 s (mostly exact 3p NashConv) | same |

Relative cost, interleaved micro-benchmark (laptop under load from other jobs, so ±10%):
one SGD step at batch 512 costs 0.98–1.20× arm A; one single-state inference (the traversal
call) 1.06–1.49×. Budget 1.1–1.3× arm A's run time for arms B–D.

**Compute estimate** (FarmShare `normal` partition, 8 CPUs per job, from the arm-A files'
start/end times): arm A took 3.4–5.8 h per run on Leduc 2p (mean 4.7 h) and 3.4–6.3 h on Leduc
long 2p (mean 5.0 h); the existing 3-player shared Leduc transformer took 9.4 h.

| group | new runs | hours per run | total job-hours |
|---|---:|---:|---:|
| `bettor_links` (2p, B–D) | 30 | 5–7 | ~160–190 |
| `bettor_links_3p` (A–D) | 20 | 9.5–12.5 | ~200–240 |

Every run fits the 2-day job limit. With the jobs running in parallel, the 2p group finishes in
about 7 h of wall time and the 3p group in about 13 h (longer if the queue is busy).

## Full runs

Easiest, from the laptop in one command and one Duo approval (pushes the code, then runs the
manifest on FarmShare; `farmshare/launch.sh`):

```bash
./farmshare/launch.sh bettor_links bettor_links_3p             # push + status, submits nothing
./farmshare/launch.sh --submit bettor_links bettor_links_3p    # push + preflight + submit (50 runs)
```

Or by hand: groups in `farmshare/submit_manifest.py` (on FarmShare, from `~/CS230_Project`, env
active):

```bash
python farmshare/submit_manifest.py bettor_links bettor_links_3p             # status only
python farmshare/submit_manifest.py --preflight --submit bettor_links         # 2p: 30 new runs
python farmshare/submit_manifest.py --preflight --submit bettor_links_3p      # 3p: 20 new runs
```

- `bettor_links`: Leduc and Leduc long, 2 players, seeds 0–4; arms B–D new (30 runs) in
  `results/bettor_links/`. Arm A is the existing `length` group's wager transformer
  (`results/length/`, 5 seeds per game, complete), reused, never resubmitted; `--preflight`
  refuses to submit if any of those 10 runs is not complete. Same protocol as `length`: 200
  iterations, 300 traversals per seat, 1000 SGD steps, batch 512, lr 0.003 (warmup 20),
  per-seat advantage networks, one policy network (no ensemble), evaluation every 5 iterations.
- `bettor_links_3p`: Leduc 3 players, shared network (as the existing 3p transformer runs),
  seeds 0–4, all four arms new (20 runs), same settings otherwise.

Each arm's exact command is `python run.py <args>` with the args printed by the status command,
e.g. arm C, Leduc long, seed 0:

```bash
python run.py --game leduc_long --iterations 200 --train-steps 1000 --tokens relative \
    --eval-every 5 --model transformer --lr 0.003 --wager-relative \
    --relations wagersource bettorhistory --results-dir results/bettor_links --seed 0
```

After `./farmshare/sync.sh pull` on the laptop: `python summarize_bettor_links.py` prints one
table per game (arms, seeds, mean ± sd, 95% CI) and the three comparisons with Welch and Holm p.

Caveat on arm A (2 players): it uses Keras' `MultiHeadAttention`, while B–D use
`RelationalAttention`. They compute the same function at zero biases (checked with copied
weights), but they draw their initial weights in a different order, so seed k of A and seed k of
B do not start from the same weights. That is ordinary seed-to-seed variation, which the seed-level
test already accounts for.

## Mechanism diagnostic: not implemented (evaluator missing)

The repo has no evaluator of reference action advantages under a fixed strategy. It has tabular
CFR (`baseline_cfr.py`), a C++ CFR+ equilibrium (`ablation_betting.py diagnose`), NashConv of
saved strategies (`diagnose_checkpoints.py`), and strategy comparisons to tabular CFR
(`analyze.py`), but nothing that computes exact counterfactual action values at every infoset and
scores a network's advantage outputs against them. Kept separate from training. What it would take:

1. **A fixed reference profile**, the same for all arms: e.g. a CFR+ near-equilibrium
   (`pyspiel.CFRPlusSolver`, as in `ablation_betting.py`) or uniform random.
2. **Reference targets** per infoset: OpenSpiel's
   `open_spiel.python.algorithms.action_value.TreeWalkCalculator(game)(policies, tabular_policy)`
   returns, per information state, the action values and the counterfactual reach. The target
   advantage is (q(I, a) − Σ_b σ(I, b) q(I, b)) / payoff range, the same normalization as the
   solver's sampled regrets, with the counterfactual reach as the sample weight.
3. **Same states and targets for every arm**: an offline regression, since saved Deep CFR
   advantage networks were trained against their *own* changing strategies, not the reference.
   Fit each arm's network (A–D, same weights budget, 5 seeds) on the reference targets, then
   score weighted MSE per infoset.
4. **Stratify** the error by the pending decision's bettor-history distance (none, 1, 2, 3, ≥ 4),
   by cross-round vs within-round, and by "two back" vs not, using `wager_links.state_links`,
   and report the number of infosets and the total weight in every bin. On 2-player Leduc some
   bins have very few infosets (e.g. distance 1: 2 public histories), so report counts next to
   every number.

Estimated effort: ~150 lines (a `reference_advantages.py` plus a test that the targets sum to
zero under the reference strategy), minutes of laptop compute per arm and seed on 2-player Leduc,
longer for 3-player.

## Files

- `wager_links.py`: reference definitions (pure Python).
- `models.py`: `WAGER_RELATION_KINDS`, `wager_link_ids`, wiring in `relation_ids` / `Transformer`.
- `deep_cfr.py`, `run.py`: validation (the new kinds need `--wager-relative`; the bettor kinds need
  seat information, so not with `--no-seat`).
- `tests/test_bettor_links.py`: scenarios, exhaustive agreement with the reference, batching,
  hidden cards, zero-bias equivalence, gradients, run names.
- `audit_bettor_links.py`, `results/bettor_links/audit.csv`: the audit.
- `farmshare/submit_manifest.py`: groups `bettor_links`, `bettor_links_3p`.
- `farmshare/launch.sh`: laptop-side push + status / submit in one command.
- `summarize_bettor_links.py`: the per-game tables and comparisons.
