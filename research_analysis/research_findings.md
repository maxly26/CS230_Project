# Transformer Deep CFR: research findings (phase 2 analysis, updated with phase 3 runs)

Generated 2026-11-21 and updated 2026-11-22 with the 29 phase-3 runs (E1, E2, E0, T), from `results/` and `logs/` by `research_analysis/build.py`,
`order_sensitivity.py` and `figures.py`. Every number below is in one of the CSVs in this folder;
none is copied from earlier write-ups. Metric: per seed, mean NashConv over iterations 151–200
(10 checkpoints); groups are summarized across seeds. Lower NashConv is better. Uniform-random
NashConv for reference: Kuhn 2p 0.917, 3p 2.06, 4p 3.48, 5p 5.01; Leduc 2p 4.75, 3p 12.61.

## 1. Executive summary

1. **The relative token encoding is what makes zero-shot transfer work.** A transformer trained on
   2+3-player Kuhn scores 0.372 ± 0.035 on unseen 4-player Kuhn with relative tokens, against
   2.453 ± 0.091 with absolute tokens (5 seeds each; difference −2.08, 95% CI [−2.19, −1.97],
   Hedges g = −27.2, Holm-adjusted p = 4.7e-7, every seed separated). The other direction agrees
   (5 vs 5): 2+4 → 3 gives 0.203 vs 2.618 (Holm p = 9.5e-4; absolute is *worse than random*, 2.06). The settings files show the token
   type as the only recorded difference, but "relative" bundles four input changes (see §4).
2. **Self-attention is not necessary for transfer.** On the identical relative tokens and with a
   matched parameter count (29,930 vs 29,730), a token-wise MLP with pooling (no interaction
   between tokens before pooling) matches the transformer in *both* transfer directions:
   - 2+3 → 4: 0.323 ± 0.027 vs 0.372 ± 0.035 (−0.049, CI [−0.095, −0.002]; Welch p = 0.041,
     permutation p = 0.063, Holm p = 0.50 in the 24-test architecture family);
   - 2+4 → 3: 0.216 ± 0.019 vs 0.203 ± 0.012 (+0.012, CI [−0.012, +0.037], p = 0.26).

   GRU (0.267) and CNN (0.318) also score at or below the transformer on 2+3 → 4 (3 seeds each,
   transformer's lr). The flat MLP is clearly worse in both directions (0.632 and 0.446; every
   seed worse on 2+4 → 3, Holm p = 0.007). Per-token weight sharing matters.
3. **…but inside the transformer, learned attention beats a fixed average (provisional).**
   Replacing attention with uniform mixing (same model, inputs, readout and parameter count,
   29,666) makes transfer worse in both directions: 0.459 vs 0.372 on 2+3 → 4 (+0.087,
   CI [+0.040, +0.134], Holm p = 0.014 in the attention family) and 0.236 vs 0.203 on 2+4 → 3
   (+0.033, CI [+0.005, +0.061], p = 0.030). **Caveat:** these runs used the transformer's lr
   (3e-3), fixed in advance, and the uniform model's own lr check preferred 3e-4 by a wide
   margin (§3). The rerun at 3e-4 (E2b, 10 jobs) is scripted but not run, so this result may be
   partly a tuning artifact. The token MLP still shows attention is not *needed*; uniform
   mixing shows that, *given* the transformer architecture, content-dependent mixing helps.
4. **The relative encoding costs accuracy on player counts that were trained, and a plain MLP is
   the best in-distribution model.** Trained directly on 4p Kuhn, the absolute transformer scores
   0.113 and the relative one 0.280 (+0.167, Holm p = 4e-4). The standard MLP on OpenSpiel's
   information-state tensor beats the absolute transformer in all 5 game/count settings (Holm
   p < 0.05 in 4 of 5; Kuhn 4p 0.077 vs 0.113). The best zero-shot model is still ~4× worse than
   an MLP trained on 4 players.
5. **Attention-specific additions do not help; representation changes do.** Relation-aware
   attention biases change nothing (actor+distance: −0.007, CI [−0.052, 0.038]), per-action
   queries make transfer worse (+0.214, all 5 seeds worse, permutation p = 0.008, Holm p = 0.16),
   and adding player tokens breaks transfer (2.59; 3 seeds). The best single change is an input
   change, card-strength buckets (0.209 ± 0.017, Holm p = 0.001; 3 seeds).
6. **Every model leans on token order; attention leans on it least.** Scrambling which history
   token gets which position (content unchanged) worsens 4p NashConv on every seed:
   transformer 0.33 → 0.89, token MLP 0.36 → 2.17, uniform-mixing transformer 0.36 → 2.36.
   Both attention-free models are hurt about 3× more than the attention model, consistent with
   attention reading who-did-what content rather than only position (descriptive; the
   between-model difference is not tested).

**Bottom line:** in this project, zero-shot generalization across player counts is
representation-driven. A matched attention-free token model (token MLP) transfers as well as the
transformer in both directions, and no model beats a standard MLP in-distribution. Attention is
not *necessary*, but it is not inert: inside the transformer it beats a fixed average (pending
the lr rerun) and makes the network less dependent on positions.

## 2. Verified experiment inventory

`experiment_inventory.csv` has one row per (run, evaluated player count); `consolidated_results.csv`
has one row per group.

- **657 result files in 183 experiment groups.** Every file has a `.json` with its exact settings.
  653 are matched to their job log, by the log's `Saved <file>` line where present and otherwise
  by final NashConv. The 4 unmatched are 2 early Kuhn-2p and 2 early Leduc-2p MLP runs whose
  logs are not in `logs/`.
- **Names agree with the settings.** For every run, the game, seed, model, lr and player counts
  in the file name match the `.json`. The one historical name collision (Leduc 2→3 overwritten by
  a direct 3p run) was repaired before this analysis: the 2→3 files are `..._train2p_seed*`, and
  `run.py` now names such runs uniquely.
- **Coverage:**
  - 69 groups are complete (5 seeds, all reaching iteration 200);
  - 98 groups are earlier experiments with 3 seeds (E4c–E4f, card buckets, ablations, Leduc,
    GRU/CNN/hybrid);
  - 2 groups have 2 seeds;
  - 14 groups are learning-rate tuning runs (1 seed, 60 iterations), not in the metric window.
- **Batches:**
  - wave 1 (Nov 2026, job ids 2000929–2001028): 99 jobs, all logs present and matched;
  - lr tuning: 9 jobs (Nov 2026) + 3 uniform-mixing jobs (phase 3);
  - phase 3 (job ids 2005381–2005409, `logs/phase3_jobs.txt`): 29 jobs, 78 result files, every
    job finished without errors, every Kuhn run reached iteration 200;
  - everything else is earlier.
- **Parameter counts:** from the `.json` (494 files), the log header (159) or rebuilt from the
  settings (4).
- **Problems recorded:** only the 14 tuning files, which stop at iteration 60 as designed. (The
  earlier "several logs match the final value" flags were coincidences of final NashConv between
  jobs; matching on the `Saved` lines resolves all of them. They never affected any NashConv
  number, which is read from the result CSVs.)

### Status of the evidence

| Kind | Groups | Use in the report |
|---|---|---|
| Verified, 5 seeds | absolute and relative transformer, 2+3 and 2+4, all counts; token MLP, flat MLP, uniform-mixing transformer, 2+3 and 2+4; relation biases; action queries; matched-budget interpolation; native MLP and absolute transformer in-distribution | primary claims |
| Earlier, 3 seeds | GRU/CNN/hybrid; all token ablations; card buckets; Leduc | supporting; label "3 seeds" |
| New (analysis) | token-order sensitivity (evaluation-only, 5 seeds × 3 models × 3 counts × 3 conditions) | §7 |
| Scripted, not yet run | uniform mixing at its tuned lr 3e-4 (E2b, 10 jobs) | `outstanding_experiments.md` |

## 3. Setup and methodology

**Algorithm.** The algorithm is Deep CFR as in Brown et al. (2019), with documented choices
(details in `docs/AUDIT.md` §1):
- external-sampling traversals and reservoir memories of 1M;
- Linear-CFR weighting (t / max t);
- the advantage network is retrained from scratch every CFR iteration;
- the average-strategy network Π is trained from scratch at each evaluation;
- NashConv is computed exactly with OpenSpiel on Π, with illegal actions masked.

Variants beyond the paper are flags and off by default:
- shared networks across player counts (`--players 2 3`);
- warm start;
- policy ensembles;
- learning-rate decay.

**Transfer protocol.** Train one shared network on some player counts, then evaluate Π on a count
never used in training. No checkpoint is ever selected on the target count.

**Inputs:**
- **MLP:** OpenSpiel's information-state tensor. Its length depends on N, so it cannot transfer.
- **Absolute tokens:** embedded ids for card rank and seat offset, learned positions.
- **Relative tokens:**
  - card strength as a number in [0, 1];
  - me/opponent plus seat offset / N;
  - 1/N on [CLS];
  - sinusoidal positions.

**Models compared on identical relative tokens:**

| Model | Parameters |
|---|---:|
| Transformer (d = 32, 2 layers, 4 heads, [CLS] readout) | 29,730 |
| Token MLP (same embedding and positions, per-token residual FFN blocks, [CLS] + mean + max pooling) | 29,930 |
| Flat MLP (embedded tokens concatenated) | 31,674 |
| GRU | 30,306 |
| CNN | 30,002 |
| Hybrid (GRU + attention) | 36,066 |
| Uniform-mixing transformer (new; attention weights fixed to a uniform average, wider FFN) | 29,666 |

**Budget.** 200 CFR iterations. Each iteration has 300 traversals per (game, seat) and 1000 SGD
steps per network training, batch 512. The matched-budget runs fix total traversals and SGD steps
per iteration.

**Learning rates** were tuned with the same protocol for every model (Leduc 2p, 60 iterations,
3 values, 1 seed):

| Model | lr |
|---|---|
| Transformer | 3e-3 |
| Token MLP | 1e-3 |
| Flat MLP | 3e-3 |
| MLP | 1e-3 |
| Uniform-mixing transformer | 3e-4 preferred (checked after the fact; E2 used 3e-3) |

GRU, CNN and hybrid used 3e-3 without their own tuning.

The uniform-mixing lr check (Leduc 2p, iteration 60, 1 seed) gave 0.644 at 3e-4, 0.742 at 1e-3
and **1.129 at 3e-3**. For comparison, the attention transformer at 3e-3 scores 0.46–0.65 at
iteration 60 over its 5 Leduc 2p seeds, so 3e-3 is clearly a poor lr for the uniform model. The
rule fixed before E2 ran was "if tuning prefers another lr, rerun E2 at that lr and report both".
That rerun is E2b (`farmshare/submit_phase3.sh`). Until it arrives, the E2 results below
compare the uniform model at a disadvantaged lr.

**Statistics.**
- The unit is the seed. Checkpoints inside a run are averaged, never treated as samples.
- Per group: mean, SD and 95% t-interval across seeds.
- Comparisons between groups are **unpaired**. Equal seed numbers do not share random streams
  across models, because traversals depend on the network.
  - Welch's t-test with the Welch CI of the difference.
  - The exact permutation test over all relabelings. With 5 vs 5 seeds its smallest possible
    p is 0.008; with 3 vs 5 it is 0.018; with 3 vs 3 it is 0.10. This is listed per row.
  - Hedges' g.
  - The share of (alternative, reference) seed pairs in which the alternative is lower.
- Holm correction within each prespecified family (A–F in `statistical_comparisons.csv`).
- **Paired** tests are used only where the same network is measured twice (§7).

## 4. Absolute vs relative encoding (`encoding_comparison.csv`, Figure 1)

All Kuhn rows have 5 seeds per arm (the absolute arm reached 5 seeds with phase-3 E0); Leduc rows have 3.

| Train → test | Absolute | Relative | Difference [95% CI] | g | Holm p | Seeds |
|---|---|---|---|---|---|---|
| 2+3 → 4 (zero-shot) | 2.453 ± 0.091 | 0.372 ± 0.035 | −2.081 [−2.193, −1.970] | −27.2 | 4.7e-7 | separated (perm. p 0.008) |
| 2+4 → 3 (zero-shot) | 2.618 ± 0.376 | 0.203 ± 0.012 | −2.415 [−2.882, −1.948] | −8.2 | 9.5e-4 | separated (perm. p 0.008) |
| 2+3 → 2 (seen) | 0.055 | 0.074 | +0.018 [−0.001, 0.038] | +1.3 | 0.19 | overlap |
| 2+3 → 3 (seen) | 0.080 | 0.150 | +0.070 [+0.032, 0.109] | +2.6 | 0.019 | separated |
| 2+4 → 2 (seen) | 0.061 | 0.100 | +0.039 [+0.018, 0.059] | +2.5 | 0.012 | separated |
| 2+4 → 4 (seen) | 0.128 | 0.274 | +0.146 [+0.105, 0.187] | +5.1 | 9.7e-4 | separated |
| 4 → 4 (direct) | 0.113 (n=5) | 0.280 (n=5) | +0.167 [+0.134, 0.200] | +7.4 | 4e-4 | separated |
| Leduc 2 → 2 | 0.565 | 0.588 | +0.024 | +0.3 | 0.65 | overlap |
| Leduc 3 → 3 | 1.384 | 1.521 | +0.137 | +1.4 | 0.43 | overlap |

- **How large:** about 6.6× (4p) and 12.9× (3p) lower NashConv on the unseen count. Absolute
  tokens are near or worse than random on the unseen count (70% of random on 4p, 127% on 3p).
- **Consistent:** yes. Every relative seed beats every absolute seed in both directions.
- **Both directions:** yes. Extrapolation (2+3 → 4) and interpolation (2+4 → 3) both work.
- **Counterexamples:** on *seen* counts the relative encoding is consistently worse (Holm
  p < 0.02 in 4 of 5 Kuhn settings), with a 2.5× worse direct 4p result. In Leduc the in-distribution differences are not significant. Leduc transfer is
  mixed (3 seeds each, random 3p = 12.6): extrapolating from 2p alone fails (2 → 3: 4.865 ±
  0.314), but interpolating works as well as training on 3p with the same tokens
  (2+4 → 3: 1.496 vs relative 3 → 3: 1.521). It is still far from the absolute transformer
  (1.042) and the MLP (0.798) trained on 3p, and there is no absolute 2+4 → 3 Leduc run, so
  Leduc does not test whether relative tokens are *what* enables its transfer.
- **Only difference?** In the recorded settings, yes: `tokens: absolute → relative` is the only
  field that differs. But "relative" changes four inputs at once: card id → strength, seat id →
  me/opponent + fraction, 1/N, and learned → sinusoidal positions. Part of the absolute failure is
  mechanical: 4p contains a card id, a seat id and positions whose embeddings never received a
  gradient. **Conclusion:** the relative representation enables transfer. *Which* component does
  it is not identified (outstanding E-R0).

## 5. Transformer vs MLP (`architecture_comparison.csv`, Figure 2)

### 5a. Same relative tokens (the matched comparison)

Reference = relative transformer (5 seeds); every row has 5 seeds. Holm p is within the 24-test
architecture family B1 (prespecified); the 2+4 seen columns are a separate post hoc family B1b
(6 tests), added after the runs arrived.

**Trained on 2+3:**

| Model | 2+3 → 4 zero-shot | 2+3 → 3 seen | 2+3 → 2 seen | Params |
|---|---|---|---|---:|
| Transformer | 0.372 ± 0.035 | 0.150 ± 0.032 | 0.074 ± 0.016 | 29,730 |
| Token MLP | **0.323 ± 0.027** (−0.049 [−0.095, −0.002], g −1.40, Welch p 0.041, perm. p 0.063, Holm 0.50) | **0.104 ± 0.008** (−0.046, perm. p 0.008, Holm 0.47) | 0.075 ± 0.015 (+0.002, p 0.85) | 29,930 |
| Uniform mixing | 0.459 ± 0.029 (+0.087 [+0.040, +0.134], perm. p 0.016, Holm 0.057) | 0.173 ± 0.016 (+0.023, p 0.19) | 0.096 ± 0.015 (+0.023, p 0.048, Holm 0.52) | 29,666 |
| Flat MLP | 0.632 ± 0.173 (+0.260, perm. p 0.008, Holm 0.45) | 0.249 ± 0.021 (+0.099, Holm 0.014) | 0.166 ± 0.019 (+0.092, Holm 9e-4) | 31,674 |

**Trained on 2+4 (new in phase 3):**

| Model | 2+4 → 3 zero-shot | 2+4 → 4 seen (B1b) | 2+4 → 2 seen (B1b) |
|---|---|---|---|
| Transformer | 0.203 ± 0.012 | 0.274 ± 0.033 | 0.100 ± 0.014 |
| Token MLP | 0.216 ± 0.019 (+0.012 [−0.012, +0.037], p 0.26, Holm 1) | **0.179 ± 0.021** (−0.095 [−0.136, −0.053], every seed lower, Holm 0.006) | 0.094 ± 0.012 (−0.006, p 0.50) |
| Uniform mixing | 0.236 ± 0.023 (+0.033 [+0.005, +0.061], perm. p 0.024, Holm 0.47) | 0.325 ± 0.036 (+0.052, Holm 0.093) | 0.144 ± 0.027 (+0.043, Holm 0.075) |
| Flat MLP | 0.446 ± 0.051 (+0.243, every seed worse, Holm 0.007) | 0.369 ± 0.062 (+0.095, Holm 0.075) | 0.187 ± 0.010 (+0.087, Holm 4e-5) |

- The token MLP is **not worse** than the transformer anywhere, now in both transfer
  directions. On 2+4 → 3 the two are indistinguishable (0.216 vs 0.203). On the trained 4p count
  of the 2+4 runs it is clearly better (0.179 vs 0.274, every seed lower), though that test is
  post hoc. The defensible statement for transfer is "matches", not "beats".
- The **uniform-mixing transformer** is the attention-only ablation: same model, same readout,
  only the content-dependent weights are replaced by a mean. It is worse than the attention
  model on every count and in both directions (point estimates +0.02 to +0.09). The zero-shot
  differences are nominally significant (Welch p 0.003 and 0.030; in the attention families
  D/D2, Holm 0.014 and 0.030) but not after Holm across the full 24-test family. And the lr
  caveat (§3) applies: E2b will show whether the gap survives at the uniform model's own lr.
- The two attention-free designs differ: pooling-based token mixing (token MLP) is at least as
  good as attention, while uniform mixing inside the transformer is worse. So "attention vs no
  attention" depends on what replaces it. A fixed average broadcast back into every token
  appears to be a worse inductive bias than per-token processing plus [CLS]/mean/max pooling.
- The flat MLP sees the same information without per-token weight sharing and is clearly worse
  on every count in both directions. Its slots for tokens beyond the training lengths are never
  trained, as predicted.

### 5b. Native inputs, trained on the evaluated count (family B2)

| Setting | MLP (info-state) | Transformer (absolute) | Holm p |
|---|---|---|---|
| Kuhn 2p | 0.035 | 0.045 | 0.027 |
| Kuhn 3p | 0.055 | 0.070 | 0.045 |
| Kuhn 4p | 0.077 | 0.113 (shared net) | 0.001 |
| Leduc 2p | 0.412 | 0.486 | 0.060 |
| Leduc 3p | 0.798 | 1.042 | 4e-4 |

The MLP is better in every setting. Caveats:
- Different inputs and learning rates (each tuned).
- The 4p transformer is a shared network while the MLP has one network per seat.
- The OpenSpiel-layout MLP (`--mlp-arch openspiel`, lr 3e-3) is **excluded**. It collapses on
  multiplayer Kuhn (window NashConv 9.39 ± 2.12 on 4p; final checkpoint exactly 12.000 in 3 of 5 seeds; random 3.48) and is
  merely weak on 2-player games. That is a training failure, not a fair baseline.

## 6. Alternative architectures (Figure 2)

| Relative tokens | 2+3 → 4 | 2+3 → 3 | 4 → 4 direct | Seeds | lr tuned? |
|---|---|---|---|---|---|
| Transformer | 0.372 | 0.150 | 0.280 | 5 | yes |
| GRU | **0.267** (−0.105, perm. p 0.018, Holm 0.47) | 0.111 | **0.165** (−0.115, Holm 0.007) | 3 | no |
| CNN | 0.318 (−0.054, Holm 0.43) | **0.090** (−0.060, Holm 0.22) | 0.175 | 3 | no |
| Hybrid (GRU + attention) | 0.530 (unstable, SD 0.20) | 0.261 | 0.324 (+0.043) | 3 | no |

- **No attention-free sequence model on these tokens is worse than the transformer.** The GRU is
  the best zero-shot point estimate and is significantly better than the transformer when trained
  directly on 4p (Holm p = 0.007).
- Adding attention to the GRU (hybrid) makes it worse and less stable.
- Capacity is matched within ±3% except the hybrid (+21%). The budget is identical (same
  traversals and SGD steps). So these differences are architectural, but they favor the
  non-attention models.
- Caveat: 3 seeds, and GRU/CNN/hybrid reuse the transformer's lr, which is if anything a
  disadvantage for them.

## 7. Player representation and attention ablations (`ablation_results.csv`, Figure 3)

Kuhn 2+3 → 4 zero-shot; reference = relative transformer 0.372 ± 0.035 (5 seeds).

| Change | NashConv | Difference [CI] | Holm p (family) | Seeds |
|---|---|---|---|---|
| + player tokens | 2.595 ± 0.623 | +2.22 [+0.68, +3.77] | 0.16 (C, 8) | 3, all worse |
| + decision features | 0.487 ± 0.130 | +0.12 [−0.19, +0.42] | 0.79 | 3 |
| + player tokens + features | 3.017 ± 0.710 | +2.65 | 0.16 | 3, all worse |
| order-free (no 1/N, seat fraction, positions) | 0.520 ± 0.274 | +0.15 [−0.52, +0.82] | 0.90 | 3, unstable |
| order-free + player tokens | 0.294 ± 0.036 | −0.077 [−0.149, −0.006] | 0.16 | 3 |
| chip-valued actions | 0.395 ± 0.056 | +0.02 | 0.90 | 3 |
| card-strength buckets | **0.209 ± 0.017** | **−0.163 [−0.208, −0.118]** | **0.001** | 3, all better |
| + actor relation bias | 0.399 ± 0.039 | +0.027 [−0.027, +0.081] | 0.60 (D, 4) | 5 |
| + distance relation bias | 0.578 ± 0.301 | +0.21 [−0.17, +0.58] | 0.60 | 5, unstable |
| + actor + distance | 0.365 ± 0.024 | −0.007 [−0.052, +0.038] | 0.73 | 5 |
| + per-action queries | 0.586 ± 0.163 | +0.21 [+0.01, +0.42] | 0.16 | 5, all worse (perm. p 0.008) |
| uniform mixing (attention removed, same model; lr 3e-3, untuned) | 0.459 ± 0.029 | +0.087 [+0.040, +0.134] | 0.014 (D, 5) | 5 |
| uniform mixing at tuned lr 3e-4 | pending (E2b) | | | |
| token MLP (no token mixing) | 0.323 ± 0.027 | −0.049 [−0.095, −0.002] | 0.50 (B1) | 5 |

On 2+4 → 3 (family D2), uniform mixing scores 0.236 vs 0.203 (+0.033 [+0.005, +0.061], p = 0.030).

Under policy ensembles plus decay (family C2, 3 vs 3 seeds), the pattern repeats:
- player tokens 1.733 vs 0.339 (Holm p 0.008);
- decision features 0.316 (n.s.);
- order-free + player tokens 0.260 (−0.080, Holm p 0.06).

Interpretation:
- **Player tokens.** In this repo the full model has *no* player tokens; they are an addition.
  Adding them breaks transfer, *unless* their seat fractions and positions are removed
  (order-free + player tokens is the second-best transfer result). So explicit player tokens
  help only when they carry no count-specific numbers. This is about information that goes out
  of range, not about attention: removing tokens or fields also removes information.
- **Decision features** neither help nor hurt reliably.
- **Attention modifications.** None of the additions improves transfer; two make it unstable.
  *Removing* attention (uniform mixing) makes transfer worse, pending the lr rerun.

### Token order (Experiment 3; `order_sensitivity_summary.csv`, Figure 3b)

Design. For these models, order enters only through position vectors. Tests prove that shuffling
rows together with their positions is an exact no-op, so that test would be meaningless. The test
run here instead evaluates each saved final network (same network, paired) on 2, 3 and 4 players
in three conditions:
- **as trained**;
- **positions shuffled:** each history token keeps all its content, and only which position it
  gets is permuted;
- **positions zeroed:** out of distribution, an upper bound.

Reloaded networks reproduce the logged final NashConv to < 1e-6.

| 4p (zero-shot) | As trained | Shuffled | Zeroed | Seeds worse (shuffled) |
|---|---|---|---|---|
| Transformer | 0.326 | 0.894 (+0.57, paired p 0.051) | 2.641 (p 0.002) | 5/5 |
| Token MLP | 0.358 | 2.169 (+1.81, paired p 0.067) | 2.507 (p 3e-4) | 5/5 |
| Uniform mixing | 0.363 | 2.356 (+1.99, paired p 0.004) | 3.471 (p 0.072) | 5/5 |

At 3p (seen), shuffling gives transformer +0.26 (p 0.031), token MLP +1.04 (p 0.14) and uniform
mixing +0.67 (p 0.029); at 2p, +0.17, +0.21 and +0.09. Every seed is worse in every case.

- All three models use order heavily. Scrambling it costs most of the gap to random.
- Both attention-free models degrade far more under shuffling than the attention model: at 4p,
  NashConv rises 6× (token MLP) and 6.5× (uniform mixing) vs 2.7× (transformer). The uniform
  model differs from the transformer *only* in its mixing weights, so this is the cleanest
  evidence here that learned attention reads content (who acted, what they did) rather than
  relying on positions alone. Treat it as **descriptive**: the between-model difference was not
  tested, and the token MLP's per-seed increases vary widely (SD 1.6).
- This does not show that order is needed. The order-free encoding, trained without positions,
  reaches 0.294 with player tokens.

## 8. In-distribution vs zero-shot

| Relative tokens, 4p | NashConv |
|---|---|
| Trained on 4 only | 0.280 ± 0.027 (5) |
| Trained on 2+4 (4 seen) | 0.274 ± 0.033 (5) |
| Trained on 2+4 (4 seen), token MLP | 0.179 ± 0.021 (5) |
| Zero-shot from 2+3, transformer | 0.372 ± 0.035 (5) |
| Zero-shot from 2+3, token MLP | 0.323 ± 0.027 (5) |
| Native MLP trained on 4 | 0.077 ± 0.007 (5) |

- **The zero-shot gap is small compared with the representation's cost.** Zero-shot is +0.091
  worse than direct training on the same tokens (Holm p = 0.012, 33%).
  In the other direction, 2+4 → 3 (0.203) is +0.053 worse than 3p seen in 2+3 training (0.150;
  Holm p = 0.063). Relative tokens cost
  +0.167 (2.5×) against absolute tokens trained on 4p, and the native MLP is 4.8× better than
  zero-shot. The same holds for the GRU (0.165 → 0.267) and the CNN (0.175 → 0.318).
- **Training distribution at matched budget (family F):**
  - 2+5 → 4: 0.471 vs 2+3 → 4: 0.372 (p 0.46);
  - 2+3+5 → 4: 0.411 vs 2+5 (p 0.71);
  - the earlier 2+3+5 gain (0.250) came with 2× budget.
  - No evidence that bracketing the target count or adding counts helps once compute is matched.
    Matched-budget runs are also much less stable (SD 0.22–0.27).

## 9. Uncertainty and limitations

- **Small samples.** At 5 vs 5 seeds, the exact permutation test cannot go below p = 0.008; at
  3 vs 3, not below 0.10. Several headline differences (token MLP vs transformer, action queries)
  are nominally significant but do **not** survive Holm correction in their family. The report
  should use "matches / is not better than", not "beats".
- **Seed coverage.** All headline comparisons (encoding, transformer vs token/flat MLP vs uniform
  mixing, both directions) now have 5 vs 5 seeds. GRU/CNN/hybrid and the token ablations have 3,
  and GRU/CNN/hybrid have no 2+4 runs.
- **Tuning.** The lr was tuned on Leduc 2p, not Kuhn, and once per model (1 seed, 60 iterations).
  GRU/CNN/hybrid and the attention variants reuse 3e-3. The uniform-mixing model's own check
  prefers 3e-4 by a wide margin, so the E2 comparison is provisional until E2b.
- **Evaluation noise.** Π is retrained at each checkpoint, so each NashConv value includes one
  Π-fitting draw. Within-run SD (0.064 for the transformer) exceeds between-seed SD (0.035).
  The window mean handles this, but single "final" values should not be reported alone.
- **Game scope.**
  - All transfer evidence is Kuhn, where decisions depend mostly on counts.
  - Leduc has 3-seed runs only. Leduc 2 → 3 fails; 2+4 → 3 matches direct relative-token
    training (1.50 vs 1.52) but is ~1.9× worse than the native MLP; GRU and hybrid are similar
    (1.47, 1.40), CNN worse (2.32). No token MLP, uniform-mixing or absolute 2+4 → 3 Leduc runs.
  - Conclusions about attention may not hold in games with richer token interactions (public
    cards, longer betting).
- **The "relative" encoding is a bundle** (§4), and the absolute failure is partly untrained
  embeddings.
- **Multiple families.** The 2+4 seen-count comparisons (B1b) were added after the data
  arrived and are labeled post hoc. The token MLP's 4p-seen advantage (Holm 0.006 within B1b)
  should be reported as exploratory.
- **Pending.** Uniform mixing at its tuned lr (E2b), scripted but not run.

## 10. Implications for the CS230 paper

- Frame the contribution as **what makes Deep CFR transfer across player counts**, not "Transformers
  improve Deep CFR".
- The supported claims, in order of strength:
  1. A player-relative token encoding enables zero-shot transfer that an absolute encoding cannot
     achieve.
  2. With that encoding, self-attention is not necessary: a matched attention-free token model
     (token MLP) transfers as well, in both directions (5 seeds each).
  2b. Attention is not inert: inside the transformer, replacing it with a fixed average hurts
     transfer and makes the network depend more on positions. Report this as provisional until
     the lr-matched rerun (E2b) is in.
  3. The relative encoding trades in-distribution accuracy for transfer; for a fixed player count,
     a standard MLP is best.
- Report the transformer-vs-MLP null result prominently: it is the controlled comparison the
  project was designed to make.
- Do not claim bracketing, relation biases, action queries or player tokens help.
- Do not cite outperforming random play as evidence of quality.

## 11. Remaining experiments, ranked

See `outstanding_experiments.md`. The four phase-3 groups (E1, E2, E0, T; 29 jobs) are done and
included above. Next:

1. **E2b: uniform mixing at lr 3e-4, both directions** (10 jobs, ~50 CPU job-hours; scripted in
   `farmshare/submit_phase3.sh`, which skips everything already run). Decides whether finding 3
   holds.
2. GRU/CNN seeds and tuning (and their 2+4 → 3 runs, which are the 3 pending B1 rows).
3. Decompose the relative encoding.
4. Card buckets × token MLP.
5. Leduc 2+4 → 3 with attention-free models (the game where token interactions may matter).

## Figures and captions

- **Figure 1 (`figures/fig1_encoding`).** Absolute vs relative token encoding for a transformer
  trained on 2+3 or 2+4 players of Kuhn poker and evaluated on an unseen count (left) or on trained
  counts (right).
  - Each dot is one seed's mean NashConv over iterations 151–200. Bars are the mean and its 95%
    t-interval across seeds; n is under each group. Dashed and dotted lines show the uniform random
    policy. Log scale, lower is better.
  - Interval overlap is not a significance test; see `encoding_comparison.csv`.
- **Figure 2 (`figures/fig2_architecture`).** Architectures reading identical relative tokens,
  trained on 2+3 (a, c) or 2+4 (b) players.
  - Panel d compares the standard MLP on OpenSpiel's information-state tensor with the absolute
    transformer, each trained on the evaluated count, as a ratio to the transformer's mean.
  - Dots are seeds; bars are the mean ± 95% CI. "Pending" marks runs not yet trained (GRU/CNN/hybrid
    have no 2+4 runs).
- **Figure 3 (`figures/fig3_ablations`).**
  - (a) Representation and attention ablations of the relative transformer, Kuhn 2+3 → 4
    zero-shot; the shaded band is the reference's 95% CI.
  - (b) Order sensitivity for the transformer, token MLP and uniform-mixing transformer. The same
    final network is evaluated as trained (circle), with history positions shuffled (square,
    content unchanged) and with positions removed (triangle). Lines connect one seed.
- **Figure 4 (`figures/fig4_dynamics`).** NashConv over training for models trained on 2+3 players.
  - (a) The unseen 4p game; (b) the trained 3p game.
  - The line is the mean over seeds at each checkpoint; the band is the range (min–max) over
    seeds. The shaded window (151–200) is where the metric is computed.
  - Spikes are single-checkpoint Π-fitting failures in one seed.
