# New experiments (submitted 2026-11-27)

Six groups, 92 training runs + 4 refit analyses on FarmShare, defined in
`farmshare/submit_manifest.py`. Everything is Leduc poker; lower NashConv is better. The standard
score is each seed's mean NashConv over iterations 151–200, compared across seeds (Welch t-test).

## At a glance

| # | Group | Question | Runs | Results folder | Expected |
|---|---|---|---|---|---|
| 1 | `wager_fix` | Does the wager encoding beat plain relative tokens in the *standard* score once the policy-network fit is stabilized? | 10 | `results/` | ~Nov 28 |
| 2 | `leduc_absolute` | Does relative beat absolute encoding on Leduc, as it does on Kuhn? | 5 | `results/` | ~Nov 29 |
| 3 | `leduc_absolute_2p` | Same, when trained on 2 players only and tested on 3 | 3 | `results/` | ~Nov 29 |
| 4 | `wager_arch` | Does the wager encoding help other sequence models (GRU, hybrid) too? | 14 | `results/` | ~Nov 29–30 |
| 5 | `wager_diag_s34` | Seeds 3–4 for the 300-iteration refit diagnosis (3 → 5 seeds) | 4 + 4 analyses | `results/diag_wager/` | ~Nov 30 |
| 6 | `length` | Does the wager encoding (or attention) matter more as betting histories get longer? | 60 | `results/length/` | ~Dec 1–2 |

Unless noted, runs train one shared network on 2- and 4-player Leduc and test zero-shot on 3 players
(never seen in training). The same runs also report 2 players (seen in training).

---

## 1. `wager_fix`: stabilize the policy fit (most important)

**Background.** With the wager encoding, the transformer gathers a better strategy memory: policy
networks refit on the same memory score 0.82 vs 1.08 (2p) and 1.42 vs 1.61 (3p zero-shot), p < 0.03,
3 seeds. The standard score doesn't show it, because the single saved policy-network fit sometimes
spikes (in two wager seeds, at iterations 190–200, inside the scoring window).

**Design.** Transformer, relative tokens with and without wager, both with `--policy-ensemble 5
--policy-lr-decay` (5 policy networks averaged, learning rate decaying to 0; the steadiest setting in
the refits and on Kuhn). 5 seeds each.

**Compare.** Wager vs. no wager within this group; also each against its counterpart without the
ensemble and decay (`..._lr0.003_train2-4p` and `..._lr0.003_wager_train2-4p`).

**What it would mean.**
- Wager clearly better: the encoding helps the transformer in the headline metric, not only in the
  diagnosis.
- Wager no better: the refit result stays a diagnostic finding, reported as such.
- Both arms improve: the ensemble + decay is itself a useful fix for Deep CFR's policy-network noise.

## 2. `leduc_absolute`: absolute vs. relative encoding on Leduc

**Background.** The encoding result (relative tokens transfer, absolute tokens fail) is Kuhn-only so
far. On Kuhn 2+4 → 3, absolute tokens scored 2.62, worse than random.

**Design.** Exactly the existing relative run (`leduc_poker_*_transformer_tokensrelative_..._train2-4p`,
5 seeds: 3p 1.50, 2p 1.05) with absolute tokens. Nothing else differs.

**Why it isn't a foregone conclusion.** Every card rank and seat of 3-player Leduc also appears in
4-player training, so absolute tokens see nothing new. What changes is meaning: the best card in
3-player Leduc is only the second best in 4-player.

**Compare.** 3p (zero-shot) and 2p (seen), absolute vs. relative, 5 vs. 5 seeds.

## 3. `leduc_absolute_2p`: absolute, trained on 2 players only

**Design.** Matches the relative run trained on 2 players and tested on 3 (3 seeds, 4.87), with
absolute tokens. It evaluates 3 players only (`--no-eval 2`), so it can't overwrite the existing
absolute 2-player results.

**Compare.** 3 vs. 3 seeds. Both will probably score badly: extrapolating beyond the trained player
counts is harder than interpolating between them. This completes the encoding table.

## 4. `wager_arch`: wager encoding on GRU and hybrid

**Background.** On Leduc 2+4 → 3, the GRU (1.47) and hybrid (1.40) match the transformer (1.50),
3 seeds each. Wager features helped the token MLP a lot (2.33 → 1.85).

**Design.** GRU and hybrid with `--wager-relative`, 5 seeds; plus the missing no-wager seeds 3–4, so
both arms have 5 seeds.

**What it would mean.** If wager helps every sequence model, that supports "the representation
matters more than the architecture."

## 5. `wager_diag_s34`: more seeds for the refit diagnosis

**Design.** The same 300-iteration runs with saved checkpoints as `wager_diag`, for seeds 3 and 4,
with and without wager. Each run is followed automatically by `diagnose_checkpoints.py` (refits on the
saved strategy memory).

**What it would mean.** Takes the refit comparison from 3 to 5 seeds per arm. Less important if #1
already shows the gain.

## 6. `length`: longer betting histories

**Design.** 2 × 2 (transformer vs. token MLP) × (with vs. without wager) on three games with
increasingly long betting: Leduc, `leduc_long`, `leduc_long3` (up to 8 / 12 / 15 actions per hand).
2 players only (exact NashConv for 3-player long variants is too slow). 5 seeds per cell.

**What it would mean.** If the wager gain or attention's advantage over the token MLP grows with
history length, that's a new finding about when attention or explicit wager context matters.

---

## Caveats to keep in mind

- `wager_fix` changes two things at once (ensemble and lr decay). If it works, the paper can't say
  which of the two did it without another run.
- Group 3 is 3 seeds per arm (matching the existing relative run), so it's a weaker comparison
  than the 5-seed ones.
- The refit result (group 5) is an offline diagnostic; report it as "policy refit," not as the run's
  own score.

## When results are in

```bash
./farmshare/sync.sh pull                               # on the laptop

# key comparisons (Welch t-test on per-seed means, window 151-200)
T=tokensrelative_train_steps1000_lr0.003
python summarize.py --compare leduc_poker_3p_transformer_${T}_ens5_decay_train2-4p \
                              leduc_poker_3p_transformer_${T}_wager_ens5_decay_train2-4p   # 1
python summarize.py --compare leduc_poker_3p_transformer_${T}_train2-4p \
                              leduc_poker_3p_transformer_train_steps1000_lr0.003_train2-4p # 2
python summarize.py --compare leduc_poker_3p_transformer_${T}_train2p \
                              leduc_poker_3p_transformer_train_steps1000_lr0.003_train2p   # 3
python summarize.py --compare leduc_poker_3p_gru_${T}_train2-4p \
                              leduc_poker_3p_gru_${T}_wager_train2-4p                      # 4
python summarize.py --root results/length                                                  # 6
```

Re-running `research_analysis/build.py` and `research_analysis/figures.py` updates the paper figures
in `figures/paper/` (back up `research_analysis/tables/` and `figures/paper/` first if you want the
Nov 24 versions).
