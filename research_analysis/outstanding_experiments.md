# Outstanding experiments (ranked)

Status on 2026-11-22. E1, E2, E0 and T (29 jobs, job ids 2005381–2005409) ran on FarmShare,
all finished without errors, and are in the tables and figures. One new group is scripted.

| Rank | ID | What | Why it matters | Jobs | Status |
|---:|---|---|---|---:|---|
| — | E1 | Token MLP and Flat MLP, Kuhn 2+4 → 3, 5 seeds; relative transformer 2+4 → 3 seeds 3-4 | Second transfer direction for the matched comparison | 12 | **done**: token MLP matches (0.216 vs 0.203), flat MLP worse (0.446) |
| — | E2 | Uniform-mixing transformer, 2+3 → 4 and 2+4 → 3, 5 seeds, lr 3e-3 | Attention-only ablation | 10 | **done**: worse than attention (0.459 vs 0.372; 0.236 vs 0.203), lr caveat |
| — | E0 | Absolute transformer seeds 3-4 | Encoding comparison at 5 seeds | 4 | **done**: unchanged (2.453 / 2.618) |
| — | T | Uniform-mixing lr check (Leduc 2p, 60 it.) | Checks E2's lr | 3 | **done**: prefers 3e-4 (0.644) over 3e-3 (1.129) → triggers E2b |
| 1 | E2b | Uniform-mixing transformer at lr 3e-4, both directions, 5 seeds | Pre-stated rule: if tuning prefers another lr, rerun E2 at it and report both. Decides whether "attention beats a fixed average" survives fair tuning. | 10 | **ready** (in `submit_phase3.sh`; ~3–7 h each, ~50 job-hours) |
| 2 | — | GRU, CNN, Hybrid seeds 3-4 (2+3 → 4, 4 direct) and their own lr tuning | GRU and CNN look as good as or better than the transformer on zero-shot, but with 3 seeds and the transformer's lr. | ~12 | not scripted |
| 3 | E-R0 | Decompose "relative": card strength vs seat fraction vs 1/N vs sinusoidal positions, one at a time | Relative encoding changes four things (audit P3). Says *which* part transfers. Needs ~3 small tokenizer flags. | ~15 | not implemented |
| 4 | — | Card buckets × token MLP; card buckets 5 seeds | Buckets are the best single change (0.209, 3 seeds, Holm p = 0.001); does it stack with the token MLP? | ~10 | not scripted |
| 5 | — | Leduc 2+4 → 3 with the token MLP and uniform mixing | The only game here with public cards, where token interactions (pairing) might need attention. Leduc 2+4 → 3 currently matches direct relative-token 3p training (1.50 vs 1.52, 3 seeds) but has no token-MLP, uniform-mixing or absolute baseline. | ~10 | not scripted |
| 6 | F1 | Fixed-dataset regression (same regret targets for every architecture) | Separates approximation quality from CFR dynamics. | cheap | not implemented |
| 7 | — | Investigate the OpenSpiel-layout MLP collapse (NashConv 12.0 on Kuhn 4p) | Needed only if that baseline is to be reported; it is excluded now. | ~5 | not started |

Skipped deliberately:

- **Token-order shuffling during training.** For the transformer, uniform mixing and the token MLP,
  order enters only through position vectors (tested exactly). Shuffling rows *with* their positions
  is a no-op, and shuffling them during training would change the game state the network is told about.
  The order-free encoding (existing, 3 seeds) is the train-time version, and
  `order_sensitivity.py` is the evaluation-time version (done, see research_findings.md §7).
- **Re-running groups that already have 5 seeds.** No valid result was rerun.
