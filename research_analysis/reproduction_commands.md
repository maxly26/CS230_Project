# Reproduction commands

All commands run from the project root with the `cs230` environment
(`/opt/anaconda3/envs/cs230/bin/python` locally; `cs230-env` on FarmShare). Nothing here writes into
`results/` except the training jobs themselves, and those write only new, uniquely named files.

## 1. Regenerate every table and figure from existing results (laptop, ~2 min)

```bash
python research_analysis/build.py              # inventory, consolidated results, all comparisons
python research_analysis/order_sensitivity.py  # Experiment 3 (evaluation only, ~10 min on CPU)
python research_analysis/figures.py            # figures/paper/fig1-5 (.png and .pdf)
```

`build.py` reads `results/**/*.csv` + `.json` and `logs/*.out` and is safe to rerun at any time. New
results that arrive later (phase 3) are picked up automatically: pending comparisons in
`statistical_comparisons.csv` become `ok`, and the "pending" slots in the figures fill in.

## 2. Tests and smoke test (laptop or FarmShare, ~2 min + ~2 min)

```bash
python -m pytest tests -q          # 43 tests, incl. uniform mixing and token-order invariance
SP=/tmp/deepcfr_phase3_smoke       # anywhere outside results/
python run.py --game kuhn_poker --model transformer --lr 0.003 --tokens relative --mixing uniform \
  --players 2 4 --eval-players 3 --seed 0 --iterations 4 --eval-every 2 --traversals 10 \
  --train-steps 5 --batch-size 32 --results-dir $SP
```

Checked on 2026-11-21: trains, evaluates 2p/4p/3p, saves a checkpoint; reloading the checkpoint
reproduces the logged final NashConv exactly (1.987405 vs 1.987405).

## 3. Phase 3 training runs (FarmShare; not runnable from the laptop session)

The jobs need FarmShare's Slurm (Stanford login + Duo), which this analysis session cannot use.
On the laptop, push the code; on FarmShare, submit:

```bash
./farmshare/sync.sh push                         # laptop: sends run.py/models.py with --mixing, --dry-run
# FarmShare (any login node where squeue works):
cd ~/CS230_Project
DRY=1 bash farmshare/submit_phase3.sh            # prints "would submit" (29) / "skip" lines; submits nothing
bash farmshare/submit_phase3.sh                  # submits only the missing runs; ids -> logs/phase3_jobs.txt
```

The script asks `run.py --dry-run` for each run's output files and skips any run whose files already
exist, so it never duplicates or overwrites a run and can be rerun safely to fill gaps after failures.
Exact runs (Kuhn, `--iterations 200 --train-steps 1000`, seeds 0-4):

| ID | command (plus `--seed s`) | jobs |
|---|---|---:|
| E1 | `--tokens relative --model tokenmlp --lr 0.001 --players 2 4 --eval-players 3` | 5 |
| E1 | `--tokens relative --model flatmlp --lr 0.003 --players 2 4 --eval-players 3` | 5 |
| E1 | `--tokens relative --model transformer --lr 0.003 --players 2 4 --eval-players 3` (seeds 3, 4) | 2 |
| E2 | `--tokens relative --model transformer --lr 0.003 --mixing uniform --players 2 3 --eval-players 4` | 5 |
| E2 | `--tokens relative --model transformer --lr 0.003 --mixing uniform --players 2 4 --eval-players 3` | 5 |
| E0 | `--model transformer --lr 0.003 --players 2 3 --eval-players 4` (seeds 3, 4) | 2 |
| E0 | `--model transformer --lr 0.003 --players 2 4 --eval-players 3` (seeds 3, 4) | 2 |
| T | `--game leduc_poker --players 2 --iterations 60 --model transformer --mixing uniform --lr {3e-4,1e-3,3e-3} --seed 0 --results-dir results/tune_mix_uniform` | 3 |

| E2b | `--tokens relative --model transformer --lr 0.0003 --mixing uniform --players 2 3 --eval-players 4` and `--players 2 4 --eval-players 3` (added 2026-11-22, not yet run) | 10 |

Status 2026-11-22: the 29 E1/E2/E0/T jobs finished (ids in `logs/phase3_jobs.txt`). Running the
script again now submits only the 10 E2b jobs (check with `DRY=1` first).

Resources: 29 CPU jobs (8 CPUs each); from the existing runs' wall time, 1-9 h each, about 150
job-hours in total; about a day of wall time if the queue is short.

Afterwards, on the laptop:

```bash
./farmshare/sync.sh pull
python research_analysis/build.py && python research_analysis/order_sensitivity.py && python research_analysis/figures.py
```

## 4. Earlier runs

The commands for every existing group are in `farmshare/submit_*.sh` (E1-E6, E4*, wave 1:
`submit_mlp_baselines.sh`, `submit_interpolation.sh`, `submit_relational.sh`,
`submit_action_queries.sh`, `submit_tune_lr.sh`). Each run's exact settings are in its `.json`
(`configuration_path` in `experiment_inventory.csv`), and its job log in `log_path`.

## 5. Wager-relative encoding, card buckets x architecture, E2b (added 2026-11-23)

Submission tool: `farmshare/submit_manifest.py`. A run counts as complete only when every result
CSV reaches its last iteration and the final weights exist. Live jobs are recognized through
`squeue`/`scontrol` and the submission logs, and are never resubmitted. A partial run with no live
job is retried into `results/retry/attempt<k>/` and the partial files are kept. Every submission
goes to `logs/submit_manifest.tsv`.

```bash
./farmshare/sync.sh push                                  # laptop: send the new code (never touches results/ or logs/)
# FarmShare:
cd ~/CS230_Project && source ~/cs230-env/bin/activate
python -m pytest tests -q                                 # 67 tests
python farmshare/submit_manifest.py                       # status of every requested run; submits nothing
python farmshare/submit_manifest.py --submit e2b leduc_wager       # priority batch: 10 + 9 jobs
python farmshare/submit_manifest.py --submit leduc_wager_s34       # Leduc seeds 3-4, all four cells: 8 jobs
python farmshare/submit_manifest.py --submit kuhn_buckets kuhn_wager   # 7 + 10 jobs
```

| Group | Runs | New jobs | Training time per job (historical) |
|---|---|---:|---|
| e2b | Kuhn uniform mixing lr 3e-4, 2+3→4 and 2+4→3, seeds 0-4 | 10 | 3-6.6 h |
| leduc_wager | Leduc 2+4→3 (`--no-eval 4 --eval-every 10`, as the existing baseline), {relative, wager} × {transformer lr 3e-3, tokenmlp lr 1e-3}, seeds 0-2; relative transformer seeds 0-2 already exist | 9 | 15-22 h |
| leduc_wager_s34 | the same four cells, seeds 3-4 | 8 | 15-22 h |
| kuhn_buckets | `--card-buckets`, transformer seeds 3-4 (0-2 exist) and tokenmlp seeds 0-4 | 7 | 3-5.6 h |
| kuhn_wager | `--wager-relative`, transformer and tokenmlp, seeds 0-4 | 10 | 3-7 h |

The Leduc window metric covers 5 evaluations (iterations 160-200), because the baseline evaluates
every 10 iterations. The planned contrasts are families W1, W2 and K in
`statistical_comparisons.csv`, and the 2 × 2 tables with interactions are in `interaction_2x2.csv`.
Both were registered before any of these runs existed.

## 6. Diagnosing the late NashConv rise of the wager-relative transformer (added 2026-11-24)

| Hypothesis | Test | Group / output |
|---|---|---|
| 1. policy-network fitting noise | refit the policy net 5x from scratch on the saved strategy memory at each checkpoint | `wager_diag` -> `*_diagnosis.csv`, measure `refit` (variant `lr0.003`) |
| 2. late advantage nets play badly; the average follows | NashConv of the regret-matching (current) strategy at each checkpoint; strategy-memory extremeness by iteration | `current_strategy`, `memory_*` |
| 3. learning rate too high | (a) policy refits at lr 0.001 and with lr decay on the same memory; (b) whole runs at lr 0.001 | `refit` variants `lr0.001`, `lr-decay`; group `wager_lr` |
| 4. chance | seeds 3-4 of the four cells | `leduc_wager_s34` |
| 5. transient or divergent | the same seeds continued to 300 iterations (iterations 1-200 should reproduce the originals exactly) | `wager_diag` CSVs in `results/diag_wager/` |

`wager_diag` includes the ordinary relative transformer (same seeds) as the control. Checkpoints:
iterations 100, 150-230 every 10, 250, 270, 300. `results/diag_wager/` is excluded from
build.py's statistics (same names and seeds as the registered runs).

    python farmshare/submit_manifest.py --preflight leduc_wager_s34 wager_diag wager_lr
    python farmshare/submit_manifest.py --preflight --submit leduc_wager_s34 wager_diag wager_lr

### Submitted 2026-11-24 (FarmShare rice-02, /home/users/your_sunet_id/CS230_Project, code sha256 8acd30e3d129ba06, git e50c76f-dirty)

`--submit` ran without group names, so every missing group was queued (34 training + 6 diagnosis jobs).
Job ids from logs/submit_manifest.tsv:

| Group | Jobs | What |
|---|---|---|
| leduc_wager_s34 | 2019034-2019041 | Leduc 2+4->3, 4 cells x seeds 3, 4 |
| kuhn_buckets | 2019042-2019048 | Kuhn 2+3->4 card buckets: token MLP seeds 0-4, transformer seeds 3-4 |
| kuhn_wager | 2019049-2019058 | Kuhn 2+3->4 wager-relative, transformer + token MLP, seeds 0-4 |
| wager_diag | 2019059, 61, 63, 65, 67, 69 | 300-iteration reruns with checkpoints (wager / relative transformer x seeds 0-2) |
| wager_diag diagnosis | 2019060, 62, 64, 66, 68, 70 | diagnose_checkpoints.py, each after the preceding job (afterok) |
| wager_lr | 2019071-2019073 | Leduc wager-relative transformer lr 0.001, seeds 0-2 |

## 7. Hand length: architecture x wager-relative on 2-player Leduc, leduc_long, leduc_long3 (added 2026-11-24)

Group `length` (60 runs: 3 games x 4 cells x seeds 0-4), 200 iterations, eval every 5, written to
`results/length/`. Up to 8 / 12 / 15 actions per hand. Note: OpenSpiel's universal_poker
information-state string lists leduc_long3's two board cards in a canonical order, while the tokens
keep the (public) deal order, so a few OpenSpiel infosets get two token grids (tested in
tests/test_wager.py); both architectures see identical tokens.

    python farmshare/submit_manifest.py --preflight length
    python farmshare/submit_manifest.py --preflight --submit length
