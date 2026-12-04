import csv
import math
import os
import sys

import numpy as np
import tensorflow

ROOT = os.path.join(os.path.dirname(__file__), "..")
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "farmshare"))
sys.path.insert(0, os.path.join(ROOT, "research_analysis"))
cwd = os.getcwd()
import build
import submit_manifest as sm
os.chdir(cwd)


def write_csv(path, iterations):
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["iteration", "nash_conv", "adv_loss", "wall_seconds", "adv_val_loss"])
        for it in iterations:
            w.writerow([it, 1.0, 0.1, 10.0, ""])


def test_partial_csv_is_not_complete(tmp_path):
    a, b = str(tmp_path / "x_2p.csv"), str(tmp_path / "x_3p.csv")
    assert sm.location_status([a, b], 200, True) == "missing"
    write_csv(a, [5, 10])
    assert sm.location_status([a, b], 200, True) == "partial"
    write_csv(a, range(5, 205, 5)), write_csv(b, range(5, 205, 5))
    assert sm.location_status([a, b], 200, True) == "partial"
    open(a.replace(".csv", ".policy.weights.h5"), "w").close()
    assert sm.location_status([a, b], 200, True) == "complete"


def test_every_requested_run_has_distinct_outputs():
    seen = {}
    for group, cell, seed, args in sm.runs():
        out = tuple(sm.outputs_of(args))
        assert out not in seen, (args, seen.get(out))
        seen[out] = args
    assert sum(g == "e2b" for g, *_ in sm.runs()) == 10
    assert sum(g == "leduc_wager" for g, *_ in sm.runs()) == 12


def test_interaction_ci_matches_hand_calculation():
    cells = [np.array([1.0, 1.2, 1.1]), np.array([1.5, 1.4, 1.6]),
             np.array([2.0, 2.1, 1.9]), np.array([2.2, 2.4, 2.3])]
    est, lo, hi, df = build.welch_combo(cells, [1, -1, -1, 1])
    assert math.isclose(est, (1.1 - 1.5) - (2.0 - 2.3))
    v = [c.var(ddof=1) / 3 for c in cells]
    assert math.isclose(df, sum(v) ** 2 / sum(x ** 2 / 2 for x in v))
    assert lo < est < hi
    assert build.verdict(-0.3, 0.2).startswith("inconclusive")
    assert build.verdict(-0.3, -0.1) == "CI below 0"


def test_retry_supersedes_partial_and_partials_are_excluded():
    def row(last, path):
        return dict(experiment_name="g", seed=0, training_iterations=200, last_iteration=last,
                    metadata_problems="", configuration_path=path,
                    mean_nashconv_iterations_151_200=0.5 if last >= 151 else "")
    partial, retry = row(120, "results/g_seed0.json"), row(200, "results/retry/attempt1/g_seed0.json")
    kept = build.dedupe_and_flag([partial, retry])
    assert kept == [retry] and "superseded" in partial["metadata_problems"]
    alone = row(180, "results/h_seed0.json")
    assert build.dedupe_and_flag([alone]) == [alone] and not build.complete(alone)


def test_diagnostic_run_is_not_matched_to_the_original(tmp_path):
    main, diag = tmp_path / "results", tmp_path / "results" / "diag_wager"
    diag.mkdir(parents=True)
    names = ["g_2p_x_seed1.csv", "g_3p_x_seed1.csv"]
    for n in names:
        write_csv(str(main / n), range(10, 210, 10))
    open(str(main / names[0]).replace(".csv", ".policy.weights.h5"), "w").close()
    status, where, _ = sm.find_status([str(diag / n) for n in names], 300, True, {})
    assert status == "missing" and where[0].startswith(str(diag))
    status, _, _ = sm.find_status([str(main / n) for n in names], 200, True, {})
    assert status == "complete"


def test_manifest_diagnostic_groups():
    by_group = {}
    for group, cell, seed, args in sm.runs():
        by_group.setdefault(group, []).append(args)
    for args in by_group["wager_diag"]:
        outs = sm.outputs_of(args)
        assert outs and all(p.startswith("results/diag_wager/") for p in outs)
        assert sm.iterations_of(args) == 300 and "--save-checkpoints" in args
    for args in by_group["wager_lr"]:
        assert all(p.startswith("results/") and "lr0.001_wager" in p for p in sm.outputs_of(args))
    assert build.is_diagnostic("results/diag_wager/a_seed0.csv")
    assert not build.is_diagnostic("results/a_seed0.csv")
