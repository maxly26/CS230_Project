import csv
import os
import subprocess
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
TINY = ["--game", "kuhn_poker", "--players", "2", "3", "--eval-players", "4", "--model",
        "transformer", "--tokens", "relative", "--wager-relative", "--iterations", "4",
        "--traversals", "10", "--train-steps", "20", "--eval-every", "2", "--lr", "0.003",
        "--seed", "3"]


def run(args):
    out = subprocess.run([sys.executable, *args], cwd=ROOT, capture_output=True, text=True)
    assert out.returncode == 0, out.stderr[-3000:]


def rows(path):
    with open(path) as f:
        return [(r["iteration"], r["nash_conv"], r["adv_loss"]) for r in csv.DictReader(f)]


def test_checkpoints_change_nothing_and_are_rescored_exactly(tmp_path):
    plain, saved = str(tmp_path / "plain"), str(tmp_path / "saved")
    run(["run.py", *TINY, "--results-dir", plain])
    run(["run.py", *TINY, "--results-dir", saved, "--save-checkpoints", "2", "4"])
    names = sorted(n for n in os.listdir(plain) if n.endswith(".csv"))
    assert len(names) == 3
    for n in names:
        assert rows(os.path.join(plain, n)) == rows(os.path.join(saved, n))
    first = os.path.join(saved, [n for n in names if "_2p_" in n][0])
    run(["diagnose_checkpoints.py", first, "--refits", "1", "--variant-refits", "1"])
    with open(first[:-4] + "_diagnosis.csv") as f:
        diag = list(csv.DictReader(f))
    logged = {}
    for n in names:
        count = n.split("_")[2][:-1]
        logged.update({(t, count): float(v) for t, v, _ in rows(os.path.join(saved, n))})
    scored = [r for r in diag if r["measure"] == "saved_policy"]
    assert len(scored) == 2 * 3
    for r in scored:
        assert abs(float(r["value"]) - logged[(r["t"], r["players"])]) < 1e-9
    assert sum(r["measure"] == "done" for r in diag) == 2
    measures = {r["measure"] for r in diag}
    assert {"current_strategy", "refit", "refit_loss", "memory_share"} <= measures
