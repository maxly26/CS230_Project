import argparse
import csv
import datetime
import os
import subprocess
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import ablation_betting as ab

SCRIPT = "farmshare/ablation_cpu.sbatch"
LOG = "logs/submit_ablation.tsv"
ITERATIONS = 200
GROUPS = [("B_transformer", [2, 4], "transformer"), ("B_tokenmlp", [2, 4], "tokenmlp"),
          ("A_transformer", [2], "transformer"), ("A_tokenmlp", [2], "tokenmlp")]


def runs():
    for group, caps, model in GROUPS:
        for encoding in ab.ENCODINGS:
            for seed in range(5):
                name = f"abl_{group[0]}_{model}_{encoding}_s{seed}"
                args = ["train", "--model", model, "--encoding", encoding,
                        "--train-caps", *map(str, caps), "--seed", str(seed)]
                paths = [os.path.join(ab.OUT_DIR, ab.run_name(c, model, encoding, caps, seed) + ".csv")
                         for c in ab.EVAL_CAPS]
                yield group, name, args, paths


def complete(paths):
    if not all(os.path.exists(p) for p in paths):
        return False
    if not os.path.exists(paths[0].replace(".csv", ".policy.weights.h5")):
        return False
    for p in paths:
        with open(p) as f:
            rows = list(csv.DictReader(f))
        if not rows or int(rows[-1]["iteration"]) != ITERATIONS:
            return False
    return True


def live_names():
    try:
        out = subprocess.run(["squeue", "-h", "-u", os.environ.get("USER", ""), "-O", "name:100"],
                             capture_output=True, text=True, check=True).stdout
    except (OSError, subprocess.CalledProcessError):
        return None
    return {line.strip() for line in out.splitlines() if line.strip()}


def main():
    ap = argparse.ArgumentParser(description='ABLATION EXPERIMENT: idempotent submission of the ablation_betting.py runs (100 runs).')
    ap.add_argument("groups", nargs="*", help="groups to show/submit (default: all)")
    ap.add_argument("--submit", action="store_true")
    opts = ap.parse_args()
    known = [g for g, _, _ in GROUPS]
    bad = [g for g in opts.groups if g not in known]
    if bad:
        sys.exit(f"unknown group(s) {bad}; choose from {known}")
    wanted = [r for r in runs() if not opts.groups or r[0] in opts.groups]
    live = live_names()
    if live is None:
        print("NOTE: squeue is not available here (not on FarmShare?): queued jobs cannot be seen.")
        if opts.submit:
            sys.exit("Refusing to submit without the scheduler state. Run this on FarmShare.")
    os.makedirs("logs", exist_ok=True)
    counts = {}
    for group, name, args, paths in wanted:
        if complete(paths):
            status, job = "complete", "-"
        elif live is not None and name in live:
            status, job = "live", "-"
        else:
            status = "partial" if any(os.path.exists(p) for p in paths) else "missing"
            job = "-"
            if opts.submit:
                out = subprocess.run(["sbatch", "--parsable", f"--job-name={name}", SCRIPT, *args],
                                     capture_output=True, text=True)
                if out.returncode != 0:
                    sys.exit(f"sbatch failed for {name}:\n{out.stderr}")
                job = out.stdout.strip().split(";")[0]
                with open(LOG, "a", newline="") as f:
                    csv.writer(f, delimiter="\t").writerow(
                        [datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
                         job, group, name, " ".join(args)])
                status = f"submitted ({status})"
        counts[status.split(" ")[0]] = counts.get(status.split(" ")[0], 0) + 1
        print(f"{group:14} {name:38} {status:22} {job}")
    print("\nsummary: " + ", ".join(f"{k} {v}" for k, v in sorted(counts.items())))
    if not opts.submit and (counts.get("missing") or counts.get("partial")):
        print("nothing submitted (add --submit)")


if __name__ == "__main__":
    main()
