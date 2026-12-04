import argparse
import csv
import datetime
import hashlib
import socket
import os
import re
import shlex
import subprocess
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from run import planned_outputs

JOB_SCRIPT = os.environ.get("JOB_SCRIPT", "farmshare/train_cpu.sbatch")
LOG = "logs/submit_manifest.tsv"
OLD_LOGS = ["logs/phase3_jobs.txt"]

KUHN = "--game kuhn_poker --iterations 200 --train-steps 1000 --tokens relative"
LEDUC = ("--game leduc_poker --iterations 200 --train-steps 1000 --tokens relative "
         "--players 2 4 --eval-players 3 --no-eval 4 --eval-every 10")
TRANSFORMER, TOKENMLP = "--model transformer --lr 0.003", "--model tokenmlp --lr 0.001"
LEDUC_ABSOLUTE = LEDUC.replace("--tokens relative", "--tokens absolute")
DIAG_DIR = "results/diag_wager"
LENGTH_DIR = "results/length"
DIAG_CHECKPOINTS = "100 150 160 170 180 190 200 210 220 230 250 270 300"
DIAG_GROUPS = {"wager_diag", "wager_diag_s34"}
DIAG_SCRIPT = "farmshare/diagnose_cpu.sbatch"

BETTOR_DIR = "results/bettor_links"
BETTOR_COMMON = ("--iterations 200 --train-steps 1000 --tokens relative --eval-every 5 "
                 f"{TRANSFORMER} --wager-relative")
BETTOR_ARMS = [("A", ""), ("B", " --relations wagersource"),
               ("C", " --relations wagersource bettorhistory"),
               ("D", " --relations wagersource bettorcontrol")]


LEDUC_CELLS = [("relative transformer", TRANSFORMER, ""),
               ("wager transformer", TRANSFORMER, " --wager-relative"),
               ("relative tokenmlp", TOKENMLP, ""),
               ("wager tokenmlp", TOKENMLP, " --wager-relative")]


def runs():
    out = []
    for s in range(5):
        for players, ev in (("2 3", "4"), ("2 4", "3")):
            out.append(("e2b", f"uniform-mixing lr3e-4 {players.replace(' ', '+')}->{ev}", s,
                        f"{KUHN} --model transformer --lr 0.0003 --mixing uniform "
                        f"--players {players} --eval-players {ev}"))
    leduc_cells = LEDUC_CELLS
    for group, seeds in (("leduc_wager", (0, 1, 2)), ("leduc_wager_s34", (3, 4))):
        for s in seeds:
            for cell, model, flag in leduc_cells:
                out.append((group, f"leduc 2+4->3 {cell}", s, f"{LEDUC} {model}{flag}"))
    for s in range(5):
        for cell, model in (("buckets transformer", TRANSFORMER), ("buckets tokenmlp", TOKENMLP)):
            out.append(("kuhn_buckets", f"kuhn 2+3->4 {cell}", s,
                        f"{KUHN} {model} --card-buckets --players 2 3 --eval-players 4"))
    for s in range(5):
        for cell, model in (("wager transformer", TRANSFORMER), ("wager tokenmlp", TOKENMLP)):
            out.append(("kuhn_wager", f"kuhn 2+3->4 {cell}", s,
                        f"{KUHN} {model} --wager-relative --players 2 3 --eval-players 4"))
    for s in (0, 1, 2):
        for cell, flag in (("wager transformer", " --wager-relative"), ("relative transformer", "")):
            out.append(("wager_diag", f"leduc 2+4->3 {cell}, 300 it + checkpoints", s,
                        LEDUC.replace("--iterations 200", "--iterations 300")
                        + f" {TRANSFORMER}{flag} --save-checkpoints {DIAG_CHECKPOINTS} "
                          f"--results-dir {DIAG_DIR}"))
    for s in (0, 1, 2):
        out.append(("wager_lr", "leduc 2+4->3 wager transformer lr 0.001", s,
                    f"{LEDUC} --model transformer --lr 0.001 --wager-relative"))
    for s in range(5):
        for cell, flag in (("relative transformer", ""), ("wager transformer", " --wager-relative")):
            out.append(("wager_fix", f"leduc 2+4->3 {cell}, policy ens5 + lr decay", s,
                        f"{LEDUC} {TRANSFORMER}{flag} --policy-ensemble 5 --policy-lr-decay"))
    for s in range(5):
        out.append(("leduc_absolute", "leduc 2+4->3 absolute transformer", s,
                    f"{LEDUC_ABSOLUTE} {TRANSFORMER}"))
    for s in (0, 1, 2):
        out.append(("leduc_absolute_2p", "leduc 2->3 absolute transformer", s,
                    "--game leduc_poker --iterations 200 --train-steps 1000 --tokens absolute "
                    f"--players 2 --shared --eval-players 3 --no-eval 2 --eval-every 5 {TRANSFORMER}"))
    for s in range(5):
        for model in ("gru", "hybrid"):
            out.append(("wager_arch", f"leduc 2+4->3 wager {model}", s,
                        f"{LEDUC} --model {model} --lr 0.003 --wager-relative"))
            if s >= 3:
                out.append(("wager_arch", f"leduc 2+4->3 relative {model}", s,
                            f"{LEDUC} --model {model} --lr 0.003"))
    for s in (3, 4):
        for cell, flag in (("wager transformer", " --wager-relative"), ("relative transformer", "")):
            out.append(("wager_diag_s34", f"leduc 2+4->3 {cell}, 300 it + checkpoints", s,
                        LEDUC.replace("--iterations 200", "--iterations 300")
                        + f" {TRANSFORMER}{flag} --save-checkpoints {DIAG_CHECKPOINTS} "
                          f"--results-dir {DIAG_DIR}"))
    for s in range(5):
        for game in ("leduc_poker", "leduc_long", "leduc_long3"):
            for cell, model, flag in leduc_cells:
                out.append(("length", f"{game} 2p {cell}", s,
                            f"--game {game} --iterations 200 --train-steps 1000 --tokens relative "
                            f"--eval-every 5 {model}{flag} --results-dir {LENGTH_DIR}"))
    for s in range(5):
        for game in ("leduc_poker", "leduc_long"):
            for arm, flag in BETTOR_ARMS:
                folder = LENGTH_DIR if arm == "A" else BETTOR_DIR
                out.append(("bettor_links", f"{game} 2p arm {arm}", s,
                            f"--game {game} {BETTOR_COMMON}{flag} --results-dir {folder}"))
    for s in range(5):
        for arm, flag in BETTOR_ARMS:
            out.append(("bettor_links_3p", f"leduc_poker 3p shared arm {arm}", s,
                        f"--game leduc_poker --players 3 --shared {BETTOR_COMMON}{flag} "
                        f"--results-dir {BETTOR_DIR}"))
    return [(g, c, s, f"{a} --seed {s}") for g, c, s, a in out]


CODE_FILES = ["run.py", "deep_cfr.py", "tokenizer.py", "models.py", "games.py", "analyze.py",
              "diagnose_checkpoints.py", "farmshare/diagnose_cpu.sbatch",
              "farmshare/submit_manifest.py", "farmshare/train_cpu.sbatch",
              "tests/test_wager.py", "tests/test_tools.py", "tests/test_models.py",
              "tests/test_tokenizer.py", "tests/test_games.py", "research_analysis/build.py",
              "wager_links.py", "tests/test_bettor_links.py"]


def code_revision():
    h = hashlib.sha256()
    for path in CODE_FILES:
        with open(path, "rb") as f:
            h.update(path.encode() + b"\0" + f.read() + b"\0")
    try:
        head = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True,
                              text=True, check=True).stdout.strip()
        dirty = subprocess.run(["git", "status", "--porcelain", "--", *CODE_FILES],
                               capture_output=True, text=True, check=True).stdout.strip()
        head += "-dirty" if dirty else ""
    except (OSError, subprocess.CalledProcessError):
        head = "no-git"
    return f"git {head}, code sha256 {h.hexdigest()[:16]}"


REUSED = ([("leduc_wager", "leduc 2+4->3 relative transformer", s) for s in (0, 1, 2)]
          + [("bettor_links", f"{game} 2p arm A", s) for game in ("leduc_poker", "leduc_long")
             for s in range(5)])


def iterations_of(args):
    m = re.search(r"--iterations (\d+)", args)
    return int(m.group(1)) if m else 30


def csv_complete(path, iterations):
    if not os.path.exists(path):
        return False
    with open(path) as f:
        rows = list(csv.DictReader(f))
    return bool(rows) and int(rows[-1]["iteration"]) == iterations


def location_status(paths, iterations, token_model):
    present = [p for p in paths if os.path.exists(p)]
    if not present:
        return "missing"
    weights = paths[0].replace(".csv", ".policy.weights.h5")
    if all(csv_complete(p, iterations) for p in paths) and (not token_model or os.path.exists(weights)):
        return "complete"
    return "partial"


def retry_dirs(results_dir="results"):
    base = os.path.join(results_dir, "retry")
    if not os.path.isdir(base):
        return []
    return sorted(os.path.join(base, d) for d in os.listdir(base) if d.startswith("attempt"))


def find_status(base_paths, iterations, token_model, live_outputs):
    own = os.path.dirname(base_paths[0])
    status, where, job = "missing", base_paths, ""
    for d in [own] + retry_dirs(own):
        paths = [os.path.join(d, os.path.basename(p)) for p in base_paths]
        hit = next((live_outputs[os.path.normpath(p)] for p in paths
                    if os.path.normpath(p) in live_outputs), None)
        st = location_status(paths, iterations, token_model)
        if st == "complete":
            return "complete", paths, ""
        if hit:
            return f"live ({hit[1].lower()})", paths, hit[0]
        if st == "partial" and status == "missing":
            status, where = "partial", paths
    return status, where, job


def diagnosis_path(run_csv):
    return run_csv[:-4] + "_diagnosis.csv"


def diagnosis_complete(path, num_checkpoints):
    if not os.path.exists(path):
        return False
    with open(path) as f:
        return sum(r["measure"] == "done" for r in csv.DictReader(f)) >= num_checkpoints


def with_results_dir(args, results_dir):
    return f"{args} --results-dir {results_dir}" if results_dir != "results" else args


def scheduler_jobs():
    try:
        out = subprocess.run(["squeue", "-h", "-u", os.environ.get("USER", ""), "-o", "%i %T"],
                             capture_output=True, text=True, check=True).stdout
    except (OSError, subprocess.CalledProcessError):
        return None
    return dict(line.split() for line in out.splitlines() if line.strip())


def job_args(job_id, logged):
    try:
        out = subprocess.run(["scontrol", "show", "job", "-o", job_id], capture_output=True,
                             text=True, check=True).stdout
        m = re.search(r"Command=(\S+)\s(.*?)\s+WorkDir=", out)
        if m and m.group(1).endswith(".sbatch"):
            return m.group(2)
    except (OSError, subprocess.CalledProcessError):
        pass
    return logged.get(job_id)


def logged_commands():
    found = {}
    if os.path.exists(LOG):
        with open(LOG) as f:
            for row in csv.reader(f, delimiter="\t"):
                if len(row) >= 6:
                    found[row[1]] = row[5]
    for path in OLD_LOGS:
        if os.path.exists(path):
            with open(path) as f:
                for line in f:
                    parts = line.split(None, 2)
                    if len(parts) == 3:
                        found[parts[1]] = parts[2].strip()
    return found


def outputs_of(args):
    try:
        return planned_outputs(shlex.split(args))
    except SystemExit:
        return None


def main():
    parser = argparse.ArgumentParser(description='Idempotent submission of the requested runs, with a printed manifest.')
    parser.add_argument("groups", nargs="*", default=["all"],
                        help="groups to show/submit: e2b leduc_wager leduc_wager_s34 "
                             "kuhn_buckets kuhn_wager wager_diag wager_lr wager_fix leduc_absolute "
                             "leduc_absolute_2p wager_arch "
                             "wager_diag_s34 length bettor_links bettor_links_3p, or all")
    parser.add_argument("--submit", action="store_true", help="submit missing / partial runs")
    parser.add_argument("--preflight", action="store_true",
                        help="refuse to submit unless every reused run is complete and no run is "
                             "partial (an unexpected state worth looking at first)")
    opts = parser.parse_args()
    revision = code_revision()
    print(f"host {socket.gethostname()}  dir {os.getcwd()}  {revision}")
    wanted = [r for r in runs() if "all" in opts.groups or r[0] in opts.groups]
    if not wanted:
        parser.error("no run matches those groups")

    live = scheduler_jobs()
    if live is None:
        print("NOTE: squeue is not available here (not on FarmShare?): live jobs cannot be seen.")
        if opts.submit:
            sys.exit("Refusing to submit without the scheduler state. Run this on FarmShare.")
    logged = logged_commands()
    live_outputs = {}
    live_diagnoses = {}
    for job_id, state in (live or {}).items():
        args = job_args(job_id, logged)
        if args and args.split()[0].endswith(".csv"):
            live_diagnoses[os.path.normpath(args.split()[0])] = (job_id, state)
            continue
        for path in (outputs_of(args) or []) if args else []:
            live_outputs[os.path.normpath(path)] = (job_id, state)

    os.makedirs("logs", exist_ok=True)
    if opts.preflight:
        problems = []
        for group, cell, seed, args in wanted:
            paths = outputs_of(args)
            st = location_status(paths, iterations_of(args), True)
            live_here = any(os.path.normpath(p) in live_outputs for p in paths)
            if (group, cell, seed) in REUSED and st != "complete":
                problems.append(f"reused run not complete ({st}): {paths[-1]}")
            if st == "partial" and not live_here:
                problems.append(f"partial run with no live job: {paths[-1]}")
        if problems:
            sys.exit("PREFLIGHT FAILED, nothing submitted:\n  " + "\n  ".join(problems))
        print("preflight ok: the reused runs are complete and no run is partial")
    counts = {}
    print("\t".join(["group", "cell", "seed", "status", "output (evaluated count last)", "job id"]))
    for group, cell, seed, args in wanted:
        token_model = "--model mlp" not in args
        iterations = iterations_of(args)
        base_paths = outputs_of(args)
        if base_paths is None:
            sys.exit(f"run.py rejects these arguments: {args}")
        status, where, job = find_status(base_paths, iterations, token_model, live_outputs)
        own = os.path.dirname(base_paths[0])
        submit_args = args
        if status == "partial":
            k = 1
            while any(os.path.exists(os.path.join(own, "retry", f"attempt{k}",
                                                  os.path.basename(p))) for p in base_paths):
                k += 1
            submit_args = with_results_dir(args, os.path.join(own, "retry", f"attempt{k}"))
        if opts.submit and status in ("missing", "partial"):
            out = subprocess.run(["sbatch", "--parsable", JOB_SCRIPT, *shlex.split(submit_args)],
                                 capture_output=True, text=True)
            if out.returncode != 0:
                sys.exit(f"sbatch failed for {submit_args}:\n{out.stderr}")
            job = out.stdout.strip().split(";")[0]
            status = "submitted" + (" (retry)" if status == "partial" else "")
            with open(LOG, "a", newline="") as f:
                csv.writer(f, delimiter="\t").writerow(
                    [datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
                     job, group, cell, seed, submit_args, revision, os.getcwd()])
            if submit_args != args:
                where = outputs_of(submit_args)
        counts[status.split(" ")[0]] = counts.get(status.split(" ")[0], 0) + 1
        print("\t".join([group, cell, str(seed), status, where[-1], job or "-"]))
        if group in DIAG_GROUPS:
            run_csv = where[0]
            n_ckpt = len(re.search(r"--save-checkpoints ([\d ]+)", args).group(1).split())
            d_path = diagnosis_path(run_csv)
            d_live = live_diagnoses.get(os.path.normpath(run_csv))
            if diagnosis_complete(d_path, n_ckpt):
                d_status, d_job = "complete", ""
            elif d_live:
                d_status, d_job = f"live ({d_live[1].lower()})", d_live[0]
            else:
                d_status, d_job = "missing", ""
            if opts.submit and d_status == "missing" and (status == "complete" or job):
                dep = [] if status == "complete" else [f"--dependency=afterok:{job}"]
                out = subprocess.run(["sbatch", "--parsable", *dep, DIAG_SCRIPT, run_csv],
                                     capture_output=True, text=True)
                if out.returncode != 0:
                    sys.exit(f"sbatch failed for the diagnosis of {run_csv}:\n{out.stderr}")
                d_job = out.stdout.strip().split(";")[0]
                d_status = "submitted" + (f" (after {job})" if dep else "")
                with open(LOG, "a", newline="") as f:
                    csv.writer(f, delimiter="\t").writerow(
                        [datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
                         d_job, group, cell + " diagnosis", seed, run_csv, revision, os.getcwd()])
            print("\t".join([group, "  diagnosis", str(seed), d_status, d_path, d_job or "-"]))
    print("\nsummary: " + ", ".join(f"{k} {v}" for k, v in sorted(counts.items())))
    if not opts.submit and (counts.get("missing") or counts.get("partial")):
        print("nothing submitted (add --submit)")


if __name__ == "__main__":
    main()
