import argparse
import csv
import glob
import os
import re
import time

SOURCE = "leduc_poker"
TARGET = "leduc_long"
ROOT = "results/length"
OUT = "results/length_transfer/transfer.csv"
FIELDS = ["kind", "trained_on", "played_in", "model", "wager", "seed", "nash_conv",
          "logged_final", "seconds", "weights"]


def runs(game):
    out = []
    for path in sorted(glob.glob(f"{ROOT}/{game}_2p_*_seed*.policy.weights.h5")):
        name = os.path.basename(path)
        m = re.match(rf"{game}_2p_(\w+?)_tokensrelative_.*?(_wager)?_seed(\d+)\.policy", name)
        if m:
            out.append((m.group(1), bool(m.group(2)), int(m.group(3)), path))
    return out


def logged_final(weights):
    with open(weights.replace(".policy.weights.h5", ".csv")) as f:
        return float(list(csv.DictReader(f))[-1]["nash_conv"])


def evaluate(out_path):
    import analyze
    import games
    from open_spiel.python import policy as policy_lib
    from open_spiel.python.algorithms import exploitability

    done = set()
    if os.path.exists(out_path):
        with open(out_path) as f:
            done = {(r["kind"], r["played_in"], r["weights"]) for r in csv.DictReader(f)}
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    new = not os.path.exists(out_path)
    f = open(out_path, "a", newline="")
    writer = csv.DictWriter(f, FIELDS)
    if new:
        writer.writeheader()

    def write(row):
        writer.writerow(row)
        f.flush()
        print(f"{row['kind']:9} {row['trained_on']:>11} -> {row['played_in']:11} {row['model']:11} "
              f"wager={row['wager']!s:5} seed {row['seed']}  NashConv {row['nash_conv']:.4f}"
              + (f"  (logged {row['logged_final']:.4f})" if row["logged_final"] != "" else "")
              + f"  [{row['seconds']:.0f}s]", flush=True)

    for game_name in (SOURCE, TARGET):
        if ("random", game_name, "") not in done:
            start = time.time()
            game = games.load(game_name, 2)
            nc = exploitability.nash_conv(game, policy_lib.UniformRandomPolicy(game))
            write(dict(kind="random", trained_on="", played_in=game_name, model="random",
                       wager="", seed="", nash_conv=nc, logged_final="",
                       seconds=time.time() - start, weights=""))

    jobs = ([("check", SOURCE, SOURCE, r) for r in runs(SOURCE)]
            + [("transfer", SOURCE, TARGET, r) for r in runs(SOURCE)]
            + [("reference", TARGET, TARGET, r) for r in runs(TARGET)])
    if not jobs:
        raise SystemExit(f"no saved networks found in {ROOT}")
    for kind, trained_on, played_in, (model, wager, seed, weights) in jobs:
        if (kind, played_in, weights) in done:
            continue
        start = time.time()
        solver, game, _ = analyze.load(weights, 2, game_name=played_in)
        nc = exploitability.nash_conv(game, solver.average_policy(game))
        same_game = trained_on == played_in
        write(dict(kind=kind, trained_on=trained_on, played_in=played_in, model=model,
                   wager=wager, seed=seed, nash_conv=nc,
                   logged_final=logged_final(weights) if same_game else "",
                   seconds=time.time() - start, weights=weights))
    f.close()

    with open(out_path) as f:
        rows = list(csv.DictReader(f))
    worst = max((abs(float(r["nash_conv"]) - float(r["logged_final"]))
                 for r in rows if r["logged_final"]), default=float("nan"))
    print(f"\nlargest |evaluated - logged| over the check and reference rows: {worst:.2e}")


def plot(out_path):
    import plot_helpers
    import plot_leduc_wager
    plot_helpers.setup()
    plot_leduc_wager.zero_shot_longer_betting(out_path)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Zero-shot transfer: play networks trained on 2-player Leduc in Leduc long, without retraining.")
    ap.add_argument("--out", default=OUT)
    ap.add_argument("--plot", action="store_true", help="only draw the figure from --out")
    opts = ap.parse_args()
    if opts.plot:
        plot(opts.out)
    else:
        evaluate(opts.out)
