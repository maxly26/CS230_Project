import argparse
import csv
import glob
import json
import os
import re
from collections import defaultdict

import numpy as np

if os.path.isdir(os.path.join("results", "runs")):
    RESULTS = os.path.join("results", "runs")
else:
    RESULTS = "results"

try:
    from scipy import stats
except ImportError:
    stats = None


def read_run(csv_path):
    with open(csv_path) as f:
        rows = list(csv.DictReader(f))
    it = np.array([int(r["iteration"]) for r in rows])
    nc = np.array([float(r["nash_conv"]) for r in rows])
    secs = np.array([float(r["wall_seconds"] or "nan") for r in rows])
    val = np.array([float(r.get("adv_val_loss") or "nan") for r in rows])
    settings = {}
    json_path = csv_path.replace(".csv", ".json")
    if os.path.exists(json_path):
        with open(json_path) as f:
            settings = json.load(f)
    return dict(iteration=it, nash_conv=nc, wall_seconds=secs, adv_val_loss=val, settings=settings)


def evaluated_players(group):
    match = re.match(r".+?_(\d+)p_", group)
    return int(match.group(1)) if match else None


def load_groups(pattern=None, root=None):
    if root is None:
        root = RESULTS
    groups = defaultdict(dict)
    for path in sorted(glob.glob(f"{root}/*.csv")):
        name = os.path.basename(path)[:-4]
        match = re.match(r"(.+)_seed(\d+)$", name)
        if not match:
            continue
        group, seed = match.group(1), int(match.group(2))
        if pattern and not re.search(pattern, group):
            continue
        run = read_run(path)
        if len(run["iteration"]):
            groups[group][seed] = run
    return groups


def t_halfwidth(values, level=0.95):
    n = len(values)
    if n < 2 or stats is None:
        return float("nan")
    return float(stats.t.ppf(0.5 + level / 2, n - 1) * np.std(values, ddof=1) / np.sqrt(n))


def summarize_group(group, seeds, window):
    lo, hi = window
    per_seed, flags = [], []
    checkpoint_sets = set()
    for seed, run in sorted(seeds.items()):
        it, nc = run["iteration"], run["nash_conv"]
        inside = (it >= lo) & (it <= hi)
        if it.max() < hi:
            flags.append(f"seed{seed} stops at {it.max()}")
        checkpoint_sets.add(tuple(it[inside]))
        if not inside.any():
            continue
        per_seed.append(dict(seed=seed, window_mean=nc[inside].mean(),
                             within_sd=nc[inside].std(ddof=1) if inside.sum() > 1 else 0.0,
                             checkpoints=int(inside.sum()), final=nc[-1],
                             final_iteration=int(it[-1]), wall=run["wall_seconds"][-1],
                             val=np.nanmean(run["adv_val_loss"][inside])
                             if np.isfinite(run["adv_val_loss"][inside]).any() else np.nan))
    if len(checkpoint_sets) > 1:
        flags.append("seeds have different checkpoints in the window")
    if not per_seed:
        return None
    means = np.array([s["window_mean"] for s in per_seed])
    finals = np.array([s["final"] for s in per_seed])
    settings = next(iter(seeds.values()))["settings"]
    n_eval = evaluated_players(group)
    trained = settings.get("players")
    if isinstance(trained, int):
        trained = [trained]
    seen = "?" if trained is None or n_eval is None else ("seen" if n_eval in trained else "unseen")
    if len(per_seed) < 5:
        flags.append(f"{len(per_seed)} seeds")
    return dict(group=group, seen=seen, n=len(per_seed), mean=means.mean(),
                sd=means.std(ddof=1) if len(means) > 1 else float("nan"),
                ci=t_halfwidth(means), final_mean=finals.mean(),
                final_sd=finals.std(ddof=1) if len(finals) > 1 else float("nan"),
                within_sd=float(np.mean([s["within_sd"] for s in per_seed])),
                checkpoints=per_seed[0]["checkpoints"],
                wall_hours=float(np.nanmean([s["wall"] for s in per_seed])) / 3600,
                val=float(np.nanmean([s["val"] for s in per_seed]))
                if any(np.isfinite(s["val"]) for s in per_seed) else float("nan"),
                params=settings.get("num_params"), per_seed=per_seed, flags=flags)


def markdown(rows, window):
    lines = [f"Window: iterations {window[0]}-{window[1]}. `mean ± sd` = over seeds of each seed's "
             "window mean; `95% CI` = t interval on that mean; `within` = average over seeds of the "
             "SD across checkpoints inside one run; `final` = last checkpoint, mean ± sd over seeds.",
             "",
             "| group | eval | seeds | window mean ± sd | 95% CI ± | within-run sd | final mean ± sd "
             "| adv val MSE | params | train h | notes |",
             "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|"]

    def fmt(x, d=3):
        if x is None or not np.isfinite(x):
            return ""
        return f"{x:.{d}f}"

    for r in rows:
        lines.append(f"| `{r['group']}` | {r['seen']} | {r['n']} | {fmt(r['mean'])} ± {fmt(r['sd'])} "
                     f"| {fmt(r['ci'])} | {fmt(r['within_sd'])} | {fmt(r['final_mean'])} ± "
                     f"{fmt(r['final_sd'])} | {fmt(r['val'], 5)} | {r['params'] or ''} "
                     f"| {fmt(r['wall_hours'], 1)} | {'; '.join(r['flags'])} |")
    return "\n".join(lines)


def compare(a, b):
    x = np.array([s["window_mean"] for s in a["per_seed"]])
    y = np.array([s["window_mean"] for s in b["per_seed"]])
    diff = y.mean() - x.mean()
    text = (f"{b['group']} minus {a['group']}: {diff:+.4f} "
            f"({y.mean():.4f} vs {x.mean():.4f}; n = {len(y)} vs {len(x)} seeds)")
    if stats is not None and len(x) > 1 and len(y) > 1:
        res = stats.ttest_ind(y, x, equal_var=False)
        text += f", Welch t = {res.statistic:.2f}, p = {res.pvalue:.3g}"
    return text


def plot_curves(groups, rows, path, title=None):
    import plot_results
    runs = {}
    methods = []
    for r in rows:
        game, n, method = plot_results.H.split_group(r["group"])
        seeds = []
        for seed in sorted(groups[r["group"]]):
            run = groups[r["group"]][seed]
            seeds.append((run["iteration"], run["nash_conv"], run["wall_seconds"]))
        runs.setdefault(f"{game}_{n}p", {})[method] = seeds
        if method not in methods:
            methods.append(method)
    plot_results.experiment_figure(runs, methods, path, title or "Exploitability during training")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--match", help="regex on the group name (file name without _seedN)")
    ap.add_argument("--window", type=int, nargs=2, default=[151, 200])
    ap.add_argument("--out", help="also write the Markdown table here (and a .csv next to it)")
    ap.add_argument("--curves", help="plot per-seed learning curves of the matched groups here")
    ap.add_argument("--title", help="title of the --curves figure")
    ap.add_argument("--compare", nargs=2, metavar=("A", "B"),
                    help="exact group names: Welch t-test of B vs A on per-seed window means")
    ap.add_argument("--root", default=RESULTS)
    args = ap.parse_args()

    if args.compare:
        groups = load_groups(root=args.root)
        a, b = (summarize_group(g, groups[g], args.window) for g in args.compare)
        print(compare(a, b))
        return
    groups = load_groups(args.match, args.root)
    rows = [r for r in (summarize_group(g, s, args.window) for g, s in sorted(groups.items())) if r]
    table = markdown(rows, args.window)
    print(table)
    if args.out:
        with open(args.out, "w") as f:
            f.write(table + "\n")
        with open(args.out.rsplit(".", 1)[0] + ".csv", "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["group", "eval", "seed", "window_mean", "within_sd", "checkpoints",
                             "final", "final_iteration", "wall_seconds", "params"])
            for r in rows:
                for s in r["per_seed"]:
                    writer.writerow([r["group"], r["seen"], s["seed"], s["window_mean"],
                                     s["within_sd"], s["checkpoints"], s["final"],
                                     s["final_iteration"], s["wall"], r["params"]])
        print(f"Saved {args.out} (and per-seed rows in the .csv)")
    if args.curves and rows:
        plot_curves(groups, rows, args.curves, args.title)


if __name__ == "__main__":
    main()
