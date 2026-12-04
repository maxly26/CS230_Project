import argparse
import glob
import os
import re

import numpy as np

import summarize

ARMS = {"A": "", "B": " --relations wagersource",
        "C": " --relations wagersource bettorhistory",
        "D": " --relations wagersource bettorcontrol"}
COMMON = ("--iterations 200 --train-steps 1000 --tokens relative --eval-every 5 "
          "--model transformer --lr 0.003 --wager-relative")
CELLS = [("leduc_poker 2p", "--game leduc_poker", "results/length", "results/bettor_links"),
         ("leduc_long 2p", "--game leduc_long", "results/length", "results/bettor_links"),
         ("leduc_poker 3p (shared)", "--game leduc_poker --players 3 --shared",
          "results/bettor_links", "results/bettor_links")]
COMPARISONS = [("C", "B", "primary: bettor-history link"), ("B", "A", "wager-source link"),
               ("C", "D", "bettor-history vs matched control")]
FIGURE = os.path.join("figures", "leduc_wager", "10_bettor_links.png")
TITLES = {"leduc_poker 2p": "2-player Leduc",
          "leduc_long 2p": "2-player Leduc, longer betting",
          "leduc_poker 3p (shared)": "3-player Leduc (one network for all seats)"}


def load(folder, group):
    seeds = {}
    for path in sorted(glob.glob(os.path.join(folder, f"{group}_seed*.csv"))):
        m = re.match(re.escape(group) + r"_seed(\d+)\.csv$", os.path.basename(path))
        if m:
            run = summarize.read_run(path)
            if len(run["iteration"]):
                seeds[int(m.group(1))] = run
    return seeds


def welch(x, y):
    from scipy import stats
    diff = y.mean() - x.mean()
    vx, vy = x.var(ddof=1) / len(x), y.var(ddof=1) / len(y)
    df = (vx + vy) ** 2 / (vx ** 2 / (len(x) - 1) + vy ** 2 / (len(y) - 1))
    half = stats.t.ppf(0.975, df) * np.sqrt(vx + vy)
    return diff, half, stats.ttest_ind(y, x, equal_var=False).pvalue


def holm(pvalues):
    order = np.argsort(pvalues)
    adjusted, running = [None] * len(pvalues), 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (len(pvalues) - rank) * pvalues[i]))
        adjusted[i] = running
    return adjusted


def plot(panels, path=FIGURE):
    import plot_helpers as H
    import matplotlib.pyplot as plt
    colors = {"A": H.GREEN, "B": H.YELLOW, "C": H.PURPLE, "D": H.BAR_GRAY}
    keys = ["A: no links (the wager-encoding transformer)",
            "B: + a link to the bet being faced",
            "C: B + a link to what that bettor did just before betting",
            "D: B + a control link of the same size, pointing elsewhere"]
    ticks = ["A\nno links", "B\n+ bet faced", "C\n+ bettor's\nearlier action", "D\n+ control\nlink"]
    H.setup()
    fig, axes = plt.subplots(1, len(panels), figsize=(5.4 * len(panels), 5.8))
    others = []
    counts = set()
    for ax, (label, scores) in zip(axes, panels):
        name = TITLES.get(label, label)
        tops = []
        for i, arm in enumerate(ARMS):
            tops.append(H.draw_bar(ax, i, scores[arm], colors[arm], width=0.62))
            counts.add(len(scores[arm]))
        highest = max(tops)
        text, clear = H.change_text(scores["B"], scores["C"])
        y = max(tops[1], tops[2]) + highest * 0.09
        color = H.INK if clear else H.GRAY
        ax.plot([1, 1, 2, 2], [y - highest * 0.02, y, y, y - highest * 0.02], color=color, lw=1)
        ax.text(1.5, y + highest * 0.015, text, ha="center", va="bottom", fontsize=9.5, color=color,
                fontweight="bold" if clear else "normal")
        ax.set_ylim(0, (y + highest * 0.17) * 1.08)
        ax.set_xticks(range(len(ARMS)))
        ax.set_xticklabels(ticks)
        ax.tick_params(axis="x", length=0)
        ax.set_xlim(-0.6, len(ARMS) - 0.4)
        H.grid(ax)
        ax.set_title(name, pad=10)
        others.append(f"{name}: B vs A {H.p_text(H.p_value(scores['A'], scores['B']))}, "
                      f"C vs D {H.p_text(H.p_value(scores['D'], scores['C']))}")
    axes[0].set_ylabel(H.EXPLOIT_LONG)
    H.color_key(fig, keys, [colors[arm] for arm in ARMS], loc="upper left", anchor=(0.01, 1.0),
                ncol=2)
    fig.tight_layout(rect=(0, 0, 1, 0.86), w_pad=3)
    if len(counts) == 1:
        seeds_text = f"{min(counts)} seeds per bar"
    else:
        seeds_text = f"{min(counts)}-{max(counts)} seeds per bar"
    H.title(fig, "Pointing attention at the bettor doesn't help: no link makes a clear difference "
            "in any game",
            f"Leduc poker, transformer with the wager encoding, {seeds_text}. Note the different "
            "scales. Bracket: the planned comparison, C vs B.")
    H.footnote(fig, H.SCORE_NOTE + " Other comparisons: " + "; ".join(others) + ".")
    H.save(fig, path)


def main():
    ap = argparse.ArgumentParser(description="Scores of the bettor-link ablation, one table per game (run on the laptop after a pull).")
    ap.add_argument("--window", type=int, nargs=2, default=[151, 200])
    ap.add_argument("--plot", action="store_true", help=f"also draw {FIGURE}")
    args = ap.parse_args()
    from run import planned_outputs
    panels = []
    for label, game_args, folder_a, folder in CELLS:
        rows = {}
        for arm, flag in ARMS.items():
            out = folder_a if arm == "A" else folder
            path = planned_outputs(f"{game_args} {COMMON}{flag} --results-dir {out} --seed 0"
                                   .split())[-1]
            group = os.path.basename(path)[:-len("_seed0.csv")]
            seeds = load(out, group)
            if seeds:
                rows[arm] = summarize.summarize_group(group, seeds, args.window)
        if not rows:
            continue
        if all(rows.get(arm) for arm in ARMS):
            scores = {}
            for arm in ARMS:
                scores[arm] = np.array([s["window_mean"] for s in rows[arm]["per_seed"]])
            panels.append((label, scores))
        print(f"\n## {label}  (window {args.window[0]}-{args.window[1]}, lower is better)\n")
        print("| arm | seeds | mean ± sd | 95% CI ± | params | notes |\n|---|---:|---:|---:|---:|---|")
        for arm, r in rows.items():
            if r:
                print(f"| {arm} | {r['n']} | {r['mean']:.4f} ± {r['sd']:.4f} | {r['ci']:.4f} | "
                      f"{r['params']} | {'; '.join(r['flags'])} |")
        done = [(y, x, why) for y, x, why in COMPARISONS
                if rows.get(x) and rows.get(y) and rows[x]["n"] > 1 and rows[y]["n"] > 1]
        if not done:
            continue
        stats_ = []
        for y, x, why in done:
            a = np.array([s["window_mean"] for s in rows[x]["per_seed"]])
            b = np.array([s["window_mean"] for s in rows[y]["per_seed"]])
            stats_.append(welch(a, b))
        adjusted = holm([p for _, _, p in stats_])
        print("\n| comparison | difference (95% CI) | p (Welch) | p (Holm, this game) |\n"
              "|---|---:|---:|---:|")
        for (y, x, why), (diff, half, p), ph in zip(done, stats_, adjusted):
            print(f"| {y} − {x} ({why}) | {diff:+.4f} ± {half:.4f} | {p:.3g} | {ph:.3g} |")
        if len(done) < 3:
            print(f"\n(only {len(done)} of 3 comparisons have data; Holm uses those)")
    if args.plot:
        if panels:
            plot(panels)
        else:
            print("no game has all four arms yet, so no figure")


if __name__ == "__main__":
    main()
