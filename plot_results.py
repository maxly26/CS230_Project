import argparse
import csv
import glob
import os
import re

import numpy as np
import matplotlib.pyplot as plt

import plot_helpers as H

LINESTYLES = ["-", (0, (5, 2)), (0, (1, 1.5))]
TIME_MARKS = [(0.01, "0.01 s"), (1, "1 s"), (60, "1 min"), (3600, "1 h"), (360000, "100 h")]


def players_of(game):
    return int(re.search(r"_(\d+)p$", game).group(1))


def game_order(game):
    return (game.split("_")[0], players_of(game))


def read_seed(path):
    iterations = []
    values = []
    seconds = []
    with open(path) as f:
        for row in csv.DictReader(f):
            iterations.append(int(row["iteration"]))
            values.append(float(row["nash_conv"]))
            seconds.append(float(row["wall_seconds"]))
    return np.array(iterations), np.array(values), np.array(seconds)


def load_runs(folder=None):
    if folder is None:
        folder = H.RUNS
    runs = {}
    for path in sorted(glob.glob(os.path.join(folder, "*.csv"))):
        name = os.path.basename(path)[:-4]
        name = re.sub(r"_seed\d+$", "", name)
        match = re.match(r"(.+?_\d+p)_(.+)", name)
        if match is None:
            continue
        game = match.group(1)
        method = match.group(2)
        seed = read_seed(path)
        if len(seed[0]) == 0:
            continue
        runs.setdefault(game, {}).setdefault(method, []).append(seed)
    return runs


def seed_scores(seeds):
    scores = []
    for iterations, values, _ in seeds:
        inside = (iterations >= H.WINDOW[0]) & (iterations <= H.WINDOW[1])
        if inside.any():
            scores.append(values[inside].mean())
        else:
            scores.append(values[-1])
    return np.array(scores)


def method_colors(methods):
    colors = {}
    i = 0
    for m in methods:
        if m == "tabular_cfr":
            colors[m] = (H.INK, "-")
        elif m == "random":
            colors[m] = (H.GRAY, (0, (1, 2)))
        else:
            colors[m] = (H.PALETTE[i % 8], LINESTYLES[(i // 8) % 3])
            i += 1
    return colors


def time_axis(ax):
    ax.set_xscale("log")
    low, high = ax.get_xlim()
    ticks = []
    names = []
    for value, name in TIME_MARKS:
        if low <= value <= high:
            ticks.append(value)
            names.append(name)
    ax.set_xticks(ticks)
    ax.set_xticklabels(names)
    ax.minorticks_off()


def print_table(runs, games, methods):
    width = max(len(m) for m in methods) + 2
    print(f"{'game':<16}{'method':<{width}}{'seeds':>6}{'iters':>7}   score 151-200 (mean ± sd over seeds)")
    for game in games:
        for m in methods:
            if m not in runs[game] or m == "random":
                continue
            seeds = runs[game][m]
            n = min(len(s[0]) for s in seeds)
            last = seeds[0][0][:n][-1]
            scores = seed_scores(seeds)
            spread = scores.std(ddof=1) if len(seeds) > 1 else 0
            print(f"{game:<16}{m:<{width}}{len(seeds):>6}{last:>7}   {scores.mean():.4f} ± {spread:.4f}")


def draw_scores(ax, runs_of_game, methods, colors, labels, random_value):
    shown = [m for m in methods if m in runs_of_game and m != "random"]
    scores = {}
    for m in shown:
        scores[m] = seed_scores(runs_of_game[m])
    shown.sort(key=lambda m: scores[m].mean())
    top = 0
    for y, m in enumerate(shown):
        top = max(top, H.draw_bar(ax, y, scores[m], colors[m][0], width=0.62, horizontal=True))
    names = []
    for m in shown:
        name = labels[m]
        if m != "tabular_cfr":
            count = len(scores[m])
            if count > 1:
                name += f"  ({count}\u00a0seeds)"
            else:
                name += "  (1\u00a0seed)"
        names.append(H.wrap(name, 46).replace("\u00a0", " "))
    ax.set_yticks(range(len(shown)))
    ax.set_yticklabels(names, fontsize=9.5)
    ax.set_ylim(len(shown) - 0.4, -0.6)
    ax.tick_params(axis="y", length=0)
    right = top * 1.18
    if random_value is not None and random_value <= top * 2.5:
        ax.axvline(random_value, color=H.GRAY, lw=1, ls=(0, (1, 2)))
        ax.text(random_value, -0.55, f" random play\n {random_value:.2f}", ha="left", va="top",
                fontsize=8.5, color=H.GRAY)
        right = max(right, random_value * 1.25)
    ax.set_xlim(0, right)
    H.grid(ax, "x")
    ax.set_xlabel("Score: exploitability, average of iterations 151-200\n(lower is better)")
    return scores


def draw_curves(ax, runs_of_game, methods, colors, labels, random_value, use_time=False):
    shown = [m for m in methods if m in runs_of_game and m != "random"]
    low = None
    high = None
    for m in shown:
        seeds = runs_of_game[m]
        n = min(len(s[0]) for s in seeds)
        iterations = seeds[0][0][:n]
        matrix = np.array([s[1][:n] for s in seeds])
        seconds = np.array([s[2][:n] for s in seeds]).mean(axis=0)
        color, style = colors[m]
        x = seconds if use_time else iterations
        lw = 1.6 if m == "tabular_cfr" else 2.0
        band = len(seeds) > 1 and len(shown) <= 4
        H.curve(ax, x, matrix, color, ls=style, lw=lw, band=band)
        if band:
            data_low, data_high = matrix.min(), matrix.max()
        else:
            data_low, data_high = matrix.mean(axis=0).min(), matrix.mean(axis=0).max()
        if low is None or data_low < low:
            low = data_low
        if high is None or data_high > high:
            high = data_high
    H.grid(ax)
    if random_value is not None:
        H.random_hline(ax, random_value)
        high = max(high, random_value)
    ax.set_ylim(max(low * 0.7, 1e-4), high * 1.6)
    H.plain_log(ax)
    if use_time:
        time_axis(ax)
        ax.set_xlabel("Training time (log scale)")
    else:
        H.shade_window(ax)
        ax.set_xlabel("CFR iteration")
        ax.set_ylabel("Exploitability (log scale)")


def experiment_figure(runs, methods, out, title, subtitle=None, show_time=False):
    H.setup()
    games = sorted(runs, key=game_order)
    colors = method_colors(methods)
    randoms = H.random_play()
    heights = []
    for game in games:
        count = len([m for m in methods if m in runs[game] and m != "random"])
        heights.append(max(3.9, 0.5 * count + 1.6))
    columns = 3 if show_time else 2
    ratios = [1.25, 1, 0.8] if show_time else [1.25, 1]
    width = 19 if show_time else 16
    fig, axes = plt.subplots(len(games), columns, figsize=(width, sum(heights) + 0.9 * len(games)),
                             squeeze=False, gridspec_kw={"height_ratios": heights,
                                                         "width_ratios": ratios})
    for row, game in zip(axes, games):
        present = [m for m in methods if m in runs[game]]
        labels, caption = H.legend_labels(present, players_of(game))
        random_value = randoms.get(game)
        if random_value is None and "random" in runs[game]:
            random_value = float(runs[game]["random"][0][1][0])
        draw_scores(row[0], runs[game], methods, colors, labels, random_value)
        draw_curves(row[1], runs[game], methods, colors, labels, random_value)
        pad = 10
        if caption:
            caption = H.wrap("All runs: " + caption, 80)
            pad = 12 + 13 * len(caption.split("\n"))
            row[0].text(0, 1.02, caption, transform=row[0].transAxes, fontsize=9.5,
                        color=H.GRAY, va="bottom")
        row[0].set_title(H.game_title(game), pad=pad)
        row[1].set_title("During training (same colors)", fontweight="normal", color=H.GRAY,
                         pad=pad)
        if show_time:
            draw_curves(row[2], runs[game], methods, colors, labels, random_value, use_time=True)
            row[2].set_title("Against training time", fontweight="normal", color=H.GRAY, pad=pad)
    fig.tight_layout(h_pad=3.5, w_pad=3)
    if subtitle is None:
        subtitle = ("Left: each run's score, best at the top. Right: the same runs during "
                    "training (line = average of the seeds, band = best to worst seed).")
    H.title(fig, title, subtitle)
    H.footnote(fig, H.BASIC_NOTE + " Gray strip = the scored iterations 151-200. Dotted line "
               "= a player who picks actions at random.")
    H.save(fig, out)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--methods", nargs="+", help="only plot these methods (default: all)")
    parser.add_argument("--match", help="only plot methods whose name matches this pattern")
    parser.add_argument("--games", nargs="+", help="only plot these games, e.g. leduc_poker_3p (default: all)")
    parser.add_argument("--out", default=os.path.join(H.FIGURES, "experiments", "all_runs.png"))
    parser.add_argument("--title", default="Exploitability during training")
    parser.add_argument("--subtitle", default=None)
    parser.add_argument("--time", action="store_true", help="add a panel against training time")
    args = parser.parse_args()

    runs = load_runs()
    if args.games:
        runs = {g: m for g, m in runs.items() if g in args.games}
    if args.methods:
        runs = {g: {m: s for m, s in ms.items() if m in args.methods} for g, ms in runs.items()}
    if args.match:
        runs = {g: {m: s for m, s in ms.items() if re.search(args.match, f"{g}_{m}")}
                for g, ms in runs.items()}
    runs = {g: ms for g, ms in runs.items() if ms}
    if not runs:
        raise SystemExit("no runs matched")
    if args.methods:
        order = args.methods
    else:
        order = sorted({m for ms in runs.values() for m in ms})
    methods = [m for m in order if any(m in ms for ms in runs.values())]
    games = sorted(runs, key=game_order)
    print_table(runs, games, methods)
    experiment_figure(runs, methods, args.out, args.title, args.subtitle, args.time)


if __name__ == "__main__":
    main()
