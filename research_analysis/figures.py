import csv
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
os.chdir(ROOT)

import matplotlib.pyplot as plt
import plot_helpers as H

OUT = os.path.join(ROOT, "figures", "paper")
TABLES = os.path.join(HERE, "tables")
REL = "transformer_tokensrelative_train_steps1000_lr0.003"
ABS = "transformer_train_steps1000_lr0.003"
ARCH_GROUPS = [
    ("Transformer", REL, H.BLUE),
    ("Transformer with attention\nreplaced by a plain average", REL + "_mix-uniform", H.BAR_GRAY),
    ("Token MLP\n(no mixing between tokens)", "tokenmlp_tokensrelative_train_steps1000_lr0.001", H.BAR_GRAY),
    ("GRU (recurrent)", "gru_tokensrelative_train_steps1000_lr0.003", H.BAR_GRAY),
    ("GRU + transformer hybrid", "hybrid_tokensrelative_train_steps1000_lr0.003", H.BAR_GRAY),
    ("Flat MLP\n(all tokens concatenated)", "flatmlp_tokensrelative_train_steps1000_lr0.003", H.BAR_GRAY),
]

TABLE_SEEDS = {}


def seed_values():
    values = {}
    with open(os.path.join(TABLES, "experiment_inventory.csv")) as f:
        for row in csv.DictReader(f):
            if row["mean_nashconv_iterations_151_200"]:
                values.setdefault(row["experiment_name"], []).append(
                    float(row["mean_nashconv_iterations_151_200"]))
                TABLE_SEEDS.setdefault(row["experiment_name"], set()).add(int(row["seed"]))
    arrays = {}
    for name, numbers in values.items():
        arrays[name] = np.array(numbers)
    return arrays


def table_curves(group):
    runs = []
    for seed in sorted(TABLE_SEEDS.get(group, [])):
        path = os.path.join(H.RUNS, f"{group}_seed{seed}.csv")
        run = {}
        with open(path) as f:
            for row in csv.DictReader(f):
                run[int(row["iteration"])] = float(row["nash_conv"])
        runs.append(run)
    if len(runs) == 0:
        return None, None
    common = set(runs[0])
    for run in runs[1:]:
        common = common & set(run)
    iterations = sorted(common)
    matrix = np.array([[run[t] for t in iterations] for run in runs])
    return np.array(iterations), matrix


def save(fig, name):
    H.save(fig, os.path.join(OUT, name + ".png"), pdf=True)


def fig1(vals, rand):
    unseen = [("Trained on 2 & 3 players\ntested on 4", 4, "train2-3p"),
              ("Trained on 2 & 4 players\ntested on 3", 3, "train2-4p")]
    seen = [("Trained on\n2 & 3, tested on 2", 2, "train2-3p"),
            ("Trained on\n2 & 3, tested on 3", 3, "train2-3p"),
            ("Trained on\n2 & 4, tested on 2", 2, "train2-4p"),
            ("Trained on\n2 & 4, tested on 4", 4, "train2-4p"),
            ("Trained on 4 only,\ntested on 4", 4, "shared")]
    fig, axes = plt.subplots(1, 2, figsize=(15, 5.8), gridspec_kw={"width_ratios": [2, 4.4]})
    for ax, cases, name in [(axes[0], unseen, "a. Player counts the network never saw"),
                            (axes[1], seen, "b. Player counts it trained on (note the smaller scale)")]:
        labels = []
        data = []
        randoms = []
        for label, n, suffix in cases:
            labels.append(label)
            data.append([vals.get(f"kuhn_poker_{n}p_{ABS}_{suffix}"),
                         vals.get(f"kuhn_poker_{n}p_{REL}_{suffix}")])
            randoms.append(rand.get(f"kuhn_poker_{n}p"))
        if ax is not axes[0]:
            randoms = None
        H.grouped_bars(ax, labels, [H.ABSOLUTE_COLOR, H.RELATIVE_COLOR], data,
                       random_values=randoms)
        ax.set_title(name, pad=10)
    axes[0].set_ylabel(H.EXPLOIT_LONG)
    H.color_key(fig, ["Absolute tokens (cards and seats as fixed IDs)",
                      "Relative tokens (cards and seats relative to me)"],
                [H.ABSOLUTE_COLOR, H.RELATIVE_COLOR], loc="upper left", anchor=(0.01, 1.0))
    fig.tight_layout(rect=(0, 0, 1, 0.92), w_pad=3)
    H.title(fig, "Figure 1. Relative tokens are what let a network play a table size it never "
            "trained on",
            "Kuhn poker, transformer, 5 seeds per bar. On unseen player counts absolute tokens are "
            "near random play; on trained counts relative tokens cost a little. Brackets compare "
            "the two bars.")
    H.footnote(fig, H.SCORE_NOTE + " Dotted line = a player who picks actions at random.")
    save(fig, "fig1_encoding")


def fig2(vals):
    panels = [("a. Trained on 2 & 3 players,\n    tested on 4 (never seen)", 4, "train2-3p"),
              ("b. Trained on 2 & 4 players,\n    tested on 3 (never seen)", 3, "train2-4p"),
              ("c. Trained on 2 & 3 players,\n    tested on 3 (seen)", 3, "train2-3p")]
    fig = plt.figure(figsize=(15, 9.4))
    grid = fig.add_gridspec(2, 3, height_ratios=[1.45, 1], hspace=0.55, wspace=0.15, top=0.95,
                            bottom=0.08, left=0.14, right=0.98)
    top_axes = [fig.add_subplot(grid[0, k]) for k in range(3)]
    count = len(ARCH_GROUPS)
    for ax, (name, n, suffix) in zip(top_axes, panels):
        for i, (label, tag, color) in enumerate(ARCH_GROUPS):
            values = vals.get(f"kuhn_poker_{n}p_{tag}_{suffix}")
            if values is None:
                ax.text(0.01, i, "not run", va="center", fontsize=9.5, color=H.GRAY,
                        style="italic", transform=ax.get_yaxis_transform())
                continue
            seed_note = ""
            if len(values) != 5:
                seed_note = f"  ({len(values)} seeds)"
            H.draw_bar(ax, i, values, color, width=0.62, horizontal=True, suffix=seed_note)
        ax.set_yticks(range(count))
        if ax is top_axes[0]:
            ax.set_yticklabels([g[0] for g in ARCH_GROUPS], fontsize=10)
        else:
            ax.set_yticklabels([])
        ax.set_ylim(count - 0.4, -0.6)
        ax.tick_params(axis="y", length=0)
        ax.set_title(name, fontsize=11.5)
        ax.set_xlabel(H.EXPLOIT)
        H.grid(ax, "x")
        ax.set_xlim(0, ax.get_xlim()[1] * 1.45)
    ax = fig.add_subplot(grid[1, :])
    games = [("Kuhn, 2 players", "kuhn_poker_2p"), ("Kuhn, 3 players", "kuhn_poker_3p"),
             ("Kuhn, 4 players", "kuhn_poker_4p"), ("Leduc, 2 players", "leduc_poker_2p"),
             ("Leduc, 3 players", "leduc_poker_3p")]
    for i, (label, game) in enumerate(games):
        if game.endswith("4p"):
            transformer = vals.get(f"{game}_{ABS}_shared")
        else:
            transformer = vals.get(f"{game}_{ABS}")
        mlp = vals.get(f"{game}_mlp_train_steps1000")
        change = (mlp / transformer.mean() - 1) * 100
        H.draw_bar(ax, i, change, "#4a4a48", width=0.55, label=False)
        ax.text(i + 0.31, change.mean() / 2,
                f"{abs(change.mean()):.0f}% {'lower' if change.mean() < 0 else 'higher'}",
                ha="left", va="center", fontsize=10.5, color=H.INK, fontweight="bold")
    ax.axhline(0, color=H.INK, lw=0.9)
    ax.text(len(games) - 0.45, 1.5, "same as the transformer", ha="right", va="bottom",
            fontsize=9.5, color=H.GRAY)
    ax.set_xticks(range(len(games)))
    ax.set_xticklabels([g[0] for g in games])
    ax.tick_params(axis="x", length=0)
    ax.set_ylim(-50, 12)
    ax.set_xlim(-0.6, len(games) - 0.4)
    ax.set_ylabel("MLP's exploitability\ncompared with the transformer's")
    ax.set_yticks([-40, -30, -20, -10, 0, 10])
    ax.set_yticklabels(["-40%", "-30%", "-20%", "-10%", "0%", "+10%"])
    H.grid(ax)
    ax.set_title("d. Each model with its usual input, trained and tested on the same player "
                 "count: a plain MLP beats the transformer everywhere", fontsize=11.5)
    H.title(fig, "Figure 2. Attention is not needed for transfer: on identical inputs, a token "
            "MLP or GRU does as well as the transformer",
            "a-c: every model reads the same relative tokens (Kuhn poker), 5 seeds per bar unless "
            "marked. Only concatenating all tokens into one vector (flat MLP) clearly hurts.")
    H.footnote(fig, H.BASIC_NOTE + " d: MLP on OpenSpiel's standard input vs. transformer with "
               "absolute tokens; dot = one MLP seed.")
    save(fig, "fig2_architecture")


def fig3(vals):
    k4 = "kuhn_poker_4p_"
    rows = [
        ("Change the input", None),
        ("+ one token per player", f"{k4}{REL}_playertokens_train2-3p"),
        ("+ decision features (pot odds, opponents left)", f"{k4}{REL}_features_train2-3p"),
        ("+ both of the above", f"{k4}{REL}_playertokens_features_train2-3p"),
        ("Order-free tokens (no positions or seats)", f"{k4}{REL}_orderfree_train2-3p"),
        ("Order-free + one token per player", f"{k4}{REL}_orderfree_playertokens_train2-3p"),
        ("Actions carry their chip sizes", f"{k4}{REL}_chips_train2-3p"),
        ("Cards as strength buckets (best, 2nd, ...)", f"{k4}{REL}_buckets_train2-3p"),
        ("Change the attention", None),
        ("+ attention bias: who acted", f"{k4}{REL}_rel-actor_train2-3p"),
        ("+ attention bias: how long ago", f"{k4}{REL}_rel-distance_train2-3p"),
        ("+ both biases", f"{k4}{REL}_rel-actor-distance_train2-3p"),
        ("+ one attention query per action", f"{k4}{REL}_aq_train2-3p"),
        ("Remove the attention", None),
        ("Attention replaced by a plain average", f"{k4}{REL}_mix-uniform_train2-3p"),
        ("Token MLP (no mixing between tokens)",
         f"{k4}tokenmlp_tokensrelative_train_steps1000_lr0.001_train2-3p"),
    ]
    baseline = vals[f"{k4}{REL}_train2-3p"]
    fig = plt.figure(figsize=(15, 8.2))
    grid = fig.add_gridspec(2, 2, width_ratios=[1.35, 1], hspace=0.6, wspace=0.45, top=0.93,
                            bottom=0.08, left=0.24, right=0.98)
    ax = fig.add_subplot(grid[:, 0])
    ax.axvline(1, color=H.INK, lw=1, zorder=1)
    for y, (label, group) in enumerate(rows):
        if group is None:
            continue
        values = vals.get(group)
        if values is None:
            ax.text(0.02, y, "not run yet", va="center", fontsize=9.5, color=H.GRAY,
                    style="italic", transform=ax.get_yaxis_transform())
            continue
        ratio = values / baseline.mean()
        p = H.p_value(values, baseline)
        color = "#9c9c9c"
        if p < 0.05 and values.mean() < baseline.mean():
            color = H.BLUE
        elif p < 0.05:
            color = H.RED
        mean = ratio.mean()
        half = H.ci95(ratio)
        ax.plot([max(mean - half, 0.12), mean + half], [y, y], color=color, lw=2.2,
                solid_capstyle="round", alpha=0.55, zorder=2)
        ax.scatter(ratio, [y] * len(ratio), s=16, color=color, alpha=0.6, lw=0, zorder=3)
        ax.scatter([mean], [y], s=75, color=color, edgecolor="white", lw=1.5, zorder=4)
        ax.text(1.0, y, f"  {mean:.2f}×", transform=ax.get_yaxis_transform(), ha="left",
                va="center", fontsize=10, color=H.INK if color != "#9c9c9c" else H.GRAY)
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([r[0] for r in rows], fontsize=10)
    for tick, (_, group) in zip(ax.get_yticklabels(), rows):
        if group is None:
            tick.set_fontweight("bold")
    ax.set_ylim(len(rows) - 0.5, -0.7)
    ax.tick_params(axis="y", length=0)
    H.plain_log(ax, "x", ticks=[0.25, 0.5, 1, 2, 4, 8])
    ax.set_xlim(0.18, 12)
    ax.set_xticklabels(["0.25×", "0.5×", "1×", "2×", "4×", "8×"])
    H.grid(ax, "x")
    ax.set_xlabel("Exploitability compared with the plain transformer (log scale, 1× = same)")
    ax.text(0.97, -0.62, "← better", ha="right", va="center", fontsize=10, color=H.BLUE)
    ax.text(1.03, -0.62, "worse →", ha="left", va="center", fontsize=10, color=H.RED)
    ax.set_title("a. Tested on 4 players after training on 2 & 3: what changes help?", pad=18)
    handles = []
    for color, text in [(H.BLUE, "clearly better (p < 0.05)"), (H.RED, "clearly worse (p < 0.05)"),
                        ("#9c9c9c", "no clear difference")]:
        handles.append(plt.Line2D([], [], marker="o", ls="", color=color, ms=8, label=text))
    ax.legend(handles=handles, loc="lower right", fontsize=9.5)

    path = os.path.join(TABLES, "order_sensitivity.csv")
    if os.path.exists(path):
        with open(path) as f:
            order_rows = list(csv.DictReader(f))
        models = []
        for row in order_rows:
            if row["model"] not in models:
                models.append(row["model"])
        model_colors = {"Transformer": H.BLUE, "Token MLP": "#8a8a8a",
                        "Transformer, uniform mixing": "#c9c9c9"}
        for k, (column, name) in enumerate([
                ("nashconv_positions_shuffled", "b. Token order shuffled at test time"),
                ("nashconv_positions_removed", "c. Position information removed at test time")]):
            bx = fig.add_subplot(grid[k, 1])
            for j, model in enumerate(models):
                for i, n in enumerate((2, 3, 4)):
                    factors = []
                    for row in order_rows:
                        if row["model"] == model and int(row["players"]) == n:
                            factors.append(float(row[column]) / float(row["nashconv_final_reloaded"]))
                    factors = np.array(factors)
                    x = i + (j - (len(models) - 1) / 2) * 0.26
                    middle = np.exp(np.log(factors).mean())
                    bx.bar(x, middle, width=0.24, color=model_colors.get(model, H.GRAY), lw=0,
                           zorder=2, label=model if i == 0 else None)
                    bx.scatter(x + np.linspace(-0.06, 0.06, len(factors)), factors, s=10,
                               color=H.INK, alpha=0.5, lw=0, zorder=3)
            bx.axhline(1, color=H.INK, lw=0.9)
            H.plain_log(bx, ticks=[1, 2, 5, 10, 20, 50])
            bx.set_ylim(0.8, 70)
            bx.set_yticklabels(["1×", "2×", "5×", "10×", "20×", "50×"])
            bx.set_xticks([0, 1, 2])
            bx.set_xticklabels(["2 players\n(trained)", "3 players\n(trained)",
                                "4 players\n(never seen)"])
            bx.tick_params(axis="x", length=0)
            bx.set_ylabel("Exploitability vs.\nunchanged input")
            H.grid(bx)
            bx.set_title(name, pad=8)
            if k == 0:
                bx.legend(loc="upper left", fontsize=9.5)
    H.title(fig, "Figure 3. Most tweaks don't help on the unseen table size (card buckets do, "
            "player tokens hurt); every model relies on token order",
            "Kuhn poker, transformer with relative tokens unless stated. a: each point is the "
            "variant's score divided by the baseline's (1× = same).")
    H.footnote(fig, H.BASIC_NOTE + " a: big dot = mean over seeds, line = 95% interval, small "
               "dots = seeds; color from a Welch t-test against the baseline (unadjusted). b, c: "
               "the same trained networks with the input altered only at test time; bar = "
               "geometric mean over seeds, dot = one seed; a taller bar = the model relies more "
               "on token order.")
    save(fig, "fig3_ablations")


def fig4(vals, rand):
    series = [("Transformer,\nabsolute tokens", ABS), ("Transformer,\nrelative tokens", REL),
              ("Transformer,\nattention → average", REL + "_mix-uniform"),
              ("Token MLP", "tokenmlp_tokensrelative_train_steps1000_lr0.001"),
              ("GRU", "gru_tokensrelative_train_steps1000_lr0.003"),
              ("Flat MLP", "flatmlp_tokensrelative_train_steps1000_lr0.003")]
    rows = [("Tested on 4 players\n(never seen)", 4), ("Tested on 3 players\n(trained on)", 3)]
    fig, axes = plt.subplots(2, len(series), figsize=(17, 7), sharex=True, sharey=True)
    data = {}
    for _, n in rows:
        for _, tag in series:
            data[(n, tag)] = table_curves(f"kuhn_poker_{n}p_{tag}_train2-3p")
    for r, (row_label, n) in enumerate(rows):
        for c, (label, tag) in enumerate(series):
            ax = axes[r, c]
            ax.axvspan(H.WINDOW[0], H.WINDOW[1], color="#000000", alpha=0.05, lw=0)
            for _, other in series:
                iterations, matrix = data[(n, other)]
                if iterations is not None and other != tag:
                    ax.plot(iterations, matrix.mean(axis=0), color=H.LIGHT_GRAY, lw=1, zorder=1)
            iterations, matrix = data[(n, tag)]
            if iterations is not None:
                ax.fill_between(iterations, matrix.min(axis=0), matrix.max(axis=0),
                                color=H.BLUE, alpha=0.18, lw=0, zorder=2)
                ax.plot(iterations, matrix.mean(axis=0), color=H.BLUE, lw=2, zorder=3)
                score = vals.get(f"kuhn_poker_{n}p_{tag}_train2-3p")
                if score is not None:
                    ax.text(0.97, 0.04, f"score {score.mean():.2f}\n{len(matrix)} seeds",
                            transform=ax.transAxes, ha="right", va="bottom", fontsize=9.5)
            ax.axhline(rand[f"kuhn_poker_{n}p"], color=H.GRAY, lw=0.9, ls=(0, (1, 2)))
            if c == 0:
                ax.text(5, rand[f"kuhn_poker_{n}p"] * 1.08, "random play", fontsize=9,
                        color=H.GRAY)
                ax.set_ylabel(row_label + "\n\nExploitability")
            if r == 0:
                ax.set_title(label, fontsize=11.5)
            if r == 1:
                ax.set_xlabel("CFR iteration")
            H.grid(ax)
    H.plain_log(axes[0, 0], ticks=[0.05, 0.1, 0.2, 0.5, 1, 2, 5])
    axes[0, 0].set_ylim(0.03, 6)
    axes[0, 0].text(175, 5.2, "scored", ha="center", va="top", fontsize=8.5, color=H.GRAY)
    fig.tight_layout()
    H.title(fig, "Figure 4. Training curves: most models settle within about 25 iterations; "
            "absolute tokens never learn the unseen table size",
            "Kuhn poker, every model trained on 2 & 3 players. Blue = the model named above (line "
            "= average of the seeds, band = best to worst seed); gray = the other models.")
    H.footnote(fig, "Exploitability (NashConv) = how much a perfect opponent could win against "
               "the strategy; 0 = perfect play. Gray strip = iterations 151-200, where every "
               "score is measured. Log scale.")
    save(fig, "fig4_dynamics")


def fig5(vals):
    models = [("Transformer", "transformer_tokensrelative_train_steps1000_lr0.003", "-"),
              ("Token MLP", "tokenmlp_tokensrelative_train_steps1000_lr0.001", (0, (4, 2)))]
    fig, axes = plt.subplots(2, 2, figsize=(15, 9.6), gridspec_kw={"width_ratios": [1, 1.5]})
    counts = set()
    for row, (n, name) in enumerate([(3, "Tested on 3 players (never seen)"),
                                     (2, "Tested on 2 players (trained on)")]):
        ax = axes[row, 0]
        data = []
        for _, tag, _ in models:
            data.append([vals.get(f"leduc_poker_{n}p_{tag}_train2-4p"),
                         vals.get(f"leduc_poker_{n}p_{tag}_wager_train2-4p")])
        for pair in data:
            for values in pair:
                counts.add(len(values))
        H.grouped_bars(ax, [m[0] for m in models], [H.NO_WAGER_COLOR, H.WAGER_COLOR], data)
        ax.set_ylabel(H.EXPLOIT_LONG)
        ax.set_title(f"{'ac'[row]}. {name}: scores", pad=10)
        ax = axes[row, 1]
        for label, tag, style in models:
            for suffix, color, encoding in [("", H.NO_WAGER_COLOR, "without wager"),
                                            ("_wager", H.WAGER_COLOR, "with wager")]:
                iterations, matrix = table_curves(f"leduc_poker_{n}p_{tag}{suffix}_train2-4p")
                if iterations is None:
                    continue
                ax.plot(iterations, matrix.mean(axis=0), color=color, ls=style, lw=2,
                        label=f"{label}, {encoding}")
        H.plain_log(ax, ticks=[0.6, 0.8, 1, 1.5, 2, 3, 4])
        H.shade_window(ax)
        H.grid(ax)
        ax.set_xlabel("CFR iteration")
        ax.set_ylabel("Exploitability (log scale)")
        ax.set_title(f"{'bd'[row]}. {name}: average of the seeds during training", pad=10)
    axes[0, 1].legend(loc="upper left", ncol=2, fontsize=9.5)
    H.color_key(fig, ["Without wager encoding", "With wager encoding"],
                [H.NO_WAGER_COLOR, H.WAGER_COLOR], loc="upper left", anchor=(0.01, 1.0))
    fig.tight_layout(rect=(0, 0, 1, 0.94), h_pad=3)
    if len(counts) == 1:
        seeds_text = f"{min(counts)} seeds per bar"
    else:
        seeds_text = f"{min(counts)}-{max(counts)} seeds per bar"
    H.title(fig, "Figure 5. Wager-relative bet sizes help the token MLP; for the transformer the "
            "result is unclear",
            f"Leduc poker, trained on 2 & 4 players, {seeds_text}. Solid lines = "
            "transformer, dashed = token MLP. Brackets: change from adding the wager encoding.")
    H.footnote(fig, H.SCORE_NOTE + " Much of the transformer's spread comes from one bad save at "
               "iteration 200 (see figures/leduc_wager/4_wager_300_iterations.png).")
    save(fig, "fig5_wager_leduc")


def main():
    H.setup()
    vals = seed_values()
    rand = H.random_play()
    fig1(vals, rand)
    fig2(vals)
    fig3(vals)
    fig4(vals, rand)
    fig5(vals)


if __name__ == "__main__":
    main()
