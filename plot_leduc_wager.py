import csv
import glob
import os

import numpy as np
import matplotlib.pyplot as plt

import plot_helpers as H

OUT = os.path.join(H.FIGURES, "leduc_wager")
REL = "tokensrelative_train_steps1000_lr"
DIAG = os.path.join("results", "diag_wager")
LENGTH = os.path.join("results", "length")
TRANSFER = os.path.join("results", "length_transfer", "transfer.csv")
WAGER_KEY = ["Without wager encoding", "With wager encoding"]
WAGER_COLORS = [H.NO_WAGER_COLOR, H.WAGER_COLOR]


def scores(group, folder=None):
    values = H.group_scores(group, folder)
    if values is None:
        print("  missing:", group)
    return values


def panel_note(ax, text):
    ax.text(0, 1.015, text, transform=ax.transAxes, ha="left", va="bottom", fontsize=10,
            color=H.GRAY)


def print_pairs(name, labels, data):
    print(name)
    for label, pair in zip(labels, data):
        parts = []
        for values in pair:
            if values is None:
                parts.append("missing")
            else:
                parts.append(f"{values.mean():.3f} (n={len(values)})")
        line = f"  {label.replace(chr(10), ' '):60s} " + "  vs  ".join(parts)
        if pair[0] is not None and pair[1] is not None:
            line += "  " + H.p_text(H.p_value(pair[0], pair[1]))
        print(line)


def relative_vs_absolute():
    cases = [("Trained on 2 & 4 players\ntested on 3 (never seen)", "leduc_poker_3p", "train2-4p"),
             ("Trained on 2 & 4 players\ntested on 2 (seen)", "leduc_poker_2p", "train2-4p"),
             ("Trained on 2 players only\ntested on 3 (never seen)", "leduc_poker_3p", "train2p")]
    random_scores = H.random_play()
    labels = []
    data = []
    randoms = []
    for label, game, train in cases:
        absolute = scores(f"{game}_transformer_train_steps1000_lr0.003_{train}")
        relative = scores(f"{game}_transformer_{REL}0.003_{train}")
        labels.append(label)
        data.append([absolute, relative])
        randoms.append(random_scores.get(game))
    print_pairs("Leduc, absolute vs relative tokens:", labels, data)
    fig, ax = plt.subplots(figsize=(11, 5.6))
    H.grouped_bars(ax, labels, [H.ABSOLUTE_COLOR, H.RELATIVE_COLOR], data, random_values=randoms)
    ax.set_ylabel(H.EXPLOIT_LONG)
    H.color_key(fig, ["Absolute tokens (cards and seats as fixed IDs)",
                      "Relative tokens (cards and seats relative to me)"],
                [H.ABSOLUTE_COLOR, H.RELATIVE_COLOR], loc="upper left", anchor=(0.01, 1.0))
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    H.title(fig, "Leduc: relative tokens handle a player count they never trained on much better",
            "Transformer, 5 seeds per bar (3 in the last group). Brackets compare the two bars "
            "of a group. On the trained player count both encodings score the same.")
    H.footnote(fig, H.SCORE_NOTE + " Dotted line = a player who picks actions at random.")
    H.save(fig, os.path.join(OUT, "1_relative_vs_absolute_tokens.png"))


def wager_by_architecture():
    models = [("Transformer", "transformer", "0.003"), ("Token MLP", "tokenmlp", "0.001"),
              ("GRU", "gru", "0.003"), ("GRU + attention\nhybrid", "hybrid", "0.003")]
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.6))
    for ax, n, name in [(axes[0], 3, "Tested on 3 players (never seen in training)"),
                        (axes[1], 2, "Tested on 2 players (seen in training)")]:
        labels = []
        data = []
        for label, model, lr in models:
            group = f"leduc_poker_{n}p_{model}_{REL}{lr}"
            labels.append(label)
            data.append([scores(group + "_train2-4p"), scores(group + "_wager_train2-4p")])
        print_pairs(f"Wager by architecture, {n} players:", labels, data)
        H.grouped_bars(ax, labels, WAGER_COLORS, data)
        ax.set_title(name, pad=10)
    axes[0].set_ylabel(H.EXPLOIT_LONG)
    H.color_key(fig, WAGER_KEY, WAGER_COLORS, loc="upper left", anchor=(0.01, 1.0))
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    H.title(fig, "Wager encoding helps the token MLP, hurts the GRU, and makes no clear "
            "difference for the transformer",
            "Leduc poker, every model trained on 2 & 4 players, 5 seeds per bar. Brackets: "
            "change from adding the wager encoding.")
    H.footnote(fig, H.SCORE_NOTE)
    H.save(fig, os.path.join(OUT, "2_wager_by_architecture.png"))


def wager_with_policy_fix():
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.8))
    labels = ["Standard training",
              "Steadier policy network\n(average of 5 nets, decaying\nlearning rate)"]
    for ax, n, name in [(axes[0], 3, "Tested on 3 players (never seen in training)"),
                        (axes[1], 2, "Tested on 2 players (seen in training)")]:
        group = f"leduc_poker_{n}p_transformer_{REL}0.003"
        plain = [scores(group + "_train2-4p"), scores(group + "_wager_train2-4p")]
        fixed = [scores(group + "_ens5_decay_train2-4p"),
                 scores(group + "_wager_ens5_decay_train2-4p")]
        print_pairs(f"Policy fix, {n} players:", labels, [plain, fixed])
        H.grouped_bars(ax, labels, WAGER_COLORS, [plain, fixed])
        ax.set_title(name, pad=28)
        notes = []
        for word, before, after in [("without", plain[0], fixed[0]), ("with", plain[1], fixed[1])]:
            change = (after.mean() / before.mean() - 1) * 100
            sign = "\u2212" if change < 0 else "+"
            notes.append(f"{sign}{abs(change):.0f}% {word} wager ({H.p_text(H.p_value(before, after))})")
        panel_note(ax, "Steadier vs standard: " + ", ".join(notes))
    axes[0].set_ylabel(H.EXPLOIT_LONG)
    H.color_key(fig, WAGER_KEY, WAGER_COLORS, loc="upper left", anchor=(0.01, 1.0))
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    H.title(fig, "A steadier policy network helps both encodings; with it, the wager encoding "
            "wins on the trained player count",
            "Leduc poker, transformer trained on 2 & 4 players, 5 seeds per bar. Brackets: change "
            "from adding the wager encoding.")
    H.footnote(fig, H.SCORE_NOTE)
    H.save(fig, os.path.join(OUT, "3_wager_with_policy_fix.png"))


def diag_curves(players, arm):
    pattern = os.path.join(DIAG, f"leduc_poker_{players}p_transformer_{REL}0.003_{arm}train2-4p_seed?.csv")
    runs = []
    for path in sorted(glob.glob(pattern)):
        run = {}
        with open(path) as f:
            for row in csv.DictReader(f):
                if row["nash_conv"] != "":
                    run[int(row["iteration"])] = float(row["nash_conv"])
        runs.append(run)
    common = set(runs[0])
    for run in runs[1:]:
        common = common & set(run)
    iterations = sorted(common)
    matrix = np.array([[run[t] for t in iterations] for run in runs])
    return np.array(iterations), matrix


def diag_refits(players, arm):
    pattern = os.path.join(DIAG, f"leduc_poker_2p_transformer_{REL}0.003_{arm}train2-4p_seed?_diagnosis.csv")
    saved = {}
    refit = {}
    for path in sorted(glob.glob(pattern)):
        seed = path.split("_seed")[1][0]
        saved_one = {}
        refit_one = {}
        with open(path) as f:
            for row in csv.DictReader(f):
                if row["players"] == "" or int(row["players"]) != players:
                    continue
                t = int(row["t"])
                if row["measure"] == "saved_policy":
                    saved_one[t] = float(row["value"])
                if row["measure"] == "refit" and row["variant"] == "lr0.003":
                    refit_one.setdefault(t, []).append(float(row["value"]))
        saved[seed] = saved_one
        refit[seed] = {t: np.mean(v) for t, v in refit_one.items()}
    checkpoints = sorted(set.intersection(*[set(s) for s in saved.values()]))
    saved_mean = np.array([np.mean([saved[s][t] for s in saved]) for t in checkpoints])
    refit_mean = np.array([np.mean([refit[s][t] for s in refit]) for t in checkpoints])
    return np.array(checkpoints), saved_mean, refit_mean, len(saved)


def three_hundred_iterations():
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.4))
    for ax, n, name in [(axes[0], 2, "Tested on 2 players (seen in training)"),
                        (axes[1], 3, "Tested on 3 players (never seen in training)")]:
        ends = []
        for arm, label, color in [("", "without wager", H.NO_WAGER_COLOR),
                                  ("wager_", "with wager", H.WAGER_COLOR)]:
            iterations, matrix = diag_curves(n, arm)
            mean = H.curve(ax, iterations, matrix, color, label=label, band=False, lw=2.2)
            ends.append((label, mean[-6:].mean()))
            if arm == "wager_":
                spike = mean[list(iterations).index(200)]
        checkpoints, saved, refit, _ = diag_refits(n, "wager_")
        refit_200 = refit[list(checkpoints).index(200)]
        H.shade_window(ax)
        ax.set_xlim(0, 300)
        ax.set_ylim(0, spike * 1.3)
        H.grid(ax)
        ax.annotate(f"one bad save at iteration 200: {spike:.2f}\n"
                    f"re-training the policy on the same\ndata gives {refit_200:.2f} instead",
                    xy=(200, spike), xytext=(25, spike * 1.08), fontsize=9.5, color=H.INK,
                    va="top", arrowprops=dict(arrowstyle="->", color=H.GRAY, lw=1))
        ax.set_title(name, pad=10)
        ax.set_xlabel("CFR iteration")
        H.end_labels(ax, ends)
    axes[0].set_ylabel(H.EXPLOIT_LONG)
    fig.tight_layout(w_pad=4)
    H.title(fig, "Training for 300 iterations: the wager encoding is lower on 2 players and "
            "similar on 3; the spike at iteration 200 is one bad save",
            "Leduc poker, transformer trained on 2 & 4 players. Each line is the average of "
            "5 seeds. The gray strip marks the iterations used for every score (151-200).")
    H.footnote(fig, "A \"bad save\": the policy network is re-fit from the stored strategies at "
               "every evaluation, and that one fit came out poorly. The next figure checks every "
               "saved checkpoint this way.")
    H.save(fig, os.path.join(OUT, "4_wager_300_iterations.png"))


def refit_check():
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.4))
    for ax, n, name in [(axes[0], 2, "Tested on 2 players (seen in training)"),
                        (axes[1], 3, "Tested on 3 players (never seen in training)")]:
        for arm, color in [("", H.NO_WAGER_COLOR), ("wager_", H.WAGER_COLOR)]:
            checkpoints, saved, refit, seeds = diag_refits(n, arm)
            ax.plot(checkpoints, saved, color=color, lw=1.5, ls=(0, (4, 2)), marker="o", ms=6,
                    mfc="white", mew=1.5)
            ax.plot(checkpoints, refit, color=color, lw=2.2, marker="o", ms=6)
        H.shade_window(ax)
        H.grid(ax)
        ax.set_xlim(90, 310)
        ax.set_ylim(0, None)
        ax.set_title(name, pad=10)
        ax.set_xlabel("CFR iteration (saved checkpoints)")
    axes[0].set_ylabel(H.EXPLOIT_LONG)
    handles = [plt.Line2D([], [], color=H.NO_WAGER_COLOR, lw=2.2, label="Without wager encoding"),
               plt.Line2D([], [], color=H.WAGER_COLOR, lw=2.2, label="With wager encoding"),
               plt.Line2D([], [], color=H.GRAY, lw=1.5, ls=(0, (4, 2)), marker="o", mfc="white",
                          label="Policy as saved during training"),
               plt.Line2D([], [], color=H.GRAY, lw=2.2, marker="o",
                          label="Policy re-trained from scratch on the same data")]
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.01, 1.0), ncol=4)
    fig.tight_layout(rect=(0, 0, 1, 0.93), w_pad=4)
    H.title(fig, "Re-training the policy on the same data removes the iteration-200 spike: "
            "the learned strategy itself was fine",
            "Leduc poker, transformer trained on 2 & 4 players. Each point averages 5 seeds; "
            "re-trained points also average 5 re-fits per seed.")
    H.footnote(fig, "Solid lines stay smooth where the dashed lines jump, so the jumps come from "
               "fitting the policy network, not from what Deep CFR learned.")
    H.save(fig, os.path.join(OUT, "5_wager_300_iterations_refit_check.png"))


LENGTH_GAMES = [("Leduc\n(up to 8 actions per hand)", "leduc_poker", 8),
                ("Leduc long\n(up to 12 actions per hand)", "leduc_long", 12),
                ("Leduc, 3 betting rounds\n(up to 15 actions per hand)", "leduc_long3", 15)]
LENGTH_MODELS = [("Transformer", "transformer", "0.003"), ("Token MLP", "tokenmlp", "0.001")]


def length_scores():
    table = {}
    for _, game, _ in LENGTH_GAMES:
        for _, model, lr in LENGTH_MODELS:
            group = f"{game}_2p_{model}_{REL}{lr}"
            table[(game, model)] = [scores(group, LENGTH), scores(group + "_wager", LENGTH)]
    return table


def longer_hands():
    table = length_scores()
    fig, axes = plt.subplots(1, 3, figsize=(15, 5.4))
    for ax, (name, game, _) in zip(axes, LENGTH_GAMES):
        labels = [m[0] for m in LENGTH_MODELS]
        data = [table[(game, m[1])] for m in LENGTH_MODELS]
        print_pairs(f"Longer hands, {game}:", labels, data)
        H.grouped_bars(ax, labels, WAGER_COLORS, data)
        ax.set_title(name, pad=10)
    axes[0].set_ylabel(H.EXPLOIT_LONG)
    H.color_key(fig, WAGER_KEY, WAGER_COLORS, loc="upper left", anchor=(0.01, 1.0))
    fig.tight_layout(rect=(0, 0, 1, 0.92), w_pad=3)
    H.title(fig, "The wager encoding helps more as the betting history gets longer",
            "2-player games, each trained and tested on the same game, 5 seeds per bar. Note "
            "the different scales. Brackets: change from adding the wager encoding.")
    H.footnote(fig, H.SCORE_NOTE)
    H.save(fig, os.path.join(OUT, "6_wager_longer_hands.png"))


def gain_vs_length():
    table = length_scores()
    fig, ax = plt.subplots(figsize=(9, 5.4))
    xs = [g[2] for g in LENGTH_GAMES]
    print("Wager gain by hand length:")
    for (label, model, _), style, offset in zip(LENGTH_MODELS, ["-", (0, (4, 2))], [-18, 9]):
        gains = []
        clear = []
        for _, game, _ in LENGTH_GAMES:
            without, with_wager = table[(game, model)]
            gains.append((1 - with_wager.mean() / without.mean()) * 100)
            clear.append(H.p_value(without, with_wager) < 0.05)
        print(f"  {label:12s}", "  ".join(f"{g:5.1f}%" for g in gains))
        ax.plot(xs, gains, color=H.WAGER_COLOR, ls=style, lw=2.2, zorder=2)
        for x, gain, is_clear in zip(xs, gains, clear):
            ax.plot(x, gain, "o", ms=9, color=H.WAGER_COLOR, mfc=H.WAGER_COLOR if is_clear else "white",
                    mew=2, zorder=3)
            ax.annotate(f"{gain:.0f}%", (x, gain), xytext=(0, offset), textcoords="offset points",
                        ha="center", fontsize=10)
        ax.text(15.5, gains[-1], label, va="center", fontsize=11, fontweight="bold")
    ax.axhline(0, color=H.GRAY, lw=1)
    ax.set_xticks(xs)
    ax.set_xticklabels(["Leduc\n(8 actions)", "Leduc long\n(12 actions)",
                        "Leduc, 3 rounds\n(15 actions)"])
    ax.set_xlim(6.5, 18)
    ax.set_ylim(-3, 30)
    ax.set_ylabel("How much lower the exploitability is\nwith the wager encoding (%)")
    ax.set_xlabel("Game, ordered by the longest possible hand")
    H.grid(ax)
    handles = [plt.Line2D([], [], color=H.WAGER_COLOR, marker="o", ls="", ms=9, mew=2,
                          label="clear difference (p < 0.05)"),
               plt.Line2D([], [], color=H.WAGER_COLOR, marker="o", ls="", ms=9, mew=2,
                          mfc="white", label="no clear difference")]
    ax.legend(handles=handles, loc="upper left")
    fig.tight_layout()
    H.title(fig, "The wager encoding's benefit grows with hand length",
            "2-player games, mean of 5 seeds per point. Higher = the wager encoding helps more.")
    H.footnote(fig, "Each point compares the average score with and without the wager encoding "
               "(score = average exploitability over iterations 151-200).", width=110)
    H.save(fig, os.path.join(OUT, "7_wager_gain_vs_hand_length.png"))


def zero_shot_longer_betting(path=TRANSFER, out=None):
    if out is None:
        out = os.path.join(OUT, "8_zero_shot_longer_betting.png")
    with open(path) as f:
        rows = list(csv.DictReader(f))

    def values(kind, model, wager):
        found = []
        for row in rows:
            if row["kind"] == kind and row["model"] == model and row["wager"] == str(wager):
                found.append(float(row["nash_conv"]))
        return np.array(found)

    random_long = None
    for row in rows:
        if row["kind"] == "random" and row["played_in"] == "leduc_long":
            random_long = float(row["nash_conv"])
    labels = ["Trained on standard Leduc,\nplayed in Leduc long\n(never seen)",
              "Trained on Leduc long\n(for comparison)"]
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.6), sharey=True)
    for ax, model, name in [(axes[0], "transformer", "Transformer"),
                            (axes[1], "tokenmlp", "Token MLP")]:
        data = [[values("transfer", model, False), values("transfer", model, True)],
                [values("reference", model, False), values("reference", model, True)]]
        print_pairs(f"Zero-shot to Leduc long, {model}:", labels, data)
        H.grouped_bars(ax, labels, WAGER_COLORS, data)
        ax.set_title(name, pad=10)
    top = max(axes[0].get_ylim()[1], axes[1].get_ylim()[1])
    axes[0].set_ylim(0, top)
    axes[0].set_ylabel("Exploitability of the final network\nlower is better, 0 = perfect play")
    H.color_key(fig, WAGER_KEY, WAGER_COLORS, loc="upper left", anchor=(0.01, 1.0))
    fig.tight_layout(rect=(0, 0, 1, 0.92), w_pad=3)
    subtitle = ("2 players. Leduc long allows up to 4 raises per round instead of 2. "
                "5 seeds per bar.")
    if random_long is not None:
        subtitle += f" A random player scores {random_long:.2f} (off the chart)."
    H.title(fig, "Meeting a longer betting game for the first time: the wager encoding makes "
            "no clear difference", subtitle)
    H.footnote(fig, "Only each run's final policy network is saved, so these scores use the "
               "final network (iteration 200), not the 151-200 average used elsewhere. Bar = "
               "average of the seeds, dot = one seed, black line = 95% confidence interval. "
               "Brackets: change from adding the wager encoding (Welch t-test across seeds).")
    H.save(fig, out)


def main():
    H.setup()
    relative_vs_absolute()
    wager_by_architecture()
    wager_with_policy_fix()
    three_hundred_iterations()
    refit_check()
    longer_hands()
    gain_vs_length()
    zero_shot_longer_betting()


if __name__ == "__main__":
    main()
