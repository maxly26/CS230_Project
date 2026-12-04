import glob
import json
import os

import numpy as np
from scipy import stats

import plot_helpers as H
import matplotlib.pyplot as plt

FULL = os.path.join("results", "diag_holdem", "full")
HEAD_TO_HEAD = os.path.join("results", "diag_holdem", "head_to_head")
MODEL_MATCH = os.path.join("results", "diag_holdem", "model_match")
OUT = os.path.join(H.FIGURES, "holdem")
MODELS = [("Token MLP", "tokenmlp"), ("Transformer", "transformer")]
ARM_KEY = ["Without wager features", "With wager features"]
ARM_COLORS = [H.NO_WAGER_COLOR, H.WAGER_COLOR]
BOTS = [("random", "Against a random player"), ("always_call", "Against always-call"),
        ("always_raise", "Against always-raise")]


def summary(pattern):
    paths = sorted(glob.glob(pattern))
    if not paths:
        raise SystemExit(f"no results match {pattern}")
    with open(paths[-1]) as f:
        return json.load(f)["summary"]


def bot_scores(model, arm, bot):
    values = []
    for path in sorted(glob.glob(os.path.join(FULL, f"holdem_{model}_arm{arm}_seed*.json"))):
        with open(path) as f:
            values.append(json.load(f)["evaluation"][bot]["bb_per_100"])
    return np.array(values)


def match_bar(ax, x, s, dots, color, won, better, worse):
    mean = s["mean_bb_per_100"]
    half = stats.t.ppf(0.975, s["df"]) * s["se_across_seeds"]
    dots = np.array(dots)
    ax.bar(x, mean, width=0.55, color=color, lw=0, zorder=2)
    ax.errorbar(x, mean, yerr=half, fmt="none", ecolor=H.INK, elinewidth=1.2, capsize=3, zorder=4)
    ax.scatter(x + np.linspace(-0.08, 0.08, len(dots)), dots, s=14, color=H.INK, alpha=0.55, lw=0,
               zorder=3)
    p = s["p_two_sided"]
    clear = p < 0.05
    if not clear:
        verdict = "no clear difference"
    elif mean > 0:
        verdict = better
    else:
        verdict = worse
    text = f"{mean:+.1f} bb/100\n{verdict}\n{H.p_text(p)}\n{won}"
    low = min(mean - half, dots.min(), 0)
    high = max(mean + half, dots.max(), 0)
    if mean < 0:
        ax.annotate(text, (x, low), xytext=(0, -6), textcoords="offset points", ha="center",
                    va="top", fontsize=9.5, color=H.INK if clear else H.GRAY,
                    fontweight="bold" if clear else "normal")
    else:
        ax.annotate(text, (x, high), xytext=(0, 6), textcoords="offset points", ha="center",
                    va="bottom", fontsize=9.5, color=H.INK if clear else H.GRAY,
                    fontweight="bold" if clear else "normal")
    return low, high


def head_to_head():
    fig, axes = plt.subplots(1, 2, figsize=(15, 6.6))
    lows = []
    highs = []
    ax = axes[0]
    for i, (name, model) in enumerate(MODELS):
        s = summary(os.path.join(HEAD_TO_HEAD, f"head_to_head_{model}_*.json"))
        won = f"won {s['matches_won_by_b']} of {s['matches']} matches"
        low, high = match_bar(ax, i, s, s["b_seed_means"], H.WAGER_COLOR, won, "clearly helps",
                              "clearly hurts")
        lows.append(low)
        highs.append(high)
    ax.set_xticks(range(len(MODELS)))
    ax.set_xticklabels([m[0] for m in MODELS])
    ax.set_ylabel("Big blinds per 100 hands won by the\nversion with wager features")
    ax.set_title("a. Do the wager features help?", pad=26)
    ax.text(0, 1.02, "Each model with the wager features vs. the same model without them",
            transform=ax.transAxes, ha="left", va="bottom", fontsize=10, color=H.GRAY)
    ax = axes[1]
    for i, (arm, name) in enumerate([("A", "without"), ("B", "with")]):
        s = summary(os.path.join(MODEL_MATCH, f"transformer_vs_tokenmlp_arm{arm}_*.json"))
        won = f"won {s['matches_won_by_transformer']} of {s['matches']} matches"
        low, high = match_bar(ax, i, s, s["transformer_seed_means"], ARM_COLORS[i], won,
                              "transformer clearly stronger", "token MLP clearly stronger")
        lows.append(low)
        highs.append(high)
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["Both without\nwager features", "Both with\nwager features"])
    ax.set_ylabel("Big blinds per 100 hands won\nby the transformer")
    ax.set_title("b. Which model is stronger?", pad=26)
    ax.text(0, 1.02, "Transformer vs. token MLP, both with the same features",
            transform=ax.transAxes, ha="left", va="bottom", fontsize=10, color=H.GRAY)
    span = max(highs) - min(lows)
    for ax in axes:
        ax.set_ylim(min(lows) - 0.5 * span, max(highs) + 0.15 * span)
        ax.set_xlim(-0.55, 1.55)
        ax.axhline(0, color=H.INK, lw=0.9, zorder=1)
        ax.text(0.99, 0, "no difference", transform=ax.get_yaxis_transform(), ha="right",
                va="bottom", fontsize=9.5, color=H.GRAY)
        ax.tick_params(axis="x", length=0)
        H.grid(ax)
    fig.tight_layout(rect=(0, 0, 1, 0.97), w_pad=5)
    H.title(fig, "Hold'em: the wager features make no clear difference, but the token MLP clearly "
            "beats the transformer",
            "Heads-up limit Texas Hold'em. Every agent of one side plays every agent of the other: "
            "5 x 5 = 25 matches per bar, 20,000 deals each, every deal played from both seats.")
    H.footnote(fig, "bb/100 = big blinds won per 100 hands (10 bb/100 is about one big blind every "
               "10 hands). Bar = average of the 25 matches; dot = one agent (a: a with-wager agent, "
               "b: a transformer) averaged over its 5 opponents; black line = 95% confidence "
               "interval across training seeds (t-test with 4 degrees of freedom; p < 0.05 counts "
               "as a clear difference). a was planned in advance as the main Hold'em comparison; b "
               "was added afterwards.")
    H.save(fig, os.path.join(OUT, "1_head_to_head.png"))


def fixed_opponents():
    fig, axes = plt.subplots(1, 3, figsize=(15, 5.4))
    for ax, (bot, name) in zip(axes, BOTS):
        data = []
        for _, model in MODELS:
            data.append([bot_scores(model, "A", bot), bot_scores(model, "B", bot)])
        H.grouped_bars(ax, [m[0] for m in MODELS], ARM_COLORS, data, compare=False, digits=1)
        ax.set_title(name, pad=10)
    axes[0].set_ylabel("Big blinds won per 100 hands\nhigher is better")
    H.color_key(fig, ARM_KEY, ARM_COLORS, loc="upper left", anchor=(0.01, 1.0))
    fig.tight_layout(rect=(0, 0, 1, 0.92), w_pad=3)
    H.title(fig, "Hold'em check: every agent comes out ahead against simple fixed opponents",
            "Heads-up limit Texas Hold'em, 5 training seeds per bar; each agent played 20,000 deals "
            "against each opponent, every deal from both seats. A check that training worked, not "
            "the main comparison.")
    H.footnote(fig, "bb/100 = big blinds won per 100 hands; higher is better. Bar = average of the "
               "seeds, dot = one seed, black line = 95% confidence interval. Always-call never folds "
               "and always-raise always bets, so beating them takes sensible betting and calling; a "
               "big win against a random player says little about how well an agent plays.")
    H.save(fig, os.path.join(OUT, "2_fixed_opponents.png"))


def main():
    H.setup()
    head_to_head()
    fixed_opponents()


if __name__ == "__main__":
    main()
