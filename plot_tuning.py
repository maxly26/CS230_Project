import argparse
import os

import matplotlib.pyplot as plt

import plot_helpers as H
import summarize
from summarize import read_run

LRS = ["0.0003", "0.001", "0.003"]
LR_COLORS = {"0.0003": "#84b9f3", "0.001": "#257de0", "0.003": "#0f4a96"}
MODELS = [
    ("Flat MLP", "leduc_poker_2p_flatmlp_tokensrelative_train_steps1000_lr{lr}_seed0"),
    ("Token MLP", "leduc_poker_2p_tokenmlp_tokensrelative_train_steps1000_lr{lr}_seed0"),
    ("OpenSpiel MLP", "leduc_poker_2p_mlp_train_steps1000_lr{lr}_arch-openspiel_seed0"),
]
REFERENCES = [
    ("our usual MLP", "leduc_poker_2p_mlp_train_steps1000_seed0", (0, (4, 2))),
    ("transformer (lr 0.003)", "leduc_poker_2p_transformer_train_steps1000_lr0.003_seed0",
     (0, (1, 1.5))),
]


def window_mean(run, low, high):
    inside = (run["iteration"] >= low) & (run["iteration"] <= high)
    return run["nash_conv"][inside].mean()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=summarize.RESULTS)
    ap.add_argument("--window", type=int, nargs=2, default=[41, 60])
    ap.add_argument("--out", default=os.path.join(H.FIGURES, "other", "tune_lr_leduc2p.png"))
    args = ap.parse_args()
    low, high = args.window

    H.setup()
    fig, axes = plt.subplots(1, 4, figsize=(17, 5), gridspec_kw={"width_ratios": [1, 1, 1, 1.2]})
    references = []
    for label, name, style in REFERENCES:
        path = os.path.join(args.root, name + ".csv")
        if os.path.exists(path):
            references.append((label, read_run(path), style))
    means = {}
    for ax, (label, pattern) in zip(axes[:3], MODELS):
        ax.axvspan(low, high, color="#000000", alpha=0.05, lw=0)
        for ref_label, run, style in references:
            keep = run["iteration"] <= 60
            ax.plot(run["iteration"][keep], run["nash_conv"][keep], color=H.GRAY, lw=1.2, ls=style,
                    label=ref_label)
        means[label] = {}
        for lr in LRS:
            path = os.path.join(args.root, pattern.format(lr=lr) + ".csv")
            if not os.path.exists(path):
                continue
            run = read_run(path)
            means[label][lr] = window_mean(run, low, high)
            keep = run["iteration"] <= 60
            ax.plot(run["iteration"][keep], run["nash_conv"][keep], color=LR_COLORS[lr], lw=2,
                    marker="o", ms=3.5, label=f"lr {float(lr):g}")
        ax.set_xlim(0, 62)
        ax.set_title(label)
        ax.set_xlabel("CFR iteration")
        H.grid(ax)
    low_y = min(ax.get_ylim()[0] for ax in axes[:3])
    high_y = max(ax.get_ylim()[1] for ax in axes[:3])
    for ax in axes[:3]:
        H.plain_log(ax, ticks=[0.4, 0.6, 1, 1.5, 2, 3])
        ax.set_ylim(max(low_y, 0.3), high_y)
    axes[0].set_ylabel("Exploitability (log scale)\nlower is better")
    axes[0].text(low + 1, high_y * 0.9, f"choice made on\niterations {low}-{high}", fontsize=9,
                 color=H.GRAY, va="top")
    axes[0].legend(fontsize=9, loc="lower left")

    ax = axes[3]
    names = list(means)
    for row, label in enumerate(names):
        y = len(names) - 1 - row
        values = means[label]
        ax.plot([min(values.values()), max(values.values())], [y, y], color=H.GRID, lw=2, zorder=1)
        best = min(values, key=values.get)
        for lr, value in values.items():
            ax.scatter(value, y, s=70, color=LR_COLORS[lr], edgecolor="white", lw=1.5, zorder=3)
            if lr == best:
                ax.scatter(value, y, s=230, facecolor="none", edgecolor=H.INK, lw=1.2, zorder=4)
                ax.annotate(f"chosen: lr {float(lr):g} ({value:.2f})", (value, y), xytext=(0, 13),
                            textcoords="offset points", ha="left", fontsize=9.5)
    for ref_label, run, style in references:
        ax.axvline(window_mean(run, low, high), color=H.GRAY, lw=1, ls=style, label=ref_label)
    ax.legend(fontsize=9, loc="lower right")
    ax.set_xlim(0, None)
    ax.set_yticks(range(len(names)))
    ax.set_yticklabels(names[::-1])
    ax.set_ylim(-0.6, len(names) - 0.3)
    ax.set_xlabel(f"Average exploitability, iterations {low}-{high}")
    ax.set_title("Each learning rate's score (ring = chosen)")
    H.grid(ax, "x")
    fig.tight_layout(w_pad=2.5)
    H.title(fig, "Learning-rate tuning on 2-player Leduc: each model gets the learning rate with "
            "the lowest score",
            "One run (seed 0) per learning rate, 60 iterations. Lighter blue = smaller learning "
            "rate. Gray lines = existing runs, for scale.")
    H.save(fig, args.out)
    for label, values in means.items():
        print(f"  {label}: " + ", ".join(f"lr {float(k):g} -> {v:.3f}" for k, v in values.items())
              + f"   chosen: {float(min(values, key=values.get)):g}")


if __name__ == "__main__":
    main()
