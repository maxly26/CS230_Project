import csv
import glob
import json
import os
import re
import textwrap

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, FuncFormatter, NullFormatter, NullLocator
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
if os.path.isdir(os.path.join(HERE, "results", "runs")):
    RUNS = os.path.join("results", "runs")
else:
    RUNS = "results"
FIGURES = "figures"
RANDOM_FILE = os.path.join(HERE, "research_analysis", "tables", "random_policy_nashconv.json")
if not os.path.exists(RANDOM_FILE):
    RANDOM_FILE = os.path.join(HERE, "research_analysis", "random_policy_nashconv.json")

BLUE = "#257de0"
ORANGE = "#f47230"
GREEN = "#00b894"
YELLOW = "#f2a600"
PINK = "#ee7fac"
DARK_GREEN = "#008a17"
PURPLE = "#6a4ce2"
RED = "#ec4647"
PALETTE = [BLUE, ORANGE, GREEN, YELLOW, PINK, DARK_GREEN, PURPLE, RED]

INK = "#191919"
GRAY = "#666666"
LIGHT_GRAY = "#c4c4c4"
GRID = "#e7e7e7"
BAR_GRAY = "#b5b5b5"

RELATIVE_COLOR = BLUE
ABSOLUTE_COLOR = ORANGE
NO_WAGER_COLOR = BLUE
WAGER_COLOR = GREEN

WINDOW = (151, 200)
EXPLOIT = "Exploitability (lower is better)"
EXPLOIT_LONG = "Exploitability (NashConv)\nlower is better, 0 = perfect play"
BASIC_NOTE = ("Exploitability (NashConv) = how much a perfect opponent could win against the "
              "strategy; 0 = perfect play. Score = a seed's average over training iterations "
              "151-200. Bar = average of the seeds, dot = one seed, black line = 95% confidence "
              "interval.")
SCORE_NOTE = BASIC_NOTE + " p = Welch t-test across seeds (p < 0.05 counts as a clear difference)."

GAME_NAMES = {"kuhn_poker": "Kuhn poker", "leduc_poker": "Leduc poker",
              "leduc_long": "Leduc poker (longer betting)",
              "leduc_long3": "Leduc poker (3 betting rounds)"}
MODEL_NAMES = {"transformer": "Transformer", "mlp": "MLP", "tokenmlp": "Token MLP",
               "flatmlp": "Flat MLP", "gru": "GRU", "cnn": "CNN",
               "hybrid": "GRU + Transformer hybrid"}
TAG_NAMES = {
    "playertokens": "+ one token per player",
    "features": "+ decision features (pot odds, opponents left)",
    "orderfree": "order-free tokens (no positions or seats)",
    "chips": "+ chip sizes on actions",
    "hand": "+ hand-strength features",
    "buckets": "cards as strength buckets",
    "wager": "wager-relative bet sizes",
    "rel-actor": "+ attention bias: who acted",
    "rel-distance": "+ attention bias: how long ago",
    "rel-actor-distance": "+ attention biases: who acted & how long ago",
    "aq": "+ one attention query per action",
    "aqpi": "+ per-action queries on the policy net",
    "mix-uniform": "attention replaced by a plain average",
    "noseat": "actions don't say who acted",
    "ens5": "average of 5 policy nets",
    "decay": "policy learning rate decays",
    "warm": "warm-started nets",
    "advdecay": "advantage learning rate decays",
    "arch-openspiel": "OpenSpiel's layer sizes",
}


def setup():
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 10.5,
        "axes.edgecolor": GRAY,
        "axes.labelcolor": INK,
        "axes.titlecolor": INK,
        "axes.titlesize": 12,
        "axes.titleweight": "bold",
        "axes.titlelocation": "left",
        "axes.labelsize": 10.5,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.axisbelow": True,
        "xtick.color": GRAY,
        "ytick.color": GRAY,
        "xtick.labelcolor": INK,
        "ytick.labelcolor": INK,
        "xtick.labelsize": 10,
        "ytick.labelsize": 10,
        "text.color": INK,
        "legend.frameon": False,
        "legend.fontsize": 10,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "savefig.facecolor": "white",
    })


def wrap(text, width):
    if not text:
        return text
    return "\n".join(textwrap.wrap(text, width))


def ci95(values):
    values = np.asarray(values, dtype=float)
    if len(values) < 2:
        return 0.0
    return float(stats.t.ppf(0.975, len(values) - 1) * values.std(ddof=1) / np.sqrt(len(values)))


def p_value(a, b):
    return float(stats.ttest_ind(a, b, equal_var=False).pvalue)


def p_text(p):
    if p < 0.001:
        return "p < 0.001"
    return f"p = {p:.3f}"


def change_text(old, new):
    old_mean = np.mean(old)
    new_mean = np.mean(new)
    p = p_value(old, new)
    if p >= 0.05:
        return f"no clear difference\n{p_text(p)}", False
    if new_mean < old_mean:
        ratio = old_mean / new_mean
        word = "lower"
    else:
        ratio = new_mean / old_mean
        word = "higher"
    if ratio >= 2:
        amount = f"{ratio:.1f}\u00d7 {word}"
    else:
        amount = f"{abs(new_mean / old_mean - 1) * 100:.0f}% {word}"
    return f"{amount}\n{p_text(p)}", True


def window_mean(csv_path, window=WINDOW):
    iterations = []
    values = []
    with open(csv_path) as f:
        for row in csv.DictReader(f):
            if row["nash_conv"] == "":
                continue
            iterations.append(int(row["iteration"]))
            values.append(float(row["nash_conv"]))
    iterations = np.array(iterations)
    values = np.array(values)
    inside = (iterations >= window[0]) & (iterations <= window[1])
    if inside.sum() == 0:
        return None
    return float(values[inside].mean())


def seed_files(folder, group):
    files = []
    for path in sorted(glob.glob(os.path.join(folder, group + "_seed*.csv"))):
        if re.search(r"_seed\d+\.csv$", path):
            files.append(path)
    return files


def group_scores(group, folder=None):
    if folder is None:
        folder = RUNS
    scores = []
    for path in seed_files(folder, group):
        score = window_mean(path)
        if score is not None:
            scores.append(score)
    if len(scores) == 0:
        return None
    return np.array(scores)


def group_curves(group, folder=None):
    if folder is None:
        folder = RUNS
    runs = []
    for path in seed_files(folder, group):
        run = {}
        with open(path) as f:
            for row in csv.DictReader(f):
                if row["nash_conv"] != "":
                    run[int(row["iteration"])] = float(row["nash_conv"])
        if run:
            runs.append(run)
    if len(runs) == 0:
        return None, None
    common = set(runs[0])
    for run in runs[1:]:
        common = common & set(run)
    iterations = sorted(common)
    matrix = []
    for run in runs:
        matrix.append([run[t] for t in iterations])
    return np.array(iterations), np.array(matrix)


def random_play():
    if os.path.exists(RANDOM_FILE):
        with open(RANDOM_FILE) as f:
            return json.load(f)
    return {}


def players_text(counts):
    counts = [str(c) for c in counts]
    if len(counts) <= 2:
        return " & ".join(counts)
    return ", ".join(counts[:-1]) + " & " + counts[-1]


def split_group(name):
    match = re.match(r"(.+?)_(\d+)p_(.+)", name)
    if match is None:
        return None, None, name
    return match.group(1), int(match.group(2)), match.group(3)


def game_title(game):
    match = re.match(r"(.+?)_(\d+)p$", game)
    if match is None:
        return game
    return GAME_NAMES.get(match.group(1), match.group(1)) + ", " + match.group(2) + " players"


def parse_method(method, n_eval):
    if method == "random":
        return {"kind": "random", "label": "Random play"}
    if method == "tabular_cfr":
        return {"kind": "tabular", "label": "Tabular CFR (exact solver, no network)"}
    parts = method.replace("train_steps", "trainsteps").replace("d_model", "dmodel").split("_")
    model = parts[0]
    tags = parts[1:]
    info = {"kind": "net", "model_key": model, "model": MODEL_NAMES.get(model, model),
            "extras": [], "size": []}
    if model == "mlp":
        info["inputs"] = "standard info-state vector"
    elif "tokensrelative" in tags:
        info["inputs"] = "relative tokens"
    else:
        info["inputs"] = "absolute tokens"
    if model == "mlp":
        info["lr"] = 1e-3
    else:
        info["lr"] = 3e-4
    trained = [n_eval]
    shared = False
    finetuned = False
    budget = False
    for tag in tags:
        if tag == "tokensrelative":
            continue
        if tag.startswith("trainsteps"):
            steps = int(tag[len("trainsteps"):])
            if steps != 1000:
                info["size"].append(f"{steps} training steps/iteration (usual 1000)")
        elif re.fullmatch(r"lr[\d.e-]+", tag):
            info["lr"] = float(tag[2:])
        elif tag.startswith("dmodel"):
            info["size"].append(f"width {tag[6:]} (usual 32)")
        elif re.fullmatch(r"layers\d+", tag):
            if tag[6:] == "1":
                info["size"].append("1 layer (usual 2)")
            else:
                info["size"].append(f"{tag[6:]} layers (usual 2)")
        elif re.fullmatch(r"train[\d-]+p", tag):
            trained = [int(x) for x in tag[5:-1].split("-")]
            shared = True
        elif tag == "shared":
            shared = True
        elif tag == "finetuned":
            finetuned = True
        elif re.fullmatch(r"(tb|sb)\d+", tag):
            budget = True
        elif tag in TAG_NAMES:
            info["extras"].append(TAG_NAMES[tag])
        else:
            info["extras"].append(tag)
    if model == "mlp" and "arch-openspiel" in tags:
        info["model"] = "MLP, OpenSpiel layout"
        info["extras"].remove(TAG_NAMES["arch-openspiel"])
    if budget:
        info["extras"].append("compute per iteration fixed")
    if "average of 5 policy nets" in info["extras"] and "policy learning rate decays" in info["extras"]:
        info["extras"].remove("average of 5 policy nets")
        info["extras"].remove("policy learning rate decays")
        info["extras"].append("steadier policy (5-net average, decaying lr)")
    if "warm-started nets" in info["extras"] and "advantage learning rate decays" in info["extras"]:
        info["extras"].remove("warm-started nets")
        info["extras"].remove("advantage learning rate decays")
        info["extras"].append("warm start + decaying lr")
    info["changes"] = info["extras"] + info["size"]
    info["seen"] = n_eval in trained
    if finetuned:
        info["training"] = f"pre-trained on 2 & 3 players, then trained on {n_eval}"
    elif len(trained) > 1 or trained != [n_eval]:
        info["training"] = f"trained on {players_text(trained)} players"
        if not info["seen"]:
            info["training"] += f", tested on {n_eval} (never seen)"
    elif shared:
        info["training"] = f"trained on {n_eval} players, one network for all seats"
    else:
        info["training"] = f"trained on {n_eval} players, one network per seat"
    return info


def field_text(info, field):
    value = info[field]
    if isinstance(value, list):
        return " · ".join(value)
    return value


def legend_labels(methods, n_eval):
    fields = ["model", "inputs", "changes", "training"]
    parsed = {}
    nets = {}
    for m in methods:
        parsed[m] = parse_method(m, n_eval)
        if parsed[m]["kind"] == "net":
            nets[m] = parsed[m]
    varying = []
    for field in fields:
        values = set()
        for info in nets.values():
            values.add(field_text(info, field))
        if len(values) > 1:
            varying.append(field)
    common = []
    if nets:
        first = list(nets.values())[0]
        for field in fields:
            if field not in varying:
                common.append(field_text(first, field))
    lrs = {}
    for info in nets.values():
        lrs.setdefault(info["model_key"], set()).add(info["lr"])
    labels = {}
    for m, info in parsed.items():
        if info["kind"] != "net":
            labels[m] = info["label"]
            continue
        parts = []
        for field in varying:
            value = field_text(info, field)
            if not value and field == "changes":
                value = "baseline (no changes)"
            if value:
                parts.append(value)
        if len(lrs[info["model_key"]]) > 1:
            parts.append(f"lr {info['lr']:g}")
        labels[m] = " · ".join(parts) or info["model"]
    net_labels = [labels[m] for m in nets]
    if len(nets) > 1 and len(set(net_labels)) < len(nets):
        for m, info in nets.items():
            labels[m] += f" · lr {info['lr']:g}"
    if len(nets) == 1:
        caption = " · ".join([c for c in common[1:] if c])
    else:
        caption = " · ".join([c for c in common if c])
    return labels, caption


def plain_log(ax, axis="y", ticks=None):
    if axis == "y":
        ax.set_yscale("log")
        which = ax.yaxis
    else:
        ax.set_xscale("log")
        which = ax.xaxis
    if ticks is None:
        low, high = ax.get_ylim() if axis == "y" else ax.get_xlim()
        ticks = []
        for power in range(-3, 4):
            for step in (1, 2, 5):
                value = step * 10.0 ** power
                if low * 0.999 <= value <= high * 1.001:
                    ticks.append(value)
        if len(ticks) < 3:
            ticks = []
            for power in range(-3, 4):
                for step in (1, 1.5, 2, 3, 5, 7):
                    value = step * 10.0 ** power
                    if low * 0.999 <= value <= high * 1.001:
                        ticks.append(value)
    which.set_major_locator(FixedLocator(ticks))
    which.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    which.set_minor_locator(NullLocator())
    which.set_minor_formatter(NullFormatter())


def grid(ax, axis="y"):
    ax.grid(True, axis=axis, color=GRID, lw=0.8)


def shade_window(ax, label=True):
    ax.axvspan(WINDOW[0], WINDOW[1], color="#000000", alpha=0.05, lw=0)
    if label:
        ax.text(sum(WINDOW) / 2, 0.98, "scored\niterations", transform=ax.get_xaxis_transform(),
                ha="center", va="top", fontsize=8.5, color=GRAY)


def random_hline(ax, value, x0=None, x1=None, text="random play"):
    if x0 is None:
        ax.axhline(value, color=GRAY, lw=1, ls=(0, (1, 2)))
        ax.text(0.01, value, f" {text} ({value:.2f})", transform=ax.get_yaxis_transform(),
                ha="left", va="bottom", fontsize=9, color=GRAY)
    else:
        ax.plot([x0, x1], [value, value], color=GRAY, lw=1, ls=(0, (1, 2)))
        ax.text(x1, value, f"{text} ({value:.2f})", ha="right", va="bottom", fontsize=9,
                color=GRAY)


def value_text(value):
    if value < 0.01:
        return f"{value:.4f}"
    if value < 0.1:
        return f"{value:.3f}"
    return f"{value:.2f}"


def draw_bar(ax, x, values, color, width=0.36, label=True, horizontal=False, alpha=1.0, suffix="",
             digits=None):
    values = np.asarray(values, dtype=float)
    mean = values.mean()
    half = ci95(values)
    if digits is None:
        text = value_text(mean) + suffix
    else:
        text = f"{mean:.{digits}f}" + suffix
    if len(values) > 1:
        offsets = np.linspace(-width * 0.25, width * 0.25, len(values))
    else:
        offsets = np.zeros(1)
    top = max(mean + half, values.max())
    if horizontal:
        ax.barh(x, mean, height=width, color=color, lw=0, zorder=2, alpha=alpha)
        if len(values) > 1:
            ax.errorbar(mean, x, xerr=half, fmt="none", ecolor=INK, elinewidth=1.2, capsize=3,
                        zorder=4)
            ax.scatter(values, x + offsets, s=14, color=INK, alpha=0.55, lw=0, zorder=3)
        if label:
            ax.annotate(text, (top, x), xytext=(5, 0), textcoords="offset points",
                        ha="left", va="center", fontsize=10, color=INK)
    else:
        ax.bar(x, mean, width=width, color=color, lw=0, zorder=2, alpha=alpha)
        if len(values) > 1:
            ax.errorbar(x, mean, yerr=half, fmt="none", ecolor=INK, elinewidth=1.2, capsize=3,
                        zorder=4)
            ax.scatter(x + offsets, values, s=14, color=INK, alpha=0.55, lw=0, zorder=3)
        if label:
            ax.annotate(text, (x, top), xytext=(0, 3), textcoords="offset points",
                        ha="center", va="bottom", fontsize=10, color=INK)
    return top


def grouped_bars(ax, groups, colors, data, compare=True, width=None, random_values=None,
                 headroom=1.0, digits=None):
    n_series = len(colors)
    if width is None:
        width = min(0.36, 0.8 / n_series)
    tops = []
    for i in range(len(groups)):
        group_top = 0
        for j in range(n_series):
            values = data[i][j]
            if values is None:
                continue
            x = i + (j - (n_series - 1) / 2) * width
            group_top = max(group_top, draw_bar(ax, x, values, colors[j], width * 0.92,
                                                digits=digits))
        tops.append(group_top)
    highest = max(tops)
    if random_values is not None:
        for i in range(len(groups)):
            if random_values[i] is not None:
                random_hline(ax, random_values[i], i - 0.45, i + 0.45)
                highest = max(highest, random_values[i])
    ax.set_ylim(0, highest * 1.18 * headroom)
    if compare and n_series == 2:
        for i in range(len(groups)):
            if data[i][0] is None or data[i][1] is None:
                continue
            text, clear = change_text(data[i][0], data[i][1])
            y = tops[i] + highest * 0.09
            left = i - width / 2
            right = i + width / 2
            ax.plot([left, left, right, right], [y - highest * 0.02, y, y, y - highest * 0.02],
                    color=INK if clear else GRAY, lw=1)
            ax.text(i, y + highest * 0.015, text, ha="center", va="bottom", fontsize=9.5,
                    color=INK if clear else GRAY, fontweight="bold" if clear else "normal")
            highest = max(highest, y + highest * 0.17)
        ax.set_ylim(0, highest * 1.1 * headroom)
    ax.set_xticks(range(len(groups)))
    ax.set_xticklabels(groups)
    ax.tick_params(axis="x", length=0)
    ax.set_xlim(-0.6, len(groups) - 0.4)
    grid(ax)


def color_key(fig_or_ax, names, colors, loc="upper left", anchor=None, ncol=None):
    handles = []
    for name, color in zip(names, colors):
        handles.append(plt.Rectangle((0, 0), 1, 1, color=color, label=name))
    if ncol is None:
        ncol = len(names)
    if anchor is None:
        return fig_or_ax.legend(handles=handles, loc=loc, ncol=ncol, handlelength=1.2,
                                handleheight=1.0)
    return fig_or_ax.legend(handles=handles, loc=loc, bbox_to_anchor=anchor, ncol=ncol,
                            handlelength=1.2, handleheight=1.0)


def curve(ax, iterations, matrix, color, label=None, ls="-", lw=2.0, band=True, alpha=1.0):
    mean = matrix.mean(axis=0)
    if band and len(matrix) > 1:
        ax.fill_between(iterations, matrix.min(axis=0), matrix.max(axis=0), color=color,
                        alpha=0.13, lw=0)
    ax.plot(iterations, mean, color=color, ls=ls, lw=lw, label=label, alpha=alpha, zorder=3)
    return mean


def end_labels(ax, items, x_pad=0.01):
    if len(items) == 0:
        return
    items = sorted(items, key=lambda item: item[1])
    low, high = ax.get_ylim()
    log = ax.get_yscale() == "log"
    if log:
        positions = [np.log10(y) for _, y in items]
        gap = (np.log10(high) - np.log10(low)) * 0.06
    else:
        positions = [y for _, y in items]
        gap = (high - low) * 0.06
    for k in range(1, len(positions)):
        if positions[k] - positions[k - 1] < gap:
            positions[k] = positions[k - 1] + gap
    for (text, _), pos in zip(items, positions):
        y = 10 ** pos if log else pos
        ax.text(1 + x_pad, y, text, transform=ax.get_yaxis_transform(), ha="left", va="center",
                fontsize=10, color=INK)


def title(fig, main, sub=None):
    height = fig.get_figheight()
    fig.text(0.01, 1 + 0.62 / height, main, ha="left", va="bottom", fontsize=15,
             fontweight="bold", color=INK)
    if sub:
        fig.text(0.01, 1 + 0.55 / height, sub, ha="left", va="top", fontsize=11, color=GRAY)


def footnote(fig, text, width=None):
    if width is None:
        width = int(fig.get_figwidth() * 13)
    fig.text(0.01, -0.02, wrap(text, width), ha="left", va="top", fontsize=9, color=GRAY)


def save(fig, path, pdf=False):
    folder = os.path.dirname(path)
    if folder:
        os.makedirs(folder, exist_ok=True)
    fig.savefig(path, dpi=200, bbox_inches="tight", pad_inches=0.25)
    if pdf:
        fig.savefig(path.replace(".png", ".pdf"), bbox_inches="tight", pad_inches=0.25)
    plt.close(fig)
    print("Saved", path)
