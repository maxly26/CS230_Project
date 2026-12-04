import argparse
import csv
import glob
import json
import os
import re
import time

import numpy as np

import tokenizer

OUT_DIR = "results/ablation_betting"
ENCODINGS = {"wager": (), "level": ("level",), "depth": ("level", "depth"),
             "pot": ("level", "depth", "pot"), "nopos": ("level", "depth", "pot")}
LR = {"transformer": 0.003, "tokenmlp": 0.001}
BASE_WIDTH = tokenizer.num_columns(True, wager_relative=True)
EXTRA = {"level": 0, "pot": 1, "depth": 2}
EVAL_CAPS = (2, 3, 4, 5)
WINDOW = (151, 200)
RANDOM_NASHCONV = {2: 4.7472, 3: 6.2610, 4: 7.1576, 5: 7.8730}


def load_cap(cap):
    import pyspiel
    import games
    if cap == 2:
        return games.load("leduc_poker", 2)
    if cap == 4:
        return games.load("leduc_long", 2)
    return pyspiel.load_game(games.leduc_variant(2, 2, cap))


def raise_caps(game):
    params = game.get_parameters()
    if game.get_type().short_name == "leduc_poker":
        return [2, 2]
    if game.get_type().short_name != "universal_poker" or str(params["raiseSize"]) != "2 4":
        raise ValueError("betting features are defined for 2-round Leduc games only")
    return [int(x) for x in str(params["maxRaises"]).split()]


def betting_features(state, player):
    game = state.get_game()
    n = game.num_players()
    caps = raise_caps(game)
    chips = [1] * n
    deals, round_, wagers = 0, 1, 0
    per_action = []
    for step in state.full_history():
        if step.player == -1:
            deals += 1
            if deals > n:
                round_, wagers = round_ + 1, 0
            continue
        cap = caps[min(round_, len(caps)) - 1]
        amount = tokenizer.chips_for(step.action, chips, step.player, round_, True)
        chips[step.player] += amount
        per_action.append([wagers / cap, amount / sum(chips), 0.0])
        wagers += step.action == 2
    cap = caps[min(round_, len(caps)) - 1]
    to_call = max(chips) - chips[player]
    return (np.array(per_action).reshape(-1, 3),
            [wagers / cap, to_call / (sum(chips) + to_call), 1 / cap])


def encode(state, player, extra=()):
    tokens = tokenizer.encode(state, player, relative=True, wager_relative=True)
    if not extra:
        return tokens
    per_action, pending = betting_features(state, player)
    out = np.zeros((tokenizer.MAX_LEN, BASE_WIDTH + len(extra)), dtype=np.int8)
    out[:, :BASE_WIDTH] = tokens
    rows = np.flatnonzero(tokens[:, 0] == tokenizer.ACTION)
    assert len(rows) == len(per_action)
    for j, name in enumerate(extra):
        out[rows, BASE_WIDTH + j] = np.rint(tokenizer.SCALE * per_action[:, EXTRA[name]])
        out[0, BASE_WIDTH + j] = round(tokenizer.SCALE * pending[EXTRA[name]])
    return out


def run_name(eval_cap, model, encoding, train_caps, seed):
    caps = "-".join(str(c) for c in train_caps)
    return f"cap{eval_cap}_2p_{model}_{encoding}_traincap{caps}_seed{seed}"


NAME = re.compile(r"cap(\d)_2p_(\w+?)_(wager|level|depth|pot|nopos)_traincap([\d-]+)_seed(\d+)$")

_SOLVER = None


def solver_class():
    global _SOLVER
    if _SOLVER is not None:
        return _SOLVER
    import tensorflow as tf
    import models
    from deep_cfr import DeepCFR

    class TokenMLPNoPositions(models.TokenMLP):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.positions = tf.zeros_like(self.positions)

    class AblationDeepCFR(DeepCFR):
        def __init__(self, games, model_type, encoding, **kwargs):
            if model_type not in LR:
                raise ValueError("the ablation covers the transformer and the token MLP")
            super().__init__(games, model_type, relative_tokens=True, wager_relative=True, **kwargs)
            self.encoding = encoding
            self.extra = ENCODINGS[encoding]

        def featurize(self, state, player):
            return encode(state, player, self.extra)

        def input_shape(self):
            return [tokenizer.MAX_LEN, BASE_WIDTH + len(self.extra)]

        def new_net(self, keep_head=False, policy=None):
            if self.encoding != "nopos":
                return super().new_net(keep_head, policy)
            if self.model_type == "transformer":
                net = models.Transformer(self.num_actions, self.d_model, self.num_layers,
                                         relative=True, use_positions=False)
            else:
                net = TokenMLPNoPositions(self.num_actions, self.d_model, self.num_layers,
                                          relative=True)
            net(np.zeros([1, *self.input_shape()]))
            return net

    _SOLVER = AblationDeepCFR
    return _SOLVER


def train(opts):
    from tensorflow import keras
    from open_spiel.python.algorithms import exploitability

    lr = opts.lr or LR[opts.model]
    keras.utils.set_random_seed(opts.seed)
    train_games = [load_cap(c) for c in opts.train_caps]
    eval_games = [(c, load_cap(c)) for c in opts.eval_caps]
    traversals = max(1, round(opts.traversal_budget / sum(g.num_players() for g in train_games)))
    solver = solver_class()(train_games, opts.model, opts.encoding, traversals=traversals,
                            train_steps=opts.train_steps, batch_size=512, lr=lr, warmup_steps=20,
                            d_model=32, num_layers=2)
    num_params = solver.new_net().count_params()
    policy_params = solver.new_net(keep_head=True).count_params()
    record = dict(vars(opts), lr=lr, ablation="ablation_betting.py (betting-depth features)",
                  traversals_per_pair=traversals, shared=solver.shared, num_params=num_params,
                  policy_params=policy_params, input_columns=solver.input_shape()[1],
                  raise_caps={c: raise_caps(g) for c, g in eval_games})
    print(f"ABLATION train caps {opts.train_caps}, {opts.model} / {opts.encoding}, seed {opts.seed}: "
          f"{num_params:,} parameters, {traversals} traversals per (game, seat), "
          f"{'shared' if solver.shared else 'per-seat'} advantage networks", flush=True)

    os.makedirs(opts.out_dir, exist_ok=True)
    files, writers, paths = [], [], []
    for c, _ in eval_games:
        path = os.path.join(opts.out_dir, run_name(c, opts.model, opts.encoding, opts.train_caps,
                                                   opts.seed) + ".csv")
        with open(path.replace(".csv", ".json"), "w") as f:
            json.dump(dict(record, eval_cap=c, seen=c in opts.train_caps), f, indent=2)
        f = open(path, "w", newline="")
        writer = csv.writer(f)
        writer.writerow(["iteration", "nash_conv", "adv_loss", "wall_seconds", "adv_val_loss"])
        files.append(f)
        writers.append(writer)
        paths.append(path)

    start, eval_seconds = time.time(), 0.0
    for t in range(1, opts.iterations + 1):
        loss = solver.run_iteration(t)
        if t % opts.eval_every == 0 or t == opts.iterations:
            eval_start = time.time()
            seconds = eval_start - start - eval_seconds
            solver.train_policy_net()
            line = f"iter {t:4d}  adv loss {loss:.4f}  {seconds:.0f}s  NashConv"
            for (c, game), writer, f in zip(eval_games, writers, files):
                nc = exploitability.nash_conv(game, solver.average_policy(game))
                writer.writerow([t, nc, loss, seconds, ""])
                f.flush()
                line += f"  cap{c} {nc:.4f}"
            eval_seconds += time.time() - eval_start
            print(line, flush=True)
    for f in files:
        f.close()
    weights = paths[0].replace(".csv", ".policy.weights.h5")
    solver.policy_net.save_weights(weights)
    print("Saved", *paths, weights, sep="\n  ")


def wagers_this_round(state):
    n, deals, wagers = state.get_game().num_players(), 0, 0
    for step in state.full_history():
        if step.player == -1:
            deals += 1
            wagers = 0 if deals > n else wagers
        else:
            wagers += step.action == 2
    return wagers


def diagnose(opts):
    from tensorflow import keras
    import pyspiel
    import analyze
    from open_spiel.python import policy as policy_lib
    from open_spiel.python.algorithms import exploitability

    os.makedirs(opts.out_dir, exist_ok=True)
    randoms = {}
    for c in EVAL_CAPS:
        g = load_cap(c)
        randoms[c] = exploitability.nash_conv(g, policy_lib.UniformRandomPolicy(g))
    with open(os.path.join(opts.out_dir, "random_nashconv.json"), "w") as f:
        json.dump(randoms, f, indent=2)

    game = load_cap(4)
    start = time.time()
    cfr = pyspiel.CFRPlusSolver(game)
    for _ in range(opts.cfr_iterations):
        cfr.evaluate_and_update_policy()
    eq = policy_lib.TabularPolicy(game)
    cpp = cfr.average_policy()
    for i, s in enumerate(eq.states):
        eq.action_probability_array[i] = 0
        for a, p in cpp.action_probabilities(s).items():
            eq.action_probability_array[i, a] = p
    eq_nc = exploitability.nash_conv(game, eq)
    print(f"CFR+ {opts.cfr_iterations} iterations on Leduc long: NashConv {eq_nc:.5f} "
          f"({time.time() - start:.0f}s)", flush=True)
    depth = {key: wagers_this_round(eq.states[i]) for key, i in eq.state_lookup.items()}
    deep = {k for k, w in depth.items() if w >= 2}
    old_cap = [k for k, w in depth.items() if w == 2]
    raise_eq = np.mean([eq.action_probability_array[eq.state_lookup[k], 2] for k in old_cap])
    print(f"{len(deep)} of {len(depth)} infosets have >= 2 wagers this round; equilibrium "
          f"P(raise) at exactly 2 wagers: {raise_eq:.3f}", flush=True)

    def patched(pol, keys):
        out = policy_lib.TabularPolicy(game)
        out.action_probability_array = pol.action_probability_array.copy()
        for k in keys:
            out.action_probability_array[out.state_lookup[k]] = \
                eq.action_probability_array[eq.state_lookup[k]]
        return exploitability.nash_conv(game, out)

    rows = []
    jobs = ([("transfer", w) for w in sorted(glob.glob("results/length/leduc_poker_2p_*_seed*.policy.weights.h5"))]
            + [("reference", w) for w in sorted(glob.glob("results/length/leduc_long_2p_*_seed*.policy.weights.h5"))])
    for kind, weights in jobs:
        m = re.search(r"_2p_(\w+?)_tokensrelative_.*?(_wager)?_seed(\d+)\.policy", weights)
        solver, g, _ = analyze.load(weights, 2, game_name="leduc_long")
        pol = solver.average_policy(g)
        assert pol.state_lookup == eq.state_lookup
        row = dict(kind=kind, model=m.group(1), wager=bool(m.group(2)), seed=int(m.group(3)),
                   nash_conv=exploitability.nash_conv(g, pol),
                   raise_at_2=float(np.mean([pol.action_probability_array[pol.state_lookup[k], 2]
                                             for k in old_cap])),
                   patched_deep=patched(pol, deep),
                   patched_shallow=patched(pol, set(depth) - deep),
                   equilibrium_nash_conv=eq_nc, equilibrium_raise_at_2=raise_eq, weights=weights)
        rows.append(row)
        print(f"{kind:9} {row['model']:11} wager={row['wager']!s:5} seed {row['seed']}: NashConv "
              f"{row['nash_conv']:.3f}  deep states fixed {row['patched_deep']:.3f}  shallow fixed "
              f"{row['patched_shallow']:.3f}  P(raise | 2 wagers) {row['raise_at_2']:.3f}", flush=True)
    path = os.path.join(opts.out_dir, "diagnosis.csv")
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print("\nMeans over seeds (Leduc long, final networks):")
    for kind in ("transfer", "reference"):
        for model in ("transformer", "tokenmlp"):
            for wager in (False, True):
                sel = [r for r in rows if (r["kind"], r["model"], r["wager"]) == (kind, model, wager)]
                if sel:
                    nash_conv = np.mean([r["nash_conv"] for r in sel])
                    deep = np.mean([r["patched_deep"] for r in sel])
                    shallow = np.mean([r["patched_shallow"] for r in sel])
                    raise_at_2 = np.mean([r["raise_at_2"] for r in sel])
                    print(f"  {kind:9} {model:11} wager={str(wager):5} NashConv {nash_conv:.3f} "
                          f"-> deep fixed {deep:.3f} (gain {100 * (1 - deep / nash_conv):.0f}%), "
                          f"shallow fixed {shallow:.3f}; P(raise | 2 wagers) {raise_at_2:.3f}")
    print("Saved", path)


def load_results(out_dir):
    out = {}
    for path in glob.glob(os.path.join(out_dir, "cap*_2p_*.csv")):
        m = NAME.match(os.path.basename(path)[:-4])
        if not m:
            continue
        with open(path) as f:
            rows = [r for r in csv.DictReader(f)]
        it = np.array([int(r["iteration"]) for r in rows])
        nc = np.array([float(r["nash_conv"]) for r in rows])
        window = (it >= WINDOW[0]) & (it <= WINDOW[1])
        if not len(it) or it[-1] < WINDOW[1]:
            continue
        key = (m.group(4), m.group(2), m.group(3), int(m.group(1)))
        out.setdefault(key, {})[int(m.group(5))] = float(nc[window].mean())
    return out


def summary(opts):
    from scipy import stats
    res = load_results(opts.out_dir)
    if not res:
        raise SystemExit(f"no finished runs in {opts.out_dir}")
    print(f"ABLATION (ablation_betting.py): mean NashConv over iterations {WINDOW[0]}-{WINDOW[1]}, "
          "5 seeds; p = Welch t-test against `wager` (same training, model and eval cap).\n")
    print("| train caps | model | encoding | " + " | ".join(f"cap {c}" for c in EVAL_CAPS) + " |")
    print("|---|---|---|" + "---:|" * len(EVAL_CAPS))
    for caps in sorted({k[0] for k in res}):
        for model in ("transformer", "tokenmlp"):
            for enc in ENCODINGS:
                cells = []
                for c in EVAL_CAPS:
                    v = res.get((caps, model, enc, c))
                    if not v:
                        cells.append("")
                        continue
                    vals = np.array(list(v.values()))
                    cell = f"{vals.mean():.3f} (n={len(vals)})"
                    base = res.get((caps, model, "wager", c))
                    if enc != "wager" and base and len(base) > 1 and len(vals) > 1:
                        p = stats.ttest_ind(vals, list(base.values()), equal_var=False).pvalue
                        cell += f", p={p:.3f}"
                    seen = c in [int(x) for x in caps.split("-")]
                    cells.append(cell + (" *" if seen else ""))
                if any(cells):
                    print(f"| {caps} | {model} | {enc} | " + " | ".join(cells) + " |")
    print("\n* = cap seen in training; others are zero-shot.")
    worst = []
    for path in glob.glob(os.path.join(opts.out_dir, "cap2_2p_*_wager_traincap2_seed*.csv")):
        m = NAME.match(os.path.basename(path)[:-4])
        ref = (f"results/length/leduc_poker_2p_{m.group(2)}_tokensrelative_train_steps1000_lr"
               f"{LR[m.group(2)]}_wager_seed{m.group(5)}.csv")
        if os.path.exists(ref):
            a = {r["iteration"]: float(r["nash_conv"]) for r in csv.DictReader(open(path))}
            b = {r["iteration"]: float(r["nash_conv"]) for r in csv.DictReader(open(ref))}
            worst += [abs(a[i] - b[i]) for i in a if i in b]
    if worst:
        print(f"Reproduction check (regime A `wager` vs results/length, cap 2): largest difference "
              f"{max(worst):.2e} over {len(worst)} evaluations")


def plot(opts):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import plot_helpers as H

    res = load_results(opts.out_dir)
    if not res:
        raise SystemExit(f"no finished runs in {opts.out_dir}")
    randoms = RANDOM_NASHCONV
    path = os.path.join(opts.out_dir, "random_nashconv.json")
    if os.path.exists(path):
        with open(path) as f:
            randoms = {int(k): v for k, v in json.load(f).items()}
    colors = {"wager": H.GREEN, "level": H.YELLOW, "depth": H.PURPLE, "pot": H.RED,
              "nopos": H.GRAY}
    labels = {"wager": "wager encoding (current method)", "level": "+ raise level",
              "depth": "+ raise level, 1/cap", "pot": "+ raise level, 1/cap, pot odds",
              "nopos": "+ raise level, 1/cap, pot odds, no positions"}
    H.setup()
    regimes = sorted({key[0] for key in res}, key=len)
    fig, axes = plt.subplots(2, len(regimes), figsize=(7.5 * len(regimes), 9.5), squeeze=False)
    for row, model in enumerate(["transformer", "tokenmlp"]):
        for col, caps in enumerate(regimes):
            ax = axes[row, col]
            seen = [int(x) for x in caps.split("-")]
            for c in seen:
                ax.axvspan(c - 0.35, c + 0.35, color="#000000", alpha=0.05, lw=0)
            for k, enc in enumerate(ENCODINGS):
                xs = []
                means = []
                halves = []
                for c in EVAL_CAPS:
                    v = res.get((caps, model, enc, c))
                    if not v:
                        continue
                    vals = np.array(list(v.values())) / randoms[c]
                    xs.append(c + (k - 2) * 0.07)
                    means.append(vals.mean())
                    halves.append(H.ci95(vals))
                if xs:
                    ax.errorbar(xs, means, yerr=halves, color=colors[enc], marker="o", ms=6, lw=2,
                                capsize=3, label=labels[enc])
            names = []
            for c in EVAL_CAPS:
                if c in seen:
                    names.append(f"cap {c}\n(trained)")
                else:
                    names.append(f"cap {c}\n(never seen)")
            ax.set_xticks(EVAL_CAPS)
            ax.set_xticklabels(names)
            H.grid(ax)
            if model == "transformer":
                model_name = "Transformer"
            else:
                model_name = "Token MLP"
            ax.set_title(f"{model_name}, trained on cap {' and '.join(str(c) for c in seen)}")
            ax.set_ylabel("Exploitability / a random player's\n(lower is better)")
    handles, names = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, names, loc="upper left", bbox_to_anchor=(0.01, 1.0), ncol=3)
    fig.tight_layout(rect=(0, 0, 1, 0.92), h_pad=3)
    H.title(fig, "Ablation: do betting-depth features help a network play longer betting it never "
            "trained on?",
            "2-player Leduc variants; cap N = at most N bets or raises per betting round. Gray "
            "columns = caps seen in training, the others are zero-shot.")
    H.footnote(fig, f"Score = average exploitability over iterations {WINDOW[0]}-{WINDOW[1]}, "
               "divided by a random player's exploitability in the same game, so games of "
               "different sizes can be compared. Point = average of the seeds, bar = 95% "
               "confidence interval.")
    H.save(fig, opts.fig)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description='ABLATION EXPERIMENT: betting-depth features for zero-shot transfer to longer betting.')
    sub = ap.add_subparsers(dest="command", required=True)
    t = sub.add_parser("train", help="one ablation run")
    t.add_argument("--model", choices=sorted(LR), required=True)
    t.add_argument("--encoding", choices=list(ENCODINGS), required=True)
    t.add_argument("--train-caps", type=int, nargs="+", default=[2])
    t.add_argument("--eval-caps", type=int, nargs="+", default=list(EVAL_CAPS))
    t.add_argument("--seed", type=int, default=0)
    t.add_argument("--iterations", type=int, default=200)
    t.add_argument("--eval-every", type=int, default=5)
    t.add_argument("--traversal-budget", type=int, default=600,
                   help="traversals per iteration over all (game, seat) pairs (600 = 300 per seat "
                        "for one 2-player game, as the main runs)")
    t.add_argument("--train-steps", type=int, default=1000)
    t.add_argument("--lr", type=float, default=None, help="default: the main runs' lr per model")
    d = sub.add_parser("diagnose", help="step 0 on the saved results/length networks (no training)")
    d.add_argument("--cfr-iterations", type=int, default=1000)
    sub.add_parser("summary", help="table of window means and p values")
    sub.add_parser("plot", help="figures/leduc_wager/9_ablation_betting.png").add_argument(
        "--fig", default="figures/leduc_wager/9_ablation_betting.png")
    for p in (t, d) + tuple(sub.choices[k] for k in ("summary", "plot")):
        p.add_argument("--out-dir", default=OUT_DIR)
    opts = ap.parse_args()
    {"train": train, "diagnose": diagnose, "summary": summary, "plot": plot}[opts.command](opts)
