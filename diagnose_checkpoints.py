import argparse
import csv
import glob
import json
import os
import re
import time
from types import SimpleNamespace

from tensorflow import keras

import numpy as np
from open_spiel.python import policy as policy_lib
from open_spiel.python.algorithms import exploitability

import games
from deep_cfr import DeepCFR
from run import solver_kwargs


def load_settings(csv_path):
    with open(csv_path.replace(".csv", ".json")) as f:
        rec = json.load(f)
    return SimpleNamespace(**rec), rec


def logged_nashconv(stem, n):
    path = re.sub(r"_(\d+)p_", f"_{n}p_", os.path.basename(stem), count=1)
    path = os.path.join(os.path.dirname(stem), path + ".csv")
    if not os.path.exists(path):
        return {}
    with open(path) as f:
        return {int(r["iteration"]): float(r["nash_conv"]) for r in csv.DictReader(f)}


def regret_matching_policy(solver, game, net):
    tabular = policy_lib.TabularPolicy(game)
    inputs = np.stack([solver.featurize(s, s.current_player()) for s in tabular.states])
    regrets = np.concatenate([solver.predict(net, inputs[i:i + 4096])
                              for i in range(0, len(inputs), 4096)])
    legal = tabular.legal_actions_mask.astype(bool)
    positive = np.where(legal, np.maximum(regrets, 0), 0)
    total = positive.sum(1, keepdims=True)
    best = np.where(legal, regrets, -np.inf).argmax(1)
    fallback = np.zeros_like(positive)
    fallback[np.arange(len(best)), best] = 1
    probs = np.where(total > 0, positive / np.maximum(total, 1e-30), fallback)
    tabular.action_probability_array = probs
    return tabular


def policy_nashconv(solver, game, nets):
    solver.policy_nets = nets
    solver.policy_net = nets[0]
    return exploitability.nash_conv(game, solver.average_policy(game))


def memory_rows(mem, bins=10):
    t = mem["t"]
    top = mem["sigma"].max(1)
    w = t / t.max()
    edges = np.linspace(0, t.max(), bins + 1)
    rows = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        sel = (t > lo) & (t <= hi)
        if not sel.any():
            continue
        label = f"{int(lo) + 1}-{int(hi)}"
        rows += [("memory_share", label, sel.mean()), ("memory_weight_share", label, w[sel].sum() / w.sum()),
                 ("memory_mean_max_prob", label, top[sel].mean()),
                 ("memory_frac_deterministic", label, (top[sel] > 0.99).mean())]
    rows.append(("memory_size", "all", len(t)))
    rows.append(("memory_num_added", "all", int(mem["num_added"])))
    return rows


def main():
    parser = argparse.ArgumentParser(description="Measure a run's saved checkpoints to see why its NashConv rises late.")
    parser.add_argument("run_csv", help="any of the run's result CSVs (one per evaluated count)")
    parser.add_argument("--refits", type=int, default=5, help="refits at the run's learning rate")
    parser.add_argument("--variant-refits", type=int, default=2,
                        help="refits for each of the lr0.001 and lr-decay variants")
    parser.add_argument("--refit-seed", type=int, default=1000)
    parser.add_argument("--iterations", type=int, nargs="*", default=None,
                        help="only these saved iterations (default: all)")
    opts = parser.parse_args()

    args, rec = load_settings(opts.run_csv)
    stem = opts.run_csv[:-4]
    wanted = re.sub(r"_(\d+)p_", "_Np_", os.path.basename(stem) + "_checkpoints", count=1)
    ckpt_dirs = []
    for d in glob.glob(os.path.join(os.path.dirname(stem), "*_checkpoints")):
        if re.sub(r"_(\d+)p_", "_Np_", os.path.basename(d), count=1) == wanted:
            ckpt_dirs.append(d)
    if len(ckpt_dirs) != 1:
        raise SystemExit(f"expected one checkpoint folder for {stem}, found {ckpt_dirs}")
    folder = ckpt_dirs[0]
    saved = sorted(int(m.group(1)) for f in os.listdir(folder)
                   if (m := re.match(r"t(\d+)\.strategy_memory\.npz$", f)))
    if opts.iterations:
        saved = [t for t in saved if t in opts.iterations]
    eval_counts = [n for n in args.players if n not in args.no_eval] + list(args.eval_players)
    eval_games = {n: games.load(args.game, n) for n in eval_counts}
    logged = {n: logged_nashconv(stem, n) for n in eval_counts}

    solver = DeepCFR([games.load(args.game, n) for n in args.players],
                     **solver_kwargs(args, rec["traversals_per_pair"], rec["train_steps_per_training"]))
    out_path = folder[:-len("_checkpoints")] + "_diagnosis.csv"
    done = set()
    if os.path.exists(out_path):
        with open(out_path) as f:
            done = {int(r["t"]) for r in csv.DictReader(f) if r["measure"] == "done"}
    new = not os.path.exists(out_path)
    with open(out_path, "a", newline="") as f:
        w = csv.writer(f)
        if new:
            w.writerow(["t", "players", "measure", "variant", "refit", "value"])
        for t in saved:
            if t in done:
                print(f"t={t}: already diagnosed, skipped")
                continue
            start = time.time()
            prefix = os.path.join(folder, f"t{t}")
            mem = np.load(prefix + ".strategy_memory.npz")
            for measure, label, value in memory_rows(mem):
                w.writerow([t, "", measure, label, "", value])
            solver.strategy_memory.items = list(zip(mem["x"], mem["t"].astype(float), mem["sigma"]))

            saved_policy = keras.Sequential([solver.new_net(keep_head=True), keras.layers.Softmax()])
            saved_policy(np.zeros([1, *solver.input_shape()]))
            saved_policy.load_weights(prefix + ".policy.weights.h5")
            adv = solver.new_net()
            adv.load_weights(prefix + ".adv0.weights.h5")
            for n, game in eval_games.items():
                nc = policy_nashconv(solver, game, [saved_policy])
                w.writerow([t, n, "saved_policy", "", "", nc])
                if t in logged[n] and abs(nc - logged[n][t]) > 1e-6 * max(1, abs(nc)):
                    print(f"WARNING t={t} {n}p: saved policy {nc:.6f} != logged {logged[n][t]:.6f}")
                cur = exploitability.nash_conv(game, regret_matching_policy(solver, game, adv))
                w.writerow([t, n, "current_strategy", "", "", cur])
            f.flush()

            run_lr = solver.lr
            variants = [(f"lr{run_lr:g}", run_lr, False, opts.refits),
                        ("lr0.001", 1e-3, False, opts.variant_refits),
                        ("lr-decay", run_lr, True, opts.variant_refits)]
            for name, lr, decay, k_max in variants:
                if name == "lr0.001" and abs(run_lr - 1e-3) < 1e-12:
                    continue
                solver.lr = lr
                for k in range(k_max):
                    keras.utils.set_random_seed(opts.refit_seed + 97 * t + k)
                    net, loss = solver.train_net(solver.strategy_memory, softmax=True, decay=decay)
                    w.writerow([t, "", "refit_loss", name, k, loss])
                    for n, game in eval_games.items():
                        w.writerow([t, n, "refit", name, k, policy_nashconv(solver, game, [net])])
                    f.flush()
                solver.lr = run_lr
            w.writerow([t, "", "done", "", "", time.time() - start])
            f.flush()
            print(f"t={t}: done in {time.time() - start:.0f}s", flush=True)
    print(f"Saved {out_path}")


if __name__ == "__main__":
    main()
