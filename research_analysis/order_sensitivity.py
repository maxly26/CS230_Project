import csv
import glob
import os
import sys

import numpy as np
import tensorflow as tf

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
os.chdir(ROOT)

from scipy import stats
from open_spiel.python.algorithms import exploitability

from analyze import load

GROUPS = {
    "Transformer": "results/runs/kuhn_poker_2p_transformer_tokensrelative_train_steps1000_lr0.003_train2-3p_seed*.policy.weights.h5",
    "Token MLP": "results/runs/kuhn_poker_2p_tokenmlp_tokensrelative_train_steps1000_lr0.001_train2-3p_seed*.policy.weights.h5",
    "Transformer, uniform mixing": "results/runs/kuhn_poker_2p_transformer_tokensrelative_train_steps1000_lr0.003_mix-uniform_train2-3p_seed*.policy.weights.h5",
}


def nash_conv(weights, n, mode):
    solver, game, _ = load(weights, n)
    net = solver.policy_net.layers[0]
    if mode == "removed":
        net.positions = tf.zeros_like(net.positions)
    elif mode == "shuffled":
        rng = np.random.default_rng(1234 + n)
        featurize = solver.featurize

        def shuffled(state, player):
            x = featurize(state, player).copy()
            k = int((x[:, 0] != 0).sum())
            x[1:k] = x[1 + rng.permutation(k - 1)]
            return x
        solver.featurize = shuffled
    return exploitability.nash_conv(game, solver.average_policy(game))


def main():
    rows = []
    for label, pattern in GROUPS.items():
        for weights in sorted(glob.glob(pattern)):
            seed = int(weights.split("_seed")[1].split(".")[0])
            for n in (2, 3, 4):
                intact = nash_conv(weights, n, "intact")
                shuffled = nash_conv(weights, n, "shuffled")
                ablated = nash_conv(weights, n, "removed")
                logged_csv = weights.replace("kuhn_poker_2p_", f"kuhn_poker_{n}p_").replace(
                    ".policy.weights.h5", ".csv")
                with open(logged_csv) as f:
                    logged = float(list(csv.DictReader(f))[-1]["nash_conv"])
                rows.append(dict(model=label, seed=seed, players=n,
                                 kind="zero-shot" if n == 4 else "seen",
                                 nashconv_final_logged=logged, nashconv_final_reloaded=intact,
                                 nashconv_positions_shuffled=shuffled,
                                 nashconv_positions_removed=ablated,
                                 increase_shuffled=shuffled - intact,
                                 increase_removed=ablated - intact))
                print(f"{label:28s} seed {seed} {n}p  intact {intact:.4f} (logged {logged:.4f})"
                      f"  shuffled {shuffled:.4f}  no positions {ablated:.4f}", flush=True)
    with open(os.path.join(HERE, "tables", "order_sensitivity.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    summary = []
    for label in GROUPS:
        for n in (2, 3, 4):
            r = [x for x in rows if x["model"] == label and x["players"] == n]
            if len(r) < 2:
                continue
            a = np.array([x["nashconv_final_reloaded"] for x in r])
            sh = np.array([x["nashconv_positions_shuffled"] for x in r])
            b = np.array([x["nashconv_positions_removed"] for x in r])
            t_sh, t_rm = stats.ttest_rel(sh, a), stats.ttest_rel(b, a)
            summary.append(dict(model=label, players=n, n_seeds=len(r), intact_mean=a.mean(),
                                shuffled_mean=sh.mean(), shuffled_increase=(sh - a).mean(),
                                shuffled_sd_increase=(sh - a).std(ddof=1),
                                p_paired_shuffled=t_sh.pvalue,
                                seeds_worse_shuffled=int((sh > a).sum()),
                                removed_mean=b.mean(), removed_increase=(b - a).mean(),
                                removed_sd_increase=(b - a).std(ddof=1),
                                p_paired_removed=t_rm.pvalue, seeds_worse_removed=int((b > a).sum()),
                                max_reload_mismatch=max(abs(x["nashconv_final_reloaded"]
                                                            - x["nashconv_final_logged"]) for x in r)))
    with open(os.path.join(HERE, "tables", "order_sensitivity_summary.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(summary[0]))
        w.writeheader()
        for s in summary:
            w.writerow({k: f"{v:.6g}" if isinstance(v, float) else v for k, v in s.items()})
    for s in summary:
        print(s)


if __name__ == "__main__":
    main()
