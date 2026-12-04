import argparse
import csv
import json
import os
import platform
import resource
import subprocess
import sys
import time
from importlib.metadata import version

import tensorflow as tf
import numpy as np
import pyspiel
from tensorflow import keras

import holdem
import tokenizer


class TimedSolver(holdem.HoldemDeepCFR):
    nodes = 0

    def traverse(self, *args, **kwargs):
        self.nodes += 1
        return super().traverse(*args, **kwargs)


def machine():
    def sysctl(key):
        try:
            return subprocess.run(["sysctl", "-n", key], capture_output=True, text=True).stdout.strip()
        except OSError:
            return ""
    mem = sysctl("hw.memsize")
    return dict(platform=platform.platform(), cpu=sysctl("machdep.cpu.brand_string") or platform.processor(),
                logical_cpus=os.cpu_count(), ram_gb=round(int(mem) / 2**30, 1) if mem.isdigit() else None,
                python=sys.version.split()[0], tensorflow=tf.__version__,
                keras=keras.__version__, numpy=np.__version__,
                tf_devices=[d.device_type for d in tf.config.list_physical_devices()])


def peak_rss_mb():
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return rss / 2**20 if sys.platform == "darwin" else rss / 2**10


def solver_for(args, game):
    return TimedSolver(game, wager=args.arm == "B", model_type=args.model, traversals=args.traversals,
                       train_steps=args.train_steps, batch_size=args.batch_size, lr=args.lr,
                       warmup_steps=args.warmup, d_model=args.d_model, num_layers=args.layers,
                       memory_size=args.memory_size)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=list(holdem.MODELS), default="tokenmlp")
    ap.add_argument("--arm", choices=["A", "B"], default="A",
                    help="A = common Hold'em encoding; B = A + the two wager features")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--iterations", type=int, default=5)
    ap.add_argument("--traversals", type=int, default=200, help="per player per iteration")
    ap.add_argument("--train-steps", type=int, default=200)
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--lr", type=float, default=None,
                    help="default: the model's lr in the Leduc wager runs (tokenmlp 1e-3, transformer 3e-3)")
    ap.add_argument("--warmup", type=int, default=20, help="run.py's default for token models")
    ap.add_argument("--d-model", type=int, default=32)
    ap.add_argument("--layers", type=int, default=2)
    ap.add_argument("--memory-size", type=int, default=1_000_000)
    ap.add_argument("--eval-deals", type=int, default=2000, help="each played from both seats")
    ap.add_argument("--eval-seed", type=int, default=12345, help="same deals for every run")
    ap.add_argument("--out-dir", default="results/diag_holdem/laptop_pilot")
    ap.add_argument("--reference", action="store_true",
                    help="only evaluate untrained reference agents (uniform random, always call) "
                         "on the same deals, for scale; --arm is ignored")
    args = ap.parse_args()

    if args.lr is None:
        args.lr = {"tokenmlp": 1e-3, "transformer": 3e-3}[args.model]
    os.makedirs(args.out_dir, exist_ok=True)
    if args.reference:
        deals = holdem.make_deals(args.eval_deals, args.eval_seed)
        def uniform_random(x):
            return np.full((len(x), 3), 1 / 3)

        def always_call(x):
            return np.tile([0.0, 1.0, 0.0], (len(x), 1))

        agents = {"uniform_random": uniform_random, "always_call": always_call}
        out = {}
        for agent, probs in agents.items():
            out[agent] = holdem.evaluate(probs, holdem.encode, deals, seed=args.eval_seed)
            for opp, r in out[agent].items():
                print(f"  {agent:14s} vs {opp:12s}: {r['bb_per_100']:+8.1f} bb/100 "
                      f"(± {r['se']:.1f} SE, {r['hands']} hands)")
        with open(os.path.join(args.out_dir, "holdem_reference_agents.json"), "w") as f:
            json.dump(dict(eval_deals=args.eval_deals, eval_seed=args.eval_seed, results=out), f,
                      indent=2)
        return
    name = f"holdem_{args.model}_arm{args.arm}_seed{args.seed}"
    prefix = os.path.join(args.out_dir, name)
    keras.utils.set_random_seed(args.seed)
    game = holdem.load()
    solver = solver_for(args, game)
    print(f"{name}: {holdem.GAME_STRING}")
    print(f"inputs {solver.input_shape()}, params {solver.new_net().count_params()}")

    rows, start = [], time.perf_counter()
    for t in range(1, args.iterations + 1):
        t0, adv0, n0 = time.perf_counter(), solver.seconds["adv_train"], solver.nodes
        loss = solver.run_iteration(t)
        total = time.perf_counter() - t0
        adv = solver.seconds["adv_train"] - adv0
        rows.append(dict(iteration=t, traversal_s=total - adv, adv_train_s=adv, adv_loss=float(loss),
                         nodes=solver.nodes - n0,
                         adv_memory=len(solver.advantage_memories[0].items),
                         strategy_memory=len(solver.strategy_memory.items)))
        r = rows[-1]
        print(f"  it {t}: traversal {r['traversal_s']:.1f}s ({r['nodes']} nodes), adv train "
              f"{r['adv_train_s']:.1f}s, loss {r['adv_loss']:.5f}, memories {r['adv_memory']}/"
              f"{r['strategy_memory']}", flush=True)
    solver.train_policy_net()
    train_wall = time.perf_counter() - start
    solver.policy_net.save_weights(prefix + ".policy.weights.h5")

    fresh = solver_for(args, game)
    policy = keras.Sequential([fresh.new_net(policy=True), keras.layers.Softmax()])
    policy(np.zeros([1, *fresh.input_shape()]))
    policy.load_weights(prefix + ".policy.weights.h5")
    fresh.policy_net = policy
    probe = np.stack([s[0] for s in solver.strategy_memory.items[:512]])
    reload_diff = float(np.abs(solver.predict(solver.policy_net, probe)
                               - fresh.predict(policy, probe)).max())
    print(f"  reloaded policy: max |difference| on 512 inputs = {reload_diff:.2e}")

    t0 = time.perf_counter()
    deals = holdem.make_deals(args.eval_deals, args.eval_seed)
    def network_policy(x):
        return fresh.predict(policy, x)

    evaluation = holdem.evaluate(network_policy, fresh.featurize, deals, seed=args.eval_seed,
                                 game=game)
    eval_s = time.perf_counter() - t0
    for opp, r in evaluation.items():
        print(f"  vs {opp:12s}: {r['bb_per_100']:+8.1f} bb/100 (± {r['se']:.1f} SE, {r['hands']} hands)"
              f"   [as BB {r['as_big_blind']:+.0f}, as SB {r['as_small_blind']:+.0f}]")

    timing = dict(traversal_s=sum(r["traversal_s"] for r in rows),
                  adv_train_s=solver.seconds["adv_train"],
                  policy_train_s=solver.seconds["policy_train"], eval_s=eval_s,
                  train_wall_s=train_wall, nodes=solver.nodes,
                  us_per_node=1e6 * sum(r["traversal_s"] for r in rows) / max(solver.nodes, 1),
                  adv_trainings=2 * args.iterations,
                  s_per_adv_training=solver.seconds["adv_train"] / (2 * args.iterations),
                  eval_hands=sum(r["hands"] for r in evaluation.values()))
    record = dict(name=name, label="FEASIBILITY CHECK (pilot, 1 seed): not a scientific result",
                  game=holdem.GAME_STRING, arm=args.arm, wager_features=args.arm == "B",
                  model=args.model, settings=vars(args), input_shape=solver.input_shape(),
                  num_params=int(solver.policy_net.count_params()), nash_conv="disabled",
                  timing=timing, peak_rss_mb=peak_rss_mb(), reload_max_abs_diff=reload_diff,
                  evaluation=evaluation, iterations=rows, machine=machine(),
                  openspiel=version("open_spiel"))
    with open(prefix + ".json", "w") as f:
        json.dump(record, f, indent=2)
    with open(prefix + ".csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"  timing: traversal {timing['traversal_s']:.0f}s, adv train {timing['adv_train_s']:.0f}s, "
          f"policy train {timing['policy_train_s']:.0f}s, eval {eval_s:.0f}s; peak RSS "
          f"{record['peak_rss_mb']:.0f} MB")
    print(f"Saved {prefix}.json / .csv / .policy.weights.h5")


if __name__ == "__main__":
    main()
