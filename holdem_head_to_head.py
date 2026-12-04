import argparse
import csv
import glob
import json
import os
import re
import time

import numpy as np
from scipy import stats
from tensorflow import keras

import holdem
from holdem_pilot import solver_for

SAME_BUDGET_KEYS = ["iterations", "traversals", "train_steps", "batch_size", "memory_size",
                    "d_model", "layers", "lr", "warmup"]


def find_agents(results_dir, model, arm):
    found = []
    for path in glob.glob(os.path.join(results_dir, f"holdem_{model}_arm{arm}_seed*.json")):
        seed = re.search(r"seed(\d+)\.json$", path)
        weights = path[:-len(".json")] + ".policy.weights.h5"
        if seed and os.path.exists(weights):
            found.append((int(seed.group(1)), path))
    found.sort()
    paths = []
    for seed, path in found:
        paths.append(path)
    return paths


def load_agent(json_path, game):
    with open(json_path) as f:
        record = json.load(f)
    settings = argparse.Namespace(**record["settings"])
    solver = solver_for(settings, game)
    policy = keras.Sequential([solver.new_net(policy=True), keras.layers.Softmax()])
    policy(np.zeros([1, *solver.input_shape()]))
    policy.load_weights(json_path[:-len(".json")] + ".policy.weights.h5")
    solver.policy_net = policy

    def probs(x):
        return solver.predict(policy, x)

    return dict(name=record["name"], arm=settings.arm, seed=settings.seed,
                settings=record["settings"], evaluation=record["evaluation"], probs=probs,
                featurize=solver.featurize)


def check_same_budget(agents):
    first = agents[0]
    for agent in agents[1:]:
        for key in SAME_BUDGET_KEYS:
            if agent["settings"][key] != first["settings"][key]:
                raise SystemExit(f"{agent['name']} was trained with {key}={agent['settings'][key]} "
                                 f"but {first['name']} with {key}={first['settings'][key]}, "
                                 f"so they can't be compared")


def play_match(first, second, deals, seed, game):
    payoff = np.zeros((len(deals), 2))
    for seat in (0, 1):
        if seat == 0:
            at_position = [first, second]
        else:
            at_position = [second, first]
        states = [game.new_initial_state() for _ in deals]
        next_card = [0] * len(deals)
        rngs = []
        for i in range(len(deals)):
            rngs.append([np.random.default_rng([seed, i, 0]), np.random.default_rng([seed, i, 1])])
        while True:
            waiting = [[], []]
            for i, s in enumerate(states):
                while s.is_chance_node():
                    s.apply_action(int(deals[i][next_card[i]]))
                    next_card[i] += 1
                if not s.is_terminal():
                    waiting[s.current_player()].append(i)
            if not waiting[0] and not waiting[1]:
                break
            for position in (0, 1):
                if not waiting[position]:
                    continue
                agent = at_position[position]
                x = np.stack([agent["featurize"](states[i], position) for i in waiting[position]])
                probs = agent["probs"](x)
                for i, p in zip(waiting[position], probs):
                    legal = states[i].legal_actions()
                    q = np.maximum(np.asarray(p, dtype=np.float64)[legal], 0)
                    if q.sum() > 0:
                        q = q / q.sum()
                    else:
                        q = np.full(len(legal), 1 / len(legal))
                    states[i].apply_action(legal[rngs[i][position].choice(len(legal), p=q)])
        for i, s in enumerate(states):
            payoff[i, seat] = s.returns()[seat]
    per_deal = payoff.mean(1) / holdem.BIG_BLIND * 100
    return dict(bb_per_100=float(per_deal.mean()),
                se=float(per_deal.std(ddof=1) / np.sqrt(len(deals))),
                as_big_blind=float(payoff[:, 0].mean() / holdem.BIG_BLIND * 100),
                as_small_blind=float(payoff[:, 1].mean() / holdem.BIG_BLIND * 100),
                hands=int(2 * len(deals)))


def summarize(matrix):
    num_b, num_a = matrix.shape
    b_means = matrix.mean(axis=1)
    a_means = matrix.mean(axis=0)
    summary = dict(mean_bb_per_100=float(matrix.mean()), matches=int(matrix.size),
                   matches_won_by_b=int((matrix > 0).sum()),
                   b_seed_means=[float(v) for v in b_means],
                   a_seed_means=[float(v) for v in a_means],
                   se_across_seeds=None, t=None, df=None, p_two_sided=None)
    if num_b >= 2 and num_a >= 2:
        se = np.sqrt(b_means.var(ddof=1) / num_b + a_means.var(ddof=1) / num_a)
        df = min(num_b, num_a) - 1
        t = matrix.mean() / se
        summary["se_across_seeds"] = float(se)
        summary["t"] = float(t)
        summary["df"] = int(df)
        summary["p_two_sided"] = float(2 * stats.t.sf(abs(t), df))
    return summary


def print_training_results(agents):
    print("  Each agent's own end-of-training check, bb/100 against fixed opponents "
          "(it should clearly beat always call):")
    for agent in agents:
        e = agent["evaluation"]
        print(f"    {agent['name']:32s} vs random {e['random']['bb_per_100']:+7.1f}   "
              f"vs always call {e['always_call']['bb_per_100']:+7.1f} "
              f"(± {e['always_call']['se']:.1f})   "
              f"vs always raise {e['always_raise']['bb_per_100']:+7.1f}")


def print_summary(model, summary, b_agents, a_agents):
    print(f"\n  {model}: arm B wins {summary['mean_bb_per_100']:+.1f} bb/100 from arm A, "
          f"averaged over {summary['matches']} matches")
    if summary["se_across_seeds"] is None:
        print("    (an error bar across training seeds needs at least 2 seeds of each arm)")
    else:
        print(f"    ± {summary['se_across_seeds']:.1f} standard error across training seeds, "
              f"t = {summary['t']:.2f}, df = {summary['df']}, "
              f"two-sided p = {summary['p_two_sided']:.3f}")
    print(f"    arm B won {summary['matches_won_by_b']} of the {summary['matches']} matches")
    parts = []
    for agent, value in zip(b_agents, summary["b_seed_means"]):
        parts.append(f"seed {agent['seed']} {value:+.1f}")
    print("    each B agent, averaged over the A agents: " + ", ".join(parts))
    parts = []
    for agent, value in zip(a_agents, summary["a_seed_means"]):
        parts.append(f"seed {agent['seed']} {value:+.1f}")
    print("    each A agent, averaged over the B agents (B's winnings): " + ", ".join(parts))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results-dir", default="results/diag_holdem/full",
                    help="folder with the finished holdem_pilot.py runs (.json + .policy.weights.h5)")
    ap.add_argument("--models", nargs="+", choices=list(holdem.MODELS), default=list(holdem.MODELS))
    ap.add_argument("--deals", type=int, default=20000,
                    help="deals per match; each deal is played twice, with the seats swapped")
    ap.add_argument("--seed", type=int, default=12345,
                    help="seeds the deals and the agents' random draws (12345 = the training runs' "
                         "own evaluation deals)")
    ap.add_argument("--out-dir", default="results/diag_holdem/head_to_head")
    args = ap.parse_args()

    game = holdem.load()
    deals = holdem.make_deals(args.deals, args.seed)
    os.makedirs(args.out_dir, exist_ok=True)
    for model in args.models:
        b_paths = find_agents(args.results_dir, model, "B")
        a_paths = find_agents(args.results_dir, model, "A")
        if not b_paths or not a_paths:
            print(f"{model}: skipped, found {len(a_paths)} finished arm A runs and {len(b_paths)} "
                  f"arm B runs in {args.results_dir} (needs at least one of each)")
            continue
        prefix = os.path.join(args.out_dir, f"head_to_head_{model}_{len(b_paths)}Bx{len(a_paths)}A_"
                                            f"{args.deals}deals")
        if os.path.exists(prefix + ".json"):
            print(f"{model}: skipped, {prefix}.json already exists (move it away or use another "
                  f"--out-dir to redo it)")
            continue
        b_agents = []
        for path in b_paths:
            b_agents.append(load_agent(path, game))
        a_agents = []
        for path in a_paths:
            a_agents.append(load_agent(path, game))
        check_same_budget(b_agents + a_agents)
        print(f"\n{model}: {len(b_agents)} arm B agents x {len(a_agents)} arm A agents, "
              f"{args.deals} deals per match, each played from both seats")
        print_training_results(a_agents + b_agents)
        print("  Matches (bb/100 won by the B agent; ± = deal noise only):")
        rows = []
        matrix = np.zeros((len(b_agents), len(a_agents)))
        for bi, b in enumerate(b_agents):
            for ai, a in enumerate(a_agents):
                start = time.perf_counter()
                result = play_match(b, a, deals, args.seed, game)
                seconds = time.perf_counter() - start
                matrix[bi, ai] = result["bb_per_100"]
                row = dict(model=model, b_seed=b["seed"], a_seed=a["seed"])
                row.update(result)
                row["seconds"] = round(seconds, 1)
                rows.append(row)
                print(f"    B seed {b['seed']} vs A seed {a['seed']}: {result['bb_per_100']:+7.1f} "
                      f"(± {result['se']:.1f})   [B as big blind {result['as_big_blind']:+.0f}, "
                      f"as small blind {result['as_small_blind']:+.0f}]   {seconds:.0f} s", flush=True)
        summary = summarize(matrix)
        print_summary(model, summary, b_agents, a_agents)
        record = dict(model=model, results_dir=args.results_dir, deals=args.deals, seed=args.seed,
                      b_agents=[b["name"] for b in b_agents], a_agents=[a["name"] for a in a_agents],
                      summary=summary, matches=rows)
        with open(prefix + ".json", "w") as f:
            json.dump(record, f, indent=2)
        with open(prefix + ".csv", "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        print(f"  Saved {prefix}.json / .csv")


if __name__ == "__main__":
    main()
