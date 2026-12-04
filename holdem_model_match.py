import argparse
import csv
import json
import os
import time

import numpy as np

import holdem
from holdem_head_to_head import find_agents, load_agent, play_match, summarize, print_training_results

SAME_BUDGET_KEYS = ["iterations", "traversals", "train_steps", "batch_size", "memory_size"]


def check_same_budget(agents):
    first = agents[0]
    for agent in agents[1:]:
        for key in SAME_BUDGET_KEYS:
            if agent["settings"][key] != first["settings"][key]:
                raise SystemExit(f"{agent['name']} was trained with {key}={agent['settings'][key]} "
                                 f"but {first['name']} with {key}={first['settings'][key]}, "
                                 f"so they can't be compared")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results-dir", default="results/diag_holdem/full")
    ap.add_argument("--arms", nargs="+", choices=["A", "B"], default=["A", "B"])
    ap.add_argument("--deals", type=int, default=20000,
                    help="deals per match; each deal is played twice, with the seats swapped")
    ap.add_argument("--seed", type=int, default=12345)
    ap.add_argument("--out-dir", default="results/diag_holdem/model_match")
    args = ap.parse_args()

    game = holdem.load()
    deals = holdem.make_deals(args.deals, args.seed)
    os.makedirs(args.out_dir, exist_ok=True)
    for arm in args.arms:
        t_paths = find_agents(args.results_dir, "transformer", arm)
        m_paths = find_agents(args.results_dir, "tokenmlp", arm)
        if not t_paths or not m_paths:
            print(f"arm {arm}: skipped, found {len(t_paths)} transformer and {len(m_paths)} token MLP runs")
            continue
        prefix = os.path.join(args.out_dir, f"transformer_vs_tokenmlp_arm{arm}_{len(t_paths)}x{len(m_paths)}_"
                                            f"{args.deals}deals")
        if os.path.exists(prefix + ".json"):
            print(f"arm {arm}: skipped, {prefix}.json already exists")
            continue
        t_agents = []
        for path in t_paths:
            t_agents.append(load_agent(path, game))
        m_agents = []
        for path in m_paths:
            m_agents.append(load_agent(path, game))
        check_same_budget(t_agents + m_agents)
        print(f"\narm {arm}: {len(t_agents)} transformer agents x {len(m_agents)} token MLP agents, "
              f"{args.deals} deals per match, each played from both seats")
        print_training_results(t_agents + m_agents)
        print("  Matches (bb/100 won by the transformer; ± = deal noise only):")
        rows = []
        matrix = np.zeros((len(t_agents), len(m_agents)))
        for ti, t in enumerate(t_agents):
            for mi, m in enumerate(m_agents):
                start = time.perf_counter()
                result = play_match(t, m, deals, args.seed, game)
                seconds = time.perf_counter() - start
                matrix[ti, mi] = result["bb_per_100"]
                row = dict(arm=arm, transformer_seed=t["seed"], tokenmlp_seed=m["seed"])
                row.update(result)
                row["seconds"] = round(seconds, 1)
                rows.append(row)
                print(f"    transformer seed {t['seed']} vs token MLP seed {m['seed']}: "
                      f"{result['bb_per_100']:+7.1f} (± {result['se']:.1f})   {seconds:.0f} s", flush=True)
        s = summarize(matrix)
        summary = dict(mean_bb_per_100=s["mean_bb_per_100"], matches=s["matches"],
                       matches_won_by_transformer=s["matches_won_by_b"],
                       transformer_seed_means=s["b_seed_means"], tokenmlp_seed_means=s["a_seed_means"],
                       se_across_seeds=s["se_across_seeds"], t=s["t"], df=s["df"], p_two_sided=s["p_two_sided"])
        print(f"\n  arm {arm}: the transformer wins {summary['mean_bb_per_100']:+.1f} bb/100 from the token MLP, "
              f"averaged over {summary['matches']} matches")
        if summary["se_across_seeds"] is not None:
            print(f"    ± {summary['se_across_seeds']:.1f} standard error across training seeds, "
                  f"t = {summary['t']:.2f}, df = {summary['df']}, two-sided p = {summary['p_two_sided']:.3f}")
        print(f"    the transformer won {summary['matches_won_by_transformer']} of the {summary['matches']} matches")
        parts = []
        for agent, value in zip(t_agents, summary["transformer_seed_means"]):
            parts.append(f"seed {agent['seed']} {value:+.1f}")
        print("    each transformer, averaged over the token MLPs: " + ", ".join(parts))
        parts = []
        for agent, value in zip(m_agents, summary["tokenmlp_seed_means"]):
            parts.append(f"seed {agent['seed']} {value:+.1f}")
        print("    each token MLP, averaged over the transformers (transformer's winnings): " + ", ".join(parts))
        record = dict(arm=arm, results_dir=args.results_dir, deals=args.deals, seed=args.seed,
                      transformer_agents=[t["name"] for t in t_agents],
                      tokenmlp_agents=[m["name"] for m in m_agents], summary=summary, matches=rows)
        with open(prefix + ".json", "w") as f:
            json.dump(record, f, indent=2)
        with open(prefix + ".csv", "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        print(f"  Saved {prefix}.json / .csv")


if __name__ == "__main__":
    main()
