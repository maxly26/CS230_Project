import argparse
import json
import os
from collections import defaultdict

from tensorflow import keras

import matplotlib.pyplot as plt
import numpy as np
import pyspiel
from open_spiel.python.algorithms import cfr, exploitability

import games
import tokenizer
from deep_cfr import DeepCFR, trim_padding

STATUS_NAMES = {tokenizer.YET_TO_ACT: "to act", tokenizer.PASSED: "passed", tokenizer.BET: "bet",
                tokenizer.CALLED: "called", tokenizer.FOLDED: "folded"}


def load(weights_path, num_players, game_name=None):
    settings_path = weights_path.replace(".policy.weights.h5", ".json")
    with open(settings_path) as f:
        args = json.load(f)
    game = games.load(game_name or args["game"], num_players)
    solver = DeepCFR([game], args.get("model", "transformer"), d_model=args["d_model"],
                     num_layers=args["layers"], shared=True,
                     relative_tokens=args.get("tokens") == "relative",
                     player_tokens=args.get("player_tokens", False),
                     decision_features=args.get("decision_features", False),
                     order_free=args.get("order_free", False),
                     hand_features=args.get("hand_features", False),
                     chip_actions=args.get("chip_actions", False),
                     no_seat=args.get("no_seat", False),
                     card_buckets=args.get("card_buckets", False),
                     relations=args.get("relations", []),
                     max_distance=args.get("max_distance", 3),
                     action_queries=args.get("action_queries", False),
                     action_queries_policy=args.get("action_queries_policy", False),
                     mixing=args.get("mixing", "attention"),
                     wager_relative=args.get("wager_relative", False))
    policy = keras.Sequential([solver.new_net(policy=True), keras.layers.Softmax()])
    policy(np.zeros([1, *solver.input_shape()]))
    policy.load_weights(weights_path)
    solver.policy_net = policy
    return solver, game, args


def token_label(row, relative):
    kind = row[0]
    if kind == tokenizer.CLS:
        return "[CLS]"
    if kind in (tokenizer.MY_CARD, tokenizer.PUBLIC_CARD):
        name = "my card" if kind == tokenizer.MY_CARD else "public"
        return f"{name} {row[4] / 100:.2f}" if relative else f"{name} r{row[1] - 1}"
    if kind == tokenizer.ACTION:
        action = ["pass", "bet"][row[1] - 1 - tokenizer.NUM_RANKS] if row[1] - 1 - tokenizer.NUM_RANKS < 2 else "act"
        if relative:
            who = "me" if row[2] == tokenizer.ME else f"opp+{round(row[5] / 100 * 10) / 10:g}"
        else:
            who = "me" if row[2] == 1 else f"seat{row[2]}"
        return f"{who} {action}"
    if kind == tokenizer.PLAYER:
        who = "me" if row[2] == tokenizer.ME else "opp"
        return f"[{who} {STATUS_NAMES.get(row[1], '?')}]"
    return "?"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("weights", help="results/runs/<run>.policy.weights.h5")
    ap.add_argument("--out-dir", default=os.path.join("figures", "other", "attention"))
    ap.add_argument("--players", type=int, required=True, help="player count to analyze")
    ap.add_argument("--cfr-iterations", type=int, default=300)
    ap.add_argument("--top", type=int, default=12, help="how many worst decisions to list")
    ap.add_argument("--plot", type=int, default=6, help="how many attention maps to draw")
    args = ap.parse_args()

    solver, game, settings = load(args.weights, args.players)
    if settings["game"] != "kuhn_poker":
        print("Note: the per-decision tables assume Kuhn's two actions (pass, bet).")
    relative = settings.get("tokens") == "relative"
    net_policy = solver.average_policy(game)
    net_nc = exploitability.nash_conv(game, net_policy)

    print(f"Tabular CFR, {args.cfr_iterations} iterations on {args.players} players...")
    cfr_solver = cfr.CFRSolver(game)
    for _ in range(args.cfr_iterations):
        cfr_solver.evaluate_and_update_policy()
    cfr_policy = cfr_solver.average_policy()
    print(f"NashConv  network {net_nc:.4f}   tabular CFR {exploitability.nash_conv(game, cfr_policy):.4f}\n")

    rows = []
    for i, state in enumerate(net_policy.states):
        p = state.current_player()
        info = state.information_state_string(p)
        net_bet = net_policy.action_probability_array[i][1]
        cfr_bet = cfr_policy.action_probabilities(state).get(1, 0.0)
        card, history = info[0], info[1:]
        strength = int(card) / args.players
        tokens = solver.featurize(state, p)
        rows.append((abs(net_bet - cfr_bet), info, strength, history, net_bet, cfr_bet, tokens))

    for title in ("card strength", "decision (actions so far)"):
        groups = defaultdict(list)
        for r in rows:
            if title == "card strength":
                key = f"{r[2]:.2f}"
            else:
                key = r[3] or "(first)"
            groups[key].append(r[0])
        print(f"Mean |p(bet) - CFR p(bet)| by {title}:")
        for k in sorted(groups):
            print(f"  {k:<12}{np.mean(groups[k]):.3f}   ({len(groups[k])} infosets)")
        print()

    rows.sort(key=lambda r: -r[0])
    print(f"The {args.top} decisions furthest from CFR:")
    print(f"  {'infoset':<10}{'strength':>9}{'net p(bet)':>12}{'CFR p(bet)':>12}")
    for r in rows[:args.top]:
        print(f"  {r[1]:<10}{r[2]:>9.2f}{r[4]:>12.2f}{r[5]:>12.2f}")

    worst = rows[:args.plot]
    net = solver.policy_net.layers[0]
    if not worst or not hasattr(net, "blocks"):
        return
    import plot_helpers
    plot_helpers.setup()
    fig, axes = plt.subplots(len(net.blocks), len(worst),
                             figsize=(3.6 * len(worst), 3.0 * len(net.blocks)), squeeze=False)
    for j, r in enumerate(worst):
        x = trim_padding(r[6][None])
        _, scores = net(x, return_scores=True)
        labels = [token_label(row, relative) for row in r[6].tolist() if row[0] != tokenizer.PAD]
        for layer, layer_scores in enumerate(scores[:len(net.blocks)]):
            weights = np.asarray(layer_scores)[0].mean(0)[0, :len(labels)]
            ax = axes[layer][j]
            ax.barh(range(len(labels)), weights, color=plot_helpers.BLUE)
            ax.set_yticks(range(len(labels)), labels, fontsize=8.5)
            ax.invert_yaxis()
            ax.set_xlim(0, 1)
            ax.tick_params(axis="x", labelsize=8.5)
            plot_helpers.grid(ax, "x")
            if layer == 0:
                ax.set_title(f"history {r[1]}\nbets: network {r[4]:.2f}, CFR {r[5]:.2f}",
                             fontsize=10)
            if j == 0:
                ax.set_ylabel(f"layer {layer + 1}")
            if layer == len(net.blocks) - 1:
                ax.set_xlabel("attention weight")
    fig.tight_layout()
    plot_helpers.title(fig, f"What the summary token attends to: the {len(worst)} decisions where "
                       f"the network differs most from CFR ({args.players} players)",
                       "Bars = attention from the [CLS] summary token to every input token, "
                       "averaged over heads. Titles: probability of betting, network vs exact CFR.")
    out_dir = args.out_dir
    os.makedirs(out_dir, exist_ok=True)
    run = os.path.basename(args.weights).replace(".policy.weights.h5", "")
    out = os.path.join(out_dir, f"{run}_{args.players}p_attention.png")
    plot_helpers.save(fig, out)


if __name__ == "__main__":
    main()
