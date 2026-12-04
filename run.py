import argparse
import csv
import json
import os
import time

from tensorflow import keras

import pyspiel
from open_spiel.python.algorithms import exploitability

import games
import models
from deep_cfr import DeepCFR


def budget(players, traversals, train_steps, traversal_budget=None, sgd_budget=None):
    if traversal_budget is not None:
        traversals = max(1, round(traversal_budget / sum(players)))
    if sgd_budget is not None:
        train_steps = max(1, round(sgd_budget / max(players)))
    return traversals, train_steps


def nash_conv(solver, game):
    return exploitability.nash_conv(game, solver.average_policy(game))


def build_parser():
    parser = argparse.ArgumentParser()
    parser.add_argument("--game", default="kuhn_poker", choices=games.NAMES,
                        help="leduc_long / leduc_long3: Leduc with longer betting (see games.py)")
    parser.add_argument("--players", type=int, nargs="+", default=[2],
                        help="player counts to train on; several = one shared transformer for all")
    parser.add_argument("--eval-players", type=int, nargs="*", default=[],
                        help="extra player counts to evaluate on without training (zero-shot)")
    parser.add_argument("--shared", action="store_true",
                        help="one advantage network for all seats (always on with several --players)")
    parser.add_argument("--model", default="transformer",
                        choices=["mlp", "transformer", "gru", "cnn", "hybrid", "flatmlp", "tokenmlp"],
                        help="gru / cnn / hybrid (E4f) and flatmlp / tokenmlp (same-input MLP "
                             "baselines) read the same tokens as the transformer")
    parser.add_argument("--tokens", default="absolute", choices=["absolute", "relative"],
                        help="transformer input encoding; relative is built for new player counts "
                             "(see tokenizer.py)")
    parser.add_argument("--player-tokens", action="store_true",
                        help="relative encoding + one token per player (Kuhn only)")
    parser.add_argument("--decision-features", action="store_true",
                        help="relative encoding + pot odds and opponents in/to act (Kuhn only)")
    parser.add_argument("--order-free", action="store_true",
                        help="relative encoding with no positions, 1/N or seat fractions: every "
                             "token of a new player count is one seen in training (Kuhn only)")
    parser.add_argument("--hand-features", action="store_true",
                        help="relative encoding + paired / above / below the board and hand "
                             "strength on [CLS] (E4f; matters for Leduc)")
    parser.add_argument("--chip-actions", action="store_true",
                        help="relative encoding + each action's chips / pot and facing-a-bet, "
                             "and pot odds on [CLS] (E4f)")
    parser.add_argument("--no-eval", type=int, nargs="*", default=[],
                        help="player counts to train on but never evaluate, e.g. 4 for Leduc, "
                             "whose exact 4-player NashConv is too slow")
    parser.add_argument("--init-from", default=None,
                        help="fine-tune: start from this saved policy network "
                             "(results/<run>.policy.weights.h5) instead of random weights")
    parser.add_argument("--no-seat", action="store_true",
                        help="E5 ablation: action tokens don't say who acted (transformer only)")
    parser.add_argument("--policy-ensemble", type=int, default=1,
                        help="evaluate the average of this many policy networks (steadier zero-shot)")
    parser.add_argument("--policy-lr-decay", action="store_true",
                        help="policy networks' learning rate decays to 0 (cosine)")
    parser.add_argument("--warm-start", action="store_true",
                        help="each advantage network starts from the previous iteration's weights")
    parser.add_argument("--adv-lr-decay", action="store_true",
                        help="advantage networks' learning rate decays to 0 (cosine) in each training")
    parser.add_argument("--card-buckets", action="store_true",
                        help="relative encoding + cards embedded as best / 2nd best / other / "
                             "lowest, the same at every table size")
    parser.add_argument("--mlp-arch", default="default", choices=["default", "openspiel"],
                        help="MLP only: default = 3x128 for V and Pi (E1-E6); openspiel = "
                             "OpenSpiel's Deep CFR MLP, V (128,128) and Pi (256,256), LayerNorm")
    parser.add_argument("--relations", nargs="+", default=[], choices=models.RELATION_KINDS,
                        help="transformer: learned attention biases for these token relations "
                             "(wagersource / bettorhistory / bettorcontrol need --wager-relative; "
                             "see wager_links.py)")
    parser.add_argument("--max-distance", type=int, default=3,
                        help="clip for the 'distance' relation (in actions)")
    parser.add_argument("--action-queries", action="store_true",
                        help="transformer: per-action attention queries on the advantage network")
    parser.add_argument("--action-queries-policy", action="store_true",
                        help="transformer: per-action attention queries on the policy network")
    parser.add_argument("--mixing", default="attention", choices=["attention", "uniform"],
                        help="transformer: 'uniform' replaces attention by a fixed uniform average "
                             "over tokens (attention-specific ablation, parameter-matched)")
    parser.add_argument("--dry-run", action="store_true",
                        help="print the result files this run would write (one per evaluated "
                             "player count) and exit without training; used to skip duplicates")
    parser.add_argument("--adv-holdout", type=float, default=0.0,
                        help="fraction of advantage samples held out to measure advantage MSE")
    parser.add_argument("--traversal-budget", type=int, default=None,
                        help="total traversals per iteration, split evenly over (game, traverser) pairs")
    parser.add_argument("--sgd-budget", type=int, default=None,
                        help="total advantage SGD steps per iteration, split over the trainings "
                             "(needs a shared network)")
    parser.add_argument("--results-dir", default="results",
                        help="where to write CSV / JSON / weights (e.g. a scratch folder for smoke tests)")
    parser.add_argument("--iterations", type=int, default=30)
    parser.add_argument("--traversals", type=int, default=300)
    parser.add_argument("--train-steps", type=int, default=200)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--lr", type=float, default=None, help="default: 1e-3 mlp, 3e-4 transformer")
    parser.add_argument("--warmup", type=int, default=None, help="warmup steps; default: 0 mlp, 20 transformer")
    parser.add_argument("--d-model", type=int, default=32, help="transformer width")
    parser.add_argument("--layers", type=int, default=2, help="transformer layers")
    parser.add_argument("--eval-every", type=int, default=5)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--wager-relative", action="store_true",
                        help="relative encoding + each public action's faces-wager flag and "
                             "distance from the reference wager, and the same for the pending "
                             "decision on [CLS] (Kuhn and leduc_poker; see tokenizer.py)")
    parser.add_argument("--export-advantages", default=None,
                        help="also write a capped, RNG-isolated sample of advantage-memory "
                             "samples to this .json.gz (offline benchmark; Kuhn only)")
    parser.add_argument("--export-cap", type=int, default=50000,
                        help="max exported samples per player count (reservoir)")
    parser.add_argument("--export-seed", type=int, default=12345,
                        help="the exporter's own random seed (never the solver's)")
    parser.add_argument("--export-eval-players", type=int, nargs="*", default=[],
                        help="player counts traversed only for the export, never trained on")
    parser.add_argument("--export-eval-traversals", type=int, default=300,
                        help="export-only traversals per seat per iteration")
    parser.add_argument("--save-checkpoints", type=int, nargs="*", default=[],
                        help="diagnostics: at these evaluation iterations also save the strategy "
                             "memory, the advantage and policy networks to "
                             "<results dir>/<run>_checkpoints/ (for diagnose_checkpoints.py). "
                             "Writes files only: no random numbers, so training is unchanged")
    return parser


EXPORT_KEYS = ("export_advantages", "export_cap", "export_seed", "export_eval_players",
               "export_eval_traversals")


def configure(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    args.players = sorted(set(args.players))
    args.eval_players = sorted(set(args.eval_players) - set(args.players))
    args.shared = args.shared or len(args.players) > 1
    changed = [f"{key}{value}" for key, value in vars(args).items()
               if key not in ("game", "players", "eval_players", "shared", "model", "iterations",
                              "eval_every", "seed", "init_from", "no_seat", "player_tokens",
                              "decision_features", "policy_ensemble", "policy_lr_decay",
                              "order_free", "hand_features", "chip_actions", "no_eval",
                              "warm_start", "adv_lr_decay", "card_buckets", "relations",
                              "max_distance", "action_queries", "action_queries_policy",
                              "adv_holdout", "traversal_budget", "sgd_budget", "results_dir",
                              "mlp_arch", "mixing", "dry_run", "wager_relative",
                              "save_checkpoints") + EXPORT_KEYS
               and value != parser.get_default(key)]
    if (args.player_tokens or args.decision_features or args.order_free or args.hand_features
            or args.chip_actions) and args.tokens != "relative":
        parser.error("--player-tokens, --decision-features, --order-free, --hand-features and "
                     "--chip-actions need --tokens relative")
    if not set(args.players) - set(args.no_eval) and not args.eval_players:
        parser.error("--no-eval leaves no player count to evaluate")
    if args.card_buckets and args.tokens != "relative":
        parser.error("--card-buckets needs --tokens relative")
    if args.wager_relative:
        if args.tokens != "relative" or args.model == "mlp" \
                or args.game not in ("kuhn_poker", "leduc_poker", "leduc_long", "leduc_long3"):
            parser.error("--wager-relative needs --tokens relative, a token model, and "
                         "kuhn_poker, leduc_poker, leduc_long or leduc_long3")
        if (args.player_tokens or args.decision_features or args.order_free or args.hand_features
                or args.chip_actions):
            parser.error("--wager-relative is defined on the plain relative layout: not with "
                         "--player-tokens, --decision-features, --order-free, --hand-features "
                         "or --chip-actions")
    if set(args.relations) & set(models.WAGER_RELATION_KINDS) and not args.wager_relative:
        parser.error("--relations wagersource / bettorhistory / bettorcontrol need --wager-relative")
    if args.export_advantages and args.game != "kuhn_poker":
        parser.error("--export-advantages reads Kuhn states only")
    if (args.relations or args.action_queries or args.action_queries_policy
            or args.mixing != "attention") and args.model != "transformer":
        parser.error("--relations, --action-queries and --mixing are transformer options")
    if args.mixing != "attention" and (args.relations or args.action_queries
                                       or args.action_queries_policy):
        parser.error("--mixing uniform is a separate ablation: not with --relations or "
                     "--action-queries")
    if args.sgd_budget is not None and not args.shared:
        parser.error("--sgd-budget needs a shared network (--shared or several --players)")
    if args.mlp_arch != "default":
        if args.model != "mlp":
            parser.error("--mlp-arch is an MLP option")
        changed.append(f"arch-{args.mlp_arch}")
    if args.relations:
        changed.append("rel-" + "-".join(sorted(set(args.relations))))
        if "distance" in args.relations and args.max_distance != 3:
            changed.append(f"maxdist{args.max_distance}")
    if args.mixing != "attention":
        changed.append(f"mix-{args.mixing}")
    if args.action_queries:
        changed.append("aq")
    if args.action_queries_policy:
        changed.append("aqpi")
    if args.adv_holdout > 0:
        changed.append(f"holdout{args.adv_holdout:g}")
    if args.traversal_budget is not None:
        changed.append(f"tb{args.traversal_budget}")
    if args.sgd_budget is not None:
        changed.append(f"sb{args.sgd_budget}")
    if args.warm_start:
        changed.append("warm")
    if args.adv_lr_decay:
        changed.append("advdecay")
    if args.card_buckets:
        changed.append("buckets")
    if args.wager_relative:
        changed.append("wager")
    if args.hand_features:
        changed.append("hand")
    if args.chip_actions:
        changed.append("chips")
    if args.order_free:
        changed.append("orderfree")
    if args.no_seat:
        changed.append("noseat")
    if args.player_tokens:
        changed.append("playertokens")
    if args.decision_features:
        changed.append("features")
    if args.policy_ensemble > 1:
        changed.append(f"ens{args.policy_ensemble}")
    if args.policy_lr_decay:
        changed.append("decay")
    if args.init_from:
        changed.append("finetuned")
    if len(args.players) > 1:
        changed.append("train" + "-".join(map(str, args.players)) + "p")
    elif args.shared:
        changed.append("shared")
    if args.lr is None:
        args.lr = 1e-3 if args.model == "mlp" else 3e-4
    if args.warmup is None:
        args.warmup = 0 if args.model == "mlp" else 20

    args.relations = sorted(set(args.relations))

    def output_name(n):
        tags = changed
        if n not in args.players and len(args.players) == 1:
            tags = [c for c in changed if c != "shared"] + [f"train{args.players[0]}p"]
        return "_".join([f"{args.game}_{n}p_{args.model}"] + tags + [f"seed{args.seed}"])

    eval_counts = [n for n in args.players if n not in args.no_eval] + args.eval_players
    bad = [t for t in args.save_checkpoints
           if not (1 <= t <= args.iterations and (t % args.eval_every == 0 or t == args.iterations))]
    if bad:
        parser.error(f"--save-checkpoints {bad}: not evaluation iterations of this run")
    return args, changed, output_name, eval_counts


def solver_kwargs(args, traversals, train_steps):
    return dict(model_type=args.model, traversals=traversals,
                train_steps=train_steps, batch_size=args.batch_size, lr=args.lr,
                warmup_steps=args.warmup, d_model=args.d_model, num_layers=args.layers,
                shared=args.shared, relative_tokens=args.tokens == "relative",
                player_tokens=args.player_tokens, decision_features=args.decision_features,
                init_from=args.init_from, no_seat=args.no_seat,
                policy_ensemble=args.policy_ensemble, policy_lr_decay=args.policy_lr_decay,
                order_free=args.order_free, hand_features=args.hand_features,
                chip_actions=args.chip_actions, warm_start=args.warm_start,
                adv_lr_decay=args.adv_lr_decay, card_buckets=args.card_buckets,
                relations=args.relations, max_distance=args.max_distance,
                action_queries=args.action_queries,
                action_queries_policy=args.action_queries_policy,
                adv_holdout=args.adv_holdout, mlp_arch=args.mlp_arch,
                mixing=args.mixing, wager_relative=args.wager_relative)


def planned_outputs(argv):
    args, _, output_name, eval_counts = configure(argv)
    return [os.path.join(args.results_dir, output_name(n) + ".csv") for n in eval_counts]


def main():
    args, changed, output_name, eval_counts = configure()
    if args.dry_run:
        for n in eval_counts:
            print(os.path.join(args.results_dir, output_name(n) + ".csv"))
        return
    traversals, train_steps = budget(args.players, args.traversals, args.train_steps,
                                     args.traversal_budget, args.sgd_budget)
    keras.utils.set_random_seed(args.seed)
    train_games = [games.load(args.game, n) for n in args.players]
    eval_games = [g for g in train_games if g.num_players() not in args.no_eval]
    for n in args.eval_players:
        eval_games.append(games.load(args.game, n))
    exporter = None
    if args.export_advantages:
        from deep_cfr import AdvantageExporter
        exporter = AdvantageExporter(args.export_cap, args.export_seed,
                                     [games.load(args.game, n) for n in args.export_eval_players],
                                     args.export_eval_traversals)
    solver = DeepCFR(train_games, **solver_kwargs(args, traversals, train_steps), exporter=exporter)
    num_params = solver.new_net().count_params()
    policy_params = solver.new_net(keep_head=True).count_params()
    record = dict(vars(args), num_params=num_params, policy_params=policy_params,
                  traversals_per_pair=traversals, train_steps_per_training=train_steps,
                  traversals_per_iteration=traversals * sum(args.players),
                  sgd_steps_per_iteration=train_steps * max(args.players))
    print(f"{args.game}, train on {args.players} players"
          + (f", zero-shot on {args.eval_players}" if args.eval_players else "")
          + f", {args.model}{' (shared)' if args.shared else ''} ({num_params:,} parameters"
          + (f", policy {policy_params:,}" if policy_params != num_params else "") + ")"
          + f"; {traversals} traversals per (game, seat), {train_steps} SGD steps per training")

    os.makedirs(args.results_dir, exist_ok=True)
    writers, files, out_paths = [], [], []
    for game in eval_games:
        n = game.num_players()
        name = output_name(n)
        out_path = os.path.join(args.results_dir, f"{name}.csv")
        with open(out_path.replace(".csv", ".json"), "w") as f:
            json.dump(record, f, indent=2)
        f = open(out_path, "w", newline="")
        writer = csv.writer(f)
        writer.writerow(["iteration", "nash_conv", "adv_loss", "wall_seconds", "adv_val_loss"])
        writers.append(writer)
        files.append(f)
        out_paths.append(out_path)

    start = time.time()
    eval_seconds = 0.0
    for t in range(1, args.iterations + 1):
        loss = solver.run_iteration(t)
        if t % args.eval_every == 0 or t == args.iterations:
            eval_start = time.time()
            seconds = eval_start - start - eval_seconds
            solver.train_policy_net()
            line = f"iter {t:4d}  adv loss {loss:.4f}  {seconds:.0f}s  NashConv"
            for game, writer, f in zip(eval_games, writers, files):
                nc = nash_conv(solver, game)
                writer.writerow([t, nc, loss, seconds,
                                 "" if args.adv_holdout == 0 else solver.last_val_loss])
                f.flush()
                line += f"  {game.num_players()}p {nc:.4f}"
            if t in args.save_checkpoints:
                folder = out_paths[0].replace(".csv", "_checkpoints")
                solver.save_checkpoint(os.path.join(folder, f"t{t}"))
                line += f"  (checkpoint saved)"
            eval_seconds += time.time() - eval_start
            print(line, flush=True)
    for f, out_path in zip(files, out_paths):
        f.close()
        print(f"Saved {out_path}")
    if args.model != "mlp":
        weights_path = out_paths[0].replace(".csv", ".policy.weights.h5")
        solver.policy_net.save_weights(weights_path)
        print(f"Saved {weights_path}")
    if exporter is not None:
        header = exporter.save(args.export_advantages, dict(
            teacher_settings=record, teacher_results=out_paths,
            teacher_policy_weights=(out_paths[0].replace(".csv", ".policy.weights.h5")
                                    if args.model != "mlp" else None),
            note="targets = the solver's normalized sampled regrets ((v(a) - v) / payoff range "
                 "of that game) under the advantage networks' regret-matching profile"))
        print(f"Saved {args.export_advantages} (kept {header['kept']}, sha256 {header['sha256'][:12]})")


if __name__ == "__main__":
    main()
