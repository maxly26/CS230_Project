import argparse
import csv
import os
import time

import games
from open_spiel.python import policy
from open_spiel.python.algorithms import cfr, exploitability


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--game", default="kuhn_poker", choices=games.NAMES)
    ap.add_argument("--players", type=int, default=2)
    ap.add_argument("--iterations", type=int, default=200)
    ap.add_argument("--eval-every", type=int, default=5)
    ap.add_argument("--random", action="store_true", help="measure the uniform random policy instead")
    args = ap.parse_args()

    game = games.load(args.game, args.players)
    if os.path.isdir(os.path.join("results", "runs")):
        folder = os.path.join("results", "runs")
    else:
        folder = "results"
    os.makedirs(folder, exist_ok=True)
    if args.random:
        out_path = os.path.join(folder, f"{args.game}_{args.players}p_random.csv")
        nc = exploitability.nash_conv(game, policy.UniformRandomPolicy(game))
        with open(out_path, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["iteration", "nash_conv", "adv_loss", "wall_seconds"])
            writer.writerow([0, nc, "", 0])
        print(f"Random policy NashConv {nc:.5f}\nSaved {out_path}")
        return

    solver = cfr.CFRSolver(game)
    out_path = os.path.join(folder, f"{args.game}_{args.players}p_tabular_cfr.csv")
    start = time.time()
    with open(out_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["iteration", "nash_conv", "adv_loss", "wall_seconds"])
        for t in range(1, args.iterations + 1):
            solver.evaluate_and_update_policy()
            if t % args.eval_every == 0 or t == args.iterations:
                nc = exploitability.nash_conv(game, solver.average_policy())
                writer.writerow([t, nc, "", time.time() - start])
                if t in (10, 50) or t % 100 == 0 or t == args.iterations:
                    print(f"iter {t:4d}  NashConv {nc:.5f}")
    print(f"Saved {out_path}")


if __name__ == "__main__":
    main()
