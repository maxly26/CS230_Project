import argparse
import collections
import csv
import os

import games
import wager_links


def walk(game):
    stack = [(game.new_initial_state(), 1.0)]
    seen = set()
    while stack:
        s, w = stack.pop()
        if s.is_terminal():
            continue
        if s.is_chance_node():
            stack.append((s.child(s.chance_outcomes()[0][0]), w))
            continue
        events, links = wager_links.state_links(s)
        key = (tuple((r, a, x) for r, a, x in events), links[-1])
        assert key not in seen, "a public history was visited twice"
        seen.add(key)
        yield s, events, links[-1], w
        legal = s.legal_actions()
        stack.extend((s.child(a), w / len(legal)) for a in legal)


def audit(name, players):
    game = games.load(name, players)
    rows = []
    for state, events, (src, target, control), w in walk(game):
        q = len(events)
        decider = state.current_player()
        r = dict(w=w, facing=src is not None, linked=target is not None)
        if src is not None:
            r["src_dist"] = wager_links.distance(q, src)
        if target is not None:
            d = wager_links.distance(q, target)
            r.update(dist=d, cross=events[target][0] < events[src][0],
                     two_back=target == src - 2, control=control is not None)
            if control is not None:
                r.update(ctrl_dist=wager_links.distance(q, control),
                         ctrl_tier1=events[control][0] == events[target][0],
                         ctrl_self=events[control][1] == decider)
        rows.append(r)
    return game, rows


def frac(rows, key, weighted=False):
    if not rows:
        return float("nan")
    total = sum(r["w"] for r in rows) if weighted else len(rows)
    return sum((r["w"] if weighted else 1) for r in rows if r.get(key)) / total


def summarize(name, players, game, rows):
    facing = [r for r in rows if r["facing"]]
    linked = [r for r in rows if r["linked"]]
    ctrl = [r for r in linked if r["control"]]
    dists = collections.Counter(r["dist"] for r in linked)
    params = game.get_parameters()
    out = dict(game=name, players=players, game_string=str(game), histories=len(rows),
               facing=frac(rows, "facing"),
               src_gap0=(sum(r["src_dist"] == 0 for r in facing) / len(facing)) if facing else 0,
               linked=frac(rows, "linked"),
               linked_of_facing=(len(linked) / len(facing)) if facing else 0,
               cross_round=frac(linked, "cross"), two_back=frac(linked, "two_back"),
               modal_dist=(max(dists.values()) / len(linked)) if linked else 0,
               modal_dist_value=dists.most_common(1)[0][0] if linked else "",
               dist_hist=" ".join(f"{d}:{dists[d]}" for d in sorted(dists)),
               dist_ge2=(sum(r["dist"] >= 2 for r in linked) / len(linked)) if linked else 0,
               dist_ge3=(sum(r["dist"] >= 3 for r in linked) / len(linked)) if linked else 0,
               dist_mean=(sum(r["dist"] for r in linked) / len(linked)) if linked else 0,
               src_dist_ge2=(sum(r["src_dist"] >= 2 for r in facing) / len(facing)) if facing else 0,
               control=frac(linked, "control"), control_tier1=frac(ctrl, "ctrl_tier1"),
               ctrl_same_dist=(sum(r["ctrl_dist"] == r["dist"] for r in ctrl) / len(ctrl))
               if ctrl else 0,
               ctrl_mean_absdiff=(sum(abs(r["ctrl_dist"] - r["dist"]) for r in ctrl) / len(ctrl))
               if ctrl else 0,
               ctrl_dist_mean=(sum(r["ctrl_dist"] for r in ctrl) / len(ctrl)) if ctrl else 0,
               ctrl_is_self=frac(ctrl, "ctrl_self"),
               w_facing=frac(rows, "facing", True), w_linked=frac(rows, "linked", True),
               w_two_back=frac(linked, "two_back", True), w_cross_round=frac(linked, "cross", True))
    if "numRounds" in params:
        out["rounds"], out["max_raises"] = params["numRounds"], params["maxRaises"]
    else:
        out["rounds"], out["max_raises"] = 2, "2 2"
    return out


COLUMNS = ["game", "players", "rounds", "max_raises", "histories", "facing", "src_gap0",
           "src_dist_ge2", "linked", "linked_of_facing", "dist_hist", "dist_mean", "dist_ge2",
           "dist_ge3", "cross_round", "two_back", "modal_dist_value", "modal_dist", "control",
           "control_tier1", "ctrl_same_dist", "ctrl_mean_absdiff", "ctrl_dist_mean",
           "ctrl_is_self", "w_facing", "w_linked", "w_two_back", "w_cross_round", "game_string"]


def main():
    ap = argparse.ArgumentParser(description="Audit how often the wager-source and bettor-history links occur (no training needed).")
    ap.add_argument("--games", nargs="+", default=["leduc_poker:2", "leduc_long:2",
                                                   "leduc_long3:2", "leduc_poker:3",
                                                   "leduc_long:3"])
    ap.add_argument("--out", default="results/bettor_links/audit.csv")
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()
    if os.path.exists(args.out) and not args.overwrite:
        raise SystemExit(f"{args.out} exists; pass --overwrite or another --out")
    results = []
    for spec in args.games:
        name, players = spec.split(":")
        game, rows = audit(name, int(players))
        results.append(summarize(name, int(players), game, rows))
        print(f"done {spec}: {len(rows)} histories", flush=True)
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w", newline="") as f:
        writer = csv.DictWriter(f, COLUMNS)
        writer.writeheader()
        for r in results:
            writer.writerow({k: (f"{v:.4f}" if isinstance(v, float) else v) for k, v in r.items()})

    def pct(x):
        return f"{100 * x:.1f}%"

    print("\n| metric | " + " | ".join(f"{r['game']} {r['players']}p" for r in results) + " |")
    print("|---|" + "---|" * len(results))
    for key in COLUMNS[2:-1]:
        cells = [r[key] for r in results]
        fmt = [pct(c) if isinstance(c, float) and key not in ("dist_mean", "ctrl_mean_absdiff",
                                                               "ctrl_dist_mean")
               else (f"{c:.2f}" if isinstance(c, float) else str(c)) for c in cells]
        print(f"| {key} | " + " | ".join(fmt) + " |")
    print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
