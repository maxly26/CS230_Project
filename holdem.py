import argparse
import re

import tensorflow as tf
import numpy as np
import pyspiel

import tokenizer
from deep_cfr import DeepCFR

GAME_STRING = pyspiel.hulh_game_string("fcpa")
FOLD, CALL, RAISE = 0, 1, 2
BIG_BLIND_SEAT, SMALL_BLIND_SEAT = 0, 1
BIG_BLIND = 10
RANKS, SUITS = "23456789TJQKA", "cdhs"
NUM_HOLE, BOARD_SCHEDULE = 2, (0, 3, 1, 1)
NUM_COLUMNS = 12
NUM_WAGER_COLUMNS = tokenizer.NUM_WAGER_COLUMNS
RANK_COL, SUIT_COLS, POSITION_COL = 4, slice(7, 11), 11


def load():
    return pyspiel.load_game(GAME_STRING)


def card_name(card):
    return RANKS[card // 4] + SUITS[card % 4]


def num_columns(wager=False):
    return NUM_COLUMNS + (NUM_WAGER_COLUMNS if wager else 0)


def encode(state, player, wager=False):
    width = num_columns(wager)
    S = tokenizer.SCALE

    def card_row(kind, card, seat, round_):
        rank, suit = divmod(card, 4)
        row = [kind, 1 + rank, seat, round_, round(S * rank / 12), 0, 0, 0, 0, 0, 0, 0]
        row[7 + suit] = S
        return row

    rows = [[tokenizer.CLS, 0, 0, 0, 0, 0, round(S / 2), 0, 0, 0, 0,
             S if player == SMALL_BLIND_SEAT else 0]]
    action_rows, events = [], []
    dealt, round_ = 0, 1
    for step in state.full_history():
        if step.player == pyspiel.PlayerId.CHANCE:
            if dealt < 2 * NUM_HOLE:
                if dealt // NUM_HOLE == player:
                    rows.append(card_row(tokenizer.MY_CARD, step.action, tokenizer.ME, 0))
            else:
                board_index = dealt - 2 * NUM_HOLE
                street = 2 if board_index < 3 else board_index
                if street != round_:
                    round_ = street
                    events.append(("round", None))
                rows.append(card_row(tokenizer.PUBLIC_CARD, step.action, 0, street))
            dealt += 1
        else:
            offset = (step.player - player) % 2
            action_rows.append(len(rows))
            events.append(("action", step.action))
            rows.append([tokenizer.ACTION, 1 + tokenizer.NUM_RANKS + step.action,
                         tokenizer.ME if offset == 0 else tokenizer.OPPONENT, round_,
                         0, round(S * offset / 2), 0, 0, 0, 0, 0, 0])
    assert len(rows) <= tokenizer.MAX_LEN, f"{len(rows)} tokens > MAX_LEN={tokenizer.MAX_LEN}"
    grid = np.zeros((tokenizer.MAX_LEN, width), dtype=np.int8)
    grid[:len(rows), :NUM_COLUMNS] = rows
    if wager:
        per_action, pending = tokenizer.wager_fields(events, is_leduc=True)
        for i, values in zip(action_rows, per_action):
            grid[i, NUM_COLUMNS:] = [round(S * v) for v in values]
        grid[0, NUM_COLUMNS:] = [round(S * v) for v in pending]
    return grid


MODELS = ("tokenmlp", "transformer")


class HoldemDeepCFR(DeepCFR):
    def __init__(self, game, wager=False, model_type="tokenmlp", shared=True, **kwargs):
        if model_type not in MODELS:
            raise ValueError(f"model_type must be one of {MODELS}")
        super().__init__([game], model_type, relative_tokens=True, shared=shared, **kwargs)
        self.wager = wager
        self.seconds = {"adv_train": 0.0, "policy_train": 0.0}
        self.phase = "adv_train"

    def featurize(self, state, player):
        return encode(state, player, self.wager)

    def input_shape(self):
        return [tokenizer.MAX_LEN, num_columns(self.wager)]

    def train_net(self, memory, softmax=False, decay=False, init=None):
        import time
        start = time.perf_counter()
        try:
            return super().train_net(memory, softmax, decay, init)
        finally:
            self.seconds["policy_train" if softmax else "adv_train"] += time.perf_counter() - start


def spent(state):
    m = re.search(r"Spent: \[P0: (\d+)\s+P1: (\d+)", str(state))
    return int(m.group(1)), int(m.group(2))


def betting_round(state):
    return int(re.search(r"Round: (\d+)", str(state)).group(1))


def check_rules(game=None, cards=(0, 51, 13, 26, 5, 9, 17, 33, 45)):
    game = game or load()
    caps, sizes = (3, 4, 4, 4), (10, 10, 20, 20)
    stats = dict(terminals=0, decisions=0, max_actions=0)

    def dfs(state, n_actions, k, raises):
        if state.is_terminal():
            stats["terminals"] += 1
            stats["max_actions"] = max(stats["max_actions"], n_actions)
            return
        if state.is_chance_node():
            return dfs(state.child(cards[k]), n_actions, k + 1, 0)
        stats["decisions"] += 1
        legal = state.legal_actions()
        a, b = spent(state)
        r = betting_round(state)
        assert len(set(legal)) == len(legal) and set(legal) <= {FOLD, CALL, RAISE}, legal
        assert (FOLD in legal) == (a != b), "fold must be legal exactly when facing a bet"
        assert CALL in legal
        assert (RAISE in legal) == (raises < caps[r]), (r, raises, legal)
        for action in legal:
            child = state.child(action)
            if action == RAISE:
                me = state.current_player()
                assert spent(child)[me] == max(a, b) + sizes[r], "raise must be the limit size"
            dfs(child, n_actions + 1, k, raises + (action == RAISE))

    state = game.new_initial_state()
    for c in cards[:4]:
        state.apply_action(c)
    assert spent(state) == (BIG_BLIND, BIG_BLIND // 2)
    assert state.current_player() == SMALL_BLIND_SEAT
    dfs(state, 0, 4, 0)
    return stats


def play_to_showdown(game=None, seed=0):
    game = game or load()
    rng = np.random.default_rng(seed)
    state = game.new_initial_state()
    assert len(state.chance_outcomes()) == 52
    log, board_per_round = [], [0, 0, 0, 0]
    while not state.is_terminal():
        if state.is_chance_node():
            outcomes = [a for a, _ in state.chance_outcomes()]
            card = int(rng.choice(outcomes))
            r = betting_round(state)
            if len(state.full_history()) >= 2 * NUM_HOLE:
                board_per_round[r] += 1
            log.append(f"round {r}: deal {card_name(card)}")
            state.apply_action(card)
        else:
            log.append(f"round {betting_round(state)}: player {state.current_player()} "
                       f"{state.action_to_string(state.current_player(), CALL).split('=')[-1]}")
            state.apply_action(CALL)
    assert board_per_round == [0, 3, 1, 1], board_per_round
    return state, log


def opponent_policies():
    def uniform(state, rng):
        legal = state.legal_actions()
        return legal[rng.integers(len(legal))]

    def always_call(state, rng):
        return CALL

    def always_raise(state, rng):
        if RAISE in state.legal_actions():
            return RAISE
        return CALL

    return {"random": uniform, "always_call": always_call, "always_raise": always_raise}


def make_deals(num_deals, seed):
    rng = np.random.default_rng(seed)
    return np.stack([rng.permutation(52)[:9] for _ in range(num_deals)])


def evaluate(probs_fn, featurize, deals, opponents=None, seed=0, game=None):
    game = game or load()
    opponents = opponents or opponent_policies()
    out = {}
    for name, opponent in opponents.items():
        payoff = np.zeros((len(deals), 2))
        for seat in (0, 1):
            states = [game.new_initial_state() for _ in deals]
            next_card = [0] * len(deals)
            agent_rng = [np.random.default_rng([seed, i, seat, 0]) for i in range(len(deals))]
            opp_rng = [np.random.default_rng([seed, i, seat, 1]) for i in range(len(deals))]
            while True:
                waiting = []
                for i, s in enumerate(states):
                    while not s.is_terminal():
                        if s.is_chance_node():
                            s.apply_action(int(deals[i][next_card[i]]))
                            next_card[i] += 1
                        elif s.current_player() != seat:
                            s.apply_action(opponent(s, opp_rng[i]))
                        else:
                            break
                    if not s.is_terminal():
                        waiting.append(i)
                if not waiting:
                    break
                probs = probs_fn(np.stack([featurize(states[i], seat) for i in waiting]))
                for i, p in zip(waiting, probs):
                    legal = states[i].legal_actions()
                    q = np.maximum(np.asarray(p, dtype=np.float64)[legal], 0)
                    q = q / q.sum() if q.sum() > 0 else np.full(len(legal), 1 / len(legal))
                    states[i].apply_action(legal[agent_rng[i].choice(len(legal), p=q)])
            payoff[:, seat] = [s.returns()[seat] for s in states]
        per_deal = payoff.mean(1) / BIG_BLIND * 100
        out[name] = dict(bb_per_100=float(per_deal.mean()),
                         se=float(per_deal.std(ddof=1) / np.sqrt(len(deals))),
                         as_big_blind=float(payoff[:, 0].mean() / BIG_BLIND * 100),
                         as_small_blind=float(payoff[:, 1].mean() / BIG_BLIND * 100),
                         hands=int(2 * len(deals)))
    return out


def worked_hand(game=None):
    game = game or load()
    state = game.new_initial_state()
    for c in (4 * 12 + 3, 4 * 11 + 1, 4 * 5 + 2, 4 * 0 + 0):
        state.apply_action(c)
    points = [("preflop, small blind to act (blinds posted, no player action yet)",
               state.clone(), SMALL_BLIND_SEAT)]
    state.apply_action(RAISE)
    points.append(("preflop, big blind to act after the small blind's raise", state.clone(),
                   BIG_BLIND_SEAT))
    state.apply_action(CALL)
    for c in (4 * 10 + 3, 4 * 9 + 1, 4 * 1 + 0):
        state.apply_action(c)
    points.append(("flop dealt, big blind first to act", state.clone(), BIG_BLIND_SEAT))
    return points


def describe_row(row, wager):
    names = {tokenizer.CLS: "CLS", tokenizer.MY_CARD: "MY_CARD", tokenizer.PUBLIC_CARD: "BOARD",
             tokenizer.ACTION: "ACTION"}
    kind = names.get(int(row[0]), "?")
    text = f"{kind:8s} " + " ".join(f"{int(v):4d}" for v in row)
    if kind in ("MY_CARD", "BOARD"):
        suit = int(np.argmax(row[SUIT_COLS]))
        text += f"   {RANKS[int(row[1]) - 1]}{SUITS[suit]}"
    elif kind == "ACTION":
        who = "me" if row[2] == tokenizer.ME else "opponent"
        text += f"   {who} {['fold', 'check/call', 'bet/raise'][int(row[1]) - 1 - tokenizer.NUM_RANKS]}"
        if wager:
            text += f"  faces_wager={row[-2] / 100:g} distance={row[-1] / 100:g}"
    elif kind == "CLS" and wager:
        text += f"   pending: faces_wager={row[-2] / 100:g} distance={row[-1] / 100:g}"
    return text


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    game = load()
    print("Game string:", GAME_STRING)
    print("Loaded:", game)
    p = game.get_parameters()
    print(f"players={game.num_players()} hole cards={p['numHoleCards']} ranks x suits="
          f"{p['numRanks']}x{p['numSuits']} rounds={p['numRounds']} board={p['numBoardCards']} "
          f"blinds={p['blind']} raises={p['raiseSize']} max raises={p['maxRaises']} "
          f"first player={p['firstPlayer']}")
    print(f"distinct actions={game.num_distinct_actions()} utility=[{game.min_utility()}, "
          f"{game.max_utility()}] max game length={game.max_game_length()}")
    stats = check_rules(game)
    print(f"Betting tree (one deal): {stats['decisions']} decisions, {stats['terminals']} "
          f"terminal sequences, longest hand {stats['max_actions']} actions -> "
          f"{1 + 2 + 5 + stats['max_actions']} tokens (MAX_LEN {tokenizer.MAX_LEN}). Rules OK.")
    state, log = play_to_showdown(game, args.seed)
    print("\nA legal hand, check/called to showdown:")
    print("  " + "\n  ".join(log))
    acpc = str(state).split("ACPC State: ")[1].split("\n")[0]
    print(f"  ACPC: {acpc}   returns {state.returns()}")
    for wager in (False, True):
        print(f"\nWorked hand, {'arm B (+ wager features)' if wager else 'arm A (common encoding)'}:")
        for text, s, player in worked_hand(game):
            grid = encode(s, player, wager)
            print(f"  {text}  [player {player}]")
            for row in grid[grid[:, 0] != tokenizer.PAD]:
                print("    " + describe_row(row, wager))


if __name__ == "__main__":
    main()
