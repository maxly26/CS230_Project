import numpy as np

PAD, CLS, MY_CARD, PUBLIC_CARD, ACTION, PLAYER = 0, 1, 2, 3, 4, 5
NUM_RANKS = 16
MAX_LEN = 32
VOCAB_SIZE = 32
NUM_FIELDS = 4
NUM_SCALARS = 3
NUM_EXTRA_SCALARS = 4
SCALE = 100
ME, OPPONENT = 1, 2
CARD = 1
YET_TO_ACT, PASSED, BET, CALLED, FOLDED = 24, 25, 26, 27, 28

HAND_START, CHIP_START, NUM_ALL_COLUMNS = 11, 15, 17

NUM_WAGER_COLUMNS = 2


def num_columns(relative, player_tokens=False, features=False, order_free=False,
                hand_features=False, chip_actions=False, wager_relative=False):
    if not relative:
        return NUM_FIELDS
    if wager_relative:
        return NUM_FIELDS + NUM_SCALARS + NUM_WAGER_COLUMNS
    if hand_features or chip_actions:
        return NUM_ALL_COLUMNS
    return NUM_FIELDS + NUM_SCALARS + (NUM_EXTRA_SCALARS if player_tokens or features else 0)


def hand_features_of(my_card, board, num_players, is_leduc):

    def rank(c):
        if is_leduc:
            return c // 2
        return c

    deck = range(2 * (num_players + 1)) if is_leduc else range(num_players + 1)
    unseen = [c for c in deck if c != my_card and c != board]
    mine = rank(my_card)
    if board is None:
        paired = above = below = 0
        wins = sum(rank(c) < mine for c in unseen)
        ties = sum(rank(c) == mine for c in unseen)
    else:
        b = rank(board)
        paired, above, below = int(mine == b), int(mine > b), int(mine < b)
        if paired:
            wins, ties = len(unseen), 0
        else:
            wins = sum(rank(c) < mine and rank(c) != b for c in unseen)
            ties = sum(rank(c) == mine for c in unseen)
    strength = (wins + 0.5 * ties) / len(unseen)
    return [paired, above, below, round(SCALE * strength)]


def chips_for(action, chips, player, round_, is_leduc):
    to_call = max(chips) - chips[player]
    if action == 0:
        return 0
    if not is_leduc:
        return 1
    return to_call + (0 if action == 1 else (2 if round_ == 1 else 4))


def kuhn_table(state, num_players):
    status = [YET_TO_ACT] * num_players
    chips = [1] * num_players
    acted = [False] * num_players
    bet_made = False
    for step in state.full_history():
        if step.player == -1:
            continue
        q = step.player
        if step.action == 1:
            chips[q] += 1
            if bet_made:
                status[q] = CALLED
            else:
                bet_made, status[q] = True, BET
                acted = [False] * num_players
        else:
            status[q] = FOLDED if bet_made else PASSED
        acted[q] = True
    return status, chips, acted, bet_made


def wager_fields(events, is_leduc):
    per_action, wager_out, since = [], False, 0
    for kind, action in events:
        if kind == "round":
            wager_out, since = False, 0
            continue
        if wager_out:
            since += 1
            per_action.append([1.0, since / (since + 1)])
        else:
            per_action.append([0.0, 0.0])
        is_wager = action == 2 if is_leduc else (action == 1 and not wager_out)
        if is_wager:
            wager_out, since = True, 0
    pending = [1.0, (since + 1) / (since + 2)] if wager_out else [0.0, 0.0]
    return per_action, pending


def encode(state, player, relative=False, player_tokens=False, features=False, order_free=False,
           hand_features=False, chip_actions=False, wager_relative=False):
    game = state.get_game()
    num_players = game.num_players()
    is_leduc = game.get_type().short_name in ("leduc_poker", "universal_poker")
    if (hand_features or chip_actions) and game.get_type().short_name == "universal_poker" \
            and game.get_parameters()["numRounds"] > 2:
        raise ValueError("hand_features and chip_actions assume Leduc's 2 rounds")
    extended = player_tokens or features
    if (extended or order_free) and (not relative or is_leduc):
        raise ValueError("player_tokens, features and order_free need the relative encoding, "
                         "on Kuhn poker")
    if order_free and features:
        raise ValueError("order_free can't be used with features (their counts go out of range)")
    if (hand_features or chip_actions) and not relative:
        raise ValueError("hand_features and chip_actions need the relative encoding")
    if wager_relative and (not relative or game.get_type().short_name
                           not in ("kuhn_poker", "leduc_poker", "universal_poker")):
        raise ValueError("wager_relative needs the relative encoding, on kuhn_poker, leduc_poker "
                         "or a long-betting Leduc variant")
    if wager_relative and (extended or order_free or hand_features or chip_actions):
        raise ValueError("wager_relative is defined on the plain relative layout only: not with "
                         "player_tokens, features, order_free, hand_features or chip_actions")
    width = num_columns(relative, player_tokens, features, order_free, hand_features, chip_actions,
                        wager_relative)

    def pad(row):
        return row + [0] * (width - len(row))

    chips = [1] * num_players
    chip_rows = []
    my_card = board = None
    top_rank = num_players

    def card_row(kind, rank, seat, round_):
        if not relative:
            return [kind, 1 + rank, seat, round_]
        return [kind, CARD, seat, round_, round(SCALE * rank / top_rank), 0, 0]

    rows = [[CLS, 0, 0, 0] + ([0, 0, 0 if order_free else round(SCALE / num_players)]
                              if relative else [])]
    if extended:
        status, chips, acted, bet_made = kuhn_table(state, num_players)
        if features:
            to_call = 1 if bet_made and chips[player] == 1 else 0
            opponents = [q for q in range(num_players) if q != player and status[q] != FOLDED]
            rows[0] += [0,
                        round(SCALE * to_call / (sum(chips) + to_call)),
                        round(SCALE * len(opponents) / 10),
                        round(SCALE * sum(not acted[q] for q in opponents) / 10)]
        if player_tokens:
            for offset in range(num_players):
                q = (player + offset) % num_players
                if order_free:
                    rows.append([PLAYER, status[q], ME if offset == 0 else OPPONENT, 0])
                else:
                    rows.append([PLAYER, status[q], ME if offset == 0 else OPPONENT, 0,
                                 0, round(SCALE * offset / num_players), 0,
                                 round(SCALE * chips[q] / 10)])
    action_rows, public_events = [], []
    cards_dealt = 0
    round_ = 1
    bet_seen = False
    for step in state.full_history():
        if step.player == -1:
            rank = step.action // 2 if is_leduc else step.action
            if cards_dealt == player:
                my_card = step.action
                rows.append(card_row(MY_CARD, rank, 1, 0))
            elif cards_dealt >= num_players:
                board = step.action
                round_ += 1
                rows.append(card_row(PUBLIC_CARD, rank, 0, round_))
                public_events.append(("round", None))
            cards_dealt += 1
        else:
            if chip_actions:
                facing = chips[step.player] < max(chips)
                amount = chips_for(step.action, chips, step.player, round_, is_leduc)
                chips[step.player] += amount
                chip_rows.append((len(rows), [round(SCALE * amount / sum(chips)), int(facing)]))
            offset = (step.player - player) % num_players
            action_rows.append(len(rows))
            public_events.append(("action", step.action))
            if order_free:
                rows.append([ACTION, 1 + NUM_RANKS + step.action, ME if offset == 0 else OPPONENT,
                             2 if bet_seen else 1])
                bet_seen = bet_seen or step.action == 1
            elif relative:
                rows.append([ACTION, 1 + NUM_RANKS + step.action, ME if offset == 0 else OPPONENT,
                             round_, 0, round(SCALE * offset / num_players), 0])
            else:
                rows.append([ACTION, 1 + NUM_RANKS + step.action, offset + 1, round_])

    assert len(rows) <= MAX_LEN, f"{len(rows)} tokens is more than MAX_LEN={MAX_LEN}"
    tokens = np.zeros((MAX_LEN, width), dtype=np.int8)
    tokens[:len(rows)] = [pad(row) for row in rows]
    if hand_features:
        tokens[0, HAND_START:CHIP_START] = hand_features_of(my_card, board, num_players, is_leduc)
    if chip_actions:
        for i, values in chip_rows:
            tokens[i, CHIP_START:] = values
        to_call = max(chips) - chips[player]
        tokens[0, CHIP_START:] = [round(SCALE * to_call / (sum(chips) + to_call)), int(to_call > 0)]
    if wager_relative:
        per_action, pending = wager_fields(public_events, is_leduc)
        start = width - NUM_WAGER_COLUMNS
        for i, values in zip(action_rows, per_action):
            tokens[i, start:] = [round(SCALE * v) for v in values]
        tokens[0, start:] = [round(SCALE * v) for v in pending]
    return tokens
