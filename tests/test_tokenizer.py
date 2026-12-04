import os
import sys

import pyspiel

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from tokenizer import ACTION, CLS, MY_CARD, NUM_RANKS, PUBLIC_CARD, encode


def play(game_string, actions):
    state = pyspiel.load_game(game_string).new_initial_state()
    for a in actions:
        state.apply_action(a)
    return state


def real_tokens(tokens):
    return [row for row in tokens.tolist() if row[0] != 0]


def test_kuhn_two_player():
    state = play("kuhn_poker(players=2)", [2, 0, 1])
    assert real_tokens(encode(state, player=1)) == [
        [CLS, 0, 0, 0],
        [MY_CARD, 1 + 0, 1, 0],
        [ACTION, 1 + NUM_RANKS + 1, 2, 1],
    ]


def test_leduc_public_card_and_rounds():
    state = play("leduc_poker(players=2)", [5, 0, 2, 1, 3])
    assert real_tokens(encode(state, player=0)) == [
        [CLS, 0, 0, 0],
        [MY_CARD, 1 + 2, 1, 0],
        [ACTION, 1 + NUM_RANKS + 2, 1, 1],
        [ACTION, 1 + NUM_RANKS + 1, 2, 1],
        [PUBLIC_CARD, 1 + 1, 0, 2],
    ]


def test_never_leaks_other_private_cards():
    state = play("leduc_poker(players=3)", [0, 3, 6])
    for p, card in enumerate([0, 3, 6]):
        cards = [row for row in real_tokens(encode(state, p)) if row[0] == MY_CARD]
        assert cards == [[MY_CARD, 1 + card // 2, 1, 0]]


def test_seats_are_relative():
    state = play("kuhn_poker(players=3)", [0, 1, 2, 0, 0])
    seats = [row[2] for row in real_tokens(encode(state, player=2)) if row[0] == ACTION]
    assert seats == [2, 3]


def test_padding_is_zeros():
    tokens = encode(play("kuhn_poker(players=2)", [0, 1]), 0)
    assert tokens[2:].sum() == 0


def all_states(game_string):
    out, stack = [], [pyspiel.load_game(game_string).new_initial_state()]
    while stack:
        s = stack.pop()
        if s.is_terminal():
            continue
        if not s.is_chance_node():
            out.append(s)
        stack.extend(s.child(a) for a in s.legal_actions())
    return out


def embedded_fields(game_string, relative):
    return {tuple(row[:4]) for s in all_states(game_string)
            for row in real_tokens(encode(s, s.current_player(), relative=relative))}


def test_relative_kuhn_four_player_has_nothing_new():
    seen = embedded_fields("kuhn_poker(players=2)", True) | embedded_fields("kuhn_poker(players=3)", True)
    assert embedded_fields("kuhn_poker(players=4)", True) <= seen
    seen_abs = embedded_fields("kuhn_poker(players=2)", False) | embedded_fields("kuhn_poker(players=3)", False)
    assert not embedded_fields("kuhn_poker(players=4)", False) <= seen_abs


def test_relative_card_strength_and_seats():
    rows = real_tokens(encode(play("kuhn_poker(players=3)", [3, 0, 2, 0, 1]), 2, relative=True))
    assert rows[0] == [CLS, 0, 0, 0, 0, 0, 33]
    assert rows[1] == [MY_CARD, 1, 1, 0, 67, 0, 0]
    assert rows[2] == [ACTION, 1 + NUM_RANKS + 0, 2, 1, 0, 33, 0]
    assert rows[3] == [ACTION, 1 + NUM_RANKS + 1, 2, 1, 0, 67, 0]


def test_relative_best_card_is_always_strength_one():
    for n in (2, 3, 4):
        state = play(f"kuhn_poker(players={n})", [n] + list(range(n - 1)))
        assert real_tokens(encode(state, 0, relative=True))[1][4] == 100


from tokenizer import BET, CALLED, FOLDED, PASSED, PLAYER, YET_TO_ACT


def test_player_tokens_follow_kuhn_betting():
    state = play("kuhn_poker(players=3)", [3, 0, 2, 0, 1, 0])
    rows = real_tokens(encode(state, 0, relative=True, player_tokens=True))
    players = [row for row in rows if row[0] == PLAYER]
    assert players == [[PLAYER, PASSED, 1, 0, 0, 0, 0, 10, 0, 0, 0],
                       [PLAYER, BET, 2, 0, 0, 33, 0, 20, 0, 0, 0],
                       [PLAYER, FOLDED, 2, 0, 0, 67, 0, 10, 0, 0, 0]]


def test_decision_features():
    state = play("kuhn_poker(players=3)", [3, 0, 2, 0, 1, 0])
    cls = real_tokens(encode(state, 0, relative=True, features=True))[0]
    assert cls[7:] == [0, 20, 10, 0]
    state = play("kuhn_poker(players=3)", [3, 0, 2])
    cls = real_tokens(encode(state, 0, relative=True, features=True))[0]
    assert cls[7:] == [0, 0, 20, 20]


def test_extended_kuhn_four_player_has_nothing_new():
    opts = dict(relative=True, player_tokens=True, features=True)
    fields = lambda g: {tuple(row[:4]) for s in all_states(g)
                        for row in real_tokens(encode(s, s.current_player(), **opts))}
    assert fields("kuhn_poker(players=4)") <= fields("kuhn_poker(players=2)") | fields("kuhn_poker(players=3)")


def full_rows(game_string, **opts):
    return {tuple(row[:4] + row[5:]) for s in all_states(game_string)
            for row in real_tokens(encode(s, s.current_player(), **opts))}


def test_order_free_kuhn_four_player_has_nothing_new():
    for opts in (dict(relative=True, order_free=True),
                 dict(relative=True, order_free=True, player_tokens=True)):
        seen = full_rows("kuhn_poker(players=2)", **opts) | full_rows("kuhn_poker(players=3)", **opts)
        assert full_rows("kuhn_poker(players=4)", **opts) <= seen
    rel = dict(relative=True)
    assert not full_rows("kuhn_poker(players=4)", **rel) <= (
        full_rows("kuhn_poker(players=2)", **rel) | full_rows("kuhn_poker(players=3)", **rel))


def test_order_free_actions_and_players():
    state = play("kuhn_poker(players=3)", [3, 0, 2, 0, 1, 0])
    rows = real_tokens(encode(state, 0, relative=True, order_free=True, player_tokens=True))
    assert rows[0] == [CLS, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]
    assert rows[1:4] == [[PLAYER, PASSED, 1, 0] + [0] * 7,
                         [PLAYER, BET, 2, 0] + [0] * 7,
                         [PLAYER, FOLDED, 2, 0] + [0] * 7]
    actions = [row[:4] for row in rows if row[0] == ACTION]
    assert actions == [[ACTION, 1 + NUM_RANKS + 0, 1, 1],
                       [ACTION, 1 + NUM_RANKS + 1, 2, 1],
                       [ACTION, 1 + NUM_RANKS + 0, 2, 2]]


from tokenizer import CHIP_START, HAND_START, chips_for, hand_features_of


def terminal_states(game_string):
    out, stack = [], [pyspiel.load_game(game_string).new_initial_state()]
    while stack:
        s = stack.pop()
        if s.is_terminal():
            out.append(s)
        else:
            stack.extend(s.child(a) for a in s.legal_actions())
    return out


def test_chips_match_openspiel_payoffs():
    for game_string in ("kuhn_poker(players=3)", "leduc_poker(players=2)"):
        is_leduc = game_string.startswith("leduc")
        for s in terminal_states(game_string):
            n = s.get_game().num_players()
            chips, round_, dealt = [1] * n, 1, 0
            for step in s.full_history():
                if step.player == -1:
                    dealt += 1
                    round_ += dealt > n
                else:
                    chips[step.player] += chips_for(step.action, chips, step.player, round_, is_leduc)
            for q, r in enumerate(s.returns()):
                if r < 0:
                    assert r == -chips[q]


def test_leduc_hand_features():
    assert hand_features_of(0, None, 2, True) == [0, 0, 0, 10]
    assert hand_features_of(0, 1, 2, True) == [1, 0, 0, 100]
    assert hand_features_of(4, 2, 2, True) == [0, 1, 0, 62]
    assert hand_features_of(2, 4, 2, True) == [0, 0, 1, 62]


def test_chip_actions_leduc():
    state = play("leduc_poker(players=2)", [5, 0, 2, 1, 1])
    tokens = encode(state, 1, relative=True, hand_features=True, chip_actions=True)
    assert tokens.shape[1] == 17
    assert tokens[0, HAND_START:CHIP_START].tolist() == [1, 0, 0, 100]
    actions = [row[CHIP_START:] for row in real_tokens(tokens) if row[0] == ACTION]
    assert actions == [[50, 0], [33, 1]]
    assert tokens[0, CHIP_START:].tolist() == [0, 0]


def test_new_columns_never_overflow():
    for game_string in ("kuhn_poker(players=4)", "leduc_poker(players=3)"):
        for s in all_states(game_string)[:20000]:
            t = encode(s, s.current_player(), relative=True, hand_features=True, chip_actions=True)
            assert 0 <= t.min() and t.max() <= 100
