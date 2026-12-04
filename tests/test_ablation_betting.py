import os
import sys

import numpy as np
import tensorflow as tf
import pyspiel

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import ablation_betting as ab
import tokenizer


def decision_states(game, limit=None):
    out, stack = [], [game.new_initial_state()]
    while stack and (limit is None or len(out) < limit):
        s = stack.pop()
        if s.is_terminal():
            continue
        if s.is_chance_node():
            stack += [s.child(a) for a, _ in s.chance_outcomes()]
            continue
        out.append(s)
        stack += [s.child(a) for a in s.legal_actions()]
    return out


def test_caps():
    assert [ab.raise_caps(ab.load_cap(c)) for c in (2, 3, 4, 5)] == [[2, 2], [3, 3], [4, 4], [5, 5]]


def test_wager_encoding_is_the_main_tokenizer():
    for cap in (2, 4):
        for s in decision_states(ab.load_cap(cap), 400):
            p = s.current_player()
            np.testing.assert_array_equal(
                ab.encode(s, p), tokenizer.encode(s, p, relative=True, wager_relative=True))


def test_level_is_one_exactly_when_raising_is_illegal():
    for cap in (2, 3, 4):
        for s in decision_states(ab.load_cap(cap)):
            level = ab.encode(s, s.current_player(), ("level",))[0, ab.BASE_WIDTH]
            assert (level == 100) == (2 not in s.legal_actions())


def test_values_on_a_raise_war_in_leduc_long():
    s = ab.load_cap(4).new_initial_state()
    for _ in range(2):
        s.apply_action(s.chance_outcomes()[0][0])
    for action in (2, 2, 2):
        s.apply_action(action)
    tokens = ab.encode(s, 1, ("level", "depth", "pot"))
    actions = tokens[tokens[:, 0] == tokenizer.ACTION]
    assert actions[:, ab.BASE_WIDTH].tolist() == [0, 25, 50]
    assert actions[:, ab.BASE_WIDTH + 1].tolist() == [0, 0, 0]
    assert actions[:, ab.BASE_WIDTH + 2].tolist() == [50, 50, 33]
    assert tokens[0, ab.BASE_WIDTH:].tolist() == [75, 25, 14]
    s2 = ab.load_cap(2).new_initial_state()
    for _ in range(2):
        s2.apply_action(s2.chance_outcomes()[0][0])
    s2.apply_action(2)
    s2.apply_action(2)
    assert ab.encode(s2, 0, ("level", "depth"))[0, ab.BASE_WIDTH:].tolist() == [100, 50]
    assert 2 not in s2.legal_actions()


def test_a_new_round_resets_the_level():
    s = ab.load_cap(4).new_initial_state()
    for _ in range(2):
        s.apply_action(s.chance_outcomes()[0][0])
    s.apply_action(2)
    s.apply_action(1)
    s.apply_action(s.chance_outcomes()[0][0])
    tokens = ab.encode(s, 0, ("level",))
    assert tokens[0, ab.BASE_WIDTH] == 0


def test_networks_build_with_and_without_positions():
    cls = ab.solver_class()
    for model in ("transformer", "tokenmlp"):
        for encoding in ab.ENCODINGS:
            solver = cls([ab.load_cap(2)], model, encoding, traversals=1, train_steps=1)
            assert solver.input_shape() == [tokenizer.MAX_LEN, ab.BASE_WIDTH + len(ab.ENCODINGS[encoding])]
            net = solver.new_net()
            state = decision_states(ab.load_cap(4), 50)[-1]
            out = net(solver.featurize(state, state.current_player())[None])
            assert out.shape == (1, 3)
            if encoding == "nopos" and model == "tokenmlp":
                assert not np.any(net.positions.numpy())
            if encoding == "nopos" and model == "transformer":
                assert not net.use_positions
