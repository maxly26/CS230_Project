import os
import sys

import numpy as np
import tensorflow
import pyspiel
from open_spiel.python import policy
from open_spiel.python.algorithms import exploitability

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import games
import tokenizer
from deep_cfr import DeepCFR


def play(game, actions):
    state = game.new_initial_state()
    for a in actions:
        state.apply_action(a)
    return state


def test_two_raise_variant_is_exactly_leduc():
    leduc = pyspiel.load_game("leduc_poker")
    variant = pyspiel.load_game(games.leduc_variant(2, rounds=2, raises=2))
    random_nc = lambda g: exploitability.nash_conv(g, policy.UniformRandomPolicy(g))
    assert abs(random_nc(leduc) - random_nc(variant)) < 1e-9


def test_long_game_tokens_match_leduc():
    actions = [5, 0, 2, 1, 3, 1, 2, 1]
    for relative in (False, True):
        a = tokenizer.encode(play(pyspiel.load_game("leduc_poker"), actions[:-1]), 1, relative)
        b = tokenizer.encode(play(games.load("leduc_long", 2), actions[:-1]), 1, relative)
        assert (a == b).all()


def test_long_game_has_longer_sequences():
    game = games.load("leduc_long", 2)
    state = play(game, [5, 0, 1, 2, 2, 2, 2, 1, 3, 1, 2, 2, 2, 2, 1])
    assert state.is_terminal()
    tokens = tokenizer.encode(state, 0)
    assert (tokens[:, 0] == tokenizer.ACTION).sum() == 12
    assert games.load("leduc_long3", 3).num_players() == 3


def test_card_buckets_mean_the_same_at_every_table_size():
    expected = {2: [5, 3, 2], 3: [5, 4, 3, 2], 4: [5, 4, 4, 3, 2]}
    for n, buckets in expected.items():
        game = pyspiel.load_game(f"kuhn_poker(players={n})")
        solver = DeepCFR([game], "transformer", relative_tokens=True, card_buckets=True)
        for rank, bucket in enumerate(buckets):
            others = [c for c in range(n + 1) if c != rank][:n - 1]
            state = play(game, [rank] + others)
            tokens = solver.featurize(state, 0)
            card = tokens[tokens[:, 0] == tokenizer.MY_CARD]
            assert card[0, 1] == bucket, (n, rank)
    assert set(expected[4]) <= set(expected[3])


def test_warm_start_copies_weights():
    game = pyspiel.load_game("kuhn_poker")
    solver = DeepCFR([game], "mlp", train_steps=1, batch_size=4)
    first = solver.new_net()
    solver.advantage_memories[0].add((solver.featurize(play(game, [0, 1]), 0), 1,
                                      np.zeros(2, dtype=np.float32)))
    net, _ = solver.train_net(solver.advantage_memories[0], init=first)
    before = np.concatenate([w.ravel() for w in first.get_weights()])
    after = np.concatenate([w.ravel() for w in net.get_weights()])
    assert np.abs(after - before).max() < 0.05
