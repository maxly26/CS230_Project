import os
import re
import sys

import numpy as np
import tensorflow as tf
import pyspiel
import pytest
from tensorflow import keras

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import holdem
import tokenizer

GAME = holdem.load()


def random_states(n, seed=0, stop_prob=0.15):
    rng = np.random.default_rng(seed)
    out = []
    while len(out) < n:
        state = GAME.new_initial_state()
        while not state.is_terminal():
            if state.is_chance_node():
                state.apply_action(int(rng.choice([a for a, _ in state.chance_outcomes()])))
            else:
                if rng.random() < stop_prob:
                    out.append(state.clone())
                    break
                legal = state.legal_actions()
                state.apply_action(legal[rng.integers(len(legal))])
    return out


def test_game_configuration():
    p = GAME.get_parameters()
    assert GAME.num_players() == 2 and p["numHoleCards"] == 2 and p["numRounds"] == 4
    assert p["numRanks"] * p["numSuits"] == 52
    assert p["numBoardCards"].split() == ["0", "3", "1", "1"]
    assert GAME.num_distinct_actions() == 3
    assert (GAME.min_utility(), GAME.max_utility()) == (-240.0, 240.0)


def test_rules_on_whole_betting_tree():
    stats = holdem.check_rules(GAME)
    assert stats["max_actions"] == 23
    assert 1 + 2 + 5 + stats["max_actions"] <= tokenizer.MAX_LEN


def test_showdown_hand_and_reveal_schedule():
    for seed in range(5):
        state, _ = holdem.play_to_showdown(GAME, seed)
        assert state.is_terminal() and sum(state.returns()) == 0
        assert len(state.full_history()) == 4 + 5 + 8


@pytest.mark.parametrize("wager", [False, True])
def test_private_cards_match_openspiel(wager):
    for state in random_states(200, seed=1):
        p = state.current_player()
        private = re.search(r"\[Private: (\w+)\]", state.information_state_string(p)).group(1)
        names = sorted(private[i:i + 2] for i in range(0, len(private), 2))
        grid = holdem.encode(state, p, wager)
        mine = grid[grid[:, 0] == tokenizer.MY_CARD]
        got = sorted(holdem.RANKS[r[1] - 1] + holdem.SUITS[int(np.argmax(r[holdem.SUIT_COLS]))]
                     for r in mine)
        assert got == names and len(mine) == 2
        public = re.search(r"\[Public: (\w*)\]", state.information_state_string(p)).group(1)
        assert (grid[:, 0] == tokenizer.PUBLIC_CARD).sum() == len(public) // 2


@pytest.mark.parametrize("wager", [False, True])
def test_opponent_hidden_cards_do_not_change_input(wager):
    rng = np.random.default_rng(2)
    for state in random_states(100, seed=3):
        p = state.current_player()
        history = [h.action for h in state.full_history()]
        used = set(history)
        free = [c for c in range(52) if c not in used]
        opp = 1 - p
        new = list(history)
        new[2 * opp], new[2 * opp + 1] = rng.choice(free, 2, replace=False)
        other = GAME.new_initial_state()
        for a in new:
            other.apply_action(int(a))
        assert other.information_state_string(p) == state.information_state_string(p)
        assert np.array_equal(holdem.encode(other, p, wager), holdem.encode(state, p, wager))
        assert not np.array_equal(holdem.encode(other, opp, wager), holdem.encode(state, opp, wager))


def test_vocabulary_and_length_limits():
    for state in random_states(500, seed=4, stop_prob=0.05):
        grid = holdem.encode(state, state.current_player(), wager=True)
        assert (grid[:, :tokenizer.NUM_FIELDS] < tokenizer.VOCAB_SIZE).all()
        assert (grid >= 0).all() and (grid <= tokenizer.SCALE).all()
        assert (grid[:, 0] != tokenizer.PAD).sum() <= tokenizer.MAX_LEN


def test_worked_hand_wager_values():
    points = holdem.worked_hand(GAME)
    values = [holdem.encode(s, p, wager=True) for _, s, p in points]
    W = slice(holdem.NUM_COLUMNS, None)
    assert list(values[0][0, W]) == [0, 0]
    assert list(values[1][0, W]) == [100, 50]
    rows = values[2][values[2][:, 0] == tokenizer.ACTION]
    assert list(rows[0, W]) == [0, 0]
    assert list(rows[1, W]) == [100, 50]
    assert list(values[2][0, W]) == [0, 0]
    common = [holdem.encode(s, p, wager=False) for _, s, p in points]
    for a, b in zip(common, values):
        assert np.array_equal(a, b[:, :holdem.NUM_COLUMNS])


@pytest.mark.parametrize("model", holdem.MODELS)
def test_solver_masks_illegal_actions_and_normalizes_payoffs(model):
    solver = holdem.HoldemDeepCFR(GAME, wager=True, model_type=model, traversals=1, train_steps=1,
                                  batch_size=8)
    assert solver.payoff_ranges == [480.0]
    assert solver.input_shape() == [tokenizer.MAX_LEN, holdem.NUM_COLUMNS + 2]
    net = solver.new_net()
    net.head.set_weights([np.random.randn(*w.shape).astype(np.float32)
                          for w in net.head.get_weights()])
    solver.advantage_nets = [net]
    for state in random_states(100, seed=5):
        p = state.current_player()
        probs = solver.strategy(state, 0, p)
        illegal = [a for a in range(3) if a not in state.legal_actions()]
        assert np.isclose(probs.sum(), 1) and (probs[illegal] == 0).all()


def test_duplicate_evaluation_is_exactly_zero_for_mirror_match():
    deals = holdem.make_deals(50, seed=0)
    call = lambda x: np.tile([0.0, 1.0, 0.0], (len(x), 1))
    res = holdem.evaluate(call, lambda s, p: holdem.encode(s, p), deals,
                          {"always_call": holdem.opponent_policies()["always_call"]})
    assert res["always_call"]["bb_per_100"] == 0.0 and res["always_call"]["hands"] == 100


@pytest.mark.parametrize("model", holdem.MODELS)
def test_save_and_reload(tmp_path, model):
    solver = holdem.HoldemDeepCFR(GAME, wager=False, model_type=model, traversals=1, train_steps=1,
                                  batch_size=8)
    policy = keras.Sequential([solver.new_net(policy=True), keras.layers.Softmax()])
    x = np.stack([holdem.encode(s, s.current_player()) for s in random_states(20, seed=6)])
    policy.layers[0].head.set_weights([np.random.randn(*w.shape).astype(np.float32)
                                       for w in policy.layers[0].head.get_weights()])
    before = policy(x).numpy()
    path = str(tmp_path / "p.policy.weights.h5")
    policy.save_weights(path)
    again = keras.Sequential([solver.new_net(policy=True), keras.layers.Softmax()])
    again(np.zeros([1, *solver.input_shape()]))
    again.load_weights(path)
    assert np.allclose(again(x).numpy(), before)


@pytest.mark.parametrize("wager", [False, True])
def test_both_models_see_identical_inputs(wager):
    mlp = holdem.HoldemDeepCFR(GAME, wager=wager, model_type="tokenmlp")
    transformer = holdem.HoldemDeepCFR(GAME, wager=wager, model_type="transformer")
    assert mlp.input_shape() == transformer.input_shape()
    for state in random_states(100, seed=7):
        p = state.current_player()
        assert np.array_equal(mlp.featurize(state, p), transformer.featurize(state, p))


def test_unknown_model_is_rejected():
    with pytest.raises(ValueError):
        holdem.HoldemDeepCFR(GAME, model_type="mlp")
