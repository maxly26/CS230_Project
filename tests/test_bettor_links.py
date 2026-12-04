import os
import sys

import numpy as np
import pytest
import tensorflow as tf
import pyspiel

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import games
import models
import run
import tokenizer
import wager_links
from deep_cfr import DeepCFR, trim_padding

ARMS = {"A": (), "B": ("wagersource",), "C": ("wagersource", "bettorhistory"),
        "D": ("wagersource", "bettorcontrol")}


def play(game, actions):
    state = game.new_initial_state()
    for a in actions:
        state.apply_action(a)
    return state


def encode(state):
    return tokenizer.encode(state, state.current_player(), relative=True, wager_relative=True)


def tf_links(tokens):
    ids = models.wager_link_ids(tokens[None])
    out = {}
    for kind, m in ids.items():
        m = m.numpy()[0]
        assert (m.sum(1) <= 1).all(), kind
        out[kind] = {int(i): int(np.argmax(m[i])) for i in range(len(m)) if m[i].any()}
    return out


def reference_rows(state, tokens):
    events, links = wager_links.state_links(state)
    rows = list(np.flatnonzero(tokens[:, 0] == tokenizer.ACTION))
    assert len(rows) == len(events)
    query_row = rows + [0]
    out = {k: {} for k in models.WAGER_RELATION_KINDS}
    for q, (s, target, control) in enumerate(links):
        for kind, j in zip(models.WAGER_RELATION_KINDS, (s, target, control)):
            if j is not None:
                out[kind][query_row[q]] = rows[j]
    return out


def pending(state):
    return wager_links.state_links(state)[1][-1]


def one_deal_states(game):
    out, stack = [], [game.new_initial_state()]
    while stack:
        s = stack.pop()
        if s.is_terminal():
            continue
        if s.is_chance_node():
            stack.append(s.child(s.chance_outcomes()[0][0]))
            continue
        out.append(s)
        stack.extend(s.child(a) for a in s.legal_actions())
    return out


LEDUC3 = pyspiel.load_game("leduc_poker(players=3)")
LEDUC2 = pyspiel.load_game("leduc_poker(players=2)")
LONG2 = games.load("leduc_long", 2)
DEAL3, DEAL2 = [0, 2, 4], [0, 2]


def check_both(state):
    tokens = encode(state)
    assert tf_links(tokens) == reference_rows(state, tokens)
    return tokens


def test_regression_check_bet_call_raise():
    state = play(LEDUC3, DEAL3 + [1, 2, 1, 2])
    assert state.current_player() == 1
    assert pending(state) == (3, 0, 1)
    tokens = check_both(state)
    links = tf_links(tokens)
    assert links["wagersource"][0] == 5 and links["bettorhistory"][0] == 2
    assert links["wagersource"][5] == 3
    assert links["wagersource"][4] == 3
    assert 2 not in links["wagersource"] and 3 not in links["wagersource"]
    assert 5 not in links["bettorhistory"]


def test_check_raise_with_an_intervening_caller():
    state = play(LEDUC3, DEAL3 + [1, 1, 2, 1, 2])
    assert state.current_player() == 2
    s, target, control = pending(state)
    assert s == 4 and target == 1
    assert control not in (s, target)
    events = wager_links.public_events(state)
    assert events[control][1] != events[s][1]
    assert wager_links.state_links(state)[1][4][0] == 2
    check_both(state)


def test_reraise_replaces_the_wager_source():
    state = play(LONG2, DEAL2 + [2, 2, 2])
    assert state.current_player() == 1
    links = wager_links.state_links(state)[1]
    assert links[1][0] == 0 and links[2][0] == 1
    assert pending(state) == (2, 0, 1)
    check_both(state)


def test_no_wager_means_no_links():
    for state in (play(LEDUC2, DEAL2 + [1]),
                  play(LEDUC2, DEAL2 + [2, 1, 3]),
                  play(LEDUC2, DEAL2)):
        assert pending(state) == (None, None, None)
        assert 0 not in tf_links(check_both(state))["wagersource"]


def test_bettor_with_no_earlier_action():
    state = play(LEDUC2, DEAL2 + [2])
    assert pending(state) == (0, None, None)
    links = tf_links(check_both(state))
    assert links["wagersource"][0] == 2 and 0 not in links["bettorhistory"]
    assert 0 not in links["bettorcontrol"]


def test_cross_round_bettor_history():
    state = play(LEDUC2, DEAL2 + [1, 2, 1, 3, 1, 2])
    s, target, control = pending(state)
    events = wager_links.public_events(state)
    assert (s, target) == (4, 1) and events[target][0] == 1 and events[s][0] == 2
    assert control == 2
    check_both(state)


@pytest.mark.parametrize("name,players", [("leduc_poker", 2), ("leduc_poker", 3),
                                          ("leduc_long", 2), ("kuhn_poker", 3),
                                          ("kuhn_poker", 4)])
def test_tf_links_match_the_reference_on_every_public_history(name, players):
    game = games.load(name, players)
    states = one_deal_states(game)
    assert states
    for state in states:
        check_both(state)


def test_leduc_long3_sample_matches_the_reference():
    states = one_deal_states(games.load("leduc_long3", 2))
    for state in states[::7]:
        check_both(state)


def test_padding_and_batch_alignment():
    states = [play(LEDUC3, DEAL3 + [1, 2, 1, 2]), play(LEDUC2, DEAL2 + [2]),
              play(LEDUC2, DEAL2 + [1, 2, 1, 3, 1, 2]), play(LEDUC3, DEAL3)]
    tokens = np.stack([encode(s) for s in states])
    full = models.wager_link_ids(tokens)
    trimmed = models.wager_link_ids(trim_padding(tokens))
    for kind in models.WAGER_RELATION_KINDS:
        f, t = full[kind].numpy(), trimmed[kind].numpy()
        used = t.shape[1]
        assert (f[:, used:] == 0).all() and (f[:, :, used:] == 0).all()
        np.testing.assert_array_equal(f[:, :used, :used], t)
        for b, s in enumerate(states):
            single = models.wager_link_ids(encode(s)[None])[kind].numpy()[0]
            np.testing.assert_array_equal(f[b], single)
            real = tokens[b, :, 0] != tokenizer.PAD
            assert (f[b][~real] == 0).all() and (f[b][:, ~real] == 0).all()
    for arm, relations in ARMS.items():
        solver = DeepCFR([LEDUC3], "transformer", relative_tokens=True, shared=True,
                         wager_relative=True, relations=relations)
        net = solver.new_net()
        net.head.set_weights([np.random.normal(0, 0.1, w.shape).astype(np.float32)
                              for w in net.head.get_weights()])
        batched = net(trim_padding(tokens)).numpy()
        alone = np.concatenate([net(trim_padding(tokens[b:b + 1])).numpy() for b in range(4)])
        np.testing.assert_allclose(batched, alone, atol=1e-5, err_msg=arm)


def test_links_do_not_depend_on_hidden_opponent_cards():
    a = play(LEDUC3, [0, 2, 4, 1, 2, 1, 2])
    b = play(LEDUC3, [6, 2, 1, 1, 2, 1, 2])
    ta, tb = encode(a), encode(b)
    np.testing.assert_array_equal(ta, tb)
    for kind, m in models.wager_link_ids(np.stack([ta, tb])).items():
        np.testing.assert_array_equal(m[0].numpy(), m[1].numpy())
    for arm, relations in ARMS.items():
        solver = DeepCFR([LEDUC3], "transformer", relative_tokens=True, shared=True,
                         wager_relative=True, relations=relations)
        net = solver.new_net()
        np.testing.assert_array_equal(net(ta[None]).numpy(), net(tb[None]).numpy())


def all_states(game, limit):
    out, stack = [], [game.new_initial_state()]
    while stack and len(out) < limit:
        s = stack.pop()
        if s.is_terminal():
            continue
        if not s.is_chance_node():
            out.append(s)
        stack.extend(s.child(a) for a in s.legal_actions())
    return out


def copy_shared_weights(source, target):
    src = [w for w in source.weights]
    dst = [w for w in target.weights if "bias_" not in w.path.split("/")[-1]]
    assert len(src) == len(dst)
    for s, d in zip(src, dst):
        assert s.shape == d.shape, (s.path, d.path)
        d.assign(s)


@pytest.mark.parametrize("arm", ["B", "C", "D"])
def test_zero_biases_reproduce_the_baseline_exactly(arm):
    states = all_states(LEDUC3, 300)
    x = trim_padding(np.stack([encode(s) for s in states]))
    base = DeepCFR([LEDUC3], "transformer", relative_tokens=True, shared=True,
                   wager_relative=True)
    rel = DeepCFR([LEDUC3], "transformer", relative_tokens=True, shared=True,
                  wager_relative=True, relations=ARMS[arm])
    for policy in (False, True):
        a, b = base.new_net(keep_head=policy), rel.new_net(keep_head=policy)
        a.head.set_weights([np.random.normal(0, 0.1, w.shape).astype(np.float32)
                            for w in a.head.get_weights()])
        copy_shared_weights(a, b)
        np.testing.assert_allclose(b(x, training=False).numpy(), a(x, training=False).numpy(),
                                   atol=1e-5)
        extra = b.count_params() - a.count_params()
        assert extra == 2 * 2 * 4 * len(ARMS[arm])


def test_control_arm_has_the_same_parameters_as_bettor_history():
    nets = {arm: DeepCFR([LEDUC2], "transformer", relative_tokens=True, wager_relative=True,
                         relations=ARMS[arm]).new_net() for arm in ("C", "D")}
    assert nets["C"].count_params() == nets["D"].count_params()
    shapes = lambda n: sorted(tuple(w.shape) for w in n.weights)
    assert shapes(nets["C"]) == shapes(nets["D"])


@pytest.mark.parametrize("kind", models.WAGER_RELATION_KINDS)
def test_enabled_relation_gets_a_gradient_where_it_occurs(kind):
    relations = ("wagersource",) if kind == "wagersource" else ("wagersource", kind)
    solver = DeepCFR([LEDUC3], "transformer", relative_tokens=True, shared=True,
                     wager_relative=True, relations=relations)
    net = solver.new_net()
    net.head.set_weights([np.random.normal(0, 0.1, w.shape).astype(np.float32)
                          for w in net.head.get_weights()])
    with_link = encode(play(LEDUC3, DEAL3 + [1, 2, 1, 2]))[None]
    without = encode(play(LEDUC3, DEAL3 + [1]))[None]
    biases = [w for w in net.trainable_weights if w.path.endswith(f"bias_{kind}")]
    assert len(biases) == 2
    for x, expect in ((with_link, True), (without, False)):
        with tf.GradientTape() as tape:
            loss = tf.reduce_sum(net(x) ** 2)
        grads = tape.gradient(loss, biases)
        grads = [tf.convert_to_tensor(g) for g in grads]
        linked = max(float(tf.reduce_max(tf.abs(g[1]))) for g in grads)
        assert (linked > 0) == expect, (kind, expect, linked)


def test_tokens_are_identical_with_and_without_the_relations():
    base = DeepCFR([LEDUC3], "transformer", relative_tokens=True, wager_relative=True)
    for relations in ARMS.values():
        rel = DeepCFR([LEDUC3], "transformer", relative_tokens=True, wager_relative=True,
                      relations=relations)
        for s in all_states(LEDUC3, 100):
            p = s.current_player()
            np.testing.assert_array_equal(base.featurize(s, p), rel.featurize(s, p))


def test_wager_relations_need_the_wager_columns():
    for kind in models.WAGER_RELATION_KINDS:
        with pytest.raises(ValueError):
            DeepCFR([LEDUC2], "transformer", relative_tokens=True, relations=(kind,))
        with pytest.raises(SystemExit):
            run.configure(["--game", "leduc_poker", "--tokens", "relative", "--relations", kind])
    with pytest.raises(ValueError):
        DeepCFR([LEDUC2], "transformer", relative_tokens=True, wager_relative=True, no_seat=True,
                relations=("bettorhistory",))
    with pytest.raises(ValueError):
        models.wager_link_ids(tokenizer.encode(play(LEDUC2, DEAL2), 0, relative=True)[None])


def test_run_names_baseline_unchanged_and_arms_distinct():
    common = ["--game", "leduc_long", "--iterations", "200", "--train-steps", "1000",
              "--tokens", "relative", "--eval-every", "5", "--model", "transformer",
              "--lr", "0.003", "--wager-relative", "--results-dir", "results/length"]
    a = run.planned_outputs(common + ["--seed", "0"])
    assert a == ["results/length/leduc_long_2p_transformer_tokensrelative_train_steps1000_"
                 "lr0.003_wager_seed0.csv"]
    names = {arm: run.planned_outputs(common + ["--seed", "0"] + (
        ["--relations", *rel] if rel else []))[0] for arm, rel in ARMS.items()}
    assert len(set(names.values())) == 4
    assert "rel-bettorhistory-wagersource" in names["C"]
    assert "rel-bettorcontrol-wagersource" in names["D"]
