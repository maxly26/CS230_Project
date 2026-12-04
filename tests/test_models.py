import os
import sys

import numpy as np
import tensorflow as tf
import pyspiel
from tensorflow import keras

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import models
import tokenizer
from deep_cfr import DeepCFR, trim_padding
from run import budget

VARIANTS = [
    ("transformer", "transformer", {}),
    ("relations_all", "transformer", dict(relations=("actor", "round", "distance"))),
    ("relations_actor", "transformer", dict(relations=("actor",))),
    ("action_queries", "transformer", dict(action_queries=True)),
    ("both", "transformer", dict(action_queries=True, relations=("actor", "distance"))),
    ("flatmlp", "flatmlp", {}),
    ("tokenmlp", "tokenmlp", {}),
    ("uniform_mixing", "transformer", dict(mixing="uniform")),
]


def states_of(game, limit=None):
    out, stack = [], [game.new_initial_state()]
    while stack and (limit is None or len(out) < limit):
        s = stack.pop()
        if s.is_terminal():
            continue
        if not s.is_chance_node():
            out.append(s)
        stack.extend(s.child(a) for a in s.legal_actions())
    return out


def play(game, actions):
    state = game.new_initial_state()
    for a in actions:
        state.apply_action(a)
    return state


def solver_for(game_name, players, model_type, relative=True, **kwargs):
    games = [pyspiel.load_game(f"{game_name}(players={n})") for n in players]
    return DeepCFR(games, model_type, relative_tokens=relative, shared=True, **kwargs)


def batch(solver, states):
    return np.stack([solver.featurize(s, s.current_player()) for s in states])


def randomize_head(net):
    net.head.set_weights([np.random.normal(0, 0.1, w.shape).astype(np.float32)
                          for w in net.head.get_weights()])


def test_output_shapes_across_games_and_player_counts():
    for game_name, counts in (("kuhn_poker", (2, 3, 4, 5)), ("leduc_poker", (2, 3))):
        for name, model_type, kwargs in VARIANTS:
            for relative in (False, True):
                solver = solver_for(game_name, [2], model_type, relative=relative, **kwargs)
                net = solver.new_net()
                for n in counts:
                    states = states_of(pyspiel.load_game(f"{game_name}(players={n})"), limit=64)
                    out = net(trim_padding(batch(solver, states)))
                    assert out.shape == (len(states), solver.num_actions), (name, game_name, n)
                    assert np.isfinite(out.numpy()).all()


def test_padding_and_batch_composition_do_not_change_outputs():
    short = states_of(pyspiel.load_game("kuhn_poker(players=2)"), limit=8)
    long = states_of(pyspiel.load_game("kuhn_poker(players=4)"), limit=200)[-8:]
    for name, model_type, kwargs in VARIANTS:
        solver = solver_for("kuhn_poker", [2], model_type, **kwargs)
        net = solver.new_net()
        randomize_head(net)
        x_short = batch(solver, short)
        alone = net(trim_padding(x_short)).numpy()
        padded = net(x_short).numpy()
        mixed = net(trim_padding(np.concatenate([x_short, batch(solver, long)])))[:len(short)].numpy()
        np.testing.assert_allclose(alone, padded, atol=1e-5, err_msg=name)
        np.testing.assert_allclose(alone, mixed, atol=1e-5, err_msg=name)


def test_parameter_counts_are_close_to_the_transformer():
    game = pyspiel.load_game("kuhn_poker(players=2)")
    counts = {name: DeepCFR([game], model_type, relative_tokens=True, **kwargs).new_net().count_params()
              for name, model_type, kwargs in VARIANTS}
    base = counts["transformer"]
    for name, n in counts.items():
        assert 0.9 * base <= n <= 1.2 * base, (name, n, base)
    assert counts["relations_all"] - base == 2 * 4 * (3 + 3 + 8)


def test_every_weight_gets_a_gradient():
    states = states_of(pyspiel.load_game("kuhn_poker(players=3)"))
    for name, model_type, kwargs in VARIANTS:
        solver = solver_for("kuhn_poker", [3], model_type, **kwargs)
        net = solver.new_net()
        randomize_head(net)
        x = trim_padding(batch(solver, states))
        with tf.GradientTape() as tape:
            loss = tf.reduce_mean(net(x) ** 2)
        grads = tape.gradient(loss, net.trainable_variables)
        for var, g in zip(net.trainable_variables, grads):
            if name == "flatmlp" or "embedding" in var.path:
                assert g is not None, (name, var.path)
                continue
            assert g is not None and np.abs(tf.convert_to_tensor(g).numpy()).max() > 0, (name, var.path)


def test_zero_bias_relational_attention_equals_keras_attention():
    d, heads = 32, 4
    x = tf.random.normal([5, 7, d])
    mask = tf.constant(np.arange(7)[None, None, :] < np.array([7, 5, 3, 7, 2])[:, None, None])
    keras_mha = keras.layers.MultiHeadAttention(heads, key_dim=d // heads)
    expected, expected_scores = keras_mha(x, x, attention_mask=mask, return_attention_scores=True)
    rel = models.RelationalAttention(d, heads, ("actor", "distance"))
    ids = {k: tf.zeros([5, 7, 7], tf.int32) for k in ("actor", "distance")}
    rel(x, mask, ids)
    rel.query_dense.set_weights(keras_mha.query_dense.get_weights())
    rel.key_dense.set_weights(keras_mha.key_dense.get_weights())
    rel.value_dense.set_weights(keras_mha.value_dense.get_weights())
    rel.output_dense.set_weights(keras_mha.output_dense.get_weights())
    out, scores = rel(x, mask, ids)
    np.testing.assert_allclose(out.numpy(), expected.numpy(), atol=1e-5)
    np.testing.assert_allclose(scores.numpy(), expected_scores.numpy(), atol=1e-6)
    assert sum(np.prod(w.shape) for w in rel.weights if "bias_" not in w.path) == keras_mha.count_params()


def test_relation_biases_change_attention_only_where_the_relation_holds():
    d, heads = 16, 2
    x = tf.random.normal([1, 4, d])
    mask = tf.ones([1, 1, 4], tf.bool)
    rel = models.RelationalAttention(d, heads, ("actor",))
    ids = {"actor": tf.constant([[[0, 0, 0, 0], [0, 1, 2, 1], [0, 2, 1, 2], [0, 1, 2, 1]]])}
    _, before = rel(x, mask, ids)
    rel.biases["actor"].assign([[0.0, 0.0], [5.0, 5.0], [0.0, 0.0]])
    _, after = rel(x, mask, ids)
    np.testing.assert_allclose(after[0, :, 0], before[0, :, 0], atol=1e-6)
    assert (after.numpy()[0, :, 1, 3] > before.numpy()[0, :, 1, 3]).all()
    assert (after.numpy()[0, :, 1, 2] < before.numpy()[0, :, 1, 2]).all()


def true_actors(state, player):
    actors = [None]
    cards_dealt = 0
    num_players = state.get_game().num_players()
    for step in state.full_history():
        if step.player == -1:
            if cards_dealt == player or cards_dealt >= num_players:
                actors.append(None)
            cards_dealt += 1
        else:
            actors.append(step.player)
    return actors


def test_actor_relation_matches_the_real_players_at_every_table_size():
    cases = [("kuhn_poker", n) for n in (2, 3, 4, 5)] + [("leduc_poker", n) for n in (2, 3)]
    for game_name, n in cases:
        game = pyspiel.load_game(f"{game_name}(players={n})")
        for relative in (False, True):
            for state in states_of(game, limit=400):
                p = state.current_player()
                tokens = tokenizer.encode(state, p, relative=relative)
                ids = models.relation_ids(tokens[None], "actor").numpy()[0]
                actors = true_actors(state, p)
                for i, a in enumerate(actors):
                    for j, b in enumerate(actors):
                        want = 0 if a is None or b is None else (1 if a == b else 2)
                        assert ids[i, j] == want, (game_name, n, relative, i, j)
                assert (ids[len(actors):] == 0).all() and (ids[:, len(actors):] == 0).all()


def test_round_and_distance_relations():
    game = pyspiel.load_game("leduc_poker")
    tokens = tokenizer.encode(play(game, [5, 0, 2, 1, 3, 1]), 1, relative=True)[None]
    rounds = models.relation_ids(tokens, "round").numpy()[0][:6, :6]
    assert rounds[2, 3] == 1 and rounds[2, 5] == 2 and rounds[4, 5] == 1
    assert (rounds[0] == 0).all() and (rounds[1] == 0).all()
    dist = models.relation_ids(tokens, "distance", max_distance=1).numpy()[0][:6, :6]
    assert dist[2, 2] == 2 and dist[2, 3] == 3 and dist[3, 2] == 1 and dist[2, 5] == 3
    assert dist[4, 5] == 0 and dist[0, 2] == 0


def test_distance_buckets_of_unseen_player_counts_were_seen_in_training():
    def buckets(n):
        game = pyspiel.load_game(f"kuhn_poker(players={n})")
        return {int(b) for s in states_of(game)
                for b in np.unique(models.relation_ids(
                    tokenizer.encode(s, s.current_player(), relative=True)[None], "distance"))}
    assert buckets(4) <= buckets(2) | buckets(3)


def test_relations_are_rejected_where_actors_are_hidden():
    game = pyspiel.load_game("kuhn_poker(players=3)")
    for kwargs in (dict(no_seat=True), dict(order_free=True)):
        try:
            DeepCFR([game], "transformer", relative_tokens=True, relations=("actor",), **kwargs)
        except ValueError:
            continue
        raise AssertionError(f"accepted actor relation with {kwargs}")


def test_outputs_do_not_depend_on_opponents_private_cards():
    pairs = [(pyspiel.load_game("leduc_poker(players=3)"), [0, 2, 6, 2, 1], [0, 4, 6, 2, 1], 2),
             (pyspiel.load_game("kuhn_poker(players=4)"), [4, 2, 3, 0, 1, 0], [4, 2, 3, 1, 1, 0], 2)]
    for game, a, b, player in pairs:
        for name, model_type, kwargs in VARIANTS:
            solver = DeepCFR([game], model_type, relative_tokens=True, shared=True, **kwargs)
            net = solver.new_net()
            randomize_head(net)
            sa, sb = play(game, a), play(game, b)
            assert sa.current_player() == player == sb.current_player()
            xa, xb = solver.featurize(sa, player), solver.featurize(sb, player)
            assert (xa == xb).all(), name
            np.testing.assert_array_equal(net(xa[None]).numpy(), net(xb[None]).numpy())


def test_strategies_put_no_probability_on_illegal_actions():
    game = pyspiel.load_game("leduc_poker")
    for name, model_type, kwargs in VARIANTS + [("mlp", "mlp", {})]:
        relative = model_type != "mlp"
        solver = DeepCFR([game], model_type, relative_tokens=relative, train_steps=2,
                         batch_size=8, traversals=2, **kwargs)
        solver.run_iteration(1)
        solver.train_policy_net()
        policy = solver.average_policy(game)
        mask = policy.legal_actions_mask.astype(bool)
        assert np.all(policy.action_probability_array[~mask] < 1e-9), name
        np.testing.assert_allclose(policy.action_probability_array.sum(1), 1, atol=1e-6)
        state = play(game, [5, 0])
        assert 0 not in state.legal_actions()
        assert solver.strategy(state, 0, 0)[0] == 0, name


def test_action_queries_policy_is_a_separate_option():
    game = pyspiel.load_game("kuhn_poker")
    solver = DeepCFR([game], "transformer", relative_tokens=True, action_queries=True)
    assert solver.new_net().action_queries and not solver.new_net(keep_head=True).action_queries
    solver = DeepCFR([game], "transformer", relative_tokens=True, action_queries_policy=True)
    assert not solver.new_net().action_queries and solver.new_net(keep_head=True).action_queries


def test_action_query_scores_cover_each_action():
    game = pyspiel.load_game("leduc_poker")
    solver = DeepCFR([game], "transformer", relative_tokens=True, action_queries=True)
    net = solver.new_net()
    x = trim_padding(batch(solver, states_of(game, limit=16)))
    _, scores = net(x, return_scores=True)
    assert len(scores) == len(net.blocks) + 1
    assert scores[-1].shape == (16, 4, solver.num_actions, x.shape[1])
    np.testing.assert_allclose(scores[-1].numpy().sum(-1), 1, atol=1e-5)


def test_holdout_samples_are_never_trained_on():
    game = pyspiel.load_game("kuhn_poker")
    solver = DeepCFR([game], "mlp", traversals=50, train_steps=2, batch_size=8, adv_holdout=0.2)
    solver.run_iteration(1)
    held = sum(len(m.items) for m in solver.holdout_memories)
    trained = sum(len(m.items) for m in solver.advantage_memories)
    assert held > 0 and trained > held
    assert np.isfinite(solver.last_val_loss)
    held_ids = {id(s) for m in solver.holdout_memories for s in m.items}
    assert not held_ids & {id(s) for m in solver.advantage_memories for s in m.items}


def test_budget_split():
    assert budget([2, 3], 300, 1000) == (300, 1000)
    for players in ([2, 3], [2, 5], [2, 3, 5], [2, 4], [4]):
        trav, steps = budget(players, 300, 1000, traversal_budget=3000, sgd_budget=3000)
        assert abs(trav * sum(players) - 3000) <= sum(players) / 2
        assert abs(steps * max(players) - 3000) <= max(players) / 2


def test_openspiel_mlp_sizes():
    game = pyspiel.load_game("leduc_poker")
    solver = DeepCFR([game], "mlp", mlp_arch="openspiel")
    adv, pol = solver.new_net(), solver.new_net(keep_head=True)
    dense = lambda net: [l.units for l in net.layers if isinstance(l, keras.layers.Dense)]
    assert dense(adv) == [128, 128, 3] and dense(pol) == [256, 256, 3]
    assert isinstance(adv.layers[-2], keras.layers.LayerNormalization)


def test_uniform_mixing_is_parameter_matched_and_has_no_queries_or_keys():
    game = pyspiel.load_game("kuhn_poker(players=2)")
    base = DeepCFR([game], "transformer", relative_tokens=True).new_net()
    uniform = DeepCFR([game], "transformer", relative_tokens=True, mixing="uniform").new_net()
    assert abs(uniform.count_params() - base.count_params()) <= 0.01 * base.count_params()
    paths = " ".join(v.path for v in uniform.trainable_variables)
    assert "query" not in paths and "key" not in paths


def test_uniform_mixing_gives_every_token_the_mean_over_real_tokens():
    solver = solver_for("kuhn_poker", [3], "transformer", mixing="uniform")
    net = solver.new_net()
    states = states_of(pyspiel.load_game("kuhn_poker(players=3)"), limit=16)
    x = tf.constant(batch(solver, states))
    tokens = tf.cast(x, tf.int32)
    h = tf.random.normal([x.shape[0], x.shape[1], 32])
    mask = (tokens[:, :, 0] != tokenizer.PAD)[:, None, :]
    layer = net.blocks[0].attention
    out, scores = layer(h, mask)
    real = tf.cast(mask[:, 0, :], tf.float32)[:, :, None]
    v = layer.value(h)
    expected = layer.output_projection(tf.reduce_sum(v * real, 1) / tf.reduce_sum(real, 1))
    for i in range(x.shape[1]):
        np.testing.assert_allclose(out[:, i].numpy(), expected.numpy(), atol=1e-5)
    np.testing.assert_allclose(tf.reduce_sum(scores, -1).numpy(), 1.0, atol=1e-5)
    assert np.all(scores.numpy()[:, :, :, :][np.broadcast_to(
        ~mask.numpy()[:, None, :, :], scores.shape)] == 0)


def test_uniform_mixing_is_rejected_with_attention_options():
    game = pyspiel.load_game("kuhn_poker(players=2)")
    for kwargs in (dict(relations=("actor",)), dict(action_queries=True)):
        try:
            DeepCFR([game], "transformer", relative_tokens=True, mixing="uniform", **kwargs)
        except ValueError:
            continue
        raise AssertionError(kwargs)
    try:
        DeepCFR([game], "tokenmlp", relative_tokens=True, mixing="uniform")
    except ValueError:
        return
    raise AssertionError("mixing accepted for a non-transformer")


def _permute_history(x, rng):
    x = x.copy()
    for b in range(len(x)):
        n = int((x[b, :, 0] != tokenizer.PAD).sum())
        order = 1 + rng.permutation(n - 1)
        x[b, 1:n] = x[b, order]
    return x


def test_order_reaches_the_set_models_only_through_positions():
    rng = np.random.default_rng(0)
    states = [s for s in states_of(pyspiel.load_game("kuhn_poker(players=4)")) if len(s.history()) >= 7][:32]
    for name, model_type, kwargs in (("transformer", "transformer", {}),
                                     ("uniform", "transformer", dict(mixing="uniform")),
                                     ("tokenmlp", "tokenmlp", {}), ("flatmlp", "flatmlp", {})):
        solver = solver_for("kuhn_poker", [4], model_type, **kwargs)
        net = solver.new_net()
        randomize_head(net)
        x = batch(solver, states)
        shuffled = _permute_history(x, rng)
        changed = np.abs(net(shuffled).numpy() - net(x).numpy()).max()
        if name == "flatmlp":
            assert changed > 1e-4, name
            continue
        assert changed > 1e-4, (name, "positions should make order matter")
        net.positions = tf.zeros_like(net.positions)
        np.testing.assert_allclose(net(shuffled).numpy(), net(x).numpy(), atol=1e-5, err_msg=name)
