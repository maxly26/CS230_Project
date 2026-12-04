import itertools
import os
import sys

import numpy as np
import tensorflow as tf
import pyspiel
import pytest
from tensorflow import keras

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import games
import tokenizer
from deep_cfr import AdvantageExporter, DeepCFR
from run import planned_outputs

CHECK = PASS = FOLD = 0
BET = CALL = 1
W = slice(-2, None)


def play(players, deal, actions):
    state = pyspiel.load_game(f"kuhn_poker(players={players})").new_initial_state()
    for a in list(deal) + list(actions):
        assert a in state.legal_actions(), f"illegal action {a}"
        state.apply_action(a)
    return state


def action_rows(tokens):
    return tokens[tokens[:, 0] == tokenizer.ACTION]


def wager(state, player=None):
    player = state.current_player() if player is None else player
    return tokenizer.encode(state, player, relative=True, wager_relative=True)


def scaled(*xs):
    return [round(tokenizer.SCALE * x) for x in xs]


def test_check_bet_call_fold_then_pending_decision():
    state = play(4, [0, 1, 2, 3], [CHECK, BET, CALL, FOLD])
    assert state.current_player() == 0
    t = wager(state)
    assert action_rows(t)[:, W].tolist() == [scaled(0, 0), scaled(0, 0), scaled(1, 1 / 2),
                                             scaled(1, 2 / 3)]
    assert t[0, W].tolist() == scaled(1, 3 / 4)


def test_pre_bet_decision_is_zero():
    state = play(3, [0, 1, 2], [CHECK])
    t = wager(state)
    assert action_rows(t)[:, W].tolist() == [[0, 0]]
    assert t[0, W].tolist() == [0, 0]
    assert wager(play(3, [0, 1, 2], []))[0, W].tolist() == [0, 0]


def test_immediate_response_and_hand_that_starts_with_a_bet():
    t = wager(play(2, [2, 0], [BET]))
    assert action_rows(t)[:, W].tolist() == [[0, 0]]
    assert t[0, W].tolist() == scaled(1, 1 / 2)
    t = wager(play(3, [0, 1, 2], [BET, CALL]))
    assert action_rows(t)[:, W].tolist() == [[0, 0], scaled(1, 1 / 2)]
    assert t[0, W].tolist() == scaled(1, 2 / 3)


def test_non_action_tokens_and_padding_are_zero_and_base_fields_unchanged():
    for state in decision_states(4):
        p = state.current_player()
        t = wager(state, p)
        base = tokenizer.encode(state, p, relative=True)
        assert t.shape == (tokenizer.MAX_LEN, base.shape[1] + 2)
        assert np.array_equal(t[:, :base.shape[1]], base)
        other = (t[:, 0] != tokenizer.ACTION) & (t[:, 0] != tokenizer.CLS)
        assert not t[other][:, W].any()
        assert not t[t[:, 0] == tokenizer.PAD].any()


def decision_states(players):
    game = pyspiel.load_game(f"kuhn_poker(players={players})")
    out, stack = [], [game.new_initial_state()]
    while stack:
        s = stack.pop()
        if s.is_terminal():
            continue
        if not s.is_chance_node():
            out.append(s)
        stack.extend(s.child(a) for a in s.legal_actions())
    return out


@pytest.mark.parametrize("players", [2, 3, 4])
def test_same_information_set_gives_identical_tokens(players):
    groups = {}
    for state in decision_states(players):
        p = state.current_player()
        groups.setdefault(state.information_state_string(p), []).append(wager(state, p))
    assert len(groups) > 1
    for key, grids in groups.items():
        assert all(np.array_equal(grids[0], g) for g in grids[1:]), key
    distinct = {g[0].tobytes() for g in groups.values()}
    assert len(distinct) == len(groups)


def test_both_models_get_the_identical_tensor_and_projection():
    games_ = [games.load("kuhn_poker", 2), games.load("kuhn_poker", 3)]
    solvers = {m: DeepCFR(games_, m, relative_tokens=True, wager_relative=True)
               for m in ("transformer", "tokenmlp")}
    for state in decision_states(3)[:200]:
        p = state.current_player()
        a, b = (solvers[m].featurize(state, p) for m in ("transformer", "tokenmlp"))
        assert np.array_equal(a, b)
    for m, solver in solvers.items():
        assert solver.input_shape() == [tokenizer.MAX_LEN, 9]
        net = solver.new_net()
        projection = net.scalar_projection if m == "transformer" else net.embed.scalar_projection
        assert projection.kernel.shape == (5, 32)
    plain = {m: DeepCFR(games_, m, relative_tokens=True).new_net().count_params()
             for m in solvers}
    for m, solver in solvers.items():
        assert solver.new_net().count_params() == plain[m] + 2 * 32


@pytest.mark.parametrize("model", ["transformer", "tokenmlp"])
def test_padding_stays_masked(model):
    solver = DeepCFR([games.load("kuhn_poker", 3)], model, relative_tokens=True,
                     wager_relative=True)
    net = solver.new_net(keep_head=True)
    for w in net.weights:
        w.assign(np.random.RandomState(0).normal(0, 0.3, w.shape).astype(np.float32))
    x = np.stack([solver.featurize(s, s.current_player()) for s in decision_states(3)[:50]])
    used = (x[:, :, 0] != tokenizer.PAD).sum(1).max()
    short, full = net(x[:, :used]).numpy(), net(x).numpy()
    np.testing.assert_allclose(short, full, atol=1e-5)
    garbage = x.copy()
    garbage[:, used:, 1:] = 7
    np.testing.assert_allclose(net(garbage).numpy(), full, atol=1e-5)


def test_unsupported_combinations_are_rejected():
    kuhn = play(2, [0, 1], [])
    with pytest.raises(ValueError):
        tokenizer.encode(kuhn, 0, relative=False, wager_relative=True)
    with pytest.raises(ValueError):
        tokenizer.encode(kuhn, 0, relative=True, chip_actions=True, wager_relative=True)
    with pytest.raises(ValueError):
        DeepCFR([games.load("kuhn_poker", 2)], "mlp", wager_relative=True)
    with pytest.raises(ValueError):
        DeepCFR([games.load("leduc_long", 2)], "transformer", relative_tokens=False,
                wager_relative=True)
    with pytest.raises(SystemExit):
        planned_outputs(["--game", "leduc_long", "--tokens", "absolute", "--wager-relative"])
    with pytest.raises(ValueError):
        tokenizer.encode(pyspiel.load_game("leduc_poker(players=2)").new_initial_state().child(0)
                         .child(1), 0, relative=True, hand_features=True, wager_relative=True)


def test_disabled_flag_keeps_every_existing_layout():
    assert tokenizer.num_columns(True) == 7
    s = DeepCFR([games.load("kuhn_poker", 2)], "transformer", relative_tokens=True)
    assert "wager_relative" not in s.token_options and s.input_shape() == [tokenizer.MAX_LEN, 7]


def test_run_names_are_unchanged_without_the_flag_and_distinct_with_it():
    common = ["--game", "kuhn_poker", "--iterations", "200", "--train-steps", "1000",
              "--tokens", "relative", "--players", "2", "3", "--eval-players", "4", "--seed", "0"]
    base = planned_outputs(common + ["--model", "transformer", "--lr", "0.003"])
    assert base == [f"results/kuhn_poker_{n}p_transformer_tokensrelative_train_steps1000_lr0.003"
                    f"_train2-3p_seed0.csv" for n in (2, 3, 4)]
    new = planned_outputs(common + ["--model", "tokenmlp", "--lr", "0.001", "--wager-relative"])
    assert new[2] == ("results/kuhn_poker_4p_tokenmlp_tokensrelative_train_steps1000_lr0.001"
                      "_wager_train2-3p_seed0.csv")
    exported = planned_outputs(common + ["--model", "transformer", "--lr", "0.003",
                                         "--export-advantages", "/tmp/x.json.gz"])
    assert exported == base


def test_token_mlp_reads_the_card_bucket_field():
    g = [games.load("kuhn_poker", 3)]
    plain = DeepCFR(g, "tokenmlp", relative_tokens=True)
    buckets = DeepCFR(g, "tokenmlp", relative_tokens=True, card_buckets=True)
    state = play(3, [3, 0, 1], [])
    a, b = plain.featurize(state, 0), buckets.featurize(state, 0)
    cards = a[:, 0] == tokenizer.MY_CARD
    assert a[cards, 1].tolist() == [tokenizer.CARD] and b[cards, 1].tolist() == [2]
    net = buckets.new_net()
    ea, eb = net.embed(tf.constant(a[None], tf.int32)), net.embed(tf.constant(b[None], tf.int32))
    assert not np.allclose(ea.numpy()[0][cards], eb.numpy()[0][cards])


def test_view_reconstruction_matches_information_state():
    for players in (2, 3, 4):
        for state in decision_states(players)[:300]:
            p = state.current_player()
            hist = state.full_history()
            public = [(h.player, h.action) for h in hist[players:]]
            rebuilt = games.kuhn_state_from_view(players, p, hist[p].action, public)
            assert rebuilt.information_state_string(p) == state.information_state_string(p)
            assert np.array_equal(wager(rebuilt, p), wager(state, p))


def trained_weights(exporter):
    keras.utils.set_random_seed(3)
    solver = DeepCFR([games.load("kuhn_poker", 2), games.load("kuhn_poker", 3)], "transformer",
                     traversals=10, train_steps=5, batch_size=32, relative_tokens=True,
                     wager_relative=True, exporter=exporter)
    for t in (1, 2):
        solver.run_iteration(t)
    return (solver.advantage_nets[0].get_weights(), len(solver.advantage_memories[0].items),
            len(solver.strategy_memory.items), float(np.random.rand()))


def test_exporter_does_not_change_training():
    exp = AdvantageExporter(cap=40, seed=7, eval_games=[games.load("kuhn_poker", 4)],
                            eval_traversals=3)
    plain, control, exported = trained_weights(None), trained_weights(None), trained_weights(exp)
    for other in (control, exported):
        for a, b in zip(plain[0], other[0]):
            np.testing.assert_array_equal(a, b)
        assert plain[1:] == other[1:]
    kept = {n: len(v) for n, v in exp.reservoirs.items()}
    assert set(kept) == {2, 3, 4} and all(0 < k <= 40 for k in kept.values())
    four = exp.reservoirs[4]
    assert {r["source"] for r in four} == {"eval_only"}
    r = four[0]
    s = games.kuhn_state_from_view(4, r["player"], r["own_card"], r["public_actions"])
    assert s.information_state_string(r["player"]) == r["key"]
    assert np.array_equal(np.nonzero(r["legal"])[0], s.legal_actions())


FOLD_L, CALL_L, RAISE_L = 0, 1, 2


def leduc_play(players, deal, actions, board=None):
    state = pyspiel.load_game(f"leduc_poker(players={players})").new_initial_state()
    for a in deal:
        state.apply_action(a)
    for a in actions:
        if a == "board":
            assert state.is_chance_node()
            state.apply_action(board)
            continue
        assert a in state.legal_actions(), f"illegal action {a}"
        state.apply_action(a)
    return state


def decode(tokens):
    names = {tokenizer.CLS: "[CLS]", tokenizer.MY_CARD: "my card", tokenizer.PUBLIC_CARD: "board",
             tokenizer.ACTION: "action"}
    lines = []
    for row in tokens[tokens[:, 0] != tokenizer.PAD]:
        what = names[row[0]]
        if row[0] == tokenizer.ACTION:
            what += f" id={row[1] - 1 - tokenizer.NUM_RANKS} {'me' if row[2] == 1 else 'opp'}"
        lines.append(f"{what:<18} round={row[3]}  faces={row[-2] / 100:.2f}  "
                     f"distance={row[-1] / 100:.2f}")
    return "\n".join(lines)


def test_leduc_bet_raise_call_then_new_round(capsys):
    deal = [7, 0, 2]
    s = leduc_play(3, deal, [RAISE_L, RAISE_L, CALL_L, CALL_L, "board"], board=1)
    assert s.current_player() == 0
    t = wager(s, 0)
    assert action_rows(t)[:, W].tolist() == [[0, 0], scaled(1, 1 / 2), scaled(1, 1 / 2),
                                             scaled(1, 2 / 3)]
    assert t[0, W].tolist() == [0, 0]
    with capsys.disabled():
        print("\nLeduc 3p, P0's view, first decision after the public card:\n" + decode(t))
    s2 = leduc_play(3, deal, [RAISE_L, RAISE_L, CALL_L, CALL_L, "board", RAISE_L], board=1)
    t2 = wager(s2, 1)
    assert action_rows(t2)[:, W].tolist() == action_rows(t)[:, W].tolist() + [[0, 0]]
    assert t2[0, W].tolist() == scaled(1, 1 / 2)
    s3 = leduc_play(3, deal, [RAISE_L, RAISE_L, CALL_L, CALL_L, "board", RAISE_L, RAISE_L],
                    board=1)
    assert action_rows(wager(s3, 2))[-1, -2:].tolist() == scaled(1, 1 / 2)
    assert wager(s3, 2)[0, W].tolist() == scaled(1, 1 / 2)


def money(state, p):
    info = state.information_state_string(p)
    return [int(x) for x in info.split("[Money: ")[1].split("]")[0].split()]


def leduc_decision_states(players, limit=None, seed=0):
    game = pyspiel.load_game(f"leduc_poker(players={players})")
    rng = np.random.RandomState(seed)
    out, stack = [], [game.new_initial_state()]
    while stack and (limit is None or len(out) < limit):
        s = stack.pop()
        if s.is_terminal():
            continue
        if not s.is_chance_node():
            out.append(s)
        children = [s.child(a) for a in s.legal_actions()]
        if limit is not None and s.is_chance_node() and len(children) > 2:
            children = [children[i] for i in rng.choice(len(children), 2, replace=False)]
        stack.extend(children)
    return out


@pytest.mark.parametrize("players,limit", [(2, None), (3, 6000)])
def test_leduc_features_agree_with_openspiel_betting_state(players, limit):
    groups = {}
    for s in leduc_decision_states(players, limit):
        p = s.current_player()
        t = wager(s, p)
        facing = FOLD_L in s.legal_actions()
        assert facing == (money(s, p)[p] > min(money(s, p)))
        assert t[0, -2] == (100 if facing else 0)
        assert (t[0, -1] > 0) == facing
        for a in s.legal_actions():
            c = s.child(a)
            if c.is_terminal() or c.is_chance_node():
                continue
            assert action_rows(wager(c, c.current_player()))[-1, -2:].tolist() == t[0, W].tolist()
        groups.setdefault(s.information_state_string(p), []).append(t)
    for key, grids in groups.items():
        assert all(np.array_equal(grids[0], g) for g in grids[1:]), key


def test_leduc_both_models_get_identical_inputs():
    gs = [games.load("leduc_poker", 2), games.load("leduc_poker", 4)]
    solvers = {m: DeepCFR(gs, m, relative_tokens=True, wager_relative=True)
               for m in ("transformer", "tokenmlp")}
    for s in leduc_decision_states(3, 500):
        p = s.current_player()
        a, b = (solvers[m].featurize(s, p) for m in solvers)
        assert np.array_equal(a, b)
        assert np.array_equal(a[:, :7], tokenizer.encode(s, p, relative=True))
    for solver in solvers.values():
        assert solver.input_shape() == [tokenizer.MAX_LEN, 9]


def long_decision_states(name, players, limit, seed=0):
    game = games.load(name, players)
    rng = np.random.RandomState(seed)
    out, stack = [], [game.new_initial_state()]
    while stack and len(out) < limit:
        s = stack.pop()
        if s.is_terminal():
            continue
        if not s.is_chance_node():
            out.append(s)
        children = [s.child(a) for a in s.legal_actions()]
        if s.is_chance_node() and len(children) > 2:
            children = [children[i] for i in rng.choice(len(children), 2, replace=False)]
        stack.extend(children)
    return out


def board_order(state):
    n, out, chance = state.get_game().num_players(), [], 0
    for step in state.full_history():
        if step.player == -1:
            if chance >= n:
                out.append(step.action)
            chance += 1
    return tuple(out)


def from_sequences(info):
    current = info.split("[Sequences: ")[1].split("]")[0].split("|")[-1]
    if "r" not in current:
        return False, 0
    return True, len(current) - current.rindex("r")


@pytest.mark.parametrize("name,limit", [("leduc_long", 4000), ("leduc_long3", 4000)])
def test_long_variants_agree_with_openspiel_betting_state(name, limit):
    groups, max_d, rounds_seen = {}, 0, set()
    for s in long_decision_states(name, 2, limit):
        p = s.current_player()
        info = s.information_state_string(p)
        t = wager(s, p)
        facing, d = from_sequences(info)
        assert facing == (0 in s.legal_actions())
        assert t[0, W].tolist() == (scaled(1, d / (d + 1)) if facing else [0, 0])
        max_d = max(max_d, d)
        rounds_seen.add(info.count("|"))
        for a in s.legal_actions():
            c = s.child(a)
            if c.is_terminal() or c.is_chance_node():
                continue
            assert action_rows(wager(c, c.current_player()))[-1, -2:].tolist() == t[0, W].tolist()
        board = board_order(s)
        groups.setdefault((info, board), []).append(t)
    assert max_d >= 1 and len(rounds_seen) == (3 if name == "leduc_long3" else 2)
    for key, grids in groups.items():
        assert all(np.array_equal(grids[0], g) for g in grids[1:]), key
    merged = {}
    for info, board in groups:
        merged.setdefault(info, set()).add(board)
    for info, boards in merged.items():
        if len(boards) > 1:
            assert name == "leduc_long3" and len({tuple(sorted(b)) for b in boards}) == 1, info


def test_long_variant_runs_are_named_and_both_models_get_identical_inputs():
    outs = planned_outputs(["--game", "leduc_long3", "--model", "transformer", "--tokens",
                            "relative", "--wager-relative", "--lr", "0.003"])
    assert len(outs) == 1 and "_wager_" in outs[0] and "leduc_long3_2p" in outs[0]
    g = [games.load("leduc_long3", 2)]
    solvers = {m: DeepCFR(g, m, relative_tokens=True, wager_relative=True)
               for m in ("transformer", "tokenmlp")}
    for s in long_decision_states("leduc_long3", 2, 300):
        a, b = (solvers[m].featurize(s, s.current_player()) for m in solvers)
        assert np.array_equal(a, b)
        assert np.array_equal(a[:, :7], tokenizer.encode(s, s.current_player(), relative=True))
