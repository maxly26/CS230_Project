import gzip
import hashlib
import json
import os
import random

import numpy as np
import tensorflow as tf
from open_spiel.python import policy as policy_lib
from tensorflow import keras

import models
import tokenizer


class Memory:
    def __init__(self, capacity):
        self.capacity = capacity
        self.items = []
        self.num_added = 0

    def add(self, item):
        self.num_added += 1
        if len(self.items) < self.capacity:
            self.items.append(item)
        else:
            i = random.randrange(self.num_added)
            if i < self.capacity:
                self.items[i] = item


class AdvantageExporter:
    def __init__(self, cap, seed, eval_games=(), eval_traversals=0):
        self.cap = cap
        self.seed = seed
        self.rng = random.Random(seed)
        self.eval_games = list(eval_games)
        self.eval_traversals = eval_traversals
        self.eval_payoff_ranges = [g.max_utility() - g.min_utility() for g in self.eval_games]
        self.reservoirs = {}
        self.offered = {}

    def record(self, state, player, t, regrets, source):
        game = state.get_game()
        if game.get_type().short_name != "kuhn_poker":
            raise ValueError("the advantage exporter reads Kuhn states only")
        n = game.num_players()
        history = state.full_history()
        own_card = int(history[player].action)
        public = [[int(h.player), int(h.action)] for h in history[n:] if h.player >= 0]
        legal = np.zeros(len(regrets), dtype=np.int8)
        legal[state.legal_actions()] = 1
        item = dict(num_players=n, player=int(player), key=state.information_state_string(player),
                    own_card=own_card, public_actions=public, legal=legal.tolist(),
                    target=[float(r) for r in regrets], t=int(t), source=source)
        self.offered[n] = self.offered.get(n, 0) + 1
        bucket = self.reservoirs.setdefault(n, [])
        if len(bucket) < self.cap:
            bucket.append(item)
        else:
            i = self.rng.randrange(self.offered[n])
            if i < self.cap:
                bucket[i] = item

    def save(self, path, metadata):
        records = [r for n in sorted(self.reservoirs) for r in self.reservoirs[n]]
        payload = json.dumps(records, sort_keys=True).encode()
        header = dict(metadata, export_seed=self.seed, cap_per_player_count=self.cap,
                      offered=self.offered, kept={n: len(v) for n, v in self.reservoirs.items()},
                      eval_traversals=self.eval_traversals,
                      sha256=hashlib.sha256(payload).hexdigest())
        with gzip.open(path, "wt") as f:
            json.dump(dict(header=header, records=records), f)
        return header


class LinearWarmup(keras.optimizers.schedules.LearningRateSchedule):
    def __init__(self, lr, steps):
        self.lr = lr
        self.steps = steps

    def __call__(self, step):
        return self.lr * keras.ops.minimum(1.0, (keras.ops.cast(step, "float32") + 1) / self.steps)


def trim_padding(tokens):
    used = (tokens[:, :, 0] != tokenizer.PAD).sum(1).max()
    return tokens[:, :used]


class DeepCFR:
    def __init__(self, games, model_type, traversals=300, train_steps=200,
                 batch_size=512, lr=1e-3, warmup_steps=0, d_model=32, num_layers=2,
                 memory_size=1_000_000, shared=False, relative_tokens=False,
                 player_tokens=False, decision_features=False, init_from=None, no_seat=False,
                 policy_ensemble=1, policy_lr_decay=False, order_free=False,
                 hand_features=False, chip_actions=False, warm_start=False, adv_lr_decay=False,
                 card_buckets=False, relations=(), max_distance=3, action_queries=False,
                 action_queries_policy=False, adv_holdout=0.0, mlp_arch="default",
                 mixing="attention", wager_relative=False, exporter=None):
        self.games = list(games) if isinstance(games, (list, tuple)) else [games]
        self.game = self.games[0]
        self.model_type = model_type
        self.shared = shared or len(self.games) > 1
        if model_type == "mlp" and len(self.games) > 1:
            raise ValueError("The MLP's input size is fixed to one player count, so it can only "
                             "train on one game. Use the transformer for several player counts.")
        if model_type == "mlp" and relative_tokens:
            raise ValueError("The relative token encoding is for the transformer only.")
        self.relative_tokens = relative_tokens
        self.token_options = dict(relative=relative_tokens, player_tokens=player_tokens,
                                  features=decision_features, order_free=order_free,
                                  hand_features=hand_features, chip_actions=chip_actions)
        if wager_relative:
            if model_type == "mlp" or not relative_tokens:
                raise ValueError("wager_relative is an option of the relative token encoding.")
            if any(g.get_type().short_name not in ("kuhn_poker", "leduc_poker", "universal_poker")
                   for g in self.games):
                raise ValueError("wager_relative is implemented for kuhn_poker, leduc_poker and "
                                 "the long-betting Leduc variants only.")
            self.token_options["wager_relative"] = True
        self.exporter = exporter
        if model_type == "mlp" and no_seat:
            raise ValueError("no_seat is an ablation of the transformer's tokens.")
        self.no_seat = no_seat
        self.warm_start = warm_start
        self.adv_lr_decay = adv_lr_decay
        if card_buckets and not relative_tokens:
            raise ValueError("card_buckets is an option of the relative encoding.")
        self.card_buckets = card_buckets
        self.relations = tuple(relations)
        self.max_distance = max_distance
        if mlp_arch != "default" and model_type != "mlp":
            raise ValueError("mlp_arch is an MLP option.")
        self.mlp_arch = mlp_arch
        self.action_queries = action_queries
        self.action_queries_policy = action_queries_policy
        self.mixing = mixing
        if (self.relations or action_queries or action_queries_policy or mixing != "attention") \
                and model_type != "transformer":
            raise ValueError("relations, action queries and mixing are transformer options.")
        if mixing == "uniform" and (self.relations or action_queries or action_queries_policy):
            raise ValueError("uniform mixing is a separate ablation: not with relations or "
                             "action queries (they need attention scores).")
        if "actor" in self.relations and (no_seat or order_free):
            raise ValueError("The actor relation needs to know who acted: not with no_seat, and "
                             "not with order_free (which keeps only me / opponent).")
        wager_kinds = [k for k in self.relations if k in models.WAGER_RELATION_KINDS]
        if wager_kinds and not wager_relative:
            raise ValueError(f"The {wager_kinds} relations are read from the wager columns: "
                             "they need wager_relative.")
        if {"bettorhistory", "bettorcontrol"} & set(self.relations) and no_seat:
            raise ValueError("The bettor relations need to know who acted: not with no_seat.")
        if init_from and action_queries != action_queries_policy:
            raise ValueError("Fine-tuning copies the policy network into the advantage networks, "
                             "so they need the same architecture (action queries on both or neither).")
        self.num_players = max(g.num_players() for g in self.games)
        self.num_actions = self.game.num_distinct_actions()
        assert all(g.num_distinct_actions() == self.num_actions for g in self.games)
        self.d_model = d_model
        self.num_layers = num_layers
        self.traversals = traversals
        self.train_steps = train_steps
        self.batch_size = batch_size
        self.lr = lr
        self.warmup_steps = warmup_steps
        self.payoff_ranges = [g.max_utility() - g.min_utility() for g in self.games]

        num_nets = 1 if self.shared else self.num_players
        self.advantage_memories = [Memory(memory_size) for _ in range(num_nets)]
        self.adv_holdout = adv_holdout
        self.holdout_memories = [Memory(memory_size // 10) for _ in range(num_nets)]
        self.last_val_loss = float("nan")
        self.strategy_memory = Memory(memory_size)
        self.advantage_nets = [None] * num_nets
        self.policy_net = None
        self.policy_ensemble = policy_ensemble
        self.policy_lr_decay = policy_lr_decay
        self.policy_nets = []
        self.strategy_cache = {}
        self.tabular_policies = {}
        self.compiled = {}
        self.pretrained_weights = None
        if init_from:
            self.load_pretrained(init_from)

    def net_index(self, player):
        return 0 if self.shared else player

    def featurize(self, state, player):
        if self.model_type == "mlp":
            return np.array(state.information_state_tensor(player), dtype=np.float32)
        tokens = tokenizer.encode(state, player, **self.token_options)
        if self.no_seat:
            actions = tokens[:, 0] == tokenizer.ACTION
            tokens[actions, 2] = 0
            if self.token_options["relative"]:
                tokens[actions, 5] = 0
        if self.card_buckets:
            cards = (tokens[:, 0] == tokenizer.MY_CARD) | (tokens[:, 0] == tokenizer.PUBLIC_CARD)
            top_rank = state.get_game().num_players()
            ranks = np.rint(tokens[cards, 4].astype(np.float32) * top_rank / tokenizer.SCALE)
            from_top = top_rank - ranks
            tokens[cards, 1] = np.where(ranks == 0, 5, np.where(from_top <= 1, 2 + from_top, 4))
        return tokens

    def predict(self, net, x):
        if self.model_type != "mlp":
            x = trim_padding(x)
        entry = self.compiled.get(id(net))
        if entry is None or entry[0] is not net:
            live = {id(n) for n in self.advantage_nets + [self.policy_net] + self.policy_nets
                    if n is not None}
            self.compiled = {k: v for k, v in self.compiled.items() if k in live}
            spec = tf.TensorSpec([None] * (x.ndim - 1) + [x.shape[-1]], tf.as_dtype(x.dtype))
            entry = (net, tf.function(lambda inputs: net(inputs, training=False), input_signature=[spec]))
            self.compiled[id(net)] = entry
        return entry[1](x).numpy()

    def input_shape(self):
        if self.model_type == "mlp":
            return list(self.game.information_state_tensor_shape())
        return [tokenizer.MAX_LEN, tokenizer.num_columns(**self.token_options)]

    def new_net(self, keep_head=False, policy=None):
        policy = keep_head if policy is None else policy
        if self.model_type == "mlp" and self.mlp_arch == "openspiel":
            net = models.openspiel_mlp(self.num_actions, (256, 256) if policy else (128, 128))
        elif self.model_type == "mlp":
            net = models.mlp(self.num_actions)
        elif self.model_type == "transformer":
            net = models.Transformer(self.num_actions, self.d_model, self.num_layers,
                                     relative=self.relative_tokens,
                                     use_positions=not self.token_options["order_free"],
                                     relations=self.relations, max_distance=self.max_distance,
                                     action_queries=(self.action_queries_policy if policy
                                                     else self.action_queries),
                                     mixing=self.mixing)
        else:
            net = models.SEQUENCE_MODELS[self.model_type](
                self.num_actions, self.d_model, self.num_layers, relative=self.relative_tokens)
        net(np.zeros([1, *self.input_shape()]))
        if self.pretrained_weights is not None:
            net.set_weights(self.pretrained_weights)
            if not keep_head:
                net.head.set_weights([np.zeros_like(w) for w in net.head.get_weights()])
        return net

    def load_pretrained(self, path):
        if self.model_type == "mlp":
            raise ValueError("Fine-tuning is for the token models only.")
        self.pretrained_weights = None
        policy = keras.Sequential([self.new_net(policy=True), keras.layers.Softmax()])
        policy(np.zeros([1, *self.input_shape()]))
        policy.load_weights(path)
        self.pretrained_weights = policy.layers[0].get_weights()

    def strategy(self, state, g, player):
        key = (g, player, state.information_state_string(player))
        if key not in self.strategy_cache:
            legal = state.legal_actions()
            probs = np.zeros(self.num_actions)
            net = self.advantage_nets[self.net_index(player)]
            if net is None:
                probs[legal] = 1
            else:
                regrets = self.predict(net, self.featurize(state, player)[None])[0]
                positive = np.maximum(regrets[legal], 0)
                if positive.sum() > 0:
                    probs[legal] = positive
                else:
                    probs[legal[np.argmax(regrets[legal])]] = 1
            self.strategy_cache[key] = probs / probs.sum()
        return self.strategy_cache[key]

    def traverse(self, state, g, p, t, export_only=False):
        if state.is_terminal():
            return state.returns()[p]

        if state.is_chance_node():
            actions, probs = zip(*state.chance_outcomes())
            action = np.random.choice(actions, p=probs)
            return self.traverse(state.child(int(action)), g, p, t, export_only)

        player = state.current_player()
        sigma = self.strategy(state, g, player)

        if player == p:
            legal = state.legal_actions()
            values = np.zeros(self.num_actions)
            for action in legal:
                values[action] = self.traverse(state.child(action), g, p, t, export_only)
            expected_value = sigma @ values
            regrets = np.zeros(self.num_actions, dtype=np.float32)
            payoff_range = (self.payoff_ranges[g] if g < len(self.games)
                            else self.exporter.eval_payoff_ranges[g - len(self.games)])
            regrets[legal] = (values[legal] - expected_value) / payoff_range
            if export_only:
                self.exporter.record(state, p, t, regrets, "eval_only")
                return expected_value
            if self.exporter is not None:
                self.exporter.record(state, p, t, regrets, "train")
            sample = (self.featurize(state, p), t, regrets)
            if self.adv_holdout > 0 and random.random() < self.adv_holdout:
                self.holdout_memories[self.net_index(p)].add(sample)
            else:
                self.advantage_memories[self.net_index(p)].add(sample)
            return expected_value

        if not export_only:
            self.strategy_memory.add((self.featurize(state, player), t, sigma.astype(np.float32)))
        action = np.random.choice(self.num_actions, p=sigma)
        return self.traverse(state.child(int(action)), g, p, t, export_only)

    def export_eval_traversals(self, t):
        if self.exporter is None or not self.exporter.eval_games:
            return
        saved = (random.getstate(), np.random.get_state(), self.strategy_cache)
        self.strategy_cache = {}
        np.random.seed(self.exporter.seed + t)
        random.seed(self.exporter.seed + t)
        try:
            for k, game in enumerate(self.exporter.eval_games):
                for p in range(game.num_players()):
                    for _ in range(self.exporter.eval_traversals):
                        self.traverse(game.new_initial_state(), len(self.games) + k, p, t,
                                      export_only=True)
        finally:
            random.setstate(saved[0])
            np.random.set_state(saved[1])
            self.strategy_cache = saved[2]

    def train_net(self, memory, softmax=False, decay=False, init=None):
        net = self.new_net(keep_head=softmax)
        if init is not None:
            net.set_weights(init.get_weights())
        if softmax:
            net = keras.Sequential([net, keras.layers.Softmax()])

        samples = random.choices(memory.items, k=self.train_steps * self.batch_size)
        x = np.stack([s[0] for s in samples])
        t = np.array([s[1] for s in samples], dtype=np.float32)
        y = np.stack([s[2] for s in samples])
        if self.model_type != "mlp":
            x = trim_padding(x)

        if decay:
            lr = keras.optimizers.schedules.CosineDecay(
                0.0 if self.warmup_steps > 0 else self.lr,
                decay_steps=max(1, self.train_steps - self.warmup_steps),
                warmup_target=self.lr if self.warmup_steps > 0 else None,
                warmup_steps=self.warmup_steps)
        else:
            lr = LinearWarmup(self.lr, self.warmup_steps) if self.warmup_steps > 0 else self.lr
        net.compile(optimizer=keras.optimizers.Adam(lr, clipnorm=1.0), loss="mse")
        history = net.fit(x, y, sample_weight=t / t.max(), batch_size=self.batch_size, verbose=0)
        return net, history.history["loss"][-1]

    def run_iteration(self, t):
        losses, val_losses = [], []
        for p in range(self.num_players):
            self.strategy_cache = {}
            for g, game in enumerate(self.games):
                if p < game.num_players():
                    for _ in range(self.traversals):
                        self.traverse(game.new_initial_state(), g, p, t)
            i = self.net_index(p)
            previous = self.advantage_nets[i] if self.warm_start else None
            self.advantage_nets[i], loss = self.train_net(self.advantage_memories[i],
                                                          decay=self.adv_lr_decay, init=previous)
            losses.append(loss)
            if self.adv_holdout > 0:
                val_losses.append(self.holdout_loss(self.advantage_nets[i], self.holdout_memories[i]))
        self.last_val_loss = float(np.mean(val_losses)) if val_losses else float("nan")
        self.export_eval_traversals(t)
        return np.mean(losses)

    def holdout_loss(self, net, memory, max_samples=20000):
        if not memory.items:
            return float("nan")
        items = memory.items
        if len(items) > max_samples:
            items = [items[i] for i in np.random.choice(len(items), max_samples, replace=False)]
        x = np.stack([s[0] for s in items])
        t = np.array([s[1] for s in items], dtype=np.float32)
        y = np.stack([s[2] for s in items])
        pred = np.concatenate([self.predict(net, x[i:i + 4096]) for i in range(0, len(x), 4096)])
        w = t / t.max()
        return float((w * ((pred - y) ** 2).mean(1)).sum() / len(w))

    def save_checkpoint(self, prefix):
        os.makedirs(os.path.dirname(prefix), exist_ok=True)
        items = self.strategy_memory.items
        np.savez_compressed(prefix + ".strategy_memory.npz",
                            x=np.stack([s[0] for s in items]),
                            t=np.array([s[1] for s in items], dtype=np.int32),
                            sigma=np.stack([s[2] for s in items]).astype(np.float32),
                            num_added=np.array(self.strategy_memory.num_added))
        for i, net in enumerate(self.advantage_nets):
            if net is not None:
                net.save_weights(f"{prefix}.adv{i}.weights.h5")
        if self.policy_net is not None:
            self.policy_net.save_weights(prefix + ".policy.weights.h5")

    def train_policy_net(self):
        self.policy_nets = [self.train_net(self.strategy_memory, softmax=True,
                                           decay=self.policy_lr_decay)[0]
                            for _ in range(self.policy_ensemble)]
        self.policy_net = self.policy_nets[0]

    def average_policy(self, game):
        key = str(game)
        if key not in self.tabular_policies:
            tabular = policy_lib.TabularPolicy(game)
            inputs = np.stack([self.featurize(s, s.current_player()) for s in tabular.states])
            self.tabular_policies[key] = (tabular, inputs)
        tabular, inputs = self.tabular_policies[key]
        nets = self.policy_nets or [self.policy_net]
        probs = np.mean([np.concatenate([self.predict(net, inputs[i:i + 4096])
                                         for i in range(0, len(inputs), 4096)])
                         for net in nets], axis=0)
        probs = probs * tabular.legal_actions_mask
        probs = np.maximum(probs, 1e-12 * tabular.legal_actions_mask)
        tabular.action_probability_array = probs / probs.sum(1, keepdims=True)
        return tabular
