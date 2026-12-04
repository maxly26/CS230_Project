import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

import tokenizer


def mlp(num_actions, hidden_size=128, num_layers=3):
    hidden = [layers.Dense(hidden_size, activation="relu") for _ in range(num_layers)]
    return keras.Sequential(hidden + [layers.Dense(num_actions)])


def openspiel_mlp(num_actions, hidden_sizes):
    hidden = [layers.Dense(size, activation="relu") for size in hidden_sizes]
    return keras.Sequential(hidden + [layers.LayerNormalization(), layers.Dense(num_actions)])


class UniformMixing(layers.Layer):
    def __init__(self, d_model, num_heads):
        super().__init__()
        self.num_heads = num_heads
        self.value = layers.Dense(d_model)
        self.output_projection = layers.Dense(d_model)

    def call(self, x, mask):
        real = tf.cast(mask[:, 0, :], x.dtype)[:, :, None]
        mean = tf.reduce_sum(self.value(x) * real, axis=1, keepdims=True) / tf.reduce_sum(
            real, axis=1, keepdims=True)
        out = self.output_projection(mean) + tf.zeros_like(x)
        weights = tf.transpose(real, [0, 2, 1]) / tf.reduce_sum(real, axis=1)[:, :, None]
        scores = tf.tile(weights[:, None, :, :], [1, self.num_heads, tf.shape(x)[1], 1])
        return out, scores


def uniform_ff_extra(d_model):
    return d_model


class TransformerBlock(layers.Layer):
    def __init__(self, d_model, num_heads, relations=(), max_distance=3, mixing="attention"):
        super().__init__()
        self.relations = tuple(relations)
        self.mixing = mixing
        if mixing not in ("attention", "uniform"):
            raise ValueError(f"unknown mixing {mixing!r}")
        if mixing == "uniform" and self.relations:
            raise ValueError("relation biases need attention scores; not with uniform mixing")
        self.norm1 = layers.LayerNormalization()
        if mixing == "uniform":
            self.attention = UniformMixing(d_model, num_heads)
        elif self.relations:
            self.attention = RelationalAttention(d_model, num_heads, self.relations, max_distance)
        else:
            self.attention = layers.MultiHeadAttention(num_heads, key_dim=d_model // num_heads)
        self.norm2 = layers.LayerNormalization()
        hidden = 4 * d_model + (uniform_ff_extra(d_model) if mixing == "uniform" else 0)
        self.feed_forward = keras.Sequential([
            layers.Dense(hidden, activation="relu"),
            layers.Dense(d_model),
        ])

    def call(self, h, mask, return_scores=False, relation_ids=None):
        x = self.norm1(h)
        if self.mixing == "uniform":
            out, scores = self.attention(x, mask)
        elif self.relations:
            out, scores = self.attention(x, mask, relation_ids)
        else:
            out, scores = self.attention(x, x, attention_mask=mask, return_attention_scores=True)
        h = h + out
        h = h + self.feed_forward(self.norm2(h))
        return (h, scores) if return_scores else h


WAGER_RELATION_KINDS = ("wagersource", "bettorhistory", "bettorcontrol")
RELATION_KINDS = ("actor", "round", "distance") + WAGER_RELATION_KINDS


def num_relation_buckets(kind, max_distance=3):
    if kind in WAGER_RELATION_KINDS:
        return 2
    return 2 * max_distance + 2 if kind == "distance" else 3


MAX_WAGER_DISTANCE = 10
_codes = [round(tokenizer.SCALE * (d / (d + 1))) for d in range(1, MAX_WAGER_DISTANCE + 1)]
assert len(set(_codes)) == len(_codes)
WAGER_DISTANCE_OF_CODE = np.zeros(128, dtype=np.int32)
WAGER_DISTANCE_OF_CODE[_codes] = np.arange(1, MAX_WAGER_DISTANCE + 1)
WAGER_WIDTH = tokenizer.NUM_FIELDS + tokenizer.NUM_SCALARS + tokenizer.NUM_WAGER_COLUMNS


def wager_link_ids(tokens):
    t = tf.cast(tokens, tf.int32)
    if t.shape[-1] != WAGER_WIDTH:
        raise ValueError("wager relations need the wager_relative token layout "
                         f"({WAGER_WIDTH} columns), got {t.shape[-1]}")
    kind = t[:, :, 0]
    is_action = kind == tokenizer.ACTION
    a = tf.cumsum(tf.cast(is_action, tf.int32), axis=1)
    key_a = tf.where(is_action, a, -1)
    query_a = tf.where(is_action, a, tf.where(kind == tokenizer.CLS, a[:, -1:] + 1, 0))
    faces = t[:, :, WAGER_WIDTH - 2] == tokenizer.SCALE
    d = tf.gather(tf.constant(WAGER_DISTANCE_OF_CODE),
                  tf.clip_by_value(t[:, :, WAGER_WIDTH - 1], 0, 127))
    src = tf.where((query_a > 0) & faces & (d > 0), query_a - d, 0)
    src = tf.where(src > 0, src, 0)
    keys = key_a[:, None, :]
    src_ids = (keys == src[:, :, None]) & (src > 0)[:, :, None]
    actor = t[:, :, 2] * 128 + t[:, :, tokenizer.NUM_FIELDS + 1]
    rnd = t[:, :, 3]

    def pick(onehot, values):
        return tf.reduce_sum(tf.where(onehot, values[:, None, :], 0), -1)

    bettor = pick(src_ids, actor)
    by_bettor = is_action[:, None, :] & (actor[:, None, :] == bettor[:, :, None])
    before_src = by_bettor & (keys < src[:, :, None]) & (src > 0)[:, :, None]
    target = tf.reduce_max(tf.where(before_src, keys, 0), -1)
    target_ids = (keys == target[:, :, None]) & (target > 0)[:, :, None]
    target_round = pick(target_ids, rnd)
    eligible = (is_action[:, None, :] & ~by_bettor & (keys < query_a[:, :, None])
                & (keys != target[:, :, None]) & (keys != src[:, :, None])
                & (target > 0)[:, :, None])
    gap = tf.abs(keys - target[:, :, None])
    cost = (tf.where(rnd[:, None, :] == target_round[:, :, None], 0, 1000) + 2 * gap
            + tf.cast(keys < target[:, :, None], tf.int32))
    none = 1_000_000
    cost = tf.where(eligible, cost, none)
    best = tf.reduce_min(cost, -1, keepdims=True)
    control_ids = (cost == best) & (best < none)
    return {"wagersource": tf.cast(src_ids, tf.int32), "bettorhistory": tf.cast(target_ids, tf.int32),
            "bettorcontrol": tf.cast(control_ids, tf.int32)}


def relation_ids(tokens, kind, max_distance=3):
    if kind in WAGER_RELATION_KINDS:
        return wager_link_ids(tokens)[kind]
    t = tf.cast(tokens, tf.int32)
    is_action = t[:, :, 0] == tokenizer.ACTION
    action_pair = is_action[:, :, None] & is_action[:, None, :]
    if kind == "actor":
        actor = t[:, :, 2] * 128
        if tokens.shape[-1] > tokenizer.NUM_FIELDS:
            actor = actor + t[:, :, tokenizer.NUM_FIELDS + 1]
        same = actor[:, :, None] == actor[:, None, :]
        return tf.where(action_pair, tf.where(same, 1, 2), 0)
    if kind == "round":
        r = t[:, :, 3]
        has = (r > 0) & (t[:, :, 0] != tokenizer.PAD)
        both = has[:, :, None] & has[:, None, :]
        return tf.where(both, tf.where(r[:, :, None] == r[:, None, :], 1, 2), 0)
    if kind == "distance":
        index = tf.cumsum(tf.cast(is_action, tf.int32), axis=1)
        d = tf.clip_by_value(index[:, None, :] - index[:, :, None], -max_distance, max_distance)
        return tf.where(action_pair, d + max_distance + 1, 0)
    raise ValueError(f"unknown relation {kind!r}; choose from {RELATION_KINDS}")


class RelationalAttention(layers.Layer):
    def __init__(self, d_model, num_heads, relations, max_distance=3):
        super().__init__()
        self.num_heads = num_heads
        self.key_dim = d_model // num_heads
        self.relations = tuple(relations)
        self.max_distance = max_distance
        self.query_dense = layers.EinsumDense("abc,cde->abde", output_shape=(None, num_heads, self.key_dim),
                                              bias_axes="de")
        self.key_dense = layers.EinsumDense("abc,cde->abde", output_shape=(None, num_heads, self.key_dim),
                                            bias_axes="de")
        self.value_dense = layers.EinsumDense("abc,cde->abde", output_shape=(None, num_heads, self.key_dim),
                                              bias_axes="de")
        self.output_dense = layers.EinsumDense("abcd,cde->abe", output_shape=(None, d_model),
                                               bias_axes="e")
        self.biases = {kind: self.add_weight(shape=(num_relation_buckets(kind, max_distance),
                                                    num_heads),
                                             initializer="zeros", name=f"bias_{kind}")
                       for kind in self.relations}

    def call(self, x, mask, relation_ids_by_kind):
        q = self.query_dense(x) * (1.0 / np.sqrt(self.key_dim))
        k = self.key_dense(x)
        v = self.value_dense(x)
        scores = tf.einsum("bshk,bthk->bhts", k, q)
        for kind in self.relations:
            bias = tf.gather(self.biases[kind], relation_ids_by_kind[kind])
            scores = scores + tf.transpose(bias, [0, 3, 1, 2])
        mask = tf.cast(mask[:, None], scores.dtype)
        probs = tf.nn.softmax(scores + (1.0 - mask) * -1e9, axis=-1)
        out = tf.einsum("bhts,bshk->bthk", probs, v)
        return self.output_dense(out), probs


class ActionQueryHead(layers.Layer):
    def __init__(self, num_actions, d_model, num_heads):
        super().__init__()
        self.num_actions = num_actions
        self.queries = self.add_weight(shape=(num_actions, d_model), name="action_queries",
                                       initializer=keras.initializers.RandomNormal(stddev=0.02))
        self.attention = layers.MultiHeadAttention(num_heads, key_dim=d_model // num_heads)
        self.norm = layers.LayerNormalization()

    def call(self, h, mask):
        q = tf.broadcast_to(self.queries[None], [tf.shape(h)[0], self.num_actions, h.shape[-1]])
        mask = tf.broadcast_to(mask, [tf.shape(h)[0], self.num_actions, tf.shape(h)[1]])
        out, scores = self.attention(q, h, attention_mask=mask, return_attention_scores=True)
        return self.norm(q + out), scores


def sinusoidal_positions(length, d_model):
    pos = np.arange(length)[:, None]
    freq = 1.0 / 10000 ** (np.arange(0, d_model, 2) / d_model)
    enc = np.zeros((length, d_model), dtype=np.float32)
    enc[:, 0::2] = np.sin(pos * freq)
    enc[:, 1::2] = np.cos(pos * freq)
    return enc


class Transformer(keras.Model):
    def __init__(self, num_actions, d_model=32, num_layers=2, num_heads=4, relative=False,
                 use_positions=True, relations=(), max_distance=3, action_queries=False,
                 mixing="attention"):
        super().__init__()
        self.mixing = mixing
        self.relative = relative
        self.use_positions = use_positions
        self.relations = tuple(relations)
        self.max_distance = max_distance
        self.action_queries = action_queries
        self.field_embeddings = [layers.Embedding(tokenizer.VOCAB_SIZE, d_model)
                                 for _ in range(tokenizer.NUM_FIELDS)]
        if relative:
            self.positions = tf.constant(sinusoidal_positions(tokenizer.MAX_LEN, d_model))
            self.scalar_projection = layers.Dense(d_model, use_bias=False)
        else:
            self.position_embedding = layers.Embedding(tokenizer.MAX_LEN, d_model)
        self.blocks = [TransformerBlock(d_model, num_heads, self.relations, max_distance, mixing)
                       for _ in range(num_layers)]
        self.norm = layers.LayerNormalization()
        if action_queries:
            self.action_head = ActionQueryHead(num_actions, d_model, num_heads)
            self.head = layers.Dense(1, kernel_initializer="zeros")
        else:
            self.head = layers.Dense(num_actions, kernel_initializer="zeros")

    def call(self, tokens, return_scores=False):
        tokens = tf.cast(tokens, tf.int32)
        length = tf.shape(tokens)[1]
        if self.relative:
            h = self.positions[:length] if self.use_positions else 0.0
            numbers = tf.cast(tokens[:, :, tokenizer.NUM_FIELDS:], tf.float32) / tokenizer.SCALE
            h = h + self.scalar_projection(numbers)
        else:
            h = self.position_embedding(tf.range(length))
        for i, embed in enumerate(self.field_embeddings):
            h = h + embed(tokens[:, :, i])

        mask = (tokens[:, :, 0] != tokenizer.PAD)[:, None, :]
        ids = {kind: relation_ids(tokens, kind, self.max_distance) for kind in self.relations
               if kind not in WAGER_RELATION_KINDS}
        if any(kind in WAGER_RELATION_KINDS for kind in self.relations):
            links = wager_link_ids(tokens)
            ids.update({kind: links[kind] for kind in self.relations if kind in links})
        scores = []
        for block in self.blocks:
            h, layer_scores = block(h, mask, return_scores=True, relation_ids=ids)
            scores.append(layer_scores)
        if self.action_queries:
            per_action, action_scores = self.action_head(self.norm(h), mask)
            out = self.head(per_action)[:, :, 0]
            scores.append(action_scores)
        else:
            out = self.head(self.norm(h[:, 0]))
        return (out, scores) if return_scores else out


class TokenEmbedding(layers.Layer):
    def __init__(self, width, relative):
        super().__init__()
        self.relative = relative
        self.field_embeddings = [layers.Embedding(tokenizer.VOCAB_SIZE, width)
                                 for _ in range(tokenizer.NUM_FIELDS)]
        if relative:
            self.scalar_projection = layers.Dense(width, use_bias=False)

    def call(self, tokens):
        h = 0.0
        for i, embed in enumerate(self.field_embeddings):
            h = h + embed(tokens[:, :, i])
        if self.relative:
            numbers = tf.cast(tokens[:, :, tokenizer.NUM_FIELDS:], tf.float32) / tokenizer.SCALE
            h = h + self.scalar_projection(numbers)
        return h


class GRUNet(keras.Model):
    def __init__(self, num_actions, d_model=32, num_layers=2, relative=False):
        super().__init__()
        units = d_model * 3 // 2
        self.embed = TokenEmbedding(d_model, relative)
        self.grus = [layers.GRU(units, return_sequences=i < num_layers - 1)
                     for i in range(num_layers)]
        self.norm = layers.LayerNormalization()
        self.head = layers.Dense(num_actions, kernel_initializer="zeros")

    def call(self, tokens):
        tokens = tf.cast(tokens, tf.int32)
        mask = tokens[:, :, 0] != tokenizer.PAD
        h = self.embed(tokens)
        for gru in self.grus:
            h = gru(h, mask=mask)
        return self.head(self.norm(h))


class CNN(keras.Model):
    def __init__(self, num_actions, d_model=32, num_layers=2, relative=False, kernel_size=5):
        super().__init__()
        width = d_model * 3 // 2
        self.embed = TokenEmbedding(width, relative)
        self.norms = [layers.LayerNormalization() for _ in range(num_layers)]
        self.convs = [layers.Conv1D(width, kernel_size, padding="same", activation="relu")
                      for _ in range(num_layers)]
        self.norm = layers.LayerNormalization()
        self.head = layers.Dense(num_actions, kernel_initializer="zeros")

    def call(self, tokens):
        tokens = tf.cast(tokens, tf.int32)
        mask = tf.cast(tokens[:, :, 0] != tokenizer.PAD, tf.float32)[:, :, None]
        h = self.embed(tokens) * mask
        for norm, conv in zip(self.norms, self.convs):
            h = (h + conv(norm(h) * mask)) * mask
        mean = tf.reduce_sum(h, axis=1) / tf.reduce_sum(mask, axis=1)
        largest = tf.reduce_max(h + (mask - 1.0) * 1e9, axis=1)
        return self.head(self.norm(tf.concat([mean, largest], axis=-1)))


class Hybrid(keras.Model):
    def __init__(self, num_actions, d_model=32, num_layers=2, num_heads=4, relative=False):
        super().__init__()
        self.embed = TokenEmbedding(d_model, relative)
        self.gru = layers.GRU(d_model, return_sequences=True)
        self.blocks = [TransformerBlock(d_model, num_heads) for _ in range(num_layers)]
        self.norm = layers.LayerNormalization()
        self.head = layers.Dense(num_actions, kernel_initializer="zeros")

    def call(self, tokens):
        tokens = tf.cast(tokens, tf.int32)
        real = tokens[:, :, 0] != tokenizer.PAD
        h = self.embed(tokens)
        h = h + self.gru(h, mask=real)
        mask = real[:, None, :]
        for block in self.blocks:
            h = block(h, mask)
        return self.head(self.norm(h[:, 0]))


class FlatMLP(keras.Model):
    def __init__(self, num_actions, d_model=32, num_layers=2, relative=False):
        super().__init__()
        self.embed_dim = max(1, d_model // 4)
        hidden = d_model * 11 // 4
        self.embed = TokenEmbedding(self.embed_dim, relative)
        self.hidden = [layers.Dense(hidden, activation="relu") for _ in range(num_layers)]
        self.head = layers.Dense(num_actions, kernel_initializer="zeros")

    def call(self, tokens):
        tokens = tf.cast(tokens, tf.int32)
        mask = tf.cast(tokens[:, :, 0] != tokenizer.PAD, tf.float32)[:, :, None]
        h = self.embed(tokens) * mask
        h = tf.pad(h, [[0, 0], [0, tokenizer.MAX_LEN - tf.shape(h)[1]], [0, 0]])
        h = tf.reshape(h, [-1, tokenizer.MAX_LEN * self.embed_dim])
        for dense in self.hidden:
            h = dense(h)
        return self.head(h)


class TokenMLP(keras.Model):
    def __init__(self, num_actions, d_model=32, num_layers=2, relative=False):
        super().__init__()
        self.relative = relative
        self.embed = TokenEmbedding(d_model, relative)
        if relative:
            self.positions = tf.constant(sinusoidal_positions(tokenizer.MAX_LEN, d_model))
        else:
            self.position_embedding = layers.Embedding(tokenizer.MAX_LEN, d_model)
        self.norms = [layers.LayerNormalization() for _ in range(num_layers)]
        self.feed_forwards = [keras.Sequential([layers.Dense(4 * d_model, activation="relu"),
                                                layers.Dense(d_model)])
                              for _ in range(num_layers)]
        self.pool_norm = layers.LayerNormalization()
        self.readout = layers.Dense(d_model * 11 // 4, activation="relu")
        self.head = layers.Dense(num_actions, kernel_initializer="zeros")

    def call(self, tokens):
        tokens = tf.cast(tokens, tf.int32)
        length = tf.shape(tokens)[1]
        real = tf.cast(tokens[:, :, 0] != tokenizer.PAD, tf.float32)[:, :, None]
        positions = (self.positions[:length] if self.relative
                     else self.position_embedding(tf.range(length)))
        h = self.embed(tokens) + positions
        for norm, feed_forward in zip(self.norms, self.feed_forwards):
            h = h + feed_forward(norm(h))
        mean = tf.reduce_sum(h * real, axis=1) / tf.reduce_sum(real, axis=1)
        largest = tf.reduce_max(h + (real - 1.0) * 1e9, axis=1)
        pooled = tf.concat([h[:, 0], mean, largest], axis=-1)
        return self.head(self.readout(self.pool_norm(pooled)))


SEQUENCE_MODELS = {"gru": GRUNet, "cnn": CNN, "hybrid": Hybrid,
                   "flatmlp": FlatMLP, "tokenmlp": TokenMLP}
