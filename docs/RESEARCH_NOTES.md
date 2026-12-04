# Research notes: each experiment, its hypothesis, and its sources

**Source status.** The statements about papers below have not been checked against the papers
themselves. They are marked **[verify]** wherever an architectural detail matters and should be
checked against the paper before it goes in the report. Two cited works could not be confirmed at
all; they are listed under "Not verified", and nothing in the code or plan relies on them.

## Deep CFR baselines (A1, B1)

- **Brown, Lerer, Gross & Sandholm (2019), *Deep Counterfactual Regret Minimization*, ICML.** Advantage
  network V retrained from scratch each iteration on a reservoir memory; average-strategy network Π
  trained on sampled strategies; iteration-weighted (Linear CFR) MSE loss. This repo follows all of
  these (audit §1). Their network for poker has a **card branch** (embeddings of rank, suit and card,
  summed per card group) and a **betting branch** (bet sizes plus did-a-bet-occur bits), each with its
  own fully connected layers, then combined layers with skip connections and a normalized final
  hidden layer **[verify layer counts, widths, normalization]**. Nothing in this repo implements it.
  Call `mlp` "an OpenSpiel-style MLP on OpenSpiel's information-state tensor", and `--mlp-arch openspiel`
  "OpenSpiel's Deep CFR MLP". Neither is "Brown's architecture".
- **OpenSpiel Deep CFR** (`open_spiel/python/pytorch/deep_cfr.py` and `jax/deep_cfr.py`, read in the
  local install): MLP with ReLU hidden layers, LayerNorm, then a linear output. Defaults: V (128, 128),
  Π (256, 256), lr 1e-4, advantage networks reinitialized each iteration. `--mlp-arch openspiel` copies
  the architecture and sizes but keeps this repo's training loop, lr tuning and Keras initializers, so it
  is "OpenSpiel's network", not "OpenSpiel's Deep CFR".
- **Zaheer et al. (2017), *Deep Sets*.** Motivates `tokenmlp`: φ per element, permutation-invariant
  pooling, ρ after pooling. Here order is kept as an input feature (positions, round) so that nothing the
  transformer sees is withheld. Mean+max pooling plus the [CLS] vector, so describe it as "a token-wise MLP
  with pooling (Deep Sets-style)", not as Deep Sets itself.

## Relation-aware attention (R1, R2)

- **Shaw, Uszkoreit & Vaswani (2018), *Self-Attention with Relative Position Representations*.** Learned
  relative-position representations (vectors added in the key, and optionally value, computation),
  clipped at a maximum distance k, shared across heads. **What is implemented here differs:** a learned
  *scalar* bias per head per relation bucket added to the attention logits. This is closer to T5's
  relative position bias (Raffel et al., 2020) and to Graphormer's spatial/edge encodings (Ying et al.,
  2021). Describe it as "relation-aware attention biases in the style of Shaw et al. / T5". The clipping
  idea is Shaw's.
- Design choices that serve zero-shot transfer: relations are defined relative to the acting player
  (same/different actor, never seat ids); distances are clipped at 3 actions, so 4-player Kuhn produces no
  bucket that 2p/3p training lacks (tested); biases start at zero, so every variant starts as exactly the
  baseline function (tested against Keras' attention with copied weights).
- Hypothesis: "who acted" and "how many actions apart" are relations attention otherwise has to infer
  from the sum of two embeddings; a direct logit bias could make the relation easier to use and more
  stable across lengths. Known risk: in Kuhn the round relation is degenerate (one round), and the actor
  relation still relies on the seat-fraction number, whose 4p values (0.25, 0.75) are new.

## Action-conditioned attention (Q1, Q2)

- Hypothesis from Finding F/P5: the decisions with most error are calls/folds with the second-best card
  facing bets, and betting/checking the best card first to act. One query per action lets "call" and
  "bet" read different parts of the history. This is a hypothesis about trained models, not a known
  property.
- Related ideas: action-conditioned value heads and per-candidate cross-attention are common in sequence
  decision models. I am not citing a specific poker paper for this design.
- Implementation facts: A learned queries, each attending once over all encoded tokens (including [CLS]),
  then a residual connection and LayerNorm, then one shared output layer (zero-initialized). The only
  action-specific parameters are the queries. Illegal actions are masked in regret matching and in the
  average policy, as before (tested on Leduc, where the first decision cannot fold). Default: V only;
  Π is a separate flag.

## Interpretability (P1, P2)

- **Jain & Wallace (2019), *Attention is not Explanation*:** attention weights can be changed a lot
  without changing predictions, so attention maps alone are not explanations.
- **Abnar & Zuidema (2020), *Quantifying Attention Flow in Transformers*:** attention rollout and
  attention flow. Use rollout for multi-layer [CLS] attribution in the planned visualizations.
- **Brown, Bakhtin, Lerer & Gong (2020), *ReBeL*:** public belief states. This motivates probing for
  opponent hand-strength beliefs, with labels from simulation and never from inputs.
- Plan consequences: every attention figure is paired with a behavioral intervention (P2), and probes are
  compared with probes on hand-made public-history features. A probe that succeeds shows that information
  can be decoded linearly, not that the network performs belief inference.

## Separate streams and other baselines (S1, later)

- **Zhao et al. (2022), *AlphaHoldem*:** separate card and action representations fused late
  **[verify the exact encoder types]**. Also Brown et al.'s card/betting branches. This motivates S1, which is
  deprioritized because Kuhn has no public cards and Leduc has one.
- **Li et al. (2019), *Double Neural CFR*:** a recurrent encoder with attention for information sets
  **[verify details]**. The existing `--model hybrid` (GRU, then attention) and `--model gru` cover most
  of this baseline already; their E4f results are not in this folder.

## Not verified (contents not checked)

- *StratFormer* (2026).
- Bajpai (2026), *Scaling Laws for Counterfactual Value Prediction in Poker*.

Nothing here depends on them. If they are used, read them first. Of the semantic token grouping
attributed to Bajpai (2026), the tokenizer already has type, round, card and action fields
(audit §1).

## Claims the current evidence does and does not support

- **Supported:** with relative inputs, a transformer's average-strategy network trained on 2p+3p Kuhn
  reaches 0.38 NashConv on 4p without seeing it (random: 3.48), and 0.20 on 3p from 2p+4p. Absolute
  id-embedding inputs fail at both (2.47, 2.56).
- **Not yet supported:** that attention is responsible (needs B1); that bracketing is responsible for
  the 2+3+5 gain (needs I1); that the transformer makes better decisions than an MLP on any fixed game
  (current evidence says the opposite).
- **Never claim:** convergence guarantees for multiplayer Deep CFR. NashConv in multiplayer games
  measures distance from a Nash equilibrium, and CFR's guarantees for >2 players are weaker than in
  2-player zero-sum games.
