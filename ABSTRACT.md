# Abstract

We study how hand representation and sequence architecture affect
zero-shot transfer across poker table sizes in Deep Counterfactual
Regret Minimization (Deep CFR). We propose a relative encoding of card
strength and seat position and a wager-relative encoding that also tracks
outstanding bets. Relative encoding improved transformer transfer in both
Kuhn and Leduc poker. A token MLP performed similarly to the transformer
in Kuhn, while the transformer and GRU transferred better than the MLP
in Leduc. Explicit wager context narrowed the MLP–transformer gap in
three-round Leduc. In an exploratory heads-up limit Texas Hold'em
comparison, the MLP outperformed the transformer at our training budget,
and neither architecture showed a detectable benefit from wager features.
