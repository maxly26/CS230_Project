# Figures

Every figure in the project. Redraw all of them with `bash make_all_figures.sh` (from the project
root, about 2 minutes).

How to read them: **lower is better** everywhere except `holdem/` (big blinds won per 100 hands,
higher is better). Exploitability (NashConv) is how much a perfect
opponent could win against the strategy; 0 is perfect play. A run's score is its average over
training iterations 151-200. Bars are the average of the seeds, dots are single seeds, and the
black line is a 95% confidence interval. Brackets compare two bars in words and give the p value
(Welch t-test across seeds; below 0.05 counts as a clear difference).

In `paper/` and `leduc_wager/`, colors keep one meaning: **orange** = absolute tokens, **blue** =
relative tokens without the wager encoding (or the highlighted transformer), **green** = with the
wager encoding, gray = other models. In `experiments/`, each color is one run type, matched
between the score panel and the curve panel. Everywhere: **black** = exact tabular CFR, dotted
gray line = a player who picks actions at random.

## paper/ (the report figures, PNG and PDF)

| File | What it shows | Made by |
| --- | --- | --- |
| `fig1_encoding` | Kuhn: relative tokens let a network play a table size it never trained on; absolute tokens can't | `research_analysis/figures.py` |
| `fig2_architecture` | Kuhn: on the same tokens, a token MLP or GRU transfers as well as the transformer; a plain MLP beats it on fixed games | same |
| `fig3_ablations` | Kuhn 4 players: which input and attention tweaks help (card buckets) or hurt (player tokens); every model relies on token order | same |
| `fig4_dynamics` | Training curves of every model on Kuhn 3 and 4 players | same |
| `fig5_wager_leduc` | Leduc: wager encoding with the transformer and the token MLP (5 seeds) | same |

`fig1`-`fig5` read `research_analysis/tables/` (built by `python research_analysis/build.py`), last
rebuilt on Dec 2 with every finished seed.

## leduc_wager/ (the Leduc and wager-encoding experiments, in story order)

| File | What it shows |
| --- | --- |
| `1_relative_vs_absolute_tokens` | Leduc: relative tokens handle an unseen player count much better than absolute tokens |
| `2_wager_by_architecture` | Wager encoding helps the token MLP, hurts the GRU, no clear change for the transformer and hybrid |
| `3_wager_with_policy_fix` | A steadier policy network (5-net average, decaying learning rate) helps both encodings |
| `4_wager_300_iterations` | 300 training iterations: the spike at iteration 200 is one bad save |
| `5_wager_300_iterations_refit_check` | Re-training the policy on the same data removes the spike |
| `6_wager_longer_hands` | Scores on Leduc, Leduc long and 3-round Leduc, with and without wager encoding |
| `7_wager_gain_vs_hand_length` | The wager encoding's benefit grows with hand length |
| `8_zero_shot_longer_betting` | Networks trained on Leduc, played in Leduc long without retraining |
| `9_ablation_betting` | Betting-depth features for longer betting: they hurt when training covers one betting depth, and trend better (not significantly) when it covers two |
| `10_bettor_links` | Attention links to the bettor: no link makes a clear difference in any game |

Made by `python plot_leduc_wager.py` (`8` also by `python eval_transfer.py --plot`, `9` by
`python ablation_betting.py plot`, `10` by `python summarize_bettor_links.py --plot`).

## holdem/ (heads-up limit Texas Hold'em; higher is better)

| File | What it shows |
| --- | --- |
| `1_head_to_head` | a: each model with vs without the wager features (no clear difference); b: transformer vs token MLP (the token MLP wins all 50 matches) |
| `2_fixed_opponents` | Check that training worked: every agent comes out ahead against random, always-call and always-raise |

Made by `python plot_holdem.py` (reads `results/diag_holdem/`).

## experiments/ (E1-E6 and the other comparisons)

Each figure has the scores on the left (best at the top) and the training curves on the right,
in matching colors. Made by `python plot_results.py`; the exact commands are in
`make_all_figures.sh`.

| File | Question |
| --- | --- |
| `E1_mlp_vs_transformer_2_players` | MLP vs transformer on 2-player Kuhn and Leduc (also against training time) |
| `E2_mlp_vs_transformer_3_player_leduc` | The same on 3-player Leduc |
| `E2b_attention_vs_plain_average` | Attention vs a plain average over tokens |
| `E3_one_network_for_several_player_counts` | Does one network for several player counts cost accuracy? |
| `E4_absolute_tokens_unseen_4_players` | Absolute tokens on an unseen player count |
| `E4b_relative_vs_absolute_unseen_4_players` | Relative vs absolute tokens on unseen 4-player Kuhn |
| `E4b_in_between_player_count` | A player count in between the trained ones |
| `E4c_extra_inputs_unseen_4_players` | Extra inputs (player tokens, decision features) on unseen 4 players |
| `E4c_pretraining_then_4_players` | Pre-training on 2 & 3 players before training on 4 |
| `E5_transformer_size_and_inputs` | Transformer width, depth and training steps |
| `E6_mlp_vs_transformer_kuhn` | MLP vs transformer on 3- and 4-player Kuhn |
| `E6_mlp_vs_transformers_leduc` | MLP vs every transformer variant on 3-player Leduc |
| `W_wager_leduc_transformer_vs_token_mlp` | Wager encoding, transformer vs token MLP, with curves |
| `A1_mlp_vs_transformer_fixed_game` | Our MLP vs OpenSpiel's MLP layout vs the transformer |
| `A_relative_vs_absolute_kuhn4p` | Relative vs absolute tokens, unseen 4-player Kuhn |
| `B1_architectures_kuhn4p` | Every architecture on the same tokens, unseen 4-player Kuhn |
| `B1_card_buckets_kuhn4p` | Card-strength buckets, transformer vs token MLP |
| `I1_in_between_vs_beyond_kuhn4p` | An unseen count in between the trained counts vs beyond them |
| `Q1_action_queries_kuhn4p` | One attention query per action |
| `R1_attention_biases_kuhn4p` | Attention biases for who acted and how long ago |
| `L1_architectures_unseen_3_player_leduc` | Which architecture transfers best to unseen 3-player Leduc? |

## other/

| File | What it shows | Made by |
| --- | --- | --- |
| `model_diagram` | How a poker state becomes tokens and goes through the transformer | `python make_diagram.py` |
| `tune_lr_leduc2p` | How each model's learning rate was chosen | `python plot_tuning.py` |
| `attention/` | What the transformer's summary token attends to on its worst decisions | `python analyze.py <weights> --players 4` |

## Old file names

The figures used to be spread over `results/`, `results/figures/`, `results/analysis/` and
`research_analysis/figures/`.

| Old | New |
| --- | --- |
| `results/figures/new_encoding_leduc.png` | `leduc_wager/1_relative_vs_absolute_tokens.png` |
| `results/figures/new_wager_architectures.png` | `leduc_wager/2_wager_by_architecture.png` |
| `results/figures/new_wager_fix.png` | `leduc_wager/3_wager_with_policy_fix.png` |
| `results/figures/wager_300it_simple.png` | `leduc_wager/4_wager_300_iterations.png` |
| `results/figures/wager_300it.png` | `leduc_wager/5_wager_300_iterations_refit_check.png` |
| `results/figures/new_length.png` | `leduc_wager/6_wager_longer_hands.png` |
| `results/figures/new_length_gain.png` | `leduc_wager/7_wager_gain_vs_hand_length.png` |
| `results/figures/new_transfer_long.png` | `leduc_wager/8_zero_shot_longer_betting.png` |
| `results/e1.png`, `results/e1_bars.png`, ... `e6_*` | `experiments/E1_...` to `E6_...` (one file each: scores and curves together) |
| `results/leduc_wager.png` | `experiments/W_wager_leduc_transformer_vs_token_mlp.png` |
| `results/figures/A1_fixed_game.png` | `experiments/A1_mlp_vs_transformer_fixed_game.png` |
| `results/figures/A_kuhn4p_relative_vs_absolute.png` | `experiments/A_relative_vs_absolute_kuhn4p.png` |
| `results/figures/B1_kuhn4p_attention_vs_mlp.png` | `experiments/B1_architectures_kuhn4p.png` |
| `results/figures/B1_kuhn4p_buckets.png` | `experiments/B1_card_buckets_kuhn4p.png` |
| `results/figures/I1_kuhn4p_interpolation.png` | `experiments/I1_in_between_vs_beyond_kuhn4p.png` |
| `results/figures/Q1_kuhn4p_action_queries.png` | `experiments/Q1_action_queries_kuhn4p.png` |
| `results/figures/R1_kuhn4p_relations.png` | `experiments/R1_attention_biases_kuhn4p.png` |
| `results/figures/leduc3p_zeroshot_models.png` | `experiments/L1_architectures_unseen_3_player_leduc.png` |
| `research_analysis/figures/fig1-5` | `paper/fig1-5` |
| `results/model_diagram.png` | `other/model_diagram.png` |
| `results/analysis/tune_lr_leduc2p.png` | `other/tune_lr_leduc2p.png` |
| `results/analysis/*_attention.png` | `other/attention/` |
| `results/nash_conv.png` (every run on one page, unreadable) | dropped; `python summarize.py` prints every run's score |
