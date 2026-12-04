#!/bin/bash
set -e
cd "$(dirname "$0")"
OUT=figures/experiments
K4=kuhn_poker_4p
T=transformer_tokensrelative_train_steps1000_lr0.003

echo "== Experiments E1-E6 and the Kuhn/Leduc comparisons -> $OUT/"
python plot_results.py --out $OUT/E1_mlp_vs_transformer_2_players.png --time \
  --games kuhn_poker_2p leduc_poker_2p \
  --title "E1. On 2-player games a plain MLP is slightly better than the transformer, and faster to train" \
  --methods tabular_cfr mlp_train_steps1000 transformer_train_steps1000_lr0.003

python plot_results.py --out $OUT/E2_mlp_vs_transformer_3_player_leduc.png --games leduc_poker_3p \
  --title "E2. 3-player Leduc: the MLP also beats the transformer" \
  --methods random tabular_cfr mlp_train_steps1000 transformer_train_steps1000_lr0.003

python plot_results.py --out $OUT/E2b_attention_vs_plain_average.png --games kuhn_poker_3p kuhn_poker_4p \
  --title "E2b. Attention vs a plain average over tokens, each at its own best learning rate" \
  --methods transformer_tokensrelative_train_steps1000_lr0.003_train2-3p \
            transformer_tokensrelative_train_steps1000_lr0.003_train2-4p \
            transformer_tokensrelative_train_steps1000_lr0.0003_mix-uniform_train2-3p \
            transformer_tokensrelative_train_steps1000_lr0.0003_mix-uniform_train2-4p

python plot_results.py --out $OUT/E3_one_network_for_several_player_counts.png \
  --games leduc_poker_2p leduc_poker_3p \
  --title "E3. On Leduc, one network for several player counts costs accuracy" \
  --methods tabular_cfr transformer_train_steps1000_lr0.003 \
            transformer_train_steps1000_lr0.003_shared transformer_train_steps1000_lr0.003_train2-3p

python plot_results.py --out $OUT/E4_absolute_tokens_unseen_4_players.png \
  --games kuhn_poker_2p kuhn_poker_3p kuhn_poker_4p \
  --title "E4. With absolute tokens, a network trained on 2 & 3 players fails on 4 players" \
  --methods random tabular_cfr transformer_train_steps1000_lr0.003_train2-3p \
            transformer_train_steps1000_lr0.003_shared

python plot_results.py --out $OUT/E4b_relative_vs_absolute_unseen_4_players.png --games kuhn_poker_4p \
  --title "E4b. On unseen 4-player Kuhn, relative tokens work and absolute tokens fail" \
  --methods random tabular_cfr \
            transformer_tokensrelative_train_steps1000_lr0.003_train2-3p \
            transformer_tokensrelative_train_steps1000_lr0.003_shared \
            transformer_train_steps1000_lr0.003_train2-3p transformer_train_steps1000_lr0.003_shared

python plot_results.py --out $OUT/E4b_in_between_player_count.png --games kuhn_poker_3p \
  --title "E4b. 3-player Kuhn after training on 2 & 4: relative tokens fill the gap, absolute tokens don't" \
  --methods tabular_cfr \
            transformer_tokensrelative_train_steps1000_lr0.003_train2-3p \
            transformer_tokensrelative_train_steps1000_lr0.003_train2-4p \
            transformer_train_steps1000_lr0.003 transformer_train_steps1000_lr0.003_train2-3p \
            transformer_train_steps1000_lr0.003_train2-4p

python plot_results.py --out $OUT/E4c_extra_inputs_unseen_4_players.png --games kuhn_poker_4p \
  --title "E4c. Extra inputs don't fix unseen 4-player Kuhn; one token per player makes it much worse" \
  --methods random tabular_cfr \
            transformer_tokensrelative_train_steps1000_lr0.003_train2-3p \
            transformer_tokensrelative_train_steps1000_lr0.003_playertokens_train2-3p \
            transformer_tokensrelative_train_steps1000_lr0.003_features_train2-3p \
            transformer_tokensrelative_train_steps1000_lr0.003_playertokens_features_train2-3p \
            transformer_tokensrelative_train_steps1000_lr0.003_train2-3-5p \
            transformer_tokensrelative_train_steps1000_lr0.003_shared

python plot_results.py --out $OUT/E4c_pretraining_then_4_players.png --games kuhn_poker_4p \
  --title "E4c. Does pre-training on 2 & 3 players help a network learn 4 players?" \
  --methods tabular_cfr transformer_tokensrelative_train_steps1000_lr0.003_shared \
            transformer_tokensrelative_train_steps1000_lr0.003_finetuned_shared

python plot_results.py --out $OUT/E5_transformer_size_and_inputs.png --games leduc_poker_2p \
  --title "E5. Transformer settings on 2-player Leduc: more training steps per iteration help most, width 128 hurts" \
  --methods tabular_cfr transformer_train_steps1000_lr0.003 \
            transformer_train_steps1000_lr0.003_d_model64 transformer_train_steps1000_lr0.003_d_model128 \
            transformer_train_steps1000_lr0.003_layers1 transformer_train_steps1000_lr0.003_layers4 \
            transformer_train_steps300_lr0.003 transformer_train_steps3000_lr0.003 \
            transformer_train_steps1000_lr0.003_noseat

python plot_results.py --out $OUT/E6_mlp_vs_transformer_kuhn.png --games kuhn_poker_3p kuhn_poker_4p \
  --title "E6. On 3- and 4-player Kuhn the MLP also beats the transformer" \
  --methods random tabular_cfr mlp_train_steps1000 transformer_train_steps1000_lr0.003 \
            transformer_train_steps1000_lr0.003_shared

python plot_results.py --out $OUT/E6_mlp_vs_transformers_leduc.png --games leduc_poker_3p \
  --title "E6. 3-player Leduc: the MLP beats every transformer variant" \
  --methods random tabular_cfr mlp_train_steps1000 transformer_train_steps1000_lr0.003 \
            transformer_train_steps1000_lr0.003_shared transformer_train_steps1000_lr0.003_train2-3p \
            transformer_tokensrelative_train_steps1000_lr0.003_shared

python plot_results.py --out $OUT/W_wager_leduc_transformer_vs_token_mlp.png --games leduc_poker_2p leduc_poker_3p \
  --title "Wager encoding on Leduc (trained on 2 & 4 players): transformer vs token MLP" \
  --methods transformer_tokensrelative_train_steps1000_lr0.003_train2-4p \
            transformer_tokensrelative_train_steps1000_lr0.003_wager_train2-4p \
            tokenmlp_tokensrelative_train_steps1000_lr0.001_train2-4p \
            tokenmlp_tokensrelative_train_steps1000_lr0.001_wager_train2-4p

python plot_results.py --out $OUT/A1_mlp_vs_transformer_fixed_game.png \
  --games kuhn_poker_2p kuhn_poker_3p kuhn_poker_4p leduc_poker_2p leduc_poker_3p \
  --title "A1. On a fixed game our MLP is at least as good as the transformer (OpenSpiel's MLP layout is worse)" \
  --methods mlp_train_steps1000 mlp_train_steps1000_lr0.003_arch-openspiel transformer_train_steps1000_lr0.003

python plot_results.py --out $OUT/A_relative_vs_absolute_kuhn4p.png \
  --match "^${K4}_transformer(_tokensrelative)?_train_steps1000_lr0.003_train2-3p\$" \
  --title "Unseen 4-player Kuhn: relative tokens work, absolute tokens fail"

python plot_results.py --out $OUT/B1_architectures_kuhn4p.png \
  --match "^${K4}_(flatmlp|gru|transformer)_tokensrelative_train_steps1000_lr0.003_train2-3p\$|^${K4}_tokenmlp_tokensrelative_train_steps1000_lr0.001_train2-3p\$" \
  --title "Unseen 4-player Kuhn: on the same tokens, a token MLP or GRU does as well as the transformer"

python plot_results.py --out $OUT/B1_card_buckets_kuhn4p.png \
  --match "^${K4}_(${T}|tokenmlp_tokensrelative_train_steps1000_lr0.001)_buckets_train2-3p\$" \
  --title "Unseen 4-player Kuhn with cards as strength buckets: transformer vs token MLP"

python plot_results.py --out $OUT/I1_in_between_vs_beyond_kuhn4p.png \
  --match "^${K4}_${T}_(tb1500_sb3000_)?train2-(3-)?5p\$|^${K4}_${T}_train2-3p\$" \
  --title "4-player Kuhn: an unseen count in between the trained counts vs one beyond them"

python plot_results.py --out $OUT/Q1_action_queries_kuhn4p.png \
  --match "^${K4}_${T}_(aq_)?train2-3p\$" \
  --title "Unseen 4-player Kuhn: one attention query per action"

python plot_results.py --out $OUT/R1_attention_biases_kuhn4p.png \
  --match "^${K4}_${T}_(rel-[a-z-]+_)?train2-3p\$" \
  --title "Unseen 4-player Kuhn: attention biases for who acted and how long ago"

python plot_results.py --out $OUT/L1_architectures_unseen_3_player_leduc.png \
  --match "^leduc_poker_3p_(gru|hybrid|transformer)_tokensrelative_train_steps1000_lr0.003_train2-4p\$|^leduc_poker_3p_tokenmlp_tokensrelative_train_steps1000_lr0.001_train2-4p\$" \
  --title "Unseen 3-player Leduc: which architecture transfers best?"

echo "== Leduc wager experiments -> figures/leduc_wager/"
python plot_leduc_wager.py
python ablation_betting.py plot
python summarize_bettor_links.py --plot | grep "^Saved"

echo "== Hold'em -> figures/holdem/"
python plot_holdem.py

echo "== Report figures -> figures/paper/"
python research_analysis/figures.py

echo "== Other figures -> figures/other/"
python plot_tuning.py
python make_diagram.py
for seed in 0 2; do
  python analyze.py results/runs/kuhn_poker_2p_transformer_tokensrelative_train_steps1000_lr0.003_playertokens_train2-3p_seed${seed}.policy.weights.h5 \
    --players 4 --plot 4 | grep "^Saved"
done
