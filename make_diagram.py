import os

import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
import pyspiel

import tokenizer

TYPE_NAMES = {tokenizer.CLS: "[CLS]", tokenizer.MY_CARD: "my card",
              tokenizer.PUBLIC_CARD: "public card", tokenizer.ACTION: "action"}
RANKS = "JQK"
LEDUC_ACTIONS = ["fold", "check/call", "raise"]


def example_tokens():
    game = pyspiel.load_game("leduc_poker")
    state = game.new_initial_state()
    for action in [0, 3, 2, 1, 5, 1]:
        state.apply_action(action)
    tokens = tokenizer.encode(state, player=1)
    rows = []
    for type_, value, seat, round_ in tokens:
        if type_ == tokenizer.PAD:
            break
        if type_ in (tokenizer.MY_CARD, tokenizer.PUBLIC_CARD):
            meaning = RANKS[value - 1]
        elif type_ == tokenizer.ACTION:
            meaning = LEDUC_ACTIONS[value - 1 - tokenizer.NUM_RANKS]
        else:
            meaning = ""
        rows.append([TYPE_NAMES[type_], meaning, str(seat), str(round_)])
    return rows


def box(ax, x, y, w, h, text, color):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02", fc=color, ec="0.3"))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=9)


def arrow(ax, x0, y0, x1, y1):
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=12, color="0.3"))


def main():
    rows = example_tokens()
    fig, ax = plt.subplots(figsize=(13, 5.2))
    ax.set_xlim(0, 13)
    ax.set_ylim(0, 5.2)
    ax.axis("off")

    ax.text(0.1, 4.95, "1. Player 1's view of a 2-player Leduc hand", fontsize=10, weight="bold")
    ax.text(0.1, 4.6, "P0 raises, P1 calls, public card K, P0 checks.\n"
                      "P0's private card is never encoded.", fontsize=8.5, va="top")

    table = ax.table(cellText=rows, colLabels=["type", "value", "seat offset", "round"],
                     bbox=[0.1 / 13, 0.6 / 5.2, 3.9 / 13, 3.6 / 5.2],
                     cellLoc="center")
    table.auto_set_font_size(False)
    table.set_fontsize(8.5)
    ax.text(0.1, 0.05, "seat offset: 1 = me, 2 = next seat clockwise, ...\n"
                       "Same columns for any player count.", fontsize=8)

    arrow(ax, 4.15, 2.1, 4.75, 2.1)
    ax.text(4.8, 4.95, "2. Embed", fontsize=10, weight="bold")
    box(ax, 4.8, 1.3, 2.0, 1.6, "type + value + seat\n+ round + position\nembeddings, summed\n(d = 32 each)", "#e8f0fb")

    arrow(ax, 6.9, 2.1, 7.4, 2.1)
    ax.text(7.45, 4.95, "3. Encode", fontsize=10, weight="bold")
    box(ax, 7.45, 0.9, 2.1, 2.4, "Transformer block x 2\n\nLayerNorm\nmulti-head attention (4)\n"
                                 "LayerNorm\nfeed-forward\n(skip connections;\npadding masked)", "#eef7ec")

    ax.text(10.2, 4.95, "4. Read out [CLS]", fontsize=10, weight="bold")
    box(ax, 10.2, 2.5, 2.6, 1.0, "V: linear head\nregret per action\n(illegal ones masked)", "#fdf1e6")
    box(ax, 10.2, 0.8, 2.6, 1.0, "Π: same head + softmax\naverage strategy", "#fdf1e6")
    arrow(ax, 9.65, 2.1, 10.15, 3.0)
    arrow(ax, 9.65, 2.1, 10.15, 1.3)

    os.makedirs(os.path.join("figures", "other"), exist_ok=True)
    fig.savefig(os.path.join("figures", "other", "model_diagram.png"), dpi=200, bbox_inches="tight")
    print("Saved figures/other/model_diagram.png")


if __name__ == "__main__":
    main()
