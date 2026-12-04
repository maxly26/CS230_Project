import pyspiel

NAMES = ["kuhn_poker", "leduc_poker", "leduc_long", "leduc_long3"]
LONG = {"leduc_long": dict(rounds=2, raises=4), "leduc_long3": dict(rounds=3, raises=3)}


def leduc_variant(players, rounds, raises):
    blinds = " ".join(["1"] * players)
    stacks = " ".join(["1000"] * players)
    raise_sizes = " ".join([str(2 * 2 ** r) for r in range(rounds)])
    first_player = " ".join(["1"] * rounds)
    max_raises = " ".join([str(raises)] * rounds)
    board_cards = " ".join(["0"] + ["1"] * (rounds - 1))
    return ("universal_poker(betting=limit,"
            f"numPlayers={players},numRounds={rounds},blind={blinds},stack={stacks},"
            f"raiseSize={raise_sizes},"
            f"firstPlayer={first_player},maxRaises={max_raises},"
            f"numSuits=2,numRanks={players + 1},numHoleCards=1,"
            f"numBoardCards={board_cards})")


def load(name, players):
    if name in LONG:
        return pyspiel.load_game(leduc_variant(players, **LONG[name]))
    return pyspiel.load_game(f"{name}(players={players})")


def kuhn_state_from_view(num_players, player, own_card, public_actions):
    game = load("kuhn_poker", num_players)
    state = game.new_initial_state()
    others = iter(c for c in range(num_players + 1) if c != own_card)
    for seat in range(num_players):
        state.apply_action(own_card if seat == player else next(others))
    for actor, action in public_actions:
        assert state.current_player() == actor, "public actions out of turn"
        state.apply_action(action)
    return state
