KUHN, LEDUC = "kuhn", "leduc"


def public_events(state):
    game = state.get_game()
    n = game.num_players()
    round_, cards, events = 1, 0, []
    for step in state.full_history():
        if step.player == -1:
            if cards >= n:
                round_ += 1
            cards += 1
        else:
            events.append((round_, int(step.player), int(step.action)))
    return events


def kind_of(game):
    name = game.get_type().short_name
    if name == "kuhn_poker":
        return KUHN
    if name in ("leduc_poker", "universal_poker"):
        return LEDUC
    raise ValueError(f"no wager rule for {name}")


def sources(events, kind):
    out, current, current_round = [], None, None
    for q, (round_, _, action) in enumerate(events):
        if round_ != current_round:
            current, current_round = None, round_
        out.append(current)
        if (action == 2) if kind == LEDUC else (action == 1 and current is None):
            current = q
    out.append(current)
    return out


def links(events, kind, pending_round=None):
    src = sources(events, kind)
    if pending_round is not None and events and pending_round != events[-1][0]:
        src[-1] = None
    rounds = [e[0] for e in events]
    actors = [e[1] for e in events]
    result = []
    for q, s in enumerate(src):
        if s is None:
            result.append((None, None, None))
            continue
        bettor = actors[s]
        target = next((j for j in range(s - 1, -1, -1) if actors[j] == bettor), None)
        control = None
        if target is not None:
            cands = [j for j in range(q) if j not in (target, s) and actors[j] != bettor]
            for tier in ([j for j in cands if rounds[j] == rounds[target]], cands):
                if tier:
                    control = min(tier, key=lambda j: (abs(j - target), j < target))
                    break
        result.append((s, target, control))
    return result


def state_links(state):
    events = public_events(state)
    game = state.get_game()
    n = game.num_players()
    cards = sum(step.player == -1 for step in state.full_history())
    pending_round = 1 + max(0, cards - n)
    return events, links(events, kind_of(game), pending_round)


def distance(q, j):
    return None if j is None else q - j - 1
