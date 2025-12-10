def fedavg(state_dicts, weights):
    total = sum(weights)
    new_state = {}

    for key in state_dicts[0].keys():
        new_state[key] = sum(w * sd[key] for sd, w in zip(state_dicts, weights)) / total

    return new_state
