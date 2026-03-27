import numpy as np

def aggregate_safa(client_data, current_round, beta=0.5):

    if not client_data:
        return None

    total_weight = 0
    weighted_params = None

    for i, (weights, version) in enumerate(client_data):
        staleness = max(0, current_round - version)
        alpha = np.exp(-beta * staleness)

        total_weight += alpha

        if i == 0:
            weighted_params = [alpha * np.array(w) for w in weights]
        else:
            for j in range(len(weighted_params)):
                weighted_params[j] += alpha * weights[j]

    if total_weight == 0:
        return weighted_params

    return [w / total_weight for w in weighted_params]