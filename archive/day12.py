import numpy as np

def cumulative_pseudo_regret(actions, probabilities):
    best_mean = max(probabilities)
    total = 0.0
    curve = []
    for arm in actions:
        gap = best_mean - probabilities[arm]
        total += gap
        curve.append(total)
    return curve
