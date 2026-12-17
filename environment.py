def pull_arm(arm, probabilities, rng):
    p = probabilities[arm]
    u = rng.random()
    if u < p:
        return 1
    else:
        return 0
