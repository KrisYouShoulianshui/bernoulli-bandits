import numpy as np
probabilities = [0.2, 0.5, 0.8]
rng = np.random.default_rng(42)
def pull_arm(arm, probabilities, rng):
    p = probabilities[arm]
    u = rng.random()
    if u < p:
        return 1
    else:
        return 0
if __name__ == "__main__":
    for arm in range(len(probabilities)):
        rewards = []
        for trial in range(1000):
            rewards.append(pull_arm(arm, probabilities, rng))
        print(arm, probabilities[arm], np.mean(rewards))
