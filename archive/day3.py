import numpy as np
def pull_arm(p, rng):
    u = rng.random()
    if u < p:
        return 1
    else:
        return 0
rng = np.random.default_rng(42)
probabilities = [0.2, 0.5, 0.8]
for p in probabilities:
    rewards = []
    for i in range(1000):
        rewards.append(pull_arm(p, rng))
    average_loss = np.mean(rewards)
    print(p,average_loss,len(rewards))
