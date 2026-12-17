import numpy as np

for seed in [42, 42, 50]:
    rng = np.random.default_rng(seed)
    rewards = rng.random(1000) < 0.7
    print(seed, rewards.sum(), rewards.mean())
