import math
import numpy as np
from environment import pull_arm
from epsilon_greedy import update_arm

def ucb_score(mean, count, t):
    return mean + math.sqrt(2 * math.log(t) / count)

def ucb_scores(means, counts, t):
    scores = []
    for a in range(len(means)):
        scores.append(ucb_score(means[a], counts[a], t))
    return scores

def best_arms(scores):
    best_score = max(scores)
    candidates = []
    for a in range(len(scores)):
        if scores[a] == best_score:
            candidates.append(a)
    return candidates

def select_ucb_arm(means, counts, t, rng):
    scores = ucb_scores(means, counts, t)
    candidates = best_arms(scores)
    return rng.choice(candidates)

def run_ucb1(probabilities, T, seed):
    K = len(probabilities)
    rng = np.random.default_rng(seed)

    counts = [0] * K
    estimates = [0.0] * K
    actions = []
    rewards = []

    for arm in range(min(K, T)):
        reward = pull_arm(arm, probabilities, rng)
        update_arm(counts, estimates, arm, reward)
        actions.append(arm)
        rewards.append(reward)

    for t in range(K + 1, T + 1):
        assert sum(counts) == t - 1
        arm = select_ucb_arm(estimates, counts, t, rng)
        reward = pull_arm(arm, probabilities, rng)
        update_arm(counts, estimates, arm, reward)
        actions.append(arm)
        rewards.append(reward)

    assert sum(counts) == len(actions) == len(rewards) == T
    return actions, rewards, counts, estimates

if __name__ == "__main__":
    rng = np.random.default_rng(42)
    assert select_ucb_arm([0.6, 0.4], [80, 20], 101, rng) == 1
    first = run_ucb1([0.2, 0.5, 0.8], T=10, seed=42)
    second = run_ucb1([0.2, 0.5, 0.8], T=10, seed=42)
    assert first == second

    actions, rewards, counts, estimates = first
    print("actions:", actions)
    print("rewards:", rewards)
    print("counts:", counts)
    print("estimates:", estimates)
