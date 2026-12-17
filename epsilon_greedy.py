import numpy as np
from environment import pull_arm
from metrics import cumulative_pseudo_regret

def choose_arm(estimates, epsilon, rng):
    u = rng.random()
    if u < epsilon:
        a = rng.integers(len(estimates))
        return a
    else:
        a = max(estimates)
        maxs = []
        for i in range(len(estimates)):
            if estimates[i] == a:
                maxs.append(i)
        return rng.choice(maxs)

def update_arm(counts, estimates, arm, reward):
    n = counts[arm]
    q = estimates[arm]
    counts[arm] += 1
    estimates[arm] = (n * q + reward) / (n + 1)

def run_once(probabilities, epsilon, T, seed):
    K = len(probabilities)
    counts = [0] * K  # 记录目前被拉过几次
    estimates = [0.0] * K  # 记录平均奖励
    actions = []  # 记录第j轮选择的臂编号
    rewards = []  # 记录第j轮实际收到的奖励
    rng = np.random.default_rng(seed)

    for arm in range(min(K, T)):
        reward = pull_arm(arm, probabilities, rng)
        update_arm(counts, estimates, arm, reward)
        rewards.append(reward)
        actions.append(arm)
        assert sum(counts) == len(actions) == len(rewards)

    for t in range(K, T):
        x = choose_arm(estimates, epsilon, rng)
        reward = pull_arm(x, probabilities, rng)
        update_arm(counts, estimates, x, reward)
        actions.append(x)
        rewards.append(reward)
        assert sum(counts) == len(actions) == len(rewards) == t+1

    return cumulative_pseudo_regret(actions, probabilities)
