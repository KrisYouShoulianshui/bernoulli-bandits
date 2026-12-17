import numpy as np
from environment import pull_arm
from metrics import cumulative_pseudo_regret

def update_posterior(alpha, beta, arm, reward):
    if reward == 1:
        alpha[arm] += 1
    else:
        beta[arm] += 1

def run_thompson_sampling(probabilities, T, seed):
    K = len(probabilities)
    rng = np.random.default_rng(seed)
    alpha = np.ones(K)
    beta = np.ones(K)
    actions = []
    rewards = []
    for t in range(T):
        samples = rng.beta(alpha, beta)
        arm = np.argmax(samples)
        reward = pull_arm(arm, probabilities, rng)
        actions.append(arm)
        rewards.append(reward)

        update_posterior(alpha, beta, arm, reward)
    return actions, rewards, alpha, beta

if __name__ == "__main__":
    probabilities = [0.2, 0.5, 0.8]
    actions, rewards, alpha, beta = run_thompson_sampling(
        probabilities,
        1000,
        42
    )
    regret = cumulative_pseudo_regret(actions, probabilities)
    print(regret[-1])

    test_alpha = np.ones(3)
    test_beta = np.ones(3)
    update_posterior(test_alpha, test_beta, 1, 1)
    assert np.array_equal(test_alpha, [1, 2, 1])
    assert np.array_equal(test_beta, [1, 1, 1])
    print("Success test passed")

    test_alpha = np.array([3, 5, 7])
    test_beta = np.array([2, 4, 6])
    update_posterior(test_alpha, test_beta, 2, 0)
    assert np.array_equal(test_alpha, [3, 5, 7])
    assert np.array_equal(test_beta, [2, 4, 7])
    print("Failure test passed")

    a1, r1, alpha1, beta1 = run_thompson_sampling(probabilities, 1000, 42)
    a2, r2, alpha2, beta2 = run_thompson_sampling(probabilities, 1000, 42)
    assert np.array_equal(a1, a2)
    assert np.array_equal(r1, r2)
    assert np.array_equal(alpha1, alpha2)
    assert np.array_equal(beta1, beta2)
    print("Reproducibility test passed")
