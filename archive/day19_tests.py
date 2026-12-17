from ucb1 import run_ucb1
from .day12 import cumulative_pseudo_regret






T = 1000
for p in ([0.2, 0.5, 0.8], [0.48, 0.50, 0.52]):
    rates = []
    regrets = []
    for seed in range(20):
        actions, rewards, counts, estimates = run_ucb1(p, T, seed = seed)
        curve = cumulative_pseudo_regret(actions, p)
        best_arm_rate = counts[2] / T
        final_regret = curve[-1]
        rates.append(best_arm_rate)
        regrets.append(final_regret)
    assert len(rates) == len(regrets) == 20
    print(p, sum(rates) / 20, sum(regrets) / 20)
