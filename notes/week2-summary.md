# How does the exploration rate affect ε-greedy performance?

## Problem

In a three-armed Bernoulli bandit, the agent chooses one arm per round and observes only that arm’s binary reward. An unlucky early outcome can make the optimal arm appear inferior, so a purely greedy policy may repeatedly select a suboptimal arm. We study how three fixed exploration rates (ε = 0.01, 0.1, and 0.3) affect mean cumulative pseudo-regret over 1,000 rounds.

## Method

The arms had success probabilities 0.2, 0.5, and 0.8. Each run began with one pull per arm. In subsequent rounds, the agent explored with probability ε by choosing uniformly among all three arms. Otherwise, it chose an arm with the highest sample mean, breaking ties uniformly at random. After each pull, it updated the selected arm’s sample mean. For evaluation, we summed the difference between 0.8 and the true mean of the chosen arm over all pulls, including initialization. We averaged these cumulative sums at each round using the same 20 seeds (0–19) for each ε.

## Results

| Mean cumulative pseudo-regret | ε = 0.01 | ε = 0.1 | ε = 0.3 |
|---|---:|---:|---:|
| Round 100 | 9.375 | 7.845 | 11.130 |
| Round 1,000 | 30.810 | 34.890 | 92.625 |

Among the three settings, ε = 0.1 had the lowest mean cumulative pseudo-regret at round 100, while ε = 0.01 had the lowest at round 1,000. [Mean curves over all rounds](../archive/figures/day13_mean_regret.png)

## Limitations

We tested one bandit environment using 20 seeds. At round 1,000, the mean paired difference between ε = 0.01 and ε = 0.1 (the former minus the latter) was −4.08, with an estimated standard error of 14.60. The ranking of these two settings therefore remains uncertain.
