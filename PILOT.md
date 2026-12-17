# Comparing exploration strategies in Bernoulli bandits

**How does narrowing the reward gaps change how often a policy selects the best arm and how much reward it loses over 1,000 rounds?**

This simulation compares ε-greedy, UCB1 and Thompson sampling in two three-arm environments. All three policies selected the best arm less often when the gaps narrowed. Yet mean cumulative pseudo-regret **fell for ε-greedy and UCB1 and rose for Thompson sampling**. The cost of choosing a suboptimal arm helps explain why the two metrics can move in different directions.

![Mean cumulative pseudo-regret over 1,000 rounds for three policies in the Easy and Hard environments](figures/bandit_comparison.png)

## Results

Each entry averages 20 runs. Lower pseudo-regret and a higher optimal-arm selection rate are preferable. The rate covers all 1,000 rounds, including exploration.

| Policy | Easy regret | Hard regret | Easy optimal-arm rate | Hard optimal-arm rate |
|---|---:|---:|---:|---:|
| ε-greedy (ε = 0.1) | 34.8900 | 19.0525 | 91.980% | 68.440% |
| UCB1 | 37.6050 | 34.6950 | 90.240% | 50.215% |
| Thompson sampling | 7.2600 | 18.3025 | 98.165% | 71.730% |

**How strong is the evidence?** Thompson sampling had the lowest sample mean in both settings. In the Hard setting, its mean advantage over ε-greedy was only 0.75. Across the 20 seeds, the standard error of the paired difference was about 5.03. The experiment leaves the expected ranking of these two policies uncertain.

[Per-seed results](day26_per_seed.csv) · [Experiment notes in Chinese](notes/day26.md)

## Reproduce the comparison

Tested with Python 3.13.5 on macOS. [requirements.txt](requirements.txt) pins NumPy 2.5.5, Matplotlib 3.11.2 and pandas 3.1.1. The main comparison uses NumPy and Matplotlib. Earlier data analysis scripts also use pandas.

From the repository root on macOS or Linux, using Python 3.13, run

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python run_experiments.py
```

The script prints six final mean pseudo-regrets, saves `figures/bandit_comparison.png` in the repository and opens the figure. On a machine without a display, run `MPLBACKEND=Agg python run_experiments.py` to save the figure. A warning about the interactive window may appear.

To check the modular implementation against the saved baseline, run

```bash
python -m unittest -v test_regression
```

The tests check final pseudo-regret and optimal-arm selection rates for all 120 configurations of environment, policy and seed. They also check curve length, monotonicity, aggregation and horizons of 0–3 rounds.

To regenerate the per-seed table separately, run `python -m archive.day26` from the repository root. It writes a CSV and plot under `archive/generated/`. The regression tests read the committed [baseline](day26_per_seed.csv) at the root. Both commands leave that baseline intact.

## Experimental design

Each arm returns 1 with a fixed probability and 0 otherwise. A policy observes only the reward of the selected arm. The simulator uses the true probabilities to generate rewards and evaluate decisions.

| Environment | Arm A | Arm B | Arm C | Best minus second best |
|---|---:|---:|---:|---:|
| Easy | 0.20 | 0.50 | 0.80 | 0.30 |
| Hard | 0.70 | 0.75 | 0.80 | 0.05 |

Each policy starts from a fresh state for each seed from 0 through 19. The horizon includes initialization. The two environments, three policies and 20 seeds yield 120 runs. Curves average cumulative pseudo-regret across seeds at each round.

Each run uses one NumPy random generator for decisions and rewards. Policies consume random numbers in different orders, so matching seed labels do not guarantee identical reward sequences.

### Policies

- **ε-greedy** pulls each arm once, then explores uniformly among all arms with probability 0.1. Otherwise it chooses an arm with the highest empirical mean, breaking ties randomly.
- **UCB1** pulls each arm once, then chooses the largest empirical mean plus $\sqrt{2\ln(t)/N_i}$, where $N_i$ counts prior pulls of arm $i$ at round $t$.
- **Thompson sampling** starts with independent Beta(1, 1) priors. Each round it samples one success probability per arm, selects the largest draw and updates only the chosen arm. A success increments the first shape parameter and a failure increments the second.

### Why the metrics can disagree

Let $p_i$ denote arm $i$'s success probability and $p^*=\max_i p_i$. The gap is $\Delta_i=p^*-p_i$. If $A_t$ is the arm chosen at round $t$ and $N_i(T)$ counts its pulls through round $T$, cumulative pseudo-regret is

$$
R_T = \sum_{t=1}^{T}(p^*-p_{A_t}) = \sum_i N_i(T)\Delta_i.
$$

Arm C is uniquely optimal in both environments. Its selection rate is $N_C(T)/T$. Equivalently, it is the fraction of rounds with zero increase in pseudo-regret. A policy can deliberately explore even when its current best estimate is correct.

For example, one pull of B costs 0.30 in Easy and 0.05 in Hard. The average number of suboptimal pulls for ε-greedy rose from 80.2 to 315.6, yet its total loss fell. For Thompson sampling, that count rose from 18.35 to 282.7, and the lower cost per pull did not offset the increase.

## Repository guide

| File | Responsibility |
|---|---|
| [run_experiments.py](run_experiments.py) | Set environments, horizon and seeds, then run the comparison |
| [experiment.py](experiment.py) | Register policies, fix ε and average curves across seeds |
| [environment.py](environment.py) | Simulate one Bernoulli reward |
| [epsilon_greedy.py](epsilon_greedy.py) | Implement ε-greedy and the incremental mean update shared with UCB1 |
| [ucb1.py](ucb1.py) | Compute upper confidence scores and select arms |
| [thompson_sampling.py](thompson_sampling.py) | Sample from and update Beta posteriors |
| [metrics.py](metrics.py) | Compute cumulative pseudo-regret from actions and arm probabilities |
| [plotting.py](plotting.py) | Plot mean curves on a shared vertical scale |
| [test_regression.py](test_regression.py) | Compare the modular code with saved results and check short horizons |

Each registered wrapper accepts `(probabilities, T, seed)` and returns a length-`T` cumulative pseudo-regret curve. For a single policy, run this example from the repository root in Python.

```python
from experiment import algorithms, run_experiment

curve = run_experiment(algorithms["UCB1"], [0.2, 0.5, 0.8], 1000, range(20))
print(round(curve[-1], 3))  # 37.605
```

[Week 4 review](notes/week4_summary.md) collects the main results and hypotheses. The [archive](archive/README.md) contains earlier scripts, tables and figures. Run archived scripts as modules, for example `python -m archive.day13`.

See the [ε-greedy comparison](notes/day13.md), [UCB1 checks](notes/day19.md), [Beta–Bernoulli notes](notes/day22.md) and [first three-policy comparison](notes/day25.md).

## Limitations and next steps

Only two stationary environments, one horizon and one fixed ε were evaluated here. Changing the success probabilities also changes the Bernoulli reward variances, so the comparison cannot isolate a causal effect of the gap alone. The plotted means hide variation across runs.

Next steps are to compare more horizons and reward configurations, quantify uncertainty across seeds and examine when UCB1 overtakes fixed ε-greedy, if it does within the tested horizons.
