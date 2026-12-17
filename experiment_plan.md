# Finite-horizon comparison | analysis plan

Locked before new simulations. Starting point 3af994d, notes/week4_summary.md.
Day 26 seeds 0–19 informed the questions (Easy difference +2.715 at 1,000).
Keep these as pilot data only. Week 5's classroom confidence intervals are examples.
The new sample supersedes the tentative 20-seed budget without changing the predictions.

## Design

All arms return independent Bernoulli rewards conditional on selection, with stationary
means (0.8 − 2Δ, 0.8 − Δ, 0.8), rounded to two decimals. Same arm order throughout.
Retain the original implementations. Greedy and UCB1 pull each arm once, then break
exact ties uniformly. Greedy explores uniformly with ε=.10 unless varied. UCB1 adds
sqrt(2 log(t)/N). Thompson sampling (TS) uses independent Beta(1,1) priors from round 1.

* Horizon × policy. At Δ=.30 run greedy and UCB1 to 50,000. Read prefixes
  100, 500, 1000, 5000, 10000, 50000. H1 predicts positive expected UCB1 minus
  greedy regret at 1000 and negative at one or more of the last three points.
  First two points descriptive. No exact crossing time claim.
* Gap × policy. Fix T=1000, compare all three at Δ=.30,.20,.10,.05,.02,.01.
  H2 predicts greedy < TS < UCB1 in expected regret at BOTH .02 and .01.
  Changing Δ also changes reward variances. No causal isolation of gap.
* Exploratory sensitivity. Fix T=1000 and stratify by Δ=.30 and .02.
  Vary only greedy ε across .01,.05,.10,.20,.30 within each setting.
  No post hoc tuning of either hypothesis. Reuse identical cells across designs.

400 independent simulation indices (1000 through 1399) per cell, fixed in advance.
Use each integer as default_rng seed for every policy and setting. Pair by index,
without assuming common reward paths. Checkpoints are correlated within runs.
Per index 100000 + 16000 + 8000 = 124000 pulls, total 49,600,000.
Pilot paired SD ~10.75 implies nominal SE ~0.54 at 1000 if representative.
Precision may differ substantially elsewhere. No optional stopping.

## Estimation and decisions

Save policy, gap, ε where applicable, seed, T, R=sum(best mean − chosen mean)
and full-prefix optimal fraction (zero increments / T). Report means, sample SD,
SE = SD / sqrt(400) and pointwise 95% normal intervals across indices.
Rank by mean cumulative pseudo-regret only. Rates are secondary.

For all eight planned contrasts (four H1 differences, plus greedy − TS and
TS − UCB1 at each small gap), compute within-index differences first. Use
two-sided normal intervals with Bonferroni critical value Φ⁻¹(1−.05/16)
for approximate simultaneous 95% coverage. Dependence across contrasts is allowed.
H1 supported if the early lower bound is positive and any later upper bound
negative. Contradicted if early upper bound is negative or all three later
lower bounds positive. H2 supported if all four upper bounds are negative,
contradicted if any lower bound is positive. Otherwise report inconclusive.
Separately describe sample signs. Wide intervals or ties do not prove equality.
Plot horizon means and differences, gap means and optimal rates, and sensitivity
by setting. Preserve per-seed rows, summaries and contrasts as CSV.
