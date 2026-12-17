# When does UCB1 overtake fixed ε-greedy?

A reproducible three-arm Bernoulli simulation. At means (0.2, 0.5, 0.8), fixed ε-greedy incurred less mean cumulative pseudo-regret at 1,000 rounds. UCB1 incurred less by 5,000 rounds. The exact crossing time is unknown.

[Four-page report](report/BanditStudy.pdf) · [Locked design](experiment_plan.md) · [Pilot](PILOT.md) · [Paired differences](results/contrasts.csv)

![Horizon means and paired differences](figures/horizon.png)

## Evidence

Each row below summarizes 400 paired runs. Negative values favor the first policy. The eight differences use approximate simultaneous 95% normal intervals with a Bonferroni adjustment. The 20 pilot seeds informed the hypotheses and are excluded.

| Comparison | Setting | Difference | Interval |
|---|---|---:|---:|
| UCB1 − ε-greedy | T=1,000 | +3.885 | [2.23, 5.54] |
| UCB1 − ε-greedy | T=5,000 | −92.153 | [−94.43, −89.87] |
| UCB1 − ε-greedy | T=10,000 | −232.196 | [−234.92, −229.47] |
| UCB1 − ε-greedy | T=50,000 | −1408.830 | [−1413.13, −1404.53] |
| ε-greedy − TS | Δ=.02 | +0.493 | [−1.27, 2.26] |
| TS − UCB1 | Δ=.02 | −4.295 | [−5.31, −3.28] |
| ε-greedy − TS | Δ=.01 | −0.184 | [−1.15, 0.78] |
| TS − UCB1 | Δ=.01 | −0.950 | [−1.51, −0.39] |

**H1 supported.** All three later intervals favor UCB1. **H2 inconclusive.** At T=1,000, Thompson sampling (TS) beat UCB1 at both small gaps. The predicted advantage of ε-greedy over TS remains unresolved. Smaller gaps make mistakes cheaper while also changing Bernoulli variances.

![Gap and best-arm selection](figures/gap.png)

**Exploratory sensitivity.** At Δ=.30, ε=.05 yielded the smallest sample mean among five settings. At ε=.01, median regret was 4.8 but 43/400 runs reached 150 or more (post hoc cutoff). At Δ=.02 the observed means for ε=.10 and .30 differed by only 0.118. Main comparisons retain ε=.10.

![Sensitivity to exploration probability](figures/sensitivity.png)

## Reproduce

Tested on macOS with Python 3.13.5, NumPy 2.5.5 and Matplotlib 3.11.2. Run from this directory in a working copy. The study uses four processes and replaces the study CSV. Analysis replaces the summary tables and study plots. To use the supplied data, omit the study command.

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest -v
python study.py
python analyze.py
```

Optional PDF build for the supplied snapshot uses ReportLab 4.4.10 and Matplotlib fonts. Run `python -m pip install reportlab==4.4.10` then `python build_report.py`. The narrative is specific to the saved results and must be reviewed if the design changes.

- [study.py](study.py) calls the existing policies. Within a seed, read T−1 from a cumulative curve. Zero increments count best-arm pulls because the best arm is unique.
- [runs.csv](results/runs.csv) contains 36 endpoints per seed, 14,400 rows across 400 seeds. Blank epsilon means inapplicable. Shared cells appear once. Identical seed labels do not force identical reward paths.
- [summary.csv](results/summary.csv) gives pointwise means, SDs, SEs and intervals. Rates are fractions. [analyze.py](analyze.py) aligns seeds before subtraction. Figure 1 uses simultaneous intervals on the right. Other error bars are pointwise.
- [Pilot documentation](PILOT.md) preserves the former two-setting workflow. The original run_experiments.py only runs that pilot.

## Provenance

This undergraduate learning project compares established policies. The initial project supplied the simulator, pilot and two predictions. AI assistance implemented and executed the extension, analyzed its outputs and drafted the report. The reference implementation and pilot remain unchanged. All observations are simulated.
