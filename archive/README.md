# Earlier experiments

For the current comparison, follow the [project README](../README.md). To reproduce an earlier exercise, run the module from the repository root so Python resolves both the archive and the current policy modules.

| Module command | Purpose |
|---|---|
| `python -m archive.day05` | Summarize early simulation trials |
| `python -m archive.day13` | Compare exploration probabilities |
| `python -m archive.day19_tests` | Check UCB1 in two environments |
| `python -m archive.day25` | Compare three policies in the Easy environment |
| `python -m archive.day26` | Export per-seed results and plot both environments |

The early scripts include sampling exercises and the original reward, ε-greedy and metric implementations. Days 19, 25 and 26 use the root UCB1 module. Days 25 and 26 also use the root Thompson sampling module.

Original tables live in [data](data/) and earlier plots in [figures](figures/). The [two-environment figure](../figures/bandit_comparison.png) and [regression baseline](../day26_per_seed.csv) have one canonical copy each. Archived scripts write new files to `archive/generated/`, ignored by Git. Copy those files elsewhere before rerunning if you need to keep multiple versions.
