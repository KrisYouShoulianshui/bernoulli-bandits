from . import output_path
import csv
import numpy as np
import matplotlib.pyplot as plt
from .day25 import algorithms
environments = {
    "Easy" : [0.2, 0.5, 0.8],
    "Hard" : [0.7, 0.75, 0.8]
}
T = 1000
seeds = range(20)
results = {}
rows = []
for env_name, probabilities in environments.items():
    results[env_name] = {}
    for name, algorithm in algorithms.items():
        curves = []
        for seed in seeds:
            cumulative_regret = algorithm(probabilities, T, seed)
            curves.append(cumulative_regret)
        curves = np.array(curves)
        results[env_name][name] = np.mean(curves, axis=0)
        # A zero increment means that an optimal arm was selected.
        increments = np.diff(curves, axis=1, prepend=0.0)
        rates = np.mean(increments == 0, axis=1)
        for seed, curve, rate in zip(seeds, curves, rates):
            rows.append([env_name, name, seed, T, round(curve[-1], 10), rate])
        print(env_name, name, results[env_name][name][-1], rates.mean())

with open(output_path("day26_per_seed.csv"), "w", newline="", encoding="utf-8") as file:
    writer = csv.writer(file, lineterminator="\n")
    writer.writerow(["environment", "algorithm", "seed", "T", "final_regret", "optimal_rate"])
    writer.writerows(rows)

x = np.arange(1, T + 1)
fig, axes = plt.subplots(1, 2, figsize=(12, 5), sharey = True)
for i, (env_name, curves) in enumerate(results.items()):
    ax = axes[i]
    for name, curve in curves.items():
        ax.plot(x, curve, label=name, linewidth=2)
    ax.set_title(f"{env_name} Environment")
    ax.set_xlabel("Rounds")
    ax.grid(alpha=0.3)
    ax.legend()

axes[0].set_ylabel("Mean Cumulative Pseudo-Regret")

fig.suptitle("Bandit Algorithms under Different Arm Gaps")

plt.tight_layout()
plt.savefig(output_path("day26_gap_comparison.png"), dpi=300)
plt.show()
