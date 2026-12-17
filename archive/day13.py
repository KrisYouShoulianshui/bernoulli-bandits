from . import output_path
import numpy as np
import matplotlib.pyplot as plt
from .day11 import run_once

probabilities = [0.2, 0.5, 0.8]
T = 1000

mean_curves = {}
for epsilon in [0.01, 0.1, 0.3]:
    curves = []
    for seed in range(20):
        curves.append(run_once(probabilities, epsilon, T, seed))
    mean_curve = np.mean(curves, axis=0)
    mean_curves[epsilon] = mean_curve
    print(epsilon, np.shape(curves), mean_curve[-1])

rounds = np.arange(1, T + 1)
for epsilon, curve, in mean_curves.items():
    plt.plot(rounds, curve, label = f"ε={epsilon}")
plt.xlabel("rounds")
plt.ylabel("Mean cumulative pseudo-regret")
plt.legend()
plt.tight_layout()
plt.savefig(output_path("day13_mean_regret.png"), dpi=150)
plt.show()
