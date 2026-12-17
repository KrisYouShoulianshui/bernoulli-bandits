from . import output_path
import numpy as np
import matplotlib.pyplot as plt
from .day11 import run_once
from .day12 import cumulative_pseudo_regret
from ucb1 import run_ucb1
from thompson_sampling import run_thompson_sampling

def epsilon_greedy_wrapper(probabilities, T, seed):
    return run_once(probabilities, 0.1, T, seed)

def ucb1_wrapper(probabilities, T, seed):
    actions, _, _, _ = run_ucb1(probabilities, T, seed)
    return cumulative_pseudo_regret(actions, probabilities)

def thompson_sampling(probabilities, T, seed):
    actions, _, _, _ = run_thompson_sampling(probabilities, T, seed)
    return cumulative_pseudo_regret(actions, probabilities)

algorithms = {
    "epsilon-greedy": epsilon_greedy_wrapper,
    'UCB1': ucb1_wrapper,
    "Thompson Sampling": thompson_sampling,
}

if __name__ == "__main__":
    probabilities = [0.2, 0.5, 0.8]
    T = 1000
    seeds = range(20)
    mean_curve = {}


    for name, algorithm in algorithms.items():
        curves = []
        for seed in seeds:
            cumulative_regret = algorithm(probabilities, T, seed)
            curves.append(cumulative_regret)
        curves = np.array(curves)
        mean_curve[name] = np.mean(curves, axis=0)
        print(name, mean_curve[name].shape, mean_curve[name][-1])

    x = np.arange(1, T + 1)
    for name, curve in mean_curve.items():
        plt.plot(x, curve, label=name)
    plt.xlabel("Rounds")
    plt.ylabel("Mean cumulative pseudo-regret")
    plt.title("Comparison of Three Bandit Algorithms")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(output_path("day25_comparison.png"), dpi=300)
    plt.show()
