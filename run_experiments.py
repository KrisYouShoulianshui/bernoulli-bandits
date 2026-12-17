from pathlib import Path

from experiment import algorithms, run_experiment
from plotting import plot_comparison

if __name__ == "__main__":
    environments = {
        "Easy": [0.2, 0.5, 0.8],
        "Hard": [0.7, 0.75, 0.8]
    }
    T = 1000
    seeds = range(20)
    results = {}

    for env_name, probabilities in environments.items():
        results[env_name] = {}
        for name, algorithm in algorithms.items():
            results[env_name][name] = run_experiment(algorithm, probabilities, T, seeds)
            print(env_name, name, results[env_name][name][-1])
    output = Path(__file__).resolve().parent / "figures" / "bandit_comparison.png"
    output.parent.mkdir(exist_ok=True)
    plot_comparison(results, T, output)
