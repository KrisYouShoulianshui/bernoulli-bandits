import numpy as np
import matplotlib.pyplot as plt


def plot_comparison(results, T, filename):
    x = np.arange(1, T + 1)

    fig, axes = plt.subplots(
        1, len(results),
        figsize=(6 * len(results), 5),
        sharey=True,
        squeeze=False
    )

    for i, (env_name, curves) in enumerate(results.items()):
        ax = axes[0, i]

        for name, curve in curves.items():
            ax.plot(x, curve, label=name, linewidth=2)

        ax.set_title(f"{env_name} Environment")
        ax.set_xlabel("Rounds")
        ax.grid(alpha=0.3)
        ax.legend()

    axes[0, 0].set_ylabel("Mean Cumulative Pseudo-Regret")

    fig.suptitle("Bandit Algorithms under Different Arm Gaps")

    plt.tight_layout()
    plt.savefig(filename, dpi=300)
    plt.show()
