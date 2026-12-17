from . import output_path
import matplotlib.pyplot as plt
import numpy as np

def pull_arm(p, rng):
    u = rng.random()
    if u < p:
        return 1
    else:
        return 0
rng = np.random.default_rng(42)
probabilities = [0.2, 0.5, 0.8]
trails = np.arange(1, 1001)
for p in probabilities:
    rewards = []
    for trail in trails:
        rewards.append(pull_arm(p, rng))
    cumulative_mean = np.cumsum(rewards) / trails
    print(p, len(rewards), cumulative_mean[-1], np.mean(rewards))
    plt.plot(trails, cumulative_mean, label = f"p = {p}")

plt.xlabel("Trails")
plt.ylabel("Cumulative mean")
plt.title("Rewards and cumulative mean")
plt.legend()
plt.show()

mean = [0.218, 0.505, 0.804]
standard_errors = np.sqrt(
    np.array(probabilities) * (1 - np.array(probabilities)) / 1000
)

plt.figure()
plt.errorbar(
    probabilities,
    mean,
    yerr = standard_errors,
    fmt = "o",
    capsize = 4,
    label = "Sample mean ±1 theoretical SE"
)
plt.plot(
    probabilities,
    probabilities,
    linestyle = "--",
    color = "gray",
    label = "Theoretical mean"
)
plt.xlabel("Theoretical reward probability")
plt.ylabel("Sample mean reward")
plt.legend()
plt.title("Three arms: mean ±1 theoretical SE")
plt.tight_layout()
plt.savefig(output_path("day4_errorbars.png"))
plt.show()
