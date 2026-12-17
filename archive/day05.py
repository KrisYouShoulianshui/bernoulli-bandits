from . import output_path
import pandas as pd
import numpy as np
def pull_arm(p, rng):
    u = rng.random()
    if u < p:
        return 1
    else:
        return 0
probabilities = [0.2, 0.5, 0.8]
seeds = [42, 43, 44, 45, 46]
records = []
for seed in seeds:
    rng = np.random.default_rng(seed)
    for arm, p in enumerate(probabilities):
        for trial in range(1, 1001):
            reward  = pull_arm(p, rng)
            records.append({
                "arm": arm,
                "seed": seed,
                "trial": trial,
                "reward": reward
            })
    df = pd.DataFrame(records)
print(df.shape)
print(df.head())
print(df["seed"].unique())
per_seed = (
    df.groupby(["arm", "seed"])["reward"]
    .mean()
    .reset_index(name = "mean_reward")
)
print(per_seed.head())
summary = per_seed.groupby("arm")["mean_reward"].agg(["mean", "std"])
print(summary)
df.to_csv(output_path("day05_trials.csv"), index=False)
per_seed.to_csv(output_path("day05_per_seed.csv"), index=False)
summary.reset_index().to_csv(output_path("day05_summary.csv"), index=False)
saved_summary = pd.read_csv(output_path("day05_summary.csv"))
print(saved_summary)
