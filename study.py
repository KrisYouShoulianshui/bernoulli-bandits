"""Run the locked design. Each process owns one independent replicate at a time."""
import csv
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
from experiment import algorithms
from epsilon_greedy import run_once

OUT = Path("results")
GAPS = (.30, .20, .10, .05, .02, .01)
EPS = (.01, .05, .10, .20, .30)
TIMES = (100, 500, 1000, 5000, 10000, 50000)
SEEDS = range(1000, 1400)
E, U, S = "epsilon-greedy", "UCB1", "Thompson Sampling"
FIELDS = "seed,gap,policy,epsilon,T,regret,optimal_rate".split(",")


def replicate(seed):
    rows = []
    for gap in GAPS:
        p = [round(.8 - i * gap, 2) for i in (2, 1, 0)]
        configs = [(U, ""), (S, "")]
        configs += [(E, e) for e in (EPS if gap in (.30, .02) else (.1,))]
        for policy, eps in configs:
            times = TIMES if gap == .30 and (policy == U or eps == .1) else (1000,)
            if policy == E:
                curve = run_once(p, eps, times[-1], seed)
            else:
                curve = algorithms[policy](p, times[-1], seed)
            inc = np.diff(curve, prepend=0.)
            pulls = np.rint(inc / gap).astype(int)
            assert np.allclose(inc, gap * pulls) and np.all((0 <= pulls) & (pulls <= 2))
            optimal = (pulls == 0).cumsum()
            for t in times:
                rows.append((seed, gap, policy, eps, t, round(curve[t-1], 6),
                             optimal[t-1] / t))
    return rows


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    temp = OUT / "runs.tmp"
    with ProcessPoolExecutor(max_workers=4) as pool, temp.open("w", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(FIELDS)
        for i, rows in enumerate(pool.map(replicate, SEEDS), 1):
            writer.writerows(rows)
            if i % 25 == 0:
                print(i, flush=True)
    temp.replace(OUT / "runs.csv")
