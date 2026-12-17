"""Check the modular experiment against the committed Day 26 observations."""
import csv
import unittest
from pathlib import Path

import numpy as np

from experiment import algorithms, run_experiment


class BanditRegressionTests(unittest.TestCase):
    def test_day26_results(self):
        environments = {"Easy": [0.2, 0.5, 0.8], "Hard": [0.7, 0.75, 0.8]}
        with Path(__file__).with_name("day26_per_seed.csv").open() as source:
            reference = {
                (row["environment"], row["algorithm"], int(row["seed"])): row
                for row in csv.DictReader(source)
            }
        self.assertEqual(len(reference), 120)
        for env, probabilities in environments.items():
            for name, algorithm in algorithms.items():
                curves = []
                for seed in range(20):
                    with self.subTest(environment=env, algorithm=name, seed=seed):
                        row = reference[env, name, seed]
                        curve = np.asarray(algorithm(probabilities, 1000, seed))
                        self.assertEqual(curve.shape, (1000,))
                        increments = np.diff(curve, prepend=0.0)
                        self.assertTrue(np.all(increments >= 0))
                        self.assertAlmostEqual(curve[-1], float(row["final_regret"]))
                        self.assertAlmostEqual(
                            np.mean(increments == 0), float(row["optimal_rate"])
                        )
                        curves.append(curve)
                np.testing.assert_array_equal(
                    run_experiment(algorithm, probabilities, 1000, range(20)),
                    np.mean(curves, axis=0),
                )

    def test_short_horizon(self):
        for name, algorithm in algorithms.items():
            for horizon in range(4):
                with self.subTest(algorithm=name, horizon=horizon):
                    self.assertEqual(len(algorithm([0.2, 0.5, 0.8], horizon, 42)), horizon)
