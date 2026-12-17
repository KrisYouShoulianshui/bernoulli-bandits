import unittest
import numpy as np
from experiment import algorithms
from study import replicate, E, TIMES, U


class StudyChecks(unittest.TestCase):
    def test_prefix_and_endpoints(self):
        rows = replicate(1000)
        self.assertEqual(len(rows), 36)
        self.assertEqual(len({r[1:5] for r in rows}), 36)
        for _, g, policy, eps, t, regret, rate in rows:
            expected = TIMES if g == .3 and (policy == U or eps == .1) else (1000,)
            self.assertIn(t, expected)
            n = round(t * (1-rate))
            self.assertTrue(n-1e-6 <= regret/g <= 2*n+1e-6)
            if policy == E and eps != .1:
                continue
            p = [round(.8-2*g,2), round(.8-g,2), .8]
            curve = algorithms[policy](p,t,1000)
            self.assertAlmostEqual(regret,curve[-1],places=5)
            self.assertAlmostEqual(rate,np.mean(np.diff(curve,prepend=0)==0))
