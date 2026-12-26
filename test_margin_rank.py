import itertools
import unittest

import numpy as np

from consensus_veto import scores as reference
from margin_rank import RHOS, calibrate, lowest, predict, scores, selectors
from position_veto import decisions


class MarginTest(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(50100)
        self.levels = np.array([.76, .92, 1.15, 1.46])
        self.x = rng.random((5, 24, 8, 28, 4))
        self.x[..., 0] = rng.integers(4, size=self.x.shape[:-1])
        self.other = self.x.copy()
        self.other[..., 1:] = rng.random(self.x[..., 1:].shape)
        self.training = {r: calibrate(x, self.levels)
                         for r, x in zip(RHOS, [self.x, self.other], strict=True)}

    def test_cutoff_by_enumeration(self):
        costs = np.tile([1., 2., 2., -8., 2.], (5, 1))
        pool = costs > 0
        weights = lowest(costs, pool, np.arange(5))
        for k, row in enumerate(weights):
            draws = np.array([np.isin(np.arange(5), ids)
                              for ids in itertools.combinations(np.flatnonzero(pool[0]), k)])
            loss = draws @ costs[0]
            np.testing.assert_allclose(row, draws[loss == loss.min()].mean(0))
        with self.assertRaises(ValueError):
            lowest(costs, pool, np.arange(5)+1)

    def test_fallback_matches_acceptance(self):
        code = self.x[..., 0].astype(int)
        for tables in self.training.values():
            for position, flags in enumerate(decisions(code, tables)):
                np.testing.assert_array_equal(predict(code, tables, position) < 0, flags)

    def test_ranking_and_budget(self):
        code = self.x[..., 0].astype(int)
        mean, rules = selectors(code, code != 0, self.training)
        for w in rules.values():
            np.testing.assert_allclose(w.sum(-1), rules['consensus'].sum(-1))
            self.assertTrue(((w >= 0) & (w <= (code != 0))).all())
        costs = [(mean*rules[key]).sum(-1) for key in ('mean', 'random', 'reverse')]
        self.assertTrue((np.diff(costs, axis=0) >= -1e-14).all())

    def test_consensus_and_outcome_independence(self):
        y = scores(self.x, self.levels, self.training)
        z = scores(self.other, self.levels, self.training)
        ref = reference(self.x, self.levels, self.training)['both']
        np.testing.assert_allclose(y['consensus'][..., [4, 6]], ref[..., [2, 5]], atol=1e-14)
        for key in y:
            np.testing.assert_array_equal(y[key][..., :4], z[key][..., :4])
            np.testing.assert_array_equal(y[key][..., 9], z[key][..., 9])

    def test_paired_loss_and_oracle_bound(self):
        a, b = [scores(x, self.levels, self.training) for x in (self.x, self.other)]
        paired = scores((self.x+self.other)/2, self.levels, self.training, oracle=True)
        for key in a:
            np.testing.assert_allclose(paired[key], (a[key]+b[key])/2, atol=1e-14)
            self.assertTrue((paired['oracle'][..., 4] <= paired[key][..., 4]+1e-14).all())
