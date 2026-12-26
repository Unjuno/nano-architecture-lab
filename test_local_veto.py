import unittest

import numpy as np

from gate_rank import scores as previous
from local_veto import MIN_COUNT, context, fit, policies, proposals, scores


class VetoTest(unittest.TestCase):
    def setUp(self):
        self.levels = np.array([.76, .92, 1.15, 1.46])
        rng = np.random.default_rng(48900)
        self.x = rng.random((5, 24, 8, 28, 4))
        self.x[..., 0] = rng.integers(4, size=self.x.shape[:-1])

    def test_context_and_table_fallback(self):
        c = np.array([0, 2, 3, 1])
        idx = context(c)
        np.testing.assert_array_equal(idx, [102, 13, 66, 84])
        center = np.tile([11., -1., 8.], (4, 1))
        local = np.zeros((125, 3))
        local[idx[0]] = [MIN_COUNT-1, 1., 1.]
        local[idx[1]] = [MIN_COUNT, 1., MIN_COUNT-1]
        local[idx[2]] = [MIN_COUNT, -1., MIN_COUNT/2]
        rules = policies(c, (center, local))
        np.testing.assert_array_equal(rules['local'], [1, 0, 1, 1])
        np.testing.assert_array_equal(rules['majority'], [1, 1, 0, 1])

    def test_training_excludes_alternating_conditions(self):
        tables = fit(self.x, self.levels)
        self.x[:, 12:] = 0.
        for original, new in zip(tables, fit(self.x, self.levels)):
            np.testing.assert_array_equal(original, new)
        np.testing.assert_allclose(tables[0].sum(0), tables[1].sum(0))

    def test_budget_and_controls(self):
        self.assertFalse(proposals(np.zeros(28)).any())
        self.assertEqual(proposals(np.ones(28)).sum(), 4)
        y = scores(self.x, self.levels, fit(self.x, self.levels))
        ref = previous(self.x, self.levels, .98)['combined']
        np.testing.assert_allclose(y['all'][..., :2], ref[..., :2], atol=1e-14)
        np.testing.assert_array_equal(y['all'][..., 3], 0.)
        for row in y.values():
            self.assertTrue((row[..., 7] <= row[..., 6]).all())
            np.testing.assert_allclose(row[..., 1], row[..., 10]+row[..., 11], atol=1e-14)

    def test_acceptance_does_not_use_scoring_terms(self):
        tables = fit(self.x, self.levels)
        a = scores(self.x, self.levels, tables)
        self.x[..., 1:] = 0.
        b = scores(self.x, self.levels, tables)
        for name in a:
            np.testing.assert_array_equal(a[name][..., 6:8], b[name][..., 6:8])

    def test_pooled_only_expands_training(self):
        small = fit(self.x, self.levels)
        large = fit(self.x, self.levels, pooled=True)
        self.assertTrue(np.all(large[1][:, 0] >= small[1][:, 0]))
        self.assertGreater(large[0][:, 0].sum(), small[0][:, 0].sum())
        a = scores(self.x, self.levels, small)
        b = scores(self.x, self.levels, large)
        np.testing.assert_array_equal(a['all'][..., :4], b['all'][..., :4])
