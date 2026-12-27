import unittest

import numpy as np

import equal_rows
import equal_seeds as model


class EqualSeedsTest(unittest.TestCase):
    def test_group_specific_missingness(self):
        rows = np.zeros((4, 2, 5))
        rows[..., 1] = [[1, 0], [3, 1], [0, 2], [0, 0]]
        rows[..., 4] = [[1, 0], [9, 2], [0, 2], [0, 0]]
        data = model.seed_terms(rows)
        np.testing.assert_equal(data[..., 1], rows[..., 1] > 0)
        values = model.estimates(data.sum(0))
        np.testing.assert_allclose(values[:3], [2, 1.5, .5])
        np.testing.assert_allclose(values[3:6], [2.5, 4/3, 2.5-4/3])
        self.assertAlmostEqual(values[6], .5-(2.5-4/3))

    def test_paired_draws(self):
        rows = np.zeros((2, 2, 5))
        rows[..., 1] = [[1, 2], [3, 1]]
        rows[..., 4] = [[2, 2], [12, 3]]
        ci = model.bootstrap(model.seed_terms(rows), 400, statistic=model.estimates)
        np.testing.assert_allclose(ci[:, 2], 1.)
        with self.assertRaisesRegex(ValueError, 'empty'):
            model.estimates(np.zeros((2, 4)))

    def test_sample(self):
        self.assertGreater(min(model.TEST), max(equal_rows.TEST))
        self.assertEqual(len(model.TEST), 4096)
        with self.assertRaisesRegex(ValueError, 'incomplete'):
            model.experiment(None, [], 5., high=9., policy=None, thresholds=None)
