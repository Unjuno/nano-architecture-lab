import unittest

import numpy as np

import common_seeds
import seed_selection as model


class SelectionTest(unittest.TestCase):
    def test_partial_overlap(self):
        rows = np.zeros((5, 2, 5))
        rows[..., 1] = [[1, 0], [3, 1], [1, 2], [0, 2], [0, 0]]
        rows[..., 4] = [[7, 0], [9, 2], [2, 2], [0, 12], [0, 0]]
        data = model.selection_terms(rows)
        np.testing.assert_equal(data[[0, 3, 4], :, 2:], 0)
        np.testing.assert_allclose(model.estimates(data.sum(0)),
                                   [4, 3, 1, 2.5, 1.5, 1, 1.5, 1.5, 0])
        repeated = model.estimates(data[[0, 0, 1, 2, 4]].sum(0))
        self.assertAlmostEqual(repeated[-1], 4.75-1.5-1)
        with self.assertRaisesRegex(ValueError, 'empty'):
            model.estimates(data[[0, 3]].sum(0))

    def test_identical_eligibility(self):
        rows = np.ones((3, 2, 5))
        rows[..., 4] = [[1, 3], [8, 1], [2, 4]]
        ci = model.bootstrap(model.selection_terms(rows), 400, statistic=model.estimates)
        np.testing.assert_equal(ci[:, 6:], 0)

    def test_sample(self):
        self.assertGreater(min(model.TEST), max(common_seeds.TEST))
        self.assertEqual(len(model.TEST), 4096)
        with self.assertRaisesRegex(ValueError, 'incomplete'):
            model.experiment(None, [], 5., high=9., policy=None, thresholds=None)
