import unittest
from unittest.mock import patch

import numpy as np

import distance_rank
import gradient_rank as model


class GradientRankTest(unittest.TestCase):
    def test_redraw_order_and_sign(self):
        record = None, (np.array([[-9., -5.], [-6., -8.]]),
                        np.array([[1., 0.], [1., 1.]]), np.array([[1., 2.]]), None)
        mask = np.array([[True, True], [True, False]])
        dest = np.zeros((2, 3), dtype=int)
        effects = (dest, np.ones(2, bool), np.array([1, 0]), mask,
                   [np.array([[1., 2.], [3., 0.]]), np.zeros((2, 2))])
        with patch('rank_budget.row_effects', return_value=effects):
            rows = list(model.observations([(1, record)], 2., 5., None, [1.], [42],
                        evaluate=model.policies, include_draw=True,
                        score_fn=lambda r, idx: model.scores(r, idx, scale=2.)))
        seed, strong, weak, gap, ranked, shuffle, optimal, regret, first, second = rows[0]
        self.assertEqual((seed, strong, weak), (42, 1, 2))
        # The third slope is -2, the first two tie at -5.
        # Gate widths are 2/3, 1/6, 1/6.
        self.assertAlmostEqual(ranked, (3*2/3+3*1/6)/3)
        self.assertAlmostEqual(gap, ranked-shuffle)
        self.assertAlmostEqual(first+second, gap)
        self.assertAlmostEqual(regret, ranked-optimal)

    def test_curvature_changes_order(self):
        record = None, (np.array([[-12., -8.]]), np.array([[2., 0.]]),
                        np.array([[1., 2.]]), None)
        indices = np.nonzero(np.ones((1, 2)))
        np.testing.assert_array_equal(model.scores(record, indices, scale=2.), [[1, 2], [4, 8]])

    def test_sample(self):
        self.assertGreater(min(model.TEST), max(distance_rank.TEST))
        self.assertEqual(len(model.TEST), 8192)
        with self.assertRaisesRegex(ValueError, '8192'):
            model.experiment(None, [], 5., high=9., policy=None, thresholds=None, pairs_out=None)
