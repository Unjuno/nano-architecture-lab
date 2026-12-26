import itertools
import unittest

import numpy as np

from alternating_gate import contributions, masks
from conditional_gate import observations
from gate_reach import metrics, summarize, trace, trial
from parity_shift import alignments, evaluate
from parity_threshold import record


class ReachTest(unittest.TestCase):
    levels = np.array([.76, .92, 1.15, 1.46])

    def test_real_gate_matches_previous_scoring(self):
        scales = [1., .76, .93, 1.46]
        x = trial(47500, scales, .98)
        ref = observations(47500, scales)[2]
        np.testing.assert_array_equal(ref, x[..., :3])
        self.assertTrue((x[..., 3] >= 0).all())

    def test_permutation_expectation_includes_zeros(self):
        x = np.zeros((5, 4))
        x[:, 0] = [0, 1, 0, 3, 3]
        x[:, 1] = np.arange(5)
        x[:, 3] = [1, 3, 5, 7, 9]
        # Use six blocks for the detector, leaving the last block unchanged.
        x = np.vstack([x, x[-1]])
        _, _, y = trace(x, self.levels)
        m = self.levels[x[:, 0].astype(int)]
        eligible, turn, _ = masks(x[:, 0])
        d = sum(contributions(m, eligible))-sum(contributions(m, turn))
        draws = np.array(list(itertools.permutations(d)))
        self.assertAlmostEqual(y[6], ((draws**2) @ x[:, 3]).mean())
        self.assertAlmostEqual(y[8], ((draws**2) @ x[:, 1]).mean())
        self.assertAlmostEqual(y[5], (d*d) @ x[:, 3])

    def test_signed_total_reconstructs_shift_contrast(self):
        rng = np.random.default_rng(47501)
        x = rng.random((6, 24, 8, 28, 4))
        x[..., 0] = rng.integers(4, size=x.shape[:-1])
        old = record(x, self.levels)
        data = np.concatenate([old[..., 1:], alignments(x[..., 0])], axis=-1)
        ref = evaluate(data)['four_votes']
        removed, kept, y = trace(x.reshape(6, 12, 2, 8, 28, 4), self.levels)
        self.assertFalse((removed & kept).any())
        z = metrics(summarize(removed, y))
        np.testing.assert_allclose(z[..., 10], ref[..., 3], atol=1e-14)
        self.assertTrue((z[..., 8] >= z[..., 9]-1e-14).all())
        self.assertTrue((z[..., 9] >= abs(z[..., 10])-1e-14).all())

    def test_empty_subset(self):
        y = metrics(np.array([0.]*12+[16.]))
        self.assertEqual(y[0], 0.)
        self.assertEqual(y[10], 0.)
        self.assertTrue(np.isnan(y[6]))

    def test_age_partition_sums_to_full_intervention(self):
        rng = np.random.default_rng(47502)
        x = rng.random((500, 28, 4))
        x[..., 0] = rng.integers(4, size=x.shape[:-1])
        removed, _, totals = trace(x, self.levels)
        self.assertTrue(removed.any())
        ages = trace(x, self.levels, by_age=True)
        np.testing.assert_allclose(ages.sum(-2), removed[:, None]*totals[:, [2, 3, 5, 9, 11]],
                                   atol=1e-14)
