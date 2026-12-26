import itertools
import unittest

import numpy as np

from rank_intervention import changes, scores, weights
from tail_intervention import scores as previous


class RankTest(unittest.TestCase):
    def test_cutoff_ties_by_enumeration(self):
        gain = np.array([0., -.3, .1, .1, -.1, .2, -.1])
        delta = np.array([0., 1., -4., 2., 8., 3., 5.])
        w = weights(gain)
        tied = list(itertools.combinations([2, 3, 4, 6], 2))
        loss = [delta[[1, 5, i, j]].sum() for i, j in tied]
        self.assertAlmostEqual(w['rank'] @ delta, np.mean(loss))
        self.assertAlmostEqual(w['older'] @ delta, loss[0])
        self.assertAlmostEqual(w['newer'] @ delta, loss[-1])
        active = list(itertools.combinations(range(1, 7), 4))
        self.assertAlmostEqual(w['active'] @ delta, delta[np.array(active)].sum(-1).mean())

    def test_sparse_and_empty(self):
        gain = np.array([[0., 1., 0., -1., 0.], [0.]*5])
        w = weights(gain)
        for name in ('older', 'newer', 'rank'):
            np.testing.assert_allclose(w[name].sum(-1), 4.)
            np.testing.assert_allclose(w[name]*gain, gain)
        np.testing.assert_array_equal(w['active'], gain != 0)
        with self.assertRaises(ValueError):
            weights(gain, 6)

    def test_only_codes_affect_selection(self):
        rng = np.random.default_rng(48300)
        levels = np.array([.76, .92, 1.15, 1.46])
        x = rng.random((5, 24, 8, 28, 4))
        x[..., 0] = rng.integers(4, size=x.shape[:-1])
        y = scores(x, levels)
        ref = previous(x, levels)
        for name in ('tail', 'random'):
            np.testing.assert_allclose(y[name][..., :2], ref[name][..., :2], atol=1e-14)
        np.testing.assert_allclose(y['rank'][..., 6], y['active'][..., 6])
        self.assertTrue((y['rank'][..., 7] >= y['active'][..., 7]-1e-14).all())
        gain = changes(x, levels)[2]
        x[..., 1:] = np.nan
        np.testing.assert_array_equal(changes(x, levels)[2], gain)

    def test_older_and_newer_swap_under_reversal(self):
        gain = np.array([-.1, 0., .1, .1, .1+1e-16, .1, .1])
        a, b = weights(gain), weights(gain[::-1])
        np.testing.assert_array_equal(a['older'], b['newer'][::-1])
        np.testing.assert_array_equal(a['rank'], b['rank'][::-1])

    def test_signed_changes_reconstruct_joint_contrast(self):
        rng = np.random.default_rng(48301)
        levels = np.array([.76, .92, 1.15, 1.46])
        x = rng.random((5, 24, 8, 28, 4))
        x[..., 0] = rng.integers(4, size=x.shape[:-1])
        full = scores(x, levels)
        parts = scores(x, levels, split=True)
        for name in ('rank', 'active'):
            up, down = parts[name+'_up'], parts[name+'_down']
            np.testing.assert_allclose((up+down)[..., 0], full[name][..., 6])
            np.testing.assert_allclose((up-down)[..., 1], full[name][..., 7])
            np.testing.assert_allclose((up+down)[..., 2], full[name][..., 1], atol=1e-14)
