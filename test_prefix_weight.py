"""Causal weighting, common final directions, and reconstruction of the crossover."""
import unittest

import numpy as np

from examples.prefix_share import run
from guarded_write import optimal
from history_rank import trial as rank_trial
from key_history import KeyHistory
from prefix_history import FixedShare, repeated
from prefix_weight import MATCH, metrics, trial
from tools import verify_prefix_weight as reference


def unit(x):
    return x/np.linalg.norm(x, axis=-1, keepdims=True)


class PrefixWeightTest(unittest.TestCase):
    def test_exact_mass_and_endpoints(self):
        rng = np.random.default_rng(633)
        k = unit(rng.normal(size=(4, 192, 6)))
        prefix = KeyHistory.collect(k[:, :63])
        p = repeated(prefix, 6)
        fixed = FixedShare.start(prefix, MATCH)
        for i in range(128):
            if i in (0, 127):
                np.testing.assert_allclose(p.cost(), fixed.cost(), atol=1.e-14, rtol=0.)
            else:
                self.assertGreater(np.linalg.norm(p.cost()-fixed.cost()), 1.e-6)
            later = k[:, 64:64+i]
            expanded = np.concatenate([np.tile(k[:, :63], (1, 6, 1)), later], 1)
            np.testing.assert_allclose(p.cost(), KeyHistory.collect(expanded).cost(),
                                       atol=1.e-14, rtol=0.)
            if i:
                expected = MATCH*prefix.cost()+(1.-MATCH)*KeyHistory.collect(later).cost()
                np.testing.assert_allclose(fixed.cost(), expected, atol=1.e-14, rtol=0.)
            p, fixed = p.append(k[:, i+64]), fixed.append(k[:, i+64])
        self.assertEqual(p.count, 506)
        self.assertEqual(fixed.later.count, 128)
        self.assertEqual(fixed.earlier.count, 63)
        for bad in (-3, .5, 0, False):
            with self.assertRaises(ValueError):
                repeated(prefix, bad)
        for bad in (-.1, 1.2, np.nan):
            with self.assertRaises(ValueError):
                FixedShare.start(prefix, bad)
        with self.assertRaises(ValueError):
            fixed.append(k[:, 64, :-1])

    def test_same_rule_is_not_the_same_state(self):
        result = run()
        self.assertLess(result[0, 1], 1.e-12)
        self.assertLess(result[-1, 1], 1.e-12)
        self.assertGreater(result[-1, 2], 1.e-3)
        self.assertLess(np.max(result[:, 3]), 1.e-12)

    def test_stability_with_fixed_share_including_first_suffix_key(self):
        rng = np.random.default_rng(634)
        n, d = 6, 8
        m = unit(rng.normal(size=(n, d)))
        e = rng.normal(size=(n, d, 4))
        e -= m[..., None]*(m[:, None] @ e)
        prefix = KeyHistory.collect(unit(rng.normal(size=(n, 10, d))))

        def norm(cost, x):
            return np.sum(x*(cost @ x), (1, 2))

        for share in (0., MATCH, 1.):
            history, delta = FixedShare.start(prefix, share), e
            for i in range(36):
                k = m if i == 3 else unit(rng.normal(size=(n, d)))
                cost = history.cost()
                z = optimal(k, m, cost)
                after = delta-z[..., None]*(k[:, None] @ delta)
                history = history.append(k)
                self.assertTrue((norm(history.cost(), after) <= norm(cost, delta)+1.e-12).all())
                delta = .995*after
                self.assertTrue((np.linalg.norm(delta, axis=(1, 2)) <=
                                 5.*.995**(i+1)*np.linalg.norm(e, axis=(1, 2))).all())

    def test_unweighted_baseline_and_direct_reconstruction(self):
        seeds = range(635, 638)
        data, direct = trial(seeds), reference.trial(seeds)
        np.testing.assert_allclose(data, direct, atol=1.e-12, rtol=0.)
        # Experiment 234's T averages the same 63+127 unmarked old queries.
        known = rank_trial(seeds)[:, :, -1, 1]
        np.testing.assert_allclose(data[:, :, -1, 1, 3], known[..., 2], atol=1.e-12, rtol=0.)
        for x, y, size in zip(metrics(data), reference.summaries(direct), (120, 288), strict=True):
            self.assertEqual(len(x), size)
            self.assertEqual(list(x), list(y))
            np.testing.assert_allclose(list(x.values()), list(y.values()), atol=1.e-12, rtol=0.)
        with self.assertRaises(ValueError):
            metrics(data[:, :-1])
