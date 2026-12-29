"""Tests of temporal weighting, separate truncation and single-step regret."""
import unittest

import numpy as np

from dated_rank import MODES, compress, metrics, trial
from dated_sketch import DatedSketch, amplify, regret_bound
from examples.dated_keys import run
from guarded_write import optimal
from key_history import KeyHistory
from key_sketch import KeySketch
from prefix_weight import trial as previous
from tools import verify_dated_rank as reference


class DatedRankTest(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(242)
        x = rng.normal(size=(12, 18, 6))
        self.keys = x/np.linalg.norm(x, axis=2, keepdims=True)

    def test_multiplicity_and_repetition_need_not_agree(self):
        scaled, copies, joint, fixed = run()
        self.assertGreater(np.linalg.norm(scaled-copies), .001)
        np.testing.assert_allclose(joint, fixed, atol=1.e-13, rtol=0.)

    def test_different_matrices_with_identical_final_weights(self):
        x = self.keys
        prefix = compress(x[:, :10], 2)
        earlier = DatedSketch.start(prefix, 2)
        anchor, key = x[:, 10], x[:, -1]
        plain = prefix.direction(key, anchor)
        for share in (0., .6, 1.):
            np.testing.assert_allclose(earlier.direction(key, anchor, share=share), plain, atol=1.e-12)
        shared = amplify(compress(x[:, :10], 4), 3)
        split = earlier
        for k in x[:, 11:-1].transpose(1, 0, 2):
            split = split.append(k)
            shared = shared.append(k)
        self.assertEqual(earlier.later.count, 0)
        total = split.combined(copies=3)
        matched = split.combined(share=30/36)
        self.assertEqual(total.count, 36)
        for method in (total, matched):
            self.assertEqual(method.factor.shape, (12, 6, 4))
        z = total.direction(key, anchor)
        np.testing.assert_allclose(z, matched.direction(key, anchor), atol=1.e-12)
        self.assertGreater(np.linalg.norm(z-shared.direction(key, anchor)), .05)
        np.testing.assert_allclose(split.direction(key, anchor, share=1.), plain, atol=1.e-12)
        np.testing.assert_allclose(split.direction(key, anchor, share=0.),
                                   split.later.direction(key, anchor), atol=1.e-12)

    def test_bound_for_both_updates_and_no_truncation(self):
        x = self.keys
        history = KeyHistory.collect(np.repeat(x[:, :10], 3, axis=1))
        anchor, key = x[:, 10], x[:, -1]
        for k in x[:, 11:-1].transpose(1, 0, 2):
            history = history.append(k)
        full = history.cost()
        solution = optimal(key, anchor, full)

        def loss(z):
            return ((1.-np.sum(z*key, 1))**2+np.sum(z*(full @ z[..., None])[..., 0], 1))

        for r in (1, 3, 6):
            for divide in (False, True):
                q = compress(x[:, :10], r)
                s = DatedSketch.start(q, r) if divide else amplify(q, 3)
                for k in x[:, 11:-1].transpose(1, 0, 2):
                    s = s.append(k)
                approx = s.combined(copies=3) if divide else s
                cost = np.eye(6)/24.+.75*(approx.factor @ approx.factor.swapaxes(1, 2))/36
                self.assertTrue((np.linalg.eigvalsh(full-cost) > -1.e-12).all())
                z = approx.direction(key, anchor)
                np.testing.assert_allclose(z, optimal(key, anchor, cost), atol=1.e-12, rtol=0.)
                gap = loss(z)-loss(solution)
                self.assertTrue((gap >= -1.e-12).all())
                upper = regret_bound(key, z, approx)
                self.assertTrue((gap <= upper+1.e-12).all())
                if r == 6:
                    np.testing.assert_allclose(z, solution, rtol=0., atol=1.e-12)
                    self.assertLess(upper.max(), 1.e-20)

    def test_validation(self):
        empty = KeySketch.empty(12, 6, 2)
        with self.assertRaises(ValueError):
            DatedSketch.start(empty, 2)
        prefix = empty.append(self.keys[:, 0])
        for weight in (0, -2, 2.5, True, np.bool_(False)):
            with self.assertRaises(ValueError):
                amplify(prefix, weight)
        split = DatedSketch.start(prefix, 1)
        for share in (-.5, 1.1, np.nan, [.5]):
            with self.assertRaises(ValueError):
                split.combined(share=share)
        with self.assertRaises(ValueError):
            split.combined(copies=2, share=.5)

    def test_independent_recurrence_and_published_uncompressed_methods(self):
        seeds = range(858, 860)
        x = trial(seeds)
        y = reference.trial(seeds)
        np.testing.assert_allclose(x, y, rtol=0., atol=1.e-8)
        np.testing.assert_allclose(x[:, :, :3], previous(seeds)[:, :, -1, :3, :5],
                                   rtol=0., atol=1.e-11)
        self.assertEqual(len(MODES), 11)
        for table, check, size in zip(metrics(x), reference.summaries(y), (136, 220), strict=True):
            self.assertEqual(list(table), list(check))
            self.assertEqual(len(table), size)
            np.testing.assert_allclose(list(table.values()), list(check.values()), rtol=0., atol=1.e-8)
        with self.assertRaises(ValueError):
            metrics(x[..., :3])
