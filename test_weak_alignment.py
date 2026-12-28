"""Check that rotation, limiting laws and the alternative calculation agree."""
from importlib.util import find_spec
import unittest

import numpy as np

from aligned_cosine import adjusted
from empirical_read import empirical_read
from energy_read import compact_read
import weak_alignment as study


class WeakAlignmentTest(unittest.TestCase):
    def test_rotation_preserves_full_width_replay(self):
        rng = np.random.default_rng(322)
        for path in study.PATHS:
            for p in (4, 16, 256, 4096):
                a = study.key_cosine(path, p-1)
                b = np.sqrt(1.-a*a)
                key = np.array([b, a])
                xi = rng.normal(size=p)
                xi[1] = 0.
                xi /= np.linalg.norm(xi)
                before = np.eye(2, p)
                target = before[1]
                value = .6*target+.8*xi
                prediction = key @ before
                state = before+np.outer(key, value-prediction)
                w = value @ prediction
                k = adjusted(value, prediction, key, before @ target, 1.)
                q = np.array([0., 1.])+(np.array([w, k, .6])-a)[:, None]*key
                e = compact_read(state, q).output
                z = empirical_read(state, q).output
                full = ((np.vstack([e, z])-target)**2).sum(-1)
                scores = study.replay(a, xi[:1], p)[0]
                np.testing.assert_allclose(full, scores[4:10], rtol=0., atol=2e-14)
                np.testing.assert_allclose([(w-.6)**2, (k-.6)**2], scores[:2], atol=1e-14)

    def test_two_points_with_the_spherical_second_moment(self):
        for p in study.WIDTHS:
            z = np.array([-1., 1.])/np.sqrt(p-1)
            for path in study.PATHS:
                a = study.key_cosine(path, p-1)
                x = study.replay(a, z, p).mean(0)
                self.assertAlmostEqual(x[2], study.raw_risk(a, p-1), places=13)
                self.assertAlmostEqual(x[-1], .64*a*a/(.64+.36*a*a), places=13)

    def test_distinct_limits_when_alignment_vanishes(self):
        no_signal = study.limit('zero')
        np.testing.assert_allclose(no_signal, [.36, .36, .36, 0., 0., 0., .36*.64/2.08,
                                              .4, .4, 0., 0., .36], atol=1e-14)
        slow = study.limit('slow')
        np.testing.assert_allclose(slow, [.36, 0., 0., 0., 0., .36*.64/2.08, .36*.64/2.08,
                                         .4, 0., 0., 0., 0.], atol=1e-14)
        for path in ('one', 'three'):
            x = study.limit(path)
            self.assertGreater(x[-1], 0.)
            self.assertLess(x[-1], x[1])
            self.assertLess(x[1], x[2])
            self.assertGreater(x[5], x[4])
            self.assertGreater(x[8], x[9])

    @unittest.skipUnless(find_spec('scipy'), 'SciPy required for independent integration')
    def test_direct_law_and_panel(self):
        from tools import verify_weak_alignment as check
        seeds = range(300, 312)
        observed = study.metrics(study.trial(seeds))
        self.assertEqual(tuple(map(len, observed)), (138, 330))
        for actual, expected in zip(observed, check.summaries(seeds), strict=True):
            self.assertEqual(list(actual), list(expected))
            np.testing.assert_allclose(list(actual.values()), list(expected.values()),
                                       rtol=0., atol=1e-12)
        for path in ('one', 'three'):
            np.testing.assert_allclose(study.limit(path)[:-1], check.integrate(path, np.inf),
                                       rtol=0., atol=1e-10)
