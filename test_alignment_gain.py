from importlib.util import find_spec
import unittest

import numpy as np

from aligned_cosine import adjusted, alignment, gain, projected_value
import alignment_gain as study
from lab import unit, write_with_prediction
import value_dimension


class AlignmentGainTest(unittest.TestCase):
    def test_projected_alignment_works_with_rectangular_states(self):
        rng = np.random.default_rng(938)
        for d, p in [(5, 13), (13, 5)]:
            state = rng.normal(size=(12, d, p))
            k = unit(rng.normal(size=(12, d)))
            previous, v = (unit(rng.normal(size=(12, p))) for _ in range(2))
            _, x = write_with_prediction(state, k, v, alpha=.83, beta=.6)
            g = projected_value(state, previous)
            a = alignment(k, x, g, .83)
            self.assertEqual(g.shape, (12, d))
            np.testing.assert_allclose(a, (previous*unit(x)).sum(1), atol=1e-14)
            expected = np.clip(gain(a, p)*(v*unit(x)).sum(1), -1., 1.)
            np.testing.assert_allclose(adjusted(v, x, k, g, .83), expected, atol=1e-14)

    def test_finite_tangent_distribution_matches_theory(self):
        # The signed basis of the tangent space has the same first two moments as the sphere.
        for p in (2, 4, 16, 64):
            tangent = np.vstack([np.eye(p)[1:], -np.eye(p)[1:]])
            for a in (-1., -.26, 0., .05, .9, 1.):
                u = np.zeros(p)
                u[0:2] = a, np.sqrt(1.-a*a)
                r = -.6
                v = tangent*np.sqrt(1.-r*r)
                v[:, 0] = r
                w = v @ u
                variance = (1.-r*r)*(1.-a*a)/(p-1)
                self.assertAlmostEqual(w.mean(), a*r)
                self.assertAlmostEqual(w.var(), variance)
                f = gain(a, p)
                self.assertAlmostEqual(np.mean((f*w-r)**2), (f*a-1)**2*r*r+f*f*variance)
                # Prior E[r²]=1/3. Check both sides of the analytic minimum.
                def loss(slope):
                    return ((slope*a-1.)**2+2*slope*slope*(1.-a*a)/(p-1))/3
                for shift in (-.02, .02):
                    self.assertLess(loss(f), loss(f+shift))

    def test_degenerate_inputs_and_one_sided_swap(self):
        key = np.array([[1., 0.]])
        prediction = np.array([[[1., 0., 0.]], [[1., 0., 0.]]])
        value = np.array([[[.6, .8, 0.]], [[-.6, .8, 0.]]])
        projected = np.array([[[1., 0.]], [[-.5, 0.]]])
        raw, a, f, _ = study.decisions(value, prediction, key, projected, 1.)
        np.testing.assert_array_equal(a[:, 0], [1., -.5])
        np.testing.assert_array_equal(f, a)
        np.testing.assert_allclose(raw[:, 0, 2], [.6, .3])
        np.testing.assert_allclose(raw[:, 0, 3], [-.3, -.6])
        np.testing.assert_allclose(raw[..., 2], adjusted(value, prediction, key, projected, 1.))
        both = study.decisions(value, 0.*prediction, key, projected, 0.)
        np.testing.assert_array_equal(both[0], 0.)
        np.testing.assert_allclose(study.proxy_score(*both, -.6, 3)[0, :8], .36)
        with self.assertRaises(ValueError):
            gain([1.1], 3)
        with self.assertRaises(ValueError):
            gain([.8], 1)

    def test_shared_214_controls(self):
        self.assertGreater(study.TEST[0], value_dimension.TEST[-1])
        self.assertEqual(len(study.TEST), 8192)
        seeds = [54, 33, 75]
        _, y, error = study.trial(seeds, widths=(16,))
        reference, _ = value_dimension.trial(seeds, widths=(16,))
        for i, j in ((0, 0), (5, 1), (9, 2)):
            np.testing.assert_allclose(y[..., i], reference[..., j], atol=1e-13, rtol=0.)
        self.assertLess(error, 1e-13)

    @unittest.skipUnless(find_spec('scipy'), 'independent verification uses SciPy')
    def test_direct_previous_value_and_svd(self):
        from tools import verify_alignment_gain as check

        seeds = [13, 266, 707]
        observed = study.trial(seeds)
        expected = check.trial(seeds)
        for actual, reference in zip(observed[:2], expected, strict=True):
            np.testing.assert_allclose(actual, reference, atol=1e-12, rtol=0.)
        published = study.metrics(*observed[:2])
        self.assertEqual(tuple(map(len, published)), (96, 672))
        for actual, reference in zip(published, check.summaries(*expected), strict=True):
            self.assertEqual(list(actual), list(reference))
            np.testing.assert_allclose(list(actual.values()), list(reference.values()),
                                       atol=1e-12, rtol=0.)
