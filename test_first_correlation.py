from importlib.util import find_spec
import unittest

import numpy as np

from examples.two_writes import run
import first_components
import first_correlation as model
from lab import unit, write_with_prediction
import term_retention
from trace_read import read


class FirstCorrelationTest(unittest.TestCase):
    def test_analytic_two_write_identity(self):
        for a in (.01, .6, .99):
            for r in (-.7, 0., .2, .9):
                for b in (.5, .95, 1.):
                    exact, outputs, losses = run(b, alignment=a, cosine=r)
                    self.assertAlmostEqual(exact, r)
                    np.testing.assert_allclose(outputs[2], [1., 0.], atol=1.e-13)
                    c = .995*(1.-b)*a
                    d = .995**2*(1.-b*(2.-b)*a*a)
                    for i, g in enumerate((0., b*r, -c)):
                        prediction = np.array([d+g*c+b*(c+g)*r, b*(c+g)*np.sqrt(1.-r*r)])
                        np.testing.assert_allclose(outputs[i], prediction/np.linalg.norm(prediction),
                                                   rtol=0., atol=1.e-13)
                    if b == 1. and r != 0.:
                        self.assertGreater(losses[1], losses[0])

    def test_no_saved_target_and_latest_key_is_removed(self):
        rng = np.random.default_rng(12)
        k, ell = [unit(rng.normal(size=(10, 4))) for _ in range(2)]
        v, w = [unit(rng.normal(size=(10, 7))) for _ in range(2)]
        state = rng.normal(size=(10, 4, 7))
        state, _ = write_with_prediction(state, k, v, alpha=.995, beta=1.)
        before, _, _, exact = model.immediate(state, k, k, ell, w)
        np.testing.assert_allclose(exact, (v*w).sum(-1), atol=1.e-14)
        p = model.projected(before, ell, .995)
        np.testing.assert_allclose((p*ell).sum(1), 0., atol=1.e-14)
        fixed = rng.normal(size=state.shape)*.03
        for b in (0., .1, .75, 1.):
            now, _ = write_with_prediction(state, ell, w, alpha=.995, beta=b)
            np.testing.assert_allclose(read(now+fixed, p), read(.995*state+fixed, p), atol=1.e-14)
        partial, _ = write_with_prediction(state, k, w, alpha=.995, beta=.5)
        self.assertGreater(np.linalg.norm(read(partial, k)-w), .1)

    def test_original_methods_match_218_and_p_unit_is_constant(self):
        self.assertEqual(len(model.TEST), 16384)
        self.assertGreater(model.TEST[0], term_retention.TEST[-1])
        seeds = [6, 239, 720, 1024, 1500]
        data = model.trial(seeds)
        baseline, _ = first_components.trial(seeds)
        np.testing.assert_allclose(data[:, 1][..., [0, 1, 2, 7, 9, 14]],
                                   baseline[..., [0, 1, 3, 4, 5, 7]], atol=1.e-13, rtol=0.)
        for j in range(len(model.RATES)):
            np.testing.assert_allclose(data[:, :, j, 11], data[:, :, 0, 11], atol=1.e-13, rtol=0.)
        np.testing.assert_array_equal(data[:, :, -1, 1], data[:, :, -1, 4])
        self.assertLess(data[:, 0, -1, 12].max(), 1.e-14)

    @unittest.skipUnless(find_spec('scipy'), 'SciPy needed for full-history verification')
    def test_dense_reconstruction(self):
        from tools import verify_first_correlation as dense
        seeds = range(445, 467)
        a, b = model.trial(seeds), dense.trial(seeds)
        np.testing.assert_allclose(a, b, rtol=0., atol=1.e-12)
        for x, y, n in zip(model.metrics(a), dense.summaries(b), [66, 160], strict=True):
            self.assertEqual(len(x), n)
            self.assertEqual(list(x), list(y))
            np.testing.assert_allclose(list(x.values()), list(y.values()), rtol=0., atol=1.e-12)
