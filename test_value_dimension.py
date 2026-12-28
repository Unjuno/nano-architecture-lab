from importlib.util import find_spec
import unittest

import numpy as np

from empirical_read import empirical_read
import energy_gate
from lab import unit
from marked_gate import DIM, LAGS, LENGTH, MARK, SIGMA, schedules
from predicted_memory import CompactMemory
import route_timing
import value_dimension as study


class ValueDimensionTest(unittest.TestCase):
    def test_zero_state_and_rank_deficient_state(self):
        y = np.zeros((3, 5, 2))
        y[1:, 0, 1] = 2.
        q = np.zeros((3, 5))
        q[:, 0] = [1., .9, 7.]
        q[:, 3] = 9.
        # One nonzero singular value of 2. Ridge = 4/2. Before clipping, size = q0/3.
        result = empirical_read(y, q)
        np.testing.assert_allclose(result.output, [[0., 0.], [0., .3], [0., 1.]])
        np.testing.assert_array_equal(result.clipped, [False, False, True])

    def test_equivariance_and_alternative_value_space_solve(self):
        rng = np.random.default_rng(44)
        for d, p in [(11, 3), (5, 5), (3, 11)]:
            y = rng.standard_normal((7, d, p))
            q = rng.standard_normal((7, d))
            key, value = [np.linalg.qr(rng.standard_normal((n, n)))[0] for n in (d, p)]
            first = empirical_read(y, q)
            second = empirical_read(key @ y @ value, q @ key.T)
            np.testing.assert_allclose(first.output @ value, second.output, atol=2e-14, rtol=0.)
            for i in range(7):
                matrix = y[i].T @ y[i]+np.eye(p)*np.linalg.norm(y[i])**2/p
                out = np.linalg.solve(matrix, y[i].T @ q[i])
                out /= max(1., np.linalg.norm(out))
                np.testing.assert_allclose(out, first.output[i], atol=2e-14, rtol=0.)

    def test_exact_gram_realization_of_the_dimension_limit(self):
        # Realize Gamma in 192 coordinates and independent noise in 16 more.
        # Then YY' and Yv are exact for each realization, with no Monte Carlo error.
        _, corr, alpha, beta = schedules()
        keys = unit(np.random.default_rng(17).normal(size=(LENGTH, DIM)))[None]
        values = np.zeros((1, LENGTH, LENGTH+DIM))
        values[0, 0, 0] = 1.
        for j in range(1, LENGTH):
            values[0, j] = corr[j]*values[0, j-1]
            values[0, j, j] = np.sqrt(1-corr[j]**2)
        noise = np.zeros((1, DIM, LENGTH+DIM))
        noise[0, :, LENGTH:] = SIGMA*np.eye(DIM)
        memory = CompactMemory(1, DIM, LENGTH+DIM)
        refs = study.limits(keys, corr, alpha, beta)
        for t in range(LENGTH):
            memory.write(keys[:, t], values[:, t], alpha=alpha[t], beta=beta[t], mark=t == MARK)
            if t-MARK in LAGS:
                ref = refs[LAGS.index(t-MARK)]
                observed = memory.state+noise
                np.testing.assert_allclose(observed @ observed.swapaxes(-1, -2),
                                           ref.moment, rtol=0., atol=5e-14)
                np.testing.assert_allclose(observed @ values[:, MARK, :, None],
                                           ref.cross[..., None], rtol=0., atol=5e-14)
                np.testing.assert_allclose(memory.trace.direction, ref.proxy, rtol=0., atol=5e-14)
                result = study.score(observed, memory.trace.direction, values[:, MARK], ref)
                # P removes the finite-width ridge and coincides with the Z limit here.
                np.testing.assert_allclose(result[:, [0, 4, 5]], ref.summary[:, :3],
                                           rtol=0., atol=1e-13)

    def test_original_width_matches_207(self):
        seeds = [71, 33, 812]
        data, limit = study.trial(seeds, widths=(16,))
        old = energy_gate.trial(seeds)
        for i, j in ((0, 4), (5, 1), (10, 13), (15, 15)):
            np.testing.assert_allclose(data[:, :, 0, :, i], np.take(old[..., j], [0, 2], axis=1), atol=1e-13, rtol=0.)
        self.assertTrue((limit[..., 1] >= limit[..., 2]-1e-13).all())
        self.assertGreater(study.TEST[0], route_timing.TEST[-1])
        self.assertEqual(len(study.TEST), 8192)

    def test_proxy_limit_is_not_necessarily_true_correlation(self):
        k = np.array([[1., 0.], [1., 0.], [.6, .8]])
        cov = np.array([np.zeros((2, 2)), np.eye(2), np.eye(2)])
        cross = np.array([[0., 0.], [1., 0.], [1., 0.]])
        np.testing.assert_allclose(study.limiting_cosine(k, cov, cross, -.6), [0., -.6, -.36])
        ref = study.reference(cov[1:], cross[1:], np.zeros((2, 2)))
        np.testing.assert_allclose(ref.summary[:, :3], [[1., 1., 0.], [1., 1., 0.]])

    @unittest.skipUnless(find_spec('scipy'), 'independent verification uses SciPy')
    def test_gram_and_svd_reference(self):
        from tools import verify_value_dimension

        seeds = [37, 17]
        actual = study.trial(seeds)
        expected = verify_value_dimension.trial(seeds)
        for a, b in zip(actual, expected, strict=True):
            np.testing.assert_allclose(a, b, rtol=0., atol=1e-12)
        saved = study.metrics(*actual)
        self.assertEqual(tuple(map(len, saved)), (92, 860))
        for a, b in zip(saved, verify_value_dimension.summaries(*expected), strict=True):
            self.assertEqual(list(a), list(b))
            np.testing.assert_allclose(list(a.values()), list(b.values()), rtol=0., atol=1e-12)
