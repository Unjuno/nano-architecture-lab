from importlib.util import find_spec
from itertools import product
import unittest

import numpy as np

from lab import unit, write_with_prediction
from previous_probe import estimate, probes
import probe_compare as study
from trace_read import dot, read


class ProbeCompareTest(unittest.TestCase):
    def test_full_writes_transport_the_difference_at_the_mark(self):
        from single_trace import SingleTrace
        rng = np.random.default_rng(2251)
        n = 7
        k = unit(rng.normal(size=(n, 8)))
        values = unit(rng.normal(size=(n, 13)))
        state = np.zeros((n, 8, 13))
        left, right = SingleTrace(n, 8), SingleTrace(n, 8)
        for i in range(15):
            v = unit(rng.normal(size=(n, 13)))
            if i:
                estimates = [estimate(state, probe.code, v) for probe in pair]
            else:
                estimates = [0., 0.]
            if i > 5:
                for r in estimates:
                    np.testing.assert_allclose(r, np.sum(values*v, 1), atol=1.e-13, rtol=0.)
            values = v
            k = unit(rng.normal(size=k.shape))
            rate = .5 if i < 5 else 1.
            for trace, corr in zip((left, right), estimates, strict=True):
                trace.push(k, corr=corr, alpha=.995, beta=rate, mark=i == 5)
            state = write_with_prediction(state, k, v, alpha=.995, beta=rate)[0]
            pair = probes(state, k, v)
            if i == 5:
                difference = left.direction-right.direction
                self.assertGreater(np.linalg.norm(difference), 1.e-4)
            if i > 5:
                difference = .995*(difference-k*np.sum(k*difference, 1, keepdims=True))
                np.testing.assert_allclose(left.direction-right.direction, difference,
                                           atol=1.e-13, rtol=0.)

    def test_projection_in_value_space_and_angular_ordering(self):
        rng = np.random.default_rng(225)
        for d, p in [(2, 4), (4, 16), (16, 4), (16, 256)]:
            state = rng.normal(size=(7, d, p))
            k, v = unit(rng.normal(size=(7, d))), unit(rng.normal(size=(7, p)))
            l, g = probes(state, k, v)
            cheap, absent = probes(state, k, v, refine=False)
            self.assertIsNone(absent)
            np.testing.assert_array_equal(cheap.code, l.code)
            self.assertEqual(g.code.shape, (len(k), d))
            self.assertTrue((g.alignment_squared >= l.alignment_squared).all())
            for i, (s, x, y) in enumerate(zip(state, k, v, strict=True)):
                first = s.T @ x
                initial = first*(y @ first)/(first @ first)
                residual = y-initial
                second = s.T @ (s @ residual)
                for choice, basis in [(l, first[:, None]), (g, np.column_stack([first, second]))]:
                    u, _ = np.linalg.qr(basis)
                    project = u @ (u.T @ y)
                    a2 = project @ project
                    self.assertAlmostEqual(a2, choice.alignment_squared[i], places=12)
                    expected = project/(a2+2*(1.-a2)/(p-1))
                    np.testing.assert_allclose(s.T @ choice.code[i], expected, atol=5e-14, rtol=0.)

    def test_complete_write_recovers_even_orthogonal_next_key(self):
        state = np.zeros((1, 2, 4))
        for i in (0, 1):
            k, v = np.eye(2)[[i]], np.eye(4)[[i]]
            state = write_with_prediction(state, k, v)[0]
        for sign in (-1., 1.):
            incoming = np.array([[0., .6*sign, .8, 0.]])
            # The next key e1 would give an uninformative zero cosine.
            self.assertEqual(dot(read(state, np.eye(2)[[0]]), incoming)[0], 0.)
            for probe in probes(state, k, v):
                self.assertEqual(estimate(state, probe.code, incoming)[0], .6*sign)

    def test_zero_and_collinear_probes(self):
        k = np.eye(2)
        s = np.array([[[0., 1., 0.], [0., 0., 0.]], [[1., 0., 0.], [0., 0., 0.]]])
        v = np.array([[1., 0., 0.]]*2)
        l, g = probes(s, k, v)
        np.testing.assert_array_equal(l.code, 0.)
        np.testing.assert_array_equal(g.alignment_squared, [0., 1.])
        np.testing.assert_array_equal(estimate(s, g.code, v), [0., 1.])
        with self.assertRaises(ValueError):
            probes(s[..., :1], k, v[:, :1])

    def test_spherical_last_step_and_monotone_risk(self):
        rng = np.random.default_rng(145)
        for width in (2, 4, 16, 64):
            state = rng.normal(size=(1, 5, width))
            key = unit(rng.normal(size=(1, 5)))
            v = np.eye(width)[[0]]
            last, improved = probes(state, key, v)
            for r in (-.6, .6):
                tangent = np.eye(width)[1:]
                incoming = r*v+.8*np.vstack([tangent, -tangent])
                risks = []
                for probe in (last, improved):
                    raw = incoming @ (state[0].T @ probe.code[0])
                    expected = study.risk(probe.alignment_squared[0], width, r)
                    self.assertAlmostEqual(((raw-r)**2).mean(), expected, places=13)
                    risks.append(expected)
                self.assertLessEqual(risks[1], risks[0]+1e-14)

    def test_exhaustive_two_dimensional_chains_for_bound(self):
        # In 2D the unit tangent has two equally likely signs. Enumerate every path,
        # including both possibilities at the next (scored) transition.
        rng = np.random.default_rng(225)
        t = 7
        keys = unit(rng.normal(size=(t, 3)))
        signs = np.array(list(product((-1., 1.), repeat=t)))
        count = len(signs)
        for rates in (np.full(t, .5), np.linspace(.5, 1., t), np.linspace(1., .5, t)):
            for corr in (np.full(t, .6), .6*(-1.)**np.arange(t)):
                v = np.empty((count, t+1, 2))
                v[:, 0] = [1., 0.]
                for j in range(t):
                    normal = v[:, j, ::-1]*[-1., 1.]
                    v[:, j+1] = corr[j]*v[:, j]+.8*signs[:, j:j+1]*normal
                w = np.zeros((3, t))
                for j in range(t):
                    w = .995*(np.eye(3)-rates[j]*np.outer(keys[j], keys[j])) @ w
                    w[:, j] += rates[j]*keys[j]
                    self.assertLessEqual(np.linalg.norm(w, ord=2), 1.+1e-14)
                s = w @ v[:, :t]
                last = v[:, t-1]
                y = keys[-1] @ s
                x = dot(last, y)
                perpendicular = np.linalg.norm(y-last*x[:, None], axis=-1)**2
                mu = x.mean()
                self.assertGreaterEqual(mu, .125-1e-14)
                self.assertLessEqual(x.var(), 1.+1e-14)
                self.assertLessEqual(perpendicular.mean(), 1.+1e-14)
                h = (v[:, :t-1] @ last[..., None])[..., 0]
                cov = np.cov(h, rowvar=False, ddof=0)
                for i in range(t-1):
                    for j in range(i+1, t-1):
                        self.assertAlmostEqual(cov[i, j], cov[j, j]*corr[i:j].prod(), places=13)
                bound = .72*(perpendicular+.5*(x-mu)**2)/mu**2
                for probe in probes(s, np.tile(keys[-1], (count, 1)), last):
                    raw = dot(read(s, probe.code), v[:, t])
                    empirical = ((raw-corr[-1])**2).reshape(-1, 2).mean(1)
                    risk = study.risk(probe.alignment_squared, 2, corr[-1])
                    np.testing.assert_allclose(empirical, risk[::2], atol=2e-13, rtol=0.)
                    self.assertTrue((risk <= bound+1e-12).all())

    @unittest.skipUnless(find_spec('scipy'), 'SciPy required for independent checks')
    def test_all_probes_and_readouts_by_independent_values(self):
        from tools import verify_probe_compare as reference
        seeds = range(403, 407)
        x, y, worst = study.trial(seeds)
        self.assertLessEqual(worst, 1e-12)
        a, b = reference.trial(seeds)
        for actual, expected in [(x, a), (y, b)]:
            np.testing.assert_allclose(actual, expected, atol=1e-12, rtol=0.)
        summaries = study.metrics(x, y)
        self.assertEqual(tuple(map(len, summaries)), (120, 664))
        for actual, expected in zip(summaries, reference.summaries(a, b), strict=True):
            self.assertEqual(list(actual), list(expected))
            np.testing.assert_allclose(list(actual.values()), list(expected.values()),
                                       atol=1e-12, rtol=0.)
