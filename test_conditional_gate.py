import itertools
import unittest

import numpy as np

from alternating_gate import observations
from conditional_gate import expected, trial
from lab import step
from parity_gate import scores


class ConditionalTest(unittest.TestCase):
    def test_dense_gram_with_anchor_and_zero_cosine(self):
        rng = np.random.default_rng(56)
        keys = rng.normal(size=(2, 7, 4))
        keys /= np.linalg.norm(keys, axis=-1, keepdims=True)
        c = rng.uniform(-.8, .8, (3, 2, 6))
        c[..., 3] = 0.
        p, s = expected(keys, c)
        state = np.zeros((2, 4, 7))
        for i, v in enumerate(np.eye(7)):
            k = keys[:, i]
            state, _ = step(state, k, np.tile(v, (2, 1)), k)
        for b, reads in enumerate(keys @ state):
            for j in range(len(c)):
                gram = np.array([[c[j, b, min(i, t):max(i, t)].prod()
                                  for i in range(7)] for t in range(7)])
                np.testing.assert_allclose(p[j, b], np.diag(reads @ gram @ reads.T), atol=1e-14)
                np.testing.assert_allclose(s[j, b], np.diag(reads @ gram), atol=1e-14)

    def test_all_tangent_directions_in_two_dimensions(self):
        keys = np.array([[[1., 0.], [.6, .8], [0., 1.], [-.8, .6]]])
        c = np.array([.4, -.7, .2])
        p, s = expected(keys, c[None, None])
        draws = []
        for signs in itertools.product((-1, 1), repeat=len(c)):
            v = np.array([1., 0.])
            values = [v]
            for r, sign in zip(c, signs):
                v = r*v+sign*np.sqrt(1-r*r)*np.array([-v[1], v[0]])
                values.append(v)
            state = np.zeros((1, 2, 2))
            for k, value in zip(keys[0], values):
                state, _ = step(state, k[None], value[None], k[None])
            reads = keys[0] @ state[0]
            draws.append([(reads**2).sum(1), (reads*values).sum(1)])
        np.testing.assert_allclose(np.mean(draws, axis=0), [p[0, 0], s[0, 0]], atol=1e-14)

    def test_sample_matches_previous_experiment(self):
        scales = [1., .76, .93, 1.46]
        levels = np.array([.76, .92, 1.15, 1.46])
        x = observations(45200, scales, 2)
        y = trial(45200, scales, levels, 2)
        np.testing.assert_allclose(y[0], scores(x[:-1], levels), atol=1e-14)
        np.testing.assert_array_equal(y[:, :, 0], np.tile(y[0, :, 0], (3, 1)))

    def test_paired_variance_and_contrast(self):
        import csv
        import io
        from conditional_gate import run

        y = np.zeros((3, 3, 24, 8))
        y[:, :, :, 1] = 1.
        y[:, :, :, 2] = np.arange(3)[:, None, None]*np.array([1., .5, .25])[None, :, None]
        out = io.StringIO()
        run(out, y)
        rows = list(csv.DictReader(io.StringIO(out.getvalue())))
        row = rows[-1]
        self.assertEqual((row['before'], row['contrast'], row['estimator']),
                         ('all', 'turn_vs_distance', 'both'))
        self.assertAlmostEqual(float(row['mean']), -.75)
        self.assertAlmostEqual(float(row['variance_ratio']), .0625)
        self.assertAlmostEqual(float(row['vs_sample_se']), .75/np.sqrt(3))
