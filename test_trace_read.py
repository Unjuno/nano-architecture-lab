import unittest

import numpy as np

from lab import step, unit
from trace_read import CorrelatedDirection, WriteDirection, read, reorient


class TraceReadTest(unittest.TestCase):
    def test_coefficient_is_exact_intervention(self):
        rng = np.random.default_rng(1041)
        batch, d, v = 5, 4, 7
        x = np.zeros((batch, d, v))
        y = x.copy()
        delta = rng.normal(size=(batch, v))
        tracker = WriteDirection()
        for t in range(28):
            k, value = unit(rng.normal(size=(batch, d))), unit(rng.normal(size=(batch, v)))
            a, b = rng.uniform(.6, 1, (2, batch))
            tracker.push(k, alpha=a, beta=b, mark=t == 7)
            gates = dict(alpha=a[:, None, None], beta=b[:, None, None])
            x, _ = step(x, k, value, k, **gates)
            y, _ = step(y, k, value+(delta if t == 7 else 0), k, **gates)
            if t < 7:
                self.assertIsNone(tracker.direction)
            else:
                np.testing.assert_allclose(y-x, tracker.direction[..., None]*delta[:, None],
                                           atol=2e-15, rtol=0)
                self.assertEqual(sum(x.size for x in vars(tracker).values()), batch*d)

    def test_correlation_and_independent_case(self):
        rng = np.random.default_rng(2021)
        count, dim, length = 3, 5, 17
        gram = np.eye(length)
        state = np.zeros((count, dim, length))
        tracker = CorrelatedDirection(count, dim)
        independent = CorrelatedDirection(count, dim)
        coefficient = WriteDirection()
        for i in range(length):
            k = unit(rng.normal(size=(count, dim)))
            r, alpha, beta = rng.uniform(-.8, .8), rng.random(), rng.random()
            kwargs = dict(alpha=alpha, beta=beta, mark=i in (0, 9))
            if kwargs['mark']:
                mark = i
            if i > 0:
                gram[i, :i] = gram[:i, i] = r*gram[i-1, :i]
            coefficient.push(k, **kwargs)
            independent.push(k, corr=0., **kwargs)
            tracker.push(k, corr=r, **kwargs)
            state, _ = step(state, k, np.eye(length)[i], k, alpha=alpha, beta=beta)
            np.testing.assert_allclose(tracker.direction, state @ gram[:, mark], atol=1e-15)
            np.testing.assert_allclose(tracker.current, state @ gram[:, i], atol=1e-15)
            np.testing.assert_allclose(independent.direction, coefficient.direction, atol=1e-15)
            self.assertEqual(sum(x.size for x in vars(tracker).values()), count*(2*dim+1))

    def test_fallback_and_direction(self):
        state = np.array([[[3., 4.], [0., 0.]], [[3., 4.], [0., 7.]]])
        k = np.array([[1., 0.], [1., 0.]])
        raw = read(state, k)
        aligned, fallback = reorient(state, k[:, ::-1], raw)
        np.testing.assert_allclose(aligned, [[3., 4.], [0., 5.]])
        np.testing.assert_array_equal(fallback, [True, False])
        with self.assertRaisesRegex(ValueError, 'marked'):
            read(state, None)

    def test_reset_and_invalid_input(self):
        key = np.array([[1., 0.]])
        write = WriteDirection()
        write.push(key, alpha=1., beta=1., mark=True)
        write.push(key, alpha=0., beta=.8)
        np.testing.assert_array_equal(write.direction, 0.)
        with self.assertRaises(ValueError):
            write.push(key, alpha=1.1, beta=.1)
        with self.assertRaises(ValueError):
            write.push([[np.nan, 0.]], alpha=.9, beta=.8)
        with self.assertRaises(ValueError):
            CorrelatedDirection(1, 2).push(key, alpha=.9, beta=.1, corr=1.2)
