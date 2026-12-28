import unittest

import numpy as np

from lab import step, unit
from marked_read import MarkedMoments, bounded_ratio


class MarkedReadTest(unittest.TestCase):
    def test_dense_history_and_repeated_marks(self):
        rng = np.random.default_rng(911)
        count, dim, length = 4, 7, 28
        tracker = MarkedMoments(count, dim)
        # Row t has the exact expected inner products with all other unit values.
        factors = np.zeros((count, length, length))
        state = np.zeros((count, dim, length))
        with self.assertRaisesRegex(ValueError, 'no marked'):
            tracker.plan(.03)
        for t in range(length):
            k = unit(rng.normal(size=(count, dim)))
            r = rng.uniform(-1., 1., count) if t else np.zeros(count)
            factors[:, t] = r[:, None]*factors[:, t-1]
            factors[:, t, t] = np.sqrt(1-r*r)
            alpha, beta = rng.random((2, count))
            if t == 11:
                alpha[0], beta[1] = 0., 0.
            mark = t in (4, 17)
            if mark:
                target, key = t, k.copy()
            tracker.push(k, corr=r, alpha=alpha, beta=beta, mark=mark)
            state, _ = step(state, k, factors[:, t], k,
                            alpha=alpha[:, None, None], beta=beta[:, None, None])
            exact = state @ state.swapaxes(1, 2)
            np.testing.assert_allclose(tracker.cov, exact, atol=2e-15, rtol=0)
            np.testing.assert_allclose(tracker.current, (state*factors[:, t, None]).sum(2),
                                       atol=2e-15, rtol=0)
            if tracker.key is None:
                continue
            cross = (state*factors[:, target, None]).sum(2)
            np.testing.assert_allclose(tracker.cross, cross, atol=2e-15, rtol=0)
            plan = tracker.plan(.03)
            regular = exact+.03**2*np.eye(dim)
            np.testing.assert_allclose(regular @ plan.direction[..., None], cross[..., None],
                                       atol=1e-13, rtol=0)
            projected = np.einsum('bi,bij->bj', key, state)
            num = (projected*factors[:, target]).sum(1)
            g = np.clip(num/((projected**2).sum(1)+.03**2), 0, 1)
            np.testing.assert_allclose(plan.path_gate, g, atol=1e-13)
            self.assertEqual(sum(x.size for x in vars(tracker).values()), count*(dim**2+3*dim+1))

    def test_zero_retention_and_redraw_correlation(self):
        moment = MarkedMoments(1, 2)
        moment.push([[1., 0.]], alpha=1., beta=1., corr=0., mark=True)
        moment.push([[0., 1.]], alpha=0., beta=.5, corr=-.8)
        # Even with a reset, the new value is correlated with the marked one.
        np.testing.assert_allclose(moment.cross, [[0., -.4]])
        plan = moment.plan(0.)
        np.testing.assert_allclose(plan.direction, [[0., -1.6]])
        np.testing.assert_array_equal(plan.path_gate, [0.])
        raw, prediction, gain = plan.estimates(np.zeros((2, 1, 2, 3)))
        for x in (raw, prediction, gain):
            self.assertTrue((x == 0).all())

    def test_scaling_and_masked_write(self):
        moment = MarkedMoments(1, 2)
        k = np.array([[1., 0.]])
        moment.push(k, alpha=1., beta=1., corr=0., mark=True)
        initial = moment.plan(0.)
        np.testing.assert_allclose(initial.direction, k)
        k[0] = [0., 1.]
        moment.push(k, alpha=.5, beta=0., corr=-.2)
        np.testing.assert_allclose(moment.plan(0.).direction, [[2., 0.]])
        np.testing.assert_allclose(moment.plan(0.).path_gate, [1.])
        np.testing.assert_allclose(initial.key, [[1., 0.]])
        np.testing.assert_array_equal(bounded_ratio(np.array([-1, 1, 1, 4]), np.array([1, 0, 2, 1])),
                                      [0, 0, .5, 1])

    def test_invalid_controls(self):
        moment = MarkedMoments(1, 2)
        for a, b, r in [(1.2, .5, 1), (.5, -.1, .2), (.2, .1, np.nan), (.1, .1, 2)]:
            with self.assertRaises(ValueError):
                moment.push([[1., 0.]], alpha=a, beta=b, corr=r)
        with self.assertRaises(ValueError):
            moment.push([[1.]], alpha=1., beta=1., corr=.6)
        moment.push([[1., 0.]], alpha=1., beta=1., corr=.6, mark=True)
        with self.assertRaises(ValueError):
            moment.plan(-.1)
