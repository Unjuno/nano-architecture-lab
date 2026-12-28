from importlib.util import find_spec
import unittest

import numpy as np

from dual_code import DualRowCode, coordinates, recall, recover
import dual_read
from lab import unit
from row_code import RowCode, encode
from trace_read import read


class DualReadTest(unittest.TestCase):
    def test_change_of_coordinates_and_read_only_access(self):
        rng = np.random.default_rng(228)
        for shape in ((4, 3), (4, 4), (4, 7)):
            d, p = shape
            original = RowCode(np.zeros((6, d, p)))
            dual = DualRowCode(original.state, .13)
            for j in range(22):
                key = unit(rng.normal(size=(6, d)))
                value = unit(rng.normal(size=(6, p)))
                controls = dict(alpha=.97, beta=1. if j % 2 else .5, mark=j == 5)
                original = original.write(key, value, **controls)[0]
                dual = dual.write(key, value, **controls)
                np.testing.assert_array_equal(dual.state, original.state)
                if j < 5:
                    self.assertIsNone(dual.query)
                    continue
                q = recover(dual.state, dual.query, .13)
                np.testing.assert_allclose(q, original.code, atol=1.e-11, rtol=0.)
                x = coordinates(original.state, original.code, .13)
                np.testing.assert_allclose(x, dual.query, atol=1.e-10, rtol=0.)
                observation = original.state+.05*rng.normal(size=original.state.shape)
                direct = recall(observation, x)
                measured = dual.read(observation)
                np.testing.assert_allclose(measured.output, direct.output, atol=1.e-11, rtol=0.)
                altered = dual._replace(state=rng.normal(size=dual.state.shape))
                np.testing.assert_array_equal(measured.output, altered.read(observation).output)
            self.assertEqual(dual.query.shape, (6, d))

    def test_risk_and_trace_penalty_by_finite_noise_enumeration(self):
        rng = np.random.default_rng(17)
        for d, p in ((2, 3), (3, 3), (3, 2)):
            state = rng.normal(size=(d, p))
            signal, other = unit(rng.normal(size=(2, p)))
            sigma = .3
            best = coordinates(state, state@signal, sigma)
            trial = coordinates(state, state@other, sigma)
            proj = np.linalg.pinv(state) @ state
            updates = np.eye(d*p).reshape(d*p, d, p)*sigma*np.sqrt(d)
            ensemble = state+np.concatenate([updates, -updates])

            def risk(x):
                return np.sum((read(ensemble, x)-signal)**2, axis=-1).mean()

            expected = np.linalg.norm(state.T@trial-signal)**2+sigma**2*(trial@trial)
            self.assertAlmostEqual(risk(trial), expected)
            difference = trial-best
            gram = state@state.T+sigma**2*np.eye(d)
            self.assertAlmostEqual(risk(trial)-risk(best), difference@gram@difference)
            self.assertLessEqual(risk(trial)-risk(best), np.linalg.norm(proj@(other-signal))**2+1.e-13)
            for axis in np.eye(d):
                self.assertGreater(risk(best+axis), risk(best))

    def test_loss_of_a_row_does_not_return_through_the_query(self):
        x, y = [v[None] for v in np.eye(2)]
        data = [(y, y), (x, x), (x, y), (x, x)]
        m = DualRowCode(np.zeros((1, 2, 2)), .03)
        for i, (k, v) in enumerate(data):
            m = m.write(k, v, alpha=1., beta=1., mark=i == 1)
        np.testing.assert_allclose(m.query, 0., atol=1.e-14)
        np.testing.assert_allclose(m.read(m.state).output, 0., atol=1.e-14)

    def test_guards_and_clipping(self):
        x = np.array([[1., 0.]])
        state = np.zeros((1, 2, 2))
        with self.assertRaises(ValueError):
            coordinates(state, x, 0.)
        m = DualRowCode(state, .3)
        with self.assertRaises(ValueError):
            m.read(state)
        with self.assertRaises(ValueError):
            m.write(x, x, alpha=1., beta=.5, mark=True)
        m = m.write(x, x, alpha=1., beta=1., mark=True)
        with self.assertRaises(ValueError):
            m.write(x, x, alpha=1., beta=1., mark=True)
        with self.assertRaises(ValueError):
            m.read(np.ones((1, 3, 2)))
        np.testing.assert_array_equal(m.read(2.*m.state).output, x)
        self.assertTrue(m.read(2.*m.state).clipped[0])

    def test_full_panel_with_simultaneous_noise_levels(self):
        rng = np.random.default_rng(29)
        state = rng.normal(size=(30, 3, 6))
        target, history = [unit(rng.normal(size=(30, 6))) for _ in range(2)]
        from row_code import decompose
        sigma = np.array([.03, .3])[:, None]
        code = encode(state, history)
        stored = coordinates(state, code, sigma)
        out, checks = dual_read.measurements(
            state, decompose(state), code, stored, sigma, rng.normal(size=state.shape), target)
        self.assertEqual(out.shape, (2, 30, len(dual_read.FIELDS)))
        self.assertLess(max(checks), 1.e-12)
        for i, level in enumerate(sigma[:, 0]):
            observed = state+level*state
            actual = DualRowCode(state, level, stored[i]).read(observed).output
            expected = recall(observed, stored[i]).output
            np.testing.assert_array_equal(actual, expected)

    @unittest.skipUnless(find_spec('scipy'), 'SciPy required for separate history check')
    def test_history_and_intervals_against_direct_projections(self):
        from tools import verify_dual_read as verify
        seeds = range(415, 417)
        x, checks = dual_read.trial(seeds)
        self.assertEqual(checks.shape, (4, 2, 5))
        y = verify.trial(seeds)
        np.testing.assert_allclose(x, y, rtol=0., atol=1.e-8)
        primary = dual_read.metrics(x)
        self.assertEqual(tuple(map(len, primary)), (128, 1200))
        for first, second in zip(primary, verify.summaries(y), strict=True):
            self.assertEqual(list(first), list(second))
            np.testing.assert_allclose(list(first.values()), list(second.values()), atol=1e-8, rtol=0.)
