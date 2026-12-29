"""Tests of coupled binary16 rounding at the write boundary."""
import unittest

import numpy as np

from aware_round import AwareQuery, alternatives, costs
from examples.rounding_choices import run
from marked_gate import sample, schedules
from query_rounding import FIELDS, metrics, path, trial
from row_code import decompose
from storage_precision import trial as earlier
from tools import verify_query_rounding as reference


class QueryRoundingTest(unittest.TestCase):
    def test_adjacent_endpoints_including_subnormals_and_ties(self):
        x = np.array([0., 1., 1.+2.**-11, 1.-2.**-12, -1.-2.**-11,
                      2.**-25, -2.**-25, 2.**-24])
        near, delta = alternatives(x)
        np.testing.assert_array_equal(near, [0., 1., 1., 1., -1., 0., -0., 2.**-24])
        np.testing.assert_array_equal(delta, [0., 0., 2.**-10, -2.**-11, -2.**-10,
                                              2.**-24, -2.**-24, 0.])
        self.assertTrue(((near-x)*(near+delta-x) <= 0.).all())

    def test_different_objectives_choose_different_endpoints(self):
        for scale, choices in [(.01, [0, 2, 0]), (.001, [2, 0, 0])]:
            x, result = run(scale)
            self.assertEqual([result.index(r) for r in ('decode', 'read', 'both')], choices)
            state = np.array([[.8, -.6*scale], [.6, .8*scale]])
            for j in range(3):
                rounded = result.choose(np.asarray(j))
                self.assertEqual(rounded.dtype, np.float16)
                e = rounded-x
                decoded = state.T @ e+.09*np.linalg.solve(state, e)
                risk = np.linalg.norm(state.T @ e)**2+.09*e@e
                self.assertAlmostEqual(decoded @ decoded, result.decode[j], places=14)
                self.assertAlmostEqual(risk, result.risk[j], places=18)

    def test_both_preserves_two_local_inequalities_and_flips_at_most_one(self):
        rng = np.random.default_rng(943)
        state = rng.normal(size=(64, 8, 8))
        x = rng.normal(size=(64, 8))
        result = costs(decompose(state), x, .3)
        pick = result.index('both')
        self.assertTrue(np.any(pick > 0))
        for table in (result.decode, result.risk):
            self.assertTrue((table[np.arange(64), pick] <= table[:, 0]).all())
        y = result.choose(pick)
        np.testing.assert_array_equal(np.sum(y != result.nearest, axis=1), pick > 0)
        ties = costs(decompose(state), np.ones_like(x), .3)
        np.testing.assert_array_equal(ties.index('both'), np.zeros(64, int))

    def test_stream_uses_only_observation_and_rounded_query_at_read(self):
        a, r, _, _ = schedules()
        keys, v, noise = sample(range(930, 932), a, r)
        expected = path(keys, v, noise, .5)
        memories = [AwareQuery(np.zeros((4, 16, 16)), .3, m) for m in ('decode', 'read', 'both')]
        for t in range(65):
            k = np.tile(keys[:, t], (2, 1))
            y = v[:, :, t].reshape(4, 16)
            memories = [m.write(k, y, alpha=.995, beta=1. if t == 63 else .5, mark=t == 63)
                        for m in memories]
        for method, m in zip('DRP', memories, strict=True):
            self.assertEqual((m.query.dtype, m.state.dtype), (np.float16, np.float16))
            observed = m.state+.3*noise[:, :, 0].reshape(4, 16, 16)
            answer = m.read(observed)
            np.testing.assert_array_equal(answer, m._replace(state=np.zeros_like(m.state)).read(observed))
            err = np.sum((answer-v[:, :, 63].reshape(4, 16))**2, axis=-1).reshape(2, 2).mean(0)
            np.testing.assert_allclose(expected[:, 1, 0, FIELDS.index('loss_'+method)], err, atol=1.e-13)

    def test_invalid_and_singular_states(self):
        zero = np.zeros((1, 2, 2))
        m = AwareQuery(zero, .03)
        k = np.array([[1., 0.]])
        with self.assertRaises(ValueError):
            m.read(zero)
        with self.assertRaises(ValueError):
            m.write(k, k, alpha=.9, beta=1., mark=True)
        with self.assertRaises(ValueError):
            m.write(k, k, alpha=.9, beta=.5, mark=True)
        with self.assertRaises(ValueError):
            costs(decompose(np.ones((1, 2))), np.ones(1), .3)
        with self.assertRaises(ValueError):
            costs(decompose(np.eye(2)), np.ones(2), 0.)
        with self.assertRaises(ValueError):
            costs(decompose(np.eye(2)), np.ones(2), .1).index('other')

    def test_reference_panel_and_common_controls(self):
        seeds = range(930, 932)
        x = trial(seeds)
        y = reference.trial(seeds)
        np.testing.assert_allclose(x, y, rtol=0., atol=1.e-6)
        old = earlier(seeds, widths=(16,))[:, 0]
        for a, b in [(0, 5), (1, 6), (6, 9)]:
            np.testing.assert_allclose(x[..., a], old[..., b], rtol=0., atol=1.e-8)
        for table, check, n in zip(metrics(x), reference.summaries(y), (80, 280), strict=True):
            self.assertEqual(list(table), list(check))
            self.assertEqual(len(table), n)
            np.testing.assert_allclose(list(table.values()), list(check.values()), atol=1.e-6, rtol=0.)
        with self.assertRaises(ValueError):
            metrics(x[..., :-1])
