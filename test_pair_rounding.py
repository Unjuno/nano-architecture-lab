"""Endpoint search tests in ordinary and singular coordinates."""
from itertools import combinations
import unittest

import numpy as np

from aware_round import costs
from examples.coupled_endpoints import run
from marked_gate import sample, schedules
from pair_rounding import COUNTS, FIELDS, TEST, metrics, trial
from pair_search import PairQuery, Search
from query_rounding import FIELDS as OLD, trial as previous
from row_code import decompose
from tools import verify_pair_rounding as reference


class PairRoundingTest(unittest.TestCase):
    def test_strict_local_minimum(self):
        search, distances = run()
        self.assertLess(distances[0], min(distances[1:3]))
        self.assertLess(distances[3], distances[0]/4.)
        np.testing.assert_array_equal(search.greedy().adjusted, [False, False])
        np.testing.assert_array_equal(search.exhaustive().adjusted, [True, True])
        self.assertAlmostEqual(search.exhaustive().error, distances[3]**2, places=13)
        self.assertAlmostEqual(search.greedy().error, distances[0]**2, places=13)

    def test_all_endpoints_against_dense_inverse(self):
        rng = np.random.default_rng(249)
        for d in [1, 2, 5, 16]:
            state = rng.normal(size=(24, d, d))
            x = rng.normal(size=(24, d))
            f = decompose(state)
            s = Search.create(f, x, .3)
            old = costs(f, x, .3)
            np.testing.assert_array_equal(s.first().saved, old.choose(old.index('decode')))
            g, t = s.greedy(), s.exhaustive()
            self.assertTrue((g.error <= s.first().error).all())
            self.assertTrue((t.error <= g.error+1.e-15).all())
            masks = np.array([np.isin(np.arange(d), i) for k in range(3)
                              for i in combinations(range(d), k)])
            self.assertEqual(len(masks), 1+d+d*(d-1)//2)
            possible = s.near[:, None]+s.step[:, None]*masks
            decoder = state.transpose(0, 2, 1)+.09*np.linalg.inv(state)
            direct = (possible-x[:, None]) @ decoder.transpose(0, 2, 1)
            losses = np.sum(direct**2, axis=-1)
            np.testing.assert_array_equal(t.saved, possible[np.arange(24), losses.argmin(-1)])
            np.testing.assert_allclose(t.error, losses.min(-1), rtol=1.e-10, atol=1.e-15)
            for choice in (g, t):
                self.assertTrue(np.all(choice.adjusted.sum(-1) <= 2))
                self.assertEqual(choice.saved.dtype, np.float16)

    def test_exact_endpoints_and_ties(self):
        for x in (np.ones(4), np.full(4, 1.+2.**-11), np.array([0., 1., -1., 2.**-25])):
            search = Search.create(decompose(np.eye(4)), x, .5)
            for result in (search.first(), search.greedy(), search.exhaustive()):
                np.testing.assert_array_equal(result.saved, search.near)
                self.assertFalse(result.adjusted.any())
        lone = np.array([-.51733, 1.])
        search = Search.create(decompose(np.eye(2)), lone, .5)
        self.assertFalse(search.exhaustive().adjusted.any())

    def test_invalid_inputs(self):
        for s, x, scale in [(np.eye(2), [1.], .3), (np.eye(2), [1., 0.], 0.),
                            (np.ones((2, 2)), [1., 1.], .1), (np.eye(2), [np.nan, 1.], .3)]:
            with self.assertRaises(ValueError):
                Search.create(decompose(s), x, scale)
        m = PairQuery(np.zeros((1, 2, 2)), .3, 'greedy')
        x = np.array([[0., 1.]])
        with self.assertRaises(ValueError):
            m.read(m.state)
        with self.assertRaises(ValueError):
            m.write(x, x, alpha=1., beta=.5, mark=True)
        with self.assertRaises(ValueError):
            m._replace(rule='invalid').write(x, x, alpha=1., beta=.5)

    def test_independent_panel_and_common_controls(self):
        seeds = range(1145, 1148)
        self.assertEqual(TEST, reference.SEEDS)
        x, u = trial(seeds)
        self.assertEqual(u.shape[-1], len(COUNTS))
        np.testing.assert_allclose(u[..., 2], u[..., 3]+u[..., 4], atol=1.e-14)
        cached = x[..., FIELDS.index('loss_C')]
        np.testing.assert_array_equal(cached, np.broadcast_to(cached[:, :1, :1, :1], cached.shape))
        old = previous(seeds)
        for k in ('loss_F', 'loss_B', 'loss_D', 'drift_B', 'drift_D'):
            np.testing.assert_allclose(x[..., FIELDS.index(k)], old[..., OLD.index(k)], atol=1.e-10)
        y, v = reference.trial(seeds)
        np.testing.assert_allclose(x, y, rtol=0., atol=1.e-9)
        np.testing.assert_array_equal(u, v)
        for a, b, n in zip(metrics(x, u), reference.summaries(y, v), (64, 220), strict=True):
            self.assertEqual(len(a), n)
            self.assertEqual(list(a), list(b))
            np.testing.assert_allclose(list(a.values()), list(b.values()), rtol=0., atol=1.e-9)
        with self.assertRaises(ValueError):
            metrics(x, u[..., :3])

    def test_stream_reads_with_two_bytes_per_coefficient(self):
        seeds = range(1150, 1152)
        a, r, _, _ = schedules()
        keys, values, noise = sample(seeds, a, r)
        expected = trial(seeds)[0][:, 1, 0]
        memories = [PairQuery(np.zeros((4, 16, 16)), .03, mode)
                    for mode in ('greedy', 'exhaustive')]
        for t in range(72):
            k = np.tile(keys[:, t], (2, 1))
            v = values[:, :, t].reshape(4, 16)
            memories = [m.write(k, v, alpha=.995, beta=.5 if t < 63 else 1., mark=t == 63)
                        for m in memories]
        for method, m in zip('GT', memories, strict=True):
            self.assertEqual((m.state.dtype, m.query.dtype), (np.float16, np.float16))
            self.assertEqual(m.query.nbytes, 4*32)
            observed = m.state+.03*noise[:, :, 1].reshape(m.state.shape)
            answer = m.read(observed)
            np.testing.assert_array_equal(answer, m._replace(state=np.zeros_like(m.state)).read(observed))
            err = np.sum((answer-values[:, :, 63].reshape(4, 16))**2, axis=-1).reshape(2, 2).mean(0)
            np.testing.assert_allclose(expected[:, 1, FIELDS.index('loss_'+method)], err, atol=1.e-12)
            with self.assertRaises(ValueError):
                m.write(k, v, alpha=.995, beta=1., mark=True)
