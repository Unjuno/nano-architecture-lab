"""Analytic value averaging, sketch order and cross-checks for experiment 234."""
from itertools import product
import unittest

import numpy as np

from guarded_write import optimal
from history_rank import metrics, trial
from key_sketch import KeySketch
from query_moments import Archive, StateMoments
from tools import verify_history_rank as reference


def unit(x):
    return x/np.linalg.norm(x, axis=-1, keepdims=True)


def enumerate_chains(corr):
    """All tangent signs in dimension two, starting at the fixed unit vector (1,0)."""
    steps = len(corr)
    signs = np.array(list(product((-1., 1.), repeat=steps-1)))
    paths = np.zeros((len(signs), steps, 2))
    paths[:, 0, 0] = 1.
    for t in range(1, steps):
        old = paths[:, t-1]
        other = old[:, ::-1]*np.array([-1., 1.])
        paths[:, t] = corr[t]*old+np.sqrt(1.-corr[t]**2)*other*signs[:, t-1:t]
    return paths


class RankTest(unittest.TestCase):
    def test_all_two_dimensional_chains(self):
        rng = np.random.default_rng(234)
        rho = np.array([0., -.6, .6, .3, -.2, -.5, .85, .5])
        paths = enumerate_chains(rho)
        representative = reference.representative(rho)
        gram = (paths @ paths.swapaxes(-2, -1)).mean(0)
        np.testing.assert_allclose(gram, representative @ representative.T, rtol=0., atol=1.e-14)
        k = unit(rng.normal(size=(len(rho), 5)))
        states = np.zeros((len(paths), 5, 2))
        moment = StateMoments.empty(5)
        history = Archive.empty(5)
        scored = []
        with self.assertRaises(ValueError):
            history.score(moment.gram)
        for j, (key, r) in enumerate(zip(k, rho, strict=True)):
            z = .7*key if j <= 3 else optimal(key[None], k[3:4])[0]
            states *= .98
            states += z[:, None]*(paths[:, j]-key @ states)[:, None]
            moment = moment.advance(key, z, alpha=.98, corr=r)
            history = history.advance(key, z, alpha=.98, corr=r)
            direct = np.sum((k[:j+1] @ states-paths[:, :j+1])**2, -1)
            np.testing.assert_allclose(moment.gram, (states @ states.swapaxes(1, 2)).mean(0),
                                       rtol=0., atol=1.e-13)
            self.assertAlmostEqual(moment.score(key), direct[:, j].mean(), places=12)
            if scored:
                self.assertAlmostEqual(history.score(moment.gram), direct[:, scored].mean(), places=12)
            if j != 3:
                history = history.append(key, moment.recent)
                scored.append(j)

    def test_positive_order_and_small_system(self):
        rng = np.random.default_rng(2341)
        n, d = 7, 9
        m = unit(rng.normal(size=(n, d)))
        for rank in [1, 2, 4, 9]:
            state = KeySketch.empty(n, d, rank)
            aggregate = np.zeros((n, d, d))
            for t in range(30):
                old = state.factor @ state.factor.swapaxes(1, 2)
                k = unit(rng.normal(size=(n, d)))
                state = state.append(k)
                self.assertEqual(state.factor.shape, (n, d, rank))
                self.assertEqual(state.count, t+1)
                addition = k[:, None]*k[..., None]
                aggregate += addition
                now = state.factor @ state.factor.swapaxes(1, 2)
                self.assertGreaterEqual(np.linalg.eigvalsh(old+addition-now).min(), -1.e-12)
                self.assertGreaterEqual(np.linalg.eigvalsh(aggregate-now).min(), -1.e-12)
                if rank == d:
                    np.testing.assert_allclose(now, aggregate, rtol=0., atol=1.e-12)
            base = np.eye(d)/d
            budget = .25*base+.75*now/state.count
            isotropic = (.25+.75*state.fraction())[:, None, None]*base
            for mode, cost in [('truncate', budget), ('isotropic', isotropic),
                               ('fill', budget+base-isotropic)]:
                for probe in (unit(rng.normal(size=(n, d))), m):
                    expected = optimal(probe, m, cost)
                    got = state.direction(probe, m, control=mode)
                    np.testing.assert_allclose(got, expected, rtol=0., atol=1.e-12)

    def test_bad_dimensions_and_empty_read(self):
        key = np.array([[1., 0., 0.]])
        for rank in (0, 4):
            with self.assertRaises(ValueError):
                KeySketch.empty(1, 3, rank)
        s = KeySketch.empty(1, 3, 2)
        with self.assertRaises(ValueError):
            s.append(key*.5)
        with self.assertRaises(ValueError):
            s.direction(key, key)
        with self.assertRaises(ValueError):
            s.fraction()
        with self.assertRaises(ValueError):
            s.append(key).direction(key, key, control='other')

    def test_direct_full_matrix_and_all_query_reads(self):
        seeds = range(121, 123)
        observed = trial(seeds)
        expected = reference.trial(seeds)
        np.testing.assert_allclose(observed, expected, rtol=0., atol=1.e-9)
        for x, y, count in zip(metrics(observed), reference.summaries(expected), (128, 768), strict=True):
            self.assertEqual(len(x), count)
            self.assertEqual(list(x), list(y))
            np.testing.assert_allclose(list(x.values()), list(y.values()), rtol=0., atol=1.e-9)
        with self.assertRaises(ValueError):
            metrics(observed[:, :, :-1])
