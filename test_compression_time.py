"""Tests of the conditional terminal objective, phase attribution and cross-checks."""
import unittest

import numpy as np

from compression_time import MODES, TEST, attribution, metrics, trial
from dated_rank import MODES as PRIOR, trial as previous
from examples.terminal_flip import run
from query_moments import Archive, StateMoments
from terminal_cost import TerminalCost, weighted_history
from tools import verify_compression_time as reference


class CompressionTimeTest(unittest.TestCase):
    def test_reversing_the_unobserved_correlation(self):
        for r in (-.9, .9):
            data, parts = run(r)
            expected = np.array([1./1.425, 1./1.125, (1.+.2*r)/1.4])
            np.testing.assert_allclose(data[:, 0], expected, atol=1.e-13, rtol=0.)
            np.testing.assert_allclose(data[:, 1], 1.+(1.-expected)**2+.4*expected**2-.4*r*expected)
            self.assertGreater(parts[0], 0.)
            self.assertLess(data[2, 1], min(data[:2, 1]))
            self.assertLess(r*(data[1, 1]-data[0, 1]), 0.)
            self.assertAlmostEqual(parts.sum(), data[1, 1]-data[0, 1])

    def test_actual_error_geometry_for_nonzero_state(self):
        rng = np.random.default_rng(248)
        n, d, p = 5, 4, 7
        state = rng.normal(size=(n, d, p))
        v = np.eye(p)
        k = rng.normal(size=(n, p, d))
        k /= np.linalg.norm(k, axis=-1, keepdims=True)
        alpha, r = .84, -.35
        u = k[:, :p-1].transpose(0, 2, 1) @ v[:-1]
        x = StateMoments(state @ state.transpose(0, 2, 1), state @ v[-2])
        a = Archive(u @ u.transpose(0, 2, 1), state @ u.transpose(0, 2, 1), u @ v[-2], p-1)
        m, key = k[:, 0], k[:, -1]
        cost = TerminalCost.from_history(x, a, key, m, alpha=alpha, corr=r)
        best = cost.direction()
        np.testing.assert_allclose(np.sum(m*best, 1), 0., atol=1.e-12, rtol=0.)

        def actual(z):
            # Average both signs of an innovation orthogonal to the most recent value.
            total = np.zeros(n)
            for sign in (-1., 1.):
                target = v.copy()
                target[-1] = r*v[-2]+sign*np.sqrt(1.-r*r)*v[-1]
                residual = target[-1]-alpha*(key[:, None] @ state)[:, 0]
                end = alpha*state+z[:, :, None]*residual[:, None, :]
                errors = np.sum((k @ end-target)**2, -1)
                total += .5*(errors[:, -1]+errors[:, :-1].mean(1))
            return total

        for z in (np.zeros_like(key), key-m*np.sum(m*key, 1, keepdims=True), best*.75):
            gap = actual(z)-actual(best)
            self.assertGreater(gap.min(), 0.)
            np.testing.assert_allclose(gap, cost.error(z)-cost.error(best), atol=1.e-12, rtol=0.)
            np.testing.assert_allclose(gap, cost.excess(z, best), atol=1.e-12, rtol=0.)

    def test_invalid_history_and_zero_energy(self):
        x = np.array([[1., 0.]])
        zero = Archive.empty(1, 2)
        state = StateMoments.empty(1, 2)
        one = zero.append(x, x)
        seven = weighted_history(one, one)
        self.assertEqual(seven.count, 7)
        np.testing.assert_array_equal(seven.gram, 7.*one.gram)
        for copies in (0, -1, 1.5, True):
            with self.assertRaises(ValueError):
                weighted_history(one, zero, copies)
        exact = state.advance(x, x, alpha=1., corr=0.)
        for source, archive, r in ((state, zero, 1.), (exact, one, 1.), (state, one, 2.)):
            with self.assertRaises(ValueError):
                TerminalCost.from_history(source, archive, x, x, alpha=1., corr=r)

    def test_reallocate_pair_and_triple_effects(self):
        rows = {}
        for name in MODES:
            if name[-1] != 'X':
                i, j, k = [int(a == 'B') for a in name]
                rows[name] = np.array([2*i-6*j*k+12*i*j*k, 4*j+8*i*k])
        expected = [[6, 1, 1], [4, 4, 4]]
        np.testing.assert_allclose(attribution(rows), expected)
        actual = np.stack(reference.shares(np.column_stack(list(rows.values()))), 1)
        np.testing.assert_allclose(actual, expected)

    def test_earlier_unswitched_paths_and_independent_evaluation(self):
        seeds = range(1041, 1044)
        panel, parts = trial(seeds)
        old = previous(seeds)
        for name, before in [('AAA', 'P'), ('BBB', 'P8')]:
            np.testing.assert_allclose(panel[:, :, MODES.index(name), :5],
                                       old[:, :, PRIOR.index(before)][:, :, [0, 1, 2, 4, 3]],
                                       rtol=0., atol=1.e-11)
        self.assertEqual(TEST, reference.SEEDS)
        checked = reference.trial(seeds)
        primary, desc = metrics(panel, parts)
        self.assertEqual((len(primary), len(desc)), (112, 336))
        for ours, direct in zip((primary, desc), reference.summaries(*checked), strict=True):
            self.assertEqual(list(ours), list(direct))
            np.testing.assert_allclose(list(ours.values()), list(direct.values()), atol=1.e-9, rtol=0.)
        with self.assertRaises(ValueError):
            metrics(panel[..., :3], parts)
