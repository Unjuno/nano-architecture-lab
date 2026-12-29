"""Checks for repeated protected writes, metrics and the key-history stability bound."""
import unittest

import numpy as np

from guarded_sequence import archive_error, metrics, trial
from guarded_tradeoff import trial as single
from guarded_write import metric, optimal
from key_history import KeyHistory
from tools import verify_guarded_sequence as reference


def unit(x):
    return x/np.linalg.norm(x, axis=-1, keepdims=True)


def squared_norm(cost, e):
    return np.sum(e*(cost @ e), axis=(1, 2))


class SequenceTest(unittest.TestCase):
    def test_growing_moment_excludes_the_anchor(self):
        rng = np.random.default_rng(702)
        keys = unit(rng.normal(size=(12, 18, 8)))
        history = KeyHistory.collect(keys[:, :11])
        for t in range(11, 18):
            np.testing.assert_allclose(history.cost(), metric(keys[:, :t].swapaxes(1, 2)),
                                       rtol=0., atol=1.e-14)
            self.assertEqual(history.count, t)
            history = history.append(keys[:, t])
        np.testing.assert_allclose(history.cost(), KeyHistory.collect(keys).cost(), atol=1.e-14)
        with self.assertRaises(ValueError):
            KeyHistory.collect(keys[:, :0])
        with self.assertRaises(ValueError):
            KeyHistory.collect(keys*2.)
        with self.assertRaises(ValueError):
            history.append(keys[:, 0, :-1])
        with self.assertRaises(ValueError):
            history.append(keys[:, 0]*np.nan)

    def test_constraint_and_pre_update_metric(self):
        rng = np.random.default_rng(703)
        m = unit(rng.normal(size=(8, 5)))
        state = rng.normal(size=(8, 5, 11))
        history = KeyHistory.collect(unit(rng.normal(size=(8, 3, 5))))
        target = m[:, None] @ state
        for i in range(60):
            k = m if not i else unit(rng.normal(size=(8, 5)))
            v = unit(rng.normal(size=(8, 11)))
            expected = optimal(k, m, history.cost())
            step, history = history.write(state, k, v, m, alpha=.98)
            self.assertEqual(history.count, 4+i)
            np.testing.assert_allclose(step.direction, expected, rtol=0., atol=1.e-14)
            state = step.state
            np.testing.assert_allclose(m[:, None] @ state, target*.98**(1+i), rtol=0., atol=1.e-13)

    def test_transport_of_perturbations(self):
        rng = np.random.default_rng(704)
        n, d, p = 10, 16, 7
        m = unit(rng.normal(size=(n, d)))
        start = rng.normal(size=(n, d, p))
        difference = rng.normal(size=(n, d, p))
        difference -= m[:, :, None]*(m[:, None] @ difference)
        base = KeyHistory.collect(unit(rng.normal(size=(n, 1, d))))
        for rolling in (True, False):
            h = base
            a, b = start, start+difference
            for i in range(48):
                key = unit(rng.normal(size=(n, d)))
                v = unit(rng.normal(size=(n, p)))
                cost = h.cost()
                first, new = h.write(a, key, v, m, alpha=.995)
                second, _ = h.write(b, key, v, m, alpha=.995)
                error = b-a
                a, b = first.state, second.state
                if rolling:
                    h = new
                residual = (b-a)/.995
                before = squared_norm(cost, error)
                after = squared_norm(h.cost(), residual)
                self.assertTrue((after <= before+1.e-13).all())
                self.assertTrue((np.linalg.norm((b-a), axis=(1, 2)) <=
                                 7.*.995**(1+i)*np.linalg.norm(difference, axis=(1, 2))).all())
                c = np.sum(first.direction*key, 1)
                scale = (2.-c)*(1.-c)
                norm = np.sum((key[:, None] @ error)**2, (1, 2))
                np.testing.assert_allclose(squared_norm(cost, residual),
                                           before-scale*norm, rtol=0., atol=1.e-13)

    def test_archived_errors_are_direct_query_errors(self):
        rng = np.random.default_rng(705)
        k = unit(rng.normal(size=(5, 10, 8)))
        v = unit(rng.normal(size=(5, 10, 11)))
        states = rng.normal(size=(5, 6, 8, 11))
        direct = np.sum((k[:, None] @ states-v[:, None])**2, 3).mean(2)
        estimated = archive_error(states, KeyHistory.collect(k), k.swapaxes(1, 2) @ v)
        np.testing.assert_allclose(estimated, direct, rtol=0., atol=1.e-13)

    def test_paired_summaries_and_one_step_replication(self):
        seeds = range(195, 198)
        observed = trial(seeds)
        old = single(seeds)
        # Lag 1 agrees with experiment 231 for the six shared methods.
        np.testing.assert_allclose(observed[:, :, 0, [0, 1, 2, 3, 4, 6], :4],
                                   old[:, 2:6, [0, 2, 3, 4, 5, 6], :4],
                                   rtol=0., atol=1.e-11)
        np.testing.assert_array_equal(observed[:, :, 0, 4], observed[:, :, 0, 5])
        second = reference.trial(seeds)
        np.testing.assert_allclose(observed, second, rtol=0., atol=1.e-9)
        for left, right, size in zip(metrics(observed), reference.summaries(second),
                                     (124, 784), strict=True):
            self.assertEqual(len(left), size)
            self.assertEqual(list(left), list(right))
            np.testing.assert_allclose(list(left.values()), list(right.values()), rtol=0., atol=1.e-9)
        with self.assertRaises(ValueError):
            metrics(observed[:, :-1])
