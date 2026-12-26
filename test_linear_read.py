import csv
import io
import unittest

import numpy as np

import centered_read as prior
from linear_read import (AGES, METRICS, RHOS, TEST, aggregate, compare, project, report,
                         simulate, state_moments)
from readout_strength import LENGTH, chain, trajectories


class LinearReadTest(unittest.TestCase):
    def test_projection_against_dense_least_squares(self):
        rng = np.random.default_rng(67824)
        keys = rng.normal(size=(2, 23, 5))
        keys[1, :, 3:] = 0.
        keys /= np.linalg.norm(keys, axis=-1, keepdims=True)
        corr = rng.uniform(-.7, .7, size=(1, 2, 22))
        w, cross, cov = state_moments(keys, corr)
        state = rng.normal(size=(2, 2, 5, 6))
        predicted, ranks = project(state, cross, cov, with_rank=True)
        np.testing.assert_array_equal(ranks, [[5, 3]])
        for j in range(2):
            vectors = np.eye(23)
            for i, c in enumerate(corr[0, j], 1):
                vectors[i] = c*vectors[i-1]+np.sqrt(1-c*c)*vectors[i]
            basis = w[j].T @ vectors
            coef = np.linalg.lstsq(basis.T, vectors.T, rcond=1e-6)[0]
            np.testing.assert_allclose(predicted[:, j], coef.T @ state[:, j], atol=1e-12)

    def test_rank_cutoff_and_null_space(self):
        cov = np.diag([1., 1e-14, 0.])
        state = np.eye(3)
        y, rank = project(state, state, cov, with_rank=True)
        self.assertEqual(rank, 1)
        np.testing.assert_array_equal(y, np.diag([1., 0., 0.]))
        np.testing.assert_array_equal(project(state, state, cov*0), 0.)

    def test_replayed_controls_and_ablation(self):
        rng = np.random.default_rng(67825)
        keys = trajectories(67825, *RHOS, 2, AGES[:1], durations=(LENGTH,))[0, 0]
        corr = rng.uniform(-.4, .4, (2, LENGTH))
        values = np.stack([chain(rng.normal(size=(2, LENGTH+1, 16)), corr) for _ in range(2)])
        w, local, gain = rng.random((3, 2, 28))
        gain = (gain-.5)/4
        args = (keys, values, w, local, gain, corr)
        terms = simulate(*args)
        ref = prior.simulate(*args)
        for x, y in zip(terms[:6], ref[:6], strict=True):
            np.testing.assert_allclose(x, y, atol=1e-14)
        gate, power, signal = prior.replay(keys, values)
        anchor = np.zeros((2, 1, 16))
        anchor[:, 0, 0] = 1.
        anchored = np.concatenate([anchor, keys], axis=1)
        p, s = prior.expected(anchored, corr[None])
        cut = slice(1, 1+gate.shape[1])
        only_power = prior.gap(gate, w, local, gain, power, s[:, :, cut])[0]
        np.testing.assert_allclose(only_power, terms[4]+terms[0]-terms[2], atol=1e-14)
        columns, cross, cov = state_moments(anchored, corr[None])
        state = columns.swapaxes(-1, -2) @ values
        estimate = project(state, cross[:, :, cut], cov)
        dot = ((keys[:, :gate.shape[1]] @ state)*estimate).sum(-1)
        only_signal = prior.gap(gate, w, local, gain, p[:, :, cut]+.03**2, dot)[0]
        np.testing.assert_allclose(only_signal, terms[6]-terms[0]+terms[2], atol=1e-14)

    def test_report(self):
        self.assertTrue(set(TEST).isdisjoint(prior.TEST))
        rng = np.random.default_rng(67826)
        dest = np.column_stack([np.arange(48)%13, np.arange(48)%2,
                                np.arange(48)%2, np.arange(48)%4])
        pair = rng.normal(size=(6, 2, 48))
        means = rng.normal(size=(3, 1, 48))
        terms = (*pair[:2], *means, *pair[2:], np.full((1, 48), 12))
        record = dest, terms
        out = io.StringIO()
        report(out, [(13, record)], .4)
        y = aggregate(13, record, .4)[:, 0, METRICS.index('vs_mean')]
        row = next(r for r in csv.DictReader(io.StringIO(out.getvalue()))
                   if r['pattern']=='step' and r['metric']=='vs_mean')
        self.assertAlmostEqual(float(row['mean']), y.mean())
        self.assertAlmostEqual(float(row['upper']), prior.intervals(y[:, None])[0, 1])
        self.assertTrue((compare(.4, *terms)[:, METRICS.index('regret')] >= 0.).all())
        np.testing.assert_array_equal(aggregate(3, None, .4), 0.)
