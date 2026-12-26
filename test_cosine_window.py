import csv
import io
import unittest

import numpy as np

import linear_read
from centered_read import intervals
from cosine_window import (AGES, FIELDS, LENGTH, METRICS, RHOS, TEST, WIDTHS, aggregate,
                           compare, histories, report, simulate, state_moments)
from mix_read import TEST as PREVIOUS
from readout_strength import chain, trajectories


class CosineWindowTest(unittest.TestCase):
    def test_suffix_and_anchor(self):
        corr = np.arange(1., 11.).reshape(2, 5)
        h = histories(corr, [0, 1, 4, 5])
        np.testing.assert_array_equal(h[0], 0.)
        np.testing.assert_array_equal(h[1, :, :-1], 0.)
        np.testing.assert_array_equal(h[1, :, -1], corr[:, -1])
        np.testing.assert_array_equal(h[2, :, 0], 0.)
        np.testing.assert_array_equal(h[2, :, 1:], corr[:, 1:])
        np.testing.assert_array_equal(h[3], corr)
        with self.assertRaises(ValueError):
            histories(corr, [-1, 6])

    def test_batched_moments(self):
        rng = np.random.default_rng(72024)
        keys = rng.normal(size=(2, 10, 4))
        keys /= np.linalg.norm(keys, axis=-1, keepdims=True)
        corr = rng.uniform(-.6, .6, (2, 9))
        w, cross, cov = state_moments(keys, histories(corr, [0, 3, 9]))
        for j, width in enumerate((0, 3, 9)):
            for b in range(2):
                gram = np.eye(10)
                for i in range(10-width, 10):
                    gram[i, :i] = corr[b, i-1]*gram[i-1, :i]
                    gram[:i, i] = gram[i, :i]
                np.testing.assert_allclose(cross[j, b], gram @ w[b], atol=1e-13)
                np.testing.assert_allclose(cov[j, b], w[b].T @ gram @ w[b], atol=1e-13)

    def test_endpoints_with_identical_state(self):
        rng = np.random.default_rng(72025)
        keys = trajectories(72025, *RHOS, 2, AGES[:1], durations=(LENGTH,))[0, 0]
        corr = rng.uniform(-.4, .4, (2, LENGTH))
        values = np.stack([chain(rng.normal(size=(2, LENGTH+1, 16)), corr) for _ in range(2)])
        weights, local, gain = rng.random((3, 2, 28))
        gain = (gain-.5)/4
        args = keys, values, weights, local, gain
        scores, target = simulate(*args, corr)
        ref = linear_read.simulate(*args, corr)
        zero = linear_read.simulate(*args, np.zeros_like(corr))
        np.testing.assert_allclose(target, ref[5], atol=1e-15)
        np.testing.assert_allclose(target, zero[5], atol=1e-15)
        np.testing.assert_allclose(scores[0], zero[6], atol=1e-15)
        np.testing.assert_allclose(scores[-1], ref[6], atol=1e-15)
        # Changing only the omitted prefix must not affect shorter windows.
        altered = corr.copy()
        altered[:, :-192] *= -1
        other, same = simulate(*args, altered)
        np.testing.assert_array_equal(scores[:3], other[:3])
        np.testing.assert_array_equal(target, same)
        self.assertGreater(np.max(abs(scores[-1]-other[-1])), 1e-14)

    def test_paired_report(self):
        self.assertTrue(set(TEST).isdisjoint(PREVIOUS))
        rng = np.random.default_rng(72026)
        dest = np.column_stack([np.arange(48)%13, np.arange(48)%2,
                                np.arange(48)//2%2, np.arange(48)%4])
        pred = rng.normal(size=(len(WIDTHS), 2, 48))
        target = rng.normal(size=(2, 48))
        terms = pred, target
        v = compare(*terms)
        np.testing.assert_array_equal(v[0, :, FIELDS.index('vs_zero')], 0.)
        np.testing.assert_array_equal(v[-1, :, FIELDS.index('vs_full')], 0.)
        direct = (np.where(pred[2]<0, target, 0.)
                  -np.where(pred[-1]<0, target, 0.)).mean(0)
        np.testing.assert_allclose(v[2, :, FIELDS.index('vs_full')], direct)
        record = dest, terms
        out = io.StringIO()
        report(out, [(13, record), (2, None)])
        row = next(r for r in csv.DictReader(io.StringIO(out.getvalue()))
                   if r['pattern']=='pulse' and r['metric']=='w192_vs_full')
        y = np.r_[aggregate(13, record)[:, 1, METRICS.index('w192_vs_full')], 0., 0.]
        self.assertAlmostEqual(float(row['mean']), y.mean())
        self.assertAlmostEqual(float(row['upper']), intervals(y[:, None])[0, 1])
