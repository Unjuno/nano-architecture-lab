import csv
import io
import unittest

import numpy as np

import cosine_window as previous
from centered_read import intervals
from readout_strength import chain, trajectories
from split_moments import (AGES, FIELDS, LENGTH, METRICS, RHOS, TEST, aggregate,
                           compare, factorial, report, simulate)


class SplitMomentsTest(unittest.TestCase):
    def test_separate_inputs_and_replication(self):
        rng = np.random.default_rng(73224)
        keys = trajectories(73224, *RHOS, 1, AGES[:1], durations=(LENGTH,))[0, 0]
        corr = rng.uniform(-.6, .6, (1, LENGTH))
        values = np.stack([chain(rng.normal(size=(1, LENGTH+1, 16)), corr) for _ in range(2)])
        weights, local, gain = rng.random((3, 1, 28))
        gain = (gain-.5)/4
        args = keys, values, weights, local, gain, corr
        pred, target = simulate(*args)
        prior, truth = previous.simulate(*args)
        np.testing.assert_array_equal(target, truth)
        np.testing.assert_allclose(pred[[0, 3, 6]], prior[[-1, 2, 3]], atol=1e-15)
        # Independent check with separate moment calls and an SVD pseudoinverse.
        anchor = np.zeros((1, 1, 16))
        anchor[0, 0, 0] = 1.
        anchored = np.concatenate([anchor, keys], axis=1)
        gate, power, _ = previous.replay(keys, values)
        w, h, c = previous.state_moments(anchored, corr[None])
        state = w.swapaxes(-1, -2) @ values
        n = gate.shape[1]
        reads = keys[:, :n] @ state
        for i, width in [(1, 192), (4, 384)]:
            short = corr.copy()
            short[:, :-width] = 0.
            _, hs, cs = previous.state_moments(anchored, short[None])
            for index, cross, cov in [(i, h, cs), (i+1, hs, c)]:
                estimate = cross[:, :, 1:n+1] @ np.linalg.pinv(cov, rcond=1e-12) @ state
                dot = (estimate*reads).sum(-1)
                expected = previous.gap(gate, weights, local, gain, power, dot)[0]
                np.testing.assert_allclose(pred[index], expected, atol=1e-14, rtol=1e-10)

    def test_interaction(self):
        self.assertEqual(factorial([2, 3, 9]), (2, 3, 9, -1, 4, 6, 7))
        self.assertEqual(factorial([2, 3, 5])[4], 0)

    def test_direct_gaps(self):
        rng = np.random.default_rng(73225)
        pred = rng.normal(size=(7, 2, 32))
        target = rng.normal(size=(2, 32))
        result = compare(pred, target)
        losses = np.where(pred < 0, target, 0.).mean(1)
        for j, i in enumerate((1, 4)):
            interaction = losses[i+2]-losses[i]-losses[i+1]+losses[0]
            np.testing.assert_allclose(result[:, j, FIELDS.index('interaction')],
                                       interaction, atol=1e-14)
            np.testing.assert_allclose(result[:, j, FIELDS.index('C_minus_h')],
                                       losses[i]-losses[i+1], atol=1e-14)

    def test_paired_report(self):
        self.assertTrue(set(TEST).isdisjoint(previous.TEST))
        rng = np.random.default_rng(73226)
        dest = np.column_stack([np.arange(48)%13, np.arange(48)%2,
                                np.arange(48)//2%2, np.arange(48)%4])
        record = dest, (rng.normal(size=(7, 2, 48)), rng.normal(size=(2, 48)))
        out = io.StringIO()
        report(out, [(13, record), (2, None)])
        row = next(r for r in csv.DictReader(io.StringIO(out.getvalue()))
                   if r['pattern']=='pulse_minus_step' and r['metric']=='w192_both')
        data = aggregate(13, record)[:, :, METRICS.index('w192_both')]
        diff = np.r_[data[:, 1]-data[:, 0], 0., 0.]
        self.assertAlmostEqual(float(row['mean']), diff.mean())
        self.assertAlmostEqual(float(row['upper']), intervals(diff[:, None])[0, 1])
