import csv
import io
import unittest

import numpy as np

import amplitude_layout as original
from centered_read import intervals
from layout_cost import TEST as PREVIOUS
from layout_midpoint import (AGES, METRICS, MID, RHOS, STRONG, TEST, WEAK, aggregate,
                             compare, report, simulate)
from readout_strength import LENGTH, chain, trajectories


class MidpointTest(unittest.TestCase):
    def test_direct_loss_and_decomposition(self):
        rng = np.random.default_rng(81024)
        pred = rng.normal(size=(2, 2, 48))
        linear = rng.normal(size=(2, 48))
        q = rng.random((2, 48))
        values = compare(pred, linear, q)
        def metric(key):
            return values[:, METRICS.index(key)]
        a, b = np.where(pred < 0, STRONG, WEAK)
        split = a != b
        def loss(t):
            return t*linear+t**2*q
        chosen = loss(np.where(split, MID, a))
        for name, other in [('early', loss(a)), ('recent', loss(b)), ('always_mid', loss(MID)),
                            ('random', (loss(a)+loss(b))/2),
                            ('best_endpoint', np.minimum(loss(a), loss(b))),
                            ('swapped_mask', loss(np.where(split[::-1], MID, a)))]:
            np.testing.assert_allclose(metric('vs_'+name), (chosen-other).mean(0), atol=1e-14)
        np.testing.assert_allclose(metric('vs_early'), -metric('half_gap')-metric('curvature_gain'),
                                   atol=1e-14)
        np.testing.assert_allclose(metric('vs_recent'), metric('half_gap')-metric('curvature_gain'),
                                   atol=1e-14)

    def test_tie_and_agreement(self):
        pred = np.zeros((2, 2, 5))
        pred[0, :, :2] = -1.
        pred[:, :, -1] = -1.
        q = np.ones((2, 5))
        q[:, 1] = 0.
        y = compare(pred, -2*MID*q, q)
        np.testing.assert_array_equal(y[:, METRICS.index('beats_both')], [1, 0, 0, 0, 0])
        np.testing.assert_array_equal(y[:, METRICS.index('disagree')], [1, 1, 0, 0, 0])
        np.testing.assert_array_equal(y[2:, METRICS.index('vs_random')], 0.)

    def test_state_replay_and_original_gaps(self):
        rng = np.random.default_rng(81025)
        keys = trajectories(81025, *RHOS, 1, AGES[:1], durations=(LENGTH,))[0, 0]
        corr = rng.uniform(-.5, .5, (1, LENGTH))
        values = np.stack([chain(rng.normal(size=(1, LENGTH+1, 16)), corr) for _ in range(2)])
        w, local, gain = rng.random((3, 1, 28))
        args = keys, values, w, local, (gain-.5)/4, corr
        levels = (.28, .23, .35)
        pred, linear, q = simulate(*args, codebook=levels)
        ref, target, _ = original.simulate(*args, codebook=levels)
        np.testing.assert_allclose(pred, ref[-2:], atol=1e-15)
        np.testing.assert_allclose(target, (STRONG-WEAK)*(linear+2*MID*q), atol=1e-15)
        self.assertTrue((q >= 0.).all())

    def test_report(self):
        self.assertTrue(set(TEST).isdisjoint(set(PREVIOUS)|set(original.TEST)))
        rng = np.random.default_rng(81026)
        dest = np.column_stack([np.arange(48)%13, np.arange(48)%2,
                                np.arange(48)//2%2, np.arange(48)%4])
        record = dest, (rng.normal(size=(2, 2, 48)), rng.normal(size=(2, 48)),
                        rng.random((2, 48)))
        out = io.StringIO()
        report(out, [(13, record), (2, None)])
        row = next(r for r in csv.DictReader(io.StringIO(out.getvalue()))
                   if r['pattern']=='pulse' and r['metric']=='vs_recent')
        y = np.r_[aggregate(13, record)[:, 1, METRICS.index('vs_recent')], 0., 0.]
        self.assertAlmostEqual(float(row['mean']), y.mean())
        self.assertAlmostEqual(float(row['upper']), intervals(y[:, None])[0, 1])
