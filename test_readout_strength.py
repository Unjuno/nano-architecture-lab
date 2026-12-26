import csv
import io
import unittest

import numpy as np

from conditional_gate import columns
from readout_strength import (AGES, COUNT, FIELDS, KEEP, LENGTH, PULSE, RHOS, aggregate,
                              chain, compare, intervals, power_score, replay, report,
                              simulate, trajectories)


class ReadoutTest(unittest.TestCase):
    def test_replay_against_state_columns(self):
        rng = np.random.default_rng(56800)
        keys = trajectories(56800, *RHOS, 2, AGES[:1], durations=(PULSE,))[0, 0]
        corr = rng.uniform(-.4, .4, (2, LENGTH))
        values = np.stack([chain(rng.normal(size=(2, LENGTH+1, 16)), corr) for _ in range(2)])
        g, power, signal = replay(keys, values)
        anchor = np.zeros((2, 1, 16))
        anchor[:, 0, 0] = 1.
        w = columns(np.concatenate([anchor, keys], axis=1))
        n = LENGTH-KEEP-1
        reads = keys[:, :n] @ (w.swapaxes(-1, -2) @ values)
        np.testing.assert_allclose(power, (reads**2).sum(-1)+.03**2, atol=1e-13)
        np.testing.assert_allclose(signal, (reads*values[:, :, 1:n+1]).sum(-1), atol=1e-13)
        weights, local, gain = rng.random((3, 2, 28))
        gain = (gain-.5)/4
        score, recent, longer, linear, q, full = simulate(keys, values, weights, local, gain)
        def loss(t):
            m = local+t*gain
            amp = g*np.repeat(m, 24, axis=-1)[:, 1:]
            return ((amp**2*power-2*amp*signal)*np.repeat(weights, 24, axis=-1)[:, 1:]).sum(-1)/LENGTH
        np.testing.assert_allclose(full, loss(1.)-loss(0.), atol=1e-15)
        np.testing.assert_allclose(1.5*linear+2.25*q, loss(1.5)-loss(0.), atol=1e-15)

        # Compute the target cross term directly, independently of the power score.
        flags = score < 0
        delta = (flags.astype(float)-flags[::-1])*1.5
        signed = np.repeat(weights*gain, 24, axis=-1)[:, 1:]
        target = -(delta*(g*signed*signal).sum(-1)).mean(0)/LENGTH
        y = compare(score, recent, longer, linear, q, full)
        np.testing.assert_allclose(y[:, -1], target, atol=1e-15)

    def test_pair_decomposition_and_order(self):
        rng = np.random.default_rng(56801)
        score, linear, q = rng.normal(size=(3, 2, 20))
        flags = rng.random(20) > .5
        y = compare(score, flags, ~flags, linear, q, linear+q)
        z = compare(score[::-1], flags, ~flags, linear[::-1], q[::-1], (linear+q)[::-1])
        np.testing.assert_allclose(y, z)
        np.testing.assert_allclose(y[:, 3], y[:, -1]+y[:, -2])
        self.assertTrue((y[:, -2] <= 0.).all())
        self.assertTrue((y[y[:, 2]==0, 3]==0.).all())
        self.assertTrue((y[:, 2]>0).any())

    def test_unit_reference_and_signed_change(self):
        gate = np.ones((1, LENGTH-KEEP-1))
        local = np.ones((1, 28))
        w = np.ones_like(local)
        p = np.stack([gate, gate*2])
        self.assertEqual(power_score(p, gate, w, local, .1*w)[0, 0], 0.)
        self.assertGreater(power_score(p, gate, w, local, .1*w)[1, 0], 0.)
        self.assertLess(power_score(p, gate, w, local, -.1*w)[1, 0], 0.)

    def test_seed_aggregation(self):
        rng = np.random.default_rng(56802)
        dest = np.array([[0, 1, 0, 2], [0, 1, 0, 2], [3, 0, 0, 1]])
        s, l, q = rng.normal(size=(3, 2, 3))
        flags = s[0] < 0
        y = aggregate(10, (dest, (s, flags, ~flags, l, q, l+q)))
        self.assertAlmostEqual(y[0, 1, 0, 2, 0], 2/COUNT)
        np.testing.assert_array_equal(y[4:], aggregate(6, None))
        out = io.StringIO()
        report(out, y)
        row = next(r for r in csv.DictReader(io.StringIO(out.getvalue()))
                   if r['before']=='both' and r['pattern']=='step' and r['age']=='all')
        for key in ('vs_swap', 'vs_full'):
            sample = y[:, :, 0, :, FIELDS.index(key)].mean((1, 2))
            self.assertAlmostEqual(float(row[key]), sample.mean())
            self.assertAlmostEqual(float(row[key+'_lower']), intervals(sample[:, None])[0, 0])
