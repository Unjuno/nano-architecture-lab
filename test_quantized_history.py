import csv
import io
import unittest

import numpy as np

import cosine_window as original
from centered_read import intervals
from quantized_history import (AGES, BITS, FIELDS, LENGTH, METRICS, MODES, RHOS, TEST,
                               WINDOW, aggregate, compare, pack, report, simulate,
                               unpack, variants)
from readout_strength import chain, trajectories
from split_moments import TEST as PREVIOUS


class QuantizedHistoryTest(unittest.TestCase):
    def test_packing_and_edges(self):
        for bits in BITS:
            x = np.linspace(-1, 1, 3*WINDOW).reshape(3, WINDOW)
            encoded = pack(x, bits)
            self.assertEqual(encoded.nbytes, 3*WINDOW*bits//8)
            decoded = unpack(encoded, bits)
            self.assertLessEqual(np.max(abs(decoded-x)), 1/(1 << bits))
            self.assertEqual(len(np.unique(decoded)), 1 << bits)
            np.testing.assert_array_equal(pack(decoded, bits), encoded)
        symbols = np.tile([-1., -.5, 0., 1.], WINDOW//4)
        np.testing.assert_array_equal(pack(symbols, 2), 0b11100100)
        for invalid in (1.1, np.nan):
            with self.assertRaises(ValueError):
                pack(np.full(WINDOW, invalid), 2)
        with self.assertRaises(ValueError):
            unpack(np.zeros(47, dtype=np.uint8), 2)

    def test_boundaries(self):
        corr = np.random.default_rng(74424).uniform(-.8, .8, (2, LENGTH))
        full, exact, drop, *quantized = variants(corr)
        np.testing.assert_array_equal(full, corr)
        for recent, count in [(exact, 2*WINDOW), (drop, WINDOW)]:
            np.testing.assert_array_equal(recent[:, :-count], 0.)
            np.testing.assert_array_equal(recent[:, -count:], corr[:, -count:])
        for q, bits in zip(quantized, BITS, strict=True):
            np.testing.assert_array_equal(q[:, :-2*WINDOW], 0.)
            np.testing.assert_array_equal(q[:, -WINDOW:], corr[:, -WINDOW:])
            old = slice(-2*WINDOW, -WINDOW)
            self.assertLessEqual(abs(q[:, old]-corr[:, old]).max(), 2.**-bits)

    def test_reference_paths(self):
        rng = np.random.default_rng(74425)
        keys = trajectories(74425, *RHOS, 1, AGES[:1], durations=(LENGTH,))[0, 0]
        corr = rng.uniform(-.4, .4, (1, LENGTH))
        values = np.stack([chain(rng.normal(size=(1, LENGTH+1, 16)), corr) for _ in range(2)])
        w, local, gain = rng.random((3, 1, 28))
        args = keys, values, w, local, (gain-.5)/4, corr
        pred, target = simulate(*args)
        ref, truth = original.simulate(*args)
        np.testing.assert_array_equal(target, truth)
        np.testing.assert_allclose(pred[:3], ref[[-1, 3, 2]], atol=1e-15, rtol=1e-12)

    def test_paired_flip_and_loss(self):
        self.assertTrue(set(TEST).isdisjoint(PREVIOUS))
        rng = np.random.default_rng(74426)
        dest = np.column_stack([np.arange(48)%13, np.arange(48)%2,
                                np.arange(48)//2%2, np.arange(48)%4])
        pred = rng.normal(size=(len(MODES), 2, 48))
        target = rng.normal(size=(2, 48))
        record = dest, (pred, target)
        y = compare(pred, target)[MODES.index('q2')]
        f = pred < 0
        flips = (f[4] != f[1]).astype(float)-(f[2] != f[1])
        np.testing.assert_array_equal(y[:, FIELDS.index('flips_vs_drop_exact')], flips.mean(0))
        loss = np.where(f[4], target, 0.)-np.where(f[0], target, 0.)
        np.testing.assert_allclose(y[:, FIELDS.index('vs_full')], loss.mean(0))
        out = io.StringIO()
        report(out, [(13, record), (2, None)])
        row = next(r for r in csv.DictReader(io.StringIO(out.getvalue()))
                   if r['pattern']=='pulse' and r['metric']=='q2_flips_vs_drop_exact')
        v = np.r_[aggregate(13, record)[:, 1, METRICS.index(row['metric'])], 0., 0.]
        self.assertAlmostEqual(float(row['mean']), v.mean())
        self.assertAlmostEqual(float(row['upper']), intervals(v[:, None])[0, 1])
