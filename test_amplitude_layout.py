import csv
import io
import unittest

import numpy as np

import block_amplitude as prior
from amplitude_layout import (LENGTH, METRICS, MODES, OLD, TEST, WINDOW, aggregate,
                              compare, decode_half, encode_half, read_levels, report, variants)
from centered_read import intervals


class AllocationTest(unittest.TestCase):
    def test_byte_layout(self):
        levels = (.25, .125, .375)
        x = np.repeat([.125, -.375, .25, .375, .125, .125, -.375, -.125], 12)
        for recent in (False, True):
            old = np.r_[-x, x] if recent else np.r_[x, -x]
            payload = encode_half(old, levels, recent)
            self.assertEqual(payload.nbytes, 25)
            self.assertEqual(payload[-1], 0b01001010)
            decoded = decode_half(payload, levels, recent)
            np.testing.assert_array_equal(np.sign(decoded), np.sign(old))
            selected, shared = np.split(abs(decoded), 2)
            if recent:
                selected, shared = shared, selected
            np.testing.assert_array_equal(shared, .25)
            np.testing.assert_array_equal(selected, np.where(abs(x)>.25, .375, .125))
            with self.assertRaises(ValueError):
                decode_half(payload[:-1], levels, recent)

    def test_frozen_controls(self):
        levels = read_levels(io.StringIO('shared,low,high\n.28,.23,.35\n'))
        x = np.random.default_rng(78624).uniform(-.9, .9, (5, LENGTH))
        ref = prior.variants(x, levels)
        data = variants(x, levels)
        np.testing.assert_array_equal(data[:4], ref[:4])
        for half in data[4:]:
            np.testing.assert_array_equal(half[:, -WINDOW:], x[:, -WINDOW:])
            np.testing.assert_array_equal(half[:, :-2*WINDOW], 0.)
        a, b = np.split(data[2, :, OLD], 2, axis=-1)
        np.testing.assert_array_equal(data[4, :, OLD][:, 96:], b)
        np.testing.assert_array_equal(data[5, :, OLD][:, :96], a)

    def test_time_reversal(self):
        levels = (.28, .23, .35)
        old = np.random.default_rng(78625).uniform(-.9, .9, (4, WINDOW))
        def restored(x, recent):
            return decode_half(encode_half(x, levels, recent), levels, recent)
        np.testing.assert_array_equal(restored(old, True), restored(old[:, ::-1], False)[:, ::-1])

    def test_paired_contrasts(self):
        self.assertTrue(set(TEST).isdisjoint(set(prior.TRAIN)|set(prior.TEST)))
        rng = np.random.default_rng(78626)
        dest = np.column_stack([np.arange(48)%13, np.arange(48)%2,
                                np.arange(48)//2%2, np.arange(48)%4])
        pred = rng.normal(size=(len(MODES), 2, 48))
        target = rng.normal(size=(2, 48))
        errors = rng.random((4, 48))
        record = dest, (pred, target, errors)
        values = compare(*record[1])
        for i in range(2, 5):
            diff = np.where(pred[-1]<0, target, 0.)-np.where(pred[i]<0, target, 0.)
            np.testing.assert_allclose(values[:, METRICS.index('vs_'+MODES[i])], diff.mean(0))
            flips = ((pred < 0) != (pred[1] < 0)).astype(float)
            np.testing.assert_allclose(values[:, METRICS.index('flips_vs_'+MODES[i])],
                                       (flips[-1]-flips[i]).mean(0))
            np.testing.assert_allclose(values[:, METRICS.index('mse_vs_'+MODES[i])],
                                       errors[-1]-errors[i-2])
        out = io.StringIO()
        report(out, [(13, record), (2, None)])
        row = next(r for r in csv.DictReader(io.StringIO(out.getvalue()))
                   if r['pattern']=='pulse' and r['metric']=='vs_uniform')
        y = np.r_[aggregate(13, record)[:, 1, METRICS.index('vs_uniform')], 0., 0.]
        self.assertAlmostEqual(float(row['mean']), y.mean())
        self.assertAlmostEqual(float(row['upper']), intervals(y[:, None])[0, 1])
