import csv
import io
import unittest

import numpy as np

import sign_history as prior
from block_amplitude import (BLOCK, LENGTH, METRICS, MODES, OLD, TEST, TRAIN, WINDOW,
                             aggregate, compare, decode, encode, fit, report, variants)
from centered_read import intervals


class BlockAmplitudeTest(unittest.TestCase):
    def test_global_optimum(self):
        rng = np.random.default_rng(77424)
        x = rng.uniform(-.9, .9, (7, WINDOW))
        shared, low, high = fit(x)
        self.assertAlmostEqual(shared, abs(x).mean())
        blocks = np.sort(abs(x).reshape(-1, BLOCK).mean(1))
        risks = [((blocks[:i]-blocks[:i].mean())**2).sum()
                 +((blocks[i:]-blocks[i:].mean())**2).sum() for i in range(1, len(blocks))]
        self.assertAlmostEqual(min(risks), np.minimum((blocks-low)**2, (blocks-high)**2).sum())
        with self.assertRaises(ValueError):
            fit(np.zeros((3, WINDOW)))

    def test_packed_layout_and_rotation(self):
        levels = (.25, .125, .375)
        x = np.repeat([.125, -.375, .25, .375, .125, .125, -.375, -.125], BLOCK)
        payload = encode(x, levels)
        self.assertEqual(payload.nbytes, 25)
        self.assertEqual(payload[-1], 0b01001010)
        restored = decode(payload, levels)
        rotated = decode(payload, levels, rotate=True)
        np.testing.assert_array_equal(np.sign(restored), np.sign(x))
        np.testing.assert_array_equal(np.sign(rotated), np.sign(x))
        np.testing.assert_array_equal(abs(rotated), np.roll(abs(restored), 4*BLOCK))
        np.testing.assert_array_equal(encode(restored, levels), payload)
        with self.assertRaises(ValueError):
            decode(payload[:-1], levels)

    def test_shared_reference(self):
        self.assertTrue(set(TEST).isdisjoint(set(TRAIN)|set(prior.TEST)))
        rng = np.random.default_rng(77425)
        corr = rng.uniform(-.8, .8, (5, LENGTH))
        levels = fit(corr[:, OLD])
        data = variants(corr, levels)
        ref = prior.variants(corr, levels[0])
        np.testing.assert_array_equal(data[[0, 1, 2, 5]], ref[[0, 1, 4, 5]])
        np.testing.assert_array_equal(data[3:5, :, -WINDOW:], ref[:2, :, -WINDOW:])
        np.testing.assert_array_equal(data[3:5, :, :-2*WINDOW], 0.)

    def test_paired_report(self):
        rng = np.random.default_rng(77426)
        dest = np.column_stack([np.arange(48)%13, np.arange(48)%2,
                                np.arange(48)//2%2, np.arange(48)%4])
        pred = rng.normal(size=(len(MODES), 2, 48))
        target = rng.normal(size=(2, 48))
        errors = rng.random((4, 48))
        record = dest, (pred, target, errors)
        values = compare(*record[1])
        for i in (2, 4, 5):
            diff = np.where(pred[3]<0, target, 0.)-np.where(pred[i]<0, target, 0.)
            np.testing.assert_allclose(values[:, METRICS.index('vs_'+MODES[i])], diff.mean(0))
            np.testing.assert_allclose(values[:, METRICS.index('mse_vs_'+MODES[i])],
                                       errors[1]-errors[i-2])
        out = io.StringIO()
        report(out, [(13, record), (2, None)])
        row = next(r for r in csv.DictReader(io.StringIO(out.getvalue()))
                   if r['pattern']=='pulse' and r['metric']=='flips_vs_shared')
        y = np.r_[aggregate(13, record)[:, 1, METRICS.index(row['metric'])], 0., 0.]
        self.assertAlmostEqual(float(row['mean']), y.mean())
        self.assertAlmostEqual(float(row['upper']), intervals(y[:, None])[0, 1])
