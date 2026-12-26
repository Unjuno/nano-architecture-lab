import csv
import io
import unittest
from unittest.mock import patch

import numpy as np

import quantized_history as previous
from centered_read import intervals
from sign_history import (LENGTH, METRICS, MODES, OLD, TEST, TRAIN, WINDOW, aggregate,
                          compare, fit, pack, report, statistics, train, unpack, variants)


class SignHistoryTest(unittest.TestCase):
    def test_empty_proposals(self):
        empty = np.empty((0, WINDOW))
        for bits in previous.BITS:
            encoded = pack(empty, bits)
            self.assertEqual(encoded.shape, (0, WINDOW*bits//8))
            self.assertEqual(unpack(encoded, bits).shape, empty.shape)
        v = statistics(np.empty((0, LENGTH)))
        np.testing.assert_array_equal(v, 0.)
        with self.assertRaises(ValueError):
            fit(v[None])

    def test_shared_weight_and_deletions(self):
        rng = np.random.default_rng(76224)
        samples = [rng.uniform(-.8, .8, (i%3+1, LENGTH)) for i in range(12)]
        out = io.StringIO()
        with patch('sign_history.candidates', side_effect=[(None, x) for x in samples]):
            learned = train(out, None, None, None, range(len(samples)))
        old = np.concatenate(samples)[:, OLD]
        self.assertAlmostEqual(learned, abs(old).mean())
        row = next(csv.DictReader(io.StringIO(out.getvalue())))
        self.assertAlmostEqual(float(row['mse_learned']), ((abs(old)-learned)**2).mean())
        loo = [abs(np.concatenate(samples[:i]+samples[i+1:])[:, OLD]).mean()
               for i in range(len(samples))]
        self.assertAlmostEqual(float(row['loo_min']), min(loo))
        self.assertAlmostEqual(float(row['loo_max']), max(loo))

    def test_identical_payload_and_controls(self):
        corr = np.random.default_rng(76225).uniform(-.9, .9, (3, LENGTH))
        before = previous.variants(corr)
        current = variants(corr, .28)
        np.testing.assert_array_equal(current[[0, 1, 2, 3, 5]], before[:5])
        np.testing.assert_array_equal(current[4, :, OLD], np.where(corr[:, OLD] < 0, -.28, .28))
        np.testing.assert_array_equal(current[4, :, -WINDOW:], corr[:, -WINDOW:])
        np.testing.assert_array_equal(current[4, :, :-2*WINDOW], 0.)
        np.testing.assert_array_equal(variants(corr, .5)[4], before[3])
        np.testing.assert_array_equal(variants(corr, 0.)[4], before[2])
        self.assertEqual(pack(corr[:, OLD], 1).nbytes, 3*24)
        with self.assertRaises(ValueError):
            variants(corr, 1.1)

    def test_paired_comparisons(self):
        self.assertTrue(set(TEST).isdisjoint(TRAIN))
        self.assertTrue((set(TEST)|set(TRAIN)).isdisjoint(previous.TEST))
        rng = np.random.default_rng(76226)
        dest = np.column_stack([np.arange(48)%13, np.arange(48)%2,
                                np.arange(48)//2%2, np.arange(48)%4])
        pred = rng.normal(size=(len(MODES), 2, 48))
        target = rng.normal(size=(2, 48))
        record = dest, (pred, target)
        y = compare(pred, target)
        flags = pred < 0
        for i in (2, 3, 5):
            flips = (flags[4] != flags[1]).astype(float)-(flags[i] != flags[1])
            loss = np.where(flags[4], target, 0.)-np.where(flags[i], target, 0.)
            np.testing.assert_array_equal(y[:, METRICS.index('flips_exact_vs_'+MODES[i])],
                                          flips.mean(0))
            np.testing.assert_allclose(y[:, METRICS.index('vs_'+MODES[i])], loss.mean(0))
        out = io.StringIO()
        report(out, [(13, record), (2, None)])
        row = next(r for r in csv.DictReader(io.StringIO(out.getvalue()))
                   if r['pattern']=='step' and r['metric']=='vs_full')
        v = np.r_[aggregate(13, record)[:, 0, METRICS.index('vs_full')], 0., 0.]
        self.assertAlmostEqual(float(row['mean']), v.mean())
        self.assertAlmostEqual(float(row['upper']), intervals(v[:, None])[0, 1])
