import csv
import io
import unittest
from itertools import combinations
from unittest.mock import patch

import numpy as np

from readout_strength import BATCH, LENGTH, chain, sample
from redraw_neighbor import (FIELDS, STREAMS, TEST, TRAIN, aggregate, intervals,
                             report, slope, summarize)


class RedrawTest(unittest.TestCase):
    def test_centered_fit_matches_all_pairs(self):
        rng = np.random.default_rng(60512)
        data = rng.normal(size=(8, 31, 2))
        for n in (2, 4, 8):
            dx, dy = np.concatenate([data[i]-data[j] for i, j in combinations(range(n), 2)]).T
            expected = (dx@dy)/(dx@dx)
            self.assertAlmostEqual(slope(data[:n]), expected)
            offset = rng.normal(size=(31, 2))
            self.assertAlmostEqual(slope(data[:n][::-1]+offset), expected)
        with self.assertRaises(ValueError):
            slope(data[:1])
        with self.assertRaises(ValueError):
            slope(np.zeros_like(data))

    def test_blocks_and_holdout(self):
        self.assertEqual(len(STREAMS), len(set(STREAMS)))
        self.assertTrue(set(TEST).isdisjoint(TRAIN))
        data = np.random.default_rng(60513).normal(size=(32, 40, 2))
        out = io.StringIO()
        pooled, pair = summarize(out, data)
        self.assertAlmostEqual(pooled, slope(data))
        self.assertAlmostEqual(pair, slope(data[:2]))
        rows = list(csv.DictReader(io.StringIO(out.getvalue())))
        for n in (2, 4):
            row = next(r for r in rows if r['sample']=='mean' and int(r['draws'])==n)
            ref = [slope(data[i:i+n]) for i in range(0, 32, 4)]
            self.assertAlmostEqual(float(row['sd_across_blocks']), np.std(ref, ddof=1))

    def test_stream_order_and_shared_cosines(self):
        idx = np.array([1, 3, 1])
        corr = np.random.default_rng(60514).uniform(-.4, .4, (3, LENGTH))
        coeff = np.ones((3, 28))
        with patch('readout_strength.candidates', return_value=(idx, corr, coeff, coeff, coeff)):
            _, values = sample([60514], None, None, None, lambda k, v, *args: v, STREAMS[:4])
        for i, stream in enumerate(STREAMS[:4]):
            raw = np.random.default_rng([60514, stream]).normal(size=(BATCH, LENGTH+1, 16))
            expected = chain(raw[idx], corr)
            np.testing.assert_array_equal(values[i, :3], expected)
            np.testing.assert_array_equal(values[i, -3:], expected)

    def test_paired_loss(self):
        rng = np.random.default_rng(60515)
        dest = np.column_stack([np.arange(48)%13, np.arange(48)%2,
                                np.arange(48)%2, np.arange(48)%4])
        b, f, p, l, q = rng.normal(size=(5, 2, 48))
        record = dest, (b, f, p, l, q, l+q)
        out = io.StringIO()
        report(out, [(13, record)], .3, -.5)
        a, z = [aggregate(13, record, x) for x in (.3, -.5)]
        loss = (a-z)[:, :, 0, :, FIELDS.index('vs_none')].mean((1, 2))
        row = next(r for r in csv.DictReader(io.StringIO(out.getvalue()))
                   if r['pattern']=='step' and r['metric']=='vs_pair')
        self.assertAlmostEqual(float(row['mean']), loss.mean())
        self.assertAlmostEqual(float(row['upper']), intervals(loss[:, None])[0, 1])
