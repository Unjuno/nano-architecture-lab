import csv
import io
import itertools
import unittest

import numpy as np

import amplitude_layout as prior
from centered_read import intervals
from layout_cost import (CELLS, METRICS, MODES, PREVIOUS, TEST, aggregate, decompose,
                         report)


class LayoutCostTest(unittest.TestCase):
    def test_all_signs_including_ties(self):
        ref, early, recent, y = np.array(list(itertools.product((-2., 0., 1.), repeat=4))).T
        values = decompose(ref, early, recent, y)
        def metric(key):
            return values[:, METRICS.index(key)]
        direct = np.where(recent < 0, y, 0.)-np.where(early < 0, y, 0.)
        shifts = ((recent < 0) != (ref < 0)).astype(float)-((early < 0) != (ref < 0))
        np.testing.assert_array_equal(metric('vs_early'), direct)
        np.testing.assert_array_equal(metric('flips_vs_early'), shifts)
        np.testing.assert_array_equal(metric('loss_correct')+metric('loss_wrong'), direct)
        np.testing.assert_array_equal(metric('cost')-metric('saving'), direct)
        counts = [metric('count_'+k) for k in CELLS]
        np.testing.assert_array_equal(sum(counts)+metric('tie'), metric('disagree'))
        for k, count, sign in zip(CELLS, counts, [-1, 1, 1, -1], strict=True):
            np.testing.assert_array_equal(metric('loss_'+k), sign*count*abs(y))

    def test_previous_and_holdout(self):
        self.assertEqual(PREVIOUS, prior.TEST)
        self.assertTrue(set(TEST).isdisjoint(PREVIOUS))
        self.assertEqual(len(TEST), len(PREVIOUS))
        rng = np.random.default_rng(79824)
        pred = rng.normal(size=(len(MODES), 2, 80))
        target = rng.normal(size=(2, 80))
        dest = np.column_stack([np.arange(80)%13, np.arange(80)%2,
                                np.arange(80)//2%2, np.arange(80)%4])
        record = dest, (pred, target, rng.random((4, 80)))
        old, new = prior.aggregate(13, record), aggregate(13, record)
        for k in ('vs_early', 'flips_vs_early'):
            np.testing.assert_array_equal(old[..., prior.METRICS.index(k)],
                                          new[..., METRICS.index(k)])
        np.testing.assert_array_equal(aggregate(3, None), 0.)

    def test_paired_cost_report(self):
        rng = np.random.default_rng(79825)
        dest = np.column_stack([np.arange(80)%13, np.arange(80)%2,
                                np.arange(80)//2%2, np.arange(80)%4])
        record = dest, (rng.normal(size=(len(MODES), 2, 80)), rng.normal(size=(2, 80)), None)
        out = io.StringIO()
        report(out, [(13, record), (3, None)])
        row = next(r for r in csv.DictReader(io.StringIO(out.getvalue()))
                   if r['pattern']=='pulse' and r['metric']=='loss_wrong')
        y = np.r_[aggregate(13, record)[:, 1, METRICS.index('loss_wrong')], 0., 0., 0.]
        self.assertAlmostEqual(float(row['mean']), y.mean())
        self.assertAlmostEqual(float(row['upper']), intervals(y[:, None])[0, 1])
