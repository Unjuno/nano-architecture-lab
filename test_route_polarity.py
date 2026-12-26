import csv
import io
import unittest

import numpy as np

from route_polarity import AGES, COUNT, FIELDS, aggregate, compare, intervals, report
from routed_loss import contrasts


class PolarityTest(unittest.TestCase):
    def setUp(self):
        self.high = np.array([[True, True, False, False], [True, False, True, False]])
        self.half = np.array([[1., 2., 3., 4.], [5., 6., 7., 8.]])
        self.full = np.array([[5., 2., 1., 1.], [1., 8., 3., 7.]])

    def test_swap_by_enumeration(self):
        values = compare(self.high, self.half, self.full)
        direct = np.where(self.high, self.full, self.half)
        swapped = np.where(self.high[::-1], self.full, self.half)
        np.testing.assert_allclose(values[..., FIELDS.index('vs_matched')],
                                   direct-(direct+swapped)/2)
        np.testing.assert_array_equal(values[..., 5:7].sum(-1), abs(self.full-self.half))
        np.testing.assert_allclose(values[..., 6]-values[..., 5], values[..., 7])
        np.testing.assert_array_equal(values[..., 4], self.full == self.half)

    def test_reverse_and_fixed_controls(self):
        y = compare(self.high, self.half, self.full)
        reverse = compare(~self.high, self.half, self.full)
        np.testing.assert_allclose(y[..., 7], -reverse[..., 7])
        np.testing.assert_allclose(y[..., 8:10], reverse[..., 10:12])
        np.testing.assert_allclose(y[..., 8]+y[..., 9], y[..., 7])
        with self.assertRaises(ValueError):
            compare(self.high[:1], self.half, self.full)

    def test_aggregation_matches_previous_and_empty_records(self):
        shape = (2, 2, len(AGES), 3)
        dest = np.indices(shape)[:3].reshape(3, -1).T
        dest = np.column_stack([np.ones(len(dest), int), dest])
        rng = np.random.default_rng(54000)
        flags = rng.random((3, len(dest))) < .5
        half, full = rng.normal(size=(2, len(dest)))
        y = aggregate(3, (dest, flags, half, full))
        ref = contrasts(flags, half, full).reshape(*shape, -1).sum(3)/COUNT
        np.testing.assert_allclose(y[1][..., [0, 8, 9, 13]], ref[..., [0, 5, 6, 7]])
        np.testing.assert_array_equal(y[[0, 2]], aggregate(2, None))
        with self.assertRaises(AssertionError):
            aggregate(3, (dest[::-1], flags, half, full))

    def test_paired_intervals(self):
        rng = np.random.default_rng(54001)
        y = rng.random((12, 2, 2, len(AGES), len(FIELDS)))
        out = io.StringIO()
        report(out, y)
        rows = list(csv.DictReader(io.StringIO(out.getvalue())))
        effect = next(r for r in rows if r['before']=='both' and
                      r['pattern']=='step_minus_pulse' and r['age']=='all')
        contrast = (y[:, :, 0, :, 7]-y[:, :, 1, :, 7]).mean((1, 2))
        self.assertAlmostEqual(float(effect['vs_reverse']), contrast.mean())
        self.assertAlmostEqual(float(effect['vs_reverse_lower']), intervals(contrast[:, None])[0, 0])
        row = next(r for r in rows
                   if r['before']=='both' and r['pattern']=='step' and r['age']=='all')
        for key in ('vs_reverse', 'reverse_vs_full', 'vs_matched'):
            loss = y[:, :, 0, :, FIELDS.index(key)].mean((1, 2))
            lower, upper = intervals(loss[:, None])[0, :2]
            self.assertAlmostEqual(float(row[key]), loss.mean())
            self.assertAlmostEqual(float(row[key+'_lower']), lower)
            self.assertAlmostEqual(float(row[key+'_upper']), upper)
