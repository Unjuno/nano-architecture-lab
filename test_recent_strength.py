import csv
import io
import unittest

import numpy as np

from gain_fraction import fractions
from recent_strength import (AGES, COUNT, FIELDS, KEEP, RHOS, aggregate, compare, intervals,
                             report, routes)
from route_window import LENGTH, trajectories


class RecentStrengthTest(unittest.TestCase):
    def test_shift_and_return(self):
        for before, after in (RHOS, RHOS[::-1]):
            keys = trajectories(55400, before, after, 2, AGES, durations=(LENGTH, 48))
            flat = keys.reshape(-1, LENGTH, 16)
            flags = np.zeros((3, len(flat)), bool)
            recent, longer, root = routes(flat, flags)
            step, pulse = recent.reshape(2, -1)
            np.testing.assert_array_equal(step, after == .98)
            np.testing.assert_array_equal(pulse, before == .98)
            np.testing.assert_array_equal(recent, longer)
            np.testing.assert_array_equal(root, False)

    def test_recent_cutoff(self):
        keys = trajectories(55401, .93, .98, 1, np.array([60]),
                            durations=(LENGTH,)).reshape(1, LENGTH, 16)
        flags = np.zeros((3, len(keys)), bool)
        recent, longer, _ = routes(keys, flags)
        self.assertTrue(recent[0])
        self.assertFalse(longer[0])
        keys[:, :-KEEP-1] = 0.
        np.testing.assert_array_equal(routes(keys, ~flags)[0], recent)

    def test_direct_expected_losses(self):
        rng = np.random.default_rng(55402)
        flags = rng.random((3, 12)) > .5
        w, m, d, a, b = rng.random((5, 12, 28))
        d = (d-.5)/4
        _, _, half, full = fractions(w, m, d, a, b)
        values = compare(flags, half, full)
        def loss(t):
            u = m+np.asarray(t)[..., None]*d
            return (w*(a*u**2-2*b*u)).sum(-1)
        chosen = loss(np.where(flags[0], 1.5, .75))
        for key, t in [('vs_full', 1.), ('vs_strong', 1.5), ('vs_weak', .75), ('vs_mid', 1.125),
                       ('vs_reverse', np.where(flags[0], .75, 1.5)),
                       ('vs_root', np.where(flags[2], 1.5, .75)), ('vs_none', 0.)]:
            np.testing.assert_allclose(values[:, FIELDS.index(key)], chosen-loss(t), atol=1e-14)
        np.testing.assert_allclose(values[:, 9], values[:, 8]/2, atol=1e-14)

    def test_sparse_aggregation_and_intervals(self):
        dest = np.array([[0, 1, 0, 2], [0, 1, 0, 2], [3, 0, 0, 1]])
        flags = np.eye(3, dtype=bool)
        active = dest, flags, np.zeros(3), np.ones(3)
        y = aggregate(12, active)
        self.assertAlmostEqual(y[0, 1, 0, 2, 0], 2/COUNT)
        np.testing.assert_array_equal(y[4:], aggregate(8, None))
        out = io.StringIO()
        report(out, y)
        row = next(r for r in csv.DictReader(io.StringIO(out.getvalue()))
                   if r['before']=='both' and r['pattern']=='step' and r['age']=='all')
        for key in ('vs_full', 'vs_strong'):
            sample = y[:, :, 0, :, FIELDS.index(key)].mean((1, 2))
            bounds = intervals(sample[:, None])[0]
            self.assertAlmostEqual(float(row[key]), sample.mean())
            self.assertAlmostEqual(float(row[key+'_lower']), bounds[0])
            self.assertAlmostEqual(float(row[key+'_upper']), bounds[1])
