import csv
import io
import unittest

import numpy as np

from history_conflict import (AGES, COUNT, FIELDS, PULSE, RHOS, aggregate, contrast,
                              histories, intervals, report)
from route_window import LENGTH, trajectories


class HistoryTest(unittest.TestCase):
    def test_windows_disagree_without_ties(self):
        for before, after in (RHOS, RHOS[::-1]):
            keys = trajectories(56100, before, after, 2, AGES, durations=(LENGTH, PULSE))
            flat = keys.reshape(-1, LENGTH, 16)
            recent, longer, root, current = histories(flat, np.zeros((3, len(flat)), bool))
            np.testing.assert_array_equal(recent, after == .98)
            np.testing.assert_array_equal(longer, before == .98)
            np.testing.assert_array_equal(current[:len(flat)//2], recent[:len(flat)//2])
            np.testing.assert_array_equal(current[len(flat)//2:], longer[len(flat)//2:])
            self.assertFalse(root.any())

    def test_direct_polynomial(self):
        rng = np.random.default_rng(56101)
        flags = rng.random((4, 24)) > .5
        l, q = rng.normal(size=24), rng.random(24)
        y = contrast(flags, .5*l+.25*q, l+q)
        t = np.where(flags, 1.5, .75)
        recent, longer, root, current = t*(l+t*q)
        np.testing.assert_allclose(y[:, -1]-y[:, -2], recent-longer, atol=1e-14)
        np.testing.assert_allclose(y[:, -1]+y[:, -2], abs(recent-longer), atol=1e-14)
        for name, expected in [('vs_12', recent-current), ('vs_192', recent-longer),
                               ('vs_root', recent-root), ('long_vs_full', longer-l-q),
                               ('current_vs_full', current-l-q)]:
            np.testing.assert_allclose(y[:, FIELDS.index(name)], expected, atol=1e-14)

    def test_sparse_count(self):
        dest = np.tile([0, 1, 0, 2], (3, 1))
        active = dest, np.ones((4, 3), bool), np.zeros(3), np.ones(3)
        y = aggregate(2, active)
        self.assertAlmostEqual(y[0, 1, 0, 2, 0], 3/COUNT)
        np.testing.assert_array_equal(y[1:], aggregate(1, None))

    def test_interaction_pairs_seeds(self):
        rng = np.random.default_rng(56102)
        y = rng.random((8, 2, 2, len(AGES), len(FIELDS)))
        out = io.StringIO()
        report(out, y)
        row = next(r for r in csv.DictReader(io.StringIO(out.getvalue()))
                   if r['before']=='both' and r['pattern']=='step_minus_pulse' and r['age']=='all')
        a = y[..., FIELDS.index('vs_192')].mean((1, 3))
        gap = a[:, 0]-a[:, 1]
        self.assertAlmostEqual(float(row['vs_192']), gap.mean())
        self.assertAlmostEqual(float(row['vs_192_lower']), intervals(gap[:, None])[0, 0])
