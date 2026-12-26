import csv
import io
import unittest
from unittest.mock import patch

import numpy as np

from conditional_gate import observations
from routed_loss import (AGES, BATCH, COUNT, LENGTH, RHOS, candidates, chunk, classify,
                         contrasts, dimensions, intervals, read_scales, read_tables, report,
                         trajectories)
from switch_fraction import evaluate


class RoutedLossTest(unittest.TestCase):
    def setUp(self):
        with open('phase_levels.csv') as stream:
            self.levels = read_tables(stream)['shared', 'before']
        with open('tail_scale.csv') as stream:
            self.scales = read_scales(stream)
        # Accept every proposed change to exercise multiple simultaneous corrections.
        def table(n):
            return np.tile([10., -1., 6.], (n, 1))
        self.training = {r: ((table(4), table(125)), np.tile(table(125), (7, 1, 1)))
                         for r in RHOS}

    def test_sparse_matches_dense_replay(self):
        seed = 53305
        idx = candidates(seed, self.scales, self.levels, self.training)[0]
        self.assertGreater(len(idx), 1)
        rows = chunk([seed], self.scales, self.levels, self.training)[0]
        np.testing.assert_allclose(rows[..., 0], len(idx)/COUNT)
        for direction, pattern, pos in [(0, 0, 2), (1, 1, 0)]:
            before, after = RHOS[::1-2*direction]
            keys = trajectories(seed, before, after, BATCH, AGES, durations=(LENGTH, 48))[pattern, pos]
            anchor = np.zeros((BATCH, 1, 16))
            anchor[..., 0] = 1.
            anchored = np.concatenate([anchor, keys], axis=1)
            with patch('block_scale.data', return_value=(anchored, None)):
                x, g = observations(seed, self.scales, with_gate=True)
            from block_fallback import sums
            records = np.concatenate([x, sums(g**2)[..., None]], axis=-1)
            high, low = [evaluate(records[None], self.levels, self.training, h)
                         for h in (True, False)]
            # Compare dense full/half and original 28-block readout against the sparse path.
            row = rows[direction, pattern, pos]
            base = row[7]
            for j, ref in [(5, high['known']), (6, low['known']), (3, high['energy'])]:
                self.assertAlmostEqual(base-row[j], ref[0, -1, 9], places=17)
            flags = classify((keys[:, 1:]*keys[:, :-1]).sum(-1)**2, dimensions(keys)[0])[0]
            for route_index, difference in ((2, 0.), (1, row[4])):
                with patch('switch_fraction.route', return_value=np.broadcast_to(
                        flags[route_index], records.shape[:2])[None]):
                    dense = evaluate(records[None], self.levels, self.training, True)['energy']
                self.assertAlmostEqual(base-difference, dense[0, -1, 9], places=17)
            self.assertAlmostEqual(row[1], (flags[2, idx] != flags[0, idx]).sum()/COUNT)
            self.assertAlmostEqual(row[2], (flags[2, idx] != flags[1, idx]).sum()/COUNT)

    def test_signs_and_absolute_differences(self):
        flags = np.array([[1, 0], [0, 1], [0, 1]], dtype=bool)
        y = contrasts(flags, np.array([1., 2.]), np.array([3., 4.]))
        np.testing.assert_array_equal(y[:, 3], [-2., 2.])
        np.testing.assert_array_equal(y[:, 4], 0.)
        np.testing.assert_array_equal(y[:, 8:10], abs(y[:, 3:5]))

    def test_paired_summary(self):
        y = np.random.default_rng(53310).normal(size=(10, 2, 2, len(AGES), 10))
        out = io.StringIO()
        report(out, y)
        rows = list(csv.DictReader(io.StringIO(out.getvalue())))
        for p, name in enumerate(['step', 'pulse']):
            row = next(r for r in rows if r['pattern']==name and r['before']=='both'
                       and r['age']=='all')
            sample = y[:, :, p, :, 3:5].mean((1, 2))
            bounds = intervals(sample)
            for j, key in enumerate(('vs_28', 'vs_14')):
                self.assertAlmostEqual(float(row[key]), sample[:, j].mean())
                self.assertAlmostEqual(float(row[key+'_lower']), bounds[j, 0])
                self.assertAlmostEqual(float(row[key+'_upper']), bounds[j, 1])
