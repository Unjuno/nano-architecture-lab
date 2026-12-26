import csv
import io
import unittest

import numpy as np

from neighbor_read import (AGES, FIELDS, KEEP, LENGTH, compare, intervals, predictors,
                           report, residual, simulate)
from readout_strength import simulate as baseline
from route_window import chain, trajectories


class NeighborTest(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(57500)
        self.keys = trajectories(57500, .98, .93, 2, AGES[:1], durations=(60,))[0, 0]

    def test_identity_map_and_edge_handling(self):
        reads = np.stack([self.keys, 2*self.keys])
        for offset in (-1, 1):
            value = residual(self.keys, reads, offset)
            np.testing.assert_allclose(value[0], 1., atol=1e-12)
            np.testing.assert_allclose(value[1], 4., atol=1e-12)
        reads[:, :, 1] = 0.
        np.testing.assert_array_equal(residual(self.keys, reads, 1)[..., 0],
                                      residual(self.keys, reads, -1)[..., 0])
        with self.assertRaises(ValueError):
            residual(self.keys, reads, 0)

    def test_direction_and_rotation(self):
        reads = self.rng.normal(size=(2, *self.keys.shape))
        g = self.rng.random((2, LENGTH-KEEP-1))
        w, u, d = self.rng.random((3, 2, 28))
        rotation = np.linalg.qr(self.rng.normal(size=(16, 16)))[0]
        y = predictors(self.keys, reads, g, w, u, d)
        rotated = predictors(self.keys, reads @ rotation, g, w, u, d)
        np.testing.assert_allclose(y, rotated, atol=1e-13)
        self.assertFalse(np.allclose(y[1], y[2]))

    def test_previous_power_score_and_loss(self):
        corr = self.rng.uniform(-.4, .4, (2, LENGTH))
        values = np.stack([chain(self.rng.normal(size=(2, LENGTH+1, 16)), corr) for _ in range(2)])
        w, u, d = self.rng.random((3, 2, 28))
        x = self.keys, values, w, u, (d-.5)/4
        new, old = simulate(*x), baseline(*x)
        for i in (0, 3, 4, 5):
            np.testing.assert_allclose(new[i], old[i], atol=1e-14)

    def test_swap_decomposition_and_controls(self):
        base, forward, backward, linear, q = self.rng.normal(size=(5, 2, 30))
        y = compare(base, forward, backward, linear, q, linear+q)
        np.testing.assert_allclose(y[:, 4], y[:, -1]+y[:, -2])
        np.testing.assert_array_equal(y[y[:, 2]==0, 4], 0.)
        np.testing.assert_array_equal(y[y[:, 3]==0, 5], 0.)
        self.assertTrue((y[:, 3]>0).any())

    def test_summary(self):
        y = self.rng.normal(size=(8, 2, 2, len(AGES), len(FIELDS)))
        out = io.StringIO()
        report(out, y)
        row = next(r for r in csv.DictReader(io.StringIO(out.getvalue()))
                   if r['before']=='both' and r['pattern']=='step' and r['age']=='all')
        for key in ('vs_power', 'vs_swap'):
            sample = y[:, :, 0, :, FIELDS.index(key)].mean((1, 2))
            self.assertAlmostEqual(float(row[key]), sample.mean())
            self.assertAlmostEqual(float(row[key+'_upper']), intervals(sample[:, None])[0, 1])
