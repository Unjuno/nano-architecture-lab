import unittest

import numpy as np

from gate_rank import profile
from route_shift import CUTS, KEEP, LENGTH, MID, RHOS, energies, paths, route, trial
from sign_capacity import data


class RouteShiftTest(unittest.TestCase):
    def test_switch_boundary_and_reference_chain(self):
        cuts = np.array([48, 336, 672, 768])
        for before, after in (RHOS, RHOS[::-1]):
            keys = paths(52000, before, after, cuts, 2).reshape(len(cuts), 2, LENGTH, 16)
            overlap = (keys[..., 1:, :]*keys[..., :-1, :]).sum(-1)
            expected = np.where(np.arange(1, LENGTH) < cuts[:, None], before, after)
            np.testing.assert_allclose(overlap, np.repeat(expected[:, None], 2, axis=1),
                                       atol=1e-13, rtol=0)
            reference = data(52000, 2, LENGTH, before)[0][:, 1:]
            np.testing.assert_allclose(keys[-1], reference, atol=1e-14)
            for cut, x in zip(cuts, keys, strict=True):
                np.testing.assert_allclose(x[:, :cut], reference[:, :cut], atol=1e-14)

    def test_constant_profiles(self):
        for rho in RHOS:
            e = energies(np.full((1, LENGTH-1), rho**2), 10)
            np.testing.assert_allclose(e[0, 0], profile(rho)**2)
            np.testing.assert_allclose(e[1], e[0])
            np.testing.assert_array_equal(route(e[:3]), rho > MID)
        e = energies(np.full((1, LENGTH-1), MID**2), 10)
        for row in e[1:]:
            np.testing.assert_allclose(row, e[0])

    def test_suffix_cancels_at_fixed_dimension(self):
        rng = np.random.default_rng(52001)
        x = rng.uniform(.90, .99, (2, LENGTH-1))**2
        x[1, :-KEEP] = x[0, :-KEEP]
        e = energies(x, 10)[0]
        self.assertFalse(np.allclose(e[0], e[1]))
        np.testing.assert_allclose(e[0]/e[0].sum(), e[1]/e[1].sum(), rtol=1e-13)
        self.assertEqual(*route(e))

    def test_paired_constant_and_complement(self):
        y = trial(52002, .93, .98, batch=2)
        np.testing.assert_allclose(y[..., 2]+y[..., 3], 1.)
        np.testing.assert_array_equal(y[:, -1, 4:], 0.)
        np.testing.assert_allclose(y[1, CUTS>=LENGTH-KEEP, 5], 0., atol=1e-14)
