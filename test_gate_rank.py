import unittest

import numpy as np

from gate_rank import profile, scores, selectors
from rank_intervention import scores as previous


class GateRankTest(unittest.TestCase):
    def test_decay_and_boundary_indexing(self):
        for rho in (.93, .95, .98):
            decay = 1-(1-rho**2)/9
            g = (1-rho**2)*decay**(767-np.arange(1, 672))
            ref = [np.linalg.norm(g[:23])]
            ref.extend(np.linalg.norm(g[23:].reshape(-1, 24), axis=-1))
            np.testing.assert_allclose(profile(rho), ref, rtol=1e-12)

    def test_measured_maximizes_energy_and_budget(self):
        rng = np.random.default_rng(48600)
        gain = rng.normal(size=(20, 28))
        gain[:, ::3] = 0.
        gain[0] = 0.
        gain[1, :-2] = 0.
        energy = rng.random(gain.shape)
        rules = selectors(gain, energy, .98)
        full = np.sort(gain**2*energy, axis=-1)[:, -4:].sum(-1)
        np.testing.assert_allclose((rules['measured']*gain**2*energy).sum(-1), full)
        for name, w in rules.items():
            if name != 'tail':
                np.testing.assert_allclose((w*(gain != 0)).sum(-1),
                                           np.minimum(4, (gain != 0).sum(-1)))

    def test_fixed_rules_do_not_read_gate_or_rho(self):
        gain = np.random.default_rng(48601).normal(size=(8, 28))
        a = selectors(gain, np.ones_like(gain), .93)
        b = selectors(gain, np.zeros_like(gain), .98)
        for name in ('active', 'tail', 'position', 'magnitude', 'combined'):
            np.testing.assert_array_equal(a[name], b[name])
        self.assertFalse(np.array_equal(a['measured'], b['measured']))

    def test_unchanged_controls(self):
        levels = np.array([.76, .92, 1.15, 1.46])
        rng = np.random.default_rng(48602)
        x = rng.random((5, 24, 8, 28, 4))
        x[..., 0] = rng.integers(4, size=x.shape[:-1])
        y = scores(x, levels, .98)
        ref = previous(x, levels)
        for name, old in [('active', 'active'), ('tail', 'tail'), ('magnitude', 'rank')]:
            np.testing.assert_allclose(y[name][..., :2], ref[old][..., :2], atol=1e-14)

    def test_limits_by_enumeration(self):
        from itertools import combinations
        from rank_limits import limits
        d = np.array([0., -3., 2., 0., -1., 4., 6.])
        gain = np.array([0., 1., 1., 0., 1., -1., -1.])
        draws = [d[list(ids)].sum() for ids in combinations(np.flatnonzero(gain), 4)]
        self.assertEqual(limits(d, gain), (min(draws), max(draws), -4.))
        self.assertEqual(limits(d[:3], gain[:3]), (-1., -1., -3.))

    def test_limits_match_combined(self):
        from rank_limits import scores as diagnostics
        levels = np.array([.76, .92, 1.15, 1.46])
        rng = np.random.default_rng(48603)
        x = rng.random((6, 24, 8, 28, 4))
        x[..., 0] = rng.integers(4, size=x.shape[:-1])
        ref = scores(x, levels, .93)['combined']
        d = diagnostics(x, levels, .93)
        np.testing.assert_allclose(d[..., 3], ref[..., 1])
        np.testing.assert_allclose(d[..., 7]+d[..., 8], d[..., 3], atol=1e-14)
        self.assertTrue((d[..., 4] >= -1e-14).all())
