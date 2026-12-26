import unittest

import numpy as np

import phase_levels as phase
from minimax_levels import moments, risk


class PhaseTest(unittest.TestCase):
    scales = [1.08, .76, .93, 1.46]

    def test_constant_and_clean_changes(self):
        codes = np.zeros((10, 28), int)
        for i in range(8):
            codes[i, 20+i:] = 3
        codes[-1] = 1
        np.testing.assert_array_equal(phase.estimate(codes), [*range(20, 28), 24, 24])

    def test_labels_and_unchanged_shared_path(self):
        args = 43500, .95, self.scales, 3
        x = phase.observations(*args)
        path = phase.schedules(args[0], 3, 3)[0]
        for i, row in enumerate(path):
            switch = np.flatnonzero(np.diff(row))[-1]+1
            self.assertEqual(x[0, i, 0, 5], (switch+12)//24)
        tables = {(rule, side): np.linspace(.76, 1.46, 4)
                  for rule in ('shared', 'known', 'fixed', 'estimated')
                  for side in ('before', 'after')}
        y = phase.results(x, tables)
        baseline = moments(*args)
        np.testing.assert_allclose(y[0, :, 0], risk(baseline, tables['shared', 'before']), atol=1e-14)
        np.testing.assert_allclose(y[0, :, 3], y[0, :, 0]-baseline[:, 9], atol=1e-14)
        np.testing.assert_array_equal(y[:, :, 1], 0.)
        np.testing.assert_array_equal(y[1, :, 4], 0.)

    def test_no_metadata_for_estimated_boundary(self):
        x = np.zeros((13, 4, 28, 6))
        x[:, :, 22:, 0] = 2
        x[..., 5] = 26
        cuts = phase.boundaries(x)
        x[..., 1:] = -1
        np.testing.assert_array_equal(cuts['estimated'], 22)
        np.testing.assert_array_equal(phase.boundaries(x)['estimated'], cuts['estimated'])

    def test_region_specific_optima(self):
        x = np.zeros((1, 1, 13, 2, 28, 6))
        x[..., 0] = np.arange(28) % 4
        x[..., 1] = 1.
        x[..., 2] = .9
        x[..., 20:, 2] = 1.2
        x[..., 5] = 20
        m = phase.fit(x, phase.boundaries(x)['known'], self.scales)
        np.testing.assert_allclose(m[0], .9)
        np.testing.assert_allclose(m[1], 1.2)

    def test_expected_permutation(self):
        from itertools import permutations
        from phase_alignment import contrast

        rng = np.random.default_rng(43501)
        x = rng.random((2, 3, 28, 6))
        x[..., 0] = rng.integers(0, 4, size=x.shape[:-1])
        cut = np.array([[20, 24, 28], [27, 23, 21]])
        table = rng.uniform(.8, 1.4, (2, 4))
        shared = np.ones(4)
        actual, shuffled = contrast(x, cut, table, shared)
        direct = []
        for order in permutations(range(3)):
            when = (np.arange(28) >= cut[:, order, None]).astype(int)
            m = table[when, x[..., 0].astype(int)]
            loss = ((m*m-1)*x[..., 1]-2*(m-1)*x[..., 2]).sum(-1).mean(-1)
            direct.append(loss)
        np.testing.assert_allclose(actual, direct[0], atol=1e-14)
        np.testing.assert_allclose(shuffled, np.mean(direct, axis=0), atol=1e-14)
