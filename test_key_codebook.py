import io
import unittest

import numpy as np

import block_codebook as previous
import key_codebook as books
import key_levels as levels


class KeyCodebookTest(unittest.TestCase):
    scales = [1.08, .76, .93, 1.46]

    def setUp(self):
        self.tables = [(np.array([-.2, 0., .2])+i*.01,
                        np.array([.8, .9, 1., 1.3])+i*.02) for i in range(3)]
        self.x = np.linspace(-.6, .6, 28).reshape(1, 1, -1)

    def test_switch_and_interpolate(self):
        for rho, chosen in ((.93, 3), (.95, 3), (.96, 4), (.98, 4)):
            m = books.estimates(self.x, self.scales, rho, self.tables)
            np.testing.assert_array_equal(m[5], m[chosen])
            if rho in books.ENDS:
                np.testing.assert_array_equal(m[6], m[chosen])
        cuts, values = books.blend(*self.tables[1:], books.weight(.955))
        np.testing.assert_allclose(cuts, [-.185, .015, .215])
        np.testing.assert_allclose(values, [.83, .93, 1.03, 1.33])

    def test_old_controls(self):
        args = 42800, .98, self.scales, self.tables
        old = previous.trial(*args)
        new = books.trial(*args)
        np.testing.assert_allclose(new[:5, :, :3], old[1:, :, :3], atol=1e-14)

    def test_fixed_codes(self):
        t = np.arange(24).reshape(3, 2, 4)/20+.5
        lo = levels.estimates(self.x, .93, self.scales, t)
        hi = levels.estimates(self.x, .98, self.scales, t)
        mid = levels.estimates(self.x, .955, self.scales, t)
        np.testing.assert_allclose(mid, (lo+hi)/2)
        np.testing.assert_allclose(lo[4], .75*lo[0]+.25*lo[3])
        np.testing.assert_array_equal(lo[-1], hi[-1])
        np.testing.assert_array_equal(lo[:2], hi[:2])
        old = books.estimates(self.x, self.scales, .93, self.tables)
        np.testing.assert_array_equal(lo[:2], old[:2])

    def test_moment_objectives(self):
        stats = np.array([[1., 2., 1., 1.], [.2, 1.8, 1.4, 1.6], [.77, 2., 1.1, 1.4]])
        x = levels.levels(stats, self.scales)
        np.testing.assert_allclose(x[0], [.77, 1., 1.1, 1.4])
        np.testing.assert_allclose(x[1], [.76, .9, 1.4, 1.46])
        with self.assertRaises(ValueError):
            levels.levels(np.zeros((3, 4)), self.scales)

    def test_invalid_cuts(self):
        bad = 'name,cut1,cut2,cut3,m0,m1,m2,m3\nshared,.2,.1,.3,1,1,1,1\n'
        with self.assertRaises(ValueError):
            books.read_tables(io.StringIO(bad))

    def test_summary_matches_paired_loss(self):
        import key_refit as refit
        t = np.arange(24).reshape(3, 2, 4)/30+.65
        stats = refit.summary(42801, .93, self.scales, 3)
        expected = levels.trial(42801, .93, self.scales, t, 3)
        self.assertAlmostEqual(refit.excess(stats, t[0, 1]), expected[3, :, 0].mean())
        uniform = np.linspace(self.scales[1], self.scales[-1], 4)
        self.assertAlmostEqual(refit.excess(stats, uniform), expected[0, :, 0].mean())

    def test_fold_isolation(self):
        import key_refit as refit
        x = np.ones((4, 24, 4, 4))
        x[0, :, 1] = .8
        rows = list(refit.evaluate(x, self.scales))
        self.assertEqual(len(rows), 24)
        for fold, train_n, test_n, name, *stats in rows:
            self.assertEqual(train_n+test_n, 96)
            if fold == 0 and name == 'risk':
                np.testing.assert_allclose(stats[:4], .8 if train_n == 24 else 1.)
