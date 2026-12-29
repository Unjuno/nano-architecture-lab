"""Raw observation laws, exact fourth moments and independent terminal losses."""
from itertools import product
import unittest

import numpy as np

from examples.layout_variance import difference, variances
from four_probes import estimate as previous
from probe_design import GROUPS
from probe_layouts import READS, basis, estimate, estimator_covariance, paired_map, sources
from read_schedule import MODES, TEST, controls, draw, metrics, trial
from tools import verify_read_schedule as reference


class ReadScheduleTests(unittest.TestCase):
    def test_signal_cancellation_and_254_agreement(self):
        rng = np.random.default_rng(255)
        raw = rng.normal(size=(8, 4, 2, 16))
        signal = rng.normal(size=(8, 1, 2, 16))
        for mode, (_, signs) in READS.items():
            obs = raw+signal*np.array(signs)[:, None, None]
            np.testing.assert_allclose(basis(mode) @ signs, 0., atol=1.e-14)
            np.testing.assert_allclose(estimate(obs, mode), estimate(raw, mode), atol=1.e-14)
        np.testing.assert_allclose(estimate(raw, 'U'), previous(raw[:, [0, 1, 3, 2]], 'U'),
                                   rtol=0., atol=1.e-14)
        np.testing.assert_array_equal(estimate(raw, 'F').read, estimate(raw, 'D').read)

    def test_unmodified_joint_raw_laws(self):
        for mode, (group, signs) in READS.items():
            same = np.equal.outer(group, group)
            for mix in GROUPS.values():
                w, c, h, r = mix
                expected = c+same*(h+w*np.outer(signs, signs))+r*np.eye(4)
                for transform in sources, paired_map:
                    a = transform(mode, mix)
                    np.testing.assert_allclose(a @ a.T, expected, atol=1.e-14, rtol=0.)

    def test_exact_gaussian_integral_of_estimator_covariances(self):
        # Each coordinate takes values 0 and +/- sqrt(3) with weights 2/3,
        # 1/6, 1/6. This integrates every power through degree five exactly.
        coords = np.array(list(product((-1, 0, 1), repeat=9)))
        prob = np.prod(np.where(coords == 0, 4./6., 1./6.), axis=1)
        for mix in GROUPS.values():
            w, c, h, r = mix
            for mode in READS:
                y = np.sqrt(3.)*coords @ sources(mode, mix).T
                raw = np.stack(estimate(y[:, :, None, None], mode), axis=1)
                error = raw-[w, c+h+r]
                np.testing.assert_allclose(prob @ error, 0., rtol=0., atol=2.e-14)
                covariance = error.T @ (prob[:, None]*error)
                np.testing.assert_allclose(covariance, estimator_covariance(mode, mix, 1, 1),
                                           rtol=0., atol=2.e-13)

    def test_variance_differences_including_zero_energies_and_crossover(self):
        for mix in [*GROUPS.values(), *product((0., .125, .5, 1.), repeat=4)]:
            w, c, h, r = mix
            for name, sign in (('F', 1), ('D', -1)):
                expected = difference(mix, sign, 128)
                delta = variances(name, mix)-variances('U', mix)
                np.testing.assert_allclose(delta, expected, rtol=0., atol=1.e-15)
                if r:
                    self.assertGreater(delta[0], 0.)
                    self.assertGreater(delta[2], 0.)
                    if r == 8.*(c+h):
                        self.assertAlmostEqual(delta[1], 0.)
                    else:
                        self.assertEqual(delta[1] < 0., r < 8.*(c+h))
            sign_effect = variances('F', mix)-variances('D', mix)
            np.testing.assert_allclose(sign_effect, np.array([-1., 0., 1.])*r*c/256.,
                                       rtol=0., atol=1.e-15)

    def test_independent_and_partially_informed_controls(self):
        seeds = range(1560, 1566)
        x = draw(seeds)
        other = np.stack([reference.sample(i) for i in seeds])
        np.testing.assert_allclose(x, other, atol=1.e-12, rtol=0.)
        supplied = controls(x)
        np.testing.assert_array_equal(supplied[:, :, :3], x)
        for i, (w, *_) in enumerate(GROUPS.values()):
            np.testing.assert_array_equal(supplied[:, i, 3:5, 0], x[:, i, :2, 0])
            np.testing.assert_array_equal(supplied[:, i, 3:5, 1], 1.-w)
            np.testing.assert_array_equal(supplied[:, i, 5:7, 1], x[:, i, :2, 1])
            np.testing.assert_array_equal(supplied[:, i, 5:7, 0], w)
        # No common offset in N. This coupling keeps F and D identical there.
        np.testing.assert_allclose(x[:, 3, 1], x[:, 3, 2], atol=1.e-14, rtol=0.)

    def test_full_history_control_and_direct_losses(self):
        self.assertEqual(TEST, reference.SEEDS)
        self.assertEqual(TEST, range(1294200, 1298296))
        self.assertEqual(MODES, ('J', 'U', 'F', 'D', 'Uw', 'Fw', 'Uo', 'Fo'))
        seeds = range(1560, 1564)
        panel, estimates = trial(seeds)
        independent = reference.trial(seeds)
        np.testing.assert_allclose(panel, independent[0], rtol=0., atol=1.e-9)
        self.assertGreaterEqual((panel[..., 0]-panel[..., :1, 0]).min(), -1.e-9)
        primary, desc = metrics(panel, estimates)
        self.assertEqual((len(primary), len(desc)), (104, 864))
        for table, expected in zip((primary, desc), reference.summaries(*independent), strict=True):
            self.assertEqual(list(table), list(expected))
            np.testing.assert_allclose(np.stack(list(table.values())), np.stack(list(expected.values())),
                                       atol=1.e-9, rtol=0.)
        with self.assertRaises(ValueError):
            metrics(panel[..., :2], estimates)
        panel[0, 0, 0, 3, 3, 0] += .01
        with self.assertRaises(ArithmeticError):
            metrics(panel, estimates)

    def test_invalid_observations(self):
        for x in (np.ones(2), np.ones((3, 2, 1)), np.ones((4, 0, 1)), np.full((4, 1, 1), np.inf)):
            with self.assertRaises(ValueError):
                estimate(x, 'U')
        for mix in ((0.,), (1., 2., 3., -1.), (1., 0., 1., np.nan), (1., 2., 1., 0.)):
            with self.assertRaises(ValueError):
                paired_map('D', mix)
        with self.assertRaises(ValueError):
            estimator_covariance('U', GROUPS['H'], 0, 16)
        with self.assertRaises(ValueError):
            basis('unknown')


if __name__ == '__main__':
    unittest.main()
