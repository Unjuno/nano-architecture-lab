import unittest

import numpy as np

from augmented_row import AugmentedRow
from cosine_level import LevelRow, infer
from examples.hidden_sign import conditional_risk, examples
import sign_recall as study
from tools import verify_sign_recall as reference


class SignRecallTest(unittest.TestCase):
    def test_sphere_likelihood_and_opposite_decisions(self):
        a, line, shift = examples()
        self.assertEqual([a.feasible, line.feasible, shift.feasible], [2, 1, 0])
        self.assertAlmostEqual(a.positive, 21/34)
        self.assertAlmostEqual(a.mode, 1/8)
        self.assertAlmostEqual(a.mean, -11/68)
        self.assertAlmostEqual(conditional_risk(a.mode)-conditional_risk(a.mean), (a.mean-a.mode)**2)
        self.assertAlmostEqual(line.hard, .5)
        self.assertAlmostEqual(line.mean, -1.)
        self.assertAlmostEqual(shift.mean, -.25)

    def test_hidden_sign_symmetry(self):
        v = np.array([.23, .1, .71, .014])
        for k in (1, 2, 3, 4, 5, 48, 240, 20_000):
            a, b = (infer(x*v, .5, .20, k, -.13*x) for x in (1., -1.))
            for name in ('hard', 'mean', 'mode'):
                left, right = (getattr(row, name) for row in (a, b))
                self.assertTrue((abs(left) <= 1.).all())
                np.testing.assert_allclose(left, -right, atol=1.e-14)
            np.testing.assert_allclose(a.positive, 1.-b.positive, atol=1.e-14)

    def test_likelihood_by_direct_integration_of_normalized_noise(self):
        # Generate v and an isotropic tangent w with fixed |v'w|. Conditional
        # sign probabilities should average to the actual sign rate in each bin.
        rng = np.random.default_rng(9001)
        n = 32000
        v = np.array([.8, 0., .6, 0., 0., 0., 0.])
        signs = rng.choice([-1., 1.], size=n)
        raw = rng.normal(size=(n, 7))
        raw -= (raw @ v)[:, None]*v
        w = .23*signs[:, None]*v+np.sqrt(1-.23**2)*raw/np.linalg.norm(raw, axis=1, keepdims=True)
        inner = .8*w[:, 0]
        scale = .6*np.linalg.norm(w[:, 2:], axis=1)
        estimate = infer(inner, scale, .23, 5, 0.)
        self.assertFalse((estimate.feasible == 0).any())
        for mask in np.array_split(estimate.positive.argsort(), 4):
            self.assertLess(abs(estimate.positive[mask].mean()-(signs[mask] > 0).mean()), .018)
        actual = (.23*signs-inner)/scale
        self.assertLess(np.mean((actual-estimate.mean)**2), np.mean((actual-estimate.mode)**2))

    def test_ties_and_inputs(self):
        a = infer(0., 1., .15, 8, 0.)
        self.assertEqual(a.positive, .5)
        self.assertEqual([a.hard, a.mean, a.mode], [0., 0., 0.])
        self.assertEqual(infer(.1, 0., .6, 1, -.14).mean, -.14)
        for r in ((.1, .3, 1., 2, 0.), (.1, -.3, .6, 2, 0.), (np.nan, .1, .6, 1, 0.),
                  (.23, .2, .5, 0, 0.), (.23, .2, .5, 1.5, 0.), (.1, .2, .3, 5, 1.1)):
            with self.assertRaises(ValueError):
                infer(*r)

    def test_panel_and_descriptors(self):
        rng = np.random.default_rng(13)
        a = rng.normal(size=(6, 4, 3, 4, 6))
        b = rng.normal(size=(6, 4, 3, 8))
        main, desc = study.metrics(a, b)
        self.assertEqual((len(main), len(desc)), (103, 456))
        for x, y in zip((main, desc), reference.summaries(a, b), strict=True):
            self.assertEqual(list(x), list(y))
            np.testing.assert_allclose(np.stack(list(x.values())), np.stack(list(y.values())))
        with self.assertRaises(ValueError):
            study.metrics(a[:, :-1], b)

    def test_draws_and_shift_at_ninth_step(self):
        seeds = range(22, 25)
        for p in (17, 64):
            fixed, r, eps = study.sample(seeds, p, 1, 'high')
            fall, levels, noise = study.sample(seeds, p, 1, 'fall')
            np.testing.assert_array_equal(fixed[:, :72], fall[:, :72])
            np.testing.assert_array_equal(eps, noise)
            np.testing.assert_array_equal(np.sign(r), np.sign(levels))
            np.testing.assert_allclose(abs(levels[:, 72:]), .15)
            np.testing.assert_allclose(np.sum(fall[:, :-1]*fall[:, 1:], -1), levels[:, 1:])
            independent, _ = reference.inputs(seeds, p, 'fall')
            np.testing.assert_allclose(independent[0], fall, atol=1.e-13)

    def test_full_reference(self):
        args = [range(50, 52), (17, 24, 64)]
        x, terms = study.trial(*args)
        for a, b in zip((x, terms), reference.trial(*args), strict=True):
            np.testing.assert_allclose(a, b, atol=1.e-7, rtol=0.)
        np.testing.assert_allclose(terms[..., :3].sum(-1), 1.)
        np.testing.assert_allclose(x[:, :, 1, :2], x[:, :, 2, :2])
        np.testing.assert_allclose(x[:, 0, :2, :, 1], x[:, 0, :2, :, -1], atol=1.e-8)

    def test_stream_finds_first_level_then_uses_only_retained_information(self):
        seeds = range(7, 8)
        a = study.schedules()[0]
        keys = study.chain(study.innovations(seeds, 0, (192, 16)), a[None, 1:])
        for p, regime in [(17, 'low'), (24, 'fall')]:
            values, noise = reference.inputs(seeds, p, regime)
            ref, _ = reference.history(keys, values, noise)
            memory = LevelRow(AugmentedRow(np.zeros((2, 16, p)), .03))
            results = []
            for t in range(192):
                key = np.repeat(keys[:, t], 2, axis=0)
                memory = memory.write(key, values[:, 0, t], alpha=.995, beta=1. if t == 63 else .5,
                                      mark=t == 63)
                if t < 64:
                    self.assertIsNone(memory.magnitude)
                else:
                    np.testing.assert_allclose(memory.magnitude, .15 if regime == 'low' else .6, atol=1.e-10)
                if t-63 in study.LAGS:
                    y = memory.memory.state+.03*noise[:, 0, len(results)]
                    results.append(np.mean(np.sum((memory.read(y)-values[:, 0, 63])**2, 1)))
            np.testing.assert_allclose(results, ref[0, :, -1], atol=1.e-7, rtol=0.)
            self.assertEqual(sum(a.size for a in memory.memory[2:])+memory.magnitude.size, 68)
            with self.assertRaises(ValueError):
                memory.write(key, values[:, 0, -1], alpha=.995, beta=1., mark=True)
            with self.assertRaises(ValueError):
                memory.write(key, values[:, 0, -1], alpha=.995, beta=1.)


if __name__ == '__main__':
    unittest.main()
