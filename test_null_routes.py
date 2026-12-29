"""Zero, weak and variable writes, with and without direction transplants."""
import unittest

import numpy as np

from conditional_mark import ConditionalMark
from examples.vanishing_write import run
from null_read import MomentRoot, paths, plan, transplant
from null_routes import metrics, trial
from tools import verify_null_routes as reference


class NullRoutesTest(unittest.TestCase):
    def test_rank_jump_and_continuity_contrast(self):
        absent, weak = run(0.), run(.001)
        self.assertEqual((absent.rank, weak.rank), (1, 2))
        self.assertAlmostEqual(absent.raw[1], 100.)
        self.assertEqual(absent.restricted[1], 0.)
        self.assertEqual(absent.smooth[1], 0.)
        self.assertGreater(weak.restricted[1], 99.)
        self.assertLess(weak.smooth[1], .01)
        self.assertAlmostEqual(weak.smooth[1], .999e-6/(.01+.001**2)**2)

    def test_root_recurrence_and_different_spectra(self):
        rng = np.random.default_rng(924)
        initial = rng.normal(size=(8, 9, 3))
        target = np.broadcast_to(np.array([.6, 0., .8]), (8, 3))
        old = rng.normal(size=(8, 9))
        root = MomentRoot(initial, target)
        measured = ConditionalMark.mark(initial, target)
        decay = 1.
        required = []
        for j, beta in enumerate((0., .3, .9, 1., .02, .8)):
            k = rng.normal(size=(8, 9))
            k /= np.linalg.norm(k, axis=-1, keepdims=True)
            if beta > 0.:
                required.append(k)
            args = dict(alpha=.98+j*.002, beta=beta, corr=(.9 if j % 2 else -.4))
            decay *= args['alpha']
            root = root.advance(k, **args)
            measured = measured.advance(k, **args)
            gram = root.factor @ root.factor.swapaxes(1, 2)
            np.testing.assert_allclose(gram, measured.moments.gram, rtol=0., atol=1.e-12)
            p = plan(root.factor, old*decay, .3)
            basis, _ = np.linalg.qr(np.concatenate([initial, *[z[..., None] for z in required]], -1))
            null = old[..., None]-basis @ (basis.swapaxes(1, 2) @ old[..., None])
            np.testing.assert_allclose(p.energy, decay**2*np.sum(null**2, (1, 2))/.09, atol=1.e-10)
            np.testing.assert_array_equal(p.rank, np.full(8, 3+len(required)))
            v = gram+.09*np.eye(9)
            np.testing.assert_allclose((v @ p.raw[..., None])[..., 0], decay*old, atol=1.e-11)
            np.testing.assert_allclose(v @ p.smooth[..., None], gram @ p.raw[..., None], atol=1.e-11)

    def test_caps_and_zero_vectors(self):
        a = np.array([[.6, .8], [.03, .04], [0., 0.], [9., 12.]])
        b = np.array([[0., .5], [0., 2.], [1., 0.], [1., 3.]])
        np.testing.assert_allclose(transplant(a, b), [[.3, .4], [.6, .8], [0., 0.], [.6, .8]])
        p = plan(np.eye(2), np.array([1., .4]), .3)
        y = paths(np.eye(2), p)
        np.testing.assert_array_equal(y[:4], np.repeat(y[:1], 4, axis=0))
        np.testing.assert_array_equal(paths(np.zeros((2, 3)), p), np.zeros((5, 3)))

    def test_invalid(self):
        for x, u, sigma in [(np.eye(3), [1., 2.], .1), ([[np.inf]], [0.], 1.),
                            (np.zeros((2, 0)), [1., 0.], .2), (np.eye(2), [1., 0.], 0.),
                            (np.eye(2), [np.nan, 0.], .2)]:
            with self.assertRaises(ValueError):
                plan(x, u, sigma)
        root = MomentRoot(np.eye(2), np.array([1., 0.]))
        with self.assertRaises(ValueError):
            root.advance([1., 0.], alpha=.9, beta=.1, corr=1.1)
        with self.assertRaises(ValueError):
            paths(np.eye(3), run(0.))

    def test_full_history_and_all_panel_labels(self):
        seeds = range(892, 897)
        result = trial(seeds)
        other = reference.trial(seeds)
        np.testing.assert_allclose(result, other, rtol=0., atol=1.e-8)
        for a, b, n in zip(metrics(result), reference.summaries(other), (176, 864), strict=True):
            self.assertEqual(len(a), n)
            self.assertEqual(list(a), list(b))
            np.testing.assert_allclose(list(a.values()), list(b.values()), rtol=0., atol=1.e-8)
        # N and U coincide at full rank.
        np.testing.assert_array_equal(result[:, :, 1:, :, 2:, 0], result[:, :, 1:, :, 2:, 1])
        with self.assertRaises(ValueError):
            metrics(result[..., :-1])
