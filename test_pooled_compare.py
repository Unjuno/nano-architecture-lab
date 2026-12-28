from importlib.util import find_spec
from pathlib import Path
import unittest

import numpy as np

import first_components
import pooled_compare as model
from pooled_read import pooled_read, pooled_size
import timed_compare

ROOT = Path(__file__).resolve().parent


def calibration():
    with (ROOT / 'length_reference.csv').open() as handle:
        return model.load_reference(handle)


class PooledReadTest(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(492)
        self.y = rng.normal(size=(2, 64, 8, 6))
        self.q = rng.normal(size=(2, 64, 8))
        self.target = rng.normal(size=(2, 64, 6))
        self.target /= np.linalg.norm(self.target, axis=-1, keepdims=True)

    def test_current_peers_only(self):
        def read(y, q):
            return pooled_read(y, q, lag=8, beta=.5, sigma=.03).output

        self.q *= .1
        original = read(self.y, self.q)
        self.y[0, 13] *= 30.
        new = read(self.y, self.q)
        self.assertTrue((np.linalg.norm(new[0, :16]-original[0, :16], axis=-1) > .001).all())
        np.testing.assert_array_equal(original[0, 16:], new[0, 16:])
        np.testing.assert_array_equal(original[1], new[1])
        direct = read(self.y[0, :16], self.q[0, :16])
        np.testing.assert_allclose(direct, new[0, :16], atol=1e-15)

    def test_small_handcrafted_groups(self):
        squares = (np.arange(64, dtype=float)+1.)**2
        leave, cross = model.controls(squares)
        for size in (4, 16):
            got = pooled_size(squares, size)
            for i in range(64):
                peers = np.arange(64)//size == i//size
                self.assertAlmostEqual(got[i]**2, squares[peers].mean())
                if size == 16:
                    opposite = ~peers & (np.arange(64)//32 == i//32)
                    peers[i] = False
                    self.assertAlmostEqual(leave[i]**2, squares[peers].mean())
                    self.assertAlmostEqual(cross[i]**2, squares[opposite].mean())

    def test_missing_or_incomplete_group(self):
        self.q[0, :16] = 0.
        self.y[1, 32] = 0.
        with np.errstate(all='raise'):
            r = pooled_read(self.y, self.q, lag=1, beta=1., sigma=.3)
        self.assertEqual(r.absent.sum(), 17)
        np.testing.assert_array_equal(r.output[r.absent], 0.)
        np.testing.assert_array_equal(r.length[r.absent], 0.)
        for x, group in [([], 4), ([-1.], 1), ([np.inf], 1), ([1., 1.], 0), (np.ones(31), 4)]:
            with self.assertRaises(ValueError):
                pooled_size(x, group)
        with self.assertRaises(ValueError):
            model.controls(np.ones(16))
        with self.assertRaises(ValueError):
            pooled_read(self.y, self.q[0], lag=1, beta=1., sigma=.3)

    def test_output_matches_report_including_no_rotation_and_no_pooling(self):
        for t, selected in [(1, True), (8, False)]:
            rows = model.score(self.y, self.q, self.target, 2., selected)
            for count, method in [(1, 'S'), (4, 'B4'), (16, 'B16')]:
                r = pooled_read(self.y, self.q, lag=t, beta=.5, sigma=.30, group=count)
                self.assertTrue((r.length <= 1.).all())
                np.testing.assert_allclose(np.linalg.norm(r.output, axis=-1), r.length)
                err = ((r.output-self.target)**2).sum(-1).reshape(2, 2, 32)
                np.testing.assert_allclose(rows[:, model.METHODS.index(method)], err.mean((0, 2)))
            np.testing.assert_allclose(rows[:, 2]-rows[:, 4], rows[:, -4]+rows[:, -3], atol=1e-14)


class PooledCompareTest(unittest.TestCase):
    def test_block_labels_and_independence(self):
        self.assertGreater(model.TEST[0], first_components.TEST[-1])
        self.assertEqual(len(model.TEST), 32768)
        self.assertEqual(len(model.GROUPS), 1024)
        self.assertEqual(model.GROUPS[-1]+31, model.TEST[-1])
        with self.assertRaises(ValueError):
            model.trial([19], calibration())
        with self.assertRaises(ValueError):
            model.inputs([19], 'unknown')

    def test_pulse_reproduces_experiment_216(self):
        seeds = range(317, 349)
        b = calibration()
        inputs = model.inputs(seeds, 'pulse')
        for j, beta in enumerate((.5, 1.)):
            panel = model.replay(*inputs, beta, b[2*j])
            baseline = timed_compare.replay(*inputs, .995, beta, b[2*j], np.ones((2, 4)))
            np.testing.assert_allclose(panel[0, ..., :3], baseline[..., [0, 4, 5]].mean(0),
                                       rtol=0., atol=1.e-14)
            np.testing.assert_array_equal(panel[:, :, -1, 4], panel[:, :, -1, 7])

    @unittest.skipUnless(find_spec('scipy'), 'SciPy needed for full-history verification')
    def test_independent_block_calculation(self):
        from tools import verify_pooled_compare as dense
        seeds = range(417, 481)
        x = model.trial(seeds, calibration())
        y = dense.scores(dense.features(seeds))
        np.testing.assert_allclose(x, y, rtol=0., atol=2.e-13)
        for got, expected, n in zip(model.metrics(x), dense.summaries(y), [104, 1080], strict=True):
            self.assertEqual(len(got), n)
            self.assertEqual(list(got), list(expected))
            np.testing.assert_allclose(list(got.values()), list(expected.values()),
                                       rtol=0., atol=2.e-13)
