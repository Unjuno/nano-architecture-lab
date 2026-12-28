from importlib.util import find_spec
import unittest

import numpy as np

import alignment_gain
import alignment_parts as parts
from empirical_read import empirical_read
from energy_read import compact_read
import first_correlation
from lab import unit


class AlignmentPartsTest(unittest.TestCase):
    def test_unchanged_readout_geometry(self):
        rng = np.random.default_rng(11)
        for p in (3, 6, 21):
            y = rng.normal(size=(4, 6, p))
            queries = rng.normal(size=(4, 2, 6))
            actual = parts.outputs(y, queries)
            for j in range(2):
                q = queries[:, j]
                for i, reader in enumerate([compact_read, empirical_read]):
                    expected = reader(y, q).output
                    np.testing.assert_allclose(actual[:, i, j], expected, atol=1e-13, rtol=0.)
        with self.assertRaises(ValueError):
            parts.outputs(y, queries[:, :1])

    def test_angle_and_length_exchanges(self):
        same = np.array([[[.8, 0.], [.3, 0.]], [[.8, 0.], [0., .8]]])
        out = parts.decompose(same, np.array([[1., 0.], [0., 1.]]))
        np.testing.assert_allclose(out[0, :4], [.04, .04, .49, .49])
        np.testing.assert_allclose(out[1, :4], [1.64, .04, 1.64, .04])
        np.testing.assert_allclose(out[:, 8:10], [[0., -.45], [1.60, 0.]], atol=1.e-13)
        with self.assertRaises(ArithmeticError):
            parts.decompose(np.zeros((2, 2, 4)), np.ones((2, 4)))

    def test_order_averages_and_conservation(self):
        rng = np.random.default_rng(45)
        pair = rng.normal(size=(11, 2, 5))
        target = unit(rng.normal(size=(11, 5)))
        a = parts.decompose(pair, target)
        b = parts.decompose(pair[:, ::-1], target)
        np.testing.assert_allclose(a[:, 0]-a[:, 3], a[:, 8]+a[:, 9], atol=1e-13)
        np.testing.assert_allclose(a[:, :4], b[:, 3::-1], atol=1e-13)
        np.testing.assert_allclose(a[:, 8:10], -b[:, 8:10], atol=1e-13)
        self.assertLess(a[:, -1].max(), 1.e-13)

    def test_reproduces_215_controls(self):
        self.assertEqual(len(parts.TEST), 8192)
        self.assertGreater(parts.TEST[0], first_correlation.TEST[-1])
        seeds = [810, 731, 51]
        widths = [4, 16]
        data = parts.trial(seeds, widths)
        _, baseline, _ = alignment_gain.trial(seeds, widths)
        for i, columns in enumerate([[0, 2], [5, 7]]):
            np.testing.assert_allclose(data[:, :, :, i][..., [0, 3]], baseline[..., columns],
                                       rtol=0., atol=1.e-13)

    @unittest.skipUnless(find_spec('scipy'), 'SciPy needed for independent calculation')
    def test_full_history_and_svd(self):
        from tools import verify_alignment_parts as dense
        seeds = range(23, 27)
        data = parts.trial(seeds)
        alt = dense.trial(seeds)
        np.testing.assert_allclose(data, alt, rtol=0., atol=1.e-12)
        for x, y, n in zip(parts.metrics(data), dense.summaries(alt), [136, 880], strict=True):
            self.assertEqual(len(x), n)
            self.assertEqual(list(x), list(y))
            np.testing.assert_allclose(list(x.values()), list(y.values()), rtol=0., atol=1.e-12)
