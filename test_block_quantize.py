import unittest

import numpy as np

import block_interpolate
import block_quantize as q


class QuantizeTest(unittest.TestCase):
    scales = [1.08, .76, .93, 1.46]

    def test_bit_order_and_round_trip(self):
        codes = np.array([0, 1, 2, 3])
        self.assertEqual(q.pack(codes, 2).tobytes(), bytes([0x1b]))
        rng = np.random.default_rng(47)
        for bits in range(1, 9):
            x = rng.integers(0, 2**bits, size=(3, 5, 28))
            buf = q.pack(x, bits)
            self.assertEqual(buf.shape, (3, 5, (28*bits+7)//8))
            np.testing.assert_array_equal(q.unpack(buf, bits, 28), x)
            expected = ''.join(format(v, f'0{bits}b') for v in x[0, 0])
            self.assertEqual(np.unpackbits(buf[0, 0]).tolist()[:28*bits], list(map(int, expected)))

    def test_reject_out_of_range(self):
        for bad in (np.array([-1]), np.array([4]), np.array([1.5])):
            with self.assertRaises(ValueError):
                q.pack(bad, 2)
        with self.assertRaises(ValueError):
            q.unpack(np.array([0], dtype=np.uint8), 3, 4)

    def test_neutral_and_endpoints(self):
        x = np.array([-.8, -.4, 0., .4, .8])
        for method, bits in q.DESIGNS:
            y = q.decode_scales(x, self.scales, method, bits)
            np.testing.assert_allclose(y[[0, 1, 3, 4]], [.76, .76, 1.46, 1.46])
            if method in ('center', 'linear', 'short'):
                self.assertAlmostEqual(y[2], .93)

    def test_previous_baselines(self):
        args = 42200, self.scales, .98, 2
        old = block_interpolate.trial(*args)
        new = q.trial(*args)
        np.testing.assert_allclose(new[[1, 0], :, 0], old[:2, :, 0], atol=1e-14)
        np.testing.assert_allclose(new[:, :, 2], new[:, :, 0]-new[1, :, 0], atol=1e-14)

    def test_budget_baselines(self):
        import block_budget as budget

        args = 42201, self.scales, .93, 2
        x = budget.trial(*args)
        prev = q.trial(*args)
        for bits in (3, 4):
            idx = budget.DESIGNS.index((24, bits))
            np.testing.assert_allclose(x[idx, :, :2], prev[q.DESIGNS.index(('gain', bits)), :, :2],
                                       atol=1e-14)
        for i, (width, bits) in enumerate(budget.DESIGNS):
            if width != 24 and bits != 64:
                self.assertEqual(672//width*bits, 112)
            if bits == 64:
                np.testing.assert_array_equal(x[i, :, 2], 0.)

    def test_codebook_partition(self):
        import block_codebook as book

        weights = np.arange(1, 33)
        targets = np.repeat([.77, .91, 1.03, 1.4], [4, 8, 12, 8])
        cuts, levels = book.fit(np.stack([weights, weights*targets]), self.scales)
        np.testing.assert_allclose(cuts, book.CUTS[[3, 11, 23]])
        samples = np.r_[book.CUTS, .8]
        np.testing.assert_allclose(book.quantize(samples, cuts, levels), targets)
        with self.assertRaises(ValueError):
            book.fit(np.zeros((2, 32)), self.scales)
