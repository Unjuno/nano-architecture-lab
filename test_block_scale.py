import itertools
import unittest

import numpy as np

import block_scale as block
import block_transfer
import tail_switch
from value_switch import decide


class BlockScaleTest(unittest.TestCase):
    scales = [1.1, .76, .93, 1.46]

    def test_baselines_reproduce_switch(self):
        args = (41500, .98, 576, self.scales)
        x = block.trial(*args, batch=3)
        y = tail_switch.trial(*args, batch=3)
        np.testing.assert_allclose(x[:2, :, 0].T, y[:, :2], atol=1e-14)
        np.testing.assert_allclose(x[0, :, 1], -y[:, 2], atol=1e-14)

    def test_boundaries_and_capacity(self):
        tracker = block.Blocks(4, 2)
        for j in range(2, 13):
            tracker.push(j, np.array([.6 if j <= 4 else -.4 if j <= 8 else 0.]))
            if j == 4:
                np.testing.assert_array_equal(tracker.codes[0], [1])
        np.testing.assert_array_equal(np.stack(tracker.codes), [[-1], [0]])
        self.assertEqual(tracker.count, 0)
        dots = np.random.default_rng(0).uniform(-1, 1, (3, 2, 767))
        m, _ = block.selectors(dots, self.scales)
        for width in block.WIDTHS:
            idx = block.RULES.index(f'block{width}')
            for j in (2, 24, 25, 96, 97, 576, 577, 672):
                start = (j-1)//width*width
                mean = dots[..., max(0, start-1):start+width-1].mean(-1)
                expected = np.array(self.scales)[decide(mean)+2]
                np.testing.assert_array_equal(m[idx, ..., j-2], expected)

    def test_shuffle_averages_losses_after_squaring(self):
        rng = np.random.default_rng(1)
        dots = np.repeat([-.4, 0., .4, 0.], 96)[None, None, 1:]
        gate, p, s = rng.uniform(0, .45, size=(3, 1, 1, 287))
        x = block.losses(dots, self.scales, gate, p, s)
        expected = []
        for perm in itertools.permutations(self.scales[1:]):
            m = np.repeat(perm, 96)[1:]
            expected.append((((m*gate)**2-gate**2)*p-2*(m-1)*gate*s).sum()/384)
        self.assertAlmostEqual(x[-1, 0, 0], np.mean(expected))

    def test_schedules(self):
        for flips in (1, 3):
            a, b = block_transfer.schedules(41501, 8, flips)
            np.testing.assert_array_equal(a, -b)
            np.testing.assert_array_equal((np.diff(a, axis=1) != 0).sum(1), flips)
            self.assertTrue((a[:, 0] > 0).all())
            self.assertTrue((a[:, -1] < 0).all())
        self.assertTrue(np.array_equal(block_transfer.schedules(41501, 8, 1)[0][:, 480:],
                                       block_transfer.schedules(41501, 8, 3)[0][:, 480:]))

    def test_mismatch_uses_only_older_queries(self):
        from block_strength import mismatch
        expected = np.full((2, 768), .4)
        dots = np.full((2, 767), .4)
        dots[:, -96:] = -.4
        self.assertEqual(mismatch(dots, expected, 24), 0.)
        dots[:, :23] = -.4
        self.assertAlmostEqual(mismatch(dots, expected, 24), 23/671)
        self.assertEqual(mismatch(dots, expected, 96), 0.)
