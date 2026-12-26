import unittest

import numpy as np

from cross_readout import readouts as previous
from key_chain import tangent, tangent_samples
from key_switch import path_gate, streams
from partition_gate import estimates, groups, readouts


class PartitionTests(unittest.TestCase):
    def setUp(self):
        self.keys = next(streams(10, 30600, batch=16))[2][:, 1:]
        self.samples = tangent_samples(self.keys)
        self.sq = (self.keys[:, 1:]*self.keys[:, :-1]).sum(-1)**2

    def test_all_samples_once(self):
        for size in (23, 24, 26, 30, 38, 46):
            for count in (2, 4, 8):
                for layout in ('blocks', 'stride'):
                    idx = groups(size, count, layout)
                    np.testing.assert_array_equal(np.sort(np.concatenate(idx)), np.arange(size))
                    self.assertLessEqual(np.ptp([len(i) for i in idx]), 1)

    def test_previous_halves(self):
        for n in (25, 48):
            k = self.keys[:, :n]
            samples = tangent_samples(k)
            dims = estimates(samples, groups(n-2, 2, 'halves'), 4.)
            _, output, _ = readouts(self.sq[:, :n-1], dims)
            ref = dict(previous(k, np.ones(k.shape[:2]), (.667, 0., 1.)))
            np.testing.assert_allclose(output, ref['halves', 'none'].mean(0))

    def test_single_group_and_identical_gates(self):
        dims = estimates(self.samples, groups(46, 1, 'blocks'), 4.)
        np.testing.assert_allclose(dims[:, 0], tangent(self.keys))
        a, b, var = readouts(self.sq, np.tile(dims, (1, 4)))
        np.testing.assert_allclose(a, b)
        np.testing.assert_allclose(var, 0., atol=1e-14)

    def test_averaging_identity(self):
        dims = estimates(self.samples, groups(46, 4, 'stride'), 1.)
        a, b, var = readouts(self.sq, dims)
        members = np.array([path_gate(self.sq, d[:, None]) for d in dims.T])
        np.testing.assert_allclose(a, path_gate(self.sq, dims.mean(1, keepdims=True)))
        np.testing.assert_allclose(b, members.mean(0))
        np.testing.assert_allclose(((members-.4)**2).mean(0), (b-.4)**2 + var)
        np.testing.assert_array_equal(b[:, -1], 1.)


if __name__ == '__main__':
    unittest.main()
