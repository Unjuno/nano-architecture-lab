import unittest

import numpy as np

import sign_buffer
import sign_capacity as cap
import sign_memory
from sign_alignment import CONDITIONS, generate
from value_switch import BEFORE, trace


class CapacityTest(unittest.TestCase):
    def test_original_endpoints(self):
        seed, batch = 40500, 4
        keys, values = cap.data(seed, batch, 96)
        rows = trace(5, 10, .93, 0., seed, batch, BEFORE, CONDITIONS, generate)
        checkpoints = cap.checkpoints(keys, values, range(25, 49))
        for (n, neutral, positive, delta), row in zip(checkpoints, rows, strict=True):
            np.testing.assert_array_equal(np.tile(neutral, 3), row[2])
            np.testing.assert_array_equal(np.tile(positive, 3), row[3])
            np.testing.assert_allclose(delta.reshape(-1, n), row[4], atol=1e-14)
        expected = sign_memory.trial(5, 10, .93, 0., seed, batch)
        results = cap.trial(seed, batch, tuple(range(25, 49)))
        avg = np.mean([results[n, 'all'] for n in range(25, 49)], axis=0)
        np.testing.assert_allclose(avg[:, :, 3], -expected[-3:, :, 0], atol=1e-14)
        np.testing.assert_allclose(avg[:, :, :2], expected[-3:, :, 3:5], atol=1e-14)

    def test_continuation(self):
        short = cap.data(40501, 3, 96)
        long = cap.data(40501, 3, 192)
        for a, b in zip(short, long):
            np.testing.assert_allclose(a, b[:, :97], atol=1e-14)
            np.testing.assert_allclose(np.linalg.norm(b, axis=2), 1., atol=1e-14)
        keys, values = long
        np.testing.assert_allclose((keys[:, 1:-1]*keys[:, 2:]).sum(2), .93, atol=1e-14)
        corr = (values[:, 48:-1]*values[:, 49:]).sum(2)
        self.assertTrue((corr[:3] <= 0).all())
        self.assertTrue((corr[3:6] >= 0).all())

    def test_partition(self):
        rows = cap.trial(40502, 2, (96,), (64,))
        combined = np.zeros_like(rows[96, 'all'])
        for (_, age), x in rows.items():
            if age != 'all':
                lo, hi = map(int, age.split('-'))
                combined += x*(hi-lo+1)
        combined[:, :, :2] /= 95
        combined[:, :, 2:] /= 96
        np.testing.assert_allclose(combined, rows[96, 'all'], atol=1e-14)

    def test_ring(self):
        ring = sign_buffer.Recent((2,), 3)
        for x in [.7, .7, .1, -.2]:
            ring.push(np.array([x, -x]))
        np.testing.assert_array_equal(ring.read(np.arange(1, 5)),
                                      [[-1, 0, 1, 1], [1, 0, -1, -1]])
        self.assertEqual(ring.codes.nbytes, 6)
        np.testing.assert_array_equal(ring.read(1), [[-1], [1]])
        for bad in (0, 5, 2.5):
            with self.assertRaises(ValueError):
                ring.read(bad)

    def test_buffer_at_capacity(self):
        x = sign_buffer.trial(40503, 3, (48, 96))
        for i, name in enumerate(('last48', 'last96')):
            row = x[i, sign_buffer.RULES.index(name)]
            np.testing.assert_allclose(row, x[i, 0], atol=1e-14)
