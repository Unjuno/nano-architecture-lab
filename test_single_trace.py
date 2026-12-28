import unittest

import numpy as np

from lab import unit
from single_trace import SingleTrace
from trace_read import CorrelatedDirection, WriteDirection


class SingleTraceTest(unittest.TestCase):
    def test_one_vector_reuse_and_dense_identity(self):
        rng = np.random.default_rng(126)
        batch, dim = 3, 7
        for mark in (0, 11, 31):
            full = CorrelatedDirection(batch, dim)
            compressed = SingleTrace(batch, dim)
            storage = compressed.vector
            self.assertIsNone(compressed.direction)
            for i in range(32):
                k = unit(rng.normal(size=(batch, dim)))
                r = rng.uniform(-1, 1, batch)
                if i % 4 == 0:
                    r[:2] = [-1, 1]
                a, b = rng.uniform(0., 1., (2, batch))
                for tracker in (full, compressed):
                    tracker.push(k, corr=r, alpha=a, beta=b, mark=i == mark)
                self.assertIs(compressed.vector, storage)
                if i >= mark:
                    np.testing.assert_array_equal(compressed.direction, full.direction)
                    self.assertEqual(compressed.direction.size+compressed.product.size,
                                     batch*(dim+1))
                else:
                    np.testing.assert_array_equal(compressed.vector, full.current)
            with self.assertRaisesRegex(ValueError, 'one marked'):
                compressed.push(k, corr=0., alpha=1., beta=1., mark=True)

    def test_cosines_are_needed_only_in_selected_phase(self):
        k = np.array([[1., 0.]])
        for flag in (True, False):
            tracker = SingleTrace(1, 2, before=flag, after=not flag)
            kwargs = dict(alpha=.9, beta=.5)
            tracker.push(k, corr=.2 if flag else None, mark=True, **kwargs)
            tracker.push(k[:, ::-1], corr=None if flag else .5, **kwargs)
            np.testing.assert_allclose(tracker.direction, [[.45, 0. if flag else .25]])
        with self.assertRaisesRegex(ValueError, 'missing'):
            SingleTrace(1, 2).push(k, alpha=1., beta=1.)
        with self.assertRaisesRegex(ValueError, 'invalid'):
            SingleTrace(1, 2).push(k, corr=-2., alpha=1., beta=1.)

    def test_no_correlation_reduces_to_write_direction(self):
        rng = np.random.default_rng(59)
        reference = WriteDirection()
        tracker = SingleTrace(4, 5, before=False, after=False)
        for t in range(15):
            key = unit(rng.normal(size=(4, 5)))
            for obj in (tracker, reference):
                obj.push(key, alpha=.9, beta=.3, mark=t == 4)
            if t >= 4:
                np.testing.assert_array_equal(tracker.direction, reference.direction)
