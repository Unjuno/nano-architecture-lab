"""Storage boundaries, capped inverse identity, and independent trajectory checks."""
import unittest

import numpy as np

from dual_code import coordinates
from dual_read import trial as dual_trial
from examples.half_recovery import run
from half_query import UNIT, StoredQuery, prepare, restore, store
from lab import unit
from row_code import decompose, encode
from storage_precision import FIELDS, metrics, path, trial
from tools import verify_storage_precision as reference
from tools.verify_row_transport import inputs


class StorageTest(unittest.TestCase):
    def test_rounded_bits_and_recovery(self):
        # Round ties to even, including at the smallest subnormal.
        x = np.array([1.+UNIT, 1.+3.*UNIT, 2.**-25, 2.**-24, -2.**-25])
        np.testing.assert_array_equal(store(x, True), [1., 1.+4.*UNIT, 0., 2.**-24, 0.])
        self.assertEqual(store(x, True).dtype, np.float16)
        self.assertEqual(store(x, False).dtype, np.float64)
        with self.assertRaises(ArithmeticError):
            store([np.nan], True)
        with self.assertRaises(ArithmeticError):
            store([70000.], True)
        rng = np.random.default_rng(719)
        for p in [3, 5, 12]:
            for sigma in [.03, .3]:
                matrix = rng.normal(size=(4, 5, p))
                target = unit(rng.normal(size=(4, p)))
                dec = decompose(matrix)
                query = prepare(dec, target, sigma)
                np.testing.assert_allclose(coordinates(matrix, encode(matrix, target), sigma),
                                           query, rtol=0., atol=1.e-10)
                np.testing.assert_allclose(restore(dec, query, sigma), dec.project(target), atol=1.e-12)
                self.assertTrue((np.linalg.norm(query, axis=-1) <= .5/sigma).all())
        empty = decompose(np.zeros((3, 7)))
        np.testing.assert_array_equal(restore(empty, np.ones(3), .3, limit=True), np.zeros(7))

    def test_variance_control_has_bias(self):
        example = run()
        self.assertLess(example[1, 2], example[1, 3])
        self.assertGreater(example[3, 2], example[3, 3])
        self.assertLess(example[0, 4], 1.e-12)
        self.assertGreater(example[3, 4], .59)
        for sigma in [.03, .3]:
            singular = np.array([1., .1, sigma*np.sqrt(UNIT)*.5, 1.e-10])
            factor = decompose(np.diag(singular))
            h = np.full(4, .4)
            x = prepare(factor, h, sigma)
            scaled = np.minimum(1., singular/(sigma*np.sqrt(UNIT)))
            loss = h*(1.-scaled)*sigma**2/(singular**2+sigma**2)
            np.testing.assert_allclose(h-restore(factor, x, sigma, limit=True), loss, atol=1.e-12)
            perturb = np.full_like(x, 1.e-6)
            difference = restore(factor, x+perturb, sigma, limit=True)-restore(factor, x, sigma, limit=True)
            self.assertLessEqual(np.linalg.norm(difference),
                                 (1.+sigma/np.sqrt(UNIT))*np.linalg.norm(perturb))

    def test_streaming_api_and_observation_only(self):
        keys, values, noise = inputs(range(718, 720), 16)
        expected = path(keys, values, noise, .5)
        for kind, small_state, small_query, limit in [('K', False, False, False),
                                                       ('S', True, False, False),
                                                       ('X', False, True, False),
                                                       ('B', True, True, False),
                                                       ('C', True, True, True)]:
            sigma = .30
            memory = StoredQuery(np.zeros((4, 16, 16)), sigma, small_state, small_query, limit)
            with self.assertRaises(ValueError):
                memory.read(memory.state)
            for t in range(72):
                k = np.tile(keys[:, t], (2, 1))
                v = values[:, :, t].reshape(4, 16)
                memory = memory.write(k, v, alpha=.995, beta=1. if t == 63 else .5, mark=t == 63)
            self.assertEqual(memory.state.dtype, np.float16 if small_state else np.float64)
            self.assertEqual(memory.query.dtype, np.float16 if small_query else np.float64)
            answer = memory.read(memory.state+sigma*noise[:, :, 1].reshape(4, 16, 16))
            loss = np.sum((answer.reshape(2, 2, 16)-values[:, :, 63])**2, -1).mean(0)
            np.testing.assert_allclose(loss, expected[:, 1, 1, FIELDS.index(kind)], atol=1.e-10, rtol=0.)
            with self.assertRaises(ValueError):
                memory.write(k, v, alpha=.9, beta=1., mark=True)
            with self.assertRaises(ValueError):
                memory.read(answer)

    def test_independent_qr_and_float64_baseline(self):
        seeds = range(722, 724)
        data, independent = trial(seeds), reference.trial(seeds)
        np.testing.assert_allclose(data, independent, rtol=0., atol=1.e-7)
        baseline, _ = dual_trial(seeds, widths=(16,))
        for i, mode in enumerate(('N', 'K')):
            np.testing.assert_allclose(data[:, 1, ..., FIELDS.index(mode)],
                                       baseline[:, 0, ..., i+2], rtol=0., atol=1.e-7)
        for left, right, size in zip(metrics(data), reference.summaries(independent),
                                     (120, 720), strict=True):
            self.assertEqual(len(left), size)
            self.assertEqual(list(left), list(right))
            np.testing.assert_allclose(list(left.values()), list(right.values()), atol=1.e-7, rtol=0.)
        with self.assertRaises(ValueError):
            metrics(data[:, :2])
