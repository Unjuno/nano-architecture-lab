import csv
from pathlib import Path
import unittest

import numpy as np

from compressed_power import compressed
from key_switch import streams
from moment_power import predicted_power
from switch_power import powers


class CompressionTests(unittest.TestCase):
    def test_diagonal_and_trace_projection(self):
        keys = next(streams(5, 29601, 1))[2][:, :9]
        diag, scalar = np.zeros((16, 16)), np.zeros((16, 16))
        for k in keys[0]:
            kk = np.outer(k, k)
            p = np.eye(16) - kk
            diag = np.diag(np.diag(p @ diag @ p + kk))
            scalar = np.eye(16) * np.trace(p @ scalar @ p + kk) / 16
        q = keys[0, 1:]
        result = next(compressed(keys, [8], sigma=0))[1]
        np.testing.assert_allclose(result['diagonal'][0], np.diag(q @ diag @ q.T))
        np.testing.assert_allclose(result['scalar'], scalar[0, 0])

    def test_paired_rotation(self):
        random = next(streams(5, 29602, 8))[2]
        aligned = next(streams(5, 29602, 8, aligned=True))[2]
        np.testing.assert_allclose(random @ random.transpose(0, 2, 1),
                                   aligned @ aligned.transpose(0, 2, 1), atol=1e-13)
        a, b = [next(powers(k, [28]))[1] for k in (random, aligned)]
        np.testing.assert_allclose(a, b, atol=1e-13)
        x, y = [next(compressed(k, [28]))[1] for k in (random, aligned)]
        self.assertEqual(x['scalar'], y['scalar'])
        self.assertGreater(np.abs(x['diagonal'] - y['diagonal']).mean(), .05)

    def test_result_columns_and_conditions(self):
        for name, methods in [('compressed_power', 5), ('compressed_holdout', 5),
                              ('moment_power', 6)]:
            with Path(__file__).with_name(name + '.csv').open() as f:
                rows = list(csv.DictReader(f))
            self.assertEqual(len(rows), 24 * methods)
            self.assertEqual({r['dim'] for r in rows}, {'5', '15'})
            self.assertTrue(all(None not in r and None not in r.values() for r in rows))
            self.assertEqual(len({tuple(r[k] for k in ('dim', 'old', 'new', 'offset', 'method'))
                                  for r in rows}), len(rows))

    def test_single_transition(self):
        x = np.array([[0.], [.25], [.64], [.9025]])
        for dim in (5, 15):
            power = predicted_power(x, dim, sigma=0)
            np.testing.assert_allclose(power[:, 0], (1-x[:, 0])**2 + x[:, 0])
            np.testing.assert_array_equal(power[:, 1], 1.)

    def test_chain_moments(self):
        for dim in (5, 15):
            for old, new, keys in streams(dim, 29600, 1024):
                if old == new:
                    continue
                squared = (keys[:, 1:-1]*keys[:, 2:]).sum(-1)**2
                observed = next(powers(keys, [48]))[1].mean(0)
                expected = predicted_power(squared, dim).mean(0)
                np.testing.assert_allclose(observed, expected, atol=.01)
