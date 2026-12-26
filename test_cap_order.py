import unittest

import numpy as np

from age_gate import prefixes
from cap_order import FIELDS, evaluate, variants
from cap_power import compare
from key_chain import tangent_samples
from key_switch import streams
from partition_gate import estimates, evaluate as previous, groups


class CapOrderTests(unittest.TestCase):
    def test_crossing_boundary(self):
        raw = np.array([[10., 20.], [5., 8.], [16., 18.]])
        d = variants(raw)
        np.testing.assert_allclose(d['before'][:, 0], [12.5, 6.5, 15])
        np.testing.assert_allclose(d['after'][:, 0], [15, 6.5, 15])
        np.testing.assert_allclose(d['uncapped'][:, 0], [15, 6.5, 17])

    def test_lower_bound_and_default(self):
        keys = next(streams(15, 30900, 32))[2][:, 1:]
        samples = tangent_samples(keys)
        idx = groups(samples.shape[1], 8, 'blocks')
        raw = estimates(samples, idx, .5, upper=None)
        self.assertGreater(raw.max(), 15)
        self.assertGreaterEqual(raw.min(), 2)
        np.testing.assert_array_equal(np.minimum(raw, 15), estimates(samples, idx, .5))
        d = variants(raw)
        self.assertTrue(np.all(d['before'] <= d['after'] + 1e-12))
        self.assertTrue(np.all(d['after'] <= d['uncapped']))

    def test_power_control_and_readout(self):
        keys = next(streams(12, 30902, 16))[2][:, :29]
        _, power, signal = next(prefixes(keys, (28,)))
        args = keys[:, 1:], power[:, 1:], signal[:, 1:], 12
        scores = compare(*args)
        ref = dict(evaluate(*args))
        for mode in ('before', 'after', 'uncapped'):
            self.assertAlmostEqual(scores[mode, 'raw'][1],
                                   ref[8, .5, mode][FIELDS.index('risk')])
        for name in ('raw', 'calibrated'):
            means = [scores[mode, name][0] for mode in ('before', 'after', 'uncapped')]
            self.assertLessEqual(means[0], means[1])
            self.assertLessEqual(means[1], means[2])
            self.assertTrue(all(0 <= x <= 1 for x in means))
        unit_power = compare(args[0], np.ones_like(args[1]), args[2], args[3])
        for mode in ('before', 'after', 'uncapped', 'known'):
            np.testing.assert_allclose(unit_power[mode, 'raw'], unit_power[mode, 'calibrated'])

    def test_previous_baseline_and_decomposition(self):
        keys = next(streams(15, 30901, 16))[2][:, :29]
        _, p, s = next(prefixes(keys, (28,)))
        args = keys[:, 1:], p[:, 1:], s[:, 1:]
        reference = dict(previous(*args))
        for (k, prior, mode), values in evaluate(*args, 15):
            row = dict(zip(FIELDS, values))
            base, risk = reference['blocks', k, prior][:2]
            self.assertAlmostEqual(row['risk'] - row['vs_base'], base)
            self.assertAlmostEqual(row['risk'] - row['vs_before'], risk)
            self.assertAlmostEqual(row['vs_before'], row['linear'] + row['quadratic'])
            self.assertGreaterEqual(row['quadratic'], 0)
            if mode != 'uncapped':
                self.assertEqual(row['above15'], 0)
                self.assertAlmostEqual(row['vs_matched_cap'], row['vs_pooled'])
            if k * prior == 4:
                self.assertAlmostEqual(row['vs_base'], row['vs_pooled'])


if __name__ == '__main__':
    unittest.main()
