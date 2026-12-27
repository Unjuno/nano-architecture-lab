import io
import unittest
from unittest.mock import patch

import numpy as np

import gate_shrink as full
import prefix_gate as model
from strong_double import gate_windows
from test_slope_mixture import examples, policy


class PrefixGateTest(unittest.TestCase):
    def test_odd_split_and_suffix_independence(self):
        g = np.arange(2*671.).reshape(2, 671)
        whole, first, second = gate_windows(g)
        np.testing.assert_allclose(whole, (335*first+336*second)/671)
        g[:, 335:] = 0.
        np.testing.assert_array_equal(gate_windows(g)[1], first)
        np.testing.assert_array_equal(gate_windows(g)[2], np.zeros(2))
        with self.assertRaises(ValueError):
            gate_windows(g[:, :1])

    def test_window_comparisons(self):
        self.assertTrue(set(model.TEST).isdisjoint(full.TEST))
        dest = np.zeros((4, 4), int)
        gates = np.array([[.2, .1, .15, .1], [.1, .2, .15, .1], [.3, 0., .15, .1]])
        args = examples()
        records = [(4, (dest, (*args, gates)))]
        with patch.object(full, 'TRAIN', range(4)), patch.object(model, 'TRAIN', range(4)):
            th = model.train(io.StringIO(), records, 5., 1.)
        np.testing.assert_allclose(th, [.15, .15, .15])
        data = model.compare(dest, (*args, gates), 5., 9., policy()[:3], th)
        m = dict(zip(model.METRICS, data.T, strict=True))
        np.testing.assert_array_equal(m['changed'], [.5, .5, 0., 0.])
        np.testing.assert_array_equal(m['full_second_changed'], np.zeros(4))
        np.testing.assert_allclose(m['added_loss']+m['removed_loss'], m['vs_full'])
        for i, name in ((0, 'vs_full'), (2, 'vs_second')):
            other = full.compare(dest, (*args, gates[i]), 5., 9., policy()[:3], th[i])
            np.testing.assert_allclose(m[name], m['vs_129']-other[:, 0])
