import io
import unittest
from unittest.mock import patch

import numpy as np

import gate_shrink as model
import steep_only as prior
from test_slope_mixture import examples, policy


class GateShrinkTest(unittest.TestCase):
    def test_threshold_and_ties(self):
        self.assertTrue(set(model.TRAIN).isdisjoint(model.TEST))
        self.assertTrue(set(model.TRAIN).isdisjoint(prior.TEST))
        dest = np.zeros((4, 4), int)
        args = examples()
        gate = np.array([.1, .2, .15, .25])
        records = [(4, (dest, (*args, gate)))]
        with patch.object(model, 'TRAIN', range(4)):
            threshold = model.train(io.StringIO(), records, 5., 1.)
            self.assertEqual(threshold, .15)
            gate[:] = .1
            with self.assertRaises(ValueError):
                model.train(io.StringIO(), records, 5., 1.)

    def test_paired_mask_and_shuffle(self):
        dest = np.zeros((4, 4), int)
        dest[2, 2] = 1
        args = examples()
        gate = np.array([.1, .2, .15, .25])
        result = model.compare(dest, (*args, gate), 5., 9., policy()[:3], .15)
        m = dict(zip(model.METRICS, result.T, strict=True))
        old = prior.compare(*args, scale=5., high=9., policy=policy()[:3])[:, 0]
        np.testing.assert_array_equal(m['selected'], [0., .5, 0., 0.])
        np.testing.assert_array_equal(m['ties'], [0., 0., .5, 0.])
        np.testing.assert_allclose(m['vs_129'], [0., old[1], 0., 0.])
        np.testing.assert_allclose(m['vs_129']-m['vs_131'], old)
        np.testing.assert_allclose(m['vs_shuffle'], [-old[0]/2, old[1]/2, 0., 0.])
        np.testing.assert_allclose(m['cost']-m['benefit'], m['vs_129'])
