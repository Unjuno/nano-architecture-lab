import io
import unittest

import numpy as np

import low_prefix as model
import prefix_gate as prior
from test_slope_mixture import examples, policy


class LowPrefixTest(unittest.TestCase):
    def test_frozen(self):
        for ids in (prior.TRAIN, prior.TEST):
            self.assertTrue(set(ids).isdisjoint(model.TEST))
        with open('prefix_threshold.csv') as stream:
            self.assertEqual(model.read_thresholds(stream)[1], 1.6952909627431426e-06)
        for x in ('nan', '-1', '1\nfirst,2'):
            with self.assertRaises(ValueError):
                model.read_thresholds(io.StringIO('window,median\nsecond,3\nfull,2\nfirst,'+x))
        with self.assertRaises(ValueError):
            model.experiment(io.StringIO(), [], 5., high=9., policy=policy()[:3], thresholds=None)

    def test_complement_and_full_disagreement(self):
        args = examples()
        args[0][0, :] = -12.
        g = np.array([[2., 1., 2., 1.], [1., 1., 2., 2.], [3., 1., 2., 0.]])
        inputs = (np.zeros((4, 4), int), (*args, g), 5., 9., policy()[:3], np.ones(3))
        metrics = dict(zip(model.METRICS, model.compare(*inputs).T, strict=True))
        old = dict(zip(prior.METRICS, prior.compare(*inputs).T, strict=True))
        np.testing.assert_array_equal(metrics['selected'], [1., .5, 0., 0.])
        np.testing.assert_array_equal(metrics['changed'], [0., .5, .5, 0.])
        np.testing.assert_allclose(metrics['vs_129'], -old['vs_131'])
        np.testing.assert_allclose(metrics['vs_131'], -old['vs_129'])
        np.testing.assert_allclose(metrics['vs_shuffle'], -old['vs_shuffle'])
        for key, parts in [('steep', ('both', 'neither', 'changed')),
                           ('vs_129', ('both_vs_129', 'added_loss')),
                           ('vs_131', ('neither_vs_131', 'removed_loss')),
                           ('vs_full', ('added_loss', 'removed_loss'))]:
            np.testing.assert_allclose(metrics[key], sum(metrics[k] for k in parts))
