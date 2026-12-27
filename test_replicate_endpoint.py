import csv
import io
import unittest

import numpy as np

import replicate_endpoint as model
from replicate_gain import summarize
from test_slope_mixture import examples


class EndpointReplicationTest(unittest.TestCase):
    def test_frozen_and_directions(self):
        p, c, w, u, d, a, b = examples()
        p[0, :] = -12.
        dest = np.zeros((4, 4), int)
        dest[:, 1] = [0, 1, 0, 1]
        gates = np.array([[2., 1., 2., .5], [1., 1., 2., 2.], [3., 1., 2., 0.]])
        args = (dest, (p, c, w, u, d, a, b, gates), 5., 9.,
                (1., .7, np.array([.2, .8])), np.ones(3))
        values = model.compare(*args)
        np.testing.assert_array_equal(values[:, :len(model.prior.METRICS)], model.prior.compare(*args))
        m = dict(zip(model.METRICS, values.T, strict=True))
        for key in model.DIAGNOSTICS:
            left, right = m['decrease_'+key], m['increase_'+key]
            np.testing.assert_array_equal((left+right)/2, m[key])
            np.testing.assert_array_equal(left[1::2], [0., 0.])
            np.testing.assert_array_equal(right[::2], [0., 0.])
        dest[0, 1] = 2
        with self.assertRaises(ValueError):
            model.compare(*args)

    def test_joint_family(self):
        self.assertTrue(set(model.TEST).isdisjoint(model.prior.TEST))
        data = np.random.default_rng(141).normal(size=(16, 2, len(model.METRICS)))
        out = io.StringIO()
        summarize(out, data, draws=100, metrics=model.METRICS, primary_metrics=model.PRIMARY)
        rows = csv.DictReader(io.StringIO(out.getvalue()))
        joint = {(r['pattern'], r['metric']) for r in rows if r['joint_upper']}
        self.assertEqual(joint, {(p, k) for p in ('step', 'pulse')
                                  for k in ('vs_129', 'vs_138', 'vs_weak_only')})
