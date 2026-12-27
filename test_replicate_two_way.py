import csv
import io
import unittest

import numpy as np

import replicate_two_way as model
from replicate_gain import summarize
from test_slope_mixture import examples, policy


class TwoWayTest(unittest.TestCase):
    def test_primary_and_controls(self):
        p, c, w, u, d, a, b = examples()
        p[0, :] = -12.
        gates = np.array([[2., 1., 2., 1.], [1., 1., 2., 2.], [3., 1., 2., 0.]])
        args = (np.zeros((4, 4), int), (p, c, w, u, d, a, b, gates), 5., 9.,
                policy()[:3], np.ones(3))
        m = dict(zip(model.METRICS, model.compare(*args).T, strict=True))
        x, y = [np.clip(u+t*d, 0., 2.) for t in (5.625, 9.)]

        def risk(r):
            z = x+np.where(p < -11, r, .2)[..., None]*(y-x)
            return ((p <= -10)*(w*(a*z-b)**2).sum(-1)).mean(0)

        actual = risk([.8, 1., 1., 1.])
        for key, ratio in [('vs_129', .9), ('vs_135', [.8, .9, .9, .9]),
                           ('vs_136', [.9, 1., 1., 1.]), ('vs_all_up', 1.),
                           ('vs_all_down', .8), ('vs_reverse', [1., .8, .8, .8]),
                           ('vs_full_only', [.8, 1., .8, 1.]), ('vs_prefix_only', [.8, .8, 1., 1.])]:
            np.testing.assert_allclose(m[key], actual-risk(ratio), atol=1e-14)
        np.testing.assert_allclose(m['vs_129'], m['vs_135']+m['vs_136'])
        np.testing.assert_allclose(m['vs_129'], m['cost']-m['benefit'])

    def test_joint_family(self):
        self.assertTrue(set(model.TEST).isdisjoint(model.prior.TEST))
        data = np.random.default_rng(137).normal(size=(16, 2, len(model.METRICS)))
        out = io.StringIO()
        summarize(out, data, draws=100, metrics=model.METRICS, primary_metrics=model.PRIMARY)
        rows = csv.DictReader(io.StringIO(out.getvalue()))
        joint = {(r['pattern'], r['metric']) for r in rows if r['joint_upper']}
        self.assertEqual(joint, {(p, k) for p in ('step', 'pulse')
                                  for k in ('vs_129', 'vs_135', 'vs_136')})
