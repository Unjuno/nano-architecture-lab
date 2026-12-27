import csv
import io
import unittest

import numpy as np

import direction_control as model
import replicate_endpoint as prior
from replicate_gain import summarize
from test_slope_mixture import examples


class DirectionTest(unittest.TestCase):
    def test_exact_shuffle(self):
        p, c, w, u, d, a, b = examples()
        p[0, :] = -12.
        dest = np.zeros((4, 4), int)
        dest[:, 1] = [0, 0, 1, 1]
        dest[:, 3] = [0, 1, 0, 1]
        gates = np.array([[2., 1., 2., .5], [1., 1., 2., 2.], [3., 1., 2., 0.]])
        args = (dest, (p, c, w, u, d, a, b, gates), 5., 9.,
                (1., .7, np.array([.2, .8])), np.ones(3))
        m = dict(zip(model.METRICS, model.compare(*args).T, strict=True))
        x, y = [np.clip(u+t*d, 0., 2.) for t in (5.625, 9.)]

        def risk(r):
            z = x+np.where(p < -11, r, .2)[..., None]*(y-x)
            return ((p <= -10)*(w*(a*z-b)**2).sum(-1)).mean(0)

        chosen = risk([.75, 1., .75, 1.])
        prob = np.array([1/3, 1/3, .5, .5])
        np.testing.assert_allclose(m['vs_direction'], chosen-risk([1., 1., .75, .75]), atol=1e-14)
        np.testing.assert_allclose(m['vs_within'], chosen-prob*risk(1.)-(1-prob)*risk(.75), atol=1e-14)
        np.testing.assert_array_equal(m['disagree'], [1., 0., 0., .5])
        np.testing.assert_array_equal(m['mixed'], m['steep'])
        np.testing.assert_array_equal(m['mixed_age'], np.zeros(4))
        np.testing.assert_array_equal(m['vs_within_age'], np.zeros(4))
        dest[:, 1] = 1-dest[:, 1]
        other = dict(zip(model.METRICS, model.compare(*args).T, strict=True))
        np.testing.assert_array_equal(m['vs_129'], other['vs_129'])

    def test_primary_family_and_sparse_strata(self):
        self.assertTrue(set(model.TEST).isdisjoint(prior.TEST))
        data = np.zeros((16, 2, len(model.METRICS)))
        data[:, 1, :2] = np.random.default_rng(142).normal(size=(16, 2))
        out = io.StringIO()
        summarize(out, data, draws=100, metrics=model.METRICS, primary_metrics=model.PRIMARY,
                  primary_patterns=('pulse',))
        rows = csv.DictReader(io.StringIO(out.getvalue()))
        joint = {(r['pattern'], r['metric']) for r in rows if r['joint_upper']}
        self.assertEqual(joint, {('pulse', 'vs_direction'), ('pulse', 'vs_within')})
        dest = np.eye(4, dtype=int)
        np.testing.assert_array_equal(model.rates(dest, np.zeros(4), np.zeros(4), [0, 1]), np.zeros(4))
