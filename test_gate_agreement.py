import io
import unittest

import numpy as np

import gate_agreement as model
import low_prefix as prior
from test_slope_mixture import examples, policy


class AgreementTest(unittest.TestCase):
    def test_four_regions_and_direct_loss(self):
        p, c, w, u, d, a, b = examples()
        p[0, :] = -12.
        gates = np.array([[2., 1., 2., 1.], [1., 1., 2., 2.], [3., 1., 2., 0.]])
        dest = np.zeros((4, 4), int)
        terms = p, c, w, u, d, a, b, gates
        result = model.compare(dest, terms, 5., 9., policy()[:3], np.ones(3))
        m = dict(zip(model.METRICS, result.T, strict=True))
        self.assertEqual(list(m['both']), [1., 0., 0., 0.])
        self.assertEqual(list(m['only_134']), [0., .5, 0., 0.])
        self.assertEqual(list(m['only_132']), [0., 0., .5, 0.])
        self.assertEqual(list(m['neither']), [0., 0., 0., .5])
        x = np.clip(u+5.625*d, 0., 2.)
        y = np.clip(u+9*d, 0., 2.)

        def risk(mask):
            r = np.where(p < -11, np.where(mask, .8, .9), .2)
            z = x+r[..., None]*(y-x)
            return ((p <= -10)*(w*(a*z-b)**2).sum(-1)).mean(0)

        selected = risk([True, False, False, False])
        for k, mask in [('vs_129', False), ('vs_131', True), ('vs_132', gates[0] > 1),
                        ('vs_134', gates[1] <= 1), ('vs_union', [True, True, True, False])]:
            np.testing.assert_allclose(m[k], selected-risk(mask), atol=1e-14)
        for name, fraction, key in [('vs_shuffle', .4, 'vs_129'),
                                    ('union_vs_shuffle', .8, 'union_vs_129')]:
            np.testing.assert_allclose(m[name], m[key]-fraction*(risk(True)-risk(False)), atol=1e-14)
        np.testing.assert_allclose(m['vs_129'], m['cost']-m['benefit'])

    def test_independent_seeds(self):
        self.assertTrue(set(model.TEST).isdisjoint(prior.TEST))
        with self.assertRaises(ValueError):
            model.experiment(io.StringIO(), [], 5., high=9., policy=policy()[:3], thresholds=None)
