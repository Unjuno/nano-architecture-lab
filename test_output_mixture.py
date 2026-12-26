import csv
import io
import unittest
from unittest.mock import patch

import numpy as np

import output_mixture as model
import saturated_midpoint as prior
from test_fit_top_gain import cases


def blocks():
    p, c, _, _, _, a, b = cases()
    w = np.array([[.25, .75], [.8, .2], [0., 1.], [.5, .5]])
    d = np.array([[-.15, .05], [.05, .15], [.15, -.03], [.03, -.15]])
    return p, c, w, np.ones_like(d), d, a, b


class OutputMixtureTest(unittest.TestCase):
    def test_optimum(self):
        self.assertTrue(set(model.TEST).isdisjoint(prior.TEST))
        grid = np.linspace(0., 1., 501)
        for d in (-5., -1., 0., 1., 5.):
            for g in (0., .25, 1.):
                r = model.optimum(d, g)
                self.assertTrue(0 <= r <= 1)
                self.assertLessEqual(model.loss(r, d, g), model.loss(grid, d, g).min()+1e-14)
        for d, g in [(1., -1.), (np.nan, 1.), (1., np.inf)]:
            with self.assertRaises(ValueError):
                model.optimum(d, g)

    def test_direct_block_mixture(self):
        args = blocks()
        p, _, w, u, d, a, b = args
        features = model.moments(*args, scale=5., high=9.)
        shared, split = .7, np.array([.6, 1.])
        m = dict(zip(model.METRICS, model.compare(features, shared, split).T, strict=True))
        left = np.clip(u+5.625*d, 0., 2.)
        right = np.clip(u+9*d, 0., 2.)
        mask = right != u+9*d

        def risk(r):
            x = (1-r)*left+r*right
            return ((p <= -10.)*(w*(a*x-b)**2).sum(-1)).mean(0)

        pooled = risk(shared)
        separate = risk(split[mask.astype(int)])
        swapped = risk(split[(~mask).astype(int)])
        expected = {'vs_half': pooled-risk(.5), 'vs_high': pooled-risk(1.),
                    'vs_low': pooled-risk(0.), 'split_vs_high': separate-risk(1.),
                    'split_vs_half': separate-risk(.5), 'split_vs_shared': separate-pooled,
                    'split_vs_swapped': separate-swapped,
                    'vs_random': pooled-(1-shared)*risk(0.)-shared*risk(1.)}
        for key, value in expected.items():
            np.testing.assert_allclose(m[key], value, atol=1e-14)
        np.testing.assert_array_equal(m['has_clip'], [.5, 1., 0., 0.])
        for key in ('vs_high', 'split_vs_shared'):
            np.testing.assert_allclose(m[key], m[key+'_free']+m[key+'_clipped'])
        self.assertTrue(np.all(m['vs_random'] <= 0.))
        eps = 1e-5
        np.testing.assert_allclose(m['shared_slope'], (risk(shared+eps)-risk(shared-eps))/(2*eps),
                                   atol=1e-9)

    def test_training_and_seed_pairing(self):
        dest = np.zeros((4, 4), dtype=int)
        dest[:, 0] = [0, 0, 1, 1]
        dest[:, 2] = [0, 1, 0, 0]
        record = dest, blocks()
        records = [(1, None), (2, record), (1, None)]
        data = model.collect(records, range(4), 5., 9.)
        baseline = prior.aggregate(2, record, 5., 9.)
        for sl, name in [(slice(3, 5), 'high_vs_low'), (slice(5, 7), 'curvature_gain')]:
            np.testing.assert_allclose(data[1:3, :, sl].sum(-1), baseline[..., prior.METRICS.index(name)])
        np.testing.assert_array_equal(data[[0, 3]], np.zeros_like(data[[0, 3]]))
        out = io.StringIO()
        with patch.object(model, 'TRAIN', range(4)):
            shared, split = model.train(out, data)
        self.assertEqual(len(list(csv.DictReader(io.StringIO(out.getvalue())))), 15)
        m = dict(zip(model.METRICS, model.compare(data, shared, split).mean((0, 1)), strict=True))
        for key in ('vs_half', 'vs_high', 'split_vs_shared', 'split_vs_swapped'):
            self.assertLessEqual(m[key], 1e-15)
        with self.assertRaises(ValueError):
            model.collect(records, range(5), 5., 9.)
        with self.assertRaises(ValueError):
            model.train(out, data)

    def test_resampling_refits_without_using_test_targets(self):
        training = np.zeros((8, 2, len(model.FIELDS)))
        training[..., 3:] = [-2., -6., 1., 1.]
        test = training.copy()
        test[..., 3:5] = [3., 2.]
        test[:, 1, 3] = -4.
        out = io.StringIO()
        model.sensitivity(out, training, test, draws=13, batch=5)
        rows = list(csv.DictReader(io.StringIO(out.getvalue())))
        ratios = [float(r['median']) for r in rows[:3]]
        np.testing.assert_allclose(ratios, [1., .75, 1.])
        expected = model.compare(test.mean(0), ratios[0], np.array(ratios[1:]))[:, :4]
        for k in ('p025', 'median', 'p975'):
            np.testing.assert_allclose([float(r[k]) for r in rows[3:]], expected.ravel())
