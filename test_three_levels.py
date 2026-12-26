import io
import itertools
import unittest

import numpy as np

import combined_gain as prior
import three_levels as model
from test_rescore_gain import example


class ThreeLevelTest(unittest.TestCase):
    def test_frozen_rate(self):
        self.assertTrue(set(model.TEST).isdisjoint(prior.TEST))
        with open('combined_gain.csv') as f:
            rate = model.reduction_rate(f)
        self.assertAlmostEqual(rate, (6255+6214)/(6255+6214+28755+28851))
        header = 'pattern,metric,mean\n'
        rows = 'step,full,.5\nstep,reduced,.1\npulse,full,.2\npulse,reduced,.2\n'
        self.assertAlmostEqual(model.reduction_rate(io.StringIO(header+rows)), .3)
        for bad in ['', rows+rows, rows.replace('.1', 'nan'), rows.replace('.2', '-1')]:
            with self.assertRaises(ValueError):
                model.reduction_rate(io.StringIO(header+bad))

    def test_direct_and_count_matched(self):
        args = example()
        args[0][:] = [[-2.25, -5., -6., -11.], [-7., -8., -10., 0.]]
        pred = args[0]
        three = np.array([[0., 1.8125, 5., 5.], [5., 5., 5., 0.]])
        four = np.array([[0., 1.8125, 4.375, 5.], [4.375, 4.375, 5., 0.]])
        swap = np.array([[0., 1.8125, 5., 5.], [4.375, 4.375, 4.375, 0.]])
        np.testing.assert_array_equal(model.three_gain(pred, args[1], 5.), three)
        m = dict(zip(model.METRICS, model.compare(np.zeros(4, int), *args,
                                                 scale=5., rate=.4).T, strict=True))
        def loss(t):
            return (1+.1*t-args[-1][..., 0])**2
        for key, ref in [('three', three), ('swap', swap), ('114', 5.*(pred < -2.25)),
                         ('115', 5.*(pred < -5)), ('pooled', np.where(three == 5, 4.75, three))]:
            np.testing.assert_allclose(m['four_vs_'+key], (loss(four)-loss(ref)).mean(0), atol=1e-14)
        choices = []
        for idx in itertools.combinations(np.flatnonzero(three == 5), 3):
            alt = three.copy()
            alt.flat[list(idx)] = 4.375
            choices.append(loss(alt))
        np.testing.assert_allclose(m['four_vs_random'],
                                   (loss(four)-np.mean(choices, axis=0)).mean(0), atol=1e-14)
        old = prior.compare(*args, scale=5.)
        for k, label in [('four_vs_three', 'reduced_vs_full'), ('three_vs_114', 'disputed_vs_full'),
                         ('three_vs_115', 'disputed_vs_stop')]:
            np.testing.assert_allclose(m[k], old[:, prior.METRICS.index(label)], atol=1e-14)

    def test_separate_groups(self):
        args = example()
        dest = np.array([[0, 0, 0, 0], [0, 0, 1, 0], [1, 0, 0, 0], [1, 0, 1, 0]])
        result = model.aggregate(2, (dest, args), 5., .1)
        np.testing.assert_allclose(result[..., model.METRICS.index('four_vs_random')], 0., atol=1e-14)
        np.testing.assert_array_equal(model.aggregate(2, None, 5., .1), 0.)
        with self.assertRaises(ValueError):
            model.compare(np.arange(4), *args, scale=12., rate=.1)
