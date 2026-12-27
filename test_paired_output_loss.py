import csv
import io
import unittest

import numpy as np

import paired_output_loss as model
import win_contrast
from test_slope_mixture import examples


class PairedOutputLossTest(unittest.TestCase):
    def test_direct_loss_and_filter(self):
        p, c, w, u, d, a, b = examples()
        p[0, :] = -12.
        gates = np.array([[2., 1., 2., .5], [1., 1., 2., 2.], [3., 1., 2., 0.]])
        dest = np.zeros((4, 4), int)
        dest[:, 1] = [0, 0, 1, 0]
        dest[:, 2] = [1, 1, 1, 0]
        params = (5., 9., (1., .7, np.array([.2, .8])), np.ones(3))
        a = np.ones((*p.shape, w.shape[-1]))
        a[1, 0, 1] = 0.
        terms = (p, c, w, u, d, a, b, gates, np.array([-.1, -.1, .1, -.1]))
        records = [(1, None), (2, (dest, terms))]
        d[1] = [.05, .05]
        a[0, 1] = [2., 0.]
        data = model.collect(records, *params)
        np.testing.assert_equal(data[1, :, 2], [1, 1])
        np.testing.assert_equal(data[[0, 2]], 0)
        x, y = [np.clip(u+v*d, 0, 2) for v in (5.625, 9.)]
        free = w*(y == u+9*d)

        def loss(t):
            z = y+t*(x-y)
            return (free*z*(a*z-2*b)).sum(-1)[0, :2]/free.sum(-1)[:2]

        total = loss(.25)-loss(0)
        quadratic = 2*(loss(.25)+loss(0)-2*loss(.125))
        np.testing.assert_allclose(data[1, :, 0], total-quadratic, atol=1e-14)
        np.testing.assert_allclose(data[1, :, 1], quadratic, atol=1e-14)

    def test_paired_means(self):
        data = np.array([[[6, 2, 2], [2, 1, 1]], [[4, 1, 1], [9, 3, 3]],
                         [[90, 1, 1], [0, 0, 0]]], float)
        out = io.StringIO()
        model.report(out, io.StringIO(), data, range(3))
        r = next(csv.DictReader(io.StringIO(out.getvalue())))
        self.assertEqual([float(r[k]) for k in ('common','gap','lower','upper')], [2, 1, 1, 1])

    def test_sample(self):
        self.assertGreater(min(model.TEST), max(win_contrast.TEST))
        self.assertEqual(len(model.TEST), 8192)
