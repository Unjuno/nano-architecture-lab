import unittest

import numpy as np

import decay_buffer as decay
import sign_buffer
import tail_scale as tail
from key_switch import path_gate


class DecayTest(unittest.TestCase):
    def test_only_suffix_changes(self):
        sq = np.array([[.8, .9, .7, .6], [1., .3, .7, .4]])
        g = path_gate(sq, 5.)
        for rate in decay.RATES:
            actual = decay.scale_decay(g, 1-sq, rate)
            expected = np.ones_like(g)
            for j in range(sq.shape[1]):
                expected[:, j] = (1-sq[:, j])*np.prod((1-(1-sq[:, j+1:])/4)**rate, axis=1)
            np.testing.assert_allclose(actual, expected)

    def test_native_reproduces_ring(self):
        seed, batch, length = 41000, 4, 192
        prev = sign_buffer.trial(seed, batch, (length,), .93)[0]
        y = decay.trial(seed, .93, batch, length)
        for k in (24, 48, 96, 192):
            a = y[decay.RATES.index(1.), :, decay.SIZES.index(k)]
            b = prev[sign_buffer.RULES.index(f'last{k}')]
            np.testing.assert_allclose(a[:, [0, 2, 3]], b[:, [0, 2, 3]], atol=1e-14)
        np.testing.assert_array_equal(y[:, :, -1, 2], 0.)
        np.testing.assert_allclose(y[1, :, decay.SIZES.index(96), 5], 0.)

    def test_quadratic_and_boundary(self):
        args = 41001, .96, 3, 192
        x = tail.coefficients(*args)
        g, _, mult, p, s, pooled, exact, sign = decay.paths(*args, with_sign=True)
        cut = g.shape[1]-1-tail.KEEP
        self.assertEqual(cut, 95)
        up = np.minimum(1., g*mult)
        base = np.where(pooled, up, g)
        target = np.where(exact, up[:, :-1], g[:, :-1])

        def loss(gate):
            return (gate*(gate*p[..., :cut]-2*s[..., :cut])).sum(2)/g.shape[1]

        scales = [1., .2, .7, 1.6]
        m = np.array(scales)[sign+2]
        y = tail.evaluate(x, scales)
        direct = loss(base[..., :cut]*m[..., None])
        np.testing.assert_allclose(y[1, :, 0], (direct-loss(base[..., :cut])).mean(1), atol=1e-14)
        np.testing.assert_allclose(y[1, :, 1], (direct-loss(target[..., :cut])).mean(1), atol=1e-14)
        np.testing.assert_allclose(y[0, :, 0], 0.)

    def test_fit_bounds_and_empty_group(self):
        data = np.array([[-1., 1., -2., 0.], [1., 1., 3., 0.]])
        np.testing.assert_allclose(tail.fit(data), [.5, 0., 1., 2.])

    def test_selection_order(self):
        import io
        selection = io.StringIO('rule,scale\nneutral,1\nglobal,1.1\npositive,1.3\nnegative,.8\n')
        self.assertEqual(tail.read_scales(selection), [1.1, .8, 1., 1.3])

    def test_switch_only_changes_selector(self):
        from tail_switch import trial
        same = trial(41200, .93, 120, [1., .8, .8, .8], batch=3, length=192)
        np.testing.assert_array_equal(same[:, 2], 0.)
        unit = trial(41200, .93, 120, [1.]*4, batch=3, length=192)
        np.testing.assert_array_equal(unit, 0.)
