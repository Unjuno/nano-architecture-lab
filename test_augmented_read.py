import unittest

import numpy as np

import augmented_read as study
from augmented_row import AugmentedRow, axis, residual_cosine, transfer, unit_residual
from dual_code import DualRowCode, coordinates
from examples.extra_axis import run
from row_code import decompose, encode
from tools import verify_augmented_read as reference
from trace_read import dot, read


def vectors(rng, n, d):
    x = rng.normal(size=(n, d))
    return x/np.linalg.norm(x, axis=-1, keepdims=True)


class ExtraAxisTest(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(365)
        self.s = self.rng.normal(size=(3, 4, 7))
        self.k = vectors(self.rng, 3, 4)
        self.v = vectors(self.rng, 3, 7)

    def test_two_examples_with_opposite_signs(self):
        for p, seq, expected in [(2, (1, 0), [3/11, 2/11]), (3, (1, 2, 1), [301/306, 37/34])]:
            a, b, risk = run(p, seq)
            np.testing.assert_allclose(risk, expected, atol=1.e-12, rtol=0.)
            np.testing.assert_array_equal(a.state, b.state)

    def test_normalization_and_memory(self):
        for s in (self.s, self.s*np.array([1., 1.e-3, 1.e-4, 1.])[None, :, None]):
            axis_v, code = axis(decompose(s), self.v)
            p = read(s, code)
            np.testing.assert_allclose(encode(s, axis_v), 0., atol=1.e-12)
            np.testing.assert_allclose(np.sqrt(1.+dot(p, p))[:, None]*self.v-p,
                                       axis_v, atol=1.e-10)
        m = AugmentedRow(self.s, .03).write(self.k, self.v, alpha=.9, beta=1., mark=True)
        self.assertEqual([x.shape for x in m[2:]], [(3, 4), (3, 4), (3,)])
        self.assertEqual(sum(x.size for x in m[2:]), 3*9)

    def test_rotation_from_cosine(self):
        for width in (5, 7, 20):
            s = self.rng.normal(size=(3, 4, width))
            h, v, incoming = (vectors(self.rng, 3, width) for _ in range(3))
            basis = decompose(s)
            u, c = axis(basis, v)
            amount = dot(h, u)
            tracked = basis.project(h)+amount[:, None]*u
            for corr in (None, dot(v, incoming)):
                temp = transfer(basis, s, encode(s, h), c, amount, incoming, corr)
                self.assertLess(np.max(dot(temp, temp)-dot(tracked, tracked)), 1.e-12)
                np.testing.assert_allclose(encode(s, temp), encode(s, tracked), atol=1.e-11)
                if corr is not None:
                    full = np.concatenate([s, incoming[:, None]], axis=1)
                    np.testing.assert_allclose(temp, decompose(full).project(tracked), atol=1.e-11)

    def test_known_signs_and_estimated_cosines(self):
        old = np.array([[1., 2., 0.], [2., 0., 1.]])
        v = vectors(self.rng, 2, 3)
        b = residual_cosine(old, v, np.ones(2), single=True)
        np.testing.assert_allclose(b, 0., atol=1.e-14)
        r = residual_cosine(old, v, np.ones(2), np.array([1., -1.]), single=True)
        np.testing.assert_array_equal(r, [1., -1.])
        self.assertLessEqual(np.max(abs(residual_cosine(old, v, 50., np.array([1., -1.])))), 1.)
        u, z = unit_residual(np.zeros_like(old))
        self.assertTrue((u == 0.).all() and (z == 0.).all())

    def test_stream_matches_ambient_projection(self):
        for p in (4, 5, 9):
            m = AugmentedRow(self.rng.normal(size=(3, 4, p)), .03)
            mark = previous = vectors(self.rng, 3, p)
            m = m.write(self.k, mark, alpha=1., beta=1., mark=True)
            h = mark.copy()
            for i, b in enumerate((.5, .25, .97, .5, 0., 1., .5)):
                v = vectors(self.rng, 3, p)
                m = m.write(vectors(self.rng, 3, 4), v, alpha=.995, beta=b, corr=dot(v, previous))
                full = np.concatenate([m.state, v[:, None]], 1)
                h = decompose(full).project(h)
                expected = coordinates(m.state, encode(m.state, h), m.sigma)
                np.testing.assert_allclose(m.query, expected, rtol=0., atol=1.e-9)
                if p == 5 and i < 5:
                    np.testing.assert_allclose(h, mark, atol=1.e-10)
                if b == 1.:
                    np.testing.assert_array_equal(m.amount, 0.)
                previous = v

    def test_full_writes_match_previous_estimator(self):
        base, m = DualRowCode(self.s, .30), AugmentedRow(self.s, .30)
        for j in range(9):
            k, v = vectors(self.rng, 3, 4), vectors(self.rng, 3, 7)
            flags = dict(alpha=.995, beta=1., mark=j == 1)
            m = m.write(k, v, **flags)
            base = base.write(k, v, **flags)
            if j:
                np.testing.assert_allclose(m.read(m.state), base.read(base.state).output, atol=1.e-10)
                np.testing.assert_array_equal(m.amount, 0.)

    def test_bad_inputs(self):
        new = AugmentedRow(self.s, .03)
        with self.assertRaises(ValueError):
            new.read(self.s)
        with self.assertRaises(ValueError):
            new.write(self.k, self.v, alpha=1., beta=.5, mark=True)
        m = new.write(self.k, self.v, alpha=1., beta=1., mark=True)
        for options in (dict(beta=-1.), dict(mark=True, beta=1.), dict(beta=.5, corr=1.01),
                        dict(beta=.5, corr=np.nan), dict(beta=[.2, .3, .4])):
            with self.assertRaises(ValueError):
                m.write(self.k, self.v, alpha=.995, **options)
        with self.assertRaises(ValueError):
            m.write(self.k, self.v*2., alpha=.995, beta=.5)
        with self.assertRaises(ValueError):
            m.read(self.s[:, :, :-1])

    def test_pair_panel(self):
        rng = self.rng
        x = rng.normal(size=(3, 4, 3, 2, 4, 8))
        y = rng.normal(size=(3, 4, 3, 4, 5))
        primary, desc = study.metrics(x, y)
        self.assertEqual((len(primary), len(desc)), (168, 1260))
        for a, b in zip((primary, desc), reference.summaries(x, y), strict=True):
            self.assertEqual(list(a), list(b))
            np.testing.assert_allclose(np.stack(list(a.values())), np.stack(list(b.values())), atol=1.e-14)
        with self.assertRaises(ValueError):
            study.metrics(x, y[:, :, :, :-1])

    def test_reference_with_augmented_qr(self):
        args = [range(70, 72), (17, 64), (.5, .9, 1.)]
        for a, b in zip(study.trial(*args), reference.trial(*args), strict=True):
            np.testing.assert_allclose(a, b, atol=1.e-7, rtol=0.)

    def test_stream_against_reports_both_noise_levels(self):
        k, v, eps = reference.inputs(range(10, 11), 24)
        x, _ = reference.history(k, v, eps, .9)
        for j, sigma in enumerate(study.SIGMAS):
            for mode in ('R', 'E'):
                m = AugmentedRow(np.zeros((2, 16, 24)), sigma)
                result = []
                for t in range(192):
                    key = np.repeat(k[:, t], 2, axis=0)
                    incoming = v[:, 0, t]
                    r = (dot(incoming, v[:, 0, t-1]) if mode == 'R' and t > 63 else None)
                    b = .5 if t < 63 else 1. if t == 63 else .9
                    m = m.write(key, incoming, alpha=.995, beta=b, mark=t == 63, corr=r)
                    if t-63 in study.LAGS:
                        y = m.state+sigma*eps[:, 0, len(result)]
                        out = m.read(y)
                        result.append(np.mean(np.sum((out-v[:, 0, 63])**2, axis=1)))
                idx = study.FIELD.index('loss_'+mode)
                np.testing.assert_allclose(result, x[0, j, :, idx], atol=1.e-8, rtol=0.)


if __name__ == '__main__':
    unittest.main()
