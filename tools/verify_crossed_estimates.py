"""Check 256 by direct contrasts, representative values and constrained Hessian solves."""
from pathlib import Path
import sys

import numpy as np

if __package__:
    from .verify_dated_rank import representative, streams
    from .verify_panels import verify
    from .verify_probe_design import protected_prefix, resolve
else:
    from verify_dated_rank import representative, streams
    from verify_panels import verify
    from verify_probe_design import protected_prefix, resolve

ROOT = Path(__file__).resolve().parents[1]
SEEDS = range(1298400, 1306592)


def sample(seed, replicate):
    u, v, z = np.random.default_rng([seed, 256, replicate]).normal(size=(3, 128))
    p = .10*np.mean(u*u)
    estimates = []
    for i, (a, b, cov) in enumerate(((.50, 1.45, -.45), (.4875, 1.4875, -.4625),
                                      (.4875, 1.4875, .4375))):
        q = np.sqrt(a)*v
        d = np.sqrt(b-cov*cov/a)*z-abs(cov)*v/np.sqrt(a)
        left, right = np.mean(q*q), np.mean(d*d)
        w = .5*(right-left-(1. if i else .5)*p)
        o = left+(.625 if i else .5)*p
        estimates.append((w, o))
    return np.asarray(estimates)


def hessian(keys, mapping, corr, controls):
    """Use the full write vector, gate, protected key and a Lagrange multiplier."""
    n = len(keys)
    values = representative(np.r_[np.full(64, .6), np.full(128, corr)])
    prior = .995*(mapping @ values[:-1])
    old, new = keys[:, :-1], keys[:, -1]
    error = old @ prior-values[:-1]
    u = (new[:, None] @ prior)[:, 0]
    e = values[-1]-u
    g = np.sum(e*e, 1)
    weights = np.r_[np.full(63, 6.), 0., np.ones(127)]/505.
    gram = old.transpose(0, 2, 1) @ (old*weights[None, :, None])
    c = (old.transpose(0, 2, 1) @ ((error @ e[..., None])*weights[None, :, None]))[..., 0]
    k = new[:, :, None]
    systems = []
    for j, total in enumerate((.25, 1.)):
        y, t = controls[:, j, 1:].T
        mass = g+.45*total
        # Solve for z with y held fixed. Index 16 enforces the protected query.
        penalty = gram+(y[:, None, None]**2)*(k @ k.transpose(0, 2, 1))
        block = np.zeros((n, 18, 18))
        block[:, :16, :16] = 2.*mass[:, None, None]*penalty
        block[:, :16, 16] = block[:, 16, :16] = keys[:, 63]
        rhs = np.zeros((n, 17, 1))
        cross = np.sum((y[:, None]*u-values[-1])*e, 1)
        rhs[:, :16, 0] = -2.*(c+(y*cross)[:, None]*new)
        z = np.linalg.solve(block[:, :17, :17], rhs)[:, :16]
        np.testing.assert_allclose((new[:, None] @ z)[:, 0, 0], t, atol=1.e-9, rtol=0.)
        # Now include y in the constrained Hessian. Pin the endpoint if active.
        pred = u+t[:, None]*e
        de = np.sum(pred*e, 1)+.45*total*t
        mixed = 2.*(2.*y*de-e @ values[-1])
        block[:, :16, 17] = block[:, 17, :16] = mixed[:, None]*new
        block[:, 17, 17] = 2.*(np.sum(pred*pred, 1)+total*(.45*t*t+.55))
        gradient = np.zeros((n, 18, 2))
        gradient[:, :16, 0] = 2.*(penalty @ z)[..., 0]
        gradient[:, 17, 0] = 2.*y*t*t
        gradient[:, 17, 1] = 2.*y
        fixed = (y <= 0.) | (y >= 1.)
        block[fixed, 17, :] = block[fixed, :, 17] = 0.
        block[fixed, 17, 17] = 1.
        gradient[fixed, 17] = 0.
        result = gradient.transpose(0, 2, 1) @ np.linalg.solve(block, gradient)
        np.testing.assert_allclose(result[:, 0, 1], result[:, 1, 0], rtol=0., atol=1.e-10)
        systems.append(result[:, [0, 0, 1], [0, 1, 1]])
    return np.stack(systems, 1)


def assignments(estimates):
    options = []
    for j in (0, 1):
        u, f, d = estimates[:, j].transpose(1, 0, 2)
        alt = estimates[:, 1-j, 1, 1]
        options.extend((u, f, d, np.column_stack((f[:, 0], alt)), np.column_stack((d[:, 0], alt)),
                        np.column_stack((f[:, 0], np.full(len(u), .55))),
                        np.column_stack((d[:, 0], np.full(len(u), .55)))))
    return np.stack(options, 1)


def trial(seeds):
    estimates = np.array([[sample(s, 0), sample(s, 1)] for s in seeds])
    panel, matrices = [], []
    ratios = assignments(estimates)[:, None]
    for angle in (.93, .99):
        keys = streams(seeds, 0, angle)
        state, direction = protected_prefix(keys)
        for corr in (-.6, .6):
            data = resolve(keys, state, direction, corr, ratios,
                           conditions=((.45, .45, 0., .1),))[:, :, 0]
            matrices.append(hessian(keys, state, corr, data[:, :, 0]))
            averaged = (data[:, :, 3:10]+data[:, :, 10:17])/2.
            panel.append(np.concatenate([data[:, :, :1], averaged], 2))
    return np.stack(panel, 1), np.stack(matrices, 1), estimates


def covariance(cross):
    # Covariance of raw W,O from Gaussian fourth moments of squared contrasts.
    raw = np.array([[.1, 0., 0.], [0., .4875, cross], [0., cross, 1.4875]])
    mix = np.array([[-.5, -.5, .5], [.625, 1., 0.]])
    return 2.*mix @ np.square(raw) @ mix.T/128.


def summaries(data, hessians, estimates):
    labels = ('a=0.93 r=-0.6', 'a=0.93 r=+0.6', 'a=0.99 r=-0.6', 'a=0.99 r=+0.6')
    names = ('J', 'CU', 'CF', 'CD', 'XF', 'XD', 'KF', 'KD')
    errors = assignments(estimates)-np.array([.45, .55])
    delta = covariance(.4375)-covariance(-.4625)
    diag = np.diag(np.diag(delta))
    primary, desc = {}, {}
    for k, case in enumerate(labels):
        for j, total in enumerate((.25, 1.)):
            tag = case+(' sigma=0.50' if not j else ' sigma=1.00')
            x = data[:, k, j]
            for m, name in enumerate(names):
                for f, field in enumerate(('loss', 'gate', 'response')):
                    desc[tag+' '+name, field] = x[:, m, f]
            desc[tag, 'boundary'] = (x[:, 0, 1] <= 0.) | (x[:, 0, 1] >= 1.)
            for m, field in enumerate(('Gww', 'Gwo', 'Goo')):
                desc[tag, field] = hessians[:, k, j, m]
            h = hessians[:, k, j, [0, 1, 1, 2]].reshape(len(x), 2, 2)
            q = .5*np.einsum('nsi,nij,nsj->ns', total*errors, h, total*errors)
            q = (q[:, :7]+q[:, 7:])/2.
            observed, local, theory = [], [], []
            for idx, cov in zip((2, 4, 6), (delta, diag, diag), strict=True):
                observed.append(x[:, idx+1, 0]-x[:, idx, 0])
                local.append(q[:, idx]-q[:, idx-1])
                theory.append(.5*total**2*np.einsum('nij,ji->n', h, cov))
            for a in (observed, local, theory):
                a.append(a[0]-a[1])
            desc[tag, 'negative_C_prediction'] = theory[0] < 0.
            for i, label in enumerate('CXKI'):
                primary[tag+' '+label] = observed[i]
                primary[tag+' '+label+'_remainder'] = observed[i]-local[i]
                primary[tag+' '+label+'_adjusted'] = observed[i]-(local[i]-theory[i])
                desc[tag, label+'_local'] = local[i]
                desc[tag, label+'_prediction'] = theory[i]
            primary[tag+' X_minus_K'] = observed[1]-observed[2]
            primary[tag+' X_minus_K_adjusted'] = primary[tag+' X_adjusted']-primary[tag+' K_adjusted']
            primary[tag+' CF_minus_CU'] = x[:, 2, 0]-x[:, 1, 0]
            primary[tag+' CD_minus_CU'] = x[:, 3, 0]-x[:, 1, 0]
    for j, label in enumerate('UFD'):
        w, o = estimates[:, :, j].transpose(2, 0, 1)
        a, b = w-.45, o-.55
        desc[label, 'negative'] = (w < 0.).mean(1)
        desc[label, 'write_mse'] = np.mean(a*a, 1)
        desc[label, 'read_mse'] = np.mean(b*b, 1)
        desc[label, 'matched_product'] = np.mean(a*b, 1)
        desc[label, 'crossed_product'] = (a[:, 0]*b[:, 1]+a[:, 1]*b[:, 0])/2.
    return primary, desc


if __name__ == '__main__':
    folder = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT
    blocks = []
    for i in range(0, len(SEEDS), 16):
        blocks.append(trial(SEEDS[i:i+16]))
        if len(blocks) % 16 == 0:
            print(i+16, 'reference seeds', flush=True)
    result = summaries(*(np.concatenate(x) for x in zip(*blocks, strict=True)))
    verify(folder/'crossed_estimates.csv', 256, SEEDS, *result, tolerance=1.e-8)
