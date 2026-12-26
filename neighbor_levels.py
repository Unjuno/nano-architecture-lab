"""Smooth packed gains by adjacent blocks and compare with random other blocks."""
import csv
import sys

import numpy as np

from recent_levels import CASES, ENDS, RHOS, TRAIN, collect, fit, read_scales

TEST = range(43900, 43948)
FIELDS = ('vs_linear', 'vs_shared', 'gain_mse', 'vs_random', 'mse_vs_random')


def neighbors(m):
    # One neighbor at each endpoint. No wrapping around the record.
    older = np.concatenate([m[..., 1:2], m[..., :-1]], axis=-1)
    newer = np.concatenate([m[..., 1:], m[..., -2:-1]], axis=-1)
    return older, newer


def random_moments(m, single=False):
    """Mean and variance of the mean of k other blocks sampled without replacement."""
    n = m.shape[-1]-1
    k = np.full(m.shape[-1], 1 if single else 2)
    k[[0, -1]] = 1
    mean = (m.sum(-1, keepdims=True)-m)/n
    var = ((m*m).sum(-1, keepdims=True)-m*m)/n-mean**2
    return mean, np.maximum(var, 0)*(n-k)/(k*(n-1))


def calibrate(x, scales):
    levels = fit(x, scales, split=False)[0]
    m = levels[x[..., 0].astype(int)]
    d = sum(neighbors(m))/2-m
    a, b, t = (x[..., i] for i in (1, 2, 3))
    w = np.ones_like(m)
    w[..., -1, :, :] = 2
    def weight(residual, curvature):
        denom = (w*d*d*curvature).sum()
        return np.clip((w*d*residual).sum()/denom, 0., 1.) if denom else 0.
    return levels, weight(b-a*m, a), weight(t-m, 1.)


def scores(x, params):
    levels, risk, gain = params
    m = levels[x[..., 0].astype(int)]
    a, b, t = (x[..., i] for i in (1, 2, 3))
    older, newer = neighbors(m)
    local = (older+newer)/2
    mean, var = random_moments(m)
    _, single_var = random_moments(m, single=True)

    def measure(other, alpha, variance=0.):
        z = m+alpha*(other-m)
        v = alpha**2*variance
        loss = ((z-t)*((z+t)*a-2*b)+a*v).sum(-1).mean(-1)
        mse = ((z-t)**2+v).mean((-1, -2))
        return loss, mse

    shared, _ = measure(m, 0.)
    rows = {}
    for name, other, alpha in [('shared', m, 0.), ('risk', local, risk),
                               ('gain', local, gain), ('quarter', local, .25),
                               ('older', older, .25), ('newer', newer, .25)]:
        # Single-sided controls draw one other block even in the interior.
        v = single_var if name in ('older', 'newer') else var
        loss, mse = measure(other, alpha)
        random_loss, random_mse = measure(mean, alpha, v)
        rows[name] = np.stack([loss, loss-shared, mse, loss-random_loss,
                               mse-random_mse], axis=-1)
    return rows


def run(out, data, params):
    writer = csv.writer(out, lineterminator='\n')
    writer.writerow(['rho', 'before', 'after', 'direction', 'method', 'alpha', *FIELDS,
                     *[k+'_se' for k in FIELDS]])
    labels = [(*c, d) for c in CASES for d in ('positive', 'negative')]
    labels += [('iid', 'iid', 'iid')]+[(*c, 'both') for c in CASES]
    weights = {'shared': 0., 'risk': params[1], 'gain': params[2]}
    by_method = [scores(x, params) for x in data]
    for name in by_method[0]:
        y = np.stack([row[name] for row in by_method])
        paired = y[:, :, :-1].reshape(*y.shape[:2], len(CASES), 2, -1).mean(3)
        z = np.concatenate([y, paired], axis=2)
        def emit(rho, label, values):
            se = values.std(0, ddof=1)/np.sqrt(len(values))
            writer.writerow([rho, *label, name, weights.get(name, .25),
                             *[f'{v:.10g}' for v in (*values.mean(0), *se)]])
        for rho, block in zip(RHOS, z, strict=True):
            for label, row in zip(labels, block.transpose(1, 0, 2), strict=True):
                emit(rho, label, row)
        # Aggregate within seed before estimating uncertainty across seeds.
        emit('all', ('all', 'all', 'paired'), paired.mean((0, 2)))


if __name__ == '__main__':
    scales = read_scales(sys.stdin)
    params = calibrate(collect(ENDS, TRAIN, scales), scales)
    run(sys.stdout, collect(RHOS, TEST, scales), params)
