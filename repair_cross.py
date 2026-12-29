"""Experiment 239. Repair the inconsistent cross moment of OX before the noisy read."""
import sys

import numpy as np

from conditional_mark import ConditionalMark
from correlated_power import chain
from empirical_read import bound, solve
from lab import write_with_prediction
from marked_gate import DIM, LAGS, LENGTH, MARK, innovations, schedules
from marked_read import MarkedMoments
from moment_projection import project
from seed_report import report
from trace_gates import gate_schedule
from trace_read import dot, read
from value_dimension import draw

TEST = range(1165500, 1169596)
WIDTHS = (4, 16, 64, 256)
RATES = (.5, 1.)
SIGMAS = (.03, .30)
METHODS = 'UNDPXO'
FIELDS = tuple(g+'_'+k for g in ('risk', 'loss') for k in METHODS)+(
    'rank', 'null_cost', 'radial_active', 'ellipsoid_active', 'bound')
PAIRS = ('UP', 'DP', 'PX', 'PO')


def score(prior, measured, state, noise, target, sigma):
    m, q, old = measured.moments.gram, measured.cross, prior.cross
    projection = project(m, old, sigma)
    choices = np.stack([old, projection.in_range, projection.radial, projection.feasible, q], -1)
    v = m+sigma**2*np.eye(m.shape[-1])
    first = np.linalg.solve(v, choices).swapaxes(-1, -2)
    ordinary = solve(prior.cov, sigma**2, old)
    x = np.concatenate([first, ordinary[:, None]], 1)
    excess = x-x[:, 4:5]
    risk = 1.-dot(q, x[:, 4])[:, None]+dot(excess @ v, excess)
    u, n, d, p, exact, _ = risk.T
    step = x[:, 0]-x[:, 3]
    lower = dot((v @ step[..., None])[..., 0], step)
    if (np.min(exact) < -1.e-10 or np.min(u-p-lower) < -1.e-8
            or np.min(u-d) < -1.e-8 or np.min(n-p) < -1.e-8
            or np.max(abs(u-n-projection.removed_energy)) > 1.e-8):
        raise ArithmeticError('invalid projected conditional risk')
    y = state+sigma*noise
    observed = bound(read(y[:, None], x)).output
    delta = observed-target[:, None]
    return np.column_stack([risk, dot(delta, delta), projection.rank,
                            projection.removed_energy, projection.radial_norm2 > 1.,
                            projection.multiplier > 0., lower])


def path(keys, values, noise, corr, rate):
    n, steps, d = keys.shape
    a, b = gate_schedule(.995, rate)
    state = np.zeros((2*n, d, values.shape[-1]))
    prior = MarkedMoments(2*n, d)
    records = []
    for t in range(steps):
        k = np.tile(keys[:, t], (2, 1))
        v = values[:, :, t].reshape(2*n, values.shape[-1])
        prior.push(k, corr=corr[t], alpha=a[t], beta=b[t], mark=t == MARK)
        if t > MARK:
            measured = measured.advance(k, alpha=a[t], beta=b[t], corr=corr[t])
        state = write_with_prediction(state, k, v, alpha=a[t], beta=b[t])[0]
        if t == MARK:
            target = v
            measured = ConditionalMark.mark(state, v)
        if t-MARK in LAGS:
            eps = noise[:, :, len(records)].reshape(state.shape)
            data = np.stack([score(prior, measured, state, eps, target, s) for s in SIGMAS], 1)
            records.append(np.mean(np.split(data, 2), 0))
    return np.stack(records, 2)


def trial(seeds, widths=WIDTHS):
    a, corr, _, _ = schedules()
    k = chain(innovations(seeds, 0, (LENGTH, DIM)), np.broadcast_to(a[1:], (len(seeds), LENGTH-1)))
    grid = []
    for p in widths:
        v, noise = [np.stack(w) for w in zip(*(draw(seeds, corr, p, i) for i in (1, 2)), strict=True)]
        grid.append(np.stack([path(k, v, noise, corr, b) for b in RATES], 1))
    return np.stack(grid, 1)


def metrics(data):
    if data.shape[1:] != (len(WIDTHS), len(RATES), len(SIGMAS), len(LAGS), len(FIELDS)):
        raise ValueError('incomplete projection panel')
    primary, desc = {}, {}
    for i, p in enumerate(WIDTHS):
        for j, b in enumerate(RATES):
            for h, sigma in enumerate(SIGMAS):
                tag = f'p={p} beta={b:.1f} sigma={sigma:.2f}'
                panel = data[:, i, j, h]
                avg = dict(zip(FIELDS, panel.mean(1).T, strict=True))
                for name in ('risk', 'loss'):
                    mode = {key: avg[name+'_'+key] for key in METHODS}
                    for left, right in PAIRS+(('UN', 'NP') if p == 4 else ()):
                        primary[f'{tag} {name}_{left}_minus_{right}'] = mode[left]-mode[right]
                    primary[f'{tag} {name}_half'] = .5*(mode['U']+mode['X'])-mode['P']
                for lag, block in [('all', panel.mean(1)), *zip(LAGS, panel.transpose(1, 0, 2))]:
                    for field, entry in zip(FIELDS, block.T, strict=True):
                        desc[tag+f' lag={lag}', field] = entry
    return primary, desc


if __name__ == '__main__':
    batches = []
    for i in range(0, len(TEST), 32):
        batches.append(trial(TEST[i:i+32]))
        if len(batches) % 8 == 0:
            print(i+32, 'seeds', file=sys.stderr, flush=True)
    with open(sys.argv[1], 'w', newline='') as out:
        report(sys.stdout, out, TEST, *metrics(np.concatenate(batches)), rng_seed=239, count_repeats=True)
