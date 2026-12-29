"""Experiment 243. Vary positive and skipped writes, direction and output length."""
import sys

import numpy as np

from conditional_mark import ConditionalMark
from correlated_power import chain
from empirical_read import bound
from lab import write_with_prediction
from marked_gate import DIM, LENGTH, MARK, innovations, schedules
from marked_read import MarkedMoments
from null_read import MomentRoot, paths, plan
from seed_report import report
from trace_read import dot, read
from value_dimension import draw

TEST = range(1243800, 1247896)
RATES = {'Z': (0., .90), 'E': (.01, .89), 'L': (.3, .6), 'R': (.6, .3)}
LAGS = (1, 8, 14, 20)
SIGMAS = (.03, .30)
CORRS = (-.6, .6)
FIELDS = (*'UNABWXO', 'rank', 'null_cost')
CONTRASTS = ('UN', 'UA', 'AN', 'UB', 'BN', 'NW', 'WX', 'UW', 'WO')


def score(state, target, noise, prior, measured, root, sigma):
    candidate = plan(root.factor, prior.cross, sigma)
    y = state+sigma*noise
    routes = paths(y, candidate)
    x = bound(read(y, measured.coefficient(sigma))).output
    o = bound(read(y, prior.plan(sigma).direction)).output
    outputs = np.concatenate([routes, x[:, None], o[:, None]], 1)
    delta = outputs-target[:, None]
    if np.max(dot(outputs, outputs)) > 1.+1.e-10:
        raise ArithmeticError('output exceeds the unit ball')
    removed = candidate.raw-candidate.restricted
    if (abs(read(state, removed)).max() > 1.e-9 or
            abs(sigma**2*dot(removed, removed)-candidate.energy).max() > 1.e-9):
        raise ArithmeticError('null-space residual has nonzero signal')
    return np.column_stack([dot(delta, delta), candidate.rank, candidate.energy])


def path(keys, values, noise, r, pair):
    n = len(keys)
    prior = MarkedMoments(2*n, DIM)
    state = np.zeros((2*n, DIM, 4))
    history = []
    for t in range(MARK+1+LAGS[-1]):
        lag = t-MARK
        k = np.tile(keys[:, t], (2, 1))
        v = values[:, :, t].reshape(2*n, 4)
        beta = .5 if lag < 0 else 1. if lag == 0 else pair[(lag-1) % 2]
        corr = .6 if lag <= 0 else r
        prior.push(k, corr=corr, alpha=.995, beta=beta, mark=lag == 0)
        state = write_with_prediction(state, k, v, alpha=.995, beta=beta)[0]
        if lag == 0:
            target = v
            measured = ConditionalMark.mark(state, v)
            root = MomentRoot(state, v)
        elif lag > 0:
            measured = measured.advance(k, alpha=.995, beta=beta, corr=corr)
            root = root.advance(k, alpha=.995, beta=beta, corr=corr)
        if lag in LAGS:
            gram = root.factor @ root.factor.swapaxes(-1, -2)
            if not (abs(gram-measured.moments.gram) < 1.e-10).all():
                raise ArithmeticError('innovation factor and moment recurrence disagree')
            eps = noise[:, :, len(history)].reshape(state.shape)
            data = np.stack([score(state, target, eps, prior, measured, root, s) for s in SIGMAS], 1)
            history.append(data.reshape(2, n, 2, len(FIELDS)).mean(0))
    return np.stack(history, 2)


def trial(seeds):
    a = schedules()[0]
    k = chain(innovations(seeds, 0, (LENGTH, DIM)), np.broadcast_to(a[1:], (len(seeds), LENGTH-1)))
    cells = []
    for r in CORRS:
        corr = np.where(np.arange(LENGTH) > MARK, r, .6)
        v, eps = [np.stack(x) for x in zip(*(draw(seeds, corr, 4, j) for j in (1, 2)), strict=True)]
        cells.append(np.stack([path(k, v, eps, r, pair) for pair in RATES.values()], 1))
    result = np.stack(cells, 1)
    ranks = np.array([[4+lag//2 for lag in LAGS]]+[[min(16, 4+lag) for lag in LAGS]]*3)
    err = result[..., -1]*np.square(SIGMAS)[:, None]
    reference = err[:, :1, [0, 1, 1, 1], :1, :]
    if (not (result[..., -2] == ranks[:, None, :]).all() or
            abs(err-reference).max() > 1.e-8):
        raise ArithmeticError('rank or null-cost invariance failed')
    return result


def metrics(data):
    if data.shape[1:] != (2, 4, 2, 4, len(FIELDS)):
        raise ValueError('incomplete null panel')
    primary, desc = {}, {}
    for i, r in enumerate(CORRS):
        for h, sigma in enumerate(SIGMAS):
            tag = f'r={r:+.1f} sigma={sigma:.2f}'
            for j, mode in enumerate(RATES):
                cell = data[:, i, j, h]
                key = tag+' '+mode
                for lag, block in [('early', cell[:, :2].mean(1)), ('late', cell[:, 2:].mean(1)),
                                   *zip(LAGS, cell.transpose(1, 0, 2))]:
                    for field, values in zip(FIELDS, block.T, strict=True):
                        desc[key+f' lag={lag}', field] = values
                for a, b in CONTRASTS:
                    primary[key+f' {a}_minus_{b}'] = desc[key+' lag=early', a]-desc[key+' lag=early', b]
            for time in ('early', 'late'):
                gaps = {}
                for method in 'UNW':
                    gaps[method] = (desc[tag+' E lag='+time, method]-desc[tag+' Z lag='+time, method])
                    primary[tag+f' {time} {method}_E_minus_Z'] = gaps[method]
                primary[tag+f' {time} N_minus_W_change'] = gaps['N']-gaps['W']
    return primary, desc


if __name__ == '__main__':
    blocks = []
    for i in range(0, len(TEST), 64):
        blocks.append(trial(TEST[i:i+64]))
        if len(blocks) % 4 == 0:
            print(i+64, 'seeds', file=sys.stderr, flush=True)
    with open(sys.argv[1], 'w', newline='') as out:
        report(sys.stdout, out, TEST, *metrics(np.concatenate(blocks)), rng_seed=243, count_repeats=True)
