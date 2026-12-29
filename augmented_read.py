"""Experiment 246. Carry one residual direction using only a normalized probe."""
import sys

import numpy as np

from augmented_row import axis, residual_axis, residual_cosine
from correlated_power import chain
from dual_code import recall
from lab import write_with_prediction
from marked_gate import DIM, LAGS, LENGTH, MARK, innovations, schedules
from row_code import decompose, encode
from seed_report import report
from trace_read import dot, read
from value_dimension import draw

TEST = range(1256400, 1260496)
WIDTHS = (17, 24, 64, 256)
RATES = (.5, .9, 1.)
SIGMAS = (.03, .30)
METHODS = ('K', 'R', 'E', 'O')
FIELD = tuple(f'{c}_{m}' for c in ('risk', 'loss') for m in METHODS)
SIZES = ('outside_R', 'outside_E', 'missing_K', 'missing_R', 'missing_E')


def norm2(x):
    return dot(x, x)


def score(state, temp, noise, target):
    # Store both read queries only at the scheduled reads. The code q and the
    # clean-write query are bijective for each sigma (tested separately).
    values = np.concatenate([temp, target[None]], 0)
    rhs = encode(state, values).transpose(1, 2, 0)
    penalty = np.square(SIGMAS)[:, None, None, None]
    normal = state @ state.swapaxes(1, 2)
    weights = np.linalg.solve(normal+penalty*np.eye(state.shape[1]), rhs)
    x = weights.transpose(0, 3, 1, 2)
    risk = norm2(read(state, x)-target)+penalty[..., 0]*norm2(x)
    diff = x-x[:, -1:]
    excess = norm2(read(state, diff))+penalty[..., 0]*norm2(diff)
    if np.max(abs(risk-risk[:, -1:]-excess)) > 1.e-9:
        raise ArithmeticError('spectral excess risk failed')
    y = state+np.sqrt(penalty)*noise
    loss = norm2(recall(y[:, None], x).output-target)
    return np.concatenate([risk, loss], 1).transpose(2, 0, 1)


def path(keys, values, noise, corr, beta):
    n, steps, d = keys.shape
    state = np.zeros((2*n, d, values.shape[-1]))
    outputs, sizes = [], []
    for t in range(steps):
        k = np.tile(keys[:, t], (2, 1))
        v = values[:, :, t].reshape(2*n, values.shape[-1])
        if t > MARK:
            # K is restricted to the row space. R and E rotate the extra component.
            inside = basis.decode(q)
            unit, inv = residual_axis(basis, v)
            projected = read(state, probe)
            exact = residual_cosine(projected, v, inv, corr[t], single=v.shape[-1] == d+1)
            estimated = residual_cosine(projected, v, inv)
            rho = np.stack([np.zeros_like(exact), exact, estimated])
            temporary = inside+(amount*rho)[..., None]*unit
        b = .5 if t < MARK else 1. if t == MARK else beta
        state = write_with_prediction(state, k, v, alpha=.995, beta=b)[0]
        if t < MARK:
            continue
        basis = decompose(state)
        if not basis.keep.all():
            raise ArithmeticError('row rank loss')
        if t == MARK:
            target = v
            temporary = np.broadcast_to(v, (3, *v.shape))
            last_power = np.ones((3, len(v)))
        direction, probe = axis(basis, v)
        q = encode(state, temporary)
        amount = dot(temporary, direction)
        amount[0] = 0.
        tracked = basis.project(temporary)+amount[..., None]*direction
        power = norm2(tracked)
        if (power-last_power).max() > 1.e-8:
            raise ArithmeticError('projection increased the stored norm')
        last_power = power
        if beta == 1. and np.max(abs(tracked-tracked[0])) > 1.e-9:
            raise ArithmeticError('residual axis should disappear')
        if values.shape[-1] == d+1 and beta < 1. and norm2(tracked[1]-target).max() > 1.e-8:
            raise ArithmeticError('one missing dimension should suffice')
        if t-MARK in LAGS:
            eps = noise[:, :, len(outputs)].reshape(state.shape)
            stats = score(state, temporary, eps, target)
            details = np.concatenate([amount[1:]**2, norm2(tracked-target)]).T
            outputs.append(np.mean(np.split(stats, 2), 0))
            sizes.append(np.mean(np.split(details, 2), 0))
    return np.stack(outputs, 2), np.stack(sizes, 1)


def trial(seeds, widths=WIDTHS, rates=RATES):
    a, r, _, _ = schedules()
    keys = chain(innovations(seeds, 0, (LENGTH, DIM)), np.broadcast_to(a[1:], (len(seeds), LENGTH-1)))
    data, sizes = [], []
    for p in widths:
        v, eps = [np.stack(w) for w in zip(*(draw(seeds, r, p, i) for i in (1, 2)), strict=True)]
        g, h = zip(*(path(keys, v, eps, r, b) for b in rates), strict=True)
        data.append(np.stack(g, 1))
        sizes.append(np.stack(h, 1))
    return np.stack(data, 1), np.stack(sizes, 1)


def metrics(data, sizes):
    if (data.shape[1:] != (4, 3, 2, 4, len(FIELD))
            or sizes.shape != (len(data), 4, 3, 4, len(SIZES))):
        raise ValueError('incomplete augmented-read panel')
    primary, desc = {}, {}
    for i, p in enumerate(WIDTHS):
        for j, b in enumerate(RATES):
            tag = f'p={p} beta={b:.1f}'
            group = sizes[:, i, j]
            for lag, panel in [('all', group.mean(1)), *zip(LAGS, group.transpose(1, 0, 2))]:
                for key, level in zip(SIZES, panel.T, strict=True):
                    desc[tag+f' lag={lag}', key] = level
            for h, sigma in enumerate(SIGMAS):
                label = tag+f' sigma={sigma:.2f}'
                grid = data[:, i, j, h]
                for lag, panel in [('all', grid.mean(1)), *zip(LAGS, grid.transpose(1, 0, 2))]:
                    for key, level in zip(FIELD, panel.T, strict=True):
                        desc[label+f' lag={lag}', key] = level
                if b == 1.:
                    continue
                avg = dict(zip(FIELD, grid.mean(1).T, strict=True))
                for kind in ('risk', 'loss'):
                    q = {m: avg[kind+'_'+m] for m in METHODS}
                    for pair in ('KR', 'KE', 'ER', 'KO', 'RO'):
                        if p == 17 and pair.endswith('O'):
                            continue
                        x, y = pair
                        primary[f'{label} {kind}_{x}_minus_{y}'] = q[x]-q[y]
                    if p != 17:
                        primary[f'{label} {kind}_half'] = .5*(q['K']+q['O'])-q['R']
    return primary, desc


if __name__ == '__main__':
    panels = []
    for offset in range(0, len(TEST), 32):
        panels.append(trial(TEST[offset:offset+32]))
        if len(panels) % 4 == 0:
            print(offset+32, 'seeds', file=sys.stderr, flush=True)
    stats = metrics(*(np.concatenate(v) for v in zip(*panels, strict=True)))
    with open(sys.argv[1], 'w', newline='') as out:
        report(sys.stdout, out, TEST, *stats, rng_seed=246, count_repeats=True)
