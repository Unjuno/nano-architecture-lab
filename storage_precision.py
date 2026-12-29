"""Experiment 238. Which roundoff, in the recurrent state or in a dual query, matters?"""
import sys

import numpy as np

from correlated_power import chain
from empirical_read import bound, from_system
from half_query import UNIT, prepare, restore, store
from lab import write_with_prediction
from marked_gate import DIM, LAGS, LENGTH, MARK, innovations, schedules
from row_code import decompose, encode
from seed_report import report
from trace_read import dot, read
from value_dimension import draw

TEST = range(1161300, 1165396)
WIDTHS = (15, 16, 17)
SIGMAS = (.03, .30)
RATES = (.5, 1.)
FIELDS = ('N', 'K', 'J', 'X', 'D', 'S', 'B', 'C', 'dX', 'dB', 'dC', 'limited')
PAIRS = ('N-K', 'D-B', 'D-C', 'X-K', 'S-K', 'B-K', 'X-J', 'B-C', 'dB-dC')


def replay(keys, values, noise, beta, half):
    n, steps, d = keys.shape
    width = values.shape[-1]
    state = np.zeros((2*n, d, width))
    sigma = np.array(SIGMAS)[:, None]
    truth = values[:, :, MARK].reshape(2*n, width)
    rows = []
    for t in range(steps):
        k = np.tile(keys[:, t], (2, 1))
        v = values[:, :, t].reshape(2*n, width)
        gate = .5 if t < MARK else 1. if t == MARK else beta
        state = write_with_prediction(state, k, v, alpha=.995, beta=gate)[0]
        if half:
            state = store(state, True).astype(float)
        if t < MARK:
            continue
        factor = decompose(state)
        if not factor.keep.all():
            raise ArithmeticError('rank change')
        if t == MARK:
            initial = bound(read(state, k)).output
            plain = ideal = initial
            tracked = np.broadcast_to(initial, (3 if half else 2, 2, 2*n, width))
            limited = np.zeros((2, 2*n), bool)
        code = store(encode(state, plain), half).astype(float, copy=False)
        plain = bound(factor.decode(code)).output
        query = prepare(factor, tracked, sigma)
        if not (np.linalg.norm(query, axis=-1)*sigma <= .5+1.e-10).all():
            raise ArithmeticError('ridge query norm bound')
        query[1:] = store(query[1:], True).astype(float)
        ideal = factor.project(ideal)
        if t-MARK in LAGS:
            error = noise[:, :, len(rows)].reshape(2*n, d, width)
            y = state+sigma[..., None, None]*error
            empirical = from_system(y, y @ y.swapaxes(-1, -2), sigma**2, code).output
            if not half:
                last = store(query[0], True).astype(float)
                codes = np.stack([query[0], last, query[1]])
            else:
                codes = query
            outputs = bound(read(y, codes)).output
            delta = np.concatenate([empirical[None], outputs], 0)-truth
            dist = tracked[1:]-tracked[:1]
            # dX, dB, dC measure the discrepancy immediately before encoding.
            stats = [dot(delta, delta), dot(dist, dist)]
            if half:
                stats.append(limited[None])
            values_by_mode = np.concatenate(stats).transpose(1, 2, 0)
            rows.append(np.mean(np.split(values_by_mode, 2, axis=1), axis=0).swapaxes(0, 1))
        standard = restore(factor, query[:2], sigma)
        if np.max(abs(standard[0]-ideal)) > 1.e-5:
            raise ArithmeticError('unrounded code no longer follows the projection')
        if half:
            stable = restore(factor, query[2], sigma, limit=True)
            tracked = np.concatenate([standard, stable[None]])
            limited |= factor.singular[:, -1] < sigma*np.sqrt(UNIT)
        else:
            tracked = standard
    return np.stack(rows, 2)


def path(keys, values, noise, beta):
    full, half = [replay(keys, values, noise, beta, flag) for flag in (False, True)]
    return np.concatenate([full[..., :4], half[..., :4], full[..., 4:], half[..., 4:]], -1)


def trial(seeds, widths=WIDTHS):
    a, r, _, _ = schedules()
    k = chain(innovations(seeds, 0, (LENGTH, DIM)), np.broadcast_to(a[1:], (len(seeds), LENGTH-1)))
    panels = []
    for width in widths:
        values, noise = [np.stack(x) for x in zip(*(draw(seeds, r, width, i)
                                                   for i in (1, 2)), strict=True)]
        panels.append(np.stack([path(k, values, noise, beta) for beta in RATES], 1))
    return np.stack(panels, 1)


def metrics(data):
    if data.shape[1:] != (len(WIDTHS), len(RATES), len(SIGMAS), len(LAGS), len(FIELDS)):
        raise ValueError('incomplete precision panel')
    primary, desc = {}, {}
    for i, p in enumerate(WIDTHS):
        for j, b in enumerate(RATES):
            for h, sigma in enumerate(SIGMAS):
                tag = f'p={p} beta={b:.1f} sigma={sigma:.2f}'
                samples = data[:, i, j, h]
                avg = dict(zip(FIELDS, samples.mean(1).T, strict=True))
                for pair in PAIRS:
                    a, c = pair.split('-')
                    primary[f'{tag} {a}_minus_{c}'] = avg[a]-avg[c]
                primary[tag+' interaction'] = avg['B']-avg['S']-avg['X']+avg['K']
                for key, entry in avg.items():
                    desc[tag+' lag=all', key] = entry
                for lag, part in zip(LAGS, samples.transpose(1, 0, 2), strict=True):
                    for key, entry in zip(FIELDS, part.T, strict=True):
                        desc[tag+f' lag={lag}', key] = entry
    return primary, desc


if __name__ == '__main__':
    batches = []
    for i in range(0, len(TEST), 32):
        batches.append(trial(TEST[i:i+32]))
        if len(batches) % 8 == 0:
            print(i+32, 'seeds', file=sys.stderr, flush=True)
    with open(sys.argv[1], 'w', newline='') as out:
        report(sys.stdout, out, TEST, *metrics(np.concatenate(batches)), rng_seed=238, count_repeats=True)
