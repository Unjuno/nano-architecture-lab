"""Experiment 234. How much of the benefit of a full key history survives compression?"""
import sys

import numpy as np

from guarded_sequence import ALPHA, ANGLES, CORRS, LAGS, series
from guarded_write import optimal
from key_history import KeyHistory
from key_sketch import KeySketch
from query_moments import Archive, StateMoments
from seed_report import report

TEST = range(1144500, 1148596)
RANKS = (1, 2, 4, 8)
METHODS = ('I', 'T', 'S1', 'S2', 'S4', 'S8', 'A4', 'F4')
FIELDS = ('new', 'old', 'joint', 'prefix', 'size', 'trace')
PAIRS = {
    'joint': ('I-T', 'I-S1', 'I-S2', 'I-S4', 'I-S8', 'S1-S2', 'S2-S4', 'S4-S8',
              'S1-T', 'S2-T', 'S4-T', 'S8-T', 'A4-S4', 'F4-S4', 'I-F4', 'F4-T'),
    'new': ('I-S4', 'S4-T', 'A4-S4', 'F4-S4'),
    'old': ('I-S4', 'S4-T', 'A4-S4', 'F4-S4'),
    'prefix': ('I-S4', 'S4-T', 'A4-S4', 'F4-S4'),
}


def directions(key, anchor, complete, sketches):
    baseline = optimal(key, anchor)
    full = optimal(key, anchor, complete.cost())
    compressed = [s.direction(key, anchor) for s in sketches]
    trace = [.25+.75*s.fraction() for s in sketches]
    isotropic = sketches[2].direction(key, anchor, control='isotropic')
    fill = sketches[2].direction(key, anchor, control='fill')
    z = np.stack([baseline, full, *compressed, isotropic, fill], 1)
    ones = np.ones(len(key))
    mass = np.stack([ones, ones, *trace, trace[2], ones], 1)
    if not (abs(np.sum(z*anchor[:, None], -1)) < 1.e-11).all():
        raise ArithmeticError('incorrect protected write')
    if not ((mass >= .25) & (mass <= 1.+1.e-10)).all():
        raise ArithmeticError('lost positive semidefinite order')
    return z, mass


def evaluate(keys):
    n, steps, d = keys.shape
    sketches = [KeySketch.empty(n, d, r) for r in RANKS]
    complete = KeyHistory.collect(keys[:, :63])
    previous = Archive.empty(n, 1, 1, d)
    state = StateMoments.empty(n, 1, 1, d)
    records = []
    for t in range(steps):
        k = keys[:, t]
        query = k[:, None, None]
        if t <= 63:
            z = query*(.5 if t < 63 else 1.)
            r = .6
        else:
            z, mass = directions(k, keys[:, 63], complete, sketches)
            z = z[:, None]
            r = np.array(CORRS)[None, :, None, None]
        state = state.advance(query, z, alpha=ALPHA, corr=r)
        previous = previous.advance(query, z, alpha=ALPHA, corr=r)
        if t == 63:
            original = previous
            continue
        if t > 63:
            original = original.advance(query, z, alpha=ALPHA, corr=r)
            if t-63 in LAGS:
                new = state.score(query)
                old = previous.score(state.gram)
                base = original.score(state.gram)
                size = np.trace(state.gram, axis1=-2, axis2=-1)
                levels = np.broadcast_to(mass[:, None], size.shape)
                if not (np.minimum(np.minimum(new, old), base) >= -1.e-10).all():
                    raise ArithmeticError('negative conditional error')
                records.append(np.stack([new, old, new+old, base, size, levels], -1))
            complete = complete.append(k)
        if t < steps-1:
            sketches = [s.append(k) for s in sketches]
            previous = previous.append(query, state.recent)
    return np.stack(records, 2)


def trial(seeds):
    return np.concatenate([evaluate(series(seeds, 0, 16, a)) for a in ANGLES], 1)


def metrics(data):
    if data.shape[1:] != (4, len(LAGS), len(METHODS), len(FIELDS)):
        raise ValueError('incomplete rank comparison')
    primary, desc = {}, {}
    for j, (a, r) in enumerate((a, r) for a in ANGLES for r in CORRS):
        label = f'a={a:.2f} r={r:+.1f}'
        for index, lag in enumerate(LAGS):
            for h, mode in enumerate(METHODS):
                for l, field in enumerate(FIELDS):
                    desc[f'{label} lag={lag} {mode}', field] = data[:, j, index, h, l]
        final = label+' lag=128 '
        for field, pairs in PAIRS.items():
            for pair in pairs:
                left, right = pair.split('-')
                primary[f'{label} {field} {left}_minus_{right}'] = (
                    desc[final+left, field]-desc[final+right, field])
        for rank in RANKS:
            primary[f'{label} retain S{rank}'] = (
                .2*desc[final+'I', 'joint']+.8*desc[final+'T', 'joint']-
                desc[final+f'S{rank}', 'joint'])
    return primary, desc


if __name__ == '__main__':
    batches = []
    for i in range(0, len(TEST), 32):
        batches.append(trial(TEST[i:i+32]))
        if len(batches) % 8 == 0:
            print(i+32, 'seeds', file=sys.stderr, flush=True)
    with open(sys.argv[1], 'w', newline='') as out:
        report(sys.stdout, out, TEST, *metrics(np.concatenate(batches)), rng_seed=234, count_repeats=True)
