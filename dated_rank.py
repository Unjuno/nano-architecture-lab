"""Experiment 242. Does weighting the prefix survive one-pass truncation?"""
import sys

import numpy as np

from dated_sketch import DatedSketch, amplify, regret_bound
from guarded_sequence import ALPHA, ANGLES, CORRS, series
from guarded_write import optimal
from key_history import KeyHistory
from key_sketch import KeySketch
from prefix_history import repeated
from prefix_weight import MATCH
from query_moments import Archive, StateMoments
from seed_report import report

TEST = range(1239600, 1243696)
MODES = ('H', 'T', 'P', 'H4', 'T4', 'P4', 'H8', 'T8', 'P8', 'S', 'F')
FIELDS = ('new', 'prefix', 'later', 'uniform', 'matched')
PAIRS = ('H-P', 'T-P', 'H4-P4', 'T4-P4', 'H8-P8', 'T8-P8', 'P4-P8', 'P8-P',
         'P8-S', 'S-F', 'P8-F', 'H-P8', 'T-P8', 'H-S', 'T-S', 'H-F', 'T-F')
UNIFORM = ('T-P', 'T4-P4', 'T8-P8', 'T8-S')
PARTS = ('T8-P8', 'P8-S', 'S-F')


def compress(keys, rank):
    history = KeySketch.empty(len(keys), keys.shape[-1], rank)
    for key in keys.transpose(1, 0, 2):
        history = history.append(key)
    return history


def directions(k, m, full, small, split):
    matrix = np.stack([g.cost() for g in full], 1)
    d = k.shape[-1]
    z = optimal(k.repeat(3, 0), m.repeat(3, 0), matrix.reshape(-1, d, d)).reshape(-1, 3, d)
    sketches = (*small, split.combined(copies=6), split.combined(share=MATCH))
    directions = [q.direction(k, m) for q in sketches]
    if split.later.count == 127:
        np.testing.assert_allclose(directions[-1], directions[-2], rtol=0., atol=1.e-10)
    # For the single and two-part sketches use the exact P metric as an audit.
    cost = matrix[:, 2]
    for i in (2, 5, 6):
        delta = directions[i]-z[:, 2]
        penalty = np.sum(delta*(cost @ delta[..., None])[..., 0], 1)+np.sum(k*delta, 1)**2
        upper = regret_bound(k, directions[i], sketches[i])
        if not (penalty <= upper+1.e-10).all():
            raise ArithmeticError('single-write regret bound failed')
    all_z = np.concatenate([z, np.stack(directions, 1)], axis=1)
    if not (abs(np.sum(all_z*m[:, None], -1)) < 1.e-11).all():
        raise ArithmeticError('unprotected direction')
    return all_z


def evaluate(keys):
    n, steps, d = keys.shape
    moment = StateMoments.empty(n, 1, 1, d)
    first = Archive.empty(n, 1, 1, d)
    past = Archive.empty(n, 1, 1, d)
    prefix = KeyHistory.collect(keys[:, :63])
    full = (prefix, prefix, repeated(prefix, 6))
    low = tuple(compress(keys[:, :63], j) for j in (4, 8))
    small = tuple(q for s in low for q in (s, s, amplify(s, 6)))
    split = DatedSketch.start(low[0], 4)
    m = keys[:, 63]
    r = np.array(CORRS)[None, :, None, None]
    for t in range(steps):
        k = keys[:, t]
        current = k[:, None, None]
        if t <= 63:
            z = current*(.5 if t < 63 else 1.)
            moment = moment.advance(current, z, alpha=ALPHA, corr=.6)
            first = first.advance(current, z, alpha=ALPHA, corr=.6)
            if t < 63:
                first = first.append(current, moment.recent)
            continue
        z = directions(k, m, full, small, split)[:, None]
        moment = moment.advance(current, z, alpha=ALPHA, corr=r)
        first = first.advance(current, z, alpha=ALPHA, corr=r)
        past = past.advance(current, z, alpha=ALPHA, corr=r)
        if t != steps-1:
            past = past.append(current, moment.recent)
            full = (prefix, full[1].append(k), full[2].append(k))
            small = tuple(q if i % 3 == 0 else q.append(k) for i, q in enumerate(small))
            split = split.append(k)
    if (first.count, past.count) != (63, 127):
        raise ValueError('expected 63 earlier and 127 later queries')
    new = moment.score(current)
    before = first.score(moment.gram)
    after = past.score(moment.gram)
    scores = [new+w*before+(1.-w)*after for w in (63/190, MATCH)]
    return np.stack([new, before, after, *scores], -1)


def trial(seeds):
    return np.concatenate([evaluate(series(seeds, 0, 16, a)) for a in ANGLES], 1)


def metrics(data):
    if data.shape[1:] != (4, len(MODES), len(FIELDS)):
        raise ValueError('incomplete dated rank panel')
    primary, desc = {}, {}
    for i, (a, r) in enumerate((a, r) for a in ANGLES for r in CORRS):
        tag = f'a={a:.2f} r={r:+.1f}'
        for j, method in enumerate(MODES):
            for h, field in enumerate(FIELDS):
                desc[tag+' '+method, field] = data[:, i, j, h]
        for field in FIELDS:
            pairs = PAIRS if field == 'matched' else UNIFORM if field == 'uniform' else PARTS
            for pair in pairs:
                left, right = pair.split('-')
                primary[tag+f' {field} {left}_minus_{right}'] = (
                    desc[tag+' '+left, field]-desc[tag+' '+right, field])
        for small in ('P8', 'S'):
            for base in 'HT':
                primary[tag+f' retain {base}_{small}'] = (
                    .2*desc[tag+' '+base, 'matched']+.8*desc[tag+' P', 'matched']-
                    desc[tag+' '+small, 'matched'])
    return primary, desc


if __name__ == '__main__':
    batches = []
    for i in range(0, len(TEST), 32):
        batches.append(trial(TEST[i:i+32]))
        if len(batches) % 8 == 0:
            print(i+32, 'seeds', file=sys.stderr, flush=True)
    with open(sys.argv[1], 'w', newline='') as out:
        report(sys.stdout, out, TEST, *metrics(np.concatenate(batches)), rng_seed=242, count_repeats=True)
