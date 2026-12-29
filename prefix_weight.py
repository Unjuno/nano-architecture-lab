"""Experiment 237. Change query dates and weight paths, holding the final write rule fixed."""
import sys

import numpy as np

from guarded_sequence import ALPHA, ANGLES, CORRS, series
from guarded_write import optimal
from key_history import KeyHistory
from prefix_history import FixedShare, repeated
from query_moments import Archive, StateMoments
from seed_report import report

TEST = range(1157100, 1161196)
MATCH = 378/505
WEIGHTS = (63/190, MATCH, .90)
CENTERS = (.652, .713, .793, .789)
TIMES = (8, 32, 128)
MODES = 'HTPF'
FIELDS = ('new', 'prefix', 'later', 'uniform', 'matched', 'early')
PAIRS = ('HT', 'HP', 'TP', 'HF', 'TF', 'PF')
PARTS = ('HT', 'TP', 'PF')


def evaluate(keys):
    n, _, d = keys.shape
    moment = StateMoments.empty(n, 1, 1, d)
    before = Archive.empty(n, 1, 1, d)
    later = Archive.empty(n, 1, 1, d)
    prefix = total = KeyHistory.collect(keys[:, :63])
    amplified = repeated(prefix, 6)
    fixed = FixedShare.start(prefix, MATCH)
    m = keys[:, 63]
    constant = prefix.cost()
    r = np.array(CORRS)[None, :, None, None]
    out = []
    for t in range(192):
        k = keys[:, t]
        query = k[:, None, None]
        if t <= 63:
            z = query*(.5 if t < 63 else 1.)
            moment = moment.advance(query, z, alpha=ALPHA, corr=.6)
            before = before.advance(query, z, alpha=ALPHA, corr=.6)
            if t < 63:
                before = before.append(query, moment.recent)
            continue
        costs = np.stack([constant, total.cost(), amplified.cost(), fixed.cost()], 1)
        chosen = optimal(k.repeat(4, 0), m.repeat(4, 0), costs.reshape(-1, d, d))
        z = chosen.reshape(n, 1, 4, d)
        if not (abs(np.sum(z*m[:, None, None], -1)) < 1.e-11).all():
            raise ArithmeticError('protection lost')
        if t == 64 and not (abs(z-z[:, :, :1]) < 1.e-11).all():
            raise ArithmeticError('initial directions differ')
        if t == 191 and (np.max(abs(costs[:, 2]-costs[:, 3])) > 1.e-12 or
                         np.max(abs(z[:, 0, 2]-z[:, 0, 3])) > 1.e-11):
            raise ArithmeticError('terminal matching failed')
        moment = moment.advance(query, z, alpha=ALPHA, corr=r)
        before = before.advance(query, z, alpha=ALPHA, corr=r)
        later = later.advance(query, z, alpha=ALPHA, corr=r)
        if t-63 in TIMES:
            new = moment.score(query)
            first = before.score(moment.gram)
            recent = later.score(moment.gram)
            if before.count != 63 or later.count != t-64:
                raise ArithmeticError('incorrect query support')
            if not (np.minimum(np.minimum(new, first), recent) >= -1.e-10).all():
                raise ArithmeticError('negative expected loss')
            scores = [new+w*first+(1.-w)*recent for w in WEIGHTS]
            out.append(np.stack([new, first, recent, *scores], -1))
        if t < 191:
            later = later.append(query, moment.recent)
            total = total.append(k)
            amplified = amplified.append(k)
            fixed = fixed.append(k)
    return np.stack(out, 2)


def trial(seeds):
    return np.concatenate([evaluate(series(seeds, 0, 16, a)) for a in ANGLES], 1)


def metrics(data):
    if data.shape[1:] != (4, len(TIMES), len(MODES), len(FIELDS)):
        raise ValueError('incomplete prefix study')
    primary, desc = {}, {}
    for j, (a, r) in enumerate((a, r) for a in ANGLES for r in CORRS):
        tag = f'a={a:.2f} r={r:+.1f}'
        for index, lag in enumerate(TIMES):
            for i, mode in enumerate(MODES):
                for h, field in enumerate(FIELDS):
                    desc[f'{tag} lag={lag} {mode}', field] = data[:, j, index, i, h]
        end = tag+' lag=128 '
        for field in FIELDS:
            for left, right in PARTS if field in FIELDS[:3] else PAIRS:
                primary[f'{tag} {field} {left}_minus_{right}'] = (
                    desc[end+left, field]-desc[end+right, field])
        n, b, c = [primary[f'{tag} {field} H_minus_T'] for field in FIELDS[:3]]
        primary[tag+' slope'] = c-b
        for title, margin in [('below', -.03), ('above', .03)]:
            w = CENTERS[j]+margin
            primary[tag+' '+title] = n+w*b+(1.-w)*c
    return primary, desc


if __name__ == '__main__':
    batches = []
    for i in range(0, len(TEST), 32):
        batches.append(trial(TEST[i:i+32]))
        if len(batches) % 8 == 0:
            print(i+32, 'seeds', file=sys.stderr, flush=True)
    with open(sys.argv[1], 'w', newline='') as out:
        report(sys.stdout, out, TEST, *metrics(np.concatenate(batches)), rng_seed=237, count_repeats=True)
