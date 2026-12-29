"""Experiment 232. Repeated protected delta writes with fixed and evolving costs."""
import sys

import numpy as np

from correlated_power import chain
from guarded_write import capped, metric, optimal
from key_history import KeyHistory
from lab import write_with_prediction
from seed_report import report

TEST = range(1136100, 1140196)
ALPHA = .995
ANGLES = (.93, .99)
CORRS = (-.6, .6)
LAGS = (1, 8, 32, 128)
MODES = 'NOUIHTM'
FIELDS = ('mark', 'new', 'old', 'joint', 'prefix', 'energy', 'size')
# Only lag 1 and 128 enter the family. At lag 1 H and T coincide by construction.
FIRST = {'joint': ('OU', 'IH', 'MH', 'IM')}
LAST = {'joint': ('OU', 'IH', 'MH', 'IM', 'HT', 'IT', 'MT', 'UT', 'OT', 'NT'),
        'new': ('IH', 'HT', 'IT', 'MT'),
        'old': ('IH', 'HT', 'IT', 'MT'),
        'prefix': ('IH', 'HT', 'IT', 'MT'),
        'mark': ('NT',)}
CHANGES = ('OU', 'IH', 'MH', 'IM')


def series(seeds, stream, width, post):
    suffix = [width] if stream else []
    raw = np.stack([np.random.default_rng([s, 197, stream, *suffix]).normal(size=(192, width))
                    for s in seeds])
    rho = np.r_[np.full(63, .6 if stream else .98), np.full(128, post)]
    return chain(raw, np.broadcast_to(rho, (len(seeds), len(rho))))


def archive_error(states, history, cross):
    """Score the full past using sums of k k^T and k v^T. Only for evaluation."""
    total = history.outer_sum[:, None] @ states
    return 1.+np.sum(states*(total-2.*cross[:, None]), axis=(2, 3))/history.count


def panel(keys, values):
    n, _, d = keys.shape
    initial = np.zeros((n, d, values.shape[-1]))
    for t in range(64):
        initial = write_with_prediction(initial, keys[:, t], values[:, t],
                                        alpha=ALPHA, beta=1. if t == 63 else .5)[0]
    anchor = keys[:, 63]
    prefix = history = KeyHistory.collect(keys[:, :63])
    first_cross = cross = keys[:, :63].swapaxes(1, 2) @ values[:, :63]
    fixed = prefix.cost()
    states = np.broadcast_to(initial[:, None], (n, len(MODES), *initial.shape[1:]))
    records = []
    for lag in range(1, 129):
        key = keys[:, 63+lag]
        value = values[:, 63+lag]
        z = np.stack([key, capped(key, anchor, None), capped(key, anchor),
                      optimal(key, anchor), optimal(key, anchor, fixed),
                      optimal(key, anchor, history.cost()),
                      optimal(key, anchor, metric(states[:, -1]))], 1)
        prior = ALPHA*states
        residual = value[:, None]-np.einsum('nd,nmdp->nmp', key, prior)
        increment = z[..., None]*residual[:, :, None]
        states = prior+increment
        mark = np.einsum('nd,nmdp->nmp', anchor, states)/ALPHA**lag
        mark_error = np.sum((mark-values[:, 63:64])**2, 2)
        new = np.sum((np.einsum('nd,nmdp->nmp', key, states)-value[:, None])**2, 2)
        if not (mark_error[:, 1:] < 1.e-20).all() or not (new[:, :2] < 1.e-20).all():
            raise ArithmeticError('marked or full write constraint failed')
        if not (np.sum(z[:, 3:]**2, axis=2) <= [4.+1.e-10, 16.+1.e-10, 16.+1.e-10, 16.+1.e-10]).all():
            raise ArithmeticError('direction norm bound failed')
        if lag == 1 and not np.array_equal(states[:, 4], states[:, 5]):
            raise ArithmeticError('initial historical moments should agree')
        if lag in LAGS:
            old = archive_error(states, history, cross)
            original = archive_error(states, prefix, first_cross)
            if not (old >= -1.e-10).all() or not (original >= -1.e-10).all():
                raise ArithmeticError('negative old error')
            energy = np.sum(increment**2, (2, 3))
            size = np.sum(states**2, (2, 3))
            records.append(np.stack([mark_error, new, old, new+old, original, energy, size], 2))
        history = history.append(key)
        cross = cross+key[..., None]*value[:, None]
    return np.stack(records, 1)


def trial(seeds):
    keys = [series(seeds, 0, 16, a) for a in ANGLES]
    values = [np.concatenate([series(seeds, i, 32, r) for i in (1, 2)]) for r in CORRS]
    cells = []
    for seq in keys:
        for v in values:
            batch = panel(np.tile(seq, (2, 1, 1)), v)
            cells.append(np.mean(np.split(batch, 2), 0))
    return np.stack(cells, 1)


def metrics(data):
    if data.shape[1:] != (4, len(LAGS), len(MODES), len(FIELDS)):
        raise ValueError('incomplete sequence panel')
    primary, desc = {}, {}
    for j, (a, r) in enumerate((a, r) for a in ANGLES for r in CORRS):
        label = f'a={a:.2f} r={r:+.1f}'
        for index, lag in enumerate(LAGS):
            tag = f'{label} lag={lag}'
            for k, mode in enumerate(MODES):
                for l, field in enumerate(FIELDS):
                    desc[tag+' '+mode, field] = data[:, j, index, k, l]
            for field, pairs in {1: FIRST, 128: LAST}.get(lag, {}).items():
                for left, right in pairs:
                    primary[f'{tag} {field} {left}_minus_{right}'] = (
                        desc[tag+' '+left, field]-desc[tag+' '+right, field])
        for a1, b1 in CHANGES:
            suffix = f' joint {a1}_minus_{b1}'
            primary[label+' change'+suffix] = (primary[label+' lag=128'+suffix]-
                                               primary[label+' lag=1'+suffix])
    return primary, desc


if __name__ == '__main__':
    batches = []
    for i in range(0, len(TEST), 64):
        batches.append(trial(TEST[i:i+64]))
        if len(batches) % 4 == 0:
            print(i+64, 'seeds', file=sys.stderr, flush=True)
    with open(sys.argv[1], 'w', newline='') as out:
        report(sys.stdout, out, TEST, *metrics(np.concatenate(batches)), rng_seed=232, count_repeats=True)
