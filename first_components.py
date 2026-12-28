"""Experiment 218. Factor the two additions to F and check the next seven reads."""
import sys

import numpy as np

from energy_read import unit_and_norm
from lab import write_with_prediction
from marked_gate import DIM, MARK, SIGMA, innovations
from route_trace import decisions, sample
from seed_report import report
from single_trace import SingleTrace, prediction_cosine
from trace_read import dot, propagate, read, reorient

TEST = range(952600, 968984)
FIRST = (.5, .75, .9, .99, 1.)
LATER = (.5, 1.)
FIELDS = ('F', 'H', 'N', 'T', 'unit_F', 'unit_T', 'absent', 'selected')


def decompose(anchor, key, marked, proxy, beta):
    """f, w and u use pre-write information. The choice is shared across all b."""
    _, active = decisions(dot(anchor, key), proxy)
    f = propagate(anchor, key, .995, beta)
    w = active[:, None]*propagate(marked-anchor, key, .995, beta)
    u = (active*proxy*beta)[:, None]*key
    return f, w, u, active


def early(state, noise, anchor, target, directions, selected):
    y = state+SIGMA*noise
    ordinary = read(y, anchor)
    outputs = [reorient(y, query, ordinary)[0] for query in directions]
    units = [unit_and_norm(outputs[j]) for j in (0, 3)]
    absent = (units[0][1] == 0.) | (units[1][1] == 0.)

    def error(out):
        return dot(out-target, out-target)

    losses = [error(y) for y in outputs]
    normed = [error(d) for d, _ in units]
    angular = 2.*np.linalg.norm(ordinary, axis=1)*dot(units[1][0]-units[0][0], target)
    if not (np.abs((losses[0]-losses[3]-angular)[~absent]) <= 1.e-12).all():
        raise ArithmeticError('fixed-length loss difference does not match the angular identity')
    return np.column_stack([*losses, *normed, absent, selected])


def subsequent(initial, direction, product, inputs, writing):
    """F and T evolve separately. The choice is not recomputed after lag 1."""
    keys, values, noise = inputs
    target = values[:, MARK]
    f, t = direction
    state = initial
    records = []
    for lag in range(2, 9):
        k, v = keys[:, MARK+lag], values[:, MARK+lag]
        state, x = write_with_prediction(state, k, v, alpha=.995, beta=writing)
        product = product*prediction_cosine(v, x)
        f = propagate(f, k, .995, writing)
        t = propagate(t, k, .995, writing)+(product*writing)[:, None]*k
        y = state+SIGMA*noise[:, lag-1]
        ordinary = read(y, keys[:, MARK])
        errors = [reorient(y, u, ordinary)[0]-target for u in (f, t)]
        records.append(np.column_stack([dot(e, e) for e in errors]))
    return np.stack(records, 1)


def inputs(seeds):
    keys, values, noise = sample(seeds)
    n = len(seeds)
    extra = np.stack([innovations(seeds, i, (6, DIM, DIM)) for i in (5, 6)])/np.sqrt(DIM)
    jitter = np.concatenate([noise[:, :, :1], extra, noise[:, :, 1:2]], 2)
    return (np.tile(keys[:, :MARK+9], (2, 1, 1)), values[:, :, :MARK+9].reshape(2*n, MARK+9, DIM),
            jitter.reshape(2*n, 8, DIM, DIM))


def trial(seeds):
    n = len(seeds)
    keys, values, noise = inputs(seeds)
    tracker = SingleTrace(2*n, DIM)
    state = np.zeros((2*n, DIM, DIM))
    for t in range(MARK+1):
        key, value = keys[:, t], values[:, t]
        beta = 1. if t == MARK else .5
        state, x = write_with_prediction(state, key, value, alpha=.995, beta=beta)
        tracker.push(key, corr=prediction_cosine(value, x), alpha=.995, beta=beta, mark=t == MARK)
    anchor = keys[:, MARK]
    key, value = keys[:, MARK+1], values[:, MARK+1]
    panels = []
    for beta in FIRST:
        current, x = write_with_prediction(state, key, value, alpha=.995, beta=beta)
        proxy = prediction_cosine(value, x)
        f, w, u, chosen = decompose(anchor, key, tracker.direction, proxy, beta)
        queries = [f, f+w, f+u, f+w+u]
        rows = early(current, noise[:, 0], anchor, values[:, MARK], queries, chosen)
        panels.append(rows.reshape(2, n, -1).mean(0))
        if beta == 1.:
            if max(abs(dot(f, key)).max(), abs(dot(w, key)).max()) > 1e-12:
                raise ArithmeticError('new key survived a full write')
            tails = [subsequent(current, (f, queries[-1]), chosen*proxy, (keys, values, noise), c)
                     for c in LATER]
            rest = np.stack(tails, 1).reshape(2, n, 2, 7, 2).mean(0)
    return np.stack(panels, 1), rest


def metrics(initial, later):
    if initial.shape != (len(later), len(FIRST), len(FIELDS)) or later.shape[1:] != (2, 7, 2):
        raise ValueError('incomplete first-write comparison')
    primary, desc = {}, {}
    for k, beta in enumerate(FIRST):
        label = f'b={beta:.2f}'
        panel = initial[:, k]
        f, h, n, t, uf, ut = panel.T[:6]
        old = ((f-h)+(n-t))/2
        new = ((f-n)+(h-t))/2
        for name, diff in [('F_minus_T', f-t), ('unit_F_minus_T', uf-ut),
                           ('prior', old), ('latest', new), ('prior_minus_latest', n-h),
                           ('interaction', (h-t)-(f-n))]:
            primary[label+' '+name] = diff
        for field, column in zip(FIELDS, panel.T, strict=True):
            desc[label+' lag=1', field] = column
    for i, c in enumerate(LATER):
        label = f'b=1.00 c={c:.1f}'
        timeline = np.concatenate([initial[:, -1:, [0, 3]], later[:, i]], axis=1)
        diff = timeline[:, 1:, 0]-timeline[:, 1:, 1]
        for lag in range(2, 9):
            primary[f'{label} lag={lag} F_minus_T'] = diff[:, lag-2]
        for end in range(2, 9):
            primary[f'{label} J{end}_minus_J1'] = diff[:, :end-1].sum(1)/8
        for lag in range(1, 9):
            for j, field in enumerate(('F', 'T')):
                desc[f'{label} lag={lag}', field] = timeline[:, lag-1, j]
        for end in range(9):
            loss = np.concatenate([timeline[:, :end, 0], timeline[:, end:, 1]], 1)
            desc[label+' average', f'J{end}'] = loss.mean(1)
    return primary, desc


if __name__ == '__main__':
    panels = []
    for i in range(0, len(TEST), 128):
        panels.append(trial(TEST[i:i+128]))
        if len(panels) % 16 == 0:
            print(i+128, 'seeds', file=sys.stderr, flush=True)
    data = [np.concatenate(group) for group in zip(*panels, strict=True)]
    with open(sys.argv[1], 'w', newline='') as out:
        report(sys.stdout, out, TEST, *metrics(*data), rng_seed=218, count_repeats=True)
