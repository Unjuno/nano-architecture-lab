"""Experiment 220. Factor the first and all subsequent contributions to a marked query."""
import sys

import numpy as np

from lab import write_with_prediction
from marked_gate import DIM, MARK, SIGMA, innovations
from route_trace import decisions, sample, select
from seed_report import report
from single_trace import SingleTrace, prediction_cosine
from trace_read import dot, propagate, read, reorient

TEST = range(1002500, 1035268)
WRITES = (.5, 1.)
LAGS = (*range(1, 9), 32, 128)
WINDOWS = {'first': (1,), 'middle': tuple(range(2, 8)), 'late': (8, 32, 128),
           'dense': tuple(range(1, 9)), 'sparse': (1, 8, 32, 128)}
METHODS = ('F', 'H', 'D', 'K', 'T', 'O', 'J1', 'J5', 'M')
PARTS = (('H', 'T'), ('H', 'D'), ('H', 'K'), ('K', 'T'), ('D', 'T'), ('T', 'O'))
POLICIES = (('J1', 'H'), ('M', 'H'), ('M', 'D'), ('M', 'K'), ('M', 'O'))
CHECKS = (('J5', 'H'), ('J5', 'K'), ('J5', 'J1'))


def inputs(seeds):
    keys, values, noise = sample(seeds)
    extra = np.stack([innovations(seeds, i, (6, DIM, DIM)) for i in (5, 6)])/np.sqrt(DIM)
    return keys, values, np.concatenate([noise[:, :, :1], extra, noise[:, :, 1:]], axis=2)


def advance(queries, product, key, proxy, *, first, beta):
    """Only the evaluation tracks all arms. K keeps its product when dropping term one."""
    f, h, d, k, t = [propagate(q, key, .995, beta) for q in queries]
    product = proxy*product
    update = (beta*product)[:, None]*key
    previous = t
    if first:
        d = d+update
    else:
        k = k+update
    t = t+update
    if not (np.abs(t-(d+k-h)) <= 1.e-12).all():
        raise ArithmeticError('query additions are not linear')
    return (f, h, d, k, t), product, previous


def replay(keys, values, noise, later):
    n, steps, dim = keys.shape
    width = values.shape[-1]
    anchor = np.tile(keys[:, MARK], (2, 1))
    target = values[:, :, MARK].reshape(2*n, width)
    state = np.zeros((2*n, dim, width))
    initial = SingleTrace(2*n, dim)
    rows = []
    for t in range(steps):
        lag = t-MARK
        beta = .5 if lag < 0 else 1. if lag <= 1 else later
        k = np.tile(keys[:, t], (2, 1))
        v = values[:, :, t].reshape(2*n, width)
        state, x = write_with_prediction(state, k, v, alpha=.995, beta=beta)
        proxy = prediction_cosine(v, x)
        if lag <= 0:
            initial.push(k, corr=proxy, alpha=.995, beta=beta, mark=lag == 0)
            continue
        if lag == 1:
            _, choice = decisions(dot(anchor, k), proxy)
            select(initial, anchor, choice)
            product = initial.product[:, 0]
            queries = (anchor, *(initial.direction for _ in range(4)))
        queries, product, previous = advance(queries, product, k, proxy, first=lag == 1, beta=beta)
        if lag not in LAGS:
            continue
        y = state+SIGMA*noise[:, :, len(rows)].reshape(2*n, dim, width)
        ordinary = read(y, anchor)

        def error(q):
            output, missing = reorient(y, q, ordinary)
            if missing.any():
                raise ArithmeticError('zero proposal in term comparison')
            return dot(output-target, output-target).reshape(2, n).mean(0)

        f, h, d, stripped, full, omit = [error(q) for q in (*queries, previous)]
        j1 = f if lag == 1 else full
        j5 = f if lag <= 5 else full
        m = h if lag == 1 else full
        rows.append(np.column_stack((f, h, d, stripped, full, omit, j1, j5, m)))
    return np.stack(rows, 1)


def trial(seeds):
    streams = inputs(seeds)
    result = np.stack([replay(*streams, c) for c in WRITES], 1)
    np.testing.assert_array_equal(result[:, 0, 0], result[:, 1, 0])
    return result


def metrics(data):
    if data.shape[1:] != (len(WRITES), len(LAGS), len(METHODS)):
        raise ValueError('incomplete term panel')
    primary, desc = {}, {}

    def contrasts(scores, pairs, prefix):
        for left, right in pairs:
            primary[f'{prefix} {left}_minus_{right}'] = scores[left]-scores[right]

    for i, c in enumerate(WRITES):
        by_time = data[:, i]
        parts = {name: by_time[:, [LAGS.index(t) for t in times]].mean(1)
                 for name, times in WINDOWS.items()}
        parts.update({f'lag={t}': by_time[:, k] for k, t in enumerate(LAGS)})
        for name, rows in parts.items():
            label = f'c={c:.1f} {name}'
            scores = dict(zip(METHODS, rows.T, strict=True))
            if name == 'first' and i == 0:
                contrasts(scores, [('F', 'H'), ('H', 'T')], 'first')
            if name in ('middle', 'late'):
                contrasts(scores, PARTS, label)
                primary[label+' interaction'] = ((scores['K']-scores['T'])
                                                  -(scores['H']-scores['D']))
            if name in ('dense', 'sparse'):
                contrasts(scores, POLICIES, label)
                if name == 'dense':
                    contrasts(scores, CHECKS, label)
            if name != 'first':
                for method, row in scores.items():
                    desc[label, method] = row
    return primary, desc


if __name__ == '__main__':
    if len(sys.argv) != 2:
        raise SystemExit('usage: term_retention.py pairs.csv')
    batches = []
    for start in range(0, len(TEST), 128):
        batches.append(trial(TEST[start:start+128]))
        if len(batches) % 16 == 0:
            print(start+128, 'seeds', file=sys.stderr, flush=True)
    with open(sys.argv[1], 'w', newline='') as out:
        report(sys.stdout, out, TEST, *metrics(np.concatenate(batches)),
               rng_seed=220, count_repeats=True)
