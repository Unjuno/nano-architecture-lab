"""Experiment 245. Hold even writes fixed, approach zero on odd writes."""
import sys

import numpy as np

from conditional_mark import ConditionalMark
from correlated_power import chain
from empirical_read import bound, solve
from lab import write_with_prediction
from marked_gate import DIM, LENGTH, MARK, innovations, schedules
from marked_read import MarkedMoments
from seed_report import report
from trace_read import dot, read
from value_dimension import draw
from write_support import jump, project, restricted, span

TEST = range(1252200, 1256296)
LAGS = (1, 8, 14, 20)
SIGMAS = (.03, .30)
CORRS = (-.6, .6)
RATES = (0., .00001, .01, .30)
MODES = ('zero', 'tiny', 'weak', 'regular')
FIELDS = (*'UNCFWXO', 'raw_delta')
PAIRS = ('NC', 'FC', 'WC', 'CX', 'CO', 'UC')
WINDOWS = ('early', 'late')


def compare(state, target, eps, prior, measured, first, bases, lag, sigma, zero):
    m, u = measured.moments.gram, prior.cross
    even, all_keys = bases
    raw = solve(m, sigma**2, u)
    # At precisely zero, N is the right-hand limit. C is the actual zero-skip rule.
    right = restricted(m, u, all_keys, sigma)
    constrained = restricted(m, u, even, sigma)
    filtered = project(even, raw)
    smooth = solve(m, sigma**2, (m @ raw[..., None])[..., 0])
    exact = measured.coefficient(sigma)
    old = prior.plan(sigma).direction
    query = np.stack([raw, right, constrained, filtered, smooth, exact, old], -2)
    loss = bound(read(state[:, None]+sigma*eps[:, None], query)).output-target[:, None]
    diff = right-constrained
    matrix = m+sigma**2*np.eye(DIM)
    delta = dot(diff, (matrix @ (right+constrained)[..., None])[..., 0]-2.*measured.cross)
    if zero:
        formula = jump(even, all_keys, first, .995**lag, sigma)
        if (np.max(abs(formula-delta)) > 1.e-8 or np.max(abs(constrained-filtered)) > 1.e-8 or
                np.max(abs(read(state, diff))) > 1.e-8):
            raise ArithmeticError('one-sided formula failed')
    return np.column_stack([dot(loss, loss), delta])


def path(keys, values, noise, rate, corr):
    n = len(keys)
    state = np.zeros((2*n, DIM, 4))
    prior = MarkedMoments(2*n, DIM)
    rows = []
    for t in range(MARK+1+LAGS[-1]):
        k = np.tile(keys[:, t], (2, 1))
        v = values[:, :, t].reshape(2*n, 4)
        lag = t-MARK
        gate = .5 if lag < 0 else 1. if not lag else rate if lag % 2 else .9
        r = .6 if lag <= 0 else corr
        prior.push(k, corr=r, alpha=.995, beta=gate, mark=not lag)
        state = write_with_prediction(state, k, v, alpha=.995, beta=gate)[0]
        if not lag:
            target, marked, first = v, state, prior.cross
            measured = ConditionalMark.mark(state, v)
        elif lag > 0:
            measured = measured.advance(k, alpha=.995, beta=gate, corr=r)
        if lag in LAGS:
            recent = np.tile(keys[:, MARK+1:t+1], (2, 1, 1))
            bases = span(marked, recent[:, 1::2]), span(marked, recent)
            eps = noise[:, :, len(rows)].reshape(state.shape)
            panel = np.stack([compare(state, target, eps, prior, measured, first, bases, lag,
                                      s, not rate) for s in SIGMAS], 1)
            rows.append(panel.reshape(2, n, 2, len(FIELDS)).mean(0))
    return np.stack(rows, 2)


def trial(seeds):
    a = schedules()[0]
    k = chain(innovations(seeds, 0, (LENGTH, DIM)), np.broadcast_to(a[1:], (len(seeds), LENGTH-1)))
    panels = []
    for r in CORRS:
        corr = np.where(np.arange(LENGTH) > MARK, r, .6)
        v, eps = [np.stack(x) for x in zip(*(draw(seeds, corr, 4, j) for j in (1, 2)), strict=True)]
        panels.append(np.stack([path(k, v, eps, b, r) for b in RATES], 1))
    return np.stack(panels, 1)


def metrics(data):
    if data.shape[1:] != (2, 4, 2, 4, len(FIELDS)):
        raise ValueError('incomplete limit panel')
    primary, desc = {}, {}
    for i, r in enumerate(CORRS):
        for h, sigma in enumerate(SIGMAS):
            tag = f'r={r:+.1f} sigma={sigma:.2f}'
            for j, mode in enumerate(MODES):
                cell = data[:, i, j, h]
                for lag, block in [('early', cell[:, :2].mean(1)), ('late', cell[:, 2:].mean(1)),
                                   *zip(LAGS, cell.transpose(1, 0, 2))]:
                    for field, values in zip(FIELDS, block.T, strict=True):
                        desc[tag+' '+mode+f' lag={lag}', field] = values
            for time in WINDOWS:
                label = tag+' '+time

                def row(mode, method):
                    return desc[tag+' '+mode+' lag='+time, method]

                primary[label+' raw_jump'] = row('zero', 'raw_delta')
                primary[label+' jump'] = row('zero', 'N')-row('zero', 'C')
                primary[label+' tiny_minus_skip'] = row('tiny', 'N')-row('zero', 'C')
                for m in 'NCWU':
                    primary[label+' tiny_minus_limit_'+m] = row('tiny', m)-row('zero', m)
                for mode in ('weak', 'regular'):
                    for left, right in PAIRS:
                        primary[label+f' {mode} {left}_minus_{right}'] = row(mode, left)-row(mode, right)
    return primary, desc


if __name__ == '__main__':
    blocks = []
    for i in range(0, len(TEST), 64):
        blocks.append(trial(TEST[i:i+64]))
        if len(blocks) % 4 == 0:
            print(i+64, 'seeds', file=sys.stderr, flush=True)
    with open(sys.argv[1], 'w', newline='') as out:
        report(sys.stdout, out, TEST, *metrics(np.concatenate(blocks)), rng_seed=245, count_repeats=True)
