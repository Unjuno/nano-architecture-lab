"""Experiment 236. Cross a measured target moment with a measured state moment."""
import sys

import numpy as np

from conditional_mark import ConditionalMark
from correlated_power import chain
from empirical_read import bound, empirical_read, solve
from energy_read import compact_read
from lab import write_with_prediction
from marked_gate import DIM, LAGS, LENGTH, MARK, innovations, schedules
from marked_read import MarkedMoments
from previous_probe import estimate, probes
from seed_report import report
from trace_gates import gate_schedule
from trace_read import dot, read
from value_dimension import draw, quadratic

TEST = range(1152900, 1156996)
WIDTHS = (4, 16, 64, 256)
RATES = (.5, 1.)
SIGMAS = (.03, .30)
METHODS = ('OO', 'XO', 'OX', 'XX', 'G', 'L', 'E', 'Z')
FIELDS = (*METHODS, 'raw_OO', 'raw_XX', 'risk_XX', 'predicted')
PAIRS = ('OO-XX', 'XO-XX', 'OX-XX', 'OO-XO', 'OO-OX', 'OO-G', 'E-G', 'Z-G')
PARTIAL = ('L-G', 'G-XX')


def plan(prior, measured, sigma):
    """Axes of measured are batch × [known, refined, simple] × key."""
    codes = measured.coefficient(sigma)
    x = measured.moments.gram[:, 0]
    return np.concatenate([np.stack([prior.plan(sigma).direction,
                                     solve(prior.cov, sigma**2, measured.cross[:, 0]),
                                     solve(x, sigma**2, prior.cross)], 1), codes], 1)


def score(prior, measured, state, noise, target, sigma):
    weights = plan(prior, measured, sigma)
    q = measured.cross[:, 0]
    V = measured.moments.gram[:, 0]+sigma**2*np.eye(q.shape[-1])
    first, both = weights[:, 0], weights[:, 3]
    risk = 1.-dot(q, both)
    predicted = quadratic(V, first-both)
    expanded = 1.-2.*dot(first, q)+quadratic(V, first)
    if (np.min(risk) < -1.e-10 or np.min(predicted) < -1.e-10
            or np.max(abs(expanded-risk-predicted)) > 1.e-9):
        raise ArithmeticError('invalid conditional risk identity')
    observed = state+sigma*noise
    raw = read(observed[:, None], weights)
    direction = measured.cross[:, 1]
    extra = [compact_read(observed, direction).output,
             empirical_read(observed, direction).output]
    outputs = np.concatenate([bound(raw).output, np.stack(extra, 1), raw[:, [0, 3]]], 1)
    delta = outputs-target[:, None]
    return np.column_stack([dot(delta, delta), risk, predicted])


def path(keys, values, noise, corr, rate):
    n, steps, d = keys.shape
    p = values.shape[-1]
    a, b = gate_schedule(.995, rate)
    state = np.zeros((2*n, d, p))
    prior = MarkedMoments(2*n, d)
    records = []
    for t in range(steps):
        k = np.tile(keys[:, t], (2, 1))
        v = values[:, :, t].reshape(2*n, p)
        prior.push(k, corr=corr[t], alpha=a[t], beta=b[t], mark=t == MARK)
        if t > MARK:
            inputs = np.column_stack([np.full(len(k), corr[t]), estimate(state, right.code, v),
                                      estimate(state, left.code, v)])
            measured = measured.advance(k[:, None], alpha=a[t], beta=b[t], corr=inputs)
            if rate == 1.:
                if (np.max(abs(measured.cross-measured.cross[:, :1])) > 1.e-10 or
                        np.max(abs(measured.moments.gram-measured.moments.gram[:, :1])) > 1.e-10):
                    raise ArithmeticError('full write should recover both conditional moments')
        state, _ = write_with_prediction(state, k, v, alpha=a[t], beta=b[t])
        if t == MARK:
            target = v
            measured = ConditionalMark.mark(state[:, None], v[:, None])
        if t-MARK in LAGS:
            eps = noise[:, :, len(records)].reshape(state.shape)
            data = np.stack([score(prior, measured, state, eps, target, s) for s in SIGMAS], 1)
            if rate == 1. and np.max(abs(data[:, :, 3:6]-data[:, :, 3:4])) > 1.e-9:
                raise ArithmeticError('full write should recover the same conditional read')
            records.append(np.mean(np.split(data, 2), 0))
        if MARK <= t < steps-1:
            left, right = probes(state, k, v)
    return np.stack(records, 2)


def trial(seeds, widths=WIDTHS):
    a, corr, _, _ = schedules()
    k = chain(innovations(seeds, 0, (LENGTH, DIM)), np.broadcast_to(a[1:], (len(seeds), LENGTH-1)))
    grid = []
    for p in widths:
        v, noise = [np.stack(w) for w in zip(*(draw(seeds, corr, p, i) for i in (1, 2)), strict=True)]
        grid.append(np.stack([path(k, v, noise, corr, b) for b in RATES], 1))
    return np.stack(grid, 1)


def metrics(data):
    if data.shape[1:] != (len(WIDTHS), len(RATES), len(SIGMAS), len(LAGS), len(FIELDS)):
        raise ValueError('incomplete moment panel')
    primary, desc = {}, {}
    for i, p in enumerate(WIDTHS):
        for j, b in enumerate(RATES):
            for h, sigma in enumerate(SIGMAS):
                label = f'p={p} beta={b:.1f} sigma={sigma:.2f}'
                panel = data[:, i, j, h]
                avg = dict(zip(FIELDS, panel.mean(1).T, strict=True))
                for pair in PAIRS+(PARTIAL if b == .5 else ()):
                    left, right = pair.split('-')
                    primary[f'{label} {left}_minus_{right}'] = avg[left]-avg[right]
                primary[label+' interaction'] = avg['OO']-avg['XO']-avg['OX']+avg['XX']
                gain = avg['raw_OO']-avg['raw_XX']
                primary[label+' raw_gain'] = gain
                primary[label+' predicted'] = avg['predicted']
                primary[label+' calibration'] = gain-avg['predicted']
                primary[label+' raw_minus_risk'] = avg['raw_XX']-avg['risk_XX']
                for field, entry in avg.items():
                    desc[label+' lag=all', field] = entry
                for lag, level in zip(LAGS, panel.transpose(1, 0, 2), strict=True):
                    for field, entry in zip(FIELDS, level.T, strict=True):
                        desc[label+f' lag={lag}', field] = entry
    return primary, desc


if __name__ == '__main__':
    batches = []
    for i in range(0, len(TEST), 32):
        batches.append(trial(TEST[i:i+32]))
        if len(batches) % 8 == 0:
            print(i+32, 'seeds', file=sys.stderr, flush=True)
    with open(sys.argv[1], 'w', newline='') as out:
        report(sys.stdout, out, TEST, *metrics(np.concatenate(batches)), rng_seed=236, count_repeats=True)
