"""Experiment 228. Compare query preparation at a write with decoding a noisy state."""
import csv
import sys

import numpy as np

from correlated_power import chain
from dual_code import coordinates, recall, recover
from empirical_read import bound, from_system, system
from lab import write_with_prediction
from marked_gate import DIM, LAGS, LENGTH, MARK, innovations, schedules
from row_code import decompose, encode
from seed_report import report
from trace_read import dot, read
from value_dimension import draw

TEST = range(1102600, 1106696)
WIDTHS = (15, 16, 17, 64)
WRITES = (.5, 1.)
SIGMAS = (.03, .30)
FIELDS = ('P', 'D', 'N', 'K', 'U', 'W', 'P0', 'G0', 'raw', 'risk', 'best', 'excess',
          'clean_gap', 'penalty', 'clipped')
CHECKS = ('roundtrip', 'query', 'risk_identity', 'risk_bound', 'projection_error')


def square(x):
    return dot(x, x)


def measurements(state, factor, code, stored, sigma, noise, target):
    """P/D/N share a code and a noisy state. K/U/W vary only the assumed noise level."""
    y = state+sigma[..., None, None]*noise
    gram, eta = system(y)
    p = bound(decompose(y).decode(code)).output
    d = from_system(y, gram, eta, code).output
    n = from_system(y, gram, sigma**2, code).output
    k = recall(y, stored)
    u = recall(y, coordinates(state, code, sigma*.5))
    w = recall(y, coordinates(state, code, sigma*2.))
    estimates = (p, d, n, k.output, u.output, w.output)
    actual = [square(z-target) for z in estimates]
    raw = square(read(y, stored)-target)
    baseline = factor.decode(code)
    g0 = factor.project(target)
    exact = coordinates(state, code, sigma)
    oracle = coordinates(state, encode(state, target), sigma)

    def risk(coefficient):
        return square(read(state, coefficient)-target)+sigma**2*square(coefficient)

    expected = risk(stored)
    best = risk(oracle)
    diff = stored-oracle
    excess = square(read(state, diff))+sigma**2*square(diff)
    clean_gap = np.broadcast_to(square(baseline-g0), excess.shape)
    clean = np.broadcast_to(square(baseline-target), excess.shape)
    minimum = np.broadcast_to(square(g0-target), excess.shape)
    result = np.stack([*actual, clean, minimum, raw, expected, best, excess, clean_gap,
                       best-minimum, k.clipped], -1)
    diagnostics = (abs(exact-stored).max(), abs(expected-best-excess).max(),
                   np.maximum(excess-clean_gap, 0.).max(), abs(clean-minimum-clean_gap).max())
    return result, diagnostics


def replay(keys, values, noise, beta):
    n, steps, d = keys.shape
    p = values.shape[-1]
    state = np.zeros((2*n, d, p))
    sigma = np.asarray(SIGMAS)[:, None]
    target = values[:, :, MARK].reshape(2*n, p)
    readouts = []
    errors = np.zeros(len(CHECKS))
    for index in range(steps):
        key = np.tile(keys[:, index], (2, 1))
        value = values[:, :, index].reshape(2*n, p)
        gate = .5 if index < MARK else 1. if index == MARK else beta
        state = write_with_prediction(state, key, value, alpha=.995, beta=gate)[0]
        if index < MARK:
            continue
        if index == MARK:
            original = adjusted = read(state, key)
        code = encode(state, original)
        stored = coordinates(state, encode(state, adjusted), sigma)
        restored = recover(state, stored, sigma)
        errors[0] = max(errors[0], abs(restored-code).max())
        factor = decompose(state)
        if not factor.keep.all():
            raise ArithmeticError('rank change')
        if index-MARK in LAGS:
            perturb = noise[:, :, len(readouts)].reshape(2*n, d, p)
            rows, extra = measurements(state, factor, code, stored, sigma, perturb, target)
            errors[1:] = np.maximum(errors[1:], extra)
            readouts.append(rows.reshape(2, 2, n, -1).mean(1))
        original = factor.decode(code)
        adjusted = factor.decode(restored)
    if not (errors <= [1.e-6, 1.e-5, 1.e-10, 1.e-7, 1.e-10]).all():
        raise ArithmeticError(errors)
    return np.stack(readouts, 2).swapaxes(0, 1), errors


def trial(seeds, widths=WIDTHS):
    k, v, _, _ = schedules()
    keys = chain(innovations(seeds, 0, (LENGTH, DIM)),
                 np.broadcast_to(k[1:], (len(seeds), LENGTH-1)))
    panels, checks = [], []
    for p in widths:
        values, noise = [np.stack(g) for g in zip(*(draw(seeds, v, p, j) for j in (1, 2)), strict=True)]
        out, diagnostics = zip(*(replay(keys, values, noise, b) for b in WRITES), strict=True)
        panels.append(np.stack(out, 1))
        checks.append(np.stack(diagnostics))
    return np.stack(panels, 1), np.stack(checks)


def metrics(data):
    if data.shape[1:] != (4, 2, 2, 4, len(FIELDS)):
        raise ValueError('invalid dual-read data')
    primary, desc = {}, {}
    for i, width in enumerate(WIDTHS):
        for j, beta in enumerate(WRITES):
            for k, sigma in enumerate(SIGMAS):
                label = f'p={width} beta={beta:.1f} sigma={sigma:.2f}'
                panel = data[:, i, j, k]
                average = panel.mean(1)
                y = dict(zip(FIELDS, average.T, strict=True))
                for method in 'PDNUW':
                    primary[f'{label} {method}_minus_K'] = y[method]-y['K']
                primary[label+' K_minus_P0'] = y['K']-y['P0']
                primary[label+' raw_minus_risk'] = y['raw']-y['risk']
                if width > DIM:
                    primary[label+' excess'] = y['excess']
                    primary[label+' gap_minus_excess'] = y['clean_gap']-y['excess']
                for lag, part in [('all', average), *zip(LAGS, panel.transpose(1, 0, 2), strict=True)]:
                    for field, values in zip(FIELDS, part.T, strict=True):
                        desc[f'{label} lag={lag}', field] = values
    return primary, desc


def archive(out, checks):
    writer = csv.writer(out, lineterminator='\n')
    writer.writerow(['width', 'beta', 'seeds', *CHECKS])
    for i, width in enumerate(WIDTHS):
        for j, beta in enumerate(WRITES):
            writer.writerow([width, beta, len(TEST), *checks[i, j]])


if __name__ == '__main__':
    batches, diagnostics = [], []
    for start in range(0, len(TEST), 32):
        scores, checks = trial(TEST[start:start+32])
        batches.append(scores)
        diagnostics.append(checks)
        if len(batches) % 8 == 0:
            print(start+32, 'seeds', file=sys.stderr, flush=True)
    with open(sys.argv[2], 'w', newline='') as out:
        archive(out, np.max(diagnostics, axis=0))
    with open(sys.argv[1], 'w', newline='') as out:
        report(sys.stdout, out, TEST, *metrics(np.concatenate(batches)),
               rng_seed=228, count_repeats=True)
