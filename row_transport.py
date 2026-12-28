"""Experiment 217. What survives when the side vector is updated by repeated projections?"""
import csv
import sys

import numpy as np

from correlated_power import chain
from empirical_read import bound, from_system, system
from marked_gate import DIM, LAGS, LENGTH, MARK, SIGMA, innovations, schedules
from row_code import RowCode, decompose
from seed_report import report
from single_trace import SingleTrace, prediction_cosine
from trace_gates import gate_schedule
from trace_read import dot
from value_dimension import draw

TEST = range(948200, 952296)
WIDTHS = (8, 15, 16, 17, 24, 64)
WRITES = (.5, 1.)
FIELDS = ('A', 'P', 'D', 'Z', 'P0', 'G0', 'G', 'norm_squared', 'excess_projection')
CHECKS = ('min_rank', 'mark_loss_max', 'read_loss_max', 'last_loss_max',
          'telescoping_max', 'pythagoras_max')


def squared(x):
    return dot(x, x)


def score(memory, frozen, proxy, noise, target):
    """Only scoring G and G0 requires the target in a read direction."""
    y = memory.state+SIGMA*noise
    clean = decompose(memory.state)
    noisy = decompose(y)
    h = clean.decode(memory.code)
    g0 = clean.project(target)
    gram, ridge = system(y)
    estimates = (bound(noisy.decode(frozen)).output, bound(noisy.decode(memory.code)).output,
                 from_system(y, gram, ridge, memory.code).output,
                 from_system(y, gram, ridge, proxy).output, bound(h).output,
                 g0, noisy.project(target))
    errors = [squared(v-target) for v in estimates]
    extra = squared(h-g0)
    discrepancy = abs(squared(h-target)-errors[5]-extra)
    panel = np.stack([*errors, squared(h), extra], -1)
    return panel, h, clean.keep.sum(-1), discrepancy


def replay(keys, values, noise, writing):
    """The previous projection is retained only by the external identity check."""
    n, steps, d = keys.shape
    p = values.shape[-1]
    memory = RowCode(np.zeros((2*n, d, p)))
    trace = SingleTrace(2*n, d)
    alpha, beta = gate_schedule(.995, writing)
    target = values[:, :, MARK].reshape(2*n, p)
    observations = []
    previous = None
    cumulative = np.zeros(2*n)
    min_rank = min(d, p)
    maximum = telescope = pythagoras = 0.

    def check(h, rank):
        nonlocal previous, cumulative, telescope, min_rank
        min_rank = min(min_rank, rank.min())
        if previous is not None:
            cumulative += squared(h-previous)
        telescope = max(telescope, abs(squared(h)+cumulative-1.).max())
        previous = h

    for t in range(steps):
        k = np.tile(keys[:, t], (2, 1))
        v = values[:, :, t].reshape(2*n, p)
        controls = dict(alpha=alpha[t], beta=beta[t], mark=t == MARK)
        memory, forecast, decoded, rank = memory.write(k, v, **controls)
        trace.push(k, corr=prediction_cosine(v, forecast), **controls)
        if t == MARK:
            frozen = memory.code.copy()
        if t > MARK:
            check(decoded, rank)
            if t == MARK+1:
                initial = squared(decoded-target).max()
        if t-MARK in LAGS:
            jitter = noise[:, :, len(observations)].reshape(2*n, d, p)
            rows, h, rank, gap = score(memory, frozen, trace.direction, jitter, target)
            latest = squared(h-target).max()
            maximum = max(maximum, latest)
            pythagoras = max(pythagoras, gap.max())
            observations.append(rows.reshape(2, n, -1).mean(0))
    check(h, rank)
    if not (telescope <= 1.e-7 and pythagoras <= 1.e-7):
        raise ArithmeticError('projection identity failed')
    diagnostics = np.array([min_rank, initial, maximum, latest, telescope, pythagoras])
    if not np.isfinite(diagnostics).all():
        raise ArithmeticError('nonfinite projection check')
    return np.stack(observations, 1), diagnostics


def trial(seeds, widths=WIDTHS):
    key, corr, _, _ = schedules()
    keys = chain(innovations(seeds, 0, (LENGTH, DIM)),
                 np.broadcast_to(key[1:], (len(seeds), LENGTH-1)))
    scores, diagnostics = [], []
    for p in widths:
        values, noise = [np.stack(group) for group in
                         zip(*(draw(seeds, corr, p, i) for i in (1, 2)), strict=True)]
        panel, checks = zip(*(replay(keys, values, noise, b) for b in WRITES), strict=True)
        scores.append(np.stack(panel, 1))
        diagnostics.append(np.stack(checks))
    return np.stack(scores, 1), np.stack(diagnostics)


def metrics(data):
    if data.shape[1:] != (len(WIDTHS), len(WRITES), len(LAGS), len(FIELDS)):
        raise ValueError('incomplete projection panel')
    primary, desc = {}, {}
    for i, p in enumerate(WIDTHS):
        for j, beta in enumerate(WRITES):
            label = f'p={p} beta={beta:.1f}'
            panel = data[:, i, j]
            mean = panel.mean(1)
            a, noisy, ridge, z, clean, g0 = mean.T[:6]
            for name, value in [('A_minus_P', a-noisy), ('P_minus_D', noisy-ridge),
                                ('Z_minus_P', z-noisy), ('Z_minus_D', z-ridge),
                                ('P_minus_P0', noisy-clean)]:
                primary[label+' '+name] = value
            if p > DIM:
                primary[label+' P0_minus_G0'] = clean-g0
            for lag, part in [('all', mean), *zip(LAGS, panel.transpose(1, 0, 2), strict=True)]:
                for key, x in zip(FIELDS, part.T, strict=True):
                    desc[f'{label} lag={lag}', key] = x
    for j, beta in enumerate(WRITES):
        for other in (15, 17):
            base = primary[f'p=16 beta={beta:.1f} P_minus_P0']
            adjacent = primary[f'p={other} beta={beta:.1f} P_minus_P0']
            primary[f'beta={beta:.1f} noise_16_minus_{other}'] = base-adjacent
        for left, right in ((17, 24), (24, 64)):
            norms = data[:, :, j, -1, FIELDS.index('norm_squared')]
            primary[f'beta={beta:.1f} norm_{left}_minus_{right}'] = (
                norms[:, WIDTHS.index(left)]-norms[:, WIDTHS.index(right)])
    return primary, desc


def archive_checks(out, checks):
    merged = np.max(checks, axis=0)
    merged[..., 0] = np.min(checks, axis=0)[..., 0]
    writer = csv.writer(out, lineterminator='\n')
    writer.writerow(['width', 'beta', 'seeds', *CHECKS])
    for i, p in enumerate(WIDTHS):
        for j, beta in enumerate(WRITES):
            writer.writerow([p, beta, len(TEST), *merged[i, j]])


if __name__ == '__main__':
    panels, details = [], []
    for start in range(0, len(TEST), 32):
        result, checks = trial(TEST[start:start+32])
        panels.append(result)
        details.append(checks)
        if len(panels) % 8 == 0:
            print(start+32, 'seeds', file=sys.stderr, flush=True)
    with open(sys.argv[2], 'w', newline='') as out:
        archive_checks(out, np.stack(details))
    with open(sys.argv[1], 'w', newline='') as out:
        report(sys.stdout, out, TEST, *metrics(np.concatenate(panels)),
               rng_seed=217, count_repeats=True)
