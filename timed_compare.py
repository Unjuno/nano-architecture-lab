"""Experiment 216. Cross a fixed rotation schedule with three readout lengths."""
import csv
import sys

import numpy as np

from energy_read import unit_and_norm
from length_exchange import CELLS, grid, load_reference
from marked_gate import LAGS, MARK, sample, schedules
from predicted_memory import CompactMemory
from projection_limit import SIGMAS
from seed_report import report
from tilt_read import basis
from timed_read import calibrated_length, rotate_at, rotated
from trace_gates import CASES, gate_schedule
from trace_read import dot

TEST = range(931500, 947884)
METHODS = ('E', 'T', 'F', 'B', 'S', 'Q', 'K', 'L')
FIELDS = (*METHODS, 's', 'f', 'k', 'initial_component', 'tilted_component', 'absent',
          'identity_error')


def load_lengths(source):
    rows = [r for r in csv.DictReader(source)
            if r['metric'] == 'F_length' and not r['scope'].endswith('lag=all')]
    if ([r['scope'] for r in rows] != [f'{c} lag={t}' for c, t in grid()]
            or any(int(r['seeds']) != 16384 for r in rows)):
        raise ValueError('expected 32 fixed averages from experiment 212')
    k = np.array([float(r['mean']) for r in rows])
    if not ((k > 0.) & (k <= 1.)).all():
        raise ValueError('mean lengths must lie in (0, 1]')
    return k.reshape(len(CASES), len(SIGMAS), len(LAGS))


def score(observed, direction, target, reference, constant, active):
    first = basis(observed, direction)
    base = unit_and_norm(first.projected)[0]
    tilt, missing = rotated(observed, first)
    tilt = np.where(missing[..., None], 0., tilt)
    selected = tilt if active else base
    s = first.length
    f = np.where(first.absent, 0., calibrated_length(direction, reference))
    k = np.where(first.absent, 0., constant)

    def loss(unit, length):
        error = length[..., None]*unit-target
        return dot(error, error)

    losses = [loss(unit, length) for length, unit in
              [(s, base), (s, tilt), (f, base), (f, tilt),
               (s, selected), (f, selected), (k, base), (k, selected)]]
    e, t, fixed, both = losses[:4]
    p = dot(base, target)
    turned = dot(tilt, target)
    identity = 2*(f-s)*(turned-p)
    difference = np.where(missing, 0., abs((fixed-both)-(e-t)-identity))
    if not (difference <= 1e-12).all():
        raise ArithmeticError('non-additive effect does not match the projection identity')
    return np.stack([*losses, s, f, k, p, turned, missing, difference], -1).mean(0)


def replay(keys, values, noise, retention, writing, references, lengths):
    n, steps, d = keys.shape
    p = values.shape[-1]
    memory = CompactMemory(2*n, d, p)
    alpha, beta = gate_schedule(retention, writing)
    panels = []
    for t in range(steps):
        memory.write(np.tile(keys[:, t], (2, 1)), values[:, :, t].reshape(2*n, p),
                     alpha=alpha[t], beta=beta[t], mark=t == MARK)
        lag = t-MARK
        if lag in LAGS:
            j = len(panels)
            cell = []
            for i, sigma in enumerate(SIGMAS):
                y = memory.state.reshape(2, n, d, p)+sigma*noise[:, :, j]
                cell.append(score(y, memory.trace.direction.reshape(2, n, d), values[:, :, MARK],
                                  references[i, j], lengths[i, j], rotate_at(lag, writing, sigma)))
            panels.append(np.stack(cell, 1))
    return np.stack(panels, 2)


def trial(seeds, references, lengths):
    key, corr, _, _ = schedules()
    inputs = sample(seeds, key, corr)
    return np.stack([replay(*inputs, a, b, references[i], lengths[i])
                     for i, (_, a, b) in enumerate(CASES)], 1)


def metrics(data):
    if data.shape[1:] != (len(CASES), len(SIGMAS), len(LAGS), len(FIELDS)):
        raise ValueError('incomplete panel')
    primary, desc = {}, {}
    panels = data.reshape(len(data), len(CELLS), len(LAGS), len(FIELDS))
    for name, panel in zip(CELLS, panels.swapaxes(0, 1), strict=True):
        mean = panel.mean(1)
        e, t, f, b, s, q, k, l = mean.T[:8]
        differences = [('E_minus_T', e-t), ('E_minus_F', e-f), ('F_minus_B', f-b),
                       ('T_minus_B', t-b), ('E_minus_Q', e-q), ('F_minus_Q', f-q),
                       ('S_minus_Q', s-q), ('B_minus_Q', b-q), ('K_minus_F', k-f),
                       ('L_minus_Q', l-q), ('interaction', (f-b)-(e-t))]
        for key, diff in differences:
            primary[name+' '+key] = diff
        for lag, rows in [('all', mean), *zip(LAGS, panel.transpose(1, 0, 2), strict=True)]:
            for field, column in zip(FIELDS, rows.T, strict=True):
                desc[f'{name} lag={lag}', field] = column
    return primary, desc


if __name__ == '__main__':
    if len(sys.argv) != 3:
        raise SystemExit('usage: timed_compare.py length_exchange.csv pairs.csv < length_reference.csv')
    references = load_reference(sys.stdin)
    with open(sys.argv[1], newline='') as handle:
        lengths = load_lengths(handle)
    batches = []
    for start in range(0, len(TEST), 128):
        batches.append(trial(TEST[start:start+128], references, lengths))
        if len(batches) % 16 == 0:
            print(start+128, 'seeds', file=sys.stderr, flush=True)
    data = np.concatenate(batches)
    print('maximum mean identity discrepancy', data[..., -1].max(), file=sys.stderr)
    with open(sys.argv[2], 'w', newline='') as out:
        report(sys.stdout, out, TEST, *metrics(data), rng_seed=216, count_repeats=True)
