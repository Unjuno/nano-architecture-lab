"""Experiment 222. Cross the directions and lengths of two adjacent-cosine estimates."""
import sys

import numpy as np

from aligned_cosine import measurements, projected_value
from correlated_power import chain
from empirical_read import system
from energy_read import compact_read, unit_and_norm
from lab import write_with_prediction
from marked_gate import DIM, LAGS, LENGTH, MARK, SIGMA, innovations, schedules
from seed_report import report
from single_trace import SingleTrace
from trace_gates import gate_schedule
from trace_read import dot, read
from value_dimension import draw

TEST = range(1052300, 1060492)
DIMS = (4, 16, 64, 256)
WRITES = (.5, 1.)
READS = ('E', 'Z')
FIELDS = ('R', 'D', 'L', 'K', 'r_length', 'k_length', 'r_component', 'k_component',
          'angle', 'size', 'identity_error')
PAIRS = (('R', 'K'), ('R', 'D'), ('K', 'D'), ('R', 'L'), ('K', 'L'))


def outputs(observed, queries):
    """E and Z share observations. The query axis is R followed by K."""
    if queries.shape[-2] != 2:
        raise ValueError('two query vectors required')
    e = compact_read(observed[..., None, :, :], queries).output
    gram, eta = system(observed)
    matrix = gram+np.where(eta > 0., eta, 1.)[..., None, None]*np.eye(gram.shape[-1])
    coeff = np.linalg.solve(matrix, queries.swapaxes(-1, -2)).swapaxes(-1, -2)
    z = read(observed[..., None, :, :], coeff)
    z /= np.maximum(1., np.linalg.norm(z, axis=-1, keepdims=True))
    return np.stack([e, z], -3)


def decompose(pair, truth):
    """Cross actual output coordinates first, then check the scalar identities."""
    unit, lengths = unit_and_norm(pair)
    if not (lengths > 0.).all():
        raise ArithmeticError('a zero output cannot donate a direction')
    r, k = np.moveaxis(lengths, -1, 0)
    p, q = np.moveaxis(dot(unit, truth[..., None, :]), -1, 0)
    candidates = np.stack([pair[..., 0, :], r[..., None]*unit[..., 1, :],
                           k[..., None]*unit[..., 0, :], pair[..., 1, :]], -2)
    error = candidates-truth[..., None, :]
    first, turn, length, last = np.moveaxis(dot(error, error), -1, 0)
    angle = (r+k)*(q-p)
    size = (r-k)*(r+k-p-q)
    gap = np.maximum(np.abs(angle-(first-turn+length-last)/2.),
                     np.abs(size-(first-length+turn-last)/2.))
    if not (gap <= 1.e-12).all():
        raise ArithmeticError('output exchange disagrees with the angle-length identity')
    return np.stack([first, turn, length, last, r, k, p, q, angle, size, gap], -1)


def replay(keys, values, noise, writing):
    n, steps, d = keys.shape
    width = values.shape[-1]
    state = np.zeros((2*n, d, width))
    prev = np.zeros((2*n, d))
    traces = [SingleTrace(2*n, d) for _ in range(2)]
    alpha, beta = gate_schedule(.995, writing)
    truth = values[:, :, MARK].reshape(2*n, width)
    scores = []
    for t in range(steps):
        k = np.tile(keys[:, t], (2, 1))
        value = values[:, :, t].reshape(2*n, width)
        state, x = write_with_prediction(state, k, value, alpha=alpha[t], beta=beta[t])
        raw, _, factor, _ = measurements(value, x, k, prev, alpha[t])
        prev = projected_value(state, value)
        for tracker, proxy in zip(traces, (raw, factor*raw), strict=True):
            tracker.push(k, corr=proxy.clip(-1., 1.), alpha=alpha[t], beta=beta[t], mark=t == MARK)
        if t-MARK in LAGS:
            y = state+SIGMA*noise[:, :, len(scores)].reshape(2*n, d, width)
            pair = outputs(y, np.stack([tracker.direction for tracker in traces], 1))
            row = decompose(pair, truth[:, None])
            scores.append(row.reshape(2, n, 2, -1).mean(0))
    return np.stack(scores, 2)


def trial(seeds, dims=DIMS):
    key, corr, _, _ = schedules()
    keys = chain(innovations(seeds, 0, (LENGTH, DIM)), np.broadcast_to(key[1:], (len(seeds), LENGTH-1)))
    panels = []
    for width in dims:
        draws = [draw(seeds, corr, width, stream) for stream in (1, 2)]
        values, noise = [np.stack(pair) for pair in zip(*draws, strict=True)]
        del draws
        panels.append(np.stack([replay(keys, values, noise, b) for b in WRITES], 1))
    return np.stack(panels, 2)


def metrics(data):
    if data.shape[1:] != (len(WRITES), len(DIMS), len(READS), len(LAGS), len(FIELDS)):
        raise ValueError('incomplete alignment comparison')
    primary, desc = {}, {}
    for i, b in enumerate(WRITES):
        for j, width in enumerate(DIMS):
            name = f'beta={b:.1f} p={width}'
            for h, method in enumerate(READS):
                label = name+' '+method
                panel = data[:, i, j, h]
                mean = panel.mean(1)
                fields = dict(zip(FIELDS, mean.T, strict=True))
                for l, r in PAIRS:
                    primary[f'{label} {l}_minus_{r}'] = fields[l]-fields[r]
                for key in ('angle', 'size'):
                    primary[label+' '+key] = fields[key]
                for lag, rows in [('all', mean), *zip(LAGS, panel.transpose(1, 0, 2), strict=True)]:
                    for key, x in zip(FIELDS, rows.T, strict=True):
                        desc[f'{label} lag={lag}', key] = x
            for metric in ('R_minus_K', 'angle', 'size'):
                primary[name+' Z_minus_E '+metric] = (primary[name+' Z '+metric]
                                                      -primary[name+' E '+metric])
    return primary, desc


if __name__ == '__main__':
    if len(sys.argv) != 2:
        raise SystemExit('usage: alignment_parts.py pairs.csv')
    batches = []
    for i in range(0, len(TEST), 32):
        batches.append(trial(TEST[i:i+32]))
        if len(batches) % 16 == 0:
            print(i+32, 'seeds', file=sys.stderr, flush=True)
    with open(sys.argv[1], 'w', newline='') as out:
        report(sys.stdout, out, TEST, *metrics(np.concatenate(batches)),
               rng_seed=222, count_repeats=True)
