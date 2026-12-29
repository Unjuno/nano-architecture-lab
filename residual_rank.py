"""Experiment 240. Truncate conditional state moments without changing either cross moment."""
import sys

import numpy as np

from conditional_mark import ConditionalMark
from conditional_sketch import MomentSketch
from correlated_power import chain
from empirical_read import bound, empirical_read
from lab import write_with_prediction
from marked_gate import DIM, LAGS, LENGTH, MARK, innovations, schedules
from marked_read import MarkedMoments
from seed_report import report
from trace_gates import gate_schedule
from trace_read import dot, read
from value_dimension import draw

TEST = range(1169700, 1173796)
WIDTHS = (16, 256)
RATES = (.5, 1.)
SIGMAS = (.03, .30)
RANKS = (0, 2, 4, 8)
LOADS = dict(T='none', A='trace', U='upper')
METHODS = ('O', 'X', *(f'{m}{r}' for r in RANKS for m in LOADS))
CHECKS = ('lost', 'trace_limit', 'peak', 'peak_limit')
FIELDS = (tuple('risk_'+m for m in METHODS)+tuple('loss_'+m for m in (*METHODS, 'Z'))+
          tuple(f'{name}{r}' for r in RANKS for name in CHECKS))


def bounds(full, sketches):
    m = full.moments.gram
    details = []
    for item in sketches:
        if (np.max(abs(item.cross-full.cross)) > 1.e-10
                or np.max(abs(item.current()-full.moments.recent)) > 1.e-10):
            raise ArithmeticError('lost a protected cross moment')
        f = item.columns()
        residual = m-f @ f.swapaxes(-2, -1)
        roots = np.linalg.eigvalsh(residual)
        peak, mass = roots[:, -1], roots.sum(-1)
        if (roots.min() < -1.e-9 or (peak-item.ceiling).max() > 1.e-9
                or (mass-item.mass).max() > 1.e-9):
            raise ArithmeticError('residual outside the running bounds')
        details.extend([mass, item.mass, peak, item.ceiling])
    return np.column_stack(details)


def score(prior, full, sketches, details, state, noise, target, sigma):
    query = [prior.plan(sigma).direction, full.coefficient(sigma)]
    for item in sketches:
        query.extend(item.coefficient(sigma, load=mode) for mode in LOADS.values())
    x = np.stack(query, 1)
    err = x-x[:, 1:2]
    v = full.moments.gram+sigma**2*np.eye(x.shape[-1])
    excess = dot(err @ v, err)
    risk = 1.-dot(full.cross, query[1])[:, None]+excess
    if np.min(risk) < -1.e-9:
        raise ArithmeticError('negative risk')
    for i, item in enumerate(sketches):
        t, upper = 2+3*i, 4+3*i
        limit = item.ceiling*dot(query[t], query[t])
        if ((excess[:, t]-limit).max() > 1.e-8 or
                (risk[:, upper]-1.+dot(full.cross, query[upper])).max() > 1.e-8):
            raise ArithmeticError('conditional error bound exceeded')
    observed = state+sigma*noise
    raw = bound(read(observed[:, None], x)).output
    empirical = empirical_read(observed, full.cross).output
    delta = np.concatenate([raw, empirical[:, None]], 1)-target[:, None]
    return np.column_stack([risk, dot(delta, delta), details])


def path(keys, values, noise, corr, rate):
    n, steps, d = keys.shape
    a, b = gate_schedule(.995, rate)
    state = np.zeros((2*n, d, values.shape[-1]))
    prior = MarkedMoments(2*n, d)
    records = []
    for t in range(steps):
        k = np.tile(keys[:, t], (2, 1))
        v = values[:, :, t].reshape(2*n, values.shape[-1])
        prior.push(k, corr=corr[t], alpha=a[t], beta=b[t], mark=t == MARK)
        if t > MARK:
            full = full.advance(k, alpha=a[t], beta=b[t], corr=corr[t])
            sketches = [s.advance(k, alpha=a[t], beta=b[t], corr=corr[t]) for s in sketches]
        state = write_with_prediction(state, k, v, alpha=a[t], beta=b[t])[0]
        if t == MARK:
            target = v
            full = ConditionalMark.mark(state, v)
            sketches = [MomentSketch.mark(state, v, r) for r in RANKS]
        if t-MARK in LAGS:
            eps = noise[:, :, len(records)].reshape(state.shape)
            details = bounds(full, sketches)
            data = np.stack([score(prior, full, sketches, details, state, eps, target, s)
                             for s in SIGMAS], 1)
            records.append(np.mean(np.split(data, 2), 0))
    return np.stack(records, 2)


def trial(seeds, widths=WIDTHS):
    a, corr, _, _ = schedules()
    k = chain(innovations(seeds, 0, (LENGTH, DIM)), np.broadcast_to(a[1:], (len(seeds), LENGTH-1)))
    grid = []
    for p in widths:
        v, noise = [np.stack(w) for w in zip(*(draw(seeds, corr, p, i) for i in (1, 2)), strict=True)]
        grid.append(np.stack([path(k, v, noise, corr, b) for b in RATES], 1))
    return np.stack(grid, 1)


PAIRS = {
    'risk': ('T0-A0', 'T4-A4', 'T8-A8', 'U4-A4', 'U8-A8', 'T4-T8', 'A4-A8', 'A8-X', 'O-A8'),
    'loss': ('T0-A0', 'T2-A2', 'T4-A4', 'T8-A8', 'U4-A4', 'U8-A8', 'T4-T8',
             'A0-A2', 'A2-A4', 'A4-A8', 'A8-X', 'O-A4', 'O-A8', 'Z-A4', 'Z-A8', 'O-X'),
}


def metrics(data):
    if data.shape[1:] != (len(WIDTHS), len(RATES), len(SIGMAS), len(LAGS), len(FIELDS)):
        raise ValueError('incomplete residual-rank panel')
    primary, desc = {}, {}
    for i, p in enumerate(WIDTHS):
        for j, b in enumerate(RATES):
            tag = f'p={p} beta={b:.1f}'
            panel = data[:, i, j]
            for h, sigma in enumerate(SIGMAS):
                label = tag+f' sigma={sigma:.2f}'
                scores = panel[:, h]
                avg = dict(zip(FIELDS, scores.mean(1).T, strict=True))
                for channel, pairs in PAIRS.items():
                    for pair in pairs:
                        left, right = pair.split('-')
                        primary[f'{label} {channel}_{left}_minus_{right}'] = (
                            avg[channel+'_'+left]-avg[channel+'_'+right])
                primary[label+' loss_keep80'] = (avg['loss_O']-avg['loss_A8']
                                                 -.8*(avg['loss_O']-avg['loss_X']))
                for lag, level in [('all', scores.mean(1)), *zip(LAGS, scores.transpose(1, 0, 2))]:
                    for field, entry in zip(FIELDS, level.T, strict=True):
                        if field.startswith(('loss_', 'risk_')):
                            desc[label+f' lag={lag}', field] = entry
                        elif h == 0:
                            desc[tag+f' lag={lag}', field] = entry
            primary[tag+' lost4_minus_lost8'] = (
                desc[tag+' lag=all', 'lost4']-desc[tag+' lag=all', 'lost8'])
    return primary, desc


if __name__ == '__main__':
    batches = []
    for i in range(0, len(TEST), 32):
        batches.append(trial(TEST[i:i+32]))
        if len(batches) % 8 == 0:
            print(i+32, 'seeds', file=sys.stderr, flush=True)
    with open(sys.argv[1], 'w', newline='') as out:
        report(sys.stdout, out, TEST, *metrics(np.concatenate(batches)), rng_seed=240, count_repeats=True)
