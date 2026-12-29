"""Experiment 235. Change the correlation proxy before or after the mark, or measure S_m v_m."""
import sys

import numpy as np

from alignment_gain import output_score
from correlated_power import chain
from lab import write_with_prediction
from marked_gate import DIM, LAGS, LENGTH, MARK, SIGMA, innovations, schedules
from marked_product import initialize
from previous_probe import estimate, probes
from seed_report import report
from trace_gates import gate_schedule
from trace_read import dot, propagate
from value_dimension import draw

TEST = range(1148700, 1152796)
WIDTHS = (4, 16, 64, 256)
RATES = (.5, 1.)
METHODS = ('LL', 'LG', 'GL', 'GG', 'XL', 'XG', 'HH', 'XH')
FIELDS = (*(f'{m}_{name}' for m in 'EZD' for name in METHODS), 'predicted')
BASIC = ('LL-GG', 'LL-XL', 'GG-XG', 'HH-XH')
PARTIAL = ('LL-GL', 'LG-GG', 'LL-LG', 'GL-GG', 'XL-XG', 'XG-XH')


def score(state, noisy, target, q):
    """D compares to the actual clean product, which is never passed to a read."""
    output = output_score(noisy, q, target)
    tracker = initialize(state, target)
    gap = q-tracker[..., None, :]
    delta = q[..., -2, :]-q[..., -1, :]
    auxiliary = np.concatenate([dot(gap, gap), dot(delta, delta)[..., None]], -1)
    return np.concatenate([output[:, :2*len(METHODS)], auxiliary.mean(0)], -1)


def transport(q, k, alpha, beta):
    return alpha*(q-beta*k*dot(q, k)[..., None])


def path(keys, values, noise, r, rate):
    n, steps, d = keys.shape
    p = values.shape[-1]
    a, b = gate_schedule(.995, rate)
    state = np.zeros((2*n, d, p))
    before = np.zeros((2*n, 3, d))
    rows = []
    for t in range(steps):
        k = np.tile(keys[:, t], (2, 1))
        v = values[:, :, t].reshape(2*n, p)
        if t:
            inputs = np.stack([estimate(state, left.code, v), estimate(state, right.code, v),
                               np.full(len(k), r[t])], 1)
        else:
            inputs = np.zeros((2*n, 3))
        state, _ = write_with_prediction(state, k, v, alpha=a[t], beta=b[t])
        if t <= MARK:
            before = inputs[..., None]*transport(before, k[:, None], a[t], b[t])+b[t]*k[:, None]
            if t == MARK:
                target = v
                measured = initialize(state, v)
                pre = np.concatenate([before, measured[:, None]], axis=1)
                q = pre[:, [0, 0, 1, 1, 3, 3, 2, 3]]
                product = np.ones((2*n, 3))
                propagated = measured-before[:, 2]
        else:
            product *= inputs
            post = product[:, [0, 1, 0, 1, 0, 1, 2, 2]]
            q = transport(q, k[:, None], a[t], b[t])+b[t]*post[..., None]*k[:, None]
            propagated = propagate(propagated, k, a[t], b[t])
            if not (abs(q[:, -1]-q[:, -2]-propagated) < 1.e-11).all():
                raise ArithmeticError('the pre-mark difference does not propagate as predicted')
            if rate == 1.:
                if not (abs(inputs[:, :2]-inputs[:, 2:]) < 1.e-10).all():
                    raise ArithmeticError('full write lost the exact correlation')
                if not (abs(q[:, [0, 2, 4, 5]]-q[:, [1, 3, 5, 7]]) < 1.e-10).all():
                    raise ArithmeticError('unequal post-mark products after full writes')
            if t-MARK in LAGS:
                clean = state.reshape(2, n, d, p)
                y = clean+SIGMA*noise[:, :, len(rows)]
                rows.append(score(clean, y, target.reshape(2, n, p),
                                  q.reshape(2, n, len(METHODS), d)))
        if t+1 < steps:
            left, right = probes(state, k, v)
    return np.stack(rows, 1)


def trial(seeds, widths=WIDTHS):
    a, r, _, _ = schedules()
    k = chain(innovations(seeds, 0, (LENGTH, DIM)), np.broadcast_to(a[1:], (len(seeds), LENGTH-1)))
    output = []
    for p in widths:
        values, noise = [np.stack(w) for w in zip(*(draw(seeds, r, p, i) for i in (1, 2)), strict=True)]
        output.append(np.stack([path(k, values, noise, r, b) for b in RATES], 1))
    return np.stack(output, 2)


def metrics(data):
    if data.shape[1:] != (len(RATES), len(WIDTHS), len(LAGS), len(FIELDS)):
        raise ValueError('incomplete phase panel')
    primary, desc = {}, {}
    for i, b in enumerate(RATES):
        for j, p in enumerate(WIDTHS):
            label = f'beta={b:.1f} p={p}'
            panel = data[:, i, j]
            avg = dict(zip(FIELDS, panel.mean(1).T, strict=True))
            for mode in 'EZD':
                pairs = BASIC if mode != 'D' else BASIC[1:]
                if mode != 'D' and b == .5:
                    pairs += PARTIAL
                for pair in pairs:
                    left, right = pair.split('-')
                    primary[f'{label} {mode}_{left}_minus_{right}'] = (
                        avg[f'{mode}_{left}']-avg[f'{mode}_{right}'])
                if mode != 'D' and b == .5:
                    primary[f'{label} {mode}_interaction'] = (
                        avg[mode+'_LL']-avg[mode+'_GL']-avg[mode+'_LG']+avg[mode+'_GG'])
            primary[label+' calibration'] = avg['D_HH']-avg['D_XH']-avg['predicted']
            for field, entry in avg.items():
                desc[label+' lag=all', field] = entry
            for lag, level in zip(LAGS, panel.transpose(1, 0, 2), strict=True):
                for field, entry in zip(FIELDS, level.T, strict=True):
                    desc[label+f' lag={lag}', field] = entry
    return primary, desc


if __name__ == '__main__':
    blocks = []
    for i in range(0, len(TEST), 32):
        blocks.append(trial(TEST[i:i+32]))
        if len(blocks) % 8 == 0:
            print(i+32, 'seeds', file=sys.stderr, flush=True)
    with open(sys.argv[1], 'w', newline='') as out:
        report(sys.stdout, out, TEST, *metrics(np.concatenate(blocks)), rng_seed=235, count_repeats=True)
