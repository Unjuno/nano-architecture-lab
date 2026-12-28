"""Experiment 226. Separate the angular and length effects of a projected read."""
import sys

import numpy as np

from energy_read import proposal
from lab import write_with_prediction
from marked_gate import MARK
from route_trace import decisions, select
from routed_memory import orthogonal
from seed_report import report
from single_trace import SingleTrace, prediction_cosine
from term_retention import inputs, LAGS, WINDOWS
from trace_read import dot, propagate, read
from variable_write import RATES, REGIMES, schedule

TEST = range(1086000, 1094192)
SIGMAS = (.03, .30)
FIELDS = ('T', 'P', 'A', 'L', 'B', 'C', 'length_T', 'length_P', 'length_B', 'ordinary')
PARTS = ('T', 'P', 'angle', 'length', 'length_T', 'length_P', 'cos_T', 'cos_P')


def crossing(observed, queries, target):
    """Read T and P, then exchange just the output lengths on the same observation."""
    unit, size, _, missing = proposal(observed[..., None, :, :], queries)
    if missing.any() or not (size > 0.).all():
        raise ArithmeticError('missing projection')
    actual = size[..., None]*unit
    switched = size[..., ::-1, None]*unit
    diff = np.concatenate([actual, switched], -2)-target[..., None, :]
    loss = dot(diff, diff)
    t, p, l, a = np.moveaxis(loss, -1, 0)
    angle = .5*(t-a+l-p)
    length = .5*(t-l+a-p)
    if not (np.abs(t-p-angle-length) <= 1e-12).all():
        raise ArithmeticError('length and angle contributions do not add up')
    component = dot(unit, target[..., None, :])
    parts = np.concatenate([np.stack([t, p, angle, length], -1), size, component], -1)
    return parts, unit, actual, a, l


def score(observed, queries, target, rate, anchor):
    parts, unit, _, a, l = crossing(observed, queries, target)
    t, p, _, _, size_t, size_p = np.moveaxis(parts[..., :6], -1, 0)
    high = rate >= .75
    ordinary = np.linalg.norm(read(observed, anchor), axis=-1)
    chosen = np.where(high[..., None], unit[..., 1, :], unit[..., 0, :])
    delta = ordinary[..., None]*chosen-target
    return np.stack([t, p, np.where(high, a, t), np.where(high, l, t), np.where(high, p, t),
                     dot(delta, delta), size_t, size_p, np.where(high, size_p, size_t), ordinary], -1)


def intervene(old, x, key, value, prior, product, jitter, target):
    """Change only the current write. Both the direction and size of P must agree."""
    outputs, reference = [], None
    for rate in RATES:
        state = .995*old+rate*key[:, :, None]*(value-x)[:, None, :]
        t = propagate(prior, key, .995, rate)+rate*key*product
        parts, _, actual, _, _ = crossing(state+jitter, np.stack([t, orthogonal(t, key)], 1), target)
        if reference is None:
            reference = actual[..., 1, :]
        elif not (np.abs(actual[..., 1, :]-reference) <= 1e-10).all():
            raise ArithmeticError('current rate changed the fully projected read')
        outputs.append(parts)
    return np.stack(outputs, 2)


def replay(keys, values, noise, gates, *, intervene_now):
    n, steps, d = keys.shape
    width = values.shape[-1]
    anchor = np.tile(keys[:, MARK], (2, 1))
    target = values[:, :, MARK].reshape(2*n, width)
    state = np.zeros((2*n, d, width))
    trace = SingleTrace(2*n, d)
    regular, changed = [], []
    for i in range(steps):
        lag = i-MARK
        k = np.tile(keys[:, i], (2, 1))
        v = values[:, :, i].reshape(2*n, width)
        b = np.tile(gates[:, lag-1], 2) if lag > 0 else np.full(2*n, 1. if lag == 0 else .5)
        old = state
        state, x = write_with_prediction(state, k, v, alpha=.995, beta=b[:, None, None])
        proxy = prediction_cosine(v, x)
        if lag == 1:
            select(trace, anchor, decisions(dot(anchor, k), proxy)[1])
        if lag in LAGS and intervene_now:
            prior = trace.direction.copy()
        trace.push(k, alpha=.995, beta=b, mark=lag == 0, corr=proxy)
        if lag not in LAGS:
            continue
        jitter = np.asarray(SIGMAS)[:, None, None, None]*noise[:, :, len(regular)].reshape(2*n, d, width)
        t = trace.direction
        scores = score(state+jitter, np.stack([t, orthogonal(t, k)], 1), target, b, anchor)
        regular.append(scores.reshape(2, 2, n, len(FIELDS)).mean(1))
        if intervene_now:
            extras = intervene(old, x, k, v, prior, trace.product, jitter, target)
            changed.append(extras.reshape(2, 2, n, len(RATES), len(PARTS)).mean(1))
    return np.stack(regular, 2).swapaxes(0, 1), (np.stack(changed, 2).swapaxes(0, 1)
                                               if intervene_now else None)


def trial(seeds):
    data = inputs(seeds)
    panels = []
    for regime in REGIMES:
        scores, extra = replay(*data, schedule(seeds, regime), intervene_now=regime == 'five')
        panels.append(scores)
        if extra is not None:
            control = extra
    return np.stack(panels, 1), control


def metrics(data, control):
    if (data.shape[1:] != (len(REGIMES), 2, len(LAGS), len(FIELDS)) or
            control.shape != (len(data), 2, len(LAGS), len(RATES), len(PARTS))):
        raise ValueError('incomplete projection-energy data')
    primary, desc = {}, {}
    groups = {w: [LAGS.index(t) for t in lags] for w, lags in WINDOWS.items()}

    def store(label, block, fields):
        values = dict(zip(fields, block.T, strict=True))
        for k, v in values.items():
            desc[label, k] = v
        return values

    for i, name in enumerate(REGIMES):
        for j, sigma in enumerate(SIGMAS):
            key = f'{name} sigma={sigma:.2f}'
            block = data[:, i, j]
            for w in ('dense', 'sparse'):
                label = key+' '+w
                y = store(label, block[:, groups[w]].mean(1), FIELDS)
                if name in ('weak', 'full'):
                    primary[label+' T_minus_P'] = y['T']-y['P']
                    primary[label+' C_minus_B'] = y['C']-y['B']
                else:
                    for field in 'CTPAL':
                        primary[f'{label} {field}_minus_B'] = y[field]-y['B']
            for idx, t in enumerate(LAGS):
                store(key+f' lag={t}', block[:, idx], FIELDS)
    for j, sigma in enumerate(SIGMAS):
        for w in ('first', 'middle', 'late'):
            panel = control[:, j][:, groups[w]].mean(1)
            for k, rate in enumerate(RATES):
                label = f'intervene sigma={sigma:.2f} {w} b={rate:.2f}'
                y = store(label, panel[:, k], PARTS)
                primary[label+' T_minus_P'] = y['T']-y['P']
                primary[label+' angle'] = y['angle']
                primary[label+' length'] = y['length']
    return primary, desc


if __name__ == '__main__':
    blocks = []
    for start in range(0, len(TEST), 128):
        blocks.append(trial(TEST[start:start+128]))
        if len(blocks) % 4 == 0:
            print(start+128, 'seeds', file=sys.stderr, flush=True)
    arrays = [np.concatenate(items) for items in zip(*blocks, strict=True)]
    with open(sys.argv[1], 'w', newline='') as out:
        report(sys.stdout, out, TEST, *metrics(*arrays), rng_seed=226, count_repeats=True)
