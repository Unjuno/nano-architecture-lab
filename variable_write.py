"""Experiment 224. Project a read using the current write gate, without changing memory."""
import sys

import numpy as np

from lab import write_with_prediction
from marked_gate import DIM, MARK, SIGMA
from route_trace import decisions, select
from routed_memory import orthogonal
from seed_report import report
from single_trace import SingleTrace, prediction_cosine
from term_retention import inputs, LAGS, WINDOWS
from trace_read import dot, propagate, read

TEST = range(1069200, 1077392)
REGIMES = ('binary', 'five', 'alternate', 'weak', 'full')
METHODS = ('F', 'H', 'T', 'O', 'P', 'C', 'A', 'L', 'X', 'D', 'J')
RATES = (.5, .75, .90, .99, 1.)
STRONG = .75


def schedule(seeds, name, *, other=False):
    """Rates at the 128 post-mark writes. The control has an independent path."""
    if name in ('weak', 'full'):
        return np.full((len(seeds), 128), .5 if name == 'weak' else 1.)
    stream = REGIMES.index(name)+3*int(other)
    levels = RATES if name == 'five' else (.5, 1.)
    draws = np.stack([np.random.default_rng([s, 224, stream]).integers(
        len(levels), size=1 if name == 'alternate' else 128) for s in seeds])
    if name == 'alternate':
        draws = (draws+np.arange(128)) % 2
    return np.asarray(levels)[draws]


def errors(observed, anchor, target, *queries):
    """Use the same ordinary length for all directions on each path."""
    norm = np.linalg.norm(read(observed, anchor), axis=-1)
    proposal = np.stack(queries, 1) @ observed
    sizes = np.linalg.norm(proposal, axis=2)
    if not (sizes > 0.).all():
        raise ArithmeticError('zero direction')
    delta = proposal*(norm[:, None]/sizes)[..., None]-target[:, None]
    return dot(delta, delta)


def choices(anchor, target, state, noise, key, beta, independent, previous, first, queries):
    f, h, t, o, feedback = queries
    p = orthogonal(t, key)
    loss = errors(state+noise, anchor, target, f, h, t, o, p, feedback)
    f, h, t, o, p, d = loss.T
    c = np.where(beta >= STRONG, p, t)
    a = c if first else t
    lagged = c if first else np.where(previous >= STRONG, p, t)
    swap = c if first else np.where(independent >= STRONG, p, t)
    j = np.where(beta == 1., f, t) if first else t
    return np.column_stack([f, h, t, o, p, c, a, lagged, swap, d, j])


def interventions(anchor, target, old, noise, key, value, prior, product):
    """Change only the current rate, restoring the realized path for the next write."""
    p = .995*orthogonal(prior, key)
    invariant = read(.995*old+noise, p)
    scores = []
    for rate in RATES:
        y = write_with_prediction(old, key, value, alpha=.995, beta=rate)[0]+noise
        o = propagate(prior, key, .995, rate)
        t = o+rate*product[:, None]*key
        actual = orthogonal(t, key)
        if not ((np.abs(actual-p) < 1e-12).all()
                and (np.abs(read(y, actual)-invariant) < 1e-12).all()):
            raise ArithmeticError('write leaked into the projected read')
        scores.append(errors(y, anchor, target, t, o, actual))
    return np.stack(scores, 1)


def replay(keys, values, noise, gates, independent, *, intervene=False):
    n, steps, d = keys.shape
    width = values.shape[-1]
    state = np.zeros((2*n, d, width))
    trace = SingleTrace(2*n, d)
    anchor = np.tile(keys[:, MARK], (2, 1))
    target = values[:, :, MARK].reshape(2*n, width)
    measured, controls = [], []
    previous = None
    for step in range(steps):
        lag = step-MARK
        k = np.tile(keys[:, step], (2, 1))
        v = values[:, :, step].reshape(2*n, width)
        rate = np.tile(gates[:, lag-1], 2) if lag > 0 else np.full(2*n, 1. if lag == 0 else .5)
        b = rate[:, None]
        old = state
        state, x = write_with_prediction(old, k, v, alpha=.995, beta=b[..., None])
        proxy = prediction_cosine(v, x)
        if lag <= 0:
            trace.push(k, corr=proxy, alpha=.995, beta=rate, mark=lag == 0)
            continue
        if lag == 1:
            select(trace, anchor, decisions(dot(anchor, k), proxy)[1])
            product = trace.product[:, 0]
            f = anchor
            h = t = feedback = trace.direction
        product = product*proxy
        incoming = (rate*product)[:, None]*k
        prior = t
        f = propagate(f, k, .995, b)
        h = propagate(h, k, .995, b)
        o = propagate(prior, k, .995, b)
        t = o+incoming
        feedback = propagate(feedback, k, .995, b)+incoming
        feedback = np.where(b >= STRONG, orthogonal(feedback, k), feedback)
        if lag in LAGS:
            jitter = SIGMA*noise[:, :, len(measured)].reshape(2*n, d, width)
            scores = choices(anchor, target, state, jitter, k, rate,
                             np.tile(independent[:, lag-1], 2), previous, lag == 1,
                             (f, h, t, o, feedback))
            measured.append(scores.reshape(2, n, len(METHODS)).mean(0))
            if intervene:
                panel = interventions(anchor, target, old, jitter, k, v, prior, product)
                controls.append(panel.reshape(2, n, len(RATES), 3).mean(0))
        previous = rate
    return np.stack(measured, 1), np.stack(controls, 1) if intervene else None


def trial(seeds):
    draws = inputs(seeds)
    panels = []
    for name in REGIMES:
        y, extras = replay(*draws, schedule(seeds, name), schedule(seeds, name, other=True),
                           intervene=name == 'five')
        panels.append(y)
        if name == 'five':
            controls = extras
    return np.stack(panels, 1), controls


def metrics(data, controls):
    if (data.shape[1:] != (len(REGIMES), len(LAGS), len(METHODS))
            or controls.shape != (len(data), len(LAGS), len(RATES), 3)):
        raise ValueError('missing gate or intervention data')
    primary, desc = {}, {}
    groups = {k: [LAGS.index(t) for t in lags] for k, lags in WINDOWS.items()}
    for i, name in enumerate(REGIMES):
        panel = data[:, i]
        windows = {k: panel[:, inds].mean(1) for k, inds in groups.items() if k != 'first'}
        windows.update({f'lag={t}': panel[:, j] for j, t in enumerate(LAGS)})
        for window, rows in windows.items():
            label = name+' '+window
            scores = dict(zip(METHODS, rows.T, strict=True))
            for field, column in scores.items():
                desc[label, field] = column
            if window.startswith('lag='):
                continue
            if name in ('weak', 'full'):
                if window in ('dense', 'sparse'):
                    primary[label+' P_minus_T'] = scores['P']-scores['T']
                    if name == 'full':
                        primary[label+' D_minus_C'] = scores['D']-scores['C']
                continue
            methods = 'TPALXDJH' if window in ('dense', 'sparse') else 'TPDL'
            for other in methods:
                primary[f'{label} {other}_minus_C'] = scores[other]-scores['C']
    for window in ('first', 'middle', 'late'):
        panel = controls[:, groups[window]].mean(1)
        for j, rate in enumerate(RATES):
            label = f'intervene {window} b={rate:.2f}'
            t, o, p = panel[:, j].T
            primary[label+' T_minus_P'] = t-p
            if rate != 1.:
                primary[label+' O_minus_P'] = o-p
            for method, column in zip('TOP', (t, o, p), strict=True):
                desc[label, method] = column
    return primary, desc


if __name__ == '__main__':
    batches = []
    for start in range(0, len(TEST), 128):
        batches.append(trial(TEST[start:start+128]))
        if len(batches) % 4 == 0:
            print(start+128, 'seeds', file=sys.stderr, flush=True)
    arrays = [np.concatenate(parts) for parts in zip(*batches, strict=True)]
    maximum = np.max(np.abs(arrays[1][..., -1, 1]-arrays[1][..., -1, 2]))
    if not maximum <= 1.e-10:
        raise ArithmeticError('projected and omitted readouts disagree at beta=1')
    print('maximum full-write loss discrepancy', maximum, file=sys.stderr)
    with open(sys.argv[1], 'w', newline='') as out:
        report(sys.stdout, out, TEST, *metrics(*arrays), rng_seed=224, count_repeats=True)
