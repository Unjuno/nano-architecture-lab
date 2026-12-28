"""Experiment 229. Couple gates to current values while preserving the coin-flip law."""
import sys

import numpy as np

from energy_read import compact_read
from lab import write_with_prediction
from marked_gate import MARK
from route_trace import decisions, select
from routed_memory import orthogonal
from seed_report import report
from single_trace import SingleTrace, prediction_cosine
from term_retention import inputs, LAGS, WINDOWS
from trace_read import dot, propagate, read

TEST = range(1106900, 1115092)
HIGH = (.75, 1.)
LEVELS = (.03, .30)
LAWS = ('below', 'above', 'coin')
FIELDS = ('B', 'T', 'P', 'C', 'weak', 'mid', 'switch', 'strong')
PARTS = ('below_minus_above', 'current', 'past', 'below_minus_coin', 'above_minus_coin')
GATE_STATS = ('fraction', 'repeat')


def signs(previous, value, prediction, coin):
    """The innovation is symmetric around zero conditionally on the entire past."""
    perpendicular = prediction-dot(previous, prediction)[:, None]*previous
    score = dot(perpendicular, value)
    return np.where(score == 0., coin, score < 0.)


def coins(seeds):
    return np.stack([np.random.default_rng([s, 229, draw]).integers(0, 2, 128)
                     for draw in (1, 2) for s in seeds]).astype(bool)


def losses(y, q, target):
    result = compact_read(y, q)
    if result.absent.any():
        raise ArithmeticError('missing output')
    error = result.output-target
    return dot(error, error), result


def observe(old, state, anchor, trace, previous, k, v, forecast, noise, target, below, strong):
    levels = np.array(LEVELS)[:, None, None, None]
    jitter = levels*noise
    y = state+jitter
    loss_t, rt = losses(y, trace.direction, target)
    loss_p, rp = losses(y, orthogonal(trace.direction, k), target)
    b = np.where(strong, loss_p, loss_t)
    w = propagate(previous, k, .995, .5)+.5*trace.product*k
    weak_state = .995*old+.5*k[..., None]*(v-forecast)[:, None]
    weak, _ = losses(weak_state+jitter, w, target)
    # Both possible strong rates give the same projected output at this history.
    control = compact_read(.995*old+jitter, .995*orthogonal(previous, k))
    if not (abs(control.output-rp.output) < 1.e-10).all():
        raise ArithmeticError('projection is sensitive to the current write')
    t = np.where(strong[..., None], rp.output, rt.output)
    length = np.where(strong, rp.length, rt.length)
    raw = np.linalg.norm(read(y, anchor), axis=-1)
    err = t*(raw/length)[..., None]-target
    c = dot(err, err)
    mid = .5*(loss_p+weak)
    switch = np.where(below, loss_p-weak, weak-loss_p)
    if not (abs(b-np.where(strong, loss_p, weak)) <= 1.e-12).all():
        raise ArithmeticError('counterfactual and factual reads disagree')
    return np.stack([b, loss_t, loss_p, c, weak, mid, switch,
                     np.broadcast_to(strong, b.shape)], axis=-1)


def path(keys, values, noise, coin, high, law):
    n, steps, d = keys.shape
    p = values.shape[-1]
    state = np.zeros((2*n, d, p))
    trace = SingleTrace(2*n, d)
    anchor = np.tile(keys[:, MARK], (2, 1))
    target = values[:, :, MARK].reshape(2*n, p)
    panels, flags = [], []
    for i in range(steps):
        k = np.tile(keys[:, i], (2, 1))
        v = values[:, :, i].reshape(2*n, p)
        lag = i-MARK
        if lag > 0:
            bit = coin[:, lag-1]
            below = signs(prev, v, read(.995*state, k), bit)
            strong = {'below': below, 'above': ~below, 'coin': bit}[law]
            flags.append(strong)
            gate = np.where(strong, high, .5)
        else:
            gate = np.full(2*n, .5 if lag else 1.)
        old = state
        state, x = write_with_prediction(old, k, v, alpha=.995, beta=gate[:, None, None])
        proxy = prediction_cosine(v, x)
        if lag == 1:
            select(trace, anchor, decisions(dot(k, anchor), proxy)[1])
        if lag in LAGS:
            prior = trace.direction.copy()
        trace.push(k, alpha=.995, beta=gate, corr=proxy, mark=not lag)
        prev = v
        if lag in LAGS:
            eps = noise[:, :, len(panels)].reshape(2*n, d, p)
            result = observe(old, state, anchor, trace, prior, k, v, x, eps, target, below, strong)
            panels.append(result.reshape(2, 2, n, -1).mean(1))
    flags = np.stack(flags, axis=1)
    stats = np.column_stack([flags.mean(1), (flags[:, 1:] == flags[:, :-1]).mean(1)])
    return np.stack(panels, 2).swapaxes(0, 1), stats.reshape(2, n, -1).mean(0)


def trial(seeds):
    data = inputs(seeds)
    coin = coins(seeds)
    results = []
    for high in HIGH:
        laws = [path(*data, coin, high, name) for name in LAWS]
        results.append(tuple(np.stack(arr, axis=1) for arr in zip(*laws, strict=True)))
    panel, stats = (np.stack(arr, axis=1) for arr in zip(*results, strict=True))
    if not (abs(panel[:, 0, :, :, 0, 0]-panel[:, 1, :, :, 0, 0]) < 1.e-10).all():
        raise ArithmeticError('strong rate affected first read')
    return panel, stats


def decompose(averages):
    below, above, coin = averages.transpose(1, 2, 0)
    total = below[0]-above[0]
    current = .5*(below[6]+above[6])
    past = below[5]-above[5]
    if not (abs(total-current-past) < 1.e-12).all():
        raise ArithmeticError('current and historical effects fail to add up')
    return total, current, past, below[0]-coin[0], above[0]-coin[0]


def metrics(data, stats):
    if data.shape[1:] != (2, 3, 2, 10, len(FIELDS)) or stats.shape != (len(data), 2, 3, 2):
        raise ValueError('incomplete panel')
    primary, desc = {}, {}
    for i, high in enumerate(HIGH):
        prefix = f'high={high:.2f}'
        for j, law in enumerate(LAWS):
            for k, key in enumerate(GATE_STATS):
                label = prefix+' '+law
                desc[label, key] = stats[:, i, j, k]
                if not (i and law == 'coin'):
                    primary[label+' '+key+'_minus_half'] = stats[:, i, j, k]-.5
        for k, sigma in enumerate(LEVELS):
            label = prefix+f' sigma={sigma:.2f}'
            block = data[:, i, :, k]
            for window, times in WINDOWS.items():
                panel = np.take(block, [LAGS.index(t) for t in times], axis=2).mean(2)
                tag = label+' '+window
                dense = window in ('dense', 'sparse')
                for j, law in enumerate(LAWS):
                    fields = dict(zip(FIELDS, panel[:, j].T, strict=True))
                    for key, val in fields.items():
                        desc[tag+' '+law, key] = val
                    if dense:
                        for m in 'TPC':
                            primary[f'{tag} {law} {m}_minus_B'] = fields[m]-fields['B']
                for j, val in enumerate(decompose(panel)):
                    desc[tag, PARTS[j]] = val
                    if window == 'first':
                        if i == j == 0:
                            primary[f'sigma={sigma:.2f} first below_minus_above'] = val
                    elif dense or j < 3:
                        primary[tag+' '+PARTS[j]] = val
                if i and dense:
                    other = np.take(data[:, 0, :, k], [LAGS.index(t) for t in times], axis=2).mean(2)
                    for j, law in enumerate(LAWS):
                        key = f'sigma={sigma:.2f} {window} {law} full_minus_partial'
                        primary[key] = panel[:, j, 0]-other[:, j, 0]
    return primary, desc


if __name__ == '__main__':
    batches = []
    for i in range(0, len(TEST), 128):
        batches.append(trial(TEST[i:i+128]))
        if len(batches) % 4 == 0:
            print(i+128, 'seeds', file=sys.stderr, flush=True)
    arrays = [np.concatenate(arr) for arr in zip(*batches, strict=True)]
    with open(sys.argv[1], 'w', newline='') as out:
        report(sys.stdout, out, TEST, *metrics(*arrays), rng_seed=229, count_repeats=True)
