"""Experiment 221. Substitute the exact adjacent cosine after one marked full write."""
import sys

import numpy as np

from energy_read import unit_and_norm
from lab import write_with_prediction
from marked_gate import DIM, MARK
from route_trace import decisions, sample
from seed_report import report
from single_trace import SingleTrace, prediction_cosine
from trace_read import dot, propagate, read

TEST = range(1035600, 1051984)
RATES = (.5, .75, .90, .99, 1.)
NOISE = (0., .03)
METHODS = ('F', 'H', 'T', 'X', 'P', 'blank_H', 'blank_X')
FIELDS = (*METHODS, *(f'unit_{k}' for k in METHODS), 'selected', 'proxy_error')


def projected(query, incoming, alpha):
    """Ignore the latest key in the read, regardless of its write rate."""
    return propagate(query, incoming, alpha, 1.)


def immediate(state, marked_key, trace, key, value):
    """At beta_mark=1 the previous value is recoverable from the pre-update state."""
    prev = read(state, marked_key)
    exact = dot(prev, value)
    predicted = read(state, key)
    proxy = prediction_cosine(value, predicted)
    _, active = decisions(dot(marked_key, key), proxy)
    prior = np.where(active[:, None], trace, marked_key)
    return prior, active, proxy, exact


def loss(observed, anchor, directions, target):
    size = np.linalg.norm(read(observed, anchor), axis=-1)
    proposals = read(observed[:, None], np.stack(directions, 1))
    unit, lengths = unit_and_norm(proposals)
    if not (lengths > 0.).all():
        raise ArithmeticError('zero read direction')
    error = size[:, None, None]*unit-target[:, None]
    difference = unit-target[:, None]
    return dot(error, error), dot(difference, difference)


def trial(seeds):
    n = len(seeds)
    keys, values, noise = sample(seeds)
    state = np.zeros((2*n, DIM, DIM))
    tracker = SingleTrace(2*n, DIM)
    for j in range(MARK+1):
        k = np.tile(keys[:, j], (2, 1))
        v = values[:, :, j].reshape(2*n, DIM)
        beta = 1. if j == MARK else .5
        state, x = write_with_prediction(state, k, v, alpha=.995, beta=beta)
        tracker.push(k, corr=prediction_cosine(v, x), alpha=.995, beta=beta, mark=j == MARK)
    anchor, target = k, v
    single = anchor[:, :, None]*target[:, None, :]
    key = np.tile(keys[:, MARK+1], (2, 1))
    value = values[:, :, MARK+1].reshape(2*n, DIM)
    jitter = noise[:, :, 0].reshape(2*n, DIM, DIM)
    prior, active, proxy, exact = immediate(state, anchor, tracker.direction, key, value)
    if not (np.abs(exact-dot(target, value)) <= 1.e-12).all():
        raise ArithmeticError('last full write did not reproduce the exact adjacent cosine')
    p = projected(prior, key, .995)
    invariant = .995*read(state, p)
    rows = []
    for beta in RATES:
        current, _ = write_with_prediction(state, key, value, alpha=.995, beta=beta)
        blank, _ = write_with_prediction(single, key, value, alpha=.995, beta=beta)
        if not (np.abs(read(current, p)-invariant) <= 1.e-12).all():
            raise ArithmeticError('the orthogonal read depends on the latest write')
        f = propagate(anchor, key, .995, beta)
        h = propagate(prior, key, .995, beta)
        incoming = (beta*active)[:, None]*key
        estimated = h+incoming*proxy[:, None]
        corrected = h+incoming*exact[:, None]
        panel = []
        for sigma in NOISE:
            full = loss(current+sigma*jitter, anchor, [f, h, estimated, corrected, p], target)
            sparse = loss(blank+sigma*jitter, anchor, [f, f+incoming*exact[:, None]], target)
            if beta == 1. and sigma == 0.:
                if not ((sparse[1][:, 0] <= 1.e-14).all()
                        and (sparse[1][:, 0]-sparse[1][:, 1] <= 1.e-14).all()):
                    raise ArithmeticError('two-write angular result failed')
            scores = np.column_stack([full[0], sparse[0], full[1], sparse[1], active,
                                      (proxy-exact)**2])
            panel.append(scores.reshape(2, n, -1).mean(0))
        rows.append(np.stack(panel, 1))
    return np.stack(rows, 2)


def metrics(data):
    if data.shape[1:] != (len(NOISE), len(RATES), len(FIELDS)):
        raise ValueError('missing noise level or write rate')
    primary, desc = {}, {}
    for i, sigma in enumerate(NOISE):
        for j, beta in enumerate(RATES):
            label = f'sigma={sigma:.2f} b={beta:.2f}'
            block = data[:, i, j]
            _, h, t, x, p, empty, incoming = block.T[:7]
            effects = {'H_minus_T': h-t, 'H_minus_X': h-x, 'T_minus_X': t-x,
                       'blank_H_minus_X': empty-incoming, 'history': (h-x)-(empty-incoming)}
            if beta != 1.:
                effects.update(H_minus_P=h-p, T_minus_P=t-p)
            for key, value in effects.items():
                primary[label+' '+key] = value
            for field, values in zip(FIELDS, block.T, strict=True):
                desc[label, field] = values
    return primary, desc


if __name__ == '__main__':
    if len(sys.argv) != 2:
        raise SystemExit('usage: first_correlation.py pairs.csv')
    batches = []
    for start in range(0, len(TEST), 128):
        batches.append(trial(TEST[start:start+128]))
        if len(batches) % 16 == 0:
            print(start+128, 'seeds', file=sys.stderr, flush=True)
    with open(sys.argv[1], 'w', newline='') as out:
        report(sys.stdout, out, TEST, *metrics(np.concatenate(batches)),
               rng_seed=221, count_repeats=True)
