"""Experiment 249. One, greedy two and exhaustive two switches in a binary16 query."""
import sys

import numpy as np

from empirical_read import bound
from half_query import prepare, restore, store
from lab import write_with_prediction
from marked_gate import DIM, LAGS, MARK, sample, schedules
from pair_search import Search
from row_code import decompose
from seed_report import report
from trace_read import dot, read


TEST = range(1269000, 1273096)
SIGMAS = (.03, .30)
RATES = (.5, 1.)
MODES = 'FBDGTC'
FIELDS = tuple('loss_'+m for m in MODES)+tuple('drift_'+m for m in 'BDGT')
COUNTS = ('G_two', 'T_two', 'different', 'blocked', 'elsewhere')
PAIRS = {'loss': ('BD', 'DG', 'DT', 'GT', 'GF', 'TF', 'BT', 'TC'),
         'drift': ('BD', 'DG', 'DT', 'GT', 'BT')}


def choose(factor, x, sigma):
    d, g, t = [Search.create(factor, row, sigma) for row in x]
    first, seq, full = d.first(), g.greedy(), t.exhaustive()
    # Compare the two searches with identical inputs along T as a diagnostic.
    trial = t.greedy()
    exact_cost = np.sum((t.base+np.einsum('...ij,...i->...j', t.moves, full.adjusted))**2, -1)
    tol = 1.e-12*np.maximum(1., t.single.max(-1))
    if (np.any(abs(exact_cost-full.error) > tol) or np.any(exact_cost-trial.error > tol)
            or np.any(seq.error > g.single.min(-1))):
        raise ArithmeticError('invalid local choice')
    change = (full.adjusted != trial.adjusted).any(-1)
    stopped = t.single.argmin(-1) == 0
    two = full.adjusted.sum(-1) == 2
    if (change & ~two).any():
        raise ArithmeticError('disagree outside a two-coordinate choice')
    counts = np.stack([seq.adjusted.sum(-1) == 2, two, change, change & stopped, change & ~stopped])
    return np.stack([r.saved for r in (first, seq, full)]).astype(float), counts


def path(keys, values, noise, rate):
    n, steps, d = keys.shape
    state = np.zeros((2*n, d, d))
    sigma = np.array(SIGMAS)[:, None]
    truth = values[:, :, MARK].reshape(2*n, d)
    totals = np.zeros((len(COUNTS), 2, 2*n), dtype=int)
    output = []
    for t in range(steps):
        k = np.tile(keys[:, t], (2, 1))
        v = values[:, :, t].reshape(2*n, d)
        beta = .5 if t < MARK else 1. if t == MARK else rate
        updated = write_with_prediction(state, k, v, alpha=.995, beta=beta)[0]
        state = store(updated, True).astype(float)
        if t < MARK:
            continue
        if t == MARK:
            base = bound(read(state, k)).output
            cached = bound(store(base, True).astype(float)).output
            targets = np.broadcast_to(base, (5, 2, 2*n, d))
        factor = decompose(state)
        x = prepare(factor, targets, sigma)
        selected, counts = choose(factor, x[2:], sigma)
        totals += counts
        nearest = store(x[1], True).astype(float)
        codes = np.concatenate([nearest[None], selected])
        if t-MARK in LAGS:
            y = state+sigma[..., None, None]*noise[:, :, len(output)].reshape(state.shape)
            queries = np.concatenate([x[:1], codes])
            estimated = bound(read(y, queries)).output
            diff = np.concatenate([estimated, np.broadcast_to(cached, estimated[:1].shape)])-truth
            drift = targets[1:]-base
            raw = np.concatenate([dot(diff, diff), dot(drift, drift)])
            output.append(raw.reshape(len(FIELDS), 2, 2, n).mean(2).transpose(2, 1, 0))
        if t != steps-1:
            targets = np.concatenate([targets[:1], restore(factor, codes, sigma)])
    freq = totals.reshape(len(COUNTS), 2, 2, n).mean(2)/(steps-MARK)
    return np.stack(output, 2), freq.transpose(2, 1, 0)


def trial(seeds):
    a, r, _, _ = schedules()
    inputs = sample(seeds, a, r, dim=DIM, value_dim=DIM)
    return tuple(np.stack(x, 1) for x in zip(*(path(*inputs, b) for b in RATES), strict=True))


def metrics(data, usage):
    if (data.shape[1:] != (2, 2, 4, len(FIELDS))
            or usage.shape != (len(data), 2, 2, len(COUNTS))):
        raise ValueError('incomplete rounding panel')
    primary, desc = {}, {}
    for i, b in enumerate(RATES):
        for j, sigma in enumerate(SIGMAS):
            tag = f'beta={b:.1f} sigma={sigma:.2f}'
            panel = data[:, i, j]
            for lag, part in [('all', panel.mean(1)), *zip(LAGS, panel.transpose(1, 0, 2))]:
                for k, x in zip(FIELDS, part.T, strict=True):
                    desc[tag+f' lag={lag}', k] = x
            for k, x in zip(COUNTS, usage[:, i, j].T, strict=True):
                desc[tag+' writes', k] = x
            for group, pairs in PAIRS.items():
                def measure(m):
                    return desc[tag+' lag=all', group+'_'+m]
                for a, c in pairs:
                    primary[f'{tag} {group}_{a}_minus_{c}'] = measure(a)-measure(c)
                primary[f'{tag} {group}_retain'] = .2*measure('D')+.8*measure('T')-measure('G')
            primary[tag+' blocked_minus_elsewhere'] = (
                desc[tag+' writes', 'blocked']-desc[tag+' writes', 'elsewhere'])
    return primary, desc


if __name__ == '__main__':
    batches = []
    for i in range(0, len(TEST), 32):
        batches.append(trial(TEST[i:i+32]))
        if len(batches) % 8 == 0:
            print(i+32, 'seeds', file=sys.stderr, flush=True)
    with open(sys.argv[1], 'w', newline='') as out:
        results = metrics(*(np.concatenate(x) for x in zip(*batches, strict=True)))
        report(sys.stdout, out, TEST, *results, rng_seed=249, count_repeats=True)
