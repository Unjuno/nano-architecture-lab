"""Experiment 244. Jointly round an entire coefficient vector for the next write."""
import sys

import numpy as np

from aware_round import costs
from empirical_read import bound
from half_query import prepare, restore, store
from lab import write_with_prediction
from marked_gate import DIM, LAGS, MARK, sample, schedules
from row_code import decompose, encode
from seed_report import report
from trace_read import dot, read

TEST = range(1248000, 1252096)
MODES = 'FBDRPQ'
SIGMAS = (.03, .30)
RATES = (.5, 1.)
FIELDS = (tuple('loss_'+m for m in MODES)+tuple('drift_'+m for m in MODES[1:])+
          tuple('adjust_'+m for m in 'DRP'))
PAIRS = {'loss': ('BF', 'BD', 'BR', 'BP', 'DP', 'RP', 'BQ', 'DQ', 'PQ', 'QF', 'DF', 'PF'),
         'drift': ('BD', 'BR', 'BP', 'DP', 'RP', 'BQ', 'DQ', 'PQ')}


def choice(scores):
    ix = np.stack([scores.index(rule)[j] for j, rule in enumerate(('decode', 'read', 'both'))])
    selected = scores.choose(ix)
    for j, stats in [(0, scores.decode), (1, scores.risk), (2, scores.decode), (2, scores.risk)]:
        actual = np.take_along_axis(stats[j], ix[j, ..., None], -1)[..., 0]
        if not (actual <= stats[j, ..., 0]).all():
            raise ArithmeticError('worse local choice than nearest')
    return selected.astype(float), ix != 0


def path(keys, values, noise, rate):
    n, steps, d = keys.shape
    state = np.zeros((2*n, d, d))
    sigma = np.array(SIGMAS)[:, None]
    truth = values[:, :, MARK].reshape(2*n, d)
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
            targets = np.broadcast_to(base, (6, 2, 2*n, d))
        factor = decompose(state)
        original = prepare(factor, targets[:5], sigma)
        nearest = store(original[1], True).astype(float)
        adjusted, changed = choice(costs(factor, original[2:], sigma))
        codes = np.concatenate([nearest[None], adjusted])
        s = factor.singular
        gain = s/(s*s+sigma[..., None]**2)
        spectral = store(encode(factor.right, targets[5])*gain, True).astype(float)
        if t-MARK in LAGS:
            eps = noise[:, :, len(output)].reshape(state.shape)
            observed = state+sigma[..., None, None]*eps
            # Diagnostic Q explicitly needs the clean left singular vectors.
            extra = encode(factor.left, spectral)
            queries = np.concatenate([original[:1], codes, extra[None]])
            diff = bound(read(observed, queries)).output-truth
            drift = targets[1:]-base
            raw = np.concatenate([dot(diff, diff), dot(drift, drift), changed])
            output.append(raw.reshape(len(FIELDS), 2, 2, n).mean(2).transpose(2, 1, 0))
        if t != steps-1:
            decoded = restore(factor, codes, sigma)
            oracle = bound(read(factor.right, spectral/gain)).output
            targets = np.concatenate([targets[:1], decoded, oracle[None]])
    return np.stack(output, 2)


def trial(seeds):
    a, r, _, _ = schedules()
    inputs = sample(seeds, a, r, dim=DIM, value_dim=DIM)
    return np.stack([path(*inputs, rate) for rate in RATES], 1)


def metrics(data):
    if data.shape[1:] != (2, 2, 4, len(FIELDS)):
        raise ValueError('incomplete rounding panel')
    primary, desc = {}, {}
    for i, b in enumerate(RATES):
        for j, sigma in enumerate(SIGMAS):
            tag = f'beta={b:.1f} sigma={sigma:.2f}'
            panel = data[:, i, j]
            for lag, part in [('all', panel.mean(1)), *zip(LAGS, panel.transpose(1, 0, 2))]:
                for k, x in zip(FIELDS, part.T, strict=True):
                    desc[tag+f' lag={lag}', k] = x
            for group, pairs in PAIRS.items():
                for a, c in pairs:
                    primary[f'{tag} {group}_{a}_minus_{c}'] = (
                        desc[tag+' lag=all', group+'_'+a]-desc[tag+' lag=all', group+'_'+c])
    return primary, desc


if __name__ == '__main__':
    blocks = []
    for i in range(0, len(TEST), 32):
        blocks.append(trial(TEST[i:i+32]))
        if len(blocks) % 8 == 0:
            print(i+32, 'seeds', file=sys.stderr, flush=True)
    with open(sys.argv[1], 'w', newline='') as out:
        report(sys.stdout, out, TEST, *metrics(np.concatenate(blocks)), rng_seed=244, count_repeats=True)
