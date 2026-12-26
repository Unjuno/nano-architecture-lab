"""Rank proposed changes by predicted conditional loss at the consensus budget."""
import csv
import sys

import numpy as np

from consensus_veto import (CASES, EVAL, RHOS, SEEDS, STRESS, calibrate, changes, choices,
                            collect, proposals, read_scales, read_tables)
from local_veto import MIN_COUNT, context

TEST = range(49900, 50028)


def predict(code, tables, position=True):
    """Same fallback as position_veto.decisions, retaining the signed mean loss."""
    (center, local), bands = tables
    index = context(code)
    stats = local[index]
    stats = np.where(stats[..., :1] >= MIN_COUNT, stats, center[code])
    if position:
        group = bands[np.arange(code.shape[-1])//4, index]
        stats = np.where(group[..., :1] >= MIN_COUNT, group, stats)
    n, total = stats[..., 0], stats[..., 1]
    return np.divide(total, n, out=np.zeros_like(total), where=n > 0)


def lowest(cost, pool, k):
    """Keep k lowest costs with exact marginal probabilities for cutoff ties."""
    if np.any((k < 0) | (k > pool.sum(-1))):
        raise ValueError('invalid acceptance count')
    ordered = np.sort(np.where(pool, cost, np.inf), axis=-1)
    cutoff = np.take_along_axis(ordered, np.maximum(k-1, 0)[..., None], axis=-1)
    better = pool & (cost < cutoff)
    tie = pool & (cost == cutoff)
    left = k[..., None]-better.sum(-1, keepdims=True)
    return better+tie*(left/np.maximum(1, tie.sum(-1, keepdims=True)))


def selectors(code, pool, training):
    predicted = [predict(code, training[r]) for r in RHOS]
    mean = sum(predicted)/2
    local = sum(predict(code, training[r], False) for r in RHOS)/2
    both = pool & choices(code, training)['both']
    k = both.sum(-1)
    random = pool*(k/np.maximum(1, pool.sum(-1)))[..., None]
    return mean, {'consensus': both.astype(float), 'random': random,
                  'mean': lowest(mean, pool, k), 'reverse': lowest(-mean, pool, k),
                  'local': lowest(local, pool, k),
                  'high': lowest(predicted[0], pool, k), 'low': lowest(predicted[1], pool, k)}


FIELDS = ('proposed', 'accepted', 'flexible', 'replaced', 'vs_joint', 'vs_consensus',
          'vs_random', 'vs_reverse', 'vs_local', 'predicted_vs_random', 'retention_margin')


def scores(x, levels, training, *, oracle=False):
    baseline, delta, gain = changes(x, levels)
    pool = proposals(gain)
    mean, rules = selectors(x[..., 0].astype(int), pool, training)
    if oracle:
        # Diagnostic only. Paired inputs give the same feasible set and linear loss deltas.
        k = rules['consensus'].sum(-1).astype(int)
        rules['oracle'] = lowest(delta, pool, k)
    losses = {key: (w*delta).sum(-1) for key, w in rules.items()}
    n = pool.sum(-1)
    rows = {}
    for key, w in rules.items():
        k = w.sum(-1)
        d = losses[key]
        predicted = ((w-rules['random'])*mean).sum(-1)
        replaced = (w*(1-rules['consensus'])).sum(-1)
        y = np.stack([n, k, (k > 0) & (k < n), replaced, d, d-losses['consensus'],
                      d-losses['random'], d-losses['reverse'], d-losses['local'],
                      predicted, d+.1*baseline], axis=-1)
        pairs = y.reshape(len(y), -1, 2, y.shape[-2], len(FIELDS)).mean((2, 3))
        rows[key] = np.concatenate([pairs, pairs[:, :len(CASES)].mean(1, keepdims=True)], axis=1)
    return rows


def report(out, samples, levels, training):
    writer = csv.writer(out, lineterminator='\n')
    writer.writerow(['rho', 'schedule', 'before', 'after', 'offset', 'method',
                     *FIELDS, *[k+'_se' for k in FIELDS]])
    labels = [('regular', a, b, '') for a, b in CASES]
    labels.extend(('alternating', s, s, offset) for s, offset in STRESS)
    labels.append(('regular', 'all', 'all', ''))

    def emit(rho, rows):
        for name, y in rows.items():
            stats = np.column_stack([y.mean(0), y.std(0, ddof=1)/np.sqrt(len(y))])
            for label, row in zip(labels, stats, strict=True):
                writer.writerow([rho, *label, name, *[f'{v:.10g}' for v in row]])

    for rho, x in zip(EVAL, samples, strict=True):
        rows = scores(x, levels, training)
        if rho == RHOS[0]:
            first = x
            codes = x[..., 0].copy()
        else:
            np.testing.assert_array_equal(codes, x[..., 0])
        emit(rho, rows)
        if rho == RHOS[1]:
            emit('endpoints', scores((first+x)/2, levels, training, oracle=True))


if __name__ == '__main__':
    with open(sys.argv[1]) as stream:
        levels = read_tables(stream)['shared', 'before']
    scales = read_scales(sys.stdin)
    training = {r: calibrate(collect(r, SEEDS, scales), levels) for r in RHOS}
    report(sys.stdout, (collect(r, TEST, scales) for r in EVAL), levels, training)
