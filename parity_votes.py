"""Check whether a few large pair differences account for false parity detections."""
import csv
import sys
from multiprocessing import Pool

import numpy as np

from parity_threshold import CASES, STRESS, observations, read_scales, read_tables, record

SEEDS = range(45800, 45992)
TRANSFER = range(46000, 46096)
RECHECK = range(46200, 46328)


def counts(code):
    pairs = code.astype(int).reshape(*code.shape[:-1], -1, 2)
    d = pairs[..., 0]-pairs[..., 1]
    return np.stack([abs(np.sign(d).sum(-1)), (d != 0).sum(-1),
                     (abs(d) >= 2).sum(-1)], axis=-1)


def trial(seed, scales, levels, rho):
    x = observations(seed, scales, rho=rho)[2]
    return np.concatenate([record(x, levels), counts(x[..., 0])], axis=-1)


def collect(seeds, scales, levels, rho):
    with Pool(4) as pool:
        return np.array(pool.starmap(trial, [(s, scales, levels, rho) for s in seeds]))


def flags(h, votes, active):
    raw = h >= 5
    return {'raw5': raw, 'support5': raw & (active >= 5),
            'vote5': votes >= 5, 'vote4': votes >= 4, 'joint': raw & (votes >= 4)}


FIELDS = ('flag', 'vs_distance', 'vs_raw5', 'vs_matched', 'retention_margin',
          'lost_rate', 'added_rate', 'lost_contribution', 'added_contribution',
          'sparse_rate', 'sparse_contribution', 'few_large_rate', 'few_large_contribution')


def evaluate(data):
    h, base, turn, votes, active, jumps = np.moveaxis(data, -1, 0)
    methods = flags(h, votes, active)
    raw = methods['raw5']
    effect = turn-base
    rows = {}
    for name, flag in methods.items():
        lost, added = raw & ~flag, ~raw & flag
        sparse = lost & (active < 5)
        few_large = lost & (jumps >= 1) & (jumps <= 2)
        # Permute flags within the old decision, seed, condition and direction.
        # This preserves both the number of dropped and newly accepted records.
        prob = np.zeros_like(effect)
        for group in (raw, ~raw):
            n = group.sum(-1, keepdims=True)
            prob += group*((flag & group).sum(-1, keepdims=True)/np.maximum(n, 1))
        delta = flag*effect
        y = np.stack([flag, delta, delta-raw*effect, delta-prob*effect,
                      delta-.9*(h >= 4)*effect, lost, added, lost*effect,
                      added*effect, sparse, sparse*effect, few_large, few_large*effect], axis=-1)
        pairs = y.reshape(len(y), -1, 2, y.shape[-2], len(FIELDS)).mean((2, 3))
        regular = pairs[:, :len(CASES)].mean(1, keepdims=True)
        rows[name] = np.concatenate([pairs, regular], axis=1)
    return rows


def report(out, samples):
    writer = csv.writer(out, lineterminator='\n')
    writer.writerow(['sample', 'rho', 'schedule', 'before', 'after', 'offset', 'method',
                     *FIELDS, *[k+'_se' for k in FIELDS]])
    labels = [('regular', a, b, '') for a, b in CASES]
    labels.extend(('alternating', s, s, offset) for s, offset in STRESS)
    labels.append(('regular', 'all', 'all', ''))
    for name, rho, data in samples:
        for method, y in evaluate(data).items():
            stats = np.column_stack([y.mean(0), y.std(0, ddof=1)/np.sqrt(len(y))])
            for label, row in zip(labels, stats, strict=True):
                writer.writerow([name, rho, *label, method, *[f'{v:.10g}' for v in row]])


if __name__ == '__main__':
    scales = read_scales(sys.stdin)
    with open(sys.argv[1]) as stream:
        levels = read_tables(stream)['shared', 'before']
    report(sys.stdout, ((name, rho, collect(seeds, scales, levels, rho))
                        for name, rho, seeds in [('test', .98, SEEDS), ('transfer', .93, TRANSFER),
                                                 ('recheck', .98, RECHECK)]))
