"""Calibrate a single odd/even threshold under weak-reversal sensitivity constraints."""
import csv
import sys
from multiprocessing import Pool

import numpy as np

from conditional_gate import CASES, STRESS, observations, read_scales, read_tables
from parity_gate import contrast, contributions, masks

TRAIN = range(45400, 45496)
TEST = range(45500, 45628)
TARGETS = [len(CASES)+STRESS.index(c) for c in ((.1, 0), (.2, 6))]


def record(x, levels):
    code = x[..., 0].astype(int)
    a, b = x[..., 1], x[..., 2]
    m = levels[code]
    eligible, turn, _ = masks(code)
    def change(mask):
        d = sum(contributions(m, mask))
        return (d*((2*m+d)*a-2*b)).sum(-1)
    return np.stack([contrast(code), change(eligible), change(turn)], axis=-1)


def trial(seed, scales, levels, rho):
    return record(observations(seed, scales, rho=rho)[2], levels)


def collect(seeds, scales, levels, rho):
    with Pool(4) as pool:
        return np.array(pool.starmap(trial, [(s, scales, levels, rho) for s in seeds]))


FIELDS = ('flag', 'distance', 'combined', 'vs_distance', 'vs_four', 'vs_stop',
          'vs_shuffled', 'retention_margin')


def evaluate(data, threshold):
    strength, base, turn = np.moveaxis(data, -1, 0)
    flag = strength >= threshold
    delta = flag*(turn-base)
    old = (strength >= 4)*(turn-base)
    # Within each seed, condition and initial direction, permute flags over eight records.
    shuffled = flag.mean(-1, keepdims=True)*(turn-base)
    y = np.stack([flag, base, base+delta, delta, delta-old, flag*turn,
                  delta-shuffled, delta-.9*old], axis=-1)
    return y.reshape(len(y), -1, 2, y.shape[-2], len(FIELDS)).mean((2, 3))


def qualifies(y):
    targets = y[:, TARGETS].mean(0)
    # An improvement must exist at threshold four to claim any fraction retained.
    old = targets[:, 3]-targets[:, 4]
    return bool(np.all((targets[:, 0] >= .9) & (old < 0) & (targets[:, -1] <= 0)))


def choose(train):
    # Four is the previous decoder. The 14 pair differences are each at most three.
    viable = [t for t in range(4, 43) if qualifies(evaluate(train, t))]
    if not viable:
        raise ValueError('no qualifying threshold on calibration data')
    return max(viable)


def report(out, train, test, transfer):
    threshold = choose(train)
    labels = [('regular', a, b, '') for a, b in CASES]
    labels.extend(('alternating', s, s, offset) for s, offset in STRESS)
    labels.append(('regular', 'all', 'all', ''))
    writer = csv.writer(out, lineterminator='\n')
    writer.writerow(['sample', 'rho', 'threshold', 'selected', 'qualifies', 'schedule',
                     'before', 'after', 'offset', *FIELDS, *[k+'_se' for k in FIELDS]])
    for name, rho, data in [('train', .98, train), ('test', .98, test), ('transfer', .93, transfer)]:
        # Higher thresholds cannot satisfy detection once the flag rate falls below .9.
        for t in (range(4, 43) if name == 'train' else sorted({4, threshold})):
            y = evaluate(data, t)
            regular = y[:, :len(CASES)].mean(1, keepdims=True)
            z = np.concatenate([y, regular], axis=1)
            stats = np.column_stack([z.mean(0), z.std(0, ddof=1)/np.sqrt(len(z))])
            header = [name, rho, t, int(threshold == t), int(qualifies(y))]
            for label, row in zip(labels, stats, strict=True):
                writer.writerow([*header, *label, *[f'{v:.10g}' for v in row]])
            if (y[:, TARGETS, 0].mean(0) < .9).any() and name == 'train':
                break


def attribution(out, test, transfer, threshold):
    """Split threshold-four excess by removed and retained flags, including zeros."""
    writer = csv.writer(out, lineterminator='\n')
    writer.writerow(['rho', 'before', 'after', 'bucket', 'rate', 'contribution',
                     'rate_se', 'contribution_se'])
    for rho, data in [(.98, test), (.93, transfer)]:
        h, base, local = np.moveaxis(data[:, :2*len(CASES)], -1, 0)
        for name, mask in [('removed', (h >= 4) & (h < threshold)), ('kept', h >= threshold)]:
            y = np.stack([mask, mask*(local-base)], axis=-1)
            y = y.reshape(len(y), len(CASES), -1, 2).mean(2)
            y = np.concatenate([y, y.mean(1, keepdims=True)], axis=1)
            stats = np.column_stack([y.mean(0), y.std(0, ddof=1)/np.sqrt(len(y))])
            for case, row in zip((*CASES, ('all', 'all')), stats, strict=True):
                writer.writerow([rho, *case, name, *[f'{v:.10g}' for v in row]])


if __name__ == '__main__':
    scales = read_scales(sys.stdin)
    with open(sys.argv[1]) as stream:
        levels = read_tables(stream)['shared', 'before']
    train = collect(TRAIN, scales, levels, .98)
    test = collect(TEST, scales, levels, .98)
    transfer = collect(TEST, scales, levels, .93)
    report(sys.stdout, train, test, transfer)
    with open(sys.argv[2], 'w') as stream:
        attribution(stream, test, transfer, choose(train))
