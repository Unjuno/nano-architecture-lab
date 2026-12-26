"""Test whether the square-root route predicts which correction strength to use."""
import csv
import sys
from multiprocessing import Pool

import numpy as np

from routed_loss import (AGES, COUNT, PATTERNS, RHOS, SEEDS, active_losses, calibrate,
                         collect, intervals, read_scales, read_tables)

TEST = range(53400, 53912)
FIELDS = ('active', 'high', 'different', 'correct', 'ties', 'benefit', 'harm',
          'vs_reverse', 'vs_full', 'vs_half', 'reverse_vs_full', 'reverse_vs_half',
          'vs_matched', 'vs_none', 'reverse_vs_none', 'full_vs_half', 'full_vs_none')
CONTRASTS = FIELDS[7:]


def compare(high, half, full):
    """First axis pairs opposite key shifts on the same value records."""
    if high.shape[0] != 2 or high.shape != full.shape or high.shape != half.shape:
        raise ValueError('expected aligned pairs')
    direct = np.where(high, full, half)
    reverse = np.where(high, half, full)
    delta = direct-reverse
    different = high != high[::-1]
    # Swap the two decisions with probability 1/2, keeping each path's own losses.
    matched = np.where(different, .5*delta, 0.)
    return np.stack([np.ones_like(delta), high, different, delta < 0, delta == 0,
                     np.maximum(-delta, 0.), np.maximum(delta, 0.), delta,
                     direct-full, direct-half, reverse-full, reverse-half,
                     matched, direct, reverse, full-half, full], axis=-1)


def aggregate(n, active):
    result = np.zeros((n, 2, len(PATTERNS), len(AGES), len(FIELDS)))
    if active is None:
        return result
    dest, flags, half, full = active
    for i in np.unique(dest[:, 0]):
        mask = dest[:, 0] == i
        shape = (2, len(PATTERNS), len(AGES), -1)
        high = flags[2, mask].reshape(shape)
        expected = np.indices(high.shape)[:3].reshape(3, -1).T
        np.testing.assert_array_equal(dest[mask, 1:], expected)
        values = compare(high, half[mask].reshape(shape), full[mask].reshape(shape))
        result[i] = values.sum(axis=3)/COUNT
    return result


def report(out, y):
    writer = csv.writer(out, lineterminator='\n')
    writer.writerow(['before', 'after', 'pattern', 'age', *FIELDS, *[f+'_se' for f in FIELDS],
                     *[k+s for k in CONTRASTS for s in ('_lower', '_upper')]])
    both = np.concatenate([y, y.mean(1, keepdims=True)], axis=1)
    # Preserve seed pairing for the interaction between pattern and decision polarity.
    patterns = np.concatenate([both, both[:, :, :1]-both[:, :, 1:2]], axis=2)
    grouped = np.concatenate([patterns, patterns.mean(3, keepdims=True)], axis=3)
    data = grouped.reshape(len(y), -1, len(FIELDS))
    bounds = intervals(data[..., 7:].reshape(len(y), -1))[:, :2].reshape(data.shape[1], -1)
    stats = np.column_stack([data.mean(0), data.std(0, ddof=1)/np.sqrt(len(y)), bounds])
    labels = [(a, b, p, age) for a, b in (RHOS, RHOS[::-1], ('both', 'both'))
              for p in (*PATTERNS, 'step_minus_pulse') for age in (*AGES, 'all')]
    for label, row in zip(labels, stats, strict=True):
        writer.writerow([*label, *[f'{v:.12g}' for v in row]])


def run(out, scales, levels, training, seeds=TEST):
    batches = [seeds[i:i+6] for i in range(0, len(seeds), 6)]
    with Pool(4) as pool:
        records = pool.starmap(active_losses, [(s, scales, levels, training) for s in batches])
    report(out, np.concatenate([aggregate(len(s), r) for s, r in zip(batches, records, strict=True)]))


if __name__ == '__main__':
    with open(sys.argv[1]) as stream:
        levels = read_tables(stream)['shared', 'before']
    scales = read_scales(sys.stdin)
    training = {r: calibrate(collect(r, SEEDS, scales), levels) for r in RHOS}
    run(sys.stdout, scales, levels, training)
