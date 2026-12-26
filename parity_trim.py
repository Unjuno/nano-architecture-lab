"""Compare shifted votes to dropping a single original pair at the same vote count."""
import csv
import sys
from multiprocessing import Pool

import numpy as np

from parity_shift import (CASES, STRESS, alignments, observations, read_scales, read_tables,
                          record)

SEEDS = range(46800, 46992)
RULES = ('joint', 'four_votes', 'drop_first', 'drop_last', 'drop_random')
FIELDS = ('flag', 'vs_distance', 'vs_joint', 'vs_drop_random', 'retention_margin',
          'flag_vs_drop_random')


def decisions(code):
    h, v, _, shifted = np.moveaxis(alignments(code), -1, 0)
    joint = (abs(h) >= 5) & (abs(v) >= 4)
    votes = np.sign(code[..., ::2].astype(int)-code[..., 1::2].astype(int))
    # A uniformly dropped pair gives the exact mean decision of 14 deterministic rules.
    trimmed = joint[..., None] & (abs(v[..., None]-votes) >= 4)
    return np.stack([joint, joint & (np.sign(v)*shifted >= 4), trimmed[..., 0],
                     trimmed[..., -1], trimmed.mean(-1)], axis=-1)


def trial(seed, scales, levels):
    x = observations(seed, scales, rho=.98)[2]
    h, base, turn = np.moveaxis(record(x, levels), -1, 0)
    flag = decisions(x[..., 0])
    delta = (turn-base)[..., None]*flag
    old = ((h >= 4)*(turn-base))[..., None]
    y = np.stack([flag, delta, delta-delta[..., :1], delta-delta[..., -1:],
                  delta-.9*old, flag-flag[..., -1:]], axis=-1)
    return y.reshape(-1, 2, x.shape[1], len(RULES), len(FIELDS)).mean((1, 2))


def collect(scales, levels):
    with Pool(4) as pool:
        return np.array(pool.starmap(trial, [(seed, scales, levels) for seed in SEEDS]))


def report(out, data):
    writer = csv.writer(out, lineterminator='\n')
    writer.writerow(['schedule', 'before', 'after', 'offset', 'method',
                     *FIELDS, *[k+'_se' for k in FIELDS]])
    labels = [('regular', a, b, '') for a, b in CASES]
    labels.extend(('alternating', s, s, offset) for s, offset in STRESS)
    labels.append(('regular', 'all', 'all', ''))
    regular = data[:, :len(CASES)].mean(1, keepdims=True)
    y = np.concatenate([data, regular], axis=1)
    stats = np.concatenate([y.mean(0), y.std(0, ddof=1)/np.sqrt(len(y))], axis=-1)
    for label, block in zip(labels, stats, strict=True):
        for method, row in zip(RULES, block, strict=True):
            writer.writerow([*label, method, *[f'{v:.10g}' for v in row]])


if __name__ == '__main__':
    with open(sys.argv[1]) as stream:
        levels = read_tables(stream)['shared', 'before']
    report(sys.stdout, collect(read_scales(sys.stdin), levels))
