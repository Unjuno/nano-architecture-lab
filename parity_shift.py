"""Test odd/even vote agreement across two non-wrapping pair alignments."""
import csv
import sys
from multiprocessing import Pool

import numpy as np

from parity_threshold import CASES, STRESS, observations, read_scales, read_tables, record

SAMPLES = ((.98, range(46400, 46528)), (.93, range(46600, 46696)))


def alignments(code):
    # Orient every difference odd minus even, counting positions from one.
    c = code.astype(int)
    first = c[..., ::2]-c[..., 1::2]
    second = c[..., 2::2]-c[..., 1:-1:2]
    return np.stack([first.sum(-1), np.sign(first).sum(-1),
                     second.sum(-1), np.sign(second).sum(-1)], axis=-1)


def trial(seed, scales, levels, rho):
    x = observations(seed, scales, rho=rho)[2]
    return np.concatenate([record(x, levels)[..., 1:], alignments(x[..., 0])], axis=-1)


def collect(rho, seeds, scales, levels):
    with Pool(4) as pool:
        return np.array(pool.starmap(trial, [(seed, scales, levels, rho) for seed in seeds]))


def flags(h, v, shifted_h, shifted_v):
    joint = (abs(h) >= 5) & (abs(v) >= 4)
    shifted = (abs(shifted_h) >= 5) & (abs(shifted_v) >= 4)
    agree = v*shifted_v > 0
    return {'joint': joint, 'shifted': shifted, 'agree': joint & agree,
            'endpoint': joint & (abs(shifted_h) >= 5),
            'four_votes': joint & agree & (abs(shifted_v) >= 4),
            'both': joint & shifted & agree}


FIELDS = ('flag', 'disagree_with_joint', 'vs_distance', 'vs_joint', 'vs_matched',
          'retention_margin', 'lost_tie', 'lost_opposite', 'lost_same', 'added')


def evaluate(data):
    base, turn, h, v, shifted_h, shifted_v = np.moveaxis(data, -1, 0)
    methods = flags(h, v, shifted_h, shifted_v)
    joint = methods['joint']
    effect = turn-base
    rows = {}
    for name, flag in methods.items():
        lost = joint & ~flag
        # Expected loss after permuting new flags among records sharing the old decision.
        prob = np.zeros_like(effect)
        for group in (joint, ~joint):
            n = group.sum(-1, keepdims=True)
            prob += group*((flag & group).sum(-1, keepdims=True)/np.maximum(n, 1))
        delta = flag*effect
        y = np.stack([flag, flag != joint, delta, delta-joint*effect, delta-prob*effect,
                      delta-.9*(abs(h) >= 4)*effect, lost & (shifted_v == 0),
                      lost & (v*shifted_v < 0), lost & (v*shifted_v > 0),
                      flag & ~joint], axis=-1)
        pairs = y.reshape(len(y), -1, 2, y.shape[-2], len(FIELDS)).mean((2, 3))
        regular = pairs[:, :len(CASES)].mean(1, keepdims=True)
        rows[name] = np.concatenate([pairs, regular], axis=1)
    return rows


def report(out, samples):
    writer = csv.writer(out, lineterminator='\n')
    writer.writerow(['rho', 'schedule', 'before', 'after', 'offset', 'method',
                     *FIELDS, *[k+'_se' for k in FIELDS]])
    labels = [('regular', a, b, '') for a, b in CASES]
    labels.extend(('alternating', s, s, offset) for s, offset in STRESS)
    labels.append(('regular', 'all', 'all', ''))
    for rho, data in samples:
        for method, y in evaluate(data).items():
            stats = np.column_stack([y.mean(0), y.std(0, ddof=1)/np.sqrt(len(y))])
            for label, row in zip(labels, stats, strict=True):
                writer.writerow([rho, *label, method, *[f'{v:.10g}' for v in row]])


if __name__ == '__main__':
    scales = read_scales(sys.stdin)
    with open(sys.argv[1]) as stream:
        levels = read_tables(stream)['shared', 'before']
    report(sys.stdout, ((rho, collect(rho, seeds, scales, levels)) for rho, seeds in SAMPLES))
