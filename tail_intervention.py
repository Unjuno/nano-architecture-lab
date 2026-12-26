"""Localize the joint to shifted-vote decoder change to four of 28 blocks."""
import argparse
import csv
import sys

import numpy as np

from gate_reach import CASES, STRESS, alignments, collect, contributions, flags, masks
from gate_reach import read_scales, read_tables

SEEDS = range(47600, 47728)
RHOS = (.98, .93)
RECHECK = range(47900, 48028)


def interventions(delta):
    """Mean and second moment of loss changes, conditional on a record."""
    n = delta.shape[-1]
    k = 4
    full = delta.sum(-1)
    tail = delta[..., -k:].sum(-1)
    head = delta[..., :k].sum(-1)
    rest = delta[..., :-k].sum(-1)
    # Each unordered k-subset has equal probability. Account for joint inclusion.
    p = k/n
    q = p*(k-1)/(n-1)
    second = q*full**2+(p-q)*(delta**2).sum(-1)
    return {'joint': (0*full, 0*full), 'all': (full, full**2),
            'tail': (tail, tail**2), 'rest': (rest, rest**2),
            'head': (head, head**2), 'random': (p*full, second)}


FIELDS = ('vs_distance', 'vs_joint', 'vs_all', 'vs_random', 'retention_margin',
          'mean_square', 'square_vs_random')


def changes(x, levels, *, all_records=False):
    code = x[..., 0].astype(int)
    a, b = x[..., 1], x[..., 2]
    decision = flags(*np.moveaxis(alignments(code), -1, 0))
    joint = decision['joint']
    removed = joint & ~decision['four_votes']
    m = levels[code]
    eligible, turn, _ = masks(code)
    distance = m+sum(contributions(m, eligible))
    local = m+sum(contributions(m, turn))
    effect = (distance-local)*((distance+local)*a-2*b)
    baseline = -joint.astype(float)*effect.sum(-1)
    if all_records:
        return baseline, effect, distance-local
    return baseline, removed[..., None]*effect, removed[..., None]*(distance-local)


def scores(x, levels):
    baseline, delta, _ = changes(x, levels)
    # Change only the selected output multipliers. Neighbors outside them remain visible.
    rules = interventions(delta)
    full = rules['all'][0]
    random, random_second = rules['random']
    result = {}
    for name, (d, square) in rules.items():
        y = np.stack([baseline+d, d, d-full, d-random, d+.1*baseline,
                      square, square-random_second], axis=-1)
        pairs = y.reshape(len(y), -1, 2, y.shape[-2], len(FIELDS)).mean((2, 3))
        regular = pairs[:, :len(CASES)].mean(1, keepdims=True)
        result[name] = np.concatenate([pairs, regular], axis=1)
    return result


def report(out, samples, levels, rhos=RHOS):
    writer = csv.writer(out, lineterminator='\n')
    writer.writerow(['rho', 'schedule', 'before', 'after', 'offset', 'method',
                     *FIELDS, *[k+'_se' for k in FIELDS]])
    labels = [('regular', a, b, '') for a, b in CASES]
    labels.extend(('alternating', s, s, offset) for s, offset in STRESS)
    labels.append(('regular', 'all', 'all', ''))
    first = None
    for rho, data in zip(rhos, samples, strict=True):
        current = scores(data, levels)
        blocks = [(rho, current)]
        if first is None:
            first = current
            codes = data[..., 0].copy()
        else:
            np.testing.assert_array_equal(data[..., 0], codes)
            blocks.append(('0.98-0.93', {k: first[k]-current[k] for k in first}))
        for label, results in blocks:
            for method, y in results.items():
                stats = np.column_stack([y.mean(0), y.std(0, ddof=1)/np.sqrt(len(y))])
                for case, row in zip(labels, stats, strict=True):
                    writer.writerow([label, *case, method, *[f'{v:.10g}' for v in row]])


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('table', type=argparse.FileType('r'))
    parser.add_argument('--recheck', action='store_true')
    args = parser.parse_args()
    seeds, rhos = (RECHECK, (.98,)) if args.recheck else (SEEDS, RHOS)
    scales = read_scales(sys.stdin)
    with args.table as stream:
        levels = read_tables(stream)['shared', 'before']
    report(sys.stdout, (collect(rho, seeds, scales) for rho in rhos), levels, rhos)
