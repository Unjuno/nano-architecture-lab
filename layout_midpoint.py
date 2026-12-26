"""Interpolate output strength only when two amplitude layouts disagree."""
import sys
from multiprocessing import Pool

import numpy as np

from amplitude_layout import (AGES, COUNT, MODES, PATTERNS, RHOS, SEEDS, calibrate,
                              check_levels, collect, contrasts, dataset, read_levels,
                              read_scales, read_tables, variants, write_report)
from cosine_window import evaluate_histories

TEST = range(80000, 81024)
WEAK, STRONG = .75, 1.5
MID = (WEAK+STRONG)/2


def simulate(keys, values, weights, local, gain, corr, *, codebook):
    indices = [MODES.index(name) for name in ('early', 'recent')]
    inputs = variants(corr, codebook)[indices]
    return evaluate_histories(keys, values, weights, local, gain, inputs,
                              [(0, 0), (1, 1)], with_terms=True)


METRICS = ('active', 'disagree', 'vs_early', 'vs_recent', 'vs_random', 'vs_always_mid',
           'vs_score_average', 'vs_unit_on_split', 'vs_swapped_mask', 'vs_weak', 'vs_strong',
           'half_gap', 'curvature_gain', 'vs_best_endpoint', 'beats_both')


def compare(predictions, linear, q):
    early, recent = predictions
    def choose(x):
        return np.where(x < 0, STRONG, WEAK)
    a, b = choose(early), choose(recent)
    split = a != b
    chosen = (a+b)/2
    def loss(t):
        return t*linear+t*t*q
    def vs(t):
        return (chosen-t)*(linear+(chosen+t)*q)
    random_delta = loss(chosen)-(loss(a)+loss(b))/2
    gain = split*((STRONG-WEAK)/2)**2*q
    tolerance = 32*np.finfo(float).eps*(abs(linear)+abs(q))
    if not np.all(abs(random_delta+gain) <= tolerance):
        raise ArithmeticError("midpoint loss identity failed")
    half_gap = (loss(a)-loss(b))/2
    return np.stack([np.ones_like(linear), split, vs(a), vs(b), -gain, vs(MID),
                     vs(choose((early+recent)/2)), vs(np.where(split, 1., a)),
                     vs(np.where(split[::-1], MID, a)), vs(WEAK), vs(STRONG),
                     half_gap, gain, abs(half_gap)-gain, abs(half_gap) < gain],
                    axis=-1).mean(0)


def aggregate(n, record):
    result = np.zeros((n, len(PATTERNS), len(METRICS)))
    if record is not None:
        dest, terms = record
        np.add.at(result, (dest[:, 0], dest[:, 2]), compare(*terms))
    return result/(COUNT*len(RHOS)*len(AGES))


def report(out, records):
    data = np.concatenate([aggregate(n, r) for n, r in records])
    write_report(out, contrasts(data), METRICS)


if __name__ == '__main__':
    with open(sys.argv[1]) as stream:
        levels = read_tables(stream)['shared', 'before']
    with open(sys.argv[2]) as stream:
        codebook = read_levels(stream)
    scales = read_scales(sys.stdin)
    check_levels(levels)
    training = {r: calibrate(collect(r, SEEDS, scales), levels) for r in RHOS}
    with Pool(4) as pool:
        report(sys.stdout, dataset(pool, scales, levels, training, codebook, TEST, simulate))
