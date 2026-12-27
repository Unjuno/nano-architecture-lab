"""Route output blends by the predicted slope, alone and crossed with clipping."""
import csv
import sys
from functools import partial
from typing import NamedTuple

import numpy as np

from output_mixture import (AGES, BLOCK, COUNT, PATTERNS, RHOS, TEST as TRAIN, block_terms,
                            fixed_gain, loss, optimum, read_high, run, summarize)

TEST = range(140900, 144996)
PRIMARY = ('slope_vs_shared', 'slope_vs_other', 'slope_vs_swap', 'cross_vs_slope', 'cross_vs_clip')
METRICS = (*PRIMARY, 'active', 'top', 'steep', 'changed', 'other_changed', 'slope_vs_high', 'slope_vs_half',
           'slope_vs_reverse', 'slope_vs_shared_shallow', 'slope_vs_shared_steep',
           'cross_vs_shared', 'cross_vs_swap', 'clip_vs_shared', 'swap_benefit', 'swap_cost')


class Policy(NamedTuple):
    cutoff: float
    shared: float
    slope: np.ndarray
    clip: np.ndarray
    cross: np.ndarray


def threshold(records, scale):
    scores = []
    for _, record in records:
        if record is not None:
            p, c = record[1][:2]
            top = fixed_gain(p, c, scale) == scale
            scores.append(-(p+2*scale*c)[top])
    if not scores or not any(x.size for x in scores):
        raise ValueError('no top trajectories for slope threshold')
    return float(np.median(np.concatenate(scores)))


def routes(pred, curvature, *terms, scale, high, cutoff):
    top, clipped, delta, gain = block_terms(pred, curvature, *terms, scale=scale, high=high)
    steep = top & (-(pred+2*scale*curvature) > cutoff)
    # Exchange labels only when both trajectories use the top output path.
    swap = np.where(top & top[::-1], steep[::-1], steep)
    return top, steep, swap, clipped, delta, gain


def fit(records, scale, high):
    cutoff = threshold(records, scale)
    # Two slope groups by two clipping groups, with contributions to the full mean.
    stats = np.zeros((2, 2, 2))
    for _, record in records:
        if record is None:
            continue
        top, steep, _, clip, d, g = routes(*record[1], scale=scale, high=high, cutoff=cutoff)
        for i, group in enumerate((top & ~steep, steep)):
            for j, mask in enumerate((~clip, clip)):
                selected = group[..., None] & mask
                stats[:, i, j] += [(x*selected).sum() for x in (d, g)]
    n = sum(n for n, _ in records)
    stats /= 2*n*COUNT*len(PATTERNS)*len(RHOS)*len(AGES)
    shared = float(optimum(*stats.sum((1, 2))))
    return Policy(cutoff, shared, optimum(*stats.sum(2)), optimum(*stats.sum(1)),
                  optimum(*stats))


def train(out, records, scale, high):
    ends = np.cumsum([n for n, _ in records])
    if not len(ends) or ends[-1] != len(TRAIN):
        raise ValueError('incomplete training sample')
    # The seed runner starts a new batch at each quarter boundary.
    cuts = np.arange(1, 4)*len(TRAIN)//4
    if not np.isin(cuts, ends).all():
        raise ValueError('expected separate quarter batches')
    indices = [0, *(ends.searchsorted(cuts)+1), len(records)]
    writer = csv.writer(out, lineterminator='\n')
    writer.writerow(['sample', 'seeds', 'cutoff', 'shared', 'shallow', 'steep', 'free', 'clipped',
                     'shallow_free', 'shallow_clipped', 'steep_free', 'steep_clipped'])
    full = fit(records, scale, high)
    writer.writerow(['all', len(TRAIN), full.cutoff, full.shared, *full.slope, *full.clip,
                     *full.cross.ravel()])
    for i, (a, b) in enumerate(zip(indices, indices[1:]), 1):
        part = fit(records[a:b], scale, high)
        writer.writerow([f'quarter_{i}', len(TRAIN)//4, part.cutoff, part.shared, *part.slope,
                         *part.clip, *part.cross.ravel()])
    return full


def other_probability(dest, top, steep):
    """Marginal label probabilities under a random derangement of eligible pairs.

    Keep seed, direction, pattern, age and redraw index fixed. With no other
    eligible pair, retain the original label.
    """
    _, idx = np.unique(dest, axis=0, return_inverse=True)
    result = steep.astype(float)
    for t, s, out in zip(top, steep, result, strict=True):
        count = np.bincount(idx, weights=t)[idx]-t
        total = np.bincount(idx, weights=s)[idx]-s
        np.divide(total, count, out=out, where=t & (count > 0))
    return result


def compare(dest, *terms, scale, high, policy):
    top, steep, swap, clip, d, g = routes(*terms, scale=scale, high=high, cutoff=policy.cutoff)
    group = steep.astype(int)[..., None]
    other = swap.astype(int)[..., None]
    block = clip.astype(int)

    def risk(r):
        return top*loss(r, d, g).sum(-1)

    shared = risk(policy.shared)
    slope = risk(policy.slope[group])
    crossed = risk(policy.cross[group, block])
    clipped = risk(policy.clip[block])
    vs_shared = slope-shared
    vs_swap = slope-risk(policy.slope[other])
    probability = other_probability(dest, top, steep)
    changed = np.abs(steep-probability)
    reverse = slope-risk(policy.slope[1-group])
    # Average losses over exchanges, not the two output coefficients.
    return np.stack([vs_shared, changed*reverse, vs_swap, crossed-slope, crossed-clipped,
                     np.ones_like(d[..., 0]), top, steep, steep != swap, changed,
                     slope-risk(1.), slope-risk(.5), reverse, ~steep*vs_shared, steep*vs_shared,
                     crossed-shared, crossed-risk(policy.cross[other, block]), clipped-shared,
                     np.maximum(-vs_swap, 0.), np.maximum(vs_swap, 0.)], axis=-1).mean(0)


def aggregate(n, record, scale, high, policy):
    data = np.zeros((n, len(PATTERNS), len(METRICS)))
    if record is not None:
        dest, terms = record
        values = compare(dest, *terms, scale=scale, high=high, policy=policy)
        np.add.at(data, (dest[:, 0], dest[:, 2]), values)
    return data/(COUNT*len(RHOS)*len(AGES))


def experiment(out, records, scale, *, high):
    ends = np.cumsum([n for n, _ in records])
    cut, = np.flatnonzero(ends == len(TRAIN))
    if ends[-1] != len(TRAIN)+len(TEST):
        raise ValueError('incomplete evaluation sample')
    with open(sys.argv[5], 'w') as stream:
        policy = train(stream, records[:cut+1], scale, high)
    data = np.concatenate([aggregate(n, r, scale, high, policy) for n, r in records[cut+1:]])
    summarize(out, data, metrics=METRICS, primary_metrics=PRIMARY)


if __name__ == '__main__':
    with open(sys.argv[4]) as stream:
        high = read_high(stream)
    run([*TRAIN, *TEST], partial(experiment, high=high), batch_size=BLOCK)
