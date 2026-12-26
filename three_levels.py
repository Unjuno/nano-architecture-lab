"""Remove the intermediate strong gain and test where its selection matters."""
import csv
import sys
from functools import partial

import numpy as np

from combined_gain import (AGES, BLOCK, COUNT, PATTERNS, RHOS, decisions, fixed_gain,
                           fractions, losses, run, summarize)
from individual_gain import moments

TEST = range(119400, 123496)
PRIMARY = ('four_vs_three', 'four_vs_114', 'four_vs_115')
METRICS = (*PRIMARY, 'active', 'off', 'disputed', 'reduced', 'full', 'three_vs_114',
           'three_vs_115', 'four_vs_pooled', 'pooled_vs_three', 'four_vs_random',
           'random_vs_three', 'four_vs_swap', 'swap_changed', 'benefit', 'cost',
           'predicted_vs_three', 'residual_vs_three')


def reduction_rate(stream):
    """Pool the two patterns' retained counts from 123 without using its losses."""
    counts = {}
    for row in csv.DictReader(stream):
        key = row['pattern'], row['metric']
        if key[0] in PATTERNS and key[1] in ('full', 'reduced'):
            if key in counts:
                raise ValueError('duplicate frequency')
            counts[key] = float(row['mean'])
    if (len(counts) != 2*len(PATTERNS) or
            not all(0 <= v <= 1 for v in counts.values()) or not sum(counts.values())):
        raise ValueError('invalid retained frequencies')
    return sum(counts[p, 'reduced'] for p in PATTERNS)/sum(counts.values())


def three_gain(pred, curvature, scale):
    """Keep the disputed band but use full gain on all retained strong cases."""
    weak, high = losses(pred, curvature)
    return np.select([high >= weak, pred+scale*curvature >= 0],
                     [0., (1.125+scale/2)/2], default=scale)


def compare(groups, pred, curvature, *terms, scale, rate):
    original, retained, _, full = decisions(pred, curvature, *terms, scale=scale)
    four = fixed_gain(pred, curvature, scale)
    three = three_gain(pred, curvature, scale)
    reduced = retained & (four < scale)
    linear, q, _, _ = fractions(*terms)

    def loss(t):
        return t*(linear+t*q)

    y = loss(four)
    z = loss(three)
    delta = y-z
    # Match the mean retained gain on 123, independently of the current draws.
    pooled = np.where(retained, scale*(1-rate/8), three)
    probability, _ = moments(reduced.astype(float), retained, groups)
    change = loss(.875*scale)-loss(scale)
    random = retained*probability*change
    swapped = np.where(retained & retained[::-1], reduced[::-1], reduced)
    predicted = (four-three)*(pred+(four+three)*curvature)
    return np.stack([delta, y-original*full, y-retained*full, np.ones_like(pred),
                     ~original, original & ~retained, reduced, retained & ~reduced,
                     z-original*full, z-retained*full, y-loss(pooled), loss(pooled)-z,
                     delta-random, random, delta-swapped*change, swapped != reduced,
                     np.maximum(-delta, 0.), np.maximum(delta, 0.), predicted, delta-predicted],
                    axis=-1).mean(0)


def aggregate(n, record, scale, rate):
    result = np.zeros((n, len(PATTERNS), len(METRICS)))
    if record is not None:
        dest, terms = record
        groups = dest[:, 0]*len(PATTERNS)+dest[:, 2]
        values = compare(groups, *terms, scale=scale, rate=rate)
        np.add.at(result, (dest[:, 0], dest[:, 2]), values)
    return result/(COUNT*len(RHOS)*len(AGES))


def report(out, records, scale, *, rate):
    if sum(n for n, _ in records) != len(TEST):
        raise ValueError('expected all 4096 evaluation seeds')
    data = np.concatenate([aggregate(n, r, scale, rate) for n, r in records])
    summarize(out, data, metrics=METRICS, primary_metrics=PRIMARY)


if __name__ == '__main__':
    with open(sys.argv[4]) as stream:
        rate = reduction_rate(stream)
    run(TEST, partial(report, rate=rate), batch_size=BLOCK)
