"""Fit a shared output blend and test whether clipping warrants separate block weights."""
import csv
import sys
from functools import partial

import numpy as np

from saturated_midpoint import (AGES, BLOCK, BOOST, COUNT, PATTERNS, RHOS, TEST as TRAIN,
                                bounded_change, decisions, fixed_gain, read_high, run, summarize)

TEST = range(136600, 140696)
GROUPS = ('free', 'clipped')
FIELDS = ('active', 'top', 'has_clip', 'free_delta', 'clipped_delta', 'free_gain', 'clipped_gain')
PRIMARY = ('vs_half', 'vs_high', 'split_vs_shared', 'split_vs_swapped')
METRICS = (*PRIMARY, *FIELDS, 'vs_low', 'vs_random', 'vs_high_free', 'vs_high_clipped',
           'split_vs_high', 'split_vs_half', 'split_vs_shared_free', 'split_vs_shared_clipped',
           'shared_slope', 'split_slope_free', 'split_slope_clipped')


def block_terms(pred, curvature, *terms, scale, high):
    """Sufficient statistics for any mixture of the two bounded outputs."""
    low = BOOST*scale
    if not np.isfinite(high) or high <= low:
        raise ValueError('expected ordered endpoints')
    decisions(pred, curvature, *terms, scale=scale)
    top = fixed_gain(pred, curvature, scale) == scale
    w, u, d, a, b = terms
    _, _, left = bounded_change(low, u, d)
    raw, bounded, right = bounded_change(high, u, d)
    clipped = raw != bounded
    delta = w*(right-left)*((2*u+left+right)*a-2*b)
    gain = w*a*(right-left)**2/4
    return top, clipped, delta, gain


def moments(pred, curvature, *terms, scale, high):
    top, clipped, delta, gain = block_terms(pred, curvature, *terms, scale=scale, high=high)
    w = terms[0]
    # Partition blocks before summing. A single trajectory can contain both kinds.
    parts = [top*(x*mask).sum(-1) for x in (delta, gain) for mask in (~clipped, clipped)]
    has_clip = top & (clipped & (w > 0)).any(-1)
    return np.stack([np.ones_like(pred), top, has_clip, *parts], axis=-1).mean(0)


def collect(records, seeds, scale, high):
    data = np.zeros((len(seeds), len(PATTERNS), len(FIELDS)))
    start = 0
    for n, record in records:
        if record is not None:
            dest, terms = record
            values = moments(*terms, scale=scale, high=high)
            np.add.at(data[start:start+n], (dest[:, 0], dest[:, 2]), values)
        start += n
    if start != len(seeds):
        raise ValueError('incomplete seed sample')
    return data/(COUNT*len(RHOS)*len(AGES))


def optimum(delta, gain):
    if not np.isfinite([delta, gain]).all() or np.any(gain < 0):
        raise ValueError('invalid squared error moments')
    # A flat loss selects the midpoint. A linear loss selects the better endpoint.
    r = .5-np.divide(delta, 8*gain, out=np.zeros_like(gain, dtype=float), where=gain > 0)
    return np.where(gain == 0, (1-np.sign(delta))/2, np.clip(r, 0., 1.))


def loss(r, delta, gain):
    return r*delta-4*r*(1-r)*gain


def train(out, data):
    if data.shape != (len(TRAIN), len(PATTERNS), len(FIELDS)):
        raise ValueError('incomplete training sample')
    writer = csv.writer(out, lineterminator='\n')
    writer.writerow(['sample', 'group', 'seeds', 'delta', 'gain', 'ratio', 'vs_half', 'vs_high'])
    fitted = []
    samples = [('all', data), *((f'quarter_{i}', block)
                               for i, block in enumerate(np.array_split(data, 4), 1))]
    for name, sample in samples:
        delta, gain = sample[..., 3:].mean(axis=(0, 1)).reshape(2, 2)
        for group, d, g in [('shared', delta.sum(), gain.sum()), *zip(GROUPS, delta, gain)]:
            r = float(optimum(d, g))
            value = loss(r, d, g)
            writer.writerow([name, group, len(sample), d, g, r, value-loss(.5, d, g), value-d])
            if name == 'all':
                fitted.append(r)
    return fitted[0], np.array(fitted[1:])


def compare(data, shared, split):
    delta, gain = np.split(data[..., 3:], 2, axis=-1)
    pooled = loss(shared, delta, gain)
    separate = loss(split, delta, gain)
    half = loss(.5, delta, gain)
    swapped = loss(split[..., ::-1], delta, gain)
    vs_high = pooled-delta
    vs_shared = separate-pooled
    slope = delta+4*(2*split-1)*gain

    def total(x):
        return x.sum(-1)

    return np.stack([total(pooled-half), total(vs_high), total(vs_shared),
                     total(separate-swapped), *np.moveaxis(data, -1, 0),
                     total(pooled), total(pooled-shared*delta), vs_high[..., 0], vs_high[..., 1],
                     total(separate-delta), total(separate-half), vs_shared[..., 0],
                     vs_shared[..., 1], total(delta+4*(2*shared-1)*gain),
                     slope[..., 0], slope[..., 1]], axis=-1)


def sensitivity(out, training, test, draws=20000, batch=256):
    """Resample the two seed pools independently, refitting only the blend ratios."""
    fit_rng, eval_rng = [np.random.default_rng(s) for s in np.random.SeedSequence(128).spawn(2)]

    def resample(rng, data, size):
        n = len(data)
        counts = rng.multinomial(n, np.full(n, 1/n), size=size)
        return (counts @ data.reshape(n, -1)/n).reshape(size, *data.shape[1:])

    stats = training[..., 3:].mean(1)
    rows = []
    for start in range(0, draws, batch):
        size = min(batch, draws-start)
        d, g = np.split(resample(fit_rng, stats, size), 2, axis=-1)
        common = optimum(d.sum(-1), g.sum(-1))
        split = optimum(d, g)
        values = compare(resample(eval_rng, test, size), common[:, None, None], split[:, None, :])
        rows.append(np.column_stack([common, split, values[..., :len(PRIMARY)].reshape(size, -1)]))
    labels = [('fit', k) for k in ('shared', *GROUPS)]
    labels.extend((p, k) for p in PATTERNS for k in PRIMARY)
    writer = csv.writer(out, lineterminator='\n')
    writer.writerow(['pattern', 'metric', 'p025', 'median', 'p975', 'at_zero', 'at_one'])
    for (p, k), x in zip(labels, np.concatenate(rows).T, strict=True):
        bounds = ((x == 0).mean(), (x == 1).mean()) if p == 'fit' else ('', '')
        writer.writerow([p, k, *np.quantile(x, [.025, .5, .975]), *bounds])


def experiment(out, records, scale, *, high):
    boundary = np.cumsum([n for n, _ in records])
    cut, = np.flatnonzero(boundary == len(TRAIN))
    training = collect(records[:cut+1], TRAIN, scale, high)
    with open(sys.argv[5], 'w') as stream:
        shared, split = train(stream, training)
    test = collect(records[cut+1:], TEST, scale, high)
    summarize(out, compare(test, shared, split), metrics=METRICS, primary_metrics=PRIMARY)
    with open(sys.argv[6], 'w') as stream:
        sensitivity(stream, training, test)


if __name__ == '__main__':
    with open(sys.argv[4]) as stream:
        high = read_high(stream)
    run([*TRAIN, *TEST], partial(experiment, high=high), batch_size=BLOCK)
