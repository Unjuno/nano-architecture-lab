"""Decompose turn-veto risk and redraw value innovations at fixed adjacent cosines."""
import csv
import sys
from multiprocessing import Pool

import numpy as np

from alternating_gate import (CASES, SEEDS, STRESS, collect, contributions, masks,
                              read_scales, read_tables, schedules)
from block_fallback import statistics, sums
from block_quantize import encode, unpack
from block_scale import LENGTH, block_terms


def redraw(seed, scales, batch=8):
    paths = schedules(seed, batch)
    dots, g, power, signal = block_terms(seed, .98, paths, batch, innovation_seed=[seed, 55])
    # The iid control has no prescribed cosines, so exclude it from the paired test.
    x = statistics(dots)[0][:-1]
    record, _ = encode(x, scales, 'gain', 2)
    codes = unpack(record, 2, x.shape[-1])
    if (2*g > 1).any():
        raise ValueError('gate clipping would invalidate quadratic')
    a = sums(g*g*power)[:-1]/LENGTH
    b = sums(g*signal)[:-1]/LENGTH
    return np.stack([codes, a, b, x], axis=-1)


def repeats(scales):
    with Pool(4) as pool:
        return np.array(pool.starmap(redraw, [(seed, scales) for seed in SEEDS]))


def components(x, levels):
    code = x[..., 0].astype(int)
    m = levels[code]
    a, b = x[..., 1], x[..., 2]
    eligible, turn, _ = masks(code)
    base = m+sum(contributions(m, eligible))
    d = m+sum(contributions(m, turn))-base
    power = 2*d*a*base
    signal = -2*d*b
    quadratic = a*d*d
    return np.stack([z.sum(-1).mean(-1) for z in (power, signal, quadratic)], axis=-1)


def paired(original, repeat, levels, scales):
    first = original[:, :-1]
    np.testing.assert_array_equal(first[..., 0], repeat[..., 0])
    target = np.interp(repeat[..., 3], [-.4, 0., .4], scales[1:])
    np.testing.assert_allclose(first[..., 3], target, rtol=0, atol=1e-13)
    y = np.stack([components(x, levels) for x in (first, repeat)], axis=1)
    pairs = y.reshape(len(y), 2, -1, 2, 3).mean(3)
    return np.concatenate([pairs, pairs[:, :, :len(CASES)].mean(2, keepdims=True)], axis=2)


def moments(y):
    """Input ends in (seed, replicate, component). Pool variances across replicates."""
    p, s, q = np.moveaxis(y, -1, 0)
    linear = p+s
    total = linear+q
    def var(z):
        return z.var(axis=-2, ddof=1).mean(-1)
    def within(z):
        return ((z[..., 0]-z[..., 1])**2).mean(-1)/2
    def cov(a, b):
        return (var(a+b)-var(a)-var(b))/2
    return np.stack([var(p), var(s), cov(p, s), var(linear), var(q), cov(linear, q),
                     var(total), within(total), within(total)/var(total)], axis=-1)


def run(out, data):
    fields = ('power_var', 'signal_var', 'power_signal_cov', 'linear_var', 'quadratic_var',
              'linear_quadratic_cov', 'total_var', 'within_var', 'within_fraction')
    writer = csv.writer(out, lineterminator='\n')
    writer.writerow(['schedule', 'before', 'after', 'offset', 'linear', 'quadratic',
                     'original', 'redraw', *fields, 'fraction_low', 'fraction_high'])
    labels = [('regular', a, b, '') for a, b in CASES]
    labels.extend(('alternating', s, s, offset) for s, offset in STRESS)
    labels.append(('regular', 'all', 'all', ''))
    rng = np.random.default_rng(55)
    idx = rng.integers(len(data), size=(2000, len(data)))
    for label, y in zip(labels, np.moveaxis(data, 2, 0), strict=True):
        # Bootstrap whole seed pairs. Keep the raw ratio even when it exceeds one.
        bounds = np.quantile(moments(y[idx])[..., -1], [.025, .975])
        linear = y[..., :2].sum(-1).mean()
        quadratic = y[..., 2].mean()
        means = y.sum(-1).mean(0)
        row = [linear, quadratic, *means, *moments(y), *bounds]
        writer.writerow([*label, *[f'{v:.10g}' for v in row]])


if __name__ == '__main__':
    scales = read_scales(sys.stdin)
    with open(sys.argv[1]) as stream:
        levels = read_tables(stream)['shared', 'before']
    run(sys.stdout, paired(collect(scales), repeats(scales), levels, scales))
