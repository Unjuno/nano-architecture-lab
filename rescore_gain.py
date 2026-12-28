"""Re-evaluate the strong/weak decision at the frozen fitted gain."""
import csv
import sys
from functools import partial
from multiprocessing import Pool

import numpy as np

from bounded_gain import (AGES, COUNT, PATTERNS, RHOS, SEEDS, bounded_loss, calibrate,
                          check_levels, collect, contrasts, dataset, losses, read_levels,
                          read_scales, read_tables, simulate, write_report)

TEST = range(96200, 97224)
FIELDS = ('active', 'fixed', 'retained', 'removed', 'vs_fixed', 'vs_four', 'vs_none',
          'fixed_vs_none', 'fixed_vs_four', 'vs_swap', 'swap_changed', 'benefit', 'cost',
          'predicted_vs_fixed', 'actual_minus_predicted')
METRICS = (*FIELDS, 'vs_random')


def read_gain(stream):
    gain, = [float(r['scale']) for r in csv.DictReader(stream) if r['sample'] == 'all']
    if not np.isfinite(gain) or gain <= 2.25:
        raise ValueError('expected a fitted scale above the original decision boundary')
    return gain


def decisions(pred, curvature, *terms, scale):
    if len(pred) != 2 or np.any(curvature < 0):
        raise ValueError('expected paired draws with nonnegative curvature')
    full, _, lower, upper = bounded_loss(scale, *terms)
    if np.any(lower | upper):
        raise ValueError('clipping invalidates the predicted quadratic')
    weak, high = losses(pred, curvature)
    fixed = high < weak
    predicted = scale*(pred+scale*curvature)
    retained = predicted < 0
    if np.any(retained & ~fixed):
        raise ValueError('new decision must be a subset of the fixed decision')
    return fixed, retained, predicted, full


def compare(pred, curvature, *terms, scale):
    fixed, retained, predicted, full = decisions(pred, curvature, *terms, scale=scale)
    removed = fixed & ~retained
    swapped = np.where(fixed & fixed[::-1], retained[::-1], retained)
    chosen = retained*full
    previous = fixed*full
    four = fixed*bounded_loss(4., *terms)[0]
    delta = chosen-previous
    expected = removed*(-predicted)
    return np.stack([np.ones_like(pred), fixed, retained, removed, delta, chosen-four,
                     chosen, previous, previous-four, chosen-swapped*full, retained != swapped,
                     np.maximum(-delta, 0.), np.maximum(delta, 0.), expected, delta-expected],
                    axis=-1).mean(0)


def aggregate(n, record, scale):
    result = np.zeros((n, len(PATTERNS), len(METRICS)))
    if record is not None:
        dest, terms = record
        np.add.at(result[..., :-1], (dest[:, 0], dest[:, 2]), compare(*terms, scale=scale))
        def column(name):
            return result[..., FIELDS.index(name)]
        # Expected loss under uniform thinning of the original strong set.
        count = column('fixed')
        rate = np.divide(column('retained'), count, out=np.zeros_like(count), where=count > 0)
        result[..., -1] = column('vs_none')-rate*column('fixed_vs_none')
    return result/(COUNT*len(RHOS)*len(AGES))


def report(out, records, scale):
    data = np.concatenate([aggregate(n, r, scale) for n, r in records])
    write_report(out, contrasts(data), METRICS)


def run(seeds, reporter, *, batch_size=None, with_gate=False, with_windows=False, evaluator=None,
        dataset_fn=dataset):
    with open(sys.argv[1]) as stream:
        levels = read_tables(stream)['shared', 'before']
    with open(sys.argv[2]) as stream:
        codebook = read_levels(stream)
    with open(sys.argv[3]) as stream:
        scale = read_gain(stream)
    scales = read_scales(sys.stdin)
    check_levels(levels)
    training = {r: calibrate(collect(r, SEEDS, scales), levels) for r in RHOS}
    with Pool(4) as pool:
        records = []
        size = len(seeds) if batch_size is None else batch_size
        if evaluator is None:
            evaluator = partial(simulate, with_blocks=True, with_gate=with_gate, with_windows=with_windows)
        for start in range(0, len(seeds), size):
            records.extend(dataset_fn(pool, scales, levels, training, codebook,
                                      seeds[start:start+size], evaluator))
        reporter(sys.stdout, records, scale)


if __name__ == '__main__':
    run(TEST, report)
