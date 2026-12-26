"""Replicate halfway reductions and compare with 7/8 gain on identical cases."""
import numpy as np

from half_reduction import (AGES, BLOCK, COUNT, PATTERNS, RHOS, choose, decisions,
                            fractions, run, summarize)
from individual_gain import moments

TEST = range(110800, 114896)
PRIMARY = ('vs_full', 'vs_fixed')
METRICS = (*PRIMARY, 'active', 'retained', 'reduced', 'gain_sum', 'fixed_vs_full',
           'vs_mean', 'mean_vs_fixed', 'vs_shuffle', 'shuffle_vs_mean',
           'below', 'above', 'below_vs_fixed', 'above_vs_fixed',
           'predicted_vs_fixed', 'residual_vs_fixed', 'benefit', 'cost')


def compare(groups, pred, curvature, *terms, scale):
    _, retained, _, _ = decisions(pred, curvature, *terms, scale=scale)
    x, reduced = choose(pred, curvature, retained, scale)
    mid = (scale+x)/2
    fixed = .875*scale
    linear, q, _, _ = fractions(*terms)

    def diff(t, ref):
        return reduced*(t-ref)*(linear+(t+ref)*q)

    vs_fixed = diff(mid, fixed)
    predicted = reduced*(mid-fixed)*(pred+(mid+fixed)*curvature)
    below = reduced & (mid < fixed)
    above = reduced & (mid > fixed)
    # Preserve the empirical distribution of gains within each seed and pattern.
    mean, second = moments(mid, reduced, groups)
    vs_mean = diff(mid, mean)
    shuffle_cost = reduced*q*np.maximum(second-mean**2, 0.)
    return np.stack([diff(mid, scale), vs_fixed, np.ones_like(pred), retained, reduced,
                     reduced*mid, diff(fixed, scale), vs_mean, diff(mean, fixed),
                     vs_mean-shuffle_cost, shuffle_cost, below, above, below*vs_fixed,
                     above*vs_fixed, predicted, vs_fixed-predicted,
                     np.maximum(-vs_fixed, 0.), np.maximum(vs_fixed, 0.)], axis=-1).mean(0)


def aggregate(n, record, scale):
    result = np.zeros((n, len(PATTERNS), len(METRICS)))
    if record is not None:
        dest, terms = record
        groups = dest[:, 0]*len(PATTERNS)+dest[:, 2]
        values = compare(groups, *terms, scale=scale)
        np.add.at(result, (dest[:, 0], dest[:, 2]), values)
    return result/(COUNT*len(RHOS)*len(AGES))


def report(out, records, scale):
    if sum(n for n, _ in records) != len(TEST):
        raise ValueError('expected all 4096 evaluation seeds')
    data = np.concatenate([aggregate(n, r, scale) for n, r in records])
    summarize(out, data, metrics=METRICS, primary_metrics=PRIMARY)


if __name__ == '__main__':
    run(TEST, report, batch_size=BLOCK)
