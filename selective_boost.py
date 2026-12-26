"""Raise only the top output gain while freezing all four routing decisions."""
import numpy as np

from combined_gain import (AGES, BLOCK, COUNT, PATTERNS, RHOS, decisions, fixed_gain,
                           run, summarize)
from individual_gain import moments
from rescore_gain import bounded_loss

TEST = range(123700, 127796)
BOOST = 9/8
PRIMARY = ('vs_four', 'vs_uniform')
METRICS = (*PRIMARY, 'active', 'retained', 'boosted', 'uniform_vs_four', 'vs_three',
           'vs_shuffle', 'vs_swap', 'swap_changed', 'lower', 'upper', 'uniform_clipped',
           'benefit', 'cost', 'top_slope_before', 'top_slope_after', 'reduced_slope_before',
           'top_predicted_slope', 'reduced_predicted_slope')


def compare(groups, pred, curvature, *terms, scale):
    _, retained, _, base = decisions(pred, curvature, *terms, scale=scale)
    boosted = fixed_gain(pred, curvature, scale) == scale
    reduced = retained & ~boosted
    low = bounded_loss(7*scale/8, *terms)[0]
    high, slope, lower, upper = bounded_loss(BOOST*scale, *terms)
    # Outside the retained set every arm keeps the same gain, so its loss cancels.
    delta = boosted*(high-base)
    vs_uniform = reduced*(low-high)
    share, _ = moments(boosted.astype(float), retained, groups)
    swapped = np.where(retained & retained[::-1], boosted[::-1], boosted)
    weights, local, gain, a, b = terms
    before = (2*weights*gain*((local+scale*gain)*a-b)).sum(-1)
    predicted = pred+2*scale*curvature
    return np.stack([delta, vs_uniform, np.ones_like(pred), retained, boosted,
                     delta-vs_uniform, delta+reduced*(low-base),
                     (boosted-retained*share)*(high-low),
                     (boosted.astype(float)-swapped)*(high-low), boosted != swapped,
                     boosted & lower, boosted & upper, retained & (lower | upper),
                     np.maximum(-delta, 0.), np.maximum(delta, 0.), boosted*before,
                     boosted*slope, reduced*before, boosted*predicted, reduced*predicted],
                    axis=-1).mean(0)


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
