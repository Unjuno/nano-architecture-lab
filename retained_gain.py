"""Extend predicted gain minimization to cases retained by both classifiers."""
import numpy as np

from individual_gain import (AGES, COUNT, PATTERNS, RHOS, contrasts, decisions, fractions,
                             moments, run, select, write_report)

TEST = range(99800, 100824)
METRICS = ('active', 'disputed', 'retained', 'reduced', 'gain_sum', 'gain_square_sum',
           'vs_117', 'vs_114', 'vs_115', 'prior_vs_114', 'vs_mean', 'vs_shuffle_reduced',
           'vs_shuffle_retained', 'shuffle_reduced_vs_retained', 'predicted_vs_117',
           'actual_minus_predicted', 'benefit', 'cost', 'slope_at_choice')


def choose(pred, curvature, retained, scale):
    """Keep full gain when the predicted derivative at the cap is nonpositive."""
    reduced = retained & (pred+2*scale*curvature > 0)
    x = np.divide(-pred, 2*curvature, where=reduced,
                  out=np.full_like(pred, scale, dtype=float))
    return x, reduced


def compare(groups, pred, curvature, *terms, scale):
    fixed, retained, _, full = decisions(pred, curvature, *terms, scale=scale)
    disputed = fixed & ~retained
    prior = select(pred, curvature, disputed, scale)
    x, reduced = choose(pred, curvature, retained, scale)
    linear, q, _, _ = fractions(*terms)

    def loss(t):
        return t*(linear+t*q)

    # Permute only within a seed and pattern. Keep all other cases unchanged.
    def controls(mask):
        mean, second = moments(x, mask, groups)
        return mask*(loss(x)-loss(mean)), mask*(loss(x)-mean*linear-second*q)

    vs_mean, vs_reduced = controls(reduced)
    _, vs_retained = controls(retained)
    delta = reduced*(loss(x)-full)
    prior_delta = loss(prior)-disputed*full
    predicted = -curvature*(x-scale)**2
    return np.stack([np.ones_like(pred), disputed, retained, reduced, reduced*x, reduced*x*x,
                     delta, delta+prior_delta, delta+loss(prior), prior_delta, vs_mean,
                     vs_reduced, vs_retained, vs_retained-vs_reduced, predicted, delta-predicted,
                     np.maximum(-delta, 0.), np.maximum(delta, 0.), reduced*(linear+2*q*x)],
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
    data = np.concatenate([aggregate(n, r, scale) for n, r in records])
    write_report(out, contrasts(data), METRICS)


if __name__ == '__main__':
    run(TEST, report)
