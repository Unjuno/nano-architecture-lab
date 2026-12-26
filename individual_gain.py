"""Minimize predicted output loss inside the disputed gain band."""
import numpy as np

from gain_fraction import fractions
from rescore_gain import (AGES, COUNT, PATTERNS, RHOS, contrasts, decisions, run, write_report)

TEST = range(98600, 99624)
METRICS = ('active', 'changed', 'gain_sum', 'gain_square_sum', 'vs_stop', 'vs_half',
           'vs_full', 'vs_constant', 'vs_mean', 'vs_permutation', 'permutation_vs_mean',
           'predicted_vs_stop', 'predicted_vs_half', 'residual_vs_stop', 'residual_vs_half',
           'benefit', 'cost', 'beats_both')


def select(pred, curvature, changed, scale):
    if np.any(changed & (curvature <= 0)):
        raise ValueError('disputed decisions require positive curvature')
    x = np.divide(-pred, 2*curvature, out=np.zeros_like(pred, dtype=float), where=changed)
    if np.any(changed & ((x < 1.125-1e-12) | (x > scale/2+1e-12))):
        raise ValueError('predicted minimum outside decision band')
    return x


def moments(x, changed, groups):
    """First and second gain moments within each seed and pattern, pooling both draws."""
    _, idx = np.unique(groups, return_inverse=True)
    count = np.bincount(idx, weights=changed.sum(0))
    def average(values):
        total = np.bincount(idx, weights=(values*changed).sum(0))
        return np.divide(total, count, out=np.zeros_like(total), where=count > 0)[idx]
    return average(x), average(x*x)


def compare(groups, pred, curvature, *terms, scale):
    fixed, retained, _, full = decisions(pred, curvature, *terms, scale=scale)
    changed = fixed & ~retained
    x = select(pred, curvature, changed, scale)
    mean, second = moments(x, changed, groups)
    # decisions() verifies that no block clips at full scale or below.
    linear, q, _, _ = fractions(*terms)
    def loss(t):
        return changed*t*(linear+t*q)

    chosen = loss(x)
    half = loss(scale/2)
    constant = loss((1.125+scale/2)/2)
    pooled = loss(mean)
    shuffled = changed*(mean*linear+second*q)
    predicted = -curvature*x*x
    predicted_half_delta = -changed.astype(float)*curvature*(x-scale/2)**2
    return np.stack([np.ones_like(pred), changed, x, x*x, chosen, chosen-half,
                     chosen-changed*full, chosen-constant, chosen-pooled, chosen-shuffled,
                     shuffled-pooled, predicted, predicted_half_delta, chosen-predicted,
                     chosen-half-predicted_half_delta, np.maximum(-chosen, 0.),
                     np.maximum(chosen, 0.), changed & (chosen < np.minimum(0., half))],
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
