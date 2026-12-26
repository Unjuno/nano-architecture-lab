"""Separate selection by the derivative from assignment of a fixed 25% reduction."""
import numpy as np

from retained_gain import (AGES, COUNT, PATTERNS, RHOS, choose, contrasts, decisions,
                           fractions, moments, run, write_report)

TEST = range(101000, 102024)
METRICS = ('active', 'retained', 'reduced', 'vs_117', 'vs_random', 'vs_118',
           'random_vs_117', 'individual_vs_117', 'vs_swap', 'swap_changed',
           'predicted_vs_117', 'predicted_vs_118', 'benefit', 'cost', 'preferred',
           'preferred_vs_117', 'preferred_vs_fixed', 'preferred_vs_random')


def compare(groups, pred, curvature, *terms, scale):
    _, retained, _, full = decisions(pred, curvature, *terms, scale=scale)
    x, reduced = choose(pred, curvature, retained, scale)
    linear, q, _, _ = fractions(*terms)
    partial = .75*scale
    change = partial*(linear+partial*q)-full
    delta = reduced*change
    individual = reduced*(x*(linear+x*q)-full)
    swapped = np.where(retained & retained[::-1], reduced[::-1], reduced)
    predicted = (partial-scale)*(pred+(partial+scale)*curvature)
    preferred = reduced & (predicted < 0)

    def random_delta(mask):
        # Uniform subset with the same count in each seed and pattern.
        rate, _ = moments(mask.astype(float), retained, groups)
        return retained*rate*change

    random = random_delta(reduced)
    alternative = preferred*change
    return np.stack([np.ones_like(pred), retained, reduced, delta, delta-random,
                     delta-individual, random, individual, delta-swapped*change,
                     reduced != swapped, reduced*predicted, reduced*curvature*(x-partial)**2,
                     np.maximum(-delta, 0.), np.maximum(delta, 0.), preferred, alternative,
                     alternative-delta, alternative-random_delta(preferred)], axis=-1).mean(0)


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
