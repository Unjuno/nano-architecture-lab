"""Halve each reduction towards the predicted minimum, keeping the chosen cases fixed."""
import numpy as np

from replicate_gain import BLOCK, summarize
from retained_gain import (AGES, COUNT, PATTERNS, RHOS, choose, decisions, fractions, run)

TEST = range(106500, 110596)
PRIMARY = ('vs_full', 'vs_individual')
METRICS = (*PRIMARY, 'active', 'retained', 'reduced', 'individual_vs_full',
           'curvature_gain', 'slope_full', 'slope_individual', 'beats_both',
           'benefit', 'cost', 'individual_benefit', 'individual_cost',
           'benefit_removed', 'cost_removed', 'predicted_vs_full', 'predicted_vs_individual')


def compare(pred, curvature, *terms, scale):
    _, retained, _, full = decisions(pred, curvature, *terms, scale=scale)
    x, reduced = choose(pred, curvature, retained, scale)
    linear, q, _, _ = fractions(*terms)
    # Each contrast is zero outside the newly reduced set. In particular the
    # disputed cases from experiment 117 retain their own gains in all arms.
    def change(t):
        return reduced*(t*(linear+t*q)-full)

    individual = change(x)
    half = change((scale+x)/2)
    h = x-scale
    bonus = q*h*h/4
    np.testing.assert_allclose(half, individual/2-bonus, atol=1e-15, rtol=1e-10)
    slope = h*(linear+2*q*scale)
    benefit, cost = np.maximum(-half, 0.), np.maximum(half, 0.)
    old_benefit, old_cost = np.maximum(-individual, 0.), np.maximum(individual, 0.)
    expected = curvature*h*h/4
    return np.stack([half, half-individual, np.ones_like(pred), retained, reduced, individual,
                     bonus, slope, slope+8*bonus, half < np.minimum(0., individual),
                     benefit, cost, old_benefit, old_cost, old_benefit-benefit, old_cost-cost,
                     -3*expected, expected], axis=-1).mean(0)


def aggregate(n, record, scale):
    result = np.zeros((n, len(PATTERNS), len(METRICS)))
    if record is not None:
        dest, terms = record
        np.add.at(result, (dest[:, 0], dest[:, 2]), compare(*terms, scale=scale))
    return result/(COUNT*len(RHOS)*len(AGES))


def report(out, records, scale):
    if sum(n for n, _ in records) != len(TEST):
        raise ValueError('expected all 4096 evaluation seeds')
    data = np.concatenate([aggregate(n, r, scale) for n, r in records])
    summarize(out, data, metrics=METRICS, primary_metrics=PRIMARY)


if __name__ == '__main__':
    run(TEST, report, batch_size=BLOCK)
