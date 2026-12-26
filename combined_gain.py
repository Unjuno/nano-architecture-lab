"""Cross the disputed and retained gain policies on disjoint sets of readouts."""
import numpy as np

from half_reduction import (AGES, BLOCK, COUNT, PATTERNS, RHOS, choose, decisions,
                            fractions, run, summarize)
from individual_gain import select
from rescore_gain import losses

TEST = range(115100, 119196)
PRIMARY = ('fixed_fixed_vs_114', 'fixed_fixed_vs_115')
METRICS = (*PRIMARY, 'active', 'off', 'disputed', 'reduced', 'full',
           'individual_fixed_vs_114', 'individual_fixed_vs_115',
           'fixed_individual_vs_114', 'fixed_individual_vs_115',
           'individual_individual_vs_114', 'individual_individual_vs_115',
           'fixed_fixed_vs_individual_individual', 'fix_disputed', 'fix_reduced',
           'disputed_vs_full', 'disputed_vs_stop', 'reduced_vs_full',
           'fixed_fixed_vs_none', 'fixed_fixed_vs_swap')


def fixed_gain(pred, curvature, scale):
    """Four possible gains, using predictions alone and no per-series division."""
    if not np.isfinite(scale) or scale <= 2.25 or np.any(curvature < 0):
        raise ValueError('expected fitted scale above 2.25 and nonnegative curvature')
    weak, high = losses(pred, curvature)
    disputed_gain = (1.125+scale/2)/2
    return np.select([high >= weak, pred+scale*curvature >= 0, pred+2*scale*curvature > 0],
                     [0., disputed_gain, .875*scale], default=scale)


def compare(pred, curvature, *terms, scale):
    original, retained, _, full_loss = decisions(pred, curvature, *terms, scale=scale)
    disputed = original & ~retained
    low = select(pred, curvature, disputed, scale)
    vertex, reduced = choose(pred, curvature, retained, scale)
    mid = (scale+vertex)/2
    ff = fixed_gain(pred, curvature, scale)
    # First policy: disputed. Second policy: retained but reduced.
    variable_fixed = np.where(disputed, low, ff)
    fixed_variable = np.where(reduced, mid, ff)
    both = np.where(reduced, mid, variable_fixed)
    linear, q, _, _ = fractions(*terms)

    def loss(t):
        return t*(linear+t*q)

    full = loss(scale)
    np.testing.assert_allclose(full, full_loss, rtol=1e-10, atol=1e-15)
    base, updated = original*full, retained*full
    y, vf, fv, vv = map(loss, (ff, variable_fixed, fixed_variable, both))
    return np.stack([y-base, y-updated, np.ones_like(pred), ~original, disputed, reduced,
                     retained & ~reduced, vf-base, vf-updated, fv-base, fv-updated,
                     vv-base, vv-updated, y-vv, y-vf, y-fv, disputed*(y-full), disputed*y,
                     reduced*(y-full), y, y-loss(ff[::-1])], axis=-1).mean(0)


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
