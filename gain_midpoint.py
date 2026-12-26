"""Halve the fitted gain only where the two endpoint decisions differ."""
import numpy as np

from rescore_gain import (AGES, COUNT, PATTERNS, RHOS, bounded_loss, contrasts,
                          decisions, run, write_report)

TEST = range(97400, 98424)
FIELDS = ('active', 'fixed', 'retained', 'changed', 'vs_fixed', 'vs_updated', 'vs_coin',
          'vs_four', 'vs_none', 'vs_swap', 'swap_changed', 'all_half_vs_fixed',
          'half_gap', 'curvature_gain', 'vs_best_endpoint', 'beats_both', 'updated_vs_fixed')
METRICS = (*FIELDS, 'vs_random')


def compare(pred, curvature, *terms, scale):
    fixed, retained, _, full = decisions(pred, curvature, *terms, scale=scale)
    changed = fixed & ~retained
    half = bounded_loss(scale/2, *terms)[0]
    four = bounded_loss(4., *terms)[0]
    chosen = retained*full+changed*half
    swapped = np.where(fixed & fixed[::-1], changed[::-1], changed)
    gap = changed*full/2
    weights, _, gain, a, _ = terms
    bonus = changed*(scale/2)**2*(weights*gain**2*a).sum(-1)
    coin = changed*(half-full/2)
    np.testing.assert_allclose(coin, -bonus, rtol=1e-10, atol=1e-15)
    return np.stack([np.ones_like(pred), fixed, retained, changed, changed*(half-full),
                     changed*half, coin, chosen-fixed*four, chosen,
                     chosen-np.where(swapped, half, fixed*full), changed != swapped,
                     fixed*(half-full), gap, bonus, changed*(half-np.minimum(full, 0.)),
                     changed & (half < np.minimum(full, 0.)), changed*(-full)],
                    axis=-1).mean(0)


def aggregate(n, record, scale):
    result = np.zeros((n, len(PATTERNS), len(METRICS)))
    if record is not None:
        dest, terms = record
        np.add.at(result[..., :-1], (dest[:, 0], dest[:, 2]), compare(*terms, scale=scale))
        def column(name):
            return result[..., FIELDS.index(name)]
        # Same number halved, uniformly sampled among fixed strong cases in each cell.
        count = column('fixed')
        rate = np.divide(column('changed'), count, out=np.zeros_like(count), where=count > 0)
        result[..., -1] = column('vs_fixed')-rate*column('all_half_vs_fixed')
    return result/(COUNT*len(RHOS)*len(AGES))


def report(out, records, scale):
    data = np.concatenate([aggregate(n, r, scale) for n, r in records])
    write_report(out, contrasts(data), METRICS)


if __name__ == '__main__':
    run(TEST, report)
