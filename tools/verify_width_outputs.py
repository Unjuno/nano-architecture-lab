"""Verify 196 directly in clipped output coordinates, before reducing each row to costs."""
import csv
from pathlib import Path
import sys

import numpy as np
from scipy.optimize import brentq, linear_sum_assignment
from scipy.stats import rankdata

ROOT = Path(__file__).resolve().parents[1]
if not __package__:
    sys.path.insert(0, str(ROOT))

import paired_width as model


def changes(widths, lower, upper, weight, power, signal, step):
    """Change relative to the high output. The target's squared norm cancels."""
    t = step*np.asarray(widths)[..., None]
    mixed = (1-t)*upper+t*lower

    def score(y):
        return (weight*y*(power*y-2*signal)).sum(-1)

    return (score(mixed)-score(upper))/weight.sum(-1)


def assignment(gate, group, lower, upper, weight, power, forecast, step):
    fraction = group.mean()
    n = len(gate)
    ranks = (2*rankdata(gate)-n-1)/(n-1)
    widths = np.sort(fraction+min(fraction, 1-fraction)*ranks)[::-1]
    np.testing.assert_allclose(widths.sum(), group.sum(), atol=1e-13, rtol=0.)

    def cost(amount, target):
        return changes(amount, lower, upper, weight, power, target, step)

    matrix = cost(widths[:, None], forecast)
    i, j = linear_sum_assignment(matrix)
    old = np.zeros(n)
    old[j] = np.where(matrix[i, j] < 0., widths[i], 0.)
    keep = old > 0.
    own = old.copy()
    if keep.sum() > 1 and old.sum() < keep.sum():
        shift = step*(lower-upper)
        p = (2*weight*shift*(power*upper-forecast)).sum(-1)/weight.sum(-1)
        q = (weight*power*shift**2).sum(-1)/weight.sum(-1)
        if np.any(q[keep] <= 0):
            raise ArithmeticError('unexpected non-positive curvature')

        def budget(level):
            return np.clip((level-p[keep])/(2*q[keep]), 0., 1.)

        root = brentq(lambda level: budget(level).sum()-old.sum(),
                      min(p[keep])-1e-9, max((p+2*q)[keep])+1e-9, xtol=1e-30)
        own[keep] = budget(root)
    np.testing.assert_allclose(old.sum(), own.sum(), rtol=0., atol=1e-10)
    return cost, old, own


def direct(gate, group, column, lower, upper, weight, power, signal, forecast, step):
    cost, old, own = assignment(gate, group, lower, upper, weight, power, forecast, step)
    keep = old > 0.
    swap = own.copy()
    pairs = different = 0
    for key in np.unique(column):
        selected = np.flatnonzero((column == key) & keep)
        if len(selected) > 2:
            raise ValueError('unexpected number of matching rows')
        if len(selected) == 2:
            swap[selected] = own[selected[::-1]]
            pairs += 1
            different += int(abs(np.diff(own[selected])[0]) > 1e-12)
    first, second = [cost(v, signal).mean() for v in (own, swap)]
    half = cost(own/2, signal).mean()-cost(swap/2, signal).mean()
    predicted = cost(own, forecast).mean()-cost(swap, forecast).mean()
    quadratic = 2*(first-second-2*half)
    return (first-second, first, second, predicted, pairs, different,
            int(different > 0), first-second-quadratic, quadratic)


def rows(records, scale, high, policy, threshold, seeds, *, evaluate=direct):
    cutoff, base, ratios = policy
    step = 1-(base+ratios[1])/2
    start = 0
    for n, record in records:
        if record is not None:
            dest, (p, c, w, u, d, a, target, gate, estimate) = record
            low, top = [np.clip(u+v*d, 0, 2) for v in (1.125*scale, high)]
            weight = w*(top == u+high*d)
            keep = ((p+scale*c < 0) & (-(p+2*scale*c) > cutoff)
                    & (dest[:, 1] == 0) & (dest[:, 2] == 1) & ((weight*a).sum(-1) > 0))
            for index in range(n):
                used = keep & (dest[:, 0] == index)
                _, cols = np.nonzero(used)
                gates = gate[0, cols]
                group = gates > threshold
                if group.any() and not group.all():
                    stats = evaluate(gates, group, cols, low[cols], top[cols], weight[cols],
                                     a[used], target[used], estimate[used], step)
                    yield seeds[start+index], *stats
        start += n
    if start != len(seeds):
        raise ValueError('incomplete simulation')


def verify(records, scale, folder=ROOT, seeds=model.TEST):
    with (ROOT / 'top_fit.csv').open() as f:
        high = model.read_high(f)
    with (ROOT / 'slope_fit.csv').open() as f:
        policy = model.read_policy(f)
    with (ROOT / 'prefix_threshold.csv').open() as f:
        threshold = model.read_thresholds(f)[0]
    observed = np.array(list(rows(records, scale, high, policy, threshold, seeds)))
    with (folder / 'paired_width_pairs.csv').open() as f:
        pairs = list(csv.DictReader(f))
    np.testing.assert_array_equal(observed[:, 0], [int(row['seed']) for row in pairs])
    reported = np.array([[float(row[k]) for k in model.METRICS] for row in pairs])
    np.testing.assert_allclose(observed[:, 1:], reported, rtol=0., atol=1e-16)
    gaps = observed[:, 1]
    draws = np.random.default_rng(196).choice(gaps, (20000, len(gaps))).mean(1)
    expected = [gaps.mean(), *np.quantile(draws, [.025, .975])]
    with (folder / 'paired_width.csv').open() as f:
        summary = next(csv.DictReader(f))
    np.testing.assert_allclose(expected, [float(summary[k]) for k in ('mean', 'lower', 'upper')],
                               rtol=0., atol=1e-16)
    print(f'196 — {len(gaps)} seeds, maximum absolute discrepancy in direct output mixing '
          f'{abs(observed[:, 1:]-reported).max():.3g}.')


if __name__ == '__main__':
    if len(sys.argv) != 4:
        raise SystemExit('provide phase_levels.csv block_levels.csv gain_fit.csv < tail_scale.csv')
    model.run(model.TEST, lambda out, records, scale: verify(records, scale),
              batch_size=model.BLOCK, evaluator=model.simulate, dataset_fn=model.dataset)
