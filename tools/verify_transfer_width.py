"""Reconstruct experiment 241 with SciPy allocation and finite differences of interventions."""
from collections import defaultdict
from pathlib import Path
import sys

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.stats import rankdata

if __package__:
    from .verify_paired_width import allocate, read
else:
    from verify_paired_width import allocate, read

ROOT = Path(__file__).resolve().parents[1]
SEEDS = range(1173900, 1239436)
FIELDS = ('one_gap', 'skipped_gap', 'zero_gap', 'skipped_minus_zero', 'pre_gap',
          'one_minus_pre', 'one_slope', 'skipped_slope', 'zero_slope',
          'one_pairs', 'one_different', 'one_affected', 'one_curvature',
          'skipped_pairs', 'skipped_different', 'skipped_affected', 'skipped_curvature',
          'zero_pairs', 'zero_different', 'zero_affected', 'zero_curvature',
          'predicted_gap', 'midpoint_gap', 'own', 'exchange')


def assigned_widths(gate, group, cost):
    share = np.mean(group)
    center = (2.*rankdata(gate)-len(gate)-1.)/(len(gate)-1)
    grid = np.sort(share+min(share, 1.-share)*center)[::-1]
    matrix = cost(grid[:, None])
    i, j = linear_sum_assignment(matrix)
    widths = np.zeros_like(gate, float)
    widths[j] = grid[i]
    return widths


def direct(column, assigned, old, own, loss, forecast):
    """Fit the slope and curvature from costs at 0, 1/2, 1. No analytic derivative needed."""
    maps = np.tile(np.arange(len(own)), (3, 1))
    counts = np.zeros(3, int)
    changed = np.zeros(3, int)
    for key in np.unique(column):
        pair = np.flatnonzero(column == key)
        if len(pair) > 2:
            raise ValueError('more than two redraws')
        if len(pair) == 2 and np.count_nonzero(old[pair]) == 1:
            absent, = pair[old[pair] == 0.]
            rows = [0, 1 if assigned[absent] > 0. else 2]
            for row in rows:
                maps[row, pair] = pair[::-1]
                counts[row] += 1
                changed[row] += abs(own[pair[0]]-own[pair[1]]) > 1.e-12
    exchange = own[maps]
    half = (own+exchange)/2.
    tests = np.vstack([own, half, exchange])
    np.testing.assert_allclose(tests.sum(1), own.sum(), atol=1.e-12, rtol=0.)
    sizes = loss(tests).mean(-1)
    base = sizes[0]
    full = sizes[4:]-base
    middle = sizes[1:4]-base
    slope = 4.*middle-full
    curve = 2.*full-4.*middle
    one, skipped, zero = -full
    pre = (loss(old)-loss(old[maps[0]])).mean()
    pred = (forecast(own)-forecast(exchange[0])).mean()
    support = [x for n, c, h in zip(counts, changed, curve, strict=True) for x in (n, c, int(c > 0), h)]
    return [one, skipped, zero, skipped-zero, pre, one-pre, *slope, *support,
            pred, -middle[0], base, sizes[4]]


def row_effects(rows, threshold):
    g, p, a, c = np.array([[float(x[k]) for x in rows] for k in
                            ('gate', 'forecast_linear', 'actual_linear', 'quadratic')])
    ids = np.array([int(r['column']) for r in rows])
    draws = [int(r['draw']) for r in rows]
    if not set(draws) <= {0, 1} or len(set(zip(ids, draws))) != len(draws):
        raise ValueError('invalid or repeated draw')
    for k in np.unique(ids):
        if np.ptp(g[ids == k]):
            raise ValueError('gate differs within a pair')
    groups = g > threshold

    def forecast(w):
        return p*w+c*w*w

    assigned = assigned_widths(g, groups, forecast)
    old, own = allocate(g, threshold, p, c)
    np.testing.assert_allclose(np.where(forecast(assigned) < 0., assigned, 0.), old,
                               rtol=0., atol=1.e-13)
    stats = direct(ids, assigned, old, own, lambda w: a*w+c*w*w, forecast)
    return [int(groups.sum()), int((~groups).sum()), *stats]


def verify(folder=ROOT, seeds=SEEDS):
    cutoff, = [float(r['median']) for r in read(ROOT/'prefix_threshold.csv') if r['window'] == 'full']
    groups = defaultdict(list)
    for entry in read(folder/'transfer_width_inputs.csv'):
        groups[int(entry['seed'])].append(entry)
    paired = read(folder/'transfer_width_pairs.csv')
    header = ('seed', 'strong_rows', 'weak_rows', *FIELDS)
    ids = [int(r['seed']) for r in paired]
    if tuple(paired[0]) != header or sorted(groups) != ids or not all(k in seeds for k in ids):
        raise ValueError('different common-seed samples or labels')
    expected = np.array([row_effects(groups[k], cutoff) for k in ids])
    stored = np.array([[float(r[k]) for k in header[1:]] for r in paired])
    np.testing.assert_allclose(stored, expected, rtol=0., atol=1.e-16)
    table = read(folder/'transfer_width.csv')
    if tuple(r['metric'] for r in table) != FIELDS:
        raise ValueError('incorrect summary labels')
    n = len(ids)
    values = expected[:, 2:]
    center, se = values.mean(0), values.std(0, ddof=1)/np.sqrt(n)
    rng = np.random.default_rng(241)
    draw = np.concatenate([values[rng.choice(n, (80, n)), :9].mean(1) for _ in range(250)])
    percentile = np.quantile(draw[:, 0], [.025, .975])
    centered = abs(draw[:, 1:]-center[1:9])
    standardized = np.divide(centered, se[1:9], out=np.zeros_like(centered), where=se[1:9] > 0.)
    factor = np.quantile(standardized.max(1), .95)
    for i, entry in enumerate(table):
        np.testing.assert_array_equal([int(entry[k]) for k in ('seeds', 'common', 'strong_rows', 'weak_rows')],
                                      [len(seeds), n, *expected[:, :2].sum(0)])
        np.testing.assert_allclose([float(entry['mean']), float(entry['se'])], [center[i], se[i]],
                                   rtol=1.e-9, atol=1.e-17)
        stats = [entry[k] for k in ('lower', 'upper', 'multiplier')]
        if i == 0:
            np.testing.assert_equal((entry['scope'], stats[2]), ('primary', ''))
            np.testing.assert_allclose(list(map(float, stats[:2])), percentile, atol=1.e-17, rtol=0.)
        elif i <= 8:
            np.testing.assert_equal(entry['scope'], 'secondary')
            np.testing.assert_allclose(list(map(float, stats)),
                                       [center[i]-factor*se[i], center[i]+factor*se[i], factor],
                                       atol=1.e-17, rtol=1.e-9)
        else:
            np.testing.assert_equal((entry['scope'], stats), ('description', ['', '', '']))
    print(f'241 — verified {n} common seeds, 1 primary and 8 joint intervals, '
          f'maximum absolute paired discrepancy {abs(stored-expected).max():.3g}.')


if __name__ == '__main__':
    verify(Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT)
