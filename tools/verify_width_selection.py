"""Check 208 using independent assignment and direct differences of complete losses."""
from collections import defaultdict
from pathlib import Path

import numpy as np

if __package__:
    from .verify_paired_width import allocate, read
else:
    from verify_paired_width import allocate, read

ROOT = Path(__file__).resolve().parents[1]
SEEDS = range(724000, 789536)


def row_effects(rows, threshold):
    gates, forecast, actual, curvature = np.array(
        [[float(row[name]) for row in rows] for name in
         ('gate', 'forecast_linear', 'actual_linear', 'quadratic')])
    old, t = allocate(gates, threshold, forecast, curvature)
    by_key = defaultdict(dict)
    for i, entry in enumerate(rows):
        draw = int(entry['draw'])
        history = by_key[int(entry['column'])]
        if draw in history or draw not in (0, 1):
            raise ValueError('invalid redraw ID')
        history[draw] = i
    selected = {1: t.copy(), 2: t.copy()}
    counts = {1: 0, 2: 0}
    different = counts.copy()
    for pair in by_key.values():
        if len(pair) < 2:
            continue
        a, b = pair[0], pair[1]
        np.testing.assert_equal(gates[a], gates[b])
        kind = int(old[a] > 0)+int(old[b] > 0)
        if kind:
            counts[kind] += 1
            different[kind] += int(abs(t[a]-t[b]) > 1e-12)
            selected[kind][[a, b]] = t[[b, a]]
    swap = np.where(selected[1] != t, selected[1], selected[2])
    center = (t+swap)/2
    for trial in [*selected.values(), swap, center]:
        np.testing.assert_allclose(t.sum(), trial.sum(), rtol=0., atol=1e-12)

    def total(width, signal=actual):
        return np.mean(width*signal+width**2*curvature)

    own, exchanged, half = total(t), total(swap), total(center)
    gaps = [own-total(selected[j]) for j in (2, 1)]
    pred = [total(t, forecast)-total(x, forecast) for x in (selected[2], selected[1], center)]
    details = [x for j in (2, 1) for x in (counts[j], different[j], int(different[j] > 0))]
    strong = (gates > threshold).sum()
    return [strong, len(gates)-strong, *gaps, own-exchanged, own-half, gaps[1]-gaps[0],
            *details, *pred, .5*(own+exchanged)-half, own, exchanged, half]


def verify(folder=ROOT, seeds=SEEDS):
    threshold, = [float(r['median']) for r in read(ROOT / 'prefix_threshold.csv')
                  if r['window'] == 'full']
    grouped = defaultdict(list)
    for r in read(folder / 'width_selection_inputs.csv'):
        grouped[int(r['seed'])].append(r)
    paired = read(folder / 'width_selection_pairs.csv')
    ids = [int(r['seed']) for r in paired]
    if ids != sorted(grouped) or not all(i in seeds for i in ids):
        raise ValueError('invalid evaluation IDs')
    reference = np.array([row_effects(grouped[k], threshold) for k in ids])
    actual = np.array([[float(x) for x in list(r.values())[1:]] for r in paired])
    np.testing.assert_allclose(reference, actual, rtol=1e-9, atol=1e-18)
    rows = read(folder / 'width_selection.csv')
    n = len(ids)
    columns = reference[:, 2:]
    center, se = columns.mean(0), columns.std(0, ddof=1)/np.sqrt(n)
    rng = np.random.default_rng(208)
    resampled = np.concatenate([columns[rng.choice(n, (80, n)), :5].mean(1) for _ in range(250)])
    quantiles = np.quantile(resampled[:, 0], [.025, .975])
    ratio = abs(resampled[:, 1:5]-center[1:5])/se[1:5]
    factor = np.percentile(ratio.max(1), 95)
    if [r['metric'] for r in rows] != list(paired[0])[3:]:
        raise ValueError('summary and per-seed columns disagree')
    for i, row in enumerate(rows):
        np.testing.assert_array_equal([int(row[k]) for k in ('seeds', 'common', 'strong_rows', 'weak_rows')],
                                      [len(seeds), n, *reference[:, :2].sum(0)])
        np.testing.assert_allclose([float(row['mean']), float(row['se'])], [center[i], se[i]],
                                   atol=1e-18, rtol=1e-9)
        comparable = [row[k] for k in ('lower', 'upper', 'multiplier')]
        if i == 0:
            np.testing.assert_equal((row['scope'], comparable[-1]), ('primary', ''))
            np.testing.assert_allclose(list(map(float, comparable[:2])), quantiles,
                                       atol=1e-18, rtol=1e-9)
        elif i < 5:
            np.testing.assert_equal(row['scope'], 'secondary')
            np.testing.assert_allclose(list(map(float, comparable)),
                                       [center[i]-factor*se[i], center[i]+factor*se[i], factor],
                                       rtol=1e-9, atol=1e-18)
        else:
            np.testing.assert_equal((row['scope'], comparable), ('description', ['', '', '']))
    print(f'208 — verified {n} common seeds, the primary interval and four joint intervals.')


if __name__ == '__main__':
    verify()
