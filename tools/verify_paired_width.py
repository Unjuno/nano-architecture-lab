"""Reconstruct experiment 196 using only archived coefficients and SciPy solvers."""
from collections import defaultdict
import csv
from pathlib import Path

import numpy as np
from scipy.optimize import brentq, linear_sum_assignment
from scipy.stats import rankdata

ROOT = Path(__file__).resolve().parents[1]
FIELDS = ('own_minus_swap', 'own', 'swap', 'predicted_gap', 'eligible_pairs',
          'different_pairs', 'affected', 'linear_gap', 'quadratic_gap')


def read(path):
    with path.open(newline='') as stream:
        return list(csv.DictReader(stream))


def allocate(gate, threshold, p, q):
    """Rank, minimize discrete cost, drop non-improvements, solve for marginal cost."""
    share = np.mean(gate > threshold)
    if not 0 < share < 1:
        raise ValueError('need both gate groups in a common seed')
    centered = (2*rankdata(gate)-len(gate)-1)/(len(gate)-1)
    budget = share+min(share, 1-share)*centered
    cost = budget[:, None]*p + budget[:, None]**2*q
    i, j = linear_sum_assignment(cost)
    old = np.zeros_like(p)
    old[j] = np.where(cost[i, j] < 0, budget[i], 0.)
    keep = old > 0
    total = old.sum()
    if keep.sum() < 2 or np.all(old[keep] == 1):
        return old, old.copy()
    if np.any(q[keep] <= 0):
        raise ValueError('positive curvature required for this independent solver')

    def width(level):
        return np.clip((level-p[keep])/(2*q[keep]), 0., 1.)

    level = brentq(lambda x: width(x).sum()-total, min(p[keep])-1e-9,
                   max((p+2*q)[keep])+1e-9, xtol=1e-30)
    new = np.zeros_like(p)
    new[keep] = width(level)
    np.testing.assert_allclose(new.sum(), total, atol=1e-10, rtol=0)
    return old, new


def evaluate(rows, threshold):
    gate, pred, actual, q = np.array([[float(r[field]) for r in rows] for field in
                                      ('gate', 'forecast_linear', 'actual_linear', 'quadratic')])
    old, own = allocate(gate, threshold, pred, q)
    histories = defaultdict(dict)
    for i, row in enumerate(rows):
        draw = int(row['draw'])
        history = histories[int(row['column'])]
        if draw not in (0, 1) or draw in history:
            raise ValueError('invalid redraw ID')
        history[draw] = i
    swap = own.copy()
    eligible = different = 0
    for pair in histories.values():
        if len(pair) == 2:
            i, j = pair[0], pair[1]
            if gate[i] != gate[j]:
                raise ValueError('mismatched gate')
            if old[i] > 0 and old[j] > 0:
                swap[i], swap[j] = own[j], own[i]
                eligible += 1
                different += int(abs(own[i]-own[j]) > 1e-12)

    def loss(weights, linear):
        return np.mean(linear*weights+q*weights**2)

    left, right = loss(own, actual), loss(swap, actual)
    first = np.mean(own*actual)-np.mean(swap*actual)
    predicted = loss(own, pred)-loss(swap, pred)
    if predicted > 1e-18:
        raise ValueError('matched swap improved on the forecast optimum')
    strong = int(np.count_nonzero(gate > threshold))
    return (strong, len(rows)-strong, left-right, left, right, predicted, eligible,
            different, int(different > 0), first, left-right-first)


def verify(folder=ROOT, seeds=range(577600, 610368)):
    threshold, = [float(r['median']) for r in read(ROOT / 'prefix_threshold.csv')
                  if r['window'] == 'full']
    data = defaultdict(list)
    for row in read(folder / 'paired_width_inputs.csv'):
        data[int(row['seed'])].append(row)
    pairs = read(folder / 'paired_width_pairs.csv')
    ids = [int(r['seed']) for r in pairs]
    if ids != sorted(data) or not all(seed in seeds for seed in ids):
        raise ValueError('invalid or missing seed')
    outputs = np.array([evaluate(data[seed], threshold) for seed in ids])
    columns = ('strong_rows', 'weak_rows', *FIELDS)
    np.testing.assert_allclose(outputs, [[float(r[c]) for c in columns] for r in pairs],
                               rtol=1e-9, atol=1e-18)
    summary = read(folder / 'paired_width.csv')
    if [r['metric'] for r in summary] != list(FIELDS):
        raise ValueError('unexpected metric list')
    counts = (len(seeds), len(ids), *outputs[:, :2].sum(0))
    for row in summary:
        np.testing.assert_array_equal(counts, [int(row[field]) for field in
                                              ('seeds', 'common', 'strong_rows', 'weak_rows')])
    values = outputs[:, 2:]
    rng = np.random.default_rng(196)
    bootstrap = np.concatenate([values[rng.choice(len(ids), (100, len(ids)))].mean(1)
                                for _ in range(200)])
    checked = np.vstack([values.mean(0), np.quantile(bootstrap, [.025, .975], axis=0)])
    np.testing.assert_allclose(checked.T, [[float(r[k]) for k in ('mean', 'lower', 'upper')]
                                           for r in summary], rtol=1e-9, atol=1e-18)
    print(f'Verified {len(ids)} common seeds, {int(sum(counts[2:]))} rows, '
          f'{len(summary)} estimates and intervals.')


if __name__ == '__main__':
    verify()
