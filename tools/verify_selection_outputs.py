"""Check 208 from simulated pre-clipping quantities rather than archived coefficients."""
import csv
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if not __package__:
    sys.path.insert(0, str(ROOT))
    from verify_width_outputs import assignment, rows
else:
    from .verify_width_outputs import assignment, rows

import width_selection as model


def direct(gate, group, column, lower, upper, weight, power, signal, forecast, step):
    cost, old, own = assignment(gate, group, lower, upper, weight, power, forecast, step)
    both, one = own.copy(), own.copy()
    counts, changed = [0, 0], [0, 0]
    for key in np.unique(column):
        pair = np.flatnonzero(column == key)
        if len(pair) > 2:
            raise ValueError('more than two redraws')
        if len(pair) < 2:
            continue
        positives = np.count_nonzero(old[pair] > 0.)
        if positives:
            i = 2-positives
            counts[i] += 1
            changed[i] += int(abs(own[pair[0]]-own[pair[1]]) > 1.e-12)
            (both, one)[i][pair] = own[pair[::-1]]
    swap = np.where(one != own, one, both)
    tests = np.stack([own, both, one, swap, .5*(own+swap)])
    np.testing.assert_allclose(tests.sum(1), own.sum(), rtol=0., atol=1.e-12)
    base, b, o, either, center = cost(tests, signal).mean(-1)
    predicted = cost(tests, forecast).mean(-1)
    changes = predicted[0]-predicted[[1, 2, 4]]
    support = [x for n, c in zip(counts, changed, strict=True) for x in (n, c, int(c > 0))]
    return (int(group.sum()), int((~group).sum()), base-b, base-o, base-either, base-center, b-o,
            *support, *changes, .5*(base+either)-center, base, either, center)


def compute(records, scale, seeds):
    with (ROOT / 'top_fit.csv').open() as source:
        high = model.read_high(source)
    with (ROOT / 'slope_fit.csv').open() as source:
        policy = model.read_policy(source)
    with (ROOT / 'prefix_threshold.csv').open() as source:
        threshold = model.read_thresholds(source)[0]
    return np.array(list(rows(records, scale, high, policy, threshold, seeds, evaluate=direct)))


def verify(calculated, folder=ROOT):
    with (folder / 'width_selection_pairs.csv').open() as source:
        rows = list(csv.DictReader(source))
    labels = ['seed', 'strong_rows', 'weak_rows', *model.FIELDS]
    recorded = np.array([[float(row[k]) for k in labels] for row in rows])
    np.testing.assert_array_equal(recorded[:, 0], calculated[:, 0])
    np.testing.assert_allclose(recorded, calculated, rtol=0., atol=1.e-16)
    print(f'208 — {len(rows)} common seeds, maximum absolute discrepancy in clipped output '
          f'mixing {abs(calculated-recorded).max():.3g}.')


if __name__ == '__main__':
    if len(sys.argv) != 4:
        raise SystemExit('provide phase_levels.csv block_levels.csv gain_fit.csv < tail_scale.csv')
    model.run(model.TEST, lambda out, records, scale: verify(compute(records, scale, model.TEST)),
              batch_size=model.BLOCK, evaluator=model.simulate, dataset_fn=model.dataset)
