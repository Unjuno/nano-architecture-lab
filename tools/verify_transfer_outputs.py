"""Recompute 241 from directly mixed, clipped outputs and the original six-seed sampler."""
import csv
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if not __package__:
    sys.path.insert(0, str(ROOT))
    from verify_width_outputs import assignment, rows
    from verify_transfer_width import FIELDS, SEEDS, assigned_widths, direct as contrast
else:
    from .verify_width_outputs import assignment, rows
    from .verify_transfer_width import FIELDS, SEEDS, assigned_widths, direct as contrast

import paired_width as model


def direct(gate, group, column, lower, upper, weight, power, signal, forecast, step):
    cost, old, own = assignment(gate, group, lower, upper, weight, power, forecast, step)

    def estimated(x):
        return cost(x, forecast)

    assigned = assigned_widths(gate, group, estimated)
    effect = contrast(column, assigned, old, own, lambda x: cost(x, signal), estimated)
    return (int(group.sum()), int((~group).sum()), *effect)


def compute(records, scale, seeds):
    with (ROOT/'top_fit.csv').open() as source:
        high = model.read_high(source)
    with (ROOT/'slope_fit.csv').open() as source:
        policy = model.read_policy(source)
    with (ROOT/'prefix_threshold.csv').open() as source:
        threshold = model.read_thresholds(source)[0]
    return np.array(list(rows(records, scale, high, policy, threshold, seeds, evaluate=direct)))


def verify(computed, folder=ROOT):
    with (folder/'transfer_width_pairs.csv').open() as stream:
        pairs = list(csv.DictReader(stream))
    names = ['seed', 'strong_rows', 'weak_rows', *FIELDS]
    result = np.array([[float(r[k]) for k in names] for r in pairs])
    np.testing.assert_array_equal(result[:, 0], computed[:, 0])
    np.testing.assert_allclose(result, computed, atol=1.e-16, rtol=0.)
    print(f'241 — {len(result)} common seeds, maximum discrepancy in clipped output '
          f'mixing {abs(result-computed).max():.3g}.')


if __name__ == '__main__':
    if len(sys.argv) != 4:
        raise SystemExit('provide phase_levels.csv block_levels.csv gain_fit.csv < tail_scale.csv')
    model.run(SEEDS, lambda out, records, scale: verify(compute(records, scale, SEEDS)),
              batch_size=model.BLOCK, evaluator=model.simulate, dataset_fn=model.dataset)
