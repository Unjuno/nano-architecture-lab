"""Post hoc check of experiment 239 from the span of the mark and subsequent keys."""
import csv
from pathlib import Path
import sys

import numpy as np

if __package__:
    from .verify_marked_gate import full_history
    from .verify_value_dimension import unit_chain
else:
    from verify_marked_gate import full_history
    from verify_value_dimension import unit_chain

ROOT = Path(__file__).resolve().parents[1]
SEEDS = range(1165500, 1169596)
LAGS = (1, 8, 32, 128)


def null_energy(mark, prior, keys, decay):
    """Squared norm outside span(mark, keys) after the given cumulative decay."""
    columns = np.concatenate((mark, keys.swapaxes(-1, -2)), axis=-1)
    basis, singular, _ = np.linalg.svd(columns, full_matrices=False)
    keep = singular > 1.e-12*singular[..., :1]
    weights = (basis.swapaxes(-1, -2) @ prior[..., None])[..., 0]
    lost = prior-(basis @ (keep*weights)[..., None])[..., 0]
    return keep.sum(-1), (lost*lost).sum(-1)*decay**2


def sample(seeds):
    # No post-mark values, writing rates, correlations, or moment recursion.
    t = np.arange(192)
    keys = unit_chain(seeds, 0, 16, np.where((t >= 64) & (t < 124), .93, .98))
    head = full_history(keys[:, :64], np.r_[np.full(63, .5), 1.], np.full(64, .995), [63])[0]
    initial = head @ (.6**np.arange(63, -1, -1))
    values = np.stack([unit_chain(seeds, j, 4, np.full(192, .6))[:, :64] for j in (1, 2)])
    marks = head @ values
    rows = [null_energy(marks, initial, np.broadcast_to(keys[:, 64:64+lag], (2, len(seeds), lag, 16)),
                        .995**lag) for lag in LAGS]
    return np.array(rows).mean(2).transpose(2, 0, 1)


def verify(folder=ROOT):
    with (folder/'repair_cross_pairs.csv').open() as f:
        rows = list(csv.DictReader(f))
    with (folder/'repair_cross.csv').open() as f:
        summary = {(r['scope'], r['metric']): r for r in csv.DictReader(f)}
    np.testing.assert_array_equal([int(r['seed']) for r in rows], SEEDS)
    data = np.concatenate([sample(SEEDS[i:i+64]) for i in range(0, len(SEEDS), 64)])
    errors = []
    for rate in ('0.5', '1.0'):
        for sigma in (.03, .30):
            tag = f'p=4 beta={rate} sigma={sigma:.2f}'
            cost = data[..., 1]/sigma**2
            paired = np.array([float(r[tag+' risk_U_minus_N']) for r in rows])
            errors.append(np.max(abs(cost.mean(1)-paired)))
            for name, x in [('null_cost', cost), ('rank', data[..., 0])]:
                for lag, y in zip((*LAGS, 'all'), [*x.T, x.mean(1)], strict=True):
                    r = summary[tag+f' lag={lag}', name]
                    np.testing.assert_allclose([float(r['mean']), float(r['se'])],
                                               [y.mean(), y.std(ddof=1)/np.sqrt(len(rows))],
                                               rtol=0., atol=1.e-8)
    if not np.isfinite(errors).all() or max(errors) > 1.e-8:
        raise ArithmeticError('key span prediction differs from experiment 239')
    print(f'239 — checked null cost on {len(rows)} seeds at p=4, '
          f'4 rate/noise combinations, maximum discrepancy {max(errors):.3g}.')


if __name__ == '__main__':
    verify(Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT)
