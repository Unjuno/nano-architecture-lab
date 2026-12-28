"""Independent 206 audit using full write histories and a triangular prediction solver."""
import csv
from pathlib import Path

import numpy as np

if __package__:
    from .verify_innovation import trial as solve
    from .verify_seed_report import verify as intervals
else:
    from verify_innovation import trial as solve
    from verify_seed_report import verify as intervals

ROOT = Path(__file__).resolve().parents[1]
SEEDS = range(690700, 707084)
KEYS = (.93, .4, 0.)
VALUES = (-.6, -.15, 0., .6)


def collect(seeds=SEEDS):
    losses = np.empty((len(seeds), 3, 4, 4, 4))
    errors = np.empty((len(seeds), 3, 4))
    for i, a in enumerate(KEYS):
        for j, c in enumerate(VALUES):
            for k in range(0, len(seeds), 64):
                block = seeds[k:k+64]
                data, stats = solve(block, incoming_key=a, incoming_value=c)
                losses[k:k+64, i, j] = data
                errors[k:k+64, i, j] = stats[:, 1, 0]
    return losses, errors


def comparisons(losses):
    f, h, r, x = np.moveaxis(losses.mean(3), -1, 0)
    ordinary = np.stack([f-h, f-r, x-r], axis=-1).reshape(len(f), -1)
    delta = f-r
    new = np.stack([(.2*f+.8*h-r)[:, 0, 0],
                    -np.diff(delta[:, [0, 2], 0], axis=1)[:, 0],
                    -np.diff(delta[:, 0, [0, 2]], axis=1)[:, 0],
                    -np.diff(delta[:, 0, [0, 3]], axis=1)[:, 0]], 1)
    return np.c_[ordinary, new]


def verify(folder=ROOT, results=None):
    losses, errors = collect() if results is None else results
    with (folder / 'transition_trace_pairs.csv').open() as handle:
        pairs = list(csv.DictReader(handle))
    np.testing.assert_array_equal([int(r['seed']) for r in pairs], SEEDS)
    expected = comparisons(losses)
    stored = np.array([[float(v) for v in list(row.values())[1:]] for row in pairs])
    np.testing.assert_allclose(stored, expected, rtol=0., atol=5e-12)
    path = folder / 'transition_trace.csv'
    with path.open() as handle:
        rows = {(r['scope'], r['metric']): (float(r['mean']), float(r['se']))
                for r in csv.DictReader(handle) if r['scope'] != 'primary'}

    def check(key, vector):
        np.testing.assert_allclose(rows.pop(key), (np.mean(vector), np.std(vector, ddof=1)
                                                    /np.sqrt(len(vector))), atol=1e-12, rtol=0.)

    for i, a in enumerate(KEYS):
        for j, c in enumerate(VALUES):
            label = f'a={a:.2f} c={c:.2f}'
            check((label, 'next_mae'), errors[:, i, j])
            for m, method in enumerate(('write', 'given', 'predicted', 'swap')):
                panel = losses[:, i, j, :, m]
                check((label+' lag=all', method), panel.mean(1))
                for t, delay in enumerate((1, 8, 32, 128)):
                    check((label+f' lag={delay}', method), panel[:, t])
    if rows:
        raise ValueError('unexpected descriptive row')
    print(f'206 — verified {len(SEEDS)} seeds in 12 cells, maximum paired discrepancy '
          f'{abs(expected-stored).max():.3g}.')
    intervals(path, 206)


if __name__ == '__main__':
    verify()
