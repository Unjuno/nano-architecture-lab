"""Independently check 209 via dense write coefficients and whitened projections."""
import csv
from pathlib import Path

import numpy as np

if __package__:
    from .verify_energy import trial as solve
    from .verify_seed_report import verify as intervals
else:
    from verify_energy import trial as solve
    from verify_seed_report import verify as intervals

ROOT = Path(__file__).resolve().parents[1]
SEEDS = range(789800, 806184)


def panels(state, noise, key, truth, h, proxy, base):
    parts = []

    def length(x):
        return np.sqrt((x*x).sum(-1))

    for sigma in (.03, .3):
        cov = base+sigma**2*np.eye(16)
        y = state+sigma*noise
        raw = (key[:, None, :] @ y)[..., 0, :]
        size = length(raw)
        outputs = []
        for q in (proxy, h):
            v = (q.swapaxes(-1, -2) @ y)[..., 0, :]
            norm = length(v)
            if (norm <= 0.).any():
                raise ArithmeticError('expected nonzero proposals')
            amplitude = np.minimum((q*q).sum(-2)[..., 0]/norm, 1.)
            direction = v/norm[..., None]
            if q is proxy:
                outputs.extend([size[..., None]*direction,
                                np.minimum(size, amplitude)[..., None]*direction,
                                amplitude[..., None]*direction])
                swap = amplitude[::-1, :, None]*direction
            else:
                outputs.extend([amplitude[..., None]*direction, swap])

        # If V = TT', squared error is the squared distance between T'q and T^-1 h,
        # plus a constant. Project T^-1 h onto span(T'h) to obtain the scalar optimum.
        t = np.linalg.cholesky(cov)
        white = np.linalg.solve(t, h)
        line = t.transpose(0, 2, 1) @ h
        line /= np.linalg.norm(line, axis=1, keepdims=True)
        limited = line*(line*white).sum(1, keepdims=True)
        full_risk = 1-(white**2).sum((1, 2))
        gap = ((white-limited)**2).sum((1, 2))
        whitened = np.linalg.solve(t, y)
        l, c = [(q.transpose(0, 2, 1) @ whitened)[..., 0, :] for q in (limited, white)]
        outputs.extend([l, c, l/np.maximum(1., length(l))[..., None]])
        loss = [((p-truth)**2).sum(-1).mean(0) for p in outputs]
        parts.append(np.column_stack([*loss, full_risk+gap, full_risk, gap, np.zeros_like(gap),
                                      np.mean(length(l) > 1., axis=0)]))
    return np.stack(parts, 1)


def trial(seeds):
    return solve(seeds, measure=panels).swapaxes(2, 3)


def contrasts(data):
    a = data.mean(3)
    differences = [(1, 2), (0, 2), (4, 2), (2, 3), (3, 5), (5, 6), (3, 6)]
    gaps = [a[..., i]-a[..., j] for i, j in differences]
    gaps += [2*a[..., 5]-a[..., 6]-a[..., 3], a[..., 5]-a[..., 8], a[..., 6]-a[..., 9]]
    return np.stack(gaps, -1).reshape(len(a), -1)


def collect():
    return np.concatenate([trial(SEEDS[i:i+64]) for i in range(0, len(SEEDS), 64)])


def verify(folder=ROOT, data=None):
    if data is None:
        data = collect()
    with (folder / 'projection_limit_pairs.csv').open() as handle:
        records = list(csv.DictReader(handle))
    np.testing.assert_array_equal([int(r['seed']) for r in records], SEEDS)
    expected = contrasts(data)
    stored = np.array([[float(v) for v in list(r.values())[1:]] for r in records])
    np.testing.assert_allclose(stored, expected, atol=5e-12, rtol=0.)
    path = folder / 'projection_limit.csv'
    with path.open() as handle:
        rows = [r for r in csv.DictReader(handle) if r['scope'] != 'primary']
    table = np.concatenate([data.mean(3, keepdims=True), data], axis=3).reshape(len(data), -1)
    np.testing.assert_allclose([table.mean(0), table.std(0, ddof=1)/np.sqrt(len(SEEDS))],
                               [[float(r[k]) for r in rows] for k in ('mean', 'se')],
                               atol=1e-12, rtol=0.)
    print(f'209 — verified {len(data)} seeds and {len(rows)} descriptive rows, '
          f'maximum paired discrepancy {abs(stored-expected).max():.3g}.')
    intervals(path, 209)


if __name__ == '__main__':
    verify()
