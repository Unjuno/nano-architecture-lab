"""Verify 212 from a dense history, independent scalar losses and algebraic contrasts."""
import csv
from pathlib import Path
import sys

import numpy as np

if __package__:
    from .verify_energy import trial as solve
    from .verify_panels import verify as compare
else:
    from verify_energy import trial as solve
    from verify_panels import verify as compare

ROOT = Path(__file__).resolve().parents[1]
REFERENCE = range(860400, 864496)
TEST = range(864800, 881184)
CONDITIONS = [f'{a} sigma={b}' for a in ('base', 'decay', 'write', 'both') for b in ('0.03', '0.30')]
LAGS = (1, 8, 32, 128)


def measure(state, noise, key, truth, h, proxy, base):
    """Project first, then normalize. Draws are retained for counterfactual swaps."""
    values = []
    for sigma in (.03, .30):
        read = (proxy.swapaxes(-1, -2) @ (state+sigma*noise))[..., 0, :]
        norm = np.sqrt((proxy**2).sum((-1, -2)))
        magnitude = np.linalg.norm(read, axis=-1)
        if (magnitude == 0.).any() or (norm == 0.).any():
            raise ArithmeticError('expected nonzero dense projections')
        alignment = (truth*read).sum(-1)/magnitude
        values.append(np.stack([norm, magnitude/norm, alignment], -1).transpose(1, 0, 2))
    return np.stack(values, 1)


def trial(seeds):
    return solve(seeds, measure=measure).swapaxes(2, 3)


def collect(seeds):
    return np.concatenate([trial(seeds[i:i+64]) for i in range(0, len(seeds), 64)])


def verify_reference(path, data):
    energy = (data[..., 1]**2).mean(-1)
    means = energy.mean(0)
    error = energy.std(0, ddof=1)/np.sqrt(len(energy))
    with path.open() as handle:
        table = list(csv.DictReader(handle))
    expected = [(cond, t) for cond in CONDITIONS for t in LAGS]
    if [(r['condition'], int(r['lag'])) for r in table] != expected:
        raise ValueError('unexpected reference labels')
    np.testing.assert_array_equal([int(r['seeds']) for r in table], np.full(len(table), len(energy)))
    actual = np.array([[float(r[k]) for k in ('mean_squared_size', 'se')] for r in table])
    checks = np.column_stack([means.ravel(), error.ravel()])
    np.testing.assert_allclose(actual, checks, atol=1e-12, rtol=0.)
    print(f'212 — {len(energy)} reference seeds at {len(table)} settings. '
          f'Maximum discrepancy {abs(checks-actual).max():.3g}.', flush=True)
    return means


def scores(features, reference):
    a, r, p = np.moveaxis(features, -1, 0)
    b = reference[..., None]
    raw = np.stack([a/r, a[..., ::-1]/r, a/r[..., ::-1], (a/r)[..., ::-1],
                    a*b**(-.5), a*r/b], -1)
    lengths = raw.clip(max=1.)
    # The perpendicular residual is constant across all six methods.
    losses = (lengths-p[..., None])**2+(1-p[..., None]**2)
    cross = (lengths[..., 0, 0]-lengths[..., 1, 0])*(p[..., 0]-p[..., 1])
    averaged = losses.mean(-2)
    np.testing.assert_allclose(cross, averaged[..., 3]-averaged[..., 0], rtol=0., atol=2e-14)
    return np.concatenate([averaged, features.mean(-2), lengths.mean(-2), (raw > 1.).mean(-2),
                           np.zeros((*cross.shape, 2))], -1)


def summaries(data):
    fields = ('E A R X F P signal size target_component E_length A_length R_length X_length '
              'F_length P_length E_clipped A_clipped R_clipped X_clipped F_clipped P_clipped '
              'missing identity_error').split()
    labels = ('X_minus_E', 'numerator', 'denominator', 'numerator_minus_denominator',
              'E_minus_F', 'E_minus_P', 'F_minus_P')
    panel = data.reshape(len(data), len(CONDITIONS), len(LAGS), len(fields))
    contrasts, descriptive = {}, {}
    for i, cell in enumerate(CONDITIONS):
        block = panel[:, i]
        e, a, r, x, f, p = np.moveaxis(block[..., :6], -1, 0)
        total, delta = x-e, a-r
        effects = (total, (total+delta)/2, (total-delta)/2, delta, e-f, e-p, f-p)
        for name, z in zip(labels, effects, strict=True):
            contrasts[cell+' '+name] = z.mean(1)
        for j, t in enumerate(('all', *LAGS)):
            row = block.mean(1) if j == 0 else block[:, j-1]
            for col, label in enumerate(fields):
                descriptive[f'{cell} lag={t}', label] = row[:, col]
    return contrasts, descriptive


def verify(folder=ROOT, *, reference_only=False, reference_data=None, features=None):
    if reference_data is None:
        reference_data = collect(REFERENCE)
    reference = verify_reference(folder / 'length_reference.csv', reference_data)
    if not reference_only:
        if features is None:
            features = collect(TEST)
        data = scores(features, reference)
        compare(folder / 'length_exchange.csv', 212, TEST, *summaries(data))


if __name__ == '__main__':
    verify(reference_only=sys.argv[1:] == ['--calibrate'])
