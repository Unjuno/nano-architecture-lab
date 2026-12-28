"""Reconstruct experiment 211 from a triangular solve and explicit moment matrices."""
import csv
from functools import partial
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
TUNE = range(839400, 843496)
TEST = range(843800, 860184)
GRID = np.array([0, 1, 2, 4, 8, 16, 24, 32, 48])/32
CELLS = [f'{case} sigma={s}' for case in ('base', 'decay', 'write', 'both')
         for s in ('0.03', '0.30')]


def scoring(state, noise, key, truth, h, proxy, base, *, coefficient):
    panels = []
    norm = lambda x: np.linalg.norm(x, axis=-1, keepdims=True)
    for sigma in (.03, .30):
        y = state+sigma*noise
        cov = base+sigma**2*np.eye(16)
        empirical = y @ y.swapaxes(-2, -1)
        q = proxy.swapaxes(-2, -1)
        sq = q @ proxy
        raw = (q @ y)[..., 0, :]
        if (norm(raw) == 0.).any():
            raise ArithmeticError('unexpected zero initial projection')
        size = np.minimum(1., sq[..., 0]/norm(raw))
        initial = size*raw/norm(raw)

        def rotate(matrix, step):
            # Evaluate a polynomial in D directly on q. Scaling the query by
            # a positive factor changes neither its orientation nor the ratio.
            power = (q @ matrix @ proxy)/sq
            typical = np.trace(matrix, axis1=-2, axis2=-1)[..., None, None]/16
            operator = (typical+(1+step)*power)*np.eye(16)-step*matrix
            query = q @ operator
            result = (query @ y)[..., 0, :]
            length = norm(result)
            if (length == 0.).any():
                raise ArithmeticError('unexpected zero rotated projection')
            scalar = (query @ proxy)[..., 0]/length
            return (size*result/length, np.clip(scalar, 0., 1.)*result/length,
                    (query @ proxy)[..., 0, 0]/(norm(q)[..., 0, 0]*norm(query)[..., 0, 0]))

        def loss(output):
            return np.linalg.norm(output-truth, axis=-1)**2

        if coefficient is None:
            runs = [initial]+[rotate(empirical, c)[0] for c in GRID[1:]]
            panel = [loss(z) for z in runs]
        else:
            t, m, cosine = rotate(empirical, coefficient)
            x = rotate(empirical[::-1], coefficient)[0]
            v = rotate(cov, coefficient)[0]
            n = rotate(empirical, -coefficient)[0]
            linear = (np.linalg.solve(cov, h).transpose(0, 2, 1) @ y)[..., 0, :]
            runs = (initial, t, x, v, n, m, linear)
            angles = ((initial/norm(initial))*(t/norm(t))).sum(-1)
            panel = [*(loss(z) for z in runs), cosine, angles, norm(initial)[..., 0],
                     norm(m)[..., 0], *((norm(z) == 0.)[..., 0] for z in runs)]
        panels.append(np.stack(panel, -1).mean(0))
    return np.stack(panels, 1)


def trial(seeds, coefficient=None):
    return solve(seeds, measure=partial(scoring, coefficient=coefficient)).swapaxes(2, 3)


def collect(seeds, coefficient=None):
    return np.concatenate([trial(seeds[i:i+64], coefficient) for i in range(0, len(seeds), 64)])


def verify_tuning(path, data):
    cells = data.reshape(len(data), len(CELLS), 4, len(GRID)).mean(2).mean(0).T
    average = cells.mean(axis=1)
    best = min(range(1, len(GRID)), key=lambda i: average[i])
    with path.open() as handle:
        rows = list(csv.DictReader(handle))
    np.testing.assert_array_equal([float(r['coefficient']) for r in rows], GRID)
    np.testing.assert_array_equal([int(r['seeds']) for r in rows], np.full(len(GRID), len(data)))
    np.testing.assert_array_equal([int(r['selected']) for r in rows], np.arange(len(GRID)) == best)
    np.testing.assert_allclose([float(r['mean']) for r in rows], average, rtol=0., atol=1e-12)
    np.testing.assert_allclose([[float(r[c]) for c in CELLS] for r in rows], cells,
                               rtol=0., atol=1e-12)
    print(f'211 — checked {len(data)} tuning seeds and {len(GRID)} coefficients. '
          f'Selected {GRID[best]}.', flush=True)
    return GRID[best]


def summaries(data):
    fields = ('E T X V N M C query_cosine output_cosine original_length adjusted_length '
              'E_absent T_absent X_absent V_absent N_absent M_absent C_absent').split()
    panel = data.reshape(len(data), 8, 4, len(fields))
    contrasts, descriptive = {}, {}
    for i, name in enumerate(CELLS):
        block = panel[:, i]
        for a, b in [(0, 1), (2, 1), (3, 1), (4, 1), (1, 5), (0, 5), (1, 6)]:
            contrasts[f'{name} {fields[a]}_minus_{fields[b]}'] = (block[..., a]-block[..., b]).mean(1)
        for j, t in enumerate(('all', 1, 8, 32, 128)):
            row = block.mean(1) if j == 0 else block[:, j-1]
            for col, label in enumerate(fields):
                descriptive[f'{name} lag={t}', label] = row[:, col]
    return contrasts, descriptive


def verify(folder=ROOT, *, tune_only=False, tuning=None, data=None):
    if tuning is None:
        tuning = collect(TUNE)
    selected = verify_tuning(folder / 'tilt_tuning.csv', tuning)
    if not tune_only:
        if data is None:
            data = collect(TEST, selected)
        compare(folder / 'tilt_compare.csv', 211, TEST, *summaries(data))


if __name__ == '__main__':
    verify(tune_only=sys.argv[1:] == ['--tune'])
