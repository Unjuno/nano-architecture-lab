"""Experiment 217 via a triangular history solve and QR row-space projections."""
import csv
from pathlib import Path

import numpy as np

if __package__:
    from .verify_innovation import correlation_column, forecasts
    from .verify_marked_gate import full_history
    from .verify_panels import verify as compare
    from .verify_value_dimension import unit_chain
else:
    from verify_innovation import correlation_column, forecasts
    from verify_marked_gate import full_history
    from verify_panels import verify as compare
    from verify_value_dimension import unit_chain

ROOT = Path(__file__).resolve().parents[1]
SEEDS = range(948200, 952296)
DIMS = (8, 15, 16, 17, 24, 64)
OBSERVATIONS = (64, 71, 95, 191)
FIELDS = ('A P D Z P0 G0 G norm_squared excess_projection').split()


def inputs(seeds, p):
    pulse = (np.arange(192) >= 64) & (np.arange(192) < 124)
    keys = unit_chain(seeds, 0, 16, np.where(pulse, .93, .98))
    values = np.stack([unit_chain(seeds, i, p, np.where(pulse, -.6, .6)) for i in (1, 2)])
    suffix = [] if p == 16 else [p]
    noise = np.array([[np.random.default_rng([s, 197, i, *suffix]).normal(size=(4, 16, p))
                       for s in seeds] for i in (3, 4)])/np.sqrt(p)
    return keys, values, noise


def times(matrix, x):
    return (matrix @ x[..., None])[..., 0]


def transpose(x):
    return x.swapaxes(-1, -2)


def length2(x):
    return np.sum(x*x, axis=-1)


def cap(x):
    return x/np.maximum(np.sqrt(length2(x)), 1.)[..., None]


def project(matrix, x):
    """For full column rank the row-space projection is the identity."""
    d, p = matrix.shape[-2:]
    if p <= d:
        return x
    basis, _ = np.linalg.qr(transpose(matrix), mode='reduced')
    return times(basis, times(transpose(basis), x))


def decode(matrix, codes):
    d, p = matrix.shape[-2:]
    if p <= d:
        q, r = np.linalg.qr(matrix, mode='reduced')
        return np.linalg.solve(r, transpose(q) @ codes)
    q, r = np.linalg.qr(transpose(matrix), mode='reduced')
    return q @ np.linalg.solve(transpose(r), codes)


def evaluate(state, y, initial, tracked, target, proxy):
    # Rebuild q from the already projected value. The primary method carries q instead.
    code = times(state, tracked)
    qr = decode(y, np.stack([initial, code], -1))
    u, s, vt = np.linalg.svd(y, full_matrices=False)
    eta = (s*s).sum(axis=-1, keepdims=True)/y.shape[-1]
    filt = s/(s*s+eta)
    ridge = transpose(vt) @ (filt[..., None]*(transpose(u) @ np.stack([code, proxy], -1)))
    g0, g = project(state, target), project(y, target)
    methods = (cap(qr[..., 0]), cap(qr[..., 1]), cap(ridge[..., 0]), cap(ridge[..., 1]),
               cap(tracked), g0, g)
    losses = [length2(v-target) for v in methods]
    return np.stack([*losses, length2(tracked), length2(tracked-g0)], -1).mean(0)


def history(keys, values, noise, writing):
    timespan = np.arange(192)
    alpha = np.full(192, .995)
    beta = np.where(timespan < 63, .5, np.where(timespan == 63, 1., writing))
    predicted = forecasts(keys, values, alpha, beta)
    residual = (values-predicted)*beta[:, None]
    mag = np.sqrt(length2(predicted))
    raw = (predicted*values).sum(-1)
    proxy = np.clip(np.divide(raw, mag, out=np.zeros_like(raw), where=mag > 0), -1., 1.)
    weights = correlation_column(proxy, 63)
    maps = full_history(keys, beta, alpha, list(OBSERVATIONS))

    # Expand the weighted residual sum from the first write to each time.
    scale = .995**timespan
    scaled = keys/scale[:, None]
    state = transpose(scaled[:, :64]) @ residual[:, :, :64]
    target = values[:, :, 63]
    tracked = target.copy()
    initial = times(state*scale[63], target)
    result = []
    smallest = np.inf
    for t in range(63, 192):
        if t > 63:
            state += scaled[:, t, :, None]*residual[:, :, t, None, :]
        current = state*scale[t]
        singular = np.linalg.svd(current, compute_uv=False)
        smallest = min(smallest, (singular[..., -1]/singular[..., 0]).min())
        if t > 63:
            tracked = project(current, tracked)
        if t in OBSERVATIONS:
            j = len(result)
            y = current+.03*noise[:, :, j]
            # Independent audit of the weighted sum at each recorded read.
            np.testing.assert_allclose(current, maps[j] @ values, rtol=0., atol=1e-12)
            result.append(evaluate(current, y, initial, tracked, target, (maps[j] @ weights)[..., 0]))
    if not smallest > 1.e-12:
        raise ArithmeticError('row or column rank is not full at the registered cutoff')
    return np.stack(result, 1)


def trial(seeds, widths=DIMS):
    dimensions = []
    for p in widths:
        ingredients = inputs(seeds, p)
        dimensions.append(np.stack([history(*ingredients, beta) for beta in (.5, 1.)], 1))
    return np.stack(dimensions, 1)


def summaries(data):
    primary, desc = {}, {}
    panel = data.mean(3)
    for i, p in enumerate(DIMS):
        for j, beta in enumerate(('0.5', '1.0')):
            label = f'p={p} beta={beta}'
            cell = data[:, i, j]
            comparisons = [('A', 'P'), ('P', 'D'), ('Z', 'P'), ('Z', 'D'), ('P', 'P0')]
            if i >= 3:
                comparisons.append(('P0', 'G0'))
            for left, right in comparisons:
                difference = cell[..., FIELDS.index(left)]-cell[..., FIELDS.index(right)]
                primary[f'{label} {left}_minus_{right}'] = difference.mean(1)
            for k, lag in enumerate(('all', 1, 8, 32, 128)):
                rows = panel[:, i, j] if k == 0 else cell[:, k-1]
                for col, field in enumerate(FIELDS):
                    desc[f'{label} lag={lag}', field] = rows[:, col]
    for j, beta in enumerate(('0.5', '1.0')):
        change = panel[:, :, j, 1]-panel[:, :, j, 4]
        for adjacent in (1, 3):
            primary[f'beta={beta} noise_16_minus_{DIMS[adjacent]}'] = change[:, 2]-change[:, adjacent]
        norm = data[:, :, j, 3, 7]
        for i in (3, 4):
            primary[f'beta={beta} norm_{DIMS[i]}_minus_{DIMS[i+1]}'] = norm[:, i]-norm[:, i+1]
    return primary, desc


def check_audit(path):
    with path.open() as handle:
        rows = list(csv.DictReader(handle))
    if [(int(r['width']), float(r['beta'])) for r in rows] != [(p,b) for p in DIMS for b in (.5,1.)]:
        raise ValueError('wrong order or missing checks')
    for row in rows:
        p = int(row['width'])
        if int(row['seeds']) != len(SEEDS) or float(row['min_rank']) != min(16, p):
            raise ValueError('unexpected sample size or minimum rank')
        for label in ('telescoping_max', 'pythagoras_max'):
            if not 0. <= float(row[label]) <= 1.e-7:
                raise ValueError('check the archived numerical diagnostics')
        if p <= 16 and not 0. <= float(row['read_loss_max']) <= 1.e-10:
            raise ValueError('the complete recovery criterion is not met')


def collect():
    batches = []
    for i in range(0, len(SEEDS), 32):
        batches.append(trial(SEEDS[i:i+32]))
        if len(batches) % 8 == 0:
            print(i+32, 'seeds from row projectors', flush=True)
    return np.concatenate(batches)


def verify(folder=ROOT, data=None):
    check_audit(folder / 'row_transport_checks.csv')
    compare(folder / 'row_transport.csv', 217, SEEDS,
            *summaries(collect() if data is None else data), tolerance=1.e-7)


if __name__ == '__main__':
    verify()
