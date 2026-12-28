"""Independent check of 228 by QR projections and spectral risk decomposition."""
import csv
from pathlib import Path
import sys

import numpy as np

if __package__:
    from .verify_innovation import forecasts
    from .verify_panels import verify as compare
    from .verify_row_transport import cap, inputs, length2, project, times, transpose
else:
    from verify_innovation import forecasts
    from verify_panels import verify as compare
    from verify_row_transport import cap, inputs, length2, project, times, transpose

ROOT = Path(__file__).resolve().parents[1]
SEEDS = range(1102600, 1106696)
WIDTHS = [15, 16, 17, 64]
NAMES = 'P D N K U W P0 G0 raw risk best excess clean_gap penalty clipped'.split()


def evaluation(state, projected, noise, target):
    u, s, vt = np.linalg.svd(state, full_matrices=False)
    if not (s[..., -1] > 1.e-12*s[..., 0]).all():
        raise ArithmeticError('rank change')
    tracked = times(vt, projected)
    oracle = times(vt, target)
    closest = times(transpose(vt), oracle)
    code = times(state, projected)
    result = []
    for sigma in (.03, .30):
        y = state+sigma*noise
        y_u, y_s, y_vt = np.linalg.svd(y, full_matrices=False)
        weights = times(transpose(y_u), code)
        avg = length2(y_s)/state.shape[-1]

        def output(penalty):
            return cap(times(transpose(y_vt), weights*y_s/(y_s*y_s+penalty[..., None])))

        def prepare(penalty):
            direction = times(u, tracked*s/(s*s+penalty))
            return times(transpose(y), direction)

        p, d, n = [output(np.asarray(eta)) for eta in (0., avg, sigma**2)]
        k, weak, strong = [prepare((f*sigma)**2) for f in (1., .5, 2.)]
        estimates = [p, d, n, cap(k), cap(weak), cap(strong), projected, closest, k]
        losses = [length2(out-target) for out in estimates]
        factor = s*s/(s*s+sigma*sigma)
        best = 1.-np.sum(factor*oracle**2, axis=-1)
        excess = np.sum(factor*(tracked-oracle)**2, axis=-1)
        gap = length2(projected-closest)
        panel = np.stack([*losses, best+excess, best, excess, gap, best-losses[7], length2(k) > 1.], -1)
        result.append(panel.mean(0))
    return np.stack(result, 1)


def history(keys, values, noise, gate):
    timespan = np.arange(192)
    beta = np.where(timespan < 63, .5, np.where(timespan == 63, 1., gate))
    predicted = forecasts(keys, values, np.full(192, .995), beta)
    residual = (values-predicted)*beta[:, None]
    power = .995**timespan
    scaled = keys/power[:, None]
    total = transpose(scaled[:, :64]) @ residual[:, :, :64]
    target = values[:, :, 63]
    tracked = target.copy()
    results = []
    for i in range(64, 192):
        total += scaled[:, i, :, None]*residual[:, :, i, None, :]
        current = total*power[i]
        tracked = project(current, tracked)
        if i in (64, 71, 95, 191):
            results.append(evaluation(current, tracked, noise[:, :, len(results)], target))
    return np.stack(results, 2)


def trial(seeds, widths=WIDTHS):
    panels = []
    for width in widths:
        data = inputs(seeds, width)
        panel = [history(*data, beta) for beta in (.5, 1.)]
        panels.append(np.stack(panel, 1))
    return np.stack(panels, 1)


def summaries(data):
    primary, desc = {}, {}
    for i, p in enumerate(WIDTHS):
        for j, beta in enumerate(('0.5', '1.0')):
            for k, sigma in enumerate(('0.03', '0.30')):
                label = f'p={p} beta={beta} sigma={sigma}'
                x = data[:, i, j, k]
                pairs = [(a, 3) for a in (0, 1, 2, 4, 5)]+[(3, 6), (8, 9)]
                for l, r in pairs:
                    primary[f'{label} {NAMES[l]}_minus_{NAMES[r]}'] = (x[..., l]-x[..., r]).mean(1)
                if p > 16:
                    primary[label+' excess'] = x[..., 11].mean(1)
                    primary[label+' gap_minus_excess'] = (x[..., 12]-x[..., 11]).mean(1)
                for t, lag in enumerate(('all', 1, 8, 32, 128)):
                    panel = x[:, t-1] if t else x.mean(1)
                    for index, name in enumerate(NAMES):
                        desc[f'{label} lag={lag}', name] = panel[:, index]
    return primary, desc


def verify(directory):
    with (directory/'dual_read_checks.csv').open() as stream:
        rows = list(csv.DictReader(stream))
    expected = [(p, b, len(SEEDS)) for p in WIDTHS for b in (.5, 1.)]
    if [(int(r['width']), float(r['beta']), int(r['seeds'])) for r in rows] != expected:
        raise ValueError('diagnostic rows missing')
    for field, limit in [('roundtrip', 1e-6), ('query', 1e-5), ('risk_identity', 1e-10),
                         ('risk_bound', 1e-7), ('projection_error', 1e-10)]:
        if not all(0. <= float(r[field]) <= limit for r in rows):
            raise ArithmeticError(field)
    batches = []
    for start in range(0, len(SEEDS), 32):
        batches.append(trial(SEEDS[start:start+32]))
        if len(batches) % 8 == 0:
            print(start+32, 'reference seeds', flush=True)
    compare(directory/'dual_read.csv', 228, SEEDS, *summaries(np.concatenate(batches)),
            tolerance=1.e-6)


if __name__ == '__main__':
    verify(Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT)
