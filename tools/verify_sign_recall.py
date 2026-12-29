"""Replay experiment 247 with ambient projections and likelihoods from sphere sections."""
from pathlib import Path
import csv
import sys

import numpy as np

if __package__:
    from .verify_innovation import forecasts
    from .verify_panels import verify
    from .verify_seed_report import resampled_means
    from .verify_row_transport import cap, length2, transpose
    from .verify_value_dimension import unit_chain
else:
    from verify_innovation import forecasts
    from verify_panels import verify
    from verify_seed_report import resampled_means
    from verify_row_transport import cap, length2, transpose
    from verify_value_dimension import unit_chain

ROOT = Path(__file__).resolve().parents[1]
TEST = range(1260600, 1264696)
DIMS = (17, 24, 64, 256)
MODES = ('low', 'high', 'fall')


def inputs(seeds, width, mode):
    values, obs = [], []
    for stream in (1, 2):
        rows = []
        noises = []
        for n in seeds:
            rng = np.random.default_rng([n, 247, stream, width])
            raw = rng.standard_normal((192, width))
            rates = np.full(192, .60)
            if mode != 'high':
                rates[64 if mode == 'low' else 72:] = .15
            rates[64:] *= np.where(rng.integers(2, size=128) == 0, -1., 1.)
            noises.append(rng.standard_normal((4, 16, width))/np.sqrt(width))
            rows.append((raw, rates))
        x, r = (np.stack(z) for z in zip(*rows, strict=True))
        x[:, 0] /= np.sqrt(length2(x[:, 0]))[:, None]
        for i in range(1, 192):
            w = x[:, i-1]
            y = x[:, i]
            y -= w*(y*w).sum(-1, keepdims=True)
            y /= np.sqrt(length2(y))[:, None]
            y *= np.sqrt(1.-r[:, i:i+1]**2)
            y += r[:, i:i+1]*w
        values.append(x)
        obs.append(noises)
    return np.stack(values), np.stack(obs)


def choose(p, inner, scale, truth, fallback):
    # Rows for + and - signs. Compare squared section radii, with a common
    # normalization before exponentiation instead of a log-odds calculation.
    offset = np.stack([truth-inner, -truth-inner])
    candidate = np.clip(offset/scale, -1., 1.)
    yes = np.abs(offset) <= scale+1.e-12
    nearest = np.where(inner > 0., candidate[0], np.where(inner < 0., candidate[1], 0.))
    if p == 17:
        yes = np.abs(np.abs(offset)-scale) <= 1.e-9
        candidate = np.sign(offset)
        likelihood = yes.astype(float)
    else:
        radius2 = np.maximum(scale**2-offset**2, np.finfo(float).tiny)
        divisor = radius2.max(0)
        likelihood = np.where(yes, (radius2/divisor)**((p-19)/2), 0.)
    number = yes.sum(0)
    total = likelihood.sum(0)
    soft = np.divide((candidate*likelihood).sum(0), total, out=fallback.copy(), where=total > 0.)
    mode = np.where(likelihood[0] > likelihood[1], candidate[0],
                    np.where(likelihood[0] < likelihood[1], candidate[1], soft))
    return np.stack([fallback, nearest, mode, soft], axis=-1), number


def onto(q, rows):
    return rows @ q @ transpose(q)


def shifts(old, h, v, w, magnitude):
    projected = onto(old, v[..., None, :])[..., 0, :]
    leftover = v-projected
    size = np.sqrt(length2(leftover))
    u = leftover/size[..., None]
    residual = w-onto(old, w[..., None, :])[..., 0, :]
    length = np.sqrt(length2(residual))
    unit = residual/length[..., None]
    r = (u*unit).sum(-1)
    a2 = length2(projected)
    ip = (projected*w).sum(-1)
    est = np.clip(ip/(a2+2.*(1.-a2)/(v.shape[-1]-1)), -1., 1.)
    scale = size*length
    alternatives, number = choose(w.shape[-1], ip, scale, magnitude,
                                  np.clip((est-ip)/scale, -1., 1.))
    amount = (h @ u[..., None])[..., 0]
    local = (alternatives-r[..., None])**2*amount[..., 1:2]**2
    wrong = (w*v).sum(-1)*ip < 0.
    levels = np.stack([number == 0, number == 1, number == 2, wrong], -1)
    changed = onto(old, h[..., 2:, :])+(alternatives*amount[..., 2:])[..., None]*unit[..., None, :]
    return changed, np.concatenate([levels, local], -1)


def history(keys, values, obs):
    beta = np.full(192, .5)
    beta[63] = 1.
    updates = (values-forecasts(keys, values, np.full(192, .995), beta))*beta[:, None]
    scale = .995**np.arange(192)
    k = keys/scale[:, None]
    summed = transpose(k[:, :64]) @ updates[:, :, :64]
    target = values[:, :, 63]
    level = np.abs((target*values[:, :, 64]).sum(-1))
    h = np.repeat(target[..., None, :], 6, axis=-2)
    outputs, info = [], []
    for i in range(64, 192):
        current = values[:, :, i]
        if i >= 65:
            alt, details = shifts(basis, h, values[:, :, i-1], current, level)
            h[..., 2:, :] = alt
            if i >= 72:
                info.append(details)
        summed += k[:, i, :, None]*updates[:, :, i, None, :]
        matrix = summed*scale[i]
        all_axes, _ = np.linalg.qr(np.concatenate([transpose(matrix), current[..., None]], -1))
        basis = all_axes[..., :16]
        # Direct ambient projection onto each new space, without previous codes.
        h[..., :1, :] = onto(basis, h[..., :1, :])
        h[..., 1:, :] = onto(all_axes, h[..., 1:, :])
        if i in (64, 71, 95, 191):
            y = matrix+.03*obs[:, :, len(outputs)]
            u, s, vt = np.linalg.svd(matrix, full_matrices=False)
            weight = ((h @ transpose(vt))*(s/(s*s+.03**2))[..., None, :]) @ transpose(u)
            outputs.append(length2(cap(weight @ y)-target[..., None, :]).mean(0))
    return np.stack(outputs, 1), np.stack(info).mean((0, 1))


def trial(seeds, widths=DIMS):
    rates = np.full(192, .98)
    rates[64:124] = .93
    keys = unit_chain(seeds, 0, 16, rates)
    scores, stats = [], []
    for p in widths:
        panels = [history(keys, *inputs(seeds, p, mode)) for mode in MODES]
        a, b = zip(*panels, strict=True)
        scores.append(np.stack(a, 1))
        stats.append(np.stack(b, 1))
    return np.stack(scores, 1), np.stack(stats, 1)


def summaries(loss, terms):
    expected, desc = {}, {}
    names = 'none unique both sign_error local_E local_H local_M local_B'.split()
    for i, p in enumerate(DIMS):
        for j, mode in enumerate(MODES):
            tag = f'p={p} {mode}'
            array = loss[:, i, j]
            for name, entry in zip(names, terms[:, i, j].T, strict=True):
                desc[tag, name] = entry
            panel = np.concatenate([.5*(array[:, 2:3]+array[:, 3:4]), array], 1)
            for lag, rows in zip(('late', 1, 8, 32, 128), panel.transpose(1, 0, 2), strict=True):
                for method, avg in zip('KREHMB', rows.T, strict=True):
                    desc[tag+f' lag={lag}', method] = avg
            if mode == 'high':
                pairs, local = 'KE KR KB EB', 'EB'
            elif mode == 'low':
                pairs = 'KE KR KB EB HB' if p == 17 else 'KE KR KB EB HB MB BR'
                local = 'EB HB' if p == 17 else 'EB HB MB'
            else:
                pairs = 'KE KR KB EB HB HM BR' if p == 17 else 'KE KR KB EB HB HM MB BR'
                local = 'EB HB HM' if p == 17 else 'EB HB HM MB'
            for l, r in pairs.split():
                expected[tag+f' loss_{l}_minus_{r}'] = desc[tag+' lag=late', l]-desc[tag+' lag=late', r]
            for l, r in local.split():
                expected[tag+f' local_{l}_minus_{r}'] = desc[tag, 'local_'+l]-desc[tag, 'local_'+r]
    return expected, desc


def signs(summary, primary):
    # Compare classifications even on scales smaller than the per-observation tolerance.
    with summary.open() as stream:
        published = [(float(r['joint_lower']), float(r['joint_upper']))
                     for r in csv.DictReader(stream) if r['scope'] == 'primary']
    x = np.column_stack(list(primary.values()))
    mean = x.mean(0)
    se = x.std(0, ddof=1)/np.sqrt(len(x))
    se[np.ptp(x, axis=0) == 0.] = 0.
    centered = x-mean
    rng = np.random.default_rng(247)
    maximum = []
    for _ in range(200):
        sample = resampled_means(centered, rng.integers(len(x), size=(100, len(x))))
        scores = np.divide(sample, se, out=np.zeros_like(sample), where=se > 0.)
        maximum.extend(np.max(np.abs(scores), axis=1))
    half = np.percentile(maximum, 95)*se

    def decision(lo, hi):
        return np.where(lo > 1.e-9, 1, np.where(hi < -1.e-9, -1, 0))

    np.testing.assert_array_equal(decision(mean-half, mean+half), decision(*np.array(published).T))
    print('Independent decisions checked for all', len(primary), 'comparisons.', flush=True)


def check(directory):
    batches = []
    for i in range(0, len(TEST), 32):
        batches.append(trial(TEST[i:i+32]))
        if len(batches) % 4 == 0:
            print(i+32, 'reference seeds', flush=True)
    data = [np.concatenate(rows) for rows in zip(*batches, strict=True)]
    primary, desc = summaries(*data)
    verify(directory/'sign_recall.csv', 247, TEST, primary, desc, tolerance=1.e-7)
    signs(directory/'sign_recall.csv', primary)


if __name__ == '__main__':
    check(Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT)
