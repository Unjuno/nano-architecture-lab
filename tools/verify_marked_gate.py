"""Check 197 from full write histories instead of maintaining cross moments."""
import csv
from pathlib import Path

import numpy as np
from scipy.linalg import solve_triangular

ROOT = Path(__file__).resolve().parents[1]
SEEDS = range(611000, 619192)
LAGS = (1, 8, 32, 128)
FIELDS = ('state', 'path', 'swap', 'fixed', 'direction', 'oracle',
          'state_gate', 'path_gate', 'abs_gate_difference')


def full_history(keys, beta, alpha, endpoints):
    """Map each written value to a state column with one triangular solve."""
    batch, length, dim = keys.shape
    # Residual j = beta_j times (v_j - sum_{i<j} k_j^T k_i decay[j,i] residual_i).
    decay = np.eye(length)
    for j in range(1, length):
        decay[j, :j] = alpha[j]*decay[j-1, :j]
    system = np.eye(length)+(keys @ keys.swapaxes(1, 2))*np.tril(beta[:, None]*decay, -1)
    rhs = np.concatenate([keys*decay[end, :, None] for end in endpoints], axis=2)
    transposed = np.stack([solve_triangular(a, b, trans='T', lower=True, unit_diagonal=True)
                           for a, b in zip(system, rhs, strict=True)])
    return (transposed*beta[:, None]).reshape(batch, length, len(endpoints), dim).transpose(2, 0, 3, 1)


def directions(raw, rho):
    result = np.empty_like(raw)
    for t in range(raw.shape[1]):
        v = raw[:, t]
        if t:
            u = result[:, t-1]
            ortho = v-(u*v).sum(1, keepdims=True)*u
            v = rho[t]*u+np.sqrt(1-rho[t]**2)*ortho/np.linalg.norm(ortho, axis=1, keepdims=True)
        else:
            v = v/np.linalg.norm(v, axis=1, keepdims=True)
        result[:, t] = v
    return result


def full_observations(seeds, *, with_write=False, post_alpha=.995, post_beta=.5,
                      parts=False):
    """Yield a full-history reference read for each of the four delays."""
    time = np.arange(192)
    pulse = (time >= 64) & (time < 124)
    r = np.where(pulse, -.6, .6)
    def normal(stream, shape):
        return np.stack([np.random.default_rng([s, 197, stream]).standard_normal(shape)
                         for s in seeds])

    keys = directions(normal(0, (192, 16)), np.where(pulse, .93, .98))
    values = np.stack([directions(normal(i, (192, 16)), r) for i in (1, 2)])
    noises = np.stack([normal(i, (4, 16, 16)) for i in (3, 4)])/4
    mark = 63
    beta = np.where(time > mark, post_beta, np.where(time == mark, 1., .5))
    alpha = np.where(time > mark, post_alpha, .995)
    columns = full_history(keys, beta, alpha, [mark+lag for lag in LAGS])
    gram = np.eye(192)
    for i in range(191):
        gram[i, i+1:] = gram[i+1:, i] = np.cumprod(r[i+1:])
    key = keys[:, mark, :, None]
    truth = values[:, :, mark]
    for t, w in enumerate(columns):
        h = w @ gram[:, mark:mark+1]
        result = (key, h, w @ gram @ w.swapaxes(1, 2), w @ values, noises[:, :, t], truth)
        if parts:
            column = w[:, :, mark:mark+1]
            before = w[:, :, :mark+1] @ gram[:mark+1, mark:mark+1]
            after = w[:, :, mark:] @ gram[mark:, mark:mark+1]
            yield (*result, column, before, after)
        else:
            yield (*result, w[:, :, mark:mark+1]) if with_write else result


def trial(seeds):
    scores = []
    for key, h, clean_cov, state, noise, truth in full_observations(seeds):
        y = state+.03*noise
        cov = clean_cov+.03**2*np.eye(16)
        raw = (key.swapaxes(1, 2) @ y)[..., 0, :]
        projection = (h.swapaxes(1, 2) @ np.linalg.solve(cov, y))[..., 0, :]
        g = np.clip((raw*projection).sum(2)/(raw*raw).sum(2), 0., 1.)
        reference = np.clip((raw*truth).sum(2)/(raw*raw).sum(2), 0., 1.)
        path = np.clip((key*h).sum(1)/(key*(cov @ key)).sum(1), 0., 1.)[:, 0]
        candidates = [g[..., None]*raw, path[:, None]*raw, g[::-1, :, None]*raw,
                      raw, projection, reference[..., None]*raw]
        losses = [np.linalg.norm(x-truth, axis=2)**2 for x in candidates]
        scores.append(np.stack([*losses, g, np.broadcast_to(path, g.shape), abs(g-g[::-1])],
                               axis=-1).mean(0))
    return np.stack(scores, 1)


def verify(folder=ROOT):
    with (folder / 'marked_gate_pairs.csv').open() as stream:
        pairs = list(csv.DictReader(stream))
    with (folder / 'marked_gate.csv').open() as stream:
        summary = list(csv.DictReader(stream))
    np.testing.assert_array_equal([int(row['seed']) for row in pairs], SEEDS)
    data = np.concatenate([trial(SEEDS[i:i+64]) for i in range(0, len(SEEDS), 64)])
    panel = np.concatenate([data, data[..., :1]-data[..., 1:3]], axis=-1)
    names = (*FIELDS, 'state_minus_path', 'state_minus_swap')
    np.testing.assert_allclose(panel.mean(1), [[float(row[k]) for k in names] for row in pairs],
                               rtol=0., atol=5e-12)
    groups = {'all': panel.mean(1), **{str(lag): panel[:, i] for i, lag in enumerate(LAGS)}}
    if {(r['lag'], r['metric']) for r in summary} != {(s, key) for s in groups for key in names}:
        raise ValueError('missing reported metric or lag')
    delta = groups['all'][:, -2:]
    center = delta.mean(0)
    errors = delta.std(0, ddof=1)/np.sqrt(len(SEEDS))
    rng = np.random.default_rng(197)
    boot = np.concatenate([delta[rng.choice(len(SEEDS), (80, len(SEEDS)))].mean(1)
                           for _ in range(250)])
    factor = np.quantile((abs(boot-center)/errors).max(1), .95)
    for row in summary:
        j = names.index(row['metric'])
        values = groups[row['lag']][:, j]
        np.testing.assert_equal(int(row['seeds']), len(SEEDS))
        np.testing.assert_allclose([values.mean(), values.std(ddof=1)/np.sqrt(len(values))],
                                   [float(row['mean']), float(row['se'])], rtol=0., atol=1e-12)
        interval = [row[k] for k in ('joint_lower', 'joint_upper', 'multiplier')]
        if row['lag'] == 'all' and row['metric'] in names[-2:]:
            i = j-len(names)
            margin = factor*errors[i]
            np.testing.assert_allclose([center[i]-margin, center[i]+margin, factor],
                                       list(map(float, interval)), atol=1e-10, rtol=0.)
        else:
            np.testing.assert_array_equal(interval, ['', '', ''])
    print(f'Verified all {len(SEEDS)} seeds, {len(summary)} summary rows and both joint intervals.')


if __name__ == '__main__':
    verify()
