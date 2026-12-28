"""Reconstruct 214 with dense history maps, a Gram limit and singular value decompositions."""
from pathlib import Path
from typing import NamedTuple

import numpy as np
from scipy.linalg import solve_triangular

if __package__:
    from .verify_innovation import correlation_column
    from .verify_marked_gate import full_history
    from .verify_panels import verify as compare
else:
    from verify_innovation import correlation_column
    from verify_marked_gate import full_history
    from verify_panels import verify as compare

ROOT = Path(__file__).resolve().parents[1]
SEEDS = range(914600, 922792)
DIMS = (4, 16, 64, 256, 1024)
OBSERVATIONS = (64, 71, 95, 191)


class Map(NamedTuple):
    prediction: np.ndarray
    state: np.ndarray
    cov: np.ndarray
    cross: np.ndarray
    limiting: np.ndarray
    risks: np.ndarray


def unit_chain(seeds, index, width, rates):
    suffix = [] if width == 16 else [width]
    raw = np.stack([np.random.default_rng([s, 197, index, *suffix]).standard_normal((192, width))
                    for s in seeds])
    # Divide the tangent before multiplying by the sine. This keeps the input
    # path fixed even for small p, where trajectories can magnify rounding.
    raw[:, 0] /= np.linalg.norm(raw[:, 0], axis=-1, keepdims=True)
    for j in range(1, 192):
        previous = raw[:, j-1]
        current = raw[:, j]
        current -= (current*previous).sum(-1, keepdims=True)*previous
        current /= np.linalg.norm(current, axis=-1, keepdims=True)
        current *= np.sqrt(1.-rates[j]**2)
        current += rates[j]*previous
    return raw


def history(keys, rate, gram):
    time = np.arange(192)
    beta = np.where(time > 63, rate, np.where(time == 63, 1., .5))
    alpha = np.full(192, .995)
    # The prediction x satisfies x=L(v-x), with no dependency on future values.
    decay = .995**np.maximum(0, time[:, None]-time[None, :])
    matrix = (keys @ keys.swapaxes(-1, -2))*np.tril(decay, -1)*beta[None, :]
    prediction = np.stack([solve_triangular(np.eye(192)+a, a, lower=True, unit_diagonal=True)
                           for a in matrix])
    cross = prediction @ gram
    size = np.sqrt(np.maximum((cross*prediction).sum(-1), 0.))
    cosine = np.diagonal(cross, axis1=1, axis2=2)/np.where(size > 0., size, 1.)
    column = correlation_column(np.clip(cosine, -1., 1.), 63)
    w = full_history(keys, beta, alpha, OBSERVATIONS).swapaxes(0, 1)
    cov = w @ gram @ w.swapaxes(-1, -2)+.03**2*np.eye(16)
    h = w @ gram[:, 63:64]
    limiting = w @ column[:, None]
    # Work in coordinates where J(x) = 1 - ||target||² + ||L'x - target||².
    lower = np.linalg.cholesky(cov)
    target = np.linalg.solve(lower, h)
    z = np.linalg.solve(lower, limiting)
    direction = lower.swapaxes(-1, -2) @ limiting

    def squared(x):
        return (x*x).sum((-1, -2))

    amount = squared(limiting)/np.sqrt(squared(direction))
    e = direction*(np.minimum(1., amount)/np.sqrt(squared(direction)))[..., None, None]
    z /= np.maximum(1., np.sqrt(squared(z)))[..., None, None]
    c = 1.-squared(target)
    stats = np.stack([c+squared(e-target), c+squared(z-target), c, squared(h-limiting),
                      squared(target), np.zeros_like(c)], -1)
    return Map(prediction, w, cov, h, limiting, stats)


def finite(mapping, values, noise):
    predictions = mapping.prediction @ values
    size = np.linalg.norm(predictions, axis=-1)
    similarity = (predictions*values).sum(-1)/np.where(size > 0., size, 1.)
    proxy = mapping.state @ correlation_column(np.clip(similarity, -1., 1.), 63)[:, None]
    observed = mapping.state @ values[:, None]+.03*noise
    cov = mapping.cov
    h = mapping.cross
    width = values.shape[-1]
    # YY' need not be invertible. Only its non-null singular values enter these reads.
    u, s, vt = np.linalg.svd(observed, full_matrices=False)
    penalty = (s*s).sum(-1)/width
    right = vt.swapaxes(-1, -2)
    ridge = (s/(s*s+penalty[..., None]))[..., None]
    projected = right @ (ridge*(u.swapaxes(-1, -2) @ np.concatenate([proxy, h], -1)))
    z, hread = projected[..., 0], projected[..., 1]
    eig, basis = np.linalg.eigh(cov)
    coords = basis.swapaxes(-1, -2) @ np.concatenate([proxy, proxy, h], -1)
    shifted = eig[..., None]+penalty[..., None, None]*np.array([1., 0., 0.])
    outputs = observed.swapaxes(-1, -2) @ (basis @ (coords/shifted))
    b, p, c = [outputs[..., j] for j in range(3)]
    raw = (observed.swapaxes(-1, -2) @ proxy)[..., 0]
    raw_norm = np.linalg.norm(raw, axis=-1)
    if np.any(raw_norm == 0.):
        raise ArithmeticError('unexpected exact zero projection')
    e_size = (proxy**2).sum((-1, -2))/raw_norm
    e = (np.minimum(1., e_size)/raw_norm)[..., None]*raw
    proposal = np.stack([z, hread, b, p], axis=-2)
    magnitude = np.linalg.norm(proposal, axis=-1)
    bounded = proposal/np.maximum(1., magnitude)[..., None]
    truth = values[:, None, 63]
    losses = np.stack([np.linalg.norm(x-truth, axis=-1)**2 for x in
                       (e, *np.moveaxis(bounded, -2, 0), c)], -1)
    change = observed @ observed.swapaxes(-1, -2)-cov
    diagnostics = np.stack([penalty, (change**2).sum((-1, -2))/(cov**2).sum((-1, -2)),
                            ((proxy-mapping.limiting)**2).sum((-1, -2)),
                            (losses[..., 1]-mapping.risks[..., 1])**2, e_size > 1.], -1)
    return np.concatenate([losses, diagnostics, magnitude > 1., np.zeros((*penalty.shape, 1))], -1)


def trial(seeds, widths=DIMS):
    time = np.arange(192)
    inside = (time >= 64) & (time < 124)
    rates = np.where(inside, -.6, .6)
    keys = unit_chain(seeds, 0, 16, np.where(inside, .93, .98))
    gram = np.eye(192)
    for j in range(1, 192):
        gram[:j, j] = gram[j, :j] = np.cumprod(rates[j:0:-1])[::-1]
    maps = [history(keys, beta, gram) for beta in (.5, 1.)]
    panels = []
    for width in widths:
        scores = []
        for index in (1, 2):
            values = unit_chain(seeds, index, width, rates)
            suffix = [] if width == 16 else [width]
            noise = np.stack([np.random.default_rng([s, 197, index+2, *suffix])
                              .standard_normal((4, 16, width)) for s in seeds])/np.sqrt(width)
            scores.append(np.stack([finite(m, values, noise) for m in maps], 1))
        panels.append((scores[0]+scores[1])/2)
    return np.stack(panels, 2), np.stack([m.risks for m in maps], 1)


def summaries(data, limit):
    actual = ('E Z H B P C eta moment_error proxy_error Z_error_to_limit E_clipped Z_clipped '
              'H_clipped B_clipped P_clipped missing').split()
    theoretical = 'J_E J_Z J_C proxy_bias_squared predicted_power identity_error'.split()
    contrasts, descriptive = {}, {}

    def summarise(name, block, fields):
        for i, lag in enumerate(('all', 1, 8, 32, 128)):
            panel = block[:, i-1] if i else block.mean(1)
            for j, field in enumerate(fields):
                descriptive[f'{name} lag={lag}', field] = panel[:, j]

    for i, beta in enumerate(('0.5', '1.0')):
        header = 'beta='+beta
        summarise(header+' limit', limit[:, i], theoretical)
        for j, p in enumerate(DIMS):
            label = f'{header} p={p}'
            block = data[:, i, j]
            for a, b in ((0, 1), (1, 2), (1, 3), (3, 4), (4, 5), (1, 5), (2, 5)):
                contrasts[f'{label} {actual[a]}_minus_{actual[b]}'] = (block[..., a]-block[..., b]).mean(1)
            contrasts[label+' C_minus_J_C'] = (block[..., 5]-limit[:, i, :, 2]).mean(1)
            summarise(label, block, actual)
        delta = (data[:, i, 0]-data[:, i, -1]).mean(1)
        for j in (7, 8, 9):
            contrasts[f'{header} p4_minus_p1024 {actual[j]}'] = delta[:, j]
        contrasts[header+' p4_minus_p1024 Z_minus_C'] = delta[:, 1]-delta[:, 5]
        contrasts[header+' J_Z_minus_J_C'] = (limit[:, i, :, 1]-limit[:, i, :, 2]).mean(1)
        contrasts[header+' J_E_minus_J_Z'] = (limit[:, i, :, 0]-limit[:, i, :, 1]).mean(1)
    return contrasts, descriptive


def collect():
    groups = []
    for start in range(0, len(SEEDS), 32):
        groups.append(trial(SEEDS[start:start+32]))
        if len(groups) % 16 == 0:
            print(f'{start+32} reference seeds', flush=True)
    return tuple(np.concatenate(items) for items in zip(*groups, strict=True))


def verify(folder=ROOT, data=None):
    if data is None:
        data = collect()
    compare(folder / 'value_dimension.csv', 214, SEEDS, *summaries(*data))


if __name__ == '__main__':
    verify()
