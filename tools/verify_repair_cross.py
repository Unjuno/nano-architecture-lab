"""Check experiment 239 from factored histories and a Euclidean ball constraint."""
from pathlib import Path
import sys

import numpy as np
from scipy.optimize import brentq

if __package__:
    from .verify_marked_gate import full_history
    from .verify_panels import verify
    from .verify_value_dimension import unit_chain
else:
    from verify_marked_gate import full_history
    from verify_panels import verify
    from verify_value_dimension import unit_chain

ROOT = Path(__file__).resolve().parents[1]
TEST = range(1165500, 1169596)
DIMS = (4, 16, 64, 256)


def transpose(x):
    return x.swapaxes(-1, -2)


def ball(singular, coords, sigma):
    """Fit unit-ball coordinates in the extra axes used to represent future values."""
    keep = singular**2 > (64.*np.finfo(float).eps*16)*np.maximum(1., singular[..., :1]**2)
    z = np.divide(coords, singular, out=np.zeros_like(coords), where=keep)
    weight = singular**2/(singular**2+sigma**2)
    outside = np.sum(z*z, -1) > 1.
    if outside.any():
        for point, w, key in zip(z[outside], weight[outside], zip(*np.nonzero(outside)), strict=True):
            scaled = point*w

            def excess(lam):
                return np.linalg.norm(scaled/(w+lam))-1. if lam else np.linalg.norm(point)-1.

            lam = brentq(excess, 0., 1.+np.linalg.norm(scaled), xtol=1.e-22, rtol=1.e-15)
            z[key] = scaled/(w+lam)
    return singular*z, coords*keep, keep.sum(-1), outside


def score(weights, gram, future, values, noise, sigma):
    # Weights: [sequence, date, key, time]. The 129 by 129 Cholesky factor
    # expresses all future values in a basis starting at the marked value.
    rows = weights[..., 63:] @ future
    mark = values[:, :, 63:64]
    measured = weights[..., :63] @ values[:, :, None, :63]+rows[..., :1] @ mark[:, :, None]
    axes = np.broadcast_to(rows[..., 1:], (*measured.shape[:-1], 128))
    model = np.concatenate([measured, axes], -1)
    true = measured @ transpose(mark[:, :, None])
    basis, singular, _ = np.linalg.svd(model, full_matrices=False)
    old = weights @ gram[:, 63:64]
    coords = (transpose(basis) @ old)[..., 0]
    answer, restricted, rank, active = ball(singular, coords, sigma)
    noisy = singular**2+sigma**2
    length = np.sum(coords*coords/noisy, -1)
    cap = coords/np.maximum(1., np.sqrt(length)[..., None])
    rhs = np.stack([coords, restricted, cap, answer], -1)
    sol = basis @ (rhs/noisy[..., None])
    oracle = np.linalg.solve(model @ transpose(model)+sigma**2*np.eye(16), true)
    prior = np.linalg.solve(weights @ gram @ transpose(weights)+sigma**2*np.eye(16), old)
    query = np.concatenate([sol, oracle, np.broadcast_to(prior, oracle.shape)], -1)
    # Conditional errors by explicit summation over innovation and noise axes.
    difference = transpose(model) @ query
    difference[..., :values.shape[-1], :] -= transpose(mark[:, :, None])
    risk = np.sum(difference**2, -2)+sigma**2*np.sum(query**2, -2)
    observed = weights @ values[:, :, None]+sigma*noise
    output = transpose(observed) @ query
    output /= np.maximum(1., np.linalg.norm(output, axis=-2, keepdims=True))
    loss = np.sum((output-transpose(mark[:, :, None]))**2, axis=-2)
    control = np.sum((coords-restricted)**2/noisy, -1)
    diff = query[..., 0:1]-query[..., 3:4]
    lower = np.sum((transpose(model) @ diff)**2, -2)+sigma**2*np.sum(diff**2, -2)
    info = np.stack([rank, control, length > 1., active], -1)
    return np.concatenate([risk, loss, info, lower], -1).mean(0)


def trial(seeds, widths=DIMS):
    t = np.arange(192)
    pulse = (t >= 64) & (t < 124)
    corr = np.where(pulse, -.6, .6)
    k = unit_chain(seeds, 0, 16, np.where(pulse, .93, .98))
    gram = np.eye(192)
    for j in range(1, 192):
        gram[:j, j] = gram[j, :j] = np.cumprod(corr[j:0:-1])[::-1]
    future = np.linalg.cholesky(gram[63:, 63:])
    maps = []
    for rate in (.5, 1.):
        beta = np.where(t < 63, .5, np.where(t == 63, 1., rate))
        maps.append(full_history(k, beta, np.full(192, .995), [64, 71, 95, 191]).swapaxes(0, 1))
    result = []
    for p in widths:
        v = np.stack([unit_chain(seeds, stream, p, corr) for stream in (1, 2)])
        suffix = [] if p == 16 else [p]
        noise = np.array([[np.random.default_rng([seed, 197, stream, *suffix])
                           .standard_normal((4, 16, p)) for seed in seeds]
                          for stream in (3, 4)])/np.sqrt(p)
        panels = [np.stack([score(weights, gram, future, v, noise, s)
                            for s in (.03, .30)], 1) for weights in maps]
        result.append(np.stack(panels, 1))
    return np.stack(result, 1)


def summaries(data):
    primary, desc = {}, {}
    channels = ('risk', 'loss')
    names = [f'{channel}_{mode}' for channel in channels for mode in 'UNDPXO']
    names += ['rank', 'null_cost', 'radial_active', 'ellipsoid_active', 'bound']
    for i, p in enumerate(DIMS):
        for j, rate in enumerate(('0.5', '1.0')):
            for h, sigma in enumerate(('0.03', '0.30')):
                tag = f'p={p} beta={rate} sigma={sigma}'
                panel = data[:, i, j, h]
                summed = sum(panel[:, k] for k in range(4))/4.
                for k, channel in enumerate(channels):
                    u, n, d, proj, exact, prior = summed[:, k*6:k*6+6].T
                    out = {'U_minus_P': u-proj, 'D_minus_P': d-proj,
                           'P_minus_X': proj-exact, 'P_minus_O': proj-prior}
                    if p == 4:
                        out.update(U_minus_N=u-n, N_minus_P=n-proj)
                    out['half'] = (u-proj)-(u-exact)/2.
                    primary.update({tag+' '+channel+'_'+key: value for key, value in out.items()})
                for l, lag in enumerate(('all', 1, 8, 32, 128)):
                    for c, metric in enumerate(names):
                        desc[tag+f' lag={lag}', metric] = panel[:, l-1, c] if l else summed[:, c]
    return primary, desc


if __name__ == '__main__':
    folder = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT
    batches = []
    for i in range(0, len(TEST), 16):
        batches.append(trial(TEST[i:i+16]))
        if len(batches) % 16 == 0:
            print(i+16, 'reference seeds', flush=True)
    verify(folder/'repair_cross.csv', 239, TEST, *summaries(np.concatenate(batches)), tolerance=1.e-8)
