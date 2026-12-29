"""Experiment 236 using history maps, orthogonal innovations, and spectral solves."""
from pathlib import Path
import sys

import numpy as np

if __package__:
    from .verify_panels import verify
    from .verify_probe_phases import pair_scores
    from .verify_value_dimension import history, unit_chain
else:
    from verify_panels import verify
    from verify_probe_phases import pair_scores
    from verify_value_dimension import history, unit_chain

ROOT = Path(__file__).resolve().parents[1]
TEST = range(1152900, 1156996)
DIMS = (4, 16, 64, 256)


def transpose(matrix):
    return matrix.swapaxes(-2, -1)


def conditional(weights, prefix, rates):
    """Replace each future value by a multiple of the preceding one plus a new axis."""
    target = prefix[..., -1:, :]
    mean = weights[..., :64] @ prefix[..., None, :, :]
    after = weights[..., 64:]
    # Eliminate v_last, then v_penultimate, etc. Each added axis is orthogonal
    # in expectation to all past values, and has squared length 1-r_i^2.
    future = np.zeros_like(mean[..., :1])
    columns = []
    for t in range(127, -1, -1):
        coef = after[..., t:t+1]+future
        ratio = rates[..., t, None, None, None]
        columns.append(coef*np.sqrt(1.-ratio*ratio))
        future = coef*ratio
    mean += future*target[..., None, :, :]
    matrix = np.concatenate([mean, *columns], -1)
    return matrix @ transpose(matrix), mean @ transpose(target[..., None, :, :])


def spectrum(matrix, column, sigma):
    values, vectors = np.linalg.eigh(matrix)
    scaled = (transpose(vectors) @ column)/(values[..., None]+sigma*sigma)
    return vectors @ scaled


def coefficients(mapping, values, pairs, corr):
    weights = mapping.state
    prefix = values[:, :, :64]
    clean = weights @ values[:, :, None]
    cov = weights @ corr @ transpose(weights)
    q = weights @ corr[:, 63:64]
    true = np.broadcast_to(corr[63:191, 64:192].diagonal(), pairs.shape[:-2]+(128,))
    mx, qx = conditional(weights, prefix, true)
    refined = conditional(weights, prefix, pairs[..., 64:, 1])
    simple = conditional(weights, prefix, pairs[..., 64:, 0])
    return clean, cov, q, mx, qx, refined, simple


def evaluate(inputs, noise, target, sigma):
    clean, m, q, x, g, refined, simple = inputs
    oo = spectrum(m, q, sigma)
    xo = spectrum(m, g, sigma)
    ox = spectrum(x, q, sigma)
    xx = spectrum(x, g, sigma)
    codes = np.concatenate([np.broadcast_to(oo, xx.shape), xo, ox, xx,
                            spectrum(*refined, sigma), spectrum(*simple, sigma)], -1)
    observed = clean+sigma*noise
    outputs = transpose(observed) @ codes
    direction = refined[1]
    direct = transpose(observed) @ direction
    e = direct*(np.sum(direction**2, axis=-2, keepdims=True)/
                np.sum(direct**2, axis=-2, keepdims=True))
    u, s, vt = np.linalg.svd(observed, full_matrices=False)
    ridge = np.sum(s**2, -1, keepdims=True)/observed.shape[-1]
    z = transpose(vt) @ ((s/(s*s+ridge))[..., None]*(transpose(u) @ direction))
    merged = np.concatenate([outputs, e, z], -1)
    clipped = merged/np.maximum(1., np.linalg.norm(merged, axis=-2, keepdims=True))
    scored = np.concatenate([clipped, outputs[..., [0, 3]]], -1)
    error = np.sum((scored-target[..., None, :, None])**2, -2)
    # Risk is evaluated by expansion, and the expected gain by subtracting risks.
    def risk(w):
        return 1.+(transpose(w) @ (x @ w+sigma*sigma*w-2.*g))[..., 0]
    optimal = risk(xx)
    return np.concatenate([error, optimal, risk(oo)-optimal], -1).mean(0)


def trial(seeds, widths=DIMS):
    t = np.arange(192)
    pulse = (t >= 64) & (t < 124)
    corr = np.where(pulse, -.6, .6)
    k = unit_chain(seeds, 0, 16, np.where(pulse, .93, .98))
    gram = np.eye(192)
    for j in range(1, 192):
        gram[:j, j] = gram[j, :j] = np.cumprod(corr[j:0:-1])[::-1]
    maps = [(history(k, b, gram), b) for b in (.5, 1.)]
    result = []
    for p in widths:
        v = np.stack([unit_chain(seeds, stream, p, corr) for stream in (1, 2)])
        suffix = [] if p == 16 else [p]
        noise = np.array([[np.random.default_rng([seed, 197, stream, *suffix])
                           .standard_normal((4, 16, p)) for seed in seeds]
                          for stream in (3, 4)])/np.sqrt(p)
        panels = []
        for mapping, b in maps:
            pairs = pair_scores(k, v, mapping.prediction @ v, b)
            prepared = coefficients(mapping, v, pairs, gram)
            panels.append(np.stack([evaluate(prepared, noise, v[:, :, 63], s)
                                    for s in (.03, .3)], axis=1))
        result.append(np.stack(panels, axis=1))
    return np.stack(result, axis=1)


def summaries(data):
    names = 'OO XO OX XX G L E Z raw_OO raw_XX risk_XX predicted'.split()
    pairs = [(0, 3), (1, 3), (2, 3), (0, 1), (0, 2), (0, 4), (6, 4), (7, 4)]
    primary, desc = {}, {}
    for i, p in enumerate(DIMS):
        for j, beta in enumerate(('0.5', '1.0')):
            for k, noise in enumerate(('0.03', '0.30')):
                tag = f'p={p} beta={beta} sigma={noise}'
                panel = data[:, i, j, k]
                averages = sum(panel[:, u] for u in range(4))/4.
                for l, r in pairs+([] if j else [(5, 4), (4, 3)]):
                    primary[f'{tag} {names[l]}_minus_{names[r]}'] = averages[:, l]-averages[:, r]
                oo, xo, ox, xx, _, _, _, _, raw, exact, risk, gain = averages.T
                primary[tag+' interaction'] = (oo-xo)-(ox-xx)
                primary[tag+' raw_gain'] = raw-exact
                primary[tag+' predicted'] = gain
                primary[tag+' calibration'] = raw-(exact+gain)
                primary[tag+' raw_minus_risk'] = exact-risk
                for u, lag in enumerate(('all', 1, 8, 32, 128)):
                    for col, name in enumerate(names):
                        desc[f'{tag} lag={lag}', name] = panel[:, u-1, col] if u else averages[:, col]
    return primary, desc


if __name__ == '__main__':
    folder = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT
    batches = []
    for i in range(0, len(TEST), 32):
        batches.append(trial(TEST[i:i+32]))
        if len(batches) % 8 == 0:
            print(i+32, 'reference seeds', flush=True)
    verify(folder/'measured_moments.csv', 236, TEST, *summaries(np.concatenate(batches)),
           tolerance=1.e-8)
