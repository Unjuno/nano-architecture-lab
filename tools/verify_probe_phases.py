"""Experiment 235 with explicit coefficients of every previous and subsequent value."""
from pathlib import Path
import sys

import numpy as np

if __package__:
    from .verify_value_dimension import history, unit_chain
    from .verify_panels import verify
else:
    from verify_value_dimension import history, unit_chain
    from verify_panels import verify

ROOT = Path(__file__).resolve().parents[1]
TEST = range(1148700, 1152796)
DIMS = [4, 16, 64, 256]


def pair_scores(k, values, estimates, rate):
    """Extract L and G from projections expressed only in value coordinates."""
    p = values.shape[-1]
    result = np.zeros((*values.shape[:-1], 2))
    times = np.arange(192)
    decay = .995**times
    write = np.where(times < 63, .5, np.where(times == 63, 1., rate))
    residual = (values-estimates)*(write/decay)[:, None]
    normalized = np.zeros((*values.shape[:2], 16, p))

    def ip(a, b):
        return np.sum(a*b, axis=-1, keepdims=True)

    for j in range(191):
        v = values[:, :, j]
        normalized += k[:, j, :, None]*residual[:, :, j, None, :]
        y = (1.-write[j])*estimates[:, :, j]+write[j]*v
        direction = y/np.linalg.norm(y, axis=-1, keepdims=True)
        left = ip(v, direction)*direction
        extra = ((v-left)[..., None, :] @ normalized.swapaxes(2, 3) @ normalized)[..., 0, :]
        extra *= decay[j]**2
        extra -= ip(direction, extra)*direction
        scale = np.linalg.norm(extra, axis=-1, keepdims=True)
        use = (scale > 1.e-12) & (np.linalg.norm(v-left, axis=-1, keepdims=True) > 1.e-12)
        extra /= np.where(use, scale, np.inf)
        right = left+ip(v, extra)*extra
        for c, proj in enumerate((left, right)):
            power = ip(proj, proj).clip(0., 1.)
            factor = (p-1)/(2.+(p-3)*power)
            result[:, :, j+1, c] = (factor*ip(proj, values[:, :, j+1]))[..., 0]
    return np.clip(result, -1., 1.)


def direct(keys, values, noise, mapping, rate, corr):
    pair = pair_scores(keys, values, mapping.prediction @ values, rate)
    target = values[:, :, 63]
    written = (values @ target[..., None])[..., 0]
    weights = np.ones_like(pair)
    weights[:, :, :63] = np.cumprod(pair[:, :, 63:0:-1], axis=2)[:, :, ::-1]
    weights[:, :, 64:] = np.cumprod(pair[:, :, 64:], axis=2)
    truth = np.ones(192)
    truth[:63] = np.cumprod(corr[63:0:-1])[::-1]
    truth[64:] = np.cumprod(corr[64:])
    truth = np.broadcast_to(truth, written.shape)
    control = np.stack([weights[..., 0], weights[..., 1], written, truth], axis=-1)
    # Measured prefix means *individual* dot products, not products of adjacent ones.
    columns = np.concatenate([control[:, :, :64, [0, 0, 1, 1, 2, 2, 3, 2]],
                              control[:, :, 64:, [0, 1, 0, 1, 0, 1, 3, 3]]], axis=2)
    q = mapping.state @ columns[:, :, None]
    oracle = mapping.state @ written[:, :, None, :, None]
    y = mapping.state @ values[:, :, None]+.03*noise
    raw = y.swapaxes(-1, -2) @ q
    norm2 = np.sum(raw*raw, -2, keepdims=True)
    e = raw*(np.sum(q*q, -2, keepdims=True)/norm2)
    u, s, vh = np.linalg.svd(y, full_matrices=False)
    penalty = np.sum(s*s, -1, keepdims=True)/values.shape[-1]
    z = vh.swapaxes(-1, -2) @ ((s/(s*s+penalty))[..., None]*(u.swapaxes(-1, -2) @ q))
    output = np.concatenate([e, z], axis=-1)
    output /= np.maximum(1., np.linalg.norm(output, axis=-2, keepdims=True))
    losses = ((output-target[:, :, None, :, None])**2).sum(-2)
    tracking = ((q-oracle)**2).sum(-2)
    effect = ((q[..., -2]-q[..., -1])**2).sum(-1, keepdims=True)
    return np.concatenate([losses, tracking, effect], -1).mean(0)


def trial(seeds, widths=DIMS):
    times = np.arange(192)
    pulse = (times >= 64) & (times < 124)
    corr = np.where(pulse, -.6, .6)
    keys = unit_chain(seeds, 0, 16, np.where(pulse, .93, .98))
    gram = np.eye(192)
    for t in range(1, 192):
        gram[:t, t] = gram[t, :t] = np.cumprod(corr[t:0:-1])[::-1]
    maps = [(history(keys, rate, gram), rate) for rate in (.5, 1.)]
    result = []
    for p in widths:
        suffix = [] if p == 16 else [p]
        v = np.stack([unit_chain(seeds, stream, p, corr) for stream in (1, 2)])
        noise = np.array([[np.random.default_rng([seed, 197, stream, *suffix])
                           .standard_normal((4, 16, p)) for seed in seeds]
                          for stream in (3, 4)])/np.sqrt(p)
        result.append(np.stack([direct(keys, v, noise, m, rate, corr) for m, rate in maps], 1))
    return np.stack(result, 2)


def summaries(data):
    primary, desc = {}, {}
    names = 'LL LG GL GG XL XG HH XH'.split()
    labels = [f'{m}_{name}' for m in 'EZD' for name in names]+['predicted']
    common = [(0, 3), (0, 4), (3, 5), (6, 7)]
    extra = [(0, 2), (1, 3), (0, 1), (2, 3), (4, 5), (5, 7)]
    for i, beta in enumerate(['0.5', '1.0']):
        for j, p in enumerate(DIMS):
            tag = f'beta={beta} p={p}'
            grid = data[:, i, j]
            mean = grid.mean(1)
            for start, mode in ((0, 'E'), (8, 'Z'), (16, 'D')):
                comparisons = common if i else common+extra
                if start == 16:
                    comparisons = common[1:]
                x = mean[:, start:start+8]
                for l, r in comparisons:
                    key = f'{tag} {mode}_{names[l]}_minus_{names[r]}'
                    primary[key] = x[:, l]-x[:, r]
                if i == 0 and start < 16:
                    primary[f'{tag} {mode}_interaction'] = (x[:, 0]-x[:, 1])-(x[:, 2]-x[:, 3])
            primary[tag+' calibration'] = mean[:, 22]-mean[:, 23]-mean[:, 24]
            for t, lag in enumerate(['all', 1, 8, 32, 128]):
                for k, name in enumerate(labels):
                    desc[f'{tag} lag={lag}', name] = grid[:, t-1, k] if t else mean[:, k]
    return primary, desc


if __name__ == '__main__':
    folder = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT
    batches = []
    for i in range(0, len(TEST), 32):
        batches.append(trial(TEST[i:i+32]))
        if len(batches) % 8 == 0:
            print(i+32, 'reference seeds', flush=True)
    verify(folder/'probe_phases.csv', 235, TEST, *summaries(np.concatenate(batches)), tolerance=1.e-10)
