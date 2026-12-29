"""Independent experiment 240. Propagate dense joint covariances, then project and truncate."""
from pathlib import Path
import sys

import numpy as np

if __package__:
    from .verify_marked_gate import full_history
    from .verify_panels import verify
    from .verify_value_dimension import unit_chain
else:
    from verify_marked_gate import full_history
    from verify_panels import verify
    from verify_value_dimension import unit_chain

ROOT = Path(__file__).resolve().parents[1]
TEST = range(1169700, 1173796)
RANKS = (0, 2, 4, 8)


def transpose(x):
    return x.swapaxes(-2, -1)


def compress(block, protected, ceiling, mass):
    """Remove the projection on the current and target values before compression."""
    d = block.shape[-1]-2
    delta = block[:, 1:, :d, :d]-protected[:, None]
    eig, axis = np.linalg.eigh(.5*(delta+transpose(delta)))
    eig = np.maximum(eig, 0.)
    keep = np.arange(d)[None, :] >= d-np.array(RANKS)[:, None]
    lost = np.where(keep, 0., eig)
    preserved = np.where(keep, eig, 0.)
    block[:, 1:, :d, :d] = protected[:, None]+(axis*preserved[:, :, None]) @ transpose(axis)
    return ceiling+lost.max(-1), mass+lost.sum(-1)


def history(keys, corr, rate, state, target):
    n, d, _ = state.shape
    initial = np.concatenate([state, target[:, None], target[:, None]], 1)
    moment = np.repeat((initial @ transpose(initial))[:, None], len(RANKS)+1, axis=1)
    q = moment[:, 0, :d, -1:]
    ceiling, mass = compress(moment, q @ transpose(q), 0., 0.)
    decay = .995
    for t in range(64, 192):
        k = keys[:, t]
        z = rate*k
        r = corr[t]
        # A single matrix acts on [S, v_current, v_mark]. The innovation
        # direction enters both the state and the new current value.
        change = np.zeros((n, d+2, d+2))
        change[:, :d, :d] = decay*(np.eye(d)-z[..., None]*k[:, None])
        change[:, :d, -2] = r*z
        change[:, -2, -2] = r
        change[:, -1, -1] = 1.
        injection = np.column_stack([z, np.ones(n), np.zeros(n)])[:, None, :, None]
        linear = change[:, None]
        moment = linear @ moment @ transpose(linear)+(1.-r*r)*(injection @ transpose(injection))
        pair = moment[:, 0, -2:, -2:]
        both = moment[:, 0, :d, -2:]
        protect = both @ np.linalg.solve(pair, transpose(both))
        ceiling, mass = compress(moment, protect, decay**2*ceiling, decay**2*mass)
        if t in (64, 71, 95, 191):
            rest = moment[:, :1, :d, :d]-moment[:, 1:, :d, :d]
            checks = np.stack([np.trace(rest, axis1=-1, axis2=-2), mass,
                               np.linalg.eigvalsh(rest)[..., -1], ceiling], -1)
            yield moment[:, :, :d, :d], moment[:, 0, :d, -1:], checks


def score(weights, gram, pack, target, observed, sigma):
    measured, q, info = pack
    full = measured[:, 0]
    n, d, _ = full.shape
    eye = np.eye(d)
    old = weights @ gram @ transpose(weights)
    prior = np.linalg.solve(old+sigma**2*eye, weights @ gram[:, 63:64])
    oracle = np.linalg.solve(full+sigma**2*eye, q)
    offsets = np.stack([np.zeros_like(info[..., 1]), info[..., 1]/d, info[..., 3]], -1)
    matrices = measured[:, 1:, None]+(offsets+sigma**2)[..., None, None]*eye
    reduced = np.linalg.solve(matrices, q[:, None, None]).reshape(n, -1, d)
    all_codes = np.concatenate([prior, oracle, transpose(reduced)], -1)
    residual = ((full+sigma**2*eye) @ all_codes)-2.*q
    expected = 1.+np.sum(all_codes*residual, -2)
    output = transpose(observed) @ all_codes
    u, s, vt = np.linalg.svd(observed, full_matrices=False)
    gamma = (s*s).sum(-1, keepdims=True)/observed.shape[-1]
    empirical = transpose(vt) @ ((s/(s*s+gamma))[..., None]*(transpose(u) @ q))
    output = np.concatenate([output, empirical], -1)
    output /= np.maximum(1., np.linalg.norm(output, axis=-2, keepdims=True))
    errors = np.sum((output-target[..., None])**2, -2)
    return np.column_stack([expected, errors, info.reshape(n, -1)])


def trial(seeds, widths=(16, 256)):
    t = np.arange(192)
    pulse = (t >= 64) & (t < 124)
    corr = np.where(pulse, -.6, .6)
    keys = unit_chain(seeds, 0, 16, np.where(pulse, .93, .98))
    gram = np.eye(192)
    for j in range(1, 192):
        gram[:j, j] = gram[j, :j] = np.cumprod(corr[j:0:-1])[::-1]
    maps = []
    for rate in (.5, 1.):
        beta = np.where(t < 63, .5, np.where(t == 63, 1., rate))
        history_maps = full_history(keys, beta, np.full(192, .995), [63, 64, 71, 95, 191])
        maps.append(np.tile(history_maps.swapaxes(0, 1), (2, 1, 1, 1)))
    result = []
    for p in widths:
        v = np.concatenate([unit_chain(seeds, stream, p, corr) for stream in (1, 2)])
        suffix = [] if p == 16 else [p]
        noise = np.array([np.random.default_rng([seed, 197, stream, *suffix])
                          .standard_normal((4, 16, p)) for stream in (3, 4) for seed in seeds])/np.sqrt(p)
        panels = []
        for rate, weights in zip((.5, 1.), maps, strict=True):
            clean = weights @ v[:, None]
            target = v[:, 63]
            dates = []
            for j, pack in enumerate(history(np.tile(keys, (2, 1, 1)), corr, rate,
                                             clean[:, 0], target)):
                dates.append(np.stack([score(weights[:, j+1], gram, pack, target,
                                             clean[:, j+1]+s*noise[:, j], s)
                                       for s in (.03, .30)], 1))
            panels.append(np.mean(np.split(np.stack(dates, 2), 2), 0))
        result.append(np.stack(panels, 1))
    return np.stack(result, 1)


def summaries(data):
    primary, desc = {}, {}
    names = 'O X T0 A0 U0 T2 A2 U2 T4 A4 U4 T8 A8 U8 Z'.split()
    metrics = ['risk_'+m for m in names[:-1]]+['loss_'+m for m in names]
    diagnostics = [f'{field}{k}' for k in (0, 2, 4, 8)
                   for field in ('lost', 'trace_limit', 'peak', 'peak_limit')]
    risk = [(2, 3), (8, 9), (11, 12), (10, 9), (13, 12), (8, 11), (9, 12), (12, 1), (0, 12)]
    loss = [(2, 3), (5, 6), (8, 9), (11, 12), (10, 9), (13, 12), (8, 11), (3, 6),
            (6, 9), (9, 12), (12, 1), (0, 9), (0, 12), (14, 9), (14, 12), (0, 1)]
    for i, p in enumerate((16, 256)):
        for j, rate in enumerate(('0.5', '1.0')):
            tag = f'p={p} beta={rate}'
            for h, sigma in enumerate(('0.03', '0.30')):
                name = tag+' sigma='+sigma
                panel = data[:, i, j, h]
                avg = sum(panel[:, k] for k in range(4))/4.
                for offset, group, compare in [(0, 'risk', risk), (14, 'loss', loss)]:
                    for left, right in compare:
                        key = f'{name} {group}_{names[left]}_minus_{names[right]}'
                        primary[key] = avg[:, offset+left]-avg[:, offset+right]
                primary[name+' loss_keep80'] = .2*avg[:, 14]+.8*avg[:, 15]-avg[:, 26]
                for l, lag in enumerate(('all', 1, 8, 32, 128)):
                    for col, label in enumerate(metrics+(diagnostics if h == 0 else [])):
                        key = name if col < 29 else tag
                        desc[key+f' lag={lag}', label] = panel[:, l-1, col] if l else avg[:, col]
            first = data[:, i, j, 0]
            primary[tag+' lost4_minus_lost8'] = (first[..., 37]-first[..., 41]).mean(1)
    return primary, desc


if __name__ == '__main__':
    folder = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT
    batches = []
    for i in range(0, len(TEST), 16):
        batches.append(trial(TEST[i:i+16]))
        if len(batches) % 16 == 0:
            print(i+16, 'reference seeds', flush=True)
    verify(folder/'residual_rank.csv', 240, TEST, *summaries(np.concatenate(batches)), tolerance=1.e-8)
