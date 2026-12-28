"""Experiment 227 via full history, direct row-space projection and the beta CDF."""
from pathlib import Path
import sys

import numpy as np
from scipy.special import betainc

if __package__:
    from .verify_marked_gate import directions, full_history
    from .verify_panels import verify
else:
    from verify_marked_gate import directions, full_history
    from verify_panels import verify

ROOT = Path(__file__).resolve().parents[1]
SEEDS = range(1094300, 1102492)
WIDTHS = [17, 24, 64]
PATHS = [('pulse', .93, -.6), ('boundary', .93, -.995/1.86),
         ('mild', .93, -.3), ('oblique', .50, -.6), ('positive', .93, .1)]
NAMES = 'half three_quarters full peak full_worse probability overlap outside2 peak_rate'.split()


def generate(seeds, stream, width, edge):
    suffix = [] if not stream else [width]
    normals = np.stack([np.random.default_rng([seed, 197, stream, *suffix]).standard_normal((65, width))
                        for seed in seeds])
    return directions(normals, np.r_[np.full(64, .6 if stream else .98), edge])


def project(state, vector):
    q, _ = np.linalg.qr(state.swapaxes(-1, -2))
    coefficient = q.swapaxes(-1, -2) @ vector[..., None]
    return np.sum((vector-(q @ coefficient)[..., 0])**2, axis=-1)


def check(keys, values, state, a, corr):
    k = keys[:, -1]
    old, new = values[:, -2], values[:, -1]
    y = .995*state
    innovation = new-(k[:, None] @ y)[:, 0]
    delta = k[..., None]*innovation[:, None, :]

    def error(gate):
        return project(y+gate*delta, old)

    # Compute ||S^+ k|| via SVD, rather than using the moving-axis QR frame.
    u, s, _ = np.linalg.svd(state, full_matrices=False)
    scale = 1./np.linalg.norm((k[:, None] @ u)[:, 0]/s, axis=-1)
    length = np.einsum('ij,ij->i', keys[:, -2], k)*scale
    cutoff = (-.995/2.*scale-corr*length)/np.sqrt((1.-corr**2)*(1.-length**2))
    half_dim = .5*(values.shape[-1]-2)
    probability = betainc(half_dim, half_dim, np.clip((1.-cutoff)/2., 0., 1.))
    peak = 1. if corr >= 0. else 1./(1.-a*corr/.995)
    half, full = error(.5), error(1.)
    return np.column_stack([half, error(.75), full, error(peak), full > half, probability,
                            length, project(state, new), np.full(len(k), peak)])


def trial(seeds):
    keys = {a: generate(seeds, 0, 16, a) for a in (.5, .93)}
    transfer, = full_history(keys[.93][:, :64], np.r_[np.full(63, .5), 1.],
                             np.full(64, .995), [63])
    result = []
    for p in WIDTHS:
        panels = []
        for index in (1, 2):
            panel = []
            for _, a, r in PATHS:
                values = generate(seeds, index, p, r)
                state = transfer @ values[:, :64]
                panel.append(check(keys[a], values, state, a, r))
            panels.append(np.stack(panel, axis=1))
        result.append(.5*(panels[0]+panels[1]))
    return np.stack(result, axis=1)


def summaries(data):
    primary, desc = {}, {}
    for i, p in enumerate(WIDTHS):
        for j, (name, a, corr) in enumerate(PATHS):
            key = f'p={p} {name}'
            panel = data[:, i, j].T
            for field, value in zip(NAMES, panel, strict=True):
                desc[key, field] = value
            half, three, full, worst, above, prob = panel[:6]
            primary[key+' full_minus_half'] = full-half
            primary[key+' chance'] = above-.5
            primary[key+' calibration'] = above-prob
            if corr < 0.:
                primary[key+' peak_minus_half'] = worst-half
                primary[key+' peak_minus_full'] = worst-full
            primary[key+' peak_minus_three'] = worst-three
    return primary, desc


if __name__ == '__main__':
    directory = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT
    batches = []
    for i in range(0, len(SEEDS), 128):
        batches.append(trial(SEEDS[i:i+128]))
        if len(batches) % 4 == 0:
            print(i+128, 'reference seeds', flush=True)
    verify(directory/'row_turn.csv', 227, SEEDS, *summaries(np.concatenate(batches)),
           tolerance=1.e-10)
