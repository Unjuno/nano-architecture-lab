"""Check 244 via dense solves and explicit perturbations in state coordinates."""
from pathlib import Path
import sys

import numpy as np

if __package__:
    from .verify_panels import verify
    from .verify_row_transport import cap, inputs, length2, times, transpose
else:
    from verify_panels import verify
    from verify_row_transport import cap, inputs, length2, times, transpose

ROOT = Path(__file__).resolve().parents[1]
TEST = range(1248000, 1252096)


def half(x):
    return x.astype('e').astype('d')


def select(state, inverse, query, penalty):
    # query: [3 methods, 2 sigmas, 2 draws, batch, 16].
    near = half(query)
    gap = query-near
    # Find the other endpoint of each binary16 interval by sorting its
    # nonnegative representable values. The tested queries are small.
    levels = np.arange(0x7c00, dtype=np.uint16).view('e').astype('d')
    k = np.searchsorted(levels, np.abs(query))
    lower = np.copysign(levels[np.maximum(0, k-1)], query)
    upper = np.copysign(levels[k], query)
    second = np.where(gap == 0., near, np.where(near == lower, upper, lower))
    neighbors = near[..., None, :]+np.eye(16)*(second-near)[..., None, :]
    candidates = np.concatenate([near[..., None, :], neighbors], axis=-2)
    errors = candidates-query[..., None, :]
    through_state = errors @ state
    forward = length2(through_state)+penalty*length2(errors)
    back = length2(through_state+penalty[..., None]*(errors @ transpose(inverse)))
    joint = np.where(forward[2] > forward[2, ..., :1], np.inf, back[2])
    which = np.stack([a.argmin(-1) for a in [back[0], forward[1], joint]])
    codes = np.take_along_axis(candidates, which[..., None, None], axis=-2)[..., 0, :]
    return codes, (which > 0)


def replay(keys, values, noise, rate):
    state = np.zeros((2, len(keys), 16, 16))
    sigma = np.array([.03, .30])[:, None, None, None]
    penalty = sigma**2
    records = []
    for t in range(192):
        k = keys[:, t]
        state *= .995
        err = values[:, :, t]-(k[:, None] @ state)[..., 0, :]
        b = .5 if t < 63 else 1. if t == 63 else rate
        state = half(state+k[..., None]*(b*err)[..., None, :])
        if t < 63:
            continue
        if t == 63:
            original = cap(times(transpose(state), k))
            h = np.broadcast_to(original, (6, 2, *original.shape))
        mat = state @ transpose(state)+penalty[..., None]*np.eye(16)
        x = np.linalg.solve(mat, state @ h[:5, ..., None])[..., 0]
        rounded = half(x[1])
        inv = np.linalg.inv(state)
        adjusted, used = select(state, inv, x[2:], penalty)
        saved = np.concatenate([rounded[None], adjusted])
        # Q alone requires the original clean basis. Compute the scaled
        # coordinates from its separately solved ridge query.
        u, s, vt = np.linalg.svd(state, full_matrices=False)
        clean = np.linalg.solve(mat, state @ h[5, ..., None])[..., 0]
        converted = times(u, half(times(transpose(u), clean)))
        all_queries = np.concatenate([x[:1], saved, converted[None]])
        if t in (64, 71, 95, 191):
            y = state+sigma[..., None]*noise[:, :, len(records)]
            outputs = cap(times(transpose(y), all_queries))
            losses = length2(outputs-values[:, :, 63])
            error = length2(h[1:]-original)
            panel = np.concatenate([losses, error, used])
            records.append(panel.mean(2).transpose(2, 1, 0))
        if t < 191:
            # Undo the coordinate transformation with S^T x + sigma^2 S^-1 x.
            restored = cap(times(transpose(state), saved)+penalty*times(inv, saved))
            next_q = cap(times(transpose(state), converted)+penalty*times(inv, converted))
            h = np.concatenate([h[:1], restored, next_q[None]])
    return np.stack(records, 2)


def trial(seeds):
    k, v, noise = inputs(seeds, 16)
    return np.stack([replay(k, v, noise, b) for b in (.5, 1.)], 1)


def summaries(data):
    names = 'FBDRPQ'
    primary, desc = {}, {}
    losses = [(1, 0), (1, 2), (1, 3), (1, 4), (2, 4), (3, 4), (1, 5), (2, 5),
              (4, 5), (5, 0), (2, 0), (4, 0)]
    fields = (['loss_'+k for k in names]+['drift_'+k for k in names[1:]]+
              ['adjust_'+k for k in 'DRP'])
    for i, rate in enumerate(('0.5', '1.0')):
        for j, noise in enumerate(('0.03', '0.30')):
            tag = f'beta={rate} sigma={noise}'
            x = data[:, i, j]
            all_times = np.concatenate([x.mean(1, keepdims=True), x], 1)
            for t, lag in enumerate(('all', 1, 8, 32, 128)):
                for u, field in enumerate(fields):
                    desc[tag+f' lag={lag}', field] = all_times[:, t, u]
            for title, offset, pairs in [('loss', 0, losses), ('drift', 5, losses[1:9])]:
                for left, right in pairs:
                    primary[f'{tag} {title}_{names[left]}_minus_{names[right]}'] = (
                        x[..., left+offset]-x[..., right+offset]).mean(1)
    return primary, desc


if __name__ == '__main__':
    folder = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT
    blocks = []
    for i in range(0, len(TEST), 16):
        blocks.append(trial(TEST[i:i+16]))
        if len(blocks) % 16 == 0:
            print(i+16, 'reference seeds', flush=True)
    verify(folder/'query_rounding.csv', 244, TEST, *summaries(np.concatenate(blocks)), tolerance=1.e-6)
