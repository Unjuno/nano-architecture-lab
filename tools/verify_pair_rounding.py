"""Check 249 via full candidate matrices in the original coordinates and dense solves."""
from itertools import combinations
from pathlib import Path
import sys

import numpy as np

if __package__:
    from .verify_panels import verify
    from .verify_query_rounding import cap, half, inputs, length2, times, transpose
else:
    from verify_panels import verify
    from verify_query_rounding import cap, half, inputs, length2, times, transpose


ROOT = Path(__file__).resolve().parents[1]
SEEDS = range(1269000, 1273096)
LEVELS = np.arange(0x7c00, dtype=np.uint16).view('e').astype('d')
SWAPS = np.array([np.isin(np.arange(16), idx)
                  for width in range(3) for idx in combinations(range(16), width)])


def select(query, matrix):
    # Enumerate endpoints by looking up the two enclosing positive magnitudes.
    near = half(query)
    i = np.searchsorted(LEVELS, abs(query))
    below = np.copysign(LEVELS[np.maximum(0, i-1)], query)
    above = np.copysign(LEVELS[i], query)
    other = np.where(near == below, above, below)
    delta = np.where(near == query, 0., other-near)
    scores = []
    for x, y, swaps in [(near[:1]-query[:1], delta[:1], SWAPS[:17]),
                        (near[1:]-query[1:], delta[1:], SWAPS)]:
        error = x[..., None, :]+swaps*y[..., None, :]
        scores.append(length2(error @ transpose(matrix)))
    d, both = scores
    first = both[..., :17].argmin(-1)
    # No pair if the best single-coordinate search kept the baseline.
    contains = np.column_stack([np.zeros(len(SWAPS), bool), SWAPS]).T
    pairs = np.where(contains[first][..., 17:], both[..., 17:], np.inf)
    visible = np.concatenate([both[..., :17], pairs], -1)
    greedy = visible.argmin(-1)
    exact = both[1].argmin(-1)
    indices = np.stack([d[0].argmin(-1), greedy[0], exact])
    saved = near+SWAPS[indices]*delta
    diff = greedy[1] != exact
    blocked = diff & (first[1] == 0)
    return saved, np.stack([greedy[0] > 16, exact > 16, diff, blocked, diff & ~blocked])


def replay(keys, values, noise, rate):
    state = np.zeros((2, len(keys), 16, 16))
    sigma = np.array([.03, .30])[:, None, None, None]
    records, decisions = [], []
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
            direct = cap(half(original))
            h = np.broadcast_to(original, (5, 2, *original.shape))
        penalty = sigma[..., None]**2
        mat = state @ transpose(state)+penalty*np.eye(16)
        x = np.linalg.solve(mat, state @ h[..., None])[..., 0]
        decode = transpose(state)+penalty*np.linalg.inv(state)
        selected, counts = select(x[2:], decode)
        decisions.append(counts)
        saved = np.concatenate([half(x[1:2]), selected])
        if t in (64, 71, 95, 191):
            y = state+sigma[..., None]*noise[:, :, len(records)]
            outputs = cap(times(transpose(y), np.concatenate([x[:1], saved])))
            guess = np.concatenate([outputs, np.stack([direct, direct])[None]])
            panel = np.concatenate([length2(guess-values[:, :, 63]), length2(h[1:]-original)])
            records.append(panel.mean(2).transpose(2, 1, 0))
        if t < 191:
            h = np.concatenate([h[:1], cap(times(decode, saved))])
    rate = np.mean(decisions, (0, 3)).transpose(2, 1, 0)
    return np.stack(records, 2), rate


def trial(seeds):
    k, v, noise = inputs(seeds, 16)
    panels = [replay(k, v, noise, b) for b in (.5, 1.)]
    return tuple(np.stack(part, 1) for part in zip(*panels, strict=True))


def summaries(answers, rates):
    primary, desc = {}, {}
    fields = ('loss_F loss_B loss_D loss_G loss_T loss_C drift_B drift_D drift_G drift_T').split()
    usage = ('G_two', 'T_two', 'different', 'blocked', 'elsewhere')
    for i, beta in enumerate(('0.5', '1.0')):
        for j, sigma in enumerate(('0.03', '0.30')):
            tag = f'beta={beta} sigma={sigma}'
            x = answers[:, i, j]
            all_times = np.concatenate([x.mean(1, keepdims=True), x], 1)
            for t, lag in enumerate(('all', 1, 8, 32, 128)):
                for k, field in enumerate(fields):
                    desc[f'{tag} lag={lag}', field] = all_times[:, t, k]
            for k, field in enumerate(usage):
                desc[tag+' writes', field] = rates[:, i, j, k]
            for name, offset, modes, pairs in [
                ('loss', 0, 'FBDGTC', ((1, 2), (2, 3), (2, 4), (3, 4), (3, 0), (4, 0), (1, 4), (4, 5))),
                ('drift', 6, 'BDGT', ((0, 1), (1, 2), (1, 3), (2, 3), (0, 3)))
            ]:
                for a, b in pairs:
                    primary[f'{tag} {name}_{modes[a]}_minus_{modes[b]}'] = (
                        x[..., a+offset]-x[..., b+offset]).mean(1)
                prefix = f'{tag} {name}_'
                primary[prefix+'retain'] = (primary[prefix+'D_minus_G']-
                                            .8*primary[prefix+'D_minus_T'])
            primary[tag+' blocked_minus_elsewhere'] = rates[:, i, j, 3]-rates[:, i, j, 4]
    return primary, desc


if __name__ == '__main__':
    folder = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT
    panels = []
    for i in range(0, len(SEEDS), 16):
        panels.append(trial(SEEDS[i:i+16]))
        if len(panels) % 16 == 0:
            print(i+16, 'reference seeds', flush=True)
    result = summaries(*(np.concatenate(x) for x in zip(*panels, strict=True)))
    verify(folder/'pair_rounding.csv', 249, SEEDS, *result, tolerance=1.e-6)
