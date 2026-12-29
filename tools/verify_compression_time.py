"""Check 248 with explicit old errors, Lagrange multipliers and subset weights."""
from pathlib import Path
import sys

import numpy as np

if __package__:
    from .verify_dated_rank import streams, solve, representative, truncate, full_history
    from .verify_panels import verify
else:
    from verify_dated_rank import streams, solve, representative, truncate, full_history
    from verify_panels import verify

ROOT = Path(__file__).resolve().parents[1]
SEEDS = range(1264800, 1268896)


def terminal(keys, state, values, plain, small, weights):
    n = len(keys)
    old_keys, key = keys[:, :-1], keys[:, -1]
    # Current errors for each previous input after decay but before the new write.
    s = .995*state
    errors = old_keys[:, None] @ s-values[:-1]
    resid = values[-1]-(key[:, None, None] @ s)[..., 0, :]
    g = np.sum(resid**2, -1)
    row = (errors @ resid[..., None])[..., 0]
    c = (old_keys.transpose(0, 2, 1) @ (weights*row).transpose(0, 2, 1)).transpose(0, 2, 1)
    # One solve per seed with four right-hand sides for AA, AB, BA and BB.
    system = np.zeros((n, 17, 17))
    system[:, :16, :16] = keys.transpose(0, 2, 1) @ (keys*np.r_[weights, 1.][None, :, None])
    system[:, :16, 16] = system[:, 16, :16] = keys[:, 63]
    rhs = np.zeros((n, 4, 17))
    rhs[..., :16] = key[:, None]-c/g[..., None]
    opt = np.linalg.solve(system, rhs.transpose(0, 2, 1))[:, :16].transpose(0, 2, 1)
    a, b, _ = np.broadcast_arrays(plain[:, None], small[:, None], opt)
    z = np.stack([a, b, opt], 2)
    outputs = s[:, :, None]+z[..., None]*resid[:, :, None, None, :]
    actual = (keys[:, None, None] @ outputs)-values
    np.testing.assert_allclose(actual[:, :, :, 63]+values[63]*(1.-.995**128), 0., atol=1.e-10)
    square = np.sum(actual**2, -1)
    last = square[..., -1]
    earlier = np.mean(square[..., :63], -1)
    newer = np.mean(square[..., 64:-1], -1)
    equal = np.mean(np.delete(square[..., :-1], 63, axis=-1), -1)+last
    full = square @ np.r_[weights, 1.]
    if np.min(full[..., :2]-full[..., 2:]) < -1.e-10:
        raise ArithmeticError('failed last-step minimization')
    score = np.stack([last, earlier, newer, full, equal, np.sum(z*z, -1)], -1)

    # Directly compare the two per-write objectives, without first-order conditions.
    motion = (old_keys @ np.stack([plain, small], -1))**2
    uniform = np.sum(np.stack([plain, small], -1)**2, 1)/16.
    past = weights @ motion
    regularized = .75*past+.25*uniform
    new = (1.-np.sum(key[..., None]*np.stack([plain, small], -1), 1))**2
    local = g*np.diff(regularized+new, axis=1)
    tilt = g*np.diff(past-regularized, axis=1)
    cross = 2.*(row*weights @ (old_keys @ (small-plain)[..., None]))[..., 0]
    return score.reshape(n, 12, 6), np.stack([local, tilt, cross], -1)


def evaluate(keys):
    n = len(keys)
    history, = full_history(keys[:, :64], np.r_[np.full(63, .5), 1.], np.full(64, .995), [63])
    mapping = np.repeat(history[:, None], 4, axis=1)
    weights = np.r_[np.full(63, 6.), 0., np.ones(127)]
    low = np.zeros((n, 16, 16))
    for t in range(63):
        row = keys[:, t, :, None]
        low = truncate(low+6.*row @ row.swapaxes(1, 2), 8)
    for t in range(64, 192):
        past = keys[:, :t]
        k = keys[:, t]
        gram = past.transpose(0, 2, 1) @ (past*weights[:t][None, :, None])
        cost = .75*np.stack([gram, low], 1)/weights[:t].sum()+np.eye(16)/64.
        z = solve(k.repeat(2, 0), keys[:, 63].repeat(2, 0), cost.reshape(-1, 16, 16))
        z = z.reshape(-1, 2, 16)
        if t == 191:
            break
        paths = z[:, [0, 0, 1, 1] if t <= 127 else [0, 1, 0, 1]]
        prior = .995*(mapping-paths[..., None]*(k[:, None, None] @ mapping))
        mapping = np.concatenate([prior, paths[..., None]], -1)
        low = truncate(low+k[:, :, None]*k[:, None, :], 8)
    cells = []
    for r in (-.6, .6):
        v = representative(np.r_[np.full(64, .6), np.full(128, r)])
        cells.append(terminal(keys, mapping @ v[:-1], v, z[:, 0], z[:, 1], weights/505.))
    return tuple(np.stack(x, axis=1) for x in zip(*cells, strict=True))


def trial(seeds):
    groups = [evaluate(streams(seeds, 0, a)) for a in (.93, .99)]
    return tuple(np.concatenate(x, 1) for x in zip(*groups, strict=True))


def shares(rows):
    # Bit 2, 1 or 0 selects B in the first, middle or last block, respectively.
    answer = []
    for bit in (4, 2, 1):
        total = np.zeros(len(rows))
        for i in range(8):
            if i & bit == 0:
                denom = (3, 6, 3)[i.bit_count()]
                total += (rows[:, i+bit]-rows[:, i])/denom
        answer.append(total)
    return answer


def summaries(values, pieces):
    modes = 'AAA AAB AAX ABA ABB ABX BAA BAB BAX BBA BBB BBX'.split()
    fields = 'new prefix later matched uniform length2'.split()
    blocks = ('AA', 'AB', 'BA', 'BB')
    terms = ('local', 'tilt', 'cross')
    pairs = [(10, 0), (1, 0), (9, 0), (10, 9), (10, 1), (10, 2), (11, 2)]
    primary, desc = {}, {}
    for i, tag in enumerate(('a=0.93 r=-0.6', 'a=0.93 r=+0.6', 'a=0.99 r=-0.6', 'a=0.99 r=+0.6')):
        for j, name in enumerate(modes):
            for t, field in enumerate(fields):
                desc[tag+' '+name, field] = values[:, i, j, t]
        for j, name in enumerate(blocks):
            for t, field in enumerate(terms):
                desc[tag+' '+name, field] = pieces[:, i, j, t]
        for t in (3, 4):
            x = values[:, i, :, t]
            label = tag+' '+fields[t]+' '
            for a, b in (pairs if t == 3 else pairs[:5]):
                primary[label+modes[a]+'_minus_'+modes[b]] = x[:, a]-x[:, b]
            left, center, right = shares(x[:, [0, 1, 3, 4, 6, 7, 9, 10]])
            primary[label+'first'] = left
            primary[label+'middle'] = center
            primary[label+'last'] = right
            primary[label+'last_minus_rest'] = right-left-center
            primary[label+'middle_minus_first'] = center-left
        for j in (0, 3):
            for t, field in enumerate(terms):
                primary[f'{tag} {blocks[j]} {field}'] = pieces[:, i, j, t]
    return primary, desc


if __name__ == '__main__':
    folder = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT
    panels = []
    for i in range(0, len(SEEDS), 8):
        panels.append(trial(SEEDS[i:i+8]))
        if len(panels) % 32 == 0:
            print(i+8, 'reference seeds', flush=True)
    measurements = summaries(*(np.concatenate(x) for x in zip(*panels, strict=True)))
    verify(folder/'compression_time.csv', 248, SEEDS, *measurements, tolerance=1.e-8)
