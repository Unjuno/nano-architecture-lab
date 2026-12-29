"""Experiment 231 via full history, equality-constrained solves and scalar errors."""
from pathlib import Path
import sys

import numpy as np

if __package__:
    from .verify_panels import verify
    from .verify_row_turn import generate
    from .verify_marked_gate import full_history
else:
    from verify_panels import verify
    from verify_row_turn import generate
    from verify_marked_gate import full_history

ROOT = Path(__file__).resolve().parents[1]
TEST = range(1127800, 1135992)
ANGLES = [.5, .93, .99, .9999]
CORRS = [-.6, .6]
MODES = 'NBOUIHM'
FIELDS = ['mark', 'new', 'old', 'joint', 'movement', 'energy', 'proxy']


def solve(k, m, cost):
    """KKT system of the equality-constrained quadratic in the full key coordinates."""
    n, d = k.shape
    system = np.zeros((n, d+1, d+1))
    system[:, :d, :d] = cost+k[:, :, None]*k[:, None, :]
    system[:, :d, d] = m
    system[:, d, :d] = m
    rhs = np.column_stack([k, np.zeros(n)])
    return np.linalg.solve(system, rhs[..., None])[:, :d, 0]


def path(keys, values, transfer):
    state = .995*(transfer @ values[:, :64])
    old = keys[:, :63]
    before = old @ state-values[:, :63]
    base = np.mean(np.sum(before**2, 2), 1)
    uniform = np.eye(16)/16.
    history = .75*(old.transpose(0, 2, 1) @ old)/63.+.25*uniform
    moment = .75*(state @ state.transpose(0, 2, 1))/np.sum(state**2, (1, 2))[:, None, None]+.25*uniform
    anchor = keys[:, 63]
    tangent = keys[:, 64]
    groups = []
    for a in ANGLES:
        b = np.sqrt(1.-a*a)
        key = a*anchor+b*tangent
        directions = np.stack([key, np.zeros_like(key), tangent/b, tangent, solve(key, anchor, uniform),
                               solve(key, anchor, history), solve(key, anchor, moment)], 1)
        residual = (1.-np.sum(directions*key[:, None], 2))**2
        energy = np.sum(directions**2, 2)
        lost = (np.sum(directions*anchor[:, None], 2)/.995)**2
        old_coeff = old @ directions.transpose(0, 2, 1)
        shift = np.mean(old_coeff**2, 1)
        for r in CORRS:
            new = r*values[:, 63]+np.sqrt(1.-r*r)*values[:, 64]
            surprise = new-(key[:, None] @ state)[:, 0]
            mass = np.sum(surprise**2, 1, keepdims=True)
            old_dot = before @ surprise[..., None]
            older = base[:, None]+2.*np.mean(old_dot*old_coeff, 1)+mass*shift
            incoming = mass*residual
            proxy = incoming+mass*(.75*shift+.25*energy/16.)
            groups.append(np.stack([mass*lost, incoming, older, older+incoming, mass*shift,
                                    mass*energy, proxy], 2))
    return np.stack(groups, 1)


def trial(seeds):
    keys = generate(seeds, 0, 16, 0.)
    transfer, = full_history(keys[:, :64], np.r_[np.full(63, .5), 1.], np.full(64, .995), [63])
    left, right = [path(keys, generate(seeds, i, 32, 0.), transfer) for i in (1, 2)]
    return (left+right)/2.


def summaries(estimate):
    primary, desc = {}, {}
    contrasts = [
        (3, [(1, 5), (2, 5), (3, 5), (4, 5), (6, 5), (0, 5),
             (1, 6), (2, 6), (3, 6), (4, 6), (0, 6), (2, 3)]),
        (1, [(4, 5), (4, 6), (6, 5), (3, 5), (3, 6)]),
        (2, [(4, 5), (4, 6), (6, 5), (3, 5), (3, 6)]),
        (4, [(4, 5), (4, 6), (6, 5)]),
        (0, [(0, 5)])
    ]
    for i, a in enumerate(ANGLES):
        for j, r in enumerate(CORRS):
            label = f'a={a:.4f} r={r:+.1f}'
            grid = estimate[:, 2*i+j]
            for h, arm in enumerate(MODES):
                for l, field in enumerate(FIELDS):
                    desc[label+' '+arm, field] = grid[:, h, l]
            for field, pairs in contrasts:
                for l, h in pairs:
                    name = f'{label} {FIELDS[field]} {MODES[l]}_minus_{MODES[h]}'
                    primary[name] = grid[:, l, field]-grid[:, h, field]
    return primary, desc


if __name__ == '__main__':
    folder = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT
    batches = []
    for i in range(0, len(TEST), 128):
        batches.append(trial(TEST[i:i+128]))
        if len(batches) % 4 == 0:
            print(i+128, 'reference seeds', flush=True)
    verify(folder/'guarded_tradeoff.csv', 231, TEST, *summaries(np.concatenate(batches)), tolerance=1.e-8)
