"""Check experiment 237 with direct weighted queries and explicit value coordinates."""
from pathlib import Path
import sys

import numpy as np

if __package__:
    from .verify_guarded_sequence import streams
    from .verify_guarded_tradeoff import solve
    from .verify_history_rank import representative
    from .verify_marked_gate import full_history
    from .verify_panels import verify
else:
    from verify_guarded_sequence import streams
    from verify_guarded_tradeoff import solve
    from verify_history_rank import representative
    from verify_marked_gate import full_history
    from verify_panels import verify

ROOT = Path(__file__).resolve().parents[1]
TEST = range(1157100, 1161196)


def costs(k, t):
    # Assign a mass to every key, including a zero for the marked one.
    scores = np.zeros((4, t))
    scores[:, :63] = 1.
    if t > 64:
        scores[1:3, 64:] = 1.
        scores[2, :63] = 6.
        scores[3, 64:] = 127/(6.*(t-64))
    weights = scores/scores.sum(1, keepdims=True)
    past = k[:, None, :t]
    return .75*(past.swapaxes(-2, -1) @ (weights[..., None]*past))+.25*np.eye(16)/16


def score(keys, mapping, path):
    n = keys.shape[1]
    answers = []
    for basis in path:
        v = basis[:n, :n]
        reconstructed = keys[:, None] @ (mapping @ v)
        difference = np.sum((reconstructed-v)**2, -1)
        marked = reconstructed[:, :, 63]/.995**(n-64)
        np.testing.assert_allclose(marked, np.broadcast_to(v[63], marked.shape), rtol=0., atol=1.e-10)
        new = difference[..., -1]
        before = np.mean(difference[..., :63], 2)
        after = np.mean(difference[..., 64:-1], 2)
        weighted = []
        for first, second in [(63, 127), (378, 127), (9, 1)]:
            weights = np.zeros(n)
            weights[:63] = first/63
            weights[64:-1] = second/(n-65)
            weighted.append(new+difference @ (weights/(first+second)))
        answers.append(np.stack([new, before, after, *weighted], -1))
    return np.stack(answers, 1)


def evaluate(keys):
    initial, = full_history(keys[:, :64], np.r_[np.full(63, .5), 1.], np.full(64, .995), [63])
    mapping = np.repeat(initial[:, None], 4, axis=1)
    values = [representative(np.r_[np.full(64, .6), np.full(128, r)]) for r in (-.6, .6)]
    rows = []
    for t in range(64, 192):
        k = keys[:, t]
        gram = costs(keys, t)
        z = solve(k.repeat(4, 0), keys[:, 63].repeat(4, 0), gram.reshape(-1, 16, 16))
        z = z.reshape(-1, 4, 16)
        shifted = .995*(mapping-z[..., None]*(k[:, None, None] @ mapping))
        mapping = np.concatenate([shifted, z[..., None]], -1)
        if t in (71, 95, 191):
            rows.append(score(keys[:, :t+1], mapping, values))
    return np.stack(rows, 2)


def trial(seeds):
    return np.concatenate([evaluate(streams(seeds, 0, a)) for a in (.93, .99)], 1)


def summaries(data):
    primary, desc = {}, {}
    short = [(0, 1), (1, 2), (2, 3)]
    long = [(0, 1), (0, 2), (1, 2), (0, 3), (1, 3), (2, 3)]
    modes = 'HTPF'
    fields = 'new prefix later uniform matched early'.split()
    brackets = [(622, 682), (683, 743), (763, 823), (759, 819)]
    for j, tag in enumerate(('a=0.93 r=-0.6', 'a=0.93 r=+0.6', 'a=0.99 r=-0.6', 'a=0.99 r=+0.6')):
        for k, t in enumerate((8, 32, 128)):
            for i, mode in enumerate(modes):
                for h, field in enumerate(fields):
                    desc[f'{tag} lag={t} {mode}', field] = data[:, j, k, i, h]
        panel = data[:, j, -1]
        for h, field in enumerate(fields):
            for left, right in short if h < 3 else long:
                primary[f'{tag} {field} {modes[left]}_minus_{modes[right]}'] = (
                    panel[:, left, h]-panel[:, right, h])
        def difference(w):
            loss = panel[:, :, 0]+panel[:, :, 2]+w*(panel[:, :, 1]-panel[:, :, 2])
            return loss[:, 0]-loss[:, 1]
        primary[tag+' slope'] = difference(0.)-difference(1.)
        primary[tag+' below'] = difference(brackets[j][0]/1000.)
        primary[tag+' above'] = difference(brackets[j][1]/1000.)
    return primary, desc


if __name__ == '__main__':
    folder = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT
    blocks = []
    for i in range(0, len(TEST), 16):
        blocks.append(trial(TEST[i:i+16]))
        if len(blocks) % 16 == 0:
            print(i+16, 'reference seeds', flush=True)
    verify(folder/'prefix_weight.csv', 237, TEST, *summaries(np.concatenate(blocks)), tolerance=1.e-9)
