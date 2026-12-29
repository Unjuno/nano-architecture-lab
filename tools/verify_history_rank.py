"""Independent 234: truncate full symmetric matrices, expand the full value history."""
from pathlib import Path
import sys

import numpy as np

if __package__:
    from .verify_guarded_sequence import streams
    from .verify_guarded_tradeoff import solve
    from .verify_marked_gate import full_history
    from .verify_panels import verify
else:
    from verify_guarded_sequence import streams
    from verify_guarded_tradeoff import solve
    from verify_marked_gate import full_history
    from verify_panels import verify

ROOT = Path(__file__).resolve().parents[1]
SEEDS = range(1144500, 1148596)


def representative(corr):
    """Each value has a fresh orthogonal coordinate, so all inner products are exact."""
    n = len(corr)
    x = np.zeros((n, n))
    x[0, 0] = 1.
    for t in range(1, n):
        x[t] = corr[t]*x[t-1]
        x[t, t] = np.sqrt(1.-corr[t]**2)
    return x


def truncate(matrix, r):
    val, vec = np.linalg.eigh(matrix)
    top = vec[:, :, -r:]
    return (top*np.maximum(0., val[:, None, -r:])) @ top.transpose(0, 2, 1)


def costs(previous, sketches, n):
    uniform = np.eye(16)/16
    full = np.broadcast_to(uniform, previous.shape)
    small = [.75*x/n+.25*full for x in sketches]
    isotropic = np.trace(small[2], axis1=1, axis2=2)[:, None, None]*uniform
    returned = small[2]+full-isotropic
    return np.stack([full, .75*previous/n+.25*full, *small, isotropic, returned], 1)


def score(keys, mapping, path, mass):
    result = []
    stop = keys.shape[1]
    for values in path:
        v = values[:stop, :stop]
        matrix = mapping @ v
        losses = np.sum((keys[:, None] @ matrix-v)**2, axis=-1)
        if not (losses[:, :, 63] >= 0.).all():
            raise ArithmeticError('nonfinite output')
        original = losses[:, :, :63].mean(2)
        old = np.concatenate((losses[:, :, :63], losses[:, :, 64:-1]), 2).mean(2)
        current = losses[:, :, -1]
        norm = np.sum(matrix**2, (2, 3))
        result.append(np.stack([current, old, old+current, original, norm, mass], 2))
    return np.stack(result, 1)


def evaluate(keys):
    ranks = (1, 2, 4, 8)
    raw = np.zeros((len(keys), 16, 16))
    sketches = [raw.copy() for r in ranks]
    init, = full_history(keys[:, :64], np.r_[np.full(63, .5), 1.], np.full(64, .995), [63])
    mapping = np.repeat(init[:, None], 8, axis=1)
    paths = [representative(np.r_[np.full(64, .6), np.full(128, r)]) for r in (-.6, .6)]
    results = []
    m = keys[:, 63]
    for t in range(192):
        if t == 63:
            continue
        k = keys[:, t]
        if t > 63:
            budget = costs(raw, sketches, t-1)
            z = solve(k.repeat(8, axis=0), m.repeat(8, axis=0), budget.reshape(-1, 16, 16))
            z = z.reshape(-1, 8, 16)
            coupling = k[:, None, None] @ mapping
            shifted = .995*(mapping-z[..., None]*coupling)
            mapping = np.concatenate([shifted, z[..., None]], 3)
            if t in (64, 71, 95, 191):
                trace = np.trace(budget, axis1=2, axis2=3)
                results.append(score(keys[:, :t+1], mapping, paths, trace))
        outer = k[:, None]*k[..., None]
        raw += outer
        # Use independent storage, including the exact sum on the first r inputs.
        sketches = [truncate(previous+outer, rank)
                    for previous, rank in zip(sketches, ranks, strict=True)]
    return np.stack(results, 2)


def trial(seeds):
    return np.concatenate([evaluate(streams(seeds, 0, r)) for r in (.93, .99)], 1)


def summaries(data):
    primary, desc = {}, {}
    methods = 'I T S1 S2 S4 S8 A4 F4'.split()
    fields = 'new old joint prefix size trace'.split()
    joint = [(0, 1), (0, 2), (0, 3), (0, 4), (0, 5), (2, 3), (3, 4), (4, 5),
             (2, 1), (3, 1), (4, 1), (5, 1), (6, 4), (7, 4), (0, 7), (7, 1)]
    other = [(0, 4), (4, 1), (6, 4), (7, 4)]
    for j, label in enumerate(('a=0.93 r=-0.6', 'a=0.93 r=+0.6', 'a=0.99 r=-0.6', 'a=0.99 r=+0.6')):
        for t, lag in enumerate((1, 8, 32, 128)):
            for u, arm in enumerate(methods):
                for w, field in enumerate(fields):
                    desc[f'{label} lag={lag} {arm}', field] = data[:, j, t, u, w]
        final = data[:, j, 3]
        for w, tests in [(2, joint), (0, other), (1, other), (3, other)]:
            for left, right in tests:
                tag = f'{label} {fields[w]} {methods[left]}_minus_{methods[right]}'
                primary[tag] = final[:, left, w]-final[:, right, w]
        for i in range(2, 6):
            gain = final[:, 0, 2]-final[:, i, 2]
            primary[label+' retain '+methods[i]] = gain-.8*(final[:, 0, 2]-final[:, 1, 2])
    return primary, desc


if __name__ == '__main__':
    folder = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT
    batches = []
    for i in range(0, len(SEEDS), 16):
        batches.append(trial(SEEDS[i:i+16]))
        if len(batches) % 16 == 0:
            print(i+16, 'reference seeds', flush=True)
    verify(folder/'history_rank.csv', 234, SEEDS, *summaries(np.concatenate(batches)), tolerance=1.e-8)
