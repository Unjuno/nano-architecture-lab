"""Independent evaluation of experiment 232 using explicit queries and KKT systems."""
from pathlib import Path
import sys

import numpy as np

if __package__:
    from .verify_guarded_tradeoff import solve
    from .verify_marked_gate import directions, full_history
    from .verify_panels import verify
else:
    from verify_guarded_tradeoff import solve
    from verify_marked_gate import directions, full_history
    from verify_panels import verify

ROOT = Path(__file__).resolve().parents[1]
SEEDS = range(1136100, 1140196)


def streams(seeds, stream, post):
    last = [32] if stream else []
    p = 32 if stream else 16
    raw = np.array([np.random.default_rng([s, 197, stream, *last]).standard_normal((192, p))
                    for s in seeds])
    return directions(raw, np.where(np.arange(192) < 64, .6 if stream else .98, post))


def query_paths(keys):
    """Return every direction that is determined solely by keys."""
    frozen = keys[:, :63].transpose(0, 2, 1) @ keys[:, :63]
    m = keys[:, 63]
    ridge = np.eye(16)/64.
    past = np.concatenate([keys[:, :63], keys[:, 64:]], 1)
    fixed = .75*frozen/63.+ridge
    result = []
    for i in range(128):
        key = keys[:, i+64]
        p = key-(m*key).sum(1, keepdims=True)*m
        t = np.linalg.norm(p, axis=1, keepdims=True)
        raw = past[:, :i+63]
        current = .75*(raw.transpose(0, 2, 1) @ raw)/(i+63)+ridge
        result.append(np.stack([key, p/t**2, p/t, solve(key, m, 4.*ridge),
                                solve(key, m, fixed), solve(key, m, current)], 1))
    return np.stack(result, 1)


def run(keys, init, paths, values):
    # Discounted residuals are accumulated in coordinates relative to the marked time.
    total = (init @ values[:, :64])[:, None]
    m = keys[:, 63]
    records = []
    for i in range(128):
        discount = .995**(i+1)
        key, value = keys[:, i+64], values[:, i+64]
        prev = total[:, -1]
        gram = prev @ prev.swapaxes(-1, -2)
        cost = .75*gram/np.trace(gram, axis1=1, axis2=2)[:, None, None]+np.eye(16)/64.
        z = np.concatenate([paths[:, i], solve(key, m, cost)[:, None]], 1)
        err = value[:, None]/discount-(key[:, None, None] @ total)[:, :, 0]
        total = total+z[..., None]*err[:, :, None]
        if i not in (0, 7, 31, 127):
            continue
        actual = total*discount
        errors = np.sum((keys[:, None, :i+65] @ actual-values[:, None, :i+65])**2, 3)
        mark = np.sum(((m[:, None, None] @ total)[:, :, 0]-values[:, 63:64])**2, 2)
        incoming = errors[:, :, -1]
        previous = np.concatenate([errors[:, :, :63], errors[:, :, 64:-1]], axis=-1).mean(-1)
        movement = np.sum(z*z, axis=2)*np.sum((discount*err)**2, axis=2)
        records.append(np.stack([mark, incoming, previous, previous+incoming,
                                 errors[:, :, :63].mean(-1), movement,
                                 np.sum(actual**2, (2, 3))], 2))
    return np.stack(records, 1)


def trial(seeds):
    result = []
    for a in (.93, .99):
        keys = streams(seeds, 0, a)
        init, = full_history(keys[:, :64], np.r_[np.full(63, .5), 1.], np.full(64, .995), [63])
        paths = query_paths(keys)
        for r in (-.6, .6):
            two = [run(keys, init, paths, streams(seeds, i, r)) for i in (1, 2)]
            result.append((two[0]+two[1])*.5)
    return np.stack(result, 1)


def summaries(data):
    primary, desc = {}, {}
    modes = ('N', 'O', 'U', 'I', 'H', 'T', 'M')
    fields = ['mark', 'new', 'old', 'joint', 'prefix', 'energy', 'size']
    repeat = [(1, 2), (3, 4), (6, 4), (3, 6)]
    shifts = [(3, 4), (4, 5), (3, 5), (6, 5)]
    contrasts = {
        0: [(3, repeat)],
        3: [(3, repeat+[(h, 5) for h in (4, 3, 6, 2, 1, 0)]),
            (1, shifts), (2, shifts), (4, shifts), (0, [(0, 5)])],
    }
    for j, label in enumerate(('a=0.93 r=-0.6', 'a=0.93 r=+0.6', 'a=0.99 r=-0.6', 'a=0.99 r=+0.6')):
        for t, lag in enumerate([1, 8, 32, 128]):
            grid = data[:, j, t]
            tag = label+' lag='+str(lag)
            for k, method in enumerate(modes):
                for q, field in enumerate(fields):
                    desc[tag+' '+method, field] = grid[:, k, q]
            for field, tests in contrasts.get(t, []):
                for lhs, rhs in tests:
                    key = f'{tag} {fields[field]} {modes[lhs]}_minus_{modes[rhs]}'
                    primary[key] = grid[:, lhs, field]-grid[:, rhs, field]
        diff = data[:, j, 3, :, 3]-data[:, j, 0, :, 3]
        for lhs, rhs in repeat:
            key = f'{label} change joint {modes[lhs]}_minus_{modes[rhs]}'
            primary[key] = diff[:, lhs]-diff[:, rhs]
    return primary, desc


if __name__ == '__main__':
    folder = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT
    batches = []
    for i in range(0, len(SEEDS), 64):
        batches.append(trial(SEEDS[i:i+64]))
        if len(batches) % 4 == 0:
            print(i+64, 'reference seeds', flush=True)
    verify(folder/'guarded_sequence.csv', 232, SEEDS, *summaries(np.concatenate(batches)), tolerance=1.e-8)
