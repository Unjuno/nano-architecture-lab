"""Check experiment 242 with symmetric matrices, KKT solves and all past outputs."""
from pathlib import Path
import sys

import numpy as np

if __package__:
    from .verify_guarded_sequence import streams
    from .verify_guarded_tradeoff import solve
    from .verify_history_rank import representative, truncate
    from .verify_marked_gate import full_history
    from .verify_panels import verify
    from .verify_prefix_weight import score
else:
    from verify_guarded_sequence import streams
    from verify_guarded_tradeoff import solve
    from verify_history_rank import representative, truncate
    from verify_marked_gate import full_history
    from verify_panels import verify
    from verify_prefix_weight import score

ROOT = Path(__file__).resolve().parents[1]
SEEDS = range(1239600, 1243696)


def evaluate(keys):
    history, = full_history(keys[:, :64], np.r_[np.full(63, .5), 1.], np.full(64, .995), [63])
    mapping = np.repeat(history[:, None], 11, axis=1)
    prefix = keys[:, :63].transpose(0, 2, 1) @ keys[:, :63]
    # Independent recurrence for unit and sixfold prefix weights.
    raw = np.zeros((len(keys), 16, 16))
    collected = [raw.copy() for _ in range(4)]
    ranks = (4, 4, 8, 8)
    for t in range(63):
        outer = keys[:, t, :, None]*keys[:, t, None, :]
        collected = [truncate(x+w*outer, r)
                     for x, r, w in zip(collected, ranks, (1., 6., 1., 6.), strict=True)]
    head4, head8 = collected[0], collected[2]
    small = raw.copy()
    for t in range(64, 192):
        k = keys[:, t]
        count = t-64
        fixed = ((6.*head4+127.*small/count)/505. if count else head4/63.)
        matrices = [prefix/63., (prefix+raw)/(63+count), (6.*prefix+raw)/(378+count),
                    head4/63., collected[0]/(63+count), collected[1]/(378+count),
                    head8/63., collected[2]/(63+count), collected[3]/(378+count),
                    (6.*head4+small)/(378+count), fixed]
        cost = .75*np.stack(matrices, 1)+np.eye(16)/64.
        z = solve(k.repeat(11, 0), keys[:, 63].repeat(11, 0), cost.reshape(-1, 16, 16))
        z = z.reshape(-1, 11, 16)
        prior = .995*(mapping-z[..., None]*(k[:, None, None] @ mapping))
        mapping = np.concatenate([prior, z[..., None]], -1)
        if t < 191:
            outer = k[:, :, None]*k[:, None, :]
            raw += outer
            small = truncate(small+outer, 4)
            collected = [truncate(x+outer, r) for x, r in zip(collected, ranks, strict=True)]
    path = [representative(np.r_[np.full(64, .6), np.full(128, r)]) for r in (-.6, .6)]
    return score(keys, mapping, path)[..., :5]


def trial(seeds):
    return np.concatenate([evaluate(streams(seeds, 0, r)) for r in (.93, .99)], 1)


def summaries(data):
    modes = 'H T P H4 T4 P4 H8 T8 P8 S F'.split()
    fields = 'new prefix later uniform matched'.split()
    parts = [(7, 8), (8, 9), (9, 10)]
    equal = [(1, 2), (4, 5), (7, 8), (7, 9)]
    tests = [(0, 2), (1, 2), (3, 5), (4, 5), (6, 8), (7, 8), (5, 8), (8, 2),
             (8, 9), (9, 10), (8, 10), (0, 8), (1, 8), (0, 9), (1, 9), (0, 10), (1, 10)]
    primary, desc = {}, {}
    for i, tag in enumerate(('a=0.93 r=-0.6', 'a=0.93 r=+0.6', 'a=0.99 r=-0.6', 'a=0.99 r=+0.6')):
        cell = data[:, i]
        for j, arm in enumerate(modes):
            for h, field in enumerate(fields):
                desc[tag+' '+arm, field] = cell[:, j, h]
        for h, pairs in enumerate((parts, parts, parts, equal, tests)):
            for a, b in pairs:
                primary[f'{tag} {fields[h]} {modes[a]}_minus_{modes[b]}'] = cell[:, a, h]-cell[:, b, h]
        panel = cell[..., 4]
        for j in (8, 9):
            for base in (0, 1):
                gap = panel[:, base]-panel[:, 2]
                primary[f'{tag} retain {modes[base]}_{modes[j]}'] = (
                    panel[:, base]-panel[:, j]-.8*gap)
    return primary, desc


if __name__ == '__main__':
    folder = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT
    blocks = []
    for i in range(0, len(SEEDS), 16):
        blocks.append(trial(SEEDS[i:i+16]))
        if len(blocks) % 16 == 0:
            print(i+16, 'reference seeds', flush=True)
    verify(folder/'dated_rank.csv', 242, SEEDS, *summaries(np.concatenate(blocks)), tolerance=1.e-8)
