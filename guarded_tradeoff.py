"""Experiment 231. Exact protection of a marked read versus old and incoming queries."""
import sys

import numpy as np

from guarded_write import capped, metric, optimal
from lab import write_with_prediction
from row_turn import generate
from seed_report import report

TEST = range(1127800, 1135992)
ALPHA = .995
ANGLES = (.5, .93, .99, .9999)
CORRS = (-.6, .6)
MODES = ('N', 'B', 'O', 'U', 'I', 'H', 'M')
FIELDS = ('mark', 'new', 'old', 'joint', 'movement', 'energy', 'proxy')
PAIRS = {
    'joint': ('BH', 'OH', 'UH', 'IH', 'MH', 'NH', 'BM', 'OM', 'UM', 'IM', 'NM', 'OU'),
    'new': ('IH', 'IM', 'MH', 'UH', 'UM'),
    'old': ('IH', 'IM', 'MH', 'UH', 'UM'),
    'movement': ('IH', 'IM', 'MH'),
    'mark': ('NH',),
}


def sqr(x):
    return np.sum(x*x, axis=-1)


def evaluate(prior, directions, keys, values, key, value):
    """Read all 65 original keys after writing on a different direction."""
    n, d, _ = prior.shape
    anchor = keys[:, -1]
    innovation = value-(key[:, None] @ prior)[:, 0]
    rows = []
    for name, z in zip(MODES, directions, strict=True):
        delta = z[..., None]*innovation[:, None]
        updated = prior+delta
        mark = sqr((anchor[:, None] @ updated)[:, 0]/ALPHA-values[:, -1])
        new = sqr((key[:, None] @ updated)[:, 0]-value)
        old = sqr(keys[:, :-1] @ updated-values[:, :-1]).mean(1)
        movement = sqr(keys[:, :-1] @ delta).mean(1)
        energy = sqr(delta).sum(1)
        proxy = new+.75*movement+.25*energy/d
        if name != 'N' and not (mark < 1.e-20).all():
            raise ArithmeticError('protected mark changed')
        if name in ('O', 'N') and not (new < 1.e-20).all():
            raise ArithmeticError('full write failed')
        if not (abs(new-sqr(innovation)*(1.-(z*key).sum(1))**2) < 1.e-11).all():
            raise ArithmeticError('residual expansion failed')
        rows.append(np.column_stack([mark, new, old, old+new, movement, energy, proxy]))
    panel = np.stack(rows, 1)
    if not (panel[:, 1:, -1] >= panel[:, 5:6, -1]-1.e-11).all():
        raise ArithmeticError('historical penalty optimum violated')
    if not (panel[:, [4, 5, 6], 5] <= sqr(innovation)[:, None]*[4., 16., 16.]+1.e-10).all():
        raise ArithmeticError('uniform gain bound violated')
    return panel


def panel(keys, tangent, values, xi):
    n, _, d = keys.shape
    state = np.zeros((n, d, values.shape[2]))
    for i in range(64):
        state = write_with_prediction(state, keys[:, i], values[:, i],
                                      alpha=ALPHA, beta=1. if i == 63 else .5)[0]
    anchor = keys[:, -1]
    past = metric(keys[:, :-1].swapaxes(1, 2))
    current = metric(state)
    cells = []
    for a in ANGLES:
        key = a*anchor+np.sqrt(1.-a*a)*tangent
        directions = (key, np.zeros_like(key), capped(key, anchor, None), capped(key, anchor),
                      optimal(key, anchor), optimal(key, anchor, past), optimal(key, anchor, current))
        for r in CORRS:
            value = r*values[:, -1]+np.sqrt(1.-r*r)*xi
            cells.append(evaluate(ALPHA*state, directions, keys, values, key, value))
    return np.stack(cells, 1)


def trial(seeds):
    keys, tangent = generate(seeds, 0, 16, .98)
    return np.mean([panel(keys, tangent, *generate(seeds, i, 32, .6)) for i in (1, 2)], 0)


def metrics(data):
    if data.shape[1:] != (len(ANGLES)*len(CORRS), len(MODES), len(FIELDS)):
        raise ValueError('incomplete guarded write panel')
    primary, desc = {}, {}
    for j, (a, r) in enumerate((a, r) for a in ANGLES for r in CORRS):
        label = f'a={a:.4f} r={r:+.1f}'
        for h, name in enumerate(MODES):
            for l, field in enumerate(FIELDS):
                desc[label+' '+name, field] = data[:, j, h, l]
        for field, pairs in PAIRS.items():
            for left, right in pairs:
                tag = f'{label} {field} {left}_minus_{right}'
                primary[tag] = desc[label+' '+left, field]-desc[label+' '+right, field]
    return primary, desc


if __name__ == '__main__':
    batches = []
    for i in range(0, len(TEST), 64):
        batches.append(trial(TEST[i:i+64]))
        if len(batches) % 8 == 0:
            print(i+64, 'seeds', file=sys.stderr, flush=True)
    with open(sys.argv[1], 'w', newline='') as out:
        report(sys.stdout, out, TEST, *metrics(np.concatenate(batches)), rng_seed=231, count_repeats=True)
