"""Batch the two redraws and the four ages of the falling pulse across seeds."""
import numpy as np

from correlated_power import chain
from dimension_shift import shift_keys
from readout_strength import AGES, BATCH, LENGTH, PATTERNS, PULSE, RHOS, candidates
from route_window import PREFIX


def inputs(seeds, scales, levels, training):
    """Preserve the original RNG streams, including draws for unselected indices."""
    before, after = RHOS
    groups = []
    for index, seed in enumerate(seeds):
        ids, cosine, weight, local, gain = candidates(seed, scales, levels, training)
        if not len(ids):
            continue
        raw = np.stack([np.random.default_rng([seed, s]).normal(size=(BATCH, LENGTH+1, 16))[ids]
                        for s in (46, 82)])
        first = shift_keys(5, 10, seed, before, BATCH)[ids, 1:]
        tail = np.random.default_rng([seed, 43]).normal(size=(LENGTH-PREFIX, BATCH, 10))
        last = np.concatenate([first[:, -1:, 1:11], tail[:, ids].transpose(1, 0, 2)], 1)
        groups.append((index, first, last, raw, cosine, weight, local, gain))
    if not groups:
        return None
    # Concatenate only the batch axes. Each chain is still generated in time order.
    index, first, last, raw, cosine, weight, local, gain = zip(*groups, strict=True)
    head = np.concatenate(first)
    r = np.concatenate(cosine)
    v = np.concatenate(raw, 1)
    values = chain(np.concatenate(v), np.concatenate([r, r])).reshape(2, len(r), LENGTH+1, 16)
    age, position, origin = [], [], []
    start = 0
    for seed_id, part in zip(index, first, strict=True):
        size = len(part)
        age.extend(np.repeat(np.arange(len(AGES)), size))
        position.extend(np.tile(np.arange(start, start+size), len(AGES)))
        origin.extend([seed_id]*(size*len(AGES)))
        start += size
    age, position = np.asarray(age), np.asarray(position)
    offset = np.arange(PREFIX, LENGTH)[None, :]-(LENGTH-AGES[:, None])
    rho = np.where((offset >= 0) & (offset < PULSE), after, before)
    key = np.zeros((len(position), LENGTH, 16))
    key[:, :PREFIX] = head[position]
    key[:, PREFIX:, 1:11] = chain(np.concatenate(last)[position], rho[age])[:, 1:]
    dest = np.column_stack([origin, np.zeros_like(age), np.full_like(age, PATTERNS.index('pulse')), age])
    params = [np.concatenate(x)[position] for x in (weight, local, gain, cosine)]
    return dest, key, np.ascontiguousarray(values[:, position]), *params


def draw(seeds, scales, levels, training, codebook, evaluator):
    """Regroup the scored paths into the historical chunks of six for identical column IDs."""
    data = inputs(seeds, scales, levels, training)
    if data is not None:
        dest, *args = data
        terms = evaluator(*args, codebook=codebook)
        if len(terms) != 9:
            raise ValueError('need paired output measurements and the forecast')
    groups = []
    for start in range(0, len(seeds), 6):
        size = min(6, len(seeds)-start)
        if data is None:
            groups.append((size, None))
            continue
        rows = (dest[:, 0] >= start) & (dest[:, 0] < start+size)
        if not rows.any():
            groups.append((size, None))
            continue
        locations = dest[rows]
        locations[:, 0] -= start
        subset = tuple(t[rows] if j in (2, 3, 4) else t[:, rows] for j, t in enumerate(terms))
        groups.append((size, (locations, subset)))
    return groups


def dataset(pool, scales, levels, training, codebook, seeds, evaluator):
    tasks = [(seeds[i:i+24], scales, levels, training, codebook, evaluator)
             for i in range(0, len(seeds), 24)]
    return [record for part in pool.starmap(draw, tasks) for record in part]
