"""Connect the window classifier to conditional Gated DeltaNet readout error."""
import csv
import sys
from multiprocessing import Pool

import numpy as np

from conditional_gate import CASES, encode, expected, schedules, statistics, unpack
from gain_fraction import (SEEDS, calibrate, changes, collect, contributions, fractions,
                           intervals, masks, proposals, read_scales, read_tables, selectors)
from route_exponent import KEEP, LENGTH, RHOS, classify, dimensions, sums, trajectories
from sign_capacity import readout_terms
from value_switch import decide

TEST = range(53000, 53256)
AGES = np.array([144, 168, 192, 216])
PATTERNS = ('step', 'pulse')
BATCH = 8
COUNT = 2*len(CASES)*BATCH
FIELDS = ('active', 'different_28', 'different_14', 'vs_28', 'vs_14',
          'vs_full', 'vs_half', 'vs_none', 'abs_vs_28', 'abs_vs_14')


def candidates(seed, scales, levels, training):
    """Reproduce the value cosine stream and select proposals before scoring keys."""
    rng = np.random.default_rng([seed, 46])
    rng.normal(size=(BATCH, LENGTH+1, 16))
    corr = rng.uniform(-.4, .4, size=(BATCH, LENGTH))+np.asarray(schedules(seed, BATCH)[:2*len(CASES)])
    short = statistics(corr[..., 1:])[0]
    record, _ = encode(short, scales, 'gain', 2)
    code = unpack(record, 2, 28)
    # The two conditional moments in changes are unused for proposal generation.
    _, _, gain = changes(np.stack([code, np.zeros_like(code), np.zeros_like(code)], -1), levels)
    rules, k = selectors(code, proposals(gain), training)
    use = k > 0
    m = levels[code[use]]
    local = m+sum(contributions(m, masks(code[use])[1]))
    return np.where(use)[1], corr[use], rules['shrink32'][use], local, gain[use]


def moments(keys, corr):
    """Replay the key-dependent native gate and integrate out value directions."""
    anchor = np.zeros((len(keys), 1, 16))
    anchor[:, 0, 0] = 1.
    anchored = np.concatenate([anchor, keys], axis=1)
    # Only the gate outputs are used: these do not depend on the sampled value vectors.
    _, neutral, positive, g, mult, _, _ = next(
        readout_terms(anchored, np.zeros_like(anchored), (LENGTH,)))
    mode = decide(corr[:, 1:].mean(-1))
    pooled = np.where(mode > 0, positive, (mode == 0) & neutral)
    n = LENGTH-1-KEEP
    native = g[:, :n]*np.where(pooled[:, None], mult, 1.)
    if (2*native > 1).any():
        raise ValueError('gate clipping would invalidate quadratic')
    power, signal = expected(anchored, corr[None])
    a = sums((native**2*(power[0, :, 1:n+1]+.03**2))[None])[0]/LENGTH
    b = sums((native*signal[0, :, 1:n+1])[None])[0]/LENGTH
    squared = np.clip((keys[:, 1:]*keys[:, :-1]).sum(-1)**2, 0., 1.)
    flags = classify(squared, dimensions(keys)[0])[0][:3]
    return a, b, flags


def contrasts(flags, half, full):
    old, short, root = flags
    value = np.where(root, full, half)
    a = value-np.where(old, full, half)
    b = value-np.where(short, full, half)
    return np.stack([np.ones_like(value), root != old, root != short, a, b,
                     value-full, value-half, value, abs(a), abs(b)], axis=-1)


def active_losses(seeds, scales, levels, training, route_fn=None, ages=AGES, pulse=48):
    """Return paired active records, ordered by seed, direction, pattern, age, record."""
    inputs = []
    for i, seed in enumerate(seeds):
        idx, corr, w, local, gain = candidates(seed, scales, levels, training)
        if not len(idx):
            continue
        for j, (before, after) in enumerate((RHOS, RHOS[::-1])):
            keys = trajectories(seed, before, after, BATCH, ages, durations=(LENGTH, pulse))
            paths = keys[:, :, idx].reshape(-1, LENGTH, 16)
            indices = np.indices((2, len(ages), len(idx))).reshape(3, -1)
            dest = np.column_stack([np.full(len(paths), i), np.full(len(paths), j),
                                    indices[0], indices[1]])
            inputs.append((dest, paths, *(x[indices[2]] for x in (corr, w, local, gain))))
    if inputs:
        dest, paths, corr, w, local, gain = map(np.concatenate, zip(*inputs))
        a, b, flags = moments(paths, corr)
        if route_fn is not None:
            flags = route_fn(paths, flags)
        _, _, half, full = fractions(w, local, gain, a, b)
        return dest, flags, half, full
    return None


def chunk(seeds, scales, levels, training):
    result = np.zeros((len(seeds), 2, 2, len(AGES), len(FIELDS)))
    active = active_losses(seeds, scales, levels, training)
    if active is not None:
        dest, flags, half, full = active
        np.add.at(result, tuple(dest.T), contrasts(flags, half, full))
    return result/COUNT


def report(out, y):
    writer = csv.writer(out, lineterminator='\n')
    writer.writerow(['before', 'after', 'pattern', 'age', *FIELDS, *[k+'_se' for k in FIELDS],
                     'vs_28_lower', 'vs_28_upper', 'vs_14_lower', 'vs_14_upper'])
    both = np.concatenate([y, y.mean(1, keepdims=True)], axis=1)
    all_ages = np.concatenate([both, both.mean(3, keepdims=True)], axis=3)
    data = all_ages.reshape(len(y), -1, len(FIELDS))
    bounds = intervals(data[..., 3:5].reshape(len(y), -1))[:, :2].reshape(-1, 4)
    stats = np.column_stack([data.mean(0), data.std(0, ddof=1)/np.sqrt(len(y)), bounds])
    labels = [(a, b, p, age) for a, b in (RHOS, RHOS[::-1], ('both', 'both'))
              for p in PATTERNS for age in (*AGES, 'all')]
    for label, row in zip(labels, stats, strict=True):
        writer.writerow([*label, *[f'{v:.12g}' for v in row]])


def run(out, scales, levels, training, seeds=TEST):
    with Pool(4) as pool:
        y = pool.starmap(chunk, [(seeds[i:i+6], scales, levels, training)
                                 for i in range(0, len(seeds), 6)])
    report(out, np.concatenate(y))


if __name__ == '__main__':
    with open(sys.argv[1]) as stream:
        levels = read_tables(stream)['shared', 'before']
    scales = read_scales(sys.stdin)
    training = {r: calibrate(collect(r, SEEDS, scales), levels) for r in RHOS}
    run(sys.stdout, scales, levels, training)
