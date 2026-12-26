"""Trade sustained-switch response against sensitivity to short correlation pulses."""
import csv
import sys
from multiprocessing import Pool

import numpy as np

from gate_rank import profile
from route_shift import (KEEP, LENGTH, MID, PREFIX, RHOS, WIDTH, chain, dimensions,
                         path_gate, shift_keys, sums)

TEST = range(52100, 52228)
WINDOWS = (28, 14, 8, 4, 2)
AGES = np.r_[0, 24, 48, 72, np.arange(96, 289, 6), 336, 432, 528, 624, 720]
FIELDS = ('opposite', 'vs_28', 'changed', 'full', 'share')


def trajectories(seed, before, after, batch=8, ages=AGES, *, durations=(LENGTH, WIDTH)):
    """Paired steps and pulses starting at the same transition with common innovations."""
    if np.any((ages < 0) | (ages > LENGTH-PREFIX)):
        raise ValueError('change outside extended chain')
    prefix = shift_keys(5, 10, seed, before, batch)[:, 1:]
    rng = np.random.default_rng([seed, 43])
    draws = rng.normal(size=(LENGTH-PREFIX, batch, 10)).transpose(1, 0, 2)
    raw = np.concatenate([prefix[:, -1:, 1:11], draws], axis=1)
    offset = np.arange(PREFIX, LENGTH)[None, :]-(LENGTH-ages[:, None])
    masks = [(offset >= 0) & (offset < duration) for duration in durations]
    rho = np.where(np.concatenate(masks), after, before)
    tail = chain(np.tile(raw, (len(rho), 1, 1)), np.repeat(rho, batch, axis=0))
    keys = np.zeros((len(rho)*batch, LENGTH, 16))
    keys[:, :PREFIX] = np.tile(prefix, (len(rho), 1, 1))
    keys[:, PREFIX:, 1:11] = tail[:, 1:]
    return keys.reshape(len(durations), len(ages), batch, LENGTH, 16)


def decisions(energy, width):
    if width < 2 or width % 2 or width > energy.shape[-1]:
        raise ValueError('need an even number of available blocks')
    window = energy[..., -width:]
    ref = profile(MID)[-width:]**2
    cut = ref[:width//2].sum()/ref.sum()
    old, total = window[..., :width//2].sum(-1), window.sum(-1)
    return old > cut*total, np.divide(old, total, out=np.zeros_like(old), where=total > 0)


def trial(seed, before, after, batch=8):
    keys = trajectories(seed, before, after, batch).reshape(-1, LENGTH, 16)
    squared = (keys[:, 1:]*keys[:, :-1]).sum(-1)**2
    gate = path_gate(squared, dimensions(keys)[0])[:, :LENGTH-1-KEEP]
    energy = sums(gate[None]**2).reshape(2, len(AGES), batch, 28)
    flags, shares = map(np.stack, zip(*(decisions(energy, w) for w in WINDOWS)))
    opposite = (flags == (after > MID)).astype(float)
    changed = flags != flags[:, :, :1]
    return np.stack([opposite, opposite-opposite[:1], changed, flags, shares], axis=-1).mean(3)


def report(out, seeds=TEST):
    writer = csv.writer(out, lineterminator='\n')
    writer.writerow(['before', 'after', 'width', 'pattern', 'age',
                     *FIELDS, *[k+'_se' for k in FIELDS]])
    with Pool(4) as pool:
        for before, after in (RHOS, RHOS[::-1]):
            y = np.array(pool.starmap(trial, [(s, before, after) for s in seeds]))
            stats = np.concatenate([y.mean(0), y.std(0, ddof=1)/np.sqrt(len(y))], axis=-1)
            for width, pair in zip(WINDOWS, stats, strict=True):
                for pattern, rows in zip(('step', 'pulse'), pair, strict=True):
                    for age, row in zip(AGES, rows, strict=True):
                        writer.writerow([before, after, width, pattern, age,
                                         *[f'{v:.12g}' for v in row]])


if __name__ == '__main__':
    report(sys.stdout)
