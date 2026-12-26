"""Which part of a changing key path controls the energy-based correction route?"""
import csv
import sys
from multiprocessing import Pool

import numpy as np

from adaptive_gain import dimensions
from block_fallback import KEEP, LENGTH, WIDTH, sums
from correlated_power import chain
from dimension_shift import shift_keys
from key_switch import path_gate
from switch_fraction import RHOS, route

TEST = range(51800, 51928)
PREFIX = 48
CUTS = np.arange(PREFIX, LENGTH+1, WIDTH)
MID = sum(RHOS)/2
METHODS = ('estimated', 'fixed10', 'decay_only', 'immediate_only')
FIELDS = ('old_share', 'full', 'match_before', 'match_after', 'switch_from_constant',
          'share_change', 'abs_share_change')


def paths(seed, before, after, cuts=CUTS, batch=8):
    """Switch on the transition from write c to c+1. Exclude the anchor."""
    if np.any((cuts < PREFIX) | (cuts > LENGTH)):
        raise ValueError('switch outside the extended chain')
    prefix = shift_keys(5, 10, seed, before, batch)[:, 1:]
    rng = np.random.default_rng([seed, 43])
    draws = rng.normal(size=(LENGTH-PREFIX, batch, 10)).transpose(1, 0, 2)
    raw = np.concatenate([prefix[:, -1:, 1:11], draws], axis=1)
    rho = np.where(np.arange(PREFIX, LENGTH)[None, :] < cuts[:, None], before, after)
    tail = chain(np.tile(raw, (len(cuts), 1, 1)), np.repeat(rho, batch, axis=0))
    keys = np.zeros((len(cuts)*batch, LENGTH, 16))
    keys[:, :PREFIX] = np.tile(prefix, (len(cuts), 1, 1))
    keys[:, PREFIX:, 1:11] = tail[:, 1:]
    return keys


def energies(squared, dim):
    """Keep either the local projection or the subsequent decay at the midpoint."""
    actual = path_gate(squared, dim)[:, :LENGTH-1-KEEP]
    immediate = 1-squared[:, :actual.shape[1]]
    center = 1-MID**2
    base = path_gate(np.full_like(squared, MID**2), dim)[:, :actual.shape[1]]
    gates = (actual, path_gate(squared, 10)[:, :actual.shape[1]],
             actual*center/immediate, base*immediate/center)
    return sums(np.stack(gates)**2)


def trial(seed, before, after, batch=8):
    keys = paths(seed, before, after, batch=batch)
    squared = (keys[:, 1:]*keys[:, :-1]).sum(-1)**2
    dim = dimensions(keys)[0]
    energy = energies(squared, dim).reshape(len(METHODS), len(CUTS), batch, 28)
    share = energy[..., :14].sum(-1)/energy.sum(-1)
    full = route(energy)
    # Last cut is the no-switch trajectory with the same draws and initial rho.
    change = share-share[:, -1:]
    return np.stack([share, full, full == (before > MID), full == (after > MID),
                     full != full[:, -1:], change, abs(change)], axis=-1).mean(2)


def report(out, seeds=TEST):
    writer = csv.writer(out, lineterminator='\n')
    writer.writerow(['before', 'after', 'cut', 'method', *FIELDS, *[k+'_se' for k in FIELDS]])
    with Pool(4) as pool:
        for before, after in (RHOS, RHOS[::-1]):
            y = np.array(pool.starmap(trial, [(s, before, after) for s in seeds]))
            stats = np.concatenate([y.mean(0), y.std(0, ddof=1)/np.sqrt(len(y))], axis=-1)
            for method, rows in zip(METHODS, stats, strict=True):
                for cut, row in zip(CUTS, rows, strict=True):
                    writer.writerow([before, after, cut, method, *[f'{v:.12g}' for v in row]])


if __name__ == '__main__':
    report(sys.stdout)
