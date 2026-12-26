"""Exact empirical feasible intervals for a clipped multiplier with frozen masks."""
import argparse
import csv
import sys

import numpy as np

from adaptive_gain import GAIN, dimensions
from age_gate import prefixes
from compressed_power import LENGTHS
from dual_rank import DIMS, masks
from key_switch import BEFORE, path_gate, streams
from rank_gain import perturb
from rank_shift import rotate
from rank_window import rolling

MAX_X = GAIN-1
NOISES = (0., .05, .1)


def segment(g, p, s, active):
    """Coefficients in x = gain - 1 and their changes when each gate saturates."""
    slope = 2*g*(p*g-s)
    curve = p*g*g
    moved = np.minimum(1., GAIN*g)-g
    fixed = (moved*(2*(p*g-s)+p*moved)).mean()
    # Latest is identically one, including at x=0.
    mask = active[:, None] & (g < 1)
    coeff = np.array([0., slope[mask].sum(), curve[mask].sum()])/g.size
    sat = mask & (GAIN*g > 1.)
    x = 1/g[sat]-1
    b, c = slope[sat], curve[sat]
    jumps = np.column_stack((x, (b*x+c*x*x)/g.size, -b/g.size, -c/g.size))
    return coeff, jumps, fixed


def combine(parts):
    coeff, jumps, fixed = zip(*parts)
    changes = np.concatenate(jumps)
    changes[:, 1:] /= len(parts)
    return np.mean(coeff, axis=0), changes, np.mean(fixed)


def observations(dim, seed, noise, batch, *, lag=0, with_overlap=False, rotate_space=True):
    for a, b, keys in streams(dim, seed, batch, aligned=True, switch=BEFORE+lag):
        if a == b:
            continue
        data = perturb(rotate(keys, dim, 15-dim if rotate_space else 0), seed, noise)
        traces = rolling(data[:, 1:], windows=(0, 20))
        for (n, p, s), (m, levels) in zip(prefixes(data, LENGTHS), traces, strict=True):
            assert n == m
            k = data[:, 1:n+1]
            sq = np.clip((k[:, 1:]*k[:, :-1]).sum(-1)**2, 0., 1.)
            g = path_gate(sq, dimensions(k)[0])
            row = g, p[:, 1:], s[:, 1:], levels
            yield (*row, np.sqrt(sq)) if with_overlap else row


def trial(dim, seed, noise, batch=32):
    parts = [segment(g, p, s, masks(levels, (.01,))[-1])
             for g, p, s, levels in observations(dim, seed, noise, batch)]
    return combine(parts)


def value(part, x):
    coeff, jumps, _ = part
    a, b, c = coeff + jumps[jumps[:, 0] <= x, 1:].sum(0)
    return a+x*(b+x*c)


def feasible(part, limit):
    """Intersect each quadratic sublevel set with its segment, then merge."""
    coeff, jumps, _ = part
    changes = jumps[jumps[:, 0].argsort()]
    edges = np.r_[0., changes[:, 0], MAX_X]
    polys = coeff + np.vstack((np.zeros(3), changes[:, 1:].cumsum(0)))
    intervals = []
    for lo, hi, (a, b, c) in zip(edges[:-1], edges[1:], polys):
        a -= limit
        if abs(c) < 1e-14:
            if abs(b) < 1e-14:
                if a > 1e-14:
                    continue
            elif b > 0:
                hi = min(hi, -a/b)
            else:
                lo = max(lo, -a/b)
        else:
            disc = b*b-4*a*c
            if disc < 0:
                continue
            root = np.sqrt(disc)
            lo = max(lo, (-b-root)/(2*c))
            hi = min(hi, (-b+root)/(2*c))
        if lo <= hi:
            if intervals and intervals[-1][1] >= lo-1e-12:
                intervals[-1] = intervals[-1][0], hi
            else:
                intervals.append((lo, hi))
    return intervals


def run(out, seeds):
    writer = csv.writer(out, lineterminator='\n')
    writer.writerow(['noise', 'dim', 'min_gain', 'max_gain', 'fixed', 'limit',
                     'dual', 'saturations', 'linear', 'quadratic'])
    for noise in NOISES:
        for dim in DIMS:
            part = combine([trial(dim, seed, noise) for seed in seeds])
            coeff, jumps, fixed = part
            limit = .8*fixed if dim == 15 else .0001
            intervals = feasible(part, limit)
            for lo, hi in intervals or [(np.nan, np.nan)]:
                writer.writerow([noise, dim, 1+lo, 1+hi, fixed, limit, value(part, MAX_X),
                                 len(jumps), *coeff[1:]])
            out.flush()


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--holdout', action='store_true')
    args = parser.parse_args()
    run(sys.stdout, range(33300, 33332) if args.holdout else range(33200, 33216))
