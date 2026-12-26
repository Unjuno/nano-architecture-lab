"""Veto neighboring gain corrections at local extrema of the stored two-bit codes."""
import csv
import sys
from multiprocessing import Pool

import numpy as np

from block_energy import paired_schedules
from block_fallback import WIDTH
from block_scale import LENGTH
from neighbor_gate import CASES, mask_variance, read_scales, read_tables, sample

STRESS = [(s, offset) for s in (.1, .2) for offset in (0, 6, 12)]
SEEDS = range(44600, 44792)


def schedules(seed, batch):
    paths = paired_schedules(seed, batch, CASES)
    for strength, offset in STRESS:
        pattern = (-1.)**((np.arange(LENGTH)+offset)//WIDTH)
        paths.extend(np.broadcast_to(sign*strength*pattern, (batch, LENGTH)) for sign in (1, -1))
    return paths


def observations(seed, scales, batch=8):
    return sample(seed, .98, scales, batch, schedules(seed, batch))


def collect(scales, seeds=SEEDS):
    with Pool(4) as pool:
        return np.array(pool.starmap(observations, [(seed, scales) for seed in seeds]))


def masks(code):
    delta = np.diff(code.astype(int), axis=-1)
    eligible = abs(delta) == 1
    turn = delta[..., :-1]*delta[..., 1:] < 0
    # A large jump can signal a turn even if the distance gate already rejects it.
    pair = np.zeros_like(eligible)
    pair[..., :-1] |= turn
    pair[..., 1:] |= turn
    triple = np.zeros_like(eligible)
    for i in range(3):
        triple[..., i:i+turn.shape[-1]-1] |= turn[..., :-1] & turn[..., 1:]
    return eligible, eligible & ~pair, eligible & ~triple


def contributions(m, mask):
    edge = np.diff(m, axis=-1)*mask/8
    left = np.zeros_like(m)
    right = np.zeros_like(m)
    left[..., 1:] = -edge
    right[..., :-1] = edge
    left[..., 0] = right[..., 0]
    right[..., -1] = left[..., -1]
    return left, right


FIELDS = ('distance_vs_shared', 'turn_vs_shared', 'turn_vs_distance', 'turn_vs_random',
          'turn_vs_scaled', 'triple_vs_distance', 'eligible', 'kept', 'triple_kept')


def scores(x, levels):
    code = x[..., 0].astype(int)
    m = levels[code]
    a, b = x[..., 1], x[..., 2]
    eligible, turn, triple = masks(code)
    n, k, j = [z.sum(-1, keepdims=True) for z in (eligible, turn, triple)]
    p = k/np.maximum(n, 1)
    u, v = contributions(m, eligible)

    def change(d, var=0.):
        return (d*((2*m+d)*a-2*b)+var*a).sum(-1).mean(-1)

    base = change(u+v)
    local = change(sum(contributions(m, turn)))
    strict = change(sum(contributions(m, triple)))
    scaled = change(p*(u+v))
    random = change(p*(u+v), mask_variance(u, v, n, p))
    counts = [z[..., 0].mean(-1) for z in (n, k, j)]
    return np.stack([base, local, local-base, local-random, local-scaled,
                     strict-base, *counts], axis=-1)


def report(out, y, fields):
    pairs = y[:, :-1].reshape(len(y), -1, 2, len(fields)).mean(2)
    regular = pairs[:, :len(CASES)]
    z = np.concatenate([pairs, regular.mean(1, keepdims=True), y[:, -1:]], axis=1)
    labels = [('regular', a, b, '') for a, b in CASES]
    labels.extend(('alternating', s, s, offset) for s, offset in STRESS)
    labels.extend([('regular', 'all', 'all', ''), ('iid', '', '', '')])
    writer = csv.writer(out, lineterminator='\n')
    writer.writerow(['schedule', 'before', 'after', 'offset', *fields, *[k+'_se' for k in fields]])
    stats = np.column_stack([z.mean(0), z.std(0, ddof=1)/np.sqrt(len(y))])
    for label, row in zip(labels, stats, strict=True):
        writer.writerow([*label, *[f'{v:.10g}' for v in row]])


if __name__ == '__main__':
    with open(sys.argv[1]) as stream:
        levels = read_tables(stream)['shared', 'before']
    report(sys.stdout, scores(collect(read_scales(sys.stdin)), levels), FIELDS)
