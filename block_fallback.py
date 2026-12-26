"""Resolve uncertain short-block value correlations using a longer block."""
import csv
import sys
from multiprocessing import Pool

import numpy as np

from block_scale import KEEP, LENGTH, block_terms
from block_strength import STRENGTHS
from block_transfer import LABELS, schedules
from tail_scale import read_scales
from value_switch import decide

RULES = ('short', 'long', 'fallback', 'exclude', 'abstain', 'veto', 'blend')
FIELDS = ('wrong', 'wrong_vs_short', 'changed', 'vs_native', 'vs_short', 'vs_long')
WIDTH = 24


def sums(x):
    """Sum by completing write; the first block lacks an anchor transition."""
    return np.pad(x, ((0, 0), (0, 0), (1, 0))).reshape(*x.shape[:2], -1, WIDTH).sum(-1)


def statistics(dots):
    total = sums(dots[..., :-KEEP])
    counts = np.full(total.shape[-1], WIDTH)
    counts[0] -= 1
    parent = total.reshape(*total.shape[:2], -1, 4).sum(-1).repeat(4, axis=-1)
    sizes = counts.reshape(-1, 4).sum(-1).repeat(4)
    return total/counts, parent/sizes, (parent-total)/(sizes-counts)


def policies(short, long, other):
    local, parent = decide(short), decide(long)
    uncertain = np.abs(np.abs(short)-.15) <= .05+1e-12
    fallback = np.where(uncertain, parent, local)
    veto = np.where(uncertain & (parent != local), 0, local)
    return np.stack([local, parent, fallback, np.where(uncertain, decide(other), local),
                     np.where(uncertain, 0, local), veto,
                     np.where(uncertain, decide((short+long)/2), local)])


def sample(seed, strength, rho, flips, batch):
    means = tuple(x*(strength/.4) for x in schedules(seed, batch, flips))
    return terms(seed, rho, means, batch)


def terms(seed, rho, means, batch, *, with_recent=False):
    dots, native, p, s = block_terms(seed, rho, means, batch)
    if (2*native > 1).any():
        raise ValueError('gate clipping would invalidate quadratic')
    a, b = sums(native**2*p)/LENGTH, sums(native*s)/LENGTH
    expected = np.stack([*means, np.zeros_like(means[0])])[..., 1:LENGTH-KEEP]
    result = statistics(dots), a, b, decide(expected)
    if with_recent:
        return (*result, decide(dots[..., -KEEP:]))
    return result


def score(modes, scales, a, b, expected):
    m = np.array(scales)[modes+2]
    loss = ((m-1)*((m+1)*a-2*b)).sum(-1).mean(-1)
    predicted = modes.repeat(WIDTH, axis=-1)[..., 1:]
    wrong = (predicted != expected).mean((-2, -1))
    changed = (predicted != predicted[0]).mean((-2, -1))
    return np.stack([wrong, wrong-wrong[0], changed, loss, loss-loss[0], loss-loss[1]], axis=-1)


def trial(seed, strength, scales, batch=8):
    inputs, a, b, expected = sample(seed, strength, .98, 3, batch)
    return score(policies(*inputs), scales, a, b, expected)


def run(out, selection):
    writer = csv.writer(out, lineterminator='\n')
    writer.writerow(['strength', 'corr', 'rule', *FIELDS, *[f+'_se' for f in FIELDS]])
    scales = read_scales(selection)
    with Pool(4) as pool:
        for strength in STRENGTHS:
            x = np.array(pool.starmap(trial, [(seed, strength, scales)
                                              for seed in range(41700, 41732)]))
            # Pair directions within seed before computing standard errors.
            x = np.concatenate([x, x[:, :, :2].mean(2, keepdims=True)], axis=2)
            stats = np.concatenate([x.mean(0), x.std(0, ddof=1)/np.sqrt(len(x))], axis=-1)
            for rule, table in zip(RULES, stats, strict=True):
                for label, row in zip((*LABELS, 'both'), table, strict=True):
                    if (label == 'iid' and strength != 0) or (strength == 0 and label in LABELS[:2]):
                        continue
                    writer.writerow([strength, label, rule, *[f'{v:.10g}' for v in row]])
            out.flush()


if __name__ == '__main__':
    run(sys.stdout, sys.stdin)
