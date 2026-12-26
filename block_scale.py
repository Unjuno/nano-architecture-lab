"""Apply frozen output multipliers by block of earlier value transitions."""
import csv
import sys
from collections import deque
from multiprocessing import Pool

import numpy as np

from correlated_power import chain
from decay_buffer import masks
from sign_capacity import LABELS, data, readout_terms
from tail_scale import KEEP, read_scales
from value_switch import decide

LENGTH = 768
WIDTHS = (24, 96, 192)
RULES = ('pooled', 'recent', 'block24', 'block96', 'block192', 'reverse96', 'shuffle96')
FIELDS = ('vs_native', 'vs_recent', 'vs_block96')
SWITCHES = (24, 384, 576)


class Blocks:
    """Group transitions by the write that completes each pair, excluding anchor."""

    def __init__(self, width, capacity):
        self.width = width
        self.codes = deque(maxlen=capacity)
        self.total = None
        self.count = 0

    def push(self, index, dot):
        self.total = dot.copy() if self.total is None else self.total+dot
        self.count += 1
        if index % self.width == 0:
            self.codes.append(decide(self.total/self.count).astype(np.int8))
            self.total = None
            self.count = 0


def selectors(dots, scales):
    # dots[..., 0] is the transition completed by write 2.
    length = dots.shape[-1]+1
    if any(length % w for w in WIDTHS):
        raise ValueError('score at a complete block boundary')
    buffers = [Blocks(w, length//w) for w in WIDTHS]
    for i in range(2, length+1):
        for b in buffers:
            b.push(i, dots[..., i-2])
    table = np.asarray(scales)
    pooled = table[decide(dots.mean(-1))+2]
    recent = table[decide(dots[..., -KEEP:].mean(-1))+2]
    old = np.arange(2, length-KEEP+1)
    rows = [np.broadcast_to(m[..., None], (*m.shape, len(old))) for m in (pooled, recent)]
    for b in buffers:
        codes = np.stack(b.codes, axis=-1)
        rows.append(table[codes[..., (old-1)//b.width]+2])
    # Seven equal time blocks at length 768. Only the first lacks an anchor pair.
    old_scales = table[np.stack(buffers[1].codes, axis=-1)[..., :-1]+2]
    rows.append(old_scales[..., ::-1][..., (old-1)//KEEP])
    return np.stack(rows), old_scales


def losses(dots, scales, native, power, signal):
    m, old_scales = selectors(dots, scales)
    if (native*2 > 1).any():
        raise ValueError('gate clipping would invalidate quadratic')
    a = native**2*power
    b = native*signal
    change = ((m-1)*((m+1)*a-2*b)).sum(-1)
    # Uniform permutation of block multipliers: take the expectation after squaring.
    shuffled = ((old_scales**2-1).mean(-1)*a.sum(-1)
                -2*(old_scales-1).mean(-1)*b.sum(-1))
    return np.concatenate([change, shuffled[None]])/(dots.shape[-1]+1)


def block_terms(seed, rho, schedules, batch=8, *, innovation_seed=None, with_paths=False):
    keys, _ = data(seed, batch, LENGTH, rho)
    rng = np.random.default_rng([seed, 46])
    raw = rng.normal(size=keys.shape)
    jitter = rng.uniform(-.4, .4, size=(batch, LENGTH))
    if innovation_seed is not None:
        raw = np.random.default_rng(innovation_seed).normal(size=keys.shape)
    groups = [chain(raw, jitter+mean) for mean in schedules]
    groups.append(raw/np.linalg.norm(raw, axis=2, keepdims=True))
    values = np.concatenate(groups)
    _, neutral, positive, g, mult, p, s = next(readout_terms(keys, values, (LENGTH,)))
    pooled, _ = masks(values, neutral, positive)
    v = values[:, 1:]
    dots = (v[:, 1:]*v[:, :-1]).sum(2).reshape(len(groups), batch, -1)
    cut = LENGTH-1-KEEP
    gate = g[:, :cut]
    native = np.where(pooled, np.minimum(1., gate*mult), gate)
    result = dots, native, p[..., :cut], s[..., :cut]
    if with_paths:
        return (*result, keys, jitter+np.asarray(schedules))
    return result


def simulate(seed, rho, schedules, scales, batch=8, *, observer=None):
    dots, *terms = block_terms(seed, rho, schedules, batch)
    if observer is not None:
        observer(dots)
    y = losses(dots, scales, *terms)
    return np.stack([y, y-y[1], y-y[RULES.index('block96')]], axis=-1).mean(2)


def trial(seed, rho, switch, scales, batch=8):
    mean = np.where(np.arange(LENGTH) < switch, .4, -.4)
    return simulate(seed, rho, (mean, -mean), scales, batch)


def run(out, selection):
    scales = read_scales(selection)
    writer = csv.writer(out, lineterminator='\n')
    writer.writerow(['rho', 'switch', 'corr', 'rule', *FIELDS, *[f+'_se' for f in FIELDS]])
    with Pool(4) as pool:
        for rho in (.93, .98):
            for switch in SWITCHES:
                x = np.array(pool.starmap(trial, [(seed, rho, switch, scales)
                                                  for seed in range(41300, 41332)]))
                stats = np.concatenate([x.mean(0), x.std(0, ddof=1)/np.sqrt(len(x))], axis=-1)
                for name, table in zip(RULES, stats, strict=True):
                    for label, row in zip(LABELS, table, strict=True):
                        writer.writerow([rho, switch, label, name, *[f'{v:.10g}' for v in row]])
                out.flush()


if __name__ == '__main__':
    run(sys.stdout, sys.stdin)
