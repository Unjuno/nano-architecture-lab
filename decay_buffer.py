"""Intervene on suffix decay alone, sharing the recurrent state and all masks."""
import csv
import sys
from multiprocessing import Pool

import numpy as np

from sign_capacity import LABELS, data, readout_terms
from sign_transfer import RHOS
from value_switch import decide

RATES = (.5, 1., 2.)
SIZES = (24, 48, 96, 192, 384, 767)
FIELDS = ('gain', 'exact_gain', 'tail', 'margin80', 'tail_vs_native', 'loss_vs_native96')


def scale_decay(g, immediate, rate):
    """Preserve the first projection and the saturated just-written query."""
    if rate == 1:
        return g
    suffix = np.divide(g[:, :-1], immediate, out=np.zeros_like(immediate), where=immediate > 0)
    return np.column_stack([immediate*suffix**rate, g[:, -1]])


def masks(values, neutral, positive, *, with_sign=False):
    v = values[:, 1:]
    dots = (v[:, 1:]*v[:, :-1]).sum(2).reshape(-1, len(neutral), v.shape[1]-1)

    def mask(x):
        mode = decide(x)
        return np.where(mode > 0, positive[:, None], (mode == 0) & neutral[:, None])

    mean = dots.mean(2, keepdims=True)
    actions = mask(mean), mask(dots)
    return (*actions, decide(mean[..., 0])) if with_sign else actions


def contributions(g, multiplier, p, s, pooled, exact):
    """Return pooled loss (omitting the common unit term), and gain by age."""
    up = np.minimum(1., g*multiplier)
    delta = ((up-g)*((up+g)*p-2*s))[..., :-1]
    baseline = ((g*p-2*s)*g).sum(2) + (pooled*delta).sum(2)
    gain = (pooled.astype(float)-exact)*delta
    return baseline/g.shape[1], gain[..., ::-1]/g.shape[1]


def paths(seed, rho, batch, length, *, with_sign=False):
    keys, values = data(seed, batch, length, rho)
    _, neutral, positive, g, mult, p, s = next(readout_terms(keys, values, (length,)))
    actions = masks(values, neutral, positive, with_sign=with_sign)
    adj = (keys[:, 1:-1]*keys[:, 2:]).sum(2)
    immediate = 1-np.clip(abs(adj), 0., 1.)**2
    return g, immediate, mult, p, s, *actions


def trial(seed, rho, batch=8, length=768):
    g, immediate, *terms = paths(seed, rho, batch, length)
    bases, gains = zip(*(contributions(scale_decay(g, immediate, r), *terms) for r in RATES))
    prefix = np.cumsum(gains, axis=-1)
    gain = prefix[..., np.minimum(SIZES, length-1)-1]
    exact = np.broadcast_to(prefix[..., -1:], gain.shape)
    tail = exact-gain
    loss = np.array(bases)[..., None]-gain
    native = RATES.index(1.)
    y = np.stack([gain, exact, tail, .8*exact-gain, tail-tail[native],
                  loss-loss[native, :, :, SIZES.index(96), None]], axis=-1)
    return y.mean(2)


def run(out):
    writer = csv.writer(out, lineterminator='\n')
    writer.writerow(['rho', 'rate', 'corr', 'size', *FIELDS, *[f+'_se' for f in FIELDS]])
    with Pool(4) as pool:
        for rho in RHOS:
            x = np.array(pool.starmap(trial, [(seed, rho) for seed in range(40700, 40732)]))
            stats = np.concatenate([x.mean(0), x.std(0, ddof=1)/np.sqrt(len(x))], axis=-1)
            for rate, block in zip(RATES, stats, strict=True):
                for c, table in zip(LABELS, block, strict=True):
                    for size, row in zip(SIZES, table, strict=True):
                        writer.writerow([rho, rate, c, size, *[f'{v:.10g}' for v in row]])
            out.flush()


if __name__ == '__main__':
    run(sys.stdout)
