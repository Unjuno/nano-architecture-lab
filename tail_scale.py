"""Fit a single old-query gain per observed value regime, then freeze it."""
import argparse
import csv
import sys
from multiprocessing import Pool

import numpy as np

from decay_buffer import LABELS, RHOS, paths
from value_switch import decide

NAMES = ('negative', 'neutral', 'positive')
RULES = ('global', 'by_sign')
FIELDS = ('vs_native96', 'vs_native_exact', 'vs_global')
KEEP = 96


def coefficients(seed, rho, batch=8, length=768):
    g, _, mult, p, s, pooled, exact, sign = paths(seed, rho, batch, length, with_sign=True)
    return quadratic(g, mult, p, s, pooled, exact, sign)


def quadratic(g, mult, p, s, pooled, exact, sign):
    length = g.shape[1]
    older = slice(None, length-1-KEEP)
    gate = g[:, older]
    up = np.minimum(1., gate*mult)
    native = np.where(pooled, up, gate)
    full = np.where(exact[..., older], up, gate)
    # For these key correlations even the largest tested scaling stays below one.
    if (2*native > 1).any():
        raise ValueError('unclipped quadratic invalid')
    power, signal = p[..., older], s[..., older]
    a = (native**2*power).sum(2)/length
    b = (native*signal).sum(2)/length
    gap = ((native-full)*((native+full)*power-2*signal)).sum(2)/length
    return np.stack([sign, a, b, gap], axis=-1)


def fit(x):
    sign, a, b, _ = np.moveaxis(x, -1, 0)
    def optimum(mask):
        den = a[mask].sum()
        return np.clip(b[mask].sum()/den, 0., 2.) if den else 1.
    return [optimum(np.ones_like(sign, bool)), *[optimum(sign == i) for i in (-1, 0, 1)]]


def evaluate(x, scales):
    sign, a, b, gap = np.moveaxis(x, -1, 0)
    m = np.stack([np.full_like(a, scales[0]), np.asarray(scales)[sign.astype(int)+2]])
    change = (m-1)*((m+1)*a-2*b)
    return np.stack([change, change+gap, change-change[0]], axis=-1).mean(-2)


def read_scales(selection):
    selected = {r['rule']: float(r['scale']) for r in csv.DictReader(selection)}
    scales = [selected[k] for k in ('global', *NAMES)]
    if not all(0 <= s <= 2 for s in scales):
        raise ValueError('invalid scale selection')
    return scales


def run(out, selection):
    writer = csv.writer(out, lineterminator='\n')
    if selection is None:
        seeds = range(40800, 40832)
    else:
        seeds = range(40900, 40932)
        scales = read_scales(selection)
    with Pool(4) as pool:
        x = np.array([pool.starmap(coefficients, [(seed, rho) for seed in seeds]) for rho in RHOS])
    if selection is None:
        writer.writerow(['rule', 'scale'])
        writer.writerows(zip(('global', *NAMES), fit(x), strict=True))
        return
    writer.writerow(['rho', 'rule', 'corr', *FIELDS, *[f+'_se' for f in FIELDS]])
    for rho, block in zip((*RHOS, 'all'), [*x, None], strict=True):
        y = evaluate(block, scales) if block is not None else evaluate(x, scales).mean(1)
        stats = np.concatenate([y.mean(1), y.std(1, ddof=1)/np.sqrt(len(seeds))], axis=-1)
        for name, table in zip(RULES, stats, strict=True):
            for c, row in zip(LABELS, table, strict=True):
                writer.writerow([rho, name, c, *[f'{v:.10g}' for v in row]])


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--selection', type=argparse.FileType('r'))
    run(sys.stdout, parser.parse_args().selection)
