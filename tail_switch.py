"""Transfer frozen scales to later reversals, changing only the scale selector."""
import csv
import sys
from multiprocessing import Pool

import numpy as np

from correlated_power import chain
from decay_buffer import masks
from sign_capacity import LABELS, data, readout_terms
from tail_scale import KEEP, quadratic, read_scales
from value_switch import decide

SWITCHES = (24, 384, 576)
FIELDS = ('pooled_vs_native', 'recent_vs_native', 'recent_vs_pooled')


def trial(seed, rho, switch, scales, batch=8, length=768):
    keys, _ = data(seed, batch, length, rho)
    rng = np.random.default_rng([seed, 46])
    raw = rng.normal(size=keys.shape)
    jitter = rng.uniform(-.4, .4, size=(batch, length))
    mean = np.where(np.arange(length) < switch, .4, -.4)
    values = np.concatenate([chain(raw, jitter+mean), chain(raw, jitter-mean),
                             raw/np.linalg.norm(raw, axis=2, keepdims=True)])
    _, neutral, positive, g, mult, p, s = next(readout_terms(keys, values, (length,)))
    pooled, exact, sign = masks(values, neutral, positive, with_sign=True)
    x = quadratic(g, mult, p, s, pooled, exact, sign)
    recent = (values[:, -KEEP:]*values[:, -KEEP-1:-1]).sum(2).mean(1)
    modes = np.stack([sign, decide(recent).reshape(sign.shape)])
    m = np.array(scales)[modes+2]
    change = (m-1)*((m+1)*x[..., 1]-2*x[..., 2])
    return np.stack([*change, change[1]-change[0]], axis=-1).mean(1)


def run(out, selection):
    scales = read_scales(selection)
    writer = csv.writer(out, lineterminator='\n')
    writer.writerow(['rho', 'switch', 'corr', *FIELDS, *[f+'_se' for f in FIELDS]])
    with Pool(4) as pool:
        for rho in (.93, .98):
            for switch in SWITCHES:
                x = np.array(pool.starmap(trial, [(seed, rho, switch, scales)
                                                  for seed in range(41100, 41132)]))
                stats = np.concatenate([x.mean(0), x.std(0, ddof=1)/np.sqrt(len(x))], axis=-1)
                for label, row in zip(LABELS, stats, strict=True):
                    writer.writerow([rho, switch, label, *[f'{v:.10g}' for v in row]])
                out.flush()


if __name__ == '__main__':
    run(sys.stdout, sys.stdin)
