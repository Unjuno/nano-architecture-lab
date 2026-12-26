"""Couple two opposite initial states on the same sequence and track agreement."""
import csv
import itertools
import sys

import numpy as np

from dim_hysteresis import DIMS, RULES, step
from freeze_gate import trace

OFFSETS = (0, 1, 8, 16, 24)
FIELDS = ('state_gap', 'active_gap', 'risk_high_minus_low')


def trial(dim, seed, center, amp, noise, batch=16, period=12):
    # Both starts see write 24 before the first measurement. Only in-band
    # observations can retain the initial dimension bit.
    high = np.broadcast_to(np.array([False, True])[:, None, None], (2, len(RULES), batch))
    bypass = np.zeros_like(high)
    rows = []
    data = trace(dim, seed, center, amp, noise, batch, period, raw_dim=True)
    for i, (levels, overlap, pooled, g, p, s) in enumerate(data):
        high, bypass, active, gain = step(levels, overlap, pooled, high, bypass)
        if i in OFFSETS:
            up = np.minimum(1., g*gain[:, None])
            change = ((up-g)*(p*(up+g)-2*s)).mean(1)
            diff = active[1].astype(float)-active[0]
            rows.append(np.stack([high[1] != high[0], np.abs(diff), diff*change],
                                 axis=-1).mean(1))
    return np.array(rows)


def run(out, seeds):
    writer = csv.writer(out, lineterminator='\n')
    writer.writerow(['dim', 'offset', 'mode', *FIELDS, *[f+'_se' for f in FIELDS]])
    for dim in DIMS:
        params = itertools.product((.9, .94), (.015, .035), (0., .1))
        x = np.mean([[trial(dim, seed, *cell) for seed in seeds] for cell in params], axis=0)
        stats = np.concatenate([x.mean(0), x.std(0, ddof=1)/np.sqrt(len(x))], axis=-1)
        for offset, block in zip(OFFSETS, stats, strict=True):
            for mode, row in zip(RULES, block, strict=True):
                writer.writerow([dim, offset, mode, *[f'{v:.10g}' for v in row]])


if __name__ == '__main__':
    run(sys.stdout, range(36600, 36616))
