"""Switch output-correction strength by known key correlation or native gate energy."""
import csv
import sys

import numpy as np

from gain_fraction import (CASES, RHOS, SEEDS, STRESS, calibrate, changes, collect,
                           contributions, fractions, intervals, masks, proposals,
                           read_scales, read_tables, selectors)
from gate_rank import profile

TEST = range(51400, 51656)
METHODS = ('known', 'energy')
CONTROLS = ('full', 'half', 'three_quarters', 'reversed', 'none', 'known')
FIELDS = ('accepted', 'active', 'full_rate', 'mismatch', 'active_mismatch',
          *['vs_'+key for key in CONTROLS])


def route(energy):
    """Use only pre-intervention squared output gates from the 28 older blocks."""
    midpoint = profile(sum(RHOS)/2)**2
    cut = midpoint[:14].sum()/midpoint.sum()
    return energy[..., :14].sum(-1) > cut*energy.sum(-1)


def evaluate(x, levels, training, high):
    _, _, gain = changes(x, levels)
    pool = proposals(gain)
    use = pool.any(-1)
    code = x[..., 0][use].astype(int)
    rules, k = selectors(code, pool[use], training)
    m = levels[code]
    local = m+sum(contributions(m, masks(code)[1]))
    linear, quadratic, half, full = fractions(
        rules['shrink32'], local, gain[use], x[..., 1][use], x[..., 2][use])
    controls = {'full': full, 'half': half, 'three_quarters': .75*linear+.75**2*quadratic,
                'reversed': half if high else full, 'none': np.zeros_like(full),
                'known': full if high else half}
    rows = {}
    for key, flag in [('known', np.full(use.shape, high)), ('energy', route(x[..., 3]))]:
        loss = np.where(flag[use], full, half)
        y = np.zeros((*use.shape, len(FIELDS)))
        y[..., 2] = flag
        y[..., 3] = flag != high
        y[use, :2] = np.stack([k, k > 0], axis=-1)
        y[use, 4] = (flag[use] != high) & (k > 0)
        y[use, 5:] = np.stack([loss-controls[c] for c in CONTROLS], axis=-1)
        paired = y.reshape(len(y), -1, 2, y.shape[-2], len(FIELDS)).mean((2, 3))
        rows[key] = np.concatenate([paired, paired[:, :len(CASES)].mean(1, keepdims=True)], axis=1)
    return rows


def report(out, high, low, levels, training):
    np.testing.assert_array_equal(high[..., 0], low[..., 0])
    a = evaluate(high, levels, training, True)
    b = evaluate(low, levels, training, False)
    paired = {k: (a[k]+b[k])/2 for k in METHODS}
    labels = [('regular', x, y, '') for x, y in CASES]
    labels.extend(('alternating', s, s, offset) for s, offset in STRESS)
    labels.append(('regular', 'all', 'all', ''))
    writer = csv.writer(out, lineterminator='\n')
    writer.writerow(['rho', 'schedule', 'before', 'after', 'offset', 'method',
                     *FIELDS, *[f+'_se' for f in FIELDS],
                     *[f+s for f in FIELDS[5:] for s in ('_lower', '_upper')]])
    for rho, data in zip((*RHOS, 'endpoints'), (a, b, paired), strict=True):
        for name, y in data.items():
            bounds = intervals(y[..., 5:].reshape(len(y), -1))[:, :2]
            values = np.column_stack([y.mean(0), y.std(0, ddof=1)/np.sqrt(len(y)),
                                      bounds.reshape(len(labels), -1)])
            for label, row in zip(labels, values, strict=True):
                writer.writerow([rho, *label, name, *[f'{v:.12g}' for v in row]])


if __name__ == '__main__':
    with open(sys.argv[1]) as stream:
        levels = read_tables(stream)['shared', 'before']
    scales = read_scales(sys.stdin)
    training = {r: calibrate(collect(r, SEEDS, scales), levels) for r in RHOS}
    high, low = [collect(r, TEST, scales) for r in RHOS]
    report(sys.stdout, high, low, levels, training)
