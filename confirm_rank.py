"""Independent replication of shrink32 and decomposition of its loss contrasts."""
import csv
import sys

import numpy as np

from alternating_gate import contributions, masks
from shrink_rank import (CASES, RHOS, SEEDS, STRESS, calibrate, changes, collect, proposals,
                         read_scales, read_tables, selectors)

TEST = range(50600, 50856)
CONTROLS = ('current', 'random')
FIELDS = ('proposed', 'accepted', 'flexible', 'changed', 'moved', 'linear', 'quadratic', 'loss')


def compare(x, levels, training):
    """Decompose changes around the local output before any proposal is taken."""
    _, delta, gain = changes(x, levels)
    pool = proposals(gain)
    active = pool.any(-1)
    code = x[..., 0][active].astype(int)
    pool = pool[active]
    rules, k = selectors(code, pool, training)
    m = levels[code]
    local = m+sum(contributions(m, masks(code)[1]))
    a, b = x[..., 1][active], x[..., 2][active]
    d = gain[active]
    linear = 2*d*(a*local-b)
    quadratic = a*d*d
    np.testing.assert_allclose(linear+quadratic, delta[active], atol=1e-15)
    n = pool.sum(-1)
    rows = {}
    for control in CONTROLS:
        w = rules['shrink32']-rules[control]
        moved = abs(w).sum(-1)/2
        y = np.zeros((*active.shape, len(FIELDS)))
        y[active] = np.stack([n, k, (k > 0) & (k < n), moved > 0, moved,
                              (w*linear).sum(-1), (w*quadratic).sum(-1),
                              (w*delta[active]).sum(-1)], axis=-1)
        paired = y.reshape(len(y), -1, 2, y.shape[-2], len(FIELDS)).mean((2, 3))
        regular = paired[:, :len(CASES)].mean(1, keepdims=True)
        rows[control] = np.concatenate([paired, regular], axis=1)
    return rows


def intervals(loss, draws=20000):
    """Resample whole paired seeds. Columns share the same bootstrap indices."""
    n = len(loss)
    rng = np.random.default_rng(70506)
    counts = rng.multinomial(n, np.full(n, 1/n), size=draws)
    lower, upper = np.quantile(counts @ loss/n, [.025, .975], axis=0)
    deleted = (loss.sum(0)-loss)/(n-1)
    return np.stack([lower, upper, deleted.min(0), deleted.max(0),
                     (loss < 0).sum(0), (loss > 0).sum(0)], axis=-1)


def report(out, high, low, levels, training):
    np.testing.assert_array_equal(high[..., 0], low[..., 0])
    a, b = [compare(x, levels, training) for x in (high, low)]
    paired = {key: (a[key]+b[key])/2 for key in CONTROLS}
    writer = csv.writer(out, lineterminator='\n')
    writer.writerow(['rho', 'schedule', 'before', 'after', 'offset', 'control',
                     *FIELDS, *[key+'_se' for key in FIELDS], 'lower', 'upper',
                     'loo_min', 'loo_max', 'better_seeds', 'worse_seeds'])
    labels = [('regular', x, y, '') for x, y in CASES]
    labels.extend(('alternating', s, s, offset) for s, offset in STRESS)
    labels.append(('regular', 'all', 'all', ''))
    groups = [(rho, key, data[key]) for rho, data in zip((*RHOS, 'endpoints'),
                                                        (a, b, paired), strict=True)
              for key in CONTROLS]
    bounds = intervals(np.concatenate([y[..., -1] for _, _, y in groups], axis=1))
    for (rho, key, y), stats in zip(groups, np.split(bounds, len(groups)), strict=True):
        values = np.column_stack([y.mean(0), y.std(0, ddof=1)/np.sqrt(len(y)), stats])
        for label, row in zip(labels, values, strict=True):
            writer.writerow([rho, *label, key, *[f'{v:.12g}' for v in row]])


if __name__ == '__main__':
    with open(sys.argv[1]) as stream:
        levels = read_tables(stream)['shared', 'before']
    scales = read_scales(sys.stdin)
    training = {r: calibrate(collect(r, SEEDS, scales), levels) for r in RHOS}
    high, low = [collect(r, TEST, scales) for r in RHOS]
    report(sys.stdout, high, low, levels, training)
