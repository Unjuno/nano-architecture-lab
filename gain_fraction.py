"""Scale a fixed set of selected output changes, preserving selection probabilities."""
import csv
import sys

import numpy as np

from confirm_rank import (CASES, RHOS, SEEDS, STRESS, calibrate, changes, collect, contributions,
                          intervals, masks, proposals, read_scales, read_tables, selectors)

TEST = range(51000, 51256)
METHODS = ('shrink32', 'random')
FIELDS = ('proposed', 'accepted', 'active', 'linear', 'quadratic', 'half_vs_none',
          'half_vs_full', 'full_vs_none', 'half_vs_coin', 'slope_at_full', 'half_vs_random',
          'interaction')
CONTRASTS = FIELDS[5:]


def fractions(w, local, d, a, b):
    """Average losses over draws of whole proposals, including fractional cutoff ties."""
    linear = (w*2*d*(a*local-b)).sum(-1)
    quadratic = (w*a*d**2).sum(-1)
    full = linear+quadratic
    half = .5*linear+.25*quadratic
    return linear, quadratic, half, full


def compare(x, levels, training):
    _, delta, gain = changes(x, levels)
    pool = proposals(gain)
    active = pool.any(-1)
    code = x[..., 0][active].astype(int)
    pool = pool[active]
    rules, k = selectors(code, pool, training)
    m = levels[code]
    local = m+sum(contributions(m, masks(code)[1]))
    a, b = x[..., 1][active], x[..., 2][active]
    terms = {name: fractions(rules[name], local, gain[active], a, b) for name in METHODS}
    random_half, random_full = terms['random'][2:]
    rows = {}
    for name, (linear, quadratic, half, full) in terms.items():
        np.testing.assert_allclose(full, (rules[name]*delta[active]).sum(-1), atol=1e-15)
        y = np.zeros((*active.shape, len(FIELDS)))
        y[active] = np.stack([pool.sum(-1), k, k > 0, linear, quadratic, half,
                              half-full, full, half-.5*full, linear+2*quadratic,
                              half-random_half, (half-full)-(random_half-random_full)], axis=-1)
        paired = y.reshape(len(y), -1, 2, y.shape[-2], len(FIELDS)).mean((2, 3))
        regular = paired[:, :len(CASES)].mean(1, keepdims=True)
        rows[name] = np.concatenate([paired, regular], axis=1)
    return rows


def sensitivity(paired, draws=200000):
    """Additional independent resampling for the two primary regular contrasts."""
    loss = paired[:, -1, 5:7]
    rng = np.random.default_rng(71510)
    n = len(loss)
    means = []
    for start in range(0, draws, 2000):
        counts = rng.multinomial(n, np.full(n, 1/n), size=min(draws-start, 2000))
        means.append(counts @ loss/n)
    return np.quantile(np.concatenate(means), [.025, .975], axis=0).T


def report(out, high, low, levels, training):
    np.testing.assert_array_equal(high[..., 0], low[..., 0])
    a, b = [compare(x, levels, training) for x in (high, low)]
    paired = {name: (a[name]+b[name])/2 for name in METHODS}
    check = sensitivity(paired['shrink32'])
    labels = [('regular', x, y, '') for x, y in CASES]
    labels.extend(('alternating', s, s, offset) for s, offset in STRESS)
    labels.append(('regular', 'all', 'all', ''))
    writer = csv.writer(out, lineterminator='\n')
    writer.writerow(['rho', 'schedule', 'before', 'after', 'offset', 'method',
                     *FIELDS, *[f+'_se' for f in FIELDS],
                     *[f+s for f in CONTRASTS for s in ('_lower', '_upper')]])
    for rho, data in zip((*RHOS, 'endpoints'), (a, b, paired), strict=True):
        for name, y in data.items():
            # intervals resets its seed, sharing resampled indices across methods and rhos.
            bounds = intervals(y[..., -len(CONTRASTS):].reshape(len(y), -1))[:, :2]
            values = np.column_stack([y.mean(0), y.std(0, ddof=1)/np.sqrt(len(y)),
                                      bounds.reshape(len(labels), -1)])
            for label, row in zip(labels, values, strict=True):
                writer.writerow([rho, *label, name, *[f'{v:.12g}' for v in row]])
    return check


if __name__ == '__main__':
    with open(sys.argv[1]) as stream:
        levels = read_tables(stream)['shared', 'before']
    scales = read_scales(sys.stdin)
    training = {r: calibrate(collect(r, SEEDS, scales), levels) for r in RHOS}
    high, low = [collect(r, TEST, scales) for r in RHOS]
    check = report(sys.stdout, high, low, levels, training)
    print('Additional 95% intervals (half vs none, half vs full):', check, file=sys.stderr)
