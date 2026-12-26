"""Shrink position-specific loss estimates toward pooled context means."""
import csv
import sys

import numpy as np

from margin_rank import (CASES, EVAL, MIN_COUNT, RHOS, SEEDS, STRESS, calibrate, changes,
                         collect, context, lowest, predict, proposals, read_scales, read_tables)

TEST = range(50200, 50456)


def estimates(code, training):
    """Return shared cost predictions and the original intersection decision."""
    index = context(code)
    band = np.arange(code.shape[-1])//4
    high, low = [training[r] for r in RHOS]
    a, b = [t[1][band, index] for t in (high, low)]
    n = a[..., 0]
    np.testing.assert_array_equal(n, b[..., 0])
    local = sum(predict(code, t, False) for t in (high, low))/2
    hard = [predict(code, t) for t in (high, low)]
    current = sum(hard)/2
    total = (a[..., 1]+b[..., 1])/2

    def shrink(weight):
        # Keep empty cells exactly equal to the fallback, including cutoff ties.
        return np.where(n > 0, (total+weight*local)/(n+weight), local)

    soft = shrink(MIN_COUNT)
    return (hard[0] < 0) & (hard[1] < 0), {
        'current': current, 'local': local, 'shrink8': soft,
        'supported': np.where(n >= MIN_COUNT, soft, local),
        'half': (current+local)/2, 'shrink32': shrink(4*MIN_COUNT)}


def selectors(code, pool, training):
    both, costs = estimates(code, training)
    k = (pool & both).sum(-1)
    n = pool.sum(-1)
    rules = {key: lowest(cost, pool, k) for key, cost in costs.items()}
    rules['random'] = pool*(k/np.maximum(1, n))[..., None]
    return rules, k


FIELDS = ('proposed', 'accepted', 'flexible', 'replaced', 'vs_start', 'vs_current',
          'vs_random', 'vs_local', 'vs_supported', 'vs_half', 'sparse', 'sparse_flexible',
          'vs_supported_count', 'retention_margin')


def scores(x, levels, training, *, hypothetical=False):
    baseline, delta, gain = changes(x, levels, all_records=hypothetical)
    if hypothetical:
        # All records start with local multipliers here, including those outside joint.
        baseline = -delta.sum(-1)
    pool = proposals(gain)
    # Empty records have zero intervention effect but remain in the denominator.
    active = pool.any(-1)
    code = x[..., 0][active].astype(int)
    rules, k = selectors(code, pool[active], training)
    counts = training[RHOS[0]][1][np.arange(code.shape[-1])//4, context(code), 0]
    sparse = ((counts < MIN_COUNT) & pool[active]).sum(-1)
    n = pool[active].sum(-1)
    flexible = (k > 0) & (k < n)
    effect = delta[active]
    losses = {key: (w*effect).sum(-1) for key, w in rules.items()}
    rows = {}
    for key, w in rules.items():
        d = losses[key]
        # Half the L1 change in inclusion probabilities.
        moved = abs(w-rules['current']).sum(-1)/2
        y = np.zeros((*active.shape, len(FIELDS)))
        y[active] = np.stack([n, k, flexible, moved, d, d-losses['current'],
                              d-losses['random'], d-losses['local'], d-losses['supported'],
                              d-losses['half'], sparse, sparse*flexible,
                              abs(w-rules['supported']).sum(-1)/2, d], axis=-1)
        y[..., -1] += .1*baseline
        pairs = y.reshape(len(y), -1, 2, y.shape[-2], len(FIELDS)).mean((2, 3))
        rows[key] = np.concatenate([pairs, pairs[:, :len(CASES)].mean(1, keepdims=True)], axis=1)
    return rows


def report(out, samples, levels, training):
    writer = csv.writer(out, lineterminator='\n')
    writer.writerow(['rho', 'schedule', 'before', 'after', 'offset', 'method', 'population',
                     *FIELDS, *[k+'_se' for k in FIELDS]])
    labels = [('regular', a, b, '') for a, b in CASES]
    labels.extend(('alternating', s, s, offset) for s, offset in STRESS)
    labels.append(('regular', 'all', 'all', ''))

    def emit(rho, rows, population='actual'):
        for name, y in rows.items():
            stats = np.column_stack([y.mean(0), y.std(0, ddof=1)/np.sqrt(len(y))])
            for label, row in zip(labels, stats, strict=True):
                writer.writerow([rho, *label, name, population, *[f'{v:.10g}' for v in row]])

    for rho, x in zip(EVAL, samples, strict=True):
        rows = scores(x, levels, training)
        if rho == RHOS[0]:
            first = rows
            first_x = x
        else:
            np.testing.assert_array_equal(first_x[..., 0], x[..., 0])
        emit(rho, rows)
        if rho == RHOS[1]:
            emit('endpoints', {key: (first[key]+rows[key])/2 for key in rows})
            # Conditional loss differences are linear in the two observed coefficients.
            paired = (first_x+x)/2
            emit('endpoints', scores(paired, levels, training, hypothetical=True), 'hypothetical')


if __name__ == '__main__':
    with open(sys.argv[1]) as stream:
        levels = read_tables(stream)['shared', 'before']
    scales = read_scales(sys.stdin)
    training = {r: calibrate(collect(r, SEEDS, scales), levels) for r in RHOS}
    report(sys.stdout, (collect(r, TEST, scales) for r in EVAL), levels, training)
