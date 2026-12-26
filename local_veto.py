"""Learn which of four proposed gain changes to skip from neighboring codes."""
import csv
import sys

import numpy as np

from gate_rank import CASES, RHOS, SEEDS, STRESS, changes, collect, profile, read_scales, read_tables

TEST = range(48700, 48828)
MIN_COUNT = 8


def context(code):
    """Base-five index for left, center, right. Four denotes an absent neighbor."""
    ends = np.full_like(code[..., :1], 4)
    left = np.concatenate([ends, code[..., :-1]], axis=-1)
    right = np.concatenate([code[..., 1:], ends], axis=-1)
    return 25*left+5*code+right


def proposals(gain):
    score = abs(gain)*profile(.95)
    # Resolve exact ties in favor of the older block, then skip zero changes.
    order = np.argsort(-score, axis=-1, kind='stable')
    return (np.argsort(order, axis=-1) < 4) & (score > 0)


def histogram(index, loss, size):
    return np.stack([np.bincount(index, weights=w, minlength=size)
                     for w in (np.ones_like(loss), loss, (loss < 0).astype(float))], axis=-1)


def fit(x, levels, *, pooled=False):
    regular = x[:, :2*len(CASES)]
    _, delta, gain = changes(regular, levels, all_records=pooled)
    chosen = proposals(gain)
    code = regular[..., 0].astype(int)
    center = histogram(code[chosen], delta[chosen], 4)
    local = histogram(context(code)[chosen], delta[chosen], 125)
    return center, local


def policies(code, tables):
    center, local = tables
    pooled = center[code]
    neighbors = local[context(code)]
    use = neighbors[..., 0] >= MIN_COUNT
    stats = np.where(use[..., None], neighbors, pooled)
    # Unseen center codes abstain.
    return {'all': np.ones_like(use), 'center': pooled[..., 1] < 0,
            'local': stats[..., 1] < 0, 'majority': 2*stats[..., 2] > stats[..., 0]}


def export(out, tables):
    writer = csv.writer(out, lineterminator='\n')
    writer.writerow(['source', 'left', 'center', 'right', 'count', 'loss_sum', 'improved'])
    for i, (n, loss, good) in enumerate(tables[0]):
        writer.writerow(['center', '', i, '', int(n), loss, int(good)])
    for i, (n, loss, good) in enumerate(tables[1]):
        if n:
            writer.writerow(['local', i//25, (i//5)%5, i%5, int(n), loss, int(good)])


FIELDS = ('vs_distance', 'vs_joint', 'vs_all', 'vs_random', 'vs_center', 'retention_margin',
          'proposed', 'accepted', 'beneficial', 'correct', 'benefit', 'harm')


def scores(x, levels, tables):
    baseline, delta, gain = changes(x, levels)
    proposed = proposals(gain)
    n = proposed.sum(-1)
    rules = policies(x[..., 0].astype(int), tables)
    loss = {name: np.where(flag & proposed, delta, 0.).sum(-1) for name, flag in rules.items()}
    rows = {}
    for name, flag in rules.items():
        chosen = proposed & flag
        k = chosen.sum(-1)
        d = loss[name]
        # Expected effect of accepting k of the same n proposals uniformly.
        random = loss['all']*(k/np.maximum(1, n))
        benefit = np.minimum(delta, 0.)
        y = np.stack([baseline+d, d, d-loss['all'], d-random, d-loss['center'],
                      d+.1*baseline, n, k, (chosen & (delta < 0)).sum(-1),
                      (proposed & (flag == (delta < 0))).sum(-1),
                      (chosen*benefit).sum(-1), (chosen*np.maximum(delta, 0.)).sum(-1)], axis=-1)
        pairs = y.reshape(len(y), -1, 2, y.shape[-2], len(FIELDS)).mean((2, 3))
        rows[name] = np.concatenate([pairs, pairs[:, :len(CASES)].mean(1, keepdims=True)], axis=1)
    return rows


def report(out, samples, levels, tables):
    writer = csv.writer(out, lineterminator='\n')
    writer.writerow(['rho', 'schedule', 'before', 'after', 'offset', 'method',
                     *FIELDS, *[k+'_se' for k in FIELDS]])
    labels = [('regular', a, b, '') for a, b in CASES]
    labels.extend(('alternating', s, s, offset) for s, offset in STRESS)
    labels.append(('regular', 'all', 'all', ''))
    for rho, x in zip(RHOS, samples, strict=True):
        if rho == RHOS[0]:
            code = x[..., 0].copy()
        else:
            np.testing.assert_array_equal(code, x[..., 0])
        for name, y in scores(x, levels, tables).items():
            stats = np.column_stack([y.mean(0), y.std(0, ddof=1)/np.sqrt(len(y))])
            for label, row in zip(labels, stats, strict=True):
                writer.writerow([rho, *label, name, *[f'{v:.10g}' for v in row]])


if __name__ == '__main__':
    with open(sys.argv[1]) as stream:
        levels = read_tables(stream)['shared', 'before']
    scales = read_scales(sys.stdin)
    train = collect(.98, SEEDS, scales)
    tables = fit(train, levels)
    with open(sys.argv[2], 'w') as stream:
        export(stream, tables)
    samples = [collect(rho, TEST, scales) for rho in RHOS]
    report(sys.stdout, samples, levels, tables)
    pooled = fit(train, levels, pooled=True)
    with open(sys.argv[3], 'w') as stream:
        export(stream, pooled)
    with open(sys.argv[4], 'w') as stream:
        report(stream, samples, levels, pooled)
