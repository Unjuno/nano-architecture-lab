"""Select four decoder interventions by gain magnitude, averaging cutoff ties."""
import csv
import sys

import numpy as np

from tail_intervention import CASES, RHOS, STRESS, changes, collect, read_scales, read_tables

SEEDS = range(48100, 48228)


def weights(gain, k=4):
    """Marginal selection probabilities. Exact expectation for additive losses."""
    # Avoid ordering mathematically equal changes by floating point subtraction noise.
    mag = np.round(abs(gain), 14)
    n = mag.shape[-1]
    if not 1 <= k <= n:
        raise ValueError('invalid block count')
    active = mag > 0
    cutoff = np.partition(mag, n-k, axis=-1)[..., n-k, None]
    higher = mag > cutoff
    tied = mag == cutoff
    slots = k-higher.sum(-1, keepdims=True)
    share = slots/tied.sum(-1, keepdims=True)
    p = np.minimum(1., k/np.maximum(1, active.sum(-1, keepdims=True)))
    return {'rank': higher+tied*share,
            'older': higher | (tied & (tied.cumsum(-1) <= slots)),
            'newer': higher | (tied & (tied[..., ::-1].cumsum(-1)[..., ::-1] <= slots)),
            'active': active*p,
            'random': np.broadcast_to(k/n, mag.shape),
            'tail': np.broadcast_to(np.arange(n) >= n-k, mag.shape)}


FIELDS = ('vs_distance', 'vs_joint', 'vs_active', 'vs_random', 'vs_tail',
          'retention_margin', 'changed_blocks', 'gain_l1', 'vs_rank')


def scores(x, levels, *, split=False):
    baseline, delta, gain = changes(x, levels)
    methods = weights(gain)
    if split:
        methods = {name+'_'+side: methods[name]*mask
                   for name in ('rank', 'active')
                   for side, mask in [('up', gain > 0), ('down', gain < 0)]}
        rows = {}
        for name, w in methods.items():
            y = np.stack([w.sum(-1), (w*gain).sum(-1), (w*delta).sum(-1)], axis=-1)
            pairs = y.reshape(len(y), -1, 2, y.shape[-2], 3).mean((2, 3))
            rows[name] = np.concatenate([pairs, pairs[:, :len(CASES)].mean(1, keepdims=True)], axis=1)
        return rows
    losses = {name: (w*delta).sum(-1) for name, w in methods.items()}
    result = {}
    for name, w in methods.items():
        d = losses[name]
        changed = (w*(gain != 0)).sum(-1)
        magnitude = (w*abs(gain)).sum(-1)
        y = np.stack([baseline+d, d, d-losses['active'], d-losses['random'],
                      d-losses['tail'], d+.1*baseline, changed, magnitude,
                      d-losses['rank']], axis=-1)
        pairs = y.reshape(len(y), -1, 2, y.shape[-2], len(FIELDS)).mean((2, 3))
        regular = pairs[:, :len(CASES)].mean(1, keepdims=True)
        result[name] = np.concatenate([pairs, regular], axis=1)
    return result


def report(out, samples, levels):
    writer = csv.writer(out, lineterminator='\n')
    writer.writerow(['rho', 'schedule', 'before', 'after', 'offset', 'method',
                     *FIELDS, *[k+'_se' for k in FIELDS]])
    labels = [('regular', a, b, '') for a, b in CASES]
    labels.extend(('alternating', s, s, offset) for s, offset in STRESS)
    labels.append(('regular', 'all', 'all', ''))
    for rho, x in zip(RHOS, samples, strict=True):
        if rho == RHOS[0]:
            codes = x[..., 0].copy()
        else:
            np.testing.assert_array_equal(x[..., 0], codes)
        for name, y in scores(x, levels).items():
            stats = np.column_stack([y.mean(0), y.std(0, ddof=1)/np.sqrt(len(y))])
            for label, row in zip(labels, stats, strict=True):
                writer.writerow([rho, *label, name, *[f'{v:.10g}' for v in row]])


def direction_report(out, samples, levels):
    writer = csv.writer(out, lineterminator='\n')
    fields = ('changed_blocks', 'gain_sum', 'vs_joint', 'vs_active')
    writer.writerow(['rho', 'schedule', 'before', 'after', 'offset', 'method', 'direction',
                     *fields, *[k+'_se' for k in fields]])
    labels = [('regular', a, b, '') for a, b in CASES]
    labels.extend(('alternating', s, s, offset) for s, offset in STRESS)
    labels.append(('regular', 'all', 'all', ''))
    for rho, x in zip(RHOS, samples, strict=True):
        rows = scores(x, levels, split=True)
        for name, y in rows.items():
            method, side = name.split('_')
            diff = y[..., 2]-rows['active_'+side][..., 2]
            z = np.concatenate([y, diff[..., None]], axis=-1)
            stats = np.column_stack([z.mean(0), z.std(0, ddof=1)/np.sqrt(len(z))])
            for label, row in zip(labels, stats, strict=True):
                writer.writerow([rho, *label, method, side, *[f'{v:.10g}' for v in row]])


if __name__ == '__main__':
    scales = read_scales(sys.stdin)
    with open(sys.argv[1]) as stream:
        levels = read_tables(stream)['shared', 'before']
    samples = [collect(rho, SEEDS, scales) for rho in RHOS]
    report(sys.stdout, samples, levels)
    with open(sys.argv[2], 'w') as stream:
        direction_report(stream, samples, levels)
