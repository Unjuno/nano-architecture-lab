"""Diagnostic loss bounds for a fixed number of active block interventions."""
import csv
import sys

import numpy as np

from gate_rank import CASES, RHOS, SEEDS, STRESS, changes, collect, read_scales, read_tables, selectors


def limits(delta, gain, k=4):
    """Use target-dependent conditional loss, never available to the deployed selector."""
    active = gain != 0
    def best(d):
        ordered = np.sort(np.where(active, d, np.inf), axis=-1)[..., :k]
        return np.where(np.isfinite(ordered), ordered, 0.).sum(-1)
    return best(delta), -best(-delta), best(np.minimum(delta, 0.))


FIELDS = ('best', 'worst', 'optional', 'combined', 'regret', 'vs_active',
          'flexible_rate', 'beneficial_selected', 'harmful_selected')


def scores(x, levels, rho):
    _, delta, gain = changes(x, levels)
    w = selectors(gain, x[..., 3], rho)
    lo, hi, optional = limits(delta, gain)
    chosen = w['combined']*delta
    net = chosen.sum(-1)
    uniform = (w['active']*delta).sum(-1)
    y = np.stack([lo, hi, optional, net, net-lo, net-uniform,
                  (gain != 0).sum(-1) > 4, np.minimum(chosen, 0.).sum(-1),
                  np.maximum(chosen, 0.).sum(-1)], axis=-1)
    pairs = y.reshape(len(y), -1, 2, y.shape[-2], len(FIELDS)).mean((2, 3))
    return np.concatenate([pairs, pairs[:, :len(CASES)].mean(1, keepdims=True)], axis=1)


def report(out, samples, levels):
    writer = csv.writer(out, lineterminator='\n')
    writer.writerow(['rho', 'schedule', 'before', 'after', 'offset',
                     *FIELDS, *[f+'_se' for f in FIELDS]])
    labels = [('regular', a, b, '') for a, b in CASES]
    labels.extend(('alternating', s, s, offset) for s, offset in STRESS)
    labels.append(('regular', 'all', 'all', ''))
    for rho, x in zip(RHOS, samples, strict=True):
        y = scores(x, levels, rho)
        stats = np.column_stack([y.mean(0), y.std(0, ddof=1)/np.sqrt(len(y))])
        for label, row in zip(labels, stats, strict=True):
            writer.writerow([rho, *label, *[f'{v:.10g}' for v in row]])


if __name__ == '__main__':
    with open(sys.argv[1]) as stream:
        levels = read_tables(stream)['shared', 'before']
    scales = read_scales(sys.stdin)
    from gate_rank import report as gate_report
    samples = [collect(rho, SEEDS, scales) for rho in RHOS]
    with open(sys.argv[2], 'w') as stream:
        gate_report(stream, samples, levels)
    report(sys.stdout, samples, levels)
