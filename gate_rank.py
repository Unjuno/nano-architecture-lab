"""Compare magnitude, age and predicted output-gate changes at a fixed budget."""
import csv
import sys

import numpy as np

from block_fallback import WIDTH, sums
from block_scale import KEEP, LENGTH
from key_switch import path_gate
from rank_intervention import CASES, RHOS, STRESS, changes, collect, read_scales, read_tables, weights

SEEDS = range(48400, 48528)


def profile(rho):
    """Predicted L2 gate norm by 24-write block, assuming constant rho and dimension ten."""
    projection = np.full((1, LENGTH-1), rho**2)
    gate = path_gate(projection, 10)[:, :LENGTH-1-KEEP]
    return np.sqrt(sums(gate[None]**2)[0, 0])


def selectors(gain, energy, rho):
    m = abs(gain)
    ref = weights(m)
    fixed = profile(.95)
    def top(score):
        # Normalize per record before tie handling to preserve tiny nonzero scores.
        peak = score.max(-1, keepdims=True)
        return weights(score/np.where(peak > 0, peak, 1.))['rank']
    return {'active': ref['active'], 'tail': ref['tail'], 'magnitude': ref['rank'],
            'position': top((m > 0)*fixed), 'combined': top(m*fixed),
            'matched': top(m*profile(rho)), 'measured': top(m*np.sqrt(energy))}


FIELDS = ('vs_distance', 'vs_joint', 'vs_position', 'vs_magnitude', 'vs_active',
          'vs_combined', 'retention_margin', 'energy', 'available', 'vs_max_energy',
          'changed_blocks')


def scores(x, levels, rho):
    baseline, delta, gain = changes(x, levels)
    energy = x[..., 3]
    rules = selectors(gain, energy, rho)
    loss = {name: (w*delta).sum(-1) for name, w in rules.items()}
    capacity = gain**2*energy
    maximum = (rules['measured']*capacity).sum(-1)
    rows = {}
    for name, w in rules.items():
        d = loss[name]
        selected = (w*capacity).sum(-1)
        y = np.stack([baseline+d, d, d-loss['position'], d-loss['magnitude'], d-loss['active'],
                      d-loss['combined'], d+.1*baseline, selected, capacity.sum(-1),
                      selected-maximum, (w*(gain != 0)).sum(-1)], axis=-1)
        pairs = y.reshape(len(y), -1, 2, y.shape[-2], len(FIELDS)).mean((2, 3))
        rows[name] = np.concatenate([pairs, pairs[:, :len(CASES)].mean(1, keepdims=True)], axis=1)
    return rows


def report(out, samples, levels):
    writer = csv.writer(out, lineterminator='\n')
    writer.writerow(['rho', 'schedule', 'before', 'after', 'offset', 'method',
                     *FIELDS, *[f+'_se' for f in FIELDS]])
    labels = [('regular', a, b, '') for a, b in CASES]
    labels.extend(('alternating', s, s, offset) for s, offset in STRESS)
    labels.append(('regular', 'all', 'all', ''))
    first = None
    for rho, x in zip(RHOS, samples, strict=True):
        if first is None:
            first = x[..., 0].copy()
        else:
            np.testing.assert_array_equal(first, x[..., 0])
        for name, y in scores(x, levels, rho).items():
            stats = np.column_stack([y.mean(0), y.std(0, ddof=1)/np.sqrt(len(y))])
            for label, row in zip(labels, stats, strict=True):
                writer.writerow([rho, *label, name, *[f'{v:.10g}' for v in row]])


if __name__ == '__main__':
    scales = read_scales(sys.stdin)
    with open(sys.argv[1]) as stream:
        levels = read_tables(stream)['shared', 'before']
    report(sys.stdout, (collect(rho, SEEDS, scales) for rho in RHOS), levels)
