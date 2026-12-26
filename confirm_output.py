"""Fresh-seed comparison of output direction and gain after forced orthogonalization."""
import csv
import sys

import numpy as np

from attenuation import attenuate, encode_selected, errors
from forced_tail import tail_mask
from order_bias import choose, sample


def run(out):
    writer = csv.writer(out, lineterminator='\n')
    writer.writerow(['reader', 'target', 'error', 'vs_baseline', 'baseline_se',
                     'vs_projected', 'projected_se'])
    keys, scores, _ = sample(64, range(17000, 21096))
    order = np.argsort(scores, axis=1)
    rows = np.arange(len(keys))[:, None]
    keys = np.concatenate([keys[:, :1], keys[rows, 1 + order]], axis=1)
    writes = choose(scores[rows, order], 8, 0.)
    active = np.column_stack((np.ones(len(keys), bool), writes))
    forced = np.column_stack((np.zeros(len(keys), bool), tail_mask(writes)))
    selected = keys[active].reshape(len(keys), 8, -1)
    mask = forced[active].reshape(len(keys), 8)
    original = encode_selected(selected)
    changed = encode_selected(attenuate(selected, mask, 1.))
    anchor = keys[:, :1]
    projected = keys.copy()
    projected[:, 1:] -= (keys[:, 1:] * anchor).sum(-1, keepdims=True) * anchor
    norm = np.linalg.norm(projected, axis=2, keepdims=True)
    norm[:, 0] = 1.
    results = {}
    for name, query, state in [('baseline', keys, original), ('write_only', keys, changed),
                               ('gain_only', keys * norm, changed),
                               ('direction_only', projected / norm, changed),
                               ('projected', projected, changed)]:
        e = errors(query, active, forced, state, 'none')
        results[name] = (e[:, 0], e[active].reshape(len(keys), 8)[:, 1:].mean(1),
                         e[:, 1:].mean(1))
    for name, metrics in results.items():
        for i, target in enumerate(('first', 'accepted_later', 'all_later')):
            stats = [metrics[i].mean()]
            for ref in ('baseline', 'projected'):
                diff = metrics[i] - results[ref][i]
                stats.extend([diff.mean(), diff.std(ddof=1) / np.sqrt(len(keys))])
            writer.writerow([name, target, *[f'{x:.9g}' for x in stats]])


if __name__ == '__main__':
    run(sys.stdout)
