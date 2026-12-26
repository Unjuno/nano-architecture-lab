"""Cross write and read direction changes with rejection of unwritten outputs."""
import argparse
import csv
import sys

import numpy as np

from attenuation import attenuate, encode_selected, errors
from forced_tail import tail_mask
from order_bias import choose, reorder, sample

METRICS = ('first', 'accepted_later', 'open', 'masked', 'mask_change')


def evaluate(keys, writes):
    batch, count, dim = keys.shape
    active = np.column_stack((np.ones(batch, bool), writes))
    forced = np.column_stack((np.zeros(batch, bool), tail_mask(writes)))
    later = np.ones_like(active)
    later[:, 0] = False
    scopes = {'raw': np.zeros_like(active), 'tail': forced, 'all': later}
    selected = keys[active].reshape(batch, -1, dim)
    budget = selected.shape[1]
    queries = {name: attenuate(keys, mask, 1.) for name, mask in scopes.items()}
    for write, mask in scopes.items():
        accepted_mask = mask[active].reshape(batch, budget)
        state = encode_selected(attenuate(selected, accepted_mask, 1.))
        for read, query in queries.items():
            e = errors(query, active, forced, state, 'none')
            accepted_later = (e[:, 1:] * writes).sum(1) / (budget - 1)
            open_mean = e.mean(1)
            masked = np.where(active, e, 1.).mean(1)
            yield (write, read), np.column_stack(
                (e[:, 0], accepted_later, open_mean, masked, masked - open_mean))


def settings(count, budget, seeds):
    keys, scores, priorities = sample(count, seeds)
    rows = np.arange(len(keys))[:, None]
    for direction, fraction in (('iid', 0.), ('high_first', .75),
                                ('high_last', .75), ('high_last', 1.)):
        size = round((count - 1) * fraction)
        order = reorder(scores, priorities, size, direction == 'high_first')
        ordered = np.concatenate([keys[:, :1], keys[rows, order + 1]], axis=1)
        for weight, gate in enumerate(('dynamic', 'fixed')):
            writes = choose(scores[rows, order], budget, weight)
            yield (count, budget, direction, size, gate), dict(evaluate(ordered, writes))


def run(out, seeds):
    writer = csv.writer(out, lineterminator='\n')
    writer.writerow(['count', 'budget', 'order', 'sorted', 'gate', 'write', 'read',
                     *METRICS, *[m + suffix for m in METRICS for suffix in ('_delta', '_se')],
                     'accepted_vs_raw_read', 'accepted_vs_raw_read_se'])
    for count, budget in ((32, 16), (64, 8)):
        for key, results in settings(count, budget, seeds):
            for (write, read), values in results.items():
                changes = values - results['raw', 'raw']
                paired = np.column_stack((changes.mean(0), changes.std(0, ddof=1)
                                          / np.sqrt(len(values))))
                read_change = values[:, 1] - results[write, 'raw'][:, 1]
                stats = [*values.mean(0), *paired.ravel(), read_change.mean(),
                         read_change.std(ddof=1) / np.sqrt(len(values))]
                writer.writerow([*key, write, read, *[f'{x:.9g}' for x in stats]])


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--holdout', action='store_true')
    args = parser.parse_args()
    run(sys.stdout, range(23200, 27296) if args.holdout else range(21100, 23148))
