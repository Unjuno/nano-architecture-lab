"""Replay fixed write schedules to isolate similarity and timing of forced writes."""
import argparse
import csv
import sys

import numpy as np

from order_bias import choose, first_error, reorder, sample


def tail_mask(writes):
    """Once all remaining slots must be filled, every following decision is true."""
    return np.logical_and.accumulate(writes[:, ::-1], axis=1)[:, ::-1]


def orthogonalize(first, accepted, mask):
    """Remove only the anchor component and restore unit norm for selected keys."""
    dot = np.einsum('bd,btd->bt', first, accepted)
    residual = accepted - dot[:, :, None] * first[:, None]
    norm = np.linalg.norm(residual, axis=2, keepdims=True)
    if np.any(norm[mask] < 1e-12):
        raise ValueError('cannot normalize a collinear key')
    result = accepted.copy()
    result[mask] = residual[mask] / norm[mask]
    return result


def replay(first, accepted, tail, ranks, shared):
    rows = np.arange(len(first))[:, None]
    length = tail.sum(1)
    random_mask = ranks < length[:, None]
    # Move the forced block just after the anchor, preserving both internal orders.
    order = np.argsort(~tail, axis=1, kind='stable')
    original = first_error(first, accepted)
    neutral = first_error(first, orthogonalize(first, accepted, tail))
    common = first_error(first, orthogonalize(first, accepted, shared))
    exclusive = first_error(first, orthogonalize(first, accepted, tail & ~shared))
    # Symmetric allocation of the interaction between common and extra writes.
    common_effect = ((original - common) + (exclusive - neutral)) / 2
    control = first_error(first, orthogonalize(first, accepted, random_mask))
    early = first_error(first, accepted[rows, order])
    return dict(tail_length=length, tail_present=(length > 0).astype(float),
                original=original, neutral=neutral, control=control, early=early,
                reduction=original - neutral, excess=control - neutral,
                common=common, exclusive=exclusive, common_effect=common_effect,
                extra_effect=original - neutral - common_effect)


def sweep(count, seeds):
    keys, scores, priorities = sample(count, seeds)
    rows = np.arange(len(keys))[:, None]
    rng = np.random.default_rng([count, seeds[0], 7])
    for budget in (8, 16):
        # Share random ranks across gates and orderings for paired controls.
        ranks = np.argsort(rng.random((len(keys), budget - 1)), axis=1)
        for direction in ('iid', 'high_first', 'high_last'):
            for fraction in ((0.,) if direction == 'iid' else (.5, .75, 1.)):
                size = round((count - 1) * fraction)
                order = reorder(scores, priorities, size, direction == 'high_first')
                pair = []
                schedules = [choose(scores[rows, order], budget, w) for w in (0., 1.)]
                shared = tail_mask(schedules[0] & schedules[1])
                for writes in schedules:
                    indices = order[writes].reshape(len(keys), budget - 1)
                    tail = tail_mask(writes)[writes].reshape(indices.shape)
                    pair.append(replay(keys[:, 0], keys[rows, indices + 1], tail, ranks,
                                       shared[writes].reshape(indices.shape)))
                yield (count, budget, direction, size), pair


def run(out, seeds):
    writer = csv.writer(out, lineterminator='\n')
    fields = ('tail_length', 'tail_present', 'original', 'neutral', 'control',
              'early', 'reduction', 'excess', 'common', 'exclusive',
              'common_effect', 'extra_effect')
    writer.writerow(['count', 'budget', 'direction', 'sorted_positions', 'gate',
                     *[item for field in fields for item in (field, field + '_se')]])
    for count in (32, 64):
        for key, (dynamic, fixed) in sweep(count, seeds):
            difference = {f: fixed[f] - dynamic[f] for f in fields}
            for name, stats in [('dynamic', dynamic), ('fixed', fixed),
                                ('fixed_dynamic', difference)]:
                row = []
                for field in fields:
                    x = stats[field]
                    row.extend((x.mean(), x.std(ddof=1) / np.sqrt(len(x))))
                writer.writerow([*key, name, *[f'{x:.9g}' for x in row]])


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--holdout', action='store_true')
    args = parser.parse_args()
    run(sys.stdout, range(9100, 13196) if args.holdout else range(7000, 9048))
